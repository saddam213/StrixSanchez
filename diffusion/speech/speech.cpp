// Text to speech from audio.cpp's GGUF files (OmniVoice, Reverb TTS): the request's rules, the sampling, the CPU parts
// and the generator's layers on the CPU. See speech.hpp; the layers on the NPU are speech_npu.cpp's.
//
// The rules are ports of audio.cpp's (github.com/0xShug0/audio.cpp, Apache-2.0), which port the models' own Python
// (k2-fsa/OmniVoice and software-mansion-labs/Reverb-TTS, Apache-2.0):
//   OmniVoice  prompt_builder.cpp (the style and text tokens, the language map, the voice design instructions, the
//              target length from the text's weight, the text chunks of a long text), generator.cpp (masked iterative
//              decoding: 32 steps on a shifted schedule, classifier-free guidance on the logits, the best token of each
//              still masked slot scored by its log probability less a penalty per codebook, Gumbel noise of
//              temperature 5 on the scores, the best of them committed), audio_tokenizer.cpp (the reference: mono,
//              24 kHz, RMS raised to 0.1, silence removed and trimmed, whole frames), postprocess.cpp (silence split
//              and trimmed, the level of the reference or a peak of 0.5, faded and padded), session.cpp (chunks of
//              about 15 s past 30 s, cross-faded, the first chunk the voice of the next without a reference)
//   Reverb     frontend.cpp (prepare_text, estimate_frames, split_text, raise_quiet, speech_length, cut_end_burst,
//              trim_silence, the Kaiser resample), generator.cpp (the prefix never sees the target; 8 passes that fill
//              codebooks 0-1 with remasking, two polish passes for 2-7 with a key bias on the reference frames and
//              the second guided by the first), session.cpp (the prompt, the preset voices, the clone)
// Seeds: a request's std::mt19937 of its seed (Reverb: one more for each piece of a long text).
// Live (Request::on_audio) both speak a sentence at a time (speech_stream.hpp); without a reference OmniVoice's first
// sentences (3 s of them) are the voice of the others, and its level.
#include "speech.hpp"
#include "speech_impl.hpp"
#include "speech_chatterbox.hpp"
#include "speech_libra.hpp"
#include "speech_magpie.hpp"
#include "speech_qwen3tts.hpp"
#include "speech_gigaedge.hpp"
#include "speech_supertonic.hpp"
#include "speech_tinyvoca.hpp"
#include "speech_voxmel.hpp"
#include "speech_voxtral.hpp"
#include "speech_higgs.hpp"
#include "speech_voxcpm2.hpp"
#include "speech_neutts.hpp"

#include "audio_frontend.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "higgs_codec.hpp"
#include "model_files.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#pragma comment(lib, "Normaliz.lib")

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::speech {

namespace tc = text_chunking;

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    static const bool on = [] {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

// STRIXFLOW_SPEECH_DUMP=<folder>: the generator's inputs and outputs as raw files, for the references.
void dump(const std::string& name, const void* data, size_t bytes) {
    static const char* dir = std::getenv("STRIXFLOW_SPEECH_DUMP");
    if (!dir || !*dir) return;
    std::ofstream f(fs::u8path(dir) / name, std::ios::binary);
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

// ---------------------------------------------------------------------------------------------------- text helpers

std::u32string utf32(std::string_view s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        char32_t cp = 0;
        size_t n = 1;
        if (c < 0x80) cp = c;
        else if ((c >> 5) == 6 && i + 1 < s.size()) cp = c & 0x1F, n = 2;
        else if ((c >> 4) == 14 && i + 2 < s.size()) cp = c & 0x0F, n = 3;
        else if ((c >> 3) == 30 && i + 3 < s.size()) cp = c & 0x07, n = 4;
        else cp = 0xFFFD;
        for (size_t k = 1; k < n; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        out.push_back(cp);
        i += n;
    }
    return out;
}

std::string utf8(char32_t cp) {
    std::string o;
    if (cp < 0x80) o += static_cast<char>(cp);
    else if (cp < 0x800) o += static_cast<char>(0xC0 | (cp >> 6)), o += static_cast<char>(0x80 | (cp & 0x3F));
    else if (cp < 0x10000)
        o += static_cast<char>(0xE0 | (cp >> 12)), o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), o += static_cast<char>(0x80 | (cp & 0x3F));
    else
        o += static_cast<char>(0xF0 | (cp >> 18)), o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)),
            o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), o += static_cast<char>(0x80 | (cp & 0x3F));
    return o;
}

std::string utf8(const std::u32string& s) {
    std::string o;
    for (char32_t c : s) o += utf8(c);
    return o;
}

std::string trim(std::string s) {
    const char* ws = " \t\r\n\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// Unicode NFC (tokenizer.json's normalizer; the length estimate weighs the normalized text).
std::string nfc(const std::string& s) {
    if (s.empty()) return s;
    const int wn = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(wn), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), wn);
    int n = NormalizeString(NormalizationC, w.data(), wn, nullptr, 0);
    if (n <= 0) return s;
    std::wstring o(static_cast<size_t>(n), L'\0');
    n = NormalizeString(NormalizationC, w.data(), wn, o.data(), n);
    if (n <= 0) return s;
    o.resize(static_cast<size_t>(n));
    const int bn = WideCharToMultiByte(CP_UTF8, 0, o.data(), n, nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(bn), '\0');
    WideCharToMultiByte(CP_UTF8, 0, o.data(), n, out.data(), bn, nullptr, nullptr);
    return out;
}

bool is_cjk(char32_t c) { return c >= 0x4E00 && c <= 0x9FFF; }

bool has_cjk(const std::string& s) {
    for (char32_t c : utf32(s))
        if (is_cjk(c)) return true;
    return false;
}

bool is_space32(char32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0D) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// ---------------------------------------------------------------------------------------------------- OmniVoice text

struct Lang {
    const char* id;
    const char* name;
};
constexpr Lang kLanguages[] = {
#include "speech_languages.inc"
};

// An ISO id or a language name of OmniVoice's map ("" / "auto" / "none": none); throws for another.
std::string omni_language(const std::string& language) {
    const std::string t = trim(language), l = lower(t);
    if (t.empty() || l == "none" || l == "auto") return {};
    for (const Lang& e : kLanguages)
        if (t == e.id) return t;
    for (const Lang& e : kLanguages)
        if (l == lower(trim(e.name))) return e.id;
    throw std::invalid_argument("OmniVoice does not know the language '" + language + "' (an ISO id like 'en', or a language name)");
}

const std::vector<std::pair<std::string, std::string>>& instruct_en_zh() {
    static const std::vector<std::pair<std::string, std::string>> m = {
        {"male", "\xE7\x94\xB7"}, {"female", "\xE5\xA5\xB3"}, {"child", "\xE5\x84\xBF\xE7\xAB\xA5"},
        {"teenager", "\xE5\xB0\x91\xE5\xB9\xB4"}, {"young adult", "\xE9\x9D\x92\xE5\xB9\xB4"},
        {"middle-aged", "\xE4\xB8\xAD\xE5\xB9\xB4"}, {"elderly", "\xE8\x80\x81\xE5\xB9\xB4"},
        {"very low pitch", "\xE6\x9E\x81\xE4\xBD\x8E\xE9\x9F\xB3\xE8\xB0\x83"}, {"low pitch", "\xE4\xBD\x8E\xE9\x9F\xB3\xE8\xB0\x83"},
        {"moderate pitch", "\xE4\xB8\xAD\xE9\x9F\xB3\xE8\xB0\x83"}, {"high pitch", "\xE9\xAB\x98\xE9\x9F\xB3\xE8\xB0\x83"},
        {"very high pitch", "\xE6\x9E\x81\xE9\xAB\x98\xE9\x9F\xB3\xE8\xB0\x83"}, {"whisper", "\xE8\x80\xB3\xE8\xAF\xAD"}};
    return m;
}

const std::vector<std::vector<std::string>>& instruct_categories() {
    static std::vector<std::vector<std::string>> c;
    if (c.empty()) {
        const auto zh = [](const char* en) {
            for (const auto& [e, z] : instruct_en_zh())
                if (e == en) return z;
            return std::string();
        };
        c.push_back({"male", "female", zh("male"), zh("female")});
        std::vector<std::string> age = {"child", "teenager", "young adult", "middle-aged", "elderly"};
        for (const char* a : {"child", "teenager", "young adult", "middle-aged", "elderly"}) age.push_back(zh(a));
        c.push_back(age);
        std::vector<std::string> pitch = {"very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"};
        for (const char* p : {"very low pitch", "low pitch", "moderate pitch", "high pitch", "very high pitch"}) pitch.push_back(zh(p));
        c.push_back(pitch);
        c.push_back({"whisper", zh("whisper")});
        c.push_back({"american accent", "british accent", "australian accent", "chinese accent", "canadian accent",
                     "indian accent", "korean accent", "portuguese accent", "russian accent", "japanese accent"});
        // Chinese dialects (河南话 ... 东北话)
        c.push_back({"\xE6\xB2\xB3\xE5\x8D\x97\xE8\xAF\x9D", "\xE9\x99\x95\xE8\xA5\xBF\xE8\xAF\x9D", "\xE5\x9B\x9B\xE5\xB7\x9D\xE8\xAF\x9D",
                     "\xE8\xB4\xB5\xE5\xB7\x9E\xE8\xAF\x9D", "\xE4\xBA\x91\xE5\x8D\x97\xE8\xAF\x9D", "\xE6\xA1\x82\xE6\x9E\x97\xE8\xAF\x9D",
                     "\xE6\xB5\x8E\xE5\x8D\x97\xE8\xAF\x9D", "\xE7\x9F\xB3\xE5\xAE\xB6\xE5\xBA\x84\xE8\xAF\x9D",
                     "\xE7\x94\x98\xE8\x82\x83\xE8\xAF\x9D", "\xE5\xAE\x81\xE5\xA4\x8F\xE8\xAF\x9D", "\xE9\x9D\x92\xE5\xB2\x9B\xE8\xAF\x9D",
                     "\xE4\xB8\x9C\xE5\x8C\x97\xE8\xAF\x9D"});
    }
    return c;
}

// prompt_builder's resolve_instruct: comma separated items of the voice design vocabulary, at most one a category, in
// Chinese when the text is (or a dialect is named), else in English.
std::string omni_instruct(const std::string& instruct, bool use_zh) {
    std::vector<std::string> items;
    {
        std::string cur;
        const std::string s = instruct;
        for (size_t i = 0; i < s.size();) {
            if (s[i] == ',') {
                items.push_back(lower(trim(cur))), cur.clear(), ++i;
            } else if (s.compare(i, 3, "\xEF\xBC\x8C") == 0) {               // ，
                items.push_back(lower(trim(cur))), cur.clear(), i += 3;
            } else {
                cur += s[i++];
            }
        }
        items.push_back(lower(trim(cur)));
        items.erase(std::remove(items.begin(), items.end(), std::string()), items.end());
    }
    std::set<std::string> valid;
    for (const auto& [e, z] : instruct_en_zh()) valid.insert(e), valid.insert(z);
    for (const auto& x : instruct_categories()[4]) valid.insert(x);
    for (const auto& x : instruct_categories()[5]) valid.insert(x);
    std::string unknown;
    for (const auto& it : items)
        if (!valid.count(it)) unknown += (unknown.empty() ? "" : ", ") + ("'" + it + "'");
    if (!unknown.empty()) {
        std::string list;
        for (const auto& [e, z] : instruct_en_zh()) list += (list.empty() ? "" : ", ") + e;
        for (const auto& x : instruct_categories()[4]) list += ", " + x;
        throw std::invalid_argument("OmniVoice does not know the voice design item(s) " + unknown + " (it knows " + list +
                                    " and Chinese dialects)");
    }
    const auto ends_hua = [](const std::string& x) { return x.size() >= 3 && x.compare(x.size() - 3, 3, "\xE8\xAF\x9D") == 0; };
    const bool dialect = std::any_of(items.begin(), items.end(), ends_hua);
    const bool accent = std::any_of(items.begin(), items.end(), [](const std::string& x) { return x.find(" accent") != std::string::npos; });
    if (dialect && accent) throw std::invalid_argument("OmniVoice cannot mix a Chinese dialect and an English accent");
    if (dialect) use_zh = true;
    else if (accent) use_zh = false;
    std::vector<std::string> unified;
    for (const auto& it : items) {
        std::string u = it;
        for (const auto& [e, z] : instruct_en_zh()) {
            if (use_zh && it == e) u = z;
            if (!use_zh && it == z) u = e;
        }
        unified.push_back(u);
    }
    for (const auto& cat : instruct_categories()) {
        int hits = 0;
        for (const auto& u : unified) hits += std::find(cat.begin(), cat.end(), u) != cat.end();
        if (hits > 1) throw std::invalid_argument("OmniVoice voice design items conflict (two of one kind: " + instruct + ")");
    }
    bool zh_out = false;
    for (const auto& u : unified) zh_out = zh_out || has_cjk(u);
    std::string out;
    for (size_t i = 0; i < unified.size(); ++i) out += (i ? (zh_out ? "\xEF\xBC\x8C" : ", ") : "") + unified[i];
    return out;
}

// prompt_builder's RuleDurationEstimator: a character's weight.
double omni_char_weight(uint32_t c, bool macron) {
    static const std::vector<std::pair<uint32_t, double>> ranges = {
        {0x02AF, 1.0}, {0x03FF, 1.0}, {0x052F, 1.0}, {0x058F, 1.0}, {0x05FF, 1.5}, {0x077F, 1.5}, {0x089F, 1.5},
        {0x08FF, 1.5}, {0x097F, 1.8}, {0x09FF, 1.8}, {0x0A7F, 1.8}, {0x0AFF, 1.8}, {0x0B7F, 1.8}, {0x0BFF, 1.8},
        {0x0C7F, 1.8}, {0x0CFF, 1.8}, {0x0D7F, 1.8}, {0x0DFF, 1.8}, {0x0EFF, 1.5}, {0x0FFF, 1.8}, {0x109F, 1.8},
        {0x10FF, 1.0}, {0x11FF, 2.5}, {0x137F, 3.0}, {0x139F, 3.0}, {0x13FF, 1.0}, {0x167F, 1.0}, {0x169F, 1.0},
        {0x16FF, 1.0}, {0x171F, 1.0}, {0x173F, 1.0}, {0x175F, 1.0}, {0x177F, 1.0}, {0x17FF, 1.8}, {0x18AF, 1.0},
        {0x18FF, 1.0}, {0x194F, 1.8}, {0x19DF, 1.8}, {0x19FF, 1.8}, {0x1A1F, 1.8}, {0x1AAF, 1.8}, {0x1B7F, 1.8},
        {0x1BBF, 1.8}, {0x1BFF, 1.8}, {0x1C4F, 1.8}, {0x1C7F, 1.8}, {0x1C8F, 1.0}, {0x1CBF, 1.0}, {0x1CCF, 1.8},
        {0x1CFF, 1.8}, {0x1D7F, 1.0}, {0x1DBF, 1.0}, {0x1DFF, 1.0}, {0x1EFF, 1.0}, {0x309F, 2.2}, {0x30FF, 2.2},
        {0x312F, 3.0}, {0x318F, 2.5}, {0x9FFF, 3.0}, {0xA4CF, 3.0}, {0xA4FF, 1.0}, {0xA63F, 1.0}, {0xA69F, 1.0},
        {0xA6FF, 1.0}, {0xA7FF, 1.0}, {0xA82F, 1.8}, {0xA87F, 1.0}, {0xA8DF, 1.8}, {0xA8FF, 1.8}, {0xA92F, 1.8},
        {0xA95F, 1.8}, {0xA97F, 2.5}, {0xA9DF, 1.8}, {0xA9FF, 1.8}, {0xAA5F, 1.8}, {0xAA7F, 1.8}, {0xAADF, 1.8},
        {0xAAFF, 1.8}, {0xAB2F, 3.0}, {0xAB6F, 1.0}, {0xABBF, 1.0}, {0xABFF, 1.8}, {0xD7AF, 2.5}, {0xFAFF, 3.0},
        {0xFDFF, 1.5}, {0xFE6F, 1.0}, {0xFEFF, 1.5}, {0xFFEF, 1.0}};
    if (macron) {
        switch (c) {
            case 0x0100: case 0x0101: case 0x0112: case 0x0113: case 0x012A: case 0x012B:
            case 0x014C: case 0x014D: case 0x016A: case 0x016B: case 0x0232: case 0x0233: return 2.0;
            default: break;
        }
    }
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1.0;
    if (c == 32) return 0.2;
    if (c == 0x0640) return 0.0;
    if (c >= '0' && c <= '9') return 3.5;
    if (c == 0x3000 || c == 0x00A0 || (c >= 0x09 && c <= 0x0D) || (c >= 0x2000 && c <= 0x200A)) return 0.2;
    if ((c >= 0x0300 && c <= 0x036F) || (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
        (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE20 && c <= 0xFE2F))
        return 0.0;
    if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) ||
        (c >= 0x2000 && c <= 0x206F) || (c >= 0x3001 && c <= 0x303F) || (c >= 0xFF01 && c <= 0xFF0F) ||
        (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65))
        return 0.5;
    if ((c >= 0x0981 && c <= 0x0983) || c == 0x09BC || (c >= 0x09BE && c <= 0x09C4) || (c >= 0x09C7 && c <= 0x09C8) ||
        (c >= 0x09CB && c <= 0x09CD) || c == 0x09D7 || (c >= 0x09E2 && c <= 0x09E3) || c == 0x09FE)
        return 0.0;
    if (c == 0x0964 || c == 0x0965 || (c >= 0x09F2 && c <= 0x09F3) || (c >= 0x09FA && c <= 0x09FB) || c == 0x09FD) return 0.5;
    if ((c >= 0x09E6 && c <= 0x09EF) || (c >= 0x09F4 && c <= 0x09F9)) return 3.5;
    const auto it = std::lower_bound(ranges.begin(), ranges.end(), c,
                                     [](const std::pair<uint32_t, double>& r, uint32_t v) { return r.first < v; });
    if (it != ranges.end()) return it->second;
    return c > 0x20000 ? 3.0 : 1.0;
}

double omni_weight(const std::string& t, bool macron) {
    double w = 0;
    for (char32_t c : utf32(t)) w += omni_char_weight(static_cast<uint32_t>(c), macron);
    return w;
}

// estimate_target_tokens: the text's weight at the rate the reference (or "Nice to meet you." in 25 frames) speaks.
int64_t omni_frames(const std::string& text, const std::string& ref_text, int64_t ref_frames, float speed,
                    const std::string& language) {
    const bool macron = language == "la" || language == "Latin";
    const std::string rt = ref_text.empty() ? std::string("Nice to meet you.") : nfc(ref_text);
    const int64_t rf = ref_frames > 0 ? ref_frames : 25;
    const double rw = omni_weight(rt, macron);
    double est = 0;
    if (rw > 0) {
        est = omni_weight(nfc(text), macron) / (rw / static_cast<double>(rf));
        if (est < 50.0) est = 50.0 * std::pow(est / 50.0, 1.0 / 3.0);
    }
    if (speed > 0.f && speed != 1.f) est /= speed;
    return std::max<int64_t>(1, static_cast<int64_t>(est));
}

std::string omni_combine(const std::string& text, const std::string& ref_text) {
    std::string t = ref_text.empty() ? text : ref_text + " " + text;
    std::string a;
    for (char c : t)
        if (c != '\r' && c != '\n') a += c;
    size_t p;
    while ((p = a.find("\xEF\xBC\x88")) != std::string::npos) a.replace(p, 3, "(");
    while ((p = a.find("\xEF\xBC\x89")) != std::string::npos) a.replace(p, 3, ")");
    std::string b;
    for (char c : a) {
        if (c == '\t') c = ' ';
        if (c == ' ' && !b.empty() && b.back() == ' ') continue;
        b += c;
    }
    // spaces next to Chinese characters go, as do runs of spaces
    const std::u32string cp = utf32(b);
    std::u32string out;
    char32_t prev = 0;
    for (size_t i = 0; i < cp.size(); ++i) {
        const char32_t cur = cp[i];
        const bool left = is_cjk(prev);
        prev = cur;
        if (cur == U' ') {
            const bool right = i + 1 < cp.size() && is_cjk(cp[i + 1]);
            if (left || right || (!out.empty() && out.back() == U' ')) continue;
        }
        out.push_back(cur);
    }
    return utf8(out);
}

std::string omni_add_punctuation(const std::string& t) {
    static const std::vector<std::string> punct = {";", ":", ",", ".", "!", "?", "...", ")", "]", "}", "\"", "'",
        "\xEF\xBC\x9B", "\xEF\xBC\x9A", "\xEF\xBC\x8C", "\xE3\x80\x82", "\xEF\xBC\x81", "\xEF\xBC\x9F", "\xE3\x80\x81",
        "\xE2\x80\xA6\xE2\x80\xA6", "\xEF\xBC\x89", "\xE3\x80\x91"};
    if (t.empty()) return t;
    const std::string last(1, t.back());
    const std::string tail = t.size() >= 3 ? t.substr(t.size() - 3) : t;
    for (const auto& p : punct)
        if (p == last || p == tail) return t;
    return t + (has_cjk(t) ? "\xE3\x80\x82" : ".");
}

// chunk_text_punctuation: sentences (at . , ; : ! ? and their full-width forms; not after an abbreviation), merged
// into chunks of at most chunk_len code points, a chunk under min_len merged into its neighbour.
std::vector<std::string> omni_chunks(const std::string& text, int64_t chunk_len, int64_t min_len) {
    static const std::unordered_set<std::string> split = {".", ",", ";", ":", "!", "?", "\xE3\x80\x82", "\xEF\xBC\x8C",
                                                           "\xEF\xBC\x9B", "\xEF\xBC\x9A", "\xEF\xBC\x81", "\xEF\xBC\x9F"};
    static const std::unordered_set<std::string> closing = {"\"", "'", ")", "]", ">", "\xEF\xBC\x89", "\xE3\x80\x8B",
                                                             "\xE3\x80\x8D", "\xE3\x80\x91", "\xE2\x80\x9D", "\xE2\x80\x99"};
    static const std::unordered_set<std::string> abbrev = {
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "Rev.", "Fr.", "Hon.", "Pres.", "Gov.", "Capt.", "Gen.",
        "Sen.", "Rep.", "Col.", "Maj.", "Lt.", "Cmdr.", "Sgt.", "Cpl.", "Co.", "Corp.", "Inc.", "Ltd.", "Est.", "Dept.",
        "St.", "Ave.", "Blvd.", "Rd.", "Mt.", "Ft.", "No.", "Jan.", "Feb.", "Mar.", "Apr.", "Aug.", "Sep.", "Sept.",
        "Oct.", "Nov.", "Dec.", "i.e.", "e.g.", "vs.", "Vs.", "Etc.", "approx.", "fig.", "def."};
    std::vector<std::string> tokens;
    for (char32_t c : utf32(text)) tokens.push_back(utf8(c));
    std::vector<std::vector<std::string>> sentences;
    std::vector<std::string> cur;
    for (const auto& tk : tokens) {
        if (cur.empty() && !sentences.empty() && (split.count(tk) || closing.count(tk))) {
            sentences.back().push_back(tk);
            continue;
        }
        cur.push_back(tk);
        if (split.count(tk)) {
            bool abbreviation = false;
            if (tk == ".") {
                std::string s;
                for (const auto& x : cur) s += x;
                s = trim(s);
                const size_t sp = s.find_last_of(' ');
                abbreviation = abbrev.count(sp == std::string::npos ? s : s.substr(sp + 1)) != 0;
            }
            if (!abbreviation) sentences.push_back(cur), cur.clear();
        }
    }
    if (!cur.empty()) sentences.push_back(cur);
    std::vector<std::vector<std::string>> merged;
    std::vector<std::string> chunk;
    for (const auto& s : sentences) {
        if (static_cast<int64_t>(chunk.size() + s.size()) <= chunk_len) {
            chunk.insert(chunk.end(), s.begin(), s.end());
        } else {
            if (!chunk.empty()) merged.push_back(chunk);
            chunk = s;
        }
    }
    if (!chunk.empty()) merged.push_back(chunk);
    std::vector<std::vector<std::string>> fin;
    const bool first_short = !merged.empty() && static_cast<int64_t>(merged.front().size()) < min_len;
    for (size_t i = 0; i < merged.size(); ++i) {
        auto& c = merged[i];
        if (i == 1 && first_short) {
            fin.back().insert(fin.back().end(), c.begin(), c.end());
            continue;
        }
        if (static_cast<int64_t>(c.size()) >= min_len || fin.empty()) fin.push_back(c);
        else fin.back().insert(fin.back().end(), c.begin(), c.end());
    }
    std::vector<std::string> out;
    for (const auto& c : fin) {
        std::string j;
        for (const auto& x : c) j += x;
        j = trim(j);
        if (!j.empty()) out.push_back(j);
    }
    return out;
}

// encode_with_nonverbal_tags: a tag ([laughter], [sigh], ...) is encoded on its own.
std::vector<int32_t> omni_encode_tags(const Tokenize& tok, const std::string& text) {
    static const char* tags[] = {"[laughter]", "[sigh]", "[confirmation-en]", "[question-en]", "[question-ah]",
                                 "[question-oh]", "[question-ei]", "[question-yi]", "[surprise-ah]", "[surprise-oh]",
                                 "[surprise-wa]", "[surprise-yo]", "[dissatisfaction-hnn]"};
    std::vector<int32_t> ids;
    size_t last = 0, i = 0;
    bool any = false;
    while (i < text.size()) {
        bool hit = false;
        if (text[i] == '[')
            for (const char* t : tags) {
                const size_t n = std::strlen(t);
                if (text.compare(i, n, t) == 0) {
                    if (i > last) {
                        const auto seg = tok(text.substr(last, i - last));
                        ids.insert(ids.end(), seg.begin(), seg.end());
                    }
                    const auto tag = tok(t);
                    ids.insert(ids.end(), tag.begin(), tag.end());
                    i += n;
                    last = i;
                    hit = any = true;
                    break;
                }
            }
        if (!hit) ++i;
    }
    if (last < text.size()) {
        const auto seg = tok(text.substr(last));
        ids.insert(ids.end(), seg.begin(), seg.end());
    }
    return ids.empty() ? tok(text) : ids;
}

// ---------------------------------------------------------------------------------------------------- Reverb text

const char* const kReverbLanguages[] = {"de", "en", "es", "fr", "it", "pl", "pt"};

// utf8proc_category's weights: separators 0.2, marks 0, punctuation and symbols 0.5, numbers 3.5, the rest 1.
double reverb_char_weight(char32_t c) {
    if (c == ' ' || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
        c == 0x202F || c == 0x205F || c == 0x3000)
        return 0.2;
    if (c < 0x80) {
        if (c >= '0' && c <= '9') return 3.5;
        if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return 0.5;
        return 1.0;
    }
    if (c > 0xFFFF) return 1.0;
    const wchar_t w = static_cast<wchar_t>(c);
    WORD t1 = 0, t3 = 0;
    GetStringTypeW(CT_CTYPE1, &w, 1, &t1);
    GetStringTypeW(CT_CTYPE3, &w, 1, &t3);
    if (t3 & (C3_NONSPACING | C3_DIACRITIC | C3_VOWELMARK)) return 0.0;
    if (t1 & C1_DIGIT) return 3.5;
    if (t1 & C1_PUNCT) return 0.5;
    if (t3 & C3_SYMBOL) return 0.5;
    return 1.0;
}

double reverb_weight(const std::string& t) {
    double w = 0;
    for (char32_t c : utf32(t)) w += reverb_char_weight(c);
    return w;
}

std::string reverb_prepare(const std::string& text) {
    std::u32string out;
    bool pending = false;
    for (char32_t c : utf32(text)) {
        if (c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}') continue;
        if (is_space32(c)) {
            pending = !out.empty();
            continue;
        }
        if (pending) out.push_back(' '), pending = false;
        out.push_back(c);
    }
    return utf8(out);
}

int64_t reverb_frames(const std::string& text, const std::string& ref_text, int64_t ref_frames) {
    const double rw = reverb_weight(ref_text);
    if (rw <= 0.0 || ref_frames <= 0) throw std::invalid_argument("Reverb needs the reference's transcript to estimate the length");
    double f = reverb_weight(text) / (rw / static_cast<double>(ref_frames));
    if (f < 50.0) f = 50.0 * std::pow(f / 50.0, 1.0 / 3.0);
    return std::max<int64_t>(1, static_cast<int64_t>(f));
}

std::vector<std::string> reverb_split(const std::string& text, const std::string& ref_text, int64_t ref_frames,
                                      int64_t longest = 30 * 25, int64_t piece = 15 * 25) {
    if (reverb_frames(text, ref_text, ref_frames) <= longest) return {text};
    std::vector<std::string> sentences;
    const std::u32string cp = utf32(text);
    size_t start = 0;
    for (size_t i = 0; i < cp.size();) {
        if (is_space32(cp[i]) && i > 0 && (cp[i - 1] == '.' || cp[i - 1] == '!' || cp[i - 1] == '?')) {
            sentences.push_back(utf8(cp.substr(start, i - start)));
            while (i < cp.size() && is_space32(cp[i])) ++i;
            start = i;
            continue;
        }
        ++i;
    }
    sentences.push_back(utf8(cp.substr(start)));
    std::vector<std::string> pieces;
    for (const auto& s : sentences) {
        if (!pieces.empty()) {
            const std::string joined = pieces.back() + " " + s;
            if (reverb_frames(joined, ref_text, ref_frames) <= piece) {
                pieces.back() = joined;
                continue;
            }
        }
        pieces.push_back(s);
    }
    return pieces;
}

int64_t round_half_even(double v) { return static_cast<int64_t>(std::nearbyint(v)); }

// ---------------------------------------------------------------------------------------------------- audio rules

std::vector<int16_t> to_pcm16(const std::vector<float>& x, bool round) {
    std::vector<int16_t> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = std::clamp(x[i], -1.f, 1.f) * 32767.f;
        o[i] = static_cast<int16_t>(round ? std::lrint(v) : static_cast<long>(v));
    }
    return o;
}

std::vector<float> from_pcm16(const std::vector<int16_t>& x) {
    std::vector<float> o(x.size());
    for (size_t i = 0; i < x.size(); ++i) o[i] = static_cast<float>(x[i]) / 32768.f;
    return o;
}

// The silence rules of OmniVoice's pipeline (pydub's), on 16-bit PCM in milliseconds.
struct Silence {
    int rate;
    explicit Silence(int r) : rate(r) {}
    int64_t len_ms(const std::vector<int16_t>& p) const { return static_cast<int64_t>(p.size()) * 1000 / rate; }
    size_t at(int64_t ms, size_t n) const {
        return static_cast<size_t>(std::clamp<int64_t>(ms * rate / 1000, 0, static_cast<int64_t>(n)));
    }
    double rms(const std::vector<int16_t>& p, int64_t a, int64_t b) const {
        const size_t s = at(a, p.size()), e = std::max(s, at(b, p.size()));
        if (e <= s) return 0.0;
        double sum = 0;
        for (size_t i = s; i < e; ++i) sum += static_cast<double>(p[i]) * p[i];
        return std::sqrt(sum / static_cast<double>(e - s));
    }
    static double amp(float db) { return std::pow(10.0, db / 20.0) * 32768.0; }
    std::vector<std::pair<int64_t, int64_t>> silent(const std::vector<int16_t>& p, int min_ms, float db, int step) const {
        const int64_t L = len_ms(p);
        if (L < min_ms) return {};
        const double th = amp(db);
        std::vector<int64_t> starts;
        const int64_t last = L - min_ms;
        for (int64_t s = 0; s <= last; s += step)
            if (rms(p, s, s + min_ms) <= th) starts.push_back(s);
        if (last % step != 0 && rms(p, last, last + min_ms) <= th) starts.push_back(last);
        if (starts.empty()) return {};
        std::vector<std::pair<int64_t, int64_t>> r;
        int64_t prev = starts[0], cs = prev;
        for (size_t i = 1; i < starts.size(); ++i) {
            const bool cont = starts[i] == prev + step, gap = starts[i] > prev + min_ms;
            if (!cont && gap) r.emplace_back(cs, prev + min_ms), cs = starts[i];
            prev = starts[i];
        }
        r.emplace_back(cs, prev + min_ms);
        return r;
    }
    std::vector<std::pair<int64_t, int64_t>> nonsilent(const std::vector<int16_t>& p, int min_ms, float db, int step) const {
        const auto s = silent(p, min_ms, db, step);
        const int64_t L = len_ms(p);
        if (s.empty()) return {{0, L}};
        if (s.front().first == 0 && s.front().second == L) return {};
        std::vector<std::pair<int64_t, int64_t>> r;
        int64_t pe = 0;
        for (const auto& [a, b] : s) r.emplace_back(pe, a), pe = b;
        if (pe != L) r.emplace_back(pe, L);
        if (!r.empty() && r.front().first == 0 && r.front().second == 0) r.erase(r.begin());
        return r;
    }
    std::vector<int16_t> slice(const std::vector<int16_t>& p, int64_t a, int64_t b) const {
        const size_t s = at(a, p.size()), e = std::max(s, at(b, p.size()));
        return std::vector<int16_t>(p.begin() + static_cast<std::ptrdiff_t>(s), p.begin() + static_cast<std::ptrdiff_t>(e));
    }
    // split_on_silence / remove_mid_silence: the sounds with keep ms of their silence, overlaps halved
    std::vector<int16_t> keep_sounds(const std::vector<int16_t>& p, int min_ms, float db, int keep) const {
        const auto ns = nonsilent(p, min_ms, db, 10);
        if (ns.empty()) return {};
        std::vector<std::pair<int64_t, int64_t>> r;
        for (const auto& [a, b] : ns) r.emplace_back(a - keep, b + keep);
        for (size_t i = 0; i + 1 < r.size(); ++i)
            if (r[i + 1].first < r[i].second) r[i].second = (r[i].second + r[i + 1].first) / 2, r[i + 1].first = r[i].second;
        std::vector<int16_t> out;
        for (const auto& [a, b] : r) {
            const auto part = slice(p, std::max<int64_t>(0, a), std::min(b, len_ms(p)));
            out.insert(out.end(), part.begin(), part.end());
        }
        return out;
    }
    int64_t leading(const std::vector<int16_t>& p, float db, bool strict) const {
        const double th = amp(db);
        int64_t t = 0;
        const int64_t L = len_ms(p);
        while (t < L) {
            const double r = rms(p, t, std::min<int64_t>(t + 10, L));
            if (strict ? r < th : r <= th) t += 10;
            else break;
        }
        return std::min(t, L);
    }
};

// ---------------------------------------------------------------------------------------------------- the model

struct Voice {                                       // a reference: its codes [C][frames] and transcript
    std::vector<int32_t> codes;
    int64_t frames = 0, speech_frames = 0;
    std::string transcript, language;
    float rms = 0.f;
};

int64_t pace_frames(const Voice& v) {
    return v.speech_frames <= 0 ? v.frames : std::max<int64_t>(1, std::min(v.speech_frames, v.frames));
}

}  // namespace

std::string family_of(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return std::string();
    };
    if (g.string_or("general.architecture", "") != "audiocpp") return no("it is not an audio.cpp GGUF file");
    const std::string fam = g.string_or("audiocpp.model_spec.family", "");
    // NeuTTS (speech_neutts.cpp), Chatterbox Turbo (speech_chatterbox.cpp)
    if (fam == "neutts") return is_neutts(g, why) ? fam : std::string();
    if (fam == "chatterbox_turbo") return is_chatterbox(g, why) ? fam : std::string();
    // Libra TTS (speech_libra.cpp)
    if (fam == "libra_tts") return is_libra(g, why) ? fam : std::string();
    // MagpieTTS (speech_magpie.cpp)
    if (fam == "magpie_tts") return is_magpie(g, why) ? fam : std::string();
    // VoxMel (speech_voxmel.cpp)
    if (fam == "voxmel_tts") return is_voxmel(g, why) ? fam : std::string();
    // Qwen3 TTS (speech_qwen3tts.cpp)
    if (fam == "qwen3_tts") return is_qwen3tts(g, why) ? fam : std::string();
    // tiny-voca (speech_tinyvoca.cpp)
    if (fam == "tiny_voca") return is_tinyvoca(g, why) ? fam : std::string();
    // Voxtral TTS (speech_voxtral.cpp)
    if (fam == "voxtral_tts") return is_voxtral_tts(g, why) ? fam : std::string();
    // Higgs Audio v3 TTS (speech_higgs.cpp)
    if (fam == "higgs_audio_tts") return is_higgs_tts(g, why) ? fam : std::string();
    // VoxCPM2 (speech_voxcpm2.cpp)
    if (fam == "voxcpm2") return is_voxcpm2(g, why) ? fam : std::string();
    // Supertonic 3 (speech_supertonic.cpp)
    if (fam == "supertonic") return is_supertonic(g, why) ? fam : std::string();
    // GigaEdge TTS (speech_gigaedge.cpp)
    if (fam == "gigaedge_tts") return is_gigaedge(g, why) ? fam : std::string();
    if (fam != "omnivoice" && fam != "reverb")
        return no("it is not an OmniVoice, Reverb, NeuTTS, Chatterbox Turbo, Libra TTS, MagpieTTS, VoxMel, Qwen3 TTS, tiny-voca, Voxtral TTS, Higgs Audio v3 TTS, VoxCPM2, Supertonic or GigaEdge TTS file");
    for (const char* f : {"config.json", "tokenizer.json", "audio_tokenizer/config.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    const std::vector<char> text = g.file("config.json");
    const json c = json::parse(text.begin(), text.end(), nullptr, false);
    if (!c.is_object() || !c.contains("llm_config")) return no("its config.json is not OmniVoice's");
    try {
        const json& l = c.at("llm_config");
        const bool shape = l.at("hidden_size").get<int>() == 1024 && l.value("head_dim", 128) == 128 &&
                           c.value("num_audio_codebook", 0) == 8 && c.value("audio_vocab_size", 0) == 1025 &&
                           c.value("audio_mask_id", 0) == 1024;
        const int heads = l.at("num_attention_heads").get<int>(), kv = l.at("num_key_value_heads").get<int>();
        const int layers = l.at("num_hidden_layers").get<int>(), ffn = l.at("intermediate_size").get<int>();
        if (!shape || heads > 16 || kv > 8 || heads % kv != 0 || heads / kv != 2 || layers > 28 || ffn > 3072 || ffn % 64)
            return no("its generator (" + std::to_string(layers) + " layers, " + std::to_string(heads) + " / " +
                      std::to_string(kv) + " heads, MLP " + std::to_string(ffn) + ") has no kernel set");
        if (fam == "reverb" && !g.has_file("voices.json")) return no("it has no voices.json");
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not OmniVoice's: ") + e.what());
    }
    return fam;
}

bool uses_npu(const std::string& family) { return family == "omnivoice" || family == "reverb"; }

bool is_model(const fs::path& path, fs::path* file, std::string* why) {
    std::error_code ec;
    fs::path f = path;
    if (fs::is_directory(path, ec)) {
        if (fs::exists(path / ModelFiles::kConfigFile, ec) || fs::exists(path / "bundle.json", ec)) return false;
        int n = 0;
        for (const auto& e : fs::directory_iterator(path, ec))
            if (e.is_regular_file(ec) && e.path().extension() == ".gguf") f = e.path(), ++n;
        if (n != 1) {
            if (why) *why = n == 0 ? "the folder has no GGUF file" : "the folder has more than one GGUF file";
            return false;
        }
    } else if (!fs::is_regular_file(path, ec)) {
        return false;
    }
    char magic[4] = {};
    {
        std::ifstream s(f, std::ios::binary);
        s.read(magic, 4);
        if (!s || std::memcmp(magic, "GGUF", 4) != 0) return false;
    }
    const gguf::File g(f, true);
    if (family_of(g, why).empty()) return false;
    if (file) *file = f;
    return true;
}

// ---------------------------------------------------------------------------------------------------- CPU layers

namespace {

// A GGUF Linear as cpu_text's packed bf16 (panel64), from a float source [out, in] (zero rows / columns past the
// model's own: a padded shape).
struct PackedLinear {
    cpu_text::avector<uint16_t> w;
    cpu_text::Linear L;
    PackedLinear() = default;
    PackedLinear(const std::vector<float>& f, size_t out, size_t in) {
        w.resize(out * in);
        for (size_t o0 = 0; o0 < out; o0 += 64) {
            const size_t width = std::min<size_t>(64, out - o0);
            uint16_t* grp = w.data() + o0 * in;
            for (size_t o = 0; o < width; ++o)
                for (size_t i = 0; i < in; ++i) grp[(i / 2) * width * 2 + o * 2 + i % 2] = cpu_text::to_bf16(f[(o0 + o) * in + i]);
        }
        L.w = w.data();
        L.b = nullptr;
        L.out = out;
        L.in = in;
    }
};

class CpuBackend final : public Backend {
public:
    CpuBackend(const gguf::File& g, const Dims& d)
        : d_(d), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const size_t D = d.dim, hd = d.head_dim, qd = d.heads * hd, kvd = d.kv_heads * hd, F = d.ffn;
        const std::string w = "weights/llm.";
        for (size_t l = 0; l < d.layers; ++l) {
            const std::string p = w + "layers." + std::to_string(l) + ".";
            Layer L;
            L.in = g.floats(p + "input_layernorm.weight", D);
            L.post = g.floats(p + "post_attention_layernorm.weight", D);
            L.qn = g.floats(p + "self_attn.q_norm.weight", hd);
            L.kn = g.floats(p + "self_attn.k_norm.weight", hd);
            std::vector<float> qkv = g.floats(p + "self_attn.q_proj.weight", qd * D);
            const std::vector<float> k = g.floats(p + "self_attn.k_proj.weight", kvd * D), v = g.floats(p + "self_attn.v_proj.weight", kvd * D);
            qkv.insert(qkv.end(), k.begin(), k.end());
            qkv.insert(qkv.end(), v.begin(), v.end());
            L.qkv = PackedLinear(qkv, qd + 2 * kvd, D);
            L.o = PackedLinear(g.floats(p + "self_attn.o_proj.weight", D * qd), D, qd);
            std::vector<float> gu = g.floats(p + "mlp.gate_proj.weight", F * D);
            const std::vector<float> up = g.floats(p + "mlp.up_proj.weight", F * D);
            gu.insert(gu.end(), up.begin(), up.end());
            L.gu = PackedLinear(gu, 2 * F, D);
            L.down = PackedLinear(g.floats(p + "mlp.down_proj.weight", D * F), D, F);
            layers_.push_back(std::move(L));
        }
        norm_ = g.floats(w + "norm.weight", D);
        inv_.resize(hd / 2);
        for (size_t i = 0; i < hd / 2; ++i)
            inv_[i] = static_cast<float>(1.0 / std::pow(d.theta, static_cast<double>(static_cast<float>(2 * i) / static_cast<float>(hd))));
    }

    size_t max_rows() const override { return 0; }
    bool npu() const override { return false; }

    void run(const Pass& p) override {
        using namespace cpu_text;
        const size_t T = p.a + p.b, D = d_.dim, hd = d_.head_dim, H = d_.heads, KV = d_.kv_heads, half = hd / 2;
        const size_t qd = H * hd, kvd = KV * hd, F = d_.ffn, ld = qd + 2 * kvd, ldx = std::max({D, F, qd}) + 32;
        avector<float> x(p.x, p.x + T * D), qkv(T * ld), core(T * qd), gu(T * 2 * F);
        avector<uint16_t> xb(T * ldx);
        // RoPE: fp32 angles of position t
        std::vector<float> cs(T * half), sn(T * half);
        for (size_t t = 0; t < T; ++t)
            for (size_t i = 0; i < half; ++i) {
                const float a = static_cast<float>(t) * inv_[i];
                cs[t * half + i] = std::cos(a);
                sn[t * half + i] = std::sin(a);
            }
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        for (const Layer& L : layers_) {
            rms_norm_bf16(pool_, isa_, x.data(), T, D, L.in.data(), d_.eps, xb.data(), ldx);
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.qkv.L, qkv.data(), ld, false}});
            pool_.run(T, [&](size_t t) {
                for (size_t h = 0; h < H + KV; ++h) {
                    float* v = qkv.data() + t * ld + h * hd;
                    rms_row(v, v, hd, h < H ? L.qn.data() : L.kn.data(), d_.eps);
                    rotate(v, half, 0, half, cs.data() + t * half, sn.data() + t * half);
                }
            });
            attend(p, qkv.data(), ld, core.data(), scale);
            pool_.run(T, [&](size_t t) { bf16_row(isa_, core.data() + t * qd, nullptr, 1.f, xb.data() + t * ldx, qd); });
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.o.L, x.data(), D, true}});
            rms_norm_bf16(pool_, isa_, x.data(), T, D, L.post.data(), d_.eps, xb.data(), ldx);
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.gu.L, gu.data(), 2 * F, false}});
            pool_.run(T, [&](size_t t) {
                float* g = gu.data() + t * 2 * F;
                sigmoid_row(isa_, g, F, true);
                bf16_row(isa_, g, g + F, 1.f, xb.data() + t * ldx, F);
            });
            gemm(pool_, isa_, T, {{xb.data(), ldx, &L.down.L, x.data(), D, true}});
        }
        const std::vector<size_t>& rows = *p.rows;
        pool_.run(rows.size(), [&](size_t i) { rms_row(x.data() + rows[i] * D, p.out + i * D, D, norm_.data(), d_.eps); });
    }

private:
    struct Layer {
        std::vector<float> in, post, qn, kn;
        PackedLinear qkv, o, gu, down;
    };

    // Query i < a sees keys [0, va); query i >= a sees keys [ka, ka + vb), those in [bias_lo, bias_hi) with the bias.
    void attend(const Pass& p, const float* qkv, size_t ld, float* o, float scale) {
        const size_t T = p.a + p.b, hd = d_.head_dim, H = d_.heads, KV = d_.kv_heads, qd = H * hd, group = H / KV;
        pool_.run(H * T, [&](size_t job) {
            const size_t h = job / T, i = job % T, g = h / group;
            const size_t k0 = i < p.a ? 0 : p.ka, k1 = i < p.a ? p.va : p.ka + p.vb;
            thread_local std::vector<float> s;
            s.resize(k1 - k0);
            const float* qi = qkv + i * ld + h * hd;
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = k0; j < k1; ++j) {
                const float* kj = qkv + j * ld + qd + g * hd;
                float dot = 0.f;
                for (size_t e = 0; e < hd; ++e) dot += qi[e] * kj[e];
                float v = dot * scale;
                if (i >= p.a && j >= p.bias_lo && j < p.bias_hi) v += p.bias;
                s[j - k0] = v;
                mx = std::max(mx, v);
            }
            double z = 0;
            for (float& v : s) v = std::exp(v - mx), z += v;
            float acc[256] = {};
            for (size_t j = k0; j < k1; ++j) {
                const float w = s[j - k0];
                const float* vj = qkv + j * ld + qd + d_.kv_heads * hd + g * hd;
                for (size_t e = 0; e < hd; ++e) acc[e] += w * vj[e];
            }
            const float inv = static_cast<float>(1.0 / z);
            for (size_t e = 0; e < hd; ++e) o[i * qd + h * hd + e] = acc[e] * inv;
        });
    }

    Dims d_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    std::vector<Layer> layers_;
    std::vector<float> norm_, inv_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const gguf::File& g, const Dims& d) {
    return std::make_unique<CpuBackend>(g, d);
}

// ---------------------------------------------------------------------------------------------------- Model

struct Model::Impl {
    std::shared_ptr<const gguf::File> g;
    Dims d;
    Info info;
    Options options;
    Tokenize tok;
    std::unique_ptr<NeuTts> neutts;                  // NeuTTS: the whole model (speech_neutts.cpp)
    std::unique_ptr<Backend> npu, cpu;
    std::unique_ptr<higgs::Codec> codec;
    std::vector<float> audio_emb;                    // [codebooks * codes][dim]
    std::vector<float> text_proj;                    // Reverb: [dim][rank]
    PackedLinear head;                               // [codebooks * codes, padded to 16] x dim
    size_t head_n = 0;                               // the logits' row stride: codebooks * codes rounded up to 16
    cpu_text::Pool pool{std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))};
    cpu_text::Isa isa = cpu_text::best_isa();
    std::map<std::string, Voice> presets;            // Reverb
    Voice clone;                                     // the last cloned reference
    std::vector<float> clone_audio;
    int clone_rate = 0;
    std::string clone_key;
    // live (speech_stream.hpp)
    static constexpr Pauses kPauses{0.55, 0.3, 0.55};
    static constexpr double kReverbFirst = 80;       // code points: a longer first sentence is cut at a clause break
    LiveRate live_rate{1.4};

    // ---- the generator's inputs and outputs

    void text_row(int32_t id, float* out) const {
        if (id < 0 || static_cast<size_t>(id) >= d.vocab) throw std::runtime_error("speech: a text token is past the vocabulary");
        const bool fact = d.rank > 0;
        const gguf::Tensor& e = g->tensor(fact ? "weights/llm.embed_tokens.table.weight" : "weights/llm.embed_tokens.weight");
        const size_t width = fact ? d.rank : d.dim;
        std::vector<float> row(width);
        const uint8_t* src = g->data(e);
        if (e.type == gguf::kF16 || e.type == gguf::kBF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(src) + static_cast<size_t>(id) * width;
            for (size_t c = 0; c < width; ++c) row[c] = e.type == gguf::kF16 ? gguf::half_to_float(p[c]) : gguf::bf16_to_float(p[c]);
        } else if (e.type == gguf::kF32) {
            std::memcpy(row.data(), reinterpret_cast<const float*>(src) + static_cast<size_t>(id) * width, width * 4);
        } else {
            throw std::runtime_error("speech: the text embedding is of type " + e.type_name);
        }
        if (!fact) {
            std::memcpy(out, row.data(), width * 4);
            return;
        }
        for (size_t o = 0; o < d.dim; ++o) {
            const float* w = text_proj.data() + o * d.rank;
            float s = 0.f;
            for (size_t c = 0; c < d.rank; ++c) s += w[c] * row[c];
            out[o] = s;
        }
    }

    // the sum of the codebooks' embeddings of a frame: ids[c] (codes, or the mask id)
    void audio_row(const int32_t* ids, size_t stride, float* out) const {
        std::fill(out, out + d.dim, 0.f);
        for (size_t c = 0; c < d.codebooks; ++c) {
            const int32_t id = ids[c * stride];
            const float* e = audio_emb.data() + (c * d.codes + static_cast<size_t>(id)) * d.dim;
            for (size_t i = 0; i < d.dim; ++i) out[i] += e[i];
        }
    }

    // logits [rows][head_n] (codebook c's at c * codes) of the final hidden states h [rows][dim]
    void logits(const float* h, size_t rows, std::vector<float>& out) {
        const size_t D = d.dim, N = head_n;
        cpu_text::avector<uint16_t> xb(rows * D);
        pool.run(rows, [&](size_t r) { cpu_text::bf16_row(isa, h + r * D, nullptr, 1.f, xb.data() + r * D, D); });
        out.assign(rows * N, 0.f);
        cpu_text::gemm(pool, isa, rows, {{xb.data(), D, &head.L, out.data(), N, false}});
    }

    Backend& backend(size_t rows, bool need_bias) {
        if (npu && !need_bias && (npu->max_rows() == 0 || rows <= npu->max_rows())) return *npu;
        if (!cpu) cpu = make_cpu_backend(*g, d);
        return *cpu;
    }

    // ---- references

    void ensure_encoder() {
        if (!codec->has_encoder()) codec->load_encoder(*g);
    }

    Voice omni_reference(const Request& r) {
        const int sr = static_cast<int>(codec->config().sample_rate), hop = static_cast<int>(codec->config().hop);
        std::vector<float> mono = audio::resample_hann(r.voice_audio, r.voice_rate, sr);
        double sum = 0;
        for (float v : mono) sum += static_cast<double>(v) * v;
        Voice v;
        v.rms = mono.empty() ? 0.f : static_cast<float>(std::sqrt(sum / static_cast<double>(mono.size())));
        if (v.rms > 0.f && v.rms < 0.1f)
            for (float& x : mono) x *= 0.1f / v.rms;
        // preprocess: the silences inside shortened to 200 ms, the edges trimmed to 100 / 200 ms (-50 dBFS)
        Silence s(sr);
        auto pcm = to_pcm16(mono, false);
        pcm = s.keep_sounds(pcm, 200, -50.f, 200);
        {
            const int64_t lead = s.leading(pcm, -50.f, false);
            pcm = s.slice(pcm, std::max<int64_t>(0, lead - 100), s.len_ms(pcm));
            std::reverse(pcm.begin(), pcm.end());
            const int64_t trail = s.leading(pcm, -50.f, false);
            pcm = s.slice(pcm, std::max<int64_t>(0, trail - 200), s.len_ms(pcm));
            std::reverse(pcm.begin(), pcm.end());
        }
        if (pcm.empty()) throw std::invalid_argument("the reference voice is silent");
        mono = from_pcm16(pcm);
        mono.resize(mono.size() / static_cast<size_t>(hop) * static_cast<size_t>(hop));
        if (mono.empty()) throw std::invalid_argument("the reference voice is shorter than a codec frame");
        ensure_encoder();
        size_t frames = 0;
        const std::vector<int32_t> fc = codec->encode(mono, &frames);
        v.frames = static_cast<int64_t>(frames);
        v.codes.assign(d.codebooks * frames, 0);
        for (size_t c = 0; c < d.codebooks; ++c)
            for (size_t f = 0; f < frames; ++f) v.codes[c * frames + f] = fc[f * d.codebooks + c];
        v.transcript = r.reference_text;
        if (options.low_memory) codec->release_encoder();
        return v;
    }

    Voice reverb_reference(const Request& r, const std::string& language) {
        const int sr = static_cast<int>(codec->config().sample_rate);
        const size_t hop = codec->config().hop;
        std::vector<float> mono = audio::resample_kaiser(r.voice_audio, r.voice_rate, sr);
        // raise_quiet: under -40 dBFS RMS raised to -20, the peak kept under 0.99
        double sum = 0;
        float peak = 0.f;
        for (float x : mono) sum += static_cast<double>(x) * x, peak = std::max(peak, std::fabs(x));
        const double rms = mono.empty() ? 0.0 : static_cast<double>(static_cast<float>(std::sqrt(sum / static_cast<double>(mono.size()))));
        if (rms > 0.0 && 20.0 * std::log10(rms) < -40.0) {
            const double gain = std::min(std::pow(10.0, -1.0) / rms, 0.99 / peak);
            for (float& x : mono) x = static_cast<float>(x * gain);
        }
        if (mono.size() % hop) mono.resize(mono.size() + hop - mono.size() % hop, 0.f);
        const double secs = static_cast<double>(mono.size()) / sr;
        if (secs < 1.0 || secs > 30.0) throw std::invalid_argument("Reverb's reference voice must be 1 to 30 s long (3 to 10 s of clean speech works best)");
        ensure_encoder();
        size_t frames = 0;
        const std::vector<int32_t> fc = codec->encode(mono, &frames);
        Voice v;
        v.frames = static_cast<int64_t>(frames);
        v.codes.assign(d.codebooks * frames, 0);
        for (size_t c = 0; c < d.codebooks; ++c)
            for (size_t f = 0; f < frames; ++f) v.codes[c * frames + f] = fc[f * d.codebooks + c];
        v.transcript = reverb_prepare(r.reference_text);
        v.language = language;
        v.speech_frames = round_half_even(reverb_speech_length(mono, sr) * 25.0);
        if (options.low_memory) codec->release_encoder();
        return v;
    }

    static double reverb_speech_length(const std::vector<float>& audio, int sr) {
        const size_t win = static_cast<size_t>(sr / 100), count = audio.size() / win;
        const double secs = static_cast<double>(audio.size()) / sr;
        if (count == 0) return secs;
        double sum = 0;
        for (size_t i = 0; i < count * win; ++i) sum += static_cast<double>(audio[i]) * audio[i];
        const double sc = 0.1 / std::max(std::sqrt(sum / static_cast<double>(count * win)), 1e-8);
        std::vector<int64_t> loud;
        for (size_t w = 0; w < count; ++w) {
            double s = 0;
            for (size_t i = 0; i < win; ++i) {
                const double v = audio[w * win + i] * sc;
                s += v * v;
            }
            if (20.0 * std::log10(std::sqrt(s / static_cast<double>(win)) + 1e-10) >= -50.0) loud.push_back(static_cast<int64_t>(w));
        }
        if (loud.empty()) return secs;
        int64_t kept = static_cast<int64_t>(loud.size());
        for (size_t i = 1; i < loud.size(); ++i) kept += std::min<int64_t>(loud[i] - loud[i - 1] - 1, 50);
        const int64_t edges = std::min<int64_t>(loud.front(), 10) + std::min<int64_t>(static_cast<int64_t>(count) - 1 - loud.back(), 20);
        return static_cast<double>(kept + edges) / 100.0;
    }

    // the clone of a request's voice audio, kept while the same audio and transcript come again
    const Voice& clone_of(const Request& r, const std::string& language, const Progress& progress) {
        const std::string key = r.reference_text + "\x1f" + language + "\x1f" + std::to_string(r.voice_rate);
        if (!clone_key.empty() && key == clone_key && r.voice_rate == clone_rate && r.voice_audio == clone_audio) return clone;
        if (progress && !progress("encode", 0, 1)) throw Cancelled();
        const auto t0 = Clock::now();
        clone = d.model == "reverb" ? reverb_reference(r, language) : omni_reference(r);
        clone_audio = r.voice_audio;
        clone_rate = r.voice_rate;
        clone_key = key;
        if (timing()) std::fprintf(stderr, "  timing speech: reference encoded, %lld frames, %.2f s\n", static_cast<long long>(clone.frames), since(t0));
        if (progress && !progress("encode", 1, 1)) throw Cancelled();
        return clone;
    }

    // ---- OmniVoice

    struct OmniPrompt {
        std::vector<int32_t> style, text;
        const Voice* ref = nullptr;
        int64_t target = 0;
    };

    OmniPrompt omni_prompt(const std::string& text, const std::string& language, const std::string& instruct,
                           const Voice* ref, float speed, float duration) {
        OmniPrompt p;
        p.ref = ref;
        std::string ref_text = ref ? trim(ref->transcript) : std::string();
        if (ref && ref_text.empty())
            throw std::invalid_argument("OmniVoice's voice cloning needs the reference's transcript (reference text)");
        if (ref) ref_text = omni_add_punctuation(ref_text);
        const std::string ins = trim(instruct).empty() ? std::string() : omni_instruct(trim(instruct), has_cjk(text));
        p.target = omni_frames(text, ref_text, ref ? ref->frames : 0, speed, language);
        if (duration > 0.f) p.target = std::max<int64_t>(1, std::llround(static_cast<double>(duration) * 25.0));
        std::string style = ref ? "<|denoise|>" : "";
        style += "<|lang_start|>" + (language.empty() ? std::string("None") : language) + "<|lang_end|>";
        style += "<|instruct_start|>" + (ins.empty() ? std::string("None") : ins) + "<|instruct_end|>";
        p.style = tok(nfc(style));
        p.text = omni_encode_tags([&](const std::string& s) { return tok(nfc(s)); },
                                  "<|text_start|>" + omni_combine(text, ref_text) + "<|text_end|>");
        return p;
    }

    // generator.cpp's generate_items for one request: codes [C][T]
    std::vector<int32_t> omni_generate(const OmniPrompt& p, int steps, float guidance, uint32_t seed,
                                       const Progress& progress, int& pass, int passes) {
        const size_t C = d.codebooks, V = d.codes, D = d.dim;
        const int32_t mask = d.mask_id;
        const size_t S = p.style.size(), X = p.text.size(), R = p.ref ? static_cast<size_t>(p.ref->frames) : 0;
        const size_t T = static_cast<size_t>(p.target), Tc = S + X + R + T, rows = Tc + T;
        Backend& be = backend(rows, false);
        // the schedule: t_shift 0.1 over the steps, the last takes the rest
        std::vector<int64_t> sched(static_cast<size_t>(steps));
        {
            const double ts = 0.1;
            std::vector<double> t(static_cast<size_t>(steps) + 1);
            for (int i = 0; i <= steps; ++i) {
                const double u = static_cast<double>(i) / steps;
                t[static_cast<size_t>(i)] = ts * u / (1.0 + (ts - 1.0) * u);
            }
            int64_t rem = static_cast<int64_t>(C * T);
            for (int s = 0; s < steps; ++s) {
                const int64_t n = s == steps - 1 ? rem : std::min<int64_t>(static_cast<int64_t>(std::ceil(static_cast<double>(C * T) *
                                                                         (t[static_cast<size_t>(s) + 1] - t[static_cast<size_t>(s)]))), rem);
                sched[static_cast<size_t>(s)] = n;
                rem -= n;
            }
        }
        std::vector<int32_t> accepted(C * T, mask);
        std::vector<size_t> active(C * T);
        std::iota(active.begin(), active.end(), 0);
        // the prompt's rows are the same every step
        std::vector<float> x(rows * D);
        for (size_t i = 0; i < S; ++i) text_row(p.style[i], x.data() + i * D);
        for (size_t i = 0; i < X; ++i) text_row(p.text[i], x.data() + (S + i) * D);
        for (size_t f = 0; f < R; ++f) audio_row(p.ref->codes.data() + f, R, x.data() + (S + X + f) * D);
        std::mt19937 rng(seed);
        static std::uniform_real_distribution<float> unif(1.0e-6f, 1.0f - 1.0e-6f);
        const auto gumbel = [&](float logit, float temp) {
            const float u = unif(rng);
            return logit / temp + -std::log(-std::log(u + 1.0e-10f) + 1.0e-10f);
        };
        const float layer_penalty = 5.f, pos_temp = 5.f;
        std::vector<float> hid, lg;
        for (int step = 0; step < steps; ++step) {
            const int64_t fill = active.empty() ? 0 : sched[static_cast<size_t>(step)];
            if (fill <= 0) continue;
            if (progress && !progress("step", pass, passes)) throw Cancelled();
            const auto t0 = Clock::now();
            for (size_t f = 0; f < T; ++f) {
                audio_row(accepted.data() + f, T, x.data() + (S + X + R + f) * D);
                std::memcpy(x.data() + (Tc + f) * D, x.data() + (S + X + R + f) * D, D * 4);
            }
            // the frames with a slot still masked: their conditional and unconditional rows
            std::vector<char> need(T, 0);
            for (size_t i : active) need[i % T] = 1;
            std::vector<size_t> frames, out_rows;
            for (size_t f = 0; f < T; ++f)
                if (need[f]) frames.push_back(f);
            for (size_t f : frames) out_rows.push_back(S + X + R + f);
            for (size_t f : frames) out_rows.push_back(Tc + f);
            hid.assign(out_rows.size() * D, 0.f);
            Pass ps;
            ps.x = x.data();
            ps.a = Tc;
            ps.b = T;
            ps.va = Tc;
            ps.ka = Tc;
            ps.vb = T;
            ps.rows = &out_rows;
            ps.out = hid.data();
            be.run(ps);
            const double t_pass = since(t0);
            logits(hid.data(), out_rows.size(), lg);
            const size_t n_f = frames.size(), N = head_n;
            {
                // every step's inputs and outputs, and the layout: S X R T Tc and the rows asked for
                const std::string st = std::to_string(step);
                dump("omni_x_" + st + ".bin", x.data(), x.size() * 4);
                dump("omni_logits_" + st + ".bin", lg.data(), lg.size() * 4);
                std::vector<int64_t> meta = {static_cast<int64_t>(S), static_cast<int64_t>(X), static_cast<int64_t>(R),
                                             static_cast<int64_t>(T), static_cast<int64_t>(Tc), static_cast<int64_t>(head_n)};
                for (size_t r : out_rows) meta.push_back(static_cast<int64_t>(r));
                dump("omni_meta_" + st + ".bin", meta.data(), meta.size() * 8);
            }
            std::vector<size_t> where(T, 0);
            for (size_t i = 0; i < n_f; ++i) where[frames[i]] = i;
            struct Cand {
                float score;
                int32_t token;
                size_t index;
            };
            std::vector<Cand> cands(active.size());
            pool.run(active.size(), [&](size_t s) {
                const size_t idx = active[s], c = idx / T, f = idx % T, r = where[f];
                const float* lc = lg.data() + r * N + c * V;
                const float* lu = lg.data() + (n_f + r) * N + c * V;
                float mx = -std::numeric_limits<float>::infinity(), best = mx;
                int32_t bi = -1;
                thread_local std::vector<float> comb;
                comb.resize(V);
                for (size_t k = 0; k < V; ++k) {
                    comb[k] = lc[k] + guidance * (lc[k] - lu[k]);
                    mx = std::max(mx, comb[k]);
                    if (static_cast<int32_t>(k) != mask && comb[k] > best) best = comb[k], bi = static_cast<int32_t>(k);
                }
                double z = 0;
                for (size_t k = 0; k < V; ++k) z += std::exp(static_cast<double>(comb[k] - mx));
                cands[s] = {best - (mx + static_cast<float>(std::log(z))) - static_cast<float>(c) * layer_penalty, bi, idx};
            });
            for (auto& cd : cands) cd.score = gumbel(cd.score, pos_temp);
            const auto order = [](const Cand& l, const Cand& r) { return l.score != r.score ? l.score > r.score : l.index < r.index; };
            const size_t take = std::min(static_cast<size_t>(fill), cands.size());
            std::nth_element(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take), cands.end(), order);
            for (size_t i = 0; i < take; ++i) accepted[cands[i].index] = cands[i].token;
            active.erase(std::remove_if(active.begin(), active.end(), [&](size_t i) { return accepted[i] != mask; }), active.end());
            if (timing())
                std::fprintf(stderr, "  timing speech: step %d, %zu rows on the %s: pass %.3f s, total %.3f s\n", step, rows,
                             be.npu() ? "NPU" : "CPU", t_pass, since(t0));
            ++pass;
        }
        return accepted;
    }

    std::vector<float> decode(const std::vector<int32_t>& codes, size_t frames) {
        std::vector<int32_t> fc(frames * d.codebooks);
        for (size_t c = 0; c < d.codebooks; ++c)
            for (size_t f = 0; f < frames; ++f) fc[f * d.codebooks + c] = codes[c * frames + f];
        return codec->decode(fc, frames);
    }

    static void cross_fade(std::vector<float>& merged, const std::vector<float>& chunk, int sr) {
        if (merged.empty()) {
            merged = chunk;
            return;
        }
        const size_t fade = static_cast<size_t>(0.3f * static_cast<float>(sr)) / 3;
        const auto w = [](size_t i, size_t n, float a, float b) {
            return n <= 1 ? a : a + (b - a) * static_cast<float>(i) / static_cast<float>(n - 1);
        };
        const size_t fo = std::min(fade, merged.size());
        for (size_t i = 0; i < fo; ++i) merged[merged.size() - fo + i] *= w(i, fo, 1.f, 0.f);
        merged.insert(merged.end(), fade, 0.f);
        const size_t start = merged.size();
        merged.insert(merged.end(), chunk.begin(), chunk.end());
        const size_t fi = std::min(fade, chunk.size());
        for (size_t i = 0; i < fi; ++i) merged[start + i] *= w(i, fi, 0.f, 1.f);
    }

    // The silence in decoded speech: at most 1 s inside, 0.1 s at each end (-50 dBFS)
    static std::vector<float> omni_trim(const std::vector<float>& mono, int sr) {
        Silence s(sr);
        auto pcm = to_pcm16(mono, true);
        pcm = s.keep_sounds(pcm, 500, -50.f, 500);
        const int64_t L = s.len_ms(pcm);
        const int64_t a = std::max<int64_t>(0, s.leading(pcm, -50.f, true) - 100);
        std::vector<int16_t> rev(pcm.rbegin(), pcm.rend());
        const int64_t t = std::max<int64_t>(0, s.leading(rev, -50.f, true) - 100);
        return from_pcm16(s.slice(pcm, a, std::max(a, L - t)));
    }

    // What decoded speech is multiplied with: back to the level of a reference that was raised, a peak of 0.5 without one
    static float omni_gain(const std::vector<float>& mono, const Voice* ref) {
        if (ref) return ref->rms < 0.1f && ref->rms > 0.f ? ref->rms / 0.1f : 1.f;
        float peak = 0.f;
        for (float v : mono) peak = std::max(peak, std::fabs(v));
        return peak > 1e-6f ? 0.5f / peak : 1.f;
    }

    std::vector<float> omni_finalize(std::vector<float> mono, const Voice* ref, int sr) {
        mono = omni_trim(mono, sr);
        const float gain = omni_gain(mono, ref);
        for (float& v : mono) v *= gain;
        const size_t k = std::min(static_cast<size_t>(0.1f * static_cast<float>(sr)), mono.size() / 2);
        for (size_t i = 0; i < k; ++i) {
            mono[i] *= k == 1 ? 0.f : static_cast<float>(i) / static_cast<float>(k - 1);
            mono[mono.size() - k + i] *= k == 1 ? 1.f : 1.f - static_cast<float>(i) / static_cast<float>(k - 1);
        }
        const size_t pad = static_cast<size_t>(0.1f * static_cast<float>(sr));
        mono.insert(mono.begin(), pad, 0.f);
        mono.insert(mono.end(), pad, 0.f);
        return mono;
    }

    struct OmniPlan {
        std::string language, text;
        const Voice* ref = nullptr;
        std::vector<tc::Piece> pieces;               // empty: one generation of `target` frames; live, the sentences
        int64_t target = 0;
        float speed = 1.f;
    };

    OmniPlan omni_plan(const Request& r, const Voice* ref) {
        OmniPlan pl;
        pl.text = trim(r.text);
        if (pl.text.empty()) throw std::invalid_argument("the text is empty");
        pl.language = omni_language(r.language);
        pl.ref = ref;
        pl.speed = r.speed > 0.f ? r.speed : 1.f;
        const OmniPrompt p = omni_prompt(pl.text, pl.language, r.instruction, ref, pl.speed, r.duration);
        pl.target = p.target;
        if (p.target > 30 * 25 || r.on_audio) {
            const double per_char = static_cast<double>(p.target) / static_cast<double>(std::max<size_t>(1, utf32(pl.text).size()));
            const int64_t chunk = std::max<int64_t>(1, static_cast<int64_t>(15.0 * 25.0 / per_char));
            pl.pieces = r.on_audio ? tc::live_pieces(pl.text, chunk, tc::Mode::TagAware) : tc::whole_pieces(omni_chunks(pl.text, chunk, 3));
            if (r.duration > 0.f) {
                const int64_t full = omni_frames(pl.text, ref ? omni_add_punctuation(trim(ref->transcript)) : std::string(),
                                                 ref ? ref->frames : 0, 1.f, pl.language);
                pl.speed = static_cast<float>(full) / static_cast<float>(std::max<int64_t>(1, std::llround(r.duration * 25.0)));
            }
        }
        return pl;
    }

    // The prompt of the plan's piece i. Without a reference the pieces before it (first) are the voice.
    OmniPrompt omni_piece(const Request& r, const OmniPlan& pl, size_t i, const Voice& first) {
        const std::string& text = pl.pieces[i].text;
        OmniPrompt p = omni_prompt(text, pl.language, r.instruction, pl.ref ? pl.ref : i > 0 ? &first : nullptr, pl.speed, 0.f);
        // a sentence is too short to tell the pace of the next
        if (r.on_audio && !pl.ref) p.target = omni_frames(text, "", 0, pl.speed, pl.language);
        return p;
    }

    // A piece and its codes [codebooks][frames] after those that are the voice of the next ones
    void omni_voice(Voice& first, const std::string& text, const std::vector<int32_t>& codes, int64_t frames) const {
        std::vector<int32_t> all;
        const auto add = [&all](const std::vector<int32_t>& from, size_t c, int64_t n) {
            const auto row = from.begin() + static_cast<std::ptrdiff_t>(c) * static_cast<std::ptrdiff_t>(n);
            all.insert(all.end(), row, row + static_cast<std::ptrdiff_t>(n));
        };
        for (size_t c = 0; c < d.codebooks; ++c) {
            add(first.codes, c, first.frames);
            add(codes, c, frames);
        }
        if (first.frames > 0) first.transcript += tc::space_after(first.transcript);
        first.transcript += text;
        first.codes = std::move(all);
        first.frames += frames;
    }

    std::vector<float> omni_run(const Request& r, const Progress& report) {
        const int sr = static_cast<int>(codec->config().sample_rate);
        const Voice* ref = !r.voice_audio.empty() ? &clone_of(r, "", report) : nullptr;
        const auto t_plan = Clock::now();
        const OmniPlan pl = omni_plan(r, ref);
        const int steps = r.steps > 0 ? r.steps : 32;
        const float guidance = r.guidance >= 0.f ? r.guidance : 2.f;
        const uint32_t seed = static_cast<uint32_t>(r.seed);
        std::vector<float> audio;
        const auto t0 = Clock::now();
        double t_decode = 0;
        int pass = 0;
        if (timing()) std::fprintf(stderr, "  timing speech: plan %.3f s\n", since(t_plan));
        Output out(r, sr, live_rate);
        const Progress progress = out.following(report);
        if (out.live()) out.sentences(pl.pieces, pl.speed);
        float gain = 1.f;                            // live
        if (pl.pieces.empty()) {
            const OmniPrompt p = omni_prompt(pl.text, pl.language, r.instruction, ref, pl.speed, r.duration);
            const auto tg = Clock::now();
            const auto codes = omni_generate(p, steps, guidance, seed, progress, pass, steps);
            if (timing()) std::fprintf(stderr, "  timing speech: prompt and generate %.3f s\n", since(tg));
            if (progress && !progress("decode", 0, 1)) throw Cancelled();
            const auto td = Clock::now();
            audio = decode(codes, static_cast<size_t>(p.target));
            t_decode += since(td);
        } else {
            Voice first;
            const int passes = steps * static_cast<int>(pl.pieces.size());
            for (size_t i = 0; i < pl.pieces.size(); ++i) {
                out.begin(false);
                const OmniPrompt p = omni_piece(r, pl, i, first);
                const auto codes = omni_generate(p, steps, guidance, seed, progress, pass, passes);
                // the voice of the next ones; live, sentences until there are 3 s of it
                if (!ref && (i == 0 || (out.live() && first.frames < 3 * 25))) omni_voice(first, pl.pieces[i].text, codes, p.target);
                if (progress && !progress("decode", static_cast<int>(i), static_cast<int>(pl.pieces.size()))) throw Cancelled();
                const auto td = Clock::now();
                std::vector<float> a = decode(codes, static_cast<size_t>(p.target));
                if (out.live()) {
                    // the first sentence sets the level (a louder one after it stays under a peak of 0.9)
                    a = omni_trim(a, sr);
                    if (i == 0) gain = omni_gain(a, ref);
                    const float g = ref ? gain : std::min(gain, 1.8f * omni_gain(a, nullptr));
                    for (float& v : a) v *= g;
                    out.add(a);
                    out.end(kPauses.after(pl.pieces[i].after));
                } else {
                    cross_fade(audio, a, sr);
                }
                t_decode += since(td);
            }
        }
        const auto tf = Clock::now();
        audio = out.live() ? out.take() : omni_finalize(std::move(audio), ref, sr);
        if (timing())
            std::fprintf(stderr, "  timing speech: %.2f s of speech in %.2f s (decode %.2f s, finalize %.2f s)\n",
                         audio.size() / static_cast<double>(sr), since(t0), t_decode, since(tf));
        return audio;
    }

    size_t omni_bound(const Request& r) {
        // the reference's frames at most: its samples at 24 kHz over the hop
        Voice probe;
        const Voice* ref = nullptr;
        if (!r.voice_audio.empty()) {
            if (trim(r.reference_text).empty())
                throw std::invalid_argument("OmniVoice's voice cloning needs the reference's transcript (reference text)");
            probe.transcript = r.reference_text;
            probe.frames = static_cast<int64_t>(static_cast<double>(r.voice_audio.size()) * 24000.0 / std::max(1, r.voice_rate) / 960.0) + 1;
            ref = &probe;
        }
        const OmniPlan pl = omni_plan(r, ref);
        int64_t frames = pl.target + 60;
        if (!pl.pieces.empty()) {
            // the pieces' prompts as omni_run makes them (the first piece the voice of the rest without a reference)
            frames = 0;
            Voice first;
            for (size_t i = 0; i < pl.pieces.size(); ++i) {
                const OmniPrompt p = omni_piece(r, pl, i, first);
                if (!ref && i == 0) first.frames = p.target, first.transcript = pl.pieces[0].text;
                frames += p.target + 60;
            }
            frames += static_cast<int64_t>(pl.pieces.size()) * 10;     // the gaps (0.1 s each, rounded up)
        }
        const int sr = static_cast<int>(codec->config().sample_rate);
        return static_cast<size_t>(frames) * codec->config().hop + static_cast<size_t>(0.2 * sr) + 4800 +
               (r.on_audio ? Output::pauses_bound(pl.pieces.size(), sr) : 0);
    }

    // ---- Reverb

    const Voice& reverb_voice(const Request& r, std::string& language, const Progress& progress) {
        if (!language.empty() && std::find(std::begin(kReverbLanguages), std::end(kReverbLanguages), language) == std::end(kReverbLanguages))
            throw std::invalid_argument("Reverb speaks de, en, es, fr, it, pl and pt, not '" + language + "'");
        if (!r.voice_audio.empty()) {
            if (trim(r.reference_text).empty())
                throw std::invalid_argument("Reverb's voice cloning needs the reference's exact transcript (reference text)");
            return clone_of(r, language.empty() ? std::string("en") : language, progress);
        }
        const std::string name = r.voice.empty() ? info.default_voice : r.voice;
        const auto it = presets.find(name);
        if (it == presets.end()) throw std::invalid_argument("Reverb has no voice '" + name + "' (sf_speech_info lists them)");
        return it->second;
    }

    struct ReverbPiece {
        std::string text;
        int64_t frames = 0;
        tc::Break after = tc::Break::End;            // live
    };

    std::vector<ReverbPiece> reverb_pieces(const Request& r, const Voice& v) {
        const std::string words = reverb_prepare(r.text);
        if (words.empty()) throw std::invalid_argument("the text is empty");
        const float speed = r.speed > 0.f ? r.speed : 1.f;
        const int64_t rf = pace_frames(v);
        const auto frames = [&](const std::string& part, double pace) {
            return std::max<int64_t>(1, round_half_even(static_cast<double>(reverb_frames(part, v.transcript, rf)) / pace));
        };
        std::vector<ReverbPiece> out;
        if (r.on_audio) {
            // the sentences, each at most about 20 s; a duration asked for is shared out
            int64_t total = 0;
            for (const auto& p : tc::live_pieces(r.text, 300, tc::Mode::Default, kReverbFirst))
                if (std::string part = reverb_prepare(p.text); !part.empty()) {
                    const int64_t n = frames(part, speed);
                    out.push_back({std::move(part), n, p.after});
                    total += n;
                }
            if (r.duration > 0.f)
                for (auto& p : out) p.frames = std::max<int64_t>(1, round_half_even(r.duration * 25.0 * static_cast<double>(p.frames) / static_cast<double>(total)));
        } else if (r.duration > 0.f) {
            out.push_back({words, std::max<int64_t>(1, round_half_even(r.duration * 25.0))});
        } else {
            for (auto& part : reverb_split(words, v.transcript, rf)) {
                const int64_t n = frames(part, speed);
                out.push_back({std::move(part), n});
            }
        }
        return out;
    }

    // generator.cpp's generate: codes [C][F]
    std::vector<int32_t> reverb_generate(const std::vector<int32_t>& ids, const Voice& v, int64_t F_, uint32_t seed, int steps,
                                         const Progress& progress, int& pass, int passes) {
        const size_t C = d.codebooks, V = d.codes, D = d.dim, K = static_cast<size_t>(d.mask_id);
        const size_t X = ids.size(), R = static_cast<size_t>(v.frames), P = X + R, F = static_cast<size_t>(F_);
        const size_t rows = P + F;
        const float remask_ratio = 0.25f, t_shift = 0.1f, codebook_penalty = 5.f, pos_temp = 5.f, polish_bias = 1.f,
                    polish_guidance = 0.5f;
        std::vector<float> x(rows * D);
        for (size_t i = 0; i < X; ++i) text_row(ids[i], x.data() + i * D);
        for (size_t f = 0; f < R; ++f) audio_row(v.codes.data() + f, R, x.data() + (X + f) * D);
        std::vector<int32_t> tokens(C * F, d.mask_id);
        std::vector<size_t> out_rows(F);
        for (size_t f = 0; f < F; ++f) out_rows[f] = P + f;
        std::vector<float> hid(F * D), lg;
        const auto run_pass = [&](bool polish) {
            if (progress && !progress("step", pass, passes)) throw Cancelled();
            const auto t0 = Clock::now();
            for (size_t f = 0; f < F; ++f) audio_row(tokens.data() + f, F, x.data() + (P + f) * D);
            Pass ps;
            ps.x = x.data();
            ps.a = P;
            ps.b = F;
            ps.va = P;
            ps.ka = 0;
            ps.vb = P + F;
            if (polish) ps.bias = polish_bias, ps.bias_lo = P - R, ps.bias_hi = P;
            ps.rows = &out_rows;
            ps.out = hid.data();
            Backend& be = backend(rows, polish && R > 0);
            be.run(ps);
            logits(hid.data(), F, lg);
            {
                const std::string st = std::to_string(pass);
                dump("reverb_x_" + st + ".bin", x.data(), x.size() * 4);
                dump("reverb_logits_" + st + ".bin", lg.data(), lg.size() * 4);
                std::vector<int64_t> meta = {static_cast<int64_t>(X), static_cast<int64_t>(R), static_cast<int64_t>(F),
                                             static_cast<int64_t>(polish), static_cast<int64_t>(head_n)};
                dump("reverb_meta_" + st + ".bin", meta.data(), meta.size() * 8);
            }
            if (timing())
                std::fprintf(stderr, "  timing speech: pass %d (%s), %zu rows on the %s: %.3f s\n", pass, polish ? "polish" : "main",
                             rows, be.npu() ? "NPU" : "CPU", since(t0));
            ++pass;
        };
        std::vector<float> lp;
        const auto log_probs = [&](size_t first, size_t count) {
            lp.assign(count * F * K, 0.f);
            pool.run(count * F, [&](size_t s) {
                const size_t c = s / F, f = s % F;
                const float* row = lg.data() + f * head_n + (first + c) * V;
                float peak = -std::numeric_limits<float>::infinity();
                for (size_t i = 0; i < V; ++i) peak = std::max(peak, row[i]);
                double sum = 0;
                for (size_t i = 0; i < V; ++i) sum += std::exp(static_cast<double>(row[i] - peak));
                const float lse = peak + static_cast<float>(std::log(sum));
                for (size_t i = 0; i < K; ++i) lp[s * K + i] = row[i] - lse;
            });
        };
        const auto argmax = [&](const float* row) {
            int32_t best = 0;
            for (int32_t i = 1; i < static_cast<int32_t>(K); ++i)
                if (row[i] > row[best]) best = i;
            return best;
        };
        const auto ranks = [](const std::vector<float>& sc, bool desc) {
            std::vector<int64_t> order(sc.size());
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(), [&](int64_t l, int64_t r) {
                return desc ? sc[static_cast<size_t>(l)] > sc[static_cast<size_t>(r)] : sc[static_cast<size_t>(l)] < sc[static_cast<size_t>(r)];
            });
            std::vector<int64_t> out(sc.size());
            for (size_t i = 0; i < order.size(); ++i) out[static_cast<size_t>(order[i])] = static_cast<int64_t>(i);
            return out;
        };
        std::mt19937 rng(seed);
        const auto uniform = [&]() { return static_cast<float>(static_cast<double>(rng() & ((1u << 24) - 1)) * std::ldexp(1.0, -24)); };
        // the commit schedule: linspace(0, 1, steps + 1) in float32 warped by t_shift, as upstream's tensors round it
        std::vector<double> t(static_cast<size_t>(steps) + 1);
        {
            const int64_t n = steps + 1;
            const float step = 1.0f / static_cast<float>(n - 1), one_minus = static_cast<float>(1.0 - static_cast<double>(t_shift));
            for (int64_t i = 0; i < n; ++i) {
                volatile float prod = step * static_cast<float>(i < n / 2 ? i : n - i - 1);
                const float tt = i < n / 2 ? prod : 1.0f - prod;
                volatile float ps = one_minus * tt;
                t[static_cast<size_t>(i)] = static_cast<double>((t_shift * tt) / (1.0f - ps));
            }
        }
        const size_t slots = 2 * F;
        std::vector<float> conf(slots), score(slots), likely(slots);
        std::vector<int32_t> pred(slots);
        const float inf = std::numeric_limits<float>::infinity();
        for (int step = 0; step < steps; ++step) {
            run_pass(false);
            log_probs(0, 2);
            int64_t left = 0, revealed = 0;
            for (size_t s = 0; s < slots; ++s) {
                pred[s] = argmax(lp.data() + s * K);
                conf[s] = lp[s * K + static_cast<size_t>(pred[s])];
                if (tokens[s] == d.mask_id) ++left;
                else ++revealed;
            }
            const bool last = step == steps - 1;
            const int64_t quota = static_cast<int64_t>(std::ceil(2.0 * static_cast<double>(F) * (t[static_cast<size_t>(step) + 1] - t[static_cast<size_t>(step)])));
            const int64_t k = last ? left : std::min(left, quota);
            for (size_t s = 0; s < slots; ++s) {
                const float noise = uniform();
                const float gum = -std::log(-std::log(noise + 1.0e-10f) + 1.0e-10f);
                const float pen = codebook_penalty * static_cast<float>(s / F);
                score[s] = tokens[s] == d.mask_id ? (conf[s] - pen) / pos_temp + gum : -inf;
            }
            const auto sr = ranks(score, true);
            std::vector<int32_t> upd(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(slots));
            for (size_t s = 0; s < slots; ++s)
                if (sr[s] < k && std::isfinite(score[s])) upd[s] = pred[s];
            if (!last) {
                for (size_t s = 0; s < slots; ++s) {
                    const int32_t held = tokens[s];
                    likely[s] = held != d.mask_id ? lp[s * K + static_cast<size_t>(std::min<int32_t>(held, static_cast<int32_t>(K) - 1))] : inf;
                }
                const int64_t count = std::min(static_cast<int64_t>(std::nearbyint(static_cast<double>(remask_ratio) * static_cast<double>(k))), revealed);
                const auto dr = ranks(likely, false);
                for (size_t s = 0; s < slots; ++s)
                    if (tokens[s] != d.mask_id && dr[s] < count) upd[s] = d.mask_id;
            }
            std::copy(upd.begin(), upd.end(), tokens.begin());
        }
        // polish: codebooks 2-3 from the first pass, 4-7 guided against its view
        run_pass(true);
        log_probs(2, 6);
        const std::vector<float> first = lp;
        for (size_t c = 0; c < 2; ++c)
            for (size_t f = 0; f < F; ++f) tokens[(2 + c) * F + f] = argmax(first.data() + (c * F + f) * K);
        run_pass(true);
        log_probs(4, 4);
        std::vector<float> guided(K);
        for (size_t c = 0; c < 4; ++c)
            for (size_t f = 0; f < F; ++f) {
                const float* second = lp.data() + (c * F + f) * K;
                const float* earlier = first.data() + ((2 + c) * F + f) * K;
                for (size_t i = 0; i < K; ++i) guided[i] = second[i] + polish_guidance * (second[i] - earlier[i]);
                tokens[(4 + c) * F + f] = argmax(guided.data());
            }
        return tokens;
    }

    static std::vector<float> reverb_levels(const std::vector<float>& a, size_t win) {
        const size_t n = win ? a.size() / win : 0;
        std::vector<float> o(n);
        for (size_t w = 0; w < n; ++w) {
            double s = 0;
            for (size_t i = 0; i < win; ++i) s += static_cast<double>(a[w * win + i] * a[w * win + i]);
            const float mean = static_cast<float>(s / static_cast<double>(win));
            o[w] = 20.f * std::log10(std::sqrt(mean) + 1e-10f);
        }
        return o;
    }

    static std::vector<float> reverb_cut_burst(std::vector<float> a, int sr) {
        const size_t win = static_cast<size_t>(sr / 100);
        const auto lv = reverb_levels(a, win);
        if (lv.empty()) return a;
        const float peak = *std::max_element(lv.begin(), lv.end());
        const size_t span = 20, first = lv.size() > span ? lv.size() - span : 0;
        size_t q = first;
        for (size_t w = first; w < lv.size(); ++w) {
            if (lv[w] < lv[q]) q = w;
            else if (lv[w] - lv[q] >= 15.f && lv[w] >= peak - 30.f) {
                a.resize(w * win);
                return a;
            }
        }
        return a;
    }

    static std::vector<float> reverb_trim(const std::vector<float>& a, int sr) {
        const size_t win = static_cast<size_t>(sr / 100);
        const auto lv = reverb_levels(a, win);
        std::vector<int64_t> loud;
        for (size_t i = 0; i < lv.size(); ++i)
            if (static_cast<double>(lv[i]) >= -50.0) loud.push_back(static_cast<int64_t>(i));
        if (loud.empty()) return a;
        std::vector<std::pair<int64_t, int64_t>> sounds = {{loud[0], loud[0]}};
        for (size_t i = 1; i < loud.size(); ++i) {
            if (loud[i] - loud[i - 1] > 20) sounds.push_back({loud[i], loud[i]});
            else sounds.back().second = loud[i];
        }
        const auto in = [&](const std::pair<int64_t, int64_t>& s) {
            return std::count_if(loud.begin(), loud.end(), [&](int64_t w) { return w >= s.first && w <= s.second; });
        };
        if (sounds.size() > 1 && in(sounds.front()) <= 12) sounds.erase(sounds.begin());
        if (sounds.size() > 1 && in(sounds.back()) <= 12) sounds.pop_back();
        const int64_t margin = round_half_even(0.1 * 100.0), count = static_cast<int64_t>(lv.size());
        const int64_t b = std::max<int64_t>(sounds.front().first - margin, 0) * static_cast<int64_t>(win);
        const int64_t e = std::min<int64_t>(sounds.back().second + 1 + margin, count) * static_cast<int64_t>(win);
        return std::vector<float>(a.begin() + b, a.begin() + e);
    }

    std::vector<float> reverb_run(const Request& r, const Progress& report) {
        std::string language = trim(r.language);
        const Voice& v = reverb_voice(r, language, report);
        if (language.empty()) language = v.language.empty() ? std::string("en") : v.language;
        const auto pieces = reverb_pieces(r, v);
        const int steps = r.steps > 0 ? r.steps : 8;
        const uint32_t seed = static_cast<uint32_t>(r.seed);
        const int sr = static_cast<int>(codec->config().sample_rate);
        Output out(r, sr, live_rate);
        const Progress progress = out.following(report);
        if (out.live()) {
            std::vector<double> seconds;
            for (const auto& p : pieces) seconds.push_back(static_cast<double>(p.frames) / 25.0);
            out.expect(std::move(seconds), true);
        }
        const auto t0 = Clock::now();
        int pass = 0;
        const int passes = static_cast<int>(pieces.size()) * (steps + 2);
        double t_decode = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& [part, frames, after] = pieces[i];
            out.begin(false);
            const std::string prompt = "<|denoise|><|lang_start|>" + language +
                                       "<|lang_end|><|instruct_start|>None<|instruct_end|><|text_start|>" + v.transcript + " " +
                                       part + "<|text_end|>";
            const auto ids = tok(nfc(prompt));
            const auto codes = reverb_generate(ids, v, frames, seed + static_cast<uint32_t>(i), steps, progress, pass, passes);
            if (progress && !progress("decode", static_cast<int>(i), static_cast<int>(pieces.size()))) throw Cancelled();
            const auto td = Clock::now();
            auto samples = decode(codes, static_cast<size_t>(frames));
            t_decode += since(td);
            out.add(reverb_trim(reverb_cut_burst(std::move(samples), sr), sr));
            out.end(kPauses.after(after));
        }
        if (timing())
            std::fprintf(stderr, "  timing speech: %.2f s of speech in %.2f s (decode %.2f s)\n", out.size() / static_cast<double>(sr),
                         since(t0), t_decode);
        return out.take();
    }

    size_t reverb_bound(const Request& r) {
        std::string language = trim(r.language);
        if (!language.empty() && std::find(std::begin(kReverbLanguages), std::end(kReverbLanguages), language) == std::end(kReverbLanguages))
            throw std::invalid_argument("Reverb speaks de, en, es, fr, it, pl and pt, not '" + language + "'");
        Voice probe;
        const Voice* v = nullptr;
        if (!r.voice_audio.empty()) {
            if (trim(r.reference_text).empty())
                throw std::invalid_argument("Reverb's voice cloning needs the reference's exact transcript (reference text)");
            probe.transcript = reverb_prepare(r.reference_text);
            probe.frames = static_cast<int64_t>(static_cast<double>(r.voice_audio.size()) * 24000.0 / std::max(1, r.voice_rate) / 960.0) + 1;
            v = &probe;
        } else {
            const std::string name = r.voice.empty() ? info.default_voice : r.voice;
            const auto it = presets.find(name);
            if (it == presets.end()) throw std::invalid_argument("Reverb has no voice '" + name + "' (sf_speech_info lists them)");
            v = &it->second;
        }
        size_t frames = 0;
        // the most frames: the clone's pace at its whole length (its speech is never longer)
        const auto pieces = reverb_pieces(r, *v);
        for (const auto& p : pieces) frames += static_cast<size_t>(p.frames);
        return frames * codec->config().hop + 4800 +
               (r.on_audio ? Output::pauses_bound(pieces.size(), static_cast<int>(codec->config().sample_rate)) : 0);
    }
};

Model::Model(const fs::path& file, std::shared_ptr<const KernelStore> kernels, const flm_rt::device* device,
             const MakeTokenizer& make_tokenizer, Options options)
    : impl_(std::make_unique<Impl>()) {
    Impl& m = *impl_;
    const auto t0 = Clock::now();
    m.options = options;
    if (const char* v = std::getenv("STRIXFLOW_SPEECH_CPU"); v && *v && std::strcmp(v, "0") != 0) m.options.cpu = true;
    m.g = std::make_shared<gguf::File>(file);
    std::string why;
    const std::string fam = family_of(*m.g, &why);
    if (fam.empty()) throw std::runtime_error(path_utf8(file) + " is not a speech model this library runs: " + why);
    if (fam == "neutts" || fam == "chatterbox_turbo" || fam == "libra_tts" || fam == "magpie_tts" ||
        fam == "voxmel_tts" || fam == "qwen3_tts" || fam == "tiny_voca" || fam == "voxtral_tts" ||
        fam == "higgs_audio_tts" || fam == "voxcpm2" || fam == "supertonic" || fam == "gigaedge_tts") {
        m.d.model = fam;
        // a language model's token steps on the NPU (npu_lm_set.hpp) unless the CPU or low memory was asked for: the NPU
        // holds a second copy of the layers' weights
        const bool lm_npu = !m.options.cpu && !m.options.low_memory;
        m.neutts = fam == "neutts" ? make_neutts(m.g, make_tokenizer)
                   : fam == "tiny_voca" ? make_tinyvoca(m.g)
                   : fam == "supertonic" ? make_supertonic(m.g)
                   : fam == "gigaedge_tts" ? make_gigaedge(m.g)
                   : fam == "voxtral_tts" ? make_voxtral_tts(m.g, make_tokenizer, lm_npu)
                   : fam == "higgs_audio_tts" ? make_higgs_tts(m.g, make_tokenizer, lm_npu)
                   : fam == "voxcpm2" ? make_voxcpm2(m.g, make_tokenizer, lm_npu)
                   : fam == "libra_tts" ? make_libra(m.g, make_tokenizer)
                   : fam == "qwen3_tts" ? make_qwen3tts(m.g, make_tokenizer, lm_npu)
                   : fam == "magpie_tts" ? make_magpie(m.g)
                   : fam == "voxmel_tts" ? make_voxmel(m.g, make_tokenizer)
                                        : make_chatterbox(m.g, make_tokenizer);
        m.info = m.neutts->info();
        if (timing())
            std::fprintf(stderr, "  timing speech: %s loaded (%s) in %.2f s\n", fam.c_str(), m.neutts->npu_steps() ? "CPU, the token steps on the NPU" : "CPU",
                         since(t0));
        return;
    }
    const std::vector<char> cfg_text = m.g->file("config.json");
    const json cfg = json::parse(cfg_text.begin(), cfg_text.end());
    const json& l = cfg.at("llm_config");
    Dims& d = m.d;
    d.model = fam;
    d.layers = l.at("num_hidden_layers").get<size_t>();
    d.dim = l.at("hidden_size").get<size_t>();
    d.heads = l.at("num_attention_heads").get<size_t>();
    d.kv_heads = l.at("num_key_value_heads").get<size_t>();
    d.head_dim = l.value("head_dim", 128);
    d.ffn = l.at("intermediate_size").get<size_t>();
    d.vocab = l.at("vocab_size").get<size_t>();
    d.eps = l.value("rms_norm_eps", 1e-6f);
    d.theta = l.contains("rope_parameters") ? l.at("rope_parameters").value("rope_theta", 1e6) : l.value("rope_theta", 1e6);
    d.codebooks = cfg.value("num_audio_codebook", 8);
    d.codes = cfg.value("audio_vocab_size", 1025);
    d.mask_id = cfg.value("audio_mask_id", 1024);
    if (m.g->has_tensor("weights/llm.embed_tokens.table.weight")) d.rank = static_cast<size_t>(m.g->tensor("weights/llm.embed_tokens.table.weight").shape.back());
    // the tokenizer, the embeddings, the heads, the codec
    const std::vector<char> tj = m.g->file("tokenizer.json");
    m.tok = make_tokenizer(std::string(tj.begin(), tj.end()));
    m.audio_emb = m.g->floats("weights/audio_embeddings.weight", d.codebooks * d.codes * d.dim);
    if (d.rank) m.text_proj = m.g->floats("weights/llm.embed_tokens.project.weight", d.dim * d.rank);
    {
        // text_row reads row id < vocab of the text embedding: it holds them all
        const gguf::Tensor& e = m.g->tensor(d.rank ? "weights/llm.embed_tokens.table.weight" : "weights/llm.embed_tokens.weight");
        const size_t width = d.rank ? d.rank : d.dim;
        if (d.vocab == 0 || width == 0 || e.count() / width < d.vocab)
            throw std::runtime_error("speech: the text embedding has fewer rows than the vocabulary (" + std::to_string(d.vocab) + ")");
    }
    {
        std::vector<float> h = m.g->floats("weights/audio_heads.weight", d.codebooks * d.codes * d.dim);
        m.head_n = (d.codebooks * d.codes + 15) / 16 * 16;
        h.resize(m.head_n * d.dim, 0.f);
        m.head = PackedLinear(h, m.head_n, d.dim);
    }
    m.codec = std::make_unique<higgs::Codec>(*m.g, false);
    // the info
    Info& i = m.info;
    i.model = fam;
    i.sample_rate = static_cast<int>(m.codec->config().sample_rate);
    if (fam == "omnivoice") {
        i.flags = kClone | kInstruction | kReferenceText | kSpeed | kDuration | kGuidance | kLanguage;
        i.default_steps = 32;
        i.max_steps = 64;
        i.default_guidance = 2.f;
        for (const Lang& e : kLanguages) i.languages += (i.languages.empty() ? "" : "\n") + std::string(e.id);
    } else {
        i.flags = kClone | kReferenceText | kPresets | kSpeed | kDuration | kLanguage;
        i.default_steps = 8;
        i.max_steps = 64;
        m.live_rate.speed = 0.5;
        for (const char* lang : kReverbLanguages) i.languages += (i.languages.empty() ? "" : "\n") + std::string(lang);
        const std::vector<char> vt = m.g->file("voices.json");
        const json voices = json::parse(vt.begin(), vt.end());
        for (auto& [name, item] : voices.items()) {
            Voice v;
            v.transcript = item.at("transcript").get<std::string>();
            v.language = item.at("language").get<std::string>();
            for (const auto& c : item.at("codes")) {
                const int code = c.get<int>();
                if (code < 0 || code >= 1024) throw std::runtime_error("speech: preset voice " + name + " has a code out of range");
                v.codes.push_back(code);
            }
            if (v.codes.empty() || v.codes.size() % d.codebooks) throw std::runtime_error("speech: preset voice " + name + " is not 8 x frames codes");
            v.frames = static_cast<int64_t>(v.codes.size() / d.codebooks);
            v.speech_frames = item.value("speech_frames", int64_t(0));
            m.presets.emplace(name, std::move(v));
            i.voices += (i.voices.empty() ? "" : "\n") + name;
        }
        if (m.presets.empty()) throw std::runtime_error("speech: voices.json has no voice");
        i.default_voice = m.presets.count("en_female_narrator") ? "en_female_narrator" : m.presets.begin()->first;
    }
    // the generator's layers: the NPU's, else the CPU's
    if (kernels && !m.options.cpu) m.npu = make_npu_backend(*m.g, d, std::move(kernels), device);
    else m.cpu = make_cpu_backend(*m.g, d);
    // Reverb's two polish passes add a bias to the reference frames' keys, which the NPU's attention has not: they run
    // on the CPU (loaded here, not at the first request; in low memory mode at the first one)
    if (fam == "reverb" && m.npu && !m.options.low_memory) m.cpu = make_cpu_backend(*m.g, d);
    if (timing()) std::fprintf(stderr, "  timing speech: %s loaded (%s) in %.2f s\n", fam.c_str(), m.npu ? "NPU" : "CPU", since(t0));
}

Model::~Model() = default;

const Info& Model::info() const { return impl_->info; }

bool Model::on_npu() const { return impl_->npu != nullptr || (impl_->neutts && impl_->neutts->npu_steps()); }

bool Model::holds_npu() const { return impl_->npu != nullptr; }

size_t Model::bound(const Request& r) {
    if (impl_->neutts) return impl_->neutts->bound(r);
    if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::invalid_argument("the text is empty");
    if (!r.voice_audio.empty() && r.voice_rate <= 0) throw std::invalid_argument("the reference voice has no sample rate");
    if (r.steps < 0 || r.steps > impl_->info.max_steps) throw std::invalid_argument("steps: 0 (the model's) to " + std::to_string(impl_->info.max_steps));
    return impl_->d.model == "reverb" ? impl_->reverb_bound(r) : impl_->omni_bound(r);
}

std::vector<float> Model::generate(const Request& r, const Progress& progress) {
    if (impl_->neutts) return impl_->neutts->generate(r, progress);
    bound(r);
    return impl_->d.model == "reverb" ? impl_->reverb_run(r, progress) : impl_->omni_run(r, progress);
}

}  // namespace open_diffusion::speech
