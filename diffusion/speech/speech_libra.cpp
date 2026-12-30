// Libra TTS (Ekam's, Apache-2.0; audio.cpp's libra_tts family) from audio.cpp's GGUF: speech in 8 built-in voices and
// 16 languages, with an optional speaking style and pace. Everything on the CPU: the talker and its residual predictor
// are token-by-token generators (the CPU's work: a step is far too small for the NPU), and the codec's
// decoder is a convolution stack that runs faster than the speech it makes on the CPU's fp32 GEMM (qwen3_speech_decoder.hpp).
//
//   text        audio.cpp's session.cpp: the text cut in chunks (text_chunking.hpp's TagAware mode, so <laugh> style
//               tags stay whole) of at most 120 code points when the language is detected, else chars_per_second x 20
//               (clamped to 20 .. 300); per chunk its language detected by script when the request asks for "auto" (or
//               none): kana ja, Hangul ko, Han zh, Devanagari hi, Gurmukhi pa, Bengali bn, Urdu's letters ur, Arabic ar,
//               Cyrillic ru, else en; for English the model's pronunciation hints (frontend/en_lexicon.tsv: names and
//               loanwords as slash-delimited IPA; frontend/en_acronyms.txt: capitals spelt as letter names); for Chinese
//               the model's rare tokens (frontend/zh_rare_tokens.json) split into single characters. Japanese is passed
//               through as written (audio.cpp reads kanji through MeCab only when it is configured, see the README)
//   prompt      Qwen's chat form: [the style as "<|im_start|>user\n<style><|im_end|>\n"] <|im_start|>assistant\n, five
//               tts_pad, tts_bos (beside think, think_bos, the language, think_eos, the voice, codec_pad on the codec
//               side), the text's tokens, tts_eos, then tts_pad beside codec_bos; a position's input is its text
//               embedding (text_emb A B, fc1, SiLU, fc2) plus its codec embedding
//   talker      a Qwen3 of 14 layers at 2048 (16 heads, 8 key / value heads of 128, q / k norms, RoPE 1e6) whose every
//               Linear is a low-rank U V (rank 384; cpu_decoder.hpp's load_lowrank, Q8_0 kept 8-bit), the codec head
//               (3072 logits); per frame the first code: the codes 2048 .. 3071 masked except codec_eos (masked too for
//               the first 2 frames), a repetition penalty of 1.05 over the first codes drawn so far, top-k 50,
//               temperature 0.5, then audio.cpp's counter-hash Gumbel draw (the seed, the frame and the group hashed:
//               no random state, so the same logits give the same code); codec_eos ends the utterance
//   predictor   a Qwen3 of 5 layers at 1024 (rank 192) over [pred_proj(the talker's hidden state), pred_proj(codec
//               embedding of the first code)], then per group g = 1..15: its head (low-rank) on the last hidden state,
//               top-k 50 at temperature 0.5 by the same draw, and pred_proj(pred_emb[g](code)) as the next row
//   next frame  the codec embedding of the first code plus the 15 groups' embeddings plus the text embedding of tts_pad
//   codec       the 16 codes a frame through the Qwen3 speech tokenizer's decoder (qwen3_speech_decoder.hpp; Libra's
//               packed tensors mapped as audio.cpp's codec.cpp maps them), one causal pass an utterance: 1920 samples a
//               frame at 24 kHz; 0.3 s of silence between two chunks
// An utterance has at most min(1200, 2.5 x the chunk's code points / chars_per_second x 12.5 + 75) frames. The seed of
// chunk i is (seed x 1000003 + 7919 i) & 0x7fffffff, as audio.cpp's.
#include "speech_libra.hpp"

#include "cpu_decoder.hpp"
#include "cpu_text.hpp"
#include "engine.hpp"
#include "gguf.hpp"
#include "qwen3_speech_decoder.hpp"
#include "speech_stream.hpp"
#include "text_chunking.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "nlohmann/json.hpp"

using json = nlohmann::json;

namespace open_diffusion::speech {

namespace {

using cpu_decoder::DLinear;
using cpu_text::avector;
using Clock = std::chrono::steady_clock;
namespace tc = text_chunking;

constexpr int kRate = 24000;
constexpr size_t kPause = kRate * 3 / 10;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

bool timing() {
    const char* v = std::getenv("STRIXFLOW_TIMING");
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string text_of(const gguf::File& g, const std::string& name) {
    const std::vector<char> b = g.file(name);
    return std::string(b.begin(), b.end());
}

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ---------------------------------------------------------------------------------------------------- the draw

uint32_t mix(uint32_t h) {
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    return h ^ (h >> 16);
}

// audio.cpp's talker.cpp sample(): the top k (ties at the k-th kept), a Gumbel draw from the counter hash
int32_t draw(const std::vector<float>& scores, int64_t k, float temperature, uint32_t seed, uint32_t frame, uint32_t group,
             std::vector<float>& scratch) {
    float threshold = -std::numeric_limits<float>::infinity();
    if (k > 0 && static_cast<size_t>(k) < scores.size()) {
        scratch = scores;
        auto kth = scratch.end() - k;
        std::nth_element(scratch.begin(), kth, scratch.end());
        threshold = *kth;
    }
    const uint32_t hash = mix(seed * 0x9E3779B1u + frame * 0x85EBCA77u + group * 0xC2B2AE3Du);
    const float upper = std::nextafter(1.0F, 0.0F);
    float best = -std::numeric_limits<float>::infinity();
    int32_t out = -1;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (!std::isfinite(scores[i]) || scores[i] < threshold) continue;
        const uint32_t h = mix(mix(hash ^ (static_cast<uint32_t>(i) * 0x27D4EB2Fu)) + 0x6A09E667u);
        const float u = std::min((static_cast<float>(h >> 8) + 0.5F) / 16777216.0F, upper);
        const float s = scores[i] / temperature - std::log(-std::log(u));
        if (s > best) {
            best = s;
            out = static_cast<int32_t>(i);
        }
    }
    if (out < 0) throw std::runtime_error("libra: no finite codec logits");
    return out;
}

// ---------------------------------------------------------------------------------------------------- the text

bool han(char32_t c) { return (c >= 0x3400 && c <= 0x9fff) || (c >= 0xf900 && c <= 0xfaff) || c == 0x3005; }

// session.cpp's detect_language
std::string detect_language(const std::u32string& cs) {
    const auto in = [&](char32_t lo, char32_t hi) { return std::any_of(cs.begin(), cs.end(), [=](char32_t c) { return c >= lo && c <= hi; }); };
    if (in(0x3040, 0x30ff) || in(0x31f0, 0x31ff)) return "ja";
    if (in(0xac00, 0xd7af) || in(0x1100, 0x11ff)) return "ko";
    if (std::any_of(cs.begin(), cs.end(), han)) return "zh";
    if (in(0x0900, 0x097f)) return "hi";
    if (in(0x0a00, 0x0a7f)) return "pa";
    if (in(0x0980, 0x09ff)) return "bn";
    const std::u32string urdu = U"\u0679\u0688\u0691\u06BA\u06D2\u06D3\u06C1\u06BE";
    if (std::any_of(cs.begin(), cs.end(), [&](char32_t c) { return urdu.find(c) != std::u32string::npos; })) return "ur";
    if (in(0x0600, 0x06ff)) return "ar";
    if (in(0x0400, 0x04ff)) return "ru";
    return "en";
}

// The letters (utf8proc's categories Lu .. Lo) of the scripts an English text holds: Latin, Greek, Cyrillic and the
// CJK letters; other scripts' letters count as non-letters here (a difference from audio.cpp only for them).
bool is_letter(char32_t c) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
    if (c >= 0xC0 && c <= 0x24F) return c != 0xD7 && c != 0xF7;
    if (c >= 0x250 && c <= 0x2C1) return true;
    if ((c >= 0x370 && c <= 0x373) || c == 0x376 || c == 0x377 || (c >= 0x37B && c <= 0x37D) || c == 0x37F || c == 0x386 ||
        (c >= 0x388 && c <= 0x3FF && c != 0x38B && c != 0x38D && c != 0x3A2 && c != 0x3F6))
        return true;
    if ((c >= 0x400 && c <= 0x481) || (c >= 0x48A && c <= 0x52F)) return true;
    if (c >= 0x1E00 && c <= 0x1FFF) return true;
    return (c >= 0x3041 && c <= 0x3096) || (c >= 0x30A1 && c <= 0x30FA) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xAC00 && c <= 0xD7A3);
}

bool is_upper(char32_t c) {
    if (c >= 'A' && c <= 'Z') return true;
    if (c >= 0xC0 && c <= 0xDE) return c != 0xD7;
    if (c >= 0x100 && c <= 0x17F) return c % 2 == 0;
    if (c >= 0x391 && c <= 0x3AB) return true;
    return c >= 0x400 && c <= 0x42F;
}

// NFKD, lower case, ASCII quotes and only the ASCII bytes kept (english_pronunciation.cpp's fold) for Latin text:
// Latin-1 and Latin Extended-A / B by their decompositions
const char* const kFold =
    "a|a|a|a|a|a||c|e|e|e|e|i|i|i|i||n|o|o|o|o|o|||u|u|u|u|y|||a|a|a|a|a|a||c|e|e|e|e|i|i|i|i||n|o|o|o|o|o|||u|u|u|u|y||y|a|a|a|a|a|a|c|c|c|"
    "c|c|c|c|c|d|d|||e|e|e|e|e|e|e|e|e|e|g|g|g|g|g|g|g|g|h|h|||i|i|i|i|i|i|i|i|i||ij|ij|j|j|k|k||l|l|l|l|l|l|l|l|||n|n|n|n|n|n|n|||o|o|o|o|"
    "o|o|||r|r|r|r|r|r|s|s|s|s|s|s|s|s|t|t|t|t|||u|u|u|u|u|u|u|u|u|u|u|u|w|w|y|y|y|z|z|z|z|z|z|s|||||||||||||||||||||||||||||||||o|o|||||||||"
    "|||||u|u||||||||||||||||||||dz|dz|dz|lj|lj|lj|nj|nj|nj|a|a|i|i|o|o|u|u|u|u|u|u|u|u|u|u||a|a|a|a|||||g|g|k|k|o|o|o|o|||j|dz|dz|dz|g|g||"
    "|n|n|a|a|||||a|a|a|a|e|e|e|e|i|i|i|i|o|o|o|o|r|r|r|r|u|u|u|u|s|s|t|t|||h|h|||||||a|a|e|e|o|o|o|o|o|o|o|o|y|y||||||||||||||||||||||||"
    "||||";

std::string fold(const std::string& word) {
    static const std::vector<std::string> table = [] {
        std::vector<std::string> t;
        std::string cur;
        for (const char* p = kFold; *p; ++p) {
            if (*p == '|') {
                t.push_back(cur);
                cur.clear();
            } else {
                cur += *p;
            }
        }
        t.push_back(cur);
        return t;
    }();
    std::string out;
    for (const char32_t c : tc::code_points_of(word)) {
        if (c < 0x80) out += static_cast<char>(std::tolower(static_cast<int>(c)));
        else if (c >= 0xC0 && c < 0xC0 + table.size()) out += table[c - 0xC0];
        else if (c == 0x2018 || c == 0x2019 || c == 0x201A || c == 0x201B || c == 0x2032) out += '\'';
        else if (c == 0x201C || c == 0x201D || c == 0x201E || c == 0x201F || c == 0x2033) out += '"';
    }
    return out;
}

// english_pronunciation.cpp: the lexicon's IPA hints and the acronyms' letter names
class EnglishPronunciation {
public:
    void load(const std::string& lexicon, const std::string& acronyms) {
        std::istringstream lines(lexicon);
        for (std::string line; std::getline(lines, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.front() == '#') continue;
            std::istringstream fields(line);
            std::string name, arpa, match;
            if (!std::getline(fields, name, '\t') || !std::getline(fields, arpa, '\t') || !std::getline(fields, match, '\t')) continue;
            const auto ws = words(name);
            if (ws.empty()) continue;
            const bool exact = trim(match) == "exact";
            std::string key = exact ? "=" : "";
            for (size_t i = 0; i < ws.size(); ++i) {
                const std::string w = name.substr(ws[i].first, ws[i].second - ws[i].first);
                if (i) key += ' ';
                key += exact ? w : fold(w);
            }
            const size_t groups = 1 + static_cast<size_t>(std::count(arpa.begin(), arpa.end(), '|'));
            if (ws.size() > 1 && groups != ws.size()) continue;
            std::vector<std::string> gaps(groups > 1 && ws.size() > 1 ? groups - 1 : 0, "\t");
            entries_[key] = {ipa(arpa, gaps, false), ipa(arpa, gaps, true)};
            longest_ = std::max(longest_, ws.size());
        }
        std::istringstream alines(acronyms);
        for (std::string line; std::getline(alines, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.front() == '#') continue;
            std::istringstream fields(line);
            std::string name, form;
            if (fields >> name && name.size() >= 2 && name.size() <= 6 &&
                std::all_of(name.begin(), name.end(), [](char c) { return c >= 'A' && c <= 'Z'; })) {
                fields >> form;
                acronyms_[name] = form == "joined";
            }
        }
    }

    std::string apply(const std::string& input) const {
        if (entries_.empty() && acronyms_.empty()) return input;
        std::string result;
        size_t start = 0;
        for (size_t tag = input.find('<'); tag != std::string::npos; tag = input.find('<', tag + 1)) {
            const size_t end = input.find_first_of("<>", tag + 1);
            if (end == std::string::npos || input[end] != '>' || end == tag + 1 || end - tag > 41) continue;
            result += segment(input.substr(start, tag - start));
            result += input.substr(tag, end + 1 - tag);
            start = end + 1;
            tag = end;
        }
        result += segment(input.substr(start));
        return result;
    }

private:
    struct Hint {
        std::string normal, possessive;
    };

    // Words: runs of letters, an apostrophe (' or U+2019) inside one between two letters; byte ranges
    static std::vector<std::pair<size_t, size_t>> words(const std::string& s) {
        const std::u32string cs = tc::code_points_of(s);
        std::vector<std::pair<size_t, size_t>> out;
        size_t off = 0;
        bool in = false;
        for (size_t i = 0; i < cs.size(); ++i) {
            const size_t next = off + tc::utf8_of(cs[i]).size();
            const bool apo = cs[i] == '\'' || cs[i] == 0x2019;
            const bool cont = is_letter(cs[i]) || (in && apo && i + 1 < cs.size() && is_letter(cs[i + 1]));
            if (cont) {
                if (!in) out.push_back({off, next});
                else out.back().second = next;
            }
            in = cont;
            off = next;
        }
        return out;
    }

    static std::string ipa(std::string arpa, const std::vector<std::string>& gaps, bool possessive) {
        static const std::unordered_map<std::string, std::string> phones{
            {"AA", "\xC9\x91"}, {"AE", "\xC3\xA6"}, {"AH", "\xCA\x8C"}, {"AO", "\xC9\x94"}, {"AW", "a\xCA\x8A"}, {"AY", "a\xC9\xAA"},
            {"EH", "\xC9\x9B"}, {"ER", "\xC9\x9C\xC9\xB9"}, {"EY", "e\xC9\xAA"}, {"IH", "\xC9\xAA"}, {"IY", "i"}, {"OW", "o\xCA\x8A"},
            {"OY", "\xC9\x94\xC9\xAA"}, {"UH", "\xCA\x8A"}, {"UW", "u"}, {"B", "b"}, {"CH", "t\xCA\x83"}, {"D", "d"},
            {"DH", "\xC3\xB0"}, {"F", "f"}, {"G", "g"}, {"HH", "h"}, {"JH", "d\xCA\x92"}, {"K", "k"}, {"L", "l"},
            {"M", "m"}, {"N", "n"}, {"NG", "\xC5\x8B"}, {"P", "p"}, {"R", "\xC9\xB9"}, {"S", "s"}, {"SH", "\xCA\x83"},
            {"T", "t"}, {"TH", "\xCE\xB8"}, {"V", "v"}, {"W", "w"}, {"Y", "j"}, {"Z", "z"}, {"ZH", "\xCA\x92"},
        };
        std::replace(arpa.begin(), arpa.end(), '|', '\n');
        std::istringstream groups(arpa);
        std::string result, group;
        size_t index = 0;
        while (std::getline(groups, group)) {
            if (index) result += gaps.empty() ? " " : gaps.at(index - 1);
            std::istringstream in(group);
            std::string phone, last;
            result += '/';
            while (in >> phone) {
                const char stress = phone.back();
                if (stress >= '0' && stress <= '2') phone.pop_back();
                if (stress == '1') result += "\xCB\x88";
                if (stress == '2') result += "\xCB\x8C";
                const auto f = phones.find(phone);
                if (f == phones.end()) throw std::runtime_error("libra: the lexicon has an unknown phone " + phone);
                result += stress == '0' && phone == "AH" ? std::string("\xC9\x99") : stress == '0' && phone == "ER" ? std::string("\xC9\x99\xC9\xB9") : f->second;
                last = phone;
            }
            if (possessive && groups.peek() == EOF) {
                if (last == "S" || last == "Z" || last == "SH" || last == "ZH" || last == "CH" || last == "JH") result += "\xC9\xAAz";
                else result += last == "P" || last == "T" || last == "K" || last == "F" || last == "TH" ? 's' : 'z';
            }
            result += '/';
            ++index;
        }
        return result;
    }

    static bool word_gap(const std::string& g) { return g == " " || g == "-" || g == "\xE2\x80\x90"; }

    static std::string spell(const std::string& letters, bool joined, bool suffix) {
        static const char* const names[] = {
            "e\xC9\xAA", "bi", "si", "di", "i", "\xC9\x9B" "f", "d\xCA\x92i", "e\xC9\xAAt\xCA\x83", "a\xC9\xAA", "d\xCA\x92" "e\xC9\xAA",
            "ke\xC9\xAA", "\xC9\x9Bl", "\xC9\x9Bm", "\xC9\x9Bn", "o\xCA\x8A", "pi", "kju", "\xC9\x91\xC9\xB9", "\xC9\x9Bs", "ti",
            "ju", "vi", "d\xCA\x8C" "b\xC9\x99lju", "\xC9\x9Bks", "wa\xC9\xAA", "zi",
        };
        // the consonant onset, in bytes of the name (english_pronunciation.cpp counts bytes of its UTF-8 names)
        static const size_t onsets[] = {0, 1, 1, 1, 0, 0, 3, 0, 0, 3, 1, 0, 0, 0, 0, 1, 2, 0, 0, 1, 1, 1, 1, 0, 1, 1};
        std::string r;
        for (size_t i = 0; i < letters.size(); ++i) {
            const size_t idx = static_cast<size_t>(letters[i] - 'A');
            const std::string name = names[idx];
            if (i == 0 || !joined) r += '/';
            r += name.substr(0, onsets[idx]);
            r += !joined || i + 1 == letters.size() ? "\xCB\x88" : "\xCB\x8C";
            r += name.substr(onsets[idx]);
            if (i + 1 == letters.size() && suffix) r += 'z';
            if (!joined || i + 1 == letters.size()) r += '/';
            if (!joined && i + 1 < letters.size()) r += ' ';
        }
        return r;
    }

    std::string segment(const std::string& seg) const {
        const auto ws = words(seg);
        std::string result;
        size_t last = 0, letters = 0, uppers = 0;
        for (const char32_t c : tc::code_points_of(seg)) {
            letters += is_letter(c);
            uppers += is_upper(c);
        }
        for (size_t i = 0; i < ws.size();) {
            std::string replacement;
            size_t matched = 0;
            for (size_t n = std::min(std::max<size_t>(1, longest_), ws.size() - i); n > 0; --n) {
                std::string key, folded;
                std::vector<std::string> gaps;
                for (size_t j = 0; j < n; ++j) {
                    if (j) {
                        const size_t end = ws[i + j - 1].second;
                        const std::string gap = seg.substr(end, ws[i + j].first - end);
                        if (!word_gap(gap)) break;
                        gaps.push_back(gap);
                        key += ' ';
                        folded += ' ';
                    }
                    const std::string part = seg.substr(ws[i + j].first, ws[i + j].second - ws[i + j].first);
                    key += part;
                    folded += fold(part);
                }
                if (gaps.size() + 1 != n) continue;
                const auto find = [&](const std::string& exact, const std::string& normal) {
                    auto at = entries_.find("=" + exact);
                    return at != entries_.end() ? at : entries_.find(normal);
                };
                auto hint = find(key, folded);
                bool possessive = false;
                if (hint == entries_.end() && folded.size() > 2 && folded.compare(folded.size() - 2, 2, "'s") == 0) {
                    const size_t suffix = key[key.size() - 2] == '\'' ? 2 : 4;
                    hint = find(key.substr(0, key.size() - suffix), folded.substr(0, folded.size() - 2));
                    possessive = true;
                }
                if (hint != entries_.end()) {
                    const std::string& p = possessive ? hint->second.possessive : hint->second.normal;
                    size_t gi = 0;
                    for (const char c : p) {
                        if (c == '\t') replacement += gaps[gi++];
                        else replacement += c;
                    }
                } else if (n == 1 && uppers <= letters / 2) {
                    if (folded == "tts") key = "TTS";
                    const size_t end = key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
                    const std::string stem = key.substr(0, end);
                    const std::string suffix = key.substr(stem.size());
                    const auto at = acronyms_.find(stem);
                    if (at != acronyms_.end() && (suffix.empty() || suffix == "s" || suffix == "'s" || suffix == "\xE2\x80\x99s"))
                        replacement = spell(stem, at->second, !suffix.empty());
                }
                if (!replacement.empty()) {
                    matched = n;
                    break;
                }
            }
            if (matched == 0) {
                ++i;
                continue;
            }
            result += seg.substr(last, ws[i].first - last);
            result += replacement;
            last = ws[i + matched - 1].second;
            i += matched;
        }
        result += seg.substr(last);
        return result;
    }

    std::map<std::string, Hint> entries_;
    std::map<std::string, bool> acronyms_;
    size_t longest_ = 0;
};

// GPT-2's byte-level alphabet back to bytes (a token's text in tokenizer.json's vocabulary)
std::string byte_level_decode(const std::string& token) {
    static const std::unordered_map<char32_t, unsigned char> inverse = [] {
        std::unordered_map<char32_t, unsigned char> m;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            m[direct ? static_cast<char32_t>(b) : static_cast<char32_t>(256 + n++)] = static_cast<unsigned char>(b);
        }
        return m;
    }();
    std::string out;
    for (const char32_t c : tc::code_points_of(token)) {
        const auto f = inverse.find(c);
        if (f == inverse.end()) return std::string();
        out += static_cast<char>(f->second);
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------- the model

struct Language {
    int32_t id = 0;
    float cps = 0;
};

struct Sampling {
    float temperature = 0.5f, sub_temperature = 0.5f, repetition = 1.05f;
    int64_t top_k = 50, sub_top_k = 50, min_frames = 2;
};

class LibraModel final : public NeuTts {
public:
    LibraModel(std::shared_ptr<const gguf::File> gp, const MakeTokenizer& make_tokenizer)
        : g_(std::move(gp)), pool_(std::max<size_t>(1, std::min<size_t>(16, std::thread::hardware_concurrency()))),
          isa_(cpu_text::best_isa()) {
        const auto t0 = Clock::now();
        const gguf::File& g = *g_;
        const json c = json::parse(text_of(g, "config.json"));
        const auto stack = [](const json& j) {
            cpu_decoder::Dims d;
            d.layers = j.at("layers").get<size_t>();
            d.dim = j.at("hidden").get<size_t>();
            d.heads = j.at("heads").get<size_t>();
            d.kv_heads = j.at("kv_heads").get<size_t>();
            d.head_dim = j.at("head_dim").get<size_t>();
            d.ffn = j.at("intermediate").get<size_t>();
            d.eps = j.at("eps").get<float>();
            d.theta = j.at("rope_theta").get<double>();
            return d;
        };
        const cpu_decoder::Dims td = stack(c.at("talker")), pd = stack(c.at("predictor"));
        vocab_ = c.at("talker").at("vocab").get<size_t>();
        codebook_ = c.at("codebook_size").get<size_t>();
        groups_ = c.at("num_code_groups").get<size_t>();
        max_frames_ = c.at("max_frames").get<int64_t>();
        suppressed_ = {c.at("suppressed_code0").at(0).get<int32_t>(), c.at("suppressed_code0").at(1).get<int32_t>()};
        const json& tk = c.at("tokens");
        im_start_ = tk.at("im_start").get<int32_t>();
        im_end_ = tk.at("im_end").get<int32_t>();
        assistant_ = tk.at("assistant").get<int32_t>();
        newline_ = tk.at("newline").get<int32_t>();
        pad_ = tk.at("tts_pad").get<int32_t>();
        text_bos_ = tk.at("tts_bos").get<int32_t>();
        text_eos_ = tk.at("tts_eos").get<int32_t>();
        const json& ids = c.at("codec_ids");
        eos_ = ids.at("eos").get<int32_t>();
        codec_pad_ = ids.at("pad").get<int32_t>();
        codec_bos_ = ids.at("bos").get<int32_t>();
        think_ = ids.at("think").get<int32_t>();
        think_bos_ = ids.at("think_bos").get<int32_t>();
        think_eos_ = ids.at("think_eos").get<int32_t>();
        frame_rate_ = c.at("frame_rate").get<float>();
        for (const auto& [k, v] : c.at("languages").items()) {
            languages_[k] = {v.at("id").get<int32_t>(), v.at("chars_per_second").get<float>()};
            language_names_[lower(v.at("name").get<std::string>())] = k;
        }
        for (const auto& v : c.at("voices")) {
            voices_[v.at("name").get<std::string>()] = v.at("id").get<int32_t>();
            voice_order_.push_back(v.at("name").get<std::string>());
        }
        default_voice_ = c.at("default_voice").get<std::string>();
        const json& s = c.at("sampling");
        sampling_ = {s.at("temperature").get<float>(), s.at("sub_temperature").get<float>(), s.at("repetition_penalty").get<float>(),
                     s.at("top_k").get<int64_t>(), s.at("sub_top_k").get<int64_t>(), s.at("min_new_frames").get<int64_t>()};
        if (c.contains("styles"))
            for (const auto& [name, phrases] : c.at("styles").items()) {
                if (phrases.empty()) continue;
                styles_.emplace(name, phrases.at(0).get<std::string>());
                for (const auto& p : phrases) styles_.emplace(p.get<std::string>(), p.get<std::string>());
                style_names_.push_back(name);
            }
        if (c.contains("paces"))
            for (const auto& [name, phrase] : c.at("paces").items()) paces_[name] = phrase.get<std::string>();
        // the text front end
        english_.load(g.has_file("frontend/en_lexicon.tsv") ? text_of(g, "frontend/en_lexicon.tsv") : std::string(),
                      g.has_file("frontend/en_acronyms.txt") ? text_of(g, "frontend/en_acronyms.txt") : std::string());
        const std::string tok_json = text_of(g, "tokenizer.json");
        if (g.has_file("frontend/zh_rare_tokens.json")) {
            std::set<int32_t> rare;
            const json rj = json::parse(text_of(g, "frontend/zh_rare_tokens.json")), tj = json::parse(tok_json);
            for (const auto& id : rj.at("ids")) rare.insert(id.get<int32_t>());
            for (const auto& [text, id] : tj.at("model").at("vocab").items())
                if (rare.count(id.get<int32_t>())) rare_text_[id.get<int32_t>()] = byte_level_decode(text);
        }
        tok_ = make_tokenizer(tok_json);

        // the talker, its head, the predictor
        talker_w_ = cpu_decoder::load_lowrank(pool_, g, td, "model/talker.", "model/talker.norm", true);
        {
            Proj h = proj("model/codec_head", td.dim);
            if (h.lowrank) throw std::runtime_error("libra: a low-rank codec head is not supported");
            talker_w_.head = std::move(h.w);
        }
        talker_w_.d.vocab = vocab_;
        if (talker_w_.head.out != vocab_) throw std::runtime_error("libra: the codec head is not the vocabulary");
        talker_ = std::make_unique<cpu_decoder::Decoder>(talker_w_, pool_);
        pred_w_ = cpu_decoder::load_lowrank(pool_, g, pd, "model/predictor.", "model/predictor.norm", true);
        predictor_ = std::make_unique<cpu_decoder::Decoder>(pred_w_, pool_);
        text_ = embedding("model/text_emb");
        codec_emb_ = embedding("model/codec_emb");
        fc1_ = proj("model/fc1", text_.width);
        fc2_ = proj("model/fc2", fc1_.out);
        if (g.has_tensor("model/pred_proj.W") || g.has_tensor("model/pred_proj.U")) pred_proj_ = proj("model/pred_proj", td.dim);
        else if (td.dim != pd.dim) throw std::runtime_error("libra: the predictor's input projection is missing");
        for (size_t i = 0; i + 1 < groups_; ++i) {
            pred_emb_.push_back(embedding("model/pred_emb." + std::to_string(i)));
            pred_head_.push_back(proj("model/pred_head." + std::to_string(i), pd.dim));
        }
        if (fc2_.out != td.dim || codec_emb_.width != td.dim || codec_emb_.rows != vocab_)
            throw std::runtime_error("libra: the embeddings do not match the talker");
        pad_emb_ = text_embedding({pad_});
        const double lm_s = since(t0);

        // the codec
        load_codec(g, c.at("codec"));
        info_.model = "libra_tts";
        info_.sample_rate = kRate;
        info_.flags = kPresets | kInstruction | kLanguage | kSpeed;
        for (const auto& v : voice_order_) info_.voices += (info_.voices.empty() ? "" : "\n") + v;
        std::vector<std::string> langs;
        for (const auto& [k, v] : languages_) langs.push_back(k);
        for (const auto& l : langs) info_.languages += (info_.languages.empty() ? "" : "\n") + l;
        info_.default_voice = default_voice_;
        if (timing())
            std::fprintf(stderr, "  timing libra: loaded in %.2f s (talker %zu + predictor %zu layers, %.2f GB; codec %.2f GB)\n", since(t0),
                         td.layers, pd.layers, (talker_w_.bytes() + pred_w_.bytes()) / 1e9, codec_->bytes() / 1e9);
        (void)lm_s;
    }

    const Info& info() const override { return info_; }

    size_t bound(const Request& r) override {
        const Plan p = plan(r);
        size_t n = 0;
        for (const auto& ch : p.chunks) n += static_cast<size_t>(frames_for(ch.text, ch.lang)) * codec_->hop();
        return n + (p.chunks.empty() ? 0 : (p.chunks.size() - 1) * kPause);
    }

    std::vector<float> generate(const Request& r, const Progress& progress) override {
        const Plan p = plan(r);
        Output out(r, kRate, live_rate_);
        if (out.live()) {
            std::vector<double> seconds;
            for (const auto& ch : p.chunks) seconds.push_back(tc::seconds_of(ch.text));
            out.expect(std::move(seconds));
        }
        int total = 0;
        for (const auto& ch : p.chunks) total += static_cast<int>(frames_for(ch.text, ch.lang));
        int done = 0;
        const uint32_t seed = static_cast<uint32_t>(r.seed);
        for (size_t i = 0; i < p.chunks.size(); ++i) {
            const Chunk& ch = p.chunks[i];
            const auto t0 = Clock::now();
            const int64_t frames = frames_for(ch.text, ch.lang);
            const uint32_t chunk_seed = (seed * 1000003u + 7919u * static_cast<uint32_t>(i)) & 0x7fffffffu;
            // live: the codec follows the generator, some frames at a time (the samples of its pass over the whole chunk)
            out.begin(true);
            qwen3_speech::Decoder::State state;
            const auto decode_next = [&](const std::vector<int32_t>& codes) {
                const size_t from = state.frames;
                out.add(codec_->decode_next(state, codes.data() + from * groups_, codes.size() / groups_ - from));
            };
            OnFrame on_frame;
            if (out.live())
                on_frame = [&](const std::vector<int32_t>& codes) {
                    if (out.frame(static_cast<double>(codec_->hop()) / kRate)) decode_next(codes);
                };
            const std::vector<int32_t> codes = speak(prompt(ch.text, ch.lang, p.voice, p.style), frames, chunk_seed, progress, done, total, on_frame);
            done += static_cast<int>(frames);
            const double lm_s = since(t0);
            const auto t1 = Clock::now();
            const size_t n = codes.size() / groups_;
            if (out.live()) {
                decode_next(codes);
            } else {
                const std::vector<float> a = codec_->decode(codes.data(), n, [&] {
                    return !progress || progress("decode", static_cast<int>(i), static_cast<int>(p.chunks.size()));
                });
                if (a.empty() && n) throw Cancelled();
                out.add(a);
            }
            if (i + 1 < p.chunks.size() && !out.empty()) out.add_silence(kPause);
            out.end();
            if (timing())
                std::fprintf(stderr, "  timing libra: chunk %zu (%s), %zu frames in %.2f s (%.1f ms a frame), %.2f s of audio decoded in %.2f s\n", i,
                             ch.lang.c_str(), n, lm_s, n ? lm_s * 1000.0 / static_cast<double>(n) : 0.0, n * codec_->hop() / 24000.0, since(t1));
        }
        if (out.empty()) throw std::invalid_argument("libra: the text is empty");
        return out.take();
    }

private:
    struct Chunk {
        std::string text, lang;
    };
    struct Plan {
        std::vector<Chunk> chunks;
        int32_t voice = 0;
        std::vector<int32_t> style;
    };

    // The request's checks and chunks (session.cpp's synthesize before the generation)
    Plan plan(const Request& r) const {
        if (trim(r.text).empty()) throw std::invalid_argument("Libra TTS requires text");
        if (!r.voice_audio.empty()) throw std::invalid_argument("Libra TTS speaks in its built-in voices only (no cloning)");
        Plan p;
        std::string voice = lower(r.voice);
        if (voice.empty() || voice == "default") voice = default_voice_;
        const auto v = voices_.find(voice);
        if (v == voices_.end()) throw std::invalid_argument("Unknown Libra TTS voice " + voice);
        p.voice = v->second;
        std::string lang = lower(trim(r.language));
        if (const auto f = language_names_.find(lang); f != language_names_.end()) lang = f->second;
        const bool detect = lang.empty() || lang == "auto";
        if (!detect && !languages_.count(lang)) throw std::invalid_argument("Unknown Libra TTS language " + lang);
        // the style (instruction) and the pace (speed: below 1 "slow", above 1 "fast"; it needs a style)
        std::string style = lower(trim(r.instruction));
        if (!style.empty()) {
            const auto f = styles_.find(style);
            if (f == styles_.end()) throw std::invalid_argument("Unknown Libra TTS style " + style);
            style = f->second;
        }
        if (r.speed > 0.f && r.speed != 1.f) {
            const auto f = paces_.find(r.speed < 1.f ? "slow" : "fast");
            if (style.empty() || f == paces_.end()) throw std::invalid_argument("Libra TTS pace (a speed other than 1) requires a style");
            style += ", " + f->second;
        }
        if (!style.empty()) p.style = tok_("<|im_start|>user\n" + style + "<|im_end|>\n");
        const int64_t budget = detect ? 120 : static_cast<int64_t>(std::clamp(languages_.at(lang).cps * 20.f, 20.f, 300.f));
        for (auto& t : tc::split_chunks(r.text, budget, tc::Mode::TagAware)) {
            const std::string lg = detect ? detect_language(tc::code_points_of(t)) : lang;
            if (!languages_.count(lg)) throw std::invalid_argument("Libra TTS has no detected language " + lg);
            p.chunks.push_back({std::move(t), lg});
        }
        if (p.chunks.empty()) throw std::invalid_argument("Libra TTS requires nonempty text");
        return p;
    }

    int64_t frames_for(const std::string& text, const std::string& lang) const {
        const double est = static_cast<double>(tc::code_points_of(text).size()) / static_cast<double>(languages_.at(lang).cps) * frame_rate_;
        return static_cast<int64_t>(std::min<double>(static_cast<double>(max_frames_), est * 2.5 + 75));
    }

    // session.cpp's build_prompt: the text and codec ids of the prompt (codec -1: none)
    std::pair<std::vector<int32_t>, std::vector<int32_t>> prompt(const std::string& text, const std::string& lang, int32_t voice,
                                                                 const std::vector<int32_t>& style) const {
        const std::string spoken = lang == "en" ? english_.apply(text) : text;
        const std::vector<int32_t> t = tok_("<|im_start|>assistant\n" + spoken + "<|im_end|>\n<|im_start|>assistant\n");
        const std::vector<int32_t> role{im_start_, assistant_, newline_}, tail{im_end_, newline_, im_start_, assistant_, newline_};
        if (t.size() < role.size() + tail.size() || !std::equal(role.begin(), role.end(), t.begin()) ||
            !std::equal(tail.rbegin(), tail.rend(), t.rbegin()))
            throw std::runtime_error("libra: the tokenizer did not produce the assistant template");
        std::vector<int32_t> tx = style, cx(style.size(), -1);
        tx.insert(tx.end(), role.begin(), role.end());
        cx.insert(cx.end(), role.size(), -1);
        tx.insert(tx.end(), 5, pad_);
        tx.push_back(text_bos_);
        cx.insert(cx.end(), {think_, think_bos_, languages_.at(lang).id, think_eos_, voice, codec_pad_});
        for (auto at = t.begin() + static_cast<std::ptrdiff_t>(role.size()); at != t.end() - static_cast<std::ptrdiff_t>(tail.size()); ++at) {
            if (lang == "zh") {
                const auto f = rare_text_.find(*at);
                if (f != rare_text_.end()) {
                    const std::u32string pieces = tc::code_points_of(f->second);
                    if (pieces.size() > 1 && std::all_of(pieces.begin(), pieces.end(), han)) {
                        for (const char32_t cp : pieces) {
                            const auto one = tok_(tc::utf8_of(cp));
                            tx.insert(tx.end(), one.begin(), one.end());
                        }
                        continue;
                    }
                }
            }
            tx.push_back(*at);
        }
        tx.push_back(text_eos_);
        cx.resize(tx.size(), codec_pad_);
        tx.push_back(pad_);
        cx.push_back(codec_bos_);
        return {tx, cx};
    }

    // ---- weights
    struct Emb {
        const gguf::Tensor* table = nullptr;        // [rows, width] (dense) or A [rows, rank]
        std::vector<float> b;                       // B [rank][width] (low-rank)
        size_t rows = 0, width = 0, rank = 0;
    };
    Emb embedding(const std::string& n) const {
        Emb e;
        const bool dense = g_->has_tensor(n + ".W");
        e.table = &g_->tensor(n + (dense ? ".W" : ".A"));
        e.rows = static_cast<size_t>(e.table->shape.at(0));
        if (dense) {
            e.width = static_cast<size_t>(e.table->shape.at(1));
        } else {
            e.rank = static_cast<size_t>(e.table->shape.at(1));
            const gguf::Tensor& b = g_->tensor(n + ".B");
            if (static_cast<size_t>(b.shape.at(0)) != e.rank) throw std::runtime_error("libra: " + n + "'s factors do not match");
            e.width = static_cast<size_t>(b.shape.at(1));
            e.b = g_->floats(n + ".B", e.rank * e.width);
        }
        return e;
    }
    // row id of an embedding into dst (width floats)
    void lookup(const Emb& e, int32_t id, float* dst, bool add = false) const {
        if (id < 0 || static_cast<size_t>(id) >= e.rows) throw std::runtime_error("libra: an id is out of an embedding");
        thread_local std::vector<float> a;
        if (e.rank == 0) {
            a.resize(e.width);
            cpu_decoder::detail::tensor_row(*g_, *e.table, static_cast<size_t>(id), e.width, a.data());
            for (size_t i = 0; i < e.width; ++i) dst[i] = add ? dst[i] + a[i] : a[i];
            return;
        }
        a.resize(e.rank);
        cpu_decoder::detail::tensor_row(*g_, *e.table, static_cast<size_t>(id), e.rank, a.data());
        if (!add) std::fill(dst, dst + e.width, 0.f);
        thread_local std::vector<float> acc;
        acc.assign(e.width, 0.f);
        for (size_t r = 0; r < e.rank; ++r) {
            const float v = a[r];
            const float* br = e.b.data() + r * e.width;
            for (size_t i = 0; i < e.width; ++i) acc[i] += v * br[i];
        }
        for (size_t i = 0; i < e.width; ++i) dst[i] += acc[i];
    }

    // A projection: dense .W [out, in] (+ .b) or low-rank .U / .V
    struct Proj {
        DLinear w, v;                               // v: the low-rank's V (then w is U)
        bool lowrank = false;
        size_t out = 0, in = 0;
    };
    Proj proj(const std::string& n, size_t in) {
        Proj p;
        const std::string bias = g_->has_tensor(n + ".b") ? n + ".b" : "";
        const auto q8 = [&](const std::string& t) { return g_->tensor(t).type == gguf::kQ8_0; };
        if (g_->has_tensor(n + ".W")) {
            const size_t out = static_cast<size_t>(g_->tensor(n + ".W").shape.at(0));
            p.w = cpu_decoder::make_linear(pool_, *g_, {{n + ".W", out}}, in, q8(n + ".W"), bias);
        } else {
            const size_t out = static_cast<size_t>(g_->tensor(n + ".U").shape.at(0)), rank = static_cast<size_t>(g_->tensor(n + ".U").shape.at(1));
            p.v = cpu_decoder::make_linear(pool_, *g_, {{n + ".V", rank}}, in, q8(n + ".V"));
            p.w = cpu_decoder::make_linear(pool_, *g_, {{n + ".U", out}}, rank, q8(n + ".U"), bias);
            p.lowrank = true;
        }
        p.out = p.w.out;
        p.in = in;
        return p;
    }
    // y [rows, p.out] = p(x [rows, p.in]), x rounded to bf16 for the GEMMs
    void apply(const Proj& p, const float* x, size_t rows, float* y) {
        const auto run = [&](const DLinear& L, const float* in, float* out) {
            xb_.resize(rows * L.in);
            for (size_t r = 0; r < rows; ++r) cpu_text::bf16_row(isa_, in + r * L.in, nullptr, 1.f, xb_.data() + r * L.in, L.in);
            cpu_decoder::gemm(pool_, isa_, rows, {{xb_.data(), L.in, &L, out, L.out, false}});
        };
        if (!p.lowrank) return run(p.w, x, y);
        tmp_.resize(rows * p.v.out);
        run(p.v, x, tmp_.data());
        run(p.w, tmp_.data(), y);
    }

    // text_embedding: fc2(SiLU(fc1(text_emb(ids))))
    std::vector<float> text_embedding(const std::vector<int32_t>& ids) {
        const size_t n = ids.size();
        std::vector<float> e(n * text_.width), h(n * fc1_.out), out(n * fc2_.out);
        for (size_t i = 0; i < n; ++i) lookup(text_, ids[i], e.data() + i * text_.width);
        apply(fc1_, e.data(), n, h.data());
        for (float& v : h) v = cpu_text::silu(v);
        apply(fc2_, h.data(), n, out.data());
        return out;
    }

    void load_codec(const gguf::File& g, const json& cj) {
        qwen3_speech::Config c;
        c.codebook_size = cj.at("codebook_size").get<size_t>();
        c.hidden = cj.at("hidden_size").get<size_t>();
        c.layers = cj.at("num_hidden_layers").get<size_t>();
        c.heads = c.kv_heads = cj.at("num_attention_heads").get<size_t>();
        c.head_dim = cj.at("head_dim").get<size_t>();
        c.inter = cj.at("intermediate_size").get<size_t>();
        c.quantizers = cj.at("num_quantizers").get<size_t>();
        c.window = cj.at("sliding_window").get<size_t>();
        c.eps = cj.at("rms_norm_eps").get<float>();
        c.theta = cj.at("rope_theta").get<float>();
        c.upsample_rates = cj.at("upsample_rates").get<std::vector<size_t>>();
        c.upsampling_ratios = cj.at("upsampling_ratios").get<std::vector<size_t>>();
        if (c.upsample_rates != std::vector<size_t>{8, 5, 4, 3} || c.upsampling_ratios != std::vector<size_t>{2, 2} || c.quantizers != groups_ ||
            c.codebook_size != codebook_)
            throw std::runtime_error("libra: an unsupported codec configuration");
        c.dim = static_cast<size_t>(g.tensor("codec/head.proj_first").shape.at(0));
        c.latent = static_cast<size_t>(g.tensor("codec/head.pre_conv.w").shape.at(0));
        c.decoder_dim = static_cast<size_t>(g.tensor("codec/head.conv0.w").shape.at(0));
        const size_t S = c.codebook_size, D = c.dim, H = c.hidden, L = c.latent, A = c.heads * c.head_dim, I = c.inter;
        const auto f = [&](const std::string& n, size_t count) { return g.floats("codec/" + n, count); };
        // [a][b] -> [b][a]
        const auto tr = [](const std::vector<float>& m, size_t a, size_t b) {
            std::vector<float> o(m.size());
            for (size_t i = 0; i < a; ++i)
                for (size_t j = 0; j < b; ++j) o[j * a + i] = m[i * b + j];
            return o;
        };
        // columns [c0, c0 + w) of [rows][cols] as [w][rows]
        const auto cols = [](const std::vector<float>& m, size_t rows, size_t ncols, size_t c0, size_t w) {
            std::vector<float> o(w * rows);
            for (size_t j = 0; j < w; ++j)
                for (size_t i = 0; i < rows; ++i) o[j * rows + i] = m[i * ncols + c0 + j];
            return o;
        };
        // [out][k][in] -> [out][in][k]
        const auto oki = [](const std::vector<float>& m, size_t out, size_t k, size_t in) {
            std::vector<float> o(m.size());
            for (size_t a = 0; a < out; ++a)
                for (size_t j = 0; j < k; ++j)
                    for (size_t i = 0; i < in; ++i) o[(a * in + i) * k + j] = m[(a * k + j) * in + i];
            return o;
        };
        // a transposed conv's bias, the same in each phase
        const auto tbias = [&](const std::string& n, size_t width) {
            const gguf::Tensor& t = g.tensor("codec/" + n);
            std::vector<float> v = g.floats("codec/" + n, t.count());
            if (v.size() % width) throw std::runtime_error("libra: a transposed convolution's bias");
            for (size_t i = width; i < v.size(); ++i)
                if (v[i] != v[i % width]) throw std::runtime_error("libra: an inconsistent transposed convolution bias");
            v.resize(width);
            return v;
        };
        qwen3_speech::Weights w;
        w.cb_first = f("head.cb_first", S * D);
        w.cb_rest = f("head.cb_rest", (c.quantizers - 1) * S * D);
        w.proj_first = tr(f("head.proj_first", D * H), D, H);
        w.proj_rest = tr(f("head.proj_rest", D * H), D, H);
        w.pre_w = oki(f("head.pre_conv.w", L * 3 * H), L, 3, H);
        w.pre_b = f("head.pre_conv.b", L);
        w.in_w = tr(f("head.tr.in_w", L * H), L, H);
        w.in_b = f("head.tr.in_b", H);
        for (size_t i = 0; i < c.layers; ++i) {
            const std::string p = "head.tr.layers." + std::to_string(i) + ".";
            qwen3_speech::Weights::Layer l;
            l.ln1 = f(p + "ln1", H);
            l.ln2 = f(p + "ln2", H);
            l.ls1 = f(p + "ls1", H);
            l.ls2 = f(p + "ls2", H);
            const std::vector<float> qkv = f(p + "wqkv", H * 3 * A);
            l.wq = cols(qkv, H, 3 * A, 0, A);
            l.wk = cols(qkv, H, 3 * A, A, A);
            l.wv = cols(qkv, H, 3 * A, 2 * A, A);
            l.wo = tr(f(p + "wo", A * H), A, H);
            const std::vector<float> gu = f(p + "wgu", H * 2 * I);
            l.wg = cols(gu, H, 2 * I, 0, I);
            l.wu = cols(gu, H, 2 * I, I, I);
            l.wd = tr(f(p + "wd", I * H), I, H);
            w.layers.push_back(std::move(l));
        }
        w.norm = f("head.tr.norm", H);
        w.out_w = tr(f("head.tr.out_w", H * L), H, L);
        w.out_b = f("head.tr.out_b", L);
        for (size_t i = 0; i < c.upsampling_ratios.size(); ++i) {
            const std::string p = "head.up." + std::to_string(i) + ".";
            const size_t s = c.upsampling_ratios[i];
            qwen3_speech::Weights::Up u;
            const std::vector<float> tw = f(p + "tw", L * s * L);   // [in][tap][channel]
            u.tw.resize(L * L * s);
            for (size_t in = 0; in < L; ++in)
                for (size_t ch = 0; ch < L; ++ch)
                    for (size_t tap = 0; tap < s; ++tap) u.tw[(in * L + ch) * s + tap] = tw[(in * s + tap) * L + ch];
            u.tb = tbias(p + "tb", L);
            u.dw = tr(f(p + "dw_w", 7 * L), 7, L);
            u.dw_b = f(p + "dw_b", L);
            u.ln_w = f(p + "ln_w", L);
            u.ln_b = f(p + "ln_b", L);
            u.gamma = f(p + "gamma", L);
            u.w1 = tr(f(p + "w1", L * 4 * L), L, 4 * L);
            u.b1 = f(p + "b1", 4 * L);
            u.w2 = tr(f(p + "w2", 4 * L * L), 4 * L, L);
            u.b2 = f(p + "b2", L);
            w.ups.push_back(std::move(u));
        }
        w.conv0_w = oki(f("head.conv0.w", c.decoder_dim * 7 * L), c.decoder_dim, 7, L);
        w.conv0_b = f("head.conv0.b", c.decoder_dim);
        size_t in = c.decoder_dim;
        for (size_t i = 0; i < c.upsample_rates.size(); ++i) {
            const std::string p = "body.blocks." + std::to_string(i) + ".";
            const size_t r = c.upsample_rates[i], ch = in / 2;
            qwen3_speech::Weights::Block b;
            b.a = f(p + "snake.a", in);
            b.ib = f(p + "snake.ib", in);
            const std::vector<float> ta = f(p + "tw_a", in * r * ch), tb = f(p + "tw_b", in * r * ch);
            b.up_w.resize(in * ch * 2 * r);
            for (size_t j = 0; j < in; ++j)
                for (size_t k = 0; k < ch; ++k)
                    for (size_t tap = 0; tap < r; ++tap) {
                        b.up_w[(j * ch + k) * 2 * r + tap] = ta[(j * r + tap) * ch + k];
                        b.up_w[(j * ch + k) * 2 * r + tap + r] = tb[(j * r + tap) * ch + k];
                    }
            b.up_b = tbias(p + "tb", ch);
            for (size_t u = 0; u < 3; ++u) {
                const std::string q = p + "res." + std::to_string(u) + ".";
                auto& U = b.units[u];
                U.a1 = f(q + "s1.a", ch);
                U.ib1 = f(q + "s1.ib", ch);
                U.a2 = f(q + "s2.a", ch);
                U.ib2 = f(q + "s2.ib", ch);
                const std::vector<float> c1 = f(q + "c1.w", 7 * ch * ch);   // [k][in][out]
                U.w1.resize(ch * ch * 7);
                for (size_t k = 0; k < 7; ++k)
                    for (size_t ii = 0; ii < ch; ++ii)
                        for (size_t o = 0; o < ch; ++o) U.w1[(o * ch + ii) * 7 + k] = c1[(k * ch + ii) * ch + o];
                U.b1 = f(q + "c1.b", ch);
                U.w2 = tr(f(q + "w2", ch * ch), ch, ch);                       // [in][out] -> [out][in]
                U.b2 = f(q + "b2", ch);
            }
            w.blocks.push_back(std::move(b));
            in = ch;
        }
        w.out_a = f("body.snake_out.a", in);
        w.out_ib = f("body.snake_out.ib", in);
        w.conv_out_w = f("body.conv_out.w", in * 7);
        w.conv_out_b = f("body.conv_out.b", 1);
        codec_ = std::make_unique<qwen3_speech::Decoder>(c, std::move(w));
    }

    // ---- generation: the codes [frames][groups] of a prompt; on_frame (may be empty) gets the codes so far after each frame
    std::vector<int32_t> speak(const std::pair<std::vector<int32_t>, std::vector<int32_t>>& pr, int64_t frames, uint32_t seed,
                               const Progress& progress, int done, int total, const OnFrame& on_frame) {
        const std::vector<int32_t>& tx = pr.first;
        const std::vector<int32_t>& cx = pr.second;
        const size_t P = tx.size(), D = talker_w_.d.dim, Dp = pred_w_.d.dim;
        // the prompt's rows
        std::vector<float> x = text_embedding(tx);
        for (size_t i = 0; i < P; ++i)
            if (cx[i] >= 0) lookup(codec_emb_, cx[i], x.data() + i * D, true);
        cpu_decoder::KvCache cache(talker_w_.d.layers, talker_w_.d.kv_heads, talker_w_.d.head_dim, P + static_cast<size_t>(frames) + 1);
        std::vector<float> logits(vocab_);
        talker_->forward(cache, x.data(), P, logits.data());
        std::vector<float> hidden(x.end() - static_cast<std::ptrdiff_t>(D), x.end());
        std::vector<bool> seen(vocab_, false);
        std::vector<float> scratch, sub(codebook_), row(std::max(D, Dp) * 2), pin(2 * Dp), frame(D), t(D);
        std::vector<int32_t> codes, fc(groups_);
        cpu_decoder::KvCache pc(pred_w_.d.layers, pred_w_.d.kv_heads, pred_w_.d.head_dim, groups_ + 1);
        const auto to_pred = [&](const float* in, size_t rows, float* out) {
            if (pred_proj_.out) apply(pred_proj_, in, rows, out);
            else std::copy(in, in + rows * D, out);
        };
        for (int64_t f = 0; f < frames; ++f) {
            if (progress && f % 8 == 0 && !progress("step", done + static_cast<int>(f), total)) throw Cancelled();
            for (size_t i = 0; i < vocab_; ++i) {
                const int32_t id = static_cast<int32_t>(i);
                if (id == eos_ ? f < sampling_.min_frames : (id >= suppressed_.first && id < suppressed_.second)) logits[i] = -std::numeric_limits<float>::infinity();
                else if (seen[i]) logits[i] = logits[i] < 0 ? logits[i] * sampling_.repetition : logits[i] / sampling_.repetition;
            }
            fc[0] = draw(logits, sampling_.top_k, sampling_.temperature, seed, static_cast<uint32_t>(f), 0, scratch);
            if (fc[0] == eos_) break;
            seen[static_cast<size_t>(fc[0])] = true;
            // the predictor: [proj(hidden), proj(codec_emb(code 0))], then a row per group
            std::copy(hidden.begin(), hidden.end(), row.begin());
            lookup(codec_emb_, fc[0], row.data() + D);
            to_pred(row.data(), 2, pin.data());
            pc.len = 0;
            predictor_->forward(pc, pin.data(), 2, nullptr);
            const float* state = pin.data() + Dp;
            for (size_t gi = 1; gi < groups_; ++gi) {
                apply(pred_head_[gi - 1], state, 1, sub.data());
                fc[gi] = draw(sub, sampling_.sub_top_k, sampling_.sub_temperature, seed, static_cast<uint32_t>(f), static_cast<uint32_t>(gi), scratch);
                if (gi + 1 < groups_) {
                    lookup(pred_emb_[gi - 1], fc[gi], t.data());
                    to_pred(t.data(), 1, pin.data());
                    predictor_->forward(pc, pin.data(), 1, nullptr);
                    state = pin.data();
                }
            }
            codes.insert(codes.end(), fc.begin(), fc.end());
            if (on_frame) on_frame(codes);
            if (f + 1 < frames) {
                lookup(codec_emb_, fc[0], frame.data());
                for (size_t gi = 1; gi < groups_; ++gi) lookup(pred_emb_[gi - 1], fc[gi], frame.data(), true);
                for (size_t i = 0; i < D; ++i) frame[i] += pad_emb_[i];
                talker_->forward(cache, frame.data(), 1, logits.data());
                std::copy(frame.begin(), frame.end(), hidden.begin());
            }
        }
        if (const char* dump = std::getenv("STRIXFLOW_LIBRA_DUMP"); dump && *dump) {
            if (FILE* fp = std::fopen((std::string(dump) + "/libra_codes.i32").c_str(), "wb")) {
                std::fwrite(codes.data(), 4, codes.size(), fp);
                std::fclose(fp);
            }
            if (FILE* fp = std::fopen((std::string(dump) + "/libra_prompt.i32").c_str(), "wb")) {
                std::fwrite(tx.data(), 4, tx.size(), fp);
                std::fwrite(cx.data(), 4, cx.size(), fp);
                std::fclose(fp);
            }
        }
        if (codes.empty()) throw std::runtime_error("libra: no codec frames were generated");
        return codes;
    }

    std::shared_ptr<const gguf::File> g_;
    cpu_text::Pool pool_;
    cpu_text::Isa isa_;
    Info info_;
    Tokenize tok_;
    size_t vocab_ = 0, codebook_ = 0, groups_ = 16;
    int64_t max_frames_ = 1200;
    float frame_rate_ = 12.5f;
    std::pair<int32_t, int32_t> suppressed_;
    int32_t im_start_ = 0, im_end_ = 0, assistant_ = 0, newline_ = 0, pad_ = 0, text_bos_ = 0, text_eos_ = 0;
    int32_t eos_ = 0, codec_pad_ = 0, codec_bos_ = 0, think_ = 0, think_bos_ = 0, think_eos_ = 0;
    std::map<std::string, Language> languages_;
    std::map<std::string, std::string> language_names_, styles_, paces_;
    std::map<std::string, int32_t> voices_;
    std::vector<std::string> voice_order_, style_names_;
    std::string default_voice_;
    Sampling sampling_;
    EnglishPronunciation english_;
    std::map<int32_t, std::string> rare_text_;
    cpu_decoder::Weights talker_w_, pred_w_;
    std::unique_ptr<cpu_decoder::Decoder> talker_, predictor_;
    Emb text_, codec_emb_;
    Proj fc1_, fc2_, pred_proj_;
    std::vector<Emb> pred_emb_;
    std::vector<Proj> pred_head_;
    std::vector<float> pad_emb_;
    std::unique_ptr<qwen3_speech::Decoder> codec_;
    LiveRate live_rate_{0.35};
    avector<uint16_t> xb_;
    std::vector<float> tmp_;
};

}  // namespace

bool is_libra(const gguf::File& g, std::string* why) {
    const auto no = [&](const std::string& r) {
        if (why) *why = r;
        return false;
    };
    for (const char* f : {"config.json", "tokenizer.json"})
        if (!g.has_file(f)) return no(std::string("it has no ") + f);
    try {
        const std::vector<char> b = g.file("config.json");
        const json c = json::parse(b.begin(), b.end());
        if (c.value("model_type", std::string()) != "libra-tts") return no("its config.json is not Libra TTS's");
        if (c.at("num_code_groups").get<int>() != 16 || c.at("frame_rate").get<float>() != 12.5f || c.at("sample_rate").get<int>() != 24000 ||
            c.at("predictor").at("vocab").get<int64_t>() != c.at("codebook_size").get<int64_t>())
            return no("its audio configuration is not one Libra TTS's runtime takes");
        for (const char* t : {"model/talker.0.q.U", "model/predictor.0.q.U", "model/codec_head.W", "codec/head.cb_first", "codec/body.conv_out.w"})
            if (!g.has_tensor(t)) return no(std::string("it has no ") + t);
    } catch (const std::exception& e) {
        return no(std::string("its config.json is not Libra TTS's: ") + e.what());
    }
    return true;
}

std::unique_ptr<NeuTts> make_libra(std::shared_ptr<const gguf::File> g, const MakeTokenizer& make_tokenizer) {
    return std::make_unique<LibraModel>(std::move(g), make_tokenizer);
}

}  // namespace open_diffusion::speech
