// MagpieTTS's text front end (audio.cpp's models/magpie_tts/tokenizer_text.cpp and framework/text/
// mandarin_pinyin_reader.cpp, which follow NeMo's TTS tokenizers): a chunk of text to the model's text token ids.
//
//   en, de, es, pt-BR, hi   NeMo's IPATokenizer with IpaG2p: words looked up in the language's pronunciation dictionary
//                           (the first pronunciation; English plurals and possessives from the singular), heteronyms,
//                           single letters next to another and unknown words spelt as graphemes (upper case, or the
//                           dictionary's mixed case with a "#" prefix), punctuation kept; ids offset per language
//   fr, it, vi, ko          ByT5's bytes (byte + 3, then its end id) at the language's offset
//   ar (MSA, AE, SA)        a character table
//   zh                      jieba-free pinyin: the longest phrase of pinyin_phrases.tsv, else the character's reading of
//                           pinyin_chars.tsv, each syllable to its IPA phonemes (ipa_dict) and a tone "#n"
// Each chunk's ids end with the text end id (3358) and a chunk of fewer than 4 ids between its first and the end gets
// pad ids after its first. The dictionaries are the GGUF's embedded files. Japanese is not ported (audio.cpp neither).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "text_chunking.hpp"

namespace open_diffusion::magpie_text {

constexpr int32_t kTextEos = 3358;

// The UTF-8 text as code points, each its own string
inline std::vector<std::string> chars(const std::string& t) {
    std::vector<std::string> out;
    for (size_t p = 0; p < t.size();) {
        const unsigned char c = static_cast<unsigned char>(t[p]);
        size_t w = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        w = std::min(w, t.size() - p);
        out.push_back(t.substr(p, w));
        p += w;
    }
    return out;
}

inline std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (size_t at = 0; (at = s.find(from, at)) != std::string::npos; at += to.size()) s.replace(at, from.size(), to);
    return s;
}

inline bool alnum(char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

inline std::string ascii_upper(const std::string& text) {
    static const std::map<std::string, std::string> special{{"\xC3\xA4", "\xC3\x84"}, {"\xC3\xB6", "\xC3\x96"}, {"\xC3\xBC", "\xC3\x9C"},
                                                            {"\xC3\x9F", "\xE1\xBA\x9E"}, {"\xC3\xA9", "\xC3\x89"}, {"\xC3\xA8", "\xC3\x88"},
                                                            {"\xC3\xAA", "\xC3\x8A"}, {"\xC3\xA0", "\xC3\x80"}, {"\xC3\xA1", "\xC3\x81"}};
    std::string out;
    for (const auto& ch : chars(text)) {
        if (ch.size() == 1) {
            const unsigned char c = static_cast<unsigned char>(ch[0]);
            out.push_back(c >= 'a' && c <= 'z' ? static_cast<char>(c - 32U) : static_cast<char>(c));
        } else {
            const auto f = special.find(ch);
            out += f != special.end() ? f->second : ch;
        }
    }
    return out;
}

inline std::string trim(const std::string& t) {
    const auto a = t.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    const auto b = t.find_last_not_of(" \t\r\n");
    return t.substr(a, b - a + 1);
}

inline std::vector<std::string> words_of(const std::string& t) {
    std::vector<std::string> out;
    std::istringstream in(t);
    std::string v;
    while (in >> v) out.push_back(v);
    return out;
}

inline void pad_short(std::vector<int32_t>& ids, int32_t pad) {
    constexpr size_t kMin = 4;
    if (ids.size() < 2 || ids.back() != kTextEos) return;
    const size_t middle = ids.size() - 2;
    if (middle >= kMin) return;
    ids.insert(ids.begin() + 1, kMin - middle, pad);
}

// ---------------------------------------------------------------------------------------------------- IPA

struct IpaConfig {
    std::string name;
    int32_t offset = 0;
    std::string dict, heteronyms, locale = "en-US", grapheme_case = "upper", grapheme_prefix;
    bool pad_with_space = false;
};

inline std::vector<std::string> ipa_tokens(const std::string& n) {
    if (n == "english_phoneme")
        return {"!", "\"", "'", "(", ")", ",", "-", ".", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "?", "A", "B", "C",
                "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "]",
                "a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "p", "s", "t", "u", "v", "w", "z", "{", "}", "\xC3\x80",
                "\xC3\x89", "\xC3\xA6", "\xC3\xB0", "\xC5\x8B", "\xC9\x91", "\xC9\x94", "\xC9\x99", "\xC9\x9A", "\xC9\x9B", "\xC9\x9D",
                "\xC9\xA1", "\xC9\xAA", "\xC9\xB9", "\xCA\x83", "\xCA\x8A", "\xCA\x8C", "\xCA\x92", "\xCB\x88", "\xCB\x8C", "\xCE\xB8", " ",
                "<pad>", "<oov>"};
    if (n == "german_phoneme")
        return {"!", "\"", "#A", "#B", "#C", "#D", "#E", "#F", "#G", "#H", "#I", "#J", "#K", "#L", "#M", "#N", "#O", "#P", "#Q", "#R", "#S",
                "#T", "#U", "#V", "#W", "#X", "#Y", "#Z", "#a", "#b", "#c", "#d", "#e", "#f", "#g", "#h", "#i", "#j", "#k", "#l", "#m", "#n",
                "#o", "#p", "#q", "#r", "#s", "#t", "#u", "#v", "#w", "#x", "#y", "#z", "#\xC3\x84", "#\xC3\x85", "#\xC3\x96", "#\xC3\x9C",
                "#\xC3\x9F", "#\xC3\xA0", "#\xC3\xA1", "#\xC3\xA4", "#\xC3\xA5", "#\xC3\xA7", "#\xC3\xA8", "#\xC3\xA9", "#\xC3\xAA",
                "#\xC3\xAB", "#\xC3\xAD", "#\xC3\xB3", "#\xC3\xB6", "#\xC3\xB8", "#\xC3\xBC", "'", "(", ")", ",", "-", ".", "/", "1", ":",
                ";", "?", "[", "]", "a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "v", "w", "x",
                "y", "z", "{", "}", "\xC2\xAB", "\xC2\xBB", "\xC3\xA7", "\xC3\xB0", "\xC3\xB8", "\xC5\x8B", "\xC5\x93", "\xC9\x90",
                "\xC9\x91", "\xC9\x92", "\xC9\x94", "\xC9\x99", "\xC9\x9B", "\xC9\x9C", "\xC9\xA1", "\xC9\xAA", "\xC9\xB9", "\xC9\xBE",
                "\xCA\x83", "\xCA\x8A", "\xCA\x8C", "\xCA\x92", "\xCB\x88", "\xCB\x8C", "\xCB\x90", "\xCC\x83", "\xCE\xB8", "\xE2\x80\x92",
                "\xE2\x80\x93", "\xE2\x80\x94", "\xE2\x80\x98", "\xE2\x80\x9A", "\xE2\x80\x9C", "\xE2\x80\x9E", "\xE2\x80\xB9",
                "\xE2\x80\xBA", " ", "<pad>", "<oov>"};
    if (n == "spanish_phoneme")
        return {"!", "\"", "'", "(", ")", ",", "-", ".", "/", ":", ";", "?", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
                "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "]", "a", "b", "d", "e", "f", "h", "i", "j", "k", "l",
                "m", "n", "o", "p", "r", "s", "t", "u", "w", "x", "{", "}", "\xC2\xA1", "\xC2\xAB", "\xC2\xBB", "\xC2\xBF", "\xC3\x81",
                "\xC3\x87", "\xC3\x89", "\xC3\x8D", "\xC3\x8E", "\xC3\x91", "\xC3\x93", "\xC3\x96", "\xC3\x9A", "\xC3\x9C", "\xC3\x9D",
                "\xC3\xB0", "\xC5\x8B", "\xC9\x9B", "\xC9\x9F", "\xC9\xA1", "\xC9\xA3", "\xC9\xAA", "\xC9\xB2", "\xC9\xBE", "\xCA\x83",
                "\xCA\x8A", "\xCA\x8E", "\xCA\x92", "\xCA\x9D", "\xCB\x88", "\xCB\x8C", "\xCB\x90", "\xCC\xAF", "\xCD\xA1", "\xCE\xB2",
                "\xCE\xB8", "\xE2\x80\xB9", "\xE2\x80\xBA", " ", "<pad>", "<oov>"};
    if (n == "portuguese_Brazilian_phoneme")
        return {"!", "\"", "#A", "#B", "#C", "#D", "#E", "#F", "#G", "#H", "#I", "#J", "#K", "#L", "#M", "#N", "#O", "#P", "#Q", "#R", "#S",
                "#T", "#U", "#V", "#W", "#X", "#Y", "#Z", "#\xC3\x80", "#\xC3\x81", "#\xC3\x82", "#\xC3\x83", "#\xC3\x87", "#\xC3\x89",
                "#\xC3\x8A", "#\xC3\x8D", "#\xC3\x93", "#\xC3\x94", "#\xC3\x95", "#\xC3\x9A", "#\xC3\x9C", "'", "(", ")", ",", "-", ".", "/",
                ":", ";", "?", "[", "]", "a", "b", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "p", "r", "s", "t", "u", "v", "w",
                "x", "y", "z", "{", "}", "\xC3\xB0", "\xC3\xB5", "\xC4\xA9", "\xC5\x8B", "\xC5\xA9", "\xC9\x90", "\xC9\x91", "\xC9\x92",
                "\xC9\x94", "\xC9\x99", "\xC9\x9B", "\xC9\x9C", "\xC9\xA1", "\xC9\xAA", "\xC9\xB2", "\xC9\xB9", "\xC9\xBE", "\xCA\x81",
                "\xCA\x83", "\xCA\x8A", "\xCA\x8C", "\xCA\x8E", "\xCA\x92", "\xCA\xB2", "\xCB\x88", "\xCB\x8C", "\xCB\x90", "\xCC\x83",
                "\xCE\xB8", "\xE1\xBA\xBD", " ", "<pad>", "<oov>"};
    if (n == "hindi_phoneme")
        return {"!", "\"", "'", "(", ")", ",", "-", ".", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ";", "?", "A", "B", "C",
                "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "[", "]",
                "a", "b", "c", "d", "e", "f", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "z", "{",
                "}", "\xC3\x80", "\xC3\x89", "\xC3\xA3", "\xC3\xA6", "\xC3\xB0", "\xC3\xB5", "\xC4\xA9", "\xC5\x8B", "\xC5\xA9", "\xC9\x91",
                "\xC9\x94", "\xC9\x96", "\xC9\x99", "\xC9\x9A", "\xC9\x9B", "\xC9\x9D", "\xC9\x9F", "\xC9\xA1", "\xC9\xA3", "\xC9\xAA",
                "\xC9\xAD", "\xC9\xB2", "\xC9\xB3", "\xC9\xB9", "\xC9\xBE", "\xCA\x82", "\xCA\x83", "\xCA\x88", "\xCA\x8A", "\xCA\x8B",
                "\xCA\x8C", "\xCA\x92", "\xCA\xB0", "\xCB\x88", "\xCB\x8C", "\xCB\x90", "\xCC\x83", "\xCC\xA9", "\xCE\xB8", "\xCF\x87",
                "\xE0\xA4\x81", "\xE0\xA4\x82", "\xE0\xA4\x83", "\xE0\xA4\x85", "\xE0\xA4\x86", "\xE0\xA4\x87", "\xE0\xA4\x88",
                "\xE0\xA4\x89", "\xE0\xA4\x8A", "\xE0\xA4\x8B", "\xE0\xA4\x8C", "\xE0\xA4\x8D", "\xE0\xA4\x8E", "\xE0\xA4\x8F",
                "\xE0\xA4\x90", "\xE0\xA4\x91", "\xE0\xA4\x93", "\xE0\xA4\x94", "\xE0\xA4\x95", "\xE0\xA4\x96", "\xE0\xA4\x97",
                "\xE0\xA4\x98", "\xE0\xA4\x99", "\xE0\xA4\x9A", "\xE0\xA4\x9B", "\xE0\xA4\x9C", "\xE0\xA4\x9D", "\xE0\xA4\x9E",
                "\xE0\xA4\x9F", "\xE0\xA4\xA0", "\xE0\xA4\xA1", "\xE0\xA4\xA2", "\xE0\xA4\xA3", "\xE0\xA4\xA4", "\xE0\xA4\xA5",
                "\xE0\xA4\xA6", "\xE0\xA4\xA7", "\xE0\xA4\xA8", "\xE0\xA4\xA9", "\xE0\xA4\xAA", "\xE0\xA4\xAB", "\xE0\xA4\xAC",
                "\xE0\xA4\xAD", "\xE0\xA4\xAE", "\xE0\xA4\xAF", "\xE0\xA4\xB0", "\xE0\xA4\xB1", "\xE0\xA4\xB2", "\xE0\xA4\xB3",
                "\xE0\xA4\xB4", "\xE0\xA4\xB5", "\xE0\xA4\xB6", "\xE0\xA4\xB7", "\xE0\xA4\xB8", "\xE0\xA4\xB9", "\xE0\xA4\xBA",
                "\xE0\xA4\xBC", "\xE0\xA4\xBD", "\xE0\xA4\xBE", "\xE0\xA4\xBF", "\xE0\xA5\x80", "\xE0\xA5\x81", "\xE0\xA5\x82",
                "\xE0\xA5\x83", "\xE0\xA5\x85", "\xE0\xA5\x86", "\xE0\xA5\x87", "\xE0\xA5\x88", "\xE0\xA5\x89", "\xE0\xA5\x8A",
                "\xE0\xA5\x8B", "\xE0\xA5\x8C", "\xE0\xA5\x8D", "\xE0\xA5\x90", "\xE0\xA5\x93", "\xE0\xA5\xA0", "\xE0\xA5\xA1",
                "\xE0\xA5\xA2", "\xE0\xA5\xA4", "\xE0\xA5\xA5", "\xE0\xA5\xB0", "\xE1\xBA\xBD", " ", "<pad>", "<oov>"};
    throw std::runtime_error("magpie: no IPA token table for " + n);
}

inline std::set<std::string> ipa_punct(const std::string& locale) {
    std::set<std::string> p{"!", "\"", "(", ")", ",", "-", ".", "/", ":", ";", "?", "[", "]", "{", "}"};
    if (locale == "de-DE" || locale == "es-ES")
        for (const char* s : {"\xC2\xAB", "\xC2\xBB", "\xE2\x80\xB9", "\xE2\x80\xBA"}) p.insert(s);
    if (locale == "de-DE") {
        for (const char* s : {"\xE2\x80\x9E", "\xE2\x80\x9C", "\xE2\x80\x9A", "\xE2\x80\x98", "\xE2\x80\x92", "\xE2\x80\x93", "\xE2\x80\x94"}) p.insert(s);
    } else if (locale == "es-ES") {
        for (const char* s : {"\xC2\xBF", "\xC2\xA1"}) p.insert(s);
    }
    return p;
}

inline bool ipa_config(const std::string& lang, IpaConfig& c) {
    if (lang == "en") c = {"english_phoneme", 0, "ipa_cmudict", "heteronyms-052722", "en-US", "upper", "", false};
    else if (lang == "de") c = {"german_phoneme", 583, "de_nv230119.dict", "de_nv230119.heteronym", "de-DE", "mixed", "#", true};
    else if (lang == "es") c = {"spanish_phoneme", 480, "es_ES_nv230301.dict", "", "es-ES", "upper", "", true};
    else if (lang == "pt-BR") c = {"portuguese_Brazilian_phoneme", 1017, "pt_br_prondict", "", "pt-BR", "upper", "#", true};
    else if (lang == "hi") c = {"hindi_phoneme", 1128, "hindi_phoneme_merged_phoneme_dict", "", "hi-IN", "upper", "", true};
    else return false;
    return true;
}

// A file of the model's embedded files whose name holds `hint` (the first by name, as a folder listing gives them)
using FindFile = std::function<std::string(const std::string& hint)>;

class IpaTokenizer {
public:
    IpaTokenizer(const FindFile& find, IpaConfig c) : c_(std::move(c)) {
        const std::string dict = find(c_.dict);
        if (dict.empty()) throw std::runtime_error("magpie: the dictionary " + c_.dict + " is missing");
        punct_ = ipa_punct(c_.locale);
        if (!c_.heteronyms.empty()) {
            std::istringstream in(find(c_.heteronyms));
            for (std::string line; std::getline(in, line);) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                line = trim(line);
                if (!line.empty()) heteronyms_.insert(cased(line));
            }
        }
        std::istringstream in(dict);
        for (std::string line; std::getline(in, line);) {
            if (line.empty()) continue;
            if (line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            const unsigned char first = static_cast<unsigned char>(line[0]);
            if (!(first == '\'' || first >= 0x80U || alnum(static_cast<char>(first)))) continue;
            std::istringstream ls(line);
            std::string word, pron;
            ls >> word;
            std::getline(ls, pron);
            if (word.empty() || pron.empty()) continue;
            // "(N)" alternates removed
            std::string w;
            for (size_t i = 0; i < word.size();) {
                if (word[i] == '(') {
                    size_t j = i + 1;
                    while (j < word.size() && word[j] >= '0' && word[j] <= '9') ++j;
                    if (j > i + 1 && j < word.size() && word[j] == ')') {
                        i = j + 1;
                        continue;
                    }
                }
                w += word[i++];
            }
            w = cased(w);
            pron.erase(std::remove_if(pron.begin(), pron.end(), [](unsigned char ch) { return ch == ' ' || ch == '\t'; }), pron.end());
            const auto pc = chars(pron);
            dict_[w].push_back(pc);
            if (c_.grapheme_case == "mixed") {
                const std::string up = ascii_upper(w);
                if (up != w) dict_[up].push_back(pc);
            }
        }
        tokens_ = ipa_tokens(c_.name);
        for (size_t i = 0; i < tokens_.size(); ++i) id_[tokens_[i]] = static_cast<int32_t>(i);
        token_set_.insert(tokens_.begin(), tokens_.end());
    }

    std::vector<int32_t> encode(const std::string& raw) const {
        const std::string text = replace_all(raw, "\xE2\x80\x99", "'");
        const auto pieces = lexical_pieces(text);
        std::vector<std::string> g2p;
        for (size_t i = 0; i < pieces.size(); ++i) {
            const auto& p = pieces[i];
            if (p == " ") {
                g2p.push_back(p);
            } else if (is_word_piece(p)) {
                const bool single = is_single_piece(p) && !adjacent_single(pieces, i);
                const auto parsed = parse_word(p, single);
                g2p.insert(g2p.end(), parsed.begin(), parsed.end());
            } else {
                const auto cs = chars(p);
                g2p.insert(g2p.end(), cs.begin(), cs.end());
            }
        }
        std::vector<std::string> symbols;
        for (const auto& s : g2p) {
            if (s == " " && !symbols.empty() && symbols.back() != " ") symbols.push_back(s);
            else if (token_set_.count(s) || punct_.count(s)) symbols.push_back(s);
        }
        while (!symbols.empty() && symbols.back() == " ") symbols.pop_back();
        if (c_.pad_with_space) {
            symbols.insert(symbols.begin(), " ");
            symbols.push_back(" ");
        }
        std::vector<int32_t> ids;
        for (const auto& s : symbols) {
            const auto f = id_.find(s);
            if (f != id_.end()) ids.push_back(c_.offset + f->second);
        }
        return ids;
    }

    int32_t pad_id() const { return c_.offset + id_.at("<pad>"); }

private:
    std::string cased(const std::string& t) const { return c_.grapheme_case == "upper" ? ascii_upper(t) : t; }

    static bool space(const std::string& c) { return c == " " || c == "\t" || c == "\n" || c == "\r"; }
    static bool word_char(const std::string& c) {
        if (c.size() == 1) return alnum(c[0]) || c[0] == '\'' || c[0] == '-';
        static const std::unordered_set<std::string> punct = {
            "\xC2\xA1", "\xC2\xAB", "\xC2\xBB", "\xC2\xBF", "\xE2\x80\x98", "\xE2\x80\x99", "\xE2\x80\x9A", "\xE2\x80\x9C",
            "\xE2\x80\x9D", "\xE2\x80\x9E", "\xE2\x80\xB9", "\xE2\x80\xBA", "\xE2\x80\x92", "\xE2\x80\x93", "\xE2\x80\x94"};
        return !space(c) && punct.count(c) == 0;
    }
    static bool is_word_piece(const std::string& p) {
        for (const auto& c : chars(p))
            if (word_char(c) && c != "-") return true;
        return false;
    }
    static bool is_single_piece(const std::string& p) {
        const auto cs = chars(p);
        return cs.size() == 1 && word_char(cs.front()) && cs.front() != "'" && cs.front() != "-";
    }
    static bool adjacent_single(const std::vector<std::string>& ps, size_t i) {
        if (i >= 2 && ps[i - 1] == " " && is_single_piece(ps[i - 2])) return true;
        return i + 2 < ps.size() && ps[i + 1] == " " && is_single_piece(ps[i + 2]);
    }
    static std::vector<std::string> lexical_pieces(const std::string& text) {
        std::vector<std::string> pieces;
        std::string cur;
        int kind = 0;   // 0 none, 1 word, 2 other
        for (const auto& c : chars(text)) {
            if (space(c)) {
                if (!cur.empty()) {
                    pieces.push_back(cur);
                    cur.clear();
                }
                if (pieces.empty() || pieces.back() != " ") pieces.push_back(" ");
                kind = 0;
                continue;
            }
            const int k = word_char(c) ? 1 : 2;
            if (k != kind && !cur.empty()) {
                pieces.push_back(cur);
                cur = c;
            } else {
                cur += c;
            }
            kind = k;
        }
        if (!cur.empty()) pieces.push_back(cur);
        return pieces;
    }
    std::vector<std::string> graphemes(const std::string& w) const {
        std::vector<std::string> out;
        for (const auto& c : chars(w)) out.push_back(c_.grapheme_prefix + c);
        return out;
    }
    std::vector<std::string> direct(const std::string& word, bool& handled, bool single) const {
        handled = true;
        const auto cs = chars(word);
        bool has = false;
        for (const auto& c : cs)
            if (c.size() != 1 || alnum(c[0])) {
                has = true;
                break;
            }
        if (!has) return cs;
        if (cs.size() == 1 && word_char(cs.front()) && !single) return graphemes(word);
        if (heteronyms_.count(word)) return graphemes(word);
        if (c_.locale == "en-US") {
            const auto suffix = [&](const std::string& s) -> std::vector<std::string> {
                if (word.size() <= s.size() || word.rfind(s) != word.size() - s.size() || dict_.count(word)) return {};
                const std::string base = word.substr(0, word.size() - s.size());
                const auto it = dict_.find(base);
                if (it == dict_.end()) return {};
                auto out = it->second.front();
                out.push_back("z");
                return out;
            };
            auto out = suffix("'S");
            if (!out.empty()) return out;
            out = suffix("S");
            if (!out.empty()) return out;
        }
        auto it = dict_.find(word);
        if (it != dict_.end()) return it->second.front();
        if (c_.grapheme_case == "mixed") {
            it = dict_.find(ascii_upper(word));
            if (it != dict_.end()) return it->second.front();
        }
        handled = false;
        return graphemes(word);
    }
    std::vector<std::string> parse_word(const std::string& word, bool single) const {
        const std::string w = cased(word);
        bool handled = false;
        auto out = direct(w, handled, single);
        if (!handled && w.find('-') != std::string::npos) {
            std::vector<std::string> joined;
            std::stringstream ss(w);
            bool first = true;
            for (std::string sub; std::getline(ss, sub, '-');) {
                if (sub.empty()) continue;
                bool h = false;
                auto so = direct(sub, h, single);
                if (!first) joined.push_back("-");
                joined.insert(joined.end(), so.begin(), so.end());
                first = false;
            }
            if (!joined.empty()) return joined;
        }
        return out;
    }

    IpaConfig c_;
    std::map<std::string, std::vector<std::vector<std::string>>> dict_;
    std::unordered_set<std::string> heteronyms_, token_set_;
    std::set<std::string> punct_;
    std::vector<std::string> tokens_;
    std::unordered_map<std::string, int32_t> id_;
};

// ---------------------------------------------------------------------------------------------------- Arabic, ByT5

inline std::vector<std::string> arabic_tokens() {
    std::vector<std::string> t = {" "};
    const char* letters[] = {"\xD8\xA1", "\xD8\xA2", "\xD8\xA3", "\xD8\xA5", "\xD8\xA4", "\xD8\xA6", "\xD8\xA7", "\xD8\xA8", "\xD8\xA9",
                             "\xD8\xAA", "\xD8\xAB", "\xD8\xAC", "\xD8\xAD", "\xD8\xAE", "\xD8\xAF", "\xD8\xB0", "\xD8\xB1", "\xD8\xB2",
                             "\xD8\xB3", "\xD8\xB4", "\xD8\xB5", "\xD8\xB6", "\xD8\xB7", "\xD8\xB8", "\xD8\xB9", "\xD8\xBA", "\xD9\x81",
                             "\xD9\x82", "\xD9\x83", "\xD9\x84", "\xD9\x85", "\xD9\x86", "\xD9\x87", "\xD9\x88", "\xD9\x89", "\xD9\x8A",
                             "\xD9\x8B", "\xD9\x8C", "\xD9\x8D", "\xD9\x8E", "\xD9\x8F", "\xD9\x90", "\xD9\x91", "\xD9\xB0", "\xD9\x92"};
    for (int rep = 0; rep < 2; ++rep)
        for (const char* l : letters) t.push_back(l);
    for (char c = 'a'; c <= 'z'; ++c) t.push_back(std::string(1, c));
    for (char c = 'A'; c <= 'Z'; ++c) t.push_back(std::string(1, c));
    for (const char* s : {"'", "!", "\"", "(", ")", ",", "-", ".", "/", ":", ";", "?", "[", "]", "{", "}", "\xD8\x8C", "\xD8\x9B", "\xD8\x9F",
                          "<pad>", "<oov>"})
        t.push_back(s);
    return t;
}

inline std::vector<int32_t> encode_chars(const std::string& text, const std::vector<std::string>& tokens, int32_t offset) {
    std::unordered_map<std::string, int32_t> id;
    for (size_t i = 0; i < tokens.size(); ++i) id[tokens[i]] = static_cast<int32_t>(i);
    std::vector<std::string> sy;
    for (const auto& c : chars(replace_all(text, "\xE2\x80\x99", "'"))) {
        if (c == " ") {
            if (!sy.empty() && sy.back() != " ") sy.push_back(c);
        } else if (id.count(c)) {
            sy.push_back(c);
        }
    }
    while (!sy.empty() && sy.back() == " ") sy.pop_back();
    sy.insert(sy.begin(), " ");
    sy.push_back(" ");
    std::vector<int32_t> ids;
    for (const auto& s : sy) ids.push_back(offset + id.at(s));
    return ids;
}

// ---------------------------------------------------------------------------------------------------- Mandarin

inline char32_t code_point(const std::string& c) {
    const auto cp = text_chunking::code_points_of(c);
    return cp.empty() ? 0 : cp[0];
}

inline bool mandarin_char(char32_t c) {
    static const std::pair<char32_t, char32_t> ranges[] = {
        {0x3007, 0x3007}, {0xE815, 0xE864}, {0x3400, 0x4DBF}, {0x4E00, 0x9FFF}, {0xF900, 0xFAFF}, {0x20000, 0x2A6DF}, {0x2A703, 0x2B73F},
        {0x2B740, 0x2B81D}, {0x2B825, 0x2BF6E}, {0x2C029, 0x2CE93}, {0x2D016, 0x2D016}, {0x2D11B, 0x2EBD9}, {0x2F80A, 0x2FA1F},
        {0x30000, 0x3134A}, {0x31350, 0x32389}};
    for (const auto& r : ranges)
        if (c >= r.first && c <= r.second) return true;
    return false;
}

class MandarinTokenizer {
public:
    MandarinTokenizer(const std::string& chars_tsv, const std::string& phrases_tsv, const std::string& ipa_dict) {
        std::istringstream ci(chars_tsv);
        for (std::string line; std::getline(ci, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.front() == '#') continue;
            const auto tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("magpie: pinyin_chars.tsv has a line without a tab");
            std::string hex = line.substr(0, tab);
            if (hex.size() > 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex = hex.substr(2);
            characters_[static_cast<char32_t>(std::stoul(hex, nullptr, 16))] = line.substr(tab + 1);
        }
        std::istringstream pi(phrases_tsv);
        for (std::string line; std::getline(pi, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line.front() == '#') continue;
            const auto tab = line.find('\t');
            if (tab == std::string::npos) throw std::runtime_error("magpie: pinyin_phrases.tsv has a line without a tab");
            const std::string phrase = line.substr(0, tab);
            auto sy = words_of(line.substr(tab + 1));
            const size_t n = chars(phrase).size();
            if (n == 0 || n != sy.size()) throw std::runtime_error("magpie: a pinyin phrase without one reading a character");
            max_phrase_ = std::max(max_phrase_, n);
            phrases_[phrase] = std::move(sy);
        }
        std::istringstream di(ipa_dict);
        for (std::string line; std::getline(di, line);) {
            if (line.empty() || line.rfind(";;;", 0) == 0) continue;
            if (line.back() == '\r') line.pop_back();
            const auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            std::string s = line.substr(0, tab), p = line.substr(tab + 1);
            for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            for (char& ch : p) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            phonemes_[s] = words_of(p);
        }
        const std::vector<std::string> tokens = {
            " ", "a", "ai", "au", "e", "ei", "f", "i", "j", "k", "k\xCA\xB0", "l", "m", "n", "o", "ou", "p", "p\xCA\xB0", "s", "t", "ts",
            "ts\xCA\xB0", "t\xC9\x95", "t\xC9\x95\xCA\xB0", "t\xCA\xB0", "u", "w", "x", "y", "\xC5\x8B", "\xC9\x95", "\xC9\x99", "\xC9\x9A",
            "\xC9\x9B", "\xC9\xA4", "\xC9\xA5", "\xCA\x82", "\xCA\x88\xCA\x82", "\xCA\x88\xCA\x82\xCA\xB0", "\xCA\x8A", "\xCA\x90", "#1",
            "#2", "#3", "#4", "#5", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U",
            "V", "W", "X", "Y", "Z", "'", "\xEF\xBC\x8C", "\xE3\x80\x82", "\xEF\xBC\x9F", "\xEF\xBC\x81", "\xEF\xBC\x9B", "\xEF\xBC\x9A",
            "\xE3\x80\x81", "\xE2\x80\x98", "\xE2\x80\x99", "\xE2\x80\x9C", "\xE2\x80\x9D", "\xEF\xBC\x88", "\xEF\xBC\x89", "\xE3\x80\x90",
            "\xE3\x80\x91", "\xE3\x80\x8C", "\xE3\x80\x8D", "\xE3\x80\x8A", "\xE3\x80\x8B", ",", ".", "!", "?", "-", ":", ";", "/", "\"", "(",
            ")", "[", "]", "{", "}", "<pad>", "<oov>"};
        for (size_t i = 0; i < tokens.size(); ++i) id_[tokens[i]] = 733 + static_cast<int32_t>(i);
    }

    std::vector<int32_t> encode(const std::string& raw) const {
        std::vector<std::string> pinyin;
        const auto cs = chars(ascii_upper(raw));
        for (size_t b = 0; b < cs.size();) {
            const bool h = mandarin_char(code_point(cs[b]));
            size_t e = b + 1;
            while (e < cs.size() && mandarin_char(code_point(cs[e])) == h) ++e;
            if (h) {
                const auto r = read(std::vector<std::string>(cs.begin() + static_cast<std::ptrdiff_t>(b), cs.begin() + static_cast<std::ptrdiff_t>(e)));
                pinyin.insert(pinyin.end(), r.begin(), r.end());
            } else {
                for (size_t i = b; i < e; ++i) pinyin.push_back(cs[i]);
            }
            b = e;
        }
        std::vector<std::string> sy;
        for (const auto& v : pinyin) {
            if (!v.empty() && v.back() >= '1' && v.back() <= '5') {
                const auto f = phonemes_.find(v.substr(0, v.size() - 1));
                if (f == phonemes_.end()) continue;
                sy.insert(sy.end(), f->second.begin(), f->second.end());
                sy.push_back("#" + v.substr(v.size() - 1));
            } else {
                sy.push_back(v);
            }
        }
        std::vector<std::string> kept;
        for (const auto& s : sy) {
            if (s == " ") {
                if (!kept.empty() && kept.back() != " ") kept.push_back(s);
            } else if (id_.count(s)) {
                kept.push_back(s);
            }
        }
        while (!kept.empty() && kept.back() == " ") kept.pop_back();
        kept.insert(kept.begin(), " ");
        kept.push_back(" ");
        std::vector<int32_t> ids;
        for (const auto& s : kept) ids.push_back(id_.at(s));
        return ids;
    }

    int32_t pad_id() const { return id_.at("<pad>"); }

private:
    // mandarin_pinyin_reader.cpp's read_text: the longest phrase at each position, else the character's reading, else
    // the character itself
    std::vector<std::string> read(const std::vector<std::string>& cs) const {
        std::vector<std::string> out;
        for (size_t p = 0; p < cs.size();) {
            size_t len = 0;
            const std::vector<std::string>* m = nullptr;
            std::string cand;
            const size_t limit = p + std::min(max_phrase_, cs.size() - p);
            for (size_t c = p; c < limit; ++c) {
                cand += cs[c];
                const auto f = phrases_.find(cand);
                if (f != phrases_.end()) {
                    len = c - p + 1;
                    m = &f->second;
                }
            }
            if (m) {
                out.insert(out.end(), m->begin(), m->end());
                p += len;
            } else {
                const auto f = characters_.find(code_point(cs[p]));
                if (f != characters_.end() && f->second.empty()) throw std::runtime_error("magpie: an empty character reading");
                out.push_back(f == characters_.end() ? cs[p] : f->second);
                ++p;
            }
        }
        return out;
    }

    std::unordered_map<char32_t, std::string> characters_;
    std::unordered_map<std::string, std::vector<std::string>> phrases_, phonemes_;
    size_t max_phrase_ = 0;
    std::unordered_map<std::string, int32_t> id_;
};

// ---------------------------------------------------------------------------------------------------- the front end

// The language as tokenizer_text.cpp's normalize_language: "en" for none, pt / ar variants, the region dropped
inline std::string normalize_language(std::string l) {
    if (l.empty()) return "en";
    std::replace(l.begin(), l.end(), '_', '-');
    for (char& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (l == "pt" || l == "pt-br" || l == "pt-brasil" || l == "portuguese") return "pt-BR";
    if (l == "ar" || l == "ar-msa" || l == "arabic") return "ar-MSA";
    if (l == "ar-ae") return "ar-AE";
    if (l == "ar-sa") return "ar-SA";
    const auto dash = l.find('-');
    if (dash != std::string::npos) l.resize(dash);
    return l;
}

inline const std::vector<std::string>& languages() {
    static const std::vector<std::string> l = {"ar-AE", "ar-MSA", "ar-SA", "de", "en", "es", "fr", "hi", "it", "ko", "pt-BR", "vi", "zh"};
    return l;
}

class FrontEnd {
public:
    // read(name) gives an embedded file's bytes ("" when missing); names: the embedded files' names
    FrontEnd(std::function<std::string(const std::string&)> read, std::vector<std::string> names)
        : read_(std::move(read)), names_(std::move(names)) {
        std::sort(names_.begin(), names_.end());
    }

    // The most code points of a chunk
    static int64_t budget(const std::string& language) {
        const std::string lang = normalize_language(language);
        return lang == "zh" || lang == "ko" ? 100 : 300;
    }

    // The chunks of a text (Default mode, 300 code points, 100 for zh and ko) and each chunk's ids
    std::vector<std::vector<int32_t>> tokenize(const std::string& text, const std::string& language) const {
        const std::string lang = normalize_language(language);
        auto units = text_chunking::split_chunks(text, budget(lang), text_chunking::Mode::Default);
        if (units.empty()) units = {text};
        std::vector<std::vector<int32_t>> out;
        int32_t offset = 0;
        if (lang == "ar-AE" || lang == "ar-SA" || lang == "ar-MSA") {
            offset = lang == "ar-AE" ? 1329 : lang == "ar-SA" ? 1493 : 1657;
            const auto tokens = arabic_tokens();
            const int32_t pad = offset + static_cast<int32_t>(std::find(tokens.begin(), tokens.end(), "<pad>") - tokens.begin());
            for (const auto& u : units) {
                auto ids = encode_chars(u, tokens, offset);
                ids.push_back(kTextEos);
                pad_short(ids, pad);
                out.push_back(std::move(ids));
            }
        } else if (lang == "zh") {
            const MandarinTokenizer& t = mandarin();
            for (const auto& u : units) {
                auto ids = t.encode(u);
                ids.push_back(kTextEos);
                pad_short(ids, t.pad_id());
                out.push_back(std::move(ids));
            }
        } else if (lang == "fr" || lang == "it" || lang == "vi" || lang == "ko") {
            offset = lang == "fr" ? 1821 : lang == "it" ? 2205 : lang == "vi" ? 2589 : 2973;
            for (const auto& u : units) {
                std::vector<int32_t> ids;
                for (const unsigned char b : u) ids.push_back(offset + 3 + static_cast<int32_t>(b));
                ids.push_back(offset + 1);
                ids.push_back(kTextEos);
                pad_short(ids, offset);
                out.push_back(std::move(ids));
            }
        } else {
            IpaConfig c;
            if (!ipa_config(lang, c)) throw std::invalid_argument("MagpieTTS does not speak " + language);
            const IpaTokenizer& t = ipa(lang, c);
            for (const auto& u : units) {
                auto ids = t.encode(u);
                ids.push_back(kTextEos);
                pad_short(ids, t.pad_id());
                out.push_back(std::move(ids));
            }
        }
        return out;
    }

private:
    std::string find(const std::string& hint) const {
        for (const auto& n : names_) {
            const auto slash = n.find_last_of('/');
            const std::string base = slash == std::string::npos ? n : n.substr(slash + 1);
            if (slash == std::string::npos && base.find(hint) != std::string::npos) return read_(n);
        }
        return {};
    }
    const IpaTokenizer& ipa(const std::string& lang, const IpaConfig& c) const {
        auto it = ipa_.find(lang);
        if (it == ipa_.end()) it = ipa_.emplace(lang, std::make_unique<IpaTokenizer>([this](const std::string& h) { return find(h); }, c)).first;
        return *it->second;
    }
    const MandarinTokenizer& mandarin() const {
        if (!mandarin_) {
            const std::string chars_tsv = read_("mandarin_data/pinyin_chars.tsv"), phrases = read_("mandarin_data/pinyin_phrases.tsv");
            const std::string dict = find("ipa_dict");
            if (chars_tsv.empty() || phrases.empty() || dict.empty()) throw std::runtime_error("magpie: the Mandarin tokenizer's data is missing");
            mandarin_ = std::make_unique<MandarinTokenizer>(chars_tsv, phrases, dict);
        }
        return *mandarin_;
    }

    std::function<std::string(const std::string&)> read_;
    std::vector<std::string> names_;
    mutable std::map<std::string, std::unique_ptr<IpaTokenizer>> ipa_;
    mutable std::unique_ptr<MandarinTokenizer> mandarin_;
};

}  // namespace open_diffusion::magpie_text
