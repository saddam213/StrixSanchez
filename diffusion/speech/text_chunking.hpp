// audio.cpp's text chunker (framework/text/chunking.cpp, markup_tags.cpp), ported as it is for the speech models that
// speak a long text a chunk at a time (Libra TTS, MagpieTTS, VoxMel): split_chunks(text, budget, mode) cuts the text
// in chunks of at most `budget` code points.
//
//   Default    words (runs between ASCII spaces; a full-width CJK stop or comma is a word of its own), a run of CJK
//              letters over the budget cut in about equal pieces between two CJK letters; packed into chunks ending at
//              the last sentence stop (. ! ? and the full-width ones) that fits, else the last clause break (, ; : and
//              the full-width ones), else the last word that fits; a word over the budget is a chunk of its own
//   TagAware   the same, with [..], <..> and (..) tags never cut and a paired markup tag (<whisper> .. </whisper>) one
//              unit; units end at a sentence stop (closing quotes and brackets after it stay with it); a pair over the
//              budget chunked on its own, each piece wrapped in its tags again
//   Japanese   code points: at the budget, cut back to the last sentence stop, else the last clause break
//   Endline    a chunk per sentence that ends a line (a stop followed by a line break or the end), each one over the
//              budget cut as Japanese
// Every chunk is trimmed of ASCII whitespace and empty ones are dropped; a text of at most `budget` code points is one
// chunk. Invalid UTF-8 throws std::invalid_argument.
//
// sentences() and live_pieces() at the end are ours: the split for speech that is heard while it is made.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace open_diffusion::text_chunking {

enum class Mode { Default, TagAware, Japanese, Endline };

namespace detail {

struct Span {
    size_t start = 0, end = 0;
    std::string_view text;
};

struct Word {
    size_t span_start = 0, span_end = 0, byte_start = 0, byte_end = 0;
    bool sentence_break = false, clause_break = false;
    bool tag = false;
    size_t inner_start = 0, inner_end = 0;
};

struct Unit {
    size_t span_start = 0, span_end = 0, byte_start = 0, byte_end = 0;
    bool tag = false, sentence_break = false;
    size_t inner_start = 0, inner_end = 0;
};

inline std::string trim(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

inline bool is_space(std::string_view t) { return t.size() == 1 && std::isspace(static_cast<unsigned char>(t.front())) != 0; }
inline bool is_line_break(std::string_view t) { return t == "\n" || t == "\r"; }
inline bool is_hspace(std::string_view t) { return t == " " || t == "\t" || t == "\f" || t == "\v"; }
inline bool is_sentence(std::string_view t) {
    return t == "." || t == "!" || t == "?" || t == "\xE3\x80\x82" || t == "\xEF\xBC\x81" || t == "\xEF\xBC\x9F";
}
inline bool is_closer(std::string_view t) {
    return t == "\"" || t == "'" || t == ")" || t == "\xE2\x80\x9D" || t == "\xE2\x80\x99" || t == "\xC2\xBB" ||
           t == "\xE3\x80\x8D" || t == "\xE3\x80\x8F" || t == "\xEF\xBC\x89";
}
inline bool ends_sentence(const std::vector<Span>& s, size_t start, size_t end) {
    while (end > start && is_closer(s[end - 1].text)) --end;
    return end > start && is_sentence(s[end - 1].text);
}
inline bool is_clause(std::string_view t) {
    return t == "," || t == ";" || t == ":" || t == "\xEF\xBC\x8C" || t == "\xE3\x80\x81" || t == "\xEF\xBC\x9B" ||
           t == "\xEF\xBC\x9A";
}
inline bool is_cjk_delimiter(std::string_view t) {
    return static_cast<unsigned char>(t.front()) >= 0x80 && (is_sentence(t) || is_clause(t));
}
inline bool is_cjk_letter(std::string_view t) {
    if (t.size() != 3) return false;
    const uint32_t cp = ((static_cast<unsigned char>(t[0]) & 0x0FU) << 12) | ((static_cast<unsigned char>(t[1]) & 0x3FU) << 6) |
                        (static_cast<unsigned char>(t[2]) & 0x3FU);
    return (cp >= 0x3040U && cp <= 0x30FFU) || (cp >= 0x3400U && cp <= 0x4DBFU) || (cp >= 0x4E00U && cp <= 0x9FFFU) ||
           (cp >= 0xAC00U && cp <= 0xD7A3U);
}
inline bool is_tag_open(std::string_view t) { return t == "[" || t == "<" || t == "("; }
inline bool is_tag_close(std::string_view t, std::string_view open) {
    return (open == "[" && t == "]") || (open == "<" && t == ">") || (open == "(" && t == ")");
}
inline size_t closers_end(const std::vector<Span>& s, size_t pos) {
    size_t end = pos, run = pos;
    while (run < s.size() && is_closer(s[run].text)) {
        const auto t = s[run].text;
        ++run;
        if (t != "\"" && t != "'" && t != "\xE2\x80\x99") end = run;
    }
    if (run == s.size() || is_space(s[run].text) || is_tag_open(s[run].text)) end = run;
    return end;
}

// markup_tags.cpp
inline std::string tag_name(std::string_view tag) {
    size_t p = 1;
    while (p < tag.size() && std::isspace(static_cast<unsigned char>(tag[p]))) ++p;
    if (p < tag.size() && tag[p] == '/') ++p;
    while (p < tag.size() && std::isspace(static_cast<unsigned char>(tag[p]))) ++p;
    const size_t start = p;
    while (p < tag.size() && (std::isalnum(static_cast<unsigned char>(tag[p])) || tag[p] == '_' || tag[p] == '-')) ++p;
    std::string name(tag.substr(start, p - start));
    for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return name;
}
inline bool is_closing_tag(std::string_view tag) {
    size_t p = 1;
    while (p < tag.size() && std::isspace(static_cast<unsigned char>(tag[p]))) ++p;
    return p < tag.size() && tag[p] == '/';
}
inline bool is_self_closing_tag(std::string_view tag) {
    size_t p = tag.size();
    while (p > 0 && std::isspace(static_cast<unsigned char>(tag[p - 1]))) --p;
    return p >= 2 && tag[p - 2] == '/';
}

inline std::vector<Span> spans(std::string_view text) {
    std::vector<Span> out;
    for (size_t p = 0; p < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[p]);
        const size_t w = c <= 0x7F ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (w == 0) throw std::invalid_argument("the text contains invalid UTF-8");
        if (p + w > text.size()) throw std::invalid_argument("the text contains truncated UTF-8");
        for (size_t i = 1; i < w; ++i)
            if ((static_cast<unsigned char>(text[p + i]) & 0xC0) != 0x80) throw std::invalid_argument("the text contains invalid UTF-8");
        out.push_back({p, p + w, text.substr(p, w)});
        p += w;
    }
    return out;
}

inline std::vector<Word> words(const std::vector<Span>& s, size_t begin = 0, size_t end = std::numeric_limits<size_t>::max()) {
    end = std::min(end, s.size());
    std::vector<Word> out;
    size_t p = begin;
    while (p < end) {
        while (p < end && is_space(s[p].text)) ++p;
        if (p >= end) break;
        if (is_cjk_delimiter(s[p].text)) {
            out.push_back({p, p + 1, s[p].start, s[p].end, is_sentence(s[p].text), is_clause(s[p].text)});
            ++p;
            continue;
        }
        const size_t ws = p;
        size_t we = p + 1;
        while (we < end && !is_space(s[we].text) && !is_cjk_delimiter(s[we].text)) ++we;
        const auto last = s[we - 1].text;
        out.push_back({ws, we, s[ws].start, s[we - 1].end, is_sentence(last), is_clause(last)});
        p = we;
    }
    return out;
}

inline std::vector<Word> fit_cjk_runs(const std::vector<Span>& s, const std::vector<Word>& ws, int64_t budget64) {
    const size_t budget = static_cast<size_t>(budget64);
    std::vector<Word> out;
    for (const Word& w : ws) {
        const size_t length = w.span_end - w.span_start;
        std::vector<size_t> cuts;
        if (length > budget && !w.tag)
            for (size_t p = w.span_start + 1; p < w.span_end; ++p)
                if (is_cjk_letter(s[p - 1].text) && is_cjk_letter(s[p].text)) cuts.push_back(p);
        if (cuts.empty()) {
            out.push_back(w);
            continue;
        }
        const size_t pieces = (length + budget - 1) / budget;
        size_t start = w.span_start;
        for (size_t i = 1; i < pieces; ++i) {
            const size_t ideal = w.span_start + length * i / pieces;
            const auto next = std::lower_bound(cuts.begin(), cuts.end(), ideal);
            size_t cut = next != cuts.end() && *next > start ? *next : 0;
            if (next != cuts.begin() && *std::prev(next) > start && (cut == 0 || ideal - *std::prev(next) < cut - ideal)) cut = *std::prev(next);
            if (cut == 0) continue;
            out.push_back({start, cut, s[start].start, s[cut - 1].end, false, false});
            start = cut;
        }
        out.push_back({start, w.span_end, s[start].start, s[w.span_end - 1].end, w.sentence_break, w.clause_break});
    }
    return out;
}

inline std::vector<Unit> tag_aware_units(const std::vector<Span>& s) {
    std::vector<Unit> units;
    size_t p = 0;
    while (p < s.size()) {
        while (p < s.size() && is_space(s[p].text)) ++p;
        if (p >= s.size()) break;
        const size_t us = p;
        bool tag = false;
        size_t inner_start = 0, inner_end = 0;
        if (is_tag_open(s[p].text)) {
            const auto open = s[p].text;
            ++p;
            while (p < s.size() && !is_tag_close(s[p].text, open)) ++p;
            if (p < s.size()) {
                ++p;
                tag = true;
                const auto tag_text = [&s](size_t a, size_t b) { return std::string_view(s[a].text.data(), s[b - 1].end - s[a].start); };
                const auto opening = tag_text(us, p);
                const std::string name = open == "<" && !is_closing_tag(opening) && !is_self_closing_tag(opening) ? tag_name(opening) : std::string();
                for (size_t close = p; !name.empty() && close < s.size(); ++close) {
                    if (!is_tag_open(s[close].text)) continue;
                    size_t ce = close + 1;
                    while (ce < s.size() && !is_tag_close(s[ce].text, s[close].text)) ++ce;
                    if (ce == s.size()) break;
                    ++ce;
                    const auto closing = tag_text(close, ce);
                    if (is_closing_tag(closing) && tag_name(closing) == name) {
                        inner_start = s[p - 1].end;
                        inner_end = s[close].start;
                        p = ce;
                        break;
                    }
                    close = ce - 1;
                }
            } else {
                p = us + 1;
                while (p < s.size() && !is_space(s[p].text) && !is_tag_open(s[p].text)) ++p;
            }
        } else {
            ++p;
            while (p < s.size() && !is_space(s[p].text) && !is_tag_open(s[p].text) && !is_sentence(s[p - 1].text)) ++p;
            if (is_sentence(s[p - 1].text)) p = closers_end(s, p);
        }
        units.push_back({us, p, s[us].start, s[p - 1].end, tag, !tag && ends_sentence(s, us, p), inner_start, inner_end});
    }
    return units;
}

inline std::vector<std::string> pack(const std::string& text, const std::vector<Word>& ws, int64_t budget) {
    std::vector<std::string> chunks;
    size_t w0 = 0;
    while (w0 < ws.size()) {
        size_t hard = w0;
        while (hard < ws.size() && static_cast<int64_t>(ws[hard].span_end - ws[w0].span_start) <= budget) ++hard;
        if (hard == w0) hard = w0 + 1;
        size_t end = hard;
        if (hard < ws.size() && hard > w0 + 1) {
            bool at_sentence = false;
            for (size_t i = hard; i > w0 + 1; --i)
                if (ws[i - 1].sentence_break) {
                    end = i;
                    at_sentence = true;
                    break;
                }
            if (!at_sentence)
                for (size_t i = hard; i > w0 + 1; --i)
                    if (ws[i - 1].clause_break) {
                        end = i;
                        break;
                    }
        }
        std::string c = trim(std::string_view(text).substr(ws[w0].byte_start, ws[end - 1].byte_end - ws[w0].byte_start));
        if (!c.empty()) chunks.push_back(std::move(c));
        w0 = end;
    }
    return chunks;
}

inline std::vector<Word> tag_aware_words(const std::vector<Span>& s) {
    std::vector<Word> out;
    for (const Unit& u : tag_aware_units(s)) {
        if (u.tag) {
            out.push_back({u.span_start, u.span_end, u.byte_start, u.byte_end, false, false, true, u.inner_start, u.inner_end});
            continue;
        }
        auto uw = words(s, u.span_start, u.span_end);
        while (uw.size() > 1 && uw.back().span_end - uw.back().span_start == 1 && is_closer(s[uw.back().span_start].text)) {
            const Word closer = uw.back();
            uw.pop_back();
            uw.back().span_end = closer.span_end;
            uw.back().byte_end = closer.byte_end;
        }
        if (!uw.empty()) uw.back().sentence_break = uw.back().sentence_break || u.sentence_break;
        out.insert(out.end(), uw.begin(), uw.end());
    }
    return out;
}

inline size_t code_points(std::string_view t) { return spans(t).size(); }

inline std::vector<std::string> split_default(std::string_view text, int64_t budget) {
    const std::string t = trim(text);
    if (t.empty()) return {};
    const auto s = spans(t);
    if (static_cast<int64_t>(s.size()) <= budget) return {t};
    const auto ws = fit_cjk_runs(s, words(s), budget);
    if (ws.empty()) return {};
    return pack(t, ws, budget);
}

inline std::vector<std::string> split_tag_aware(std::string_view text, int64_t budget) {
    const std::string t = trim(text);
    if (t.empty()) return {};
    const auto s = spans(t);
    if (static_cast<int64_t>(s.size()) <= budget) return {t};
    const auto ws = fit_cjk_runs(s, tag_aware_words(s), budget);
    std::vector<std::string> chunks;
    size_t start = 0;
    for (size_t i = 0; i <= ws.size(); ++i) {
        const bool long_pair = i < ws.size() && ws[i].inner_end > ws[i].inner_start &&
                               static_cast<int64_t>(ws[i].span_end - ws[i].span_start) > budget;
        if (i < ws.size() && !long_pair) continue;
        for (auto& c : pack(t, std::vector<Word>(ws.begin() + static_cast<std::ptrdiff_t>(start), ws.begin() + static_cast<std::ptrdiff_t>(i)), budget))
            chunks.push_back(std::move(c));
        if (long_pair) {
            const Word& p = ws[i];
            const std::string open = t.substr(p.byte_start, p.inner_start - p.byte_start);
            const std::string close = t.substr(p.inner_end, p.byte_end - p.inner_end);
            const int64_t tags = static_cast<int64_t>(code_points(open + close));
            for (const auto& piece : split_tag_aware(t.substr(p.inner_start, p.inner_end - p.inner_start), std::max<int64_t>(1, budget - tags)))
                chunks.push_back(open + piece + close);
        }
        start = i + 1;
    }
    return chunks;
}

inline std::vector<std::string> split_japanese(std::string_view text, int64_t budget) {
    const std::string t = trim(text);
    if (t.empty()) return {};
    const auto s = spans(t);
    if (static_cast<int64_t>(s.size()) <= budget) return {t};
    std::vector<std::string> chunks;
    size_t start = 0;
    while (start < s.size()) {
        while (start < s.size() && is_space(s[start].text)) ++start;
        if (start >= s.size()) break;
        const size_t hard = std::min(s.size(), start + static_cast<size_t>(budget));
        size_t end = hard;
        if (hard < s.size()) {
            for (size_t i = hard; i > start + 1; --i)
                if (is_sentence(s[i - 1].text)) {
                    end = i;
                    break;
                }
            if (end == hard)
                for (size_t i = hard; i > start + 1; --i)
                    if (is_clause(s[i - 1].text)) {
                        end = i;
                        break;
                    }
        }
        std::string c = trim(std::string_view(t).substr(s[start].start, s[end - 1].end - s[start].start));
        if (!c.empty()) chunks.push_back(std::move(c));
        start = end;
    }
    return chunks;
}

inline void append_endline(const std::string& chunk, int64_t budget, std::vector<std::string>& chunks) {
    if (chunk.empty()) return;
    if (static_cast<int64_t>(code_points(chunk)) <= budget) {
        chunks.push_back(chunk);
        return;
    }
    auto pieces = split_japanese(chunk, budget);
    chunks.insert(chunks.end(), std::make_move_iterator(pieces.begin()), std::make_move_iterator(pieces.end()));
}

inline std::vector<std::string> split_endline(std::string_view text, int64_t budget) {
    const std::string t = trim(text);
    if (t.empty()) return {};
    const auto s = spans(t);
    std::vector<std::string> chunks;
    size_t cs = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (!is_sentence(s[i].text)) continue;
        size_t next = i + 1;
        while (next < s.size() && is_hspace(s[next].text)) ++next;
        if (!(next >= s.size() || is_line_break(s[next].text))) continue;
        append_endline(trim(std::string_view(t).substr(s[cs].start, s[i].end - s[cs].start)), budget, chunks);
        cs = i + 1;
    }
    if (cs < s.size()) append_endline(trim(std::string_view(t).substr(s[cs].start, s.back().end - s[cs].start)), budget, chunks);
    return chunks;
}

}  // namespace detail

// The chunks of text (see the header); budget > 0.
inline std::vector<std::string> split_chunks(std::string_view text, int64_t budget, Mode mode = Mode::Default) {
    if (budget <= 0) throw std::invalid_argument("text chunk budget must be positive");
    switch (mode) {
    case Mode::TagAware: return detail::split_tag_aware(text, budget);
    case Mode::Japanese: return detail::split_japanese(text, budget);
    case Mode::Endline: return detail::split_endline(text, budget);
    default: return detail::split_default(text, budget);
    }
}

// The UTF-8 text's code points (throws std::invalid_argument for invalid UTF-8).
inline std::u32string code_points_of(std::string_view text) {
    std::u32string out;
    for (const auto& s : detail::spans(text)) {
        const unsigned char c = static_cast<unsigned char>(s.text[0]);
        char32_t cp = s.text.size() == 1 ? c : s.text.size() == 2 ? (c & 0x1F) : s.text.size() == 3 ? (c & 0x0F) : (c & 0x07);
        for (size_t i = 1; i < s.text.size(); ++i) cp = (cp << 6) | (static_cast<unsigned char>(s.text[i]) & 0x3F);
        out.push_back(cp);
    }
    return out;
}

// A code point as UTF-8.
inline std::string utf8_of(char32_t c) {
    std::string s;
    if (c < 0x80) {
        s += static_cast<char>(c);
    } else if (c < 0x800) {
        s += static_cast<char>(0xC0 | (c >> 6));
        s += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        s += static_cast<char>(0xE0 | (c >> 12));
        s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        s += static_cast<char>(0xF0 | (c >> 18));
        s += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        s += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        s += static_cast<char>(0x80 | (c & 0x3F));
    }
    return s;
}

// ---------------------------------------------------------------------------- sentences, for speech heard while it is made

// What a piece of a text is followed by: the rest of its sentence, another sentence, a new paragraph or list item, nothing.
enum class Break { Clause, Sentence, Paragraph, End };

struct Piece {
    std::string text;
    Break after = Break::End;
};

// The chunks of a text spoken as a whole clip, as pieces.
inline std::vector<Piece> whole_pieces(std::vector<std::string> chunks) {
    std::vector<Piece> out;
    for (std::string& c : chunks) out.push_back({std::move(c), Break::End});
    return out;
}

namespace detail {

inline char32_t point_of(const Span& s) {
    const unsigned char c = static_cast<unsigned char>(s.text[0]);
    char32_t cp = s.text.size() == 1 ? c : s.text.size() == 2 ? (c & 0x1F) : s.text.size() == 3 ? (c & 0x0F) : (c & 0x07);
    for (size_t i = 1; i < s.text.size(); ++i) cp = (cp << 6) | (static_cast<unsigned char>(s.text[i]) & 0x3F);
    return cp;
}

// Letters with a case: ASCII, Latin-1, Latin Extended-A, Greek, Cyrillic
inline char32_t lower_of(char32_t c) {
    if ((c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7) || (c >= 0x391 && c <= 0x3A9) || (c >= 0x410 && c <= 0x42F)) return c + 32;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) return c | 1;
    if (c >= 0x139 && c <= 0x148) return c + (c & 1);
    return c;
}
inline bool is_upper(char32_t c) { return lower_of(c) != c; }
inline bool is_lower(char32_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 0xDF && c <= 0xFF && c != 0xF7) || (c >= 0x3B1 && c <= 0x3C9) || (c >= 0x430 && c <= 0x45F) ||
           (c >= 0x100 && c <= 0x177 && !is_upper(c) && c != 0x138);
}
inline bool is_digit(char32_t c) { return c >= '0' && c <= '9'; }
inline bool is_word(char32_t c) { return is_digit(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0xC0 && !(c >= 0x2000 && c <= 0x303F) && !(c >= 0xFF00 && c <= 0xFF0F)); }

// Sentence stops: is_sentence's, the ellipsis, the half-width CJK stop, the danda, the Arabic question mark and Urdu's stop
inline bool is_stop(char32_t c) {
    return c == '.' || c == '!' || c == '?' || c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0x2026 || c == 0xFF61 || c == 0x964 || c == 0x61F || c == 0x6D4;
}
inline bool is_wide_stop(char32_t c) { return c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0xFF61; }
inline bool is_opener(char32_t c) {
    return c == '"' || c == '\'' || c == '(' || c == '[' || c == '*' || c == '_' || c == '-' || c == 0xAB || c == 0xBF || c == 0xA1 || c == 0x2013 ||
           c == 0x2014 || (c >= 0x2018 && c <= 0x201F) || c == 0x300C || c == 0x300E;
}

// Whether the stop at i, a single ".", belongs to its word: an abbreviation, initials, a number like "24." or "1."
inline bool is_abbreviation(const std::vector<Span>& s, size_t begin, size_t i, size_t next) {
    static const char* const kWords[] = {
        // English
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "rev", "hon", "pres", "gov", "capt", "gen", "sen", "rep", "col", "maj", "lt", "cmdr", "sgt",
        "cpl", "co", "corp", "inc", "ltd", "est", "dept", "st", "ave", "blvd", "rd", "mt", "ft", "vs", "approx", "def",
        // German
        "bzw", "ca", "vgl", "evtl", "ggf", "inkl", "exkl", "zzgl", "sog", "bspw", "str", "hr", "fr", "dipl", "ing", "mio", "mrd", "geb", "gest",
        // French, Spanish, Italian, Portuguese
        "mme", "mlle", "cf", "env", "sra", "srta", "ud", "uds", "avda", "aprox", "sig", "sigg", "dott", "avv", "geom", "egr", "exmo",
        // Russian
        "\xD1\x83\xD0\xBB", "\xD0\xB8\xD0\xBC", "\xD1\x81\xD0\xBC", "\xD1\x82\xD1\x8B\xD1\x81", "\xD0\xBF\xD1\x80\xD0\xBE\xD1\x84"};
    // only before a number: "No. 5", "Nr. 5", "Jan. 5"
    static const char* const kNumbered[] = {"no", "nr", "vol", "fig", "pp", "ch", "sec", "art", "abs", "kap", "bd", "cap", "chap", "pag", "p\xC3\xA1g", "n\xC3\xBAm",
                                            "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "okt", "dez"};
    size_t a = i;
    while (a > begin && !is_space(s[a - 1].text) && (!is_opener(point_of(s[a - 1])) || point_of(s[a - 1]) == '-')) --a;
    if (a == i) return false;
    std::string word;
    size_t digits = 0, part = 0, longest = 0;
    bool dots = false;
    for (size_t k = a; k < i; ++k) {
        const char32_t c = point_of(s[k]);
        digits += is_digit(c) ? 1 : 0;
        if (c == '.') dots = true, part = 0;
        else longest = std::max(longest, ++part);
        if (const char32_t l = lower_of(c); l < 0x80) word += static_cast<char>(l);
        else word += static_cast<char>(0xC0 | (l >> 6)), word += static_cast<char>(0x80 | (l & 0x3F));   // compared only: letters past U+07FF are in no list
    }
    if (digits == i - a) return digits <= 2;
    if (longest == 1 && digits == 0) return true;                                                        // "J.", "z.B.", "U.S."
    if (dots) return word == "ee.uu" || word == "ph.d";
    for (const char* w : kWords)
        if (word == w) return true;
    if (next < s.size() && is_digit(point_of(s[next])))
        for (const char* w : kNumbered)
            if (word == w) return true;
    return false;
}

// A list item begins at i: "- ", "* ", "1. ", "a) ", a heading's "# "
inline bool is_marker(const std::vector<Span>& s, size_t i) {
    if (i >= s.size()) return false;
    size_t e = i;
    const char32_t c = point_of(s[i]);
    if (c == '-' || c == '*' || c == 0x2022 || c == 0x2013 || c == 0x2014 || c == 0xB7) {
        e = i + 1;
    } else if (c == '#') {
        while (e < s.size() && point_of(s[e]) == '#') ++e;
    } else {
        while (e < s.size() && e < i + 2 && is_digit(point_of(s[e]))) ++e;
        const bool number = e > i;
        if (!number && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) ++e;
        if (e == i || e >= s.size() || !(point_of(s[e]) == ')' || (number && point_of(s[e]) == '.'))) return false;
        ++e;
    }
    return e < s.size() && is_space(s[e].text);
}

// The end of the line that has nothing but the marks of a rule or a scene break from i on ("---", "* * *", "==="), else i
inline size_t rule_end(const std::vector<Span>& s, size_t i) {
    size_t e = i;
    bool any = false;
    for (; e < s.size() && !is_line_break(s[e].text); ++e) {
        if (is_space(s[e].text)) continue;
        const char32_t c = point_of(s[e]);
        const bool dash = c == '-' || c == '_' || c == '=' || c == '~' || (c >= 0x2010 && c <= 0x2015) || (c >= 0x2500 && c <= 0x257F);
        if (!dash && c != '*' && c != '#' && c != 0xB7 && c != 0x2022 && c != 0x2042) return i;
        any = true;
    }
    return any ? e : i;
}

// How much there is to say in s [a, b): its code points, a CJK letter for 3.2, nothing without a letter or a digit
inline double weight_of(const std::vector<Span>& s, size_t a, size_t b) {
    double w = 0;
    bool any = false;
    for (size_t i = a; i < b; ++i) {
        w += is_cjk_letter(s[i].text) ? 3.2 : 1.0;
        any = any || is_word(point_of(s[i]));
    }
    return any ? w : 0.0;
}

// The spans that are not cut after: inside [..], <..>, (..) and between paired tags; the last one of each too with `end`
inline std::vector<char> uncut(const std::vector<Span>& s, bool end) {
    std::vector<char> in(s.size(), 0);
    for (const Unit& u : tag_aware_units(s))
        if (u.tag)
            for (size_t i = u.span_start; i + (end ? 0 : 1) < u.span_end; ++i) in[i] = 1;
    return in;
}

}  // namespace detail

// About how many seconds a text takes to say, from its first sound to its last (measured on the English of nine voices): 18.5
// letters and spaces a second, a CJK letter 0.2 s, a digit 0.25 s.
inline double seconds_of(std::string_view text) {
    double s = 0.1;
    for (const auto& c : detail::spans(text)) s += detail::is_cjk_letter(c.text) ? 0.2 : detail::is_digit(detail::point_of(c)) ? 0.25 : 1.0 / 18.5;
    return s;
}

// The sentences of a text, each as it stands in the text (trimmed), for a model that speaks one after the other while they
// are heard. Not audio.cpp's rules, and used only then:
//   - a sentence ends at its stop with the closing quotes and brackets after it, and a space (a full-width stop needs none);
//     not at an abbreviation's or a number's ("Dr.", "z.B.", "24."), before a lower-case letter, or inside a tag or brackets
//   - a blank line, a line before a list marker, one that ends in ":" and a short line before a capital end it as well
//   - one with less than `least` code points to say (a CJK letter counts 3.2, so six of them are a sentence) is joined to a
//     neighbour, the text between them kept: the one within the paragraph, the shorter one of two. So the short lines of a
//     dialogue become pairs and not one long piece
inline std::vector<Piece> sentences(std::string_view text, double least = 20) {
    using namespace detail;
    const std::string t = trim(text);
    if (t.empty()) return {};
    const auto s = spans(t);
    const size_t n = s.size();
    const std::vector<char> inside = uncut(s, false);
    struct Range {
        size_t begin, end;
        Break after;
    };
    std::vector<Range> pieces;
    size_t begin = 0, line = 0;
    const auto cut = [&](size_t end, Break kind) {
        if (end > begin) pieces.push_back({begin, end, kind});
        begin = end;
    };
    for (size_t i = 0; i < n;) {
        const char32_t c = point_of(s[i]);
        if (is_stop(c)) {
            size_t e = i + 1;
            bool wide = is_wide_stop(c);
            for (; e < n && is_stop(point_of(s[e])); ++e) wide = wide || is_wide_stop(point_of(s[e]));
            const bool one = e == i + 1;
            while (e < n && is_closer(s[e].text)) ++e;
            size_t next = e;
            while (next < n && is_space(s[next].text)) ++next;
            size_t letter = next;
            while (letter < n && is_opener(point_of(s[letter]))) ++letter;
            const bool ends = next < n && !inside[e - 1] && (wide || next > e) && !(letter < n && is_lower(point_of(s[letter]))) &&
                              !(c == '.' && one && is_abbreviation(s, begin, i, next));
            if (ends) cut(e, Break::Sentence);
            i = e;
            continue;
        }
        if (!is_line_break(s[i].text)) {
            ++i;
            continue;
        }
        // the white space around the line break
        size_t end = i, next = i, breaks = 0;
        while (end > line && is_space(s[end - 1].text)) --end;
        for (; next < n && is_space(s[next].text); ++next) breaks += s[next].text == "\n" || (s[next].text == "\r" && !(next + 1 < n && s[next + 1].text == "\n")) ? 1 : 0;
        i = next;
        if (next >= n || end == 0 || inside[end - 1]) continue;
        const char32_t last = end > line ? point_of(s[end - 1]) : U' ', first = point_of(s[next]);
        if (breaks > 1 || is_marker(s, next) || last == ':' || last == 0xFF1A || (end - line < 50 && last != ',' && (is_upper(first) || is_digit(first)))) {
            if (begin >= end && !pieces.empty()) pieces.back().after = Break::Paragraph;   // a stop ended it already
            else cut(end, Break::Paragraph);
        }
        line = next;
    }
    cut(n, Break::End);
    if (pieces.empty()) return {};
    pieces.back().after = Break::End;
    // the short ones to a neighbour
    const auto weight = [&](const Range& r) { return weight_of(s, r.begin, r.end); };
    for (size_t i = 0; pieces.size() > 1 && i < pieces.size();) {
        if (weight(pieces[i]) >= least) {
            ++i;
            continue;
        }
        bool with_next = i == 0;
        if (i > 0 && i + 1 < pieces.size()) {
            const bool ends = pieces[i].after == Break::Paragraph, begins = pieces[i - 1].after == Break::Paragraph;
            with_next = ends == begins ? weight(pieces[i + 1]) <= weight(pieces[i - 1]) : begins;
        }
        const size_t a = with_next ? i : i - 1;
        pieces[a].end = pieces[a + 1].end;
        pieces[a].after = pieces[a + 1].after;
        pieces.erase(pieces.begin() + static_cast<std::ptrdiff_t>(a + 1));
        i = a;
    }
    std::vector<Piece> out;
    for (const Range& r : pieces) {
        std::string p = trim(std::string_view(t).substr(s[r.begin].start, s[r.end - 1].end - s[r.begin].start));
        if (!p.empty()) out.push_back({std::move(p), r.after});
        else if (!out.empty()) out.back().after = r.after;
    }
    return out;
}

// The sentences and lines that end inside a piece: a voice pauses there as it does after the piece.
inline size_t breaks_in(std::string_view text) {
    const size_t n = sentences(text, 1).size();
    return n ? n - 1 : 0;
}

// The seconds_of() a piece with the pauses at those.
inline double piece_seconds_of(std::string_view text) { return seconds_of(text) + 0.45 * static_cast<double>(breaks_in(text)); }

// The piece_seconds_of() a piece up to the last place inside it where a voice may pause (a comma, a stop, a dash, a bracket, a
// line break; not in "well-known" or "10:30"), 0 when there is none.
inline double last_pause_of(std::string_view text) {
    using namespace detail;
    const auto s = spans(text);
    const auto mark = [&](size_t i) {
        const char32_t c = point_of(s[i]);
        if (is_clause(s[i].text) || is_stop(c)) return true;
        return !is_word(c) && c != ' ' && c != '\t' && c != '\'' && c != 0x2019;
    };
    size_t end = s.size();
    while (end > 0 && (mark(end - 1) || !is_word(point_of(s[end - 1])))) --end;
    for (size_t i = end; i-- > 0;)
        if (mark(i) && !(i > 0 && s[i].text.size() == 1 && is_word(point_of(s[i - 1])) && is_word(point_of(s[i + 1])))) return piece_seconds_of(text.substr(0, s[i].start));
    return 0;
}

// What stands between a piece and the next when the two are one text again: a space, nothing in Chinese and Japanese.
inline const char* space_after(std::string_view text) {
    const auto s = detail::spans(text);
    if (s.empty()) return "";
    const char32_t c = detail::point_of(s.back());
    return (c >= 0x3000 && c <= 0x9FFF) || (c >= 0xFF00 && c <= 0xFFEF) ? "" : " ";
}

// A piece without the marks of list items, headings ("- ", "* ", "# ") and scene breaks ("---", "* * *"), which have no sound: a
// model whose text begins or ends with one says "dash" or a word of its own. Between two items a comma stands instead, when there
// is no other mark. Marks alone stay as they are.
inline std::string without_marks(std::string_view text) {
    using namespace detail;
    const auto s = spans(text);
    if (weight_of(s, 0, s.size()) == 0) return std::string(text);
    std::string out;
    char32_t last = 0;
    bool line = true, dropped = false;               // at the start of a line; marks since `last`
    for (size_t i = 0; i < s.size(); ++i) {
        const char32_t c = point_of(s[i]);
        if (line && !is_word(c)) {
            size_t end = rule_end(s, i);
            if (end == i && is_marker(s, i)) {
                while (!is_space(s[end].text)) ++end;
                while (end < s.size() && is_space(s[end].text)) ++end;
            }
            if (end > i) {
                dropped = true;
                i = end - 1;
                continue;
            }
        }
        if (is_line_break(s[i].text)) {
            line = true;
        } else if (!is_space(s[i].text)) {
            if (dropped && is_word(last)) out.insert(out.find_last_not_of(" \t\r\n") + 1, ",");
            line = dropped = false;
            last = c;
        }
        out += s[i].text;
    }
    return out;
}

// A piece on one line, for a model that says a word of its own at a line break (VoxMel) or ends its speech there (NeuTTS): a space
// stands there instead, after a comma when the line ends without a mark.
inline std::string one_line(std::string_view text) {
    using namespace detail;
    const auto s = spans(text);
    std::string out;
    for (size_t i = 0; i < s.size();) {
        size_t end = i;
        bool breaks = false;
        for (; end < s.size() && is_space(s[end].text); ++end) breaks = breaks || is_line_break(s[end].text);
        if (!breaks) {
            end = std::max(end, i + 1);
            out.append(text.substr(s[i].start, s[end - 1].end - s[i].start));
        } else if (i > 0 && end < s.size()) {
            if (is_cjk_letter(s[i - 1].text)) out += "\xEF\xBC\x8C";
            else if (is_word(point_of(s[i - 1]))) out += ", ";
            else out += space_after(out);
        }
        i = end;
    }
    return out;
}

// The pieces a model with a budget of code points speaks a text in while it is heard: its sentences, one over the budget
// cut by the mode's rules. first: about the most the first piece may hold, 0 for no such limit: a longer first sentence is
// cut at a clause break (a comma, semicolon, colon or dash with a space after it), the last one within the limit, else the
// first one after it; at least 20 code points stay on each side. least: sentences()'s.
inline std::vector<Piece> live_pieces(std::string_view text, int64_t budget, Mode mode, double first = 0, double least = 20) {
    using namespace detail;
    std::vector<Piece> out;
    for (Piece& p : sentences(text, least)) {
        p.text = without_marks(p.text);
        std::vector<std::string> parts;
        if (first > 0 && out.empty()) {
            const auto s = spans(p.text);
            const std::vector<char> inside = uncut(s, true);
            if (weight_of(s, 0, s.size()) > first) {
                size_t at = 0;
                for (size_t i = 1; i < s.size(); ++i) {
                    const char32_t c = point_of(s[i - 1]);
                    const bool wide = is_cjk_delimiter(s[i - 1].text);
                    const bool clause = is_clause(s[i - 1].text) || ((c == 0x2013 || c == 0x2014 || c == '-') && i > 1 && is_space(s[i - 2].text));
                    if (inside[i - 1] || !clause || !(wide || is_space(s[i].text))) continue;
                    const double before = weight_of(s, 0, i);
                    if (before < 20 || weight_of(s, i, s.size()) < 20) continue;
                    if (before > first && at > 0) break;
                    at = i;
                    if (before > first) break;
                }
                if (at > 0) {
                    const std::string head = trim(std::string_view(p.text).substr(0, s[at - 1].end)), rest = trim(std::string_view(p.text).substr(s[at - 1].end));
                    parts = split_chunks(head, budget, mode);
                    for (auto& c : split_chunks(rest, budget, mode)) parts.push_back(std::move(c));
                }
            }
        }
        if (parts.empty()) parts = split_chunks(p.text, budget, mode);
        for (size_t i = 0; i < parts.size(); ++i) out.push_back({std::move(parts[i]), i + 1 < parts.size() ? Break::Clause : p.after});
    }
    return out;
}

}  // namespace open_diffusion::text_chunking
