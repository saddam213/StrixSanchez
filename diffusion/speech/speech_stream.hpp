// The speech of a request while it is made (Request::on_audio, StrixFlow.h sf_speech_request): the clip and its delivery,
// shared by the engines. Without on_audio an Output only collects what is added, as it is. Live:
//
//   the start    the clip begins shortly before its first sound: the silence a model makes before it would be waited out
//                twice, while it is made and while it is played
//   the pauses   a model that is given the text a sentence at a time (sentences()) makes its own silence at both ends of
//                each: between two of them it is cut or filled up to one length (end())
//   the time     Output follows a player that starts with the first samples and plays on. A voice faster than its speech
//                is handed over as soon as that player will not run dry, also while the next piece is made (following());
//                a slower one so that it waits between two sentences and not inside one: a sentence begins when the rest
//                of it will be there in time, as far as that can be told, and is handed over up to a gap between words,
//                so that a wait after all is not in one
//   the end      a model that goes frame by frame may stay silent for its whole budget, or miss its end and say the sentence
//                again or something of its own. It is rare, but a live request has as many starts and ends as sentences,
//                and somebody waits for them: such a sentence is ended at the pause after it (ends_from()), or made again
//                with another seed, twice at the most (silent(), over(), most())
// generate() returns what was handed over, so a caller's buffer holds what was heard.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "engine.hpp"
#include "speech.hpp"
#include "text_chunking.hpp"

namespace open_diffusion::speech {

// The level of n samples (root mean square).
inline float level_of(const float* a, size_t n) {
    double s = 0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(a[i]) * a[i];
    return n ? static_cast<float>(std::sqrt(s / static_cast<double>(n))) : 0.f;
}

// The silence between two sentences that are spoken one at a time, from the last sound of one to the first of the next:
// the voice's own in clips made in one piece (measured; the end of a paragraph is mostly read like that of a sentence).
struct Pauses {
    double sentence, clause, paragraph;              // seconds
    double after(text_chunking::Break b) const {
        return b == text_chunking::Break::Clause ? clause : b == text_chunking::Break::Paragraph ? paragraph : sentence;
    }
};

// What Output measures of a voice, kept by its engine from one request to the next.
struct LiveRate {
    double speed;                                    // seconds of work for a second of speech
    double longer = 1.0;                             // seconds of speech for one of text_chunking::seconds_of()
    double piece = 0.0;                              // a whole piece's seconds of work whatever its length (not measured)
};

class Output {
public:
    static constexpr float kSound = 0.00316f;        // -50 dBFS over 10 ms: the first sound
    static constexpr double kLead = 0.06;            // seconds kept before the first sound of a clip or a sentence

    // cushion: the least seconds a player has to go on with when it starts.
    Output(const Request& r, int rate, LiveRate& known, double cushion = 0.15)
        : live_(r.on_audio), rate_(static_cast<size_t>(rate)), known_(known), cushion_(cushion) {}

    bool live() const { return static_cast<bool>(live_); }

    // ---- the text of a live request, in pieces: about how many seconds each will be. joined: the silence between two of
    // them is made here (sentences spoken one at a time), else the samples stay as they are.
    void expect(std::vector<double> seconds, bool joined = false) {
        expected_ = std::move(seconds);
        joined_ = joined;
    }
    void sentences(const std::vector<text_chunking::Piece>& pieces, double pace = 1.0) {
        std::vector<double> seconds;
        for (const auto& p : pieces) {
            seconds.push_back(text_chunking::piece_seconds_of(p.text) / pace);
            last_pause_.push_back(text_chunking::last_pause_of(p.text) / pace);
            breaks_.push_back(text_chunking::breaks_in(p.text));
        }
        expect(std::move(seconds), true);
    }

    // While the next piece is made: a time to look whether the whole pieces held back can go
    void tick() {
        if (live_ && !parts_ && !sent_ && !clip_.empty()) hand_over(false);
    }
    // The engine's progress, each report a tick()
    Progress following(const Progress& report) {
        if (!live_) return report;
        return [this, report](const char* stage, int index, int count) {
            tick();
            return !report || report(stage, index, count);
        };
    }

    // The next piece begins to be made, or the same one again when nothing was heard of it. parts: it is added in parts, else
    // whole.
    void begin(bool parts) {
        if (!live_) return;
        parts_ = parts;
        complete_ = open_ = false;
        frames_ = pending_ = 0;
        piece_made_ = 0;
        if (joined_ && !heard_) {
            fresh_.clear();
            scanned_ = 0;
        }
        began_ = now();
        began_at_ = clip_.size();
    }

    // Another frame of the piece is made, and not decoded yet. True: decode those since the last add() now and add them.
    // least: the fewest worth decoding at once. Of a clip made in one piece a single one is, from its first sound on: a player
    // waits for it, and has little to go on with at first.
    bool frame(double seconds, size_t least = 2) {
        const double t = now();
        if (frames_++) work_ += t - last_frame_, speech_ += seconds;
        last_frame_ = t;
        frame_ = seconds;
        least_ = least;
        piece_made_ += seconds;
        ++pending_;
        // what waits for a gap goes before the player runs dry
        if (open_ && held() > 0 && short_of(t)) hand_over(false);
        if (pending_ < least && (joined_ || !heard_)) return false;
        if (open_ && t >= play_end_) open_ = false;                                  // it ran dry: gather again
        if (open_) return pending_ >= batch_;
        return !heard_ || ahead(t) + held() + static_cast<double>(pending_) * seconds >= need(t);
    }

    // Samples that will not change, after those added before.
    void add(const float* a, size_t n) {
        if (!live_) {
            clip_.insert(clip_.end(), a, a + n);
            return;
        }
        for (size_t i = 0, w = rate_ / 100; i + w <= n; i += w) peak_ = std::max(peak_, level_of(a + i, w));
        fresh_.insert(fresh_.end(), a, a + n);
        pending_ = 0;
        settle();
        if (parts_) hand_over(false);
    }
    void add(const std::vector<float>& a) { add(a.data(), a.size()); }
    void add_silence(size_t n) { add(std::vector<float>(n, 0.f)); }

    // ---- a sentence that goes wrong (sentences() only)
    static constexpr int kAttempts = 3;              // at a sentence
    // The pause that ends a sentence: its least seconds, and the part of what the text takes that comes before it. known: the
    // voice is that of the sentences before, a slow one is given its time
    struct End {
        double pause, part;
        bool known;
    };
    static constexpr End kEnd{0.6, 0.75, true};
    int attempts() const { return joined_ ? kAttempts : 1; }
    static uint64_t seed_of(uint64_t seed, int attempt) { return seed + static_cast<uint64_t>(attempt) * 1000003; }
    // Of a sentence in parts nothing was heard long after a voice begins to speak: begin() it again.
    bool silent() const { return joined_ && !heard_ && quiet() > 1.0; }
    // A sentence in parts is at its end whatever the model says: quiet after most of its text or for very long, or far longer
    // than its text is.
    bool over() const {
        if (!joined_ || !heard_) return false;
        const double whole = expected(), said = static_cast<double>(clip_.size() - began_at_) / static_cast<double>(rate_);
        return quiet() > (said > 0.7 * whole ? 2.0 : 4.0) || said + quiet() > 2.5 * whole + 5.0;
    }
    // The seconds without a sound at the end of what was added.
    double quiet() const { return static_cast<double>(fresh_.size()) / static_cast<double>(rate_); }
    // About how many seconds the piece will be.
    double expected() const { return piece_ < expected_.size() ? longer() * expected_[piece_] : 0.0; }
    // A whole sentence is at its end at the first such pause after this many seconds of it, past the last comma in it too, and
    // after breaks() others of kInner seconds: those of the short sentences and lines in it, which may be as long. What some
    // models say after that is the sentence again, or something of their own.
    double ends_from(const End& end = kEnd) const {
        if (!joined_ || piece_ >= last_pause_.size()) return 1e9;
        const double whole = expected_[piece_], comma = last_pause_[piece_];
        return (end.known ? std::max(1.0, longer()) : 1.0) * std::max(end.part * whole, comma > 0 ? comma + std::max(0.25 * whole, 0.7) : 0.0);
    }
    static constexpr double kInner = 0.1;
    size_t breaks() const { return piece_ < breaks_.size() ? breaks_[piece_] : 0; }
    // The samples of a whole sentence up to that pause and the first 0.2 s of it, all of them without such a pause and sound after.
    size_t sentence_end(const std::vector<float>& a, const End& end = kEnd) const {
        const size_t w = rate_ / 100, n = a.size() / w, from = static_cast<size_t>(std::min(ends_from(end), 1e6) * 100.0);
        std::vector<float> level(n);
        for (size_t i = 0; i < n; ++i) level[i] = level_of(a.data() + i * w, w);
        const float quiet = n ? std::max(kSound, 0.02f * *std::max_element(level.begin(), level.end())) : 0.f;
        size_t first = n, last = 0, inner = breaks();   // of the sounds; the pauses inside that are still to come
        for (size_t i = 0; i < n; ++i) {
            if (level[i] <= quiet) continue;
            const double pause = static_cast<double>(i - last - 1);
            if (first == n) first = i;
            else if (!inner && pause >= end.pause * 100.0 && last + 1 - first >= from) return (last + 21) * w;
            else if (inner && pause >= kInner * 100.0) --inner;
            last = i;
        }
        return a.size();
    }
    // The most seconds an attempt (0 to kAttempts - 1) at a whole sentence may take: one that is not at its end by then is given
    // up. The last one gets more, for a text that is far longer said than written. times, more: of what is expected.
    double most(int attempt, double times = 2.0, double more = 1.5) const {
        if (!joined_) return 1e9;
        return attempt + 1 < kAttempts ? times * expected() + more : 2.5 * expected() + 5.0;
    }
    // There is speech in an attempt at a whole sentence.
    bool spoken(const std::vector<float>& a) const {
        const size_t w = rate_ / 100;
        size_t loud = 0;
        for (size_t i = 0; i + w <= a.size() && loud < 5; i += w) loud += level_of(a.data() + i, w) > kSound;
        return loud >= 5;
    }

    // The piece is complete. pause: the seconds from its last sound to the first of the next one (sentences() only).
    void end(double pause = 0.0) {
        if (!live_) return;
        complete_ = true;
        const double seconds = static_cast<double>(clip_.size() - began_at_) / static_cast<double>(rate_), work = now() - began_;
        if (timing())
            std::fprintf(stderr, "  timing live: piece %zu, %.2f s expected, %.2f s made in %.2f s\n", piece_, piece_ < expected_.size() ? expected_[piece_] : 0.0, seconds, work);
        ++piece_;
        said_ += seconds;
        if (!parts_) work_ += std::max(0.0, work - known_.piece), speech_ += seconds;
        if (joined_ && (piece_ < expected_.size() || !heard_)) {
            if (heard_) {
                // fresh_ is the quiet after the last sound
                const size_t gap = samples(std::max(0.0, pause - kLead)), keep = std::min(fresh_.size(), gap), fade = rate_ / 200;
                clip_.insert(clip_.end(), fresh_.begin(), fresh_.begin() + static_cast<std::ptrdiff_t>(keep));
                const size_t end = clip_.size();
                if (end - std::max(began_at_, sent_) >= fade) fade_out(clip_.data() + end, fade);
                clip_.insert(clip_.end(), gap - keep, 0.f);
                // the last samples are handed over already: the way down to zero is in the silence
                if (end - std::max(began_at_, sent_) < fade)
                    for (size_t i = 0; i < std::min(gap - keep, fade); ++i)
                        clip_[end + i] = clip_[end - 1] * (1.f - static_cast<float>(i + 1) / static_cast<float>(fade));
                heard_ = false;
            }
            fresh_.clear();
            scanned_ = 0;
        } else if (joined_ && quiet() > 1.0) {
            // the last one: nobody waits for its silence to end
            fresh_.resize(samples(0.3));
        }
        hand_over(false);
    }

    bool empty() const { return clip_.empty() && fresh_.empty(); }
    size_t size() const { return clip_.size() + fresh_.size(); }

    // The clip; live, the last samples are handed over first.
    std::vector<float> take() {
        if (live_) {
            clip_.insert(clip_.end(), fresh_.begin(), fresh_.end());
            fresh_.clear();
            if (clip_.empty()) throw std::runtime_error("no speech was generated");
            hand_over(true);
            if (speech_ > 1.0) known_.speed = parts_ ? work_ / speech_ : speed();
            if (!expected_.empty()) known_.longer = std::clamp(longer(), 0.5, 2.0);
        }
        return std::move(clip_);
    }

    // The most samples the pauses between a live request's pieces add to theirs.
    static size_t pauses_bound(size_t pieces, int rate) { return pieces * static_cast<size_t>(rate); }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr double kSlow = 0.95;            // a speed over it: a player may run dry
    static constexpr double kPause = 0.35;           // about the seconds between two sentences

    static bool timing() {
        const char* v = std::getenv("STRIXFLOW_TIMING");
        return v && *v && *v != '0';
    }
    double now() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }
    size_t samples(double seconds) const { return static_cast<size_t>(seconds * static_cast<double>(rate_)); }
    double held() const { return static_cast<double>(clip_.size() - sent_) / static_cast<double>(rate_); }
    double ahead(double t) const { return std::max(0.0, play_end_ - t); }
    // The player has no more than the time of the next frames and their decode
    bool short_of(double t) const { return ahead(t) < cushion_ + 1.1 * speed() * static_cast<double>(least_) * frame_; }
    // Measured as soon as there is something to measure: frames, where that has no decode in it before the first samples,
    // or whole pieces, few and of different lengths, so that the last requests count too. They count for half a second
    // beside the first frames, which are decoded one by one and take longer than the many after them: a voice a little
    // faster than its speech would look slower than it, and be held back.
    double speed() const {
        if (!parts_) return (work_ + 3.0 * known_.speed) / (speech_ + 3.0);
        if (speech_ <= 0.3) return known_.speed;
        return sent_ ? (work_ + 0.5 * known_.speed) / (speech_ + 0.5) : std::max(work_ / speech_, known_.speed);
    }
    // What the complete pieces took for one second expected, the last requests as far as this one is short
    double longer() const {
        double before = 0;
        for (size_t i = 0; i < std::min(piece_, expected_.size()); ++i) before += expected_[i];
        return (said_ + 5.0 * known_.longer) / (before + 5.0);
    }

    static void fade_in(float* a, size_t n) {
        for (size_t i = 0; i < n; ++i) a[i] *= static_cast<float>(i) / static_cast<float>(n);
    }
    // The n samples before end
    static void fade_out(float* end, size_t n) {
        for (size_t i = 0; i < n; ++i) *(end - 1 - i) *= static_cast<float>(i) / static_cast<float>(n);
    }

    // Fresh samples into the clip: from shortly before the first sound on, and between sentences up to the last sound (the
    // quiet after it is cut or filled up when the piece is complete)
    void settle() {
        const size_t w = rate_ / 100;
        size_t n = 0;
        if (!heard_ || joined_)
            for (; scanned_ + w <= fresh_.size(); scanned_ += w) {
                const float quiet = heard_ || piece_ ? std::clamp(peak_ * 0.01f, 0.00056f, 0.0056f) : kSound;
                if (level_of(fresh_.data() + scanned_, w) <= quiet || (!heard_ && !lasts(scanned_, quiet))) continue;
                if (!heard_) cut_lead();
                n = scanned_ + w;
                if (!joined_) break;
            }
        if (heard_ && !joined_) n = fresh_.size();
        clip_.insert(clip_.end(), fresh_.begin(), fresh_.begin() + static_cast<std::ptrdiff_t>(n));
        fresh_.erase(fresh_.begin(), fresh_.begin() + static_cast<std::ptrdiff_t>(n));
        scanned_ -= std::min(scanned_, n);
    }

    // The sound at i of fresh_ goes on for 30 ms, as far as they are there: a shorter one is a noise the model begins with
    bool lasts(size_t i, float quiet) const {
        const size_t w = rate_ / 100;
        for (size_t k = 1; k < 3 && i + (k + 1) * w <= fresh_.size(); ++k)
            if (level_of(fresh_.data() + i + k * w, w) <= quiet) return false;
        return true;
    }

    // The first sound is at scanned_: kLead of what is before it stays
    void cut_lead() {
        heard_ = true;
        const size_t lead = samples(kLead);
        if (scanned_ > lead) {
            fresh_.erase(fresh_.begin(), fresh_.begin() + static_cast<std::ptrdiff_t>(scanned_ - lead));
            fade_in(fresh_.data(), std::min(fresh_.size(), rate_ / 200));
        } else if (joined_ && piece_ > 0) {
            fade_in(fresh_.data(), std::min(fresh_.size(), rate_ / 200));
            fresh_.insert(fresh_.begin(), lead - scanned_, 0.f);
        } else {
            return;
        }
        scanned_ = lead;
    }

    // The seconds of speech a player needs now not to stop where it should not
    double need(double t) const {
        const double r = speed(), l = longer();
        double seconds = sent_ ? 0.0 : cushion_ + kLead;
        if (parts_ && !complete_) {
            seconds = std::max({seconds, cushion_, 1.1 * r * static_cast<double>(least_) * frame_});
            // slower than its speech: what the rest of the piece falls behind while it plays, and for the forecast's error
            // more where the player waits anyway than before the first sound
            const double whole = piece_ < expected_.size() ? 1.15 * l * expected_[piece_] : 0.0;
            if (r > kSlow) seconds += (r - kSlow) * std::clamp(whole - piece_made_, 1.0, 10.0) + (sent_ ? 0.4 : 0.1);
        } else if (!parts_ && known_.piece + r * 4.0 < 4.0 + kPause) {
            // whole pieces, sentences of 4 s made in less: each of the next ones is there when it is its turn. The
            // forecast for one is less sure than for ten together
            const double since = complete_ ? 0.0 : t - began_;
            double work = 0, played = 0, n = 0;
            for (size_t i = piece_; i < expected_.size(); ++i) {
                const double d = l * expected_[i];
                work += known_.piece + r * d;
                seconds = std::max(seconds, (1.0 + 0.2 / std::sqrt(++n)) * work - since - played);
                played += d + kPause;
            }
        }
        return seconds;
    }

    // The middle of the last 40 quiet ms of what was not handed over yet, sent_ when there are none (those before the first
    // sound are none)
    size_t last_gap() const {
        const size_t w = rate_ / 100, from = sent_ ? sent_ : samples(kLead);
        const float quiet = std::max(peak_ * 0.025f, kSound * 0.5f);
        size_t run = 0;
        for (size_t e = clip_.size(); e >= from + w; e -= w) {
            run = level_of(clip_.data() + e - w, w) <= quiet ? run + 1 : 0;
            if (run == 4) return e + w;
        }
        return sent_;
    }

    void hand_over(bool last) {
        const double t = now();
        const bool enough = last || ahead(t) + held() >= need(t);
        // a part is held back until the rest of its piece will be there in time, whole pieces before the first one only:
        // later that would only move the player's wait
        if (!enough && !open_ && (parts_ || !sent_)) return;
        size_t end = clip_.size();
        bool at_gap = true;
        if (parts_ && !complete_ && speed() > kSlow) {
            // it may run dry after all, and not inside a word: up to a gap between two. More only when the player needs it
            // now, and the rest will be there in time or it has begun a word
            const size_t gap = last_gap();
            if (gap > sent_ || !short_of(t) || (!enough && at_gap_)) end = gap;
            else at_gap = false;
        }
        if (end > sent_) {
            if (!live_(clip_.data() + sent_, end - sent_)) throw Cancelled();
            play_end_ = std::max(play_end_, t) + static_cast<double>(end - sent_) / static_cast<double>(rate_);
            sent_ = end;
            at_gap_ = at_gap;
            open_ = parts_ && !complete_;
        }
        // the next frames in half the time that is left
        if (frame_ > 0) batch_ = std::min<size_t>(static_cast<size_t>(0.5 * (ahead(now()) + held()) / std::max(1e-3, speed() * frame_)), 25);
    }

    std::function<bool(const float*, size_t)> live_;
    size_t rate_ = 24000;
    LiveRate& known_;
    double cushion_ = 0.15;
    Clock::time_point start_ = Clock::now();

    std::vector<float> clip_, fresh_;                // what will not change any more; what may still be cut
    size_t sent_ = 0, scanned_ = 0;                  // samples of clip_ handed over; of fresh_ whose level is known
    bool joined_ = false, heard_ = false;            // the pauses are made here; the piece (or the clip) has made a sound
    float peak_ = 0.f;                               // the loudest 10 ms

    std::vector<double> expected_, last_pause_;      // each piece's seconds; those up to the last comma in it (sentences())
    std::vector<size_t> breaks_;                     // the pauses inside each (sentences())
    size_t piece_ = 0;                               // pieces complete
    bool parts_ = false, complete_ = false, open_ = false;   // the piece comes in parts; is complete; has begun to be heard
    bool at_gap_ = true;                             // what was handed over ends between two words
    double said_ = 0, piece_made_ = 0;               // seconds of the complete pieces; of this one
    double began_ = 0, last_frame_ = 0, frame_ = 0;
    size_t began_at_ = 0, frames_ = 0, pending_ = 0, least_ = 2, batch_ = 0;
    double work_ = 0, speech_ = 0;                   // what the speed is measured on
    double play_end_ = 0;                            // when the player has played all it has
};

// The prompts of a live request's sentences begin with the same rows, the voice's, and so do the next request's: the
// decoder's cache is kept from one to the next, and only the rows after those it has are run. Cache: cpu_decoder's KvCache.
template <class Cache>
class LivePrompt {
public:
    // decoder.forward() of the prompt x [n, dim] (its last row and the logits as from the whole prompt); the cache goes on
    // with the frames
    template <class Decoder, class Dims>
    Cache& forward(Decoder& decoder, const Dims& d, float* x, size_t n, float* logits) {
        const size_t D = d.dim, most = std::min(rows_.size() / D, n - 1);
        size_t same = 0;
        while (same < most && std::equal(x + same * D, x + (same + 1) * D, rows_.data() + same * D)) ++same;
        if (!cache_.cap) cache_.init(d.layers, d.kv_heads, d.head_dim, n + 512);
        rows_.resize(same * D);
        std::vector<float> rows(x, x + n * D);
        cache_.len = same;
        decoder.forward(cache_, x + same * D, n - same, logits);
        rows_ = std::move(rows);
        return cache_;
    }

private:
    Cache cache_;
    std::vector<float> rows_;                        // the last prompt's, as they went in
};

// Called by a generator after each frame, with the codes of all its frames so far.
using OnFrame = std::function<void(const std::vector<int32_t>& codes)>;

}  // namespace open_diffusion::speech
