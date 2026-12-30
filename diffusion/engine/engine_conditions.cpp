// Diffusion engine: the prompt: token ids, the CPU text encoders, the condition each pass binds, the head cache. See
// engine_impl.hpp.
#include "engine_impl.hpp"
#include "acestep_text.hpp"
#include "anima_text.hpp"
#include "h3_text.hpp"
#include "ideogram_text.hpp"
#include "ltx25_text.hpp"
#include "moss_text.hpp"
#include "mosssfx_text.hpp"
#include "sa3.hpp"
#include "schedule.hpp"

namespace open_diffusion {

std::string Engine::Impl::head_key(const Res& r) const {
    if (!r.flex || !r.tail.empty() || r.edit || prompt_key == 0) return {};
    const std::string latents = r.sched.at("inputs").at("latents").get<std::string>();
    for (const auto& op : r.head)
        for (const auto& a : op.args)
            if (a.buf == latents) return {};
    std::string key = std::to_string(prompt_key) + " " + std::to_string(vl) + " " + std::to_string(r.grid_w) + "x" +
                      std::to_string(r.grid_h) + " " + std::to_string(video_frames) + " " + std::to_string(r.evals) +
                      " " + std::to_string(guidance) + " " + std::to_string(weights_version) + " " +
                      std::to_string(sampling.sampler) + " " + std::to_string(sampling.scheduler);
    // the evaluations' sigmas: the conditioning is made of them
    key += " " + std::to_string(hash_bytes(eval_sigmas.data(), eval_sigmas.size() * 4));
    return key;
}

void Engine::Impl::run_head(Res& r, const PhaseCallback& on_phase, bool profile, Timing& t) {
    if (r.head.empty()) return;
    const std::string key = head_key(r);
    if (!key.empty() && key == r.head_done[pass]) return;
    r.head_done[pass].clear();                           // a cancelled head leaves half of its results
    std::vector<std::pair<Op*, int>> order;
    for (auto& op : r.head) order.emplace_back(&op, -1);
    execute(r, order, on_phase, profile, t);
    r.head_done[pass] = key;
}

bool Engine::reads_text() const {
    const Impl& m = *impl_;
    return m.parts.any_text();
}

void Engine::encode_text(const std::vector<int32_t>& ids, const std::vector<int32_t>& second_ids) {
    Impl& m = *impl_;
    if (!reads_text()) return;
    // The context takes seconds of CPU and none of the NPU: made here, before the caller takes the NPU, and kept per
    // condition while the ids stay the same, so the same prompt again does not run (or load) the text encoder
    // (Stable Audio 3 takes an empty prompt: its 256 rows are then the learned padding)
    // (MOSS-SoundEffect v2's empty negative prompt: zero rows through text_embedding)
    if ((ids.empty() && !m.parts.sa3_text && !m.parts.sfx_text) || (m.parts.anima_text && second_ids.empty()))
        throw std::runtime_error("the prompt has no tokens");
    const bool same = ids == m.cpu_ids && second_ids == m.cpu_second_ids;
    if (m.parts.ltx_text) {
        if (!same || m.ltx_ctx.empty()) m.ltx_ctx = m.parts.ltx_text->context(ids);
    } else if (!same || m.cpu_ctx.empty()) {
        m.cpu_ctx = m.parts.moss_text ? m.parts.moss_text->context(ids)
                  : m.parts.ideogram_text ? m.parts.ideogram_text->context(ids)
                  : m.parts.h3_text ? m.parts.h3_text->context(ids)
                  : m.parts.acestep_text ? m.parts.acestep_text->context(ids, second_ids)
                  : m.parts.sa3_text ? m.parts.sa3_text->prompt(ids)
                  : m.parts.sfx_text ? m.parts.sfx_text->context(ids)
                                         : m.parts.anima_text->context(ids, second_ids, m.context_rows);
        // ACE-Step's empty condition is a learned row in place of every row of the condition
        if (m.parts.acestep_text && m.pass == 1)
            for (size_t i = 0; i < m.cpu_ctx.size(); ++i) m.cpu_ctx[i] = m.null_condition.at(i % m.null_condition.size());
    }
    m.cpu_ids = ids;
    m.cpu_second_ids = second_ids;
    if (m.low_memory) m.parts.release_text();
}

void Engine::set_text(const std::vector<int32_t>& ids, const std::vector<int32_t>& second_ids) {
    Impl& m = *impl_;
    if (!m.parts.any_text())
        throw std::runtime_error("the model reads token ids (set_tokens)");
    Impl::Res& r = Impl::selected(m.cur);
    m.use_pass(r, m.pass);
    m.prompt_key =
        Impl::hash_bytes(second_ids.data(), second_ids.size() * 4, Impl::hash_bytes(ids.data(), ids.size() * 4));
    const json& in = r.sched.at("inputs");
    const int rows = in.at("context_rows").get<int>(), dim = in.at("context_dim").get<int>();
    if (m.parts.ltx_text) {
        // LTX-2.5: the video connector's rows, every one of them valid (its registers fill what the prompt does not:
        // no text length, the cross attention reads all rows), bf16 from the text path (encode_text)
        encode_text(ids, second_ids);
        const size_t ld = in.value("context_ld", dim);
        Impl::Buf& b = m.buf(r, in.at("context").get<std::string>());
        if (m.ltx_ctx.size() != static_cast<size_t>(rows) * dim || static_cast<size_t>(rows) * ld * 2 > b.bytes)
            throw std::runtime_error("the text encoder's context does not fit the schedule's");
        auto* x = b.bo.map<uint16_t*>();
        std::memset(x, 0, b.bytes);
        for (size_t t = 0; t < static_cast<size_t>(rows); ++t)
            std::memcpy(x + t * ld, m.ltx_ctx.data() + t * dim, static_cast<size_t>(dim) * 2);
        m.apply_ones(r, in.at("context").get<std::string>());
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        m.vl = rows;
        m.bind_heads(r);
        return;
    }
    if (m.parts.moss_text || m.parts.ideogram_text || m.parts.h3_text || m.parts.acestep_text || m.parts.sa3_text ||
        m.parts.sfx_text) {
        // MOSS-Image, Ideogram, MiniMax-H3: one context row per token of the (templated) prompt (the text window's
        // first rows, "context_ld" apart), zero rows after; the attention's key gap and the RoPE take the prompt's
        // length from heads. ACE-Step: the condition's rows (the lyrics, the timbre, the caption: second_ids carries
        // the lyrics' ids), the cross attention's valid length its head.
        encode_text(ids, m.parts.acestep_text ? second_ids : std::vector<int32_t>());
        const int n = static_cast<int>(m.cpu_ctx.size() / static_cast<size_t>(dim));
        if (n == 0 || n > rows) throw std::runtime_error("the prompt must have 1.." + std::to_string(rows) + " rows");
        const size_t ld = in.value("context_ld", dim);
        Impl::Buf& b = m.buf(r, in.at("context").get<std::string>());
        if (m.cpu_ctx.size() != static_cast<size_t>(n) * dim || static_cast<size_t>(rows) * ld * 2 > b.bytes)
            throw std::runtime_error("the text encoder's context does not fit the schedule's");
        auto* x = b.bo.map<uint16_t*>();
        std::memset(x, 0, b.bytes);
        for (size_t t = 0; t < static_cast<size_t>(n); ++t)
            for (size_t c = 0; c < static_cast<size_t>(dim); ++c)
                x[t * ld + c] = schedule::bf16_bits(m.cpu_ctx[t * dim + c]);
        // ACE-Step with reference audio: its timbre row in place of the silence's, after the lyric rows (the empty
        // condition has the learned row there). The kept context is the silence's, so it serves any reference.
        if (m.parts.acestep_text && m.pass == 0 && !m.audio_timbre.empty()) {
            const size_t t = second_ids.size();
            if (m.audio_timbre.size() != static_cast<size_t>(dim) || t >= static_cast<size_t>(n))
                throw std::runtime_error("the reference's timbre row does not fit the condition");
            for (size_t c = 0; c < static_cast<size_t>(dim); ++c) x[t * ld + c] = schedule::bf16_bits(m.audio_timbre[c]);
            m.prompt_key = Impl::hash_bytes(&m.audio_timbre_key, sizeof(m.audio_timbre_key), m.prompt_key);
        }
        // Stable Audio 3: the seconds' row after the prompt's 256 (to_cond_embed of the seconds' embedding)
        if (m.parts.sa3_text) {
            const std::vector<float> sec = m.parts.sa3_text->seconds_row(m.sa3_seconds);
            sa3::dump("ctx_prompt.f32", m.cpu_ctx.data(), m.cpu_ctx.size());
            sa3::dump("ctx_seconds.f32", sec.data(), sec.size());
            if (sec.size() != static_cast<size_t>(dim) || n >= rows) throw std::runtime_error("the seconds' row does not fit the condition");
            for (size_t c = 0; c < static_cast<size_t>(dim); ++c)
                x[static_cast<size_t>(n) * ld + c] = schedule::bf16_bits(sec[c]);
            m.prompt_key = Impl::hash_bytes(&m.sa3_seconds, sizeof(m.sa3_seconds), m.prompt_key);
        }
        // a context row may carry a ones column (ACE-Step's condition_embedder bias): the memset took it
        m.apply_ones(r, in.at("context").get<std::string>());
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        m.vl = n;
        m.bind_heads(r);
        return;
    }
    // Anima, [rows, dim]: the context every block's cross-attention reads, zero rows after the prompt's
    if (rows != m.context_rows) throw std::runtime_error("the schedule's context is not the bundle's");
    encode_text(ids, second_ids);
    const std::vector<float>& ctx = m.cpu_ctx;
    Impl::Buf& b = m.buf(r, in.at("context").get<std::string>());
    if (ctx.size() != static_cast<size_t>(rows) * dim || ctx.size() * 2 > b.bytes)
        throw std::runtime_error("the text encoder's context does not fit the schedule's");
    auto* x = b.bo.map<uint16_t*>();
    std::memset(x, 0, b.bytes);
    for (size_t i = 0; i < ctx.size(); ++i) x[i] = schedule::bf16_bits(ctx[i]);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

bool Engine::Impl::qwen_edit(const Res& r) const {
    return r.edit && r.sched.at("inputs").contains("edit_text");
}

// The text pass's ids of a Qwen-Image 2.1 edit from the prompt's own (tokenized alone, as the pipeline's template
// has it after "<|vision_end|>"): the template's head ids, each picture's vision rows (image_pad_id, which the vision
// tower's rows replace) with the ids between two pictures (the picture's number at "digit"), "<|vision_end|>", the
// prompt cut to leave the text max_text_tokens, the bundle's suffix ids.
std::vector<int64_t> Engine::Impl::qwen_edit_ids(const Res& r, const std::vector<int64_t>& prompt) const {
    const json& in = r.sched.at("inputs");
    const json& et = in.at("edit_text");
    const int refs = r.refs, V = r.tokens() / 4;
    std::vector<int64_t> out = et.at("prefix_ids").get<std::vector<int64_t>>();
    for (int k = 0; k < refs; ++k) {
        out.insert(out.end(), static_cast<size_t>(V), et.at("image_pad_id").get<int64_t>());
        if (k + 1 < refs) {
            std::vector<int64_t> between = et.at("between_ids").get<std::vector<int64_t>>();
            between.at(et.at("digit").at(0).get<size_t>()) = et.at("digit").at(1).get<int64_t>() + k + 2;
            out.insert(out.end(), between.begin(), between.end());
        }
    }
    for (const auto& id : et.at("after_ids")) out.push_back(id.get<int64_t>());
    std::vector<int64_t> suffix;
    for (const auto& id : bundle.at("text").at("suffix_ids")) suffix.push_back(id.get<int64_t>());
    const size_t text = out.size() - static_cast<size_t>(refs) * V + suffix.size();
    const size_t most = in.at("max_text_tokens").get<size_t>();
    if (text >= most) throw std::runtime_error("the edit's template leaves no room for the prompt");
    const size_t keep = std::min(prompt.size(), most - text);
    if (keep == 0) throw std::runtime_error("the prompt has no tokens");
    out.insert(out.end(), prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(keep));
    out.insert(out.end(), suffix.begin(), suffix.end());
    if (out.size() > in.at("te_rows").get<size_t>()) throw std::runtime_error("the edit's text does not fit its rows");
    return out;
}

int Engine::Impl::qwen_edit_prefix(const Res& r) const {
    const int refs = r.refs, T = r.tokens();
    return prompt_rows() - prefix_tokens() - refs * (T / 4) + refs * T;
}

int Engine::Impl::qwen_edit_frame(const Res& r) const {
    return qwen_edit_prefix(r) - r.refs * r.tokens() + r.refs * std::max(r.grid_w, r.grid_h);
}

// The positions an edit reaches: the text pass's last (its text after the pictures, each taking the larger side of its
// merged grid) and the transformer's (the image's frame, the text's height and width shifted by half the image's
// sides), within the RoPE tables' reach (edit_text "max_position").
std::string Engine::Impl::qwen_position_problem(const Res& r) const {
    const int most = r.sched.at("inputs").at("edit_text").at("max_position").get<int>();
    const int V = r.tokens() / 4, m = std::max(r.grid_w, r.grid_h) / 2;
    const int te_last = prompt_rows() - 1 - r.refs * (V - m);
    const int dit_last = qwen_edit_frame(r) + (std::max(r.grid_w, r.grid_h) + 1) / 2;
    if (te_last <= most && dit_last <= most) return "";
    return "The prompt and the reference pictures together are too long for the model: use a shorter prompt, fewer "
           "reference pictures or a less elongated size";
}

void Engine::set_tokens(const std::vector<int64_t>& given) {
    Impl& m = *impl_;
    if (m.parts.anima_text) throw std::runtime_error("the model reads its prompt through its text encoder (set_text)");
    Impl::Res& r = Impl::selected(m.cur);
    m.use_pass(r, m.pass);
    // a Qwen-Image 2.1 edit: the prompt's own ids in the edit's template, over its text pass's rows
    const bool qwen = m.qwen_edit(r);
    const std::vector<int64_t> ids = qwen ? m.qwen_edit_ids(r, given) : given;
    const int max_rows = qwen ? r.sched.at("inputs").at("te_rows").get<int>() : m.max_tokens;
    m.prompt_key = Impl::hash_bytes(ids.data(), ids.size() * 8);
    // the length as given, not up to the first pad id: a prompt may itself hold that token
    int n_real = static_cast<int>(ids.size());
    if (n_real == 0 || n_real > max_rows)
        throw std::runtime_error("the prompt must have 1.." + std::to_string(max_rows) + " tokens");
    Impl::Buf& xt = m.buf(r, r.sched.at("inputs").at("tokens").get<std::string>());
    auto* x = xt.bo.map<uint16_t*>();
    std::memset(x, 0, xt.bytes);
    int rows = m.bundle.at("embed").at("rows").get<int>();
    if (static_cast<size_t>(max_rows) * r.token_row * 2 > xt.bytes)
        throw std::runtime_error("the schedule's token rows do not fit its buffer");
    for (int t = 0; t < max_rows; ++t) {
        int64_t id = t < n_real ? ids[t] : m.pad_id;
        if (id < 0 || id >= rows) throw std::runtime_error("token id out of range");
        // a failed read leaves the stream failed: cleared, so that one does not empty every later prompt
        m.embed.clear();
        m.embed.seekg(static_cast<std::streamoff>(id) * m.embed_dim * 2);
        m.embed.read(reinterpret_cast<char*>(x + static_cast<size_t>(t) * r.token_row), m.embed_dim * 2);
        if (!m.embed) throw std::runtime_error("cannot read the embedding table at token " + std::to_string(id));
    }
    xt.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    // te_attn masks keys at or past valid_len, the prompt's length: its heads switch to
    // that length's kernel
    m.vl = n_real;
    m.bind_heads(r);
}

// What follows from the prompt beside its buffers: the RoPE of the models that make it per request.
void Engine::Impl::write_rope(Res& r) {
    if (r.edit && r.sched.at("inputs").contains("reference_rope")) write_reference_rope(r);
    switch (family->rope) {
    case Family::kH3Rope: write_h3_rope(r); break;
    case Family::kLtxRope: write_ltx_rope(r); break;
    case Family::kH3VideoRope: write_h3v_rope(r); break;
    case Family::kNoRope: break;
    }
}

// The activations that hold a prompt: what the host writes of it, and what the ops before the steps leave for them.
std::vector<std::string> Engine::Impl::prompt_buffers(const Res& r) const {
    const json& in = r.sched.at("inputs");
    std::set<std::string> before, names;
    for (const auto& op : r.head)
        for (const auto& a : op.args) before.insert(a.buf);
    for (const auto& op : r.step_tmpl)
        for (const auto& a : op.args)
            if (before.count(a.buf) && r.bufs.count(a.buf) && !r.sched.at("init").contains(a.buf)) names.insert(a.buf);
    for (const char* shared : {"latents", "dt", "mod"})
        if (in.contains(shared)) names.erase(in.at(shared).get<std::string>());
    for (const char* written : {"context", "tokens", "caption"})
        if (in.contains(written)) names.insert(in.at(written).get<std::string>());
    // MiniMax-H3's RoPE element counts from the prompt's length
    if ((family->rope == Family::kH3Rope || family->rope == Family::kH3VideoRope) && in.contains("rope"))
        names.insert(in.at("rope").value("buffer", std::string("PARAMS")));
    // an Ideogram 4.6 edit: the references' MRoPE base is the prompt's length
    if (in.contains("reference_rope")) names.insert(in.at("reference_rope").at("buffer").get<std::string>());
    return {names.begin(), names.end()};
}

// Make p the condition set_text / set_tokens write and the prompt's length is read of (0 the prompt, 1 the negative).
void Engine::Impl::use_prompt(int p) {
    if (pass == p) return;
    std::swap(vl, other_prompt.vl);
    std::swap(prompt_key, other_prompt.key);
    std::swap(cpu_ids, other_prompt.ids);
    std::swap(cpu_second_ids, other_prompt.second_ids);
    std::swap(cpu_ctx, other_prompt.ctx);
    std::swap(ltx_ctx, other_prompt.ltx);
    pass = p;
}

// Bind every run to the condition's buffers and heads. Nothing may be in flight.
void Engine::Impl::use_pass(Res& r, int p) {
    use_prompt(p);
    if (r.pass == p) return;
    const std::vector<std::string> names = prompt_buffers(r);
    for (const auto& name : names) {
        Buf& b = r.bufs.at(name);
        if (!r.other.count(name)) {
            Buf copy = alloc(b.bytes);
            b.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            std::memcpy(copy.bo.map<void*>(), b.bo.map<const void*>(), b.bytes);
            copy.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            r.other.emplace(name, std::move(copy));
        }
        std::swap(b, r.other.at(name));
    }
    size_t n = 0;
    const bool made = !r.other_heads.pre.empty();
    r.each_op([&](Op& op) {
        for (size_t i = 0; i < op.args.size(); ++i) {
            const Arg& a = op.args[i];
            if (r.other.count(a.buf)) op.run.set_arg(static_cast<int>(i), view(r, a.buf, a.off + op.k * a.stride, a.n));
        }
        if (!made) r.other_heads.pre.emplace_back();
        std::swap(op.pre, r.other_heads.pre[n++]);
    });
    std::swap(r.bound, r.other_heads.bound);
    r.pass = p;
}

}  // namespace open_diffusion
