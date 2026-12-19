// Diffusion engine: the prompt: token ids, the CPU text encoders, the condition each pass binds, the head cache. See
// engine_impl.hpp.
#include "engine_impl.hpp"
#include "acestep_text.hpp"
#include "anima_text.hpp"
#include "h3_text.hpp"
#include "ideogram_text.hpp"
#include "ltx25_text.hpp"
#include "moss_text.hpp"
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
    if (ids.empty() || (m.parts.anima_text && second_ids.empty())) throw std::runtime_error("the prompt has no tokens");
    const bool same = ids == m.cpu_ids && second_ids == m.cpu_second_ids;
    if (m.parts.ltx_text) {
        if (!same || m.ltx_ctx.empty()) m.ltx_ctx = m.parts.ltx_text->context(ids);
    } else if (!same || m.cpu_ctx.empty()) {
        m.cpu_ctx = m.parts.moss_text ? m.parts.moss_text->context(ids)
                  : m.parts.ideogram_text ? m.parts.ideogram_text->context(ids)
                  : m.parts.h3_text ? m.parts.h3_text->context(ids)
                  : m.parts.acestep_text ? m.parts.acestep_text->context(ids, second_ids)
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
    if (m.parts.moss_text || m.parts.ideogram_text || m.parts.h3_text || m.parts.acestep_text) {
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

void Engine::set_tokens(const std::vector<int64_t>& ids) {
    Impl& m = *impl_;
    if (m.parts.anima_text) throw std::runtime_error("the model reads its prompt through its text encoder (set_text)");
    Impl::Res& r = Impl::selected(m.cur);
    m.use_pass(r, m.pass);
    m.prompt_key = Impl::hash_bytes(ids.data(), ids.size() * 8);
    // the length as given, not up to the first pad id: a prompt may itself hold that token
    int n_real = static_cast<int>(ids.size());
    if (n_real == 0 || n_real > m.max_tokens)
        throw std::runtime_error("the prompt must have 1.." + std::to_string(m.max_tokens) + " tokens");
    Impl::Buf& xt = m.buf(r, r.sched.at("inputs").at("tokens").get<std::string>());
    auto* x = xt.bo.map<uint16_t*>();
    std::memset(x, 0, xt.bytes);
    int rows = m.bundle.at("embed").at("rows").get<int>();
    for (int t = 0; t < m.max_tokens; ++t) {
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
