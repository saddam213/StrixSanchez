// Diffusion engine: configurations, kernels, views, binding, heads, execute and the host ops between two NPU ops. See
// engine_impl.hpp.
#include "engine_impl.hpp"
#include "h3v.hpp"
#include "krea2.hpp"
#include "schedule.hpp"

namespace open_diffusion {

namespace {

bool is_step_phase(const std::string& p) {
    return p.size() > 4 && p.compare(0, 4, "step") == 0 &&
           std::all_of(p.begin() + 4, p.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
}

}  // namespace

xrt::ext::kernel& Engine::Impl::kernel(Res& r, const std::string& name) {
    auto it = r.kernels.find(name);
    if (it == r.kernels.end()) {
        const Probe probe("kernel", true);
        it = r.kernels.emplace(name, xrt::ext::kernel(r.ctx, name)).first;
    }
    return it->second;
}

void Engine::Impl::make_kernels(Res& r, const std::vector<std::string>& names) {
    std::vector<std::string> todo;
    for (const auto& name : names)
        if (!r.kernels.count(name) && std::find(todo.begin(), todo.end(), name) == todo.end()) todo.push_back(name);
    if (todo.size() < 2) return;
    const Probe probe("kernels");
    std::vector<std::optional<xrt::ext::kernel>> made(todo.size());
    std::atomic<size_t> next{0};
    const auto work = [&]() {
        for (size_t i = next++; i < todo.size(); i = next++) made[i].emplace(r.ctx, todo[i]);
    };
    std::vector<std::future<void>> workers;
    for (size_t i = 0; i < std::min<size_t>(kKernelThreads, todo.size()); ++i)
        workers.push_back(std::async(std::launch::async, work));
    for (auto& w : workers) w.wait();
    for (auto& w : workers) w.get();                 // a kernel the ELF does not have throws here
    for (size_t i = 0; i < todo.size(); ++i) r.kernels.emplace(todo[i], std::move(*made[i]));
}

std::vector<std::string> Engine::Impl::head_names(const Res& r, const Op& op) const {
    auto named = [](std::string pattern, int n) {
        pattern.replace(pattern.find("{n}"), 3, std::to_string(n));
        return pattern;
    };
    std::vector<std::string> out;
    if (!op.heads.is_null()) {
        const int P = prompt_rows(), L = caption_rows(), T32 = image_rows(r);
        for (auto& [slot, what] : op.heads.items()) {
            const std::string s = what.get<std::string>();
            const int n = s == "prompt" ? P : s == "caption" ? L : s == "image_rows" ? T32
                        : s == "image_rows+caption" ? T32 + L : s == "grid_w" ? r.grid_w
                        : s == "image" || s == "video" ? r.tokens() : s == "cap_pos" ? L + 1
                        : s == "media" ? r.sched.at("preset").at("x_video_row").get<int>() + r.tokens()
                        : s == "audio" ? r.sched.at("preset").at("x_video_row").get<int>() -
                                             2 * h3v::audio_latents(video_frames)
                        : s == "window" ? text_window(P) : s == "text_rows+image" ? text_rows() + r.tokens()
                        : s == "te_tokens" ? P : s == "text" ? P - prefix_tokens()
                        : s == "image_rows+text" ? r.T + P - prefix_tokens()
                        // an edit configuration's (flux3_pipeline EDIT_HEAD_VALUES): R reference rows, rT of
                        // them the references'
                        : s == "ref_rows" ? r.ref_rows() : s == "ref_lead" ? r.ref_rows() - r.refs * r.ref_tokens()
                        : s == "ref_cp" ? 2 * r.ref_rows() - (r.refs + 1) * r.tokens()
                        : s == "ref_grid_w" ? r.ref_grid_w()
                        : s == "edit_gap" ? text_rows() + r.ref_rows() - r.refs * r.ref_tokens()
                        : s == "edit_rows+image" ? text_rows() + r.ref_rows() + r.tokens()
                        // a Qwen-Image 2.1 edit's (qwen21_pipeline EDIT_HEAD_VALUES)
                        : s == "vision_tokens" ? r.tokens() / 4 : s == "vision_grid_w" ? r.grid_w / 2
                        : s == "refs" ? r.refs : s == "edit_prefix" ? qwen_edit_prefix(r)
                        : s == "edit_frame" ? qwen_edit_frame(r)
                        : s == "prefix_rows+image" ? r.sched.at("host_ops").at(0).at("prefix_rows").get<int>() + r.tokens()
                        // Stable Audio 3's: a bucket's rows (its frames, padding and memory tokens)
                        : s == "rows" ? r.sched.value("rows", r.T) : -1;
            if (n < 0) throw std::runtime_error("the schedule names an unknown head value " + s);
            out.push_back(named(flex.at("heads").at(slot).get<std::string>(), n));
        }
        return out;
    }
    if (!r.flex) {
        if (!vl_stream.empty() && op.stream == vl_stream)
            out.push_back(r.set_names[op.set] + ":" + named(vl_head, vl ? vl : vl_max));
        return out;
    }
    const json& needs = flex.at("needs");
    auto need = needs.find(op.stream);
    if (need == needs.end()) return out;
    for (const auto& slot : *need) {
        const std::string s = slot.get<std::string>();
        int n = r.edit ? r.tokens() : 0;             // ni: the image's tokens when references follow
        if (s == "vl")
            n = op.stream == vl_stream ? (vl ? vl : max_tokens) : max_tokens + r.tokens() * (1 + r.refs);
        else if (s == "gw") n = r.grid_w;
        out.push_back(named(flex.at("heads").at(s).get<std::string>(), n));
    }
    return out;
}

Engine::Impl::Buf& Engine::Impl::buf(Res& r, const std::string& name) {
    auto it = r.bufs.find(name);
    if (it != r.bufs.end()) return it->second;
    it = weights.find(name);
    if (it == weights.end()) throw std::runtime_error("schedule names an unknown buffer " + name);
    return it->second;
}

xrt::bo& Engine::Impl::view(Res& r, const std::string& name, size_t off, size_t n) {
    Buf& b = buf(r, name);
    if (off == 0 && (n == 0 || n == b.bytes)) return b.bo;
    if (n == 0) n = b.bytes - off;
    if (!in_range(off, n, b.bytes)) throw std::runtime_error("view past the end of " + name);
    auto key = std::make_pair(off, n);
    auto it = b.views.find(key);
    if (it == b.views.end()) it = b.views.emplace(key, xrt::bo(b.bo, n, off)).first;
    return it->second;
}

Engine::Impl::Buf Engine::Impl::alloc(size_t bytes, bool direct_read) {
    // a buffer a file is read straight into (cpu_text::read_file) gets the whole pages an unbuffered read writes
    const size_t held = direct_read ? (bytes + 4095) / 4096 * 4096 : bytes;
    Buf b;
    b.bo = xrt::ext::bo(dev, held);
    b.bytes = bytes;
    std::memset(b.bo.map<void*>(), 0, held);
    return b;
}

void Engine::Impl::bind(Res& r, Op& op) {
    op.run = xrt::run(kernel(r, r.set_names[op.set] + ":" + op.stream));
    const Probe probe("bind arguments", true);
    int i = 0;
    for (const auto& a : op.args) op.run.set_arg(i++, view(r, a.buf, a.off + op.k * a.stride, a.n));
    op.pre.clear();
    r.bound.vl = -1;                                 // bind_heads makes its heads
}

Engine::Impl::Op Engine::Impl::make_op(Res& r, int set, const std::string& name, const std::string& phase,
                                        const std::vector<Arg>& args, size_t k, const json& heads, int host) {
    Op op;
    op.heads = heads;
    op.host = host;
    op.set = set;
    op.stream = name;
    op.phase = phase;
    op.args = args;
    op.k = k;
    bind(r, op);
    return op;
}

void Engine::Impl::bind_heads(Res& r) {
    if (r.bound.vl == vl && (!r.flex || (r.bound.tokens == r.tokens() && r.bound.w == r.grid_w &&
                                         r.bound.refs == r.refs && r.bound.frames == video_frames)))
        return;
    const Probe probe("bind heads");
    std::vector<std::string> names;
    r.each_op([&](Op& op) {
        for (auto& name : head_names(r, op)) names.push_back(std::move(name));
    });
    make_kernels(r, names);
    r.each_op([&](Op& op) {
        op.pre.clear();
        for (const auto& name : head_names(r, op)) op.pre.emplace_back(kernel(r, name));
    });
    r.bound.vl = vl;
    r.bound.tokens = r.tokens();
    r.bound.w = r.grid_w;
    r.bound.refs = r.refs;
    r.bound.frames = video_frames;
}

std::vector<Engine::Impl::Arg> Engine::Impl::op_args(const json& o) {
    std::vector<Arg> out;
    for (const auto& a : o.at(2)) {
        Arg x;
        x.buf = a.at(0).get<std::string>();
        x.off = a.at(1).get<size_t>();
        x.n = a.at(2).get<size_t>();
        out.push_back(std::move(x));
    }
    return out;
}

Engine::Impl::Res& Engine::Impl::selected(Res* r) {
    if (!r) throw std::runtime_error("no resolution is selected (Engine::select)");
    return *r;
}

std::vector<std::pair<Engine::Impl::Op*, int>> Engine::Impl::op_order(Res& r, int steps, bool with_head) {
    std::vector<std::pair<Op*, int>> out;
    if (with_head)
        for (auto& op : r.head) out.emplace_back(&op, -1);
    for (int k = 0; k < steps; ++k)
        for (auto& op : r.step_ops[k % kStepSets]) out.emplace_back(&op, k);
    for (auto& op : r.tail) out.emplace_back(&op, -1);
    return out;
}

void Engine::Impl::rebind(Res& r, std::vector<Op>& set, int k) {
    for (auto& op : set) {
        if (op.k == static_cast<size_t>(k)) continue;
        op.k = static_cast<size_t>(k);
        int i = 0;
        for (const auto& a : op.args) {
            if (a.stride) op.run.set_arg(i, view(r, a.buf, a.off + op.k * a.stride, a.n));
            ++i;
        }
    }
}

// A configuration's schedule, its ELF as one hardware context, and a kernel for every stream it runs (making them costs
// 1 to 2.5 s of CPU inside XRT: make_kernels).
std::unique_ptr<Engine::Impl::Res> Engine::Impl::open_res(int size, bool edit, int bucket) {
    auto rp = std::make_unique<Res>();
    Res& r = *rp;
    r.flex = bucket > 0;
    r.key = r.flex ? (edit ? edit_key(bucket) : bucket_key(bucket)) : config_key(size, edit);
    r.edit = edit;
    const bool flex_vae = buckets_only && !r.flex;          // the VAE: a configuration of the bucket kernel set
    const json& set_manifest = flex_vae ? flex.at("vae") : r.flex ? flex : manifest;
    // the configuration's ELF: every set as one hardware context (compose_elf.py); its schedule is the kernel set's
    // for a bucket, the model's otherwise
    std::string elf, kernel_schedule, schedule;   // schedule: the model's file
    if (flex_vae) {
        elf = set_manifest.at("elf").get<std::string>();
        schedule = bundle.at("vae").get<std::string>();
    } else if (r.flex) {
        const json& b = flex.at(edit ? "edits" : "buckets").at(std::to_string(bucket));
        elf = b.at("elf").get<std::string>();
        kernel_schedule = b.at("schedule").get<std::string>();
    } else {
        const json& elfs = manifest.at("elf");
        if (!elfs.contains(r.key))
            throw std::runtime_error("kernel set " + kernel_set->describe() + " has no ELF for " + r.key);
        elf = elfs.at(r.key).get<std::string>();
        schedule = schedule_file(size, edit);
    }
    for (const auto& s : set_manifest.at("sets")) {
        r.set_index[s.get<std::string>()] = static_cast<int>(r.set_names.size());
        r.set_names.push_back(s.get<std::string>());
    }
    const Probe probe_open("open configuration");
    {
        const Probe probe("read ELF");
        // XRT copies what it needs of the bytes (a run that overwrote them right after this gave the same images), so
        // they go when this block ends
        const std::vector<char> bytes = kernel_set->bytes(elf);
        r.elf = xrt::elf(bytes.data(), bytes.size());
    }
    try {
        const Probe probe("hardware context");
        r.ctx = xrt::hw_context(dev, r.elf, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
    } catch (const std::exception& e) {
        throw std::runtime_error("cannot open a hardware context from " + elf + " of " + kernel_set->describe() +
                                 " (the NPU driver must support full ELFs with several PDIs): " + e.what());
    }
    r.sched = kernel_schedule.empty() ? file_json(schedule) : kernel_set->json(kernel_schedule);
    // every kernel the configuration runs, the sets' configure kernels with them
    std::vector<std::string> names;
    for (const auto& name : r.set_names) {
        const json& c = set_manifest.at("cfg").at(name);
        if (!c.is_array() || c.size() != 2)
            throw std::runtime_error("kernel set " + kernel_set->describe() + ": set " + name + " needs two cfg kernels");
        names.push_back(c[0].get<std::string>());
        names.push_back(c[1].get<std::string>());
    }
    for (const auto& o : r.sched.at("ops")) names.push_back(o.at(0).get<std::string>() + ":" + o.at(1).get<std::string>());
    make_kernels(r, names);
    for (size_t i = 0; i < r.set_names.size(); ++i)
        r.cfg_kernel.push_back({kernel(r, names[2 * i]), kernel(r, names[2 * i + 1])});
    r.cfg_runs.resize(r.set_names.size());
    r.R = r.flex ? 0 : r.sched.at("R").get<int>();
    r.T = r.sched.at(r.flex ? "tokens" : "image_tokens").get<int>();
    r.C = r.sched.at("latent_channels").get<int>();
    r.token_row = r.sched.at("inputs").value("token_row_elems", 0);
    r.schedule_steps = r.sched.at("steps").get<int>();
    return rp;
}

Engine::Impl::Res& Engine::Impl::load_res(int size, bool edit, int bucket) {
    const std::string key = bucket > 0 ? (edit ? edit_key(bucket) : bucket_key(bucket)) : config_key(size, edit);
    auto found = res.find(key);
    if (found != res.end()) return *found->second;
    // a configuration whose weights are buffers of its own (MiniMax-H3-Video's decoder) needs none of the model's:
    // in low memory mode they are not read again for it
    const bool own_weights = bucket == 0 && h3v_blocks;
    if (!own_weights) ensure_weights();
    std::unique_ptr<Res> rp = open_res(size, edit, bucket);
    Res& r = *rp;
    const Probe probe_load("load configuration");

    // Split the op list: head, schedule_steps contiguous step groups, tail.
    std::vector<std::vector<const json*>> groups;
    std::vector<const json*> head, tail;
    for (const auto& o : r.sched.at("ops")) {
        std::string ph = o.at(3).get<std::string>();
        if (is_step_phase(ph)) {
            if (!tail.empty()) throw std::runtime_error("the schedule's steps are not contiguous");
            size_t k = std::stoul(ph.substr(4));
            if (k == groups.size()) groups.emplace_back();
            else if (k + 1 != groups.size())
                throw std::runtime_error("the schedule's steps are out of order at " + ph);
            groups[k].push_back(&o);
        } else {
            (groups.empty() ? head : tail).push_back(&o);
        }
    }
    if (static_cast<int>(groups.size()) != r.schedule_steps || (groups.empty() && !buckets_only))
        throw std::runtime_error("the schedule has " + std::to_string(groups.size()) +
                                 " step phases, not " + std::to_string(r.schedule_steps));

    // The step template, and each arg's stride from step 0 to step 1. Every later step
    // must lie on the same line, or step k of another count could not be derived.
    const json& inputs = r.sched.at("inputs");
    const int caption_pad_op = inputs.value("caption_pad_op", -1), caption_op = inputs.value("caption_op", -1);
    for (size_t i = 0; !groups.empty() && i < groups[0].size(); ++i) {
        const json& o = *groups[0][i];
        StepOp sp;
        if (o.size() > 4) sp.heads = o[4];
        if (static_cast<int>(i) == caption_op) sp.host = kHostCaptionCopy;
        sp.set = r.set_index.at(o.at(0).get<std::string>());
        sp.stream = o.at(1).get<std::string>();
        sp.args = op_args(o);
        for (size_t k = 1; k < groups.size(); ++k) {
            std::string where = "step " + std::to_string(k) + " op " + std::to_string(i);
            if (groups[k].size() != groups[0].size())
                throw std::runtime_error("the schedule's steps differ in length");
            const json& q = *groups[k][i];
            auto qa = op_args(q);
            if (q.at(0) != o.at(0) || q.at(1) != o.at(1) || qa.size() != sp.args.size())
                throw std::runtime_error(where + " is not step 0's");
            for (size_t j = 0; j < qa.size(); ++j) {
                Arg& a = sp.args[j];
                if (qa[j].buf != a.buf || qa[j].n != a.n || qa[j].off < a.off)
                    throw std::runtime_error(where + " reads another buffer than step 0's");
                if (k == 1) a.stride = qa[j].off - a.off;
                if (qa[j].off != a.off + k * a.stride)
                    throw std::runtime_error(where + " is not step 0's moved on by a fixed stride");
            }
        }
        r.step_tmpl.push_back(std::move(sp));
    }

    // Activations, with room for kMaxSteps where a view moves per step.
    std::map<std::string, size_t> need;
    for (const auto& sp : r.step_tmpl)
        for (const auto& a : sp.args)
            if (a.stride) {
                // the last step's view, and the whole of its slot: set_steps writes DT as
                // kMaxSteps full slots (klein_pipeline.dt_params)
                size_t end = a.off + std::max(static_cast<size_t>(kMaxSteps - 1) * a.stride + a.n,
                                              static_cast<size_t>(kMaxSteps) * a.stride);
                need[a.buf] = std::max(need[a.buf], end);
            }
    std::optional<Probe> probe_buffers(std::in_place, "buffers");
    for (auto& [name, bytes] : r.sched.at("buffers").items()) {
        size_t n = bytes.get<size_t>();
        auto it = need.find(name);
        if (it != need.end()) n = std::max(n, it->second);
        // a buffer that is a part of a large file is read straight into (below)
        const json& init = r.sched.at("init");
        r.bufs.emplace(name, alloc(n, init.contains(name) && init.at(name).is_array()));
    }
    check_schedule(r);
    for (auto& [name, file] : r.sched.at("init").items()) {
        Buf& b = buf(r, name);
        if (file.is_array()) {
            // [file, byte offset]: the buffer is a part of a large file (a decoder block's packed weights)
            const std::string part_name = file.at(0).get<std::string>();
            const size_t off = file.at(1).get<size_t>();
            if (files->in_config(part_name)) {
                const std::vector<char> d = files->bytes(part_name);
                if (!in_range(off, b.bytes, d.size())) throw std::runtime_error(part_name + " is shorter than " + name + " needs");
                std::memcpy(b.bo.map<char*>(), d.data() + off, b.bytes);
                continue;
            }
            const fs::path part = files->path(part_name);
            if (!in_range(off, b.bytes, fs::file_size(part)))
                throw std::runtime_error(part.string() + " is shorter than " + name + " needs");
            cpu_text::read_file(part, off, b.bytes, b.bo.map<char*>(), 4);
            continue;
        }
        // not straight into the buffer: an unbuffered read writes whole pages, the buffer may end before the file's
        // last one does
        const std::string fname = file.get<std::string>();
        std::vector<char> d = file_bytes(fname);
        if (d.size() > b.bytes) throw std::runtime_error(fname + " is larger than its buffer");
        std::memcpy(b.bo.map<void*>(), d.data(), d.size());
        if (name == kTfBuf) r.tf0 = d;
        if (name == kDtBuf) r.dt0 = std::move(d);
    }
    if (!r.flex && !buckets_only && (r.tf0.empty() || r.dt0.empty()))
        throw std::runtime_error(std::string("the schedule does not initialise ") + kTfBuf + " and " + kDtBuf);
    apply_ones(r);
    for (auto& [name, b] : r.bufs) b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    r.evals = r.schedule_steps;
    probe_buffers.reset();

    const Probe probe_ops("head and tail ops");
    for (size_t i = 0; i < head.size(); ++i) {
        const json* o = head[i];
        r.head.push_back(make_op(r, r.set_index.at(o->at(0).get<std::string>()), o->at(1).get<std::string>(),
                                 o->at(3).get<std::string>(), op_args(*o), 0, o->size() > 4 ? o->at(4) : json(),
                                 static_cast<int>(i) == caption_pad_op ? kHostCaptionPad : 0));
        if (r.sched.contains("host_ops"))
            for (size_t k = 0; k < r.sched.at("host_ops").size(); ++k)
                if (r.sched.at("host_ops")[k].at("before_op").get<size_t>() == i) {
                    r.head.back().host =
                        r.sched.at("host_ops")[k].value("action", std::string()) == "qwen21_prefix" ? kHostQwenPrefix
                                                                                               : kHostLayerwise;
                    r.head.back().host_arg = static_cast<int>(k);
                }
    }
    for (const json* o : tail)
        r.tail.push_back(make_op(r, r.set_index.at(o->at(0).get<std::string>()), o->at(1).get<std::string>(),
                                 o->at(3).get<std::string>(), op_args(*o), 0, o->size() > 4 ? o->at(4) : json()));
    r.bound.vl = -1;                                     // no heads yet: bind_heads
    return *res.emplace(key, std::move(rp)).first->second;
}

void Engine::Impl::check_schedule(Res& r) {
    const std::string what = "the schedule of configuration " + r.key;
    const json& in = r.sched.at("inputs");
    const auto bytes_of = [&](const char* input) -> uint64_t { return buf(r, in.at(input).get<std::string>()).bytes; };
    const auto too_small = [&](const std::string& problem) { return std::runtime_error(what + ": " + problem); };
    if (r.T <= 0 || r.C <= 0 || r.token_row < 0) throw too_small("it has no image tokens or latent channels");
    // the prompt's tokens (set_tokens): max_tokens rows of token_row elements, the first embed_dim of each written
    if (in.contains("tokens") && bundle.contains("embed")) {
        if (max_tokens < 1 || embed_dim < 1 || embed_dim > r.token_row)
            throw too_small("its token rows of " + std::to_string(r.token_row) + " elements do not hold the embedding's " +
                            std::to_string(embed_dim));
        const uint64_t need = checked_mul(checked_add(checked_mul(static_cast<uint64_t>(max_tokens) - 1, r.token_row, what),
                                                      embed_dim, what), 2, what);
        if (need > bytes_of("tokens"))
            throw too_small("its tokens buffer does not hold the bundle's " + std::to_string(max_tokens) + " prompt tokens");
    }
    // the latents (set_noise, run_on_host, decode_tiles): T rows of C, a row's latent values in its first elements
    if (in.contains("latents") && !in.contains("latent_rows")) {
        if (r.sched.value("latent_values", r.C) > r.C) throw too_small("its latent values do not fit a latent row");
        if (checked_mul(checked_mul(r.T, r.C, what), 2, what) > bytes_of("latents"))
            throw too_small("its latents buffer does not hold " + std::to_string(r.T) + " tokens of " + std::to_string(r.C));
    }
    // the caption (host_action): the rows of the longest prompt, the model's pad token in the first elements of each
    if (in.contains("caption") && in.contains("caption_row_elems")) {
        const uint64_t row = in.at("caption_row_elems").get<uint64_t>();
        const uint64_t rows = (static_cast<uint64_t>(std::max(max_tokens, 0)) + 31) / 32 * 32;
        if (checked_mul(checked_mul(rows, row, what), 2, what) > bytes_of("caption"))
            throw too_small("its caption buffer does not hold " + std::to_string(rows) + " rows");
        if (in.contains("caption_pad") && bundle.at("mod").at("element").get<uint64_t>() > row)
            throw too_small("its caption rows do not hold the pad token");
    }
    // the picture (read_rgb): R x R pixels in rows of rgba_used_bytes, rgba_row_bytes apart
    if (r.R > 0 && r.sched.contains("outputs") && r.sched.at("outputs").contains("rgba")) {
        const json& o = r.sched.at("outputs");
        const uint64_t row = o.at("rgba_row_bytes").get<uint64_t>(), used = o.at("rgba_used_bytes").get<uint64_t>();
        const uint64_t px4 = static_cast<uint64_t>(r.R) * r.R * 4;
        if (used == 0 || used % 4 || used > row || px4 % used ||
            checked_mul(px4 / used, row, what) > buf(r, o.at("rgba").get<std::string>()).bytes)
            throw too_small("its picture buffer does not hold " + std::to_string(r.R) + " x " + std::to_string(r.R) + " pixels");
    }
}

void Engine::Impl::execute(Res& r, const std::vector<std::pair<Op*, int>>& order, const PhaseCallback& on_phase,
                           bool profile, Timing& t, const std::function<void(int)>& before_step) {
    Impl& m = *this;
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    // A stretch is one set's configure-only run and the ops after it on that set, submitted
    // as ONE xrt::runlist, which XRT executes atomically. The configuration is register
    // writes the firmware does not know about: if another process's context takes the NPU
    // between two of our commands, ours comes back without it and the next op hangs. So
    // every stretch configures first, and a switch can only fall between stretches.
    // Every stretch is waited on (a run never waited on cannot be started again).
    struct Stretch {
        xrt::runlist list;
        std::string what;
        int set = -1, v = 0;
        size_t cfg = 0;                           // its configure run, pool index
    };
    // A configure run goes back to its pool's free list once its stretch has completed, so
    // an image holds about as many as are in flight, not one per stretch: the driver gives
    // every run its own copy of its control code from a bounded heap ("Cannot extend beyond
    // 8 banks"), and a configure's is a whole set's register writes.
    std::vector<std::array<std::vector<size_t>, 2>> cfg_free(r.set_names.size());
    for (size_t set = 0; set < cfg_free.size(); ++set)
        for (int v = 0; v < 2; ++v)
            for (size_t i = r.cfg_runs[set][v].size(); i-- > 0;) cfg_free[set][v].push_back(i);
    std::deque<Stretch> inflight;
    std::optional<Stretch> open;
    auto wait_oldest = [&] {
        Stretch s = std::move(inflight.front());
        inflight.pop_front();
        try {
            s.list.wait();
        } catch (const xrt::runlist::command_error& e) {
            throw std::runtime_error(s.what + ": state " + std::to_string(static_cast<int>(e.get_command_state())));
        }
        cfg_free[s.set][s.v].push_back(s.cfg);
    };
    auto close = [&] {
        if (!open) return;
        if (inflight.size() >= kMaxStretchesInFlight) wait_oldest();
        open->list.execute();
        inflight.push_back(std::move(*open));
        open.reset();
    };
    auto drain = [&] {
        close();
        while (!inflight.empty()) wait_oldest();
    };
    int cur_set = -1, order_set = -1;
    std::string cur_phase;
    auto t0 = clk::now(), tp = t0;
    const bool op_profile = OpProfile::on();
    profile = profile || op_profile;
    try {
        for (auto [opp, k] : order) {
            Impl::Op& op = *opp;
            const std::string phase = k < 0 ? op.phase : "step" + std::to_string(k);
            if (phase != cur_phase) {
                drain();
                auto now = clk::now();
                if (!cur_phase.empty()) t.phases.emplace_back(cur_phase, secs(tp, now));
                tp = now;
                // the latents the phase starts from, for the caller's preview
                if (&r == m.cur && !m.on_host() && (k >= 0 || m.lat_step >= 0)) m.capture(r, k < 0 ? m.cur_steps : k);
                // nothing is in flight here: the one place the caller is told and can stop the image
                if (on_phase && !on_phase(k < 0 ? op.phase : "step", k < 0 ? 0 : k - m.first_step,
                                              k < 0 ? 0 : m.cur_steps - m.first_step))
                    throw Cancelled();
                cur_phase = phase;
                if (k >= 0) m.rebind(r, r.step_ops[k % kStepSets], k);   // its last user has drained
                if (k >= 0 && before_step) before_step(k);
            }
            if (op.host) {
                // the host's part comes between two ops: everything before it has to have run
                drain();
                const auto th = clk::now();
                m.host_action(r, op.host, op.host_arg);
                if (op_profile) OpProfile::add("host", "action", secs(th, clk::now()));
            }
            if (op_profile && op.set != order_set) {
                OpProfile::add("order", "set changes", 0.0);
                order_set = op.set;
            }
            auto ts = clk::now();
            if (!open || op.set != cur_set) {
                close();
                open = Stretch{xrt::runlist(r.ctx), r.set_names[op.set] + "/" + op.stream};
                int v = r.flip;
                r.flip ^= 1;
                auto& pool = r.cfg_runs[op.set][v];   // a deque: runs in a list keep their address
                auto& free = cfg_free[op.set][v];
                size_t i = pool.size();
                if (free.empty()) pool.emplace_back(r.cfg_kernel[op.set][v]);
                else i = free.back(), free.pop_back();
                open->list.add(pool[i]);
                open->set = op.set;
                open->v = v;
                open->cfg = i;
                cur_set = op.set;
            }
            for (auto& head : op.pre) open->list.add(head);
            open->list.add(op.run);
            if (profile) {
                drain();                              // the next op configures again
                t.op_ms.push_back(1e3 * secs(ts, clk::now()));
                if (op_profile) OpProfile::add(r.set_names[op.set], op.stream, secs(ts, clk::now()));
            }
        }
        drain();
    } catch (...) {
        // a failure must not leave runs executing: they could not be started again
        for (auto& s : inflight) {
            try { s.list.wait(); } catch (...) {}
        }
        throw;
    }
    auto end = clk::now();
    if (!cur_phase.empty()) t.phases.emplace_back(cur_phase, secs(tp, end));
    t.total_s += secs(t0, end);
}

// The schedule's "ones": [buffer, first element, stride, count], the constant 1 a bias rides on.
void Engine::Impl::apply_ones(Res& r, const std::string& only) {
    if (!r.sched.contains("ones")) return;
    const uint16_t one = schedule::bf16_bits(1.f);
    for (const auto& e : r.sched.at("ones")) {
        const std::string name = e.at(0).get<std::string>();
        if (!only.empty() && name != only) continue;
        Buf& b = buf(r, name);
        const size_t first = e.at(1).get<size_t>(), stride = e.at(2).get<size_t>(), count = e.at(3).get<size_t>();
        auto* x = b.bo.map<uint16_t*>();
        for (size_t i = 0; i < count && (first + i * stride) * 2 < b.bytes; ++i) x[first + i * stride] = one;
    }
}

// The rows that pad the image to the model's multiple: zero values, 1 in the columns that make the embedder
// give its pad token ("pad_rows" of the schedule).
void Engine::Impl::write_pad_rows(Res& r) {
    if (!r.sched.contains("pad_rows")) return;
    const json& p = r.sched.at("pad_rows");
    Buf& b = buf(r, p.at("buffer").get<std::string>());
    const size_t row = p.at("row_elems").get<size_t>();
    const size_t from = static_cast<size_t>(r.tokens()), to = static_cast<size_t>(image_rows(r));
    if (to <= from || checked_mul(checked_mul(to, row, "pad_rows"), 2, "pad_rows") > b.bytes) return;
    for (const auto& c : p.at("ones"))
        if (c.get<size_t>() >= row) throw std::runtime_error("the schedule's pad_rows has a ones column past its rows");
    auto* x = b.bo.map<uint16_t*>();
    std::memset(x + from * row, 0, (to - from) * row * 2);
    for (size_t t = from; t < to; ++t)
        for (const auto& c : p.at("ones")) x[t * row + c.get<size_t>()] = schedule::bf16_bits(1.f);
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (to - from) * row * 2, from * row * 2);
}

void Engine::Impl::host_action(Res& r, int action, int arg) {
    if (action == kHostQwenPrefix) {
        // A Qwen-Image 2.1 edit's prefix (qwen21_pipeline EDIT_NOTES "host"): the transformer's text rows (txt_in's
        // over the text pass, row i its row system_tokens + i) and the references' (x_emb's, the last refs x T rows of
        // their R) in the model's order: lead text rows, each reference and the gap's text rows after it (the rest of
        // the text after the last), its vision rows skipped in the text; zero rows after, to prefix_rows
        const json& op = r.sched.at("host_ops").at(static_cast<size_t>(arg));
        Buf& text = buf(r, op.at("text").get<std::string>());
        Buf& refs = buf(r, op.at("refs").get<std::string>());
        Buf& out = buf(r, op.at("out").get<std::string>());
        const size_t rb = op.at("row_elems").get<size_t>() * 2, P = op.at("prefix_rows").get<size_t>();
        const size_t lead = op.at("lead").get<size_t>(), gap = op.at("gap").get<size_t>();
        const size_t T = static_cast<size_t>(r.tokens()), V = T / 4, n = static_cast<size_t>(r.refs);
        const size_t R = static_cast<size_t>(r.ref_rows());
        const size_t text_end = static_cast<size_t>(prompt_rows()) - op.at("system_tokens").get<size_t>();
        const size_t at = (R - n * T) * rb;
        if (n == 0 || n * T > R || text_end * rb > text.bytes || R * rb > refs.bytes || P * rb > out.bytes ||
            text_end < lead + n * V)
            throw std::runtime_error("the edit's prefix does not fit its buffers");
        text.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, text_end * rb, 0);
        refs.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, n * T * rb, at);
        const char* xt = text.bo.map<const char*>();
        const char* xr = refs.bo.map<const char*>() + at;
        char* xp = out.bo.map<char*>();
        size_t o = 0, src = 0;
        auto copy = [&](const char* from, size_t rows) {
            if ((o + rows) > P) throw std::runtime_error("the edit's prefix is longer than its rows");
            std::memcpy(xp + o * rb, from, rows * rb);
            o += rows;
        };
        copy(xt, lead);
        src = lead;
        for (size_t k = 0; k < n; ++k) {
            copy(xr + k * T * rb, T);
            src += V;
            const size_t rows = k + 1 < n ? gap : text_end - src;
            if (src + rows > text_end) throw std::runtime_error("the edit's text is shorter than its pictures need");
            copy(xt + src * rb, rows);
            src += rows;
        }
        std::memset(xp + o * rb, 0, (P - o) * rb);
        out.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, P * rb, 0);
        if (static_cast<int>(o) != qwen_edit_prefix(r)) throw std::runtime_error("the edit's prefix is not its heads' length");
        return;
    }
    if (action == kHostLayerwise) {
        // Krea 2's layerwise attention, across the 12 encoder taps of each text token (krea2.hpp)
        const json& op = r.sched.at("host_ops").at(static_cast<size_t>(arg));
        Buf& in = buf(r, op.at("in").get<std::string>());
        Buf& out = buf(r, op.at("out").get<std::string>());
        const size_t rows = op.at("rows_per_token").get<size_t>();
        const size_t in_ld = op.at("in_row_elems").get<size_t>(), out_ld = op.at("out_row_elems").get<size_t>();
        const int first = op.at("first_token").get<int>(), last = prompt_rows();
        if (last <= first) return;
        const size_t r0 = static_cast<size_t>(first) * rows, r1 = static_cast<size_t>(last) * rows;
        in.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, (r1 - r0) * in_ld * 2, r0 * in_ld * 2);
        out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, (r1 - r0) * out_ld * 2, r0 * out_ld * 2);
        const zimage::HostTensors h = host_weights();
        const size_t hd = op.at("head_dim").get<size_t>();
        krea2::layerwise_attention(in.bo.map<const uint16_t*>(), out.bo.map<uint16_t*>(), op, first, last,
                                   h.get(op.at("norm_q").get<std::string>(), hd), h.get(op.at("norm_k").get<std::string>(), hd));
        out.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (r1 - r0) * out_ld * 2, r0 * out_ld * 2);
        return;
    }
    const json& in = r.sched.at("inputs");
    Buf& cap = buf(r, in.at("caption").get<std::string>());
    const size_t row = in.at("caption_row_elems").get<size_t>();
    const size_t P = static_cast<size_t>(prompt_rows()), L = static_cast<size_t>(caption_rows());
    if (action == kHostCaptionPad) {
        // the caption's rows past the prompt hold the model's pad token
        if (L == P) return;
        const size_t el = bundle.at("mod").at("element").get<size_t>();
        const float* pad = host_weights().get(in.at("caption_pad").get<std::string>(), el);
        auto* x = cap.bo.map<uint16_t*>();
        for (size_t t = P; t < L; ++t)
            for (size_t i = 0; i < el; ++i) x[t * row + i] = schedule::bf16_bits(pad[i]);
        cap.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, (L - P) * row * 2, P * row * 2);
        return;
    }
    // the caption follows the image's rows in the sequence the main blocks run over; the rows after it are
    // cleared, they are masked but must stay finite
    Buf& x = buf(r, in.at("caption_to").get<std::string>());
    const size_t at = static_cast<size_t>(image_rows(r)) * row * 2, bytes = L * row * 2;
    if (at + bytes > x.bytes) throw std::runtime_error("the caption does not fit the bucket");
    cap.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, 0);
    std::memcpy(x.bo.map<char*>() + at, cap.bo.map<const char*>(), bytes);
    std::memset(x.bo.map<char*>() + at + bytes, 0, x.bytes - at - bytes);
    x.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, x.bytes - at, at);
}

}  // namespace open_diffusion
