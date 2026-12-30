// Diffusion engine: the VAE encoder and its cache, masks, an edit's references, the VAE's tiles. See engine_impl.hpp.
#include "engine_impl.hpp"
#include "h3_vae.hpp"
#include "qwen21_vision.hpp"
#include "schedule.hpp"
#include "vae_encoder.hpp"

namespace open_diffusion {

// The VAE encoder's input of each channel value x: bf16 bits of 2 (x / 255) - 1 (float32, round to nearest even), as
// diffusers prepares it.
static std::array<uint16_t, 256> pixel_levels() {
    std::array<uint16_t, 256> level;
    for (int i = 0; i < 256; ++i) level[i] = schedule::bf16_bits(2.0f * (static_cast<float>(i) / 255.0f) - 1.0f);
    return level;
}

std::vector<float> Engine::encode_image(const uint8_t* rgb, int width, int height) {
    Impl& m = *impl_;
    const Impl::Res& r = Impl::selected(m.cur);
    if (!encodes()) throw std::runtime_error("the model has no VAE encoder (export_vae_encoder.py)");
    // the picture at the size the steps run at: MiniMax-H3's canvas is larger than a small image
    const int w = r.flex ? r.grid_w * m.token_px : r.R, h = r.flex ? r.grid_h * m.token_px : r.R;
    if (w == width && h == height) return m.encoded(rgb, w, h);
    const std::vector<uint8_t> sized = h3::resize_lanczos(rgb, width, height, w, h);
    return m.encoded(sized.data(), w, h);
}

vae::Encoder& Engine::Impl::image_encoder() {
    if (!encoder) {
        const Probe probe("load the VAE encoder");
        encoder = std::make_unique<vae::Encoder>(*files, bundle);
    }
    return *encoder;
}

const std::vector<float>& Engine::Impl::encoded(const uint8_t* rgb, int w, int h) {
    const size_t bytes = static_cast<size_t>(w) * h * 3;
    for (const Encoded& e : encodings)
        if (e.w == w && e.h == h && std::memcmp(e.rgb.data(), rgb, bytes) == 0) return e.latents;
    if (encodings.size() == kEncodings) encodings.pop_front();
    encodings.push_back({w, h, std::vector<uint8_t>(rgb, rgb + bytes), image_encoder().encode(rgb, w, h)});
    return encodings.back().latents;
}

void Engine::set_mask(const uint8_t* mask, int width, int height) {
    Impl& m = *impl_;
    const Impl::Res& r = Impl::selected(m.cur);
    if (m.start.empty()) throw std::runtime_error("a mask needs its start image first (set_start)");
    const int w = r.flex ? r.grid_w * m.token_px : r.R, h = r.flex ? r.grid_h * m.token_px : r.R;
    if (w == width && h == height) {
        m.repaint = m.image_encoder().mask(mask, w, h);
        return;
    }
    // MiniMax-H3's canvas: the mask at the size the steps run at, by its nearest pixels
    std::vector<uint8_t> sized(static_cast<size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            sized[static_cast<size_t>(y) * w + x] = mask[static_cast<size_t>(y * height / h) * width + x * width / w];
    m.repaint = m.image_encoder().mask(sized.data(), w, h);
}

void Engine::set_reference(const uint8_t* rgb, size_t bytes) {
    Impl& m = *impl_;
    Impl::Res& r = Impl::selected(m.cur);
    if (!r.edit) throw std::runtime_error("set_reference needs an edit selected (select(size, steps, true))");
    if (r.flex) {
        if (rgb == nullptr || bytes != static_cast<size_t>(r.grid_w) * r.grid_h * 256 * 3 * r.refs)
            throw std::runtime_error("the references must be width x height x 3 RGB8 each, one after the other");
        m.ref_rgb.assign(rgb, rgb + bytes);          // encoded tile by tile when the image runs
        return;
    }
    if (rgb == nullptr || bytes != static_cast<size_t>(r.R) * r.R * 3)
        throw std::runtime_error("the reference must be size x size x 3 RGB8");
    // the encoder's input: bf16 2 (x / 255) - 1 in channels 0-2 of a zero-bordered
    // [R + 2, pitch, channels] buffer (vae_encoder.py); the other channels and the border stay zero
    const json& in = r.sched.at("inputs");
    Impl::Buf& b = m.buf(r, in.at("reference").get<std::string>());
    size_t pitch = in.at("reference_pitch").get<size_t>(), ch = in.at("reference_channels").get<size_t>();
    if ((static_cast<size_t>(r.R) + 2) * pitch * ch * 2 > b.bytes)
        throw std::runtime_error("the schedule's reference buffer is too small");
    const std::array<uint16_t, 256> level = pixel_levels();
    auto* x = b.bo.map<uint16_t*>();
    for (int y = 0; y < r.R; ++y)
        for (int px = 0; px < r.R; ++px) {
            uint16_t* d = x + ((static_cast<size_t>(y) + 1) * pitch + px + 1) * ch;
            const uint8_t* s = rgb + (static_cast<size_t>(y) * r.R + px) * 3;
            d[0] = level[s[0]];
            d[1] = level[s[1]];
            d[2] = level[s[2]];
        }
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

// Position i along a side of n, mirrored back into it: a side shorter than a tile is continued by its
// own reflection, which the VAE takes as more of the same picture.
static int mirrored(int i, int n) {
    i %= 2 * n;
    return i < n ? i : 2 * n - 1 - i;
}

// The tiles' origins along a side of n tokens: tiles of `tile` tokens that overlap by `overlap` or more.
static std::vector<int> tile_origins(int n, int tile, int overlap) {
    if (n <= tile) return {0};
    const int count = (n - overlap + (tile - overlap) - 1) / (tile - overlap);
    std::vector<int> at;
    for (int i = 0; i < count; ++i)
        at.push_back(static_cast<int>(std::lround(static_cast<double>(i) * (n - tile) / (count - 1))));
    return at;
}

void Engine::Impl::encode_tiles(Res& r, const PhaseCallback& on_phase, Timing& t) {
    Res& v = *vae;
    bind_heads(v);
    const int w = r.grid_w, h = r.grid_h, C = r.C, tile = v.R / 16, P = v.R, W = w * 16;
    const json& inputs = v.sched.at("inputs");
    Buf& in = buf(v, inputs.at("reference").get<std::string>());
    Buf& out = buf(v, inputs.at("reference_tokens").get<std::string>());
    const size_t pitch = inputs.at("reference_pitch").get<size_t>(), ch = inputs.at("reference_channels").get<size_t>();
    if ((static_cast<size_t>(P) + 2) * pitch * ch * 2 > in.bytes || static_cast<size_t>(tile) * tile * C * 2 > out.bytes)
        throw std::runtime_error("the schedule's reference buffers are too small");
    std::vector<std::pair<Op*, int>> order;
    for (auto& op : v.head)
        if (op.phase == "encode") order.emplace_back(&op, -1);
    if (order.empty()) throw std::runtime_error("the schedule has no encode phase");
    const std::array<uint16_t, 256> level = pixel_levels();

    // Tiles as decode_tiles takes them, blended in latent space over the tokens they share.
    const size_t image = static_cast<size_t>(w) * h * C;
    r.ref.resize(image * r.refs);
    bool first = true;
    for (int n = 0; n < r.refs; ++n) {
    const uint8_t* rgb = ref_rgb.data() + static_cast<size_t>(n) * W * h * 16 * 3;
    std::vector<float> sum(image, 0.f), weight(static_cast<size_t>(w) * h, 0.f);
    for (int ty : tile_origins(h, tile, kTileOverlap))
        for (int tx : tile_origins(w, tile, kTileOverlap)) {
            auto* x = in.bo.map<uint16_t*>();
            for (int y = 0; y < P; ++y)
                for (int px = 0; px < P; ++px) {
                    uint16_t* d = x + ((static_cast<size_t>(y) + 1) * pitch + px + 1) * ch;
                    const uint8_t* s = rgb + (static_cast<size_t>(mirrored(ty * 16 + y, h * 16)) * W +
                                                         mirrored(tx * 16 + px, W)) * 3;
                    d[0] = level[s[0]];
                    d[1] = level[s[1]];
                    d[2] = level[s[2]];
                }
            in.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            execute(v, order, first ? on_phase : PhaseCallback(), false, t);
            first = false;
            out.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, static_cast<size_t>(tile) * tile * C * 2, 0);
            const auto* src = out.bo.map<const uint16_t*>();
            auto ramp = [&](int p, int origin, int extent) {
                float f = 1.f;
                if (origin > 0) f = std::min(f, (p + 0.5f) / kTileOverlap);
                if (origin + tile < extent) f = std::min(f, (tile - p - 0.5f) / kTileOverlap);
                return f;
            };
            for (int y = 0; y < std::min(tile, h); ++y) {
                const float fy = ramp(y, ty, h);
                for (int xx = 0; xx < std::min(tile, w); ++xx) {
                    const float f = fy * ramp(xx, tx, w);
                    const size_t at = static_cast<size_t>(ty + y) * w + tx + xx;
                    const uint16_t* p = src + (static_cast<size_t>(y) * tile + xx) * C;
                    for (int c = 0; c < C; ++c) sum[at * C + c] += f * cpu_text::bf16_to_f32(p[c]);
                    weight[at] += f;
                }
            }
        }
    for (size_t i = 0; i < weight.size(); ++i)
        for (int c = 0; c < C; ++c) r.ref[n * image + i * C + c] = schedule::bf16_bits(sum[i * C + c] / weight[i]);
    }
    write_reference(r);
}

// A Qwen-Image 2.1 edit's pictures through the vision tower (qwen21_vision.hpp; the pictures at the image's size,
// kept for the same pictures again): picture j's vision token k is the text pass's row lead + j (V + gap) + k. Its rows
// go into the deepstack buffers (zero elsewhere: their adds leave the text alone) and into the text rows of every pass,
// the prompt's and the negative prompt's, in place of the <|image_pad|> embeddings set_tokens wrote.
void Engine::Impl::write_qwen_vision(Res& r, const PhaseCallback& on_phase, Timing& t) {
    const json& et = r.sched.at("inputs").at("edit_text");
    if (!parts.qwen_vision) throw std::runtime_error("the model has no vision encoder for its edits");
    const int W = r.grid_w * token_px, H = r.grid_h * token_px;
    const size_t V = static_cast<size_t>(r.tokens()) / 4, n = static_cast<size_t>(r.refs);
    const size_t image = static_cast<size_t>(W) * H * 3;
    const size_t dim = et.at("vision_dim").get<size_t>(), ld = et.at("vision_ld").get<size_t>();
    const size_t lead = et.at("lead").get<size_t>(), gap = et.at("gap").get<size_t>();
    if (n == 0 || ref_rgb.size() != image * n) throw std::runtime_error("an edit needs its references (set_reference)");
    if (dim != qwen21::VisionEncoder::kOut) throw std::runtime_error("the edit's vision rows are not the vision tower's");
    const uint64_t key = hash_bytes(ref_rgb.data(), ref_rgb.size(), static_cast<uint64_t>(W) * 1000003ULL + H);
    if (qwen_rows.key != key) {
        if (on_phase && !on_phase("encode", 0, 0)) throw Cancelled();   // the references' encoding, as the VAE's
        const auto t0 = std::chrono::steady_clock::now();
        qwen_rows = QwenVisionRows();
        for (size_t j = 0; j < n; ++j) {
            const qwen21::VisionEncoder::Result v = parts.qwen_vision->encode(ref_rgb.data() + j * image, W, H);
            if (v.tokens != V) throw std::runtime_error("the vision tower's rows are not the picture's");
            qwen_rows.embeds.insert(qwen_rows.embeds.end(), v.embeds.begin(), v.embeds.end());
            for (int d = 0; d < 3; ++d) qwen_rows.deep[d].insert(qwen_rows.deep[d].end(), v.deep[d].begin(), v.deep[d].end());
        }
        if (low_memory) parts.qwen_vision.release();
        qwen_rows.key = key;
        t.phases.emplace_back("vision", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    const auto write = [&](Buf& b, const std::vector<float>& rows, bool clear) {
        auto* x = b.bo.map<uint16_t*>();
        if ((lead + n * (V + gap)) * ld * 2 > b.bytes) throw std::runtime_error("the edit's vision rows do not fit their buffer");
        if (clear) std::memset(x, 0, b.bytes);
        for (size_t j = 0; j < n; ++j)
            for (size_t k = 0; k < V; ++k) {
                const float* src = rows.data() + (j * V + k) * dim;
                uint16_t* dst = x + (lead + j * (V + gap) + k) * ld;
                for (size_t c = 0; c < dim; ++c) dst[c] = schedule::bf16_bits(src[c]);
            }
        b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    };
    for (int d = 0; d < 3; ++d) write(buf(r, et.at("deepstack").at(static_cast<size_t>(d)).get<std::string>()), qwen_rows.deep[d], true);
    for (int p = guidance != 1.f ? 1 : 0; p >= 0; --p) {
        use_pass(r, p);
        const std::string problem = qwen_position_problem(r);
        if (!problem.empty()) throw std::runtime_error(problem);
        write(buf(r, et.at("vision").get<std::string>()), qwen_rows.embeds, false);
    }
}

void Engine::Impl::write_reference(Res& r) {
    // klein's follow the image's rows in the latents; an edit configuration's are the last refs x tokens() of its
    // reference latents' ref_rows() rows
    const json& in = r.sched.at("inputs");
    const bool own = r.ref_rows() > 0;
    Buf& lat = buf(r, in.at(own ? "reference_latents" : "latents").get<std::string>());
    const size_t bytes = r.ref.size() * 2;
    const size_t at = static_cast<size_t>(own ? r.ref_rows() - r.refs * r.tokens() : r.tokens()) * r.C * 2;
    if (at + bytes > lat.bytes) throw std::runtime_error("the references do not fit the bucket");
    std::memcpy(lat.bo.map<char*>() + at, r.ref.data(), bytes);
    // a reference row may carry a ones column (MOSS-Image's video_embedder bias): the copy took it
    if (own) apply_ones(r, in.at("reference_latents").get<std::string>());
    lat.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, at);
}

void Engine::Impl::encode_references(Res& r) {
    const json& in = r.sched.at("inputs");
    if (in.contains("reference_embed")) {
        // Ideogram 4.6: tokens of the references' own patch, [refs x ref_tokens x values] bf16; the picture at the
        // image's size floored to whole reference tokens (the pipeline snaps a reference the same way)
        const json& e = in.at("reference_embed");
        const int patch = e.at("patch").get<int>(), px = e.at("token_px").get<int>();
        const size_t n = e.at("values").get<size_t>(), tokens = static_cast<size_t>(r.ref_tokens());
        const int W = r.grid_w * token_px, H = r.grid_h * token_px, w = W / px * px, h = H / px * px;
        r.ref.assign(tokens * n * r.refs, 0);
        if (debug.ref_latents) {
            const char* path = debug.ref_latents->c_str();
            std::ifstream f(path, std::ios::binary);
            f.read(reinterpret_cast<char*>(r.ref.data()), static_cast<std::streamsize>(r.ref.size() * 2));
            if (!f) throw std::runtime_error(std::string("STRIXFLOW_REF_LATENTS: cannot read ") + path);
            return;
        }
        if (!encoder) encoder = std::make_unique<vae::Encoder>(*files, bundle);
        if (static_cast<size_t>(encoder->values(patch)) != n)
            throw std::runtime_error("the VAE encoder's reference tokens are not the schedule's");
        for (int k = 0; k < r.refs; ++k) {
            const uint8_t* rgb = ref_rgb.data() + static_cast<size_t>(k) * W * H * 3;
            std::vector<uint8_t> sized;
            if (w != W || h != H) sized = h3::resize_lanczos(rgb, W, H, w, h);
            const std::vector<float> lat = encoder->encode(sized.empty() ? rgb : sized.data(), w, h, patch);
            if (lat.size() != n * tokens) throw std::runtime_error("the VAE encoder's latents are not the reference's tokens");
            for (size_t i = 0; i < lat.size(); ++i) r.ref[k * tokens * n + i] = schedule::bf16_bits(lat[i]);
        }
        // a debugging aid: STRIXFLOW_DUMP_REF_LATENTS=<file> writes the references' tokens (STRIXFLOW_REF_LATENTS'
        // layout)
        if (debug.dump_ref_latents) {
            std::ofstream f(*debug.dump_ref_latents, std::ios::binary);
            f.write(reinterpret_cast<const char*>(r.ref.data()), static_cast<std::streamsize>(r.ref.size() * 2));
        }
        return;
    }
    const size_t image = static_cast<size_t>(r.tokens()) * r.C;
    r.ref.assign(image * r.refs, 0);
    // a debugging aid: STRIXFLOW_REF_LATENTS=<file> takes the references' latents from a file instead of the encoder,
    // bf16 [refs x tokens, latent values] (as a PyTorch reference encodes them)
    if (debug.ref_latents) {
        const char* path = debug.ref_latents->c_str();
        const int n = r.sched.value("latent_values", r.C);
        std::ifstream f(path, std::ios::binary);
        std::vector<uint16_t> v(static_cast<size_t>(r.tokens()) * r.refs * n);
        f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * 2));
        if (!f) throw std::runtime_error(std::string("STRIXFLOW_REF_LATENTS: cannot read ") + path);
        for (size_t t = 0; t < static_cast<size_t>(r.tokens()) * r.refs; ++t)
            std::memcpy(r.ref.data() + t * r.C, v.data() + t * n, static_cast<size_t>(n) * 2);
        return;
    }
    // the shared CPU encoder (start images use it too), each reference at the image's size: its rows are the image's
    const int W = r.grid_w * token_px, H = r.grid_h * token_px;
    for (int k = 0; k < r.refs; ++k) {
        const std::vector<float>& lat = encoded(ref_rgb.data() + static_cast<size_t>(k) * W * H * 3, W, H);
        const size_t n = lat.size() / static_cast<size_t>(r.tokens());
        if (n > static_cast<size_t>(r.C) || lat.size() != n * r.tokens())
            throw std::runtime_error("the VAE encoder's latents are not the image's tokens");
        for (size_t t = 0; t < static_cast<size_t>(r.tokens()); ++t)
            for (size_t c = 0; c < n; ++c) r.ref[k * image + t * r.C + c] = schedule::bf16_bits(lat[t * n + c]);
    }
}

void Engine::Impl::write_reference_rows(Res& r) {
    const json& e = r.sched.at("inputs").at("reference_embed");
    const size_t ld = e.at("ld").get<size_t>(), dim = e.at("dim").get<size_t>(), n = e.at("values").get<size_t>();
    const size_t rows = static_cast<size_t>(r.ref_rows()), used = static_cast<size_t>(r.refs) * r.ref_tokens();
    Buf& b = buf(r, e.at("buffer").get<std::string>());
    if (used > rows || rows * ld * 2 > b.bytes || r.ref.size() != used * n)
        throw std::runtime_error("the references do not fit the edit configuration");
    const zimage::HostTensors hw = host_weights();
    const float* w = hw.get(e.at("weight").get<std::string>(), dim * n);
    const float* bias = hw.get(e.at("bias").get<std::string>(), dim);
    std::vector<const float*> add;
    for (const auto& a : e.at("add")) {
        const std::string name = a[0].get<std::string>();
        const size_t total = host_index.at(name).at("shape")[0].get<size_t>() * dim;
        add.push_back(hw.get(name, total) + a[1].get<size_t>() * dim);
    }
    // rows [rows - used, rows): weight x + bias, then each indicator row, every sum rounded to bf16 as the bf16 model
    // has it; the rows before them (the part's padding) zero
    auto* x = b.bo.map<uint16_t*>();
    std::memset(x, 0, b.bytes);
    const size_t threads = std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), used));
    std::vector<std::thread> pool;
    for (size_t th = 0; th < threads; ++th)
        pool.emplace_back([&, th] {
            std::vector<float> token(n);
            for (size_t t = th; t < used; t += threads) {
                for (size_t k = 0; k < n; ++k) token[k] = cpu_text::bf16_to_f32(r.ref[t * n + k]);
                uint16_t* row = x + (rows - used + t) * ld;
                for (size_t o = 0; o < dim; ++o) {
                    const float* wr = w + o * n;
                    float acc = 0.f;
                    for (size_t k = 0; k < n; ++k) acc += token[k] * wr[k];
                    float v = cpu_text::bf16_to_f32(schedule::bf16_bits(acc + bias[o]));
                    for (const float* a : add) v = cpu_text::bf16_to_f32(schedule::bf16_bits(v + a[o]));
                    row[o] = schedule::bf16_bits(v);
                }
            }
        });
    for (auto& th : pool) th.join();
    apply_ones(r, e.at("buffer").get<std::string>());
    b.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

void Engine::Impl::write_reference_rope(Res& r) {
    // a reference row is an image row whose base position is the prompt's length b instead of the image's offset:
    // the BASE table of every block's qk run in the references' parameter buffer, cos | sin of b f_i (fp32)
    const json& e = r.sched.at("inputs").at("reference_rope");
    const int b = vl;
    if (b <= 0 || r.bound.rope_key == "ref" + std::to_string(b)) return;
    const size_t pairs = e.at("pairs").get<size_t>();
    std::vector<float> table(2 * pairs);
    for (size_t i = 0; i < pairs; ++i) {
        const uint32_t bits = e.at("inv_freq_bits")[i].get<uint32_t>();
        float f;
        std::memcpy(&f, &bits, 4);
        const double angle = static_cast<double>(b) * static_cast<double>(f);
        table[i] = static_cast<float>(std::cos(angle));
        table[pairs + i] = static_cast<float>(std::sin(angle));
    }
    Buf& p = buf(r, e.at("buffer").get<std::string>());
    for (const auto& at : e.at("tables")) {
        const size_t off = at.get<size_t>();
        if (off + table.size() * 4 > p.bytes) throw std::runtime_error("the references' RoPE table is past its buffer");
        std::memcpy(p.bo.map<char*>() + off, table.data(), table.size() * 4);
    }
    p.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    r.bound.rope_key = "ref" + std::to_string(b);
}

void Engine::Impl::decode_tiles(Res& r, const PhaseCallback& on_phase, Timing& t) {
    Res& v = *vae;
    bind_heads(v);
    const int w = r.grid_w, h = r.grid_h, C = r.C, tile = v.R / 16, P = v.R, W = w * 16, H = h * 16;
    // the VAE's rows may be narrower than the transformer's (MOSS-Image: 128 values of a 256 row, the rest its
    // embedder's ones column): then only the values are copied
    const int VC = v.C, n = VC == C ? C : r.sched.value("latent_values", C);
    if (n > VC) throw std::runtime_error("the VAE's latent rows are narrower than the latent");
    Buf& lat = buf(r, r.sched.at("inputs").at("latents").get<std::string>());
    Buf& in = buf(v, v.sched.at("inputs").at("latents").get<std::string>());
    if (static_cast<size_t>(tile) * tile * VC * 2 > in.bytes || static_cast<size_t>(w) * h * C * 2 > lat.bytes)
        throw std::runtime_error("the VAE's latents buffer does not hold a tile");
    lat.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, static_cast<size_t>(w) * h * C * 2, 0);
    const auto* src = lat.bo.map<const uint16_t*>();
    std::vector<std::pair<Op*, int>> order;
    for (auto& op : vae_ops(v)) order.emplace_back(&op, -1);

    // Each tile is weighted down towards the edges it shares with a neighbour, over kTileRamp pixels.
    std::vector<float> sum(static_cast<size_t>(W) * H * 3, 0.f), weight(static_cast<size_t>(W) * H, 0.f);
    bool first = true;
    for (int ty : tile_origins(h, tile, kTileOverlap))
        for (int tx : tile_origins(w, tile, kTileOverlap)) {
            auto* dst = in.bo.map<uint16_t*>();
            for (int row = 0; row < tile; ++row)
                for (int col = 0; col < tile; ++col)
                    std::memcpy(dst + (static_cast<size_t>(row) * tile + col) * VC,
                                src + (static_cast<size_t>(mirrored(ty + row, h)) * w + mirrored(tx + col, w)) * C,
                                static_cast<size_t>(n) * 2);
            in.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, static_cast<size_t>(tile) * tile * VC * 2, 0);
            execute(v, order, first ? on_phase : PhaseCallback(), false, t);
            first = false;
            const std::vector<uint8_t> pixels = read_rgb(v);
            const int X0 = tx * 16, Y0 = ty * 16;
            auto ramp = [&](int p, int origin, int extent) {
                float f = 1.f;
                if (origin > 0) f = std::min(f, (p + 0.5f) / kTileRamp);
                if (origin + P < extent) f = std::min(f, (P - p - 0.5f) / kTileRamp);
                return f;
            };
            for (int y = 0; y < std::min(P, H); ++y) {
                const float fy = ramp(y, Y0, H);
                for (int x = 0; x < std::min(P, W); ++x) {
                    const float f = fy * ramp(x, X0, W);
                    const size_t at = static_cast<size_t>(Y0 + y) * W + X0 + x;
                    const uint8_t* p = pixels.data() + (static_cast<size_t>(y) * P + x) * 3;
                    sum[at * 3] += f * p[0];
                    sum[at * 3 + 1] += f * p[1];
                    sum[at * 3 + 2] += f * p[2];
                    weight[at] += f;
                }
            }
        }
    flex_rgb.resize(static_cast<size_t>(W) * H * 3);
    for (size_t i = 0; i < weight.size(); ++i)
        for (int c = 0; c < 3; ++c)
            flex_rgb[i * 3 + c] = static_cast<uint8_t>(std::min(255.f, sum[i * 3 + c] / weight[i] + 0.5f));
}

std::vector<uint8_t> Engine::rgb() {
    Impl& m = *impl_;
    // a bucket's image is on the host (its selection may be gone: low memory)
    if (!m.cur && !m.flex_rgb.empty()) return m.flex_rgb;
    Impl::Res& r = Impl::selected(m.cur);
    return r.flex ? m.flex_rgb : m.read_rgb(r);
}

std::vector<uint8_t> Engine::Impl::read_rgb(Res& r) {
    Impl& m = *this;
    const auto& o = r.sched.at("outputs");
    Impl::Buf& b = m.buf(r, o.at("rgba").get<std::string>());
    size_t row = o.at("rgba_row_bytes").get<size_t>(), used = o.at("rgba_used_bytes").get<size_t>();
    size_t px = static_cast<size_t>(r.R) * r.R, rows = px * 4 / used;
    b.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE, rows * row, 0);
    const auto* src = b.bo.map<const uint8_t*>();
    std::vector<uint8_t> out(px * 3);
    size_t k = 0;
    for (size_t y = 0; y < rows; ++y)
        for (size_t i = 0; i < used; i += 4, ++k) {
            const uint8_t* p = src + y * row + i;
            out[3 * k] = p[0];
            out[3 * k + 1] = p[1];
            out[3 * k + 2] = p[2];
        }
    return out;
}

}  // namespace open_diffusion
