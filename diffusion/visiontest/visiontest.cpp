// visiontest: image\qwen21_vision.hpp (Qwen3-VL-8B's vision tower on the CPU) against PyTorch's outputs, which
// C:\AmuseTest\NpuImage\qwen21\edit\scripts\dump_vision.py writes (one folder per size, named <width>x<height>).
//
//     visiontest.exe <mmproj.gguf> <case folder> [<case folder> ..] [--threads n] [--isa scalar|avx2|avx512bf16] [--save]
//
// Per case: the patches against the processor's (max difference), the merger's and the three deepstack mergers' rows
// against PyTorch's (cosine over all, worst row), and the time of two encodes. --save writes ours as mine_embeds.f32
// and mine_deep.f32 into the case folder.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "qwen21_vision.hpp"

namespace fs = std::filesystem;
using open_diffusion::qwen21::VisionEncoder;

namespace {

template <class T>
std::vector<T> load(const fs::path& f, size_t count) {
    std::vector<T> v(count);
    std::ifstream s(f, std::ios::binary);
    s.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!s) throw std::runtime_error("cannot read " + f.string());
    return v;
}

// cosine over everything, and the worst row of `width`
void compare(const char* what, const float* a, const float* b, size_t rows, size_t width) {
    double ab = 0, aa = 0, bb = 0, worst = 1;
    size_t worst_row = 0;
    for (size_t r = 0; r < rows; ++r) {
        double x = 0, y = 0, z = 0;
        for (size_t i = 0; i < width; ++i) {
            const double u = a[r * width + i], v = b[r * width + i];
            x += u * v;
            y += u * u;
            z += v * v;
        }
        ab += x;
        aa += y;
        bb += z;
        const double c = x / std::sqrt(y * z + 1e-30);
        if (c < worst) worst = c, worst_row = r;
    }
    std::printf("  %-8s cos %.6f, worst row %.6f (%zu)\n", what, ab / std::sqrt(aa * bb), worst, worst_row);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "visiontest <mmproj.gguf> <case folder> [..] [--threads n] [--isa name]\n");
            return 2;
        }
        std::vector<fs::path> cases;
        size_t threads = 0;
        std::string isa;
        bool save = false;
        for (int i = 2; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--save") save = true;
            else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
            else if (a == "--isa" && i + 1 < argc) isa = argv[++i];
            else cases.emplace_back(a);
        }
        using clk = std::chrono::steady_clock;
        const auto secs = [](clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); };
        auto t0 = clk::now();
        VisionEncoder enc(argv[1]);
        std::printf("load %.2f s\n", secs(t0));
        if (threads) enc.set_threads(threads);
        if (!isa.empty())
            enc.set_isa(isa == "scalar" ? open_diffusion::cpu_text::Isa::scalar
                        : isa == "avx2" ? open_diffusion::cpu_text::Isa::avx2 : open_diffusion::cpu_text::Isa::avx512bf16);
        for (const fs::path& c : cases) {
            const std::string name = c.filename().string();
            const size_t x = name.find('x');
            const int w = std::stoi(name.substr(0, x)), h = std::stoi(name.substr(x + 1));
            const size_t n = static_cast<size_t>(w / 16) * (h / 16), V = n / 4;
            std::printf("%s: %zu patches, %zu tokens\n", name.c_str(), n, V);
            const std::vector<uint8_t> rgb = load<uint8_t>(c / "rgb.u8", static_cast<size_t>(w) * h * 3);
            const std::vector<float> pix = load<float>(c / "pixels.f32", n * VisionEncoder::kPatchValues);
            const std::vector<float> mine = VisionEncoder::patches(rgb.data(), w, h);
            double dmax = 0;
            for (size_t i = 0; i < pix.size(); ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(pix[i] - mine[i])));
            std::printf("  patches  max difference %.3g\n", dmax);
            VisionEncoder::Result r;
            for (int run = 0; run < 2; ++run) {
                t0 = clk::now();
                r = enc.encode(rgb.data(), w, h);
                std::printf("  encode %d %.2f s\n", run, secs(t0));
            }
            const std::vector<float> emb = load<float>(c / "embeds.f32", V * VisionEncoder::kOut);
            const std::vector<float> deep = load<float>(c / "deep.f32", 3 * V * VisionEncoder::kOut);
            compare("embeds", r.embeds.data(), emb.data(), V, VisionEncoder::kOut);
            for (int k = 0; k < 3; ++k) {
                const std::string what = "deep " + std::to_string(k);
                compare(what.c_str(), r.deep[k].data(), deep.data() + k * V * VisionEncoder::kOut, V, VisionEncoder::kOut);
            }
            if (save) {
                std::ofstream e(c / "mine_embeds.f32", std::ios::binary), d(c / "mine_deep.f32", std::ios::binary);
                e.write(reinterpret_cast<const char*>(r.embeds.data()), static_cast<std::streamsize>(r.embeds.size() * 4));
                for (const auto& v : r.deep) d.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * 4));
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
