// What the CPU paths share (the *_text.hpp encoders, the *_vae.hpp and oobleck.hpp decoders, vae_encoder.hpp): bf16
// weights in memory as the checkpoints hold them, fp32 activations.
//
//   Pool        the threads of one encode, started for it and joined before it returns, with denormals flushed to
//               zero on them; the calling thread's MXCSR is restored. They run at full speed (full_speed.hpp), the
//               calling thread too.
//   gemm        y = x W^T + b (or y += x W^T + b) for a batch of Linears, W packed by the exporters (Linear,
//               "panel64"). A Linear's input is rounded to bf16 (as the bf16 pipelines' are) and its products are
//               summed in fp32: AVX-512 BF16 (vdpbf16ps) where the CPU has it, else AVX2 / FMA, else plain C++. Each
//               output's sum runs over the inputs in order, so the result does not depend on the threads.
//   the rows    RMSNorm into a GEMM input, sigmoid / SiLU, rotate-half RoPE with tables rounded to bf16 (as the
//               pipelines' are, cast to the activations' dtype), attention (causal or not, grouped key / value heads).
//   read_file   a file range, 32 MB at a time on several threads; unbuffered on Windows when aligned.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "drive.hpp"
#include "full_speed.hpp"

#if defined(_M_X64) || defined(__x86_64__)
#define CPU_TEXT_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define CPU_TEXT_X86 0
#endif

// The GEMM kernels' instruction sets: MSVC compiles any intrinsic as it is, GCC and Clang need the function's target.
#if CPU_TEXT_X86 && (defined(__GNUC__) || defined(__clang__))
#define CPU_TEXT_AVX512BF16 __attribute__((target("avx512f,avx512bf16")))
#define CPU_TEXT_AVX2 __attribute__((target("avx2,fma")))
#else
#define CPU_TEXT_AVX512BF16
#define CPU_TEXT_AVX2
#endif

#if defined(_WIN32)
// The Win32 calls of the unbuffered weight read (read_file), declared as windows.h declares them: a header should not
// pull windows.h (and its macros) into the engine, and these agree with it where it is included too.
struct _OVERLAPPED;
struct _SECURITY_ATTRIBUTES;
extern "C" {
__declspec(dllimport) void* __stdcall CreateFileW(const wchar_t*, unsigned long, unsigned long, _SECURITY_ATTRIBUTES*,
                                                  unsigned long, unsigned long, void*);
__declspec(dllimport) unsigned long __stdcall SetFilePointer(void*, long, long*, unsigned long);
__declspec(dllimport) int __stdcall ReadFile(void*, void*, unsigned long, unsigned long*, _OVERLAPPED*);
__declspec(dllimport) int __stdcall CloseHandle(void*);
}
#endif

namespace open_diffusion::cpu_text {

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// float -> bf16, rounded to nearest even.
inline uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float silu(float x) { return x / (1.f + std::exp(-x)); }

// 64-byte aligned storage for the activations, so a GEMM tile's rows start on cache lines.
template <class T>
struct Aligned {
    using value_type = T;
    Aligned() = default;
    template <class U>
    Aligned(const Aligned<U>&) {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(64))); }
    void deallocate(T* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
    template <class U>
    bool operator==(const Aligned<U>&) const { return true; }
    template <class U>
    bool operator!=(const Aligned<U>&) const { return false; }
};
template <class T>
using avector = std::vector<T, Aligned<T>>;

// The GEMM's instruction set: AVX-512 BF16, AVX2 with FMA, or plain C++.
enum class Isa { scalar, avx2, avx512bf16 };

inline const char* isa_name(Isa isa) {
    return isa == Isa::avx512bf16 ? "avx512bf16" : isa == Isa::avx2 ? "avx2" : "scalar";
}

// The best one this CPU and OS run (CPUID and XCR0).
inline Isa best_isa() {
#if CPU_TEXT_X86
    unsigned r[4] = {};
    const auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int v[4];
        __cpuidex(v, static_cast<int>(leaf), static_cast<int>(sub));
        for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(v[i]);
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return Isa::scalar;
    cpuid(1, 0);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!osxsave || !avx) return Isa::scalar;
#if defined(_MSC_VER)
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const uint64_t xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
#endif
    cpuid(7, 0);
    const unsigned sub_leaves = r[0];
    const bool avx2 = (r[1] >> 5) & 1, avx512f = (r[1] >> 16) & 1;
    bool avx512bf16 = false;
    if (sub_leaves >= 1) {
        cpuid(7, 1);
        avx512bf16 = (r[0] >> 5) & 1;
    }
    if (avx512f && avx512bf16 && (xcr0 & 0xE6) == 0xE6) return Isa::avx512bf16;
    if (avx2 && fma && (xcr0 & 0x6) == 0x6) return Isa::avx2;
#endif
    return Isa::scalar;
}

// The threads of one encode. run(n, fn) calls fn(i) for every i in [0, n) on all of them, the caller included, each
// thread taking the next i as it finishes one, and returns when all are done; when fn throws, the items not started are
// left out and run throws the first error after every thread is back. Between runs the threads spin a little, then
// sleep. They flush denormals to zero (the caller until the pool is gone): arithmetic on denormals is very slow, and
// some models make them (MOSS-Image's decays exp(g), exp(A_log) reaching 77).
class Pool {
public:
    explicit Pool(size_t threads) : size_(std::max<size_t>(1, threads)) {
#if CPU_TEXT_X86
        csr_ = _mm_getcsr();
        _mm_setcsr(csr_ | FTZ_DAZ);
#endif
        workers_.reserve(size_ - 1);
        for (size_t t = 1; t < size_; ++t) workers_.emplace_back([this] { loop(); });
    }

    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_.store(true, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        for (std::thread& t : workers_) t.join();
#if CPU_TEXT_X86
        _mm_setcsr(csr_);
#endif
    }

    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    size_t size() const { return size_; }

    template <class F>
    void run(size_t n, const F& fn) {
        if (n == 0) return;
        if (workers_.empty() || n == 1) {
            for (size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        full_speed();
        fn_ = &fn;
        call_ = [](const void* f, size_t i) { (*static_cast<const F*>(f))(i); };
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        busy_.store(workers_.size(), std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            generation_.fetch_add(1, std::memory_order_release);
        }
        wake_.notify_all();
        work();
        while (busy_.load(std::memory_order_acquire) != 0) pause();
        if (error_) {
            std::exception_ptr error;
            std::swap(error, error_);
            std::rethrow_exception(error);
        }
    }

private:
    static void pause() {
#if CPU_TEXT_X86
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }

    // A job that throws ends the run: the items not started yet are left out, the threads finish the ones they are in,
    // and run() throws the first error once all of them are back
    void work() {
        try {
            for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < n_;
                 i = next_.fetch_add(1, std::memory_order_relaxed))
                call_(fn_, i);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) error_ = std::current_exception();
            next_.store(n_, std::memory_order_relaxed);
        }
    }

    void loop() {
        full_speed();
#if CPU_TEXT_X86
        _mm_setcsr(_mm_getcsr() | FTZ_DAZ);
#endif
        uint64_t seen = 0;
        for (;;) {
            for (int spin = 0; generation_.load(std::memory_order_acquire) == seen; ++spin) {
                if (spin < 4096) {
                    pause();
                    continue;
                }
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [&] { return generation_.load(std::memory_order_acquire) != seen; });
            }
            seen = generation_.load(std::memory_order_acquire);
            if (stop_.load(std::memory_order_relaxed)) return;
            work();
            busy_.fetch_sub(1, std::memory_order_release);
        }
    }

    static constexpr unsigned FTZ_DAZ = 0x8040;                               // MXCSR flush-to-zero, denormals-are-zero
    unsigned csr_ = 0;
    size_t size_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> stop_{false};
    std::atomic<size_t> next_{0}, busy_{0};
    const void* fn_ = nullptr;
    void (*call_)(const void*, size_t) = nullptr;
    size_t n_ = 0;
    std::exception_ptr error_;                                                // the first error of a run, under mutex_
};

// A Linear: its packed weight (bundle layout "panel64"), bias (fp32, or null) and sizes. The weight W [out, in] is
// stored in groups of 64 outputs (the last one narrower when out % 64 != 0; out % 16 == 0), each [in / 2][width][2]:
// W[o, i] at (o / 64) 64 in + (i / 2) width 2 + (o % 64) 2 + i % 2. 64 bytes of a group, 16 outputs times 2
// consecutive inputs, are one vdpbf16ps operand.
struct Linear {
    const uint16_t* w = nullptr;
    const float* b = nullptr;
    size_t out = 0, in = 0;
};

// One product of a batch: y [rows, w.out] (row stride ldy) = x W^T + b, or y += x W^T + b (add); x bf16 [rows, w.in]
// (row stride ldx).
struct Gemm {
    const uint16_t* x;
    size_t ldx;
    const Linear* w;
    float* y;
    size_t ldy;
    bool add;
};

// A job is one group of 64 outputs for a block of rows. It runs the inputs KP pairs at a time (the group's 64 KB of
// them stay in the core's L2) over all its rows, a tile of MR rows by the group's width at a time, the sums in
// registers; the first tile of a chunk prefetches the next chunk. Each output's sum runs over the inputs in order,
// so the result does not depend on the threads.
constexpr size_t GROUP = 64, KP = 256;
constexpr size_t MR_AVX512 = 6, MR_PANEL = 4;                                 // the tiles' rows
using Tile = void (*)(const uint16_t* x, size_t ldx, const uint16_t* w, size_t wstep, size_t pairs, float* y,
                      size_t ldy, const float* c, const float* b, const uint16_t* pf);

#if CPU_TEXT_X86
// The tiles' accumulators are named variables a<row><panel>, each statement unrolled by the macros below for the
// MR x NP of the instantiation: MSVC keeps an array of them on the stack.
#define CPU_TEXT_ROW(f, r) f(r, 0) f(r, 1) f(r, 2) f(r, 3)
#define CPU_TEXT_TILE(f) CPU_TEXT_ROW(f, 0) CPU_TEXT_ROW(f, 1) CPU_TEXT_ROW(f, 2) CPU_TEXT_ROW(f, 3) CPU_TEXT_ROW(f, 4) CPU_TEXT_ROW(f, 5)
#define CPU_TEXT_ROWS(f) f(0) f(1) f(2) f(3) f(4) f(5)

// A row's input pair (2 bf16) in all 16 lanes: a broadcast load where a tile uses it more than once. A tile of one
// panel broadcasts from a register: MSVC 17.14 fails (C1001) folding the load into vdpbf16ps as {1to16}.
template <bool Load>
CPU_TEXT_AVX512BF16 inline __m512i pair_avx512(const uint16_t* x) {
    if constexpr (Load) {
        return _mm512_broadcastd_epi32(_mm_loadu_si32(x));
    } else {
        int32_t v;
        std::memcpy(&v, x, 4);
        return _mm512_set1_epi32(v);
    }
}

// MR rows by NP panels of 16 outputs: acc = c (or 0) + b (or 0), then per input pair one 64-byte load of each panel,
// a broadcast of each row's pair and MR NP vdpbf16ps; y = acc. x is the tile's first row at the first pair, w the
// group at that pair, wstep the group's row (width 2); pf (or null) the same pairs further on, to prefetch.
template <int MR, int NP>
CPU_TEXT_AVX512BF16 inline void tile_avx512bf16(const uint16_t* x, size_t ldx, const uint16_t* w, size_t wstep,
                                                size_t pairs, float* y, size_t ldy, const float* c, const float* b,
                                                const uint16_t* pf) {
#define CPU_TEXT_DECLARE(r, p) __m512 a##r##p = _mm512_setzero_ps();
#define CPU_TEXT_INIT(r, p)                                                                           \
    if constexpr (MR > r && NP > p) {                                                                 \
        if (c) a##r##p = _mm512_loadu_ps(c + r * ldy + p * 16);                                       \
        if (b) a##r##p = _mm512_add_ps(a##r##p, _mm512_loadu_ps(b + p * 16));                         \
    }
#define CPU_TEXT_DOT(r)                                                                               \
    if constexpr (MR > r) {                                                                           \
        const __m512i xr = pair_avx512<(NP > 1)>(x + r * ldx + 2 * k);                               \
        a##r##0 = _mm512_dpbf16_ps(a##r##0, (__m512bh)xr, (__m512bh)w0);                              \
        if constexpr (NP > 1) a##r##1 = _mm512_dpbf16_ps(a##r##1, (__m512bh)xr, (__m512bh)w1);        \
        if constexpr (NP > 2) a##r##2 = _mm512_dpbf16_ps(a##r##2, (__m512bh)xr, (__m512bh)w2);        \
        if constexpr (NP > 3) a##r##3 = _mm512_dpbf16_ps(a##r##3, (__m512bh)xr, (__m512bh)w3);        \
    }
#define CPU_TEXT_STORE(r, p) \
    if constexpr (MR > r && NP > p) _mm512_storeu_ps(y + r * ldy + p * 16, a##r##p);
    CPU_TEXT_TILE(CPU_TEXT_DECLARE)
    CPU_TEXT_TILE(CPU_TEXT_INIT)
    for (size_t k = 0; k < pairs; ++k, w += wstep) {
        if (pf) {
            for (int p = 0; p < NP; ++p) _mm_prefetch(reinterpret_cast<const char*>(pf + p * 32), _MM_HINT_T0);
            pf += wstep;
        }
        __m512i w0 = _mm512_loadu_si512(w), w1 = w0, w2 = w0, w3 = w0;
        if constexpr (NP > 1) w1 = _mm512_loadu_si512(w + 32);
        if constexpr (NP > 2) w2 = _mm512_loadu_si512(w + 64);
        if constexpr (NP > 3) w3 = _mm512_loadu_si512(w + 96);
        CPU_TEXT_ROWS(CPU_TEXT_DOT)
    }
    CPU_TEXT_TILE(CPU_TEXT_STORE)
#undef CPU_TEXT_DECLARE
#undef CPU_TEXT_INIT
#undef CPU_TEXT_DOT
#undef CPU_TEXT_STORE
}

inline Tile avx512bf16_tile(size_t rows, size_t panels) {
    static const Tile table[MR_AVX512][4] = {
        {tile_avx512bf16<1, 1>, tile_avx512bf16<1, 2>, tile_avx512bf16<1, 3>, tile_avx512bf16<1, 4>},
        {tile_avx512bf16<2, 1>, tile_avx512bf16<2, 2>, tile_avx512bf16<2, 3>, tile_avx512bf16<2, 4>},
        {tile_avx512bf16<3, 1>, tile_avx512bf16<3, 2>, tile_avx512bf16<3, 3>, tile_avx512bf16<3, 4>},
        {tile_avx512bf16<4, 1>, tile_avx512bf16<4, 2>, tile_avx512bf16<4, 3>, tile_avx512bf16<4, 4>},
        {tile_avx512bf16<5, 1>, tile_avx512bf16<5, 2>, tile_avx512bf16<5, 3>, tile_avx512bf16<5, 4>},
        {tile_avx512bf16<6, 1>, tile_avx512bf16<6, 2>, tile_avx512bf16<6, 3>, tile_avx512bf16<6, 4>}};
    return table[rows - 1][panels - 1];
}

// MR rows by one panel of 16 outputs: a panel's pair row splits into the first and second input's weights of
// outputs 0-7 and 8-15 (bf16 -> fp32 is a shift), each row's pair into two broadcasts, then 4 FMAs a row.
template <int MR>
CPU_TEXT_AVX2 inline void panel_avx2(const uint16_t* x, size_t ldx, const uint16_t* w, size_t wstep, size_t pairs,
                                     float* y, size_t ldy, const float* c, const float* b, const uint16_t* pf) {
#define CPU_TEXT_DECLARE(r, h) __m256 a##r##h = _mm256_setzero_ps();
#define CPU_TEXT_INIT(r, h)                                                                           \
    if constexpr (MR > r && h < 2) {                                                                  \
        if (c) a##r##h = _mm256_loadu_ps(c + r * ldy + h * 8);                                        \
        if (b) a##r##h = _mm256_add_ps(a##r##h, _mm256_loadu_ps(b + h * 8));                          \
    }
#define CPU_TEXT_DOT(r)                                                                               \
    if constexpr (MR > r) {                                                                           \
        const __m256i xp = _mm256_broadcastd_epi32(_mm_loadu_si32(x + r * ldx + 2 * k));             \
        const __m256 x0 = _mm256_castsi256_ps(_mm256_slli_epi32(xp, 16));                             \
        const __m256 x1 = _mm256_castsi256_ps(_mm256_and_si256(xp, high));                            \
        a##r##0 = _mm256_fmadd_ps(x1, lo1, _mm256_fmadd_ps(x0, lo0, a##r##0));                        \
        a##r##1 = _mm256_fmadd_ps(x1, hi1, _mm256_fmadd_ps(x0, hi0, a##r##1));                        \
    }
#define CPU_TEXT_STORE(r, h) \
    if constexpr (MR > r && h < 2) _mm256_storeu_ps(y + r * ldy + h * 8, a##r##h);
    CPU_TEXT_TILE(CPU_TEXT_DECLARE)
    CPU_TEXT_TILE(CPU_TEXT_INIT)
    const __m256i high = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    for (size_t k = 0; k < pairs; ++k, w += wstep) {
        if (pf) {
            _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
            pf += wstep;
        }
        // The first (0) and second (1) input's weights of outputs 0-7 (lo) and 8-15 (hi)
        const __m256i wl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
        const __m256i wh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + 16));
        const __m256 lo0 = _mm256_castsi256_ps(_mm256_slli_epi32(wl, 16)), lo1 = _mm256_castsi256_ps(_mm256_and_si256(wl, high));
        const __m256 hi0 = _mm256_castsi256_ps(_mm256_slli_epi32(wh, 16)), hi1 = _mm256_castsi256_ps(_mm256_and_si256(wh, high));
        CPU_TEXT_ROWS(CPU_TEXT_DOT)
    }
    CPU_TEXT_TILE(CPU_TEXT_STORE)
#undef CPU_TEXT_DECLARE
#undef CPU_TEXT_INIT
#undef CPU_TEXT_DOT
#undef CPU_TEXT_STORE
}

inline Tile avx2_panel(size_t rows) {
    static const Tile table[MR_PANEL] = {panel_avx2<1>, panel_avx2<2>, panel_avx2<3>, panel_avx2<4>};
    return table[rows - 1];
}
#undef CPU_TEXT_ROW
#undef CPU_TEXT_TILE
#undef CPU_TEXT_ROWS
#endif

// The same in plain C++, up to 4 rows by one panel.
inline void panel_scalar(size_t rows, const uint16_t* x, size_t ldx, const uint16_t* w, size_t wstep, size_t pairs,
                         float* y, size_t ldy, const float* c, const float* b) {
    float acc[MR_PANEL][16];
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < 16; ++o) acc[r][o] = (c ? c[r * ldy + o] : 0.f) + (b ? b[o] : 0.f);
    for (size_t k = 0; k < pairs; ++k, w += wstep) {
        float w0[16], w1[16];
        for (size_t o = 0; o < 16; ++o) {
            w0[o] = bf16_to_f32(w[2 * o]);
            w1[o] = bf16_to_f32(w[2 * o + 1]);
        }
        for (size_t r = 0; r < rows; ++r) {
            const float x0 = bf16_to_f32(x[r * ldx + 2 * k]), x1 = bf16_to_f32(x[r * ldx + 2 * k + 1]);
            for (size_t o = 0; o < 16; ++o) acc[r][o] += x0 * w0[o] + x1 * w1[o];
        }
    }
    for (size_t r = 0; r < rows; ++r)
        for (size_t o = 0; o < 16; ++o) y[r * ldy + o] = acc[r][o];
}

// The products of a batch on the pool's threads.
inline void gemm(Pool& pool, Isa isa, size_t rows, const std::vector<Gemm>& batch) {
    // Jobs: (product, group, block of rows), the rows split only as far as the threads need work
    const size_t mr = isa == Isa::avx512bf16 ? MR_AVX512 : MR_PANEL;
    size_t groups = 0;
    for (const Gemm& g : batch) groups += (g.w->out + GROUP - 1) / GROUP;
    const size_t tiles = (rows + mr - 1) / mr;
    const size_t blocks = std::min(tiles, std::max<size_t>(1, (4 * pool.size() + groups - 1) / groups));
    const size_t block_rows = (tiles + blocks - 1) / blocks * mr;
    struct Job {
        size_t g, n0, r0;
    };
    std::vector<Job> jobs;
    for (size_t g = 0; g < batch.size(); ++g)
        for (size_t n0 = 0; n0 < batch[g].w->out; n0 += GROUP)
            for (size_t r0 = 0; r0 < rows; r0 += block_rows) jobs.push_back({g, n0, r0});

    pool.run(jobs.size(), [&](size_t j) {
        const Gemm& g = batch[jobs[j].g];
        const Linear& L = *g.w;
        const size_t n0 = jobs[j].n0, r0 = jobs[j].r0, r1 = std::min(rows, r0 + block_rows);
        const size_t width = std::min(GROUP, L.out - n0), panels = width / 16, wstep = width * 2, pairs = L.in / 2;
        const uint16_t* group = L.w + n0 * L.in;
        for (size_t k0 = 0; k0 < pairs; k0 += KP) {
            const size_t kn = std::min(KP, pairs - k0);
            const uint16_t* w = group + k0 * wstep;
            const uint16_t* next = pairs - k0 - kn >= kn ? w + kn * wstep : nullptr;
            for (size_t r = r0; r < r1; r += mr) {
                const size_t m = std::min(mr, r1 - r);
                const uint16_t* x = g.x + r * g.ldx + 2 * k0;
                float* y = g.y + r * g.ldy + n0;
                const float* c = k0 > 0 || g.add ? y : nullptr;             // the sum so far, or the residual
                const float* b = k0 == 0 && L.b ? L.b + n0 : nullptr;
                const uint16_t* pf = r == r0 ? next : nullptr;
#if CPU_TEXT_X86
                if (isa == Isa::avx512bf16) {
                    avx512bf16_tile(m, panels)(x, g.ldx, w, wstep, kn, y, g.ldy, c, b, pf);
                    continue;
                }
                if (isa == Isa::avx2) {
                    for (size_t p = 0; p < panels; ++p)
                        avx2_panel(m)(x, g.ldx, w + p * 32, wstep, kn, y + p * 16, g.ldy, c ? c + p * 16 : nullptr,
                                      b ? b + p * 16 : nullptr, pf ? pf + p * 32 : nullptr);
                    continue;
                }
#endif
                for (size_t p = 0; p < panels; ++p)
                    panel_scalar(m, x, g.ldx, w + p * 32, wstep, kn, y + p * 16, g.ldy, c ? c + p * 16 : nullptr,
                                 b ? b + p * 16 : nullptr);
            }
        }
    });
}

// The elementwise rows by hand in AVX2 where the CPU has it (MSVC vectorizes neither exp nor a loop whose bounds a
// lambda captures). AVX2 comes with every CPU that has the GEMM's AVX-512 BF16.
#if CPU_TEXT_X86
// e^x for 8 floats: Cephes' expf (x = n ln2 + r, |r| <= ln2 / 2, a degree-5 polynomial for e^r), relative error about
// 1e-7; x is clamped to [-87.3, 88.3].
CPU_TEXT_AVX2 inline __m256 exp_avx2(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

// x = sigmoid(x), or x sigmoid(x) (SiLU) with times_x.
CPU_TEXT_AVX2 inline void sigmoid_avx2(float* x, size_t n, bool times_x) {
    const __m256 one = _mm256_set1_ps(1.f), zero = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 s = _mm256_div_ps(one, _mm256_add_ps(one, exp_avx2(_mm256_sub_ps(zero, v))));
        _mm256_storeu_ps(x + i, times_x ? _mm256_mul_ps(v, s) : s);
    }
    for (; i < n; ++i) x[i] = times_x ? silu(x[i]) : sigmoid(x[i]);
}

// 8 floats to bf16 bits in 32-bit lanes, rounded to nearest even.
CPU_TEXT_AVX2 inline __m256i round_bf16_avx2(__m256 f) {
    const __m256i u = _mm256_castps_si256(f);
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    return _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7FFF)), odd), 16);
}

// y = bf16(a s b) (b null: 1).
CPU_TEXT_AVX2 inline void bf16_avx2(const float* a, const float* b, float s, uint16_t* y, size_t n) {
    const __m256 sv = _mm256_set1_ps(s);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 u = _mm256_mul_ps(_mm256_loadu_ps(a + i), sv), v = _mm256_mul_ps(_mm256_loadu_ps(a + i + 8), sv);
        if (b) {
            u = _mm256_mul_ps(u, _mm256_loadu_ps(b + i));
            v = _mm256_mul_ps(v, _mm256_loadu_ps(b + i + 8));
        }
        const __m256i p = _mm256_packus_epi32(round_bf16_avx2(u), round_bf16_avx2(v));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y + i), _mm256_permute4x64_epi64(p, 0xD8));
    }
    for (; i < n; ++i) y[i] = to_bf16(a[i] * s * (b ? b[i] : 1.f));
}
#endif

// x = sigmoid(x), or x sigmoid(x) (SiLU) with times_x, for n values.
inline void sigmoid_row(Isa isa, float* x, size_t n, bool times_x) {
#if CPU_TEXT_X86
    if (isa != Isa::scalar) return sigmoid_avx2(x, n, times_x);
#endif
    for (size_t i = 0; i < n; ++i) x[i] = times_x ? silu(x[i]) : sigmoid(x[i]);
}

// y = bf16(a s b) for n values (b null: 1), a GEMM input.
inline void bf16_row(Isa isa, const float* a, const float* b, float s, uint16_t* y, size_t n) {
#if CPU_TEXT_X86
    if (isa != Isa::scalar) return bf16_avx2(a, b, s, y, n);
#endif
    for (size_t i = 0; i < n; ++i) y[i] = to_bf16(a[i] * s * (b ? b[i] : 1.f));
}

// 1 / sqrt(mean(x^2) + eps) of n values.
inline float rms_scale(const float* x, size_t n, float eps) {
    double sq = 0;
    for (size_t i = 0; i < n; ++i) sq += static_cast<double>(x[i]) * x[i];
    return static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(n) + static_cast<double>(eps)));
}

// y = x / sqrt(mean(x^2) + eps) * w for one row of n values (y may be x).
inline void rms_row(const float* x, float* y, size_t n, const float* w, float eps) {
    const float s = rms_scale(x, n, eps);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * s * w[i];
}

// The same for rows of x [rows, n], into a GEMM input: bf16 (row stride ldy).
inline void rms_norm_bf16(Pool& pool, Isa isa, const float* x, size_t rows, size_t n, const float* w, float eps,
                          uint16_t* y, size_t ldy) {
    pool.run(rows, [&](size_t r) { bf16_row(isa, x + r * n, w, rms_scale(x + r * n, n, eps), y + r * ldy, n); });
}

// cos and sin [n, m] of position p times inv[i] (the fp32 product), rounded to bf16 as the pipeline's tables are.
inline void rope_table(size_t n, const std::vector<float>& inv, std::vector<float>& cs, std::vector<float>& sn) {
    const size_t m = inv.size();
    cs.resize(n * m);
    sn.resize(n * m);
    for (size_t p = 0; p < n; ++p)
        for (size_t i = 0; i < m; ++i) {
            const double a = static_cast<double>(static_cast<float>(p) * inv[i]);
            cs[p * m + i] = bf16_to_f32(to_bf16(static_cast<float>(std::cos(a))));
            sn[p * m + i] = bf16_to_f32(to_bf16(static_cast<float>(std::sin(a))));
        }
}

// Rotate-half RoPE on one head v: for i in [i0, i1), (a, b) = (v_i, v_{i + half}) -> (a cos - b sin, b cos + a sin)
// with cos and sin at i - i0.
inline void rotate(float* v, size_t half, size_t i0, size_t i1, const float* cs, const float* sn) {
    for (size_t i = i0; i < i1; ++i) {
        const float a = v[i], b = v[i + half], c = cs[i - i0], s = sn[i - i0];
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }
}

// o = softmax(q k^T scale) v per head: q [n, heads, dim] and o (row strides ldq, ldo), k and v [n, kv_heads, dim]
// (ldk, ldv); query head h reads key / value head h / (heads / kv_heads); causal: query i sees keys 0..i. The keys
// are transposed first so that a query's scores are one pass over them.
inline void attention(Pool& pool, const float* q, size_t ldq, const float* k, size_t ldk, const float* v, size_t ldv,
                      float* o, size_t ldo, size_t n, size_t heads, size_t kv_heads, size_t dim, float scale,
                      bool causal) {
    avector<float> kt(kv_heads * dim * n);
    pool.run(kv_heads, [&](size_t g) {
        const size_t N = n, D = dim;                                         // locals, so that MSVC vectorizes
        float* dst = kt.data() + g * D * N;
        for (size_t j = 0; j < N; ++j) {
            const float* src = k + j * ldk + g * D;
            for (size_t d = 0; d < D; ++d) dst[d * N + j] = src[d];
        }
    });
    const size_t QB = 16, blocks = (n + QB - 1) / QB, group = heads / kv_heads;
    pool.run(heads * blocks, [&](size_t job) {
        const size_t N = n, D = dim;
        const size_t h = job / blocks, g = h / group, i0 = job % blocks * QB, i1 = std::min(N, i0 + QB);
        std::vector<float> sv(N), av(D);
        float* s = sv.data();
        float* acc = av.data();
        for (size_t i = i0; i < i1; ++i) {
            // Scores, softmax
            const size_t m = causal ? i + 1 : N;
            const float* qi = q + i * ldq + h * D;
            for (size_t j = 0; j < m; ++j) s[j] = 0.f;
            for (size_t d = 0; d < D; ++d) {
                const float qd = qi[d];
                const float* kd = kt.data() + (g * D + d) * N;
                for (size_t j = 0; j < m; ++j) s[j] += qd * kd[j];
            }
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < m; ++j) {
                s[j] *= scale;
                mx = std::max(mx, s[j]);
            }
            double sum = 0;
            for (size_t j = 0; j < m; ++j) {
                s[j] = std::exp(s[j] - mx);
                sum += s[j];
            }
            // The values
            for (size_t d = 0; d < D; ++d) acc[d] = 0.f;
            for (size_t j = 0; j < m; ++j) {
                const float p = s[j];
                const float* vj = v + j * ldv + g * D;
                for (size_t d = 0; d < D; ++d) acc[d] += p * vj[d];
            }
            const float inv = static_cast<float>(1.0 / sum);
            float* oi = o + i * ldo + h * D;
            for (size_t d = 0; d < D; ++d) oi[d] = acc[d] * inv;
        }
    });
}

// Reads size bytes of file at offset into dst, 32 MB at a time on `threads` threads, or on one where the drive wants its
// reads one after the other (drive.hpp). On Windows the reads bypass the file cache (FILE_FLAG_NO_BUFFERING): 13 GB
// come from the disk at its speed (about 4 GB/s here) whatever the cache holds, where buffered reads ran from 3 to
// 12 s, and they do not push 13 GB of other files out of it. That needs
// offset a multiple of 4096 and dst 4096-aligned with room for size rounded up to 4096; without them the same large
// reads go through the cache. An ifstream only as the fallback: MSVC's reads 4 KB at a time, a few MB/s on a busy
// disk.
inline void read_file(const std::filesystem::path& file, uint64_t offset, uint64_t size, char* dst, size_t threads) {
    const uint64_t chunk = uint64_t(32) << 20, chunks = (size + chunk - 1) / chunk;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> failed{false};
    const auto buffered = [&](uint64_t c) {
        std::ifstream f(file, std::ios::binary);
        for (; c < chunks && f; c = next.fetch_add(1)) {
            const uint64_t at = c * chunk, n = std::min(chunk, size - at);
            f.seekg(static_cast<std::streamoff>(offset + at));
            f.read(dst + at, static_cast<std::streamsize>(n));
        }
        if (!f) failed = true;
    };
    std::vector<std::thread> readers;
    threads = static_cast<size_t>(std::min<uint64_t>(std::max<size_t>(1, threads), chunks));
    if (threads > 1) threads = reads_at_once(file, threads);
    for (size_t t = 0; t < threads; ++t)
        readers.emplace_back([&] {
#if defined(_WIN32)
            const bool direct = offset % 4096 == 0 && reinterpret_cast<uintptr_t>(dst) % 4096 == 0;
            void* h = CreateFileW(file.c_str(), 0x80000000ul /* GENERIC_READ */, 1 /* FILE_SHARE_READ */, nullptr,
                                  3 /* OPEN_EXISTING */,
                                  direct ? 0x20000000ul /* FILE_FLAG_NO_BUFFERING */ : 0x08000000ul /* _SEQUENTIAL_SCAN */,
                                  nullptr);
            if (h == reinterpret_cast<void*>(~uintptr_t(0))) return buffered(next.fetch_add(1));
            for (uint64_t c = next.fetch_add(1); c < chunks; c = next.fetch_add(1)) {
                const uint64_t at = offset + c * chunk, n = std::min(chunk, size - c * chunk);
                long high = static_cast<long>(at >> 32);
                unsigned long got = 0;
                if (SetFilePointer(h, static_cast<long>(at & 0xFFFFFFFFu), &high, 0 /* FILE_BEGIN */) != (at & 0xFFFFFFFFu) ||
                    !ReadFile(h, dst + c * chunk, static_cast<unsigned long>(direct ? (n + 4095) / 4096 * 4096 : n), &got, nullptr) ||
                    got < n) {
                    failed = true;
                    break;
                }
            }
            CloseHandle(h);
#else
            buffered(next.fetch_add(1));
#endif
        });
    for (std::thread& t : readers) t.join();
    if (failed) throw std::runtime_error("cannot read " + file.string());
}

}  // namespace open_diffusion::cpu_text
