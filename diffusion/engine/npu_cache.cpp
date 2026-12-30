// The packed-weight cache of a GGUF model and dit_gemm's B packing. See npu_cache.hpp.
#include "npu_cache.hpp"

#include "full_speed.hpp"
#include "gguf.hpp"
#include "model_files.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <thread>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>

#pragma comment(lib, "bcrypt.lib")

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace open_diffusion::npu_cache {

namespace {

constexpr const char* kCacheFile = "cache.json";
constexpr size_t kKt = 64, kNt = 128;

// 8 floats -> 9 bytes: the largest IEEE exponent, then 8 int8 mantissas rounded to nearest (ties away from zero)
void encode8(const float* x, uint8_t* out) {
    uint32_t bits[8];
    std::memcpy(bits, x, 32);
    int64_t maxe = 0;
    for (int i = 0; i < 8; ++i) maxe = std::max<int64_t>(maxe, (bits[i] >> 23) & 0xFF);
    out[0] = static_cast<uint8_t>(maxe);
    for (int i = 0; i < 8; ++i) {
        const int64_t e = (bits[i] >> 23) & 0xFF;
        int64_t mant = static_cast<int64_t>(bits[i] & 0x7FFFFF) | (e != 0 ? (int64_t(1) << 23) : 0);
        if (bits[i] >> 31) mant = -mant;
        const int64_t shift = 17 + std::min<int64_t>(maxe - e, 31);
        const int64_t half = int64_t(1) << (shift - 1);
        int64_t v = (mant + half) >> shift;                  // floor division (arithmetic shift)
        v = std::clamp<int64_t>(v, -128, 127);
        out[1 + i] = static_cast<uint8_t>(static_cast<int8_t>(v));
    }
}

bool cache_ok(const fs::path& dir, const json& key, const std::vector<std::string>& also) {
    std::error_code ec;
    if (!fs::is_regular_file(dir / kCacheFile, ec)) return false;
    std::ifstream f(dir / kCacheFile, std::ios::binary);
    const json have = json::parse(f, nullptr, false);
    if (!have.is_object() || have.value("key", json()) != key) return false;
    for (auto& [name, bytes] : key.at("files").items())
        if (fs::file_size(dir / name, ec) != bytes.get<uint64_t>() || ec) return false;
    for (const auto& name : also)
        if (!fs::is_regular_file(dir / name, ec)) return false;
    return true;
}

bool writable(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) return false;
    const fs::path probe = dir / "write.probe";
    {
        std::ofstream f(probe, std::ios::binary);
        if (!f) return false;
        f << "1";
        if (!f) return false;
    }
    fs::remove(probe, ec);
    return true;
}

}  // namespace

std::string hex_sha256(const uint8_t* data, size_t n) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    unsigned char digest[32];
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0)
        throw std::runtime_error("SHA-256 is not available");
    const NTSTATUS status = BCryptHash(alg, nullptr, 0, const_cast<PUCHAR>(data), static_cast<ULONG>(n), digest, 32);
    BCryptCloseAlgorithmProvider(alg, 0);
    if (status != 0) throw std::runtime_error("SHA-256 failed");
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (unsigned char b : digest) {
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}

void pack_b(const float* b, size_t K, size_t N, uint8_t* out) {
    if (K % kKt || N % kNt) throw std::runtime_error("a weight is not whole GEMM tiles");
    const size_t KT = K / kKt, NT = N / kNt;
    // flat order: [N tile][K tile][n-block 16][k-block 8][nin 8][kin 8]; a bfp block is the 8 kin of one column
    float blk[8];
    size_t o = 0;
    for (size_t nt = 0; nt < NT; ++nt)
        for (size_t kt = 0; kt < KT; ++kt)
            for (size_t nb = 0; nb < 16; ++nb)
                for (size_t kb = 0; kb < 8; ++kb)
                    for (size_t nin = 0; nin < 8; ++nin) {
                        const size_t n = nt * kNt + nb * 8 + nin;
                        for (size_t kin = 0; kin < 8; ++kin) blk[kin] = b[(kt * kKt + kb * 8 + kin) * N + n];
                        encode8(blk, out + o);
                        o += 9;
                    }
}

void encode_two(const float* x, uint8_t* hi, uint8_t* lo) {
    encode8(x, hi);
    const double step = std::ldexp(1.0, static_cast<int>(hi[0]) - 127 - 6);
    float rest[8];
    for (int i = 0; i < 8; ++i) rest[i] = static_cast<float>(static_cast<double>(x[i]) - static_cast<int8_t>(hi[1 + i]) * step);
    encode8(rest, lo);
}

void pack_b_tiles(const float* b, size_t K, size_t N, size_t nt_first, size_t nt_count, uint8_t* out) {
    if (K % kKt || N % kNt || nt_first + nt_count > N / kNt) throw std::runtime_error("a weight is not whole GEMM tiles");
    const size_t KT = K / kKt;
    float blk[8];
    size_t o = 0;
    for (size_t nt = nt_first; nt < nt_first + nt_count; ++nt)
        for (size_t kt = 0; kt < KT; ++kt)
            for (size_t nb = 0; nb < 16; ++nb)
                for (size_t kb = 0; kb < 8; ++kb)
                    for (size_t nin = 0; nin < 8; ++nin) {
                        const size_t n = nt * kNt + nb * 8 + nin;
                        for (size_t kin = 0; kin < 8; ++kin) blk[kin] = b[(kt * kKt + kb * 8 + kin) * N + n];
                        encode8(blk, out + o);
                        o += 9;
                    }
}

void write_all(const fs::path& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path_utf8(path));
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    if (!f) throw std::runtime_error("cannot write " + path_utf8(path));
}

json key_of(const gguf::File& g, const std::string& format, const std::string& family, const std::string& layout,
            const std::map<std::string, uint64_t>& files) {
    std::error_code ec;
    const auto time = fs::last_write_time(g.path(), ec);
    const auto ticks = ec ? 0 : static_cast<long long>(time.time_since_epoch().count());
    // the first MiB of the file (its header: names, shapes, offsets, the embedded files' start)
    std::vector<uint8_t> head(static_cast<size_t>(std::min<uint64_t>(g.size(), 1u << 20)));
    {
        std::ifstream f(g.path(), std::ios::binary);
        f.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(head.size()));
    }
    json fj = json::object();
    for (const auto& [n, b] : files) fj[n] = b;
    return {{"format", format}, {"family", family}, {"layout", layout},
            {"gguf", {{"name", path_utf8(g.path().filename())}, {"bytes", g.size()}, {"time", ticks},
                      {"head_sha256", hex_sha256(head.data(), head.size())}}},
            {"files", fj}};
}

namespace {

// The cache of one GGUF file to one process at a time, across processes: a named mutex of the session whose name is
// the cache folder's (the path beside the file, which names the fallback folder too). A process that ended while it
// held it does not block the others (the folder's cache.json, removed before packing, is missing: it is packed again).
class cache_lock {
public:
    explicit cache_lock(const fs::path& dir) {
        std::wstring p = fs::absolute(dir).wstring();
        CharLowerBuffW(p.data(), static_cast<DWORD>(p.size()));
        const std::string u = path_utf8(fs::path(p));
        const std::string id = hex_sha256(reinterpret_cast<const uint8_t*>(u.data()), u.size()).substr(0, 32);
        const std::wstring name = L"Local\\StrixFlow-npu-cache-" + std::wstring(id.begin(), id.end());
        handle_ = CreateMutexW(nullptr, FALSE, name.c_str());
        if (handle_ == nullptr) throw std::runtime_error("the lock of the model's cache could not be made (error " +
                                                         std::to_string(GetLastError()) + ")");
        const DWORD r = WaitForSingleObject(handle_, INFINITE);
        if (r != WAIT_OBJECT_0 && r != WAIT_ABANDONED) {
            CloseHandle(handle_);
            throw std::runtime_error("the lock of the model's cache could not be taken");
        }
    }
    ~cache_lock() {
        ReleaseMutex(handle_);
        CloseHandle(handle_);
    }
    cache_lock(const cache_lock&) = delete;
    cache_lock& operator=(const cache_lock&) = delete;

private:
    HANDLE handle_ = nullptr;
};

}  // namespace

namespace {

std::mutex& root_mutex() {
    static std::mutex m;
    return m;
}

std::string& root_value() {
    static std::string r;
    return r;
}

// Packs into dir (the caller holds its lock and has found it out of date), renames the .part files and writes the
// record last. A packing that fails leaves no .part file: they are gigabytes, and the disk may have been full.
void pack_into(const fs::path& dir, const json& key, const Packer& pack) {
    std::error_code ec;
    fs::remove(dir / kCacheFile, ec);
    const auto t0 = std::chrono::steady_clock::now();
    const auto parts = [&] {
        std::vector<fs::path> found;
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (e.path().extension() == ".part") found.push_back(e.path());
        return found;
    };
    try {
        pack(dir);
        for (const fs::path& f : parts()) fs::rename(f, fs::path(f).replace_extension());
        for (const auto& [name, bytes] : key.at("files").items())
            if (fs::file_size(dir / name) != bytes.get<uint64_t>())
                throw std::runtime_error("the cache's " + name + " was not packed to its size");
    } catch (...) {
        // Also a rename or a size that fails: the files renamed so far are packed again by the next load
        for (const fs::path& f : parts()) fs::remove(f, ec);
        throw;
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const json record = {{"key", key}, {"pack_seconds", secs}};
    write_all(dir / kCacheFile, record.dump(1).data(), record.dump(1).size());
    if (std::getenv("STRIXFLOW_TIMING"))
        std::fprintf(stderr, "  timing %s pack: %.2f s\n", key.value("family", std::string()).c_str(), secs);
}

}  // namespace

void set_root(const std::string& root) {
    std::lock_guard<std::mutex> lock(root_mutex());
    root_value() = root;
}

std::string root() {
    std::lock_guard<std::mutex> lock(root_mutex());
    return root_value();
}

fs::path ensure(const gguf::File& g, const json& key, const Packer& pack, const std::vector<std::string>& also, const std::string& part) {
    static std::mutex packing;                               // two loads of one file in a process pack it once
    const std::lock_guard<std::mutex> lock(packing);
    fs::path dir = g.path();
    dir += ".npu-cache";
    if (!part.empty()) dir /= part;
    const std::string set_root_dir = root();
    if (!set_root_dir.empty()) {
        // the cache root the caller set (sf_set_cache_dir): its folder of the file
        const std::string p = path_utf8(g.path());
        const std::string id = hex_sha256(reinterpret_cast<const uint8_t*>(p.data()), p.size()).substr(0, 16);
        dir = fs::u8path(set_root_dir) / (path_utf8(g.path().stem()) + "-" + id);
        if (!part.empty()) dir /= part;
        const cache_lock across(dir);
        if (cache_ok(dir, key, also)) return dir;
        if (!writable(dir)) throw std::runtime_error("cannot write the model's cache in " + path_utf8(dir));
        pack_into(dir, key, pack);
        return dir;
    }
    // and two processes: the check, the packing (its ".part" files) and the record under one named mutex
    const cache_lock across(dir);
    if (cache_ok(dir, key, also)) return dir;
    if (!writable(dir)) {
        // beside the file cannot be written (a read-only folder): the user's local application data, by the file
        const char* local = std::getenv("LOCALAPPDATA");
        if (!local) throw std::runtime_error("cannot write the model's cache beside " + path_utf8(g.path()));
        const std::string p = path_utf8(g.path());
        const std::string id = hex_sha256(reinterpret_cast<const uint8_t*>(p.data()), p.size()).substr(0, 16);
        dir = fs::u8path(local) / "StrixFlow" / "npu-cache" / (path_utf8(g.path().stem()) + "-" + id);
        if (!part.empty()) dir /= part;
        if (cache_ok(dir, key, also)) return dir;
        if (!writable(dir)) throw std::runtime_error("cannot write the model's cache in " + path_utf8(dir));
    }
    pack_into(dir, key, pack);
    return dir;
}

bool ready(const fs::path& dir, const json& key) {
    try {
        return cache_ok(dir, key, {});
    } catch (const std::exception&) {
        return false;
    }
}

fs::path ensure_in(const std::vector<fs::path>& dirs, const json& key, const Packer& pack) {
    static std::mutex packing;
    const std::lock_guard<std::mutex> lock(packing);
    std::string tried;
    for (const fs::path& dir : dirs) {
        const cache_lock across(dir);
        if (cache_ok(dir, key, {})) return dir;
        if (!writable(dir)) {
            tried += (tried.empty() ? "" : ", ") + path_utf8(dir);
            continue;
        }
        pack_into(dir, key, pack);
        return dir;
    }
    throw std::runtime_error("cannot write the model's cache in " + tried);
}

void parallel_for(size_t n, const std::function<void(size_t)>& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    std::mutex error_mutex;
    const auto work = [&] {
        full_speed();
        for (size_t i = next++; i < n && !failed; i = next++) {
            try {
                fn(i);
            } catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!failed) error = std::current_exception();
                failed = true;
            }
        }
    };
    std::vector<std::thread> threads;
    const size_t t = std::max<size_t>(1, std::min<size_t>({16, std::thread::hardware_concurrency(), n}));
    for (size_t i = 1; i < t; ++i) threads.emplace_back(work);
    work();
    for (auto& th : threads) th.join();
    if (error) std::rethrow_exception(error);
}

}  // namespace open_diffusion::npu_cache
