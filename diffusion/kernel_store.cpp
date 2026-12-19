// Kernel sets from a folder or from the archive in the library. See kernel_store.hpp.
#include "kernel_store.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <compressapi.h>

#include "model_files.hpp"

#pragma comment(lib, "cabinet.lib")

namespace fs = std::filesystem;

namespace open_diffusion {

nlohmann::json KernelStore::json(const std::string& name) const {
    const std::vector<char> data = bytes(name);
    try {
        return nlohmann::json::parse(data.begin(), data.end());
    } catch (const nlohmann::json::exception& e) {
        throw std::runtime_error(describe() + ": " + name + " does not parse: " + e.what());
    }
}

namespace {

constexpr const wchar_t* kArchiveResource = L"SF_KERNELS";

// An ELF is in the archive as <name>.lzms: its size (8 bytes, little endian) and the file as one LZMS buffer of
// Windows' Compression API (pack-kernels.ps1). A third of the size deflate gives: an ELF repeats itself megabytes apart.
constexpr const char* kPackedSuffix = ".lzms";
constexpr uint64_t kPackedMost = 1ull << 30;

std::vector<char> unpack(const std::vector<char>& packed, const std::string& name) {
    uint64_t size = 0;
    if (packed.size() < sizeof(size)) throw std::runtime_error("the library's kernel archive: " + name + " is cut short");
    memcpy(&size, packed.data(), sizeof(size));
    if (size > kPackedMost) throw std::runtime_error("the library's kernel archive: " + name + " claims " + std::to_string(size) + " bytes");
    DECOMPRESSOR_HANDLE handle = nullptr;
    if (!CreateDecompressor(COMPRESS_ALGORITHM_LZMS, nullptr, &handle))
        throw std::runtime_error("cannot unpack " + name + ": no LZMS decompressor (error " + std::to_string(GetLastError()) + ")");
    std::vector<char> data(static_cast<size_t>(size));
    SIZE_T written = 0;
    const BOOL ok = Decompress(handle, packed.data() + sizeof(size), packed.size() - sizeof(size), data.data(), data.size(), &written);
    const DWORD error = ok ? 0 : GetLastError();
    CloseDecompressor(handle);
    if (!ok || written != data.size())
        throw std::runtime_error("the library's kernel archive: cannot unpack " + name + " (error " + std::to_string(error) + ")");
    return data;
}

class FolderStore final : public KernelStore {
public:
    explicit FolderStore(fs::path dir) : dir_(std::move(dir)) {}

    bool exists(const std::string& name) const override {
        std::error_code ec;
        return fs::is_regular_file(dir_ / name, ec);
    }

    std::vector<char> bytes(const std::string& name) const override {
        const fs::path path = dir_ / name;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + path_utf8(path));
        std::vector<char> data(static_cast<size_t>(f.tellg()));
        f.seekg(0);
        if (!f.read(data.data(), static_cast<std::streamsize>(data.size()))) throw std::runtime_error("cannot read " + path_utf8(path));
        return data;
    }

    std::string describe() const override { return path_utf8(dir_); }

private:
    fs::path dir_;
};

// The zip in the library's SF_KERNELS resource. The resource stays mapped with the library, nothing of it is copied.
class Archive {
public:
    static Archive& get() {
        static Archive archive;
        return archive;
    }

    const std::string& problem() const { return problem_; }

    bool has_family(const std::string& family) const { return zip_.has_prefix(family + "/"); }

    bool exists(const std::string& name) const { return zip_.exists(name) || zip_.exists(name + kPackedSuffix); }

    std::vector<char> bytes(const std::string& name) {
        if (zip_.exists(name + kPackedSuffix)) return unpack(zip_.bytes(name + kPackedSuffix, "the library's kernel archive"), name);
        return zip_.bytes(name, "the library's kernel archive");
    }

private:
    Archive() {
        HMODULE self = nullptr;
        if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                reinterpret_cast<LPCWSTR>(&Archive::get), &self)) {
            problem_ = "its module handle cannot be found";
            return;
        }
        HRSRC info = FindResourceW(self, kArchiveResource, MAKEINTRESOURCEW(10));  // RT_RCDATA
        HGLOBAL loaded = info ? LoadResource(self, info) : nullptr;
        const void* data = loaded ? LockResource(loaded) : nullptr;
        if (!data) {
            problem_ = "it was built without kernel sets";
            return;
        }
        const std::string why = zip_.open_memory(data, SizeofResource(self, info));
        if (!why.empty()) problem_ = "its kernel archive: " + why;
    }

    ZipArchive zip_;
    std::string problem_;
};

class EmbeddedStore final : public KernelStore {
public:
    explicit EmbeddedStore(std::string family) : family_(std::move(family)) {}

    bool exists(const std::string& name) const override { return Archive::get().exists(family_ + "/" + name); }

    std::vector<char> bytes(const std::string& name) const override { return Archive::get().bytes(family_ + "/" + name); }

    std::string describe() const override { return family_ + " in StrixFlow.dll"; }

private:
    std::string family_;
};

}  // namespace

std::shared_ptr<const KernelStore> folder_kernels(const fs::path& dir) {
    return std::make_shared<FolderStore>(dir);
}

std::shared_ptr<const KernelStore> embedded_kernels(const std::string& family, std::string* why) {
    Archive& archive = Archive::get();
    if (!archive.problem().empty()) {
        *why = archive.problem();
        return nullptr;
    }
    if (!archive.has_family(family)) {
        *why = "it holds no kernel set for " + family;
        return nullptr;
    }
    return std::make_shared<EmbeddedStore>(family);
}

}  // namespace open_diffusion
