// read_ahead.hpp - brings a model's weight files into Windows' file cache while its engine loads them.
//
// FastFlowLM's loader (safe_tensors.cpp, inside its engine libraries) reads the weights through an ifstream, and MSVC's
// reads 4095 bytes at a time: about 100 MB/s from a disk that gives more than 1 GB/s in large reads, 950 MB/s once a file
// is in the cache. So its first load of a 24 GB model takes minutes, a second one half a minute. This asks for the same
// files in large pieces beside it. A USB drive or a hard disk (drive.hpp) gets them one read after the other: the many
// reads at once of PrefetchVirtualMemory made a USB enclosure (Realtek's RTL9210B) stand still with 38 reads waiting.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <windows.h>

#include "drive.hpp"

namespace open_diffusion {

// Reads ahead from its construction until everything is read or it is destroyed. It only helps: whatever fails is left
// to the engine's own reads.
class ReadAhead {
public:
    // The files of `folder` with this extension, `first` before the others, as far as the memory goes that is free beside
    // the engine's own copy of them.
    ReadAhead(const std::filesystem::path& folder, const std::string& extension, const std::string& first) {
        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::pair<uint64_t, fs::path>> files;
        uint64_t total = 0;
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code skip;
            if (!it->is_regular_file(skip) || it->path().extension() != extension) continue;
            const uint64_t size = it->file_size(skip);
            if (skip || size == 0) continue;
            files.emplace_back(size, it->path());
            total += size;
        }
        std::sort(files.begin(), files.end(), [&](const auto& a, const auto& b) {
            const bool x = a.second.filename() == first, y = b.second.filename() == first;
            return x != y ? x : a.first > b.first;
        });
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        const uint64_t kept = total + (uint64_t(1) << 30);
        if (files.empty() || !GlobalMemoryStatusEx(&memory) || memory.ullAvailPhys <= kept) return;
        thread_ = std::thread([this, files = std::move(files), budget = memory.ullAvailPhys - kept]() mutable {
            for (const auto& [size, path] : files) {
                if (stop_ || budget == 0) return;
                budget -= read(path, std::min(size, budget));
            }
        });
    }

    ~ReadAhead() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
    }

    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

private:
    // Asks for the first `bytes` of a file, a piece at a time; how many it got. Pages already in the cache cost nothing.
    uint64_t read(const std::filesystem::path& path, uint64_t bytes) const {
        if (reads_at_once(path, 2) == 1) return read_in_turn(path, bytes);
        constexpr uint64_t kPiece = uint64_t(64) << 20;
        uint64_t done = 0;
        const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return 0;
        if (const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr)) {
            if (void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0)) {
                while (done < bytes && !stop_) {
                    WIN32_MEMORY_RANGE_ENTRY range{static_cast<char*>(view) + done, static_cast<SIZE_T>(std::min(kPiece, bytes - done))};
                    if (!PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0)) break;
                    done += range.NumberOfBytes;
                }
                UnmapViewOfFile(view);
            }
            CloseHandle(mapping);
        }
        CloseHandle(file);
        return done;
    }

    // The same for a drive that wants one read at a time: plain reads through the file cache, one after the other.
    uint64_t read_in_turn(const std::filesystem::path& path, uint64_t bytes) const {
        constexpr DWORD kPiece = DWORD(8) << 20;
        uint64_t done = 0;
        const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) return 0;
        std::vector<char> piece(kPiece);
        DWORD got = 0;
        while (done < bytes && !stop_ &&
               ReadFile(file, piece.data(), static_cast<DWORD>(std::min<uint64_t>(kPiece, bytes - done)), &got, nullptr) && got > 0)
            done += got;
        CloseHandle(file);
        return done;
    }

    std::atomic<bool> stop_{false};
    std::thread thread_;
};

}  // namespace open_diffusion
