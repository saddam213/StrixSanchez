// drive.hpp - how many reads at once the drive of a file takes.
//
// An NVMe drive in the PC is a tenth faster with a few large reads at once. A USB drive is as fast with one (1 GB/s), and
// must not get more: a common enclosure for NVMe drives (Realtek's RTL9210B) stands still for one to three seconds, again and
// again, when reads come two or more at once in bursts with short pauses between them. That is how a model asks for the
// weights it reads while it runs, which then came at 30 to 300 MB/s. A hard disk has one place to read from at a time.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>

#if defined(_WIN32)
// Declared as windows.h declares them, see cpu_text.hpp
struct _OVERLAPPED;
struct _SECURITY_ATTRIBUTES;
extern "C" {
__declspec(dllimport) void* __stdcall CreateFileW(const wchar_t*, unsigned long, unsigned long, _SECURITY_ATTRIBUTES*,
                                                  unsigned long, unsigned long, void*);
__declspec(dllimport) int __stdcall CloseHandle(void*);
__declspec(dllimport) unsigned long __stdcall GetFinalPathNameByHandleW(void*, wchar_t*, unsigned long, unsigned long);
__declspec(dllimport) int __stdcall DeviceIoControl(void*, unsigned long, void*, unsigned long, void*, unsigned long,
                                                    unsigned long*, _OVERLAPPED*);
}
#endif

namespace open_diffusion {

namespace drive {

#if defined(_WIN32)

// The volume a file lies on, by its GUID ("\\?\Volume{...}"): links and mounted folders are followed. "" for a network drive.
inline std::wstring volume_of(const std::filesystem::path& file) {
    void* const h = CreateFileW(file.c_str(), 0, 7 /* shared */, nullptr, 3 /* OPEN_EXISTING */, 0x02000000ul /* folders too */, nullptr);
    if (h == reinterpret_cast<void*>(~uintptr_t(0))) return {};
    std::wstring name(1024, L'\0');
    unsigned long n = GetFinalPathNameByHandleW(h, name.data(), static_cast<unsigned long>(name.size()), 1 /* VOLUME_NAME_GUID */);
    if (n > name.size()) {
        name.resize(n);
        n = GetFinalPathNameByHandleW(h, name.data(), n, 1);
    }
    CloseHandle(h);
    const size_t end = name.find(L'}');
    return n == 0 || end == std::wstring::npos ? std::wstring() : name.substr(0, end + 1);
}

// Whether the volume's drive is on USB or a hard disk. What cannot be asked (a volume over several drives) is neither.
inline bool one_at_a_time(const std::wstring& volume) {
    void* const h = CreateFileW(volume.c_str(), 0, 3 /* read and write shared */, nullptr, 3 /* OPEN_EXISTING */, 0, nullptr);
    if (h == reinterpret_cast<void*>(~uintptr_t(0))) return false;
    const auto ask = [&](unsigned long property, unsigned char (&answer)[1024], unsigned long least) {
        unsigned long query[3] = {property, 0 /* PropertyStandardQuery */, 0}, got = 0;
        return DeviceIoControl(h, 0x002D1400ul /* IOCTL_STORAGE_QUERY_PROPERTY */, query, sizeof(query), answer, sizeof(answer),
                               &got, nullptr) && got >= least;
    };
    unsigned char answer[1024] = {};
    bool one = false;
    if (ask(0 /* StorageDeviceProperty */, answer, 32)) {
        uint32_t bus = 0;                                    // STORAGE_DEVICE_DESCRIPTOR::BusType
        std::memcpy(&bus, answer + 28, sizeof(bus));
        one = bus == 7;                                      // BusTypeUsb
    }
    if (!one && ask(7 /* StorageDeviceSeekPenaltyProperty */, answer, 9)) one = answer[8] != 0;
    CloseHandle(h);
    return one;
}

#endif

}  // namespace drive

// How many of `most` reads of the file to have under way at a time: all of them, or one. STRIXFLOW_READS=<n> for tests.
inline size_t reads_at_once(const std::filesystem::path& file, size_t most) {
    if (const char* n = std::getenv("STRIXFLOW_READS"); n && *n) return std::max<size_t>(1, std::strtoul(n, nullptr, 10));
#if defined(_WIN32)
    if (most > 1) {
        static std::mutex mutex;
        static std::map<std::wstring, bool> known;
        const std::wstring volume = drive::volume_of(file);
        if (volume.empty()) return most;
        const std::lock_guard<std::mutex> lock(mutex);
        auto it = known.find(volume);
        if (it == known.end()) it = known.emplace(volume, drive::one_at_a_time(volume)).first;
        if (it->second) return 1;
    }
#endif
    return most;
}

}  // namespace open_diffusion
