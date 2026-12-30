// full_speed.hpp - a thread that computes asks Windows for full speed.
//
// Windows gives a program the speed its window calls for: all of it in the foreground, less when the window is behind others or
// minimised, or when there is none; its threads then get the cores Windows has not parked. The process a model runs in is such a
// program most of the time: the CPU's part of a model took a sixth to a third longer there, and twice as long beside other programs
// that compute. A thread can say that it must not be slowed. It is no priority: the other programs' work goes on as fast as before.
#pragma once

#include <cstdint>

#if defined(_WIN32)
// Declared as windows.h declares them, see cpu_text.hpp
struct HINSTANCE__;
extern "C" {
__declspec(dllimport) HINSTANCE__* __stdcall GetModuleHandleA(const char*);
__declspec(dllimport) long long(__stdcall* __stdcall GetProcAddress(HINSTANCE__*, const char*))();
__declspec(dllimport) void* __stdcall GetCurrentThread(void);
}
#endif

namespace open_diffusion {

// The calling thread runs at full speed from now on.
inline void full_speed() {
#if defined(_WIN32)
    thread_local bool asked = false;
    if (asked) return;
    asked = true;
    using Set = int(__stdcall*)(void*, int, void*, unsigned long);
    static const Set set = reinterpret_cast<Set>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetThreadInformation"));
    uint32_t power[3] = {1 /* version */, 1 /* THREAD_POWER_THROTTLING_EXECUTION_SPEED is what we set: */, 0 /* off */};
    if (set) set(GetCurrentThread(), 3 /* ThreadPowerThrottling */, power, sizeof(power));
#endif
}

}  // namespace open_diffusion
