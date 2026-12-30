// One NPU job at a time across the processes that use this library, by a named mutex of the session. Two hardware
// contexts with commands in flight at once time each other out in the driver (ERT_CMD_STATE_TIMEOUT): a chat in
// one process while another transcribes or makes an image. Every call that runs the NPU, or opens or closes a
// context, holds the lock, so the calls of the processes take turns: a token between two steps of an image. A
// thread can take it more than once, and a process that ended while it held the lock does not block the others.
//
// The engines hold it for as short as a job is: a language model's token step (npu_lm.cpp) takes it for the step, so
// a chat in another process gets its token between two of them.
#pragma once

#include <cstdio>

#if defined(_WIN32)
// The Win32 calls of the mutex, declared as windows.h declares them: a header should not pull windows.h (and its
// macros) into the engine, and these agree with it where it is included too.
struct _SECURITY_ATTRIBUTES;
extern "C" {
__declspec(dllimport) void* __stdcall CreateMutexW(_SECURITY_ATTRIBUTES*, int, const wchar_t*);
__declspec(dllimport) unsigned long __stdcall WaitForSingleObject(void*, unsigned long);
__declspec(dllimport) int __stdcall ReleaseMutex(void*);
__declspec(dllimport) unsigned long __stdcall GetLastError();
}
#endif

namespace open_diffusion {

class npu_lock {
public:
    npu_lock() : held_(acquire()) {}
    ~npu_lock() {
#if defined(_WIN32)
        if (held_) ReleaseMutex(handle());
#endif
    }
    npu_lock(const npu_lock&) = delete;
    npu_lock& operator=(const npu_lock&) = delete;

    // Lets a call that is waiting in another process run before this one goes on: the mutex goes to the thread
    // that has waited longest.
    void yield() {
#if defined(_WIN32)
        if (!held_) return;
        ReleaseMutex(handle());
        held_ = acquire();
#endif
    }

private:
#if defined(_WIN32)
    static void* handle() {
        static void* const mutex = [] {
            void* const made = CreateMutexW(nullptr, 0, L"Local\\StrixFlow-npu");
            // said once: the calls then run without the lock, and other processes' NPU jobs may time out against them
            if (made == nullptr)
                std::fprintf(stderr, "StrixFlow: the NPU lock could not be made (error %lu); calls run without it\n",
                             GetLastError());
            return made;
        }();
        return mutex;
    }

    static bool acquire() {
        if (handle() == nullptr) return false;
        const unsigned long result = WaitForSingleObject(handle(), 0xFFFFFFFFul);   // INFINITE
        return result == 0ul || result == 0x80ul;                                   // WAIT_OBJECT_0, WAIT_ABANDONED
    }
#else
    static bool acquire() { return false; }
#endif

    bool held_;
};

}  // namespace open_diffusion
