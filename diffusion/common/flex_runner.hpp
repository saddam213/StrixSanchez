// Runs a flex kernel set's composed program (kernels/open_kernels/export_flex_kernels.py): a bucket's ELF, which holds
// every design the bucket uses, in one hardware context, and lists of ops over buffers of the device. An op is a stream
// of one of the sets ("gemm", "fa", "ew", ...); where the set changes, its configuration runs first. HeartMuLa's flow and
// ACE Music's flow transformer and decoder use it (music_heartmula_npu.cpp, music_acemusic_dit_npu.cpp,
// music_acemusic_npu.cpp); the engines before them have a runner of their own each (engine_replay.cpp, speech_npu.cpp,
// asr_npu.cpp, music_yue2_npu.cpp).
//
// The caller holds the NPU lock (npu_lock.hpp) while it makes or drops buffers and runners and while ops run.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "kernel_store.hpp"
#include "nlohmann/json.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"
#include "xrt/experimental/xrt_elf.h"
#include "xrt/experimental/xrt_ext.h"
#include "xrt/experimental/xrt_kernel.h"

namespace open_diffusion::flex {

// A buffer of the device, mapped, with the views of it that ops have as arguments.
class Buffer {
public:
    Buffer() = default;
    // zero: cleared, on the device too (else what is in it is not defined until the caller writes it)
    Buffer(xrt::device& device, size_t bytes, bool zero = true);
    Buffer(Buffer&&) = default;
    Buffer& operator=(Buffer&&) = default;

    size_t bytes() const { return bytes_; }
    template <class T>
    T* map() { return bo_.map<T*>(); }
    // The host's writes to the device, the device's to the host
    void to_device();
    void from_device();
    // The writes to [offset, offset + bytes) only
    void to_device(size_t offset, size_t bytes);
    void from_device(size_t offset, size_t bytes);
    // [offset, offset + bytes) of the buffer (bytes 0: to its end)
    xrt::bo& view(size_t offset, size_t bytes);

private:
    xrt::bo bo_;
    size_t bytes_ = 0;
    std::map<std::pair<size_t, size_t>, xrt::bo> views_;
};

struct Op {
    size_t set = 0;
    xrt::run run;
};

class Runner {
public:
    // Opens the bucket of `rows` rows of a kernel set (its flex_kernels.json, ELF and schedule). what: the model's name,
    // for messages. Throws naming what failed.
    Runner(xrt::device& device, const KernelStore& kernels, int rows, std::string what);
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;

    // The bucket's schedule as the kernel set has it (its programs' form is the family's own).
    const nlohmann::json& schedule() const { return schedule_; }
    // Makes the kernels of streams ("<set>:<stream>") on several threads at once.
    void prepare(const std::vector<std::string>& streams);
    // A stream of a set with its arguments bound (its kernel made here when prepare() did not).
    Op op(const std::string& set, const std::string& stream, const std::vector<xrt::bo*>& args);
    // ops [first, last) in order; returns when the device has done the last. Throws when one failed.
    void execute(std::vector<Op>& ops, size_t first, size_t last);

private:
    struct Set {
        std::string name;
        std::array<xrt::ext::kernel*, 2> cfg{};         // its configuration in two variants, taken in turns
        std::array<std::deque<xrt::run>, 2> cfg_runs;   // their runs: as many as were in flight at once
    };

    std::string what_;
    nlohmann::json schedule_;
    xrt::elf elf_;
    xrt::hw_context ctx_;
    std::map<std::string, xrt::ext::kernel> kernels_;
    std::vector<Set> sets_;
    size_t flip_ = 0;
};

}  // namespace open_diffusion::flex
