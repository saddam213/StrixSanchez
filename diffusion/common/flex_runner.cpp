// A flex kernel set's bucket on the device: its context, kernels and op lists. See flex_runner.hpp.
#include "flex_runner.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <future>
#include <optional>
#include <stdexcept>

using json = nlohmann::json;

namespace open_diffusion::flex {

namespace {

constexpr size_t kKernelThreads = 16;
constexpr size_t kMaxStretchesInFlight = 32;
constexpr uint32_t kPriority = 0x180;

}  // namespace

Buffer::Buffer(xrt::device& device, size_t bytes, bool zero) : bo_(xrt::ext::bo(device, bytes)), bytes_(bytes) {
    if (!zero) return;
    std::memset(bo_.map<void*>(), 0, bytes);
    to_device();
}

void Buffer::to_device() { bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE); }

void Buffer::from_device() { bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE); }

void Buffer::to_device(size_t offset, size_t bytes) {
    if (offset > bytes_ || bytes > bytes_ - offset) throw std::runtime_error("a part past the end of its buffer");
    bo_.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, offset);
}

void Buffer::from_device(size_t offset, size_t bytes) {
    if (offset > bytes_ || bytes > bytes_ - offset) throw std::runtime_error("a part past the end of its buffer");
    bo_.sync(XCL_BO_SYNC_BO_FROM_DEVICE, bytes, offset);
}

xrt::bo& Buffer::view(size_t offset, size_t bytes) {
    if (offset > bytes_ || bytes > bytes_ - offset) throw std::runtime_error("a view past the end of its buffer");
    if (bytes == 0) bytes = bytes_ - offset;
    if (offset == 0 && bytes == bytes_) return bo_;
    const auto key = std::make_pair(offset, bytes);
    auto it = views_.find(key);
    if (it == views_.end()) it = views_.emplace(key, xrt::bo(bo_, bytes, offset)).first;
    return it->second;
}

Runner::Runner(xrt::device& device, const KernelStore& kernels, int rows, std::string what) : what_(std::move(what)) {
    const json manifest = kernels.json("flex_kernels.json");
    const json& bucket = manifest.at("buckets").at(std::to_string(rows));
    schedule_ = kernels.json(bucket.at("schedule").get<std::string>());
    {
        const std::vector<char> bytes = kernels.bytes(bucket.at("elf").get<std::string>());
        elf_ = xrt::elf(bytes.data(), bytes.size());
    }
    ctx_ = xrt::hw_context(device, elf_, {{"priority", kPriority}}, xrt::hw_context::access_mode::shared);
    std::vector<std::string> cfg;
    for (const auto& s : manifest.at("sets")) {
        sets_.emplace_back();
        sets_.back().name = s.get<std::string>();
        for (size_t v = 0; v < 2; ++v) cfg.push_back(manifest.at("cfg").at(sets_.back().name).at(v).get<std::string>());
    }
    prepare(cfg);
    for (size_t i = 0; i < sets_.size(); ++i)
        for (size_t v = 0; v < 2; ++v) sets_[i].cfg[v] = &kernels_.at(cfg[2 * i + v]);
}

void Runner::prepare(const std::vector<std::string>& streams) {
    std::vector<std::string> todo;
    for (const auto& n : streams)
        if (!kernels_.count(n) && std::find(todo.begin(), todo.end(), n) == todo.end()) todo.push_back(n);
    std::vector<std::optional<xrt::ext::kernel>> made(todo.size());
    std::atomic<size_t> next{0};
    const auto work = [&]() {
        for (size_t i = next++; i < todo.size(); i = next++) made[i].emplace(ctx_, todo[i]);
    };
    std::vector<std::future<void>> workers;
    for (size_t i = 0; i < std::min(kKernelThreads, todo.size()); ++i) workers.push_back(std::async(std::launch::async, work));
    for (auto& w : workers) w.wait();
    for (auto& w : workers) w.get();
    for (size_t i = 0; i < todo.size(); ++i) kernels_.emplace(todo[i], std::move(*made[i]));
}

Op Runner::op(const std::string& set, const std::string& stream, const std::vector<xrt::bo*>& args) {
    Op o;
    while (o.set < sets_.size() && sets_[o.set].name != set) ++o.set;
    if (o.set == sets_.size()) throw std::runtime_error(what_ + ": the kernel set has no design " + set);
    const std::string name = set + ":" + stream;
    prepare({name});
    o.run = xrt::run(kernels_.at(name));
    for (size_t i = 0; i < args.size(); ++i) o.run.set_arg(static_cast<int>(i), *args[i]);
    return o;
}

// A stretch is a set's configure run and the ops after it on that set, as one runlist.
void Runner::execute(std::vector<Op>& ops, size_t first, size_t last) {
    if (first > last || last > ops.size()) throw std::runtime_error(what_ + ": ops past the end of their list");
    struct Stretch {
        xrt::runlist list;
        size_t set = 0, v = 0, cfg = 0;
    };
    std::vector<std::array<std::vector<size_t>, 2>> free(sets_.size());
    for (size_t s = 0; s < sets_.size(); ++s)
        for (size_t v = 0; v < 2; ++v)
            for (size_t i = sets_[s].cfg_runs[v].size(); i-- > 0;) free[s][v].push_back(i);
    std::deque<Stretch> inflight;
    std::optional<Stretch> open;
    const auto wait_oldest = [&] {
        Stretch s = std::move(inflight.front());
        inflight.pop_front();
        try {
            s.list.wait();
        } catch (const xrt::runlist::command_error& e) {
            throw std::runtime_error(what_ + ": an op failed on the NPU: state " + std::to_string(static_cast<int>(e.get_command_state())));
        }
        free[s.set][s.v].push_back(s.cfg);
    };
    const auto close = [&] {
        if (!open) return;
        if (inflight.size() >= kMaxStretchesInFlight) wait_oldest();
        open->list.execute();
        inflight.push_back(std::move(*open));
        open.reset();
    };
    try {
        for (size_t i = first; i < last; ++i) {
            Op& op = ops[i];
            if (!open || op.set != open->set) {
                close();
                const size_t v = flip_;
                flip_ ^= 1;
                std::deque<xrt::run>& runs = sets_[op.set].cfg_runs[v];
                std::vector<size_t>& idle = free[op.set][v];
                size_t at = runs.size();
                if (idle.empty()) runs.emplace_back(*sets_[op.set].cfg[v]);
                else at = idle.back(), idle.pop_back();
                open = Stretch{xrt::runlist(ctx_), op.set, v, at};
                open->list.add(runs[at]);
            }
            open->list.add(op.run);
        }
        close();
        while (!inflight.empty()) wait_oldest();
    } catch (...) {
        // nothing is in flight when the caller hears of it
        for (Stretch& s : inflight) {
            try {
                s.list.wait();
            } catch (...) {
            }
        }
        throw;
    }
}

}  // namespace open_diffusion::flex
