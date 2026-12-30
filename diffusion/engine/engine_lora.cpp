// Diffusion engine: set_loras. See engine_impl.hpp.
#include "engine_impl.hpp"
#include "lora.hpp"

namespace open_diffusion {

int Engine::set_loras(const std::vector<std::pair<std::string, float>>& files, int* skipped) {
    return impl_->set_loras(files, skipped);
}

int Engine::Impl::set_loras(const std::vector<std::pair<std::string, float>>& files, int* skipped) {
    Impl& m = *this;
    const std::string prefix = "w:";
    if (m.weights.empty()) {
        // released in low memory mode: read from the file again, without any LoRA
        m.load_weights();
        m.lora_weights.clear();
    }
    // where a module is in the packed weights: the kernel set's map (it follows the planner), else the model's own
    if (!m.lora_map) {
        if (m.kernel_set->exists("lora_map.json")) {
            const std::vector<char> text = m.kernel_set->bytes("lora_map.json");
            m.lora_map = std::make_unique<lora::Map>(
                lora::Map::parse(std::string(text.begin(), text.end()), m.kernel_set->describe() + ": lora_map.json"));
        } else {
            if (!m.files->exists("lora_map.json")) throw std::runtime_error("the model takes no LoRA (no lora_map.json)");
            const std::vector<char> text = m.file_bytes("lora_map.json");
            m.lora_map = std::make_unique<lora::Map>(
                lora::Map::parse(std::string(text.begin(), text.end()), (m.files->dir() / "lora_map.json").string()));
        }
    }
    // every file is read and checked before a weight changes: a file that cannot be read leaves the model as it was
    std::vector<lora::Delta> all;
    lora::Skipped skips;
    // the AdaLN a model computes here from its host tensors takes a LoRA too
    const std::map<std::string, std::string> host_names =
        m.bundle.contains("host") ? lora::host_index(m.bundle.at("host")) : std::map<std::string, std::string>();
    for (const auto& [file, strength] : files) {
        if (strength == 0.f) continue;
        auto ds = lora::deltas(std::make_shared<const lora::File>(file), strength, *m.lora_map, &skips,
                               host_names.empty() ? nullptr : &host_names);
        for (auto& d : ds) all.push_back(std::move(d));
    }
    int unplaced = skips.total();
    std::map<std::string, std::vector<const lora::Delta*>> by_weight, by_host;
    int merged = 0;
    // a pair's tensors have the sizes of its header (the other kinds are read when they are merged)
    auto sized = [](const lora::Delta& d) {
        return d.kind != lora::Kind::pair || (d.up->size() == static_cast<size_t>(d.out) * d.rank &&
                                              d.down->size() == static_cast<size_t>(d.rank) * d.in);
    };
    // an edit's own weights (transformer_edit.bin) are in the map too: loaded now, so a LoRA reaches them before the first edit
    if (m.has_edit_configs()) m.load_edit();
    for (const auto& d : all) {
        if (d.weight.rfind("host:", 0) == 0) {
            const std::string name = d.weight.substr(5);
            const auto& shape = m.bundle.at("host").at(name).at("shape");
            if (shape.empty() || shape.size() > 2 || shape[0].get<int>() != d.out ||
                (shape.size() == 2 ? shape[1].get<int>() : 1) != d.in || !sized(d)) {
                ++unplaced;
                continue;
            }
            by_host[name].push_back(&d);
            ++merged;
            continue;
        }
        auto w = m.weights.find(prefix + d.weight);
        const size_t bytes = w == m.weights.end() ? 0 : w->second.bytes;
        // K inputs x N outputs at 9 bytes for 8 values
        if (bytes == 0 || bytes != static_cast<size_t>(d.place->K) * d.place->N / 8 * 9 || !sized(d)) {
            ++unplaced;
            continue;
        }
        by_weight[d.weight].push_back(&d);
        ++merged;
    }
    // every tensor the merge reads can be read (the other kinds' are read when they are merged)
    for (const auto& [name, list] : by_weight)
        for (const lora::Delta* d : list) lora::check(*d);
    for (const auto& [name, list] : by_host)
        for (const lora::Delta* d : list) lora::check(*d);
    if (skipped) *skipped = unplaced;

    // a weight as the model has it (the packed weights files, or an edit's own)
    auto restore = [&](const std::string& name) {
        Impl::Buf& b = m.weights.at(prefix + name);
        const json& table = m.bundle.at("weights").contains(prefix + name) ? m.bundle : m.bundle.at("edit");
        const json& entry = table.at("weights").at(prefix + name);
        cpu_text::read_file(m.weight_file(table, entry), entry.at("offset").get<uint64_t>(), b.bytes,
                            b.bo.map<char*>(), 4);
    };
    const bool host_changes = !m.lora_host.empty() || !by_host.empty();
    auto open_host = [&] {
        const fs::path hpath = m.files->path(m.bundle.at("host_file").get<std::string>());
        std::ifstream hf(hpath, std::ios::binary);
        if (!hf) throw std::runtime_error("cannot open " + hpath.string());
        return hf;
    };
    std::set<std::string> touched = m.lora_weights, touched_host = m.lora_host;
    for (const auto& [name, list] : by_weight) touched.insert(name);
    for (const auto& [name, list] : by_host) touched_host.insert(name);
    try {
        // the weights of the last call as the model has them, then this call's deltas
        for (const std::string& name : m.lora_weights) restore(name);
        m.lora_weights.clear();
        for (auto& [name, list] : by_weight) {
            Impl::Buf& b = m.weights.at(prefix + name);
            lora::apply(b.bo.map<uint8_t*>(), list[0]->place->K, list[0]->place->N, list);
            m.lora_weights.insert(name);
        }
        for (const std::string& name : touched) m.weights.at(prefix + name).bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        // the host tensors as the model has them, then the LoRAs' deltas; the AdaLN parameters are made again
        if (host_changes) {
            std::ifstream hf = open_host();
            for (const std::string& name : m.lora_host) m.read_host(hf, name);
            m.lora_host.clear();
            for (auto& [name, list] : by_host) {
                const size_t off = m.host_index.at(name).at("offset").get<size_t>();
                const auto& shape = m.bundle.at("host").at(name).at("shape");
                const size_t out = shape.at(0).get<size_t>(), in = shape.size() == 2 ? shape.at(1).get<size_t>() : 1;
                if (!in_range(off, checked_mul(checked_mul(out, in, name), 4, name), m.host_tensors.size()))
                    throw std::runtime_error("host tensor " + name + " is outside the host tensors");
                lora::apply_host(reinterpret_cast<float*>(m.host_tensors.data() + off), out, in, list);
                m.lora_host.insert(name);
            }
            for (auto& [key, r] : m.res) r->sig_tokens = 0;   // set_steps makes the modulation again
        }
    } catch (...) {
        // a merge that failed partway (memory, a read): the model as it was without any LoRA, never part merged
        for (const std::string& name : touched) {
            restore(name);
            m.weights.at(prefix + name).bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        if (host_changes) {
            std::ifstream hf = open_host();
            for (const std::string& name : touched_host) m.read_host(hf, name);
            for (auto& [key, r] : m.res) r->sig_tokens = 0;
        }
        m.lora_weights.clear();
        m.lora_host.clear();
        m.lora_files.clear();
        ++m.weights_version;
        throw;
    }
    m.lora_files = files;
    ++m.weights_version;
    return merged;
}

}  // namespace open_diffusion
