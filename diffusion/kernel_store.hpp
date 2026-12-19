// A kernel set's files, by name, from a folder or the archive built into the library: the manifests, ELFs, schedules
// and LoRA map of one model family. They come from a folder (a kernels path named by the caller, or open_kernels\ beside
// the model) or from the archive built into StrixFlow.dll (pack-kernels.ps1: one RCDATA resource, a zip with a folder
// per family, unpacked an entry at a time on use; the ELFs are LZMS buffers in it, the rest is deflated). A model's own files are model_files.hpp's.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace open_diffusion {

class KernelStore {
public:
    virtual ~KernelStore() = default;

    virtual bool exists(const std::string& name) const = 0;
    // The file's bytes; throws when it is missing or cannot be read (an archive entry also when its CRC is wrong).
    virtual std::vector<char> bytes(const std::string& name) const = 0;
    // Where the set comes from, for messages: the folder, or "<family> in StrixFlow.dll".
    virtual std::string describe() const = 0;

    nlohmann::json json(const std::string& name) const;
};

// The kernel set in a folder (it need not exist: every file is then missing).
std::shared_ptr<const KernelStore> folder_kernels(const std::filesystem::path& dir);

// The family's kernel set in the library, or null with *why, said of the library ("it holds no kernel set for ...").
std::shared_ptr<const KernelStore> embedded_kernels(const std::string& family, std::string* why);

}  // namespace open_diffusion
