#include "providers.hh"
#include "../native/bundle.hh"
#include "../native/csh5.hh"
#include <stdio.h>
#include <stdlib.h>

namespace cellerator::io::autoload {
namespace {

struct NativeWorker {
    FileWorker file;
    bool archive = false, stopping = false;
};

bool collection_manifest(const char *path, char *out, size_t capacity) noexcept {
    if (!path) return false;
    struct stat input{}, manifest{};
    if (stat(path, &input) != 0 || !S_ISDIR(input.st_mode)) return false;
    const int n = snprintf(out, capacity, "%s/collection.csbundle", path);
    return n >= 0 && size_t(n) < capacity && stat(out, &manifest) == 0 && S_ISREG(manifest.st_mode);
}

bool matches(const char *path, OpenOptions options) noexcept {
    char manifest[4096];
    return options.format == Format::native ||
        (options.format == Format::automatic &&
         (path_suffix(path, ".cspack") || path_suffix(path, ".csbundle") || path_suffix(path, ".csh5") ||
          collection_manifest(path, manifest, sizeof(manifest))));
}

Status resolve(const char *path, char *out, size_t capacity) noexcept {
    if (!path || !out) return Status::invalid_argument;
    char manifest[4096];
    if (collection_manifest(path, manifest, sizeof(manifest))) path = manifest;
    char *absolute = realpath(path, nullptr);
    if (!absolute) return Status::io_error;
    const size_t bytes = __builtin_strlen(absolute) + 1;
    if (bytes <= capacity) __builtin_memcpy(out, absolute, bytes);
    free(absolute);
    return bytes <= capacity ? Status::ok : Status::capacity;
}

Status open(const char *path, OpenOptions options, const char *, size_t scratch_bytes,
            uint64_t generation, void **owner, Source *source) noexcept {
    if (!path || !owner || !source || !scratch_bytes) return Status::invalid_argument;
    NativeWorker *state;
    try { state = new NativeWorker; }
    catch (...) { return Status::capacity; }
    char manifest[4096];
    if (collection_manifest(path, manifest, sizeof(manifest))) path = manifest;
    state->archive = path_suffix(path, ".csh5");
    const auto opener = state->archive ? detail::open_csh5 :
        path_suffix(path, ".cspack") ? detail::open_part : detail::open_manifest;
    auto &file = state->file.file;
    Status result = opener(path, options, generation, &file);
    if (result == Status::ok)
        result = file.ops->open_worker(file.state, {scratch_bytes}, &state->file.worker, source);
    if (result == Status::ok) *owner = state;
    else delete state;
    return result;
}

Status advance(void *owner) noexcept {
    auto &state = *static_cast<NativeWorker *>(owner);
    const auto verify = state.archive ? detail::verify_csh5 : detail::verify_bundle;
    return verify(state.file.file.state, state.file.worker, &state.stopping);
}

void stop(void *owner) noexcept {
    if (owner) __atomic_store_n(&static_cast<NativeWorker *>(owner)->stopping, true, __ATOMIC_RELEASE);
}

void close(void *owner) noexcept { delete static_cast<NativeWorker *>(owner); }

const Provider provider{.matches=matches, .open=open, .advance=advance, .close=close, .resolve=resolve,
                        .stop=stop, .format=Format::native};

} // namespace

const Provider &native_provider() noexcept { return provider; }

} // namespace cellerator::io::autoload
