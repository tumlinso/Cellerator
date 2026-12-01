#include "providers.hh"
#include <stdio.h>

namespace cellerator::io::detail {
Status open_anndata_autoload(const char *, OpenOptions, uint64_t, size_t, File *) noexcept;
}

namespace cellerator::io::autoload {
namespace {

bool ann_metadata(const char *path, const char *key) noexcept {
    char name[4096];
    const int n = snprintf(name, sizeof(name), "%s/%s", path, key);
    struct stat st{};
    return n >= 0 && size_t(n) < sizeof(name) && stat(name, &st) == 0 && S_ISREG(st.st_mode);
}

bool matches(const char *path, OpenOptions options) noexcept {
    if (options.format == Format::anndata) return true;
    if (options.format != Format::automatic || !path) return false;
    if (path_suffix(path, ".h5ad") || path_suffix(path, ".zarr")) return true;
    struct stat st{};
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode) &&
        (ann_metadata(path, ".zgroup") || ann_metadata(path, "zarr.json"));
}

Status open(const char *path, OpenOptions options, const char *, size_t scratch_bytes,
            uint64_t generation, void **owner, Source *source) noexcept {
    if (!path || !owner || !source || !scratch_bytes) return Status::invalid_argument;
    FileWorker *state;
    try { state = new FileWorker; }
    catch (...) { return Status::capacity; }
    Status result = detail::open_anndata_autoload(path, options, generation, scratch_bytes, &state->file);
    if (result == Status::ok)
        result = state->file.ops->open_worker(state->file.state, {scratch_bytes}, &state->worker, source);
    if (result == Status::ok) *owner = state;
    else delete state;
    return result;
}

const Provider provider{.matches=matches, .open=open, .close=FileWorker::close, .format=Format::anndata};

} // namespace

const Provider &anndata_provider() noexcept { return provider; }

} // namespace cellerator::io::autoload
