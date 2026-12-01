#include "providers.hh"
#include "native_provider.hh"
#include "../native/collection.hh"
#include "../native/csh5.hh"
#include "../native/parts.hh"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace cellerator::io::detail {
namespace {

bool collection_manifest(const char *path, char *out, size_t capacity) noexcept {
    if (!path) return false;
    struct stat input{}, manifest{};
    if (stat(path, &input) != 0 || !S_ISDIR(input.st_mode)) return false;
    const int n = snprintf(out, capacity, "%s/collection.csbundle", path);
    return n >= 0 && size_t(n) < capacity && stat(out, &manifest) == 0 && S_ISREG(manifest.st_mode);
}

} // namespace

bool matches_native(const char *path) noexcept {
    char manifest[4096];
    return autoload::path_suffix(path, ".cspack") || autoload::path_suffix(path, ".csbundle") ||
        autoload::path_suffix(path, ".csh5") || collection_manifest(path, manifest, sizeof(manifest));
}

Status resolve_native(const char *path, char *out, size_t capacity) noexcept {
    if (!path || !*path || !out) return Status::invalid_argument;
    char manifest[4096];
    if (collection_manifest(path, manifest, sizeof(manifest))) path = manifest;
    char *absolute = realpath(path, nullptr);
    if (!absolute) return Status::io_error;
    const size_t bytes = __builtin_strlen(absolute) + 1;
    if (bytes <= capacity) __builtin_memcpy(out, absolute, bytes);
    free(absolute);
    return bytes <= capacity ? Status::ok : Status::capacity;
}

NativeFile native_file(const char *path) noexcept {
    using autoload::path_suffix;
    if (path_suffix(path, ".cspack")) return NativeFile::part;
    if (path_suffix(path, ".csbundle")) return NativeFile::manifest;
    if (path_suffix(path, ".csh5")) return NativeFile::archive;

    const int fd = ::open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return NativeFile::archive;
    char word[8];
    const bool pack = native::detail::read_exact(fd, word, sizeof(word), 0) &&
        !__builtin_memcmp(word, "CSPACK01", sizeof(word));
    const bool manifest = !pack && native::detail::has_manifest_magic(fd);
    (void)::close(fd);
    return pack ? NativeFile::part : manifest ? NativeFile::manifest : NativeFile::archive;
}

Status open_native_file(const char *path, NativeFile kind, OpenOptions options,
                        uint64_t generation, File *out) noexcept {
    const auto opener = kind == NativeFile::part ? open_part :
        kind == NativeFile::manifest ? open_manifest : open_csh5;
    return opener(path, options, generation, out);
}

} // namespace cellerator::io::detail

namespace cellerator::io::autoload {
namespace {

struct NativeWorker {
    FileWorker file;
    bool archive = false, stopping = false;
};

bool matches(const char *path, OpenOptions options) noexcept {
    return options.format == Format::native ||
        (options.format == Format::automatic && detail::matches_native(path));
}

Status open_resolved(NativeSession *session, const char *path, OpenOptions options, size_t scratch_bytes,
                     uint64_t generation, void **owner, Source *source) noexcept {
    if (!path || !owner || !source || !scratch_bytes) return Status::invalid_argument;
    NativeWorker *state;
    try { state = new NativeWorker; }
    catch (...) { return Status::capacity; }
    const auto kind = detail::native_file(path);
    state->archive = kind == detail::NativeFile::archive;
    auto &file = state->file.file;
    Status result = session && kind == detail::NativeFile::manifest
        ? detail::open_bundle_selection(session, path, options, generation, &file)
        : detail::open_native_file(path, kind, options, generation, &file);
    if (result == Status::ok)
        result = file.ops->open_worker(file.state, {scratch_bytes}, &state->file.worker, source);
    if (result == Status::ok) *owner = state;
    else delete state;
    return result;
}

Status open(const char *path, OpenOptions options, const char *, size_t scratch_bytes,
            uint64_t generation, void **owner, Source *source) noexcept {
    return open_resolved(nullptr, path, options, scratch_bytes, generation, owner, source);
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

const Provider provider{.matches=matches, .open=open, .advance=advance, .close=close, .resolve=detail::resolve_native,
                        .stop=stop, .format=Format::native};

} // namespace

const Provider &native_provider() noexcept { return provider; }

Status open_native_session(NativeSession **out, size_t max_inputs, size_t byte_budget) noexcept {
    return detail::open_bundle_set(out, max_inputs, byte_budget);
}

void close_native_session(NativeSession *session) noexcept { detail::close_bundle_set(session); }

size_t native_session_bytes(const NativeSession *session) noexcept { return detail::bundle_set_bytes(session); }

bool native_manifest_path(const char *canonical) noexcept {
    return detail::native_file(canonical) == detail::NativeFile::manifest;
}

Status native_session_open(NativeSession *session, const char *resolved, OpenOptions options,
                           size_t scratch, uint64_t generation, void **owner, Source *out) noexcept {
    return open_resolved(session, resolved, options, scratch, generation, owner, out);
}

const AxisTable *native_session_axis(void *owner, Axis axis) noexcept {
    const auto *worker = static_cast<const NativeWorker *>(owner);
    return worker && !worker->archive ? detail::bundle_axis(worker->file.file.state, axis) : nullptr;
}

} // namespace cellerator::io::autoload
