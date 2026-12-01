#pragma once

#include "../provider.hh"
#include <Cellerator/io/autoload_providers.hh>
#include <stdio.h>
#include <sys/stat.h>

namespace cellerator::io::autoload {

inline char lower_ascii(char c) noexcept {
    return 'A' <= c && c <= 'Z' ? char(c - 'A' + 'a') : c;
}

inline bool path_suffix(const char *path, const char *suffix) noexcept {
    if (!path) return false;
    const size_t n = __builtin_strlen(path), m = __builtin_strlen(suffix);
    if (n < m) return false;
    path += n - m;
    for (; *suffix; ++suffix, ++path)
        if (lower_ascii(*path) != *suffix) return false;
    return true;
}

inline bool zarr_directory(const char *path) noexcept {
    struct stat value{};
    if (stat(path,&value) || !S_ISDIR(value.st_mode)) return false;
    const char *markers[]{".zgroup","zarr.json"};
    for (const char *marker : markers) {
        char name[4096];
        const int n = snprintf(name,sizeof(name),"%s/%s",path,marker);
        if (n >= 0 && size_t(n) < sizeof(name) && !stat(name,&value) && S_ISREG(value.st_mode)) return true;
    }
    return false;
}

struct FileWorker {
    io::detail::File file{};
    void *worker = nullptr;

    ~FileWorker() noexcept {
        if (worker) file.ops->close_worker(worker);
        if (file.state) file.ops->close_file(file.state);
    }

    static void close(void *state) noexcept { delete static_cast<FileWorker *>(state); }
};

} // namespace cellerator::io::autoload
