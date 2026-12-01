#pragma once

#include <Cellerator/io/source.hh>

namespace cellerator::io::detail {

struct Provider {
    void (*close_file)(void *) noexcept;
    Status (*open_worker)(void *, WorkerOptions, void **, Source *) noexcept;
    void (*close_worker)(void *) noexcept;
};

struct File {
    void *state = nullptr;
    const Provider *ops = nullptr;
    MatrixInfo info{};
};

Status open_anndata(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status open_rds(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status open_matrix_market(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status open_mex(const char *directory, OpenOptions, uint64_t generation, File *) noexcept;
Status open_csh5(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status open_part(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status open_manifest(const char *path, OpenOptions, uint64_t generation, File *) noexcept;
Status build_matrix_market_index(const char *path, const char *index_path, IndexOptions, ReadCounters *) noexcept;

} // namespace cellerator::io::detail
