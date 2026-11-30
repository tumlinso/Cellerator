module;

#include "provider.hh"
#include <Cellerator/io/buffers.hh>

module cellerator.io;

namespace cellerator::io {
namespace {

uint64_t last_generation = 0;

uint64_t next_generation() noexcept {
    uint64_t current = __atomic_load_n(&last_generation, __ATOMIC_RELAXED);
    while (current != UINT64_MAX) {
        if (__atomic_compare_exchange_n(&last_generation, &current, current + 1, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return current + 1;
    }
    return 0;
}

char lower_ascii(char ch) noexcept {
    return ch >= 'A' && ch <= 'Z' ? char(ch + ('a' - 'A')) : ch;
}

bool has_suffix(const char *path, const char *ending) noexcept {
    const auto path_size = __builtin_strlen(path), end_size = __builtin_strlen(ending);
    if (path_size < end_size) return false;
    path += path_size - end_size;
    for (; *ending; ++path, ++ending)
        if (lower_ascii(*path) != *ending) return false;
    return true;
}

Format file_format(const char *path) noexcept {
    if (has_suffix(path, ".h5ad") || has_suffix(path, ".zarr")) return Format::anndata;
    if (has_suffix(path, ".rds")) return Format::rds;
    if (has_suffix(path, ".mtx") || has_suffix(path, ".mtx.gz")) return Format::matrix_market;
    return Format::automatic;
}

} // namespace

Matrix::~Matrix() noexcept { close(); }

void Matrix::close() noexcept {
    if (ops_) ops_->close_file(file_);
    file_ = nullptr;
    ops_ = nullptr;
    info_ = {};
}

void Matrix::replace(detail::File file) noexcept {
    close();
    file_ = file.state;
    ops_ = file.ops;
    info_ = file.info;
}

Status open_matrix(const char *path, OpenOptions options, Matrix *out) noexcept {
    if (!path || !*path || !out) return Status::invalid_argument;
    if (options.format == Format::automatic) options.format = file_format(path);
    [[maybe_unused]] const uint64_t generation = next_generation();
    if (!generation) return Status::capacity;
    detail::File file;
    Status status = Status::unsupported;
    switch (options.format) {
#if CELLERATOR_IO_ANNDATA
    case Format::anndata: status = detail::open_anndata(path, options, generation, &file); break;
#endif
#if CELLERATOR_IO_RDS
    case Format::rds: status = detail::open_rds(path, options, generation, &file); break;
#endif
#if CELLERATOR_IO_MATRIX_MARKET
    case Format::matrix_market: status = detail::open_matrix_market(path, options, generation, &file); break;
#endif
    default: break;
    }
    if (status == Status::ok) out->replace(file);
    return status;
}

Status open_mex(const char *directory, OpenOptions options, Matrix *out) noexcept {
    if (!directory || !*directory || !out ||
        (options.format != Format::automatic && options.format != Format::matrix_market))
        return Status::invalid_argument;
#if CELLERATOR_IO_MATRIX_MARKET
    const uint64_t generation = next_generation();
    if (!generation) return Status::capacity;
    detail::File file;
    const auto status = detail::open_mex(directory, options, generation, &file);
    if (status == Status::ok) out->replace(file);
    return status;
#else
    return Status::unsupported;
#endif
}

Status build_matrix_market_index(const char *path, const char *index_path, IndexOptions options,
                                 ReadCounters *counters) noexcept {
    if (counters) *counters = {};
    if (!path || !*path || !index_path || !*index_path) return Status::invalid_argument;
#if CELLERATOR_IO_MATRIX_MARKET
    return detail::build_matrix_market_index(path, index_path, options, counters);
#else
    (void)options;
    return Status::unsupported;
#endif
}

ReadContext::~ReadContext() noexcept { close(); }

Status ReadContext::prepare(const Matrix &matrix, WorkerOptions options) noexcept {
    if (!matrix.ops_) return Status::invalid_argument;
    if (matrix_ == &matrix && source_.info.generation == matrix.info_.generation &&
        options.scratch_bytes >= source_.capabilities.retained_scratch_bytes &&
        options.scratch_bytes <= capacity_.scratch_bytes && options.group_entries <= capacity_.group_entries)
        return Status::ok;

    void *worker = nullptr;
    Source source;
    const auto status = matrix.ops_->open_worker(matrix.file_, options, &worker, &source);
    if (status != Status::ok) return status;
    close();
    matrix_ = &matrix;
    ops_ = matrix.ops_;
    worker_ = worker;
    capacity_ = options;
    source_ = source;
    return Status::ok;
}

void ReadContext::close() noexcept {
    if (ops_) ops_->close_worker(worker_);
    matrix_ = nullptr;
    ops_ = nullptr;
    worker_ = nullptr;
    capacity_ = {};
    source_ = {};
}

} // namespace cellerator::io
