module;

#include "provider.hh"
#include <Cellerator/io/buffers.hh>

module cellerator.io;

namespace cellerator::io {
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
