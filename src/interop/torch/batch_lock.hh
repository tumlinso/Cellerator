#pragma once

#include <c10/util/Exception.h>
#include <pthread.h>

namespace cellerator::tensor::detail {

class BatchLock final {
public:
    explicit BatchLock(pthread_mutex_t &mutex) : mutex_(mutex) {
        TORCH_CHECK(pthread_mutex_lock(&mutex_) == 0, "SELL batch mutex lock failed");
    }
    ~BatchLock() { if (owned_) pthread_mutex_unlock(&mutex_); }
    BatchLock(const BatchLock &) = delete;
    BatchLock &operator=(const BatchLock &) = delete;

    void handoff() noexcept { owned_ = false; }

private:
    pthread_mutex_t &mutex_;
    bool owned_ = true;
};

} // namespace cellerator::tensor::detail
