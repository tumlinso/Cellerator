#pragma once

#include <Cellerator/tensor/torch_batches.hh>

namespace cellerator::tensor::detail {

// Linked in test builds only. The observer runs outside the submission lock
// after the worker reserves the pageable copy's source and scratch storage.
struct SellBatchTestAccess {
    static void before_host_copy(SellBatches &batches, void (*observer)(void *), void *context);
};

} // namespace cellerator::tensor::detail
