#pragma once

#include <stddef.h>
#include <stdint.h>

namespace cellerator::ops::matrix {

enum class HostMatrixCode : uint8_t {
    ok, invalid_argument, insufficient_capacity, invalid_value, invalid_structure, unsupported_type
};

struct HostMatrixStatus {
    HostMatrixCode code = HostMatrixCode::ok;
    size_t index = 0, required = 0;
    explicit operator bool() const { return code == HostMatrixCode::ok; }
};

} // namespace cellerator::ops::matrix
