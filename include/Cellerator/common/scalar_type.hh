#pragma once

#include <stddef.h>
#include <stdint.h>

namespace cellerator::numeric {

enum class ScalarType : uint8_t {
    invalid, boolean, i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64
};

constexpr size_t scalar_bytes(ScalarType type) noexcept {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::i8:
    case ScalarType::u8: return 1;
    case ScalarType::i16:
    case ScalarType::u16:
    case ScalarType::f16: return 2;
    case ScalarType::i32:
    case ScalarType::u32:
    case ScalarType::f32: return 4;
    case ScalarType::i64:
    case ScalarType::u64:
    case ScalarType::f64: return 8;
    case ScalarType::invalid: return 0;
    }
    return 0;
}

} // namespace cellerator::numeric
