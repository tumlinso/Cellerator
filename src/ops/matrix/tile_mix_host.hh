#pragma once

#include <Cellerator/memory/domain.hh>
#include <stddef.h>
#include <stdint.h>

namespace cellerator::ops::matrix::tile_mix_host {

template<class T>
bool valid_span(const T *p, size_t n, size_t alignment = alignof(T)) noexcept {
    const auto begin = reinterpret_cast<uintptr_t>(p);
    return !n || (begin && begin%alignment == 0 && n <= (UINTPTR_MAX - begin)/sizeof(T));
}

template<template<class> class View, class T>
bool device_prefix(View<T> view, size_t n, int device, size_t alignment = alignof(T)) noexcept {
    return view.count >= n && (!n || (view.where.kind == memory::domain::device
        && view.where.device_ordinal == device && valid_span(view.data, n, alignment)));
}

template<template<class> class View, class T>
bool device_view(View<T> view, int device, size_t need = 0, size_t alignment = alignof(T)) noexcept {
    return view.count >= need && device_prefix(view, view.count, device, alignment);
}

struct ByteRange { uintptr_t begin, end; };

// The caller validates the same element span before constructing its range.
template<class T>
ByteRange bytes(const T *p, size_t n) noexcept {
    const auto begin = reinterpret_cast<uintptr_t>(p);
    return {begin, begin + n*sizeof(T)};
}

template<class View>
ByteRange bytes(View view) noexcept { return bytes(view.data, view.count); }

inline bool overlaps(ByteRange a, ByteRange b) noexcept {
    return a.begin != a.end && b.begin != b.end && a.begin < b.end && b.begin < a.end;
}

template<size_t W, size_t R>
bool disjoint(const ByteRange (&writes)[W], const ByteRange (&reads)[R]) noexcept {
    for (size_t i = 0; i < W; ++i) {
        for (size_t j = 0; j < i; ++j) if (overlaps(writes[i], writes[j])) return false;
        for (size_t j = 0; j < R; ++j) if (overlaps(writes[i], reads[j])) return false;
    }
    return true;
}

} // namespace cellerator::ops::matrix::tile_mix_host
