#pragma once

#include <stdint.h>

namespace cellerator::knowledge::perturbation::detail {

template<class Entry, class Less>
void sift(Entry* entries, uint32_t root, uint32_t count, Less less) noexcept {
    const Entry value = entries[root];
    while (root < count / 2) {
        uint32_t child = 2 * root + 1;
        if (child + 1 < count && less(entries[child], entries[child + 1])) ++child;
        if (!less(value, entries[child])) break;
        entries[root] = entries[child];
        root = child;
    }
    entries[root] = value;
}

template<class Entry, class Less>
void sort(Entry* entries, uint32_t count, Less less) noexcept {
    for (uint32_t i = count / 2; i; --i) sift(entries, i - 1, count, less);
    for (uint32_t end = count; end > 1;) {
        const Entry last = entries[--end];
        entries[end] = entries[0];
        entries[0] = last;
        sift(entries, 0, end, less);
    }
}

} // namespace cellerator::knowledge::perturbation::detail
