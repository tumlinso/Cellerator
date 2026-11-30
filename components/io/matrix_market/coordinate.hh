#pragma once

#include "text.hh"

#include <locale.h>

namespace cellerator::io::matrix_market {

struct Stamp {
    uint64_t device, inode, bytes, modified_s, modified_ns, changed_s, changed_ns;
};

bool file_stamp(int fd, Stamp *) noexcept;
bool same_stamp(const Stamp &, const Stamp &) noexcept;
Status identify(int fd, Stamp *, bool *gzip) noexcept;
bool ignore_checkpoint(void *, const GzipCheckpoint &) noexcept;

struct Header {
    uint64_t rows, columns, entries;
    Axis axis;
    ScalarType value;
};

constexpr uint64_t major_count(const Header &h) noexcept {
    return h.axis == Axis::row ? h.rows : h.columns;
}

constexpr uint64_t minor_count(const Header &h) noexcept {
    return h.axis == Axis::row ? h.columns : h.rows;
}

struct Entry {
    uint64_t major, minor, value_bits, offset;
};

struct NumericLocale {
    locale_t value = nullptr;
    NumericLocale() noexcept = default;
    NumericLocale(const NumericLocale&) = delete;
    NumericLocale& operator=(const NumericLocale&) = delete;
    ~NumericLocale() noexcept { if (value) freelocale(value); }
    bool prepare(ScalarType type) noexcept;
};

Status read_header(Text &, Axis, Header *) noexcept;
Status next_entry(Text &, const Header &, locale_t, Entry *) noexcept;

} // namespace cellerator::io::matrix_market
