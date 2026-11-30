#include "coordinate.hh"

#include <errno.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::matrix_market {
namespace {

static_assert(sizeof(off_t) >= sizeof(int64_t));
static_assert(sizeof(double) == sizeof(uint64_t));

bool space(char c) noexcept { return c == ' ' || c == '\t' || c == '\v' || c == '\f' || c == '\r'; }
bool digit(char c) noexcept { return c >= '0' && c <= '9'; }

// Following the former CellShard coordinate reader's in-place tokenization.
size_t words(char *p, char **fields, size_t capacity) noexcept {
    size_t count = 0;
    while (space(*p)) ++p;
    while (*p) {
        if (count == capacity) return count + 1;
        fields[count++] = p;
        while (*p && !space(*p)) ++p;
        if (*p) *p++ = 0;
        while (space(*p)) ++p;
    }
    return count;
}

bool matches(const char *a, const char *b) noexcept {
    while (*a && *b) {
        const char c = *a++;
        if ((c >= 'A' && c <= 'Z' ? char(c+('a'-'A')) : c) != *b++) return false;
    }
    return !*a && !*b;
}

bool parse_unsigned(const char *p, uint64_t *value) noexcept {
    if (*p == '+') ++p;
    if (!digit(*p)) return false;
    uint64_t n = 0;
    while (digit(*p)) {
        const unsigned d = unsigned(*p++ - '0');
        if (n > (UINT64_MAX-d)/10) return false;
        n = 10*n + d;
    }
    if (*p) return false;
    *value = n;
    return true;
}

bool parse_signed(const char *p, uint64_t *value_bits) noexcept {
    const bool negative = *p == '-';
    if (negative && !digit(*++p)) return false;
    uint64_t n;
    if (!parse_unsigned(p, &n) || n > uint64_t(INT64_MAX) + unsigned(negative)) return false;
    *value_bits = negative ? 0-n : n;
    return true;
}

bool parse_real(char *text, locale_t locale, uint64_t *value_bits) noexcept {
    char *p = text;
    if (*p == '-' || *p == '+') ++p;
    const char *start = p;
    while (digit(*p)) ++p;
    bool have_digit = p != start;
    if (*p == '.') {
        start = ++p;
        while (digit(*p)) ++p;
        have_digit |= p != start;
    }
    if (!have_digit) return false;
    if (*p == 'e' || *p == 'E' || *p == 'd' || *p == 'D') {
        *p++ = 'e';
        if (*p == '-' || *p == '+') ++p;
        if (!digit(*p)) return false;
        while (digit(*p)) ++p;
    }
    if (*p || !locale) return false;
    char *end;
    errno = 0;
    const double value = strtod_l(text, &end, locale);
    if (*end || !__builtin_isfinite(value) || (errno == ERANGE && value == 0.0)) return false;
    *value_bits = __builtin_bit_cast(uint64_t, value);
    return true;
}

Status data_line(Text &text, Line *line) noexcept {
    Status st;
    while ((st = text.next(line)) == Status::ok) {
        const char *p = line->data;
        while (space(*p)) ++p;
        if (*p && *p != '%') break;
    }
    return st;
}

} // namespace

bool file_stamp(int fd, Stamp *out) noexcept {
    struct stat s{};
    if (::fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 0) return false;
    *out = {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
            uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec),
            uint64_t(s.st_ctim.tv_sec), uint64_t(s.st_ctim.tv_nsec)};
    return true;
}

bool same_stamp(const Stamp &a, const Stamp &b) noexcept {
    return a.device == b.device && a.inode == b.inode && a.bytes == b.bytes &&
           a.modified_s == b.modified_s && a.modified_ns == b.modified_ns &&
           a.changed_s == b.changed_s && a.changed_ns == b.changed_ns;
}

Status identify(int fd, Stamp *stamp, bool *gzip) noexcept {
    if (!file_stamp(fd, stamp)) return Status::io_error;
    unsigned char signature[2]{};
    ssize_t count;
    do { count = pread(fd, signature, sizeof(signature), 0); } while (count < 0 && errno == EINTR);
    if (count < 0) return Status::io_error;
    *gzip = count == 2 && signature[0] == 0x1f && signature[1] == 0x8b;
    return Status::ok;
}

bool ignore_checkpoint(void *, const GzipCheckpoint &) noexcept { return true; }

bool NumericLocale::prepare(ScalarType type) noexcept {
    if (type == ScalarType::f64 && !value) value = newlocale(LC_NUMERIC_MASK, "C", nullptr);
    return type != ScalarType::f64 || value;
}

Status read_header(Text &text, Axis axis, Header *header) noexcept {
    if (axis != Axis::row && axis != Axis::column) return Status::invalid_argument;
    Line line;
    auto st = text.next(&line);
    if (st != Status::ok) return st == Status::end ? Status::invalid_data : st;
    char *begin = line.data;
    if (line.bytes >= 3 && __builtin_memcmp(begin, "\xef\xbb\xbf", 3) == 0) begin += 3;
    char *parts[5];
    if (words(begin, parts, 5) != 5 || !matches(parts[0], "%%matrixmarket") || !matches(parts[1], "matrix"))
        return Status::invalid_data;
    if (!matches(parts[2], "coordinate") || !matches(parts[4], "general")) return Status::unsupported;
    const ScalarType value = matches(parts[3], "integer") ? ScalarType::i64 :
                             matches(parts[3], "real") ? ScalarType::f64 :
                             matches(parts[3], "pattern") ? ScalarType::u8 : ScalarType::invalid;
    if (value == ScalarType::invalid) return Status::unsupported;

    st = data_line(text, &line);
    if (st != Status::ok) return st == Status::end ? Status::invalid_data : st;
    uint64_t rows, columns, entries;
    if (words(line.data, parts, 3) != 3 || !parse_unsigned(parts[0], &rows) ||
        !parse_unsigned(parts[1], &columns) || !parse_unsigned(parts[2], &entries) ||
        rows > INT64_MAX || columns > INT64_MAX || entries > INT64_MAX ||
        ((!rows || !columns) && entries)) return Status::invalid_data;
    *header = {rows, columns, entries, axis, value};
    return Status::ok;
}

Status next_entry(Text &text, const Header &h, locale_t locale, Entry *out) noexcept {
    Line line;
    const auto st = data_line(text, &line);
    if (st != Status::ok) return st;
    char *parts[3];
    uint64_t row, column, bits = 1;
    if (words(line.data, parts, 3) != (h.value == ScalarType::u8 ? 2 : 3) ||
        !parse_unsigned(parts[0], &row) || !parse_unsigned(parts[1], &column) ||
        !row || row > h.rows || !column || column > h.columns) return Status::invalid_data;
    if (h.value == ScalarType::i64 && !parse_signed(parts[2], &bits)) return Status::invalid_data;
    if (h.value == ScalarType::f64 && !parse_real(parts[2], locale, &bits)) return Status::invalid_data;
    const bool columns = h.axis == Axis::column;
    *out = {columns ? column-1 : row-1, columns ? row-1 : column-1, bits, line.offset};
    return Status::ok;
}

} // namespace cellerator::io::matrix_market
