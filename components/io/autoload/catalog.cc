#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/buffers.hh>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::io::autoload {
namespace {

constexpr uint64_t no_row = UINT64_MAX;
constexpr uint64_t hash_start = 14695981039346656037ull;
constexpr size_t capture_capacity = 256;

uint64_t hash_bytes(uint64_t hash, const void *data, size_t n) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) hash = (hash ^ p[i])*1099511628211ull;
    return hash;
}

bool read_exact(int fd, void *data, size_t n) noexcept {
    auto *p = static_cast<char *>(data);
    while (n) {
        const ssize_t count = ::read(fd, p, n < size_t(SSIZE_MAX) ? n : size_t(SSIZE_MAX));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        p += count; n -= size_t(count);
    }
    return true;
}

bool write_exact(int fd, const void *data, size_t n) noexcept {
    const auto *p = static_cast<const char *>(data);
    while (n) {
        const ssize_t count = ::write(fd, p, n < size_t(SSIZE_MAX) ? n : size_t(SSIZE_MAX));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        p += count; n -= size_t(count);
    }
    return true;
}

bool check_offsets(const uint64_t *a, size_t n, size_t end) noexcept {
    if (a[0] || a[n] != end) return false;
    for (size_t i = 0; i < n; ++i) if (a[i+1] < a[i]) return false;
    return true;
}

} // namespace

AxisTable::~AxisTable() noexcept { reset(); }

void AxisTable::reset() noexcept {
    free(base_);
    base_ = nullptr; rows_ = fields_ = slots_ = nullptr; text_ = nullptr;
    shape_ = {}; bytes_ = slot_count_ = 0; generation_ = revision_ = 0;
    duplicate_ = false;
}

Status AxisTable::provision(AxisRequirements s, size_t max_bytes) noexcept {
    if (base_) return Status::invalid_argument;
    size_t slots = 1, needed;
    if (__builtin_mul_overflow(s.rows, size_t(2), &needed)) return Status::capacity;
    while (slots < needed) {
        if (slots > SIZE_MAX/2) return Status::capacity;
        slots *= 2;
    }
    size_t offsets, words, index_bytes, bytes;
    if (__builtin_add_overflow(s.rows, s.fields, &offsets) ||
        __builtin_add_overflow(offsets, size_t(2), &offsets) ||
        __builtin_add_overflow(offsets, slots, &words) ||
        __builtin_mul_overflow(words, sizeof(uint64_t), &index_bytes) ||
        __builtin_add_overflow(index_bytes, s.text_bytes, &bytes) || bytes > max_bytes)
        return Status::capacity;
    base_ = malloc(bytes);
    if (!base_) return Status::capacity;
    rows_ = static_cast<uint64_t *>(base_);
    fields_ = rows_ + (s.rows+1); slots_ = fields_ + (s.fields+1);
    text_ = reinterpret_cast<char *>(slots_+slots);
    shape_ = s; bytes_ = bytes; slot_count_ = slots;
    __builtin_memset(slots_, 0, slots*sizeof(*slots_));
    return Status::ok;
}

const char *AxisTable::key(size_t row, size_t *length) const noexcept {
    *length = 0;
    const uint64_t field = rows_[row];
    if (rows_[row+1] == field) return nullptr;
    *length = size_t(fields_[field+1]-fields_[field]);
    return *length ? text_+fields_[field] : nullptr;
}

Status AxisTable::seal(uint64_t generation) noexcept {
    if (!generation || !check_offsets(rows_, shape_.rows, shape_.fields) ||
        !check_offsets(fields_, shape_.fields, shape_.text_bytes)) return Status::invalid_data;
    for (size_t row = 0; row < shape_.rows; ++row) {
        size_t length;
        const char *label = key(row, &length);
        if (!label) continue;
        const size_t mask = slot_count_-1;
        size_t slot = size_t(hash_bytes(hash_start, label, length)) & mask;
        while (slots_[slot]) {
            size_t other_length;
            const char *other = key(size_t(slots_[slot]-1), &other_length);
            if (other_length == length && !__builtin_memcmp(other, label, length)) {
                duplicate_ = true;
                break;
            }
            slot = (slot+1) & mask;
        }
        if (!slots_[slot]) slots_[slot] = uint64_t(row)+1;
    }
    generation_ = generation;
    return Status::ok;
}

Status AxisTable::load(Source &source, Axis axis, uint64_t generation, size_t max_bytes) noexcept {
    if (!generation || (axis != Axis::row && axis != Axis::column) || base_)
        return Status::invalid_argument;
    if (!source.axis_requirements || !source.read_axis_into) return Status::unsupported;
    const Range range{0, axis == Axis::row ? source.info.rows : source.info.columns};
    AxisRequirements required{};
    auto s = source.axis_requirements(source.context, axis, range, &required, nullptr);
    if (s != Status::ok) return s;
    if (required.rows != range.count) return Status::invalid_data;
    s = provision(required, max_bytes);
    if (s != Status::ok) return s;
    AxisRequirements written{};
    s = source.read_axis_into(source.context, axis, range, {rows_, required.rows+1, fields_,
                            required.fields+1, text_, required.text_bytes}, &written, nullptr);
    if (s == Status::ok) {
        s = written.rows == required.rows && written.fields == required.fields &&
            written.text_bytes == required.text_bytes ? seal(generation) : Status::invalid_data;
    }
    if (s != Status::ok) reset();
    return s;
}

Status AxisTable::requirements(Range r, AxisRequirements *out) const noexcept {
    if (!out || !range_fits(r, shape_.rows)) return Status::invalid_argument;
    const uint64_t first = rows_[r.first], end = rows_[r.first+r.count];
    *out = {size_t(r.count), size_t(end-first), size_t(fields_[end]-fields_[first])};
    return Status::ok;
}

Status AxisTable::read(Range r, AxisBuffers b, AxisRequirements *out) const noexcept {
    auto s = requirements(r, out);
    if (s != Status::ok) return s;
    const auto n = *out;
    s = check_axis_buffers(n, b);
    if (s != Status::ok) return s;
    const uint64_t first = rows_[r.first], text = fields_[first];
    for (size_t i = 0; i <= n.rows; ++i) b.row_offsets[i] = rows_[r.first+i]-first;
    for (size_t i = 0; i <= n.fields; ++i) b.field_offsets[i] = fields_[first+i]-text;
    if (n.text_bytes) __builtin_memcpy(b.text, text_+text, n.text_bytes);
    return Status::ok;
}

uint64_t AxisTable::find(const char *label, size_t length) const noexcept {
    if (!label || !length) return no_row;
    const size_t mask = slot_count_-1;
    for (size_t slot = size_t(hash_bytes(hash_start, label, length)) & mask;
         slots_[slot]; slot = (slot+1) & mask) {
        const uint64_t row = slots_[slot]-1;
        size_t n;
        const char *other = key(size_t(row), &n);
        if (length == n && !__builtin_memcmp(other, label, n)) return row;
    }
    return no_row;
}

void AxisTable::transfer(AxisTable *destination) noexcept {
    destination->base_ = base_; destination->rows_ = rows_; destination->fields_ = fields_;
    destination->slots_ = slots_; destination->text_ = text_; destination->shape_ = shape_;
    destination->bytes_ = bytes_; destination->slot_count_ = slot_count_;
    destination->generation_ = generation_; destination->revision_ = revision_;
    destination->duplicate_ = duplicate_;
    base_ = nullptr;
    reset();
}

struct Catalog::Entry {
    struct Pair {
        size_t right = SIZE_MAX;
        Alignment evidence{};
    };
    AxisTable cells, features;
    char capture[capture_capacity]{};
    Pair cell_pair{}, feature_pair{};
};

Catalog::~Catalog() noexcept { delete[] entries_; }

Status Catalog::reserve(size_t count, size_t max_bytes) noexcept {
    if (entries_ || !count) return Status::invalid_argument;
    size_t bytes;
    if (__builtin_mul_overflow(count, sizeof(Entry), &bytes) || bytes > max_bytes)
        return Status::capacity;
    try { entries_ = new Entry[count]; } catch (...) { return Status::capacity; }
    count_ = count; bytes_ = bytes; max_bytes_ = max_bytes;
    return Status::ok;
}

Status Catalog::publish(size_t source, AxisRole role, const char *capture, AxisTable *t,
                        uint64_t revision) noexcept {
    if (source >= count_ || !t || !t->generation_ || t->revision_ || !revision ||
        (role != AxisRole::cells && role != AxisRole::features)) return Status::invalid_argument;
    auto &entry = entries_[source];
    auto &a = role == AxisRole::cells ? entry.cells : entry.features;
    const size_t n = capture ? __builtin_strlen(capture) : 0;
    if (n >= sizeof(entry.capture) || ((entry.cells.generation_ || entry.features.generation_) &&
        __builtin_strcmp(entry.capture, capture ? capture : "")))
        return Status::invalid_argument;
    if (a.generation_) return Status::invalid_argument;
    if (t->bytes_ > max_bytes_-bytes_) return Status::capacity;
    if (n) __builtin_memcpy(entry.capture, capture, n+1);
    t->revision_ = revision;
    if (revision > revision_) revision_ = revision;
    bytes_ += t->bytes_;
    t->transfer(&a);
    return Status::ok;
}

const AxisTable *Catalog::table(size_t source, AxisRole role, uint64_t revision) const noexcept {
    if (source >= count_ || (role != AxisRole::cells && role != AxisRole::features)) return nullptr;
    const auto &entry = entries_[source];
    const auto &t = role == AxisRole::cells ? entry.cells : entry.features;
    return t.generation_ && (!revision || t.revision_ <= revision) ? &t : nullptr;
}

uint64_t Catalog::source_generation(size_t source, AxisRole role, uint64_t revision) const noexcept {
    const auto *t = table(source, role, revision);
    return t ? t->generation_ : 0;
}

const char *Catalog::capture_id(size_t source, uint64_t revision) const noexcept {
    if (!table(source, AxisRole::cells, revision) && !table(source, AxisRole::features, revision))
        return nullptr;
    return entries_[source].capture[0] ? entries_[source].capture : nullptr;
}

Status Catalog::requirements(size_t source, AxisRole role, Range range, AxisRequirements *out,
                             uint64_t revision) const noexcept {
    if (source >= count_ || (role != AxisRole::cells && role != AxisRole::features))
        return Status::invalid_argument;
    const auto *t = table(source, role, revision);
    return t ? t->requirements(range, out) : Status::not_ready;
}

Status Catalog::read_axis(size_t source, AxisRole role, Range range, AxisBuffers buffers,
                          AxisRequirements *out, uint64_t revision) const noexcept {
    if (source >= count_ || (role != AxisRole::cells && role != AxisRole::features))
        return Status::invalid_argument;
    const auto *t = table(source, role, revision);
    return t ? t->read(range, buffers, out) : Status::not_ready;
}

Status Catalog::alignment(size_t left, size_t right, AxisRole role, bool require_corroboration,
                          Alignment *out, uint64_t *right_rows, size_t capacity,
                          uint64_t revision) const noexcept {
    return align(left,right,role,require_corroboration,nullptr,out,right_rows,capacity,revision);
}

Status Catalog::alignment_range(size_t left, size_t right, AxisRole role, bool require_corroboration,
                                Range range, Alignment *out, uint64_t *right_rows, size_t capacity,
                                uint64_t revision) const noexcept {
    return align(left,right,role,require_corroboration,&range,out,right_rows,capacity,revision);
}

Status Catalog::align(size_t left, size_t right, AxisRole role, bool require_corroboration,
                      const Range *selected, Alignment *out, uint64_t *right_rows, size_t capacity,
                      uint64_t revision) const noexcept {
    if (!out || left >= count_ || right >= count_ || (!right_rows && capacity) ||
        (role != AxisRole::cells && role != AxisRole::features)) return Status::invalid_argument;
    *out = {};
    const auto *a = table(left, role, revision), *b = table(right, role, revision);
    if (!a || !b) return Status::not_ready;
    out->left_cells = a->shape_.rows; out->right_cells = b->shape_.rows;
    out->generation = a->generation_;
    out->revision = a->revision_ > b->revision_ ? a->revision_ : b->revision_;
    const Range range = selected ? *selected : Range{0,a->shape_.rows};
    if (!range_fits(range,a->shape_.rows)) return Status::invalid_argument;
    if (right_rows && capacity < range.count) return Status::capacity;
    const auto partner = [&](size_t i) noexcept {
        size_t n;
        const char *label = a->key(i, &n);
        return b->find(label,n);
    };
    // Axes and capture IDs are immutable after publication. Check both axes
    // against the snapshot before reusing the last classification.
    auto &entry = entries_[left];
    auto &cached = role == AxisRole::cells ? entry.cell_pair : entry.feature_pair;
    if (cached.right != right) {
        Alignment evidence = *out;
        const char *ca = entry.capture, *cb = entries_[right].capture;
        const bool captures_present = role == AxisRole::cells && *ca && *cb;
        const bool conflict = captures_present && __builtin_strcmp(ca,cb);
        evidence.corroborated = (role == AxisRole::cells && left == right) || (captures_present && !conflict);
        if (conflict || a->duplicate_ || b->duplicate_) evidence.pairing = Pairing::conflict;
        else {
            bool ordered = a->shape_.rows && a->shape_.rows == b->shape_.rows;
            for (size_t i = 0; ordered && i < a->shape_.rows; ++i) {
                size_t na, nb;
                const char *ka = a->key(i,&na), *kb = b->key(i,&nb);
                ordered = ka && kb && na == nb && !__builtin_memcmp(ka,kb,na);
            }
            if (ordered) { evidence.pairing = Pairing::ordered; evidence.matched = a->shape_.rows; }
            else {
                for (size_t i = 0; i < a->shape_.rows; ++i)
                    evidence.matched += partner(i) != no_row;
                evidence.pairing = !evidence.matched ? Pairing::unrelated :
                    evidence.matched == a->shape_.rows && evidence.matched == b->shape_.rows ?
                    Pairing::permuted : Pairing::partial;
            }
        }
        cached = {right,evidence};
    }
    *out = cached.evidence;
    if (!right_rows) return Status::ok;
    const bool withheld = require_corroboration && (!out->corroborated || out->pairing == Pairing::conflict);
    for (size_t i = 0; i < range.count; ++i) {
        const size_t row = size_t(range.first)+i;
        right_rows[i] = withheld || !out->matched ? no_row :
            out->pairing == Pairing::ordered ? row : partner(row);
    }
    return withheld ? Status::not_ready : Status::ok;
}

uint64_t Catalog::serialized_bytes(uint64_t revision) const noexcept {
    if (!entries_) return 0;
    uint64_t bytes = 3*sizeof(uint64_t);
    for (size_t i = 0; i < count_; ++i) {
        const AxisTable *axes[]{table(i,AxisRole::cells,revision),table(i,AxisRole::features,revision)};
        const size_t capture = axes[0] || axes[1] ? __builtin_strlen(entries_[i].capture) : 0;
        if (__builtin_add_overflow(bytes,3*sizeof(uint64_t)+capture,&bytes)) return UINT64_MAX;
        for (const auto *t : axes) {
            if (!t) continue;
            const size_t payload = t->bytes_-t->slot_count_*sizeof(uint64_t);
            if (__builtin_add_overflow(bytes,4*sizeof(uint64_t),&bytes) ||
                __builtin_add_overflow(bytes,payload,&bytes)) return UINT64_MAX;
        }
    }
    return bytes;
}

Status Catalog::save(const char *path, uint64_t revision, uint64_t maximum_bytes) const noexcept {
    static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
    if (!entries_ || !path || !*path) return Status::invalid_argument;
    uint64_t header[] = {0x31474f4c54434543ull, uint64_t(count_), 0}; // CECTLOG1
    if (maximum_bytes < sizeof(header)) return Status::capacity;
    char temporary[PATH_MAX];
    const int n = snprintf(temporary, sizeof(temporary), "%s.XXXXXX", path);
    if (n < 0 || size_t(n) >= sizeof(temporary)) return Status::invalid_argument;
    const int fd = mkstemp(temporary);
    if (fd < 0) return Status::io_error;
    uint64_t checksum = hash_bytes(hash_start, header, 2*sizeof(uint64_t));
    bool ok = write_exact(fd, header, sizeof(header));
    uint64_t remaining = maximum_bytes-sizeof(header);
    bool exhausted = false;
    const auto write = [&](const void *bytes, size_t count) noexcept {
        if (count > remaining) { exhausted = true; return false; }
        remaining -= count;
        checksum = hash_bytes(checksum, bytes, count);
        return write_exact(fd, bytes, count);
    };
    for (size_t i = 0; ok && i < count_; ++i) {
        const auto *cells = table(i, AxisRole::cells, revision);
        const auto *features = table(i, AxisRole::features, revision);
        const auto &entry = entries_[i];
        const uint64_t len = cells || features ? __builtin_strlen(entry.capture) : 0;
        ok = write(&len, sizeof(len)) && write(entry.capture, size_t(len));
        const AxisTable *axes[] = {cells, features};
        for (const auto *t : axes) {
            if (!ok) break;
            const uint64_t generation = t ? t->generation_ : 0;
            ok = write(&generation, sizeof(generation));
            if (!ok || !t) continue;
            const uint64_t metadata[] = {t->revision_, t->shape_.rows, t->shape_.fields, t->shape_.text_bytes};
            const size_t words = t->shape_.rows+t->shape_.fields+2;
            ok = write(metadata, sizeof(metadata)) && write(t->base_, words*sizeof(uint64_t)) &&
                 write(t->text_, t->shape_.text_bytes);
        }
    }
    ok = ok && lseek(fd, 2*sizeof(uint64_t), SEEK_SET) == 2*sizeof(uint64_t) &&
         write_exact(fd, &checksum, sizeof(checksum)) && fsync(fd) == 0;
    if (::close(fd)) ok = false;
    if (ok) ok = ::rename(temporary, path) == 0;
    if (!ok) {
        ::unlink(temporary);
        return exhausted ? Status::capacity : Status::io_error;
    }
    const auto *slash = __builtin_strrchr(path, '/');
    const size_t parent_length = slash ? size_t(slash-path) : 0;
    if (parent_length) __builtin_memcpy(temporary, path, parent_length);
    else temporary[0] = slash ? '/' : '.';
    temporary[parent_length ? parent_length : 1] = '\0';
    const int dir = ::open(temporary, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (dir < 0) return Status::io_error;
    ok = fsync(dir) == 0;
    if (::close(dir)) ok = false;
    return ok ? Status::ok : Status::io_error;
}

Status Catalog::load(const char *path, size_t max_bytes, const uint64_t *expected_generations,
                     size_t expected_sources) noexcept {
    if (entries_ || !path || !*path || (expected_generations && !expected_sources))
        return Status::invalid_argument;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return Status::io_error;
    struct stat file{};
    uint64_t header[3]{};
    Catalog candidate;
    Status s = Status::invalid_data;
    if (fstat(fd, &file) == 0 && S_ISREG(file.st_mode) && read_exact(fd, header, sizeof(header)) &&
        header[0] == 0x31474f4c54434543ull && header[1] && header[1] <= uint64_t(file.st_size)/24 &&
        header[1] <= SIZE_MAX)
        s = expected_sources && header[1] != expected_sources ? Status::stale :
            candidate.reserve(size_t(header[1]), max_bytes);
    uint64_t checksum = hash_bytes(hash_start, header, 2*sizeof(uint64_t));
    const auto read = [&](void *bytes, size_t count) noexcept {
        if (!read_exact(fd, bytes, count)) return false;
        checksum = hash_bytes(checksum, bytes, count);
        return true;
    };
    for (size_t i = 0; s == Status::ok && i < candidate.count_; ++i) {
        char capture[capture_capacity]{};
        uint64_t len = 0;
        if (!read(&len, sizeof(len)) || len >= sizeof(capture) || !read(capture, size_t(len)) ||
            __builtin_strlen(capture) != len) {
            s = Status::invalid_data;
            break;
        }
        const AxisRole roles[] = {AxisRole::cells, AxisRole::features};
        for (AxisRole role : roles) {
            uint64_t generation = 0;
            if (!read(&generation, sizeof(generation))) { s = Status::invalid_data; break; }
            if (!generation) continue;
            if (expected_generations && generation != expected_generations[i]) { s = Status::stale; break; }
            uint64_t metadata[4]{};
            if (!read(metadata, sizeof(metadata)) || !metadata[0] || metadata[1] > SIZE_MAX ||
                metadata[2] > SIZE_MAX || metadata[3] > SIZE_MAX) { s = Status::invalid_data; break; }
            AxisTable t;
            const AxisRequirements shape{size_t(metadata[1]), size_t(metadata[2]), size_t(metadata[3])};
            s = t.provision(shape, max_bytes-candidate.bytes_);
            if (s != Status::ok) break;
            const size_t words = shape.rows+shape.fields+2;
            if (!read(t.base_, words*sizeof(uint64_t)) || !read(t.text_, shape.text_bytes)) {
                s = Status::invalid_data;
                break;
            }
            s = t.seal(generation);
            if (s == Status::ok) s = candidate.publish(i, role, capture, &t, metadata[0]);
            if (s != Status::ok) break;
        }
    }
    char end;
    if (s == Status::ok && (checksum != header[2] || ::read(fd, &end, 1) != 0)) s = Status::invalid_data;
    ::close(fd);
    if (s != Status::ok) return s;
    entries_ = candidate.entries_; count_ = candidate.count_; bytes_ = candidate.bytes_;
    max_bytes_ = candidate.max_bytes_; candidate.entries_ = nullptr;
    revision_ = candidate.revision_;
    return Status::ok;
}

} // namespace cellerator::io::autoload
