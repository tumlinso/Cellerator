#include <Cellerator/io/autoload_annotation_store.hh>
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

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
constexpr uint64_t magic = 0x31304e4e414543ull; // CEANN01
constexpr uint64_t seed = 14695981039346656037ull;
constexpr uint64_t chunk_rows = 1024;
struct Header { uint64_t marker, generation, rows, columns; };
struct Column { uint64_t bytes, name_bytes, kind, value, flags; };
struct Chunk { uint64_t rows, bytes, hash; };

uint64_t digest(uint64_t hash, const void *data, size_t n) noexcept {
    const auto *p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) hash = (hash^p[i])*1099511628211ull;
    return hash;
}

bool write_at(int fd, uint64_t at, const void *data, size_t n) noexcept {
    const auto *p = static_cast<const char *>(data);
    if (at > uint64_t(INT64_MAX) || n > uint64_t(INT64_MAX)-at) return false;
    while (n) {
        const ssize_t count = pwrite(fd,p,n < size_t(SSIZE_MAX) ? n : size_t(SSIZE_MAX),off_t(at));
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        at += size_t(count); p += count; n -= size_t(count);
    }
    return true;
}

struct File {
    int fd = -1;
    uint64_t size = 0;
    ~File() noexcept { if (fd >= 0) ::close(fd); }
    bool read(uint64_t at, void *data, size_t n) const noexcept {
        auto *p = static_cast<char *>(data);
        if (at > size || n > size-at) return false;
        while (n) {
            const ssize_t count = pread(fd,p,n < size_t(SSIZE_MAX) ? n : size_t(SSIZE_MAX),off_t(at));
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) return false;
            at += size_t(count); p += count; n -= size_t(count);
        }
        return true;
    }
    Status open(const char *path, uint64_t generation, Header *header) noexcept {
        fd = ::open(path,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
        if (fd < 0) return errno == ENOENT ? Status::unsupported : Status::io_error;
        struct stat st{};
        if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size < off_t(sizeof(*header)))
            return Status::invalid_data;
        size = uint64_t(st.st_size);
        if (!read(0,header,sizeof(*header)) || header->marker != magic || !header->generation ||
            header->columns > (size-sizeof(*header))/sizeof(Column)) return Status::invalid_data;
        return header->generation == generation ? Status::ok : Status::stale;
    }
};

bool text(Column c) noexcept { return c.kind == uint64_t(AnnotationKind::text); }

bool read_column(const File &file, uint64_t at, Column *c) noexcept {
    if (!file.read(at,c,sizeof(*c)) || c->bytes < sizeof(*c) || c->bytes > file.size-at ||
        !c->name_bytes || c->name_bytes > c->bytes-sizeof(*c) || c->kind > uint64_t(AnnotationKind::text) ||
        c->flags > 7 || c->value > uint64_t(ScalarType::f64)) return false;
    return text(*c) ? c->value == uint64_t(ScalarType::invalid) : scalar_bytes(ScalarType(c->value)) != 0;
}

uint64_t flags(const AnnotationRequirements &r) noexcept {
    return uint64_t(r.categorical) | (uint64_t(r.ordered)<<1) | (uint64_t(r.missing_is_nan)<<2);
}

Status emit_column(int fd, uint64_t &at, const Source &source, Axis axis, const char *name,
                   uint64_t rows, void *workspace, size_t capacity) noexcept {
    Column column{sizeof(Column),__builtin_strlen(name),0,0,0};
    const uint64_t first = at;
    if (column.name_bytes > uint64_t(INT64_MAX)-first-sizeof(column)) return Status::capacity;
    at += sizeof(column)+column.name_bytes;
    if (!write_at(fd,first+sizeof(column),name,size_t(column.name_bytes))) return Status::io_error;
    auto *mem = static_cast<char *>(workspace);
    uint64_t row = 0;
    do {
        uint64_t count = rows-row < chunk_rows ? rows-row : chunk_rows;
        AnnotationRequirements req{};
        size_t offsets = 0, bytes = 0;
        for (;;) {
            auto s = source.annotation(source.context,axis,name,{row,count},{},&req);
            if (s != Status::ok) return s;
            if (req.rows != count) return Status::invalid_data;
            offsets = req.kind == AnnotationKind::text ? (size_t(count)+1)*sizeof(uint64_t) : 0;
            if (!__builtin_add_overflow(offsets+size_t(count),req.value_bytes,&bytes) && bytes <= capacity) break;
            if (count <= 1) return Status::capacity;
            count /= 2;
        }
        if (!row) {
            column.kind = uint64_t(req.kind); column.value = uint64_t(req.value); column.flags = flags(req);
        } else if (column.kind != uint64_t(req.kind) || column.value != uint64_t(req.value) ||
                   column.flags != flags(req)) return Status::stale;
        if (!count) break;
        const AnnotationBuffers b{mem+offsets+count,req.value_bytes,
            offsets ? reinterpret_cast<uint64_t *>(mem) : nullptr,offsets/sizeof(uint64_t),
            reinterpret_cast<uint8_t *>(mem+offsets),size_t(count)};
        AnnotationRequirements used{};
        auto s = source.annotation(source.context,axis,name,{row,count},b,&used);
        if (s != Status::ok) return s;
        if (used.rows != req.rows || used.value_bytes != req.value_bytes || used.kind != req.kind ||
            used.value != req.value || flags(used) != flags(req)) return Status::stale;
        if (offsets && (b.offsets[0] || b.offsets[count] != req.value_bytes)) return Status::invalid_data;
        Chunk chunk{count,req.value_bytes,digest(seed,mem,bytes)};
        if (!write_at(fd,at,&chunk,sizeof(chunk)) || !write_at(fd,at+sizeof(chunk),mem,bytes))
            return Status::io_error;
        at += sizeof(chunk)+bytes;
        row += count;
    } while (row < rows);
    column.bytes = at-first;
    return write_at(fd,first,&column,sizeof(column)) ? Status::ok : Status::io_error;
}

bool check_hash(const File &file, uint64_t at, uint64_t size, uint64_t expected) noexcept {
    char storage[8192];
    uint64_t hash = seed;
    while (size) {
        const size_t n = size > sizeof(storage) ? sizeof(storage) : size_t(size);
        if (!file.read(at,storage,n)) return false;
        hash = digest(hash,storage,n);
        at += n; size -= n;
    }
    return hash == expected;
}

Status extract(const File &file, Header header, Column c, uint64_t start, Range range,
               AnnotationBuffers b, AnnotationRequirements *out, bool reading) noexcept {
    const auto kind = AnnotationKind(c.kind);
    const auto value = ScalarType(c.value);
    const size_t width = scalar_bytes(value);
    const bool strings = text(c);
    AnnotationRequirements req{size_t(range.count),0,value,kind,bool(c.flags&1),bool(c.flags&2),bool(c.flags&4)};
    if (reading) {
        auto capacity = req;
        capacity.value_bytes = b.value_capacity;
        const auto s = check_annotation_buffers(capacity,b);
        if (s != Status::ok) return s;
    }
    const uint64_t limit = start+c.bytes, last = range.first+range.count;
    uint64_t at = start+sizeof(c)+c.name_bytes;
    for (uint64_t row = 0; row < header.rows;) {
        Chunk chunk{};
        if (at > limit || sizeof(chunk) > limit-at || !file.read(at,&chunk,sizeof(chunk)) ||
            !chunk.rows || chunk.rows > chunk_rows || chunk.rows > header.rows-row) return Status::invalid_data;
        at += sizeof(chunk);
        const uint64_t offsets = strings ? (chunk.rows+1)*sizeof(uint64_t) : 0;
        if (offsets+chunk.rows > limit-at || chunk.bytes > limit-at-offsets-chunk.rows ||
            (!strings && chunk.bytes != chunk.rows*width)) return Status::invalid_data;
        const uint64_t end = row+chunk.rows, data = at+offsets+chunk.rows;
        if (range.first < end && last > row) {
            const uint64_t first = range.first > row ? range.first-row : 0;
            const uint64_t stop = last < end ? last-row : chunk.rows;
            const size_t n = size_t(stop-first);
            const size_t output_row = size_t(row+first-range.first);
            uint64_t lo = first*width, hi = stop*width;
            uint64_t positions[chunk_rows+1];
            if (strings) {
                if (!file.read(at+first*sizeof(uint64_t),positions,(n+1)*sizeof(uint64_t)))
                    return Status::invalid_data;
                lo = positions[0]; hi = positions[n];
                if (hi > chunk.bytes) return Status::invalid_data;
                for (size_t i = 0; i < n; ++i) if (positions[i] > positions[i+1]) return Status::invalid_data;
            }
            size_t bytes;
            if (__builtin_add_overflow(req.value_bytes,size_t(hi-lo),&bytes)) return Status::capacity;
            if (reading) {
                if (bytes > b.value_capacity || (bytes && !b.values)) return Status::capacity;
                if (!check_hash(file,at,offsets+chunk.rows+chunk.bytes,chunk.hash) ||
                    !file.read(at+offsets+first,b.validity+output_row,n) ||
                    (hi != lo && !file.read(data+lo,static_cast<char *>(b.values)+req.value_bytes,size_t(hi-lo))))
                    return Status::invalid_data;
                if (strings) for (size_t i = 0; i <= n; ++i)
                    b.offsets[output_row+i] = req.value_bytes+positions[i]-lo;
            }
            req.value_bytes = bytes;
        }
        at = data+chunk.bytes; row = end;
    }
    if (at != limit) return Status::invalid_data;
    if (reading && strings && !range.count) b.offsets[0] = 0;
    *out = req;
    return Status::ok;
}

} // namespace

bool annotation_store_path(char *path, size_t capacity, const char *manifest, size_t source,
                           Axis axis) noexcept {
    if (!path || !capacity || !manifest || !*manifest || (axis != Axis::row && axis != Axis::column))
        return false;
    const char *slash = __builtin_strrchr(manifest,'/');
    const size_t prefix = slash ? size_t(slash-manifest)+1 : 0;
    if (prefix >= capacity) return false;
    if (prefix) __builtin_memcpy(path,manifest,prefix);
    const int n = snprintf(path+prefix,capacity-prefix,"annotations.%zu.%c.ceio",source,
                           axis == Axis::row ? 'r' : 'c');
    return n >= 0 && size_t(n) < capacity-prefix;
}

Status save_annotations(const char *path, const Source &source, Axis axis, uint64_t generation,
                        void *workspace, size_t max_bytes) noexcept {
    if (!path || !*path || !generation || (axis != Axis::row && axis != Axis::column))
        return Status::invalid_argument;
    if (!source.annotation_schema || !source.annotation) return Status::unsupported;
    AxisRequirements names{};
    auto s = source.annotation_schema(source.context,axis,{},&names);
    if (s != Status::ok) return s;
    size_t offsets, words, schema_bytes;
    if (names.rows != names.fields || __builtin_add_overflow(names.rows,size_t(1),&words) ||
        __builtin_mul_overflow(words,size_t(2)*sizeof(uint64_t),&offsets) ||
        __builtin_add_overflow(offsets,names.text_bytes,&schema_bytes) || schema_bytes > max_bytes)
        return Status::capacity;
    if (!workspace || uintptr_t(workspace)%alignof(uint64_t)) return Status::invalid_argument;
    auto *ro = static_cast<uint64_t *>(workspace), *fo = ro+words;
    auto *text_bytes = reinterpret_cast<char *>(fo+words);
    AxisRequirements written{};
    s = source.annotation_schema(source.context,axis,{ro,words,fo,words,text_bytes,names.text_bytes},&written);
    if (s != Status::ok) return s;
    if (written.rows != names.rows || written.fields != names.fields || written.text_bytes != names.text_bytes ||
        fo[0] || fo[names.rows] != names.text_bytes) return Status::invalid_data;
    char temporary[PATH_MAX], name[PATH_MAX];
    const int n = snprintf(temporary,sizeof(temporary),"%s.XXXXXX",path);
    if (n < 0 || size_t(n) >= sizeof(temporary)) return Status::invalid_argument;
    const int fd = mkstemp(temporary);
    if (fd < 0) return Status::io_error;
    const uint64_t rows = axis == Axis::row ? source.info.rows : source.info.columns;
    Header header{magic,generation,rows,names.rows};
    if (!write_at(fd,0,&header,sizeof(header))) s = Status::io_error;
    uint64_t at = sizeof(header);
    const size_t alignment = alignof(uint64_t);
    const size_t padding = (alignment-(schema_bytes%alignment))%alignment;
    if (padding > max_bytes-schema_bytes) s = Status::capacity;
    const size_t cursor = s == Status::ok ? schema_bytes+padding : schema_bytes;
    for (size_t i = 0; i < names.rows && s == Status::ok; ++i) {
        if (ro[i] != i || ro[i+1] != i+1 || fo[i+1] <= fo[i] || fo[i+1] > names.text_bytes ||
            fo[i+1]-fo[i] >= sizeof(name)) { s = Status::invalid_data; break; }
        const size_t length = size_t(fo[i+1]-fo[i]);
        __builtin_memcpy(name,text_bytes+fo[i],length); name[length] = '\0';
        if (__builtin_strlen(name) != length) { s = Status::invalid_data; break; }
        s = emit_column(fd,at,source,axis,name,rows,static_cast<char *>(workspace)+cursor,max_bytes-cursor);
    }
    if (s == Status::ok && fsync(fd)) s = Status::io_error;
    if (::close(fd) && s == Status::ok) s = Status::io_error;
    if (s == Status::ok && ::rename(temporary,path)) s = Status::io_error;
    if (s != Status::ok) ::unlink(temporary);
    return s;
}

Status stored_annotation_schema(const char *path, uint64_t generation, AxisBuffers b,
                                AxisRequirements *out) noexcept {
    if (!out || !path || !*path || !generation) return Status::invalid_argument;
    Header header{};
    File file;
    const auto status = file.open(path,generation,&header);
    if (status != Status::ok) return status;
    const bool reading = b.row_offsets || b.field_offsets || b.text || b.row_capacity ||
        b.field_capacity || b.text_capacity;
    if (reading && (!b.row_offsets || !b.field_offsets || b.row_capacity <= header.columns ||
        b.field_capacity <= header.columns)) return Status::capacity;
    uint64_t at = sizeof(header);
    size_t offset = 0;
    for (uint64_t i = 0; i < header.columns; ++i) {
        Column c{};
        size_t next;
        if (!read_column(file,at,&c) || __builtin_add_overflow(offset,size_t(c.name_bytes),&next))
            return Status::invalid_data;
        if (reading) {
            if (!b.text || next > b.text_capacity) return Status::capacity;
            if (!file.read(at+sizeof(c),b.text+offset,size_t(c.name_bytes))) return Status::invalid_data;
            b.row_offsets[i] = i; b.field_offsets[i] = offset;
        }
        at += c.bytes; offset = next;
    }
    if (at != file.size) return Status::invalid_data;
    if (reading) { b.row_offsets[header.columns] = header.columns; b.field_offsets[header.columns] = offset; }
    *out = {size_t(header.columns),size_t(header.columns),offset};
    return Status::ok;
}

Status stored_annotation(const char *path, uint64_t generation, const char *name, Range range,
                         AnnotationBuffers buffers, AnnotationRequirements *out) noexcept {
    if (!out || !path || !*path || !generation || !name || !*name) return Status::invalid_argument;
    Header header{};
    File file;
    const auto status = file.open(path,generation,&header);
    if (status != Status::ok) return status;
    if (!range_fits(range,header.rows) || range.count > SIZE_MAX) return Status::invalid_argument;
    const size_t n = __builtin_strlen(name);
    char stored[PATH_MAX];
    if (n >= sizeof(stored)) return Status::invalid_argument;
    uint64_t at = sizeof(header);
    for (uint64_t i = 0; i < header.columns; ++i) {
        Column c{};
        if (!read_column(file,at,&c)) return Status::invalid_data;
        if (c.name_bytes == n && file.read(at+sizeof(c),stored,n) && !__builtin_memcmp(name,stored,n)) {
            const bool reading = buffers.values || buffers.value_capacity || buffers.offsets ||
                buffers.offset_capacity || buffers.validity || buffers.validity_capacity;
            return extract(file,header,c,at,range,buffers,out,reading);
        }
        at += c.bytes;
    }
    return at == file.size ? Status::invalid_argument : Status::invalid_data;
}

} // namespace cellerator::io::autoload
