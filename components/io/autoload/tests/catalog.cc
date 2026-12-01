#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/autoload_annotation_store.hh>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <string.h>
#include <unistd.h>

namespace {
using namespace cellerator::io;
using namespace cellerator::io::autoload;

struct Names {
    const char *const *items;
    size_t count;
};

Status requirements(void *raw, Axis axis, Range range, AxisRequirements *out, ReadCounters *) noexcept {
    const auto &names = *static_cast<const Names *>(raw);
    if (axis != Axis::row || range.first || range.count != names.count || !out)
        return Status::invalid_argument;
    *out = {names.count, 0, 0};
    for (size_t i = 0; i < names.count; ++i) {
        if (!names.items[i]) continue;
        ++out->fields;
        out->text_bytes += strlen(names.items[i]);
    }
    return Status::ok;
}

Status read(void *raw, Axis axis, Range range, AxisBuffers b, AxisRequirements *out, ReadCounters *c) noexcept {
    const auto s = requirements(raw, axis, range, out, c);
    if (s != Status::ok) return s;
    if (b.row_capacity <= out->rows || b.field_capacity <= out->fields || b.text_capacity < out->text_bytes)
        return Status::capacity;
    const auto &names = *static_cast<const Names *>(raw);
    size_t field = 0, bytes = 0;
    b.field_offsets[0] = 0; b.row_offsets[0] = 0;
    for (size_t i = 0; i < names.count; ++i) {
        if (names.items[i]) {
            const size_t n = strlen(names.items[i]);
            memcpy(b.text+bytes, names.items[i], n);
            bytes += n; b.field_offsets[++field] = bytes;
        }
        b.row_offsets[i+1] = field;
    }
    return Status::ok;
}

void add(Catalog &catalog, size_t i, const char *const *ids, size_t count,
         AxisRole role, const char *capture, uint64_t revision) {
    Names names{ids, count};
    Source source{};
    source.context = &names; source.info.rows = count;
    source.axis_requirements = requirements;
    source.read_axis_into = read;
    AxisTable table;
    assert(table.load(source, Axis::row, i+1, 16) == Status::capacity);
    assert(table.load(source, Axis::row, i+1, 4096) == Status::ok);
    assert(catalog.publish(i, role, capture, &table, revision) == Status::ok);
    assert(table.bytes() == 0);
}

Status large_requirements(void *raw, Axis axis, Range range, AxisRequirements *out, ReadCounters *) noexcept {
    const size_t count = *static_cast<const size_t *>(raw);
    if (axis != Axis::row || !range_fits(range,count) || !out) return Status::invalid_argument;
    *out = {size_t(range.count),size_t(range.count),4*size_t(range.count)};
    return Status::ok;
}

Status large_names(void *raw, Axis axis, Range range, AxisBuffers b, AxisRequirements *out,
                   ReadCounters *counts) noexcept {
    const auto status = large_requirements(raw,axis,range,out,counts);
    if (status != Status::ok) return status;
    const size_t count = *static_cast<const size_t *>(raw);
    if (b.row_capacity <= out->rows || b.field_capacity <= out->fields || b.text_capacity < out->text_bytes)
        return Status::capacity;
    for (size_t i = 0; i < range.count; ++i) {
        size_t ordinal = size_t(range.first)+i;
        if (count%2 == 0) ordinal = count-1-ordinal;
        for (size_t j = 0; j < 4; ++j) {
            b.text[4*i+j] = char('A'+ordinal%26);
            ordinal /= 26;
        }
        b.row_offsets[i] = i;
        b.field_offsets[i] = 4*i;
    }
    b.row_offsets[out->rows] = out->rows;
    b.field_offsets[out->fields] = out->text_bytes;
    return Status::ok;
}

void check_range_alignment() {
    constexpr size_t n = 131073;
    Catalog catalog;
    assert(catalog.reserve(3, size_t(24)<<20) == Status::ok);
    size_t sizes[] = {n,n-1,n};
    for (size_t i = 0; i < 3; ++i) {
        Source source{};
        source.context = &sizes[i]; source.info.rows = sizes[i];
        source.axis_requirements = large_requirements; source.read_axis_into = large_names;
        AxisTable table;
        assert(table.load(source, Axis::row, i+1, size_t(8)<<20) == Status::ok);
        assert(catalog.publish(i,AxisRole::cells,"capture",&table,i+1) == Status::ok);
    }
    Alignment evidence;
    uint64_t rows[2];
    assert(catalog.alignment_range(0,1,AxisRole::cells,true,{n-2,2},&evidence,rows,2,1) == Status::not_ready);
    assert(catalog.alignment_range(0,1,AxisRole::cells,true,{n-2,2},&evidence,rows,2) == Status::ok);
    assert(evidence.pairing == Pairing::partial && evidence.matched == n-1);
    assert(rows[0] == 0 && rows[1] == UINT64_MAX);
    for (size_t i = 0; i < 512; ++i) {
        assert(catalog.alignment_range(0,1,AxisRole::cells,true,{i,1},&evidence,rows,1) == Status::ok);
        assert(rows[0] == n-2-i);
    }
    assert(catalog.alignment_range(0,2,AxisRole::cells,true,{7,1},&evidence,rows,1) == Status::ok);
    assert(evidence.pairing == Pairing::ordered && rows[0] == 7);
    assert(catalog.alignment_range(0,1,AxisRole::cells,true,{7,1},&evidence,rows,1) == Status::ok);
    assert(evidence.pairing == Pairing::partial && rows[0] == n-9);
}

void check_cell_ids(const char *path) {
    constexpr size_t n = 12;
    const char *a[]{"AA", "AT", "GA"};
    const char *reordered[]{"GA", "AA", "AT"};
    const char *partial[]{"GA", "AA", "TA", nullptr};
    const char *duplicate[]{"AA", "AA", "GA"};
    const char *different[]{"CC", "CT"};
    const char *different_reordered[]{"CT", "CC"};
    const char *unconfirmed[]{"CC", "CG"};
    Catalog catalog;
    assert(catalog.reserve(n, 32*1024) == Status::ok);
    add(catalog, 1, partial, 4, AxisRole::cells, "capture_X", 2);
    add(catalog, 2, a, 3, AxisRole::cells, "capture_Y", 3);
    add(catalog, 3, reordered, 3, AxisRole::cells, nullptr, 4);
    add(catalog, 4, a, 3, AxisRole::cells, nullptr, 5);
    add(catalog, 5, duplicate, 3, AxisRole::cells, "capture_X", 6);
    add(catalog, 6, a, 3, AxisRole::cells, "capture_X", 7);
    add(catalog, 9, different, 2, AxisRole::cells, "capture_Z", 8);
    add(catalog, 10, different_reordered, 2, AxisRole::cells, nullptr, 9);
    add(catalog, 11, unconfirmed, 2, AxisRole::cells, nullptr, 10);
    assert(catalog.save(path) == Status::ok);
    Catalog restored;
    assert(restored.load(path, 32*1024) == Status::ok);
    Catalog *copies[]{&catalog,&restored};
    for (auto *table : copies) {
        const uint64_t extents[]{3,4,3,3,3,3,3,1,1,2,2,2};
        const size_t leaders[]{6,1,2,3,4,5,6,7,7,9,10,11};
        CellId ids[4];
        assert(table->cell_ids(1,{0,4},ids,4) == Status::not_ready);
        for (size_t i = 0; i < n; ++i)
            assert(table->bind_cell_source(i,leaders[i],extents[i]) == Status::ok);
        assert(table->prepare_cell_ids() == Status::ok);
        assert(table->cell_ids(1,{0,4},ids,4) == Status::ok);
        assert(ids[0].source == 0 && ids[0].row == 2 && ids[1].source == 0 && ids[1].row == 0);
        assert(ids[2].source == 1 && ids[2].row == 2 && ids[3].source == 1 && ids[3].row == 3);
        size_t count = 0;
        assert(table->cell_sources(ids[0],nullptr,0,&count) == Status::ok && count == 3);
        assert(table->cell_sources(ids[0],ids,2,&count) == Status::capacity && count == 3);
        assert(table->cell_sources(ids[0],ids,4,&count) == Status::ok && count == 3);
        assert(ids[0].source == 0 && ids[0].row == 2 && ids[1].source == 1 && ids[1].row == 0);
        assert(ids[2].source == 6 && ids[2].row == 2);
        assert(table->cell_sources({1,0},nullptr,0,&count) == Status::invalid_argument);
        assert(table->cell_ids(2,{0,1},ids,4) == Status::ok && ids[0].source == 2);
        assert(table->cell_ids(4,{0,1},ids,4) == Status::ok && ids[0].source == 3 && ids[0].row == 1);
        assert(table->cell_ids(5,{0,1},ids,4) == Status::ok && ids[0].source == 5);
        assert(table->cell_ids(8,{0,1},ids,4) == Status::ok && ids[0].source == 7);
        assert(table->cell_ids(10,{0,1},ids,4) == Status::ok && ids[0].source == 9 && ids[0].row == 1);
        assert(table->cell_ids(11,{0,1},ids,4) == Status::ok && ids[0].source == 11);
    }
    assert(unlink(path) == 0);
}

void check_numeric_cell_axes() {
    const char *a[]{"0", "17", "04"};
    const char *permuted[]{"04", "0", "17"};
    const char *partial[]{"17", "95"};
    const char *mixed[]{"17", "named"};
    Catalog table;
    assert(table.reserve(9, 32*1024) == Status::ok);
    add(table, 0, a, 3, AxisRole::cells, nullptr, 1);
    add(table, 1, permuted, 3, AxisRole::cells, nullptr, 2);
    add(table, 2, partial, 2, AxisRole::cells, nullptr, 3);
    add(table, 3, a, 3, AxisRole::cells, "capture_A", 4);
    add(table, 4, permuted, 3, AxisRole::cells, "capture_A", 5);
    add(table, 5, partial, 2, AxisRole::cells, "capture_A", 6);
    add(table, 6, a, 3, AxisRole::cells, "capture_B", 7);
    add(table, 7, mixed, 2, AxisRole::cells, nullptr, 8);
    add(table, 0, a, 3, AxisRole::features, nullptr, 9);
    add(table, 1, permuted, 3, AxisRole::features, nullptr, 10);

    Alignment evidence;
    uint64_t rows[3];
    const size_t unrelated[]{1,2,3,7};
    for (size_t right : unrelated) {
        assert(table.alignment(0,right,AxisRole::cells,false,&evidence,rows,3) == Status::ok);
        assert(evidence.pairing == Pairing::unrelated && !evidence.corroborated && !evidence.matched);
        assert(rows[0] == UINT64_MAX && rows[1] == UINT64_MAX && rows[2] == UINT64_MAX);
    }
    assert(table.alignment(0,0,AxisRole::cells,true,&evidence,rows,3) == Status::ok);
    assert(evidence.pairing == Pairing::ordered && evidence.corroborated && rows[1] == 1);
    assert(table.alignment(0,1,AxisRole::features,false,&evidence,rows,3) == Status::ok);
    assert(evidence.pairing == Pairing::permuted && rows[0] == 1 && rows[1] == 2 && rows[2] == 0);
    assert(table.alignment(3,4,AxisRole::cells,true,&evidence,rows,3) == Status::ok);
    assert(evidence.pairing == Pairing::permuted && evidence.corroborated && evidence.matched == 3);
    assert(table.alignment(3,5,AxisRole::cells,true,&evidence,rows,3) == Status::ok);
    assert(evidence.pairing == Pairing::partial && evidence.corroborated && evidence.matched == 1);
    assert(rows[0] == UINT64_MAX && rows[1] == 0 && rows[2] == UINT64_MAX);
    assert(table.alignment(3,6,AxisRole::cells,false,&evidence,rows,3) == Status::ok);
    assert(evidence.pairing == Pairing::conflict);

    const uint64_t extents[]{3,3,2,3,3,2,3,2,3};
    for (size_t i = 0; i < 9; ++i)
        assert(table.bind_cell_source(i,i == 8 ? 0 : i,extents[i]) == Status::ok);
    assert(table.prepare_cell_ids() == Status::ok);
    CellId id;
    assert(table.cell_ids(1,{1,1},&id,1) == Status::ok && id.source == 1 && id.row == 1);
    assert(table.cell_ids(2,{0,1},&id,1) == Status::ok && id.source == 2 && id.row == 0);
    assert(table.cell_ids(4,{1,1},&id,1) == Status::ok && id.source == 3 && id.row == 0);
    assert(table.cell_ids(5,{0,1},&id,1) == Status::ok && id.source == 3 && id.row == 1);
    assert(table.cell_ids(6,{0,1},&id,1) == Status::ok && id.source == 6 && id.row == 0);
    assert(table.cell_ids(8,{1,1},&id,1) == Status::ok && id.source == 0 && id.row == 1);
}

void check_borrowed_axes(const char *path) {
    const char *a[]{"0", "17", "04"}, *b[]{"04", "0", "17"};
    Catalog archive;
    assert(archive.reserve(2, 4096) == Status::ok);
    add(archive,0,a,3,AxisRole::cells,"capture",2);
    add(archive,1,b,3,AxisRole::cells,"capture",4);
    const auto *first = archive.axis_table(0,AxisRole::cells,2);
    const auto *second = archive.axis_table(1,AxisRole::cells,4);
    assert(first && second && first->rows() == 3 && second->rows() == 3);
    {
        Catalog session;
        assert(session.reserve(2, 4096) == Status::ok);
        const auto initial_bytes = session.bytes();
        assert(session.borrow_axis(0,AxisRole::cells,"capture",*first,11,101) == Status::ok);
        assert(session.borrow_axis(1,AxisRole::cells,"capture",*second,12,102) == Status::ok);
        assert(session.bytes() == initial_bytes);
        assert(!session.axis_table(0,AxisRole::cells,100));
        assert(session.source_generation(0,AxisRole::cells,101) == 11);
        assert(!session.source_generation(1,AxisRole::cells,101));
        assert(session.bind_cell_source(0,0,3) == Status::ok);
        assert(session.bind_cell_source(1,1,3) == Status::ok);
        assert(session.prepare_cell_ids() == Status::ok);
        CellId id;
        assert(session.cell_ids(1,{1,1},&id,1) == Status::ok && id.source == 0 && id.row == 0);
        assert(session.save(path,102,session.serialized_bytes(102)) == Status::ok);
    }
    assert(archive.source_generation(0,AxisRole::cells,2) == 1);
    assert(archive.source_generation(1,AxisRole::cells,4) == 2);
    Catalog restored;
    const uint64_t generations[]{11,12};
    assert(restored.load(path,4096,generations,2) == Status::ok);
    Alignment evidence;
    uint64_t rows[3];
    assert(restored.alignment(0,1,AxisRole::cells,true,&evidence,rows,3,101) == Status::not_ready);
    assert(restored.alignment(0,1,AxisRole::cells,true,&evidence,rows,3,102) == Status::ok);
    assert(evidence.pairing == Pairing::permuted && evidence.revision == 102 && evidence.generation == 11);
    assert(rows[0] == 1 && rows[1] == 2 && rows[2] == 0);
    const uint64_t stable_generations[]{21,22};
    const auto storage_generation = [](const void *context, size_t i) noexcept {
        return static_cast<const uint64_t *>(context)[i];
    };
    assert(restored.save(path,102,restored.serialized_bytes(102),storage_generation,stable_generations) == Status::ok);
    assert(restored.source_generation(0,AxisRole::cells) == 11);
    Catalog stable;
    assert(stable.load(path,4096,stable_generations,2) == Status::ok);
    assert(stable.source_generation(0,AxisRole::cells) == 21);
    assert(unlink(path) == 0);
}

Status annotation_schema(void *, Axis, AxisBuffers b, AxisRequirements *out) noexcept {
    *out = {1, 1, 5};
    if (b.text) {
        memcpy(b.text,"label",5);
        b.row_offsets[0] = b.field_offsets[0] = 0;
        b.row_offsets[1] = 1; b.field_offsets[1] = 5;
    }
    return Status::ok;
}

Status annotation(void *, Axis, const char *name, Range r, AnnotationBuffers b,
                  AnnotationRequirements *out) noexcept {
    if (strcmp(name,"label")) return Status::invalid_argument;
    *out = {size_t(r.count),0,ScalarType::invalid,AnnotationKind::text,true,true,false};
    auto *p = static_cast<char *>(b.values);
    if (p) b.offsets[0] = 0;
    for (size_t i = 0; i < r.count; ++i) {
        const unsigned j = unsigned(r.first+i);
        if (j%3 == 2) {
            if (p) p[out->value_bytes] = char('a'+j%26);
            ++out->value_bytes;
        }
        if (p) {
            b.validity[i] = uint8_t(j%3 != 0);
            b.offsets[i+1] = out->value_bytes;
        }
    }
    return Status::ok;
}

void check_annotation_store(const char *path) {
    alignas(8) char workspace[24*1024];
    Source source{};
    source.info.rows = 1500;
    source.annotation_schema = annotation_schema;
    source.annotation = annotation;
    assert(save_annotations(path,source,Axis::row,123,workspace,sizeof(workspace)) == Status::ok);
    AxisRequirements names;
    assert(stored_annotation_schema(path,123,{},&names) == Status::ok && names.rows == 1 && names.text_bytes == 5);
    assert(stored_annotation_schema(path,456,{},&names) == Status::stale);
    uint8_t validity[4];
    uint64_t offsets[5];
    char values[2];
    AnnotationRequirements req;
    const Range range{1022,4};
    assert(stored_annotation(path,123,"label",range,{},&req) == Status::ok);
    assert(req.rows == 4 && req.value_bytes == 2 && req.categorical && req.ordered);
    const AnnotationBuffers b{values,sizeof(values),offsets,5,validity,4};
    assert(stored_annotation(path,123,"label",range,b,&req) == Status::ok);
    auto overlap = b;
    overlap.values = validity;
    assert(stored_annotation(path,123,"label",range,overlap,&req) == Status::invalid_argument);
    assert(validity[0] && !validity[1] && validity[2] && validity[3]);
    assert(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 1 && offsets[3] == 1 && offsets[4] == 2);
    assert(values[0] == char('a'+1022%26) && values[1] == char('a'+1025%26));
    assert(unlink(path) == 0);
}

} // namespace

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *path = argv[1];
    const char *a[]{"AA-1", "AT-1", "GA-1"};
    const char *b[]{"GA-1", "AA-1", "AT-1"};
    const char *c[]{"AT-1", "GG-1", nullptr};
    const char *d[]{"AA-1", "AT-1", "AA-1"};
    const char *e[]{"EN1", "EN2", "EN3"};
    const char *f[]{"EN3", "EN2", "EN1"};
    Catalog table;
    assert(table.reserve(6, 32*1024) == Status::ok);
    add(table, 0, a, 3, AxisRole::cells, "capture_A", 2);
    add(table, 1, b, 3, AxisRole::cells, "capture_A", 3);
    add(table, 2, c, 3, AxisRole::cells, nullptr, 4);
    add(table, 3, d, 3, AxisRole::cells, nullptr, 5);
    add(table, 4, a, 3, AxisRole::cells, "capture_B", 6);
    add(table, 5, a, 3, AxisRole::cells, nullptr, 7);
    add(table, 0, e, 3, AxisRole::features, "capture_A", 8);
    add(table, 4, f, 3, AxisRole::features, "capture_B", 9);

    Alignment align;
    uint64_t rows[3];
    assert(table.alignment(0, 1, AxisRole::cells, true, &align, rows, 3, 2) == Status::not_ready);
    assert(table.alignment(0, 1, AxisRole::cells, true, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::permuted && align.corroborated && align.matched == 3);
    assert(rows[0] == 1 && rows[1] == 2 && rows[2] == 0);
    assert(table.alignment(0, 2, AxisRole::cells, false, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::partial && !align.corroborated && align.matched == 1);
    assert(rows[0] == UINT64_MAX && rows[1] == 0 && rows[2] == UINT64_MAX);
    assert(table.alignment(0, 3, AxisRole::cells, false, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::conflict && align.matched == 0);
    assert(table.alignment(0, 4, AxisRole::cells, false, &align) == Status::ok);
    assert(align.pairing == Pairing::conflict && align.matched == 0);
    assert(table.alignment(0, 5, AxisRole::cells, false, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::ordered && align.matched == 3);
    assert(table.alignment(0, 5, AxisRole::cells, true, &align, rows, 3) == Status::not_ready);
    assert(rows[0] == UINT64_MAX && rows[1] == UINT64_MAX && rows[2] == UINT64_MAX);
    assert(table.alignment(0, 4, AxisRole::features, false, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::permuted && rows[0] == 2 && rows[1] == 1 && rows[2] == 0);

    uint64_t row_offsets[4], field_offsets[4];
    char text[12];
    AxisRequirements result;
    const AxisBuffers buffers{row_offsets, 4, field_offsets, 4, text, sizeof(text)};
    assert(table.read_axis(2, AxisRole::cells, {1, 2}, buffers, &result) == Status::ok);
    assert(result.rows == 2 && result.fields == 1 && result.text_bytes == 4);
    assert(row_offsets[0] == 0 && row_offsets[1] == 1 && row_offsets[2] == 1);
    assert(field_offsets[0] == 0 && field_offsets[1] == 4 && !memcmp(text, "GG-1", 4));

    const uint64_t bytes = table.serialized_bytes(8);
    assert(bytes && bytes < table.serialized_bytes());
    assert(table.save(path, 8, bytes-1) == Status::capacity);
    assert(table.save(path, 8, bytes) == Status::ok);
    Catalog stale;
    const uint64_t generations[] = {7, 2, 3, 4, 5, 6};
    assert(stale.load(path, 32*1024, generations, 6) == Status::stale);
    assert(stale.source_count() == 0);
    Catalog restored;
    assert(restored.load(path, 32*1024) == Status::ok);
    assert(restored.serialized_bytes() == bytes);
    assert(restored.source_count() == 6);
    assert(!strcmp(restored.capture_id(0),"capture_A"));
    assert(!restored.capture_id(5));
    assert(restored.alignment(0, 4, AxisRole::features, false, &align, rows, 3) == Status::not_ready);
    assert(restored.alignment(0, 1, AxisRole::cells, true, &align, rows, 3) == Status::ok);
    assert(align.pairing == Pairing::permuted && rows[0] == 1 && rows[1] == 2 && rows[2] == 0);
    assert(truncate(path, 27) == 0);
    Catalog corrupt;
    assert(corrupt.load(path, 32*1024) == Status::invalid_data);
    assert(corrupt.source_count() == 0);
    assert(unlink(path) == 0);
    check_annotation_store(path);
    check_range_alignment();
    check_cell_ids(path);
    check_numeric_cell_axes();
    check_borrowed_axes(path);
}
