#include "bundle.hh"
#include "parts.hh"
#include <Cellerator/io/autoload_catalog.hh>
#include <Cellerator/io/native.hh>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace cellerator::io;
using namespace cellerator::io::native;

void require(bool v, const char *why) {
    if (!v) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
}

PartInfo write(const char *path, PartLayout model, uint64_t row_begin, uint64_t revision,
               IndexPacking columns, RowPacking rows = {}) {
    constexpr uint64_t ptr[]{0, 1, 4};
    constexpr uint32_t cols[]{2, 1, 1, 2};
    constexpr uint16_t data[]{0x8000, 0x3c00, 0, 0x4030};
    MatrixView view{{{row_begin,2},{0,4}}, Layout::csr, ScalarType::f16, ScalarType::u32,
        ScalarType::u64, Validation::source_verified, data, cols, ptr, 0, 0, 4};
    PartInfo info{0,99,0,{row_begin,2},4,14,21,0,Validation::source_verified,model};
    PackRequirements requirements;
    const cellerator::layout::SlicedEllPackOptions options{1, 2, true, true};
    require(pack_requirements(view, model, options, &requirements, columns, rows) == Status::ok, "size part");
    alignas(part_alignment) unsigned char packed[512], scratch[512];
    require(requirements.payload_bytes <= sizeof(packed) && requirements.workspace_bytes <= sizeof(scratch), "test size");
    require(pack(view, &info, options, scratch, sizeof(scratch), packed, sizeof(packed), columns, rows) == Status::ok, "pack");
    require(info.compact_columns == (columns == IndexPacking::automatic) &&
        info.column_base == (info.compact_columns ? 1u : 0u), "record the requested column encoding");
    if (model == PartLayout::sliced_ell) {
        cellerator::tensor::base::device::SlicedEllView sell;
        const uint32_t *order = nullptr;
        uint32_t wide[4]{}, restored_order[2]{};
        require(bind_sell(info, packed, sizeof(packed), &sell, &order, wide, 4, restored_order, 2) == Status::ok &&
            order[0] == 1 && order[1] == 0 && sell.slice_slot_offsets[1] == 3, "bind original Cellerator slice layout");
    }
    require(seal_part(&info, packed, sizeof(packed), revision) == Status::ok, "seal private revision");
    require(write_part(path, info, packed, info.bytes) == Status::ok, "write native part");
    require(write_part(path, info, packed, info.bytes) == Status::stale, "immutable part");
    PartInfo loaded;
    require(read_part_info(path, &loaded) == Status::ok && loaded.revision == revision &&
        loaded.bytes == info.bytes && loaded.column_base == info.column_base &&
        loaded.compact_columns == info.compact_columns,
        "read cold part descriptor");
    require(read_part(path, &loaded, packed, sizeof(packed)) == Status::ok, "read native payload");
    ReadPlan small;
    require(read_rows_requirements(path, loaded, {row_begin+1,1}, &small) == Status::ok &&
        small.entries == 3 && small.block.rows.first == row_begin+1,
        "read only row offset requirements from disk");
    uint64_t offsets[3]; uint32_t indices[4]; uint16_t values[4];
    Buffers output{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)};
    MatrixView logical;
    require(read_rows(info, packed, sizeof(packed), info.rows, output, &logical) == Status::ok &&
        logical.validation == Validation::source_verified && logical.block.rows.first == row_begin &&
        !std::memcmp(data, values, sizeof(data)) && !std::memcmp(cols, indices, sizeof(cols)) &&
        !std::memcmp(ptr, offsets, sizeof(ptr)), "round trip exact values, row order, duplicate and explicit zeros");
    return info;
}

void damage_payload(const char *path, off_t offset) {
    const int fd = ::open(path,O_RDWR);
    struct stat identity{};
    unsigned char byte = 0;
    require(fd >= 0 && ::fstat(fd,&identity) == 0 && ::pread(fd,&byte,1,offset) == 1,
        "read the payload byte and its file timestamps");
    byte ^= 0x80;
    const timespec timestamps[]{identity.st_atim,identity.st_mtim};
    require(::pwrite(fd,&byte,1,offset) == 1 && ::futimens(fd,timestamps) == 0 && ::close(fd) == 0,
        "damage the payload and restore modification time");
}

void check_verification(const char *source, const char *path, const char *replacement, const PartInfo &info) {
    namespace disk = cellerator::io::native::detail;
    alignas(part_alignment) unsigned char packed[512], restored[512];
    PartInfo loaded;
    require(read_part(source,&loaded,packed,sizeof(packed)) == Status::ok,"prepare exact persisted pack bytes");
    constexpr uint64_t now = 10000000;
    constexpr uint64_t expiry = now+disk::verification_lifetime_ns;
    disk::Verification written{};
    require(disk::write_part(path,info,packed,info.bytes,&written,now) == Status::ok &&
        written.expires_ns == expiry,"newly written part carries its verification receipt");
    disk::Verification observed{};
    require(disk::read_part(path,info,restored,sizeof(restored),&observed,now) == Status::ok &&
        observed.expires_ns == expiry && std::memcmp(packed,restored,info.bytes) == 0,
        "a new reader verifies the exact part before issuing its first receipt");

    ReadPlan plan;
    const Range second{info.rows.first+1,1};
    require(!disk::csr_row_read_scratch(info,second,3),
        "leave tiny packs on the whole-part route");
    require(disk::read_rows_requirements(path,info,second,&plan,written,expiry-1) == Status::ok &&
        plan.entries == 3 && plan.block.rows.first == second.first,
        "size an interior row through a current receipt");
    require(disk::read_part(path,info,restored,sizeof(restored),&written,expiry-1) == Status::ok &&
        written.expires_ns == expiry && std::memcmp(packed,restored,info.bytes) == 0,
        "a verification hit preserves the bytes and the original deadline");
    require(disk::read_part(path,info,restored,sizeof(restored),&written,expiry) == Status::ok &&
        written.expires_ns == expiry+disk::verification_lifetime_ns,
        "a read at the deadline verifies the file again");

    PartInfo wrong = info;
    ++wrong.revision;
    auto other = written;
    bool invalidated = false;
    require(disk::read_part(path,wrong,restored,sizeof(restored),&other,expiry+1,&invalidated) == Status::stale &&
        invalidated,
        "a receipt does not bypass the expected part revision");

    size_t value_byte = info.bytes-1;
    if (info.layout == PartLayout::sliced_ell) {
        cellerator::tensor::base::device::SlicedEllView view;
        uint32_t columns[4];
        require(bind_sell(info,packed,sizeof(packed),&view,nullptr,columns,4) == Status::ok,
            "locate a stored Sliced-ELL value");
        value_byte = reinterpret_cast<unsigned char *>(view.val)-packed;
    }
    restored[value_byte] ^= 0x80;
    require(disk::payload_valid(info,restored,sizeof(restored)),
        "the changed FP16 value leaves the pack structure valid");
    require(copy_part(path,replacement) == Status::ok,"prepare a replacement inode with identical bytes");
    damage_payload(path,written.payload_offset+off_t(value_byte));
    observed = written;
    require(disk::read_part(path,info,restored,sizeof(restored),&observed,expiry+1) == Status::invalid_data &&
        read_part(path,&loaded,restored,sizeof(restored)) == Status::invalid_data,
        "in-place damage invalidates a current receipt even with unchanged mtime");
    observed = {};
    require(disk::read_part(path,info,restored,sizeof(restored),&observed,expiry+1) == Status::invalid_data &&
        !observed.expires_ns,"a first read of a damaged file cannot issue a receipt");

    require(::rename(replacement,path) == 0,"swap a clean replacement into the original path");
    observed = written;
    require(disk::read_part(path,info,restored,sizeof(restored),&observed,expiry+2) == Status::ok &&
        observed.expires_ns == expiry+2+disk::verification_lifetime_ns &&
        std::memcmp(packed,restored,info.bytes) == 0,
        "a new inode is always verified before serving its bytes");
    restored[value_byte] ^= 0x80;
    require(write_part(replacement,info,restored,info.bytes) == Status::ok &&
        ::rename(replacement,path) == 0,"write a self-consistent replacement with changed numeric data");
    require(disk::read_part(path,info,restored,sizeof(restored),&observed,expiry+3) == Status::stale,
        "the live receipt identifies the previously verified content, even with an unchanged descriptor");
    require(::unlink(path) == 0,"remove verification fixture");
}

void check_column_span(PartLayout model, const char *path, const char *wide_path) {
    constexpr uint64_t offsets[]{0, 1, 18, 19, 35};
    constexpr uint64_t rows = 4, columns = UINT32_MAX, start = 70000, entries = offsets[rows];
    constexpr uint32_t maximum_gene = uint32_t(columns-1);
    const uint32_t largest_delta = model == PartLayout::csr ? UINT16_MAX : UINT16_MAX-1u;
    uint32_t indices[entries];
    uint16_t values[entries];
    MatrixView view{{{start,rows},{0,columns}}, Layout::csr, ScalarType::f16, ScalarType::u32,
        ScalarType::u64, Validation::source_verified, values, indices, offsets, 0, 0, entries};
    const cellerator::layout::SlicedEllPackOptions options{2,4,true,true};
    alignas(part_alignment) unsigned char packed[1024], wide[1024], scratch[1024];

    for (const uint32_t delta : {largest_delta, largest_delta+1}) {
        const uint32_t base = maximum_gene-delta;
        for (uint64_t i = 0; i < entries; ++i) {
            indices[i] = i%3 ? base : maximum_gene;
            values[i] = i%3 ? 0x3c00 : 0;
        }
        PartInfo info{0,99,1,{start,rows},columns,14,21,0,Validation::source_verified,model};
        PartInfo wide_info = info;
        PackRequirements required{};
        require(pack_requirements(view,model,options,&required,IndexPacking::automatic) == Status::ok &&
            required.payload_bytes <= sizeof(packed) && required.workspace_bytes <= sizeof(scratch),
            "size the automatic column representation");
        require(pack(view,&info,options,scratch,required.workspace_bytes,packed,required.payload_bytes,
            IndexPacking::automatic) == Status::ok, "pack the upper index boundary");
        require(pack(view,&wide_info,options,scratch,sizeof(scratch),wide,sizeof(wide),IndexPacking::u32) == Status::ok,
            "pack the same rows in the wide representation");

        const bool compact = delta == largest_delta;
        require(info.compact_columns == compact && info.column_base == (compact ? base : 0),
            "choose the expected encoding at the delta boundary");
        require(!wide_info.compact_columns && !wide_info.column_base &&
            (compact ? info.bytes < wide_info.bytes : info.bytes == wide_info.bytes),
            "save bytes for compact columns and retain wide fallback size");
        require(std::memcmp(wide,"CELPRT02",8) == 0, "wide writer retains the legacy payload header");

        require(write_part(path,info,packed,info.bytes) == Status::ok &&
            write_part(wide_path,wide_info,wide,wide_info.bytes) == Status::ok,
            "persist both column encodings");
        struct stat compact_file{}, wide_file{};
        require(::stat(path,&compact_file) == 0 && ::stat(wide_path,&wide_file) == 0 &&
            (compact ? compact_file.st_size < wide_file.st_size : compact_file.st_size == wide_file.st_size),
            "persist the smaller payload inside the CellShard envelope");
        PartInfo disk{}, wide_disk{};
        require(read_part(path,&disk,packed,sizeof(packed)) == Status::ok &&
            read_part(wide_path,&wide_disk,wide,sizeof(wide)) == Status::ok &&
            disk.compact_columns == compact && disk.column_base == info.column_base &&
            wide_disk.bytes == wide_info.bytes && !wide_disk.compact_columns, "reopen compact and legacy descriptors");

        ReadPlan plan;
        require(read_rows_requirements(path,disk,{start+1,2},&plan) == Status::ok &&
            plan.entries == 18 && plan.index_bytes == 18*sizeof(uint32_t), "size a subrange without widening its data");
        if (compact) {
            PartInfo wrong = disk;
            --wrong.column_base;
            require(read_rows_requirements(path,wrong,{start+1,2},&plan) == Status::stale,
                "reject an expected descriptor with a different gene base");
        }
        uint64_t result_offsets[rows+1]{};
        uint32_t result_indices[entries]{};
        uint16_t result_values[entries]{};
        const Buffers out{result_values,result_indices,result_offsets,sizeof(result_values),
            sizeof(result_indices),sizeof(result_offsets)};
        MatrixView logical;
        require(read_rows(disk,packed,sizeof(packed),{start+1,2},out,&logical) == Status::ok &&
            logical.index == ScalarType::u32 && logical.entries == 18 && result_offsets[0] == 0 &&
            result_offsets[1] == 17 && result_offsets[2] == 18 &&
            std::memcmp(result_indices,indices+1,18*sizeof(uint32_t)) == 0, "widen a subrange in logical row order");
        require(read_rows(disk,packed,sizeof(packed),disk.rows,out,&logical) == Status::ok &&
            std::memcmp(result_offsets,offsets,sizeof(offsets)) == 0 &&
            std::memcmp(result_indices,indices,sizeof(indices)) == 0 &&
            std::memcmp(result_values,values,sizeof(values)) == 0,
            "preserve large unsigned gene ordinals, repeated indices and explicit zeros");

        if (model == PartLayout::sliced_ell) {
            cellerator::tensor::base::device::SlicedEllView expanded, baseline;
            const uint32_t *order = nullptr, *wide_order = nullptr;
            uint32_t wide_columns[36]{};
            require(disk.slots == 36 && wide_disk.slots == 36, "fixture creates one padding slot");
            if (compact) {
                require(bind_sell(disk,packed,sizeof(packed),&expanded,&order) == Status::capacity,
                    "compact physical bind requires caller-owned widening storage");
                require(bind_sell(disk,packed,sizeof(packed),&expanded,&order,wide_columns,disk.slots-1) == Status::capacity,
                    "compact physical bind requires capacity for padding too");
            }
            require(bind_sell(wide_disk,wide,sizeof(wide),&baseline,&wide_order) == Status::ok &&
                bind_sell(disk,packed,sizeof(packed),&expanded,&order,wide_columns,36) == Status::ok &&
                (!compact || expanded.col_idx == wide_columns) && order[0] == 1 && order[1] == 3 &&
                std::memcmp(order,wide_order,rows*sizeof(uint32_t)) == 0 &&
                std::memcmp(expanded.col_idx,baseline.col_idx,36*sizeof(uint32_t)) == 0 &&
                expanded.col_idx[33] == UINT32_MAX,
                "restore physical ordering and translate compact padding to the execution sentinel");
        }
        require(::unlink(path) == 0 && ::unlink(wide_path) == 0, "clear encoded fixtures for the next boundary");
    }
}

struct RowFixture {
    uint64_t first = uint64_t(1)<<42;
    std::vector<uint64_t> offsets{0};
    std::vector<uint32_t> indices;
    std::vector<uint16_t> values;

    void add(uint64_t entries) {
        const auto row = offsets.size()-1;
        for (uint64_t j = 0; j < entries; ++j) {
            indices.push_back(70000+uint32_t((17*row+3*j)%127));
            values.push_back(j%3 ? uint16_t(0x3c00+(row%2048)) : uint16_t(0));
        }
        offsets.push_back(indices.size());
    }

    MatrixView view() const {
        return {{{first,offsets.size()-1},{0,70200}},Layout::csr,ScalarType::f16,ScalarType::u32,
            ScalarType::u64,Validation::source_verified,values.data(),indices.data(),offsets.data(),0,0,indices.size()};
    }

    PartInfo describe(PartLayout layout) const {
        return {0,99,3,view().block.rows,view().block.columns.count,14,21,0,Validation::source_verified,layout};
    }
};

struct TestStorage {
    void *data = nullptr;
    explicit TestStorage(size_t bytes) {
        if (bytes) require(::posix_memalign(&data,part_alignment,bytes) == 0, "allocate test storage");
    }
    ~TestStorage() { std::free(data); }
    TestStorage(const TestStorage &) = delete;
    TestStorage &operator=(const TestStorage &) = delete;
};

void check_row_reads(const char *path, const RowFixture &fixture, const PartInfo &info, const void *payload,
                     std::initializer_list<Range> ranges) {
    for (const auto range : ranges) {
        const auto first = fixture.offsets[range.first];
        const auto entries = fixture.offsets[range.first+range.count]-first;
        const Range logical{fixture.first+range.first,range.count};
        ReadPlan disk, memory;
        require(read_rows_requirements(path,info,logical,&disk) == Status::ok &&
            read_rows_requirements(info,payload,info.bytes,logical,&memory) == Status::ok &&
            disk.entries == entries && memory.entries == entries && disk.block.rows.first == logical.first &&
            memory.block.rows.first == logical.first, "size the same partial row read from file and memory");
        std::vector<uint16_t> values(entries);
        std::vector<uint32_t> indices(entries);
        std::vector<uint64_t> offsets(range.count+1);
        const Buffers out{values.data(),indices.data(),offsets.data(),entries*sizeof(uint16_t),
            entries*sizeof(uint32_t),offsets.size()*sizeof(uint64_t)};
        MatrixView view;
        require(read_rows(info,payload,info.bytes,logical,out,&view) == Status::ok &&
            view.entries == entries && view.block.rows.first == logical.first &&
            view.value == ScalarType::f16 && view.index == ScalarType::u32 && view.offset == ScalarType::u64,
            "read canonical rows at a high global origin");
        for (uint64_t r = 0; r <= range.count; ++r)
            require(offsets[r] == fixture.offsets[range.first+r]-first, "recover each row boundary");
        for (uint64_t j = 0; j < entries; ++j)
            require(indices[j] == fixture.indices[first+j] && values[j] == fixture.values[first+j],
                "recover shuffled rows, feature ordinals and value bits");
    }
}

struct PackedRows {
    PackRequirements requirements{};
    PartInfo info;
    TestStorage payload, scratch;

    static PackRequirements size(MatrixView v, PartLayout model, cellerator::layout::SlicedEllPackOptions options,
                                 IndexPacking columns, RowPacking rows) {
        PackRequirements required{};
        require(pack_requirements(v,model,options,&required,columns,rows) == Status::ok, "size the selected row encoding");
        return required;
    }

    PackedRows(const RowFixture &fixture, PartLayout model, cellerator::layout::SlicedEllPackOptions options,
               RowPacking rows, IndexPacking columns = IndexPacking::automatic)
        : requirements(size(fixture.view(),model,options,columns,rows)), info(fixture.describe(model)),
          payload(requirements.payload_bytes), scratch(requirements.workspace_bytes) {
        require(pack(fixture.view(),&info,options,scratch.data,requirements.workspace_bytes,
            payload.data,requirements.payload_bytes,columns,rows) == Status::ok, "pack the selected row encoding");
    }
};

void check_row_disk(const char *path, const RowFixture &fixture, const PackedRows &pack,
                    std::initializer_list<Range> ranges) {
    require(write_part(path,pack.info,pack.payload.data,pack.info.bytes) == Status::ok, "persist the row encoding");
    PartInfo info{};
    TestStorage payload(pack.info.bytes);
    require(read_part(path,&info,payload.data,pack.info.bytes) == Status::ok && info.rows.first == fixture.first &&
        info.rows.count == fixture.offsets.size()-1 && info.row_window == pack.info.row_window &&
        info.compact_row_maps == pack.info.compact_row_maps && info.compact_row_offsets == pack.info.compact_row_offsets,
        "read the persisted row encoding and its global row range");
    check_row_reads(path,fixture,info,payload.data,ranges);
    require(::unlink(path) == 0, "clear fixture for the next encoding");
}

void check_physical_rows(const PackedRows &baseline, const PackedRows &encoded) {
    using cellerator::tensor::base::device::SlicedEllView;
    const auto &info = encoded.info;
    const auto rows = info.rows.count;
    std::vector<uint32_t> old_columns(baseline.info.slots), new_columns(info.slots), new_order(rows);
    SlicedEllView wide, compact;
    const uint32_t *wide_order = nullptr, *compact_order = nullptr;
    require(bind_sell(baseline.info,baseline.payload.data,baseline.info.bytes,&wide,&wide_order,
        old_columns.data(),old_columns.size()) == Status::ok, "bind the reference SELL rows");
    if (info.compact_row_maps && rows) {
        require(bind_sell(info,encoded.payload.data,info.bytes,&compact,nullptr,new_columns.data(),new_columns.size()) ==
            Status::ok, "bind execution without requesting a physical-to-logical map");
        require(bind_sell(info,encoded.payload.data,info.bytes,&compact,&compact_order,new_columns.data(),new_columns.size(),
            new_order.data(),rows-1) == Status::capacity, "require enough caller storage to widen the physical map");
    }
    require(bind_sell(info,encoded.payload.data,info.bytes,&compact,&compact_order,new_columns.data(),new_columns.size(),
        new_order.data(),rows) == Status::ok && wide.slice_count == compact.slice_count &&
        baseline.info.slots == info.slots && (!info.compact_row_maps || compact_order == new_order.data()),
        "bind the packed rows into the standard execution layout");
    for (uint64_t row = 0; row < rows; ++row)
        require(wide_order[row] == compact_order[row], "recover the wide reference physical ordering");
    for (unsigned s = 0; s < wide.slice_count; ++s)
        require(wide.slice_row_offsets[s] == compact.slice_row_offsets[s] &&
            wide.slice_slot_offsets[s] == compact.slice_slot_offsets[s] && wide.slice_widths[s] == compact.slice_widths[s],
            "preserve slice boundaries and geometry");
    if (info.slots)
        require(std::memcmp(wide.col_idx,compact.col_idx,info.slots*sizeof(uint32_t)) == 0 &&
            std::memcmp(wide.val,compact.val,info.slots*sizeof(uint16_t)) == 0, "preserve physical padding and values");
}

void check_row_metadata(const char *path) {
    RowFixture fixture;
    constexpr uint64_t count = 263, anchors = (count-1)/32;
    constexpr uint64_t prefix_saving = (count+1)*8-2*(count-anchors-1)-4*anchors;
    for (uint64_t row = 0; row < count; ++row) fixture.add((row*17+2)%5);
    for (const auto model : {PartLayout::csr,PartLayout::sliced_ell}) {
        for (const unsigned window : {1u,256u,257u}) {
            const bool sell = model == PartLayout::sliced_ell;
            if (!sell && window != 1) continue;
            const cellerator::layout::SlicedEllPackOptions options{8,window,window != 1,true};
            const PackedRows baseline(fixture,model,options,{});
            for (const auto rows : {RowPacking{true,false},RowPacking{false,true},RowPacking{true,true}}) {
                const PackedRows encoded(fixture,model,options,rows);
                const bool compact_maps = rows.compact_row_maps && sell;
                const bool compact_offsets = rows.compact_row_offsets;
                const auto &info = encoded.info;
                require(info.compact_row_maps == compact_maps && info.compact_row_offsets == compact_offsets &&
                    info.row_window == (compact_maps && window != 1 ? window : 0), "select each row codec independently");
                const unsigned rank_width = window == 1 ? 0u : window <= 256 ? 1u : 2u;
                const size_t map_saving = compact_maps ? (8-2*rank_width)*count : 0;
                require(info.bytes+map_saving+(compact_offsets ? prefix_saving : 0) == baseline.info.bytes,
                    "row metadata bytes match the encoded maps and anchored prefix");
                require(std::memcmp(encoded.payload.data,compact_maps || compact_offsets ? "CELPRT04" : "CELPRT03",8) == 0,
                    "tag current and earlier compact column formats");
                check_row_disk(path,fixture,encoded,{{254,9},{31,3},{256,2},{4,1},{0,1},{63,4},{263,0}});
                if (sell) check_physical_rows(baseline,encoded);
            }
        }
    }
}

void check_corrupt_row_metadata(const char *path) {
    RowFixture fixture;
    constexpr uint64_t count = 263;
    for (uint64_t row = 0; row < count; ++row) fixture.add((row+2)%5);
    const PackedRows encoded(fixture,PartLayout::sliced_ell,{8,256,true,true},{true,true});
    const auto &info = encoded.info;
    size_t prefix = 0;
    require(cellerator::io::native::detail::prefix_offset(info,&prefix) && prefix >= 2*count,
        "locate the row metadata byte streams");
    auto *bytes = static_cast<unsigned char *>(encoded.payload.data);
    auto *forward = bytes+prefix-2*count;
    const auto rank = forward[256];
    forward[256] = 255;
    require(write_part(path,info,bytes,info.bytes) == Status::invalid_argument,
        "reject a rank outside the final short ordering window");
    forward[256] = rank;
    const auto a = bytes[prefix], b = bytes[prefix+1];
    bytes[prefix] = bytes[prefix+1] = 255;
    require(write_part(path,info,bytes,info.bytes) == Status::invalid_argument,
        "reject an anchored delta beyond the part's total entries");
    bytes[prefix] = a; bytes[prefix+1] = b;
    check_row_disk(path,fixture,encoded,{{31,2},{256,2}});
}

void check_large_row_positions(const char *path) {
    RowFixture fixture;
    constexpr uint64_t rows = 65573;
    for (uint64_t row = 0; row < rows; ++row) fixture.add((row*17+2)%5);
    for (const unsigned window : {256u,65536u,65537u}) {
        const cellerator::layout::SlicedEllPackOptions options{8,window,true,true};
        const PackedRows baseline(fixture,PartLayout::sliced_ell,options,{},IndexPacking::u32);
        const PackedRows encoded(fixture,PartLayout::sliced_ell,options,{true,true},IndexPacking::u32);
        require(encoded.info.compact_row_maps == (window <= 65536) &&
            encoded.info.row_window == (window <= 65536 ? window : 0) && encoded.info.compact_row_offsets,
            "use window-local row ranks beyond 65535 cells and fall back only on an oversized sort window");
        check_row_disk(path,fixture,encoded,{{65533,8},{65569,4},{255,3},{65535,1},{65536,1},{32767,5}});
        check_physical_rows(baseline,encoded);
    }
}

void check_anchored_prefix(const char *path) {
    for (const auto model : {PartLayout::csr,PartLayout::sliced_ell}) {
        for (const auto length : {0u,65535u,65536u}) {
            RowFixture fixture;
            for (unsigned row = 0; row < 66; ++row)
                fixture.add(row == 0 ? length : row == 31 ? 5 : row == 40 ? 3 : row == 65 ? 65536 : 0);
            const cellerator::layout::SlicedEllPackOptions options{1,32,true,true};
            const PackedRows baseline(fixture,model,options,{},IndexPacking::u32);
            const PackedRows encoded(fixture,model,options,{false,true},IndexPacking::u32);
            const bool compact = length <= UINT16_MAX;
            require(encoded.info.compact_row_offsets == compact &&
                (compact ? encoded.info.bytes < baseline.info.bytes : encoded.info.bytes == baseline.info.bytes),
                "fall back for an interior overflow while allowing larger anchors and final-row counts");
            check_row_disk(path,fixture,encoded,{{1,1},{31,10},{63,3},{32,1},{0,1},{66,0}});
        }
        RowFixture empty;
        const PackedRows no_rows(empty,model,{1,1,false,true},{true,true});
        check_row_disk(path,empty,no_rows,{{0,0}});
        for (unsigned row = 0; row < 35; ++row) empty.add(0);
        const PackedRows no_entries(empty,model,{8,1,false,true},{true,true});
        check_row_disk(path,empty,no_entries,{{31,4},{0,35}});
    }
}

void check_empty_and_overflow() {
    uint64_t offsets[2]{0,1};
    uint32_t indices[]{0};
    double values[]{65536};
    MatrixView view{{{0,1},{0,1}},Layout::csr,ScalarType::f64,ScalarType::u32,ScalarType::u64,
        Validation::source_verified,values,indices,offsets,0,0,1};
    alignas(part_alignment) unsigned char packed[512], scratch[512];
    for (const auto model : {PartLayout::csr,PartLayout::sliced_ell}) {
        PartInfo part{0,1,1,{0,1},1,1,2,0,Validation::source_verified,model};
        const cellerator::layout::SlicedEllPackOptions opts{16,256,false,true};
        require(pack(view,&part,opts,scratch,sizeof(scratch),packed,0) == Status::capacity,
            "insufficient pack output remains a capacity error");
        require(pack(view,&part,opts,scratch,sizeof(scratch),packed,sizeof(packed)) == Status::value_out_of_range,
            "finite overflow rejects both FP16 layouts");
        require(part.entries == 0 && part.bytes == 0, "failed pack cannot publish");

        auto empty = view;
        empty.block.rows = {0,0}; empty.entries = 0;
        part.rows = {0,0};
        require(pack(empty,&part,opts,scratch,sizeof(scratch),packed,sizeof(packed),IndexPacking::automatic) == Status::ok &&
            part.column_base == 0,
            "empty source descriptor can still be packed");
        ReadPlan plan;
        require(read_rows_requirements(part,packed,part.bytes,{0,0},&plan) == Status::ok &&
            plan.entries == 0 && plan.offset_bytes == 8, "empty part requirements");
    }
}

void check_short_csr(const char *path) {
    namespace disk = cellerator::io::native::detail;
    constexpr uint64_t row_begin = 20, rows = 113, per_row = 512;
    constexpr uint64_t total = rows*per_row;
    const cellerator::layout::SlicedEllPackOptions options{16,0,false,false};
    for (const auto type : {ScalarType::f16,ScalarType::i64,ScalarType::f64}) {
        const auto width = scalar_bytes(type);
        std::vector<uint64_t> offsets(rows+1);
        std::vector<uint32_t> indices(total);
        std::vector<uint64_t> value_words((total*width+7)/8);
        auto *values = reinterpret_cast<unsigned char *>(value_words.data());
        for (uint64_t row = 0; row <= rows; ++row) offsets[row] = row*per_row;
        // Leave an empty interior row and keep the original occurrences.
        offsets[33] = offsets[32];
        for (uint64_t i = 0; i < total; ++i) {
            indices[i] = 70000+uint32_t((i/2)%19);
            const uint64_t bits = i%7 ? 0xfedcba9876543210ull+i : 0;
            std::memcpy(values+i*width,&bits,width);
        }
        MatrixView input{{{row_begin,rows},{0,71000}},Layout::csr,type,ScalarType::u32,ScalarType::u64,
            Validation::source_verified,values,indices.data(),offsets.data(),0,0,total};
        for (const bool compact : {false,true}) {
            const auto encoding = compact ? IndexPacking::automatic : IndexPacking::u32;
            const RowPacking row_packing{false,compact};
            PackRequirements requirements;
            require(pack_requirements(input,PartLayout::csr,options,&requirements,encoding,row_packing) == Status::ok,
                "size CSR with short-read test data");
            TestStorage payload(requirements.payload_bytes);
            PartInfo part{0,99,1,{row_begin,rows},71000,14,21,0,Validation::source_verified,PartLayout::csr};
            require(pack(input,&part,options,nullptr,0,payload.data,requirements.payload_bytes,
                encoding,row_packing) == Status::ok && part.compact_columns == compact &&
                part.compact_row_offsets == compact, "publish test CSR layout");
            require(write_part(path,part,payload.data,part.bytes) == Status::ok,"seal test CSR file");
            require(!disk::csr_row_read_scratch(part,part.rows,part.entries),"whole CSR uses whole-part path");
            disk::Verification receipt;
            for (const Range relative : {Range{31,3},Range{32,1},Range{rows-1,1},Range{17,32},Range{0,rows}}) {
                const Range range{row_begin+relative.first,relative.count};
                const uint64_t first = offsets[relative.first], entries = offsets[relative.first+relative.count]-first;
                const size_t workspace = disk::csr_row_read_scratch(part,range,entries,relative.count == rows);
                if (relative.count == rows && part.bytes < disk::csr_direct_part_minimum_bytes) {
                    require(!workspace,"smaller whole CSR uses one staged transfer");
                    continue;
                }
                require(workspace && workspace <= part.bytes && workspace <= 256u<<10,
                    "size fixed bound for first use or receipt expiry");
                TestStorage scratch(workspace);
                std::vector<uint64_t> output_values((entries*width+7)/8);
                std::vector<uint32_t> output_indices(entries);
                uint64_t output_offsets[rows+1]{};
                Buffers output{output_values.data(),output_indices.data(),output_offsets,entries*width,
                    output_indices.size()*sizeof(uint32_t),sizeof(output_offsets)};
                MatrixView result;
                ReadCounters counters;
                bool bad = true;
                auto read = [&](uint64_t now, size_t cap) {
                    return disk::read_csr_rows(path,part,range,entries,output,scratch.data,cap,
                        &receipt,now,&result,&counters,&bad);
                };
                require(read(1,workspace-1) == Status::capacity && !bad,"short caller scratch does not invalidate a part");
                receipt = {};
                require(read(1,workspace) == Status::ok && !bad && result.entries == entries &&
                    result.value == type && result.block.rows.first == range.first &&
                    counters.backend_bytes == part.bytes && receipt.expires_ns > 1, "cold read checks the complete payload");
                const auto deadline = receipt.expires_ns;
                require(read(deadline-1,workspace) == Status::ok && !bad && receipt.expires_ns == deadline &&
                    counters.backend_bytes <= entries*(width+(compact ? 2 : 4))+
                        (compact ? (relative.count/disk::row_offset_group_size+2)*disk::max_prefix_group_bytes
                                 : (relative.count+1)*8) &&
                    counters.backend_reads <= 3,"warm receipt reads only selected CSR sections");
                require(output_offsets[0] == 0 && result.validation == Validation::source_verified,
                    "normalize row offsets and retain validation");
                for (uint64_t i = 0; i <= relative.count; ++i)
                    require(output_offsets[i] == offsets[relative.first+i]-first,"preserve all logical row lengths");
                if (entries) require(!std::memcmp(output_values.data(),values+first*width,entries*width) &&
                    !std::memcmp(output_indices.data(),indices.data()+first,entries*sizeof(uint32_t)),
                    "copy typed values and duplicate columns exactly");
                require(read(deadline,workspace) == Status::ok && !bad && counters.backend_bytes == part.bytes &&
                    receipt.expires_ns > deadline,"an expired short-read receipt rechecks the payload");
            }
            const Range range{row_begin,1};
            const auto workspace = disk::csr_row_read_scratch(part,range,per_row);
            TestStorage scratch(workspace);
            std::vector<uint64_t> output_values(per_row);
            uint32_t output_indices[per_row];
            uint64_t output_offsets[2];
            Buffers output{output_values.data(),output_indices,output_offsets,per_row*width,
                sizeof(output_indices),sizeof(output_offsets)};
            require(receipt.expires_ns && receipt.payload_offset > 0,"obtain file extent for corruption fixture");
            damage_payload(path,receipt.payload_offset+off_t(part.bytes)-1);
            MatrixView untouched;
            untouched.entries = UINT64_MAX;
            bool bad = false;
            require(disk::read_csr_rows(path,part,range,per_row,output,scratch.data,workspace,
                    &receipt,receipt.expires_ns-1,&untouched,nullptr,&bad) == Status::invalid_data &&
                    bad && untouched.entries == UINT64_MAX,
                "damage outside the requested window invalidates a receipt without publishing a view");
            require(::unlink(path) == 0,"remove checked short CSR part");
            ReadPlan plan;
            require(disk::read_rows_requirements(path,part,range,&plan,{},1,&bad) == Status::io_error && bad,
                "size attempt distinguishes a missing part from caller errors");
        }
    }
}

void check_streamed_prefix(const char *path) {
    namespace disk = cellerator::io::native::detail;
    RowFixture fixture;
    constexpr uint64_t count = 132497;
    for (uint64_t row = 0; row < count; ++row) fixture.add(row%13 == 0 ? 2 : 0);
    const PackedRows packed(fixture,PartLayout::csr,{8,0,false,false},{false,true});
    const auto &info = packed.info;
    disk::CsrSections sections;
    require(disk::csr_sections(info,&sections) && sections.prefix_bytes > 256u<<10,
        "compact prefix crosses the bounded input-buffer boundary");
    require(write_part(path,info,packed.payload.data,info.bytes) == Status::ok,"write compact long prefix");
    constexpr uint64_t row = 131022;
    static_assert(row%13 == 8);
    const Range range{fixture.first+row,8};
    const uint64_t entries = fixture.offsets[row+range.count]-fixture.offsets[row];
    const auto workspace = disk::csr_row_read_scratch(info,range,entries);
    TestStorage scratch(workspace);
    uint64_t offsets[9]{};
    uint32_t indices[2]{};
    uint16_t values[2]{};
    MatrixView view;
    require(entries == 2 && workspace < info.bytes &&
        disk::read_csr_rows(path,info,range,entries,
            {values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)},
            scratch.data,workspace,nullptr,0,&view) == Status::ok &&
        offsets[5] == 0 && offsets[6] == 2 && offsets[8] == 2 &&
        !std::memcmp(values,fixture.values.data()+fixture.offsets[row],sizeof(values)),
        "scan a partially buffered compact group and deliver exact tail offsets");
    require(::unlink(path) == 0,"remove compact long prefix");
}

void check_typed_csr(const char *path) {
    constexpr uint64_t offsets[]{0,2,3};
    constexpr uint32_t indices[]{70000,70000,70009};
    const cellerator::layout::SlicedEllPackOptions options{16,0,false,false};
    for (const auto value : {ScalarType::boolean,ScalarType::i8,ScalarType::u8,ScalarType::i16,ScalarType::u16,
                            ScalarType::i32,ScalarType::u32,ScalarType::i64,ScalarType::u64,
                            ScalarType::f16,ScalarType::f32,ScalarType::f64}) {
        const auto width = scalar_bytes(value);
        alignas(8) unsigned char values[24]{}, decoded[24]{};
        const uint64_t bits = value == ScalarType::boolean ? 1 : 0xfedcba9876543210ull;
        std::memcpy(values, &bits, width);
        std::memset(values+2*width, value == ScalarType::boolean ? 1 : 0xff, width);
        MatrixView input{{{20,2},{0,71000}},Layout::csr,value,ScalarType::u32,ScalarType::u64,
            Validation::source_verified,values,indices,offsets,0,0,3};
        PartInfo part{0,99,1,{20,2},71000,14,21,0,Validation::source_verified,PartLayout::csr};
        PackRequirements required;
        alignas(part_alignment) unsigned char payload[512], reloaded[512];
        require(pack_requirements(input,part.layout,options,&required,IndexPacking::automatic,{false,true}) == Status::ok &&
            !required.workspace_bytes && required.payload_bytes < sizeof(payload), "size exact typed CSR");
        require(pack(input,&part,options,nullptr,0,payload,sizeof(payload),IndexPacking::automatic,{false,true}) == Status::ok &&
            part.bytes == required.payload_bytes && part.value == value && part.compact_columns && part.column_base == 70000,
            "pack an exact value plane beside narrow column deltas");
        require(write_part(path,part,payload,part.bytes) == Status::ok, "write typed part envelope");
        PartInfo loaded;
        require(read_part_info(path,&loaded) == Status::ok && cellerator::io::native::detail::same_part(part,loaded),
            "inspect typed part envelope");
        ReadPlan plan;
        require(read_rows_requirements(path,loaded,{21,1},&plan) == Status::ok && plan.entries == 1 &&
            plan.value_bytes == width, "size a typed file subrange");
        require(read_part(path,&loaded,reloaded,sizeof(reloaded)) == Status::ok, "read exact typed payload");
        uint32_t decoded_indices[3]{};
        uint64_t decoded_offsets[3]{};
        MatrixView view;
        require(read_rows(loaded,reloaded,sizeof(reloaded),loaded.rows,
                {decoded,decoded_indices,decoded_offsets,3*width,sizeof(decoded_indices),sizeof(decoded_offsets)},&view) == Status::ok &&
            view.value == value && !std::memcmp(decoded,values,3*width) &&
            !std::memcmp(decoded_indices,indices,sizeof(indices)) && !std::memcmp(decoded_offsets,offsets,sizeof(offsets)),
            "read typed value bytes, duplicate entries and explicit zeros exactly");
        require(::unlink(path) == 0, "remove checked typed pack");
    }
}

void save_catalog(const char *path) {
    using namespace cellerator::io::autoload;
    Source source{};
    source.info.rows = 4;
    source.axis_requirements = [](void *, Axis axis, Range range, AxisRequirements *out,
                                  ReadCounters *) noexcept {
        if (axis != Axis::row || range.first || range.count != 4) return Status::invalid_argument;
        *out = {4,4,4};
        return Status::ok;
    };
    source.read_axis_into = [](void *, Axis, Range, AxisBuffers b, AxisRequirements *out,
                               ReadCounters *) noexcept {
        for (size_t i = 0; i <= 4; ++i) b.row_offsets[i] = b.field_offsets[i] = i;
        std::memcpy(b.text, "ABCD", 4);
        *out = {4,4,4};
        return Status::ok;
    };
    AxisTable table;
    require(table.load(source, Axis::row, 99, 4096) == Status::ok, "read axis for companion catalog");
    Catalog catalog;
    require(catalog.reserve(1, 8192) == Status::ok &&
        catalog.publish(0, AxisRole::cells, "capture", &table, 2) == Status::ok &&
        catalog.save(path, 3) == Status::ok, "publish companion catalog");
}

} // namespace

int main() {
    check_empty_and_overflow();
    char dir[] = "/tmp/cell-native-parts-XXXXXX";
    require(::mkdtemp(dir), "test directory");
    char a[192], b[192], m[192], c[192], catalog[192], verified[192], replacement[192];
    std::snprintf(a, sizeof(a), "%s/a.cspack", dir);
    std::snprintf(b, sizeof(b), "%s/b.cspack", dir);
    std::snprintf(c, sizeof(c), "%s/copied.cspack", dir);
    std::snprintf(m, sizeof(m), "%s/collection.csbundle", dir);
    std::snprintf(catalog, sizeof(catalog), "%s/catalog.ceio", dir);
    std::snprintf(verified, sizeof(verified), "%s/verified.cspack", dir);
    std::snprintf(replacement, sizeof(replacement), "%s/replacement.cspack", dir);
    check_column_span(PartLayout::csr,a,b);
    check_column_span(PartLayout::sliced_ell,a,b);
    check_row_metadata(a);
    check_corrupt_row_metadata(a);
    check_large_row_positions(a);
    check_anchored_prefix(a);
    check_short_csr(a);
    check_streamed_prefix(a);
    check_typed_csr(a);
    const auto csr = write(a, PartLayout::csr, 0, 1, IndexPacking::u32);
    const auto sell = write(b, PartLayout::sliced_ell, 2, 2, IndexPacking::automatic, {true,true});
    check_verification(a,verified,replacement,csr);
    check_verification(b,verified,replacement,sell);
    require(copy_part(b, c) == Status::ok, "bounded portable copy");
    ManifestEntry entries[]{ {sell,"b.cspack"},{csr,"a.cspack"} };
    save_catalog(catalog);
    require(append_manifest(m, 1, entries[1], 0) == Status::ok &&
        append_manifest(m, 2, entries[0], 1) == Status::ok, "incremental manifest commit");
    require(append_manifest(m, 3, entries[0], 1) == Status::stale, "reject stale append");
    const int interrupted = ::open(m, O_RDWR);
    constexpr char damaged = '\0';
    require(interrupted >= 0 && ::pwrite(interrupted, &damaged, 1, 4096) == 1 &&
        ::close(interrupted) == 0, "simulate a torn commit");
    size_t count = 0;
    uint64_t revision = 0;
    require(read_manifest(m, &revision, nullptr, 0, &count) == Status::ok && revision == 1 && count == 1,
        "reopen previous committed prefix after a torn commit slot");
    require(append_manifest(m, 2, entries[0], 1) == Status::ok, "retry interrupted append");
    require(write_manifest(m, 3, entries, 2) == Status::ok, "publish re-ordered collection");
    require(read_manifest(m, &revision, nullptr, 0, &count) == Status::ok && revision == 3 && count == 2,
        "manifest description");
    cellerator::io::detail::File file;
    require(cellerator::io::detail::open_manifest(m, {}, 7, &file) == Status::ok &&
        file.info.rows == 4 && file.info.columns == 4, "open manifest generation");
    Source source;
    void *worker;
    require(file.ops->open_worker(file.state, {}, &worker, &source) == Status::ok, "new read worker");
    AxisRequirements required;
    uint64_t row_fields[3], field_bytes[3];
    char names[2];
    require(source.capture_id && !std::strcmp(source.capture_id, "capture") && source.read_axis_into &&
        source.read_axis_into(source.context, Axis::row, {1,2},
            {row_fields,3,field_bytes,3,names,2}, &required, nullptr) == Status::ok &&
        required.rows == 2 && required.fields == 2 && required.text_bytes == 2 &&
        !std::memcmp(names, "BC", 2), "reopen bounded axis read and capture provenance");
    const Block block{{1,2},{0,4}};
    ReadPlan plan;
    require(source.prepare(source.context, block, &plan, nullptr) == Status::ok && plan.entries == 4,
        "size reads crossing physical bundles");
    uint64_t offsets[3]; uint32_t indices[4]; uint16_t values[4];
    Buffers output{values,indices,offsets,sizeof(values),sizeof(indices),sizeof(offsets)};
    MatrixView view;
    require(source.read_into(source.context, plan, {output}, &view, nullptr) == Status::ok &&
        offsets[1] == 3 && offsets[2] == 4 && values[0] == 0x3c00 && values[1] == 0 &&
        values[2] == 0x4030 && values[3] == 0x8000 && indices[0] == 1 && indices[1] == 1,
        "logical order survives directory permutation");
    file.ops->close_worker(worker);
    file.ops->close_file(file.state);

    const int fd = ::open(c, O_RDWR);
    require(fd >= 0, "capture copied part");
    const auto last = ::lseek(fd, -1, SEEK_END);
    unsigned char bad = 0;
    require(last > 0 && ::pread(fd, &bad, 1, last) == 1, "read byte to corrupt");
    bad ^= 0x80;
    require(::pwrite(fd, &bad, 1, last) == 1 && ::close(fd) == 0, "corrupt payload");
    alignas(part_alignment) unsigned char payload[512];
    PartInfo info;
    require(read_part(c, &info, payload, sizeof(payload)) == Status::invalid_data,
        "payload digest rejects corrupt part");
    ::unlink(a); ::unlink(b); ::unlink(c); ::unlink(m); ::unlink(catalog); ::rmdir(dir);
}
