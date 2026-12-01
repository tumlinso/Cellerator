#include <Cellerator/io/autoload.hh>
#include <Cellerator/io/buffers.hh>
#include <Cellerator/io/native.hh>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <new>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace io = cellerator::io;
namespace al = io::autoload;
namespace native = io::native;
using io::Status;

constexpr uint64_t part_rows = 256, pair_rows = 2*part_rows, features = 4096;
constexpr size_t source_count = 2, original_count = 6;

struct TestSource {
    uint64_t generation, source;
};

uint64_t total_rows(uint64_t source) { return source == 0 ? 2*pair_rows : pair_rows; }

struct TestDirectory {
    char name[64] = "/tmp/cell-autoload-assembly-XXXXXX";
    TestDirectory() { if (!::mkdtemp(name)) std::exit(1); }
    ~TestDirectory() { std::error_code status; std::filesystem::remove_all(name,status); }
};

struct Aligned {
    void *base = nullptr;
    explicit Aligned(size_t bytes) { if (bytes && ::posix_memalign(&base,32,bytes)) std::exit(1); }
    ~Aligned() { std::free(base); }
};

void require(bool valid, const char *why) {
    if (!valid) { std::fprintf(stderr,"%s\n",why); std::exit(1); }
}

uint64_t row_entries(uint64_t row) {
    return row%16 == 0 ? (row%pair_rows < part_rows ? 2000 : 1600) : row%3;
}

uint32_t column(uint64_t source, uint64_t row, uint64_t entry) {
    return (5*source+3*row+entry/2)%features;
}

uint16_t bits(uint64_t source, uint64_t row, uint64_t entry) {
    return entry == 0 ? 0x8000 : uint16_t(0x3c00+(7*source+row+entry)%1024);
}

io::MatrixInfo source_info(const TestSource &source) {
    return {total_rows(source.source),features,source.generation,
            {17+source.source,io::AxisRole::cells},{19+source.source,io::AxisRole::features},
            io::Layout::csr,io::ScalarType::f16,io::ScalarType::u32,io::ScalarType::u64};
}

Status prepare(void *context, io::Block block, io::ReadPlan *out, io::ReadCounters *) noexcept {
    uint64_t entries = 0;
    const auto info = source_info(*static_cast<TestSource *>(context));
    if (!io::range_fits(block.rows,info.rows)) return Status::invalid_argument;
    for (uint64_t row = block.rows.first; row < block.rows.first+block.rows.count; ++row)
        entries += row_entries(row);
    return io::plan_block(info,block,entries,out);
}

Status read(void *context, const io::ReadPlan &plan, io::Destination dst,
            io::MatrixView *out, io::ReadCounters *) noexcept {
    const auto &source = *static_cast<TestSource *>(context);
    const auto info = source_info(source);
    const Status status = io::check_destination(info,plan,dst);
    if (status != Status::ok) return status;
    auto *offsets = static_cast<uint64_t *>(dst.buffers.offsets);
    auto *indices = static_cast<uint32_t *>(dst.buffers.indices);
    auto *values = static_cast<uint16_t *>(dst.buffers.values);
    uint64_t entry = 0;
    offsets[0] = 0;
    for (uint64_t i = 0; i < plan.block.rows.count; ++i) {
        const uint64_t row = plan.block.rows.first+i;
        const uint64_t n = row_entries(row);
        for (uint64_t j = 0; j < n; ++j) {
            indices[entry] = column(source.source,row,j);
            values[entry++] = bits(source.source,row,j);
        }
        offsets[i+1] = entry;
    }
    *out = io::make_view(info,plan,dst);
    return Status::ok;
}

bool matches(const char *, io::OpenOptions) noexcept { return true; }

Status open_source(const char *path, io::OpenOptions, const char *, size_t, uint64_t generation,
                   void **owner, io::Source *source) noexcept {
    const uint64_t input = std::string_view(path).ends_with("1.fixture");
    auto *context = new (std::nothrow) TestSource{generation,input};
    if (!context) return Status::capacity;
    *owner = context;
    source->context = context;
    source->info = source_info(*context);
    source->prepare = prepare;
    source->read_into = read;
    return Status::ok;
}

void check_values(const io::MatrixView &view, io::Range rows, size_t source) {
    require(view.layout == io::Layout::csr && view.value == io::ScalarType::f16 &&
        view.validation == io::Validation::source_verified && view.block.rows.first == rows.first &&
        view.block.rows.count == rows.count && view.block.columns.count == features, "normalized read descriptor");
    const auto *offsets = static_cast<const uint64_t *>(view.offsets);
    const auto *indices = static_cast<const uint32_t *>(view.indices);
    const auto *values = static_cast<const uint16_t *>(view.values);
    uint64_t entry = 0;
    require(offsets[0] == 0,"initial offset");
    for (uint64_t i = 0; i < rows.count; ++i) {
        const uint64_t row = rows.first+i;
        for (uint64_t j = 0; j < row_entries(row); ++j, ++entry)
            require(indices[entry] == column(source,row,j) && values[entry] == bits(source,row,j),"logical entry oracle");
        require(offsets[i+1] == entry,"logical offset oracle");
    }
    require(view.entries == entry,"entry count");
}

struct Destination {
    std::vector<uint64_t> offsets;
    std::vector<uint32_t> indices;
    std::vector<uint16_t> values;
    explicit Destination(io::Range rows, uint64_t n) : offsets(rows.count+1), indices(n), values(n) {}
    io::Buffers buffers() {
        return {values.data(),indices.data(),offsets.data(),values.size()*sizeof(uint16_t),
                indices.size()*sizeof(uint32_t),offsets.size()*sizeof(uint64_t)};
    }
};

io::ReadCounters read_prepared(al::Dataset &ds, const al::PreparedRead &prepared) {
    Aligned scratch(prepared.scratch_bytes);
    Destination dst(prepared.cells,prepared.plan.entries);
    io::MatrixView view;
    io::ReadCounters counts;
    require(ds.read(prepared,{dst.buffers()},scratch.base,prepared.scratch_bytes,&view,&counts) == Status::ok,
        "read the prepared view");
    check_values(view,prepared.cells,prepared.source);
    return counts;
}

native::PartInfo check_part(const std::filesystem::path &path, io::Range rows, size_t source, bool merged) {
    native::PartInfo info;
    require(native::read_part_info(path.c_str(),&info) == Status::ok && info.source == source,
        "open independent part descriptor");
    Aligned bytes(info.bytes);
    require(native::read_part(path.c_str(),&info,bytes.base,info.bytes) == Status::ok,"open independent part payload");
    require(info.compact_columns && info.compact_row_maps && info.compact_row_offsets,
        "session publishes compact indices and row metadata");
    Destination dst(rows,info.entries);
    io::MatrixView view;
    require(native::read_rows(info,bytes.base,info.bytes,rows,dst.buffers(),&view) == Status::ok,"decode independent part");
    check_values(view,rows,source);
    if (merged) {
        Aligned columns(info.slots*sizeof(uint32_t));
        Aligned row_map(info.rows.count*sizeof(uint32_t));
        const uint32_t *order = nullptr;
        cellerator::tensor::base::device::SlicedEllView sell;
        require(native::bind_sell(info,bytes.base,info.bytes,&sell,&order,
            static_cast<uint32_t *>(columns.base),info.slots,static_cast<uint32_t *>(row_map.base),
            info.rows.count) == Status::ok,"bind replacement SELL");
        require(order[0] == 0 && order[16] == part_rows,"physical row moved across original part boundary");
    }
    return info;
}

} // namespace

int main(int argc, char **) {
    TestDirectory directory;
    std::string paths[source_count];
    al::Input inputs[source_count];
    for (size_t i = 0; i < source_count; ++i) {
        paths[i] = std::string(directory.name)+"/source"+std::to_string(i)+".fixture";
        FILE *fixture = std::fopen(paths[i].c_str(),"wb");
        require(fixture && std::fclose(fixture) == 0,"create a stable source handle");
        inputs[i].path = paths[i].c_str();
    }
    const al::Provider provider{matches,open_source,nullptr,nullptr,
        [](void *p) noexcept { delete static_cast<TestSource *>(p); }};
    al::Options options;
    options.providers = &provider;
    options.provider_count = 1;
    options.workers = 0;
    options.workspace_bytes = size_t(128)<<20;
    options.cache_bytes = size_t(48)<<20;
    options.cache_directory = directory.name;
    options.packing = al::Packing::sliced_ell;
    options.compact_row_maps = options.compact_row_offsets = true;
    al::Dataset dataset;
    require(dataset.open(inputs,source_count,options) == Status::ok,"open manual autoload dataset");
    al::CellId cell;
    const auto before_metadata = dataset.snapshot();
    require(dataset.cell_ids(0,{0,1},&cell,1,before_metadata) == Status::not_ready,
        "pending snapshot does not assign a provisional cell ID");
    for (unsigned i = 0; i < 32 && dataset.status().parts < original_count; ++i)
        require(dataset.step() == Status::ok,"build first-delivery parts");

    const al::Snapshot pin = dataset.snapshot();
    require(pin.parts == original_count && !pin.complete,"pin originals before postassembly");
    require(dataset.status().cell_ids_status == Status::ok,
        "cell identities are ready while matrix assembly continues");
    al::Part older[source_count][4];
    uint64_t after = 0;
    for (size_t i = 0; i < original_count; ++i) {
        al::Part event;
        require(dataset.next_part(after,0,&event) == Status::ok && event.source < source_count &&
            event.rows.count == part_rows && event.rows.first%part_rows == 0 &&
            event.rows.first < total_rows(event.source),"follow original immutable events");
        after = event.sequence;
        older[event.source][event.rows.first/part_rows] = event;
    }

    al::PreparedRead held[source_count];
    const al::ReadOptions pinned{true,false,0,pin};
    for (size_t i = 0; i < source_count; ++i) {
        require(dataset.prepare(i,{0,part_rows},pinned,&held[i]) == Status::ok && held[i].part,
            "retain original part by snapshot");
        read_prepared(dataset,held[i]);
        al::PreparedRead full;
        require(dataset.prepare(i,{0,total_rows(i)},pinned,&full) == Status::ok,"prepare real consumer feedback");
        const auto start = std::chrono::steady_clock::now();
        read_prepared(dataset,full);
        const auto used = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count();
        require(dataset.observe({pin.generation,pin.revision,i,total_rows(i),full.plan.entries,uint64_t(used)}) ==
            Status::ok,"record foreground completion");
    }

    auto progress = dataset.status();
    for (unsigned i = 0; i < 16 && !progress.complete; ++i) {
        require(dataset.step() == Status::ok,"finish postassembly");
        progress = dataset.status();
    }
    require(progress.complete && progress.trials == original_count/2,"measure every disjoint pair across sources");
    require(progress.cache_bytes <= options.cache_bytes && progress.peak_managed_bytes <= options.workspace_bytes,
        "measure within declared cache and workspace limits");
    native::ManifestEntry entries[original_count];
    uint64_t revision;
    size_t count;
    require(native::read_manifest(progress.manifest_path,&revision,entries,original_count,&count) == Status::ok &&
        count >= original_count/2 && count <= original_count,"cold reopen active manifest");

    native::PartInfo originals[source_count][4];
    const auto current = dataset.snapshot();
    require(progress.cell_ids_status == Status::ok &&
        dataset.cell_ids(1,{17,1},&cell,1,current) == Status::ok && cell.source == 1 && cell.row == 17,
        "a source without barcodes still has stable cell IDs");
    al::CellId origin;
    size_t origins = 0;
    require(dataset.cell_sources(cell,&origin,1,&origins,current) == Status::ok && origins == 1 &&
        origin.source == 1 && origin.row == 17 &&
        dataset.cell_ids(1,{17,1},&cell,1,before_metadata) == Status::not_ready,
        "provenance uses original logical rows and respects snapshot readiness");
    for (size_t i = 0; i < source_count; ++i) {
        read_prepared(dataset,held[i]);
        for (size_t j = 0; j < total_rows(i)/part_rows; ++j) {
            require(older[i][j].sequence != 0,"each old range has an event");
            originals[i][j] = check_part(older[i][j].path,older[i][j].rows,i,false);
        }
        al::SourceInfo old_info, new_info;
        require(dataset.source_info(i,&old_info,pin) == Status::ok &&
            dataset.source_info(i,&new_info,current) == Status::ok &&
            old_info.published_rows == total_rows(i) && new_info.published_rows == total_rows(i),
            "published coverage counts logical rows once per snapshot");
    }
    size_t merged_count = 0;
    bool covered[source_count][4]{};
    const auto parent = std::filesystem::path(progress.manifest_path).parent_path();
    const al::ReadOptions current_options{true,false,0,current};
    for (size_t i = 0; i < count; ++i) {
        const auto &part = entries[i].part;
        const auto source = part.source;
        const auto range = part.rows;
        const bool merged = range.count == pair_rows;
        require(source < source_count && (merged || range.count == part_rows) &&
            range.first%part_rows == 0 && io::range_fits(range,total_rows(source)),"active manifest partition");
        const auto first = range.first/part_rows;
        for (size_t j = first; j < first+range.count/part_rows; ++j) {
            require(!covered[source][j],"active manifest has disjoint parts");
            covered[source][j] = true;
        }
        if (!merged) continue;
        ++merged_count;
        const auto &a = originals[source][first], &b = originals[source][first+1];
        require(part.slots < a.slots+b.slots && part.revision > a.revision && part.revision > b.revision,
            "replacement reduces physical slots and advances both revisions");
        (void)check_part(parent/entries[i].path,range,source,true);
        al::PreparedRead latest;
        require(dataset.prepare(source,range,current_options,&latest) == Status::ok && latest.part &&
            latest.scratch_bytes == part.bytes, "new snapshot prepares the active packed range");
        read_prepared(dataset,latest);
        al::PreparedRead crossing;
        const io::Range boundary{range.first+part_rows-3,6};
        require(dataset.prepare(source,boundary,current_options,&crossing) == Status::ok &&
            crossing.part == latest.part, "contained range crossing the former boundary uses the replacement");
        const auto new_read = read_prepared(dataset,crossing);
        al::PreparedRead old_crossing;
        require(dataset.prepare(source,boundary,pinned,&old_crossing) == Status::ok &&
            old_crossing.part && old_crossing.part != latest.part, "old revision uses its original cache ranges");
        const auto old_read = read_prepared(dataset,old_crossing);
        require((new_read.valid & io::backend_reads_valid) && new_read.backend_reads == 1 &&
            (old_read.valid & io::backend_reads_valid) && old_read.backend_reads == 2,
            "replacement serves a crossing range with one authenticated payload");
        std::printf("source %llu rows %llu+%llu merged slots %zu -> %zu\n",
            static_cast<unsigned long long>(source),static_cast<unsigned long long>(range.first),
            static_cast<unsigned long long>(range.count),a.slots+b.slots,part.slots);
    }
    for (size_t i = 0; i < source_count; ++i)
        for (size_t j = 0; j < total_rows(i)/part_rows; ++j)
            require(covered[i][j],"active manifest covers the whole input list");
    for (size_t i = 0; i < merged_count; ++i) {
        al::Part replacement;
        require(dataset.next_part(after,0,&replacement) == Status::ok && replacement.rows.count == pair_rows &&
            replacement.revision > 0, "part follower receives each replacement event");
        after = replacement.sequence;
    }
    require(merged_count == original_count-count && progress.promotions == merged_count,"consistent tune receipts");
    require(argc == 1 || merged_count == original_count/2,"required promotions did not amortize under measured runtime");
}
