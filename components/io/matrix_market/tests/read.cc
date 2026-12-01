#include <zlib.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <source_location>
#include <string>
#include <string_view>

import cellerator.io;

using namespace cellerator::io;
namespace fs = std::filesystem;

namespace {

void require(bool passed, std::source_location call = std::source_location::current()) {
    if (passed) return;
    std::fprintf(stderr, "%s:%u\n", call.file_name(), call.line());
    std::abort();
}

struct Scratch {
    fs::path dir;
    Scratch() {
        char name[] = "/tmp/cellerator-matrix-market-XXXXXX";
        const char *path = mkdtemp(name);
        require(path != nullptr);
        dir = path;
    }
    ~Scratch() { fs::remove_all(dir); }
};

void write(const fs::path &path, std::string_view text, bool gzip = false) {
    if (gzip) {
        const auto f = gzopen(path.c_str(), "wb");
        require(f && gzwrite(f, text.data(), static_cast<unsigned>(text.size())) == int(text.size()));
        require(gzclose(f) == Z_OK);
    } else {
        std::ofstream file(path, std::ios::binary);
        require(file && file.write(text.data(), static_cast<std::streamsize>(text.size())));
    }
}

struct Reader {
    Matrix file;
    ReadContext worker;
    Source source;

    Status open(const fs::path &path, OpenOptions options, bool mex = false) {
        return mex ? open_mex(path.c_str(), options, &file) : open_matrix(path.c_str(), options, &file);
    }
    Status provision(WorkerOptions options = {}) {
        const auto st = worker.prepare(file, options);
        if (st == Status::ok) source = worker.source();
        return st;
    }
};

template<class V, class I, class O, size_t n, size_t m>
struct Array {
    V values[n]{};
    I indices[n]{};
    O offsets[m]{};

    Destination view(size_t slots = n) {
        require(slots <= n);
        return {{values, indices, offsets, slots*sizeof(V), slots*sizeof(I), sizeof(offsets)}};
    }
};

constexpr auto integer_matrix =
    "%%MatrixMarket matrix coordinate integer general\r\n"
    "% comment\r\n"
    "3 7 8\r\n"
    "2 2 -9223372036854775808\r\n"
    "2 2 0\r\n"
    "1 2 9007199254740993\r\n"
    "3 4 7\r\n"
    "1 4 0\r\n"
    "1 4 -4\r\n"
    "2 5 8\r\n"
    "2 5 3";

void forward(const fs::path &path) {
    Reader reader;
    require(reader.open(path, {.grouped_axis=Axis::column}) == Status::unsupported);
    require(reader.open(path, {.grouped_axis=Axis::column, .allow_provisional=true}) == Status::ok);
    require(reader.provision({.scratch_bytes=1}) == Status::capacity);
    require(reader.provision({.group_entries=3}) == Status::ok);
    auto &source = reader.source;
    require(source.info.stored_entries_known && source.info.stored_entries == 8);
    require(source.info.layout == Layout::csc && source.info.value == ScalarType::i64);
    require(!source.prepare && !source.read_into && !source.major_lengths && source.read_next_into);
    require(source.capabilities.retained_scratch_bytes >= 64*1024);

    Array<int64_t,int32_t,int32_t,4,5> memory;
    MatrixView got;
    ReadCounters counters;
    auto aliased = memory.view();
    aliased.buffers.indices = aliased.buffers.values;
    require(source.read_next_into(source.context, 4, aliased, &got, nullptr) == Status::invalid_argument);
    require(!got.values);
    require(source.read_next_into(source.context, 4, memory.view(2), &got, &counters) == Status::ok);
    require(!got.block.columns.first && got.block.columns.count == 1 && !got.entries);
    require(got.validation == Validation::slice_verified && got.values == memory.values);
    const auto *context = source.context;
    require(reader.provision({.group_entries=2}) == Status::ok && source.context == context);
    require(source.read_next_into(source.context, 4, memory.view(2), &got, nullptr) == Status::capacity);
    require(got.block.columns.first == 1 && got.block.columns.count == 1 && got.entries == 3);
    require(!got.values && !got.indices && !got.offsets);

    require(source.read_next_into(source.context, 4, memory.view(3), &got, nullptr) == Status::ok);
    require(got.block.columns.first == 1 && got.block.columns.count == 2 && got.entries == 3);
    require(memory.offsets[0] == 0 && memory.offsets[1] == 3 && memory.offsets[2] == 3);
    require(memory.indices[0] == 1 && memory.indices[1] == 1 && memory.indices[2] == 0);
    require(memory.values[0] == INT64_MIN && memory.values[1] == 0 && memory.values[2] == INT64_C(9007199254740993));

    require(source.read_next_into(source.context, 4, memory.view(3), &got, nullptr) == Status::ok);
    require(got.block.columns.first == 3 && got.block.columns.count == 1 && got.entries == 3);
    require(memory.values[0] == 7 && memory.values[1] == 0 && memory.values[2] == -4);
    require(source.read_next_into(source.context, 4, memory.view(3), &got, nullptr) == Status::ok);
    require(got.block.columns.first == 4 && got.block.columns.count == 3 && got.entries == 2);
    require(got.validation == Validation::source_verified && memory.values[0] == 8 && memory.values[1] == 3);
    require(memory.offsets[0] == 0 && memory.offsets[1] == 2 && memory.offsets[2] == 2 && memory.offsets[3] == 2);
    require(source.read_next_into(source.context, 4, {}, &got, nullptr) == Status::end);
    require(got.validation == Validation::source_verified && !got.values);
}

void indexed(const fs::path &path, const fs::path &idx, bool gzip) {
    const IndexOptions options{Axis::column, 32};
    ReadCounters counters;
    require(build_matrix_market_index(path.c_str(), idx.c_str(), options, &counters) == Status::ok);
    require(build_matrix_market_index(path.c_str(), idx.c_str(), options, nullptr) != Status::ok);
    if (gzip) require(counters.encoded_bytes > 0 && counters.decoded_bytes > 0);
    else require(counters.backend_bytes == std::char_traits<char>::length(integer_matrix));

    Reader reader;
    require(reader.open(path, {.index_path=idx.c_str(), .grouped_axis=Axis::column}) == Status::ok);
    require(reader.provision() == Status::ok);
    auto &source = reader.source;
    require(source.capabilities.independent_workers && !source.read_next_into);
    uint64_t lengths[7];
    require(source.major_lengths(source.context, {0,7}, lengths, 7, nullptr) == Status::ok);
    const uint64_t expected[] = {0,3,0,3,2,0,0};
    require(std::equal(lengths, lengths+7, expected));

    Array<int64_t,int32_t,int32_t,8,8> memory;
    ReadPlan later, earlier, bad;
    MatrixView got;
    require(source.prepare(source.context, {{0,3},{3,2}}, &later, nullptr) == Status::ok);
    require(source.prepare(source.context, {{0,3},{0,3}}, &earlier, nullptr) == Status::ok);
    require(source.prepare(source.context, {{1,2},{3,1}}, &bad, nullptr) == Status::unsupported);
    require(later.entries == 5 && earlier.entries == 3);
    require(source.read_into(source.context, later, memory.view(4), &got, nullptr) == Status::capacity);
    require(!got.values);
    require(source.read_into(source.context, later, memory.view(), &got, &counters) == Status::ok);
    require(got.validation == Validation::source_verified && memory.offsets[2] == 5);
    require(memory.values[0] == 7 && memory.values[4] == 3);
    require(source.read_into(source.context, earlier, memory.view(), &got, nullptr) == Status::ok);
    require(memory.offsets[0] == 0 && memory.offsets[1] == 0 && memory.offsets[2] == 3 && memory.offsets[3] == 3);
    require(memory.values[0] == INT64_MIN && memory.values[1] == 0 && memory.values[2] == INT64_C(9007199254740993));
    ++earlier.generation;
    require(source.read_into(source.context, earlier, memory.view(), &got, nullptr) == Status::stale);
    require(!got.values);
}

void varieties(const fs::path &dir) {
    const auto real = dir/"real.mtx", pattern = dir/"pattern.mtx";
    write(real, "\xef\xbb\xbf%%mAtRiXmArKeT matrix coordinate real general\n3 2 3\n"
                "1 2 -0\n1 2 +.625D1\n3 1 -2.75e+0\n");
    write(pattern, "%%MatrixMarket matrix coordinate pattern general\n2147483649 1 1\n2147483649 1\n");
    Reader a, b;
    Array<double,int32_t,int32_t,4,5> real_data;
    Array<uint8_t,int64_t,int32_t,1,2> pattern_data;
    MatrixView got;
    require(a.open(real, {.grouped_axis=Axis::row, .allow_provisional=true}) == Status::ok);
    require(a.provision() == Status::ok && a.source.info.layout == Layout::csr);
    require(a.source.read_next_into(a.source.context, 3, real_data.view(), &got, nullptr) == Status::ok);
    require(got.entries == 3 && real_data.offsets[1] == 2 && real_data.offsets[2] == 2);
    require(__builtin_signbit(real_data.values[0]) && real_data.values[1] == 6.25 && real_data.values[2] == -2.75);

    require(b.open(pattern, {.grouped_axis=Axis::column, .allow_provisional=true}) == Status::ok);
    require(b.provision() == Status::ok);
    require(b.source.info.index == ScalarType::i64 && b.source.info.offset == ScalarType::i32);
    require(b.source.read_next_into(b.source.context, 1, pattern_data.view(), &got, nullptr) == Status::ok);
    require(got.entries == 1 && pattern_data.values[0] == 1 && pattern_data.indices[0] == INT64_C(2147483648));

    const auto empty = dir/"empty.mtx";
    write(empty, "%%MatrixMarket matrix coordinate pattern general\n0 0 0\n");
    Reader c;
    require(c.open(empty, {.grouped_axis=Axis::column, .allow_provisional=true}) == Status::ok);
    require(c.provision() == Status::ok);
    require(c.source.read_next_into(c.source.context, 1, {}, &got, nullptr) == Status::end);
    require(got.validation == Validation::source_verified);
}

void gzip_checkpoints(const fs::path &dir) {
    const auto gzip = dir/"checkpoint.mtx.gz", index = dir/"checkpoint.index";
    auto f = gzopen(gzip.c_str(), "wb");
    require(f && gzputs(f, "%%MatrixMarket matrix coordinate integer general\n2 90 90\n") > 0);
    const std::string pad(1300, ' ');
    for (unsigned i = 1; i <= 90; ++i) {
        const auto line = "2 " + std::to_string(i) + pad + std::to_string(i) + '\n';
        require(gzwrite(f, line.data(), unsigned(line.size())) == int(line.size()));
        if (i % 11 == 0) require(gzflush(f, Z_FULL_FLUSH) == Z_OK);
    }
    require(gzclose(f) == Z_OK);
    require(build_matrix_market_index(gzip.c_str(), index.c_str(), {Axis::column, 512}, nullptr) == Status::ok);

    Reader reader;
    require(reader.open(gzip, {.index_path=index.c_str(), .grouped_axis=Axis::column}) == Status::ok);
    require(reader.provision() == Status::ok);
    auto &source = reader.source;
    Array<int64_t,int32_t,int32_t,7,8> memory;
    for (uint64_t first : {81,0,57}) {
        ReadPlan plan;
        MatrixView got;
        ReadCounters counts;
        require(source.prepare(source.context, {{0,2},{first,7}}, &plan, nullptr) == Status::ok);
        require(source.read_into(source.context, plan, memory.view(), &got, &counts) == Status::ok);
        require(got.entries == 7 && counts.encoded_bytes > 0 && counts.decoded_bytes > 0);
        for (unsigned j = 0; j < 7; ++j)
            require(memory.indices[j] == 1 && memory.values[j] == int64_t(first+j+1) && memory.offsets[j] == int32_t(j));
    }
}

void invalid(const fs::path &dir, const fs::path &plain, const fs::path &index) {
    const auto disorder = dir/"disorder.mtx", bad_index = dir/"bad.index";
    write(disorder, "%%MatrixMarket matrix coordinate integer general\n2 3 3\n1 1 5\n2 3 7\n1 2 9\n");
    Reader a;
    const auto forward_options = OpenOptions{.grouped_axis=Axis::column, .allow_provisional=true};
    require(a.open(disorder, forward_options) == Status::ok && a.provision() == Status::ok);
    Array<int64_t,int32_t,int32_t,3,4> output;
    MatrixView got;
    require(a.source.read_next_into(a.source.context, 1, output.view(), &got, nullptr) == Status::ok);
    require(got.validation == Validation::slice_verified);
    require(a.source.read_next_into(a.source.context, 2, output.view(), &got, nullptr) == Status::invalid_data);
    require(!got.values);
    require(build_matrix_market_index(disorder.c_str(), bad_index.c_str(), {Axis::column}, nullptr) != Status::ok);
    require(!fs::exists(bad_index));

    Reader capped;
    require(capped.open(plain, forward_options) == Status::ok && capped.provision({.group_entries=1}) == Status::ok);
    require(capped.source.read_next_into(capped.source.context, 2, output.view(), &got, nullptr) == Status::capacity);
    require(got.entries == 2 && !got.values);
    require(capped.source.read_next_into(capped.source.context, 2, output.view(), &got, nullptr) == Status::capacity);

    fs::copy_file(index, bad_index);
    {
        std::fstream corrupt(bad_index, std::ios::binary | std::ios::in | std::ios::out);
        corrupt.seekg(-1, std::ios::end);
        char value;
        require(bool(corrupt.get(value)));
        corrupt.seekp(-1, std::ios::end);
        corrupt.put(char(value^0x1));
    }
    Reader invalid_index;
    require(invalid_index.open(plain, {.index_path=bad_index.c_str(), .grouped_axis=Axis::column}) == Status::invalid_data);
    {
        std::ofstream change(plain, std::ios::app);
        change << "\n% later append\n";
    }
    Reader stale;
    require(stale.open(plain, {.index_path=index.c_str(), .grouped_axis=Axis::column}) == Status::stale);

    const auto gzip = dir/"corrupt.mtx.gz";
    write(gzip, integer_matrix, true);
    fs::resize_file(gzip, fs::file_size(gzip)-5);
    Reader broken;
    require(broken.open(gzip, forward_options) == Status::invalid_data);

    const auto concatenated = dir/"concatenated.mtx.gz";
    write(concatenated, integer_matrix, true);
    auto extra = gzopen(concatenated.c_str(), "ab");
    require(extra && gzputs(extra, "\n") == 1);
    require(gzclose(extra) == Z_OK);
    Reader multiple;
    require(multiple.open(concatenated, forward_options) == Status::invalid_data);
}

void mex(const fs::path &dir) {
    const auto path = dir/"mex";
    fs::create_directory(path);
    write(path/"matrix.mtx.gz", integer_matrix, true);
    write(path/"features.tsv.gz", "id1\r\nid2\t\tGene Expression\r\npeak3\tpeak display\tPeaks\tchr42\t1\t18\t", true);
    write(path/"barcodes.tsv", "cell1\ncell2\ncell3\ncell4\ncell5\ncell6\ncell7");
    Reader reader;
    require(reader.open(path, {.allow_provisional=true, .row_axis={91}, .column_axis={92}}, true) == Status::ok);
    require(reader.provision() == Status::ok);
    auto &s = reader.source;
    require(s.info.row_axis.id == 91 && s.info.row_axis.role == AxisRole::features);
    require(s.info.column_axis.id == 92 && s.info.column_axis.role == AxisRole::cells);
    AxisRequirements measured, read;
    require(s.axis_requirements(s.context, Axis::row, {0,3}, &measured, nullptr) == Status::ok);
    require(measured.rows == 3 && measured.fields == 11);
    uint64_t row[4]{}, fields[12]{};
    char bytes[128]{};
    ReadCounters counters;
    AxisBuffers b{row, 4, fields, 12, bytes, sizeof(bytes)};
    require(s.read_axis_into(s.context, Axis::row, {0,3}, b, &read, &counters) == Status::ok);
    require(read.text_bytes == measured.text_bytes && row[0] == 0 && row[1] == 1 && row[2] == 4 && row[3] == 11);
    require(fields[2] == fields[3] && fields[10] == fields[11]);
    auto field = [&](size_t i) { return std::string_view(bytes+fields[i], fields[i+1]-fields[i]); };
    require(field(0) == "id1" && field(2).empty() && field(7) == "chr42" && field(9) == "18");
    require(counters.encoded_bytes > 0);
    require(s.axis_requirements(s.context, Axis::column, {5,2}, &measured, nullptr) == Status::ok);
    require(s.read_axis_into(s.context, Axis::column, {5,2}, b, &read, nullptr) == Status::ok);
    require(measured.fields == 2 && row[2] == 2 && field(0) == "cell6" && field(1) == "cell7");

    const auto legacy = dir/"legacy";
    fs::create_directory(legacy);
    write(legacy/"matrix.mtx", "%%MatrixMarket matrix coordinate integer general\n1 2 1\n1 1 4\n");
    write(legacy/"genes.tsv", "gene1\tname1\n");
    write(legacy/"barcodes.tsv.gz", "cell1\n", true);
    Reader wrong;
    require(wrong.open(legacy, {.allow_provisional=true}, true) == Status::ok && wrong.provision() == Status::ok);
    require(wrong.source.axis_requirements(wrong.source.context, Axis::row, {0,1}, &measured, nullptr) == Status::ok);
    require(measured.fields == 2);
    require(wrong.source.axis_requirements(wrong.source.context, Axis::column, {0,1}, &measured, nullptr) == Status::invalid_data);
}

} // namespace

int main() {
    const Scratch scratch;
    const auto a = scratch.dir/"counts.mtx", b = scratch.dir/"counts.mtx.gz";
    const auto ai = scratch.dir/"plain.index", bi = scratch.dir/"gzip.index";
    write(a, integer_matrix); write(b, integer_matrix, true);
    forward(a); forward(b);
    indexed(a, ai, false); indexed(b, bi, true);
    varieties(scratch.dir); gzip_checkpoints(scratch.dir); mex(scratch.dir); invalid(scratch.dir, a, ai);
}
