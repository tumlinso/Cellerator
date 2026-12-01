#include <Cellerator/io/native.hh>
#include "bundle.hh"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace {

using cellerator::io::Status;
using cellerator::io::Validation;
namespace io = cellerator::io;
using namespace cellerator::io::native;

void require(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "%s\n", what); exit(1); }
}

constexpr uint64_t records = 8192;

void write_payload(const char *directory, ManifestEntry *entry, int64_t value) {
    int64_t values[records];
    uint32_t indices[records];
    const uint64_t offsets[]{0, records};
    for (uint32_t i = 0; i < records; ++i) { values[i] = value+i; indices[i] = i; }
    const io::MatrixView counts{{{0,1},{0,records}}, io::Layout::csr, io::ScalarType::i64,
        io::ScalarType::u32, io::ScalarType::u64, Validation::source_verified, values, indices,
        offsets, 0, 0, records};
    PackRequirements requirements;
    require(pack_requirements(counts, PartLayout::csr, {}, &requirements) == Status::ok, "size wide count row");
    void *payload = nullptr, *scratch = nullptr;
    require(posix_memalign(&payload, part_alignment, requirements.payload_bytes) == 0 &&
        (!requirements.workspace_bytes || posix_memalign(&scratch, part_alignment, requirements.workspace_bytes) == 0),
        "provide wide pack buffers");
    require(pack(counts, &entry->part, {}, scratch, requirements.workspace_bytes,
        payload, requirements.payload_bytes) == Status::ok, "pack exact count row");
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", directory, entry->path);
    require(write_part(path, entry->part, payload, requirements.payload_bytes) == Status::ok, "write count row part");
    free(scratch);
    free(payload);
}

void require_read(io::Source source, int64_t first_value) {
    io::ReadPlan plan;
    require(source.prepare(source.context, {{0,1},{0,records}}, &plan, nullptr) == Status::ok &&
        plan.entries == records, "plan selection read");
    int64_t values[records];
    uint32_t indices[records];
    uint64_t offsets[2];
    const io::Destination dst{{values, indices, offsets, sizeof(values), sizeof(indices), sizeof(offsets)}};
    io::MatrixView result;
    require(source.read_into(source.context, plan, dst, &result, nullptr) == Status::ok &&
        values[0] == first_value && values[records-1] == first_value+records-1 &&
        offsets[0] == 0 && offsets[1] == records, "read correct selection in shared scratch");
}

struct Replay {
    io::Source source;
    int64_t value;
};

void *repeat_reads(void *context) {
    const auto &replay = *static_cast<const Replay *>(context);
    for (unsigned i = 0; i < 10; ++i) require_read(replay.source, replay.value);
    return nullptr;
}

void test_session_bundle(const char *directory) {
    char manifest[192], sources_path[192], symlink_path[192], part_path[192];
    snprintf(manifest, sizeof(manifest), "%s/manifest", directory);
    snprintf(sources_path, sizeof(sources_path), "%s/manifest.sources", directory);
    snprintf(symlink_path, sizeof(symlink_path), "%s/portable.csbundle", directory);
    ManifestEntry entries[]{
        {{2,17,2,{0,1},records,2,3,records,Validation::source_verified,PartLayout::csr}, "wide-b.cspack"},
        {{0,31,1,{0,1},records,2,3,records,Validation::source_verified,PartLayout::csr}, "wide-a.cspack"},
    };
    write_payload(directory, &entries[0], 2000);
    write_payload(directory, &entries[1], 1000);
    constexpr uint64_t revision = 6;
    const size_t alias[]{0, 0, 2};
    require(write_collection_sources(manifest, revision, alias, 3) == Status::ok &&
        write_manifest(manifest, revision, entries, 2) == Status::ok, "write two-source manifest and alias table");
    require(symlink("manifest", symlink_path) == 0, "give extensionless manifest a native symlink");

    io::detail::BundleSet *set = nullptr;
    constexpr size_t budget = 145*1024;
    require(entries[0].part.bytes+entries[1].part.bytes > budget, "force payload sharing for distinct selections");
    require(io::detail::open_bundle_set(&set, 3, budget) == Status::ok, "provision session bundle storage");
    char canonical[192];
    require(io::detail::resolve_native(symlink_path, canonical, sizeof(canonical)) == Status::ok &&
        io::detail::native_file(canonical) == io::detail::NativeFile::manifest, "dispatch from manifest magic");
    CollectionRequirements shape;
    require(collection_requirements(symlink_path, &shape) == Status::ok && shape.has_source_table &&
        shape.source_capacity == 3, "resolve portable alias sidecar beside canonical manifest");

    const char *keys[]{"0@6", "1@6", "2@6"};
    io::detail::File files[3];
    io::Source readers[3];
    void *workers[3]{};
    size_t before_alias = 0;
    for (size_t i = 0; i < 3; ++i) {
        require(io::detail::open_bundle_selection(set, canonical, {.array=keys[i]}, 20+i, files+i) == Status::ok &&
            files[i].ops->open_worker(files[i].state, {.scratch_bytes=1024}, workers+i, readers+i) == Status::ok,
            "open selection with charged aggregate scratch");
        if (!i) before_alias = io::detail::bundle_set_bytes(set);
        if (i == 1) require(io::detail::bundle_set_bytes(set)-before_alias < 4096,
            "alias adds only wrapper metadata");
        require_read(readers[i], i == 2 ? 2000 : 1000);
    }
    const size_t ready_bytes = io::detail::bundle_set_bytes(set);
    require(ready_bytes <= budget, "bound retained native replay memory");
    require_read(readers[0], 1000);
    require_read(readers[2], 2000);
    require_read(readers[1], 1000);
    Replay replay[]{{readers[0],1000}, {readers[1],1000}, {readers[2],2000}};
    pthread_t threads[3];
    for (size_t i = 0; i < 3; ++i)
        require(pthread_create(threads+i, nullptr, repeat_reads, replay+i) == 0, "start concurrent replay");
    for (const auto thread : threads)
        require(pthread_join(thread, nullptr) == 0, "finish concurrent replay");
    require(io::detail::bundle_set_bytes(set) == ready_bytes, "read in provisioned storage");

    // Displace the part before replacing it with a different, valid payload
    // carrying the same descriptor. An alias must keep the original receipt.
    require_read(readers[0], 1000);
    require_read(readers[2], 2000);
    auto replacement = entries[1];
    snprintf(replacement.path, sizeof(replacement.path), "%s", "replacement.cspack");
    write_payload(directory, &replacement, 3000);
    char replacement_path[192];
    snprintf(replacement_path, sizeof(replacement_path), "%s/%s", directory, replacement.path);
    snprintf(part_path, sizeof(part_path), "%s/%s", directory, entries[1].path);
    require(rename(replacement_path, part_path) == 0, "replace displaced part file");
    io::ReadPlan stale;
    require(readers[1].prepare(readers[1].context, {{0,1},{0,records}}, &stale, nullptr) == Status::stale,
        "reject changed bytes with the same descriptor through an alias");

    for (size_t i = 0; i < 3; ++i) {
        files[i].ops->close_worker(workers[i]);
        files[i].ops->close_file(files[i].state);
    }
    io::detail::close_bundle_set(set);
    for (const auto &entry : entries) {
        snprintf(part_path, sizeof(part_path), "%s/%s", directory, entry.path);
        require(unlink(part_path) == 0, "remove native test part");
    }
    require(unlink(symlink_path) == 0 && unlink(sources_path) == 0 && unlink(manifest) == 0, "remove shared bundle test files");
}

} // namespace

int main() {
    char directory[] = "/tmp/cell-native-collection-XXXXXX";
    require(mkdtemp(directory), "create temporary manifest directory");
    char manifest[192], source_table[192];
    snprintf(manifest, sizeof(manifest), "%s/collection.csbundle", directory);
    snprintf(source_table, sizeof(source_table), "%s/collection.csbundle.sources", directory);
    const uint64_t revision = 5;
    ManifestEntry entries[]{
        {{7,60,2,{3,2},4,2,3,1,Validation::source_verified,PartLayout::csr,0,0,1,144}, "b.cspack"},
        {{12,90,3,{0,0},2,6,8,0,Validation::source_verified,PartLayout::csr,0,0,0,136}, "c.cspack"},
        {{7,60,1,{0,3},4,2,3,4,Validation::source_verified,PartLayout::csr,0,0,4,160}, "a.cspack"},
    };
    ManifestEntry workspace[3];
    CollectionSource result[3];
    CollectionRequirements shape;
    size_t count = 0;
    require(write_manifest(manifest, revision, entries, 3) == Status::ok, "write legacy manifest with noncontiguous source IDs");
    require(collection_requirements(directory, &shape) == Status::ok && shape.revision == revision &&
        shape.parts == 3 && shape.source_capacity == 3 && !shape.has_source_table, "size manifest with no source table");
    require(read_collection(directory, shape, workspace, 2, result, 3, &count) == Status::capacity,
        "require provisioned workspace");
    require(read_collection(directory, shape, workspace, 3, result, 3, &count) == Status::ok && count == 2,
        "enumerate unaliased sources in selector order");
    require(!__builtin_strcmp(workspace[0].path, "a.cspack") && !__builtin_strcmp(workspace[1].path, "b.cspack") &&
        !__builtin_strcmp(workspace[2].path, "c.cspack"), "preserve part filenames in manifest order");
    require(result[0].selection == 7 && result[0].canonical == 7 && result[0].rows == 5 &&
        result[0].columns == 4 && result[0].entries == 5 && result[0].maximum_payload_bytes == 160 &&
        result[0].source_verified && result[0].contiguous, "aggregate verified source range and extents");
    require(result[1].selection == 12 && !result[1].rows && result[1].columns == 2,
        "preserve a source with no rows");

    entries[0].part.source = entries[2].part.source = 1;
    entries[1].part.source = 2;
    const size_t alias[]{1,1,2};
    require(write_collection_sources(manifest, revision+1, alias, 3) == Status::ok,
        "publish compact alias table");
    require(collection_requirements(manifest, &shape) == Status::stale,
        "reject alias table from another revision");
    require(write_manifest(manifest, revision+1, entries, 3) == Status::ok,
        "publish manifest with matching source table");
    require(collection_requirements(manifest, &shape) == Status::ok && shape.has_source_table &&
        shape.source_capacity == 3, "size aliased manifest");
    require(read_collection(manifest, shape, workspace, 3, result, 3, &count) == Status::ok && count == 3 &&
        result[0].selection == 0 && result[0].canonical == 1 && result[0].rows == 5 &&
        result[1].selection == 1 && result[1].canonical == 1 && result[1].rows == 5 &&
        result[2].selection == 2 && result[2].canonical == 2 && !result[2].rows, "enumerate alias before canonical");
    const auto fd = open(source_table, O_WRONLY);
    const uint64_t changed = 0;
    require(fd >= 0 && pwrite(fd, &changed, sizeof(changed), 4*sizeof(uint64_t)) == sizeof(changed) &&
        close(fd) == 0, "change valid in-range alias without updating checksum");
    require(read_collection(manifest, shape, workspace, 3, result, 3, &count) == Status::invalid_data,
        "reject alias checksum mismatch");
    require(unlink(source_table) == 0 && unlink(manifest) == 0, "remove temporary files");
    test_session_bundle(directory);
    require(rmdir(directory) == 0, "remove directory");
}
