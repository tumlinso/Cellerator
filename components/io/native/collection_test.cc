#include <Cellerator/io/native.hh>

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace {

using cellerator::io::Status;
using cellerator::io::Validation;
using namespace cellerator::io::native;

void require(bool ok, const char *what) {
    if (!ok) { fprintf(stderr, "%s\n", what); exit(1); }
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
    require(unlink(source_table) == 0 && unlink(manifest) == 0 && rmdir(directory) == 0, "remove temporary files");
}
