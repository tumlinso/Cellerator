#include "pbmc_fixture.hh"

#include <hdf5.h>
#include <openssl/evp.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

namespace cellerator::example::pbmc {
namespace {

constexpr unsigned rows = 2700, columns = 32738, nonzeros = 2286884;
constexpr unsigned symbol_stride = 20, barcode_stride = 17;
constexpr size_t image_size = 5855727;
constexpr unsigned char image_sha256[] = {
    0x89, 0xa9, 0x6f, 0x1b, 0xea, 0xa2, 0xdd, 0x83,
    0xa6, 0x87, 0x66, 0x6d, 0x3f, 0x19, 0xa4, 0x51,
    0x3a, 0xc2, 0x7a, 0x2a, 0x2d, 0x12, 0x58, 0x1f,
    0xcd, 0x77, 0xaf, 0xed, 0x7e, 0xa6, 0x53, 0xa1
};
static_assert(sizeof(unsigned) >= 4);

hid_t open_pinned_image(const char* path) noexcept {
    FILE* input = fopen(path, "rb");
    if (!input) return -1;
    void* bytes = malloc(image_size);
    const bool read = bytes && fread(bytes, 1, image_size, input) == image_size
        && fgetc(input) == EOF && !ferror(input);
    fclose(input);

    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned digest_size = 0;
    hid_t file = -1;
    if (read && EVP_Digest(bytes, image_size, digest, &digest_size, EVP_sha256(), nullptr) == 1
        && digest_size == sizeof(image_sha256)
        && __builtin_memcmp(digest, image_sha256, sizeof(image_sha256)) == 0) {
        const hid_t access = H5Pcreate(H5P_FILE_ACCESS);
        if (access >= 0) {
            // HDF5's core driver requires an unused path even for a read-only image.
            char directory[] = "/tmp/cellerator-pbmc3k-XXXXXX";
            if (H5Pset_fapl_core(access, 64 * 1024, false) >= 0
                && H5Pset_file_image(access, bytes, image_size) >= 0 && mkdtemp(directory)) {
                char name[sizeof(directory) + sizeof("/image")];
                snprintf(name, sizeof(name), "%s/image", directory);
                file = H5Fopen(name, H5F_ACC_RDONLY, access);
                rmdir(directory);
            }
            H5Pclose(access);
        }
    }
    free(bytes);
    return file;
}

bool has_extent(hid_t dataset, hsize_t count) noexcept {
    const hid_t space = H5Dget_space(dataset);
    if (space < 0) return false;
    hsize_t extent = 0;
    const bool result = H5Sget_simple_extent_ndims(space) == 1
        && H5Sget_simple_extent_dims(space, &extent, nullptr) == 1 && extent == count;
    H5Sclose(space);
    return result;
}

bool read_vector(hid_t file, const char* name, hsize_t count, hid_t type, void* output) noexcept {
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    if (dataset < 0) return false;
    const bool result = has_extent(dataset, count)
        && H5Dread(dataset, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, output) >= 0;
    H5Dclose(dataset);
    return result;
}

bool read_axis(hid_t file, const char* name, unsigned count, unsigned stride, char* output) noexcept {
    const hid_t dataset = H5Dopen2(file, name, H5P_DEFAULT);
    if (dataset < 0) return false;
    const hid_t type = H5Dget_type(dataset);
    const int field = type >= 0 ? H5Tget_member_index(type, "index") : -1;
    const hid_t member = field >= 0 ? H5Tget_member_type(type, unsigned(field)) : -1;
    const hid_t memory = H5Tcreate(H5T_COMPOUND, stride);
    const bool result = memory >= 0 && member >= 0 && H5Tget_class(member) == H5T_STRING
        && H5Tis_variable_str(member) == 0 && H5Tget_size(member) == stride - 1
        && H5Tinsert(memory, "index", 0, member) >= 0 && has_extent(dataset, count)
        && H5Dread(dataset, memory, H5S_ALL, H5S_ALL, H5P_DEFAULT, output) >= 0;
    if (memory >= 0) H5Tclose(memory);
    if (member >= 0) H5Tclose(member);
    if (type >= 0) H5Tclose(type);
    H5Dclose(dataset);
    if (result)
        for (unsigned i = 0; i < count; ++i) output[size_t(i) * stride + stride - 1] = '\0';
    return result;
}

} // namespace

Fixture::~Fixture() { free(storage_); }

bool load_fixture(const char* path, Fixture& out) noexcept {
    if (out.storage_) return false;
    char default_path[4096];
    if (!path) {
        const char* root = getenv("CELLERATOR_DATA_ROOT");
        const char* home = getenv("HOME");
        const bool has_root = root && *root;
        const int length = snprintf(default_path, sizeof(default_path), "%s%s/data/test/reference/pbmc3k_raw.h5ad",
            has_root ? root : home ? home : "", has_root ? "" : "/data/Cellerator");
        if ((!has_root && (!home || !*home)) || length < 0 || size_t(length) >= sizeof(default_path)) {
            fprintf(stderr, "Set CELLERATOR_DATA_ROOT or supply the pinned PBMC3K H5AD path.\n");
            return false;
        }
        path = default_path;
    }
    const hid_t file = open_pinned_image(path);
    if (file < 0) {
        fprintf(stderr, "Could not open the pinned PBMC3K H5AD image at %s. Verify its SHA-256 and path.\n", path);
        return false;
    }

    constexpr size_t count_bytes = nonzeros * sizeof(float);
    constexpr size_t index_bytes = (rows + 1 + nonzeros) * sizeof(unsigned);
    constexpr size_t symbol_bytes = columns * symbol_stride, barcode_bytes = rows * barcode_stride;
    void* bytes = malloc(count_bytes + index_bytes + symbol_bytes + barcode_bytes);
    bool ok = false;
    if (bytes) {
        // These are the only two numeric element types in the pinned payload.
        static_assert(alignof(float) == alignof(unsigned));
        auto* counts = static_cast<float*>(bytes);
        auto* row_offsets = reinterpret_cast<unsigned*>(counts + nonzeros);
        unsigned* column_indices = row_offsets + rows + 1;
        auto* symbols = reinterpret_cast<char*>(column_indices + nonzeros);
        char* barcodes = symbols + symbol_bytes;
        ok = read_vector(file, "/X/data", nonzeros, H5T_NATIVE_FLOAT, counts)
            && read_vector(file, "/X/indptr", rows + 1, H5T_NATIVE_UINT, row_offsets)
            && read_vector(file, "/X/indices", nonzeros, H5T_NATIVE_UINT, column_indices)
            && read_axis(file, "/var", columns, symbol_stride, symbols)
            && read_axis(file, "/obs", rows, barcode_stride, barcodes);
        if (ok) {
            out.storage_ = bytes;
            out.rows = rows; out.columns = columns; out.nonzeros = nonzeros;
            out.counts = counts; out.row_offsets = row_offsets; out.column_indices = column_indices;
            out.symbols = symbols; out.barcodes = barcodes;
            out.symbol_stride = symbol_stride; out.barcode_stride = barcode_stride;
        }
    }
    H5Fclose(file);
    if (!ok) {
        free(bytes);
        fprintf(stderr, "Could not read the pinned PBMC3K counts and axes at %s.\n", path);
    }
    return ok;
}

} // namespace cellerator::example::pbmc
