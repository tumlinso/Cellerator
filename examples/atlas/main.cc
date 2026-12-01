#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
import cellerator.io;
#ifdef CELLERATOR_ATLAS_ANNDATA
import anndatapp;
#endif

namespace {

namespace io = cellerator::io;
using io::ScalarType;
using io::Status;

constexpr uint64_t block_cells = 1024;
constexpr size_t entry_capacity = 1024 * 1024;

struct Workspace {
    void *data;
    explicit Workspace(size_t bytes) : data(malloc(bytes ? bytes : 1)) {}
    ~Workspace() { free(data); }
    Workspace(const Workspace &) = delete;
    Workspace &operator=(const Workspace &) = delete;
};

struct Gene {
    const char *id;
    size_t length;
    uint64_t ordinal = UINT64_MAX;
    uint64_t detecting = 0;
    uint64_t last_cell = UINT64_MAX;
};

Status bind_feature(const char *id, size_t length, uint64_t ordinal,
                    Gene *genes, size_t count, size_t *panel) {
    for (size_t g = 0; g < count; ++g) {
        if (genes[g].length != length || memcmp(id, genes[g].id, length)) continue;
        if (genes[g].ordinal != UINT64_MAX) return Status::invalid_data;
        genes[g].ordinal = ordinal;
        panel[ordinal] = g;
        break;
    }
    return Status::ok;
}

#ifdef CELLERATOR_ATLAS_ANNDATA
Status prepare_anndata_panel(const char *path, uint64_t features, const char *column,
                             Gene *genes, size_t count, size_t *panel) {
    namespace ad = anndatapp;
    try {
        const auto data = ad::open_h5ad(path);
        const auto table = data.var();
        if (table.size() != features) return Status::invalid_data;
        if (!column) {
            const auto names = table.names();
            if (names.size() != features) return Status::invalid_data;
            for (uint64_t f = 0; f < features; ++f) {
                const auto &id = names[f];
                const auto status = bind_feature(id.data(), id.size(), f, genes, count, panel);
                if (status != Status::ok) return status;
            }
        } else {
            if (!table.contains(column)) return Status::invalid_data;
            const auto loaded = table.column(column).read();
            const auto view = loaded.view();
            const bool categorical = view.kind() == ad::ColumnKind::categorical;
            const auto labels = categorical ? view.categories() : view;
            if (labels.kind() != ad::ColumnKind::string) return Status::unsupported;
            for (uint64_t f = 0; f < features; ++f) {
                if (!view.valid(f)) continue;
                const int64_t i = categorical ? view.code(f) : int64_t(f);
                if (i < 0 || !labels.valid(i)) continue;
                const auto id = labels.string(i);
                const auto status = bind_feature(id.data(), id.size(), f, genes, count, panel);
                if (status != Status::ok) return status;
            }
        }
    } catch (const ad::Error &error) {
        fprintf(stderr, "%s: AnnData feature annotations: %s\n", path, error.what());
        return Status::io_error;
    }
    return Status::ok;
}
#endif

Status prepare_mex_panel(const io::Source &source, uint64_t features,
                         Gene *genes, size_t count, size_t *panel) {
    constexpr io::Axis axis = io::Axis::row;
    const io::Range range{0, features};
    if (!source.axis_requirements || !source.read_axis_into) return Status::unsupported;
    io::AxisRequirements shape;
    auto status = source.axis_requirements(source.context, axis, range, &shape, nullptr);
    if (status != Status::ok) return status;
    if (shape.rows != features || shape.fields >= SIZE_MAX / sizeof(uint64_t)) return Status::invalid_data;
    Workspace text(shape.text_bytes), rows((features + 1) * sizeof(uint64_t)),
        fields((shape.fields + 1) * sizeof(uint64_t));
    if (!text.data || !rows.data || !fields.data) return Status::capacity;
    auto *row = static_cast<uint64_t *>(rows.data);
    auto *field = static_cast<uint64_t *>(fields.data);
    auto *labels = static_cast<char *>(text.data);
    status = source.read_axis_into(source.context, axis, range,
        {row, features + 1, field, shape.fields + 1, labels, shape.text_bytes}, &shape, nullptr);
    if (status != Status::ok) return status;
    for (uint64_t f = 0; f < features; ++f) {
        if (row[f] == row[f + 1]) continue;
        const uint64_t k = row[f];
        status = bind_feature(labels + field[k], field[k + 1] - field[k], f, genes, count, panel);
        if (status != Status::ok) return status;
    }
    return Status::ok;
}

double count_value(const void *values, ScalarType type, uint64_t i) {
    switch (type) {
    case ScalarType::boolean:
    case ScalarType::u8: return static_cast<const uint8_t *>(values)[i];
    case ScalarType::i8: return static_cast<const int8_t *>(values)[i];
    case ScalarType::i16: return static_cast<const int16_t *>(values)[i];
    case ScalarType::u16: return static_cast<const uint16_t *>(values)[i];
    case ScalarType::i32: return static_cast<const int32_t *>(values)[i];
    case ScalarType::u32: return static_cast<const uint32_t *>(values)[i];
    case ScalarType::i64: return double(static_cast<const int64_t *>(values)[i]);
    case ScalarType::u64: return double(static_cast<const uint64_t *>(values)[i]);
    case ScalarType::f32: return static_cast<const float *>(values)[i];
    case ScalarType::f64: return static_cast<const double *>(values)[i];
    default: return __builtin_nan("");
    }
}

uint64_t index_value(const void *indices, size_t width, uint64_t i) {
    return width == 4 ? static_cast<const uint32_t *>(indices)[i]
                      : static_cast<const uint64_t *>(indices)[i];
}

bool detect(Gene &gene, uint64_t cell, double value) {
    if (!__builtin_isfinite(value) || value < 0 || __builtin_floor(value) != value) return false;
    if (value > 0 && gene.last_cell != cell) {
        gene.last_cell = cell;
        ++gene.detecting;
    }
    return true;
}

Status scan_cells(const io::Source &source, bool forward, io::Axis cells_axis,
                  uint64_t cells, uint64_t features, const size_t *panel, Gene *genes, size_t count,
                  io::Destination dst) {
    const bool dense = source.info.layout == io::Layout::dense;
    const size_t v = io::scalar_bytes(source.info.value), i = io::scalar_bytes(source.info.index),
        o = io::scalar_bytes(source.info.offset);
    if (!v || source.info.value == ScalarType::f16) return Status::unsupported;
    if (dense && (features > entry_capacity || cells_axis != io::Axis::row)) return Status::unsupported;
    if (!dense && (io::major_axis(source.info.layout) != cells_axis ||
        (i != 4 && i != 8) || (o != 4 && o != 8))) return Status::unsupported;
    if (forward ? !source.read_next_into : !source.prepare || !source.read_into) return Status::unsupported;
    uint64_t first = 0;
    while (first < cells) {
        uint64_t n = cells - first < block_cells ? cells - first : block_cells;
        io::MatrixView view;
        Status status;
        if (forward) {
            status = source.read_next_into(source.context, n, dst, &view, nullptr);
        } else {
            if (dense && features && n > entry_capacity / features) n = entry_capacity / features;
            io::ReadPlan plan;
            for (;;) {
                const io::Block block = cells_axis == io::Axis::row
                    ? io::Block{{first, n}, {0, features}} : io::Block{{0, features}, {first, n}};
                status = source.prepare(source.context, block, &plan, nullptr);
                if (status != Status::ok) return status;
                if (plan.entries <= entry_capacity) break;
                if (n == 1) return Status::capacity;
                n /= 2;
            }
            status = source.read_into(source.context, plan, dst, &view, nullptr);
        }
        if (status != Status::ok) return status;
        const auto range = cells_axis == io::Axis::row ? view.block.rows : view.block.columns;
        if (range.first != first || !range.count || range.count > n) return Status::invalid_data;
        if (dense) {
            const auto *data = static_cast<const char *>(view.values);
            for (size_t g = 0; g < count; ++g) {
                if (genes[g].ordinal == UINT64_MAX) continue;
                const auto *column = data + ptrdiff_t(genes[g].ordinal) * view.column_stride_bytes;
                for (uint64_t r = 0; r < range.count; ++r)
                    if (!detect(genes[g], first + r, count_value(column + ptrdiff_t(r) * view.row_stride_bytes, view.value, 0)))
                        return Status::invalid_data;
            }
        } else {
            for (uint64_t r = 0; r < range.count; ++r) {
                const uint64_t begin = index_value(view.offsets, o, r);
                const uint64_t end = index_value(view.offsets, o, r + 1);
                if (begin > end || end > view.entries) return Status::invalid_data;
                for (uint64_t j = begin; j < end; ++j) {
                    const uint64_t feature = index_value(view.indices, i, j);
                    if (feature >= features) return Status::invalid_data;
                    const size_t g = panel[feature];
                    if (g != SIZE_MAX && !detect(genes[g], first + r, count_value(view.values, view.value, j)))
                        return Status::invalid_data;
                }
            }
        }
        first += range.count;
    }
    if (!forward) return Status::ok;
    io::MatrixView end;
    const auto status = source.read_next_into(source.context, 1, dst, &end, nullptr);
    if (status != Status::end) return status == Status::ok ? Status::invalid_data : status;
    return end.validation == io::Validation::source_verified ? Status::ok : Status::invalid_data;
}

Status summarize(const char *path, const char *feature_column, Gene *genes, size_t count,
                 io::Destination dst, uint64_t &cells) {
    struct stat input;
    if (stat(path, &input)) return Status::io_error;
    const bool mex = S_ISDIR(input.st_mode);
    if (!mex && !S_ISREG(input.st_mode)) return Status::unsupported;
    if (mex && feature_column) return Status::invalid_argument;
    io::Matrix matrix;
    auto status = mex ? io::open_mex(path, {.allow_provisional = true}, &matrix)
                      : io::open_matrix(path, {.format = io::Format::anndata}, &matrix);
    if (status != Status::ok) return status;
    io::ReadContext reader;
    status = reader.prepare(matrix);
    if (status != Status::ok) return status;
    const auto source = reader.source();
    const auto info = source.info;
    const io::Axis cells_axis = mex ? io::Axis::column : io::Axis::row;
    const uint64_t features = mex ? info.rows : info.columns;
    cells = mex ? info.columns : info.rows;
    if (features >= SIZE_MAX / sizeof(uint64_t)) return Status::capacity;
    if (mex) {
        // A zero-size axis selection still checks MEX barcode record count.
        io::AxisRequirements barcodes;
        status = source.axis_requirements(source.context, cells_axis, {}, &barcodes, nullptr);
        if (status != Status::ok) return status;
    }
    Workspace projection(features * sizeof(size_t));
    if (!projection.data) return Status::capacity;
    auto *panel = static_cast<size_t *>(projection.data);
    for (uint64_t f = 0; f < features; ++f) panel[f] = SIZE_MAX;
    if (mex) {
        status = prepare_mex_panel(source, features, genes, count, panel);
    } else {
#ifdef CELLERATOR_ATLAS_ANNDATA
        status = prepare_anndata_panel(path, features, feature_column, genes, count, panel);
#else
        status = Status::unsupported;
#endif
    }
    if (status != Status::ok) return status;
    return scan_cells(source, mex, cells_axis, cells, features, panel, genes, count, dst);
}

// Keep empty TSV fields visible, so a missing label cannot shift later columns.
int split(char *line, char **fields, int capacity) {
    line[strcspn(line, "\r\n")] = '\0';
    int n = 0;
    for (char *p = line; p && n < capacity;) {
        fields[n++] = p;
        p = strchr(p, '\t');
        if (p) *p++ = '\0';
    }
    return n;
}

bool run(FILE *manifest, const char *manifest_path, Gene *genes, size_t count) {
    constexpr char header[] = "study\tspecimen\tstage\tsomites\tassay\tmatrix_path";
    constexpr char extended[] = "study\tspecimen\tstage\tsomites\tassay\tmatrix_path\tfeature_column";
    char line[8192], path[8192], *fields[8];
    if (!fgets(line, sizeof(line), manifest)) return false;
    line[strcspn(line, "\r\n")] = '\0';
    const int columns = strcmp(line, header) == 0 ? 6 : strcmp(line, extended) == 0 ? 7 : 0;
    if (!columns) {
        fputs("Expected specimen TSV columns study, specimen, stage, somites, assay, matrix_path and optional feature_column.\n", stderr);
        return false;
    }
    const char *slash = strrchr(manifest_path, '/');
    const size_t directory = slash ? slash - manifest_path + 1 : 0;
    if (directory >= sizeof(path)) return false;
    memcpy(path, manifest_path, directory);
    Workspace values(entry_capacity * sizeof(uint64_t)), indices(entry_capacity * sizeof(uint64_t)),
        offsets((block_cells + 1) * sizeof(uint64_t));
    if (!values.data || !indices.data || !offsets.data) return false;
    const io::Destination dst{{values.data, indices.data, offsets.data,
        entry_capacity * sizeof(uint64_t), entry_capacity * sizeof(uint64_t), (block_cells + 1) * sizeof(uint64_t)}};
    uint64_t row = 1;
    puts("study\tspecimen\tstage\tsomites\tassay\tgene_id\tmeasured\tdetecting_cells\tprofiled_cells");
    while (fgets(line, sizeof(line), manifest)) {
        ++row;
        if (!strchr(line, '\n') && !feof(manifest)) return false;
        const int n = split(line, fields, 8);
        bool valid = n == columns;
        for (int j = 0; valid && j < 6; ++j) valid = fields[j][0] != '\0';
        if (!valid) {
            fprintf(stderr, "%s:%" PRIu64 " invalid specimen record\n", manifest_path, row);
            return false;
        }
        const char *input = fields[5];
        if (*input != '/') {
            const size_t length = strlen(input);
            if (length >= sizeof(path) - directory) return false;
            memcpy(path + directory, input, length + 1);
            input = path;
        }
        const char *column = columns == 7 && *fields[6] && strcmp(fields[6], "-") != 0 ? fields[6] : nullptr;
        for (size_t g = 0; g < count; ++g)
            genes[g] = {genes[g].id, genes[g].length};
        uint64_t cells;
        const auto status = summarize(input, column, genes, count, dst, cells);
        if (status != Status::ok) {
            fprintf(stderr, "%s:%" PRIu64 " specimen %s (%s) returned Cellerator I/O status %u\n",
                    manifest_path, row, fields[1], input, unsigned(status));
            return false;
        }
        for (size_t g = 0; g < count; ++g) {
            printf("%s\t%s\t%s\t%s\t%s\t%s\t", fields[0], fields[1], fields[2], fields[3], fields[4], genes[g].id);
            if (genes[g].ordinal == UINT64_MAX) printf("no\tNA\t%" PRIu64 "\n", cells);
            else printf("yes\t%" PRIu64 "\t%" PRIu64 "\n", genes[g].detecting, cells);
        }
    }
    return row > 1 && !ferror(manifest) && fflush(stdout) == 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s specimens.tsv ensembl_id [ensembl_id ...]\n", argv[0]);
        return 2;
    }
    const size_t count = size_t(argc - 2);
    Workspace storage(count * sizeof(Gene));
    if (!storage.data) return 1;
    auto *genes = static_cast<Gene *>(storage.data);
    for (size_t g = 0; g < count; ++g) {
        const char *id = argv[g + 2];
        if (!*id || strpbrk(id, "\t\r\n")) return 2;
        for (size_t p = 0; p < g; ++p) {
            if (strcmp(genes[p].id, id)) continue;
            fprintf(stderr, "Repeated gene ID %s\n", id);
            return 2;
        }
        genes[g] = {id, strlen(id)};
    }
    FILE *manifest = fopen(argv[1], "r");
    if (!manifest) {
        perror(argv[1]);
        return 1;
    }
    const bool ok = run(manifest, argv[1], genes, count);
    fclose(manifest);
    return !ok;
}
