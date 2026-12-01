#include "compile.hh"
#include "snapshot.hh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace {

constexpr char usage[] =
    "Usage:\n"
    "  cellerator-knowledge fetch [--output DIR] [--reactome STABLE_ID ...]\n"
    "  cellerator-knowledge compile [--snapshot DIR] --output DIR\n"
    "\n"
    "The default snapshot is $CELLERATOR_DATA_ROOT/reference/biology/knowledge.\n"
    "CELLERATOR_DATA_ROOT defaults to $HOME/data/Cellerator.\n";

int usage_error(const char* message) {
    fprintf(stderr, "%s\n%s", message, usage);
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    namespace tool = cellerator::knowledge::perturbation::tool;
    if (argc == 2 && !strcmp(argv[1], "--help")) {
        fputs(usage, stdout);
        return 0;
    }
    if (argc < 2) return usage_error("Choose fetch or compile.");
    const bool fetch = !strcmp(argv[1], "fetch");
    if (!fetch && strcmp(argv[1], "compile")) return usage_error("Unknown command.");

    const char* snapshot = nullptr;
    const char* output = nullptr;
    size_t root_count = 0;
    const char** roots = static_cast<const char**>(calloc(size_t(argc), sizeof(char*)));
    if (!roots) {
        fputs("Cannot provision Reactome root selection.\n", stderr);
        return 1;
    }

    for (int i = 2; i < argc; ++i) {
        const char* option = argv[i];
        if (i+1 == argc || !argv[i+1][0] || argv[i+1][0] == '-') {
            free(roots);
            return usage_error("Each option requires a value.");
        }
        if (!strcmp(option, "--output") && !output) output = argv[++i];
        else if (!fetch && !strcmp(option, "--snapshot") && !snapshot) snapshot = argv[++i];
        else if (fetch && !strcmp(option, "--reactome")) roots[root_count++] = argv[++i];
        else {
            fprintf(stderr, "Unexpected option '%s'.\n", option);
            free(roots);
            return usage_error("Check the options for the selected command.");
        }
    }
    if (!fetch && !output) {
        free(roots);
        return usage_error("Compilation requires --output DIR.");
    }

    char default_snapshot[4096];
    if ((fetch && !output) || (!fetch && !snapshot)) {
        const char* root = getenv("CELLERATOR_DATA_ROOT");
        const bool fallback = !root || !*root;
        if (fallback) root = getenv("HOME");
        if (!root || !*root) {
            free(roots);
            return usage_error("Specify a snapshot directory or set CELLERATOR_DATA_ROOT.");
        }
        const int count = snprintf(default_snapshot, sizeof default_snapshot, "%s%s/reference/biology/knowledge",
            root, fallback ? "/data/Cellerator" : "");
        if (count < 0 || size_t(count) >= sizeof default_snapshot) {
            free(roots);
            return usage_error("The default snapshot path is too long.");
        }
        if (fetch) output = default_snapshot;
        else snapshot = default_snapshot;
    }

    const bool ok = fetch ? tool::fetch_snapshot(output, roots, root_count) : tool::compile_snapshot(snapshot, output);
    free(roots);
    return ok ? 0 : 1;
}
