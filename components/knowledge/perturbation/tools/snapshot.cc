#include "snapshot.hh"

#include <curl/curl.h>
#include <openssl/evp.h>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::knowledge::perturbation::tool {
namespace {

constexpr char schema[] = "cellerator.knowledge.snapshot.v1";
constexpr char trrust_release[] = "2018-04-16";
constexpr char trrust_license[] = "CC-BY-SA-4.0";
constexpr char trrust_attribution[] = "Han et al., TRRUST v2, doi:10.1093/nar/gkx1013";
constexpr char reactome_license[] = "CC0-1.0";
constexpr char reactome_attribution[] = "Reactome Pathway Database (reactome.org)";
constexpr char reactome_query[] = "https://reactome.org/ContentService/data/query/";
constexpr char reactome_version_url[] = "https://reactome.org/ContentService/data/database/version";
constexpr char manifest_file[] = "snapshot.json";
constexpr size_t max_response_bytes = 64 * 1024 * 1024;

constexpr struct TrrustSource {
    const char* id;
    const char* url;
    const char* sha256;
} trrust_sources[]{
    {"human", "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv",
     "9b909319ccc8e36588b5a1bd3640e0dfba03936c6fc154cc4304d742bec11bed"},
    {"mouse", "https://www.grnpedia.org/trrust/data/trrust_rawdata.mouse.tsv",
     "4847c960c7c2ce0173b056184137b1cc71e8d61d1b1edc825247504ad882dd55"},
};

bool join_path(const char* directory, const char* file, char (&path)[PATH_MAX]) {
    if (!directory || !*directory || !file || !*file) return false;
    const int n = snprintf(path, sizeof path, "%s%s%s", directory,
        directory[strlen(directory) - 1] == '/' ? "" : "/", file);
    return n > 0 && size_t(n) < sizeof path;
}

bool ensure_directory(const char* path) {
    if (mkdir(path, 0777) == 0) return true;
    if (errno != EEXIST) return false;
    struct stat info{};
    return stat(path, &info) == 0 && S_ISDIR(info.st_mode);
}

bool fail(const char* message, const char* name) {
    fprintf(stderr, "cellerator-knowledge: %s: %s\n", message, name ? name : "(missing)");
    return false;
}

bool equal(const char* a, const char* b) { return a && b && strcmp(a, b) == 0; }

const char* field(const json_t* object, const char* name) {
    return json_string_value(json_object_get(object, name));
}

bool digits(const char* s) {
    if (!s || *s < '1' || *s > '9') return false;
    for (++s; *s; ++s)
        if (*s < '0' || *s > '9') return false;
    return true;
}

bool stable_id(const char* id) {
    if (!id || strlen(id) < 7 || strlen(id) >= 64 || id[0] != 'R' || id[1] != '-' || id[5] != '-')
        return false;
    for (int i = 2; i < 5; ++i)
        if (id[i] < 'A' || id[i] > 'Z') return false;
    return digits(id + 6);
}

bool query_id(const char* id) {
    return stable_id(id) || (id && strlen(id) < 64 && digits(id));
}

bool sha256(const char* bytes, size_t length, char (&hex)[65]) {
    unsigned char digest[32];
    unsigned int n = 0;
    if (EVP_Digest(bytes, length, digest, &n, EVP_sha256(), nullptr) != 1 || n != sizeof digest)
        return false;
    constexpr char digits[] = "0123456789abcdef";
    for (unsigned int i = 0; i < n; ++i) {
        hex[2*i] = digits[digest[i] >> 4];
        hex[2*i + 1] = digits[digest[i] & 15];
    }
    hex[64] = '\0';
    return true;
}

bool object_name(const char* hash, char (&file)[77]) {
    if (!hash || strlen(hash) != 64) return false;
    for (size_t i = 0; i < 64; ++i)
        if ((hash[i] < '0' || hash[i] > '9') && (hash[i] < 'a' || hash[i] > 'f')) return false;
    return snprintf(file, sizeof file, "sha256-%s.data", hash) == 76;
}

bool load_file(const char* path, char** bytes, size_t* length) {
    const int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat info{};
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size < 0 ||
        uint64_t(info.st_size) > max_response_bytes) {
        close(fd);
        return false;
    }
    const size_t n = size_t(info.st_size);
    char* data = static_cast<char*>(malloc(n + 1));
    if (!data) { close(fd); return false; }
    size_t used = 0;
    ssize_t got = 0;
    while (used < n) {
        got = read(fd, data + used, n - used);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        used += size_t(got);
    }
    if (used == n) {
        do { got = read(fd, data + n, 1); } while (got < 0 && errno == EINTR);
    }
    close(fd);
    if (used != n || got != 0) { free(data); return false; }
    data[n] = '\0';
    *bytes = data;
    *length = n;
    return true;
}

bool matches_file(const char* path, const char* hash) {
    char *bytes = nullptr, actual[65];
    size_t n = 0;
    if (!load_file(path, &bytes, &n)) return false;
    const bool ok = sha256(bytes, n, actual) && equal(actual, hash);
    free(bytes);
    return ok;
}

bool make_temp(const char* directory, char (&path)[PATH_MAX], int* fd) {
    if (!join_path(directory, ".knowledge-XXXXXX", path)) return fail("path is too long", directory);
    *fd = mkstemp(path);
    return *fd >= 0 || fail("cannot create temporary file", directory);
}

struct Download {
    FILE* file;
    size_t written;
};

size_t write_download(char* bytes, size_t size, size_t count, void* data) {
    auto& output = *static_cast<Download*>(data);
    if (size && count > (max_response_bytes - output.written) / size) return 0;
    const size_t n = fwrite(bytes, 1, size * count, output.file);
    output.written += n;
    return n;
}

bool download(CURL* curl, const char* directory, const char* url, char (&temp)[PATH_MAX]) {
    int fd;
    if (!make_temp(directory, temp, &fd)) return false;
    FILE* file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        unlink(temp);
        return fail("cannot open temporary file", temp);
    }
    Download output{file, 0};
    const bool configured = curl_easy_setopt(curl, CURLOPT_URL, url) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &output) == CURLE_OK;
    const CURLcode code = configured ? curl_easy_perform(curl) : CURLE_FAILED_INIT;
    bool ok = code == CURLE_OK && fflush(file) == 0 && fsync(fd) == 0;
    if (fclose(file) != 0) ok = false;
    if (ok) return true;
    unlink(temp);
    if (code != CURLE_OK) fprintf(stderr, "cellerator-knowledge: %s\n", curl_easy_strerror(code));
    return fail("download failed", url);
}

CURL* open_curl() {
    CURL* curl = curl_easy_init();
    if (!curl) return nullptr;
    if (curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "https") == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "https") == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L) == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "curl/" LIBCURL_VERSION " CelleratorKnowledge/1") == CURLE_OK &&
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_download) == CURLE_OK) return curl;
    curl_easy_cleanup(curl);
    return nullptr;
}

bool publish_object(const char* directory, const char* temp, const char* hash,
    char (&file)[77]) {
    char path[PATH_MAX];
    if (!object_name(hash, file) || !join_path(directory, file, path))
        return fail("cannot name source object", directory);
    if (link(temp, path) == 0) return true;
    if (errno == EEXIST) {
        // A reader of any published manifest can keep using this content address.
        if (matches_file(path, hash)) return true;
        if (rename(temp, path) == 0) return true;
    }
    return fail("cannot publish source object", path);
}

bool fill_entry(json_t* entry, const char* source, const char* release, const char* url,
    const char* hash, const char* file, const char* license, const char* attribution) {
    return json_object_set_new(entry, "source", json_string(source)) == 0 &&
        json_object_set_new(entry, "release", json_string(release)) == 0 &&
        json_object_set_new(entry, "url", json_string(url)) == 0 &&
        json_object_set_new(entry, "sha256", json_string(hash)) == 0 &&
        json_object_set_new(entry, "file", json_string(file)) == 0 &&
        json_object_set_new(entry, "license", json_string(license)) == 0 &&
        json_object_set_new(entry, "attribution", json_string(attribution)) == 0;
}

bool add_trrust(CURL* curl, const char* directory, json_t* records, const TrrustSource& source) {
    char temp[PATH_MAX], file[77];
    if (!download(curl, directory, source.url, temp)) return false;
    bool ok = matches_file(temp, source.sha256);
    if (ok) ok = publish_object(directory, temp, source.sha256, file);
    else fail("TRRUST download differs from the pinned SHA-256", source.url);
    unlink(temp);
    if (!ok) return false;

    json_t* entry = json_pack("{s:s}", "id", source.id);
    ok = entry && fill_entry(entry, "trrust", trrust_release, source.url, source.sha256,
        file, trrust_license, trrust_attribution) && json_array_append(records, entry) == 0;
    json_decref(entry);
    return ok;
}

json_int_t reactome_version(CURL* curl, const char* directory) {
    char temp[PATH_MAX];
    if (!download(curl, directory, reactome_version_url, temp)) return 0;
    json_t* version = json_load_file(temp, JSON_DECODE_ANY | JSON_REJECT_DUPLICATES, nullptr);
    unlink(temp);
    const json_int_t number = json_integer_value(version);
    json_decref(version);
    if (number < 1) fail("invalid Reactome release", reactome_version_url);
    return number;
}

bool enqueue_reactome(json_t* records, const char* id) {
    const size_t n = json_array_size(records);
    for (size_t i = 2; i < n; ++i)
        if (equal(field(json_array_get(records, i), "id"), id)) return true;
    return json_array_append_new(records, json_pack("{s:s}", "id", id)) == 0;
}

bool has_root(const json_t* roots, const char* id) {
    const size_t n = json_array_size(roots);
    for (size_t i = 0; i < n; ++i)
        if (equal(json_string_value(json_array_get(roots, i)), id)) return true;
    return false;
}

bool add_reactome(CURL* curl, const char* directory, const char* release, const json_t* roots,
    json_t* records, json_t* entry) {
    const char* id = field(entry, "id");
    char url[sizeof reactome_query + 64], temp[PATH_MAX];
    snprintf(url, sizeof url, "%s%s", reactome_query, id);
    if (!download(curl, directory, url, temp)) return false;
    char *bytes = nullptr, hash[65], file[77], entity_id[64];
    size_t n = 0;
    const bool loaded = load_file(temp, &bytes, &n);
    json_error_t error{};
    json_t* record = loaded ? json_loadb(bytes, n, JSON_REJECT_DUPLICATES, &error) : nullptr;
    const bool object = json_is_object(record) && parse_reactome_id(record, entity_id);
    char numeric_id[64];
    bool ok = object && (equal(id, entity_id) ||
        (parse_reactome_database_id(json_object_get(record, "dbId"), numeric_id) && equal(id, numeric_id)));
    if (!ok) fail(record ? "invalid Reactome record for query" : "cannot read Reactome JSON", id);
    if (ok && has_root(roots, id) && !equal(field(record, "schemaClass"), "Complex"))
        ok = fail("selected Reactome root is not a complex", id);

    constexpr const char* links[]{"hasComponent", "hasMember", "hasCandidate"};
    for (const char* key : links) {
        if (!ok) break;
        const json_t* members = json_object_get(record, key);
        if (!members || json_is_null(members)) continue;
        if (!json_is_array(members)) { ok = fail("invalid Reactome membership list", key); break; }
        const size_t count = json_array_size(members);
        for (size_t i = 0; i < count; ++i) {
            char child[64];
            if (!parse_reactome_id(json_array_get(members, i), child)) {
                ok = fail("invalid Reactome member identifier in", id);
                break;
            }
            if (!enqueue_reactome(records, child)) { ok = false; break; }
        }
    }
    ok = ok && sha256(bytes, n, hash) && publish_object(directory, temp, hash, file) &&
        fill_entry(entry, "reactome", release, url, hash, file, reactome_license, reactome_attribution);
    free(bytes);
    json_decref(record);
    unlink(temp);
    return ok;
}

bool add_roots(json_t* roots, const char* const* ids, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        const char* id = ids[i];
        if (!stable_id(id)) return fail("invalid Reactome stable identifier", id);
        const size_t n = json_array_size(roots);
        size_t j = 0;
        while (j < n && strcmp(json_string_value(json_array_get(roots, j)), id) < 0) ++j;
        if (j < n && equal(json_string_value(json_array_get(roots, j)), id)) continue;
        if (json_array_insert_new(roots, j, json_string(id)) != 0) return false;
    }
    return true;
}

bool publish_manifest(const char* directory, json_t* manifest) {
    char path[PATH_MAX], temp[PATH_MAX];
    int fd;
    if (!join_path(directory, manifest_file, path) || !make_temp(directory, temp, &fd)) return false;
    struct stat info{};
    bool ok = json_dumpfd(manifest, fd, JSON_INDENT(2) | JSON_SORT_KEYS) == 0 &&
        write(fd, "\n", 1) == 1 && fstat(fd, &info) == 0 && info.st_size >= 0 &&
        uint64_t(info.st_size) <= max_response_bytes && fsync(fd) == 0;
    if (close(fd) != 0) ok = false;
    const int dir_fd = open(directory, O_RDONLY | O_CLOEXEC | O_DIRECTORY);
    if (dir_fd < 0) ok = false;
    if (ok) ok = fsync(dir_fd) == 0 && rename(temp, path) == 0;
    if (ok) static_cast<void>(fsync(dir_fd));
    if (dir_fd >= 0) close(dir_fd);
    if (ok) return true;
    unlink(temp);
    return fail("cannot publish snapshot manifest", path);
}

bool valid_manifest(const json_t* manifest) {
    const json_t* roots = json_object_get(manifest, "reactome_roots");
    const json_t* records = json_object_get(manifest, "records");
    const json_t* version = json_object_get(manifest, "reactome_release");
    const char* trrust = field(manifest, "trrust_release");
    const size_t root_count = json_array_size(roots), record_count = json_array_size(records);
    if (!equal(field(manifest, "schema"), schema) || !trrust || !*trrust ||
        !json_is_array(roots) || !json_is_array(records) || record_count < 2 ||
        (root_count ? json_integer_value(version) < 1 : !json_is_null(version))) return false;
    char release[64];
    snprintf(release, sizeof release, "%" JSON_INTEGER_FORMAT, json_integer_value(version));
    bool human = false, mouse = false;
    for (size_t i = 0; i < record_count; ++i) {
        const json_t* entry = json_array_get(records, i);
        const char *source = field(entry, "source"), *id = field(entry, "id"),
            *url = field(entry, "url"), *license = field(entry, "license"),
            *attribution = field(entry, "attribution"), *record_release = field(entry, "release");
        char file[77];
        if (!url || !*url || !license || !*license || !attribution || !*attribution ||
            !object_name(field(entry, "sha256"), file) || !equal(field(entry, "file"), file)) return false;
        if (equal(source, "trrust") && equal(record_release, trrust)) {
            if (equal(id, "human") && !human) human = true;
            else if (equal(id, "mouse") && !mouse) mouse = true;
            else return false;
        } else if (equal(source, "reactome") && root_count && query_id(id) && equal(record_release, release)) {
            for (size_t j = 0; j < i; ++j)
                if (equal(field(json_array_get(records, j), "id"), id)) return false;
        } else return false;
    }
    for (size_t i = 0; i < root_count; ++i) {
        const char* id = json_string_value(json_array_get(roots, i));
        if (!stable_id(id)) return false;
        for (size_t j = 0; j < i; ++j)
            if (equal(json_string_value(json_array_get(roots, j)), id)) return false;
        size_t j = 0;
        while (j < record_count && !equal(field(json_array_get(records, j), "id"), id)) ++j;
        if (j == record_count) return false;
    }
    return human && mouse;
}

}  // namespace

bool make_directories(const char* directory) noexcept {
    if (!directory || !*directory) return fail("missing directory", directory);
    char path[PATH_MAX];
    size_t n = strlen(directory);
    if (n >= sizeof path) return fail("path is too long", directory);
    memcpy(path, directory, n + 1);
    while (n > 1 && path[n - 1] == '/') path[--n] = '\0';
    for (size_t i = 1; i < n; ++i) {
        if (path[i] != '/' || path[i - 1] == '/') continue;
        path[i] = '\0';
        if (!ensure_directory(path)) return fail("cannot create directory", path);
        path[i] = '/';
    }
    return ensure_directory(path) || fail("cannot create directory", path);
}

bool parse_reactome_id(const json_t* object, char (&id)[64]) noexcept {
    const bool structured = json_is_object(object);
    const char* name = structured ? field(object, "stId") : json_string_value(object);
    if (query_id(name)) { memcpy(id, name, strlen(name) + 1); return true; }
    return parse_reactome_database_id(structured ? json_object_get(object, "dbId") : object, id);
}

bool parse_reactome_database_id(const json_t* value, char (&id)[64]) noexcept {
    const json_int_t n = json_integer_value(value);
    if (n > 0) { snprintf(id, sizeof id, "%" JSON_INTEGER_FORMAT, n); return true; }
    const char* name = json_string_value(value);
    if (!name || strlen(name) >= sizeof id || !digits(name)) return false;
    memcpy(id, name, strlen(name) + 1);
    return true;
}

bool fetch_snapshot(const char* directory, const char* const* reactome_roots,
    size_t root_count) noexcept {
    if (root_count && !reactome_roots) return fail("missing roots", directory);
    json_t* manifest = json_pack("{s:s,s:s,s:[],s:[],s:n}", "schema", schema,
        "trrust_release", trrust_release, "reactome_roots", "records", "reactome_release");
    if (!manifest) return fail("cannot allocate snapshot manifest", directory);
    json_t* roots = json_object_get(manifest, "reactome_roots");
    json_t* records = json_object_get(manifest, "records");
    bool ok = add_roots(roots, reactome_roots, root_count) && make_directories(directory);
    const bool initialized = ok && curl_global_init(CURL_GLOBAL_DEFAULT) == CURLE_OK;
    CURL* curl = initialized ? open_curl() : nullptr;
    if (ok && !curl) ok = fail("cannot initialize HTTPS downloader", directory);
    for (const auto& source : trrust_sources)
        if (ok) ok = add_trrust(curl, directory, records, source);

    if (ok && root_count) {
        const json_int_t version = reactome_version(curl, directory);
        char release[64];
        snprintf(release, sizeof release, "%" JSON_INTEGER_FORMAT, version);
        ok = version > 0 && json_object_set_new(manifest, "reactome_release", json_integer(version)) == 0;
        for (size_t i = 0; ok && i < json_array_size(roots); ++i)
            ok = enqueue_reactome(records, json_string_value(json_array_get(roots, i)));
        for (size_t i = 2; ok && i < json_array_size(records); ++i)
            ok = add_reactome(curl, directory, release, roots, records, json_array_get(records, i));
        if (ok && reactome_version(curl, directory) != version)
            ok = fail("Reactome release changed during acquisition", directory);
    }
    if (ok) ok = valid_manifest(manifest) && publish_manifest(directory, manifest);
    if (curl) curl_easy_cleanup(curl);
    if (initialized) curl_global_cleanup();
    json_decref(manifest);
    return ok;
}

json_t* open_snapshot(const char* directory) noexcept {
    char path[PATH_MAX], *bytes = nullptr;
    size_t n = 0;
    if (!join_path(directory, manifest_file, path)) { fail("invalid snapshot directory", directory); return nullptr; }
    if (!load_file(path, &bytes, &n)) { fail("cannot read snapshot manifest", path); return nullptr; }
    json_t* manifest = json_loadb(bytes, n, JSON_REJECT_DUPLICATES, nullptr);
    free(bytes);
    if (manifest && valid_manifest(manifest)) return manifest;
    json_decref(manifest);
    fail("invalid snapshot manifest", path);
    return nullptr;
}

bool read_snapshot_payload(const char* directory, const json_t* entry, char** bytes,
    size_t* length) noexcept {
    if (!bytes || !length) return false;
    *bytes = nullptr;
    *length = 0;
    const char* hash = field(entry, "sha256");
    char file[77], path[PATH_MAX], actual[65];
    if (!object_name(hash, file) || !equal(field(entry, "file"), file) || !join_path(directory, file, path))
        return fail("invalid snapshot object reference", field(entry, "id"));
    if (!load_file(path, bytes, length)) return fail("cannot read snapshot payload", path);
    if (sha256(*bytes, *length, actual) && equal(actual, hash)) return true;
    free(*bytes);
    *bytes = nullptr;
    *length = 0;
    return fail("SHA-256 mismatch", path);
}

}  // namespace cellerator::knowledge::perturbation::tool
