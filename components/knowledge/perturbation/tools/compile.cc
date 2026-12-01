#include "compile.hh"
#include "snapshot.hh"

#include <Cellerator/knowledge/perturbation/catalog.hh>

#include <openssl/evp.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cellerator::knowledge::perturbation::tool {
namespace {

struct Payload {
    char* bytes = nullptr;
    size_t size = 0;
    json_t* object = nullptr;
    const char* id = nullptr;
    uint32_t taxon = 0;
    uint32_t entity = invalid_index;
};

struct EntityKey {
    const char* id = nullptr;
    uint32_t taxon = 0;
    uint32_t entity = invalid_index;
};

struct Catalog {
    SourceArtifact* sources = nullptr;
    Payload* payloads = nullptr;
    Entity* entities = nullptr;
    Membership* memberships = nullptr;
    RegulatoryAssertion* assertions = nullptr;
    Citation* citations = nullptr;
    const char** summations = nullptr;
    EntityKey* keys = nullptr;
    char* strings = nullptr;
    size_t string_count = 0, string_capacity = 0, key_capacity = 0;
    uint32_t source_count = 0, entity_count = 0, membership_count = 0;
    uint32_t assertion_count = 0, citation_count = 0, summation_count = 0;
    char revision[65]{};

    Catalog() = default;
    Catalog(const Catalog&) = delete;
    Catalog& operator=(const Catalog&) = delete;
    ~Catalog() {
        if (payloads) for (uint32_t i = 0; i < source_count; ++i) {
            json_decref(payloads[i].object);
            free(payloads[i].bytes);
        }
        free(payloads);
        free(sources);
        free(entities);
        free(memberships);
        free(assertions);
        free(citations);
        free(summations);
        free(keys);
        free(strings);
    }

    const char* store(const char* format, ...) noexcept {
        const size_t capacity = string_capacity - string_count;
        if (!capacity) return nullptr;
        char* text = strings + string_count;
        va_list args;
        va_start(args, format);
        const int n = vsnprintf(text, capacity, format, args);
        va_end(args);
        if (n < 0 || size_t(n) >= capacity) return nullptr;
        string_count += size_t(n) + 1;
        return text;
    }
};

struct Capacity {
    size_t entities = 0, memberships = 0, assertions = 0, citations = 0;
    size_t summations = 0, keys = 0, strings = 0;
};

constexpr const char* relationships[]{"hasComponent", "hasMember", "hasCandidate"};
constexpr MembershipRole roles[]{MembershipRole::component, MembershipRole::member, MembershipRole::candidate};

bool match(const char* s, const char* value) { return s && !strcmp(s, value); }

const char* string(const json_t* object, const char* key) {
    const json_t* value = json_object_get(object, key);
    const char* text = json_string_value(value);
    return text && *text && strlen(text) == json_string_length(value) ? text : nullptr;
}

bool add(size_t* n, size_t a, size_t maximum = UINT32_MAX) {
    if (*n > maximum || a > maximum - *n) return false;
    *n += a;
    return true;
}

template<class T> T* provision(size_t n) {
    if (n > SIZE_MAX/sizeof(T)) return nullptr;
    return static_cast<T*>(calloc(n ? n : 1, sizeof(T)));
}

bool count_trrust(const Payload& data, Capacity* cap) {
    if (!data.size || memchr(data.bytes, '\0', data.size)) return false;
    size_t rows = data.bytes[data.size-1] != '\n', extra_citations = 0;
    for (size_t i = 0; i < data.size; ++i) {
        if (data.bytes[i] == '\n') ++rows;
        if (data.bytes[i] == ';') ++extra_citations;
    }
    return rows <= UINT32_MAX/2 && add(&cap->entities, 2*rows) && add(&cap->assertions, rows)
        && add(&cap->citations, rows) && add(&cap->citations, extra_citations)
        && add(&cap->keys, 2*rows);
}

bool count_reactome(const Payload& data, Capacity* cap) {
    if (!add(&cap->entities, 1) || !add(&cap->keys, 2) || !add(&cap->strings, data.size, SIZE_MAX)) return false;
    for (const char* key : relationships) {
        const json_t* list = json_object_get(data.object, key);
        if (list && !json_is_null(list) && !json_is_array(list)) return false;
        if (!add(&cap->memberships, json_array_size(list))) return false;
    }
    const json_t* citations = json_object_get(data.object, "literatureReference");
    const json_t* summations = json_object_get(data.object, "summation");
    return (!citations || json_is_null(citations) || json_is_array(citations))
        && (!summations || json_is_null(summations) || json_is_array(summations))
        && add(&cap->citations, json_array_size(citations))
        && add(&cap->summations, json_array_size(summations));
}

bool revision(const json_t* manifest, char (&digest)[65]) {
    char* content = json_dumps(manifest, JSON_SORT_KEYS | JSON_COMPACT | JSON_ENSURE_ASCII);
    if (!content) return false;
    // Change this domain tag if the compiler changes catalog ordering or meaning.
    constexpr char domain[] = "cellerator.knowledge.catalog.v1\n";
    unsigned char bytes[32];
    unsigned count = 0;
    EVP_MD_CTX* context = EVP_MD_CTX_new();
    const bool ok = context && EVP_DigestInit_ex(context, EVP_sha256(), nullptr) == 1
        && EVP_DigestUpdate(context, domain, sizeof domain-1) == 1
        && EVP_DigestUpdate(context, content, strlen(content)) == 1
        && EVP_DigestFinal_ex(context, bytes, &count) == 1
        && count == sizeof bytes;
    EVP_MD_CTX_free(context);
    free(content);
    if (!ok) return false;
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof bytes; ++i) {
        digest[2*i] = hex[bytes[i] >> 4];
        digest[2*i+1] = hex[bytes[i] & 15];
    }
    digest[64] = '\0';
    return true;
}

bool read_payloads(const char* directory, const json_t* manifest, Catalog* g) {
    const json_t* records = json_object_get(manifest, "records");
    const size_t n = json_array_size(records);
    if (!n || n > UINT32_MAX || !revision(manifest, g->revision)) return false;
    g->source_count = uint32_t(n);
    g->sources = provision<SourceArtifact>(n);
    g->payloads = provision<Payload>(n);
    if (!g->sources || !g->payloads) return false;

    Capacity cap{};
    for (uint32_t i = 0; i < g->source_count; ++i) {
        const json_t* row = json_array_get(records, i);
        Payload& data = g->payloads[i];
        data.id = string(row, "id");
        data.entity = invalid_index;
        g->sources[i] = {string(row, "url"), string(row, "release"), string(row, "sha256"),
            string(row, "license"), string(row, "attribution")};
        if (!read_snapshot_payload(directory, row, &data.bytes, &data.size)) return false;

        if (match(string(row, "source"), "trrust")) {
            data.taxon = match(data.id, "human") ? 9606 : match(data.id, "mouse") ? 10090 : 0;
            if (!data.taxon || !count_trrust(data, &cap)) {
                fprintf(stderr, "Invalid TRRUST payload for %s.\n", data.id);
                return false;
            }
        } else {
            json_error_t error{};
            data.object = json_loadb(data.bytes, data.size, JSON_REJECT_DUPLICATES, &error);
            free(data.bytes);
            data.bytes = nullptr;
            if (!json_is_object(data.object) || !count_reactome(data, &cap)) {
                fprintf(stderr, "Invalid Reactome payload for %s (%s).\n", data.id, error.text);
                return false;
            }
        }
    }

    size_t key_capacity = 16;
    if (cap.keys > SIZE_MAX/2) return false;
    while (key_capacity < 2*cap.keys) {
        if (key_capacity > SIZE_MAX/2) return false;
        key_capacity *= 2;
    }
    g->key_capacity = key_capacity;
    g->string_capacity = cap.strings;
    g->entities = provision<Entity>(cap.entities);
    g->memberships = provision<Membership>(cap.memberships);
    g->assertions = provision<RegulatoryAssertion>(cap.assertions);
    g->citations = provision<Citation>(cap.citations);
    g->summations = provision<const char*>(cap.summations);
    g->keys = provision<EntityKey>(key_capacity);
    g->strings = provision<char>(cap.strings);
    return g->entities && g->memberships && g->assertions && g->citations && g->summations && g->keys && g->strings;
}

EntityKey& lookup(const Catalog& g, uint32_t taxon, const char* id) {
    uint64_t h = 14695981039346656037ull ^ taxon;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(id); *p; ++p)
        h = (h ^ *p)*1099511628211ull;
    const size_t mask = g.key_capacity-1;
    size_t i = size_t(h) & mask;
    while (g.keys[i].id && (g.keys[i].taxon != taxon || strcmp(g.keys[i].id, id)))
        i = (i+1) & mask;
    return g.keys[i];
}

uint32_t trrust_gene(Catalog* g, uint32_t source, const char* symbol) {
    const uint32_t taxon = g->payloads[source].taxon;
    EntityKey& key = lookup(*g, taxon, symbol);
    if (!key.id) {
        const uint32_t entity = g->entity_count++;
        key = {symbol, taxon, entity};
        g->entities[entity] = {.kind = EntityKind::gene, .taxon = taxon, .source = source,
            .id = symbol, .label = symbol};
    }
    return key.entity;
}

CitationKind citation_kind(const char* token) {
    bool nonzero_digit = false;
    for (const char* p = token; *p; ++p) {
        if (*p < '0' || *p > '9') return CitationKind::unclassified;
        nonzero_digit |= *p != '0';
    }
    return nonzero_digit ? CitationKind::pubmed : CitationKind::unclassified;
}

bool trrust_row(Catalog* g, uint32_t source, uint32_t row, char* line) {
    char* target = strchr(line, '\t');
    if (!target) return false;
    *target++ = '\0';
    char* mode = strchr(target, '\t');
    if (!mode) return false;
    *mode++ = '\0';
    char* citations = strchr(mode, '\t');
    if (!citations) return false;
    *citations++ = '\0';
    if (!*line || !*target || strchr(citations, '\t')) return false;

    RegulatoryMode sign;
    if (match(mode, "Activation")) sign = RegulatoryMode::activation;
    else if (match(mode, "Repression")) sign = RegulatoryMode::repression;
    else if (match(mode, "Unknown")) sign = RegulatoryMode::unknown;
    else return false;

    const uint32_t first = g->citation_count;
    if (*citations) for (char* p = citations; p;) {
        char* next = strchr(p, ';');
        if (next) *next++ = '\0';
        g->citations[g->citation_count++] = {citation_kind(p), p};
        p = next;
    }
    g->assertions[g->assertion_count++] = {
        trrust_gene(g, source, line), trrust_gene(g, source, target), source, row,
        sign, {first, g->citation_count-first}};
    return true;
}

bool add_trrust(Catalog* g, uint32_t source) {
    const Payload& data = g->payloads[source];
    char* const end = data.bytes + data.size;
    char* p = data.bytes;
    for (uint32_t row = 1; p < end; ++row) {
        char* newline = static_cast<char*>(memchr(p, '\n', size_t(end-p)));
        char* stop = newline ? newline : end;
        *stop = '\0';
        if (p < stop && stop[-1] == '\r') stop[-1] = '\0';
        if (!trrust_row(g, source, row, p)) {
            fprintf(stderr, "Invalid TRRUST %s row %u.\n", data.id, row);
            return false;
        }
        p = newline ? newline+1 : end;
    }
    return true;
}

uint32_t positive_u32(const json_t* value) {
    if (json_is_integer(value)) {
        const json_int_t n = json_integer_value(value);
        return n > 0 && n <= UINT32_MAX ? uint32_t(n) : 0;
    }
    const char* token = json_string_value(value);
    if (!token || !*token || strlen(token) != json_string_length(value)) return 0;
    uint32_t n = 0;
    for (; *token; ++token) {
        if (*token < '0' || *token > '9') return 0;
        const uint32_t digit = uint32_t(*token - '0');
        if (n > (UINT32_MAX-digit)/10) return 0;
        n = 10*n+digit;
    }
    return n;
}

uint32_t species(const json_t* object) {
    const json_t* value = json_object_get(object, "species");
    if (!json_is_array(value)) return positive_u32(json_object_get(value, "taxId"));
    if (json_array_size(value) != 1) return 0;
    return positive_u32(json_object_get(json_array_get(value, 0), "taxId"));
}

EntityKind reactome_kind(const char* schema, const json_t* reference) {
    if (match(schema, "Complex")) return EntityKind::complex;
    if (match(schema, "DefinedSet")) return EntityKind::defined_set;
    if (match(schema, "CandidateSet")) return EntityKind::candidate_set;
    if (match(schema, "OpenSet")) return EntityKind::open_set;
    if (match(schema, "EntityWithAccessionedSequence")
        && (match(string(reference, "moleculeType"), "Protein")
            || match(string(reference, "schemaClass"), "ReferenceGeneProduct")
            || match(string(reference, "schemaClass"), "ReferenceIsoform"))) return EntityKind::protein;
    return EntityKind::other;
}

const char* qualified_accession(Catalog* g, const json_t* object, const char* accession) {
    const char* name = string(object, "databaseName");
    return name ? g->store("%s:%s", name, accession) : accession;
}

const char* reference_accession(Catalog* g, const json_t* ref) {
    const char* accession = string(ref, "variantIdentifier");
    if (!accession) accession = string(ref, "identifier");
    if (!accession) accession = string(ref, "accession");
    return accession ? qualified_accession(g, ref, accession) : string(ref, "stId");
}

bool compartments(Catalog* g, const json_t* object, const char** result) {
    const json_t* values = json_object_get(object, "compartment");
    *result = nullptr;
    const size_t n = json_array_size(values);
    if (!n) return !values || json_is_null(values) || json_is_array(values);
    const size_t first = g->string_count;
    for (size_t i = 0; i < n; ++i) {
        const json_t* item = json_array_get(values, i);
        const char* accession = string(item, "accession");
        const char* name = string(item, "databaseName");
        if (!accession) {
            accession = string(item, "stId");
            name = nullptr;
        }
        if (i) g->strings[g->string_count-1] = ';';
        if (accession) {
            if (!g->store("%s%s%s", name ? name : "", name ? ":" : "", accession)) return false;
        } else {
            char id[64];
            if (!parse_reactome_id(item, id) || !g->store("Reactome:%s", id)) return false;
        }
    }
    *result = g->strings+first;
    return true;
}

bool add_reactome_entity(Catalog* g, uint32_t source) {
    Payload& row = g->payloads[source];
    const json_t* object = row.object;
    const char* stable_id = string(object, "stId");
    char dbid[64]{};
    const bool has_dbid = parse_reactome_database_id(json_object_get(object, "dbId"), dbid);
    const char* raw_id = stable_id ? stable_id : has_dbid ? dbid : nullptr;
    if (!raw_id || (!match(row.id, stable_id ? stable_id : "") && !match(row.id, dbid))) return false;

    EntityKey& key = lookup(*g, 0, raw_id);
    if (key.id) {
        row.entity = key.entity;
        const Entity& entity = g->entities[key.entity];
        return json_equal(object, g->payloads[entity.source].object);
    }

    const json_t* ref = json_object_get(object, "referenceEntity");
    const char* schema = string(object, "schemaClass");
    const char* id = stable_id ? stable_id : g->store("%s", dbid);
    const char* reference = reference_accession(g, ref);
    const char* compartment = nullptr;
    if (!id || !schema || !compartments(g, object, &compartment)) return false;
    row.entity = g->entity_count++;
    g->entities[row.entity] = {.kind = reactome_kind(schema, ref), .taxon = species(object), .source = source,
        .id = id, .label = string(object, "displayName"), .schema_class = schema,
        .reference = reference, .compartment = compartment, .versioned_id = string(object, "stIdVersion")};
    key = {id, 0, row.entity};
    if (has_dbid && stable_id) {
        EntityKey& alias = lookup(*g, 0, dbid);
        if (alias.id) return false;
        const char* numeric = g->store("%s", dbid);
        if (!numeric) return false;
        alias = {numeric, 0, row.entity};
    }
    return true;
}

bool add_reactome_details(Catalog* g, uint32_t source) {
    const Payload& row = g->payloads[source];
    Entity& entity = g->entities[row.entity];
    if (entity.source != source) return true;
    const json_t* object = row.object;
    uint32_t first = g->membership_count;
    for (size_t k = 0; k < sizeof roles/sizeof roles[0]; ++k) {
        const json_t* list = json_object_get(object, relationships[k]);
        for (size_t i = 0; i < json_array_size(list); ++i) {
            const json_t* item = json_array_get(list, i);
            char id[64];
            if (!parse_reactome_id(item, id)) return false;
            const EntityKey& key = lookup(*g, 0, id);
            if (!key.id) {
                fprintf(stderr, "Reactome entry %s refers to missing entity %s.\n", row.id, id);
                return false;
            }
            const json_t* count = json_object_get(item, "stoichiometry");
            const uint32_t explicit_count = positive_u32(count);
            if (count && !json_is_null(count) && !explicit_count) return false;
            g->memberships[g->membership_count++] = {key.entity, roles[k], explicit_count};
        }
    }
    entity.membership = {first, g->membership_count-first};

    const json_t* citations = json_object_get(object, "literatureReference");
    first = g->citation_count;
    for (size_t i = 0; i < json_array_size(citations); ++i) {
        const json_t* cite = json_array_get(citations, i);
        const json_t* value = json_object_get(cite, "pubMedIdentifier");
        const char* token = json_string_value(value);
        if (!token && json_is_integer(value)) token = g->store("%lld", static_cast<long long>(json_integer_value(value)));
        CitationKind kind = token ? citation_kind(token) : CitationKind::unclassified;
        if (!token) token = string(cite, "url");
        if (!token) {
            char id[64];
            if (parse_reactome_id(cite, id)) token = g->store("Reactome:%s", id);
        }
        if (!token) return false;
        g->citations[g->citation_count++] = {kind, token};
    }
    entity.citations = {first, g->citation_count-first};

    const json_t* summations = json_object_get(object, "summation");
    first = g->summation_count;
    for (size_t i = 0; i < json_array_size(summations); ++i) {
        const json_t* entry = json_array_get(summations, i);
        const json_t* value = json_object_get(entry, "text");
        const char* text = json_string_value(value);
        if (text && strlen(text) == json_string_length(value)) g->summations[g->summation_count++] = text;
        else if (value && !json_is_null(value)) return false;
    }
    entity.summations = {first, g->summation_count-first};
    return true;
}

bool validate_complex_dag(const Catalog& g, const json_t* manifest) {
    const json_t* roots = json_object_get(manifest, "reactome_roots");
    for (size_t i = 0; i < json_array_size(roots); ++i) {
        const char* id = json_string_value(json_array_get(roots, i));
        const EntityKey& key = lookup(g, 0, id);
        if (!key.id || g.entities[key.entity].kind != EntityKind::complex) {
            fprintf(stderr, "Reactome selection %s is missing or has a class other than Complex.\n", id);
            return false;
        }
    }
    if (!g.membership_count) return true;

    auto* degree = provision<uint32_t>(g.entity_count);
    auto* queue = provision<uint32_t>(g.entity_count);
    if (!degree || !queue) {
        free(queue);
        free(degree);
        return false;
    }
    for (uint32_t i = 0; i < g.membership_count; ++i) ++degree[g.memberships[i].child];
    uint32_t tail = 0;
    for (uint32_t i = 0; i < g.entity_count; ++i) if (!degree[i]) queue[tail++] = i;
    for (uint32_t head = 0; head < tail; ++head) {
        const Range range = g.entities[queue[head]].membership;
        for (uint32_t i = 0; i < range.count; ++i) {
            const uint32_t child = g.memberships[range.begin+i].child;
            if (!--degree[child]) queue[tail++] = child;
        }
    }
    free(queue);
    free(degree);
    if (tail != g.entity_count) fputs("Reactome membership contains a cycle.\n", stderr);
    return tail == g.entity_count;
}

bool translate(Catalog* g, const json_t* manifest) {
    for (uint32_t i = 0; i < g->source_count; ++i) {
        if (g->payloads[i].taxon) {
            if (!add_trrust(g, i)) return false;
        } else if (!add_reactome_entity(g, i)) {
            fprintf(stderr, "Cannot normalize Reactome entity %s.\n", g->payloads[i].id);
            return false;
        }
    }
    for (uint32_t i = 0; i < g->source_count; ++i) if (!g->payloads[i].taxon && !add_reactome_details(g, i)) {
        fprintf(stderr, "Cannot normalize Reactome details for %s.\n", g->payloads[i].id);
        return false;
    }
    return validate_complex_dag(*g, manifest);
}

void literal(FILE* out, const char* s) {
    if (!s) {
        fputs("nullptr", out);
        return;
    }
    fputc('"', out);
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        const unsigned c = *p;
        if (c == '"' || c == '\\') fputc('\\', out);
        if (c >= 32 && c <= 126) fputc(int(c), out);
        else fprintf(out, "\\%03o", c);
    }
    fputc('"', out);
}

void fields(FILE* out, const char* const* values, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (i) fputs(", ", out);
        literal(out, values[i]);
    }
}

void write_sources(FILE* out, const Catalog& g) {
    fputs("constexpr SourceArtifact sources[]{\n", out);
    for (uint32_t i = 0; i < g.source_count; ++i) {
        const SourceArtifact& a = g.sources[i];
        const char* values[]{a.url, a.release, a.sha256, a.license, a.attribution};
        fputs("    {", out);
        fields(out, values, sizeof values/sizeof values[0]);
        fputs("},\n", out);
    }
    fputs("};\n\n", out);
}

void write_entities(FILE* out, const Catalog& g) {
    constexpr const char* kinds[]{"gene", "protein", "complex", "defined_set", "candidate_set", "open_set", "other"};
    fputs("constexpr Entity entities[]{\n", out);
    for (uint32_t i = 0; i < g.entity_count; ++i) {
        const Entity& a = g.entities[i];
        const char* values[]{a.id, a.label, a.schema_class, a.reference, a.compartment};
        fprintf(out, "    {EntityKind::%s, %u, %u, ", kinds[uint8_t(a.kind)], a.taxon, a.source);
        fields(out, values, sizeof values/sizeof values[0]);
        fprintf(out, ", {%u, %u}, {%u, %u}, ", a.membership.begin, a.membership.count,
            a.citations.begin, a.citations.count);
        literal(out, a.versioned_id);
        fprintf(out, ", {%u, %u}},\n", a.summations.begin, a.summations.count);
    }
    fputs("};\n\n", out);
}

void write_memberships(FILE* out, const Catalog& g) {
    if (!g.membership_count) return;
    constexpr const char* kinds[]{"component", "member", "candidate"};
    fputs("constexpr Membership memberships[]{\n", out);
    for (uint32_t i = 0; i < g.membership_count; ++i) {
        const Membership& a = g.memberships[i];
        fprintf(out, "    {%u, MembershipRole::%s, %u},\n", a.child, kinds[uint8_t(a.role)], a.count);
    }
    fputs("};\n\n", out);
}

void write_assertions(FILE* out, const Catalog& g) {
    constexpr const char* modes[]{"unknown", "activation", "repression"};
    fputs("constexpr RegulatoryAssertion assertions[]{\n", out);
    for (uint32_t i = 0; i < g.assertion_count; ++i) {
        const RegulatoryAssertion& a = g.assertions[i];
        fprintf(out, "    {%u, %u, %u, %u, RegulatoryMode::%s, {%u, %u}},\n",
            a.regulator, a.target, a.source, a.source_row, modes[uint8_t(a.mode)], a.citations.begin, a.citations.count);
    }
    fputs("};\n\n", out);
}

void write_citations(FILE* out, const Catalog& g) {
    if (!g.citation_count) return;
    fputs("constexpr Citation citations[]{\n", out);
    for (uint32_t i = 0; i < g.citation_count; ++i) {
        const Citation& a = g.citations[i];
        fprintf(out, "    {CitationKind::%s, ", a.kind == CitationKind::pubmed ? "pubmed" : "unclassified");
        literal(out, a.token);
        fputs("},\n", out);
    }
    fputs("};\n\n", out);
}

void write_summations(FILE* out, const Catalog& g) {
    if (!g.summation_count) return;
    fputs("constexpr const char* summations[]{\n", out);
    for (uint32_t i = 0; i < g.summation_count; ++i) {
        fputs("    ", out);
        literal(out, g.summations[i]);
        fputs(",\n", out);
    }
    fputs("};\n\n", out);
}

void write_source(FILE* out, const Catalog& g) {
    fputs("// Generated by cellerator-knowledge. Source attribution is in the catalog.\n"
          "#include <Cellerator/knowledge/generated.hh>\n\n"
          "namespace cellerator::knowledge::perturbation::generated {\nnamespace {\n\n", out);
    write_sources(out, g);
    write_entities(out, g);
    write_memberships(out, g);
    write_assertions(out, g);
    write_citations(out, g);
    write_summations(out, g);
    fprintf(out,
        "constexpr KnowledgeCatalogView view{\n"
        "    \"%s\", sources, %u, entities, %u, %s, %u, assertions, %u, %s, %u, %s, %u\n"
        "};\n\n} // namespace\n\n"
        "const KnowledgeCatalogView& catalog() noexcept { return view; }\n\n"
        "} // namespace cellerator::knowledge::perturbation::generated\n",
        g.revision, g.source_count, g.entity_count, g.membership_count ? "memberships" : "nullptr",
        g.membership_count, g.assertion_count, g.citation_count ? "citations" : "nullptr", g.citation_count,
        g.summation_count ? "summations" : "nullptr", g.summation_count);
}

constexpr char header[] =
    "// Generated by cellerator-knowledge.\n"
    "#pragma once\n\n"
    "#include <Cellerator/knowledge/perturbation/catalog.hh>\n\n"
    "namespace cellerator::knowledge::perturbation::generated {\n\n"
    "const KnowledgeCatalogView& catalog() noexcept;\n\n"
    "} // namespace cellerator::knowledge::perturbation::generated\n";

struct GeneratedFile {
    char temporary[4096]{};
    char path[4096]{};
    FILE* file = nullptr;

    GeneratedFile() = default;
    GeneratedFile(const GeneratedFile&) = delete;
    GeneratedFile& operator=(const GeneratedFile&) = delete;
    ~GeneratedFile() {
        if (file) fclose(file);
        if (*temporary) unlink(temporary);
    }

    bool open(const char* directory, const char* name) {
        const int n = snprintf(path, sizeof path, "%s/%s", directory, name);
        if (n < 0 || size_t(n) >= sizeof path) return false;
        const int m = snprintf(temporary, sizeof temporary, "%s.XXXXXX", path);
        if (m < 0 || size_t(m) >= sizeof temporary) {
            *temporary = '\0';
            return false;
        }
        const int fd = mkstemp(temporary);
        if (fd < 0) {
            *temporary = '\0';
            return false;
        }
        file = fdopen(fd, "wb");
        if (!file) close(fd);
        return file;
    }

    bool finish() {
        const bool ok = !ferror(file) && !fflush(file) && !fsync(fileno(file));
        const int status = fclose(file);
        file = nullptr;
        return ok && !status;
    }

    bool publish() {
        if (rename(temporary, path)) return false;
        *temporary = '\0';
        return true;
    }
};

bool generate(const char* directory, const Catalog& catalog, const json_t* manifest) {
    char include[4096];
    const int n = snprintf(include, sizeof include, "%s/Cellerator/knowledge", directory);
    if (n < 0 || size_t(n) >= sizeof include || !make_directories(include)) return false;
    GeneratedFile declaration, tables, provenance;
    if (!declaration.open(include, "generated.hh") || !tables.open(directory, "catalog.cc")
        || !provenance.open(directory, "snapshot.json")) return false;
    fputs(header, declaration.file);
    write_source(tables.file, catalog);
    if (json_dumpf(manifest, provenance.file, JSON_INDENT(2) | JSON_SORT_KEYS) || fputc('\n', provenance.file) == EOF)
        return false;
    if (!declaration.finish() || !tables.finish() || !provenance.finish()) return false;

    const int dir_fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dir_fd < 0) return false;
    // The public declaration is independent of the currently selected snapshot.
    const bool ok = !flock(dir_fd, LOCK_EX) && declaration.publish() && provenance.publish()
        && tables.publish() && !fsync(dir_fd);
    close(dir_fd);
    return ok;
}

} // namespace

bool compile_snapshot(const char* directory, const char* output) noexcept {
    struct stat source_dir{}, output_dir{};
    if (!stat(directory, &source_dir) && !stat(output, &output_dir)
        && source_dir.st_dev == output_dir.st_dev && source_dir.st_ino == output_dir.st_ino) {
        fputs("Choose an output directory distinct from the source snapshot.\n", stderr);
        return false;
    }
    json_t* manifest = open_snapshot(directory);
    if (!manifest) return false;
    Catalog g;
    const bool valid = read_payloads(directory, manifest, &g) && translate(&g, manifest);
    const bool written = valid && generate(output, g, manifest);
    if (!written) fprintf(stderr, "Could not %s knowledge catalog in %s.\n", valid ? "write" : "compile", valid ? output : directory);
    json_decref(manifest);
    if (written) printf("Compiled %u assertions, %u entities and %u memberships from %u payloads.\n",
        g.assertion_count, g.entity_count, g.membership_count, g.source_count);
    return written;
}

} // namespace cellerator::knowledge::perturbation::tool
