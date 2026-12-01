#pragma once

#include <stddef.h>
#include <jansson.h>

namespace cellerator::knowledge::perturbation::tool {

[[nodiscard]] bool make_directories(const char* path) noexcept;

// Publish snapshot.json once every listed source object is available.
[[nodiscard]] bool fetch_snapshot(const char* directory,
    const char* const* reactome_roots, size_t root_count) noexcept;

// The caller releases the returned manifest with json_decref.
[[nodiscard]] json_t* open_snapshot(const char* directory) noexcept;

// Returns the exact verified bytes with a trailing NUL outside the length.
// The caller releases the bytes with free.
[[nodiscard]] bool read_snapshot_payload(const char* directory, const json_t* entry,
    char** bytes, size_t* length) noexcept;

// Prefer the unversioned stable ID and fall back to the numeric database ID.
[[nodiscard]] bool parse_reactome_id(const json_t* object, char (&id)[64]) noexcept;

// A dbId reference may be a JSON integer or its decimal string form.
[[nodiscard]] bool parse_reactome_database_id(const json_t* value, char (&id)[64]) noexcept;

}  // namespace cellerator::knowledge::perturbation::tool
