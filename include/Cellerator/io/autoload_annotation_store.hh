#pragma once

#include <Cellerator/io/source.hh>

namespace cellerator::io::autoload {

bool annotation_store_path(char *, size_t capacity, const char *manifest, size_t source, Axis) noexcept;
[[nodiscard]] Status save_annotations(const char *path, const Source &, Axis, uint64_t generation,
                                      void *workspace, size_t workspace_bytes) noexcept;
[[nodiscard]] Status stored_annotation_schema(const char *path, uint64_t generation, AxisBuffers,
                                               AxisRequirements *) noexcept;
[[nodiscard]] Status stored_annotation(const char *path, uint64_t generation, const char *name, Range,
                                        AnnotationBuffers, AnnotationRequirements *) noexcept;

} // namespace cellerator::io::autoload
