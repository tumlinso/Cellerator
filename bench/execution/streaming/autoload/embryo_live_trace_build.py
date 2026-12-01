#!/usr/bin/env python3
"""Relink a throwaway I/O extension with exclusive foreground-read timing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import shutil
import subprocess


STAGES = (
    "binding", "provision", "session_prepare", "session_read", "range_lookup",
    "source_identity", "file_sizing", "inspect", "cellshard_envelope", "file_load",
    "payload_read", "payload_digest", "payload_validation", "memory_sizing", "decode",
)

HEADER = """
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <time.h>
namespace live_trace {
struct Count { uint64_t ns, calls, bytes; };
enum Stage { STAGE_NAMES, size };
inline thread_local Count sums[Stage::size];
inline thread_local bool counting;
inline thread_local uint64_t paid;
inline uint64_t now() noexcept {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec)*1000000000+uint64_t(t.tv_nsec);
}
struct Span {
    Stage stage;
    uint64_t bytes, before, descendants;
    bool active;
    explicit Span(Stage stage, uint64_t bytes = 0) noexcept
        : stage(stage), bytes(bytes), before(counting ? now() : 0), descendants(paid), active(counting) {}
    ~Span() {
        if (!active) return;
        const uint64_t elapsed = now()-before;
        const uint64_t children = paid-descendants;
        const uint64_t own = elapsed > children ? elapsed-children : 0;
        auto &s = sums[stage];
        s.ns += own;
        ++s.calls;
        s.bytes += bytes;
        paid += own;
    }
};
template<class F> auto time(Stage stage, F &&f, uint64_t bytes = 0) {
    Span span(stage, bytes);
    return f();
}
}
""".replace("STAGE_NAMES", ", ".join(STAGES))

EXPORTS = """
extern "C" __attribute__((visibility("default"))) void cellerator_live_trace_start() {
    __builtin_memset(live_trace::sums, 0, sizeof(live_trace::sums));
    live_trace::paid = 0;
    live_trace::counting = true;
}
extern "C" __attribute__((visibility("default"))) void cellerator_live_trace_stop(uint64_t *out) {
    live_trace::counting = false;
    __builtin_memcpy(out, live_trace::sums, sizeof(live_trace::sums));
}
"""


def timed(stage, expression, size=None):
    extra = f", {size}" if size else ""
    return f"live_trace::time(live_trace::{stage}, [&] {{ return {expression}; }}{extra})"


def insert(signature_end, stage):
    return signature_end, signature_end + f"\n    live_trace::Span trace(live_trace::{stage});"


def wrap(stage, expression, size=None):
    return expression, timed(stage, expression, size)


PATCHES = {
    "components/io/native/parts.cc": [
        (
            insert("Status inspect(int fd, off_t file_bytes, Inspection *out) noexcept {", "inspect"),
            insert("Status inspect(int fd, Inspection *out) noexcept {", "inspect"),
        ),
        wrap("cellshard_envelope", "cellshard::inspect_image_cspack_partition(\n"
             "            fd_path, producer, 0, cellshard::storage_object_id{1}, cellshard::extent_id{1}, &envelope)"),
        (
            insert("Status load_part(const char *path, PartInfo *out, const PartInfo *expected, void *payload, size_t capacity,\n"
                   "                 detail::Verification *verification, uint64_t now) noexcept {", "file_load"),
            insert("Status read_part(const char *path, PartInfo *out, void *payload, size_t capacity) noexcept {", "file_load"),
        ),
        wrap("payload_read", "detail::read_exact(input.fd, payload, result.info.bytes, result.payload_offset)", "result.info.bytes"),
        wrap("payload_digest", "id(detail::checksum(payload, result.info.bytes))", "result.info.bytes"),
        wrap("payload_validation", "detail::payload_valid(result.info, payload, capacity)"),
        (
            insert("ReadPlan *out, const detail::Verification *verification, uint64_t now) noexcept {",
                   "file_sizing"),
            insert("ReadPlan *out) noexcept {\n    if (!path || !out || range.first < expected.rows.first) return Status::invalid_argument;",
                   "file_sizing"),
        ),
    ],
    "components/io/native/pack.cc": [
        insert("Range range, ReadPlan *out) noexcept {", "memory_sizing"),
        insert("Buffers buffers, MatrixView *out) noexcept {", "decode"),
    ],
    "components/io/autoload/session.cc": [
        insert("uint64_t revision, bool verified) noexcept {\n    Lock guard(s.lock);", "range_lookup"),
        insert("Status cached_source_identity(const State &s, size_t index, uint64_t generation) noexcept {", "source_identity"),
        insert("Status Dataset::prepare(size_t index, Range rows, ReadOptions options, PreparedRead *out) noexcept {", "session_prepare"),
        insert("MatrixView *out, ReadCounters *counts) noexcept {\n    auto *s = static_cast<State *>(state_);", "session_read"),
    ],
    "python/bindings/io/autoload.cc": [
        ("bool verified, uint64_t wait_ms, const autoload::Snapshot *snapshot) {",
         "bool verified, uint64_t wait_ms, const autoload::Snapshot *snapshot) {\n"
         "        live_trace::Span trace(live_trace::binding);"),
        ("Call call(*this);\n        return read_collection_cells",
         "live_trace::Span trace(live_trace::binding);\n        Call call(*this);\n        return read_collection_cells"),
        ("ReadBatch batch(prepared.plan, prepared.info);",
         "auto batch = " + timed("provision", "ReadBatch(prepared.plan, prepared.info)") + ";"),
        ("scratch.reserve(prepared.scratch_bytes, 32);",
         "{ live_trace::Span provision(live_trace::provision); scratch.reserve(prepared.scratch_bytes, 32); }"),
    ],
    "python/bindings/io/collection_read.cc": [
        wrap("provision", "posix_memalign(&work.scratch, 32, plan.scratch_bytes)"),
        ("py::array values(py::dtype(\"float16\"), py::ssize_t(plan.plan.entries));",
         "auto values = " + timed("provision", 'py::array(py::dtype("float16"), py::ssize_t(plan.plan.entries))') + ";"),
        ("py::array_t<uint32_t> indices(py::ssize_t(plan.plan.entries));",
         "auto indices = " + timed("provision", "py::array_t<uint32_t>(py::ssize_t(plan.plan.entries))") + ";"),
        ("py::array_t<uint64_t> offsets(py::ssize_t(plan.info.rows+1));",
         "auto offsets = " + timed("provision", "py::array_t<uint64_t>(py::ssize_t(plan.info.rows+1))") + ";"),
    ],
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one trace site for {old!r}, found {source.count(old)}")
    return source.replace(old, new, 1)


def select_patch(source, patch):
    # Prefer the shared implementation when the strict entry point delegates.
    if isinstance(patch[0], str):
        return patch
    for candidate in patch:
        if candidate[0] in source:
            return candidate
    raise ValueError(f"no current trace anchor among {[old for old, _ in patch]!r}")


def compile_trace(root, build, temporary, commands, filename, patches):
    source = root / filename
    candidates = [c for c in commands if c[0].endswith("clang++-18") and "-MD" in c and c[-1] == str(source)]
    if len(candidates) != 1:
        raise ValueError(f"expected one compile command for {filename}")
    args = candidates[0].copy()
    take = args.index("-o") + 1
    old_object = args[take]
    path = temporary / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    code = source.read_text()
    for patch in patches:
        try:
            old, new = select_patch(code, patch)
            code = replace_once(code, old, new)
        except ValueError as exc:
            raise ValueError(f"{filename}: {exc}") from exc
    if filename == "python/bindings/io/autoload.cc":
        code += EXPORTS
    path.write_text('#include "embryo_live_trace.hh"\n' + code)
    for option in ("-MT", "-MF"):
        offset = args.index(option)
        del args[offset:offset+2]
    args.remove("-MD")
    args += ["-I", str(source.parent), "-I", str(temporary)]
    obj = path.with_suffix(".cc.o")
    args[args.index("-o") + 1] = str(obj)
    args[args.index("-c") + 1] = str(path)
    subprocess.run(args, cwd=build, check=True)
    return old_object, str(obj)


def build_trace(root, build, baseline, output):
    output.mkdir()
    temporary = output / "instrumented"
    temporary.mkdir()
    (temporary / "embryo_live_trace.hh").write_text(HEADER)
    script = subprocess.check_output(["ninja", "-t", "commands", "cellerator_python_io"], cwd=build, text=True)
    commands = [shlex.split(line) for line in script.splitlines()]
    with ThreadPoolExecutor(max_workers=4) as executor:
        jobs = [executor.submit(compile_trace, root, build, temporary, commands, p, r) for p, r in PATCHES.items()]
        objects = dict(job.result() for job in jobs)
    link, = [c[2:-2] for c in commands if "-shared" in c and "-o" in c and "_io.cpython" in c[c.index("-o")+1]]
    old_target = Path(link[link.index("-o")+1])
    package = output / "cellerator"
    shutil.copytree(baseline / "cellerator", package, ignore=shutil.ignore_patterns("__pycache__"))
    target = package / old_target.name
    link[link.index("-o")+1] = str(target)
    link = [objects.pop(arg) if arg in objects else arg for arg in link]
    first_archive = next(i for i, arg in enumerate(link) if arg.endswith(".a"))
    link[first_archive:first_archive] = list(objects.values())
    subprocess.run(link, cwd=build, check=True)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="directory containing the installed cellerator package")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the instrumented package")
    args = parser.parse_args()
    build_trace(args.source.resolve(), args.build.resolve(), args.baseline.resolve(), args.output.resolve())
