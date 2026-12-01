# Independent review of autoload cell identity and count storage

A notebook user opens related single-cell matrices through one dataset handle.
They want to follow a cell from its exon measurements to its intron measurements
and back to both original source rows. They also want to cache raw counts, close
the session, and stack cells from several files without changing any count.

Please review the native implementation and the Python API against that use
case. Report concrete failures or material costs with a minimal reproducer,
the source or measured evidence, and which caller is affected. Identify the
conditions you actually checked. A review with no findings is a valid outcome.

## Behavior to assess

- Where the observation axes support a match, one dataset-scoped ID resolves
  to every contributing source position. Ambiguous observations remain
  distinguishable. Reopening the same ordered collection, rebuilding a cache,
  physical row sorting and a portable export must preserve successfully issued
  IDs. Source order is part of the dataset definition.
- Matrix reads can start before identity discovery finishes. Callers can
  observe readiness. Requesting IDs with a stack should identify each returned
  occurrence in order, including repeated requests and paired measurements.
- CSR is the default working layout. Integer counts should survive packing,
  live and standalone reads, and portable replay exactly. Turning FP16
  conversion off should also cache counts stored as doubles. Stacking must
  preserve values across gene-order permutations and expose any combination
  that cannot be represented exactly.
- The same handle should serve already cached ranges while background work
  continues. Assess what a caller pays for opening, reading and requesting
  provenance, including cases with no ID request.

## Review target

The original checkout is `/home/tumlinson/Cellerator`. The source and test changes
were frozen against `a38b5e2f1d560597a2165625cb7b667833638d09` in
`/tmp/cellerator-io-exact-ids/review-source.patch` on this host. Its SHA-256 is
`a8eb4e9d33bb0777a5a6aaa39328f9d206213d061523f8e18585a9926da7280d`.
The patch includes the new Python identity test. It can be applied to a separate
checkout of that commit. The native contract and Python surface are the
shortest entry points. [Native API](../../../include/Cellerator/io/autoload.hh) ·
[Python API](../../../python/cellerator/io.py) · [Component intent](README.md)

Exercise a case of your own before consulting the existing test expectations
or timing results. The dataset identity and stacked-read tests can then
serve as executable examples. [Identity tests](../../../tests/bindings/python/test_autoload_cell_ids.py) ·
[Stack tests](../../../tests/bindings/python/test_collection_read.py) · [Native tests](tests/)

On the review host, the exact candidate wheel is installed in the directory
below. Run from the repository root.

```sh
PYTHONPATH=/tmp/cellerator-io-exact-ids/installed \
  /home/tumlinson/Software/miniconda3/bin/python -m unittest \
  tests.bindings.python.test_autoload_cell_ids tests.bindings.python.test_collection_read
```

The timing record includes both builds, the run order, the fixture, and a
command to repeat the comparison. [Performance evidence](../../../bench/execution/streaming/autoload/cell-id-replay-2026-12-01.md)
