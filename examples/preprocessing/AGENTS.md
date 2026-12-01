# Working on the preprocessing reference

Follow the root [repository work contract](../../AGENTS.md) and protected
[C++ style](../../coding_style.md). The optional reference workflow supplies
`import cellerator.example.preprocessing;` in the build tree. Reusable
host counts, moments, and transforms are maintained with the native reduction
and matrix operations.

Use typed Cellerator views and caller-owned scratch and outputs. Preserve signed
dense strides, sparse orientation and index types, and observation and gene
ordering. Keep acquisition and AnnData I/O at the caller boundary.

Preserve historical source identities and qualification records. The
[operations guide](../../docs/development/preprocess/operations.md) describes
the numerical and storage contracts.
