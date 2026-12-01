# Progressive dataset I/O

`cellerator.io.autoload` opens a list of supported inputs as one live
dataset. It detects the format of each input, serves cell ranges as they
become available, and uses background workers to build a metadata catalog
and reusable matrix parts. The source index identifies the assay to read.

A notebook user has a list of files and wants to start working with the
cells they contain. Opening the list should give them one dataset they can
keep using. If a reader can already deliver the first requested cells, the
user should be able to take that batch while discovery continues. Moving on
to another notebook cell should leave the background work running.

If the user returns to cells already in the FP16 cache, the same dataset
handle should serve those cells while a worker is preparing a later range.
During a burst of reads, foreground delivery takes priority. When the burst
ends, building and tuning should resume without a call from the notebook.
The live handle should remember a recent integrity check on an immutable
pack, so revisiting a cell does not pay for the same whole-pack checksum
on every call. A changed file or an expired check needs fresh verification.
Requests for the original precision still need a representation that
preserves it.

Consider an exon count file and an intron count file. Identical, unique
barcodes in the same order are good evidence that their cells correspond.
The loader should offer that pairing and say how it inferred it. A different
order calls for a mapping. Partial overlap leaves some cells unmatched.
Conflicting capture information matters even when the barcode strings agree.
Each assay keeps its own values, features and source identity.

As more becomes available, the user should be able to see which sources and
ranges are readable, which checks have finished, and what the loader is
working on. A completed CellShard part can be handed to another process
while the rest of the collection is still arriving. Someone already reading
a part or a pinned revision should see the same cells and values after a
better physical arrangement is published.

Automatic preparation should actively look for cheaper ways to serve the
observed reads within the declared worker, memory and disk budgets.
New automatic caches start with FP16 CSR. The tuner can compare it with
Cellerator's Sliced-ELL on observed reads and switch future parts when
measurements justify the change. Existing caches retain their published
parts and can resume a saved tuning schedule. The practical test is
how soon a user gets useful data and what subsequent reads cost, including
the time and space spent discovering, converting and writing it.

Packing should preserve the feature ordinal of every stored value, including
in a dataset whose features will later be filtered. A part records its lowest
stored feature ordinal once and can use 16 bits for the distance to each
feature. If the range is too wide, that part keeps 32-bit ordinals. Cells
stay together and a caller reading logical rows gets the original feature
numbers. The [native I/O guide](../../../docs/development/io.md) gives the
exact ranges and the switch for comparing the two encodings.

The row lookup tables let a caller find an arbitrary cell and recover its
original order after sorting. Smaller tables are useful if the reader can
still locate a short range cheaply. Compare candidate encodings on the
same cells, including the cost of reconstructing the requested output.

Python users should get all supported I/O formats in one installation.
C++ applications should be able to select the modules they need and
declare their workers. The [I/O guide](../../../docs/development/io.md)
describes the interfaces and the [architecture](../../../docs/architecture.qmd)
describes the surrounding library. [Session tests](tests/) and the
[workload comparison](../../../bench/execution/streaming/autoload/) are
available for examining the implementation.
