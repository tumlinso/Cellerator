# Progressive dataset I/O

A notebook user has a list of files and wants to start working with the
cells they contain. Opening the list should give them one dataset they can
keep using. If a reader can already deliver the first requested cells, the
user should be able to take that batch while discovery continues. Moving on
to another notebook cell should leave the background work running.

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
Cellerator's FP16 Sliced-ELL is the preferred starting format because
assembled slices can be sorted and regrouped later. FP16 CSR is also a
candidate. Original-precision reads remain important. The practical test is
how soon a user gets useful data and what subsequent reads cost, including
the time and space spent discovering, converting and writing it.

Python users should get all supported I/O formats in one installation.
C++ applications should be able to select the modules they need and
declare their workers. The [I/O guide](../../../docs/development/io.md)
describes the interfaces and the [architecture](../../../docs/architecture.qmd)
describes the surrounding library. [Session tests](tests/) and the
[workload comparison](../../../bench/execution/streaming/autoload/) are
available for examining the implementation.
