# Cellerator I/O

This component opens data through format-specific readers and exposes it
to Cellerator operations through a common native matrix interface. A caller
can keep a single array open or supply a list of files as one dataset.

The [autoload component description](autoload/README.md) records the
intended experience for the latter case. The [CellShard adapter](native/)
handles its independently readable parts and collections. See the
[native I/O guide](../../docs/development/io.md) for entry points and
[component ownership](../../docs/development/component-ownership.md) for
the surrounding library boundaries.
