# Native AnnData buffer reads

Prepare a backed selection once when the same rows and columns will be read
into several buffers. For example, open a file with AnnData++, select
observations in the order `{3, 1}`, and retain its `PreparedRead`. Each destination
must match the selected shape and stored dtype. Retain the source and plan
while reading, and keep the destination owner alive while using its view.
The installed Cellerator component exposes this binding through
`import cellerator.io.anndata;` and the `cellerator::io::anndata` namespace.
[AnnData adapter interface](../../components/io/anndata/cellerator.anndata.cppm)

## Build and import

Initialize `packages/anndatapp` and configure with `CELLERATOR_ENABLE_IO=ON`.
`CELLERATOR_IO_ENABLE_ANNDATA` defaults to `ON`. Installed consumers need
AnnData++ 1.2.1. Select the storage
backend through `ANNDATAPP_ENABLE_HDF5` and `ANNDATAPP_ENABLE_ZARR`. Standalone
file and metadata access can link `anndatapp::anndatapp` and use
`import anndatapp;`. The common Cellerator matrix reader has a separate module,
`cellerator.io`. [AnnData++ build and file guide](https://github.com/tumlinso/anndatapp/blob/c4b00c2d580f800b656b7e5e18e3d1782c0c1ba6/README.md) ·
[Native matrix I/O](io.md)

```cmake
find_package(Cellerator CONFIG REQUIRED COMPONENTS io)
target_link_libraries(my_app PRIVATE Cellerator::io)
set_target_properties(my_app PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
```

## Read into supplied storage

For a dense destination, supply a typed view and the allocation record for the
entire addressed byte span. The view's strides count elements and can be signed.
Its pointer denotes the first logical element, which can lie inside the backing
allocation. The adapter checks dtype, shape, host placement, span, and distinct
element addresses before dispatching the read.

```cpp
#include <stddef.h>
#include <Cellerator/memory/allocation.hh>
#include <Cellerator/memory/view.hh>

import cellerator.io.anndata;

void read_counts(const char* path,
                 cellerator::memory::matrix_view<float, ptrdiff_t> first,
                 const cellerator::memory::allocation& first_backing,
                 cellerator::memory::matrix_view<float, ptrdiff_t> second,
                 const cellerator::memory::allocation& second_backing) {
    auto file = anndatapp::open_h5ad(path);
    auto selected = file.slice(anndatapp::indices{3, 1}).x().prepare_read();
    cellerator::io::anndata::read_into(selected, first, first_backing);
    cellerator::io::anndata::read_into(selected, second, second_backing);
}
```

For CSR or CSC, inspect the prepared selection's requirements. Supply distinct
typed arrays for values, minor indices, and major offsets. The first two need
`nnz` elements. The third needs one more entry than the selected major-axis
length. Match the stored value type and both integer types independently. For
example, an array can have 32-bit indices and 64-bit offsets. The returned
compressed view borrows those three arrays and preserves the storage orientation.
[Dense and sparse consumer tests](../../components/io/anndata/tests/read.cpp)

A later I/O error can leave a destination partially written. Publish its
contents after a successful read. The adapter uses stack descriptors for
prepared reads. Planning, metadata, and backend decode or gather scratch can
still allocate. The overload taking `BackedArray` prepares on every call.

## Allocate explicitly

If a dedicated destination is appropriate, `read_allocated(selection)` allocates
an aligned host block for the dense payload or all three sparse arrays. Keep
the returned move-only `BufferedMatrix` alive while using its `dense<T>()`
or `compressed<I, T, O>()` view. Materialized data remains available after the
source file closes.
