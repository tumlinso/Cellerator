# Biological knowledge catalogs

`Cellerator::knowledge` makes published biological structure available to native
models. A catalog holds immutable, species-qualified entities, regulatory
assertions, complex memberships and their evidence. A model binds a catalog
to its ordered features and supplies its own numerical law, parameters and
per-cell observations.

## Fetch and compile

Configure a host build from the repository root and build the acquisition tool.
Its build requires the libcurl, OpenSSL Crypto and Jansson development packages.
Set `CELLERATOR_KNOWLEDGE_JANSSON_ROOT` if Jansson is in a separate prefix.

```sh
cmake -S . -B build/knowledge -G Ninja -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCELLERATOR_ENABLE_CUDA=OFF -DCELLERATOR_ENABLE_HARDWARE_PROBE=OFF \
  -DCELLERATOR_ENABLE_KNOWLEDGE=ON -DCELLERATOR_BUILD_TESTS=OFF
cmake --build build/knowledge --target cellerator-knowledge

snapshot="${CELLERATOR_DATA_ROOT:-$HOME/data/Cellerator}/reference/biology/knowledge"
tool=build/knowledge/components/knowledge/tools/cellerator-knowledge
"$tool" fetch --output "$snapshot" --reactome R-HSA-8956524

cmake -S . -B build/knowledge -DCELLERATOR_KNOWLEDGE_SNAPSHOT="$snapshot"
cmake --build build/knowledge --target cellerator_knowledge_catalog
```

Fetch captures human and mouse TRRUST downloads and the membership closure of
the selected Reactome roots. The snapshot retains source bytes and a manifest
with their SHA-256 digests, releases, URLs and attribution. Give a distinct
output directory to an independently retained selection. Offline compilation
reads the active manifest and verifies its payloads. To emit C++ for another
build directly, run `"$tool" compile --snapshot "$snapshot" --output generated`.
This writes `Cellerator/knowledge/generated.hh`, `catalog.cc` and the manifest
used to generate them, `snapshot.json`. Compile `catalog.cc` once with
`generated` on the include path.
[TRRUST downloads](https://www.grnpedia.org/trrust/downloadnetwork.php) · [Reactome Content Service](https://reactome.org/dev/content-service)

## Use a catalog

Installed consumers request `find_package(Cellerator CONFIG REQUIRED COMPONENTS knowledge_catalog)`
and link `Cellerator::knowledge_catalog`. Include
`<Cellerator/knowledge/generated.hh>` and borrow
`cellerator::knowledge::generated::catalog()` for the process lifetime.
`Cellerator::knowledge` alone supports externally supplied catalog views.
Configure `CELLERATOR_KNOWLEDGE_BUILD_TOOLS=OFF` for a bindings-only build.

- `resolve_features` maps exact entity kind, taxon and ID to catalog indices.
  For TRRUST the ID is the source gene symbol within its species. Reactome
  preserves the identity of an individual physical entity. Mapping a different
  ID namespace, an ortholog or a protein to a measured transcript requires a
  mapping provided by the application. Construct a
  `FeatureAxis{catalog, indices, count, matches}` from these results. An
  unresolved ambiguous key returns `ambiguous_axis` at binding. The catalog
  revision travels with the axis so a refresh cannot silently reinterpret an
  old index as a different entity.
- `regulatory_requirements` and `bind_regulatory` prepare target-major offsets,
  source positions and logical edge IDs in caller storage. Each numerical pair
  has a range of indices back to all its source assertions, including unknown
  modes or both reported signs. An absent pair has unknown coverage. The model
  may give additional relationships their own computation or learnable weights.
- `complex_requirements` and `bind_complex` return a child-first list of reachable
  entities and typed membership occurrences. Components, members and candidates
  retain their roles. An observed feature, an unmeasured leaf and an internal
  structural node have distinct representations. The model can pool
  alternatives or apply a joint transformation using these indices.

The bound views borrow the catalog, original axis arrays and designated
output storage. Reuse them across cells and weight updates. Rebind when the
catalog selection or ordered axes change. Source references, descriptive
compartment labels and literature citations are available outside numerical
evaluation. Each Reactome entity's `summations` range indexes the catalog's
verbatim source descriptions, including any statements of computational
inference. An assessment on independent evidence can group overlapping
citations by study and restrict scoring to the measurements covered by that
study.

[Public bindings](include/Cellerator/knowledge/binding.hh) · [Native learning examples](../../examples/regulatory_knowledge/)
