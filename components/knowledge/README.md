# Biological knowledge

Knowledge prepares biological structure for native models. Annotation resolves
reference identities against ordered model feature axes. Perturbation binds
published regulatory assertions, complex memberships, and explicitly declared
mechanisms to those axes. The model supplies the numerical laws and learnable
parameters. The prepared bindings can be reused across cells.

`Cellerator::knowledge_annotation` can be used without the perturbation catalogs
or their acquisition tools. Use the annotation headers or
`import cellerator.knowledge.annotation;` when the host build enables modules.
[Reference annotation catalogs](annotation/catalogs/README.md)

Prepare a release-aware axis with `annotation::bind_axis`. Exact versioned
IDs, symbols, and aliases are distinct key kinds. When a source uses different
identifiers, `perturbation::bind_annotation_crosswalk` applies a caller-supplied
mapping for the two declared revisions and preserves the annotation axis order.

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
`cellerator::knowledge::perturbation::generated::catalog()` for the process lifetime.
Request the `knowledge_perturbation` component and link
`Cellerator::knowledge_perturbation` to use externally supplied catalog views.
Use the perturbation headers or `import cellerator.knowledge.perturbation;`
in a module build.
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
  modes or both reported signs. Pass a `RegulatorySelection` to size and bind
  the same subset of a named catalog revision. Its ordinals must be sorted and
  unique, and the bound evidence indices still address the original catalog.
  A null selection uses all assertions. An explicit empty selection admits
  none. An absent pair has unknown coverage, so the model may give additional
  relationships their own computation or learnable weights.
- `complex_requirements` and `bind_complex` return a child-first list of reachable
  entities and typed membership occurrences. Components, members and candidates
  retain their roles. An observed feature, an unmeasured leaf and an internal
  structural node have distinct representations. The model can pool
  alternatives or apply a joint transformation using these indices.
- `project_regulatory` checks the catalog revision, feature positions and the
  model's logical endpoint axes. Supply those axes when creating the
  `FeatureAxis` values used to bind and project the relation. Also supply the
  core axis identities for the actual operand geometry and partition. Their
  domains and orders must match the logical axes. The core projection borrows
  the same topology and preserves the supplied axis identities. The model
  supplies weights in logical edge order, and the bound relation retains the
  assertions by edge ID.

The bound views borrow the catalog, original axis arrays and designated
output storage. Reuse them across cells and weight updates. Rebind when the
catalog selection or ordered axes change. Source references, descriptive
compartment labels and literature citations are available outside numerical
evaluation. Each Reactome entity's `summations` range indexes the catalog's
verbatim source descriptions, including any statements of computational
inference. An assessment on independent evidence can group overlapping
citations by study and restrict scoring to the measurements covered by that
study.

## Prepare a joint mechanism

For a mechanism where A and B jointly contribute to C and a separate value Z
controls eligibility, declare one mechanism with output C, two ordered
participant roles for A and B, and one condition read for Z. Each coordinate
names a catalog entity on a declared source axis. Cite source records in the
mechanism's evidence range and specify the regime and model assumptions where
the declarations apply.

1. Provide the model's `RouteAxis` values. Each supplies a logical model order
   and a feature mapping to the same catalog revision. Call
   `route_requirements` and provide arrays of the reported capacities to
   `bind_routes`. Keep the model orders, declarations, and returned backing
   arrays live and immutable while the routes are in use.
2. Before training, use `routes_for_output` to find C's mechanisms in
   `RouteView::mechanisms`. A mechanism's participant range addresses
   `RouteView::participants`, where both A and B retain their roles and bound
   positions. Its condition kind distinguishes unspecified, unconditional,
   and declared conditions. For a declared condition, its read range
   addresses `RouteView::condition_reads`, which identifies the position of Z.
3. Use those positions to prepare the chosen model operation, parameter layout
   and reads once. Each cell supplies its own values. The model owns gate
   evaluation, interaction arithmetic and derivative rules. For evidence
   inspection, use the mechanism's evidence range in
   `RouteView::declarations.evidence` to find the source artifact and record.

Catalog-derived regulatory candidates are partial prior knowledge. Exact
exclusion by absence requires an explicitly declared complete model or
established restriction, resolved axes, and matching applicability. Use
`routes_allow_absence_exclusion` at that boundary. The chosen operator
determines any permissible runtime omission after evaluating a condition.

[Annotation bindings](annotation/include/Cellerator/knowledge/annotation/axis.hh) · [Perturbation bindings](perturbation/include/Cellerator/knowledge/perturbation/binding.hh) · [Mechanism routing](perturbation/include/Cellerator/knowledge/perturbation/routing.hh) · [Native learning examples](../../examples/regulatory_knowledge/)
