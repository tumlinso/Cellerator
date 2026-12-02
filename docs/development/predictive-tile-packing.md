# Learning which genes to pack and which tiles to open

A source tile contains up to 16 gene occurrences, each carrying a 16-component
feature vector for one cell. The source can earn its place by telling the model
where to look next. For example, two genes can each have the same distribution
in cells that need a destination and cells that can skip it. Their *difference*
can still distinguish those cells. Putting both in one source makes that
decision available before reading the destination. A destination can also be
valuable because its expert opens a useful third tile.

## Inference

`Cellerator::tile_routing` starts from caller-supplied seed IDs. For each source
it visits, it reads the cell's feature state `H` and scores up to 16 prepared
destination IDs. Each gate computes `z = rowᵀ H channel` and
`gain = bias + linear*z + absolute*abs(z)`. The router opens the highest
remaining nomination strictly above the threshold. Multiple sources can
nominate the same destination. It retains the largest score and visits the
destination once. Equal scores favor the lower logical tile ID. The caller
sets the maximum number of visits and provides that many scratch slots.
[Native route and model types](../../include/Cellerator/ops/routing/tile_router.hh)

`Cellerator::tile_routing_cuda` applies the same policy on Volta. It reads
only opened tiles from resident `[cell][gene][channel]` FP16 data, with an
optional canonical observation mask. Prepared consecutive rows can supply an
aligned operand directly. Indexed rows use a gather. It can feed each tile through the
existing two-sided FP16 mixer, then let the mixed state choose the next tile.
Gate scores accumulate in FP32. Optional saved states are immediately reusable
16×16 FP16 tiles. Dense input preparation, transfer, and preparing the shared
menus have separate costs.
[CUDA entry point](../../include/Cellerator/ops/routing/tile_router_cuda.cuh) ·
[Shared feature-by-channel access](tile-access.md)

## Learning a source tile

`Cellerator::predictive_tile_packing` works on a frozen model revision. Callers
supply a numerical state reader, a supervised loss on visited states, workspace,
and training and selection cell IDs. The loss defines what information matters.
For masked expression prediction, hide a canonical target in every occurrence,
in preprocessing statistics for the input cell, and in every expert input.

1. Use `explore_tile_destinations` to combine supplied candidate IDs with a
   bounded exploratory sample from admissible tiles. `measure_tile_route_gains`
   holds the cell, prefix, mask, and visit cap fixed. It forces one candidate,
   lets its downstream route run, and measures the change in loss after pricing
   the added work. For fitting, use the stop-relative panel. Unknown outcomes
   carry an explicit mask. [Paired probes](../../include/Cellerator/geometry/packing/tile_route_probes.hh)
2. On training cells where the current route misses gain, `sample_tile_member_pool`
   draws visible canonical gene IDs from sparse postings. `propose_tile_members`
   tries bounded single-row and two-row replacements. Paired proposals give
   complementary genes a chance even when neither helps on its own. Different
   tiles can share a gene. The caller can pin rows, cap total occurrences, and
   price extra copies. [Membership proposals](../../include/Cellerator/geometry/packing/tile_member_proposals.hh)
3. `fit_predictive_tile` fits destination scores and greedily adds the edge
   that improves the choices already available. The current fit searches
   single rows, sums, and pairwise differences in one channel at a time. It
   compares layouts on disjoint selection cells and can require a minimum mean
   count of observed rows. A measured zero can occupy a row. When zero denotes
   missingness, the reader must communicate that explicitly.
   [Numerical fit](../../include/Cellerator/geometry/packing/predictive_tiles.hh)
4. `qualify_tile_packing` compares the complete original route with the
   proposed membership and menu bound **together**, starting both from the real
   seeds. A forced probe can inherit a useful outgoing edge that its own proposal
   would remove. Replaying both routes measures that effect and the actual cost
   of their opened tiles and scores. Only publish a proposal that passes replay.
   [Installed-policy replay](../../include/Cellerator/geometry/packing/tile_packing_replay.hh)

Publish the two source records and updated occurrence totals as one revision
at a batch boundary. Executions already in flight must retain their original
records and any row-position-dependent expert bindings through completion.
Repeat the probes after accepting an edit, since future continuation values
can change. Frozen layouts need only the routing library at inference.
[Native training example with held-out controls](../../tests/geometry/predictive_tile_packing_test.cc)
