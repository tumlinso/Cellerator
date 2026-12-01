# Where time goes in cached embryo 25 reads

With strict verification on every read, the full-pack FNV-1a digest consumed
**67–75% of request wall time** across eight interactive and preplanned
patterns. The measured live handle fetched, hashed, and validated every part
intersecting a request, even if the request needed only one row from it.
Revisiting a row repeated those steps.

## Foreground wall time by stage

The measurements use the actual embryo 25 exon and intron spool, compact
16-bit gene indices, standard row tables, and fixed CSR or Sliced-ELL
(16 rows per slice, 256-row sort windows). The original-source live handle
waited for the existing cache to reach quota and the active workers to stop.
The [public latency comparison](embryo-live-reads-2026-12-01.md) describes the
shared request patterns and independent R checks. Each percentage is the
median of four sweep percentages on cores 28–35. The tracing toggle was
alternated on the same handle. Individual traced and untraced median sweep
totals differed by at most 1.92% on the instrumented binary.

| Layout and pattern | Sweep, ms | Full digest | Payload read | File metadata | Structural validation | Decode and output writes | Route and size |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CSR, scattered singles | 53.1 | 68.9% | 8.6% | 9.9% | 2.3% | 0.2% | 7.3% |
| CSR, hot singles | 50.8 | 72.4% | 4.9% | 9.8% | 2.4% | 0.2% | 7.2% |
| CSR, adjacent windows | 8.9 | 73.1% | 5.0% | 10.1% | 2.4% | 0.6% | 6.6% |
| CSR, shuffled 1,024-cell scan | 442.9 | 67.4% | 9.2% | 8.8% | 2.2% | 9.7% | 2.0% |
| Sliced-ELL, scattered singles | 66.7 | 70.5% | 8.7% | 7.9% | 4.5% | 0.2% | 5.9% |
| Sliced-ELL, hot singles | 65.5 | 74.1% | 5.1% | 7.8% | 4.7% | 0.2% | 5.7% |
| Sliced-ELL, adjacent windows | 11.0 | 74.4% | 5.0% | 8.3% | 4.5% | 0.5% | 5.3% |
| Sliced-ELL, shuffled 1,024-cell scan | 537.5 | 71.5% | 9.3% | 7.4% | 4.5% | 5.5% | 1.7% |

File metadata includes open and close, file sizing, both envelope inspections
and the two on-file row offsets that size each part visit. The CellShard
envelope parser alone accounts for roughly half of this category. Route and
size includes source identity checks, locked range lookup, in-memory sizing,
and the remaining native session work, including stitching the per-part
offsets. Decoding includes restoring the U32 genes, copying FP16 values and
writing row offsets. The rest includes binding, scratch and NumPy array
provisioning, and the Python wrapper. The raw traces retain all 15 exclusive
timers and per-stage call counts. Rounded independent medians can differ
slightly from 100% in total.

The 128 repeated hot-single requests select eight positions but still load
and hash 128 parts, covering 32,741,312 CSR payload bytes or 42,510,336
Sliced-ELL bytes. Grouping 128 scattered cells into four `read_cells` calls
still loads and hashes the same 128 payloads, with exactly the same bytes
as 128 separate calls. Converting adjacent singles to broader windows
reduces the number of payload visits from 128 to 23 for the identical 128
cells. A full scan visits 1,033 payloads in either order. The two scans hash
260,702,072 bytes in CSR and 335,561,832 bytes in Sliced-ELL.

## Independent CPU sample

`perf record -e cycles:u -F 799` over the same workloads on a stock extension
with symbols collected 10,471 user-cycle samples and lost zero. The build's
`.text` section matched the measured wheel byte for byte. All 8,591 samples
in `native::read_part` were in the inlined FNV-1a byte loops. The weighted
share was 82.45% of sampled user-space cycles. The structural validator and
row-copy loop accounted for 3.62% and 3.41%. The sample includes warmup and
setup, and user-cycle counts exclude kernel time. The wall breakdown above
uses the separately traced timed foreground queries.

## Reproduction

Build a CPU release with the `cellerator_python_io` Ninja target. Use that
build and its corresponding installed Python wheel to make a throwaway
extension with [embryo_live_trace_build.py](embryo_live_trace_build.py).
Its substitutions follow the traced source revision and fail if a site
moves or becomes ambiguous. [embryo_live.py](embryo_live.py) emits the
request list under `--emit-workloads`. Feed that list to
[embryo_live_trace.py](embryo_live_trace.py) with the retained-cache receipt.
Use `--untraced` for a run with the stock extension. The cached requests are
checked for source verification, and traced payload loads agree with the
public read counters for every single-range sweep. The strict release used
for this receipt performs one digest per load. With expiring verification
receipts, the trace also reports the number and size of payload loads that
reuse verification. Structural validation still runs for every loaded part.
[Stage totals and CPU-sample metadata](embryo-live-stages-2026-12-01.json.gz)
