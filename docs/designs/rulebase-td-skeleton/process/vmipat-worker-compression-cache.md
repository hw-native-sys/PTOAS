# Worker-local compression cache experiment

## Decision

Do not introduce the tested cache into the default generator. Cross-batch
compression duplicates exist, but a 32 MiB worker-local LRU reached only 1.15%
hits. The wall-clock measurements vary too much to establish a causal speedup.
No pattern, production generator, catalog format or build dependency changed.

## Method

Scratch harness: `.scratch/vmipat-compression-cache/measure.py` (OAT.3 header).
It wraps the current generator's compressor and batch function, keeping counters
per batch. The cache uses complete graph text as the key, stores raw compressed
bytes and uncompressed size, and evicts least recently used entries. SHA-256 is
used only for counting distinct graphs, never for cache identity. Entries larger
than the budget are not cached. Accounted size includes Python string/bytes sizes
and a 256-byte entry allowance; this budget is not a process RSS limit.

Run sequentially from the worktree, using the current build's real ODS export:

```sh
/usr/bin/time -v -o .scratch/vmipat-compression-cache/MODE.time \
  python3 .scratch/vmipat-compression-cache/measure.py MODE --jobs 16 \
  --ods-json <build-recon>/vmipat/PTOOps.json \
  --output .scratch/vmipat-compression-cache/MODE.inc \
  --arity-output .scratch/vmipat-compression-cache/MODE-arity.inc \
  --binary-output .scratch/vmipat-compression-cache/MODE.bin \
  --representation-metadata-output .scratch/vmipat-compression-cache/MODE-meta.inc
```

MODE is `baseline`, `cached`, then `baseline-repeat`. Each run starts a fresh
Python process and regenerates all 907,537 candidates in 1,816 batches. Only
`cached` enables the cache. Filesystem caches were not flushed, the host was not
isolated, and timing includes measurement overhead. This is full generation,
not a cold native compiler build. Generator internal timing excludes module
imports; process wall includes them and process shutdown.

## Results

| Metric | Baseline | Cached | Baseline repeat |
| --- | ---: | ---: | ---: |
| Process wall seconds | 492.16 | 339.75 | 395.19 |
| Generator internal seconds | 463.75 | 314.89 | 370.03 |
| Batch generation wall seconds | 414.72 | 269.69 | 323.50 |
| Sum of worker batch seconds | 3977.83 | 2526.90 | 3030.69 |
| Sum of actual compression seconds | 184.85 | 138.46 | 153.45 |
| Compression requests after batch-local pooling | 294633 | 294633 | 294633 |
| Cross-batch cache hits | 0 | 3391 | 0 |
| time -v maximum RSS, KiB | 3415816 | 3415596 | 3390216 |

Maximum RSS is the tool's process/child accounting statistic, not simultaneous
aggregate memory of all 16 workers. The cache budget is up to 512 MiB across
16 workers, plus container/accounting overhead. Total process-tree peak memory
was not sampled, so no aggregate memory improvement is claimed.

There are 185,816 distinct graphs and 108,817 duplicate compression requests.
Only 3,391 requests hit this worker-local cache; it still compresses 291,242 times.
Even the uncached repeat spends only 5.06% of summed worker time in compression.
The 15-second reduction in summed compression time relative to that repeat
cannot explain the 504-second reduction in summed batch time. Different host
load and scheduling may affect both. More repeated, controlled trials would be
required to attribute wall improvement to caching. This evidence does not justify
adding default cache complexity or claiming a five-minute cold build.

## Correctness and scope

`cmp` passed for baseline versus cached binary, declarations, arity and
representation metadata. The baseline-repeat binary also matches baseline.
The full generated binary matches `<build-recon>/vmipat/VMIPATCatalog.bin`.
This checks the entire catalog, not a sample of candidate records.

No production cache was retained; no native rebuild is needed for this
documentation-only result. A Ninja dry run was used to inspect the build plan,
not counted as a successful build. Existing executable regression results are
recorded below; they do not constitute a fresh native build.

Next useful measurement: separate graph construction, contract validation, MLIR
printing and record preparation costs. Avoid changing graph reuse semantics
based solely on pattern callback names; closure values, types, layouts and
attributes can change the generated dataflow.

Regression: the existing build passed all 3 selected lit tests in 68.13 seconds:
`vmi_vmipat_binary_full_layouts.pto`,
`vmi_vmipat_float_cast_retirement_default.pto`, and
`vmi_vmipat_cast_completion_sitofp.pto`. Command:

```sh
<llvm-build>/bin/llvm-lit -j4 \
  <build-recon>/test/lit/vmi_new/vmi_vmipat_binary_full_layouts.pto \
  <build-recon>/test/lit/vmi_new/vmi_vmipat_float_cast_retirement_default.pto \
  <build-recon>/test/lit/vmi_new/vmi_vmipat_cast_completion_sitofp.pto
```
