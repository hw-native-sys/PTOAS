# VMIPAT generator phase profile

Measured at production revision `d714ac4d2`, with an instrumentation-only scratch wrapper.
No production behavior, pattern, catalog schema or C++ declaration was changed.

## Method

`.scratch/vmipat-phase-profile/measure.py` wraps `build_rule_graph`, `validate_root`,
`validate_read_contract`, `build_record`, `binary_record`, `_compress_fragment`,
and `Graph.mlir/cost/finish`. A stack subtracts measured child calls from each
parent: the table below reports exclusive elapsed time, summed over workers.
A JSONL row is written after each batch, with bounds and root names.
The wrapper adds overhead, and elapsed time includes process descheduling.
These numbers identify phases; they are not CPU profiles or speedup measurements.

```sh
python3 .scratch/vmipat-phase-profile/measure.py --jobs 16 \
  --ods-json <build-recon>/vmipat/PTOOps.json \
  --output .scratch/vmipat-phase-profile/catalog.inc \
  --arity-output .scratch/vmipat-phase-profile/arity.inc \
  --binary-output .scratch/vmipat-phase-profile/catalog.bin \
  --representation-metadata-output .scratch/vmipat-phase-profile/meta.inc \
  --timing-output .scratch/vmipat-phase-profile/timing.json
```

## Complete generation result

907,537 rules, 703 ODS operations, 1,816 batches, 16 workers; exit status 0.
Process wall time: 437.97 seconds. Internal timer: 406.12 seconds, including
56.85 seconds registration/validation, 346.87 seconds generation and 2.29 seconds
output. The internal timer starts after module import and ends before process
teardown; its difference from process wall time is not all registration work.
Parent merge time (12.58 seconds) is included in generation, not additive to it.
No native compiler ran: this is not a cold PTOAS build benchmark.

| Phase (exclusive) | Worker seconds | Share of batch elapsed time |
| --- | ---: | ---: |
| Graph construction, excluding measured finish/root validation | 2152.39 | 62.57% |
| MLIR text printing | 477.50 | 13.88% |
| Graph.finish SSA/liveness/type checks | 416.90 | 12.12% |
| Fragment compression and roundtrip check | 173.79 | 5.05% |
| Record preparation, excluding cost and printing | 41.20 | 1.20% |
| Root validation, excluding read contract | 40.36 | 1.17% |
| Graph cost | 38.96 | 1.13% |
| Read contract validation | 18.27 | 0.53% |
| Binary row preparation, excluding compression | 13.67 | 0.40% |

Measured batch elapsed sum is 3440.07 seconds; remaining time includes wrapper,
loop and unmeasured work. Do not add these parallel seconds to wall time.
The graph construction bucket includes physical type expansion and pattern
callback execution, including ODS argument binding and node creation; this
measurement does not yet distinguish these subcomponents.

Batches wholly belonging to shuffle account for 332,500 rows and 1958.09 worker
seconds (56.92% of all batch time). Mixed-root boundary batches are deliberately
not attributed to one root. This is a lower bound on shuffle's share.

## Correctness and checks

`cmp` succeeded for all four outputs against the prior full uncached baseline:
`catalog.bin`, declarations, arity and representation metadata. That baseline
was already verified against the build catalog. There is no generated change
requiring a native rebuild or another execution of unchanged lowering tests.
Scoped compliance checks (`scan_changed_lines` and `scan_file_constraints`) on
the scratch wrapper returned no findings; the full repository scan has a known
unrelated escaping scratch symlink limitation.

## Next optimization boundary

Prioritize graph construction. Profile representative expensive shuffle and
memory graphs inside callback execution, ODS binding, node creation and physical
type expansion before choosing an implementation. Printing and finish checks
are the next largest phases; compression is not the primary target.

Keep the public pattern authoring form and correctness checks. Do not infer graph
identity from callback name, physical arity or element bit width alone: closure
values, layout, attributes and semantic types can change dataflow. Any reuse
scheme needs an explicit complete dependency key and full-output equivalence.
A five-minute complete cold build remains unproven.
