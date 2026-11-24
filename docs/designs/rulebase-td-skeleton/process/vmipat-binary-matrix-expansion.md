# Binary VMIPAT matrix expansion

`tools/vmipat-gen/patterns/binary.py` now keeps one shared physical graph for
binary arithmetic and declares only the operation-specific type domain:

| root | element domain |
|---|---|
| `vadd`, `vsub`, `vmin`, `vmax` | `i8/si8/ui8`, `i16/si16/ui16`, `i32/si32/ui32`, `f16/bf16/f32` |
| `vmul` | the same domain without 8-bit integers |
| `vdiv` | `f16/f32` |

Each declaration is expanded over `N = 1/2/4/8/64/128/256`, contiguous,
deinterleaved 2/4, block-deinterleaved 2/4, lane-stride 2/4, and group-slot
layouts.  Physical arity and mask-carrier legality are derived by the shared
arity contract; explicit-mask rows are emitted only when data and mask arity
match.  The graph itself remains `pset/plt` (when needed) followed by one
`pto.<op>` per physical part, or a direct supplied mask followed by the same
physical operation.

## Verification

From the recon worktree:

```text
python3 tools/vmipat-gen/vmipat_gen.py \
  --ods-json .work/build-recon/vmipat/PTOOps.json \
  --arity-output /tmp/vmi-arity-matrix.inc \
  --output /tmp/vmipat-matrix.inc \
  --summary /tmp/vmipat-matrix-summary.json
VMIPAT_OK rules=7552 ops=709
```

The summary contains 1151 `vadd`, 1277 each of `vsub/vmin/vmax`, 935 `vmul`,
and 207 `vdiv` rows.  `ninja -C .work/build-recon pto-test-opt` succeeds.
An ephemeral 6124-function module, generated from the summary, was accepted by
`pto-test-opt` with unified-to-legacy, layout assignment, and VMI-to-VPTO trial
enabled; the resulting IR has no `pto.vmi.` operations.
