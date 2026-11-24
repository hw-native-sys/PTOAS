# Retire the legacy static shuffle op

Date: 2026-11-18. User decision: delete `pto.vmi.shuffle`, rather than optimize
its unused full-domain catalog. Previous measurements remain historical records.

## Scope and ownership

- Removed `VMIShuffleOp` from `include/PTO/IR/VMIOps.td` and its verifier from
  `lib/PTO/IR/VMI/VMIArith.cpp`. No Python frontend or transform producer was
  found by searching `python`, `include`, `lib`, and `tools`. This decision
  intentionally stops accepting hand-authored static-shuffle IR.
- Removed the root gates, exact/generic domain expansion and registration from
  `tools/vmipat-gen/vmipat_gen.py`, and deleted `patterns/shuffle.py`.
- Deleted shuffle-only Python/lit tests. The mixed verifier test retains its
  channel split/merge check with a four-element constant input.
- Memory and ensure-layout patterns still need physical lane coordinates and
  VPTO lane selection. Those shared definitions now live in
  `patterns/lane_mapping.py`, which registers no root. Shuffle-only builders,
  root-attribute index binding, enumerators and pattern identity are removed.
- Shared test coordinate/evaluation helpers moved to `Inputs/vmipat_lane_oracle.py`.
  Consumers no longer import a retired-op checker.
- Updated CMake dependencies and implementation manual; historical inventory headers link this retirement decision.
  Historical experiment and migration reports are retained as history.
- SIMT `pto.shuffle_idx/up/down/bfly`, dynamic `pto.vmi.vselr`, and channel
  split/merge are separate operations and remain supported.

## Measured evidence

Command (from this worktree):

```bash
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon \
  PTOASPythonPackage pto-test-opt -j 16
python3 -m unittest discover -s tools/vmipat-gen -p 'test_*.py'
python3 .scratch/remove-shuffle/compare.py
```

The initial invocation used the nonexistent `ptoas` Ninja target; corrected to
`PTOASPythonPackage`. Generator output:

```text
VMIPAT_OK rules=574544 ops=702
registration_validation_seconds=31.3802
generation_wall_seconds=200.8211
output_seconds=3.1613
total_seconds=235.4388
UNCHANGED_RECORDS=574544 REMOVED_SHUFFLE_RECORDS=332993
OLD_BYTES=1052571011 NEW_BYTES=668278155
```

The comparison decodes every record against the saved pre-removal catalog
(`.scratch/vmipat-phase-profile/catalog.bin`), excluding only the shuffle root,
and checks all fields including compressed graph bytes, costs and identities.
String-pool offsets are intentionally ignored. Every retained record matches.
This comparison covers the complete remaining catalog, not selected examples.
The generator's prior instrumented internal time was 406.12 seconds; the new
235.44 seconds includes concurrent tests and is not a controlled cold-build
benchmark. Full native build time must be reported separately.

After helper extraction, ensure-layout semantic checks passed for 24 graphs and then 1,024 graphs (904 signatures: 551 alias, 114 pack, 353 gather, 6 interleave).
The full compliance command encounters an existing escaping scratch symlink
(`.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py`); scoped
changed-line and file-constraint scanning reported zero findings. No new external input, wire format, or dependency was introduced. Removing the
ODS class intentionally removes its generated C++/Python API; downstream code
that used this retired op must stop using it. Other catalog records are unchanged.

## Native validation

- `PTOASPythonPackage pto-test-opt -j 16`: exit 0; 1,057.57 seconds
  including ODS-triggered native recompilation. Linker reports serial LTRANS
  compilation warnings; no source compile errors.
- Newly linked `pto-test-opt` rejects a hand-authored shuffle with
  `unregistered operation 'pto.vmi.shuffle'`.
- `llvm-lit -v -j 4 <build>/test/lit --filter=...`: six tests passed in
  41.72 seconds: `vmi_op_verifier_basic`, `vmi_vmipat_binary_full_layouts`,
  `vmi_vmipat_float_cast_retirement_default`, `vmi_vmipat_cast_completion_sitofp`,
  `vmi_vmipat_ensure_layout_default_boundary`, and
  `vmi_vmipat_group_slot_load_all_types`. The lowering tests include layout
  assignment, not just fragment emission.
- Full Python unittest discovery was interrupted during exhaustive reduction
  semantics enumeration after more than 370 completed tests, with no failures
  reported before interruption. It is **not** a full-suite pass.
- Focused `test_catalog_binary` (3 tests) and `test_group_load_dense_layouts`
  (5 tests), `test_owned_root_gates` (14 tests), and `test_layout_domain`
  (4 tests) pass. Logs are under `.scratch/remove-shuffle/`.

Final rebuild after removing unused shuffle-only methods from the shared helper:
exit 0, wall 223.51 seconds; generator internal total 209.66 seconds (registration
27.87, generation 180.14, output 1.56). The catalog again has exactly 574,544
unchanged non-shuffle records and 668,278,155 bytes. Content-preserving output
avoided another native recompilation. This is a regeneration build, not a cold
native build and not a no-op incremental measurement.
