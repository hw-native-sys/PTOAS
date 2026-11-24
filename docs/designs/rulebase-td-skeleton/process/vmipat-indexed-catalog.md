# Indexed VMIPAT catalog — 2026-11-18

VMIPAT03 adds stable root-sorted and ID-sorted row-index arrays. Candidate records,
strings, costs, fragments, gates and registration order remain unchanged. The
format is internal and regenerated with the compiler; old binaries are rejected.
Two indexes add 16 bytes per candidate plus 16 header bytes (14,520,608 bytes for
907,537 candidates). No compression or pattern authoring changes are involved.

C++ root queries binary-search the generated index and materialize only that
root. Root storage owns immutable records and pointer arrays for process lifetime;
a mutex protects publication, and storage never moves after publication. ID
queries find the same root-owned record, preserving identity between root and ID
queries. Explicit full enumeration retains a separate complete view. Gate arrays
use individual call_once initialization and never trigger candidate decoding.
Root names are enumerated using upper-bound searches, not a full record scan.

Lowering registers root names and queries candidates only on matching an op.
Unified-to-legacy checks only candidates for the concrete root. The C++ literal
fallback retains its existing eager data with query implementations moved from
the public header into the catalog translation unit. Native fallback compilation
was not exercised in this Linux binary-catalog build.

## Validation

Artifacts: `.scratch/vmipat-indexed/`.

- `python3 -m unittest discover -s tools/vmipat-gen -p 'test_catalog*.py'`: 7 passed,
  including interleaved root registration, ordered ID indexing and stable writes.
- `ninja -C <build-recon> -j16 pto-test-opt`: passed; no warning/error diagnostics.
- `verify.py before.bin <build>/vmipat/VMIPATCatalog.bin`: all 907,537 rows,
  eight ordered gates and both full indexes match; 101 roots.
- Same binary_full_layouts input with layout assignment, VMIToVPTO and verify-each:
  output byte-identical to the preserved VMIPAT02 executable. Single observed
  wall/RSS measurements: 1.10 s / 1,546,328 KiB before; 0.13 s / 116,800 KiB after.
  These are warm local process measurements, not cold-build timing or broad
  performance guarantees. Initial new-binary invocation used an incorrect bin/
  path, failed with status 127, and was rerun at tools/pto-test-opt/pto-test-opt.
- Full-tree compliance checker blocked by an existing escaping scratch symlink.
  Scoped six-file checking found five brace-regex false positives (bodies have
  braces) and one bounded byte-view reinterpret_cast warning; manually reviewed.
  Index arithmetic, string bounds, immutable storage lifetime and publication
  synchronization reviewed. No external static analyzer result is claimed.
- llvm-lit: binary_full_layouts, float_cast_retirement_default and
  cast_completion_sitofp passed (3/3, 65.66 s), including layout assignment and lowering.
- `git diff --check`: passed.
