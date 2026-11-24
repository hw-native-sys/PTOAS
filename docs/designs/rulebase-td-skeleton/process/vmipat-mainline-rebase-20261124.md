# VMIPAT rebase onto current mainline (2026-11-24)

## Baselines and recovery

- Target: `72e84642cbfcc303ad06053a3f9ac820d10e13d7` (`origin/master`).
- Pre-rebase snapshot: `74a33a942a945c544cf12f02e6eaa78d240ad46e`.
- Recovery branch: `codex/backup-vmipat-before-mainline-rebase-20261124`.
- Squashed input: `17cb90a7e27ec0a4515480459ca21c3e68759182`.
- Rebase command: `git rebase -Xignore-all-space origin/master`.

## Conflict decisions

- Preserve VMIPAT catalog ownership; retired native semantic emitters and handwritten support tables remain deleted.
- Use mainline directory layout (`VMI/Layout`, `VMI/LayoutSupport`) for migrated implementations.
- Keep current mainline division selector names/numbers and SoftLib/tile dispatch. Remove the branch-only `default` selector alias from binary patterns.
- Keep mainline optional conversion mask operands, mask-aware normalization and conversion verification.
- Extend ODS root validation to allow omitted trailing optional operands; required operands remain mandatory.
- Preserve mainline `pto.unspecified_value` structural 1:N lowering alongside pack/unpack and CFG conversion.
- Preserve mainline CLI search budgets (288 frontier entries, 16384 transitions) and expose them with the generated load-safety option.
- Preserve mainline bridge, sync, crash-reporting additions and VMIPAT warning diagnostics.
- Keep VMIPAT assignment/lowering tests; apply mainline offset spelling. Retain mainline full quant golden and division verifier tests. Tests remain unverified until rebuilt.

## Validation in progress

- `python3 -m unittest discover -s tools/vmipat-gen -p test_all_active_mask.py`: 6 tests PASS.
- VMIPAT generation: `VMIPAT_OK rules=414296 ops=725`, 149.03 seconds.
- Native build: `cmake --build .work/build-recon --target all -j 24` PASS (absolute build path used). LTO reports serial LTRANS compilation warnings.
- Division selector registration: 8 tests PASS.
- First full lit after rebase: 2809 tests; 2385 PASS, 418 FAIL, 5 TIMEOUT, 1 UNSUPPORTED. This is an integration baseline, not a passing gate.
- Compliance checker is blocked by the pre-existing escaping scratch symlink `.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py`; this is not a source validation pass.

## Integration risks still to verify

Mainline now accepts typed integer memory offsets and optional cast masks. Successful generation of unmasked/index graphs alone does not establish coverage of these newer inputs. Audit generated matching/emission and run the corresponding mainline regressions before declaring integration complete. Newly introduced packed deinterleave widening also needs end-to-end coverage.

Local diagnostic artifacts: `.scratch/rebase-resolution/` (not committed).

## Post-rebase integration fixes

- `VMILayoutRematerialize.cpp`: restore the mask-rematerialization declaration include.
- `VMIPreAssignmentCombine.cpp`: query generated relations for load/broadcast and deinterleave/widen fusion instead of deleted handwritten tables.
- `VMILowerUnifiedToLegacy.cpp`: leave staged f32 layout assignment to the generated relation solver; explicit-layout direct conversion without assignment still requires validation.
- `patterns/cast.py`: implement the current mainline deinterleave_extf contract, N=128/256, contiguous/deinterleaved2 BF16 source and two contiguous F32 results. Contiguous uses EVEN/ODD vcvt; separated uses zero/vintlv/view. No extra domain.
- Generation with these four extra rows: 414300 rules, 725 ODS ops, 138.75 seconds. Native rebuild PASS. Existing `vmi_deinterleave_extf.pto` passes both fusion and assignment/lowering RUN lines without expectation changes.
- First full run had 158 initial `expected ','` diagnostics plus other obsolete memory syntax failures. Migrated 1035 index-offset signatures in 178 failing test files to the mainline explicit offset-type syntax. The batch only inserts `, index` in inputs whose SSA offset is declared index; CHECK directives are unchanged. Follow-up full run: 2473 PASS, 329 FAIL, 6 TIMEOUT, 1 UNSUPPORTED (178.29 seconds, 24 workers, 120-second per-test timeout). This adds 88 passing tests; the remaining failures are not accepted golden changes.
- Integer-offset graph matching/arithmetic and optional masked cast graphs remain unresolved. Do not interpret the successful build as full mainline compatibility.

### Remaining first-diagnostic categories after syntax migration

- 52: `CHECK: expected string not found in input`
- 37: `expected ','`
- 32: `ASSIGN: expected string not found in input`
- 20: `LOWER: expected string not found in input`
- 20: `VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation`
- 18: `ASSIGN-SAME: expected string not found in input`
- 10: `custom op 'pto.vmi.stride_load' invalid kind of type specified`
- 9: `'pto.vmi.vload' op dist_mode is no longer supported; use two contiguous vload operations followed by vdintlv`
- 8: `ASSIGN-NEXT: expected string not found in input`
- 6: `TIMEOUT`
- 6: `'<stdin>' is empty.`
- 5: `CHECK-NEXT: expected string not found in input`
- 4: `custom op 'pto.vmi.stride_store' invalid kind of type specified`
- 4: `LOWER-NEXT: is not on the line after the previous match`
- 4: `custom op 'pto.vmi.vstore' expected 3 or 4 types (1 value(s), 1 destination, 1 element offset, optional 1 mask), got 5`

Counts classify the first diagnostic only, not final root causes. Further obsolete syntax remains in fixtures with nontrivial SSA definitions or already-typed stride operands; integer-offset and masked-cast contract gaps also remain. Full lit is not green.
