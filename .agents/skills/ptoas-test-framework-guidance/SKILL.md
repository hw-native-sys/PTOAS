---
name: ptoas-test-framework-guidance
description: Guidance for adding moving reviewing or validating PTOAS tests across lit VPTO runtime and TileLang ST frameworks.
---

# PTOAS Test Framework Guidance

Use this skill before adding or relocating PTOAS tests. The goal is to put each test in the framework that actually runs it and validates the intended behavior.

## Framework Selection

- Use `test/lit` for compiler regression tests: parser/printing, verifier diagnostics, pass output, IR rewrites, CLI behavior, and `FileCheck`-style checks.
- Use `test/lit/pto` for generic PTO/EmitC/DSL-lowering lit tests that do not run the VPTO backend.
- Use `test/samples/Sync` for TileOp + EmitC synchronization samples, end-to-end stress kernels, and board numerical regressions paired with independent CPU `*_golden.py` and `*_compare.py` scripts.
- Use `test/lit/vpto` for lit tests whose `RUN:` line uses `--pto-backend=vpto`, `--emit-vpto`, VPTO pass dumps, or VPTO-specific diagnostics.
- Use `test/lit/vpto/cube` for focused cube VPTO lit tests when grouping with existing cube tests is clearer.
- Use `test/dsl-st` for PTODSL semantic ST cases: express the kernel in PTODSL and check the values it produces on the simulator. This is the default home for a new semantic runtime case, and a case module there is discovered by its `CASES` symbol.
- Use `test/vpto` for runtime validation of VPTO-generated fatobj/kernel behavior on SIM or NPU. Keep this suite for what only it covers: the `ptoas` CLI reading a `.pto` file into a fatobj, the `launch.cpp`/`main.cpp` host ABI and `kernel.so` linking, and the `DEVICE=NPU` device path.
- Use `test/tilelang_st` for TileLang DSL system tests that validate DSL rendering plus build/run/compare behavior through the TileLang ST harness.

## Do Not

- Do not add new `.pto` tests under `test/basic`; lit does not discover that directory.
- Do not place VPTO backend lit tests under `test/lit/pto`; put them under `test/lit/vpto`.
- Do not add runtime/simulator expectations to lit tests. If correctness depends on executing a kernel and comparing data, use `test/dsl-st`, `test/vpto` or `test/tilelang_st`.
- Do not mirror one kernel as both a `test/vpto` case and a `test/dsl-st` module. It adds no coverage and turns the VPTO suite's per-directory run into an unsliceable long tail.
- Do not add test path or coverage notes to ISA/spec manuals. `docs/isa` and `docs/vpto-spec.md` should describe op semantics and interfaces, not test locations.
- Do not fix unrelated compiler behavior while only moving tests. If relocation exposes stale tests, report the stale category separately before broad rewrites.

## `test/lit` Rules

- Every lit `.pto` file needs at least one `// RUN:` line.
- Prefer small single-purpose checks with `FileCheck`.
- Use `not ptoas ... 2>&1 | FileCheck %s` for negative verifier/parser tests.
- Use `--emit-pto-ir` when checking PTO IR output.
- Use `--pto-backend=vpto --emit-vpto` or `--mlir-print-ir-*` when checking VPTO IR/pass output.
- Keep output checks meaningful; do not reduce a test to only a function-name check if the old test verified richer behavior.

Validation commands:

```bash
lit --show-tests build/test/lit
lit -v build/test/lit --filter '<case-name>'
cmake --build build -j64 --target check-pto
```

If `lit` or `FileCheck` is missing, use the `llvm-test-tool-fallback` skill before treating it as a test failure.

## `test/vpto` Runtime Rules

Use `test/vpto/cases` when the test must prove generated VPTO code executes correctly.

A case directory is discovered only when it contains:

- `kernel.pto`
- `launch.cpp`
- `main.cpp`
- `golden.py`
- `compare.py`

Current VPTO runtime cases should use the unified fatobj flow emitted by `ptoas`; do not add per-case `stub.cpp` or split `cube.pto`/`kernel.pto` unless the framework explicitly changes. For mixed cube/vector kernels, keep the code in `kernel.pto` using the current module/section form expected by PTOAS.

Validation commands:

```bash
WORK_SPACE=/tmp/pto-vpto CASE_NAME='<relative-case>' \
  test/vpto/scripts/run_host_vpto_validation.sh

WORK_SPACE=/tmp/pto-vpto JOBS=64 \
  test/vpto/scripts/run_host_vpto_validation_parallel.sh
```

Required environment normally includes `ASCEND_HOME_PATH`; SIM runs may need `SIM_LIB_DIR` if auto-detection fails.

## `test/dsl-st` Rules

Testcases live in `test/dsl-st/<name>.py`: PTODSL kernels, a `CASES` list built with `golden_output_case(...)` or a custom `make_case`/`check` pair, and one `auto_main(globals())` line. Build one kernel per shape with `pto.jit(name=..., kernel_kind="vector", target="a5", backend="vpto", mode="explicit")` and mirror the suite's neighbours (`test/dsl-st/README.md` documents the helpers).

Validation commands:

```bash
python3 test/dsl-st/__main__.py --list                 # discovery, no device
python3 test/dsl-st/__main__.py --emit-mlir            # frontend IR, no device
scripts/sim_dsl.sh test/dsl-st/<name>.py               # one module on the simulator
scripts/sim_dsl.sh test/dsl-st                         # whole suite
```

`scripts/sim_dsl.sh` needs `ASCEND_HOME_PATH` and resolves the compiler from `PTOAS_BIN` (or `ptoas` on `PATH`), so point `PTOAS_BIN` at the build under test — a stale `ptoas` on `PATH` fails with its own op errors, not with a test failure.

## `test/tilelang_st` Rules

Use `test/tilelang_st` when the behavior starts from TileLang DSL and must be verified through DSL-generated `.pto`, build, run, data generation, and comparison.

Testcases live under:

```text
test/tilelang_st/npu/<soc>/src/st/testcase/<testcase>/
```

The batch runner discovers a testcase when `<testcase>.pto` exists in that testcase directory. Keep testcase data generation and case definitions with the existing ST structure, usually including `cases.py` when multiple parameterized cases are needed.

Validation commands:

```bash
python3 test/tilelang_st/script/run_all_st.py --list
python3 test/tilelang_st/script/run_all_st.py -r sim -v a5 -t '<testcase>' --smoke -j 1
python3 test/tilelang_st/script/run_all_st.py -r sim -v a5 --smoke -j 64
```

Use the ST harness rather than ad-hoc scripts, so CI and local validation exercise the same path.

## TileOp + EmitC Sync Guardrail Rules

Apply these rules whenever adding or updating synchronization tests for the TileOp + EmitC backend (`--enable-insert-sync`, `--enable-unified-sync`, `--enable-bufid_sync`):

- **Split compile/protocol checks from numerical checks**:
  - Put minimal IR, EmitC codegen, contract-rejection (`not ptoas ...`), and path-replay tests in `test/lit/pto/`. Sync lit tests should assert emitted EmitC C++ behavior, not only `--emit-pto-ir`.
  - Put end-to-end stress kernels and board numerical regressions in `test/samples/Sync/` with independent CPU `*_golden.py` and `*_compare.py` files (see `test/samples/Sync/README.md`).
- **Cover the target engine matrix**:
  - A3 sync cases should cover `--enable-insert-sync` and `--enable-unified-sync`.
  - A5 sync cases should cover `--enable-insert-sync`, `--enable-unified-sync`, and `--enable-bufid_sync` (or explicitly verify the expected rejection diagnostic when mixing manual intra-core sync or unsupported ops such as `pto.tassign`).
- **Prevent false-green tests**:
  - Do not rely on `--check-sync-*` (`SyncOracle`) as the sole correctness oracle; verify emitted C++ independently or run end-to-end numerical checks against an independent CPU golden. Never substitute simulator output for a missing CPU golden.
  - Any `level1`/`level2` test claiming to exercise physical buffer overlap, slot reuse, or event-pool pressure must also assert that the planned memory addresses actually overlap or that the target resource contention actually occurs, so `PlanMemory` changes cannot silently invalidate the test.
- **Maintain the EmitC sync manifest ratchet**:
  - Adding or removing direct `.pto` files under `test/samples/Sync/` or `test/samples/{Qwen*,Deepseek*}`, or fixing a baseline `FAIL`, affects `test/samples/sync_emitc_manifest.json`.
  - Never mask a real compiler failure as `EXPECTED_REJECT`/`UNSUPPORTED` or allow modeled loop coverage to regress in order to turn CI green.
- **Test code compliance**: Python files under `test/` must not reference `subprocess` (enforced by `check_changed_code.py`), and new `.py`/`.sh`/`.pto` files need the repository OAT.3 license header.

Validation commands:

```bash
python3 test/python/test_sync_emitc_guardrails.py -v
python3 scripts/check_sync_emitc_corpus.py \
  --ptoas-bin build/tools/ptoas/ptoas \
  --manifest test/samples/sync_emitc_manifest.json \
  --jobs 8
# Only when intentionally updating the baseline after corpus changes or verified fixes:
python3 scripts/check_sync_emitc_corpus.py \
  --ptoas-bin build/tools/ptoas/ptoas \
  --manifest test/samples/sync_emitc_manifest.json \
  --update-manifest --jobs 8
```

## Finishing Checklist

- The test is in the framework that matches its assertion: compile/IR, VPTO runtime, PTODSL/DSL ST runtime, or TileLang ST runtime.
- New lit tests are visible in `lit --show-tests build/test/lit`.
- VPTO backend lit tests live under `test/lit/vpto`, not `test/lit/pto`.
- Runtime tests are discoverable by their framework without special-case script logic.
- TileOp + EmitC sync tests check emitted C++ / independent verification (not `SyncOracle` alone) and keep `test/samples/sync_emitc_manifest.json` consistent with `scripts/check_sync_emitc_corpus.py`.
- The smallest relevant validation command was run, and failures are reported by framework and category.
