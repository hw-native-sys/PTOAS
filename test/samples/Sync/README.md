# TileOp + EmitC Sync Samples (`test/samples/Sync`)

This directory holds TileOp + EmitC synchronization samples (direct `.pto`
kernels and Python builders) exercised by `test/samples/runop.sh` and the
multi-engine EmitC sync guardrail scanner (`scripts/check_sync_emitc_corpus.py`).

## When to put a test here vs `test/lit/pto`

- Put minimal compiler regressions, EmitC lowering assertions, contract-reject
  tests (`not ptoas ...`), and path-replay unit checks in `test/lit/pto/`.
- Put end-to-end TileOp + EmitC sync kernels, multi-engine stress cases, and
  board numerical validation cases here.

## Naming and layout conventions

- **Expected-failure `.pto` cases**: name the file `*_invalid.pto` or
  `*_xfail.pto` so `runop.sh` and `check_sync_emitc_corpus.py` verify the
  expected rejection diagnostic instead of expecting codegen success.
- **A5-only `.pto` cases**: declare `module attributes {pto.target_arch = "a5"}`
  on the module (and keep A5-only exclusions in `runop.sh` / CI in sync if the
  case cannot run on A3).
- **Numerical validation assets**: pair executable cases with an independent
  CPU `*_golden.py` and `*_compare.py` (never reuse simulator output as a
  golden, and never treat `--check-sync-*` / `SyncOracle` alone as proof of
  correctness).
- **Physical-overlap / reuse cases**: for `level1`/`level2` cases intended to
  trigger buffer reuse or event-pool pressure, verify that the planned memory
  intervals actually overlap so future `PlanMemory` changes cannot silently turn
  the test into a no-op.
- **Compliance**: Python files under `test/` must not reference `subprocess`
  (checked by `check_changed_code.py`), and new `.py`/`.sh`/`.pto` files must
  include the repository OAT.3 license header.

## Validation commands

Run the pure-Python Layer-1 protocol & ratchet self-tests (no build required):

```bash
python3 test/python/test_sync_emitc_guardrails.py -v
```

Generate C++ through `runop.sh` with any sync engine (`runop.sh` will not inject
a conflicting `--enable-insert-sync` when another sync flag is specified):

```bash
PTOAS_BIN=build/tools/ptoas/ptoas PTOAS_FLAGS="--enable-unified-sync" \
  bash test/samples/runop.sh -t Sync

PTOAS_BIN=build/tools/ptoas/ptoas PTOAS_FLAGS="--pto-arch=a5 --enable-bufid_sync" \
  bash test/samples/runop.sh -t Img2col
```

Run the multi-engine EmitC corpus scanner (quick single-case debug vs full gate):

```bash
# Quick local debug on one case (not valid as a CI gate)
python3 scripts/check_sync_emitc_corpus.py \
  --ptoas-bin build/tools/ptoas/ptoas \
  --filter Sync/ \
  --report-out /tmp/sync_debug.json

# Full manifest verification gate (must pass in CI)
python3 scripts/check_sync_emitc_corpus.py \
  --ptoas-bin build/tools/ptoas/ptoas \
  --manifest test/samples/sync_emitc_manifest.json \
  --jobs 8
```

If you add or remove a direct `.pto` file in this directory or fix a baseline
`FAIL`, regenerate `test/samples/sync_emitc_manifest.json` with
`--update-manifest` and verify that no existing `PASS` regressed and modeled
loop coverage did not drop.
