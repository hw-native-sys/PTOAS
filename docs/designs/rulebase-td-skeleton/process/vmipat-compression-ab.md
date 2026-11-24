# VMIPAT compression A/B experiment — 2026-11-17

Default production format was not modified. Experiments and artifacts are in
`.scratch/vmipat-compression-ab/`; scripts carry the repository OAT.3 header.

## Method and reproducible commands

From this worktree, with `BUILD` set to the existing `.work/build-recon` directory:

```bash
python3 .scratch/vmipat-compression-ab/measure.py "$BUILD/vmipat/VMIPATCatalog.bin"
python3 .scratch/vmipat-compression-ab/run_ab.py "$BUILD"
python3 .scratch/vmipat-compression-ab/verify.py "$BUILD/vmipat/VMIPATCatalog.bin" .scratch/vmipat-compression-ab/plain.bin
```

`measure.py` reads the trusted local VMIPAT02 catalog, checks all unique compressed
payloads by decompressing and recompressing at the production zlib level 6, and
builds a plain catalog through the existing BinaryCatalog writer. Each plain row
uses `fragment`, clears `compressedFragment`, and sets `fragmentSize` to zero.
The existing `getVMIPATFragmentText` supports this representation. Layouts, costs,
IDs, constraints and gates are preserved; no patterns are regenerated or changed.

`run_ab.py` extracts the existing pto-test-opt link command from Ninja, assembles
one scratch catalog object per variant, and inserts that object before archives
so the original catalog object is not pulled from the archive. It uses identical
compiled C++ objects and flags; default build artifacts are not overwritten.

## Measurements

| Metric | Compressed | Plain |
| --- | ---: | ---: |
| Catalog bytes | 1,038,050,403 | 7,208,008,682 |
| Unique fragment payload bytes | 641,069,341 | 6,811,027,620 |
| Catalog assembly time | 1.165 s | not separately retained after link failure |
| Executable link time | 3.068 s | failed |
| Executable bytes | 1,059,852,056 | no executable |

There are 907,537 rows and 185,816 unique payloads. Serial recompression of unique
payloads took 76.710 s; serial decompression took 11.229 s. Conversion to the plain
catalog took 42.033 s, including decoding, row conversion, interning and writing.
These are component measurements, **not full generator or cold-build timings**.
Production generation runs workers and may compress duplicate payloads before
interning; unique-payload timings cannot be subtracted from its wall time.

The plain catalog is 6.94 times the compressed catalog size. Its assembly succeeds,
but the existing x86-64 link fails with, among other diagnostics:

```text
Scrt1.o: relocation truncated to fit: R_X86_64_GOTPCRELX against __libc_start_main
Scrt1.o: relocation truncated to fit: R_X86_64_PC32 against .text
PTO.cpp.o: relocation truncated to fit: R_X86_64_GOTPCRELX against __stack_chk_fail
```

Full semantic comparison passed: all 907,537 rows, 185,816 fragment pairs and
8 ordered gate tables match (`verify.log`).

Evidence: `payload.json`, `ab.log`, and `plain-link.log` in the scratch directory.
The paired layout-assignment/lowering timing loop did not run because linking the
plain executable failed. Therefore there is **no measured end-to-end runtime
speedup or regression** and no cold-build speedup claim. Filesystem caches were
not flushed; the successful link timing is not a cold-link benchmark.

## Recommendation

Retain compression in the current embedded catalog design. Simply removing it
breaks the existing link and increases output by 6.17 GB. Measuring an executable
without compression requires a separate storage/link design (for example external
mapped catalog data), which is outside this compression-toggle experiment.
Prioritize reducing duplicated graph generation and catalog representation size;
this experiment does not establish the benefit of any particular replacement.
Compression only affects host build/compiler work, not the emitted device kernel.
