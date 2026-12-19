# Linx CPU-sim runtime validation

Run all commands on a remote worker. The input is MLIR text with the `.pto`
extension. Linx operations and types use `pto.linx.*` and `!pto.linx.*`; the
CLI remains `--pto-arch=linx`. No Python bindings or CAPI frontend are required.

The supported profile is static rank-2 local f32 (row-major and CUBE M16/M32/N8). Each GM argument
lowers to a pair `(float *base, int32_t row_stride_elements)` in an `extern "C"`
function. The caller must provide valid buffers, positive row strides at least
as large as the column count, and disjoint output/input buffers. Dynamic valid,
shared tiles, views, in-place TADD, control flow, and other layouts/dtypes are not yet
supported. Unknown operation attributes are rejected.

The GitHub CI step **Run Linx CPU-SIM tests** uses the `ptoas` built by the job.
It downloads the PTO-ISA revision pinned in `config/cpu-sim.json`, emits C++
from each registered `.pto` input, and compiles and runs each suite against its
golden reference. To reproduce it on a remote worker, set `PTOAS_BIN` to the
compiler built from this worktree, `PTO_ISA_ROOT` to the pinned backend source,
and `LINX_OUTPUT_DIR` to a separate output directory. From the source root:

```bash
python3 test/linx/Runtime/run_cpu_sim.py \
  --ptoas "$PTOAS_BIN" --pto-isa-root "$PTO_ISA_ROOT" \
  --output-dir "$LINX_OUTPUT_DIR"
```

Each invocation writes under `suites/run-*/<suite>/` in the output directory.
It copies the suite driver beside that run's generated C++, so quoted includes
resolve against the current run. Existing output files, including executables
from manual runs, stay in place.

The runner logs the PTO-ISA revision, PTOAS and host compiler versions, and the
commands it executes with the manifest's flags. A Git checkout supplies its
HEAD. When using a source archive, pass its commit with `--pto-isa-revision`.
Set `--cxx` to use a different host compiler. To register a new suite, add
`<suite>/main.cpp` and a `cases` entry mapping each generated C++ filename
included by that driver to its repository-relative `.pto` input.

The vadd case checks 4096 results across contiguous and padded row strides,
unchanged input buffers, output row gaps, and the output tail guard.

Compiler regression cases are discovered under `test/lit/pto/linx/`, including
parse/print roundtrip, API emission, shape/type errors, capacity errors,
architecture conflicts, and reads before initialization.

The matrix runner uses the same `.pto` input as lit. It checks M16 (16x8 times
8x8), M32 (32x12 times 12x16),
and partial CELL envelopes (7x5 times 5x11) against scalar f32 multiplication.
A TADD-to-TMATMUL case also checks Left-role propagation and arithmetic.
Every case checks row strides, output gaps/tail guards and unchanged inputs.
The inputs are small binary fractions, so products and sums are exactly
representable; the absolute tolerance is 1e-6.

Softmax checks row-major 16x128, row-major 7x13, and M16 16x16 against a double
precision stable softmax reference (absolute tolerance 1e-6, row-sum tolerance
2e-6). Inputs cover mixed values, large positive offsets, constant negative
rows and a dominant element. Row gaps, output guards and input preservation
are checked for contiguous and padded strides.
