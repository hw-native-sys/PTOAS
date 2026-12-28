# TCore CPU-sim runtime validation

Run all commands on a remote worker. The input is MLIR text with the `.pto`
extension. No Python bindings or CAPI frontend are required.
TCore operations use the `pto.tcore.*` prefix and TCore types use `!pto.tcore.*`.
Select the compiler path with `--pto-arch=tcore` and set
`pto.target_arch = "tcore"` on the module.

The profile uses static rank-2 tiles with `row_major`, `m16`, `m32` and
`n8` layouts. A tile's optional `valid=RxC` region defaults to its declared
shape. GM transfers use the tile's valid shape and its element type. Each GM
argument lowers to `(T *base, int32_t row_stride_elements)` in an
`extern "C"` function. For packed FP4, the stride is in logical elements
and the backend rounds each row stride up to whole bytes. The caller provides
sufficient storage, positive strides of at least the column count, and disjoint
output/input buffers.

TCI accepts a same-type integer scalar argument or an `i16`/`i32`/`i64` `arith.constant`. The profile supports static valid regions and straight-line functions.

## Build and run a case

From the source root on the remote worker, set `PTOAS_BIN` to the compiler
built from this checkout and `PTO_ISA_ROOT` to pto-isa at
`071f422b1c3d6f254af181ddf26c38323f5074da`. The revision and compiler
flags are recorded in [the CPU-sim manifest](config/cpu-sim.json).
Set `TCORE_OUTPUT_DIR` to a writable directory. The Bash function below
generates C++ and builds and executes each runner in its own subdirectory.

```bash
run_tcore_case() (
  set -eu
  name="$1"
  shift
  case_dir="$TCORE_OUTPUT_DIR/$name"
  mkdir -p "$case_dir"
  if [ "$#" -eq 0 ]; then
    set -- "test/lit/pto/tcore/$name.pto" generated.cpp
  fi
  while [ "$#" -gt 0 ]; do
    "$PTOAS_BIN" --pto-arch=tcore "$1" -o "$case_dir/$2"
    shift 2
  done
  "${CXX:-g++-15}" -std=c++20 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TCORE \
    -O2 -ffp-contract=off -pthread \
    -I "$PTO_ISA_ROOT/include" -I "$case_dir" \
    "test/tcore/Runtime/$name/main.cpp" -o "$case_dir/run"
  "$case_dir/run"
)
```

Compiler regression cases are discovered under `test/lit/pto/tcore/`, including
parse/print roundtrip, API emission, shape/type errors, capacity errors,
architecture conflicts, and reads before initialization.

## Vector addition

```bash
run_tcore_case vadd test/tcore/Runtime/vadd/kernel.pto generated.cpp
```

The vector addition runner checks 4096 results across contiguous and padded row strides, unchanged inputs, output row gaps and a tail guard.

## Core4 moves and Shared transfers

```bash
run_tcore_case shared-collective
run_tcore_case shared-transfer
```

The Core4 tests publish a whole Shared tile from a selected PE using
`pto.tcore.tmov`, broadcast it, and extract it under a PE mask. A masked
Local write initializes only the participating PEs. The transfer tests switch
producers between whole Shared loads, check padded GM row strides, and verify
Shared stores and weight layout conversions.

A whole Shared `tload` or Local-to-Shared `tmov` specifies a single producer
with `pe_mask` (8, 4, 2 or 1). Only the move permits a zero mask to skip publication.
The SSA form `%tile = pto.tcore.tload.shared ins(%g : !G) {pe_mask = 4 : i32} -> !S`
returns a published Shared tile from a single producer. Multiple results have independent lifetimes. Multi-PE assembly
uses destination parts of a Shared writer. Shared-to-Local `tmov` and Shared
`tstore` default to all four PEs.
The weight form takes `weight(%shape, %start : ui64, ui64)` plus
`weight_layout = #pto.tcore<ohwi2nk>` or `#pto.tcore<oihw2nk>`.
Its source has type `!pto.tcore.weight_view<N, T>`. The C ABI takes one
`T*` pointing at `N` contiguous elements in the selected weight layout.
Ordinary GM transfers keep their pointer and row-stride ABI. The default
weight issuer mask is 1. The K start and width are C0-aligned, and the
Shared physical column count is a power of two.

With dynamic words, the caller must keep the requested N/K window inside
the packed shape and every accessed source index below the declared count.
For a K lane, split K into spatial position `s` and channel `c` using
`CI` rounded up to C0 as the group width. Lanes with `c >= CI` produce
zero without reading GM. For output channel `n`, the index is
`(n * KH * KW + s) * CI + c` in OHWI and
`(n * CI + c) * KH * KW + s` in OIHW. The verifier checks these bounds
for constant words, including windows into larger weights. On gfrun
`84d3e781`, a single-issuer weight load also requires the valid row count
times the physical row pitch in bytes to fill the complete Shared tile
capacity. The `weight_subwindows` case fills a 128-byte destination and
checks OHWI and OIHW windows with a nonzero K start.

Shared `tstore` accepts an explicit PE mask to select writers.

## Local copy, triangle, prefetch and indexed transfers

```bash
run_tcore_case local-ops
```

The runner checks contiguous and independently padded strides,
guards and unchanged GM inputs byte-for-byte. It exercises raw packed FP4
copy, CUBE Left role propagation through TMOV, and the lower triangle
including the diagonal. TGATHER and TSCATTER use per-column row indices
and different source and destination row counts. The caller supplies
indices in the indexed tile's valid row range. The scatter reference
checks that duplicate destinations raise an exception before publication and that
unwritten cells in a successful scatter contain zero bits.

The pinned CPU simulator implements TPREFETCH as a no-op. The runner
checks the descriptor passed to each prefetch before calling the simulator.
It checks logical columns, byte pitch, base address and valid dimensions for
f32 with contiguous and padded rows. Wide, tall and non-power-of-two views exercise
the 16-bit B.DIM boundary and the address of each physical subrectangle.
Packed four-bit prefetch is rejected by the TCore verifier.

## Local indexed transfer boundaries

```bash
run_tcore_case indexed-local test/lit/pto/tcore/tgather.pto tgather.cpp \
  test/lit/pto/tcore/tscatter.pto tscatter.cpp test/lit/pto/tcore/tlea.pto tlea.cpp
```

The runner compares Gather and Scatter against independent row-index references.
It covers six index types, narrow Gather into more rows than the source,
RowMajor inputs with M16 and M32 Gather outputs,
integer and floating-point payloads, and Local Reader/Writer fragments.
Scatter checks full permutations, sparse writes including row zero, zero
fill, and unchanged GM after negative, out-of-range or duplicate indices.
TLEA checks signed and unsigned index widening, M32, and all four runtime
widths. Each run checks guards, padding and input preservation.

## Sequences and triangles

```bash
run_tcore_case sequence-and-triangle test/lit/pto/tcore/tci.pto tci.cpp \
  test/lit/pto/tcore/ttri.pto ttri.cpp
```

The runner checks signed zero crossings, unsigned wraparound in both directions,
a 64 KiB UI16 sequence, and byte-exact 64-bit sequences. It compares triangles against
scalar references and verifies a sequence used as the row indices for TGATHER and
TSCATTER. Integer triangle cases include tall, single-row, single-column,
single-element and larger tiles. Both contiguous and padded GM paths check the
complete buffers, including padding and guards.

## GM indexed gathers and atomics

`pto.tcore.mgather` and `pto.tcore.mgather.mask` read GM at byte offsets held
in a local row-major, M16, or M32 index tile. The four index types are `i32`, `ui32`,
`i64`, and `ui64`. Masks accept numeric `ui8` values of 0 or 1, or a CUBE predicate with the same layout and valid shape as the offsets. With the default Pad, a lane with a zero mask produces an all-zero element bit pattern and performs no GM read.

The ten atomic variants return the previous GM element in the result tile
and update GM in place. Each operation uses one tile layout across all
operands (`row_major`, `m16`, or `m32`), with matching valid
shapes and independent physical capacities. CAS replaces the previous value when it matches the expected value.
EXCH uses the supplied value as the replacement. The eight other RMW modes use the element types below.
CAS supports `ui16`, `ui32`, and `ui64`, and EXCH supports `ui32` and `ui64`.

Indexed addressing uses the byte offsets to encode strides and permits
negative signed offsets from an interior base. The generated C ABI keeps
the GM stride argument. Active offsets must be representable as signed
64-bit displacements and target allocated storage. Atomic targets must
also be element-aligned.

| Operations | Element types |
| --- | --- |
| ADD | `f16`, `bf16`, `f32`, `f64`, `i32`, `ui32`, `ui64` |
| MIN, MAX | `i32`, `i64`, `ui32`, `ui64` |
| AND, OR, XOR | `ui32`, `ui64` |
| INC, DEC | `ui32` |

For INC and DEC, the source element is the limit. INC increments values
below the limit and writes zero otherwise. DEC decrements values in
`[1, limit]` and writes the limit otherwise.

```bash
run_tcore_case mgather
```

The runner checks both GM and the returned old values for all ten atomics
against a scalar reference. It covers repeated offsets in CPU-sim lane order,
CAS hits and misses including `ui16`, INC/DEC limits, and a disabled lane
with an out-of-bounds offset. It exercises contiguous and independently
padded GM, input and output strides, then checks row gaps, guards at both
ends, and byte-for-byte preservation of the input tiles' GM buffers.

## GM indexed scatter and atomic reductions

`pto.tcore.mscatter` and `pto.tcore.mscatter.mask` write from local row-major, M16, or M32
tiles to GM using signed or unsigned 32- or 64-bit byte displacements.
The payload and index have matching valid shapes for byte-addressable types. Packed 4-bit data has two payload columns per index and mask column. Each mask lane controls one byte containing a low and a high nibble.
A zero `ui8` mask lane leaves the addressed GM element untouched and
does not evaluate the lane's offset. CPU-sim rejects mask bytes above 1
before committing any writes.

The eight atomic reductions use the same per-operation dtype rules as
the indexed gather atomics above. Their index and value tiles share the same valid shape
and local layout (`row_major`, `m16` or `m32`).
`pto.tcore.mscatter.popc` takes only the index tile and increments the
destination `ui32` element once for each lane, including repeated addresses.
The GM view shape is independent of the tiles. As with indexed gathers,
active offsets must stay in allocated storage and atomic targets must
be element-aligned.

```bash
run_tcore_case mscatter
```

The runner compares each GM buffer byte-for-byte with a scalar reference.
It exercises repeated offsets, a disabled out-of-bounds mask lane, rejection
of a noncanonical mask, mixed plain and atomic writes to the same GM view,
shared input tiles, counter limits and POPC wraparound. It checks guards,
row padding and input preservation with contiguous and independently
padded strides.

## Bounded indexed access and padding

Both `mgather` and `mgather.mask` accept `pad`, with default `#pto.tcore<null>`. All 23 indexed GM operations accept an optional
`range(%r)` between `ins` and `outs`. Build the descriptor with
`%r = pto.tcore.indexed_byte_range %lo, %hi`, using signed `i64` byte
displacements relative to the GM base. Both endpoints are inclusive access
**starts**. The caller certifies the address envelope on hardware. CPU-sim
checks each active access and skips masked-off lanes before checking the offset.
The runner checks negative and positive endpoints, the explicit zero range,
masked padding, reversed and exceeded ranges, atomic readback, and buffer guards. A packed FP4 case feeds masked gather and scatter with a read view of a CUBE predicate supplied by the caller, a fragmented index, and a writer result.

```bash
run_tcore_case advanced-indexed
```

## Local matrix multiplication

```bash
run_tcore_case matmul
```

The matrix runner checks M16 (16x8 times 8x8), M32 (32x12 times 12x16),
and partial CELL envelopes (7x5 times 5x11) against scalar f32 multiplication.
A TADD-to-TMATMUL case also checks a Vec arithmetic source feeding a Left matrix operand.
Every case checks row strides, output gaps/tail guards and unchanged inputs.
The inputs are small binary fractions, so products and sums are exactly
representable; the absolute tolerance is 1e-6.

## Matrix, GEMV and integer sequences

Ordinary matrix inputs belong to one numeric class and use its `f32`, `i32` or `ui32` accumulator.

```bash
run_tcore_case matrix-and-tci test/lit/pto/tcore/matrix-variants.pto matrix.cpp \
  test/lit/pto/tcore/tci.pto tci.cpp
```

The runner compares all 12 new operations against scalar references with
contiguous and padded strides. It covers mixed floating-point inputs including
HiF8 × f32, signed and unsigned integer matrices, both packed FP4 formats, and
per-row/per-column MX scales across two
K groups, both TCI directions and all four TCI dtypes. It also checks GM row
gaps, guards on both ends of each output, and byte-for-byte input preservation.

## Shared matrix inputs and fused outputs

```bash
run_tcore_case matrix-advanced test/lit/pto/tcore/matrix-advanced.pto matrix-advanced.cpp
```

The test covers cooperative Shared multiplication, partial MX scales, HiF4 and fused outputs.
A four-PE case publishes a triangle tile as a Shared right operand, then computes
two successive products over 17 rows. It checks the active rows and preservation
of output rows beyond the group.
Ordinary matrix IR keeps its destination and input order. MX `scale_mask`
specifies the available scales. Auxiliary tensors, postprocessing parameters,
and cooperative `group_m` have named operand groups. The test shows each
spelling together with the resulting C++ call.

## Cube rearrangement

```bash
run_tcore_case rearrange
```

The rearrangement cases check raw-byte selection
and permutation, per-row shuffle controls, and both GPR bit-plane shapes.
TCore control arguments use `ui64`. Constants use signless `i64` as required
by `arith.constant` and preserve all 64 bits in C++.
The runner checks dynamic TPACK and TUNPACK selections against short final words
and verifies that rejected calls leave the GM output untouched.

## Tile reinterpretation

```bash
run_tcore_case reinterpret-tile
```

The byte-for-byte reference covers packed FP4, 8-, 16-, 32- and 64-bit carriers,
including NaNs, negative zero, subnormals and nonzero high bits. It checks
contiguous and padded GM layouts, nonzero reader offsets, and composed
TADD and TLEA consumers. Reinterpretation keeps the stored bits and changes
the element type used by subsequent operations.

## Core4 Shared assembly and matrix generations

```bash
run_tcore_case shared-core4
```

The runner checks whole and fragmented Local CUBE to Shared ND moves and
static and dynamic Shared-to-Local views. It also checks two generations of
Shared inputs and weights against separate scalar matrix products. The second
input is a four-PE Writer assembly using ordinary TLOAD. The same Core4
executes the pipeline twice. Each case checks strides, guards and inputs.

## Row softmax

```bash
run_tcore_case softmax
```

It checks row-major 16x128, row-major 7x13, and M16 16x16 against a double
precision stable softmax reference (absolute tolerance 1e-6, row-sum tolerance
2e-6). Inputs cover mixed values, large positive offsets, constant negative
rows and a dominant element. Row gaps, output guards and input preservation
are checked for contiguous and padded strides.

## Fragment assembly

```bash
run_tcore_case reader-writer
```

The fragment kernel reads four rows in a different order through a TileReader,
converts signed indices to byte offsets with TLEA, and assembles the result with
a TileWriter. The runner checks input preservation and both output guards on
contiguous and padded memory. A single-stage Writer also copies a GM tile through
the full fragment and checks every output element. An additional case borrows
the second CELL before a whole-parent TLOAD, then reads the newly written
element and checks its surrounding guards.

## Predicate arguments

A kernel can borrow an initialized PTO-C predicate through a
`!pto.tcore.predicate_ref<!Basis>` function argument. Its C++ signature takes
`const pto::PredicateTile<Basis>&` for the duration of the call. The caller
owns the predicate and can build it with the SDK. A TileReader may read its
fragments. Callers must pass an SDK predicate with the same numeric basis.
