# 1. Load / Store

> **Category:** A (`vload`, `vstore`), C (`compress_store`). **Mask:** load none (A5 loads are unpredicated); vstore: `Pg` (optional); compress_store: `Pg` req.
>
> `vload` and `vstore` access one contiguous vector; `compress_store` writes
> the mask-selected lanes as a dense stream and returns the next write position.

## Element offset type

The element offset of every VMI memory operation is written in the operand type
list, immediately after the base pointer type, exactly like the other operand
types:

```mlir
%r = pto.vmi.vload %src[%off] : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<64xf32>
pto.vmi.vstore %v, %dst[%off] : !pto.vmi.vreg<64xf32>, !pto.ptr<f32, ub>, index
```

The offset type is either the platform `index` type or a **32/64-bit signless
integer** (`i32` or `i64`) — the shared `PTO_ElementOffset` constraint, see
`pto.load`/`pto.store`/`pto.addptr`. The unit is always elements, the
displacement is signed, and the same value is used unchanged for every derived
address (per-chunk and per-group offsets): an integer offset keeps its own width
instead of being widened to `index`, so a 32-bit address chain stays 32-bit
from the front end down to the VPTO memory operations. A signless integer offset
is not implicitly truncated or extended by VMI; the arithmetic on it is
performed in its own type.

Narrower widths (`i1`/`i8`/`i16`) and wider-than-64-bit offsets are
**rejected**. The lowerings derive per-chunk and per-group offsets from the
element offset and evaluate that arithmetic in the offset's own type, so a
16-bit offset would wrap silently and address the wrong element for an access
that is still in bounds; `i32` is the narrowest width that cannot wrap for an
in-bounds access (the unit is elements, so it spans 2^31 elements) and it is the
width the A5 scalar unit computes in. `i64` and `index` cover the rest.

```mlir
// i32 offset stays i32 through VMI lowering
%r = pto.vmi.vload %src[%off] : !pto.ptr<f32, ub>, i32 -> !pto.vmi.vreg<64xf32>
```

> **Syntax change:** the offset type is part of the operand type list and is
> required. IR that predates this contract (for example
> `pto.vmi.vload %src[%off] : !pto.ptr<f32, ub> -> !pto.vmi.vreg<64xf32>`)
> no longer parses; add the offset type (`index`, `i32` or `i64`)
> after the base pointer type.


---

## `pto.vmi.vload`

- **semantics:** Load elements of type `T` from UB into a logical vector
  register starting at `%source + %offset` (element offset). This is a
  contiguous stride-1 read:

  ```c
  for (int i = 0; i < L; i++)
      dst[i] = ub[base + offset + i];
  ```

- **syntax:**
  ```mlir
  %result = pto.vmi.vload %source[%offset] : !pto.ptr<T, ub>, index -> !pto.vmi.vreg<L×T>
  ```
- **syntax (`group`):**
  ```mlir
  // strided group load: C rows of L/C elements, row g at base + g*stride
  %result = pto.vmi.vload %source[%offset], %stride {group = C}
      : !pto.ptr<T, ub>, index -> !pto.vmi.vreg<L×T>
  ```
- **syntax (block-stride):**
  ```mlir
  // block-strided load: %block_stride is a dynamic i16 operand (no mask)
  %result = pto.vmi.vload %source[%offset], %block_stride
      : !pto.ptr<T, ub>, index -> !pto.vmi.vreg<L×T>
  ```
- **operands:**

  | Operand | Type | Description |
  |---|---|---|
  | `source` | `!pto.ptr<T, ub>` | UB base pointer |
  | `offset` | `index` or signless integer | Element offset from base; an integer offset keeps its own width |
  | `stride` | `index` | Per-row stride (element units); required with `{group}`, invalid otherwise |
  | `block_stride` | `i16` | 32B-block stride between scattered blocks (block-stride mode); mutually exclusive with `{group}` |

- **results:**

  | Result | Type | Description |
  |---|---|---|
  | `result` | `!pto.vmi.vreg<L×T>` | Loaded logical vector |

- **attributes:**

  | Attribute | Values | Default | Description |
  |---|---|---|---|
  | `group` | positive integer | *(none)* | Strided group load arity; requires `stride` |
  | `pmode` | `"zero"` | `"zero"` | Inactive-lane behavior (applied at consumer, not on load) |

- **lowering to `pto.mi`:**
  **Short continuous access.** Address alignment and readable memory size
  are separate requirements. Let `A` be the effective byte address
  `source + offset * sizeof(T)` and `P = L * sizeof(T)` be the logical payload.

  - `L = 1` reads one element and requires only element alignment and that
    element to be readable.
  - For `L > 1` and `P <= 32`, a provably 32B-aligned `A` uses bounded block
    access. Otherwise an unaligned stateful access is used, subject to the
    `load-safety` policy below.
  - For `32 < P < 256` with `P` a multiple of 32, a provably 32B-aligned `A`
    uses bounded block access. Otherwise the unaligned stateful access applies.
  - A dynamic offset is accepted by the bounded block path when its effective
    address can be proven aligned. Unknown alignment is not an alignment
    guarantee. With `load-safety=policy` (the default) or `warn`, an unaligned
    raw pointer is accepted without allocation-extent proof; `warn` reports the
    unproven read. With `load-safety=error`, the complete physical read range
    must be proven safe, and a raw pointer alone cannot provide that extent.

  Combined layouts (`deinterleaved = 2/4` with `lane_stride = 2/4`)
  preserve this logical memory order. Their current non-scalar load patterns
  read complete 256-byte carriers, including when the logical byte count is
  smaller; N=1 reads exactly one element. A mask on `masked_load` chooses
  between the loaded value and passthrough and does not suppress these reads.
  The allocation must cover the physical read envelope. A known insufficient
  memref extent is rejected; an unknown raw-pointer extent follows the
  `load-safety` policy above. Stores write only the logical live elements,
  and combined-layout masked stores require proven 32B alignment.

  A pointer or scalar block argument carries no alignment fact of its own:
  there is no implicit ABI bound for kernel arguments, so an address is proven
  aligned only when the IR states the fact on the value with
  `pto.assume_divisible %p, N : <type>` (same value, same type). An arbitrary
  integer cast to a pointer does not establish alignment.

  Limiting an access to one block does not remove its address alignment
  requirement. A consumer mask does not shorten the physical read range.
  Full-carrier loads retain their existing rules. These are physical access
  requirements; the separate PTODSL lane whitelist is `1/2/4/8/64/128/256`.

  **Group mode** (`{group = C}` + `stride`) has two sub-cases, decided by the
  relation between `result.L` and `C`:
  - **Full-group load** (`result.L > C`): each group loads `L/C` elements,
    row-strided tile load: `C·(L/C) = L` elements across `C` rows,
    each row `g` at offset `base + g·stride`.
  - **Slot load** (`result.L == C`): each group loads **1 scalar** into the
    corresponding slot, producing a compact `V<C×T>`. This is the
    dual of group reduce — reduce
    folds lanes into slots, slot load reads those slots back into a vreg.
    `C ∈ {1, 2, 4, 8}`.

  **Block-stride mode** (`%block_stride` operand): 2D-tile block-strided load.
  Memory is read in 32B blocks with block `blk` at
  `base + blk * block_stride` (scattered access); the internal repeat stride
  defaults to 0. `%block_stride` is a dynamic `i16` operand. A5 loads are
  unpredicated, so an implicit all-active mask is applied. Not combinable
  with `group`.

  `B*` suffix is derived from `Ptr<T>` element width: `f32/i32 → B32`, `f16/bf16/i16 → B16`, `i8/fp8 → B8`.

- **examples:**

  ```mlir
  // Contiguous load: UB → vreg
  %v = pto.vmi.vload %ub[%offset] : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<64×f32>
  // Slot load: 1 scalar per group → compact V<8×f32> (reads back reduce output)
  %s = pto.vmi.vload %ub[%off], %stride {group = 8}
      : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<8×f32>
  // → each of 8 groups loads 1 scalar into its slot
  // Broadcast one loaded scalar across the result lanes
  %scalar = pto.vmi.vload %ub[%offset]
      : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<1×f32>
  %vb = pto.vmi.vbrc %scalar
      : !pto.vmi.vreg<1×f32> -> !pto.vmi.vreg<64×f32>
  // Broadcast one loaded scalar per group
  %slots = pto.vmi.vload %ub[%off], %stride {group = 8}
      : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<8×f32>
  %grouped = pto.vmi.vbrc %slots {group = 8}
      : !pto.vmi.vreg<8×f32> -> !pto.vmi.vreg<64×f32>
  // Full-group load: 8 rows × 8 elements, stride 64
  %t = pto.vmi.vload %ub[%off], %stride {group = 8}
      : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<64×f32>
  // → 8 rows of 8 elements, row g at base + g*stride
  // Block-strided load: block_stride = 8 (dynamic i16 operand, no mask)
  %vb = pto.vmi.vload %ub[%off], %c8_i16
      : !pto.ptr<f32, ub>, index -> !pto.vmi.vreg<64×f32>
  // → block-strided load (block=8), all lanes active

  ```

- **notes:**
  - **A5 loads are unpredicated.** A tail mask associated with a `vload` is
    never lowered as a masked load. It migrates to the consuming compute op or
    to a `vstore`.
  - Continuous loads support effective UB addresses that are not 32B-aligned.
    For sources without an extent, `load-safety=policy` (the default) and
    `load-safety=warn` allow the stateful physical read without a safety proof;
    `warn` also emits a diagnostic. Only `load-safety=error` requires the
    complete physical read range to be proven safe. The physical read may be
    much larger than the logical payload: for example, a 32-byte logical load
    can read a full 64-lane/256-byte carrier. Alignment state is managed
    internally and is not part of the VMI programming model.
  - The `pmode` attribute on `vload` governs the result lane behavior at the
    *consumer*, not on the load itself.

- **attention:**
  - **`{group}` and `%block_stride` are mutually exclusive.**
    Specifying more than one at once is rejected by `pto.as`.
  - **`stride` operand is bound to `{group}`.** It is required with
    `{group = C}` and invalid otherwise; `block_stride` is bound to the
    block-stride mode and invalid otherwise. `vload` has no mask operand in
    any mode (A5 loads are unpredicated).


---

## `pto.vmi.vstore`

- **semantics:** Store elements from a vector register to UB starting at
  `%dest + %offset` (element offset). This is a
  contiguous stride-1 write; only lanes where `mask[i] != 0` are written
  (A5 stores are predicated):

  ```c
  for (int i = 0; i < L; i++)
      if (mask[i])
          ub[base + offset + i] = src[i];
  ```

- **syntax:**
  ```mlir
  pto.vmi.vstore %value, %dest[%offset], %mask : !pto.vmi.vreg<L×T>, !pto.ptr<T, ub>, index, !pto.vmi.mask<L>
  ```
- **syntax (`group`):**
  ```mlir
  // strided group store: C rows of L/C elements, row g at base + g*stride (no mask)
  pto.vmi.vstore %value, %dest[%offset], %stride {group = C}
      : !pto.vmi.vreg<L×T>, !pto.ptr<T, ub>, index
  ```
- **syntax (block-stride):**
  ```mlir
  // block-strided store: %block_stride is a dynamic i16 operand (mask required)
  pto.vmi.vstore %value, %dest[%offset], %block_stride, %mask
      : !pto.vmi.vreg<L×T>, !pto.ptr<T, ub>, index, !pto.vmi.mask<L>
  ```
- **operands:**

 | Operand | Type | Description |
 |---|---|---|
  | `value` | `!pto.vmi.vreg<L×T>` | Vector value to store |
  | `dest` | `!pto.ptr<T, ub>` | UB destination base pointer |
  | `offset` | `index` or signless integer | Element offset from base; an integer offset keeps its own width |
  | `stride` | `index` | Per-row stride (element units); required with `{group}`, invalid otherwise |
  | `block_stride` | `i16` | 32B-block stride between scattered blocks (block-stride mode); mutually exclusive with `{group}` |
  | `mask` | `!pto.vmi.mask<L>` | Governing predicate (variadic: 0 or 1) |

- **results:** *(none)*

- **attributes:**

  | Attribute | Values | Default | Description |
  |---|---|---|---|
  | `group` | positive integer | *(none)* | Strided group store arity; requires `stride`; forbids `mask` |

- **lowering to `pto.mi`:**
  **Group mode** (`{group = C}` + `stride`): row-strided tile store. Not combinable with
  `mask` (group stores are unpredicated).

  **Block-stride mode** (`%block_stride` operand): 2D-tile block-strided store.
  Memory is written in 32B blocks with block `blk` at
  `base + blk * block_stride` (scattered access); the internal repeat stride
  defaults to 0. `%block_stride` is a dynamic `i16` operand. An explicit
  `mask` is applied; if absent an implicit all-active mask is used. Not
  combinable with `group`.

  Continuous unmasked stores support effective UB addresses that are not
  32B-aligned, including a final prefix tail. Alignment state and the required
  final flush are managed by lowering and are not part of the VMI programming
  model. Explicit sparse-mask stores still use the predicated store path and
  require their target alignment constraints to be statically provable;
  otherwise the access is unsupported.

- **examples:**

  ```mlir
  // Contiguous store: vreg → UB, masked
  pto.vmi.vstore %v, %ub_out[%offset], %mask : !pto.vmi.vreg<64×f32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64>
  ```

  ```mlir
  // Group (strided) store: 8 rows × 8 elements, stride 64 (no mask)
  pto.vmi.vstore %tile, %ub_out[%off], %stride {group = 8}
      : !pto.vmi.vreg<64×f32>, !pto.ptr<f32, ub>, index
  // → 8 rows of 8 elements, row g at base + g*stride
  // Block-strided store: block_stride = 8 (dynamic i16 operand + mask)
  pto.vmi.vstore %v, %ub_out[%off], %c8_i16, %mask
      : !pto.vmi.vreg<64×f32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64>
  // → block-strided store (block=8), governed by mask
  ```


---

## `pto.vmi.compress_store`

- **semantics:** Store the active lanes of `value` (lanes where `mask[i] != 0`)
  contiguously into UB starting at `%dest + %offset` (element offset). Active
  lanes are written in increasing logical lane order with no gaps; inactive
  lanes write nothing. The result is the write position immediately after the
  last stored element: `next = addptr(destination, offset + popcount(mask))`.

  ```c
  k = 0
  for (int i = 0; i < L; i++)
      if (mask[i])
          ub[base + offset + k++] = value[i];
  next = &ub[base + offset + k];
  ```

  The returned position is an ordinary value of the destination pointer or
  memref type; the operation exposes no alignment or other hidden state. Any
  pointer or memref use that is valid for the destination type, including
  further element-offset addressing such as `%next[%offset2]`, is valid.

- **syntax:**
  ```mlir
  %next = pto.vmi.compress_store %value, %dest[%offset], %mask : !pto.vmi.vreg<L×T>, !pto.ptr<T, ub>, index, !pto.vmi.mask<L>, !pto.ptr<T, ub>
  ```
  The destination and result may also be a UB memref of `T`, in which case both
  carry the same memref type.
- **operands:**

  | Operand | Type | Description |
  |---|---|---|
  | `value` | `!pto.vmi.vreg<L×T>` | Vector whose active lanes are stored |
  | `dest` | `!pto.ptr<T, ub>` or UB memref of `T` | UB destination base; its element type must match `value` |
  | `offset` | `index`, `i32`, or `i64` | Element offset from base; an integer offset keeps its own width |
  | `mask` | `!pto.vmi.mask<L>` | Governing predicate over the same `L` lanes as `value` |

- **results:**

  | Result | Type | Description |
  |---|---|---|
  | `next` | same type as `dest` | Write position immediately after the stored active lanes |

- **constraints:**
  - The result type must be exactly the destination type.
  - The destination must be UB-backed memory: a UB pointer or a UB memref.
    Global-memory destinations are rejected.
  - The mask logical lane count must match the value lane count. When the mask
    has a concrete granularity it must match the value element width. If either
    the mask or the value carries an assigned layout, both must carry one and
    the layouts must match.

- **current implementation limitations and notes:**
  - The current lowering supports only a contiguous `value` and `mask` that fill
    one complete physical carrier: 64 lanes for 32-bit elements, 128 lanes for
    16-bit elements, or 256 lanes for 8-bit elements. Partial carriers,
    multi-part values, and non-contiguous layouts are not yet lowered.
    Supported element types are `i8`/`si8`/`ui8`,
    `i16`/`si16`/`ui16`/`f16`/`bf16`, `i32`/`si32`/`ui32`/`f32`, and `tf32`;
    packed and low-precision types are rejected.
  - The current lowering handles only a UB pointer destination. UB memref
    destinations are accepted by the operation verifier but are not lowered yet.
  - Pass `%next` back as the destination of another `compress_store` with offset
    `0` to keep the stores in one fused stream. The position is an ordinary
    destination-typed pointer or memref, so a nonzero second offset is valid and
    addresses that further element offset; it starts a new stream instead of
    continuing the fused one.
  - A position may have only one continuing store consumer. Any other use—a
    nonzero second offset, a fork (including a second `compress_store` that
    consumes the same position), or a non-store consumer—materializes the
    position. Materialization requires a statically known active-lane count, so
    a dynamic mask is rejected for such a use.
  - To append a continuous stream across loop iterations, compute the starting
    destination outside the loop and pass offset `0` at the in-loop
    `compress_store`, feeding the carried position back as the destination.
    Each call still obeys `next = ptr + offset + popcount(mask)`, so a nonzero
    offset passed inside the loop is added on every iteration: with
    `offset = 1` and 4 active lanes per iteration, the writes start at
    1, 6, 11, ....
  - Current lowering limitation: when a loop-carried stream is fused, a
    loop-invariant offset is added once before the loop instead of on every
    iteration (the same example currently starts at 1, 5, 9). Do not rely on a
    nonzero in-loop offset when a stream is fused; compute the initial address
    outside the loop and use offset `0` inside it. The lowering fix is tracked
    in [#1874](https://github.com/hw-native-sys/PTOAS/issues/1874).
  - A position carried through `scf.for` iter arguments is fused into one
    loop-carried stream only when the store executes unconditionally on every
    iteration, the carried position feeds only stream members, the loop's
    carried result is dead after the loop, and the head offset is loop
    invariant. An `scf.if` guard around the store falls back to materialization,
    which rejects a dynamic mask; otherwise each iteration forms its own stream,
    which likewise needs a statically known active-lane count for a non-store
    consumer.

- **examples:**

  ```mlir
  // Compress the active lanes of a 64-lane f32 vector into UB
  %next = pto.vmi.compress_store %v, %dst[%off], %mask
      : !pto.vmi.vreg<64×f32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64>, !pto.ptr<f32, ub>
  // Continue the fused stream from the returned position with offset 0
  %c0 = arith.constant 0 : index
  %last = pto.vmi.compress_store %v2, %next[%c0], %mask2
      : !pto.vmi.vreg<64×f32>, !pto.ptr<f32, ub>, index, !pto.vmi.mask<64>, !pto.ptr<f32, ub>
  ```

PTODSL exposes the Python wrapper for this operation as `pto.vmi.vstore_sqz`;
see the PTODSL user guide, chapter 14, for its signature, arguments, and
examples.

---
