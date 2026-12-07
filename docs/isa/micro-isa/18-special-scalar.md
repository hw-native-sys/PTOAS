# 18. Special Scalar Operations

> **Category:** PTO scalar query, pointer/address, and scalar-memory operations
> **Dialect:** `pto`

Special Scalar operations provide the PTO-specific scalar facilities used
around vector and tile code. They query the current kernel execution instance,
construct and adjust typed pointers, access scalar or packed values through
the scalar pipeline, and perform ordinary
AICore GM accesses that bypass the local L1 data cache.

Common scalar value operations are documented in
[Generic Scalar Operations](14-generic-scalar-ops.md), while SIMT workitem operations
remain in [SIMT Ops](17-simt.md). An operation with a scalar operand but a
vector result, such as `pto.vadds`, belongs to
[Vec-Scalar Ops](08-vec-scalar-ops.md).

---

## Operation Summary

| Family | Operations | Purpose |
|--------|------------|---------|
| Runtime queries | `pto.get_block_idx`, `pto.get_subblock_idx`, `pto.get_block_num`, `pto.get_subblock_num`, `pto.get_l2_cache_offset` | Query the execution identity, launch extent, or runtime L2 cache address offset visible to the current kernel instance |
| Typed pointer/address operations | `pto.castptr`, `pto.addptr` | Construct, reinterpret, and offset `!pto.ptr` values |
| Unified typed memory | `pto.load`, `pto.store` | Read or write one scalar or contiguous packed value through the scalar-memory interface |
| AICore scalar GM L1-bypass | `pto.ld_dev`, `pto.st_dev` | Read or write one integer GM element while bypassing the local L1 data cache |

---

## Common Pointer and Offset Rules

Memory operations in this chapter use the typed pointer form
`!pto.ptr<T, space>`:

- `T` is the element type stored at the pointed-to location;
- `space` identifies the memory space, such as `gm` or `ub`;
- a pointer carries an address, element type, and memory-space interpretation,
  but no tensor shape or stride metadata;
- every `%offset` operand in this chapter is an element displacement measured in
  elements of `T`, not bytes.  It accepts `index`, `i32` or `i64` (the shared
  `PTO_ElementOffset` constraint): narrower widths (`i1`/`i8`/`i16`), signed and
  unsigned integer types (`si32`, `ui32`) and widths above 64 bits are rejected.

For a base address `base`, element type `T`, and element offset `offset`, the
effective byte address is:

```text
effective_address = base + offset * sizeof(T)
```

For example, offset `3` on `!pto.ptr<i32, gm>` selects the element beginning
12 bytes after the base address.

---

## Runtime Query Operations

These nullary, side-effect-free operations expose runtime state visible to the
current PTO kernel instance. They return `i64` values and do not perform memory
access, synchronization, tiling, or work partitioning by themselves.

They are distinct from the `pto.get_tid_*`, `pto.get_block_idx_*`, and related
SIMT workitem queries documented in [SIMT Ops](17-simt.md).

### `pto.get_block_idx`

- **Purpose:** Return the linear block index of the current kernel instance.
- **Syntax:**

  ```mlir
  %block = pto.get_block_idx
  ```

- **Operands and attributes:** None.
- **Result:** One `i64` block index.
- **Semantics:** The result identifies the current block in the range
  `[0, block_num)`, where `block_num` is the value returned by
  `pto.get_block_num` for the same launch.

```text
block = current_block_index
0 <= block < block_num
```

### `pto.get_subblock_idx`

- **Purpose:** Return the subblock index visible to the current kernel
  instance.
- **Syntax:**

  ```mlir
  %subblock = pto.get_subblock_idx
  ```

- **Operands and attributes:** None.
- **Result:** One `i64` subblock index.
- **Semantics:** The result identifies the current subblock in the range
  `[0, subblock_num)`, where `subblock_num` is returned by
  `pto.get_subblock_num` for the same execution instance.

```text
subblock = current_subblock_index
0 <= subblock < subblock_num
```

### `pto.get_block_num`

- **Purpose:** Return the total number of blocks in the current kernel launch.
- **Syntax:**

  ```mlir
  %block_num = pto.get_block_num
  ```

- **Operands and attributes:** None.
- **Result:** One `i64` block count.
- **Semantics:** The result is the launch-wide block count used to interpret
  `pto.get_block_idx`.

### `pto.get_subblock_num`

- **Purpose:** Return the number of subblocks visible to the current execution
  instance.
- **Syntax:**

  ```mlir
  %subblock_num = pto.get_subblock_num
  ```

- **Operands and attributes:** None.
- **Result:** One `i64` subblock count.
- **Semantics:** The result is the subblock count used to interpret
  `pto.get_subblock_idx`.

### `pto.get_l2_cache_offset`

- **Purpose:** Return the runtime-configured offset used for L2 cache address
  mapping.
- **Syntax:**

  ```mlir
  %l2_offset = pto.get_l2_cache_offset
  ```

- **Operands and attributes:** None.
- **Result:** One `i64` byte offset.
- **Semantics:** The result is the address displacement, measured in bytes,
  supplied to the current kernel instance for L2 cache address mapping. The op
  only reports the configured value; it does not access memory or modify an
  address.

```text
l2_cache_offset_bytes = runtime_l2_cache_address_offset
```

### Block Partitioning Example

The following example assigns a disjoint 2048-element GM window to each
block:

```mlir
%block = pto.get_block_idx
%block_num = pto.get_block_num
%block_len = arith.constant 2048 : index
%block_as_index = arith.index_cast %block : i64 to index
%block_offset = arith.muli %block_as_index, %block_len : index
%block_in = pto.addptr %gm_in, %block_offset
  : !pto.ptr<f32, gm>, index -> !pto.ptr<f32, gm>
%block_out = pto.addptr %gm_out, %block_offset
  : !pto.ptr<f32, gm>, index -> !pto.ptr<f32, gm>
```

The query operations report the launch state; the surrounding arithmetic and
pointer operations define the actual partitioning policy.

---

## Typed Pointer and Address Operations

### `pto.castptr`

- **Purpose:** Explicitly convert between an integer address, a typed PTO
  pointer, or a memref base address without moving data.
- **Syntax:**

  ```mlir
  %result = pto.castptr %input : input-type -> result-type
  ```

- **Operands:** `%input` is an integer, a memref, or `!pto.ptr<T, space>`.
- **Result:** An integer or `!pto.ptr<T, space>` according to the selected form.
- **Attributes:** None. A cast is address-preserving and states no alignment
  fact: an integer address carries none, and a typed pointer inherits only what
  its producer proves. There is no implicit alignment bound for a function
  argument either. State a divisibility/alignment fact with
  [`pto.assume_divisible`](#ptoassume_divisible).
- **Legal forms:**

  | Input | Result | Meaning |
  |-------|--------|---------|
  | integer | `!pto.ptr<T, space>` | Interpret the integer as an address in `space` |
  | `!pto.ptr<T, space>` | integer | Expose the pointer address as an integer |
  | `!pto.ptr<S, space>` | `!pto.ptr<T, space>` | Reinterpret the element type while preserving the address and memory space |
  | `memref<..., space>` | `!pto.ptr<T, space>` | Extract the aligned base address and represent it as a PTO pointer |

- **Constraints:** Integer-to-integer and memref-to-integer forms are invalid.
  Pointer-to-pointer casts must preserve the PTO memory space. A memref with an
  explicit PTO memory space must be cast to the same space. The operation does
  not dereference the address and does not change the referenced bytes.
  `tf32` is a supported pointer element type with four-byte storage. Casting
  a `tf32` pointer preserves those storage bits and performs no numeric conversion.

```text
result.address = input.address
result.space = requested_space
result.element_type = requested_element_type
```

Examples:

```mlir
%gm_i32 = pto.castptr %addr : i64 -> !pto.ptr<i32, gm>
%gm_i8 = pto.castptr %gm_i32
  : !pto.ptr<i32, gm> -> !pto.ptr<i8, gm>
%addr_again = pto.castptr %gm_i8 : !pto.ptr<i8, gm> -> i64
```

### `pto.assume_divisible`

- **Purpose:** State that a value is an exact multiple of a divisor. On a
  pointer the fact is about its byte address, which is an N-byte alignment; on
  an integer address value it is plain divisibility.
- **Syntax:**

  ```mlir
  %result = pto.assume_divisible %value, N : <type>
  ```

- **Operands:** `%value` is a `!pto.ptr<T, space>`, a memref, a signless
  integer, or `index`.
- **Result:** The same type and value as `%value`; the op is a no-op.
- **Attributes:** `divisor` (required `i64`, strictly positive).
- **Semantics:** A promise about the run-time value, not a request. A false
  assertion is undefined behaviour. The fact proves a boundary only when
  `divisor` is a multiple of that boundary; a weaker but truthful assertion
  proves nothing wider. The assertion never changes the value, so what the
  operand proves stays valid.
- **Constraints:** Zero, negative and non-integer divisors are rejected; the
  result type must match the value type. The op is erased before the final IR
  by `pto-erase-assume-divisible` and never appears in emitted code.
- **Examples:**

  ```mlir
  %aligned = pto.assume_divisible %addr, 32 : i64
  %dst = pto.castptr %aligned : i64 -> !pto.ptr<f32, gm>
  %p = pto.assume_divisible %dst, 32 : !pto.ptr<f32, gm>
  ```

### `pto.addptr`

- **Purpose:** Produce a pointer displaced from a typed base pointer.
- **Syntax:**

  ```mlir
  %result = pto.addptr %ptr, %offset
    : !pto.ptr<T, space>, index -> !pto.ptr<T, space>
  ```

- **Operands:** `%ptr` is `!pto.ptr<T, space>` and `%offset` is `index` or
  a 32/64-bit signless integer (`i32`, `i64`), declared in the type list right
  after the pointer type, as in
  `pto.addptr %ptr, %offset : !pto.ptr<T, space>, index -> !pto.ptr<T, space>`.
- **Result:** A pointer with exactly the same element type and memory space as
  `%ptr`.
- **Attributes:** None.
- **Semantics:** `%offset` is a signed element displacement. Positive values
  advance the pointer and negative values move it toward lower addresses.

```text
result.address = ptr.address + offset * sizeof(T)
result.element_type = T
result.space = space
```

- **Constraints:** The result type must exactly match the input pointer type.
  `pto.addptr` does not access memory and does not perform bounds checking.

Example:

```mlir
%c16 = arith.constant 16 : index
%tail = pto.addptr %base, %c16
  : !pto.ptr<f32, gm>, index -> !pto.ptr<f32, gm>
```

`%tail` points 16 `f32` elements, or 64 bytes, after `%base`.

---

## Unified Typed Memory Operations

`pto.load` and `pto.store` are the single typed-memory interface for scalar and
contiguous packed values. They execute through the scalar pipeline but are
execution-domain independent: they may appear in ordinary AICore code or in a
SIMT body, and their presence does not by itself select SIMT execution.

### `pto.load`

- **Purpose:** Read one scalar or contiguous packed value from a PTO pointer or
  memref.
- **Syntax:**

  ```mlir
  %value = pto.load %ptr[%offset] : Ptr, index -> T
  ```

- **Operands:** `%ptr` is `!pto.ptr<T, space>` or a memref with element type
  `T`. `%offset` is an element displacement (`index`, `i32` or `i64`) measured in
  elements of `T`, not
  bytes.
- **Result:** One value of type `T`, which must exactly match the pointer or
  memref element type.
- **Semantics:**

  ```text
  effective_address = ptr.address + offset * sizeof(T)
  value = memory[effective_address] as T
  ```

- **Constraints:** The op has no cache-control clauses. For SIMT GM access that
  requires `l1cache(...)` or `l2cache(...)`, use `pto.ldg`.

### `pto.store`

- **Purpose:** Write one scalar or contiguous packed value through a PTO
  pointer or memref.
- **Syntax:**

  ```mlir
  pto.store %value, %ptr[%offset] : Ptr, index, T
  ```

- **Operands:** `%value` has type `T`; `%ptr` is `!pto.ptr<T, space>` or a
  memref with element type `T`; `%offset` is an element displacement (`index`,
  `i32` or `i64`) measured
  in elements of `T`.
- **Results:** None.
- **Semantics:**

  ```text
  effective_address = ptr.address + offset * sizeof(T)
  memory[effective_address] = value as T
  ```

- **Constraints:** The value type must exactly match the pointer or memref
  element type. The op has no cache-control clauses. For SIMT GM access that
  requires `l1cache(...)` or `l2cache(...)`, use `pto.stg`.

Example:

```mlir
%c4 = arith.constant 4 : index
%value = pto.load %src[%c4] : !pto.ptr<f32, ub>, index -> f32
pto.store %value, %dst[%c4] : !pto.ptr<f32, ub>, index, f32
```

Both accesses select element 4, which is 16 bytes after the base address of an
`f32` pointer.

---

## AICore Scalar GM L1-Bypass Operations

`pto.ld_dev` and `pto.st_dev` are the ordinary AICore scalar GM access pair
for accesses that must bypass the local L1 data cache. They are not SIMT
operations and must not be substituted with `pto.ldg` or `pto.stg`, whose
execution scope and cache-control contract are different.

### Common Contract

- the pointer must be `!pto.ptr<T, gm>`;
- `T` must be one of `i8`, `i16`, `i32`, or `i64`;
- `%offset` is an element displacement (`index`, `i32` or `i64`) measured in
  elements of `T`;
- load result and store value types must exactly match `T`;
- no `l1cache` or `l2cache` policy attribute is accepted;
- the op must appear in an ordinary AICore entry function, outside both a
  `pto.simt_entry` function and `pto.section.simt`;
- `pto.ld_dev` is supported on A2/A3 and on A5 with CANN output version 9.0.0
  official or newer. `pto.st_dev` is A5-only with that same CANN profile.

Both operations are non-atomic. They do not imply synchronization, memory
ordering, cache invalidation, cache writeback, or an L2 cache policy. Programs
that combine these accesses with another cached path must provide any required
synchronization and cache maintenance separately. Cache behavior beyond the
local L1 data cache is target-defined.

### `pto.ld_dev`

- **Purpose:** Read one integer scalar from GM while bypassing the local L1
  data cache.
- **Syntax:**

  ```mlir
  %value = pto.ld_dev %ptr[%offset] : !pto.ptr<T, gm>, index -> T
  ```

- **Operands:** `%ptr` is `!pto.ptr<T, gm>` and `%offset` is an element offset
  of type `index`, `i32` or `i64`.
- **Result:** One value of type `T` containing exactly the bytes read from GM.
- **Attributes:** None.
- **Semantics:** Read `sizeof(T)` bytes from the selected GM element. No sign
  extension, zero extension, truncation, or numeric conversion is part of the
  observable operation semantics.

```text
address = ptr.address + offset * sizeof(T)
value = GM[address : address + sizeof(T)] as T
```

### `pto.st_dev`

- **Purpose:** Write one integer scalar to GM while bypassing the local L1 data
  cache.
- **Syntax:**

  ```mlir
  pto.st_dev %value, %ptr[%offset] : !pto.ptr<T, gm>, index, T
  ```

- **Operands:** `%value` has type `T`, `%ptr` is `!pto.ptr<T, gm>`, and
  `%offset` is an element offset of type `index`, `i32` or `i64`.
- **Results:** None.
- **Attributes:** None.
- **Semantics:** Write exactly `sizeof(T)` bytes from `%value` to the selected
  GM element.

```text
address = ptr.address + offset * sizeof(T)
GM[address : address + sizeof(T)] = value as bytes
```

### Nonzero-Offset Example

```mlir
%c3 = arith.constant 3 : index
%value = pto.ld_dev %src[%c3] : !pto.ptr<i32, gm>, index -> i32
pto.st_dev %value, %dst[%c3] : !pto.ptr<i32, gm>, index, i32
```

Both operations access element 3, which begins 12 bytes after the corresponding
`i32` base address. The load and store bypass the local L1 data cache; they do
not establish ordering with other memory operations.

---

## Choosing a Scalar Memory Operation

| Requirement | Operation family |
|-------------|------------------|
| General scalar or contiguous packed access | `pto.load`, `pto.store` |
| Ordinary AICore integer GM access that bypasses local L1 | `pto.ld_dev`, `pto.st_dev` |
| SIMT GM access with cache controls | `pto.ldg`, `pto.stg`; see [SIMT Ops](17-simt.md) |
