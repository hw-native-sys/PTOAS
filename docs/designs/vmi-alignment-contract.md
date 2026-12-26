# Value-attached divisibility and alignment contract

Status: implemented (issue #1750).  Applies to the shared PTO address analysis
(`lib/PTO/Analysis/PTOAddressAnalysis.cpp`) and to every lowering that asks it
whether a memory operation is aligned - masked loads/stores, lane-strided
stores, and the layout planner.

This document replaces the earlier "VMI pointer alignment contract", whose
analysis answered "aligned" for **any** block argument, at whatever boundary a
consumer asked for.  That rule is gone.  There is now exactly one channel, it
is attached to the *value*, and it is the new op `pto.assume_divisible`.

## 1. The model: one channel, attached to the value

The fact is "this value is a multiple of N".  It is stated by one op:

    pto.assume_divisible %v, N

* `%v` is a `!pto.ptr<element, space>`, a memref, or an integer address
  value (a signless integer, or `index`).  The op accepts all forms because the
  fact is the same fact:
  * on a pointer or a memref, the run-time **base address in bytes** is a
    multiple of `N`, which is exactly `N`-byte alignment;
  * on an integer address value, the integer is a multiple of `N`, which is
    what an address stored in an integer needs.  The name deliberately says
    "divisible" rather than "aligned": an integer is not aligned, its value is
    divisible.
* `N` is a strictly positive `i64` attribute (`I64Attr`).  Zero, negatives and
  non-integer attributes are rejected by the verifier.
* The op is `Pure`, has `SameOperandsAndResultType`, and returns its operand
  unchanged.  It is a **no-op**: it never converts, moves, aliases or copies
  anything.  A wrong assertion is undefined behaviour, exactly like an
  alignment fact on `llvm.assume`.
* There is **no function-argument attribute** and **no implicit ABI bound**.
  The runtime guarantees nothing about a kernel buffer, so an entry-block
  argument is unknown unless an `assume_divisible` states a fact (confirmed by
  the owner).  A nested-region block argument (loop iter_arg, `scf.if`/`cf.br`
  value) is a value computed inside the function and stays unknown too.
* `pto.castptr` carries no alignment fact and has no `alignment=` keyword (see
  Section 4).

A memref operand is the same fact about the descriptor's base address.  It is
accepted so that a statically shaped memref argument - whose lowering path needs
the base fact but whose descriptor carries the source shape - can state it on
the value; the old analysis inferred that fact implicitly, and the new model
requires it explicitly.

Why value-attached instead of an argument attribute:

* the same fact must survive `pto.castptr`, `pto.addptr`, integer arithmetic
  and `arith.select`; a value channel lets the analysis walk the operand graph;
* a producer may learn the fact *after* the value exists (for example when an
  `i64` address is materialized in the middle of the kernel), and a value op can
  be inserted at any point, whereas an argument attribute can only describe
  entry arguments;
* it matches the industry model (Section 5).

### 1.1 Where the op is erased

Because the op is a no-op, it must not reach emission.  It survives exactly as
long as an analysis consumer can use it and is then erased by
`-pto-erase-assume-divisible` (`PTOEraseAssumeDivisible`, see
`lib/PTO/Transforms/Passes/PTOEraseAssumeDivisible.cpp`), which replaces every
result with its operand:

* VPTO backend: after `vmi-to-vpto`, which is the last consumer of the
  alignment facts (`VPTOStatefulStreamFusion` still calls
  `getKnownAddressDifferenceBytes`, which is harmless and needs no fact);
* EmitC backend: in the shared main lowering tail, on the EmitC path only,
  after the shared lowering and before the final canonicalization and the
  EmitC conversion (the EmitC path has no alignment consumer).

No residual `pto.assume_divisible` appears in the emitted VPTO or EmitC output.

## 2. What the analysis models

The analysis tracks, per SSA value, the **known remainder** of the value
modulo a requested byte boundary: a value is "aligned to N" exactly when its
remainder modulo N is zero.  Facts are combined along these rules:

* constants and the remainder of the `scf.for` induction variable (only when
  its step is a multiple of the modulus);
* arithmetic (`addi`/`subi`/`muli`) only for a positive power-of-two modulus
  that divides the value width's wrap modulus, and casts (`index_cast`,
  `index_castui`, `extsi`, `extui`, `arith.trunci`, single-input/output
  `unrealized_conversion_cast`) only when both the source and destination
  widths cover the low bits the requested power-of-two boundary needs;
* constants answer any positive modulus; a non-positive modulus is rejected as
  unknown rather than reported as a proven remainder;
* an **index** `arith.select` takes the **join** of its arms: a remainder is
  propagated only when both arms are known and equal; an unknown arm or a
  disagreement stays unknown (issue #1750);
* `pto.assume_divisible` (Section 3);
* `pto.castptr` forwards the remainder of its input - pointer, memref or
  integer address;
* `pto.addptr` folds its base remainder with the scaled element offset;
* anything else is unknown.

The join is implemented only for index remainders.  The following facts are
**not** joined yet and stay unknown:

* an `arith.select` between two pointer values, even when both arms are
  proven equally aligned;
* an `scf.if` whose results merge values from two branches;
* `scf.for` pointer `iter_args` (no recurrence tracking).

These are future work.  Unknown is the default and always a legal answer: a
consumer that needs a proof must fail loudly or take a slower path, never
assume.

## 3. How the fact propagates

`getKnownIndexRemainder` (integer form) and `getKnownPointerRemainder`
(pointer form) see through `pto.assume_divisible`:

1. if the declared divisor is a multiple of the requested boundary, the
   remainder is **0** (concrete);
2. otherwise the assertion proves nothing stronger than the value itself, so
   the query **falls through to the operand** - the assertion never changes the
   value, so whatever the operand proves stays valid.

For example, with a 32-byte destination boundary:

    %d = pto.assume_divisible %addr, 32 : i64   // 32 % 32 == 0 -> remainder 0
    %p = pto.assume_divisible %dst, 32 : !pto.ptr<f32, ub>

lowers a masked store to `pto.vsts`, while

    %d = pto.assume_divisible %addr, 4 : i64    // 4 % 32 != 0 -> ask %addr

proves nothing for the 32-byte boundary: if `%addr` is an unknown function
argument, a masked store with an arbitrary predicate is still rejected with the
alignment diagnostic, while a compile-time `create_mask` prefix lowers through
the unaligned store stream (its low `k` lanes are exactly the semantic footprint,
so the stream form cannot write outside it).  A truthful 4-byte assertion is
legal but weak.

## 4. What was removed

* The old pointer rule `getKnownPointerRemainder` returned remainder **0 for
  any block argument**, at every requested boundary.  It was a single
  unbounded rule: it did not distinguish an entry-block argument from a
  nested-region one, and it carried no number at all (there was no 256-byte
  bound, or any other bound, in the code).  It was unsound because the runtime
  guarantees nothing about a kernel buffer.  In its place, a pointer or scalar
  block argument has **no** alignment fact unless the IR states one with
  `pto.assume_divisible`; entry-block and nested-region arguments are treated
  identically, and there is no compatibility read path for the old rule.
* `pto.castptr` already forwarded the remainder of all three input kinds -
  pointer, memref and integer address - before this change, so the castptr
  rule itself is not the delta.  What this change adds is (a) the
  `pto.assume_divisible` branch that every rule, including castptr's input,
  now consults, and (b) the removal of the implicit block-argument ABI
  alignment rule on the memref path: a memref argument's base address is no
  longer assumed aligned, so a memref fact must now be stated explicitly with
  `pto.assume_divisible` on the memref value.  `pto.castptr` remains an
  address-preserving cast: it inherits a fact from its input value and never
  states one itself.
* Memref arguments stay supported, but only through an explicit
  `pto.assume_divisible` on the memref value: the descriptor's base address is
  the value the fact is about, and the fact is no longer inferred.

## 5. Industry comparison

* **LLVM** states the fact on the value: `align` parameter/return/global
  attributes, and `llvm.assume` for facts the IR cannot express in a type
  (with the well-known `!range`/`nonnull` style operand facts; alignment of a
  pointer value is an attribute of that pointer value).  The contract is the
  same as here: a false assumption is undefined behaviour, and the compiler
  proves only what the declared bound implies.
* **MLIR** `memref.assume_alignment` attaches an alignment fact to a memref SSA
  value.  It is a value op, returns nothing new, and is a no-op for lowering -
  the direct analogue of `pto.assume_divisible` on a pointer.
* **Triton** `tt.divisibility` is computed by the front end from the actual
  pointer values it receives and attached during compilation (see Section 6);
  the user provides nothing.  That is the launcher-specialization model this
  contract adopts, with an explicit op as the escape hatch.
* The one deliberate difference from Triton is where the fact lives in the IR:
  we attach it to a value, not to a function argument, so it can be inserted
  after a cast and survives SSA rewrites.

## 6. Launcher-established facts (implemented)

The launcher *knows* the alignment: it is the one holding the buffers.  The
implemented model is:

1. the **launch** observes the concrete arguments it is given.  It reads the
   byte address of each device parameter (the same handle it marshals) and
   tests `address % 32 == 0` against the one fixed modulus;
2. the observation is the specialization key:
   `specialization_key(kernel_identity, constexpr_bindings, alignment_facts)`
   adds the tuple of satisfied address parameters, so a per-kernel compile cache
   holds one variant per observed combination;
3. the tracing runtime inserts a **constant** `pto.assume_divisible` at the
   entry block for every parameter whose address is a multiple of 32.  It is
   inserted for the entry argument the trace used as an address, so an `i64`
   length, a `pto.addptr` element offset, and an unused pointer parameter never
   receive one.  A parameter is an address parameter only when the trace used it
   directly as one (`pto.castptr` operand 0 or an `pto.addptr` base);
   an address merged through `arith.select` or arithmetic gets no automatic
   fact and must state `pto.assume_divisible` explicitly.

The user writes nothing.  `kernel[grid, stream](*args)` is authoritative: it
takes one `LaunchArgumentSnapshot` of the values and uses that same read for
variant selection, the bound-handle re-check, and the native ABI pointers, so a
`data_ptr()` that changes between calls cannot verify one address and pass
another.  `compile(launch_args=(...))` and `warmup(...)` only warm the cache -
they go through the same compile entry, so getting them wrong costs compilation
time, never correctness.  A `compiled[grid, stream]` handle is bound to one
combination and re-checks its arguments with one modulo before running.

Growth is bounded.  Only used address parameters can key a combination
(`2**U`, not `2**P`), and a per-kernel cap on fact-carrying variants (default
32, `PTODSL_MAX_ALIGNMENT_VARIANTS`) warns once and falls back to the plain
artifact, which is always correct.  `PTODSL_SPEC_LIMIT_STRICT=1` makes overflow
an error for CI, `PTODSL_DISABLE_ALIGNMENT_SPECIALIZATION=1` forces every
launch plain, and `PTODSL_SPEC_LOG=1` plus `specialization_stats()` make the
variant set observable.

### 6.1 Patch points

* `ptodsl/ptodsl/_jit.py` `_KernelLaunchSite.__call__`: takes one
  `snapshot_launch_arguments(...)`, calls
  `KernelCompiler.compile_for_snapshot(snapshot)` on every launch, binds the
  selected variant before running it, and hands the same snapshot to
  `LaunchHandle.launch(snapshot)`.  `KernelHandle.compile(launch_args=...)`
  and `KernelHandle.warmup(...)` go through `compile_for_launch`, which takes
  its own single snapshot.
* `ptodsl/ptodsl/_kernel_compilation.py` `compile_for_snapshot`: reads the
  snapshot's satisfaction, applies `do_not_specialize_on_alignment`, and keys
  the cache with `KernelSignature.specialization_key(kernel_identity,
  constexpr_bindings, alignment_facts)`.  It also enforces the per-kernel
  variant cap and serves the plain artifact on overflow.
* `ptodsl/ptodsl/_runtime/launch.py` `snapshot_launch_arguments`: the single
  read of the launch values; `LaunchArgumentSnapshot` carries both the
  per-parameter satisfaction and the marshaled ABI values.
* `ptodsl/ptodsl/_tracing/runtime.py` `SignatureTracingRuntime.emit_alignment_facts`:
  after `self.bind_entry_arguments(entry.arguments)`, inserts
  `pto.assume_divisible` at the entry block for the satisfied address
  parameters; `_address_parameters` accepts only entry arguments the trace used
  directly as an address, so the mapping is parameter name -> observed fact for
  used addresses only.

For the C++ host flow (`test/vpto/scripts/run_host_vpto_validation.sh`, which
builds a case's `main.cpp`/`launch.cpp` and owns the allocations), the alignment
is a property of the allocation call (`aclrtMalloc` / `aclrtMallocAlign`) and is
therefore a compile-time constant of the harness: the case generator can write
the constant `pto.assume_divisible` into `kernel.pto` (on the argument or right
after the `castptr`) without any runtime probing.

The explicit `pto.assume_divisible` surface remains the escape hatch for values
the launcher does not cover.

## 7. Policy

1. **No unbounded assumptions.**  An implicit fact is never invented.  A
   function argument, a nested-region block argument and any value without a
   stated `assume_divisible` are unknown; a request stays unknown until a fact
   proves it.
2. **No heuristic guessing.**  The analysis never assumes an alignment for a
   value whose producer did not state one.
3. **No silent degradation for masked stores.**  An arbitrary-predicate store
   whose footprint cannot be expressed exactly (no alignment proof) is
   **rejected** with a precise diagnostic.  The target's unaligned store form
   covers *prefix* predicates only: a compile-time `create_mask` prefix writes
   lanes `[0, k)` contiguously, which is exactly the semantic footprint, so it
   lowers through `vstus`; any other predicate still has no exact unaligned form
   and stays rejected.  A scatter fallback exists as a possible future option but
   is deliberately not the default.
4. **Whoever knows the fact provides it**: the launcher for kernel buffers (via
   the specialization above), the front end for what it derives from
   tensor/allocator metadata, and the programmer - explicitly - for anything
   else.

## 8. Future work

* `alignment=` on allocation (`pto.alloc_buffer` / `pto.alloc_tile`) plus
  automatic derivation from tensor/allocator metadata, so the front end can
  state the fact from the allocation site instead of asking the programmer.
* Automatic front-end derivation from shapes/strides (a contiguous aligned
  allocation implies a multiple of the element size and the row stride).
* The analysis join for pointer selects and `scf.if` results, and recurrence
  tracking for loop-carried pointers (Section 2).

## 9. References

* `lib/PTO/Analysis/PTOAddressAnalysis.cpp` - the remainder analysis.
* `lib/PTO/IR/PTOCore/PTOPointerAndStructVerification.cpp` -
  `AssumeDivisibleOp::verify`.
* `lib/PTO/Transforms/Passes/PTOEraseAssumeDivisible.cpp` - the erasure point.
* `test/lit/pto/assume_divisible_verify.pto` - verifier coverage.
* `test/lit/pto/assume_divisible_print_roundtrip.pto` - printer round-trip.
* `test/lit/pto/castptr_verify.pto` - the retired `pto.alignment` spelling is
  rejected.
* `test/lit/vmi_new/vmi_to_vpto_masked_store_select_alignment.pto` and
  `test/lit/vmi_new/vmi_to_vpto_masked_store_select_alignment_invalid.pto` -
  the issue #1750 shape (integer and pointer forms), the `arith.select` proof
  and its conservative counterparts.
* Issue #1750.
