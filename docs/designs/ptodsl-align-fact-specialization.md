# Launch-time alignment facts for PTODSL

## Status

Implemented in this change. The IR contract it builds on - `pto.assume_divisible` -
is part of the same change: a value-attached, `Pure` op that states "this value
is a multiple of N" (for an address: N-byte alignment). The address analysis
uses it only when N divides the boundary an access needs, and otherwise falls
through to the operand. A false assertion is undefined behaviour, like
`llvm.assume`.

This document describes how the fact is produced **automatically**, so a kernel
author writes nothing about alignment.

## Motivation

`pto.assume_divisible` is the right IR contract but the wrong user interface: a
kernel author usually cannot know the alignment of the buffer they will be handed,
and the code that does know is the caller.

Every system that gets this right establishes the fact at the boundary: CUDA
documents an allocator guarantee, Triton specializes on `data_ptr % 16`, XLA keeps
an alignment per kernel argument, TVM puts it on the Buffer. Our platform
guarantees nothing (the runtime can pass any address), so the only sound source is
the value the caller actually passes at launch.

## Design

### 1. One fixed modulus

The fact is stated at one fixed modulus M, currently **32** (the masked-store
boundary: the generated VMIPAT `AlignedAddress` constraint, authored in
`tools/vmipat-gen/definitions/patterns/memory/memory_basic.py` and reported as `operands 0,1: 32-byte address alignment required`). We
do not derive M from the kernel's accesses and we do not use a ladder of classes:
Triton uses one threshold (16), XLA uses two constants (16 for host-provided
arguments, 256 for XLA-owned buffers). M can be raised later if a lowering needs
more; accesses that need more than M simply stay conservative.

### 2. The fact comes from the launch arguments

For every device parameter the caller passes, the launcher reads the address
(`data_ptr()`, a `ctypes.c_void_p`, or the integer itself when the argument is an
i64 address) and checks `address % M == 0`. Satisfied parameters get the fact;
the rest do not:

```mlir
func.func @k(%dst: i64, %src: i64) {
  %d = pto.assume_divisible %dst, 32 : i64    // dst was observed 32-aligned
  %s_ = pto.castptr %src : i64 -> !pto.ptr<f32, ub>   // src was not; no fact
  ...
}
```

Per-parameter, so a mixed launch keeps the fast path for the parameters that
qualify. The observation reads exactly the handle the launcher marshals, so a
warm-up cannot observe a different number from the one the launch passes. One
launch takes **one** such read (a `LaunchArgumentSnapshot`): the same observed
address selects the variant, is re-checked by a bound handle, and is what the
native ABI call receives. A wrapper whose `data_ptr()` changes between calls can
therefore never verify one address and pass another (the vLLM #52413 failure
mode, where a race loser ran an aligned binary on unaligned data).

An observed value of 0 is **unknown**, not maximally aligned. PyTorch returns 0
for empty and meta tensors, FakeTensor returns it with a warning, and lazy
wrappers may raise instead; because `0 % M == 0` it would otherwise select the
aligned variant for a buffer that has no device address at all. Only a positive
integer address can satisfy the modulus; a non-integer or raising `data_ptr()`
states no fact and keeps the conservative path.

### 2.1 The boundary of automatic injection

Automatic injection only sees **direct** uses. A parameter is an address
parameter when the traced body feeds it to `pto.castptr` (operand 0) or uses it
as the base of `pto.addptr` (operand 0). That rule is deliberately syntactic:

- a pointer or memref parameter that the body never uses as an address is not an
  address parameter, so it carries no fact and does not key a combination;
- an address that reaches the memory operation through `arith.select`,
  arithmetic, or another value merge gets **no** automatic fact, even when every
  operand is aligned (the analysis joins index selects but not pointer selects;
  see `vmi-alignment-contract.md`);
- an `i64` that only reaches an `addptr` element offset is a length, not an
  address.

This is acceptable because the IR contract is explicit: a kernel that needs a
fact the launcher cannot infer writes `pto.assume_divisible` itself. The
automatic path covers the common case; backtracking through selects and
arithmetic is future work, not a silent capability.

### 3. Compilation is driven by the launch; `compile` only warms up

Two entry points, one rule: the **launch** decides which variant runs.

```python
# optional: pre-compile the variant for this combination of buffers
kernel.compile(launch_args=(dst_t, src_t, 1000))
kernel.warmup(launch_args=(...))          # alias

# the launch: always re-derives the combination from the arguments
kernel[grid, stream](dst_t, src_t, 1000)
```

- `compile(launch_args=...)` is a **warm-up only**: it fills the cache, it does not
  take part in the run-time decision, and getting it wrong (or skipping it) cannot
  change correctness - only whether the first launch stalls on compilation.
- `kernel[grid, stream](*args)` is the authoritative path:
  `_KernelLaunchSite.__call__` takes one `LaunchArgumentSnapshot` of these
  arguments, calls `KernelCompiler.compile_for_snapshot` to select (or compile)
  the matching variant, and then passes the same snapshot to the native call.
- `compile(launch_args=...)` snapshots its values once through
  `compile_for_launch`; a warm-up can therefore never build a variant the launch
  cannot run.
- `compiled[grid, stream](*args)` executes a handle bound to one combination; it
  snapshots the arguments once, re-checks them against that combination with one
  modulo, and passes the same pointers, raising if a fact the handle carries no
  longer holds.

### 4. Caching and bounded growth

The cache key gains the combination: `(kernel, constexpr, alignment_facts)`,
where `alignment_facts` is the tuple of satisfied address parameters.

- Only parameters the trace used as an address can key a combination. With
  `U` such parameters out of `P` pointer parameters, the worst case is `2**U`,
  not `2**P`: an unused pointer parameter costs nothing, however its buffer moves.
- A repeated combination hits the cache and does not recompile; a new
  combination compiles once.
- A **per-kernel cap** on fact-carrying variants (default 32,
  `PTODSL_MAX_ALIGNMENT_VARIANTS`) bounds the count. The plain (no-fact)
  artifact is pinned, always correct, and does not consume the cap. On the
  `(N+1)`-th requested variant the kernel warns **once**, and every later new
  combination is served the plain artifact; a launch never errors by default.
- `PTODSL_SPEC_LIMIT_STRICT=1` turns that overflow into an error, mirroring
  torch's `fail_on_recompile_limit_hit`, so a specialization regression fails a
  test instead of silently degrading production.
- `PTODSL_DISABLE_ALIGNMENT_SPECIALIZATION=1` is a global kill switch: every
  launch uses the plain variant and one warning is emitted per kernel.
- `do_not_specialize_on_alignment` (per parameter) removes a parameter from the
  key and from the IR facts. vLLM hit a recompilation storm from specializing a
  scalar and measured 10.60 -> 13.46 req/s when it was disabled.
- `PTODSL_SPEC_LOG=1` logs one line per newly built variant: facts, trigger
  (`first-launch` / `new-combination` / `cap-overflow` / `disabled`), running
  variant counts, and build time.
- `kernel.specialization_stats()` exposes per-kernel variant counts, hits,
  misses, cap hits and evictions next to `cached_specializations()`.

No artifact is evicted by the count-cap policy. A process-wide artifact-store
byte budget with LRU eviction (JAX style, pinning each kernel's plain artifact
and its most recently used variant) is a documented follow-up rather than part
of this change: the persistent on-disk cache is off by default and the count cap
already bounds the expensive unit, compile time. `specialization_stats()`
therefore reports `evictions: 0` until that store exists.

### 5. Failure is loud

If a combination cannot be compiled because an access requires a proof that the
observed addresses do not provide, the native build fails and the launch reports
the compiler diagnostic together with the parameters that were too weak
("this kernel needs a 32-byte-aligned buffer"). There is no silent degradation to
a wrong lowering.

## Invariants

- **I1 Soundness**: every alignment fact in the IR is either stated explicitly
  (`pto.assume_divisible`) or proven inside the IR. No implicit rule comes back -
  the unbounded "any block argument -> remainder 0" rule was exactly such a claim
  and was removed.
- **I2 Completeness**: a kernel that can compile without facts keeps a plain
  variant and runs slowly on weaker buffers; a kernel that cannot reports the
  requirement instead of miscompiling.
- **I3 Economy**: one fixed modulus, one artifact per distinct combination of
  *used* address parameters, a bounded variant count (default cap 32 with a
  warn-once fallback to the always-correct plain artifact), and a per-parameter
  opt-out.

## Where the code changes

| Step | File | Change |
|---|---|---|
| observe the address | `ptodsl/_runtime/launch.py`, `ptodsl/_host_tensors.py` | `snapshot_launch_arguments()` reads each `data_ptr()` / `ctypes.c_void_p` / integer **once**, marshals the final ABI values from that read, and tests `% M` |
| launch decides the combination | `ptodsl/_jit.py` | `_KernelLaunchSite.__call__` snapshots once and calls `compile_for_snapshot(snapshot)` on every launch; the same snapshot is passed to the native call |
| observe which parameters are addresses | `ptodsl/_tracing/runtime.py` | `_address_parameters` accepts only parameters the trace used directly as an address (`castptr` operand 0 or `addptr` base); an unused pointer, an `i64` length and an `addptr` offset are excluded |
| bound growth | `ptodsl/_kernel_compilation.py` | per-kernel fact-variant cap, warn-once plain fallback, strict/disable env knobs, spec log and `specialization_stats()` |
| key | `ptodsl/_kernel_signature.py`, `ptodsl/_kernel_compilation.py` | `specialization_key(..., alignment_facts)` adds the per-parameter satisfaction tuple |
| emit the fact | `ptodsl/_tracing/runtime.py` | `emit_alignment_facts` inserts `pto.assume_divisible` at the entry block for each satisfied device parameter and rewires its uses |
| warm-up | `ptodsl/_jit.py` | `compile(launch_args=(...))` / `warmup(...)` |
| opt-out | `ptodsl/_jit.py` | `do_not_specialize_on_alignment` |

## What the author writes

Nothing. Existing kernels keep working: a kernel whose buffers happen to be
aligned gets the fact automatically; one whose buffers are weaker takes the
conservative path. A store that needs a proof and does not get one fails with the
diagnostic above, unless its predicate is a compile-time prefix: those have an
exact unaligned form and lower through the unaligned store stream instead.

## Test plan

1. All parameters aligned: every device parameter gets a fact, a masked store
   lowers to `pto.vsts`.
2. Mixed (one aligned, one not): only the aligned parameter gets a fact; its access
   uses the fast path, the other stays conservative.
3. None aligned: plain variant (slow) or a clear error - never `vsts`.
4. Cache: same combination reuses, a new one compiles once, each distinct
   combination costs one artifact, and only *used* address parameters can
   multiply the count (`2**U`).
5. An `i64` used only as a length, an `i64` used only as an `addptr` offset, and
   an unused pointer parameter get no fact and no combination; the pointer used
   as the `addptr` base does.
6. `compile(launch_args=...)` before a launch makes the launch hit the cache.
7. One address snapshot per launch: a `data_ptr()` that returns `0x1000` on the
   first read and `0x1008` afterwards is read once; the aligned variant is keyed
   and the native call receives `0x1000`. A `data_ptr()` of 0 (empty/meta
   tensor) is unknown: it states no fact, keeps the plain variant, and is still
   read once; a raising or non-integer `data_ptr()` states no address either.
8. Cap: with the cap at 1, the second new combination warns once and runs the
   plain artifact; the strict knob turns the same event into an error, and the
   disable knob keeps every launch plain with one warning.

## Open points

- Whether M should follow the accesses (a kernel that only needs 16 should not
  require 32) - deliberately deferred; the fixed value is simpler and matches the
  industry.
- Offset views: if the runtime ever hands an address that is not the base
  allocation's, the observation must use the effective address.
- `@pto.jit(entry=False)` callees and callee parameters are out of scope for the
  first version.
- Process-wide artifact-store byte budget with LRU eviction (pinning each
  kernel's plain artifact and its most recently used variant). The count cap is
  implemented; the byte budget is follow-up work because the on-disk cache is
  off by default and no artifact is evicted today.
- Automatic injection through pointer `arith.select` and pointer arithmetic.
  Today only direct `castptr`/`addptr` uses are recognized; a kernel that needs
  a fact for a merged address writes `pto.assume_divisible`.
