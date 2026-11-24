# VMI emission framework rework diagnosis

## Diagnosis

The four `VMIDerivation` kinds are a closed policy language. They are useful
for the first migrated rows, but they encode implementation families rather
than a composable data model: adding a new derivation shape requires a new
enum arm and evaluator code. The name lookup API also permits a caller to ask
for a policy unrelated to its rule, so the connection is convention rather
than a checked declaration.

The more immediate defect is split dispatch. Packed-view code reads
`unpackOp`/`wrapOp` from the derivation table, then checks for the literal
`pto.vbitcast` and directly emits a bitcast. The primitive registry already
owns emitted-op lookup and unsupported-op rejection, but this path bypassed it.
Consequently a data edit could appear accepted by the policy table while the
emitter still used a different operation.

## Target design

The migration target is a small declarative plan language with orthogonal
facts, operands, result slots, and primitive strategies. Derivations should
eventually become expression nodes (`lookup`, `select`, `template`, and
`op-reference`) rather than four semantic kinds. The interpreter remains the
only place that evaluates those nodes; unknown nodes and unsupported primitive
strategies fail explicitly. This preserves the current IR while making a new
row a data-only change when it reuses an existing primitive and expression.

The first implementation step keeps the existing table ABI and routes
packed-view operation references through the primitive registry. This is a
behavior-preserving seam: the current `pto.vbitcast` record resolves to the
same bitcast strategy, while a typo or unsupported operation now reports a
match failure instead of silently selecting a hand-written operation.

## Incremental plan and verification

1. **Registry seam (this batch).** Add a checked emitted-op lookup and use it
   for packed-view wrap/unpack. Build the affected native target, run the
   changed-code checker, and compare generated output and negative diagnostics.
2. **Expression nodes.** Add generated expression records beside the existing
   derivation records. Interpret old four-kind rows through compatibility
   lowering, then migrate one family at a time with byte-for-byte or SSA
   isomorphism checks.
3. **Unified primitive plans.** Represent packed-view steps as registry-backed
   plan nodes and remove direct operation construction after reconciliation
   proves identical results.
4. **Retire legacy dispatch.** Only after all migrated families have golden
   coverage and negative controls should `evalEmit` and its rule-id branches be
   deleted.

## Extension-cost measurement

For this batch, adding a new operation reference that reuses `Bitcast` costs
one data-row edit in the derivation table; no emitter branch changes. The
framework change is 12 added C++ lines in the registry and 24 changed lines at
three packed-view call sites. A genuinely new hardware construction strategy
still requires framework code (registry enum plus interpreter strategy), which
is the unavoidable semantic cost. A new same-shape rule remains a TD/table
edit; a new type whose storage/view relationship is not expressible by existing
`packedOf`/`elementOf` requires type semantic code and its focused tests.
