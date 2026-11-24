# Retire fixed selected-pattern ID assertions

The regression contract is the assigned layout and emitted instructions/dataflow,
not a particular spelling of `pto.vmipat.selected`. Remove positive and negative
FileCheck assertions naming a selected candidate; mixed checks retain their
operation, operands, attributes and types. Standalone ID checks are removed.
Remove Python assertions requiring a prescribed selected ID, including constant,
cast, interleave, iota, VMULL and memory drivers. No solver, cost or catalog
candidate changes are made by this cleanup.

ID-based catalog lookup used to obtain a reference graph, explicitly forced test
inputs, catalog integrity checks and checks for residual internal attributes are
separate mechanisms and remain. They do not require natural selection to choose
a prescribed ID.

Validation evidence: `.scratch/remove-id-checks/`.
- `focused.log`: five tests pass (memory alignment, default gate, residual default,
  cast candidate assignment and cast fact ownership).
- `aligned.log`: aligned group-store assignment/lowering test passes after removing
  its now-empty SELECT FileCheck invocation.
- `lit.log`: 147 affected tests launched; broader instruction/layout failures
  remain. This is not a claim that the full suite passes.
- Python sources compile; `git diff --check -- test/lit` passes.
