# ADR for prepared vector functions and single-core buffer plans

**Status** Proposed. Related work includes [#1753](https://github.com/hw-native-sys/PTOAS/issues/1753),
[#1676](https://github.com/hw-native-sys/PTOAS/pull/1676) and
[TileSim #177](https://github.com/tilesim/tilesim/pull/177).

## Problem

A row of a Softmax tile can be accessed through several UB pointers. A producer
can store the final row sum through one pointer while a consumer loads the
denominator through another. Loop fusion must see the common storage root.
Otherwise the division can run before the final store.

CV scheduling also needs a stable vector program while the outer schedule and
buffer lifetimes are still open. Assigning physical addresses at this point
would bind the program to a single candidate. A row view describes an existing
allocation and must keep its offset and ownership across this boundary.

## Decision

Use two explicit entry points. Both use the existing memory planner and
synchronization passes. The ordinary driver does not run a search or invoke a
model. The low-level dependency fix and exact A5 pointer tracing also apply
when compiling ordinary input.

* For a static A5 CV program, outline the vector regions, lower their bodies
  through the current VPTO path and retain symbolic outer allocations. Derive
  read and write effects from the lowered bodies. A borrowed row is a view,
  and its backing storage stays in the caller.
* Let an external process evaluate the structured program and logical
  candidates. Freeze the selection before generating the selected product.
  Each step issues the prefix for iteration `t` before the suffix for
  `t - min(P, N)` when the respective iterations are in range. Preload is an
  iteration distance. It does not specify the number of physical slots.
* Validate the checkpoint, target, CANN version, candidate and slot choices.
  Apply the schedule, run PlanMemory and InsertSync, then partition the pair
  for emission. The compiler reports the planned IR and product digest from
  this invocation. Final VPTO is present when the backend ran.
* For a pure Cube or Vector loop, consume an explicit per-iteration slot
  sequence. Check the count and every index before narrowing. This mode
  preserves iteration order and requires the caller to establish independent
  iterations and disjoint GM arguments. It cannot be combined with CV mode.

The driver preserves normal vecscope memory barriers. An A5 UB pointer
converted directly to i64 and back to the same type retains its root and
offset. Modified or unknown addresses keep conservative handling. A
per-call outer pipe drain and an intra-VF memory barrier serve different
purposes. Disabling one never supplies evidence for removing the other.

## Reproduce without a device

Use the built Python package and its matching `ptoas` executable. Run from
the repository root. The following fixture contains a static CV graph.

```bash
work=$(mktemp -d)
flags=(--pto-arch=a5 --pto-level=level2 --pto-backend=vpto --enable-op-fusion
       --cann-output-version=9.2.0 --vpto-scheduler=off)
ptoas test/lit/vpto/cv_vf_completion_policy.pto "${flags[@]}" \
  --cv-prepare-vf --emit-pto-ir -o "$work/prepared.pto"
ptoas "$work/prepared.pto" "${flags[@]}" --cv-apply-vf \
  --enable-insert-sync --enable-vecscope-mem-bar --emit-vpto \
  --cv-feedback="$work/feedback.json" -o "$work/candidate.pto"
ptoas costmodel vf capabilities
```

The model-first CLI takes a prepared-compatible source, bindings, a target
profile and model configuration. Both command files are JSON arrays of
arguments for trusted external programs. The adapter supplies its own
dependencies, hardware model, VF worker and final evaluator.

```bash
ptoas costmodel vf optimize source.pto bindings.json target.json model.json \
  "$work/run" --compiler "$(command -v ptoas)" --preloads 0 1 2 3 \
  --model-command propose.json --final-command evaluate.json --emit llvm
```

For a pure Vector example, run the first command, pass the request to the
single-core adapter, then use its matching `pto.single_core.plan.v1` response.

```bash
ptoas single-core prepare test/lit/pto/Inputs/single_core_softmax.pto \
  "$work/request.json" --independent-iterations
# Supply the adapter response as plan.json.
ptoas single-core annotate "$work/request.json" plan.json "$work/annotated.pto"
ptoas "$work/annotated.pto" "${flags[@]}" --apply-single-core-pipeline \
  --enable-insert-sync --emit-vpto -o "$work/softmax.pto"
```

## Limits and validation

The scope is bounded static loops up to 256 iterations. The paired path
uses A5 level 2 VPTO. No general recurrence, arbitrary alias analysis or
automatic deployment is implied. Keep unsupported operations visible. If a
final evaluator cannot model an inserted `pto.mem_bar`, retain the product
and diagnostics and leave the final timing unknown.

Run the lit tests under `test/lit/pto`, `test/lit/vpto` and
`test/lit/tile_fusion` for CV graphs, single-core slots, row views,
reduction ordering and memory barriers. The Python contract tests live in
`ptodsl/tests`. The compiler feedback starts at `evidence_incomplete`.
Review asynchronous completion and paired FIFO progress separately. Compare
device results with an independent golden before collecting timing data.
