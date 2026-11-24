# VMIPAT candidate construction and output formats

## Decision

Keep the complete handwritten `VMIPATPattern` declaration and field documentation
in `include/PTO/Transforms/VMIPATPatterns.h`. C++ developers need a readable,
navigable consumer contract without generating files first. This is intentional,
not duplicate pattern authoring to remove. `CatalogRecord` and this declaration
must be updated together; generated named assignments catch missing members and
incompatible assignments, not all semantic or same-typed ordering mistakes.

Pattern authors continue to use `@pattern`. The generator now has explicit stages:

1. `build_record(rule, graph)` extracts matching conditions, costs and plain MLIR.
2. `binary_record(record, fragments)` pools raw zlib bytes and returns a binary row.
3. `cpp_fields(record, ...)` produces ordered C++ expressions, using base64 only
   for the C++ literal representation of compressed fragments.
4. `render_entry(...)` is a standalone convenience that always returns C++ text.

The `data_only` / `fields_only` switches are removed. Batch generation constructs
one record and explicitly selects its output preparation function. C++ field
substitutions use names (`costRoles`, `fragment`, `compressedFragment`, `id`),
then follow `FIELD_NAMES` order. Compression level, batch size, catalog format,
registration order and pattern definitions are unchanged. Binary fragment pools
no longer allocate unused C++ symbol names.

This change does not move the public structure into generated code, split the
large generator into modules, or add cross-batch compression caching. Those are
separate decisions; no cold-build performance improvement is claimed here.

## Validation

From the worktree:

```sh
python3 -m unittest discover -s tools/vmipat-gen -p 'test_fragment_pool.py'
python3 -m unittest discover -s tools/vmipat-gen -p 'test_catalog*.py'
python3 -m unittest discover -s tools/vmipat-gen -p 'test_module_state.py'
python3 -m unittest discover -s tools/vmipat-gen -p 'test_dense_splat_attribute.py'
```

Results: 8 + 7 + 4 + 6 = 25 tests passed. The new regression verifies that binary
storage preparation preserves all matching/cost fields and leaves the original
candidate unchanged. Existing tests check graph sharing, raw/base64 equivalence,
attribute conditions, module state, index ordering and timestamp preservation.

An independent comparison against the preserved pre-edit generator is in
`.scratch/vmipat-writers/compare.py`. It compares all 224 histogram candidates:
standalone C++ text, pooled C++ expressions, fragment/role/string pools, and every
binary record field are identical. Repeated with the real build ODS input:

```sh
VMIPAT_TEST_ODS_JSON=<build-recon>/vmipat/PTOOps.json python3 .scratch/vmipat-writers/compare.py
```

Result: PASS, 224 candidates. First attempting the old scratch ODS export
`vmipat-scratch/vmipat-ods-api.json` failed because it lacks `pto.dhistv2`;
the production build export above passed. This is serializer equivalence evidence,
not a full 907,537-row regeneration or native lowering test.

Scoped compliance checking of the three changed code files reported zero
findings; `git diff --check` passed. Scoped checking uses the checker's diff and
file-constraint functions to avoid the known unrelated escaping scratch symlink.
No native rebuild or new runtime performance measurement was performed.
