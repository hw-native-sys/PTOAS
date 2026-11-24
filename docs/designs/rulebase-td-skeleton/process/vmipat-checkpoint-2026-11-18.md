# VMIPAT checkpoint — 2026-11-18

User requested a local checkpoint before the next structural review. This saves
accumulated tracked source/doc/test changes and new source/doc/test files, excluding
scratch and build outputs. It is not a claim of complete migration or full-suite
validation. Prior HEAD: 6e290c62b.

Recent measured validation: catalog equivalence across 907,537 rows and eight gate
arrays; six catalog unit tests and seven fragment-pool tests; pto-test-opt and
PTOASPythonPackage build; five focused layout/lowering lit tests. See the migration
plan's typed catalog section and vmipat-compression-ab.md for limits and commands.
Uncompressed catalog linking fails with x86-64 relocation overflow; production
compression remains enabled. Full-tree diff check reports an existing extra blank
line at EOF in vmi_closure_batch5b_rejected_rows.pto. No full-suite result is claimed.

Generated indexes and per-root lazy loading are proposed, not implemented at this
checkpoint. Next review should prioritize catalog query ownership and indexes,
then repeated graph work, keeping pattern authoring unchanged.
