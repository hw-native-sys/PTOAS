# Four-arm full gate — verdict (measurement + attribution only; no commit)

Worktree : .work/upstream-port/workspaces/port-upgrade-recon @ HEAD 9e4e8b6ab (branch feature/vmi-layout-solver-upstream-b9da12032)
Build    : .work/upstream-port/builds/port-upgrade-recon (shared dir; each arm a full ninja rebuild of
           pto-test-opt + python/ptoas/mlir/_mlir_libs/libPTOASCompiler.so, frozen+hashed before its lit run)
Gate     : llvm-lit -j 8 lit/vmi_new (617 discovered), run from $BUILD/test
Patch    : ~/ptmp/fixA_ls2_attribution/candidate3b.patch (VMILayoutPropagation.cpp, +67)
Delete   : delete_total.diff (VMILayoutConflictSolver.cpp compareFrontierEntries, -5)

## 1. Four-arm numbers (discovered / passed / failed)
  Tn (baseline, total present, no patch) : 617 / 573 / 44
  TP (baseline + candidate3b)            : 617 / 573 / 44
  Dn (delete-total, no patch)            : 617 / 564 / 53
  DP (delete-total + candidate3b)        : 617 / 565 / 52

Per-arm libPTOASCompiler.so md5 reproduces the earlier fixA values exactly:
  Tn 1e43c859f13d5cc4d0beb96b37ab2b2a ; TP cc2d768426146a7fb4786c0219b31e10
  Dn c77029d67abb2cede3765933edc10a03 ; DP 82b991d93423fb8f00ebc1220b2697d9
(=> the previously reported "baseline+patch = 572/45 with new group_sparse/vcg failures" is refuted.)

## 2. Per-name set-diffs
  Tn -> TP : NEW=0  FIXED=0                         (patch is a strict no-op on the baseline)
  Dn -> DP : NEW=0  FIXED=1  vmi_to_vpto_reduce_addf_store.pto
  Tn -> Dn : NEW=13 FIXED=4  (13 = the old ledger)  fixed: compute_y1_to_fp8_fp16, group_store_dense_alias,
                                                        iota_group_subvl, vector_scalar_ops
  TP -> DP : NEW=12 FIXED=4  (same minus reduce_addf_store)

Per-test 4-arm pattern (Tn TP Dn DP, P=pass F=fail):
  PPFP (1) : vmi_to_vpto_reduce_addf_store.pto                 <- the ONLY patch-affected test
  PPFF (12): delete-total-only regressions (patch no-op)
  FFPP (4) : baseline failures fixed by delete-total
  FFFF (40): fail in all four arms = independent of both changes

## 3. Answers
- reduce_addf_store: PASS in DP, PASS in TP. On baseline Tn==TP (output sha identical); DP output sha
  equals Tn/TP exactly (assign 6f56ece95a332f37, lower a9d658b9670cf41d) => candidate3b byte-restores the
  baseline IR on the delete-total base.
- Patch-affected tests (by name): only vmi_to_vpto_reduce_addf_store.pto. Baseline no-op: yes (Tn<->TP 0/0).
- group_sparse_compare / vcg: PASS in Tn & TP, FAIL in Dn & DP -> consistent within each base, patch no-op
  (verified at byte level: T base Tn==TP, D base Dn==DP for emitted VPTO; FileCheck rc T=0/0 D=1/1).
  => They are NOT independent bugs; their lit failure is caused by delete-total. The prior fixA claim that
     they fail in all four arms is falsified.
- Bounding: neither vcg nor group_sparse_compare contains bf16/truncf (grep empty); the patch guard fires
  only on f32->bf16 saturate=SAT one-chunk narrowing, so it cannot reach them.

## 4. Dn failure attribution (53 total)
(i) patch-related (1): vmi_to_vpto_reduce_addf_store.pto
(ii) delete-total-only regressions (12, patch no-op):
     opt/blockquant_bf16_group4_scale_expand_vmi_opt.pto,
     vmi_group_sparse_compare.pto,
     vmi_layout_assignment_cmp_mask_granularity.pto,
     vmi_layout_assignment_dense_f16_f32_store.pto,
     vmi_layout_assignment_f8_compute_f8.pto,
     vmi_layout_assignment_fp8_ls4_to_contiguous.pto,
     vmi_layout_assignment_group_reduce_half_block.pto,
     vmi_layout_assignment_group_slot_load_dual_layout.pto,
     vmi_to_vpto_group_broadcast_slots1_four_block.pto,
     vmi_to_vpto_iota_group_deint_assign.pto,
     vmi_to_vpto_truncf_bf16x2_d2_dynamic_mask.pto,
     vmi_vcg_integer_native_layout.pto
(iii) independent of both changes (40, FFFF): see attribution_Dn.txt for the full list
     (e.g. vmi_bitcast_*, vmi_layout_assignment_broadcast_dense_group_users, vmi_to_vpto_call_boundary,
      vmi_ptoas_cli_integer_vneg_layout, vmi_explicit_integer_cast_reduction_paths, ...)

## 5. Final tree state (no commit)
  git status --porcelain: only "M lib/PTO/Transforms/VMI/VMILayoutConflictSolver.cpp" (5 deleted lines)
                          plus the pre-existing ".codex/CLAUDE.md" CRLF/eol noise (present before this session;
                          "git diff --ignore-cr-at-eol" leaves only the 5-line change). Patch reverted:
                          Propagation.cpp diff empty. HEAD 9e4e8b6ab, not committed.
  Build dir rebuilt to the Dn state (libPTOASCompiler.so md5 c77029d6...).

## Files
  logs/{Tn,TP,Dn,DP}.lit.log, logs/*.build.log
  fails_{Tn,TP,Dn,DP}.txt, setdiff_*.txt, attribution_Dn.txt, result.json,
  bin/{arm}.src.sha256, bin/{arm}.artifact.md5/.sha256, bin/{arm}.pto-test-opt, bin/{arm}.libPTOASCompiler.so
  extra/{arm}.vmi_{group_sparse_compare,vcg_integer_native_layout}.vpto, extra/radd/
