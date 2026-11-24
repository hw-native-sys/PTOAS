<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 完整矩阵分片验收

十五个矩阵各有64片记录，共960份矩阵分片记录；两个producer矩阵合用64个lit入口，因此共有896个分片lit入口，避免单体测试累积超时。普通lit调用无需额外环境变量；配置会生成本次运行ID。完整验收必须运行全部分片，再核对每个phase、精确规则ID和本次运行ID。单片成功、域计数相等或生成图成功都不能替代完整assignment/lowering执行。

以下命令从工作树根运行；`build_dir`和`llvm_bin`应指向该工作树对应的正式构建及LLVM19工具目录。先完成生成器、pto-test-opt及CLI实现库构建。不要在矩阵运行期间替换这些工具。

```bash
run_id=$(python3 -c 'import uuid; print(uuid.uuid4())')
run_root="$PWD/.scratch/matrix-validation-$run_id"
mkdir -p "$run_root"
export PTOAS_LIT_RUN_ID="$run_id"
export PTOAS_LIT_OUTPUT_ROOT="$run_root/lit"
"$llvm_bin/llvm-lit" -sv -j4 --timeout=1800 \
  --filter '\.shard-[0-9]+-of-064\.pto$' \
  "$build_dir/test/lit" > "$run_root/lit.log" 2>&1
lit_rc=$?
python3 test/lit/vmi_new/Inputs/aggregate_lit.py \
  --lit-output "$run_root/lit" --run-id "$run_id" \
  > "$run_root/aggregate.log" 2>&1
aggregate_rc=$?
printf 'lit=%s aggregate=%s\n' "$lit_rc" "$aggregate_rc"
test "$lit_rc" -eq 0 && test "$aggregate_rc" -eq 0
```

两项退出码都必须为0。`llvm-lit --output`是JSON报告文件参数，不是测试临时输出目录；此处使用`PTOAS_LIT_OUTPUT_ROOT`隔离输出。`%t/shard.json`记录每个独立测试，不能改为共享的`%T/shard.json`。

| 家族 | 完整域 | 每片必须执行的阶段 |
|---|---:|---|
| channel_split_matrix | 400 cells | split/merge各自snapshot和check |
| group_packed_store | 8352 rules | graphs、strict roots、default roots |
| group_store_exact_graphs | 22272 rules | 完整图与default roots |
| indexed_layouts_default | 15052 rules | assigned、default |
| reductions_graphs | 106695 rules | unassigned、default |
| zip_unzip_graphs | 19836 rules | assigned与lane校验 |
| ensure_layout_graphs | 53121 candidates | graph、semantics、physical |
| ensure_layout_strict_natural | 49075 signatures | 每个签名自然选择后assignment/lowering |
| ensure_layout_strict_forced | 49075 signatures | 展开签名的全部候选，合计53121个forced改写 |
| group_broadcast_load | 17952 candidates | strict/default roots及图语义 |
| group_broadcast_load_unassigned | 1632 signatures | 无布局输入assignment后校验所选图 |
| group_load_dense | 16320 signatures | semantics、physical、forced assignment/lowering、natural assignment/lowering、envelope |
| producer_rules | 60192 rules | strict：physical、direct、assigned、lowered |
| producer_unassigned | 910 signatures | unassigned：assignment、lowered（当前strict） |
| residual_mask_matrix | 23556 candidates / 47112 semantic cases | graph、strict、default；后两阶段均含direct lowering及assignment→lowering |

manifest在`test/lit/vmi_new/manifests/`，helper在`Inputs/`。域变更须从当前pattern重建manifest和分片CHECK，并核对新增/删除的合法签名；禁止仅修改数字。汇总器拒绝缺片、重复片、不同域指纹、缺phase、失败phase和旧运行ID。`vmi_vmipat_matrix_shard_controls.pto`保留这些工具的正负回归。

截至native934，十二矩阵已集成，但完整验收尚未完成。native923运行前十一矩阵704片，使用当时保存的十一份manifest快照聚合；native930另跑residual_mask_matrix完整64片，须指定该family聚合，不得要求旧批次补交后来新增的矩阵。两批都须lit和aggregate退出码为0，才能汇总其覆盖。residual单体测试已在超时终态后移除，各阶段由64片完整接替。

ensure-layout的graph和signature域必须分别验收，不能把forced签名数当作候选数；broadcast的无布局签名保留全部布局候选供自然选择。新增五矩阵负控位于`vmi_vmipat_extra_matrix_shard_negative.pto`；residual阶段降级、strict/default混淆及旧run负控位于`vmi_vmipat_residual_mask_shard_controls.pto`。阶段合同由公共`matrix_shard.FAMILY_PHASES`固定，不允许manifest自行减少要求。

native935合入第十三个group_load_dense矩阵，21项协议测试通过，正式shard0于133.35秒通过；native936以独立run-id运行其64片，终态后单family聚合。native937合入两个producer矩阵，native938另跑合并64入口，按两个family分别聚合；当前只证明strict阶段，default全域仍须独立证据。不能将矩阵汇总通过称作全部VMI迁移完成。
