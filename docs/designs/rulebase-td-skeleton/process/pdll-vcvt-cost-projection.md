<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# 从 PDLL 物理图投影 vcvt 成本

> 状态：设计及独立语法试验。现有 `VMIPartsTrialLayouts.json` 只有布局签名，
> allocator 和成本模型尚未消费它；本文件不宣称已接通默认 pass。

## 投影合同

同一条可执行 PDLL pattern 的 rewrite 图既给 lowering，也给构建期成本投影。
只统计从 `replace` 的结果反向可达的真实 VPTO 物理 op；`pto.vmi.parts*`、
`pto.vmi.pack`、`FixedResults`、`TraceTrial` 等桥接/辅助节点不算 ISA 指令。
按 **op 实例**计数，多结果只算一次，共享 `pset` 只算一次；未被 replacement
使用的死图也不算。返回 `Op` 的 PDLL helper 曾导致 PDL IR 中出现未使用的
重复物理图，见 [vcvt 分类](vcvt-pattern-coverage-classification.md) 的
“扩展顺序与验收”。图上有 op SSA 与 def-use 边，现有构建就同时生成
`-x=cpp` 和 `-x=mlir`，见 `lib/PTO/Transforms/CMakeLists.txt:70-98`。

拟用显式、无返回值的标注 `CostRole(physicalOp, role)` 绑定**这一条**物理
op，而不是按 `pto.vcvt` 等名称推断用途。`semantic`、`predicate_setup`
均进入总指令数但不进入布局转换成本；`layout_interleave`、
`layout_deinterleave`、`layout_unpack`、`layout_pack`、`layout_merge`
进入总指令数及对应的转换分类。未标注的真实物理 op 应让生成失败；
桥接 op 出现 `CostRole` 也应失败。一个物理 op 恰有一个角色；若一条
指令兼有语义和布局作用，pattern 必须显式选定计费角色并给出测试依据。
角色只是成本元数据，不能改变 rewrite 的结果或 op 属性。

投影记录至少包含 `(root op, 完整源/结果类型及 layout, 属性谓词,
pattern 身份, instructionTotal, semantic, predicateSetup,
interleave, deinterleave, unpack, pack, merge)`。候选仍须通过 verifier、
物理 arity 和真实 lowering；成本记录不得独自扩大合法布局集合。
当前 `VMILayoutScopeCost` 已有 `semantics`、`interleaves`、
`deinterleaves`、`unpacks`、`packs`、`merges` 等字段，但 `total`
只给布局重排及 intrinsic cost 计分；语义/访存单独计数，见
`include/PTO/Transforms/VMILayoutCostModel.h:18-35` 与
`lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp:123-165`。因此新投影的
`instructionTotal` 是新增诊断/比较指标，不能直接替换现有 solver 的
`total`。不同转换种类的权重或排序政策仍由 allocator 定义，不能从
PDLL 物理 op 的个数推出硬件延迟。

## 属性与候选身份

现有 `TrialSignature` 仅携 root、两种源类型字符串、结果类型和结果数；
`pto-pdll-layoutgen` 提取这五个参数生成行，未序列化 rounding、saturate
等 root 属性或成本，见 `VMIParts4Trial.pdll:38-67`、
`tools/pto-pdll-layoutgen/pto-pdll-layoutgen.cpp:50-117`。当前 PDLL 的
`vcvt` rounding 约束在 `VMIParts4Trial.pdll:273`，因此仅凭现有
`(root, type, layout)` 签名无法区分同签名的属性分支。增加属性谓词投影
时须记录缺省值含义和互斥条件；同一完整签名若命中不同图，生成阶段
应验证谓词互斥，或显式记录选择顺序及成本对应的最终图。不能默默去重、
合并成本或按 pattern 名推断谓词。现有表测试校验 176 行的精确集合，
但不是属性谓词/成本的交叉校验，见
`test/lit/vmi_new/Inputs/check_pdll_layout_table.py:14-28`。176 行是本试验时的
表快照，后续扩图应更新精确集合断言。

## 最小实测

`/tmp/ptoas-cost-role-probe.pdll` 用真实 `PTOOps.td`，在 `pto.pset_b16`
和 `pto.vcvt` 创建后分别调用无返回值
`Rewrite CostRole(op: Op, role: Attr) [{ (void)op; (void)role; }];`。
在本工作树以 LLVM 19 的 `mlir-pdll` 执行：

```bash
PDLL=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/mlir-pdll
ROOT=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
for format in mlir cpp; do
  "$PDLL" -I "$ROOT/include" -I "$LLVM/mlir/include" \
    -I "$LLVM/llvm/include" -I "$LLVM/build-shared/include" \
    -I "$LLVM/build-shared/tools/mlir/include" \
    /tmp/ptoas-cost-role-probe.pdll -x="$format" \
    -o "/tmp/ptoas-cost-role-probe.$format"
done
rg -n 'pto.pset_b16|pto.vcvt|CostRole' /tmp/ptoas-cost-role-probe.mlir
```

两种编译均退出 0；PDL IR 各有 1 个 `pto.pset_b16`、`pto.vcvt`，
以及 2 个 `apply_native_rewrite "CostRole"`：其第一个参数分别为
`%6`（`pset_b16` op）和 `%9`（`vcvt` op）。C++ 输出注册了
`CostRolePDLFn`。初次把辅助 rewrite 命名为 `MaskType` 时与真实
`PTOTypeDefs.td` 的 `MaskType` 冲突，改为 `ProbeMaskType` 后成功。
该试验只证明语法编译与 PDL SSA 关联，未运行含标注的 PTOAS pass，
未验证优化、死图切片、属性分发或成本与最终 VPTO 的逐项一致性。

## 接入门槛

1. 扩展现有 PDL IR 读取器，先做活跃图切片和角色校验，生成含属性谓词
   的影子成本表；用真实 trial VPTO 输出逐项核对物理 op 的实例数和分类。
2. 将 `(type, layout, 属性)` 候选与同一 pattern 的影子布局表合并，逐项
   对账旧 cast fact 的 legality、priority、intrinsic cost 和实际 lowering。
3. 为统一 `VMICvtOp` 接入 planner 关系与 cost model 的计算路径，再切换
   allocator；当前 `isVMILayoutCastOp` 不含它，planner 将它视作
   pre-lowering unified op 跳过，见 `VMILayoutOpClasses.cpp:24-27`、
   `VMILayoutPlanner.cpp:187-197,875-900`。当前物理成本图仅从已选
   relation 构造，见 `VMILayoutCostModel.cpp:1276-1290,2244-2248`。
4. 逐项通过相同 IR 的 trial/legacy VPTO 差分、候选集合及 solver 排序
   差分后，才让生成表代替旧 cast 表；每次新增类型、N、layout 或属性分支
   都重复上述门槛。完整 pass 差分及 allocator 切换目前**待测**。
