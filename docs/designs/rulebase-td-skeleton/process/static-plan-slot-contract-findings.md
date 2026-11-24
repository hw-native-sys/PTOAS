<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# 静态计划的物理槽契约：extf 最小验证

## 状态与修正

本轮只改文档和 `/tmp/ptoas-dag-probe` scratch，不改产品 TD、生成器、默认
lowering 或 ABI。此前 `static-plan-ratio.td` 只声明一个 `vcvt(EVEN)` 根，却在
`apply-ratio-plan.py` 中硬编码额外的 `ODD` 操作，而且按 source-major 顺序打印；
这不能证明 TD 定义了完整发射。真实 `evalEvenOddPartMajor` 在
`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` 中按 **part-major** 顺序遍历
`{"EVEN", "ODD"}`，内层遍历 `sourceParts`，并要求
`resultTypes.size() == 2 * sourceParts.size()`。旧 ratio scratch 只能证明
`DagInit` 可读，不能作为 slot policy 或 IR 等价证据。

新的 scratch `static-plan-extf-contract.td` 用原生 `DagInit` 明确声明三个根：

```tablegen
(emitSequence
  (PTO_PsetB16Op "PAT_ALL":$pattern, "%mask":$result):$mask,
  (PTO_VcvtOp "%src":$input, "%mask":$mask,
    "EVEN":$part, "%out_even":$result):$even,
  (PTO_VcvtOp "%src":$input, "%mask":$mask,
    "ODD":$part, "%out_odd":$result):$odd)
```

`emitSequence`、`sourceGroup`、`resultSlot`、`repeatSource` 是 scratch
自定义的 TableGen 记录，并非 ODS 内建字段；它们只携带结构，不承担运行时语言解释。
ODS 负责检查每个物理 op 的字段；`partMajor` 和逻辑结果槽是 VMI 规则额外的静态
连接信息。`%mask` 是共享逻辑引用，scratch 编译器已将它解析为第 0 节点的结果边
`node:0`；`%src` 解析为 `source:src`，不留给运行时字符串查找。

## 实测命令与输出

在指定工作树中编译并运行 `/tmp/ptoas-dag-probe/static-plan-compiler.cpp`：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/static-plan-compiler.cpp \
  -o /tmp/ptoas-dag-probe/static-plan-compiler \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/static-plan-compiler -gen-static-plan \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I $LLVM/include /tmp/ptoas-dag-probe/static-plan-extf-contract.td \
  -o /tmp/ptoas-dag-probe/static-plan-extf-contract.out
```

退出码 `0`，输出包含：

```text
plan rule=R_StaticExtfContract roots=0,1,2 nodes=3
node id=0 op=pto.pset_b16 attr=0:pattern:PAT_ALL result=result:mask
node id=1 op=pto.vcvt operand=0:input:source:src operand=1:mask:node:0 attr=2:part:EVEN result=result:out_even
node id=2 op=pto.vcvt operand=0:input:source:src operand=1:mask:node:0 attr=2:part:ODD result=result:out_odd
```

使用现有 `pto-test-opt` 运行
`test/lit/vmi_new/vmi_to_vpto_extf.pto` 和
`test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto`，参数均为
`-vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-rule-emit=shadow`；然后用
`check-static-extf-contract.py PLAN TRACE IR FUNC` 对照实际 OneToN 物理槽、
ODS 节点与最终 IR。结果：

```text
PASS vmi_to_vpto_extf_f16_to_f32: sources=1 results=2 ops=3 order=EVEN,ODD
PASS vmi_to_vpto_extf_multichunk: sources=2 results=4 ops=5 order=EVEN,EVEN,ODD,ODD
```

把多 chunk trace 的四个结果类型临时改成两个，命令仍使用同一 checker，退出码
`1`，输出 `FAIL result slot count 2 != 2 x 2`。这证明不能隐式使用
`min(sourceCount, resultCount)`；真实绑定必须保持 `2N` 双射。正例只证明
**静态契约可与现有发射对账**，没有证明新 plan 已实际创建 SSA op。

另复制 scratch TD 并把 mask 引用改为 `%missing`，生成期退出码 `1`，报告
`error: unbound value reference: missing`；把第二个结果槽改为 `%out_even`，
同样退出码 `1`，报告 `error: duplicate result slot name`。因此引用消解和
逻辑槽唯一性已在 scratch 生成期验证；正式 backend 仍需复用这些检查。

## 收敛后的最小 slot policy

对 `R_XF_16_32_C_D2`，构建期应固化：

1. 静态根顺序为 `Pset`、`Vcvt(EVEN)`、`Vcvt(ODD)`；`Pset` 只创建一次，
   两个 `Vcvt` 使用同一 mask 节点结果。
2. `Vcvt` 的展开轴是现有 OneToN `sourceParts`；遍历顺序是
   `part ∈ [EVEN, ODD]` 外层、`sourceIndex ∈ [0,N)` 内层。
3. 结果槽函数为 `slot(partIndex, sourceIndex) = partIndex * N + sourceIndex`。
   若 `resultTypes.size() != 2N`、任何槽重复或遗漏，创建物理 op 前失败。
4. `Pset` 的具体结果类型和 `Vcvt` 的每个结果类型仍从 lowering 当前绑定获取；
   ODS 类型约束只校验合法性，不推导具体 `!pto.vreg<...>`。

这修正了先前 `StaticPlanRepeat {axis, factor, nodeBegin, nodeCount}` 的不足：
仅有 factor `2` 并不能表达两个不同的 `part` 属性、`Pset` 位于重复域外、
part-major 顺序和结果槽置换。正式静态格式至少还需根/阶段边界、重复维度顺序、
每个根的属性与 result-slot policy。嵌套 `Vor(Vcvt, Vcvt)` 还需内部依赖和临时
结果类型规则，不能从此 extf 正例外推。下一步在 scratch 中检查多结果 ODS op、
无环依赖和属性约束，再决定正式 backend 接入。

## 边界：交错 chunk 不能只写 `%src`/`%out`

本次 extf DAG 中的 `%src`/`%out_even`/`%out_odd` 是**逻辑角色名**；
`partMajor` 加 `slot(partIndex, sourceIndex)` 恰好覆盖这一条规则，不能泛化成
“所有 OneToN 只需写 `src/out`”。例如真实 ODS `PTO_VintlvOp` 和
`PTO_VdintlvOp` 都在 `include/PTO/IR/VPTOOps.td` 声明 `lhs/rhs` 两个 operand
以及 `low/high` 两个 result。ODS 说明一个**物理实例**的接口，不说明多个
物理 chunk 如何配对，也不决定 `low/high` 中哪些值进入最终 OneToN 结果数组。

现有发射代码给出了两种不同的具体连接：

- `VMIRuleEmitter::evalBf16PairWidening` 逐 source 创建 `Vintlv(zero, source)`，
  保存每个实例的 `(low, high)`；随后按 `sourceIndex * resultsPerSource + half`
  选择结果类型和槽（`VMIRuleEmitter.cpp` 的该函数）。
- `VMIRuleEmitter::evalBf16PairNarrowingFast` 按
  `sourceIndex = resultIndex * sourcesPerResult` 取相邻源，再创建 `Vdintlv`，
  只取 `high` 写入当前结果槽（同文件该函数）。

TableGen 原生 `DagInit` 可以静态表示 `Vintlv`/`Vdintlv` 节点、命名边和
`low/high` 结果引用；TableGen 记录/列表也能承载**我们声明的**连接策略。
但原生 DAG/ODS 本身没有“当前 OneToN 第 `i` 个 chunk”“按 `2i/2i+1`
配对”“每组 low/high 交错写入”这类内建语义；构建期也不知道实际 `N`。
要支持动态 `N`，还需设计一个可静态编译的、有限的索引/排列契约，明确
展开轴、源组配对、结果选择和最终槽顺序。生成器验证该契约并产出固定
索引计算；lowering 运行时只拿已有 OneToN `ValueRange` 的实际长度和值。
此契约的 TD 形状和闭集尚未验证，标为**待查**，不能把它说成已由原生
TableGen 语法自动提供，也不能退回 `%src[%i]` 字符串 DSL。
