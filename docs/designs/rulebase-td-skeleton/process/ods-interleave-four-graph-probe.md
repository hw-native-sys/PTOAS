<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# 四 chunk 交错图：嵌套 ODS DAG 与结果槽置换

## 为什么要做这个试验

单层 `chunkOf("left")`/`chunkOf("right")` 只能证明同索引配对。仓库中真实的
`ensure_layout` lowering 还会把四个输入分成两组，分别做一次 `vintlv` 或
`vdintlv`，再把第一层的 `low/high` 交叉送入第二层，最后按不同顺序返回四个
结果。本试验只改 `/tmp/ptoas-dag-probe` scratch 和本文档。

## TD 结构

`/tmp/ptoas-dag-probe/interleave-four-graph.td` 用四个 ODS DAG 节点表达
`deint4 -> contiguous`：

```tablegen
(emitSequence
  (PTO_VintlvOp (physicalSlot 0:$index):$lhs,
    (physicalSlot 2:$index):$rhs, "%aLow":$low, "%aHigh":$high):$a,
  (PTO_VintlvOp (physicalSlot 1:$index):$lhs,
    (physicalSlot 3:$index):$rhs, "%bLow":$low, "%bHigh":$high):$b,
  (PTO_VintlvOp "%aLow":$lhs, "%bLow":$rhs,
    "%cLow":$low, "%cHigh":$high):$c,
  (PTO_VintlvOp "%aHigh":$lhs, "%bHigh":$rhs,
    "%dLow":$low, "%dHigh":$high):$d)
```

反向 `contiguous -> deint4` 只把每个物理节点换成 `PTO_VdintlvOp`，并声明最终
结果槽为：

```tablegen
(resultSlots "%cLow":$slot0, "%dLow":$slot1,
  "%cHigh":$slot2, "%dHigh":$slot3)
```

这里：

- `physicalSlot 0..3` 表示调用者提供的四个 OneToN 物理输入槽；
- `"%aLow"` 等字符串是前面 DAG 节点的结果引用；
- `:$lhs`、`:$rhs`、`:$low`、`:$high` 始终是 ODS 字段名；
- `resultSlots` 是 VMI 层的最终结果排列，不是 ODS 自动推导。

`physicalSlot` 和 `resultSlots` 都是 scratch 自定义记录，不能误称为 TableGen
或 ODS 原生的 OneToN 语法。

## 实测命令和结果

先用 `interleave-four-graph-probe.cpp` 直接读取真实 ODS `PTO_VintlvOp`/
`PTO_VdintlvOp`，再编译两个 probe 记录：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/interleave-four-graph-probe.cpp \
  -o /tmp/ptoas-dag-probe/interleave-four-graph-probe \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/interleave-four-graph-probe -gen-interleave-four-graph \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I $LLVM/include /tmp/ptoas-dag-probe/interleave-four-graph.td \
  -o /tmp/ptoas-dag-probe/interleave-four-graph.out
```

退出码 `0`。关键输出为：

```text
rule=R_Deint4ToContiguousProbe nodes=4
node=0 op=pto.vintlv operand=0:slot:0 operand=1:slot:2 result=0:aLow result=1:aHigh
node=1 op=pto.vintlv operand=0:slot:1 operand=1:slot:3 result=0:bLow result=1:bHigh
node=2 op=pto.vintlv operand=0:node:0:result:0 operand=1:node:1:result:0 result=0:cLow result=1:cHigh
node=3 op=pto.vintlv operand=0:node:0:result:1 operand=1:node:1:result:1 result=0:dLow result=1:dHigh
slot=0:node:2:result:0
slot=1:node:2:result:1
slot=2:node:3:result:0
slot=3:node:3:result:1
```

用仓库真实输入生成 IR：

```bash
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_ensure_layout_deint4.pto \
  -vmi-to-vpto -o /tmp/ptoas-dag-probe/ensure-layout-deint4-real.mlir
python3 /tmp/ptoas-dag-probe/check-interleave-four-graph.py \
  /tmp/ptoas-dag-probe/interleave-four-graph.out \
  /tmp/ptoas-dag-probe/ensure-layout-deint4-real.mlir \
  R_Deint4ToContiguousProbe vmi_to_vpto_ensure_layout_deint4_to_contiguous
python3 /tmp/ptoas-dag-probe/check-interleave-four-graph.py \
  /tmp/ptoas-dag-probe/interleave-four-graph.out \
  /tmp/ptoas-dag-probe/ensure-layout-deint4-real.mlir \
  R_ContiguousToDeint4Probe vmi_to_vpto_ensure_layout_contiguous_to_deint4
```

两条命令均退出 `0`：

```text
PASS vmi_to_vpto_ensure_layout_deint4_to_contiguous: nodes=4 slots=4 return=%low_2,%high_3,%low_4,%high_5
PASS vmi_to_vpto_ensure_layout_contiguous_to_deint4: nodes=4 slots=4 return=%low_2,%low_4,%high_3,%high_5
```

反例把反向结果槽的 `%dLow` 改成重复的 `%cHigh`，checker 退出 `1`，报告：

```text
FAIL result slot order differs: expected ['%low_2', '%high_3', '%high_3', '%high_5'], got ['%low_2', '%low_4', '%high_3', '%high_5']
```

## 结论

这次验证证明：

1. 原生 `DagInit` 能承载多节点嵌套数据流，前一节点的 `low/high` 可作为后续
   ODS operand 的命名引用；
2. `pto-tblgen` 可以把 ODS operand/result 序位、物理槽、节点依赖和最终结果
   排列编译成整数计划；
3. 交错读写不是 ODS 自动得到的，而是 VMI 规则层额外声明的连接图与结果排列；
4. 运行时仍只需把实际 OneToN `ValueRange` 绑定到 `physicalSlot`，不需要
   重新解析字符串或计算类型 arity。

本试验的 `physicalSlot 0..3` 是固定四槽示例，尚未验证动态 `N` 下的相邻分组
（如 `2*i, 2*i+1`）和通用排列声明；正式设计仍需定义有限的 chunk pairing/
permutation 闭集及其生成期边界检查。

## 后续 scratch：动态相邻配对轴

固定四槽之外，又用 `/tmp/ptoas-dag-probe/adjacent-pair-plan.td` 验证
一个受限的动态配对策略：

```tablegen
(PTO_VdintlvOp
  (pairMember 0:$member):$lhs,
  (pairMember 1:$member):$rhs,
  "%low":$low, "%high":$high)
(adjacentPair "sourceParts":$axis, 2:$width)
(resultOrder "lowThenHigh":$order)
```

`pairMember` 与 `adjacentPair` 是 scratch 自定义记录；生成器将它们编译为
`groupWidth=2`、ODS operand 0/1 分别取组内成员 0/1。对实际
`sourceParts` 长度 `N`，运行时只验证 `N > 0 && N % 2 == 0`，然后按
`(2*i, 2*i+1)` 取值；不重新计算 VMI physical arity。这个 probe 只对应
`contiguous -> deint4` 的**第一层** `vdintlv`，完整四节点图仍由上面的固定图
试验覆盖。

命令与结果：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/adjacent-pair-probe.cpp \
  -o /tmp/ptoas-dag-probe/adjacent-pair-probe \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/adjacent-pair-probe -gen-adjacent-pair \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I $LLVM/include /tmp/ptoas-dag-probe/adjacent-pair-plan.td \
  -o /tmp/ptoas-dag-probe/adjacent-pair-plan.out
python3 /tmp/ptoas-dag-probe/check-adjacent-pair-plan.py \
  /tmp/ptoas-dag-probe/adjacent-pair-plan.out \
  /tmp/ptoas-dag-probe/adjacent-pair-bindings.json \
  /tmp/ptoas-dag-probe/ensure-layout-deint4-real.mlir \
  vmi_to_vpto_ensure_layout_contiguous_to_deint4
```

生成期输出：

```text
rule=R_AdjacentPairProbe op=pto.vdintlv groupWidth=2 order=lowThenHigh operand=0:member:0 operand=1:member:1 result=0 result=1
```

四槽正例输出：

```text
PASS adjacent groups=2 first-stage-slots=%low,%low_0,%high,%high_1
```

三个物理 source 槽的反例退出 `1`：
`FAIL source count 3 is not a positive multiple of 2`；把 TD 的第二个
`pairMember` 改为 `2`，生成期退出 `1`：
`error: pair member outside [0, 2)`。所以动态 `N` 的相邻分组可由一个
固定宽度策略表示，并能验证边界；任意跨组置换和多层动态图仍待查。
