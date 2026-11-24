<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# ODS operand 与 OneToN chunk 绑定：vzip scratch 验证

## 写法与语义

用户关心的 `$lhs` 是 ODS 字段名，不是物理 chunk 名。ODS 中
`PTO_VectorType:$lhs` 的左侧是类型约束；发射 DAG 中左侧是**值引用**，右侧
`$lhs` 仍标识 ODS operand。`/tmp/ptoas-dag-probe/vzip-chunk-binding.td` 的
可编译片段如下：

```tablegen
(PTO_VintlvOp
  (chunkOf "left":$group):$lhs,
  (chunkOf "right":$group):$rhs,
  "%low":$low,
  "%high":$high)
```

`chunkOf`、`sourceGroup`、`repeatSameChunk` 和 `resultSelect` 是本次
scratch 自定义的 TableGen 记录，**不是 ODS/TableGen 内建的 OneToN 语义**。
规则另声明 `sourceGroup("left", "right")`、`repeatSameChunk` 和
`resultSelect("low", "chunkOrder")`。含义是：对于调用者交付的两个
OneToN 物理 `ValueRange`，第 `i` 次创建 `vintlv(left[i], right[i])`，
并按 `i` 顺序选取各节点的 `low`。`high` 虽由 ODS op 生成，本例不进入
最终 VMI 结果；真实规则在 `low` 后还需要一次 `vbitcast`。

这段 TD 明确区分了三件事：ODS 的物理 op 接口、VMI 规则的动态重复与
源组连接、lowering 已经提供的 OneToN 物理值。`chunkOf` 的实际名称与
字段形状尚未定稿；它只是一个能验证语义边界的候选表示。

## 真实对账

在指定工作树执行：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/vzip-chunk-binding-probe.cpp \
  -o /tmp/ptoas-dag-probe/vzip-chunk-binding-probe \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/vzip-chunk-binding-probe -gen-vzip-chunk-binding \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I $LLVM/include /tmp/ptoas-dag-probe/vzip-chunk-binding.td \
  -o /tmp/ptoas-dag-probe/vzip-chunk-binding.out
```

编译与 TableGen probe 退出码都是 `0`。它直接从真实 `PTO_VintlvOp`
ODS 读取 operand/result 序位，输出：

```text
rule=R_VzipChunkProbe op=pto.vintlv repeat=matchingChunk resultSelect=low/chunkOrder operand=0:sourceGroup:0 operand=1:sourceGroup:1 result=0 result=1
```

真实 IR 由以下命令产生，退出码 `0`：

```bash
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_vunzip_vzip.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto \
  -o /tmp/ptoas-dag-probe/slot-vzip-real.mlir
python3 /tmp/ptoas-dag-probe/apply-vzip-chunk-binding.py \
  /tmp/ptoas-dag-probe/vzip-chunk-binding.out \
  /tmp/ptoas-dag-probe/vzip-chunk-bindings.json \
  /tmp/ptoas-dag-probe/slot-vzip-real.mlir vzip_deinterleaved_256
```

JSON 把左、右逻辑输入的现有物理槽分别列为
`[%arg0,%arg1]` 与 `[%arg2,%arg3]`。脚本读取生成计划，核对真实 IR 的
`vintlv` operand 配对，并核对返回值确实来自各次 `low` 的 bitcast：

```text
0: pto.vintlv lhs=%arg0 rhs=%arg2
1: pto.vintlv lhs=%arg1 rhs=%arg3
PASS matchingChunk pairs=2
```

反例：把 `$rhs` 的 group 改为 `missing`，TableGen probe 退出码 `1`，
`error: unknown source group: missing`；交换右侧 JSON 两槽，IR 对账退出码
`1` 并报告预期/实际配对不同；把右侧缩短为一个槽，退出码 `1`，报告
`source groups must have equal nonzero length`。这些检查说明错误不会被
`min(left.size(), right.size())` 悄悄吞掉。

## 结论与未覆盖项

这验证了**原生 TD DAG 可承载具名的动态槽引用**，`MLIRTableGen` 可将其与
真实 ODS 字段序位交叉校验，生成静态 source-group 索引；实际 `i` 只在
lowering 消费 OneToN `ValueRange` 时绑定。它仍是 scratch 对账，未创建
新的产品 SSA op，也未自动从真实 adaptor 提取两个逻辑 source group：
当前 JSON 是根据真实函数 ABI 手工列出的物理输入，正式接入须从
`OneToNPatternRewriter`/adaptor 的 operand mapping 取值并验证组边界。
本例只覆盖同索引配对和 `low` 选择；`2i/2i+1` 相邻配对、跨组置换、
双结果交错写入及嵌套多级 `vintlv` 仍待查，不能从这个正例推断已支持。
