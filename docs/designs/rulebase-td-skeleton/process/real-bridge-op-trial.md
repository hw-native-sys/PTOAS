<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# 真实中介 op 试验：已证实的边界

## 对象

这次只用仓库 ODS 中的真实 `pto.vmi.extf`、`pto.vmi.channel_split` 和
`pto.vmi.unpack`，以及现有 `pto-test-opt` 工具。`VMIOps.td:715-720`
定义的 `unpack` 是内部投影 op：一个逻辑 source 对应可变数量的物理 parts；
`VMIToVPTOMaskInternals.cpp:1552-1563` 对它只转发 parts。它没有承载
`extf` / `channel_split` 的计算语义或多个逻辑结果的分组。

## 真实 pass 输出

在工作树根目录运行构建树中的 `pto-test-opt`，两条命令退出码均为 0：

```bash
BIN=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
$BIN test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto \
  -vmi-lower-unified-to-legacy -o /tmp/ptoas-real-extf-legacy.mlir
$BIN test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto \
  -o /tmp/ptoas-real-extf-baseline.mlir
$BIN test/lit/vmi_new/vmi_to_vpto_channel_split_merge.pto \
  -vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto \
  -o /tmp/ptoas-real-split-baseline.mlir
```

原始 extf 测例输入是 `pto.vmi.vcvt`；单独运行第一段 pass 后，中间 IR
第 3 行是 `pto.vmi.extf`，第 4 行是其结果的四结果 `pto.vmi.unpack`。
对两个最终输出，使用下面的真实测试检查，退出码均为 0：

```bash
FC=/opt/ptoas-opensource/lib_cache/llvm_19.1.7/build-shared-ptoas-abi0-bspub-shared/bin/FileCheck
$FC test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto \
  --input-file=/tmp/ptoas-real-extf-baseline.mlir
$FC test/lit/vmi_new/vmi_to_vpto_channel_split_merge.pto \
  --input-file=/tmp/ptoas-real-split-baseline.mlir
```

`extf` 输出含一个 `pto.pset_b16`、四个 `pto.vcvt`（EVEN、EVEN、ODD、ODD）；
`channel_split4` 输出含四个 `pto.vdintlv`。这是现有 C++ OneToN lowering
的结果，**不是** PDLL 或新 bridge 路径的结果。实际 pass 在
`VMIToVPTOPatternInternals9.cpp:76-84` 注册 C++ patterns 并调用
`applyPartialOneToNConversion`，没有注册 PDLL pattern。

## 真实 ODS 的 PDLL 负例

`/tmp/ptoas-real-unpack-index.pdll` 导入 `PTO/IR/PTOOps.td`，核心正文为：

```pdll
let root = op<pto.vmi.unpack>(source: Value) -> (parts: TypeRange);
let first = root.parts[0];
```

在同一工作树根目录执行：

```bash
PDLL=/opt/ptoas-opensource/lib_cache/llvm_19.1.7/build-shared-ptoas-abi0-bspub-shared/bin/mlir-pdll
$PDLL /tmp/ptoas-real-unpack-index.pdll -I include \
  -I /opt/ptoas-opensource/llvm-19/mlir/include \
  -I /opt/ptoas-opensource/llvm-19/llvm/include -x mlir
```

退出码 1：`let first = root.parts[0];` 在 `[` 处报
`expected ';' after statement`。把同一个 variadic 结果组改写成
`(p0: Type, p1: Type)`，退出码仍为 1：
`invalid number of result groups for pto.vmi.unpack; expected 1, but got 2`，
诊断指向真实 `VMIOps.td:715`。另外对真实 `channel_merge` operand 组和
`channel_split` result 组，运行相同 `$PDLL`、`-I` 与 `-x mlir` 参数，
输入文件分别为 `/tmp/ptoas-pdll-range-index-real-ods.pdll`、
`/tmp/ptoas-pdll-type-range-index-real-ods.pdll`、
`/tmp/ptoas-pdll-multi-value-real-ods.pdll` 和
`/tmp/ptoas-pdll-multi-type-real-ods.pdll`；四次退出码都是 1。
前两次在 `[0]` 处报 `expected ';' after statement`；后两次分别报
`invalid number of operand groups ... expected 1, but got 2`（指向
`VMIOps.td:604`）和 `invalid number of result groups ... expected 1, but got 2`
（指向 `VMIOps.td:597`）。

## 修正后的结论

曾临时在真实 ODS 中定义固定双结果 `pto.vmi.physical_pair_bridge`，
以它为 root 的 PDLL 包含 `extf` 专用 `pset_b16` 与 `vcvt EVEN/ODD`。
用本地 LLVM 的 `mlir-pdll -x cpp` 编译该 PDLL 退出 0，生成
`/tmp/ptoas-real-bridge-pdll.inc`。实验**没有**接入
`applyPartialOneToNConversion`，没有重建或运行含该 bridge 的 `pto-test-opt`，
也没有覆盖 `channel_split`；临时 ODS/PDLL/pass 改动已撤回。因此该产物
只证明固定双结果规则能编译，不算任何产品 lowering 成功。完整通用链条
所需的 range 取值、结果分组和 layout 候选仍没有运行证据。

* **已验证**：现有 pass 对这些真实 VMI 输入通过 FileCheck 结构检查；真实 `unpack` 有
  variadic 物理结果；本版 PDLL 不能直接按索引引用其 parts。
* **已否定**：`/tmp` 中固定四个具名结果的模拟 `parts4`，不能证明现有真实
  `unpack` 就能表达逐 chunk 数据流，也不能证明 PDLL 已接入产品 pass。
* **待验证**：新增真实内部 bridge ODS、通用 OneToN root→bridge 转换、
  静态生成的 PDLL（配通用 range 取值 helper，或固定端口的 ODS 特化），
  以及 bridge→VPTO 的等数结果 replacement。必须在实际 pass 中跑通
  `extf` 和 `channel_split`，核对结果分组、layout 候选与最终 IR 后才能说
  中介 op 路径可行。

## 后续实测

上述“待验证”中的固定端口 bridge、PDLL 数据流和实际 pass 已在
[`pdll-fixed-parts-trial.md`](pdll-fixed-parts-trial.md) 的受限形状试验中跑通。
这不改变此处对原生 variadic `unpack` 取值能力的负例；layout 候选聚合
仍待验证。
