<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# 真实 VMI root 的 PDLL 边界

## 纠错

撤回 `pto.lowering.demo_extf4` / `demo_channel_split4` 演示。它们把物理 chunk
伪装成 root 的逻辑结果，不能证明真实 VMI→VPTO OneToN lowering 可运行。
本记录仅证明真实 ODS root 可被 PDLL 识别，并定位 replacement 接口的缺口。

## 实测

`/tmp/ptoas-real-vmi-root-probe.pdll` 的有效部分如下；
`/tmp/ptoas-invalid-extf-arity.pdll` 保留同一 include，只把 `extf` 的
结果声明改为 `(r0: Type, r1: Type, r2: Type, r3: Type)`：

```pdll
#include "PTO/IR/PTOOps.td"
Pattern RealExtFRoot {
  let root = op<pto.vmi.extf>(source: Value) -> (result: Type);
  rewrite root with { replace root with source; };
}
Pattern RealChannelSplitRoot {
  let root = op<pto.vmi.channel_split>(source: Value) -> (results: TypeRange);
  rewrite root with { replace root with source; };
}
```

在工作树根目录执行（LLVM 19.1.7）：

```bash
PDLL=/opt/ptoas-opensource/lib_cache/llvm_19.1.7/build-shared-ptoas-abi0-bspub-shared/bin/mlir-pdll
$PDLL /tmp/ptoas-real-vmi-root-probe.pdll -I include \
  -I /opt/ptoas-opensource/llvm-19/mlir/include \
  -I /opt/ptoas-opensource/llvm-19/llvm/include -x mlir \
  -o /tmp/ptoas-real-vmi-root-probe-verified.mlir
$PDLL /tmp/ptoas-invalid-extf-arity.pdll -I include \
  -I /opt/ptoas-opensource/llvm-19/mlir/include \
  -I /opt/ptoas-opensource/llvm-19/llvm/include -x mlir \
  -o /tmp/ptoas-invalid-extf-arity.mlir
```

第一个命令退出码 0，产物包含 `operation "pto.vmi.extf"` 的一个
`!pdl.type` 结果，以及 `operation "pto.vmi.channel_split"` 的一个
`!pdl.range<type>` 结果组。probe 里的 `replace root with source` 只用于让
PDLL 语法编译通过，**不是可执行的正确 lowering**；它没有 VPTO op、layout
谓词或 OneToN 类型映射。ODS 对应
`include/PTO/IR/VMIOps.td:358-364,597-602`。

第二个命令退出码 1：把 `extf` root 写成四个结果组时，诊断为
`invalid number of result groups for pto.vmi.extf; expected 1, but got 4`，
并指向 `VMIOps.td:358`。物理 chunk 不能充当 root 的 ODS 逻辑结果。

## 接口限制与下一步

LLVM `mlir/lib/Rewrite/ByteCode.cpp:2081-2093` 的 PDL replacement 调用普通
`rewriter.replaceOp(op, args)`；`mlir/lib/IR/PatternMatch.cpp:130-135` 要求替换
值数等于旧 op 的逻辑结果数。`mlir/lib/Transforms/Utils/DialectConversion.cpp:1168`
也明确记录普通 replacement API 尚无 1→N 类型转换机制。PTOAS 需要的是
`mlir/include/mlir/Transforms/OneToNTypeConversion.h:152-165,188-204`
所定义的带 `resultMapping` 的 `OneToNPatternRewriter::replaceOp`。

## 中介 op 路径仍是候选

撤回伪 root **没有**否定中介 op。待验证的目标链条是：真实 VMI op 先经通用
OneToN 转换，把逻辑 operand/result 映射成物理值，并创建有真实 ODS 定义的
内部 bridge op；PDLL 再以该 bridge 为 root，把它的物理结果替换为同样数量的
VPTO 结果。若 bridge 的结果类型和个数与 VPTO 替换值一致，普通
`replaceOp` 的结果数约束才可满足。bridge 必须确实被
产品 pass 创建、在后续 pattern 中消去，且携带匹配所需的真实类型、layout
和属性；只在 `/tmp` 声明一个 `parts4` 不能证明上述链条已经成立。

第一阶段从 VMI 的一个逻辑结果转到多个物理结果，仍须使用带
`resultMapping` 的 OneToN replacement。还需实证通用 bridge 如何承载
`extf` 与 `channel_split` 各自的 operand/result 分组、layout 候选和动态合法
arity，避免按 op 名写专用 builder。这条中介路径与直接接通 OneToN→PDL、
从声明式 graph 静态生成 OneToN rewrite 代码并列为候选，目前均待查。

随后对仓库现有 `pto.vmi.unpack` 的真实 ODS 和 VMI→VPTO pass 做了实测：
[中介 op 实测](real-bridge-op-trial.md)。现有 `unpack` 不能代表完整的
`extf` / `channel_split` 语义；PDLL 对其 variadic parts 也不能直接按索引取值。
所以上述中介链条仍是待验证方案，不能以模拟 `parts4` 试验宣称可行。

因此，目前**没有**两条完成物理结果替换和 layout 候选生成的可执行 pattern。
下一步须用真实 ODS、真实 pass、两条 op、多个合法 arity 和最终 IR 验证其中一条
通用路径，不能逐 op 手写 builder 或按 op 名藏连接规则。
