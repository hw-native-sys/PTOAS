<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# Bridge op + PDLL 最小验证

> 历史语法实验：这里的 `pto.lowering.parts4` 及 VPTO op 是模拟 ODS；
> 不能用本实验声称真实 `pto.vmi.extf` / `pto.vmi.channel_split` 已完成 lowering。
> 真实 root 的结果数和 PDL replacement 限制见
> [真实 VMI root 的 PDLL 边界](real-vmi-root-pdll-boundary.md)。

## 验证目的

验证把 VMI→VPTO 的隐式 OneToN 输入先实体化为内部 bridge op 后，PDLL 是否能同时表达：

- `channel_split` 的四路 parts 连接和结果排列；
- `vcvt` 的四路 parts、共享 mask 和四个转换结果；
- 中介节点结果是否能被后续 PDLL 节点引用。

scratch 文件在 `/tmp`，不参与 PTOAS 构建。

## scratch 定义

`/tmp/ptoas-bridge-ops.td` 定义了模拟 ODS：

- `pto.lowering.parts4(source) -> (p0,p1,p2,p3)`：只代表 VMI→VPTO 中间阶段的 parts 展开；
- `pto.vdintlv`：同一个 ODS op 重复创建四次；结果用 ODS 的结果索引
  `.0`/`.1` 引用；
- `pto.vcvt` 和 `pto.pset_b16`：模拟物理转换和共享 mask。

`/tmp/ptoas-bridge-patterns-same.pdll` 中的两个 pattern 是：

```pdll
let src = op<pto.lowering.parts4>(source)
              -> (p0: Type, p1: Type, p2: Type, p3: Type);
let c0 = op<pto.vcvt>(src.p0, maskOp.mask)
              -> (v0: Type);
...
replace root with (c0.0, c1.0, c2.0, c3.0);
```

channel split 的正文把四个 `parts4` 结果接入四个相同的 `vdintlv`，最后显式写出：

```pdll
replace root with (c.0, d.0, c.1, d.1);
```

## 实际命令和输出

LLVM 19.1.7 的 `mlir-pdll`：

```bash
/opt/ptoas-opensource/lib_cache/llvm_19.1.7/build-shared-ptoas-abi0-bspub-shared/bin/mlir-pdll \
  /tmp/ptoas-bridge-patterns-same.pdll \
  -I /tmp -I /opt/ptoas-opensource/llvm-19/mlir/include \
  -I /opt/ptoas-opensource/llvm-19/llvm/include -x mlir \
  > /tmp/ptoas-bridge-patterns.mlir
```

退出码为 `0`。关键输出：

```mlir
%10 = operation "pto.lowering.parts4"(%0 : !pdl.value)
       -> (%6, %7, %8, %9 : !pdl.type, !pdl.type, !pdl.type, !pdl.type)
%15 = operation "pto.vdintlv"(%11, %12 : !pdl.value, !pdl.value)
%20 = operation "pto.vdintlv"(%16, %17 : !pdl.value, !pdl.value)
%25 = operation "pto.vdintlv"(%21, %22 : !pdl.value, !pdl.value)
%30 = operation "pto.vdintlv"(%26, %27 : !pdl.value, !pdl.value)
replace %5 with(%31, %32, %33, %34 : !pdl.value, !pdl.value, !pdl.value, !pdl.value)

%7 = operation "pto.lowering.parts4"(%0 : !pdl.value)
%13 = operation "pto.vcvt"(%10, %11 : !pdl.value, !pdl.value)
%17 = operation "pto.vcvt"(%14, %15 : !pdl.value, !pdl.value)
%21 = operation "pto.vcvt"(%18, %19 : !pdl.value, !pdl.value)
%25 = operation "pto.vcvt"(%22, %23 : !pdl.value, !pdl.value)
replace %2 with(%26, %27, %28, %29 : !pdl.value, !pdl.value, !pdl.value, !pdl.value)
```

同时用 `-x cpp` 生成 C++ 也成功，退出码 `0`；生成物是嵌入 PDL IR 的 `PDLPatternModule`。

## 结论和边界

1. **仅语法可编译**：模拟的固定四结果 bridge 让 PDLL 能按名字引用 parts；它不证明真实 variadic bridge 能这样引用。真实 ODS 试验见 [中介 op 实测](real-bridge-op-trial.md)。
2. **仍需通用适配**：`parts4` 的实际创建、VMI 类型/layout→四个 VPTO 类型的计算、以及 `replace` 四值如何归入 PTOAS `OneToNTypeMapping` 不由 PDLL 自动完成。
3. **迁移要求**：适配层应按 bridge op 的 ODS/type contract 工作；cast、channel split、intlv 共用同一个 parts/result-range 协议。这一点尚未实测。
4. **本试验没有改产品代码**：只在 `/tmp` 定义模拟 ODS/PDLL；它证明了规则表面和 PDL IR 连接关系，不证明 PTOAS 的转换器已经接通。
