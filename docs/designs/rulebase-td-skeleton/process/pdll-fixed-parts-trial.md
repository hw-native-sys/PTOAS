<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# 固定端口中介 op 的真实 pass 试验

## 试验范围

`VMIOps.td` 定义真实的通用 `pto.vmi.parts1/parts2/parts4`：一个逻辑 VMI
source，一个、两个或四个具名物理结果。`VMIParts4Trial.pdll` 直接以真实
`pto.vmi.extf` 和 `pto.vmi.channel_split` 为 root，并用 ODS 的
`pto.vcvt`、`pto.pset_b16`、`pto.vdintlv` 和现有 `pto.vmi.pack` 写出
数据流。C++ 只有共用的 OneToN parts 转发器、物理类型查询和通用签名谓词；
没有按索引取结果的 C++ helper，也没有为 `extf` 或
`channel_split` 各写一份 lowering builder。试验开关
`-vmi-to-vpto=vmi-parts-trial=true` 默认为关闭。

签名谓词从 PDLL 接收源/结果类型拼写与结果数，通过 MLIR `parseType`
匹配当前 IR；它只让已验证形状进入试验规则。`channel_split4`
要求 contiguous `256xf32` source 和四个 contiguous `64xf32` 结果；
`extf` 要求 contiguous `128/256xf16` 或 `128/256xbf16` source 和
对应长度、deinterleaved=2 的 `f32` 单逻辑结果。其余形状继续由原有规则处理。

## 实测命令与输出

工作树根目录运行：

```bash
ninja -j 4 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
BIN=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
$BIN test/lit/vmi_new/vmi_parts_trial_split4.pto \
  -vmi-to-vpto=vmi-parts-trial=true
$BIN test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-parts-trial=true
```

构建与两次运行均退出 0。split 输出出现
`[VMIPartsTrial] "split parts4"`、四条 `pto.vdintlv`，返回顺序为
`c.low, d.low, c.high, d.high`。extf 输出出现
`[VMIPartsTrial] "extf pack"`、一条 `pto.pset_b16` 和四条
`pto.vcvt`（EVEN、EVEN、ODD、ODD）；现有 extf FileCheck 退出 0。
两种输出均无残留 `pto.vmi.*` 或 `!pto.vmi.*`。标记来自 PDLL rewrite，
可与默认旧 C++ lowering 的相同最终 IR 区分。

最终聚焦测试命令：

```bash
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit \
  -sv /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit \
  --filter='vmi_parts_trial_split4|vmi_to_vpto_extf_multichunk|vmi_to_vpto_channel_split_merge'
```

结果 `Passed: 4`，包括试验开关打开与既有默认路径。
`ninja -j 4 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon PTOASPythonCore`
也退出 0，主工具 Python native core 成功链接。
`git diff --check` 退出 0。代码规则预筛脚本报
`VMIPartsTrial.cpp:23 G.FMT.11-CPP`，但该行及后续行明确使用
`if (...) { ... }`；这是脚本正则在右括号处回溯造成的误报，
没有花括号缺失。

## 发现的边界

1. 只声明 pass dependent dialect 时，生成的 PDL 解析打印
   `Dialect 'pdl' not found`，命令仍退出 0 并回退到旧 C++ 规则。
   试验开关内显式加载 `pdl` 和 `pdl_interp` 后，才真正执行 PDLL。
2. 这版 MLIR 19 把 PDLL 的固定具名结果 `.p0` 编成
   `pdl.results 0 of`。新建的 `parts2/parts4` 确有 2/4 个结果，
   但取到的 value 是 null，随后的 op 创建以 139 崩溃。
   `mlir/lib/Rewrite/ByteCode.cpp` 中非分段结果路径对 index 0
   使用 `drop_front(0)` 后要求只剩一个 value。只改 PTOAS 的可行解是
   纯 PDLL 的 `Rewrite FixedResults(op: Op) -> Op { return op; }`：
   构造仍由 `op<...>` 接受 ODS 校验，之后经通用 `Op` 做 `.0/.1`
   索引，生成 `pdl.result`，不调用 C++ 取值 helper。此法只适用于
   所有结果组均为固定单值的 op；对 variadic 结果，物理序号不能
   直接当 ODS 结果组序号。`src.0` 在这里表示第 0 个物理结果；
   `src.p0` 只是同一序号的名字，没有额外的数据流语义。
3. `mlir-pdll` 生成期无法解析 PTO 自定义 `type<...>` 字面量：
   报 unregistered `pto` type 并以 139 退出。因此试验把具体类型
   拼写留在 PDLL 的 string attr 中，运行时由通用签名谓词解析。
4. 布局分配器会把现有 `channel_split4` 用例的 source 改成
   `deinterleaved=4`，该形状走 identity 路径；新增 lit 用例直接
   提供合法 contiguous source，才命中四条 `vdintlv` 的形态。
5. `extf` 是一个逻辑结果对应四个物理结果，PDLL 先用 tuple 到
   `ValueRange` 的转换构造已有 `vmi.pack`，替换单逻辑结果；共用
   OneToN `pack` 转发器随后展开四个物理值。直接用四个物理 value
   替换单逻辑 root 不是本次成功路径。

本试验只证明五个受限形状的通用中介数据流能在真实 pass 中运行。
这些 root 签名现已生成影子 layout 表，见
[PDLL root layout 表](pdll-root-layout-table.md)；尚未覆盖任意
elementCount、其他类型组合或所有 channel split 形状，也未替换
现有 lowering 与 VMILayoutSupport。

## Root 谓词复用一条物理图

`TrialSignature` 现在接受两个可选源类型。`ExtF4` 的 root 约束列出
`256xf16` 与 `256xbf16`，rewrite 中的 `parts2 -> pset_b16 ->
4 x vcvt -> pack` 图只写一次；`channel_split4` 仍传入两次相同源
类型。生成的 `VMIPartsTrial.inc` 只有一个 `pdl.pattern @ExtF4`，
其中有一次 `apply_native_constraint "TrialSignature"`。

工作树根目录实测：

```bash
ninja -j 4 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit --filter='vmi_to_vpto_extf_multichunk|vmi_parts_trial_split4'
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto -vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-parts-trial=true
```

构建退出 0，聚焦 lit `Passed: 2`。最后一条命令出现两次
`[VMIPartsTrial] "extf pack"`；两个函数分别输出四条 `pto.vcvt`，
源类型是 `!pto.vreg<128xf16>` 与 `!pto.vreg<128xbf16>`，结果均为
四个 `!pto.vreg<64xf32>`。`128` 元素的物理 arity 是输入 1、
输出 2，因此另有一条固定双输出图，见下节。

此结果证明 root 谓词可以让**一条静态图**接受多个类型实例；它不按
类型生成多条 pattern，也不能改变图中的 op 数量和连接方式。谓词
中的类型选项目前仍以 PDLL 字面量列举；其精确 layout 候选现已由
同一份规则生成影子表，尚未供 allocator 选择。

## 128 元素的固定双输出图

`ExtF2` 的 root 接受 contiguous `128xf16` 或 `128xbf16`，逻辑结果
固定为 deinterleaved=2 的 `128xf32`。ODS 新增单输出的内部
`pto.vmi.parts1`，由现有 `OneToNPartsTrialPattern<PartsOp, Count>`
模板以 `Count=1` 转发；没有专门的 extf C++ builder。PDLL 数据流为：

```pdll
let src = FixedResults(op<pto.vmi.parts1>(source) -> (partType));
let mask = op<pto.pset_b16> {pattern = attr<"\"PAT_ALL\"">}
    -> (PhysicalMaskB16());
let even = FixedResults(op<pto.vcvt>(src.0, mask)
    {part = attr<"\"EVEN\"">} -> (outType));
let odd = FixedResults(op<pto.vcvt>(src.0, mask)
    {part = attr<"\"ODD\"">} -> (outType));
let packed = op<pto.vmi.pack>((even.0, odd.0)) -> (result);
replace root with packed;
```

工作树根目录实测：

```bash
ninja -j 16 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit --filter='vmi_to_vpto_extf.pto|vmi_to_vpto_extf_multichunk|vmi_parts_trial_split4|vmi_to_vpto_channel_split_merge'
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/vmi_to_vpto_extf.pto -vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-parts-trial=true
```

构建退出 0，lit `Passed: 5`。最后一条命令出现两次
`[VMIPartsTrial] "extf pack2"`，分别对应 `128xf16` 与 `128xbf16`；
每个函数输出 `pset_b16`、`vcvt EVEN`、`vcvt ODD`，两个 `64xf32`
结果按 EVEN、ODD 返回，且无残留 `pto.vmi.*`。现有 `100xf16`
tail 函数没有试验标记，继续走原路径。生成的 `VMIPartsTrial.inc`
含一条 `pdl.pattern @ExtF2`；`parts1` 的读取为 `pdl.result 0`。
`ExtF2` 和 `ExtF4` 的 op 数量不同，当前仍需分别写两条 PDLL 图；
本试验没有实现 `defm` 式模板实例化；后续已实现布局候选的同源
影子生成，见 [PDLL root layout 表](pdll-root-layout-table.md)。

## PTOAS 内固定结果访问复验

`/tmp/ptoas-pdll-result-probe.pdll` 的 `let raw: Op = root; raw.0`
仍生成 `results 0 of`；改为纯 PDLL `Rewrite FixedResults(op: Op) -> Op`
后，`FixedResults(root).0` 生成 `result 0 of`。将两条真实规则的
多结果访问和 `vcvt` 单结果访问改用该函数后，执行：

```bash
ninja -j 4 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit \
  -sv /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit \
  --filter='vmi_parts_trial_split4|vmi_to_vpto_extf_multichunk|vmi_to_vpto_channel_split_merge'
```

最终构建退出 0；聚焦 lit 为 `Passed: 4`。试验输出分别出现
`[VMIPartsTrial] "split parts4"` 与 `[VMIPartsTrial] "extf pack"`，
保持四条 `vdintlv` 和四条 `vcvt` 的原有数据流及返回顺序。
生成的 `VMIPartsTrial.inc` 内固定输出访问为 `result N of`，
不再注册 `PortPDLFn`。该验证没有修改 LLVM 源码或默认 pass 行为。
