<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# PDLL 物理图投影 v3：实测范围与失败边界

`pto-pdll-layoutgen --v3 INPUT.pdl.mlir OUTPUT.json` 是独立的 opt-in
结构投影，不改变默认 v1、`--v2` 或产品 pass。它保留 root 类型/layout
签名，并为每行增加 `physicalGraph`；不附加 v2 的封闭 `rootAttrs` 谓词。
`--v3-pattern NAME` 只处理唯一同名 pattern，用于定位具体规则；缺失或重名
均失败。全量 v3 不会跳过失败的规则。

## 投影契约

从每条 pattern 唯一的 `pdl.replace` 回溯结果 SSA，经 `pdl.result`、
`pdl.range`、`pdl.operation` 建立有序 `nodes` 和 `outputs`。节点是 live 的
物理 op；`id` 按依赖优先的遍历顺序分配，不代表硬件执行时序。`inputs`
和 `outputs` 引用 `{kind:"node",node:N,result:S}`，或者显式的
`rootOperand` / `pto.lowering.part1/2/4` scaffold 端口。
`pto.lowering.pack1/2/4` 按操作数顺序展开结果，不计作物理指令。
每个 `pdl.operation` 实例最多计一次。

当前白名单角色：`pset_b8/b16/b32 → maskSetup`，`vcvt → conversion`，
`vor → merge`，`vdintlv → interleave`，`vbitcast → reinterpret`。
`roleCounts` 是节点数汇总，不是已认证的 allocator cost。物理属性若是
常量标成 `literal`，从 root 绑定属性转发的标成 `rootAttr`；不能推出
物理类型位宽或属性谓词完整性。只容许已知的类型计算 native rewrite
和零结果的 `TraceTrial`。未知/可能有副作用的物理 op、未被 replacement
引用的物理创建、未知 native rewrite、其他 PDL rewrite 形态全部失败。

## 真实生成 PDL 实测

在工作树根目录运行（构建输入由原有 `mlir-pdll -x=mlir` 目标生成）：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
ninja -j 8 -C "$BUILD" pto-pdll-layoutgen
"$BUILD/tools/pto-pdll-layoutgen/pto-pdll-layoutgen" --v3-pattern ExtF4 \
  "$BUILD/lib/PTO/Transforms/VMIPartsTrial.pdl.mlir" /tmp/ptoas-v3-extf.json
"$BUILD/tools/pto-pdll-layoutgen/pto-pdll-layoutgen" --v3-pattern ChannelSplit4 \
  "$BUILD/lib/PTO/Transforms/VMIPartsTrial.pdl.mlir" /tmp/ptoas-v3-split.json
"$BUILD/tools/pto-pdll-layoutgen/pto-pdll-layoutgen" --v3-pattern \
  IntNarrowD2C_i32_ui16_128_SAT \
  "$BUILD/lib/PTO/Transforms/VMIPartsTrial.pdl.mlir" /tmp/ptoas-v3-narrow.json
```

三条命令均退出 0。`ExtF4` 得到 1 个 `pset_b16`、4 个 `vcvt`，共享
同一个 mask 节点，输出顺序为 EVEN0/EVEN1/ODD0/ODD1；
`ChannelSplit4` 得到 4 个 `vdintlv`，输出连线为 c.0/d.0/c.1/d.1；
`IntNarrowD2C_i32_ui16_128_SAT` 得到 2 个 `pset`、2 个 `vcvt`、
1 个 `vor`，后者的三个输入分别来自两次转换及 b16 mask。
另外，`CvtBF16ToF16C_128_A` 的物理 `sat` 属性被标为
`{kind:"rootAttr",name:"saturate"}`，没有伪装成字面量。

全量命令 `pto-pdll-layoutgen --v3 VMIPartsTrial.pdl.mlir OUT.json`
退出 1，诊断指向 `FP4NarrowD2toLS2_E1_128_Default`：生成 PDL
创建了物理 `vbitcast`/`vcvt`，其中部分没有通向 `pdl.replace`。
该规则不能作为完整物理图投影，工具按约定拒绝整个输出；原因和执行
语义需继续调查，不能凭静态片段断言这些节点在运行时被消掉。
对该规则的 N128、E1、无显式 rounding 样本另以
`pto-test-opt - -vmi-to-vpto=vmi-parts-trial=true` 实测，最终 VPTO
包含 2 个 `vbitcast`、2 个 `vcvt`、1 个 `vor`，没有双倍物理指令；
这只证明该样本的最终输出，不改变全量静态投影的拒绝结论。

另用 `--v3-pattern` 对当前生成 PDL 抽样：
`FP4NarrowD4toC_E1_128_Default`、`FP4WidenLS2toD2_E1_1`、
`FP8NarrowBF16E4CC_128_A` 也被拒绝；
`IntNarrowD2C_i16_ui8_128_NOSAT`、`SI8ToF16CD2_128` 投影成功。
这些拒绝的具体原因尚未逐条分类，不能把首个 FP4 游离创建当成
全量 v3 的唯一阻断点。
新增 `UnsignedViewUI16I32CD2_256` 规则也被 `--v3-pattern` 拒绝。
生成 PDL 中每个 `WidenUnsignedViewPart` 叶子都出现两组
`vcvt/vbitcast` 创建，只有后一组接到 `pdl.replace`；其 17 格
trial 的最终 VPTO 已逐格与 direct/legacy 做完整字节对比，静态投影
仍不应把游离创建默默漏计。

另以 LLVM 19 的 `mlir-opt --convert-pdl-to-pdl-interp
VMIPartsTrial.pdl.mlir -o /tmp/ptoas-recon-vmi-pdl-interp.mlir` 试验，
命令退出 0；输出中的部分 `pdl_interp.record_match.generatedOps`
仍列有重复的 `vcvt/vbitcast`，例如生成 rewriter `_17` 的列表含
8 个 `vcvt` 和 8 个 `vbitcast`。这些匿名 rewriter 尚未逐一映射回
TD 名称，但足以说明直接读取 `generatedOps` 不能自动解决重复创建
的成本计数问题。

`test/lit/vmi_new/vmi_pdll_layoutgen_v3.pto` 对前述成功投影的真实图的节点、
端口和计数作断言；独立负例还验证游离物理创建、未知 op 和未知
native rewrite 被拒绝。此版本不接入布局分配器，也没有权重、延迟、
寄存器成本或物理类型宽度的结论。
