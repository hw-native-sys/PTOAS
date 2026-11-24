<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# S4 剩余 36 条阻塞：逐族 gap list（带锚点核实）

状态：**文档；不改代码、TD 或产物**。本文取代 S4-step8 的
[stop-report](S4-step8-drive-batches-2-4-findings.md) §3 里那张概括表，逐族给出
**op 已有什么（带行号）/ 声明要补什么 / 证据 / 验证方式**。

- 权威树：`feature/vmi-layout-solver-cost-rework`，HEAD `fe0f9b692`，工作区
  `.work/upstream-port/workspaces/port-upgrade-recon`（HEAD 与任务给定一致）。
- 计数口径（本文核实）：`VMICastConvertRules.td` 有 **144** 个 `def R_`；
  **61** 条带 `emitExpr`（TD 与 `data/process/form-a-declarations.json` 的 61 条**集合相同**，
  无 TD-only / JSON-only 差集）；其中 **25** 条已由 `isStepTableDrivenRule`
  （`VMIRuleEmitter.cpp:3305-3330`）切到 step table；**36** 条仍是声明齐全、但走
  `evalEmit` 旧分派（本文六族）。
- 本文证据等级只有两档：**已核实（带 file:line）**、**待查**（无法用当前树定论）。
  凡一行写不出锚点的主张，都标了待查，不写成结论。

## 0. 先更正之前清单里的表述（必读）

这些更正是逐条比对 VPTO op 定义后得到的，后面的族结论都建立在更正之上。

1. **`Vdup.kind` 是错的**。`pto.vdup` 的属性是
   `OptionalAttr<StrAttr>:$position`（`include/PTO/IR/VPTOOps.td:1784-1797`，尤其 :1788）；
   `kind ∈ {ZERO,BROADCAST,IOTA}` 只出现在设计文档
   （`emit-expr-correctness-model.md:139,423`、`representation-spec.md:52,194`）里，不是 op 字段。
   本文用 `position`。注意：对本文 D 族的 2 条规则，旧路线的 `position` 实际传 `nullptr`
   （`VMIToVPTOMaskInternals.cpp:1211-1213`），所以这 2 条**并不缺 position 事实**（见 §4）。
2. **`Vintlv/Vdintlv 的 low/high view` 是错的**。这两个 op **没有 view 入参/属性**：
   `args=(lhs, rhs) -> (low, high)`（`VPTOOps.td:3730-3742`、`:3744-3756`）。
   缺的是“声明用了哪一个**结果**”，不是“op 少了一个 view 参数”。
3. **`Vbitcast` 的“view”只是结果类型**。op 只有 `input` 一个入参
   （`VPTOOps.td:2900-2911`），`=>` 右边就是它全部的类型信息。C 族缺的是声明写不出**中间结果
   的 `VRegType`**，不是 op 少参数。
4. **S4-step7 关于 `R_XF_16_16_C_C` 的说法与 HEAD 不符**。step7
   （`S4-step7-drive-batch1-findings.md:39-41`）说它“有声明但无命中”；HEAD 里
   `R_XF_16_16_C_C` **没有 `emitExpr`**（`VMICastConvertRules.td:315-327`），
   `form-a-declarations.json` 里也没有它（集合差集为空）。step8 的
   （`S4-step8-...:63-65`）“无 emitExpr、无命中”才是对的。
5. **A 族的“Plt 运行期”要分清楚**。运行期 `Plt` 路径确实存在
   （`VMIToVPTOConversionInternals.cpp:883-903` 的 `createRuntimePrefixMask`，由
   `:938-955` 的 `createPrefixMaskForActiveLanes` 在 `activeLanes` 不在静态表时调用），
   但 A 族 10 条规则里，能核到的旧路线**取静态 `PAT_VL`**（见 §1.2）。

## 1. [10] 掩码（Pset pattern / Plt 运行期）

### 1.1 涉及规则清单（10）

`R_TF_32_16_GS`, `R_TF_BF16_F32_GS_ELEM`, `R_TI_16_8_GS_LANE`,
`R_TI_32_8_GS`, `R_XI_16_32_GS_LEGACY`, `R_XI_8_16_GS`,
`R_XI_8_32_GS_LEGACY`, `R_XU_16_32_GS_LEGACY_UU`,
`R_XU_8_16_GS_LEGACY_UU`, `R_XU_8_32_GS_LEGACY_UU`.

### 1.2 op 层面事实

- **op 有 pattern**：`PTO_PsetB16Op`（`VPTOOps.td:1810-1819`）=`arguments (StrAttr:$pattern)`，
  -> `PTO_B16MaskTypeConstraint`；`PsetB8Op:1799`、`PsetB32Op:1825` 同型。
- **op 有运行期掩码**：`PTO_PltB16Op`（`VPTOOps.td:1880-1889`）=`(I32:$scalar) -> (mask, scalar_out)`；
  `PltB8Op:1869`、`PltB32Op:1891` 同型。
- **静态取值域**：`kSupportedPatVLLanes = {1,2,3,4,8,16,32,64,128}`
  （`VMIToVPTOConversionInternals.cpp:22`）；`getStaticPrefixPattern`（同文件 :1001-1009）
  对域内值给 `PAT_VL{n}`，域外返回 `nullopt`。
- **运行期构造**：`createRuntimePrefixMask`（同文件 :883-903）按 mask 粒度建
  `PltB8/16/32`；由 `createPrefixMaskForActiveLanes`（:938-955）在
  `getStaticPrefixPattern` 失败时调用，常量 `activeLanes` 在 :949-950 传入。
- **emitter 实际传**：
  - `emitPatternMask`（`VMIRuleEmitter.cpp:484-487`）-> `createPatternMask`（`VMIToVPTOConversionInternals.cpp:803-823`），
    把 `pattern` 直接当 `PsetB8/16/32` 的 `StrAttr`。
  - `evalGroupSlotTruncElementwise`（`VMIRuleEmitter.cpp:2286-2322`）：
    `pattern = sourceLayout.getSlots()==1 ? PAT_VL1 : PAT_VL8`（:2299-2300），
    `procedures.emitPatternMask(..., pattern)`（:2303-2304），
    再 `plan.steps.push_back(vmiRulePsetStep(sourcePartType, maskType))`（:2311，**丢 pattern**）。
  - `evalExtUIGroupSlot` 的 legacy 支（:2992-3018）：`getStaticPrefixPattern(activeLanes)`
    （:2993），失败即 `notifyMatchFailure`（:2994-2997），成功则
    `createPrefixMaskForActiveLanes`（:3000-3001）+ `vmiRulePsetStep(..., *pattern)`（:3007-3008）。
  - `evalExtSIGroupSlot` 的 legacy 支（:3232-3258）逐行对应 :3233/:3240-3241/:3247-3248。
  - `evalTruncIGroupSlot`（:2620-2740）：`activeLanes = slots * laneStride`（:2670-2672），
    `createPrefixMaskForActiveLanes`（:2673-2674），`vmiRulePsetStep`（:2680）。
- **步记录有 pattern 位**：`VMIRuleEmitStep.maskPattern`（`VMIRuleEmitter.cpp:243`）由
  `vmiRulePsetStep(type, maskType, pattern)`（:280-288）写入；但
  `traceVMIRuleEmit`（:427-462）**不打印** `maskPattern`。

### 1.3 声明当前写了什么

`R_TF_32_16_GS`（`VMICastConvertRules.td:1308`，`emitExpr` :1316；cell `gs*`/`gs*`）：

```text
let %v1 = Pset(bits=32);
ForEach<GSChunks, %p> {
    let %out[%p] = Vcvt(part=EVEN, src=%src[%p], mask=%v1);
}
```

10 条规则的声明形状同构，只有 `bits`/`part`/`Vzunpack` 差异；全部只写 `Pset(bits=...)`，
没有第二参数。

### 1.4 缺的到底是什么

**不是 op 没能力**（`Pset` 有 `pattern`，`Plt` 有运行期能力，见 1.2），是：

- 声明语法**没有 `pattern` 参数**：build-time 校验器只认 `bits`
  （`tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp:628-639`），
  `VMIRuleStepLeaf`（`VMIRuleStepInterpreter.cpp:70-81`）里没有 `pattern` 字段，
  `driveSteps` 的 Pset 分支（`VMIRuleEmitter.cpp:3453-3469`）无条件
  `procedures.emitAllTrueMask`（:3460）——即使声明写了 pattern 也读不到。
- **pattern 依赖绑定布局**：A 族 10 条的 TD 都写 `srcLayout = GS<8, 8>`（例 `VMICastConvertRules.td:1312-1313`；
  类是 `VMICommon.td:108-111`），匹配时按通配 `gs*` 处理
  （`layoutPatternMatches` 的 `gs*` 分支 `VMIRuleEmitter.cpp:816-838`），
  所以 `PAT_VL1/PAT_VL8`（:2299-2300）以及 `PAT_VL{slots*laneStride}`
  （:1001-1009）是**运行期布局事实**，不是一个每条规则固定的常量。
- 运行期 `Plt` 分支没有叶子：closed vocabulary 的 `canonicalTraceOp`
  （`VMIRuleEmitStepsEmitter.cpp:592-603`）不含 `Plt`；`isStepLeafSupported`
  （`VMIRuleEmitter.cpp:3333-3335`）也不含。

### 1.5 最小补法（示意）

- **静态 pattern**：声明加第二种参数，例如
  ```text
  let %v1 = Pset(bits=32, pattern=PAT_VL8);
  ```
  或让 `pattern` 接受一个布局表达式 `Pset(bits=32, pattern=Prefix(slots * laneStride))`。
  需要：`VMIRuleStepLeaf` 增 `pattern`；`vmiRuleStepMakeStep`/`driveSteps` 把它转成
  `VMIRuleEmitStep.maskPattern`；Pset 分支改调 `procedures.emitPatternMask`。
- **运行期 pattern**：新增叶子，例如
  ```text
  let %m1, %sc = Plt(activeLanes);
  ```
  需要：`canonicalTraceOp` 加 `Plt`；解释器按 mask 粒度建 `PltB8/16/32` 并绑定
  `mask`（`scalar_out` 作为中间值）。
- **检查器配合**：C7 现在只对账 `(op, part)` 多重集
  （`VMIRuleStepInterpreter.cpp:584-630`），Pset 的 `pattern` 不在 `[VMI-RE]` 里
  （`VMIRuleEmitter.cpp:444-461`）。要让“pattern 写错”可被检查，必须给
  `[VMI-RE] step` 增 `pattern=` 字段并纳入 C7。

### 1.6 验证方式

由 `isStepTableDrivenRule`（`VMIRuleEmitter.cpp:3305-3330`）把这 10 条加入白名单后：

1. 对 `test/lit/vmi_new` + `test/lit/vpto` 的 **1250** 个 `.pto`
   （620 + 630，已 find 计数）跑
   `-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment
   -pto-validate-vmi-layout-ir -vmi-to-vpto`，与切前 oracle 做**逐字节**比较
   （同 S4-step8 `S4-step8-...:35-42`）。
2. `lit`：2016 discovered / 53 failed，失败集合与 `/tmp/base_fails.txt` **逐名相同**。
3. 生成表（35 个 `vmi-rule-tables/*.gen.inc`）允许且只允许
   `VMIEmitSteps*.gen.inc` 变化；`VMIRuleTable.gen.inc` 必须逐字节不变。
4. `--check-declared-emitted` 61/61、`--check-emit-steps` 57->61、
   `--check-golden` 61/61。

### 1.7 置信度

- 旧路线取静态 `PAT_VL`（`evalGroupSlotTruncElementwise:2299-2300`、
  `evalExtUIGroupSlot:2993`、`evalExtSIGroupSlot:3233`）：**已核实**。
- 运行期 `Plt` 机制（`Internals:883-903/938-955`）：**已核实**。
- **待查**：`R_TI_16_8_GS_LANE` / `R_TI_32_8_GS` 的 `gs*` 通配在 1250 语料里是否存在
  `slots*laneStride ∉ kSupportedPatVLLanes` 的实例、从而真走到 `Plt`。代码路径存在，
  语料绑定分布本文未逐实例统计。

## 2. [5] unpack（`Index:$part`）

### 2.1 涉及规则清单（5）

`R_XI_16_32_GS_DENSE`, `R_XI_8_32_GS_DENSE`, `R_XU_16_32_GS_DENSE`,
`R_XU_8_16_GS_DENSE`, `R_XU_8_32_GS_DENSE`.

### 2.2 op 层面事实

- `PTO_VsunpackOp`（`VPTOOps.td:3688-3700`）=`args (PTO_VectorType:$src, Index:$part)`
  -> `PTO_VectorType:$result`。
- `PTO_VzunpackOp`（`VPTOOps.td:3702-3714`）同型。
- **emitter 实际传**：
  - `evalExtUIGroupSlot` 的 dense 支（`VMIRuleEmitter.cpp:2969-2979`）->
    `emitExtUIDenseGroupSlotPart`（:2798-2840）：`while currentBits < resultBits`（:2810）
    链式建 `VzunpackOp(nextType, current, part)`（:2822-2825），
    `part = arith::ConstantIndexOp(loc, 0)`（:2820-2821），
    最后 `emitBitcast(current, resultType)`（:2833-2838）。
  - `evalExtSIGroupSlot` 的 dense 支（:3209-3219）-> `emitExtSIDenseGroupSlotPart`（:3078-3120）：
    `while currentBits < resultBits`（:3090），`VsunpackOp(nextType, current, part)`（:3102-3105），
    `part = arith::ConstantIndexOp(0)`（:3100-3101）。
  - 过程库入口 `emitUnpackToNextCarrier(...)`（:530-534）->
    `unpackToNextCarrier`（`VMIToVPTOMaskInternals.cpp:1677-1689`），`partIndex` 在 :1686-1687 变成 `ConstantIndexOp`。

### 2.3 声明当前写了什么

`R_XI_16_32_GS_DENSE`（`VMICastConvertRules.td:1920`，`emitExpr` :1929）：

```text
ForEach<GSChunks, %p> {
    let %out[%p] = Vsunpack(%src[%p]);
}
```

`R_XU_8_32_GS_DENSE`（:1751，`emitExpr` :1762）有 ratio-4 链：

```text
ForEach<GSChunks, %p> {
    let %v1 = Vzunpack(%src[%p]);
    let %out[%p] = Vzunpack(%v1);
}
```

### 2.4 缺的到底是什么

**op 有 `part`**（`Index`，2.2），声明**没写**；并且解释器**根本没有 unpack 叶子**：

- 声明只有 source，没有 `part`（legacy 恒为常量 0）。
- `isStepLeafSupported`（`VMIRuleEmitter.cpp:3333-3335`）只认
  `Pset/Vcvt/Vbitcast/Vor`；`driveSteps`（:3359-3551）没有 unpack 分支。
- 中间结果的 `VRegType`（每次翻倍）也没在声明里，但 legacy 是从绑定推的
  （`getDataLanesPerPart` + `currentBits*2`，:2810-2819 / :3090-3099），所以类型本身**可推导**，
  不是主要缺口。

### 2.5 最小补法（示意）

- 声明写 `part`：
  ```text
  let %v1 = Vzunpack(%src[%p], part=0);
  ```
  步记录的 `part` 现在是 Vcvt 的“part token”字符串（`VMIRuleStepLeaf.part`，
  `VMIRuleStepInterpreter.cpp:72`；trace 的 `part=` 同名字段）；unpack 的 `part` 是
  `Index` **操作数**，需要区分（例如步记录另开 `elemPart=` 或把它渲染成 `pos1`）。
- 解释器加 `Vzunpack/Vsunpack` 分支：按绑定推 `nextType`（照抄
  `emitExtUIDenseGroupSlotPart:2810-2819`），`part` 用 `arith::ConstantIndexOp`，
  链尾用 `procedures.emitBitcast`。
- 检查器：`VMIRuleEmitStepsEmitter.cpp:592-603` 的 `canonicalTraceOp` 已含
  `Vzunpack/Vsunpack`，所以 build-time 语法已认识；只需 B11 的
  `OPERAND_SIGNATURES` 为它们补 `part` 角色（现行签名见
  `S4-step4-operand-arity-findings.md:22-27`，只写了 `{Src0}`）。

### 2.6 验证方式

同 §1.6（1250 `.pto` 逐字节 + lit 失败集 + 生成表 + 三个 checker）。

### 2.7 置信度

**已核实**：op 的 `part`（`VPTOOps.td:3691/3705`）、emitter 恒传 0
（`VMIRuleEmitter.cpp:2820/3100`）、解释器缺叶子（:3333-3335）。

## 3. [13] 视图（结果类型）

### 3.1 涉及规则清单（13）

- packed-bf16 4 条：`R_TF_BF16X2_F4_C_LS4`, `R_TF_BF16X2_F4_D2_LS2`,
  `R_TF_BF16X2_F4_D4_C`, `R_XF_8_32_LS4_C_F4`。
- ExtUI legacy 有符号视图 9 条：`R_XU_16_32_GS_LEGACY_{UI,IU,II}`、
  `R_XU_8_16_GS_LEGACY_{UI,IU,II}`、`R_XU_8_32_GS_LEGACY_{UI,IU,II}`。

### 3.2 op 层面事实

- `PTO_VbitcastOp`（`VPTOOps.td:2900-2911`）：`args (PTO_VectorType:$input)`
  -> `PTO_VectorType:$result`。**唯一类型信息就是 result 类型**。
- `PTO_VcvtOp`（:2869-2881）：`(input, mask, OptionalAttr<StrAttr>:$rnd, :$sat, :$part)`
  -> `PTO_VectorType`。
- **emitter 实际传**：
  - `R_TF_BF16X2_F4_C_LS4` -> `evalNarrowLaneStrideSingle`（`VMIRuleEmitter.cpp:2114-2156`）：
    `sourceIsPacked = isPTOBF16x2Type(sourceVMIType.getElementType())`（:2122-2123），
    `viewType = vmiRuleNarrowSourceViewType`（:2124；定义 :2103-2111，元素翻倍为 bf16），
    先 `procedures.emitBitcast(source, viewType)`（:2139-2145）再 `emitVcvt`（:2147-2148）。
    `isPTOBF16x2Type` = `isa<BF16x2Type>`（`lib/PTO/IR/PTOTypeUtils.cpp:43`）。
  - `R_TF_BF16X2_F4_D2_LS2` / `R_TF_BF16X2_F4_D4_C` -> `evalNarrowWithParts`（:2158-2245）：
    同样先 `emitBitcast(sourcePart, viewType)`（:2216-2223），`sourceIndex = partIndex*(sourceCount/sourceFactor)+chunk`（:2212-2213）。
  - `R_XF_8_32_LS4_C_F4` -> `evalPackedWidenLaneStrideSingle`（:2076-2101）->
    `createRuleVcvtResult`（:2001-2033）：`packedBf16x2`（:2009）为真时
    `vcvtType = VRegType(count*2, bf16)`（:2012-2014），先建 `VcvtOp(vcvtType)`（:2018-2022），
    再 `VbitcastOp(resultType)`（:2027-2030）。
  - ExtUI legacy -> `emitExtUIVcvt`（:2753-2796）：源元素非 unsigned 时
    `emitBitcast(source, vcvtSourceType)`（:2761-2770）；结果元素非 unsigned 时
    `emitBitcast(converted, resultType)`（:2789-2794）。调用点 `evalExtUIGroupSlot:3009-3017`。

### 3.3 声明当前写了什么

`R_XF_8_32_LS4_C_F4`（`VMICastConvertRules.td:289`，`emitExpr` :306）：

```text
let %v1 = Pset(bits=8);
ForEach<ResultChunks, %c> {
    let %v2 = Vcvt(part=P0, src=%src[%c], mask=%v1);
    let %out[%c] = Vbitcast(%v2);
}
```

`R_XU_16_32_GS_LEGACY_IU`（:1703，`emitExpr` :1714）——注意
`%v2 = Vbitcast(%v1)` 是对 **mask** 的 bitcast，是死值：

```text
let %v1 = Pset(bits=16);
let %v2 = Vbitcast(%v1);
ForEach<GSChunks, %p> {
    let %out[%p] = Vcvt(part=EVEN, src=%src[%p], mask=%v1);
}
```

`R_TF_BF16X2_F4_C_LS4`（:1051，`emitExpr` :1059）也是 `let %v2 = Vbitcast(%v1);` 的死 mask 视图：

```text
let %v1 = Pset(bits=16);
ForEach<ResultChunks, %c> {
    let %v2 = Vbitcast(%v1);
    let %out[%c] = Vcvt(part=P0, src=%src[%c], mask=%v1);
}
```

### 3.4 缺的到底是什么

**op 没缺参数**，是声明写不出**中间结果/中间来源的 `VRegType`**：

- 对 `R_XF_8_32_LS4_C_F4` / `R_XU_*_LEGACY_UI/II`：`Vbitcast` 的 result 是中间值
  （不是 `%out` 槽），声明没给它类型。
- 对 `R_TF_BF16X2_F4_*` / `R_XU_*_LEGACY_IU`：真正的 bitcast 在**源**上
  （`emitBitcast(source, viewType)`），但声明只写了一个**死 mask 视图**
  `Vbitcast(%v1)`（`VMIRuleEmitStepsEmitter.cpp:868-891` 明确豁免 mask-view bitcast 的
  “死值”检查），源视图缺失。
- 解释器明确拒绝这种中间类型：`resolveResultType`（`VMIRuleEmitter.cpp:3388-3413`）
  在“没有槽 + 消费者是 `Vbitcast`”时直接 `failure()`（:3407-3409，注释 :3389-3390）。
  也就是说**声明语言今天无法表达中间视图**，不是 emitter 不支持。

### 3.5 最小补法（示意）

- 给 `Vbitcast`/`Vcvt` 增加一个类型参数，例如
  ```text
  let %v2 = Vcvt(part=P0, src=%src[%c], mask=%v1, type=bf16x2);
  let %out[%c] = Vbitcast(%v2, type=bf16x2_result);
  ```
  对 IU 型把 bitcast 画在源上：`let %b = Vbitcast(%src[%c], type=bf16x2);`。
- 步记录需要新字段（暂称 `viewType=`/`type=`），build-time 渲染器
  （`VMIRuleEmitStepsEmitter.cpp:1279-1301`）是通用 `name=value`，加字段即可；
  `driveSteps` 的 `resolveResultType` 要在有类型声明时直接返回它，
  `Vbitcast` 分支（:3493-3510）按声明类型建 op。
- 检查器：C7/operand 对账需把 `viewType` 也纳入；否则“写错视图类型”仍不可判
  （模型 §2.2 `Vbitcast` 行也把“源/结果视图由 cell 决定、声明不写”列为缺口，
  `emit-expr-correctness-model.md:134`）。

### 3.6 验证方式

同 §1.6。另建议在切这族前先补一条能命中 `R_TF_BF16X2_F4_C_LS4` 等四个 packed
方向的 lit 用例，否则该族的字节比较是空验证。

### 3.7 置信度

- 三条 packed-bf16 路径与 ExtUI 视图路径：**已核实**。
- ExtUI 的 9 条里，哪几条在语料中真命中：**待查**（本文只核实了代码分支与规则谓词
  `P_GsLegacyShape`（`VMIRuleEmitter.cpp:1455-1457`）的形态）。
- 中间 `VRegType` 的**展示拼写**（例如 `bf16x2` vs 元素数×bf16）本文未定，**待查**。

## 4. [2] Vdup.position / Vintlv·Vdintlv 两结果

### 4.1 涉及规则清单（2）

`R_TF_BF16_F32_GS_REDUCE`（variant `gs_bf16_reduce`）、`R_XF_BF16_F32_GS`。

### 4.2 op 层面事实

- `PTO_VdupOp`（`VPTOOps.td:1784-1797`）：`(AnyType:$input, PTO_MaskTypeConstraint:$mask,
  OptionalAttr<StrAttr>:$position) -> PTO_VectorType:$result`。**属性名是 `position`**。
- `PTO_VintlvOp`（:3730-3742）：`(lhs, rhs) -> (low, high)`，无 view 参数。
- `PTO_VdintlvOp`（:3744-3756）：`(lhs, rhs) -> (low, high)`，同上。
- **emitter 实际传**：
  - `R_XF_BF16_F32_GS` -> `evalBf16PairWidening`（`VMIRuleEmitter.cpp:1715-1768`）：
    `procedures.emitZeroVector`（:1731-1733；过程 `createZeroVector`，
    `VMIToVPTOMaskInternals.cpp:1202-1215`，其中 `VdupOp(..., /*position=*/nullptr)` :1211-1213），
    `create<VintlvOp>(zero, sourcePart)`（:1745-1748），
    `resultsPerSource>1 ? Both : Low`（:1742-1743），`pair.getLow()`（`interleaved.emplace_back(pair.getLow(), pair.getHigh())` :1749）。
  - `R_TF_BF16_F32_GS_REDUCE` -> `evalGroupSlotBf16Reduce`（:2328-2370）：
    `createZeroVector(carrierType)`（:2339-2340），每 carrier `emitBitcast`（:2349-2350）、
    `create<VdintlvOp>(carrier, zero)`（:2355-2357），
    `vmiRuleVdintlvStep(carrierType, High, rhsIsZero=true)`（:2358-2360），
    消费 `pair.getHigh()`（:2362）。
- **步构建器已带 view**：`vmiRuleVintlvStep`/`vmiRuleVdintlvStep`（:324-352）写
  `step.view`；`VMIRuleEmitStep.view`（:241）；trace 也打印 `view=`
  （`traceVMIRuleEmit` :453-454，`vmiRuleViewToken` :403-413）。

### 4.3 声明当前写了什么

`R_XF_BF16_F32_GS`（`VMICastConvertRules.td:1200`，`emitExpr` :1212；cell `GS<8,8>`）：

```text
let %v1 = Pset(bits=16);
let %v2 = Vdup(0, %v1);
ForEach<GSChunks, %p> {
    let %v3 = Vintlv(%v2, %src[%p]);
    let %out[%p] = Vbitcast(%v3);
}
```

`R_TF_BF16_F32_GS_REDUCE`（:1281，`emitExpr` :1296）：

```text
let %v1 = Pset(bits=16);
let %v2 = Vdup(0, %v1);
ForEach<GSChunks, %p> {
    let %v3 = Vbitcast(%src[%p]);
    let %v4 = Vdintlv(%v3, %v2);
    let %out[%p] = Vbitcast(%v4);
}
```

### 4.4 缺的到底是什么

- **不缺 `position`**：这 2 条的旧路线 `position=nullptr`（4.2），声明
  `Vdup(0, %v1)`（标量 0 + mask）与之一致。
- **缺的是 interleave 用了哪个结果**：`Vintlv` 走 low（`evalBf16PairWidening:1749/1742-1743`），
  `Vdintlv` 走 high（`evalGroupSlotBf16Reduce:2362/2358-2360`）。声明
  `let %v3 = Vintlv(...)` **只绑一个值**，没有 low/high 选择子；
  `VMIRuleStepLeaf`（`VMIRuleStepInterpreter.cpp:70-81`）没有 `view` 字段，
  `driveSteps` 也不会建两结果 op。
- op 是两结果（`VPTOOps.td:3735/3749`），所以这是**声明语法没把已有结果写出来**，
  不是 op 缺能力。

### 4.5 最小补法（示意）

- 声明加结果选择，例如
  ```text
  let %lo, %hi = Vintlv(%v2, %src[%p]);
  ... 消费 %lo ...            // 或 Vintlv(...).low / .high
  ```
  `Vdintlv` 同理。
- 步记录加 `view=low|high`，`driveSteps` 在 `Vintlv/Vdintlv` 分支建两结果 op 并按
  `view` 取 `pair.getLow()/getHigh()`（照抄 :1749 / :2362 的取法）。
- 检查器：trace 已有 `view=`（:453-454），C7 可立即把它纳入对账；无需扩 trace 字段。

### 4.6 验证方式

同 §1.6。

### 4.7 置信度

**已核实**（op 字段、旧路线取法、trace 字段）。更正：见 §0.1/§0.2。

## 5. [5] Vor 折叠的 source-index

### 5.1 涉及规则清单（5）

`R_TF_32_16_D2_C`, `R_TF_32_8_D2_LS2`, `R_TF_32_8_D4_C`,
`R_TI_32_16_D2_C`, `R_TI_32_8_D2_LS2`.

### 5.2 op 层面事实

- `pto.vor` = `PTO_BinaryVecOp<"vor">`（`VPTOOps.td:2649`；类 :2619-2631）：
  `(lhs, rhs, mask) -> result`。op 本身没有任何“source-index”参数。
- **emitter 实际传**（两个 partial 来自**不同** source chunk）：
  - `R_TF_32_16_D2_C` -> `evalNarrowWithVor`（`VMIRuleEmitter.cpp:1667-1711`）：
    `evenSource = sourceParts[chunk]`（:1691），
    `oddSource = sourceParts[chunk + resultCount]`（:1692），再 `VorOp(even, odd, resultMask)`（:1704-1707）。
  - `R_TF_32_8_D2_LS2` / `R_TF_32_8_D4_C` -> `evalNarrowWithParts`（:2158-2245）：
    `sourceIndex = partIndex*(sourceCount/sourceFactor)+chunk`（:2212-2213），
    `VorOp` 折叠 :2234-2242。
  - `R_TI_32_16_D2_C` / `R_TI_32_8_D2_LS2` -> `evalTruncIFactor`（:2604-2614）->
    `evalTruncIFactorBody`（:2517-2599）：`interleavedSourceParts`（:2549-2551，d2->c 为真），
    `sourceIndex = partIndex*resultCount + chunk`（:2573-2577），`VorOp` 折叠 :2588-2595。

### 5.3 声明当前写了什么

`R_TF_32_16_D2_C`（`VMICastConvertRules.td:352`，`emitExpr` :363；cell `D<2>`->`C`）：

```text
let %v1 = Pset(bits=32);
ForEach<ResultChunks, %c> {
    let %v2 = Pset(bits=16);
    let %v3 = Vcvt(part=EVEN, src=%src[%c], mask=%v1);
    let %v4 = Vcvt(part=ODD, src=%src[%c], mask=%v1);
    let %out[%c] = Vor(%v3, %v4, mask=%v2);
}
```

`R_TF_32_8_D2_LS2`（:430，`emitExpr` :444）两个 `Vcvt` 也都写 `%src[%c]`。

### 5.4 缺的到底是什么

**op 不缺能力**（`Vor` 无 index 参数），缺的是**声明写不出第二个 source chunk**：

- 结果槽表达式**支持加法**（`slot=%n+%c`，TD 例 `R_XI_16_32_D2_D4` :1878；
  `encodeSlotExpr` `VMIRuleEmitStepsEmitter.cpp:1268-1277`），
- 但 source 操作数只支持**单个循环索引**：`refi:src[<index>]`
  （`VMIRuleEmitStepsEmitter.cpp:82-86` 的编码约定；
  `driveSteps.resolveOperand` 要求 `indexName == decl->index`，
  `VMIRuleEmitter.cpp:3426-3442`，尤其 :3434）。
- 所以 `%src[%c]` 无法写成 `%src[%c + %n]` / `%src[partIndex*resultCount + %c]`。

### 5.5 最小补法（示意）

- 允许 source 索引同槽一样是加法表达式，例如
  ```text
  let %v3 = Vcvt(part=EVEN, src=%src[%c],        mask=%v1);
  let %v4 = Vcvt(part=ODD,  src=%src[%c + %n],   mask=%v1);
  ```
  或显式 `src=%src[partIndex*resultCount + %c]`。
- 步记录 `src=refi:src[...]` 的方括号内容要能解析加法（复用 `VMIRuleSlotTerm` 的
  `VMIRuleStepEvalSlotTerm` 逻辑，`VMIRuleStepInterpreter.cpp:369-392`）；
  `resolveOperand` 去掉“索引必须等于 `decl->index`”的限制。
- 检查器：`resolveValue`（`VMIRuleEmitStepsEmitter.cpp:712-743`）的
  `E_FREE_VALUE` 现在只验证索引名在作用域内；加法项也要同样验证，
  否则拼错会静默变成 free value。

### 5.6 验证方式

同 §1.6。

### 5.7 置信度

**已核实**（三条旧路线的 source-index 公式 + 声明/解释器的单索引限制）。
每个规则在语料里的命中分布本文未逐条统计，但 S4-step8 的整语料 IR diff 已证明
这 5 条的声明与 emitter 不一致。

## 6. [1] R_XI_16_32_D2_D4 的发射顺序

### 6.1 涉及规则清单（1）

`R_XI_16_32_D2_D4`.

### 6.2 op 层面事实

- 旧路线 `evalEvenOddPartMajor`（`VMIRuleEmitter.cpp:1570-1600`）是 **part-major**：
  `for (StringRef part : {"EVEN", "ODD"}) { for (Value source : sourceParts) ... }`
  （:1587-1598），先所有 chunk 的 EVEN，再所有 chunk 的 ODD；
  result 依次入 `plan.results`（:1589-1596）。
- 每个 op 仍是 `Vcvt(part=EVEN/ODD, src, mask)`（:1590），**op 集合不变**，
  变的只是**发射先后**。

### 6.3 声明当前写了什么

`R_XI_16_32_D2_D4`（`VMICastConvertRules.td:1864`，`emitExpr` :1872；cell `D<2>`->`D<4>`）：

```text
let %v1 = Pset(bits=16);
ForEach<SourceChunks, %c, %n> {
  let %out[%c] = Vcvt(part=EVEN, src=%src[%c], mask=%v1);
  let %out[%n + %c] = Vcvt(part=ODD, src=%src[%c], mask=%v1);
}
```

这是 **chunk-major**：每轮先 EVEN 后 ODD（:1875-1878）。

### 6.4 缺的到底是什么

**op 没缺任何参数**，SSA 同构；缺的是**调度/顺序**这一维的声明能力。
S4-step8（`S4-step8-...:61`）明确写“SSA is isomorphic but not byte-identical”。

### 6.5 最小补法（示意）

两条路，二选一：

1. **声明改 part-major**，例如允许两个顺序 `ForEach`：
   ```text
   ForEach<SourceChunks, %c> { let %out[%c] = Vcvt(part=EVEN, src=%src[%c], mask=%v1); }
   ForEach<SourceChunks, %c> { let %out[Size(SourceChunks) + %c] = Vcvt(part=ODD, src=%src[%c], mask=%v1); }
   ```
   但现行语法“至多一个 `ForEach`”（`symbolicStepCount` 对第二个量词报
   `E_FOREACH_CARDINALITY`，`VMIRuleEmitStepsEmitter.cpp:895-899`），需要先放开。
2. **声明不动，解释器按 part-major 调度**：`driveSteps` 对
   `ForEach<SourceChunks>` 内“同一 build 的 EVEN/ODD 叶子”按 part 外提。
   这会让“声明顺序”不再是发射顺序，需要写进规范。

推荐 1（声明即顺序），因为它和 §1.6 的“声明决定 IR”原则一致。

### 6.6 验证方式

同 §1.6，重点看这 1 条的 `.pto`（`test/lit/vmi_new` + `test/lit/vpto`）是否逐字节相同；
若走 2，还要保证其它 24 条已切换规则的发射顺序不变。

### 6.7 置信度

- 旧路线 part-major（:1587-1598）与声明 chunk-major（TD :1875-1878）：**已核实**。
- **待查**：维护者偏好 6.5 的哪一种补法（本文不替设计裁决）。

## 7. 无 `emitExpr` 仍走旧分派的规则总览

统计口径来自 `VMICastConvertRules.td` 的 144 个 `def R_`：其中 5 条
`let executable = 0`（TD-only），其余 139 条是可执行（selectable）行，
与生成表 `VMIRuleTable.gen.inc` 的 139 行一致。更细的代码路径逐条对
`VMIRuleEmitter.cpp:3553-3828` 核实。

| 分类 | 数量 | 原因 |
|---|---:|---|
| 有 `emitExpr`（= JSON 61 条） | 61 | 其中 25 已 driven（:3305-3330），36 见 §1–§6 |
| 无 `emitExpr` 且 selectable | 78 | 声明还没写；**78 条当前都有 `evalEmit` 分支** |
| 无 `emitExpr` 且 `executable = 0` | 5 | TD-only coverage/solver 记录，不是表中的行 |

- **78 条 selectable 的原因**：不是“没有 emitter”。把 78 条 id 与
  `evalEmit`（:3553-3828）逐条交叉，78 条全部命中了某个分支；
  它们继续走旧分派的原因是**缺 form-A 声明**，不是缺 emitter 计划。
  按 op 分布：`pto.vmi.extf` 21、`truncf` 20、`fptosi` 11、`trunci` 7、
  `extsi` 6、`extui` 6、`sitofp` 4、`fptoui` 3。
- **5 条 TD-only 名单**：`R_XF_8_16_LS2_C_ANY`、`R_XF_8_16_D2_D4`、
  `R_FPI_WIDEN_FACTOR`、`R_FPI_NARROW_4X`、`R_SWC_IDENTITY`。
  原因见 TD 头注释 `VMICastConvertRules.td:41-99`：
  `R_FPI_WIDEN_FACTOR`/`R_FPI_NARROW_4X`/`R_XF_8_16_*` 的元素对不在
  VMI conversion contract 内（coverage/solver only）；
  `R_SWC_IDENTITY` 的 `same-width-cast` 是没有 `VMIRuleOpClass` 拼写的 solver 伪 op。
- **无命中**：`R_XF_16_16_C_C`（selectable、在 78 里、无 `emitExpr`，见 §0.4）。
  `evalEmit` 把它路由到 `evalSameWidth`（:3591-3593），但无 `.pto` 命中，
  所以切到 step table 时无法做字节比较，不能算进 25/61。

## 8. 剩余与下一步

1. §1–§6 每族的“最小补法”都要**同时**改四处才可能切数据驱动：
   (a) 声明语法/build-time 解析器（`VMIRuleEmitStepsEmitter.cpp`），
   (b) 步表 schema / `VMIRuleStepLeaf`（`VMIRuleStepInterpreter.cpp:70-81`），
   (c) `driveSteps` 叶子与类型解析（`VMIRuleEmitter.cpp:3359-3551`），
   (d) `[VMI-RE]` trace 与 C7 对账（A 族需加 `pattern`；其余族 trace 字段已够）。
2. 建议顺序：D（view 已有 trace 字段）-> A（静态 pattern）-> B（新叶子）->
   E（source 加法索引）-> F（调度）-> C（中间类型，改动最大、且需要新 lit 命中）。
3. 每切一族都按 §1.6 的 1250 `.pto` 逐字节 + lit 失败集 + 35 生成表 + 三个 checker 收口；
   任一族失败即回退该族白名单，不删 `evalEmit` 分支。
4. 本文是文档交付，未改代码/TD/产物。工作区保持绿色（见 commit 说明）。
