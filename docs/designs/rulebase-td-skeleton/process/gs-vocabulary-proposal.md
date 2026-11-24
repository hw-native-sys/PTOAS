<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the LICENSE in the root of the software repository for the full text of the License.
-->

# GS（group-slot）词表提案（形态 A 扩展，草案待审）

> Status: **§2.1 解禁已获批准并落地**（DEC-13 / DEC-15 / DEC-16 / DEC-17，owner=user）。
> 本文其余内容仍是提案与建议；文中的 `emitExpr` 锚点已在工具侧可用，7 条单骨架 GS 规则现为
> dag witness（`--scan-form-a` 的 `structural-layout` 14 → 0）。
>
> **词表收敛（DEC-12）、GS domain 改名（DEC-14）与解禁（DEC-15），owner=user，均已批准**：GS 循环
> domain 定名为 **`GSChunks`**（沿革：`Groups` → `CarrierParts`（DEC-12）→ `GSChunks`（DEC-14））；
> 它已从 `ON_DEMAND_DOMAINS` 进入 `form_a.py` 的 `BINDING_DOMAINS`，`ForEach<GSChunks, %p>` 合法。
> `Groups`/`Slots`/`slots`/`laneStride` 仍是**布局事实**（只进 mask 与尺寸计算），由
> `STRUCTURAL_DOMAINS` 拒绝作循环 domain（`E_STRUCTURAL_FOREACH`）。历史名/备选名
> `CarrierParts`（已被 `GSChunks` 取代）、`GroupCarrierParts` / `GSParts` 仅作沿革记录。
>
> **命名统一（DEC-13.2）**：本文与 TD 一律用机器字段名 **`slots`** 与 **`laneStride`**；TD 类
> `class GS<int g, int slots, int laneStride = 1>` 已完成参数改名，生成表逐字节不变。
>
> **GS 视图拼写（DEC-13.1）**：工具侧三个原子 `gs*` / `gsfit(s)` / `GS_IDENT_2_4_8` 已合并为唯一
> 规范原子 `gs*`：`sources._canon_anonymous` 的三个 kind 全部投影为 `gs*`，
> `domains.expand_layout_atom` 只保留 `gs*` → 全部 pinned `gs(...)` 锚点的展开。
>
> **多骨架路线（DEC-16）**：7 条多骨架 GS 规则采用**收紧 `gs*` 匹配**（不新增
> `groupSlotShapeVariant` 轴），按 dense/legacy/carrier/variant 拆 def。
>
> **trace 扩展（DEC-17）**：`[VMI-RE]` step 将补 `slots`/`numGroups` 与 operand id，使 C5/C7/C8 可判。
>
> 目标：让 form-A scan 里 **14 条 structural-layout GS cast 规则**（`form-a-scan.json`
> 的 `reportReasons.structural-layout = 14`，另有 60 条 requirement）能用**形态 A**
> 的 `emitExpr` 表达，从而把 `structural-layout` 从 14 条规则降到 0（不含无 trace 的 GS 规则）。
> 本提案**不改变发射行为**；落地时仍需用 lit 失败集 + 生成表 md5 证明零差异。
>
> 权威与输入：
> * 形态 A 闭集：[representation-spec.md](representation-spec.md)（§1.3 叶子 / §1.4 domain / §1.5 视图 / §3 C0–C9）。
> * 现状分类：[form-A-feasibility-report.md](form-A-feasibility-report.md) §6（14 条 structural-layout 是
>   "cleanest vocab target"，预计移动 74 units）与 §5。
> * trace：[tools/vmi-rulegen/data/process/emission-inventory.json](../../../../tools/vmi-rulegen/data/process/emission-inventory.json)
>   （14 条的 `emitted[].steps` 只有 `(op, part)`）。
> * 发射器实现：`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` 的 GS handler 与 `evalEmit` 分派。
> * layout schema：`lib/PTO/Transforms/VMI/rules/VMICommon.td` 的 `GS<g,slots,laneStride>` / `GSFit` / `GS_IDENT`。
> * 参数化背景：[A6-gs-parameterization-findings.md](../A6-gs-parameterization-findings.md)（`gs*` wildcard、
>   slots/laneStride 是绑定事实而非规则键）。
> * 组-槽映射的证据注释：`test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto:11-17`。

## 0. 结论速览

| 问题 | 提案答案 |
|---|---|
| domain 怎么写 | 新增/解禁 **`GSChunks`**（DEC-14 由 `CarrierParts` 改名，`CarrierParts` 为历史名，见 §2.1）作为唯一的 `ForEach` domain，下标 = **物理载体 part**，大小 `P = numGroups / slots`（对齐：`part = floor(g / slots)`）。`Groups`/`Slots`/`slots`/`laneStride` **不作** domain，作布局事实（`slots` 另作 `Pset` 的 typed 事实）。**当前仍是按需，见文首状态**。 |
| 视图 `gs(slots,laneStride)` 怎么写 | 每个 part 的 `Vcvt` part 仍由 **ratio**（与 §1.5 dense 完全同表）决定：ratio 2 → `EVEN`，ratio 4 → `P0`；组/槽几何只决定 **mask 的 active lanes**（`A = slots·laneStride`）与 **loop 基数 P**。组 → (part, lane) 映射：`part(g)=floor(g/slots)`，`lane(g)=(g mod slots)·laneStride`。 |
| typed 参数 | `Pset(bits=N, active=A)`（`A=slots·laneStride`；缺省=all-true）；`Vcvt(part)` 沿用；`Vzunpack/Vsunpack/Vbitcast/Vdintlv/Vintlv/Vdup` 沿用 §1.3，新增 carrier / part 子参数（见 §2.3）。 |
| emitter 锚点 | `evalGroupSlotWiden:2065`、`evalGroupSlotTruncElementwise:2100`、`evalGroupSlotBf16Reduce:2142`、`evalTruncIGroupSlot:2434`、`evalExtUIGroupSlot:2758`、`evalExtSIGroupSlot:2998`；mask 在 `createPrefixMaskForActiveLanes:938` / `getStaticPrefixPattern:1001`。 |
| 14 条是否都能一条一条 dag | **不**。词表补齐后，**单骨架**规则（8 条左右）可直接 dag；**多骨架**规则（TI16_8、XI16_32、XI8_32、XU16_32、XU8_16、XU8_32 及 TF_BF16_F32_GS 的两个 variant）还要**按骨架拆 def**（见 §3.3），这是第二条轴。 |
| 需要的新证据 | `slots`/`numGroups`/`P` 的取值规则**不在 trace 里**（trace 只有 `(op, part)`）；需要 layout assignment 的实现锚点或扩 trace（见 §5）。 |

一句话：**GS 的形态 A = "一个 `Pset(bits, active)` + 一个 `ForEach<GSChunks>` 每个载体 part 发一个 `Vcvt(part)`（或 unpack/bitcast 链）"；part 选择复用 dense 视图，slots/numGroups 只进 mask 与循环基数。多骨架规则还要按 dense/legacy/carrier 拆 def。**

## 1. 现状：哪 14 条、为什么现在表达不了

`form-a-scan.json` 里 `reason = structural-layout` 的 14 条（全部 `srcLayout=dstLayout=gs*`，
`shape=ShCastAny`，`phase=P2`）：

| # | rule | op | bits | handler（inventory `handlers[]`） | trace 骨架（`emitted[].steps`） |
|---|---|---|---|---|---|
| 1 | `R_FS_32_16_GS` | fptosi | 32→16 | `evalLaneStrideSingleVcvt` | `pset_b32, vcvt EVEN` |
| 2 | `R_TF_32_16_GS` | truncf | 32→16 | `evalGroupSlotTruncElementwise` | `pset_b32, vcvt EVEN` |
| 3 | `R_TF_BF16_F32_GS` | truncf | 32→16 | `evalGroupSlotBf16Reduce` + `evalGroupSlotTruncElementwise` | reduce：`pset_b16, vdup, vbitcast, vdintlv, vbitcast`；elementwise：`pset_b32, vcvt EVEN ×n` |
| 4 | `R_TI_16_8_GS` | trunci | 16→8 | `evalTruncIGroupSlot` | 载体：`vbitcast ×n`；lane：`pset_b16, vcvt EVEN ×n` |
| 5 | `R_TI_32_8_GS` | trunci | 32→8 | `evalTruncIGroupSlot` | `pset_b32, vcvt P0` |
| 6 | `R_XF_16_32_GS` | extf | 16→32 | `evalGroupSlotWiden` | `pset_b16, vcvt EVEN ×n` |
| 7 | `R_XF_8_32_GS` | extf | 8→32 | `evalGroupSlotWiden` | `pset_b8, vcvt P0` |
| 8 | `R_XF_BF16_F32_GS` | extf | 16→32 | `evalBf16PairWidening` | `pset_b16, vdup, vintlv, vbitcast` |
| 9 | `R_XI_16_32_GS` | extsi | 16→32 | `evalExtSIGroupSlot` | dense：`vsunpack ×n`；legacy：`pset_b16, vcvt EVEN ×n` |
| 10 | `R_XI_8_16_GS` | extsi | 8→16 | `evalExtSIGroupSlot` | `pset_b8, vcvt EVEN ×n` |
| 11 | `R_XI_8_32_GS` | extsi | 8→32 | `evalExtSIGroupSlot` | dense：`vsunpack ×n`；legacy：`pset_b8, vcvt P0` |
| 12 | `R_XU_16_32_GS` | extui | 16→32 | `evalExtUIGroupSlot` | dense：`vzunpack ×n`；legacy：`pset_b16[, vbitcast], vcvt EVEN[, vbitcast]` |
| 13 | `R_XU_8_16_GS` | extui | 8→16 | `evalExtUIGroupSlot` | legacy：`pset_b8[, vbitcast], vcvt EVEN[, vbitcast]`；另有 `vzunpack` |
| 14 | `R_XU_8_32_GS` | extui | 8→32 | `evalExtUIGroupSlot` | dense：`vzunpack ×n`；legacy：`pset_b8[, vbitcast], vcvt P0[, vbitcast]` |

（`×n` = 每个物理 part 一个；`n` 随绑定取 1/2/4/8…。另外 6 条 `*_GS` 规则是 `no-trace`
（`R_FS_16_32_GS / R_FS_16_8_GS / R_FU_16_8_GS / R_SF_8_16_GS / R_TF_32_8_GS / R_TI_32_16_GS`），
不在本提案的"解锁 14 条"里：没有 trace 就无法对账 C7/C8，必须先补 lit。）

**当前阻塞（逐条对应闭集）**：

1. §1.4 把 `GSChunks`（GS 物理载体 part；DEC-12 原定名 `CarrierParts`，DEC-14 改名）放在**按需**集合：带它的规则当前
   不得用 `emitExpr`，也不得作 `ForEach` domain（`E_DOMAIN_ON_DEMAND`）；`Groups`/`Slots` 是布局
   事实，同样不作循环 domain（`E_STRUCTURAL_FOREACH`）。form_a_scan 在 `synthesize` 开头
   （`form_a_scan.py:360-363`）只要看到 `gs` 就短路成 `STRUCTURAL_LAYOUT`。
2. §1.5 把 GS 结构视图（工具词表 `gs*`/`gsfit(s)`/`GS_IDENT_2_4_8`）标为 **"不可枚举"**，
   没有给出 part 集。
3. §1.3 的 `Vzunpack`/`Vsunpack`/`Vbitcast` 虽在闭集，但**没有 typed 参数**描述 carrier 视图与
   `part` 选择子，且 §1.4 没有能承载"每 part 一次"的 domain。

## 2. 词表提案

### 2.1 domain：`GSChunks`（解禁），`Groups`/`Slots` 为布局事实

**提案（DEC-12 定名、DEC-14 改名）**：把 §1.4 的 GS 循环 domain 定名为 **`GSChunks`**（沿革 `Groups`
→ `CarrierParts` → `GSChunks`；历史名 `CarrierParts`（已被取代）与备选名 `GroupCarrierParts`/`GSParts`
见下），从"结构性、不可作 ForEach"改为**可作 `ForEach` 的
绑定相关 domain**，并把它的**下标含义**从"逻辑 group"精确到"**物理载体 part**"；`Groups`/`Slots`/
`K`/`s` 保留为**布局事实**（只进 mask 与尺寸计算，不循环，见下表）；`Slots` 另作 `Pset` 的 typed
事实（见 §2.3）。

**物理 domain（唯一循环）**：

| domain | 下标含义 | 大小表达式 | 绑定相关？ | 结构性？ | 可作 `ForEach`？ |
|---|---|---|---|---|---|
| `GSChunks` | group-slot packet 的**物理载体 part** | `numGroups / slots`（= `P`；`part = floor(g / slots)`） | 是 | **否（本提案改）** | **是（本提案改）** |

**逻辑/布局事实（不作循环 domain，只进 mask 与尺寸计算）**：

| 布局事实 | 含义 | 进入什么计算 |
|---|---|---|
| `Groups` | group 数 `numGroups` | 基数 `P = numGroups / slots`；group→part 映射 `part(g) = floor(g / slots)` |
| `Slots`（TD `GS<g,slots,laneStride>` 的 `slots` 参数） | group 内的槽数 `slots ∈ {1,2,4,8}` | 基数 `P` 与 mask 的 active lanes `A = slots·laneStride`；由 mask 覆盖，不循环 |
| `laneStride`（TD `GS<g,slots,laneStride>` 的 `laneStride` 参数） | lane-stride | `lane(g) = (g mod slots)·laneStride` 与 mask 的 active lanes `A = slots·laneStride` |

**命名（DEC-12 定名、DEC-14 改名）**：循环 domain 取 `GSChunks`（"物理载体 part"）；`Groups` 只保留为
布局事实（group 数），不再是 domain。**历史名（已被 `GSChunks` 取代）**：`CarrierParts`（DEC-12 原名）；
**备选名（沿革记录）**：`GroupCarrierParts`、`GSParts`。

**为什么只留一个循环**：发射器对 GS 的每条计划都只做一层 `for (source, result) : zip_equal(sourceParts,
resultTypes)`（`evalGroupSlotWiden:2083-2091`、`evalGroupSlotTruncElementwise:2126-2134`、
`evalTruncIGroupSlot:2495-2552`、`evalExtSIGroupSlot:3063-3071`、`evalExtUIGroupSlot:2823-2831`）。
槽维不是循环：同一 part 内 `slots` 个 group 由 **一次 `Vcvt` 的 part/mask** 覆盖（packet 把 group 放在
lane 上）。因此形态 A **只新增一个 `ForEach<GSChunks>`**，不引入嵌套 `ForEach<Slots>`。

**基数 `P` 的规则**（来源见 §5）：`P = numGroups / slots`，等价于测试注释
(`vmi_to_vpto_group_slot_widen.pto:14-17`) 的"group `g` 位于 part `g / slots` 的 lane
`(g mod slots)·laneStride`"。示例：`num_groups=8, slots=8` → `P=1`；`num_groups=16, slots=8` →
`P=2`；`num_groups=8, slots=1` → `P=8`（layout assignment 后物化成 8 个 part，对应 trace 的 8 个
`vcvt`）。

### 2.2 视图：`gs(slots,laneStride)` 的 part / 组选择

**part 选择**（每个 result group 的 `Vcvt` 集合）**与 §1.5 的 dense 表完全相同**，由
`ratio = max(srcBits,dstBits)/min(srcBits,dstBits)` 与 layout 的 lane-stride 决定：

| 情形 | part 集（每 part） |
|---|---|
| `ratio == 1`（同宽） | `{UNIT}`（part-less `Vcvt`） |
| `ratio == 2` | `{EVEN}` |
| `ratio == 4` | `{P0}`（等价 dense 的 `{P0,P1,P2,P3}` 在每 part 上取 `P0`） |
| lane-stride `laneStride>1`（`GS<g,slots,laneStride>`） | 与 §1.5 同：`ratio 2/laneStride=2 → {EVEN}`、`ratio 4/laneStride=4 → {P0}`、`ratio 4/laneStride=2 → {P0,P2}` |

**组选择**（"哪个 group 进哪个 part"）：identity 映射
`part(g) = floor(g / slots)`，`lane(g) = (g mod slots) · laneStride`；`ForEach<GSChunks>` 的下标就是 `part(g)`。
对 14 条而言，**没有一条需要显式写 group 下标**：`emitExpr` 只表达"每 part 一次操作"，group→lane
的放置是 layout 的语义，由执行器（`VMIRuleEmitter` 的 executor）负责——与 §3.5 第 9 条
"源下标算术不进表达式"一致。

**mask 选择**（视图的另一半）：

| handler | active lanes | pattern |
|---|---|---|
| `evalGroupSlotTruncElementwise` | —（固定） | `slots==1 ? PAT_VL1 : PAT_VL8`（`:2113-2114`） |
| `evalTruncIGroupSlot` | `A = slots · laneStride` | `createPrefixMaskForActiveLanes(A)`（`:2484-2488`） |
| `evalExtSIGroupSlot` / `evalExtUIGroupSlot` | `A = slots · laneStride` | `getStaticPrefixPattern(A)`（`:3046-3047 / 2806-2807`） |
| `evalGroupSlotWiden` / `evalLaneStrideSingleVcvt` / `evalBf16PairWidening` | all-true | `PAT_ALL` |

因此提案把 mask 的受控量统一成 typed 参数 `active = slots·laneStride`（缺省 = all-true），由发射器按上表
派生 `PAT_ALLF / PAT_ALL / PAT_VL{n}`（`>=A` 时 `PAT_ALL`，`A` 在
`kSupportedPatVLLanes = {1,2,3,4,8,16,32,64,128}` 时 `PAT_VL{A}`）。

### 2.3 typed 参数（叶子闭集的最小扩展）

沿用 §1.3 的叶子，只给需要承载 GS 事实的叶子加参数：

| 叶子 | 现有 typed 参数 | GS 提案新增 | 语义 | 发射锚点 |
|---|---|---|---|---|
| `Pset` | `bits ∈ {8,16,32}` | **`active: int`**（可选；缺省 all） | 建立 `bits` 位、前 `active` 个 lane 为真的 prefix mask。`active` 逐 handler 由 §2.2 表给出：truncf elementwise 是 `slots==1 ? 1 : 8`，trunci/extsi/extui 是 `slots·laneStride`，widen/lane-stride/BF16 pair 是 all-true | `createPrefixMaskForActiveLanes`、`getStaticPrefixPattern`、`emitPatternMask` |
| `Vcvt` | `part ∈ {EVEN,ODD,P0..P3}`（可空） | 无 | 每 part 一次转换；GS 的 part 由 ratio 定 | `emitVcvt` |
| `Vzunpack` / `Vsunpack` | —（§1.3 未列参数） | **`part: int`**（可选，默认 0） | 解包到下一个 carrier（dense GS 路径）；emitter 传 `ConstantIndexOp 0` | `emitExtUIDenseGroupSlotPart:2612`、`emitExtSIDenseGroupSlotPart:2892` |
| `Vbitcast` | — | **`carrier: Type`**（可选） | 重解释成 carrier view（`2·elementCount × i16` / signed view）；缺省由绑定类型派生 | `procedures.emitBitcast` |
| `Vdintlv` / `Vintlv` | —（2 进 2 出） | 无 | reduce/interleave 链的固定步骤 | `evalGroupSlotBf16Reduce:2169`、`evalBf16PairWidening:1559` |
| `Vdup` | `kind ∈ {ZERO,BROADCAST,IOTA}`（**未验证**：`[VMI-RE]` step 无 kind 字段，5 条实例只见 op；`form_a.CHECK_LIMITATIONS` 已记） | 无 | zero seed | `appendVMIRuleZeroVectorSteps` |

**注意**：`carrier` 与 `Vzunpack.part` 是否需要 typed，取决于 C7 是否要求逐位重放
bitcast/unpack 的目标类型；当前 trace 只有 `(op, part)`，所以**这两个参数可以先留作"派生、
不可对账"的扩展点**（诚实标注，见 §5）。

### 2.4 派生性质（C0–C9 适配）

| 检查 | GS 适配 |
|---|---|
| C1 domain | 解禁后 `GSChunks` 可 `ForEach`（当前仍为 `E_DOMAIN_ON_DEMAND`，见文首状态）；`Groups`/`Slots`/`slots`/`laneStride` 只是布局事实，若出现在 `ForEach<…>` 仍报 `E_STRUCTURAL_FOREACH`。 |
| C2 part 集 | 每个 result group 的 `Vcvt` part 集 == §2.2 的 dense 视图（GS 不改变 part 集）。 |
| C3 arity | GS 都是 un-merged（`#Vor==0`），沿用"未合并宽化不判 C3"。 |
| C4 stepCount | `stepCount = prologue + GSChunks · perGroupSteps`；例如 `1 + GSChunks·1`（widen/trunc）、`3 + GSChunks·3`（bf16 reduce：pset/vdup 计 prologue，per group `vbitcast,vdintlv,vbitcast`）。 |
| 新增 C10（建议） | `GSChunks` 基数 == `numGroups / slots`，且 `active == slots · laneStride`。这是本提案唯一"新增判定"，也是唯一需要新证据的判定（§5）。 |

## 3. 声明样例

### 3.1 示范一：`R_XF_16_32_GS`（单骨架，width ratio 2）

cell：`pto.vmi.extf` 16→32，`gs*→gs*`，`PC_Float`，handler `evalGroupSlotWiden`。

```text
let %m = Pset(bits=16);                         // evalGroupSlotWiden 用 all-true 掩码
ForEach<GSChunks, %p> {
    let %v = Vcvt(part=EVEN, src=%src[%p], mask=%m);
}
```

对账：`emitted` 的三条路径 `pset_b16 + vcvt EVEN ×{1,2,8}` 分别代入 `GSChunks=1/2/8`，
`stepCount = 1 + GSChunks`；`part 集 {EVEN}` 等于 §2.2 的 ratio-2 视图。**不需要拆 def**。

`R_XF_8_32_GS` 同形，改 `Pset(bits=8)` 与 `part=P0`（ratio 4）；`R_FS_32_16_GS` 同形但
prologue 的 mask 是 all-true（`active` 缺省），part=`EVEN`、`Pset(bits=32)`。

### 3.2 示范二：`R_TF_BF16_F32_GS`（两个 variant，必须拆两条规则）

cell：`pto.vmi.truncf` 32→16，`gs*→gs*`，`PC_BF16F32`，`groupSlotBf16Variant=1`。

(a) **`gs_elementwise`**（handler `evalGroupSlotTruncElementwise`）：

```text
let %m = Pset(bits=32, active=slots * 1);        // slots==1 → PAT_VL1，否则 PAT_VL8
ForEach<GSChunks, %p> {
    let %v = Vcvt(part=EVEN, src=%src[%p], mask=%m);
}
```

(b) **`gs_bf16_reduce`**（handler `evalGroupSlotBf16Reduce`）：

```text
let %m = Pset(bits=16);                          // zero seed 的配套掩码
let %z = Vdup(kind=ZERO);
ForEach<GSChunks, %p> {
    let %c = Vbitcast(carrier=2Nxi16, src=%src[%p]);
    let %h = Vdintlv(%c, %z);
    let %r = Vbitcast(carrier=Nxbf16, src=%h);
}
```

对账：variant 由 `decisions`/规则层字段决定（形态 A 不写分支）；`stepCount = 3 + GSChunks·3`。
**必须按 variant 拆成两条 def**（否则一条 def 覆盖两套骨架，违反"不同变体=不同规则"）。

### 3.3 全 14 条的声明骨架与拆规则建议

| rule | 骨架（`emitExpr` 摘要） | 需拆？ | 拆后条目（建议 id） |
|---|---|---|---|
| `R_FS_32_16_GS` | `Pset(b32); ForEach{Vcvt EVEN}` | 否 | — |
| `R_TF_32_16_GS` | `Pset(b32, active=1\|8); ForEach{Vcvt EVEN}` | 否 | — |
| `R_TF_BF16_F32_GS` | §3.2 (a)/(b) | **是（按 variant）** | `..._GS_ELEM` / `..._GS_REDUCE` |
| `R_TI_16_8_GS` | 载体：`ForEach{Vbitcast}`；lane：`Pset(b16,active); ForEach{Vcvt EVEN}` | **是（按 saturate/carrier）** | `..._GS_CARRIER` / `..._GS_LANE` |
| `R_TI_32_8_GS` | `Pset(b32, active=slots·laneStride); ForEach{Vcvt P0}` | 否 | — |
| `R_XF_16_32_GS` | §3.1 | 否 | — |
| `R_XF_8_32_GS` | `Pset(b8); ForEach{Vcvt P0}`（widen 用 all-true 掩码） | 否 | — |
| `R_XF_BF16_F32_GS` | `Pset(b16); Vdup(ZERO); ForEach{Vintlv(zero)}; Vbitcast` | 若 `resultsPerSource` 取值>1 则拆 | `..._GS_1X` / `..._GS_2X`（当前观测=1，暂不拆） |
| `R_XI_16_32_GS` | dense：`ForEach{Vsunpack}`；legacy：`Pset(b16,active); ForEach{Vcvt EVEN}` | **是（按 dense/legacy）** | `..._GS_DENSE` / `..._GS_LEGACY` |
| `R_XI_8_16_GS` | `Pset(b8,active); ForEach{Vcvt EVEN}` | 否 | — |
| `R_XI_8_32_GS` | dense：`ForEach{Vsunpack}`；legacy：`Pset(b8,active); ForEach{Vcvt P0}` | **是** | `..._GS_DENSE` / `..._GS_LEGACY` |
| `R_XU_16_32_GS` | dense：`ForEach{Vzunpack}`；legacy：`Pset(b16,active); ForEach{Vbitcast?; Vcvt EVEN; Vbitcast?}` | **是** | `..._GS_DENSE` / `..._GS_LEGACY` |
| `R_XU_8_16_GS` | dense：`ForEach{Vzunpack}`；legacy：`Pset(b8,active); ForEach{Vbitcast?; Vcvt EVEN; Vbitcast?}` | **是** | `..._GS_DENSE` / `..._GS_LEGACY` |
| `R_XU_8_32_GS` | dense：`ForEach{Vzunpack}`；legacy：`Pset(b8,active); ForEach{Vbitcast?; Vcvt P0; Vbitcast?}` | **是** | `..._GS_DENSE` / `..._GS_LEGACY` |

**拆规则的第二条轴**：dense/legacy、saturate/carrier、variant 都是**绑定期谓词**
（`evalExtSIGroupSlot:3016-3045` 的 `denseShape`/`legacyShape`；`evalTruncIGroupSlot:2449-2464` 的
`supportsDirect/supportsPacked`；`evalTruncIGroupSlot:2465` 的 `saturate==NOSAT`；
`selectVariant:1268-1281`），**不是** cell 字段。形态 A 要求"一变体一规则"，所以词表之外还要：
1. **新增一个规则层 typed 轴**（建议名 `groupSlotShapeVariant`，与现有 F04
   `groupSlotBf16Variant` 同形）：取值 `dense`/`legacy`（或 `carrier`/`lane`），emitter 用同一个
   谓词选分支；或
2. **把 layout pattern 从 `gs*` 收紧为具体 `GS<g,slots,laneStride>`**（放弃 wildcard），让 (slots,laneStride)
   进匹配键——规则条数增长更大，但不需要新字段。

**建议**：取 (1)（与既有 `groupSlotBf16Variant` 一致，规则数只按骨架数增长）。代价与影响面见 §6。

## 4. emitter 实现锚点

| 事实 | 锚点 |
|---|---|
| GS layout schema（`g`/`slots`/`laneStride`） | `VMICommon.td:205-206`（`GS<g,slots,laneStride>`；`anchorNumGroups`）、`:209`（`GSFit`）、`:224-228`（`GSSet/GS_IDENT`） |
| 每 part 一次的循环 | `evalGroupSlotWiden:2083-2091`、`evalGroupSlotTruncElementwise:2126-2134`、`evalTruncIGroupSlot:2495-2552`、`evalExtSIGroupSlot:3063-3071`、`evalExtUIGroupSlot:2823-2831`、`evalBf16PairWidening:1558-1581` |
| part 选择 | `evalGroupSlotWiden:2074-2075`（16→EVEN，8→P0）、`evalGroupSlotTruncElementwise:2122-2123`（8→P0，否则 EVEN）、`evalTruncIGroupSlot:2543-2545`、`evalExtSIGroupSlot:3060`、`evalExtUIGroupSlot:2820`（ratio 2→EVEN，4→P0） |
| mask active / pattern | `evalGroupSlotTruncElementwise:2113-2114`、`evalTruncIGroupSlot:2484-2488`、`evalExtSIGroupSlot:3046-3055`、`evalExtUIGroupSlot:2806-2815`；helper `createPrefixMaskForActiveLanes`（`VMIToVPTOConversionInternals.cpp:938`）、`getStaticPrefixPattern`（`:1001`）、`kSupportedPatVLLanes = {1,2,3,4,8,16,32,64,128}`（`:22`） |
| dense carrier unpack | `emitExtUIDenseGroupSlotPart:2612`、`emitExtSIDenseGroupSlotPart:2892` |
| dense/legacy 谓词 | `evalExtSIGroupSlot:3016-3045`、`evalExtUIGroupSlot:2776-2805`、`evalTruncIGroupSlot:2449-2464` |
| bf16 reduce 谓词 | `groupSlotBf16ReduceHolds:1287-1309`、`selectVariant:1268-1281` |
| id→handler 分派 | `evalEmit:3225-3237`（XF/TF）、`:3259-3262`（TI）、`:3280-3283`（XU）、`:3300-3303`（XI）、`:3318-3324`（FS） |
| trace 锚点 | `emission-inventory.json` 各 rule 的 `emitted[].steps`；`vmi_to_vpto_group_slot_widen.pto:11-17` 的 group→lane 注释 |

## 5. 语义证据来源与缺口（`slots`/`numGroups`/`P`）

这是本提案**唯一需要新证据**的部分。逐项：

| 事实 | 出处（实现） | trace 里有吗？ | 缺口 |
|---|---|---|---|
| `slots ∈ {1,2,4,8}` | `VMILayoutAttr::getSlots`；handler 限制见 `evalTruncIGroupSlot:2459`、`evalExtSIGroupSlot:3020-3021`、`evalExtUIGroupSlot:2780-2781`；schema `GS<g,slots,laneStride>` | **否**（step 只有 `(op,part)`） | 需要 ISA/仿真确认允许的 slots 全集；trace 不记录 |
| `numGroups` | `VMILayoutAttr::getNumGroups`；`GS<g,slots,laneStride>.anchorNumGroups`（`VMICommon.td:207`）、`numGroupsFrom="shape"` | **否** | 同上；`anchorNumGroups=0` 时来自查询/形状 |
| 基数 `P = numGroups / slots` | 测试注释 `vmi_to_vpto_group_slot_widen.pto:14-17` + `evalGroupSlotWiden` 的 `zip_equal(sourceParts,resultTypes)` | 只能从 `vcvt` 条数**反推** | 需要 layout assignment 的实现锚点或仿真，证明 `sourceParts.size() = numGroups/slots`（尤其 slots=1 时 trace 出现过 8 个 part） |
| `active = slots · laneStride` | `evalTruncIGroupSlot:2486`、`evalExtSIGroupSlot:3046`、`evalExtUIGroupSlot:2806` | **否** | 需要扩 trace 记录 layout 事实，或在 canonical `emit-expr.json` 里带绑定 |
| dense vs legacy 谓词 | `evalExtSIGroupSlot:3016-3045` | **否**（两条骨架只体现为不同 step 序列） | 需要规则层 typed 轴（§3.3）把谓词变成 cell 的一部分 |
| `slots=2/4` 的实测 | 只有 slots=1/8 出现在 GS lit 与 trace；dense 谓词允许 2/4 | 否 | 需要补 `vmi_to_vpto_group_slot_*` lit 覆盖 slots=2/4，否则 C8 覆盖为空 |

**结论**：`slots`/`numGroups` 的**取值规则来自实现（`VMILayoutAttr` + handler 谓词 + schema）**，
但 `[VMI-RE]` trace **不携带**它们，因此即使词表补齐，C7/C8 也只能对账 `(op,part)` 骨架与
`stepCount`，**判不了** `GSChunks` 基数与 `active` 是否正确（与 representation-spec §3.5 第 2/6/10 条同源）。
补齐需要下面二选一（超出纯文档范围，需用户决策）：
1. **扩 trace**：`[VMI-RE] step` 增加 `numGroups/slots/laneStride/part 数`（或操作数 id）；
2. **canonical `emit-expr.json`**：由 `pto-tblgen` 在生成期把绑定事实随 emitExpr 一起序列化，
   供 checker 读取（representation-spec §4.3 已列该落点）。

## 6. 落地顺序与代价

1. **词表（本提案 §2）**：**已落地（DEC-13.1/DEC-15）**——改 `representation-spec.md`
   §1.4/§1.5 + `form_a.py` 的 `BINDING_DOMAINS`/`view_for`/`_parse_layout` +
   `form_a_scan.synthesize` 去掉 gs 短路并选 `GSChunks` domain。
   正/负用例：`test_form_a` 的 GS domain 正例、`Slots` 作 loop 的负例、GS 视图用例。
2. **规则层第二轴（§3.3）**：加 `groupSlotShapeVariant`（或收紧 layout），把 6–7 条多骨架 GS 规则
   拆成 12–14 条；同步 `VMICommon.td`、`.td` 记录、`VMIRuleTableEmitter` 与 emitter 分派。
3. **证据（§5）**：`slots=2/4` lit + `active/numGroups` 绑定记录（trace 或 `emit-expr.json`）。
4. **验收**：重跑 `--scan-form-a`（`structural-layout` 14→0，7 条单骨架已是 dag）、
   `--check-declared-emitted`、`--hand-rows/--check-coverage/--check-candidates`、lit 失败集与生成表
   md5 零差异；7 条多骨架按 DEC-16 拆 def 后再回到 14/14。

**代价**：词表 + checker 约 1–2 人日；拆规则与生成器/emitter 同步约 1–2 人日；
证据（lit + 绑定记录）约 1 人日。**风险**：把 `GSChunks` 解禁后，若基数/active 无证据，
`C7/C8` 的"通过"只是骨架级（spec §3.5 已声明的强度边界），不得据此宣布语义等价。

## 7. 复现

```text
14 条 GS structural-layout : tools/vmi-rulegen/data/process/form-a-scan.json
                              (reportReasons.structural-layout == 14)
trace / handler            : tools/vmi-rulegen/data/process/emission-inventory.json
                              (rules[].emitted[].steps / rules[].handlers)
GS schema                  : lib/PTO/Transforms/VMI/rules/VMICommon.td:205-228
emitter GS handler/分派     : lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp
mask helper                : lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp:22,938,1001
group→lane 注释            : test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto:11-17
```

**未决（需用户裁决）**：
1. ~~domain 命名~~：已由 DEC-14 定名 `GSChunks`（DEC-12 原名 `CarrierParts`）。
2. ~~多骨架 GS 规则~~：已由 **DEC-16（owner=user）** 裁决为**收紧 `gs*` 匹配**，不新增
   `groupSlotShapeVariant` 轴。
3. ~~证据路线~~：已由 **DEC-17** 裁决为**扩 `[VMI-RE]` trace**（补 `slots`/`numGroups`/operand id），
   不加 canonical `emit-expr.json`。
4. ~~GS 视图拼写与 `K`/`s` 命名~~：已由 **DEC-13.1/13.2** 关闭（合并为 `gs*`；TD 参数改名
   `slots`/`laneStride`）。
