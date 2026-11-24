<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 可读性对照实验：形态 I（TD 类型化组合表达式）vs 形态 II（C++ 具名 plan + typed 参数）

> 状态：**只读/原型；只新增文档**。不改 `.td`、不改生成产物、不改产品代码；**不选最终方案**，只给数据与取舍。
> 权威树：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`，HEAD `b59c0537fe7185ab546437ef40f2a91b83797f9e`。
> 素材：`process/representation-spec.md`（三层 (b)）、`process/flattening-measurement.md`、
> `tools/vmi-rulegen/data/process/requirements.json`（311 条，G0/G1 重定基）、`[VMI-RE]` trace =
> `tools/vmi-rulegen/data/process/emission-inventory.json`、TD 源 `lib/PTO/Transforms/VMI/rules/**`。
> 两条样例附录：形态 I → [`readability-experiment-form-I-samples.md`](readability-experiment-form-I-samples.md)；
> 形态 II → [`readability-experiment-form-II-samples.md`](readability-experiment-form-II-samples.md)。
>
> **词表注记（DEC-12，已批准）**：本文写于 DEC-12 之前，其中的 `Chunks`/`SourceChunks` domain
> 已被本次词表收敛取代：`Chunks` 删除（读作 `ResultChunks`），`SourceChunks` 暂缓（0 使用）。
> 原文保留为历史记录；以 `decisions.json` 的 `DEC-12-CONVERGENCE` 与 `representation-spec.md` §1.4 为准。

---

## 0. 一页速览

| 问题 | 形态 I（TD 类型化组合表达式） | 形态 II（cell → plan 名 + typed 参数） |
|---|---|---|
| 关系写在哪 | TD 行内的算子表达式（`Split/Vcvt/Merge/PerChunk/Load` + 类型化参数） | plan 注册页 + C++ plan；TD 行只写 `plan`/`cxxProc` + `planParams` |
| 规则 1/2（cast 规则形） | 一行表达式即给出 op 骨架与符号步数 `f(binding)`；不需 C++ | TD 行给不出骨架；需 plan 页（若 plan 页含 body+formula 则不读 C++，否则需 C++） |
| 规则 3（结构性 call） | 表达式退化为不透明 `Load(... body=Escape<...>)`，与 II 等价 | `cxxProc` + `planReason`；内部序列在 C++ |
| 信息依赖（去重外部产物） | 规则 1/2 = 2；规则 3 = 3 | 规则 1/2 = 2（理想 plan 页）或 3（需 C++）；规则 3 = 3 |
| 只凭一行复现 trace | 1/2 可复现**形状与符号计数**，精确计数仍缺 binding；3 不可 | 1/2 仅凭 TD 行不可，需 plan 页；3 不可（仅边界步） |
| 可机检性 | 天生可推导步数（求值表达式）；须自建求值器 | 依赖 plan 页是否可求值；纯 C++ plan 只能 trace 对账 |
| 新增同形规则改动量 | 复制表达式（约 6–13 行/规则）+ 可能改算子 | 2–4 行/规则；新形状需新增 plan + C++（计入 escape） |

**一句话**：对规则 1/2，形态 I 的表达式能在**不打开 C++** 的前提下说清关系与符号步数（binding 仍需外部给）；
对规则 3，两种形态都只能答到 `call/GroupSlotLoad` 边界。独立评审**未执行**（见 §3.2）。

---

## 1. 事实层：三条规则的 cell 与实测 [VMI-RE] trace

trace 全部取自权威树内已跟踪的 `tools/vmi-rulegen/data/process/emission-inventory.json`
（`rules[].emitted[]`；`occurrences` 是运行期触发次数，不是步数）。TD 声明见
`lib/PTO/Transforms/VMI/rules/` 对应行。

### 1.1 R_TF_32_8_D4_C（truncf 32→8，4x 窄化，9 步）

| 项 | 值 | 锚点 |
|---|---|---|
| cell | `pto.vmi.truncf`，`srcBits=[32]`，`dstBits=[8]`，`D<4> → C`，`PC_F32ToDenseFP8`，无 variant | `VMICastConvertRules.td:484-500` |
| 声明 | `emit = [E_CvtP0, E_CvtP1, E_CvtP2, E_CvtP3, E_Vor]`（5 token） | 同上 `:492` |
| 声明重数 | `emitCount = (MAdd (MMul MPerPart, MConst4), MOne)` | 同上 `:486` |
| 实测 trace | `pset_b32, pset_b8, vcvt P0, vcvt P1, vcvt P2, vcvt P3, vor, vor, vor` = **9 步**，1 条路径，`occurrences=3` | inventory `RULE:R_TF_32_8_D4_C` |
| 控制流 | `loop`；12 个 branch（含 `resultBits*2==sourceBits`、`resultLayout.isContiguous()`、`chunk<resultCount`、`partIndex<sourceFactor`） | 同上 `branches[]` |
| 真实发射器 | `evalNarrowWithParts`（ratio=4 → `P0..P3`；每 chunk：1 pset + 4 vcvt + 3 vor） | `VMIRuleEmitter.cpp:1972-2059` |
| 步骤律 | `stepCount = 1 + resultCount * (1 + sourceFactor + (sourceFactor-1)) = 1 + 8*resultCount` | 由 `:2012-2054` 推出 |
| 认证 | `RULE:R_TF_32_8_D4_C`（truncf 32→8，`D<4>→C`；当前条目 `REQ-5908`，原 `REQ-4909` 已随 G0/G1 重定基失效）+ `REQ-0167/0168/0172/0174/0176/0178`（6 个 BRANCH） | `requirements.json` |
| 测试 | `test/lit/vmi_new/vmi_layout_rematerialize_relation.pto`（1 个文件到达） | inventory `tests` |

### 1.2 R_XF_16_32_LS2_C（extf 16→32，lane-stride 宽化）

| 项 | 值 | 锚点 |
|---|---|---|
| cell | `pto.vmi.extf`，`srcBits=[16]`，`dstBits=[32]`，`LS<2> → C`，`PC_Float`，`shape=ShCastChunk1`，`variant="high"`，`priority=90` | `VMICastConvertRules.td:104-122` |
| 声明 | `emit = [E_CvtEven]`（**1 token**）；**`emitCount` 为空** | 同上 `:114`（无 `emitCount` 行） |
| 实测 trace | 3 条路径：`pset_b16, vcvt EVEN` = **2 步**（occ 6）；`+vcvt EVEN` = **3 步**（occ 5）；`+vcvt EVEN ×3` = **5 步**（occ 2） | inventory `RULE:R_XF_16_32_LS2_C` |
| 控制流 | `straight-line`；`branches: []` | 同上 |
| 真实发射器 | `evalLaneStrideSingleVcvt` → `evalSingleVcvtPerChunk(b,"EVEN")`：1 个全掩码 + 每 (source,result) 对 1 个 EVEN vcvt（要求 sourceCount==resultCount） | `VMIRuleEmitter.cpp:1359-1362`、`:1331-1356` |
| 步骤律 | `stepCount = 1 + chunkCount`，`chunkCount ∈ {1,2,4}`（运行期绑定，规则不声明上界） | 由 `:1333-1354` 推出 |
| 认证 | **`requirements.json` 中 0 条**（无 RULE、无 BRANCH 条目） | 全表 token 检索 |
| 测试 | 8 个 lit 用例 | inventory `tests` |

### 1.3 R_GSLOT_GS（group_slot_load，结构性 call）

| 项 | 值 | 锚点 |
|---|---|---|
| cell | `op="group_slot_load"`，`resultLayout="gs*"`，`guard=getGroupSlotLoadLayoutFact`，无 variant | `VMIMemoryRules.td:24-29` |
| 声明 | `procedure="GroupSlotLoad"`（自由字符串，无 typed 参数） | 同上 `:27` |
| 实测 trace | `call / GroupSlotLoad` = **1 步**，1 条路径，`occurrences=21`，9 个测试 | inventory `RULE:R_GSLOT_GS` |
| 过程内部 | `lowerGroupSlotLoadParts`：按 `slots==8` / `slots==1` 分派；逐 `numGroups` 物化地址 + 掩码 vload；**完全不在 trace 内** | `VMIRuleEmitter.cpp:3426-3429`、`:3838-3852`；`VMIToVPTOPatternInternals1.cpp:1231-1253` |
| 认证 | `RULE:R_GSLOT_GS`（`group_slot_load`，`gs*`；当前条目 `REQ-5851`，原 `REQ-4852` 已随 G0/G1 重定基失效）；无 BRANCH 条目 | `requirements.json` |

### 1.4 认证 id 的 G0/G1 重定基（如实记录，不当作前提）

- G0/G1 刷新（commit `e46bf796c`）把 `requirements.json` 重投影为 **311 条**并重定基全部 id；
  本实验此前引用的旧 id（`REQ-5925`、`REQ-5868`、`REQ-4909`、`REQ-4852` 等）**均已失效**。
- 按规则名 + cell 重新锚定：`RULE:R_TF_32_8_D4_C`（`pto.vmi.truncf`，32→8 bit，`D<4> → C`）→
  `REQ-5908`（delete rule）；`RULE:R_GSLOT_GS`（`group_slot_load`，`gs*`）→ `REQ-5851`（delete rule，无 BRANCH 条目）。
- 新 `REQ-5925` 现指 `RULE:R_TI_16_8_C_LS2`，与本实验此前所指的 `R_TF_32_8_D4_C` 无关。
- 结论：本实验一律以当前 311 条权威树为准；`R_XF_16_32_LS2_C` 在权威树中**仍无 REQ 认证**。

---

## 2. 两种形态的表示约定（原型，示意不落 .td）

### 2.1 形态 I：域算子 + 类型化参数（关系由算子签名表达，不含分支/变体）

算子词汇表（原型；每个算子一个类型化签名，签名本身承载关系）：

| 算子 | 类型化签名 | 关系语义 | 展开为闭集原语 |
|---|---|---|---|
| `MaskSet(w)` | `Bits -> Mask` | 建 w 位全掩码 | `pset` |
| `Split(r)` | `Int -> Parts` | `r` 由 `srcBits/dstBits` 派生；`parts = r` 个 | 无步（关系） |
| `Vcvt(part, from, to, role)` | `Part × Bits × Bits × Role -> Value` | `part ∈ Split(r)`；`from/to` 由 cell 定 | `vcvt` |
| `Merge(op, arity)` | `Op × Int -> Value` | `arity = len(parts)-1`（折叠全部 part） | `vor` |
| `PerChunk(body, count)` | `Seq × Int -> Seq` | 按 `count` 迭代（重数从绑定来） | 循环 |
| `ForEachPart(split, body)` | `Parts × ... -> Seq` | 每个 part 一次 | 循环 |
| `Load(layout, role)` / `Store(layout, role)` | `Layout × Role -> ...` | 内存角色；结构体可标 `Escape` | `call` / dist |
| `Reorder(mode)` | `Mode -> ...` | 结果序（`part_major` 等） | 无步（关系） |

形态 I 的关键主张：**分支与变体不进表达式**；规则 1 的 2x/4x 分派由 `Split(Ratio(src,dst))` 吸收，
variant 条件留在 rule 的 cell/variant 字段。代价是：真正的分支（`sourceIsPacked` 的 `vbitcast`、
`resultLaneStride`、`slots==1|8`）在表达式里**不可见**——这是本实验要量化的风险，不是优点。

### 2.2 形态 II：cell → plan 名 + typed 参数（序列在具名 plan / C++ plan）

沿用 `representation-spec.md` §1 的绑定字段：`plan` / `cxxProc` / `planParams`（typed）。
TD 行只写 cell 与绑定；序列在 plan 注册页（`VMIPlanDef`：`params`、`VMIPlanStepCount`、body）或 C++ plan。
`stepCount` 是 plan 级声明，必须允许区间/公式（见 `representation-spec.md` §2.2 的 `[2,3]` 说明）。

### 2.3 为什么不用“列表”（设计前提，非本轮新结论）

形态 I 与形态 II 都**不是**有序列表。把发射写成 `list<VMIEmitStep>` 不可行，理由如下（每条带锚点）：

1. **顺序不表达数据流**。`[E_CvtP0..P3, E_Vor]` 说不出哪个 `vor` 折叠哪两个 partial；折叠树是
   `partials.front()` 后 `drop_begin(partials)` 的隐式二元链（`VMIRuleEmitter.cpp:2048-2055`）。
2. **顺序不表达迭代**。列表是模板，被 `for (chunk < resultCount)` / `for (partIndex < sourceFactor)`
   展开（`:2014`、`:2025`）；声明 5 token 实测 9 步，`emitCount` 本是补丁但运行时**从不读**。
3. **顺序不表达归属/角色**。prologue（`pset_b32`）与 per-chunk body（`pset_b8` + vcvt + vor）是嵌套关系，
   平铺列表无法表达；`VMIEmitStep` 需要 `part`/`conn`/`kind` 正说明顺序不够（`VMICommon.td:273-282`）。
4. **顺序不表达条件**。全库 488 个分支里有 337 个 guard 决定某步是否存在（`flattening-measurement.md` §3.1）；
   列表没有 guard 位，给定 binding 下无法判“声明==发射”。
5. **顺序不表达变体**。18 条 variant 轴（fastmath/sat/宽度关系）按选项选不同序列，列表须按变体复制
   （`flattening-measurement.md` §3.3；`VMIVariantAxis`：`VMICommon.td:497-511`）。
6. **顺序不表达结构性逃逸**。69 条 memory 规则的 trace 只有一条 `call/<proc>`，过程体内是循环 + 地址 + 掩码
   （`flattening-measurement.md` §1.3）；单 token 列表对 body 零信息。

因此两条形态都必须承载“嵌套 + 重数 + 角色 + 逃逸”，区别只是**关系写在规则内（I）还是写在具名 plan 里（II）**。

---

## 3. 可读性问卷与评估设计

### 3.1 问卷（3 问）

- **Q1（什么 cell）**：这条规则在什么 cell 上匹配？给出 op、`srcBits→dstBits`、`srcLayout→dstLayout`、
  packed class、variant 条件。
- **Q2（发什么）**：在这个 cell 上按序发射什么？写成 `op + part + role + 重数` 的序列（即 `[VMI-RE]` trace 形状）。
- **Q3（为什么）**：该序列与 cell 的宽度关系/布局关系是什么？为什么是这些 part、这些 merge、这个多寡？

### 3.2 评估 A：独立评审

**独立评审未执行**。本轮无法组织到 ≥3 名非作者、非本任务参与者且未读过 `VMIRuleEmitter.cpp` 的工程师；
按任务约束，此处**如实标注未执行，不冒充**、不填任何虚拟作答，也不把作者自审当作独立评审。
`process/readability-acceptance/2026-10-08-g3-readability.md` 的读者表仍为空。

### 3.3 评估 B：信息依赖度（可量化替代指标）

产物代号（读者**已经拿到** TD 规则行 A1）：

| 代号 | 产物 | 路径 |
|---|---|---|
| A1 | TD 规则行 | `lib/PTO/Transforms/VMI/rules/*.td` |
| A2-I | 域算子签名参考（形态 I 特有，全库共享一页） | 本文 §2.1 + 附录 A |
| A2-II | plan 注册页（形态 II 特有，每族一页） | 原型见 `representation-spec.md` §2 / 附录 B |
| A3 | C++ plan / emitter 实现 | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` |
| A4 | `[VMI-RE]` trace | `tools/vmi-rulegen/data/process/emission-inventory.json` |
| A5 | 认证/测试 | `requirements.json`、`test/lit/vmi_new/*` |

计数口径：**回答该问时必须打开的外部产物去重数**（不含 A1）。A4 只在需要“精确步数/路径”时计；
符号计数与形状可从表达式推出时不计 A4。

---

## 4. 逐规则对照

### 4.1 R_TF_32_8_D4_C（4x 窄化，9 步）

**I 写法**（完整见附录 A.1）：

~~~text
emitExpr = Seq<
    MaskSet(32),                                  // pset_b32 (prologue)
    PerChunk<count = ResultChunks>(
      Seq<MaskSet(8),                             // pset_b8
          ForEachPart(Split(Ratio(srcBits,dstBits)),   // ratio=4 -> P0..P3
                      Vcvt(part, 32 -> 8, Narrow)),
          Merge(Vor, arity = PartsMinusOne)>,   // 3 folds
      Reorder(PartMajor))>
~~~

- Q1：由 A1 的 cell 字段直接给（op/32→8/D<4>→C/PC_F32ToDenseFP8/无 variant）。
- Q2：表达式的算子骨架给出 `pset; (pset, vcvt×4, vor×3)×chunk`；符号步数 `1 + 8*chunk`。
  精确 9 需 binding `chunk=1`。
- Q3：`Split(Ratio(32,8)=4)` 说明 4 个 part；`Merge(arity=len(parts)-1)` 说明 3 次折叠。

**II 写法**（完整见附录 B.1）：

~~~tablegen
def R_TF_32_8_D4_C : VMIEmitRule {
  let op = "pto.vmi.truncf"; let srcBits = [32]; let dstBits = [8];
  let srcLayout = D<4>; let dstLayout = C; let rulePackedClass = PC_F32ToDenseFP8;
  let plan = Plan_Cast_PackedFactorNarrow;
  let planParams = [PlanParamIntList<"parts", [0,1,2,3]>,
                    PlanParamStep<"merge", E_Vor>,
                    PlanParamEnum<"resultOrder", "part_major">];
}
~~~

对应 C++ plan 伪码（由 `evalNarrowWithParts` 改写，非编译产物）：

~~~cpp
// Plan_Cast_PackedFactorNarrow
parts = ratio(bindings)==2 ? {EVEN,ODD} : {P0,P1,P2,P3};   // shared-handler ratio branch
pset(src);
for (chunk : bindings.resultTypes) {
  pset(chunk);
  partials = [ vcvt(parts[i], src) for i in 0..sourceFactor );   // 4
  merged = fold_vor(partials);                                  // 3
}
~~~

**信息依赖与可机检/维护**：

| 维度 | 形态 I | 形态 II |
|---|---|---|
| Q1 额外产物 | 0 | 0 |
| Q2 额外产物 | A2-I（算子页）+ A4（精确 chunk） | A2-II（plan 页）；若 plan 页只给名则再加 A3；+A4（精确 chunk） |
| Q3 额外产物 | A2-I | A2-II（或 A3） |
| 去重计数 | **2**（A2-I, A4） | **2**（A2-II, A4）理想 / **3**（再加 A3）若 plan 页无 body |
| 只凭一行复现 trace | 形状 + `1+8n` 符号可；精确 9 需 binding | TD 行不可；plan 页给 body+formula 则等价，否则不可 |
| 可机检 | 求值表达式可得 `stepCount` 与 part 覆盖；须自建求值器（spike 实测 3/3 检查可行） | 依赖 plan 页是否可求值；纯 C++ plan 只能 trace 对账、边界步对账 |
| 新增同形规则 | 复制约 6–13 行表达式；6 条同形即 6 份拷贝，语义改动需全改 | 2–4 行 `plan`+`params`；语义改动只改 1 处；但新增族要加 plan（可能 C++，计 escape） |

### 4.2 R_XF_16_32_LS2_C（lane-stride 宽化，步数随绑定 2/3/5）

**I 写法**（附录 A.2）：

~~~text
emitExpr = Seq<
    MaskSet(16),
    PerChunk<count = SourceChunks>(
      Vcvt(part = Even, 16 -> 32, Widen, laneStride = 2))>
~~~

- Q1：A1 的 cell（op/16→32/LS<2>→C/PC_Float/ShCastChunk1/high）。
- Q2：`pset_b16; vcvt EVEN × chunkCount`；符号步数 `1 + chunkCount`，实测 2/3/5 ⇒ 绑定 1/2/4。
- Q3：`Vcvt(part=Even, laneStride=2)` 的签名把“lane-stride 宽化取 EVEN part、逐物理 chunk 一个 vcvt”写进关系。

**II 写法**（附录 B.2）：

~~~tablegen
def R_XF_16_32_LS2_C : VMIEmitRule {
  let op = "pto.vmi.extf"; let srcBits = [16]; let dstBits = [32];
  let srcLayout = LS<2>; let dstLayout = C; let rulePackedClass = PC_Float;
  let plan = Plan_Cast_LaneStrideSingleVcvt;
  let planParams = [PlanParamEnum<"part", "EVEN">,
                    PlanParamEnum<"dist", "from_layout">];
}
~~~

plan 页必须写 `stepCount: 1 + chunks`（**当前的 TD 声明 `emit=[E_CvtEven]` 连 pset 与重数都没写**）；
C++ plan：`evalSingleVcvtPerChunk(bindings, "EVEN")`。

**信息依赖与可机检/维护**：

| 维度 | 形态 I | 形态 II |
|---|---|---|
| Q2 额外产物 | A2-I + A4（精确 2/3/5） | A2-II；+A3 若 plan 页无 formula；+A4 |
| Q3 额外产物 | A2-I | A2-II（或 A3） |
| 去重计数 | **2** | **2–3** |
| 只凭一行复现 trace | 形状 + `1+chunks` 符号可；精确 2/3/5 需 binding | TD 行**不可**（声明只有 1 token、无 emitCount）；plan 页补 formula 后等价 |
| 可机检 | 表达式给 `1+chunks`；可断言 `trend` 与 trace 的多路径一致 | 若 plan 页有 formula 可查；否则只能 trace 逐路径对账 |
| 新增同形规则 | 复制表达式（lane-stride 有 13 条同类，见 `emission-representation-study.md` §1.2；复制即 13 份） | 共用同一 plan，2–4 行/规则 |
| 认证缺口 | 该规则无 REQ；两形态都缺同一证据 | 同上 |

### 4.3 R_GSLOT_GS（结构性 call）

**I 写法**（附录 A.3）：

~~~text
emitExpr = Op<Load, role = Structural,
              signature = Load<layout = GroupSlots, slots in {1,8}, groups = NumGroups>,
              body = Escape<GroupSlotLoad>>          // 内部不可入闭集语法
~~~

**II 写法**（附录 B.3）：

~~~tablegen
def R_GSLOT_GS : VMIMemoryRule {
  let op = "group_slot_load"; let resultLayout = "gs*";
  let guard = "getGroupSlotLoadLayoutFact";
  let cxxProc = PlanProc_Mem_GroupSlotLoad;
  let planParams = [PlanParamIntList<"maxSlots", [1,8]>];
  let planReason = "address/mask materialization depends on numGroups/slots/stride";
}
~~~

C++ proc：`lowerGroupSlotLoadParts` → `slots8` / `slots1` 两条路径 + 逐 `numGroups` 地址/掩码物化。

**信息依赖与可机检/维护**：

| 维度 | 形态 I | 形态 II |
|---|---|---|
| Q2 额外产物 | A2-I + A3 + A4 | A2-II + A3 + A4 |
| Q3 额外产物 | A2-I + A3 | A2-II |
| 去重计数 | **3** | **3** |
| 只凭一行复现 trace | 不可（body 逃逸） | 不可（cxxProc 只有边界步） |
| 可机检 | 只能边界步对账 + 过程 oracle | 同左（`representation-spec.md` §3 明示 ③ 为边界级） |
| 新增同形规则 | 需新增逃逸算子 + C++，等价于 II 加 plan | 需新增 cxxProc + C++，计 escape 预算 |

### 4.4 汇总

| 规则 | 形态 | 去重外部产物 | 是否含 C++ | 一行复现 trace | 步数天生可推 |
|---|---|---:|---|---|---|
| R_TF_32_8_D4_C | I | 2 | 否 | 形状/符号是，精确需 binding | 是（表达式求值） |
| R_TF_32_8_D4_C | II | 2–3 | 理想否 / 否则是 | 仅 plan 页时等价，否则否 | 仅当 plan 页可求值 |
| R_XF_16_32_LS2_C | I | 2 | 否 | 形状/符号是，精确需 binding | 是 |
| R_XF_16_32_LS2_C | II | 2–3 | 理想否 / 否则是 | 否（TD 行欠指定） | 否（需 plan 页补 formula） |
| R_GSLOT_GS | I | 3 | 是 | 否 | 否（逃逸） |
| R_GSLOT_GS | II | 3 | 是 | 否 | 否（边界步） |

---

## 5. 可机检性对比

- **形态 I 天生可推导步数**：表达式的 `Seq/PerChunk/ForEachPart/Merge` 结构可被求值器直接折算为
  `stepCount(binding)` 与 part 覆盖；`declared==emitted` 可在**不看 trace** 时先算出来，再用 trace 回归。
  证据：`spike-program-vs-code-findings.md` §3/§4 —— 数据形态 3/3 检查可行，注入 4x 写成 2x 的 bug
  在**检查期**即被 `partMap size != ratio` 抓住；`spike-program-ir-findings.md` §6 显示 d1 9/9、p32 9/9。
- **形态 II 分两种**：
  - 若 plan 页是可求值的 typed body（`representation-spec.md` §2 的 `VMIPlanDef` + `stepCount`），则检查
    等价于形态 I，只是真相搬到 plan 注册表；这实际上把形态 I 表达式**搬进了 plan**。
  - 若 plan 是纯 C++（现状 ③），`declared==emitted` 只能做**边界级**对账（单条 `call/<proc>`），
    序列正确性靠过程 oracle + 测试；`representation-spec.md` §3 已如实写明。
- **共同点**：两者都需要 `[VMI-RE]` trace 做最终 oracle；区别是 I 在 trace 之外**还能自证计数**，II 不必然。

---

## 6. 维护代价对比（新增一条同形规则）

| 动作 | 形态 I | 形态 II |
|---|---|---|
| 新增 4x 窄化（与 R_TF_32_8_D4_C 同形） | 复制表达式，改 cell 与 `Split` 参数；约 6–13 行 | `plan = Plan_Cast_PackedFactorNarrow` + 3 个 params；约 2–4 行，0 新 C++ |
| 新增 lane-stride（与 R_XF_16_32_LS2_C 同形） | 复制表达式；现库 13 条同类 ⇒ 13 份拷贝 | 共用 plan；13 条各 2–4 行 |
| 改一次共享语义（如 merge 顺序） | 改每份表达式（或引入名字/宏——那已是 II） | 改 1 处 plan / C++ |
| 出现全新结构形状 | 需新增算子 + 可能 C++，且算子集膨胀 | 需新增 plan + C++ proc（计 escape 预算） |
| 结构性规则 | 必须引入 `Escape` 算子 + C++，与 II 同价 | `cxxProc` + `planReason`，预算内 |

**代价定性**：I 的边际成本随“同形规则数”线性增长，II 的边际成本低但把复杂度集中到 plan 库与 escape 预算。
6 条以上同形（lane-stride 有 13 条）时，I 的复制量是可观维护负担；I 若靠“命名表达式”消除复制，就退化为 II。

---

## 7. 结论（不选型）

1. **规则 1/2（规则形 cast）**：形态 I 的表达式能在**不打开 C++** 的前提下说清关系（`Split` 的 part 数、
   `Merge` 的 `parts-1`、`PerChunk` 的重数），并**天生给出符号步数 `f(binding)`**；精确 trace 仍需一个
   binding（chunk 数），但那是 cell 绑定而非实现细节。形态 II 的 TD 行**单独不可**说清；它依赖 plan 页，
   而 plan 页若承载 body+formula，则它本身已是“搬进注册表的形态 I”。
2. **规则 3（结构性）**：形态 I 的“不含分支”与“说清关系”不可兼得——要么写成程序 IR（前轮已否），
   要么退化为不透明 `Load(...Escape...)`，与形态 II 的 `cxxProc` 语义等价。两形态在此收敛，都只能到边界步。
3. **读/查/维护取舍**（在“关系必须显式”前提下）：
   - 读：I 自包含、无第二真相源；II 行 + plan 页两跳，但 plan 页对同族只学一次。
   - 查：I 天生可算 `stepCount` 与 part 覆盖，trace 只作回归；II 的纯 C++ plan 只能 trace/oracle 对账。
   - 维护：I 每规则复制、改动易漂移；II 集中共享、但新增 escape 与 plan 粒度是预算风险。
4. **I 是否可在不读 C++ 时说清关系**：**规则 1/2 可以**（证据：表达式 + 常量折叠即可得 4 parts / 3 merges /
   `1+chunks`）；**规则 3 不可以**（body 逃逸）。这是本实验记录的正反两面，不构成最终选型。

---

## 8. 未做与精确剩余

- **未做**：独立评审（≥3 人）→ 未执行；无真实读者数据。
- **未做**：形态 I 求值器原型未落地（只按 `spike-program-*` 的既有实测引用）；本轮不新增代码。
- **未做**：plan 页作为机器可读数据的可求值性未验证（`representation-spec.md` §2 仍是 schema 示意）。
- **未做**：未把 6 条同形/13 条 lane-stride 逐条展开，维护代价是按已测复用度估算（`emission-representation-study.md` §1.2）。
- **下一步最小动作**：组织 ≥3 名未读 emitter 的工程师按 §3.1 问卷独立作答两条附录（先规则 1/2）；
  若答 Q2 需打开 A3，则记录失败点并回到表示法重设计；规则 3 单独判“边界步是否可接受”。

## 附录

- 附录 A（形态 I 三条完整样例）：[`readability-experiment-form-I-samples.md`](readability-experiment-form-I-samples.md)
- 附录 B（形态 II 三条完整样例）：[`readability-experiment-form-II-samples.md`](readability-experiment-form-II-samples.md)
