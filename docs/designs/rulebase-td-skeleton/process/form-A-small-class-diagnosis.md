<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Form-A 小类阻塞只读诊断（26 条 cast 规则）

Status: read-only diagnosis. No \`.td\`, generated product, product C++ or checker
semantics were changed by this work; only this report is added.

> **词表注记（DEC-12，已批准）**：本文写于 DEC-12 之前，其中的 `Chunks`/`SourceChunks` domain
> 已被本次词表收敛取代：`Chunks` 删除（读作 `ResultChunks`），`SourceChunks` 暂缓（0 使用）。
> 原文保留为历史记录；以 `decisions.json` 的 `DEC-12-CONVERGENCE` 与 `representation-spec.md` §1.4 为准。

Authority / evidence:

* \`docs/designs/rulebase-td-skeleton/process/representation-spec.md\`（形态 A，§1.3 叶子闭集、
  §1.4 domain 闭集、§1.5 视图闭集、§3 检查器 C0–C9）。
* \`tools/vmi-rulegen/data/process/form-a-scan.json\`（每条 rule 的 reason/options/cell/failures）。
* \`tools/vmi-rulegen/data/process/emission-inventory.json\`（\`emitted[].steps\` 即 [VMI-RE] trace）。
* \`tools/vmi-rulegen/vmi_rulegen/form_a.py\`（\`view_for\`/\`_layout_parts\`/\`_check_groups\`）、
  \`form_a_scan.py\`（\`_prefix_candidates\`/\`_common_body\`/\`_fit\`/\`synthesize\`）。
* \`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp\`（各 handler 的 part 选择事实）。

## 0. 方法与归因口径

对 26 条规则穷举所有可由 trace 因子化出的形态 A 程序（\`prefix + 单个 ForEach<body>\`，
domain ∈ {ResultChunks, SourceChunks, Chunks}，以及无 ForEach 的平铺形式），用当前
\`form_a.evaluate_declaration\` 判定，并对照 \`form_a_scan.synthesize\` 的结论：

* **(a) 声明写错**：存在一条正确声明，在当前检查器下即通过；失败源于 scan 合成出的候选。
* **(b) 视图/domain 闭集缺项**：不改闭集时无任何声明可过，但按 ISA 事实扩/改视图表后可过。
* **(c) 检查器口径过严或不正确**：闭集足够，失败来自某条 C 检查或 scan 前置分类的判据；
  有反例（把该判据放宽/修正后同一声明即通过）。
* **(d) 真实表示缺口**：即使修正视图表并放宽 C2/C3，也没有单条形态 A 规则能复现全部 trace
  路径；必须拆规则（按变体/绑定）或引入新的绑定/排序语义。

反例脚本为只读临时诊断（\`/tmp/diag_*.py\`，未入库）：基线当前检查器、修正版
\`view_for\`（ratio part 列表按 lane-stride 取值）与把 C2/C3 限定到“折叠组”（含 Vor）后各跑一遍。

## 1. 逐条事实与归因

### 1.1 part-view-mismatch（11 条）——全部 (b)

11 条当前检查器下均无任何声明可过；把 \`view_for\` 改成
“ratio 的 part 列表 \`{EVEN,ODD}\`(×2)/\`{P0..P3}\`(×4) 按 LS 的 stride 每隔 stride 取一个”后
11 条全部通过。失败判据统一为 C2：
\`E_PART_VIEW_MISMATCH: Vcvt part set [...] != view [...]\`。

| rule | cell (src→dst, bit) | trace（op/part×数量） | 检查器 view / 观测 part | scan 候选 |
|---|---|---|---|---|
| R_FS_16_8_C_LS2 | fptosi c()→ls(2) 16→8 | pset_b16, vcvt EVEN (n=2) | {P0} / {EVEN} | 1 Vcvt EVEN |
| R_FS_32_16_C_LS2 | fptosi c()→ls(2) 32→16 | pset_b32, vcvt EVEN | {P0} / {EVEN} | 1 Vcvt EVEN |
| R_FU_16_8_C_LS2 | fptoui c()→ls(2) 16→8 | pset_b16, vcvt EVEN | {P0} / {EVEN} | 1 Vcvt EVEN |
| R_TF_32_16_C_LS2 | truncf c()→ls(2) 32→16, variant=preferred | 3 路径 pset_b32+EVEN×1/2/4 (n=2/3/5) | {P0} / {EVEN} | 1 Vcvt EVEN |
| R_TF_32_8_D2_LS2 | truncf d(2)→ls(2) 32→8 | pset_b32, pset_b8, P0, P2, vor (n=5) | {EVEN,ODD} / {P0,P2} | 2 Vcvt+1 Vor |
| R_TF_BF16X2_F4_D2_LS2 | truncf d(2)→ls(2) 32→8 | 2 路径 (n=7/13) pset(16,8), vbitcast, P0, vbitcast, P2, vor... | {EVEN,ODD} / {P0,P2} | 2 Vcvt+1 Vor+bitcast |
| R_TI_32_8_D2_LS2 | trunci d(2)→ls(2) 32→8 | pset_b32, pset_b8, P0, P2, vor (n=5) | {EVEN,ODD} / {P0,P2} | 2 Vcvt+1 Vor |
| R_XF_8_32_LS2_D2 | extf ls(2)→d(2) 8→32 | pset_b8, P0, P2 (n=3) | {EVEN} / {P0,P2}；另 0 Vor/2 parts | 2 Vcvt（无 Vor） |
| R_XF_8_32_LS4_C | extf ls(4)→c() 8→32 | 3 路径 pset_b8+P0×1/2/4 (n=2/3/5) | {EVEN} / {P0} | 1 Vcvt P0 |
| R_XF_8_32_LS4_C_F4 | extf ls(4)→c() 8→32 | pset_b8, P0, vbitcast (n=3) | {EVEN} / {P0} | 1 Vcvt P0+bitcast |
| R_XU_8_32_LS4_C | extui ls(4)→c() 8→32 | 2 路径 pset_b8+P0×1/4 (n=2/5) | {EVEN} / {P0} | 1 Vcvt P0 |

**归因 (b)**：§1.5 只写了 \`LS<s>（宽化）→ 每 chunk {EVEN}\`，没有 8-bit 源（ratio=4）的
\`P0\`/\`{P0,P2}\`，也没有 LS 窄化的 part 集。发射器事实（\`VMIRuleEmitter.cpp\`）是
“先取 ratio 的 part 列表，再按 LS 的 lane stride 每隔 stride 取一个”：

* \`evalLaneStrideSingleVcvt\` 固定 \`EVEN\`（ratio=2 的 LS 窄化/宽化）；
* \`evalPackedWidenLaneStrideSingle\`/\`evalExtUIDenseLane\`：源 8-bit → \`P0\`，否则 \`EVEN\`；
* \`evalPackedWidenFactor({P0,P2})\`（\`R_XF_8_32_LS2_D2\`）、\`extFactorParts\` 的
  \`kStridedPacked4Parts={P0,P2}\`（\`R_XI_16_32_D2_D4\` 的源侧）、
  \`evalNarrowWithParts\`/\`evalTruncIFactorBody\` 的 \`parts[partIndex*resultLaneStride]\`。

即缺项是：**(layout, ratio, lane-stride) → part 子集** 这一条通用视图行；只按
srcLayout 首布局取集的 \`view_for\` 无法表达。列表本身见 §5.1。

### 1.2 no-symbolic-skeleton（6 条）——全部 (d)

6 条在任何候选（含修正 view + 折叠组口径）下都“无 prefix + 周期 body 可同时复现全部路径”。
把同一 rule 的路径按发射器分支/绑定拆开后各自可拟合，说明这是**一条 def 覆盖多个骨架**的
表示缺口，而非声明/闭集问题。

| rule | cell | 路径（拆分后） | 单规则不可拟合的原因 |
|---|---|---|---|
| R_TI_16_8_C_LS2 | trunci c()→ls(2) 16→8 | 载体(NOSAT) vbitcast×1/×2；lane pset_b16+EVEN | \`evalTruncICarrier\` 与 \`evalTruncILaneStride\` 由 \`saturate==NOSAT\` 分派，两条骨架互斥 |
| R_TI_32_16_C_LS2 | trunci c()→ls(2) 32→16 | 载体 vbitcast×1/2/4；lane pset_b32+EVEN | 同上 |
| R_TI_32_8_C_LS4 | trunci c()→ls(4) 32→8 | lane pset_b32+P0×4；载体 vbitcast×1 | 同上 |
| R_XF_16_32_C_D2 | extf c()→d(2) 16→32 | pset_b16+[EVEN,ODD]；pset_b16+[EVEN,EVEN,ODD,ODD] | \`evalEvenOddPartMajor\` 的 part-major 顺序，单个 ForEach body 只能 chunk-major 重复 |
| R_XF_8_32_LS2_D2_F4 | extf ls(2)→d(2) 8→32 | pset_b8+[P0,bitcast,P2,bitcast]；…[P0,bitcast,P0,bitcast,P2,bitcast,P2,bitcast] | \`evalPackedWidenFactor\` part-major × 可变 sourceCount |
| R_XF_BF16_F32_CC | extf c()→c() 16→32, variant=preferred | pset16,vdup,vintlv×2,vbitcast×4；pset16,vdup,vintlv,vbitcast×2 | \`evalBf16PairWidening\` 的交错链长度随 binding 非均匀变化（该规则无 Vcvt，单路径其实可过） |

**归因 (d)**：形式 A 只有单个 \`ForEach\`，body 必须是固定周期；part-major 顺序、随绑定
非均匀变化的 vintlv/vbitcast 链、以及 \`saturate\` 分派出的两套骨架都无法由一条规则表达。
出路是每条 def 按变体/绑定拆成多条规则（规则数增长），或引入第二个/有序的绑定语义（形态变更）。

### 1.3 wildcard-layout（3 条）——全部 (c)

| rule | cell | trace | 事实 |
|---|---|---|---|
| R_BC_EQWIDTH | bitcast any→sameAsSrc | vbitcast×1/2/3 | **当前检查器下即通过**：\`ForEach<ResultChunks>{Vbitcast()}\` 无 Vcvt → C2 空转。scan 在拟合前无条件短路到 \`wildcard-layout\` |
| R_FPI_SAMEWIDTH | fptosi any→sameAsSrc 32→32 | pset_b32+vcvt；pset_b16+vcvt | 通配 cell 覆盖两个具体 cell；具体化后仍被 part-less Vcvt 判 \`E_PART_COUNT_MISMATCH\`，修正 UNIT 后两条各自 dag |
| R_SF_32_32_SAME | sitofp sameAsSrc→sameAsSrc 32→32 | pset_b32+vcvt×2；pset_b32+vcvt | 具体化 c()→c() 后为 part-less Vcvt；修正 UNIT 后 \`Pset(32); ForEach{Vcvt()}\` 通过 |

**归因 (c)**：scan 的 \`synthesize\` 在拟合前无条件判 \`WILDCARD_LAYOUT\`（\`form_a_scan.py:320\`），
对无 part 语义的 bitcast 是过严的（反例 R_BC_EQWIDTH 本身可过）；而 R_FPI_SAMEWIDTH/
R_SF_32_32_SAME 的剩余阻塞是检查器未实现 §1.5 的 \`C → {UNIT}\`（见 §5.2）。具体化
（\`AnyLayout/SameAsSrc\` 展开为有限 cell）是 §1.5 既定流程，属规则库工作，不构成闭集缺项。

### 1.4 part-count-mismatch（3 条）

| rule | cell | trace | 判据 | 归因 |
|---|---|---|---|---|
| R_TF_16_16_CC | truncf c()→c() 16→16 | pset_b16, vcvt（无 part） | \`1 Vcvt leaves for 0 distinct parts\` | **(c)**：§1.5 \`C→{UNIT}\` 未实现，part-less Vcvt 未计为 1 个 part |
| R_TI_32_16_D2_C | trunci d(2)→c() 32→16 | pset_b32,pset_b16,EVEN,ODD,vor,EVEN,ODD,vor (n=8) | \`4 Vcvt for 2 parts\`，\`2 Vor for 2 parts (want 1)\` | **(a)**：存在正确声明 \`let %m32=Pset(32); let %m16=Pset(16); ForEach<ResultChunks>{%e=Vcvt(EVEN);%o=Vcvt(ODD);Vor(%e,%o)}\`，当前检查器下即通过；scan 的 \`_fit\` 选错 prefix（见 §5.3） |
| R_XI_16_32_D2_D4 | extsi d(2)→d(4) 16→32 | pset_b16,EVEN,EVEN,ODD,ODD (n=5) | \`4 Vcvt for 2 parts\`，\`0 Vor for 2 parts (want 1)\` | **(c)**：\`evalExtSIFactor\` 一次产出 \`parts×sourceParts\` 个独立结果（part-major、无 Vor），C2/C3 却把它当“一个折叠组”；限定到折叠组后即过 |

### 1.5 arity-mismatch（2 条）——(c)

| rule | cell | trace | 判据 |
|---|---|---|---|
| R_XF_8_32_C_D4 | extf c()→d(4) 8→32 | pset_b8, P0, P1, P2, P3 (n=5) | \`0 Vor leaves for 4 parts (want 3)\` |
| R_XI_8_32_C_D4 | extsi c()→d(4) 8→32 | pset_b8, P0, P1, P2, P3 (n=5) | \`0 Vor leaves for 4 parts (want 3)\` |

**归因 (c)**：C3 \`#Vor == #Vcvt - 1\` 只对“把多个 part 折叠成一个结果”的窄化成立；
\`evalPackedWidenFactor\`/\`evalExtSIFactor\` 的宽化每个 part 各产一个结果，Vor 数应为 0。
把 C3 限定到含 Vor 的折叠组后两条即过。§1.8 已列出该选项（“scope C3 to folding groups only,
or use #Vor == max(#Vcvt - 1, 0) for un-merged widening”）。

### 1.6 variant-split（1 条）——(d)

| rule | cell | trace | 事实 |
|---|---|---|---|
| R_TF_BF16_F32_CC | truncf c()→c() 32→16, variant=preferred | strict_or_sat: n=2,7；fastmath_z_nosat: n=4,5,8 | \`emitted[].variant\` 有两个值 → \`VARIANT_SPLIT\` |

**归因 (d)**：一条 def 覆盖两套变体骨架，形态 A 要求一条规则一个变体；但按变体拆开后
\`strict_or_sat\` 分量仍不拟合（n=2 触发 part-view、n=7 触发 part-count），
\`fastmath_z_nosat\` 的单路径才可过。因此仅“按 variant 拆”不足以解决，需要按变体+binding
共同拆分或新的表示能力。

## 2. 汇总

### 2.1 归因计数

| 归因 | 数量 | 规则 |
|---|---|---|
| (a) 声明写错 | **1** | R_TI_32_16_D2_C |
| (b) 视图/domain 闭集缺项 | **11** | R_FS_16_8_C_LS2, R_FS_32_16_C_LS2, R_FU_16_8_C_LS2, R_TF_32_16_C_LS2, R_TF_32_8_D2_LS2, R_TF_BF16X2_F4_D2_LS2, R_TI_32_8_D2_LS2, R_XF_8_32_LS2_D2, R_XF_8_32_LS4_C, R_XF_8_32_LS4_C_F4, R_XU_8_32_LS4_C |
| (c) 检查器口径过严/不正确 | **7** | R_BC_EQWIDTH, R_FPI_SAMEWIDTH, R_SF_32_32_SAME, R_TF_16_16_CC, R_XI_16_32_D2_D4, R_XF_8_32_C_D4, R_XI_8_32_C_D4 |
| (d) 真实表示缺口 | **7** | R_TI_16_8_C_LS2, R_TI_32_16_C_LS2, R_TI_32_8_C_LS4, R_XF_16_32_C_D2, R_XF_8_32_LS2_D2_F4, R_XF_BF16_F32_CC, R_TF_BF16_F32_CC |
| 合计 | **26** | 与 form-a-scan.json 的 rules.reportReasons 一致 |

### 2.2 一天内可修清单（8 条，纯工具侧，不需新 ISA 语义）

1. **R_TI_32_16_D2_C**（a）：修 \`form_a_scan._prefix_candidates\`/\`_fit\` 的 prefix 优先级
   （见 §5.3）；\`--scan-form-a\` 重跑即把该条移入 list 1。
2. **(c) 口径修正 7 条**：
   * 折叠组口径（C2/C3 只在含 Vor 的组上判）：R_XI_16_32_D2_D4, R_XF_8_32_C_D4, R_XI_8_32_C_D4；
   * \`C → {UNIT}\` + part-less Vcvt 计 1 part：R_TF_16_16_CC, R_SF_32_32_SAME, R_FPI_SAMEWIDTH
     （后者还需按 §1.5 流程具体化成 32/16 两条规则）；
   * wildcard 短路改为“仅在存在 result group 时才判 \`WILDCARD_LAYOUT\`”：R_BC_EQWIDTH。

   改动集中在 \`form_a._check_groups\`（约 20 行）、\`form_a.view_for\`（UNIT 分支）、
   \`form_a_scan.synthesize\` 的短路顺序。风险：改变既有 C2/C3 语义，必须同步
   \`test_form_a\` 的正/负用例与 §3.4 条款文字；建议加“un-merged widening”与“same-width C”
   两个正例、一个“part-major 多结果”用例。

### 2.3 需要设计决策清单（18 条）

1. **视图闭集扩展（11 条，b）**：把 §1.5 的 \`VIEW(cell)\` 从“按首个 layout 取整集”改为
   “ratio × lane-stride 子集”，并补 8-bit 源与 LS 窄化的行。需要 ISA 证据（\`LS<s>\` 在 ratio=4
   下取 \`P0\`/\`{P0,P2}\` 的语义）与 \`view_for\`/\`_layout_parts\` 重写；影响 \`test_form_a\` 的
   \`test_view_part_sets\`。
2. **part-major / 变体拆规则（7 条，d）**：6 条 no-symbolic 与 R_TF_BF16_F32_CC 需要按
   \`saturate\`/variant/binding 拆 def，或引入第二个绑定/顺序语义。前者是规则库结构变更
   （规则数增长、共享签名重绑），后者是形态 A 本身的扩展，需单独设计。
3. **通配具体化**：\`AnyLayout/SameAsSrc\` 规则（至少 R_FPI_SAMEWIDTH 的 32/16 两 cell）按
   §1.5 展开为有限 cell，属规则库拆分工作量。

## 3. 结论：发现的检查器/扫描器真 bug（有反例）

1. **\`form_a_scan._fit\` prefix 优先级缺陷（确定性 bug）**。\`_prefix_candidates\` 把
   “只含源位宽 Pset 的前缀”排在“含任意 Pset 的前缀”之前，\`_common_body\` 又会把整段剩余序列
   当成一个周期 body 接受，于是 R_TI_32_16_D2_C 选中 prefix=[pset_b32]（body 长 7，含 4 个
   Vcvt/2 个 Vor）而非正确 prefix=[pset_b32,pset_b16]（body 长 3）。反例：正确声明在当前
   检查器下 ok=True。
2. **wildcard 前置分类过严（误报）**。\`synthesize\` 在尝试拟合前就对
   \`any\`/\`sameassrc\` 判 \`WILDCARD_LAYOUT\`；对 \`R_BC_EQWIDTH\`（纯 Vbitcast，无 Vcvt，
   C2 空转）该声明实际通过 C0–C9。
3. **\`C → {UNIT}\` 未实现（与 §1.5 直接冲突）**。\`_layout_parts\`/\`view_for\` 对 \`c()\` 返回空集，
   \`_check_groups\` 又把 part-less Vcvt 计为 0 个 part，导致同宽 \`C\` 规则
   （R_TF_16_16_CC、R_SF_32_32_SAME、R_FPI_SAMEWIDTH）报 \`E_PART_COUNT_MISMATCH\`。
4. **C2/C3 作用域不是“折叠组”**。\`result_groups\` 返回整个 ForEach body，而不是按 sink 折叠的
   组；对非折叠的多结果宽化误报 \`E_ARITY_MISMATCH\`/\`E_PART_COUNT_MISMATCH\`
   （R_XF_8_32_C_D4、R_XI_8_32_C_D4、R_XI_16_32_D2_D4、并对 R_XF_8_32_LS2_D2 追加失败）。
5. **\`view_for\` part 集推导与发射器不一致**。以“首个非空 layout”取整集，忽略 ratio 与
   lane-stride；这是 11 条 part-view 误报的直接实现原因（与 (b) 的闭集缺项一起修）。

## 4. 复现

只读诊断不改变仓库行为；代码修改前可如下复现本报告结论：

    python3 /tmp/diag_form_a.py     # 现有检查器下穷举形态 A：26 条是否有可过声明
    python3 /tmp/diag_cf.py         # 修正 view + 折叠组口径后的反事实通过集合
    python3 /tmp/diag_fit.py        # R_TI_32_16_D2_C 的 prefix 证据
    python3 /tmp/diag_fpi.py        # 通配具体化 + UNIT 修正后的 dag 结果

回归基线（本次未改产品代码）：

    python3 -m unittest discover -s tools/vmi-rulegen/tests
    # Ran 152 tests, 2 failures（test_emission_inventory 的 sourceAnchor 空值，live
    # llvm-tblgen 抽取的环境性失败；在本改动前即存在，与本报告无关）
    python3 -m unittest tools.vmi-rulegen.tests.test_form_a   # 全绿

## 5. 剩余与下一步

* 若接受口径修正：先落 §2.2 的 8 条（scan 合成器 1 处 + C 检查 3 处 + 短路顺序 1 处），
  预计 0.5–1 天（含测试与 §3.4 文案同步），可把 26 条中 8 条移入 list 1。
* 若推进视图闭集：需先补 ratio×lane-stride 的 ISA 证据，再改 §1.5 与 \`view_for\`，覆盖 11 条 (b)。
* 余下 7 条 (d) 与通配具体化需要规则库拆分/形态扩展的设计决策，超出本诊断范围。
