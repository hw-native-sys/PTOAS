<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 设计：`emitExpr` 表示法的正确性模型

> 状态：**只读设计**。本文只写文档，不落 `.td`、不改产品代码、不改生成产物。
> 权威输入：分支 `feature/vmi-layout-solver-cost-rework`，HEAD `7f39cc2fbaa3816a9dd1bdfbbefba7450ca87665`。
> 规范权威：[representation-spec.md](representation-spec.md)；迁移权威：
> [migration-plan-to-product.md](migration-plan-to-product.md)；现有事实：
> [S4-step1-emit-steps-interpreter-findings.md](S4-step1-emit-steps-interpreter-findings.md)（下称 S4-step1）、
> [S4-step1-d2d4-part-major-gap-proposal.md](S4-step1-d2d4-part-major-gap-proposal.md)（下称 S4-d2d4）、
> [S3-first-batch-findings.md](S3-first-batch-findings.md)、[S3-batches-2-6-findings.md](S3-batches-2-6-findings.md)、
> [form-A-small-class-diagnosis.md](form-A-small-class-diagnosis.md)、[form-A-feasibility-report.md](form-A-feasibility-report.md)、
> [shape-static-predicate-design.md](shape-static-predicate-design.md)、[predicate-mechanism-design.md](predicate-mechanism-design.md)。
>
> 本文正面回答四个质疑：(1) 结果归属只由步骤顺序隐含；(2) 最强的 `declared==emitted` 对比的是
> **将被删除的旧 C++ 路径**，S4 后 oracle 消失；(3) 序列对账既会误报无语义顺序差异、又会漏掉结果槽映射；
> (4) 解释器双跑已见 3 处声明≠发射（2 处已修，1 处 `R_XI_16_32_D2_D4` 因结果映射隐式而无法表达）。
> 本文给出正确性模型、不变量清单、独立 oracle 组合、迁移期/切换后验证协议、57 条声明的迁移影响与
> 不可验证项清单。**本文不实现、不批准 `emitFunc`、不决定最终语法**；这些是留给用户的裁决点（§8）。

---

## 0. 一页速览

**正确性命题（本文定义的目标）**：给定一条规则的 `emitExpr` 声明 `D` 与一个运行时绑定 `b`，
发射的 IR（SSA 数据流 + 结果槽向量 + 步骤序列）**必须唯一确定**，即"声明即实现"。

当前 `emitExpr` 不满足该命题，缺口有四类，与四个质疑一一对应：

| # | 缺口 | 证据锚点 |
|---|---|---|
| G1 | **结果归属隐式**：叶子只产出 `let` 值，谁是规则结果、写到哪个结果槽由步骤顺序 + C++ `plan.results.push_back` 决定 | `VMIRuleEmitter.cpp:249-252`（`VMIRuleEmitPlan.results`）、`:7150`（`replaceOpWithFlatConvertedValues` 位置映射） |
| G2 | **唯一强 oracle 是旧路径**：`declared==emitted` 对比 `evalEmit` 的 plan；S4 要删 `evalEmit` | migration-plan-to-product.md §3 S4；`VMIRuleEmitter.cpp:3294`（`evalEmit`）、`:3590` |
| G3 | **序列对账口径不对**：逐项比较 `(op, part)`，顺序差异=错；但 `(op,part)` 里没有结果槽，映射变化=漏 | representation-spec.md §3.3 C7、§3.5 第 2/3 条 |
| G4 | **domain 基数不唯一**：规范写 `ResultChunks = resultCount`，C++ 影子解释器写 `min(sourceParts, resultTypes)`，Python 检查器用"拟合任意 n" | representation-spec.md §1.4；`VMIRuleStepInterpreter.cpp:252-263`；`form_a.py:783-797`（`_solve`） |

**本文要解决的**：
1. 给出每个叶子/步骤的显式签名，把**结果槽归属**从"位置隐含"改为"声明显式"（§2，A）；
2. 给出一组**不依赖旧实现**的结构不变量及其判定算法、能捕获/不能捕获（§3，B）；
3. 给出**独立语义 oracle** 的候选评估、推荐组合与覆盖目标（§4，C）；
4. 给出**迁移期 vs 切换后**的验证协议，并明确 `declared==emitted` 只是迁移期临时对账（§5，D）；
5. 评估结果槽显式化对 **57 条 TD 声明**的逐族影响，以及它是否顺带解决 `R_XI_16_32_D2_D4`（§6，E）；
6. 列出当前**无法验证**的正确性、必须记 gap 而非默认通过（§7，F）。

**本文不解决的**：不实现任何解释器/检查器/oracle；不决定 `slot=` 最终语法与是否引入槽→`(part, source)`
派生（§2.6、§6.3、§8 的待定项）；不修 11 条视图缺项与 7 条真实表示缺口（属 S2/S5）；不覆盖 71 条无 trace cast；
不批准任何 `emitFunc`（`approvedEmitFuncs` 保持 `[]`）。

---

## 1. 现状与口径（HEAD `7f39cc2f`）

### 1.1 两个声明面、三套检查

- **TD 声明面**：`VMIEmitRule.emitExpr`（`VMICommon.td:527`）已有 **57** 条（`grep -c 'emitExpr ='` 命中 57）。
  `emit`（原 42）与 `emitCount`（原 23）已在 commit `8a85843c0` 从 `VMIEmitRule` schema 退役
  （`VMICommon.td:525-527` 的注释："The retired `list<VMIEmitStep> emit` and `dag emitCount` carriers are gone"）。
  migration-plan-to-product.md §1.2 记的 42/23 是退役前口径。
- **工具声明面**：`data/process/form-a-declarations.json` 仍有 **61** 条 review 过的声明（含 4 条通配 def 无法写进产品 TD，
  S3-batches-2-6-findings.md §2）。`--check-declared-emitted` 默认读这 61 条；加 `--emit-steps` 后对 TD 的 57 条做表-声明-TD 三方 parity。
  **后续（本文 HEAD 之后）**：`part` 降回叶子参数后这 4 条已可在自身通配 cell 上通过构建期
  校验，见 `S4-step6-part-leaf-parameter-findings.md`。
- **发射路径**：`vmi-rule-emit` 默认 `drive`（`include/PTO/Transforms/Passes.td:1346`），仍由 `evalEmit`
  的 rule-id if 链 + 28 个 `eval*` 过程发射；`steps` 才是"drive + 影子步骤表对账"（`VMIToVPTOPatternInternals9.cpp:45-100`）。
  **旧路径仍权威**，`emitExpr` 是第二声明面。

### 1.2 当前绿色基线与关键红点（实测）

| 检查 | 结果 |
|---|---|
| `--check-declared-emitted`（61 声明，工具面） | OK：`declarations=61 / emitExpr=61 / ok=61`；加 `--emit-steps` 后 `emitStepsRules=57 / emitStepsUsed=57` |
| `--check-emit-steps`（TD↔表↔声明 parity） | OK：`reconciled=57 / tableRules=57 / tdRules=57` |
| `--check-emitfunc-approval` | OK：`approved=0 / used=0` |
| `--scan-form-a` | `rules: 208 / dag 61 / report 147`；`requirements: 311 / dag 80 / report 231` |
| `--check-predicates` | 7/7/0/0（predicate-mechanism-design.md §1.1） |
| 单测 `tools/vmi-rulegen/tests` | 205 tests，**2 failures**（`test_emission_inventory`，S3 记录的既有环境红，非新增） |
| C++ 影子双跑 `-vmi-rule-emit=steps` | 1111 个 `.pto`（`test/lit/vmi_new` + `test/lit/vpto`）中 **1 个失配**：`R_XI_16_32_D2_D4 declared=9 emitted=5` |

S4-step1 §2 在 commit `98bf2b477` 记录的是 125 matches / 54 agree / **3 diverge**；其中
`R_XI_8_32_GS_DENSE`、`R_XU_8_32_GS_DENSE` 已由 commit `c429358c8`（GS dense carrier-chain 声明对账）修好，
**当前只剩 `R_XI_16_32_D2_D4` 一条**。

### 1.3 57 条声明的结构统计（`emission-inventory.json` 的 `declared.emitExpr` 实测）

- 每条恰好 **1 个 `ForEach`**：`ResultChunks` **27** 条、`GSChunks` **30** 条。
- 叶子总 **171**：`Pset` 57、`Vcvt` 69、`Vbitcast` 25、`Vor` 11、`Vzunpack` 3、`Vsunpack` 2、`Vdup` 2、`Vintlv` 1、`Vdintlv` 1。
- ForEach body 叶子数直方图：`1→38, 2→8, 3→3, 4→5, 6→1, 7→1, 12→1`。
- **最终结果 sink**（未被后续引用的结果型叶子）共 **80** 个：`Vcvt` 46、`Vbitcast` 20、`Vor` 9、`Vzunpack` 3、`Vsunpack` 2。
  单 sink 规则 **44** 条；多 sink 规则 **13** 条（2/3/4/5 sink 分别为 8/1/3/1 条）。
  `R_XI_16_32_D2_D4` 正是 4 sink 之一。
- 归属 handler 共 19 种，最大的是 `evalExtUIGroupSlot`（15）与 `evalLaneStrideSingleVcvt`（7）。

> 口径说明：sink 数是本文用未消费叶子从声明文本推导的**工具侧统计**，不是现有检查器字段；
> 现有检查器根本不判结果槽（§3.3）。

---

## 2. A. 叶子与步骤的显式语义

### 2.1 判定目标：声明 + 绑定 ⇒ 唯一 IR

给一条规则 `R`，设 `b = (sourceParts, resultTypes, srcBits, dstBits, layout, variant, …)` 为运行时绑定
（`VMIRuleBindings`，`VMIRuleEmitter.cpp`）。要求存在一个**确定性**语义函数：

```text
Lower(R.emitExpr, b) -> (SSA, steps, results)
```

其中 `SSA` 是 op 实例与操作数引用构成的数据流，`steps` 是发射序列，`results` 是长度
`|resultTypes(b)|` 的结果值向量。**唯一性**指：两个实现若都满足声明语义，则 `SSA` 与 `results` 在
值同构意义下相同；`steps` 只允许保 `SSA`/`results` 的调度差异（见 §5.3）。

当前 `Lower` 不唯一，因为三个要素未声明：**结果槽归属**（§2.3）、**domain 基数**（§2.4）、
**槽→(part, source) 映射**（§2.5）。

### 2.2 叶子签名表（操作数、结果归属、mask/part/参数）

`->` 左侧是操作数（值引用或字面量），右侧是产出的值类别。`slot` 是本文提议新增的显式结果归属参数（§2.3）；
"slot?" 列写 `是` 表示该叶子必须能成为某个结果槽的来源，`中间` 表示只可能被消费。

| 叶子 | 操作数（签名） | typed 参数 | 产出 | slot? | 现状缺口 |
|---|---|---|---|---|---|
| `Pset` | — | `bits ∈ {8,16,32}` | `Mask` | 否 | `bits` 与消费方 vreg 存储位宽的一致性未判（§3 B3） |
| `Vcvt` | `src`（值引用）、`mask`（`Pset` 值） | `part ∈ {EVEN,ODD,P0..P3}`（可空=UNIT）、`slot`（新增） | `VReg` | 是 | `part` 为字面量；factor 族每 part 一结果时 part 随槽变化，当前无法写 |
| `Vor` | `src0`、`src1`（值引用）、`mask` | `slot`（新增） | `VReg` | 是 | 折叠树形状不可声明（左折/平衡树），trace 也不记（representation-spec §3.5 第 3 条） |
| `Vbitcast` | `src` | `slot`（新增） | `VReg` | 是 | 源/结果视图由 cell 决定，声明不写 |
| `Vzunpack` | `src` | `slot`（新增） | `VReg` | 是 | — |
| `Vsunpack` | `src` | `slot`（新增） | `VReg` | 是 | — |
| `Vintlv` | `src0`、`src1` | `view`、`slot0`/`slot1`（新增，两结果） | `VReg`×2 | 是（双） | `view` 当前不进声明，靠 C++ 默认 |
| `Vdintlv` | `src0`、`src1` | `view`、`slot0`/`slot1` | `VReg`×2 | 是（双） | 同上 |
| `Vdup` | `mask`（或 `zero`） | `kind ∈ {ZERO,BROADCAST,IOTA}`、`slot`? | `VReg` | 可能是 | `kind` 不在 trace（仅 `(op,part)`），**未验证**（representation-spec §1.3 表、§3.5 第 11 条） |

签名必须覆盖的三件事：**值绑定**（`let %v = ...`，已有）、**结果归属**（`slot=`，缺）、
**mask/part/参数**（部分有、部分缺）。

### 2.3 结果归属显式化（G1 的修法）

**提议语义**：结果型叶子（上表 `slot? = 是`）必须带一个结果槽标注 `slot=%s`；未带者视为中间值。
设规则绑定的结果槽数为 `N = |resultTypes(b)|`。定义

```text
Slots(D, b) = { 槽标注实例 | 对 D 展开 (unroll) 后的每个结果型叶子 }
```

**结果槽不变量（新）**：`Slots(D,b)` 是到 `{0,…,N-1}` 的**双射**（每槽恰好写一次、全覆盖、无越界）；
`results[i] = Slots(D,b)⁻¹(i) 的值`。步骤顺序**不再是**结果归属权威。

三类写法（按规则结构选择，具体语法待用户裁决，§8）：

1. **每迭代一个结果（44 条单 sink 规则）**：`slot=%c`（`ResultChunks`）或 `slot=%p`（`GSChunks`）；
   例如窄化折叠以 `Vor` 为 sink，`let %r = Vor(..., slot=%c)`。
2. **每迭代多个结果（多 sink 的 factor/宽化族）**：`slot` 由槽→`(part, source)` 映射给出（§2.5）。
3. **静态多结果（body 内固定若干 sink）**：`slot=0,1,…` 字面量。

为何这修 G1：`VMIRuleEmitPlan.results` 的向量顺序来自 `plan.results.push_back` 的**执行先后**
（`VMIRuleEmitter.cpp` 中 30+ 处，如 `evalExtSIFactor:3169`），`replaceOpWithFlatConvertedValues(:7150)`
再把它**按位置**接到 op 结果。显式 `slot=` 让结果向量由映射组装，从而与发射顺序解耦。

### 2.4 domain 基数公式的唯一确定（G4 的修法）

**规范定义**（representation-spec.md §1.4）：`ResultChunks` 大小 = `resultCount`（绑定的 `resultTypes` 数）；
`GSChunks` 大小 = 物理载体 part 数 = `numGroups / slots`（= `|sourceParts|`）。

**两条实现与规范不一致**：

- C++ 影子解释器：`ResultChunks = min(sourceParts, resultTypes)`（`VMIRuleStepInterpreter.cpp:255-257`）
  ——这是"循环走窄侧"的启发式，不是规范定义；
- Python 检查器：`_solve` 反解 `n` 使 `UNROLL` 等于 trace（`form_a.py:783-797`），**对任意 n 都能拟合成功**。

`R_XI_16_32_D2_D4` 就是两者分裂的实证：`--check-emit-steps` 报
`declared==emitted over formula 1 + 4*ResultChunks, 5 leaf(ves) and 1 path`（拟合出 `ResultChunks=1`），
而 C++ 双跑报 `declared=9 emitted=5`（`min(2,4)=2`）。**同一个声明被两个"oracle"判成一对一错**，
说明基数公式必须先唯一化，再谈对账。

**修法**：把 `Size(domain, b)` 定义成绑定的**闭式函数**，检查器与解释器都用它，禁止求解拟合：

```text
Size(ResultChunks, b) = |resultTypes(b)|
Size(GSChunks, b)     = |sourceParts(b)|          # 物理载体 part 数
Size(SourceChunks, b) = |sourceParts(b)|          # 按需，当前 0 条使用（DEC-12）
```

### 2.5 视图与槽映射（SlotView）

现有 §1.5 的视图 `View(layout, ratio, laneStride)` 给出**有序 part 集**，但不给出"第几个结果槽对应哪个
part / 哪个 source chunk"。发射器自己算：`sourceIndex = partIndex·resultCount + chunk`
（`VMIRuleEmitter.cpp:2026-2028`），并明确规定"形态 A 不写它、检查器也不判它"
（representation-spec §3.5 第 9 条）。这正是结果槽映射能"漏判"的根因（G3）。

**提议**：把该映射提升为 cell 的显式视图的一部分：

```text
SlotView(cell, b): {0..N-1} -> (part, sourceChunk)      # part-major / carrier 族使用
```

对 `R_XI_16_32_D2_D4` 这类 `parts × sources` 的 part-major 规则：
`SlotView(i) = (parts[i / |sourceParts|], i % |sourceParts|)`，与执行器
`partIndex·sourceParts + chunkIndex` 的赋槽顺序互逆。

**边界**：`SlotView` 是"把执行器约定显式化"，不是新的独立事实；没有 ISA/文档证据前，它只能来自现有
执行器行为，因此**不能**用来证明执行器本身选对了 part 子集（那要靠 §4 的 CA/golden 与 S2 的视图表修正）。
这一点必须如实标注（§7）。

### 2.6 A 的结论与待定

**结论**：满足以下四条时，`Lower(D,b)` 唯一：

- (A1) 每个结果型叶子显式写 `slot=`，且 `Slots(D,b)` 是双射（§2.3）；
- (A2) `Size(domain,b)` 是绑定的闭式函数，不用 `min` 也不用拟合（§2.4）；
- (A3) `part`（及 factor 族的 source chunk）由 cell 的 `PartView`/`SlotView` 唯一给出（§2.5）；
- (A4) 数据流闭包：每个操作数都解析到唯一先定义值，mask 唯一解析（§3 B2/B3）。

**待定（用户裁决）**：`slot=` 的确切语法（typed 参数 vs `let` 绑定名 vs 结果槽列表）；
是否承认 `SlotView`/`PARTS[...]` 这类"槽→(part,src)"派生；`Vdup.kind`、`Vintlv.view` 是否进声明。

---

## 3. B. 结构不变量（不依赖旧实现）

这一节的不变量只用 `(R.cell, R.emitExpr, b)` 三类输入，**不读 `evalEmit`、不读 `[VMI-RE]` 的旧 plan**；
因此 S4 删除旧路径后仍可运行。下面给出清单、判定算法与能捕获/不能捕获。

### 3.1 不变量清单与判定算法

- **B1 形态与词表（=C0/C1，已有）**：`emitExpr`/`emitFunc` exactly-one-of；`emitFunc` 须 `funcReason` 非空、
  名字已注册且 ∈ `approvedEmitFuncs`；叶子 ∈ 闭集；`ForEach` domain ∈ 闭集且绑定相关非结构。
  算法：静态遍历 AST + 查闭集表。失败码 `E_EMIT_FORM/E_FUNCREASON_MISSING/E_FUNCREF_UNKNOWN/E_EMITFUNC_UNAPPROVED/E_LEAF_*/E_DOMAIN_*`。
- **B2 作用域与值解析（=C6，已有）**：操作数只能引用同作用域/外层且文本更早绑定的 `let` 值或 domain 下标；
  无悬空、无重复绑定、无后向引用。算法：`_scope_block`（`form_a.py:686`）单遍环境表。
- **B3 mask 语义（=C5，需加强）**：每个 mask 操作数解析到 `Pset` 值；`Pset.bits` 必须等于消费 leaf 的操作数
  存储位宽（`vmiRuleMaskTypeForVReg`，`VMIRuleEmitter.cpp:256-265`：8→b8、32→b32、其余→b16）。
  现状只查"是 Pset"（`form_a.py:682`），不查位宽关系。
- **B4 结果槽双射（新增，§2.3）**：`Slots(D,b)` → `{0..N-1}` 双射。算法：unroll 后收集 `slot=` 实例，
  建多重集，判等于 `{0..N-1}`。失败码建议 `E_SLOT_BIIECTION`（缺槽/重槽/越界分开报）。
- **B5 槽类型与位宽（新增）**：`slot=i` 的来源值类型必须等于 `resultTypes(b)[i]`；元素位宽、
  vreg 元素数一致。算法：静态类型标注 + 绑定结果类型比对。失败码 `E_SLOT_TYPE`。
- **B6 叶子 `part` 合法性（=C2，已按"part 是叶子参数"修正）**：`part` 是 `Vcvt` 的叶子参数；
  检查器只校验**陈述了** `part` 的叶子其取值 ∈ `PartView(cell,b)`，空 `part` 不做校验；通配 cell
  上的非空 `part` 停手报 `E_PART_UNDECIDABLE`（§1.8）。折叠组仍要求 `#Vcvt == #parts`；未合并
  宽化不判 arity。算法：`_check_groups` + `view_for`。落地见
  `S4-step6-part-leaf-parameter-findings.md`。失败码
  `E_PART_VIEW_MISMATCH/E_PART_UNDECIDABLE/E_PART_COUNT_MISMATCH`。
- **B7 arity 关系（=C3，需限定作用域）**：**折叠组**（含 `Vor`）满足 `#Vor == #parts-1`；
  未合并宽化（`#Vor == 0`）满足 `#Vor == 0`。算法：`_check_groups`。失败码 `E_ARITY_MISMATCH`。
- **B8 步数公式自洽（新增，替换 C4 的拟合）**：`|UNROLL(D, Size(·,b))|` 必须等于由符号公式
  `const + Σ coeff·Size(domain,b)` 代入同一 `b` 得到的值；**不接受**任何使二者相等的自由 `n`。
  算法：先按 B9 求 `Size`，再与 `stepCount` 比对。失败码 `E_STEPCOUNT_FORMULA`。
- **B9 domain 基数公式（新增，§2.4）**：`Size` 必须是闭式（§2.4）；声明的系数结构必须与规范形状一致。
  这是 B8 的前置，独立报 `E_DOMAIN_CARDINALITY`。
- **B10 emit 形状与视图的域一致性**：`Pset` bits、`part` 字面量、`Vbitcast`/unpack 的目标宽度必须与
  cell 的 `(srcBits, dstBits, ratio, laneStride)` 推导一致。算法：由 cell 推导期望值，与声明比对。
- **B11 操作数 arity/角色**：每个叶子的操作数个数与 §2.2 签名一致（`Vcvt` 2、`Vor` 3、`Vbitcast` 1 …）；
  `src` 类操作数必须指向源伪值或已绑定 vreg。算法：签名表驱动。
- **B12 数据流无环与拓扑一致**：`let` 链 + 引用构成 DAG；文本序是合法拓扑序。
- **B13 结果槽与发射顺序解耦（协议条款，非静态判据）**：对账时不得因 `(op,part)` 顺序不同而判错，
  须以 B4/B5 + 数据流边为准（§5.3）。

### 3.2 能捕获 / 不能捕获

| 不变量 | 能捕获 | 不能捕获 |
|---|---|---|
| B1/B2 | 形态混用、未批准过程、未知叶子/domain、悬空/后向引用 | 叶子语义是否正确 |
| B3 | mask 指向非 Pset、mask 位宽与操作数不符 | 该位宽对硬件是否"正确"（需 ISA 证据） |
| B4 | 少写/多写结果槽、槽越界、**结果映射变化**（G3 的漏洞） | 槽内容在数值上是否正确 |
| B5 | 结果类型/位宽错配 | 硬件数值语义 |
| B6/B7 | part 抄错、arity 抄错、折叠组多/少 Vor | 视图表本身缺项导致的误判（需 S2 修）；折叠树形状 |
| B8/B9 | 基数公式漂移、D2_D4 式的 `min` vs `resultCount` 冲突 | 公式选对了但视图选错 |
| B10 | `Pset`/part/宽度与 cell 不一致 | 模式（rounding/saturate）语义 |
| B11/B12 | 参数个数、角色、数据流环 | 具体操作数身份（trace 无 operand id） |

**统一结论**：B 类不变量把"声明内部自洽 + 与 cell 派生一致"做满，能抓住 G1/G3/G4 导致的大部分
声明漂移；但它们**不碰硬件语义、也不碰未观测绑定**，因此不能单独作为最终保证（§5、§7）。

### 3.3 与现有 C0–C9 的差距

- C0–C9 里 **没有**结果槽检查（B4/B5）；C7 只比 `(op,part)` 骨架（representation-spec §3.3）。
- C4 用 `SOLVE_BINDING` 反解 domain 大小；§2.4 已证明这与 C++ 解释器的闭式不一致，必须改为 B8/B9。
- C2/C3 的作用域与视图表有已知缺陷（form-A-small-class-diagnosis.md §1.4/§1.5、§2.2）。
- C6 不判操作数身份（trace 无 operand id，DEC-17 余项未落地）；本文不把"操作数一致"算进 B 类。

---

## 4. C. 独立语义 oracle

### 4.1 候选评估

| 候选 | 覆盖面（能验什么） | 成本 | 不能验什么 |
|---|---|---|---|
| **lit 期望 IR/值**（`test/lit/vmi_new` 614 + `test/lit/vpto` 502 文件；`CHECK` 2737 条、`CHECK-NOT` 1297 条） | op 存在/计数/顺序（如 `CHECK-COUNT-4: pto.vcvt`）、负向 `CHECK-NOT`；对已覆盖绑定是强回归 | 已存在，增量低 | 不验数值；CHECK 行是旧实现快照语义；不验结果槽映射（除非恰好改变 op 顺序）；无 operand id |
| **CA 模型仿真**（camodel-isa-verification skill） | 指令级语义、mask 位宽、rounding/saturate、数值结果；能验"硬件层面是否正确" | 高：需构造 host runner、把生成 kernel 跑进模型、落 UB dump 并与期望比 | 不直接验"声明==IR"；覆盖取决于测试向量；VMI cast 规则→CA 的现成 harness 在本仓库未确认（**待定**） |
| **golden（E2）** | 冻结的期望语义 IR（来自旧实现输出快照）：可直接替代 `declared==emitted` 作为切换后 oracle | 中低：冻结即可，但当前缺位（closure-a 删了 shadow golden；migration-plan §1.2 第 8 条、refactor-process-design §4.3/§12.2） | 只覆盖被冻结的 corpus；是旧实现的快照，不能证明旧实现本身对 |
| **独立参考解释器**（第二实现，差分测试） | 解析/展开/槽映射的确定性 | 中高：等于再写一遍解释器 | 与生产解释器共享同一份规范，验不了规范对错 |
| **`vmi-oracle`**（`tools/vmi-rulegen/oracle`） | 布局合法性（`getCastLayoutFacts` 等三个 pinned 查询） | 已有二进制/驱动 | 只验布局准入，不验发射序列/数值 |

### 4.2 推荐组合与覆盖目标

**推荐组合（由弱到强叠加）**：

1. **B 类不变量**（§3）——静态、切换后仍可跑，作为最低门禁；
2. **golden（E2）**——在 S4 切权威**之前**冻结一组"旧实现输出 IR 快照"，覆盖全部有声明规则；
   它是 `declared==emitted` 删除后的直接替代（覆盖目标：**57/57 声明**至少 1 条冻结路径；无 trace 的
   71 条先记 gap）；
3. **lit 回归**——沿用现有 1111 用例，保证失败集不新增；
4. **CA 模型抽样**——对 19 种 handler 各取代表 cell × 关键绑定（含 mask 位宽 8/16/32、ratio 2/4、
   lane-stride 1/2/4、part-major 顺序），验证硬件语义；
   覆盖目标建议："每个 handler 族 ≥1 条 CA 向量"，具体条数/人日**待定**（依赖 CA harness 是否可复用，
   见 §7）。

**覆盖目标汇总**：不变量 57/57；golden 57/57（或对无 trace 者显式 gap）；CA 抽样 ≥19 族（待定）；
`Vdup.kind` / operand identity 在 trace 扩字段前永不可判，记 gap。

---

## 5. D. 验证协议

### 5.1 迁移期（现在 → S4 切权威）

保留并同时运行：

1. **`--check-declared-emitted`（C0–C9）+ `--check-emit-steps`**：TD↔生成表↔工具声明三方 parity。
2. **`vmi-rule-emit=steps` C++ 影子双跑**：`declared==emitted`（对 `evalEmit` 的 plan）。
   迁移期它是"第二实现差分"，价值高；但见 §5.3 的限定。
3. **B 类不变量**（§3）先行落地：它不依赖旧路径，是切换后的底座。
4. 迁移期必须**先关闭** `R_XI_16_32_D2_D4`（§6.3），否则双跑恒红，无法作为切换门禁。

### 5.2 切换后（S4 删除 `evalEmit` 之后）

- **保留**：B 类不变量（静态）；lit 回归；golden（E2）；CA 抽样；`--check-emitfunc-approval`。
- **改变**：`declared==emitted` 的"对 `evalEmit`"这一半删除；`[VMI-RE]` trace 若保留，其身份改为
  "声明驱动发射器的观测"，对账口径改为 B4/B5 + 数据流边（**不再**逐项比 `(op,part)` 顺序）。
- **新增前提**：`DEC-17` 的 operand-id 探针落地，才能把"操作数身份一致"纳入可判；
  在此之前该条记 gap（§7）。
- 切换点的最小门禁：B 类 57/57 + golden 57/57（或显式 gap）+ lit 失败集不新增。

### 5.3 `declared==emitted` 的定位（必须写进读者预期）

- 它**只是迁移期临时对账**，**不得**作为最终保证。三个理由：
  1. 对比对象是 `evalEmit`，S4 后不存在（G2）；
  2. 逐项比 `(op,part)`：无语义顺序差异会误报（G3 前半）；
  3. `(op,part)` 不含结果槽：结果映射变化会漏报（G3 后半），D2_D4 即例。
- 切换后若保留"声明 vs 发射"比对，口径必须是**结果槽双射 + 每槽产生者/操作数 + 数据流边**的
  等价，而不是序列相等。允许的重排：保持 `results` 与 SSA 值同构的调度变化。

---

## 6. E. 结果槽显式化的迁移影响

### 6.1 57 条声明怎么改（逐族）

| 族 | 条数（本树统计） | 改法 |
|---|---|---|
| 单 sink、每迭代一结果 | 44 | 给 sink 加 `slot=%c`（ResultChunks）/`slot=%p`（GSChunks）；语义不变 |
| 静态 2/3/4/5 sink | 13 | 给每个 sink 加 `slot=0,1,…`（静态）或经 `SlotView` 派生 |
| `ResultChunks` 规则 | 27 | 基数按 §2.4 改为 `|resultTypes(b)|`；part/source 经 `PartView`/`SlotView` |
| `GSChunks` 规则 | 30 | 基数按 §2.4 改为 `|sourceParts(b)|`；`slot=%p` 与载体 part 对齐 |
| 含 `Vor` 折叠 | 11 个 `Vor` 叶子 | `slot=` 落在最终 `Vor`；折叠树形状仍不可声明（gap） |
| 含 `Vbitcast`/unpack | 25 + 5 | 由 `slot=` 明确其是否为 sink；宽度由 B5/B10 约束 |

改动是**纯声明**（每条加 `slot=`/必要时改用派生 part/source），不改 cell 与规则选择；但需要
`emitExpr` 语法与 pto-tblgen 解析器同步（属 S3/S4 工程，不在本文范围）。

### 6.2 逐条验证流程

对每条声明：

1. 解析 → 展开（用 §2.4 闭式 `Size`）→ 收 `Slots(D,b)`；
2. 查 B4 双射、B5 类型、B6/B7 part/arity、B8/B9 公式自洽；
3. 与 `resultTypes(b)` 的绑定来源比对（trace 或绑定导出）；
4. 冻结 golden 期望 IR 对照（E2）；
5. 多绑定规则逐绑定重复 1–4（trace 覆盖的绑定；未覆盖者记 gap）。

### 6.3 `R_XI_16_32_D2_D4`：显式结果槽是否顺带解决？

**事实（本树实测）**：

- 规则 `pto.vmi.extsi`，`d(2)→d(4)`，16→32 bit；handler `evalExtSIFactor`（`VMIRuleEmitter.cpp:3146-3173`）。
- 执行器：外层 `parts={EVEN,ODD}`，内层 `zip_equal(sourceParts, resultTypes)`，`plan.results.push_back` 顺序 =
  `partIndex·sourceParts + chunkIndex`。观测绑定 `|sourceParts|=2`、`|resultTypes|=4`，plan = `[pset_b16, vcvt EVEN, EVEN, ODD, ODD]`（5 步，emission-inventory.json `RULE:R_XI_16_32_D2_D4`）。
- 声明：`Pset(16); ForEach<ResultChunks>{ EVEN; EVEN; ODD; ODD }`（4 leaf body）。
- Python `--check-emit-steps`：绿，拟合 `ResultChunks=1`（`1 + 4·ResultChunks`）。
- C++ 双跑：红，`ResultChunks=min(2,4)=2` ⇒ `declared=9 emitted=5`。

**分析**：

- 显式结果槽让"结果映射变化"可判：执行器产出 **4** 个结果槽，声明必须给出 `{0,1,2,3}` 的双射。
  这是 B4/B5 能抓住、而当前 C7 抓不住的。
- 但**只加 `slot=` 不自动修复计数**：现 body×循环在 `ResultChunks=2` 下给 8 个结果型叶子，仍≠4。
  根因是 §2.4 的基数（`min` vs `resultCount`）+ §2.5 的 part/source 派生缺失。
- **满足以下条件时，D2_D4 可解，且不再需要引入新的乘积 domain、也不需要 `emitFunc`**：
  基数用 `ResultChunks = |resultTypes(b)| = 4`；body 收缩为一个按槽展开的 `Vcvt`，其
  `(part, source)` 由 cell 的 `SlotView(i)` 给出（§2.5）：
  `ForEach<ResultChunks,%r>{ let %v = Vcvt(src=%src[SRC(%r)], part=PART(%r), mask=%m, slot=%r); }`
  ⇒ `1 + 4 = 5` 步，结果槽 = `{0,1,2,3}`，part-major 映射与执行器一致。
  这样 `ResultChunks` 本身充当了 S4-d2d4 方案 (a) 里 `FactorSteps` 的角色，**不需要**新 domain；
  规则可用纯 `emitExpr`，**不需要** `emitFunc`。
- **若用户不承认 `SlotView`/`part` 派生**（坚持 `part` 是字面量、源下标不写），则 D2_D4 仍不可表达，
  只能在 S4-d2d4 的方案 (a)（乘积 domain + 索引算术）与 (c)（批准 `emitFunc`）之间选。
- **因此结论是条件性的**：显式结果槽 + 基数修正**使** D2_D4 有解且免除乘积域/`emitFunc`，
  但前提是接受"槽→(part,source) 由 cell 视图派生"。这一条是**用户裁决点**（§8）。

**同族影响**：`evalExtSIFactor`(6) / `evalExtUIFactor`(6) / `evalEvenOddPartMajor`(10) 共 22 个 def 共享
part-major 形态（S4-d2d4 §4）；其中本树已声明 4 个多 sink 宽化规则。若走 `SlotView` 路线，这些规则
一并收敛；否则它们和 D2_D4 一起留在缺口清单。

---

## 7. F. 风险、边界与不可验证项

### 7.1 当前无法验证（必须记 gap，不得默认通过）

| # | 无法验证项 | 依据 |
|---|---|---|
| 1 | **硬件指令语义**：掩码位宽对硬件是否"正确"、rounding/saturate/NaN、part 子集是否符合 ISA | representation-spec §3.5 第 4/10 条；C 类 oracle 未接 |
| 2 | **操作数身份（SSA 边）**：`[VMI-RE]` step 只有 `{op,part,slots,numGroups}`，无 operand id；"哪个 Vcvt 消费哪个 Pset/源"不可对账 | §3.5 第 2 条；DEC-17 余项；migration-plan §1.2 第 7 条 |
| 3 | **`Vdup.kind`**：5 个 `pto.vdup` 实例只有 op，无 `ZERO/BROADCAST/IOTA` | §3.5 第 11 条 |
| 4 | **未观测绑定**：71 条 cast 无 trace；C8 只查"实例在观测路径并集里出现"，不保证每绑定都覆盖 | migration-plan §1.2 第 5 条 |
| 5 | **4 条通配 def 无法声明**（`R_BC_EQWIDTH`、`R_FPI_16_16_SAMEWIDTH`、`R_FPI_32_32_SAMEWIDTH`、`R_SF_32_32_SAME`） | S3-batches-2-6-findings.md §2 |
| 6 | **视图表缺项（11 条 part-view）**：`view_for` 只按首个 layout 取整集，缺 `(ratio,laneStride)→part 子集` | form-A-small-class-diagnosis.md §1.1 |
| 7 | **7 条真实表示缺口（no-symbolic-skeleton / variant）**：part-major、非均匀交错链、saturate 双骨架 | 同上 §1.2/§1.6 |
| 8 | **折叠树形状**：`Vor` 左折 vs 平衡树不可声明/不可观测 | §3.5 第 3 条 |
| 9 | **E2 golden 缺位** | migration-plan §1.2 第 8 条；refactor-process-design §4.3 |
| 10 | **`SlotView` 目前只能来自执行器行为**，故它不能独立证明执行器选对了 part 子集 | §2.5 边界 |

### 7.2 "oracle 覆盖不足时的诚实标注"

建议检查器对每条规则输出四态之一：`ok`（不变量 + 至少一个独立 oracle 通过）、
`ok-with-gap`（不变量通过，但 oracle 未覆盖，列出缺哪类）、`gap`（无法验证，原因码）、
`red`（不变量失败）。**未覆盖不得默认算 `ok`**；`--check-*` 的 `metrics.unjudgedChecks` 应成为
门禁输入，而不只是说明文字。

### 7.3 shape/静态谓词的边界

`shape-static-predicate-design.md`/`shape-static-predicate-feasibility.md` 的静态谓词
（19 个 `VMIShapePred` def，144 条规则，13 个被需要）是**规则选择期**事实，不等于发射序列不变量；
它们能帮 `view_for`/`part` 派生拿到 cell 事实，但**不能**替代 B 类对发射的检查。本文不把静态谓词
当成发射正确性 oracle。

---

## 8. 本设计解决/不解决；能否据此继续 S4

**解决了**：
- 明确 `emitExpr` 正确性的完整条件（A1–A4）与"声明即实现"的定义；
- 给出不依赖旧实现的 B 类不变量清单与判定算法、能捕获/不能捕获；
- 给出独立 oracle 组合（golden E2 为核心、CA 抽样补硬件语义）与覆盖目标；
- 明确 `declared==emitted` 只在迁移期成立、切换后以不变量 + oracle 替代；
- 给出 57 条声明的逐族迁移改法与 `R_XI_16_32_D2_D4` 的条件性解法。

**不解决**：
- 最终语法、`SlotView` 是否采纳、D2_D4 走 `SlotView` 还是方案 (a)/`emitFunc`——**用户裁决**；
- 视图表缺项（11 条）、真实表示缺口（7 条）、4 条通配 def——属 S2/S5；
- 71 条无 trace、operand-id 探针、`Vdup.kind`——属 S1/后续工程；
- golden 冻结的具体 corpus 与提交——属 S6。

**能否继续 S4 的判断（本文建议）**：
1. 先把 B4/B5/B8/B9（结果槽 + 基数闭式）落地，并把 §2.4 的 `min` 与 `_solve` 拟合从两处实现中移除；
2. 先关闭 `R_XI_16_32_D2_D4`（走 `SlotView` 或方案 (a)，二选一并留痕）；
3. 在删 `evalEmit` **之前**冻结 golden（E2）；否则 S4 会删掉当前唯一的强 oracle（G2）。
满足这三条，S4 才具备"可验证的切换"；否则 S4 会把正确性保证从"有 oracle"退化为"只有自洽"。

**待用户裁决清单**：① `slot=` 语法；② 是否承认槽→`(part,source)` 派生（决定 D2_D4 是否免 `emitFunc`）；
③ `Vdup.kind`/`Vintlv.view` 是否进声明；④ golden 冻结范围与提交；⑤ 上述 1–3 是否作为 S4 前置门禁。

---

## 9. 复现与自检（只读）

本树 HEAD `7f39cc2fb`：

```text
# 57 条 TD 声明 / 61 条工具声明 / 检查器
grep -c 'emitExpr =' lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td          # 57
cd tools/vmi-rulegen && python3 vmi-rulegen --check-declared-emitted              # OK, 61/61
cd tools/vmi-rulegen && python3 vmi-rulegen --check-emitfunc-approval             # OK, 0/0
cd tools/vmi-rulegen && python3 vmi-rulegen --scan-form-a                         # 208/61/147, 311/80/231
cd tools/vmi-rulegen && python3 vmi-rulegen \
  --emit-steps <build>/lib/PTO/Transforms/vmi-rule-tables/VMIEmitSteps.gen.inc \
  --check-emit-steps                                                              # reconciled=57/57
# C++ 影子双跑（1111 个 .pto，1 失配）
pto-test-opt test/lit/vmi_new/vmi_layout_assignment_widen_reduce_priority.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment \
  -vmi-to-vpto=vmi-rule-emit=steps -o /dev/null
# [VMI-RS] MISMATCH rule=R_XI_16_32_D2_D4 variant= declared=9 emitted=5
# 结构统计（§1.3）：解析 emission-inventory.json 的 declared.emitExpr
# 单测：205 tests, 2 pre-existing failures (test_emission_inventory)
```

本文只改文档：未触碰任何 `.td`、生成产物或产品代码；未引用 `ISO-*`/`GAP-*` 作为设计前提；
未批准任何 `emitFunc`。
