<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI lowering 框架：设计优先评审（目标设计 / 现状差距 / 改动量级）

> **性质**：设计评审文档，**不写产品代码、不改产物、不改 `.td`、不动历史 findings**。
> 本文只从语义出发给出目标设计，并逐条对照现状。所有结论都附现状锚点，可复核。
>
> **权威树**：`.work/upstream-port/workspaces/port-upgrade-recon`；
> 分支 `feature/vmi-layout-solver-cost-rework`；**HEAD `0e2df03a6`**。
>
> **方法论约束（自我约束，逐条遵守）**：
> 1. 不把"改动最小 / 产物逐字节不变 / 行为不变"当作设计约束来回避决策。
>    "迁移期用字节不变做影子门禁"在本轮被明确降级为**过渡纪律**，不作验收目标（见 §6.4）。
> 2. 设计从语义出发，不从既有 C++/TD 实现出发：不迁就历史表顺序、类名、拼写、procedure 边界。
> 3. 每个设计点给出：**应该是什么 / 理由 / 现状差距 / 若采用需要的改动量级**。
> 4. 单列"当前实现隐含做出、但从未被显式决定"的决策清单（§8），这是本次评审的重点产出。

---

## 0. 摘要（一页）

**一句话结论**：当前 rulebase 的核心缺陷不是"TD 字段不够多"，而是**没有把 lowering 决策分解成
四个语义上互相独立、可以分别验证的关系**（可判定域 / 选定规则 / 发射程序 / 代价），
于是被迫用 `executable`、`solverVisible`、`phase`、allow-list、positional legality row、
pinned manifest 这些**补丁**去填语义空洞。目标设计的第一原则是：

> **一个 cell 空间 + 三个在这一空间上定义的关系（legal / preferred+cost / lowerable+program），
> 每个关系各自有独立的表示与验收；不变量由关系之间派生，不再用布尔开关声明。**
> upstream 的 unified→legacy 分派不属本框架（§5 范围边界），不参与这个分解。

**最刺眼的现状事实（本次新发现，非历史 findings）**：

- 设计稿 §8 声称"TD 声明有序 emit 模板，解释器执行模板"。**实际不是**：
  - 可执行 cast 表后端 `VMIRuleTableEmitter.cpp:189-201` 投影的 11 个字段里**没有 `emit`**；
  - C++ `VMIRuleDecl`（`VMIRuleEmitter.cpp:549-566`）**没有 `emit` 字段**；
  - `evalEmit`（`VMIRuleEmitter.cpp:3099-3350`）用 `StringRef id == "R_..."` **几十条链式判断**
    选择手写 plan，`emit` 只用来生成 `[VMI-RE]` trace；
  - Python `load_rules`（`sources.py:443-476`）也**不投影 `emit`**。
  - 结论：**TD 的 `emit` 在发射路径上是死数据**；真正的发射权威是 C++ 里以 rule id 为索引的 procedure。
    这与设计稿、README、A0 的"声明/过程边界"叙述直接矛盾（§2、§8.1）。
- 合法性与可发射性是**两套不同构的表示**：`VMILegalityRow`（`VMICommon.td:557-563`）只存
  `(family, index, anchor, list<string> fields)` 的**位置化 token**；`VMIEmitRule` 是**类型化字段**。
  二者只在"历史表文本"上对齐，于是出现 9 条 TD-only 记录、`executable` 开关、
  `--check-td-legality` 对 pinned manifest 的身份比对（§3）。
- 求解器的**比较层链是硬编码 C++**（`compareFrontierEntries`，`VMILayoutConflictSolver.cpp:435-463`，
  5 层）；代价里真正进入产物的是 `intrinsicCost`/`preferencePenalty` + 系数，
  设计稿 §4.1 的 `cost_base(emit)` **没有实现**，因为 emit 本身不在产物里（§7）。

**交付清单**：
1. 目标设计（§1–§7，逐条对应 7 个必答问题）；
2. 待决策清单（§9，13 项，每项 2–3 选项 + 推荐 + 影响面）；
3. 当前实现的隐含决策清单（§8，**21 条**，均标注"从未显式拍板"的证据）。

---

## 1. 一条 lowering 决策的最小充分描述（问题 1）

### 1.1 从语义分解

一个 VMI op 实例的 lowering 决策，在语义上要回答**三个不同的问题**，它们有各自的键空间、
各自的正确性判据，不应被压进一个 record（下表末行的 unified→legacy 分派是上游关系，
仅作对照，属 §5 的范围边界）：

| 关系 | 语义问题 | 键空间 | 值 |
|---|---|---|---|
| **Legal** | 这个 cell 物理上/契约上允许吗？ | cell | true / false（+ 拒绝诊断） |
| **Preferred/Cost** | 在若干合法方案里，哪个更便宜/更优先？ | 候选（rule × binding） | 代价（可偏序） |
| **Lowerable** | 这个 cell 有没有实现？ | cell | 发射程序（payload） |
| **Dispatch** | unified op 落到哪个 legacy op？ | (unified op, attrs, 类型关系) | legacy op + 属性规范化 |

**cell（可判定域的最小单位）**：
`cell = (op, elementClass, srcBits, dstBits, counts, chunks, srcLayout, dstLayout, shapeAtoms)`，
其中 `shapeAtoms` 承载 groupSize/numGroups/slots/laneStride/deinterleaveFactor。
这是设计稿 §6.6 已有的 `cell` 概念，本文沿用并把它的地位提升为**唯一的键空间**（见 §3）。

**一条 lowering rule（可发射记录）的最小充分描述**：

```text
LoweringRule {
  // (a) 适用性：一个对 cell 的谓词，不是散落的字段
  match : CellPredicate          // op + elementClass + widthExpr + shapePred + layoutPair
  guards: [TypedPredicate]       // 运行时事实（fastmath/rounding/saturate/producer-consumer）
  variant: VariantAxis           // 同键互斥分流，guard 两两互斥且穷尽
  rank / priority: int           // rank 由 ruleKind 派生；priority 是选择策略

  // (b) 载荷：真正的发射程序（见 §2），而不是一个名字
  program : EmitProgram          // 结构化原语程序：[Step] + 迭代域 + 操作数绑定 + 结果序
  resultOrder / mask / addressContract

  // (c) 代价与证据
  intrinsicCost : CostFormulaRef
  preferencePenalty : int
  evidence : [EvidenceRef]
}
```

**理由**：
- Legal 与 Lowerable **必须分开**：一个 cell 可以合法但没有实现（9 条 TD-only 就是这种情况被
  错误表达成"不可执行 rule"）。把两者塞进一个 record，就只能用 `executable` 布尔打补丁。
- Cost **不是 rule 的属性**，而是候选（rule + 具体 binding）的属性：同一 rule 在不同 counts/
  numGroups 下代价不同。现状把 `intrinsicCost`/`preferencePenalty` 挂在 rule 上、
  另一个 `VMISolverCostRule` carrier 再抄一遍，是"键空间不统一"的直接产物。
- Dispatch **不是本框架的关系**：框架内的 op 已经是 legacy op；unified→legacy 属上游方言下沉，见 §5 范围边界。

### 1.2 TD schema 应按此重建吗？

**结论：是，但应分成三个 schema 文件/record family，而不是一个 `VMIEmitRule`。**

- `CellPredicate` / `ShapePred` / `LayoutPattern` / `ElementClass`：**共享词汇表**（被三个关系引用）。
- `LegalityRule`（合法断言 + 拒绝诊断）/ `LegalitySet`（一张表的域）。
- `LoweringRule`（match + program + cost）。
- `VariantAxis` / `TypedPredicate`：共享的运行时选择词汇。

### 1.3 现状字段审计（`VMIEmitRule` 逐字段）

消费者口径：`C++` = 构建期 pto-tblgen backend 或运行时 emitter；`Py` = `tools/vmi-rulegen` 检查器；
"无" = 在 `tools/`、`lib/PTO/Transforms` 产品路径中未找到消费者。

| 字段（VMICommon.td:565-653） | 现状消费者 | 判定 |
|---|---|---|
| `op` | C++ 表（→ opClass）、Py | 保留（归入 match） |
| `unified` | 无 | 历史包袱：Layer-1 引用关系从未使用 |
| `priority` | C++ 排序、Py 唯一性 | 保留 |
| `variant` | 无（string，未投影） | 历史包袱：真正的分流用 `variants[]` |
| `executable` | C++ 行选择 | **补丁**：应被 "legal ∧ 有 program" 派生替代 |
| `phase` | Py | **迁移记账**，非语义；应移出 rule（见 §8-8） |
| `srcBits/dstBits` | C++（`singleWidth`，>1 fatal）、Py | 保留但语义是 **pair set**；list 位置配对是包袱（§8-4） |
| `rank` | C++ 排序、Py 断言 | **冗余**：`RankOf(ruleKind)` 已定义；保留 ruleKind 即可 |
| `shape` | C++（仅 packedClass）、Py（全部字段） | 保留（match 的主体） |
| `rulePackedClass` | C++ packed token、Py keyPackedClass | **补丁**：与 `shape.packedClass` 双类（§8-3） |
| `variants` | C++（非空→fastmath 布尔）、Py | 保留；但 guard 仍是字符串（§8-20） |
| `groupSlotBf16Variant` | C++ 投影为 bool | 应并入 `variants`（同键互斥分流） |
| `bf16PairGuard` | C++ 投影为 bool | 应并入 `guards`（typed predicate） |
| `srcLayout/dstLayout` | C++ token、Py | 保留（match） |
| `emit` | **无**（C++/Py 都不读） | **死数据**（§2 核心差距） |
| `guards` | C++（仅派生 widthRelation）、Py | 保留；`expr` 字符串需 typed 化 |
| `absorbsLayout` | 无（默认 1） | 与 C++ `absorbsLayoutInOwnLowering` 重复，未对账（§8-19） |
| `physicalDstLayout` | 无 | 历史包袱 |
| `consumerContract` | 无 | 历史包袱 |
| `solverVisible` | Py（cast TD 中 0 处使用） | **空开关**（§8-7） |
| `ruleKind` | Py（rank/唯一性）、C++（经 rank） | 保留，是语义核心 |
| `rejectReason` | 无 | 诊断串应随 LegalityRule 走 |
| `prohibitions` | Py（仅 `_assert_widths`）；cast TD 中 0 处使用 | 概念保留（legality 的负断言），现状未用 |
| `alternativeOf` | 无 | 互斥语义应表达为 variant/rank 关系 |
| `intrinsicCost` | C++/Py（经 `VMISolverCostRule` carrier 对账） | 应升为候选项，见 §3 |
| `preferencePenalty` | C++/Py（同上） | 同上 |
| `evidence` | 无 | 证据应挂在**数据来源**（cost 系数/pinned manifest）而非每条 rule |
| `handRows` | Py（coverage） | **位置化血缘**，应改为 cell 集合（§6.2） |
| `sameLayoutRole` | 无 | 历史包袱 |
| `directKind` | 无 | 历史包袱 |
| `emitCount` | **无** | 死数据（同 emit） |
| `odContractNote` | 无 | 历史包袱 |

**历史包袱小结**（"声明了但没有消费者，或与别处重复"）：
`unified, variant, solverVisible, rejectReason, alternativeOf, evidence, sameLayoutRole, directKind,
odContractNote, physicalDstLayout, consumerContract, emits` + `emitCount`（死数据），
`rank`（冗余），`executable`（补丁），`rulePackedClass`（双类补丁），
`handRows`/`phase`（历史血缘与迁移记账混入语义 record）。

> 注意：这些字段不是"无用垃圾"——它们大多记录了**真实的设计意图**（互斥、吸收、证据、覆盖血缘）。
> 问题是**意图没有落在正确的抽象层**：intent 被塞进 rule，而消费者缺失或不一致。

### 1.4 改动量级

- Schema 重建：**大**（`VMICommon.td` 673 行基本重写；`VMICastConvertRules.td` 127 条 rule 需重述，
  但多数是机械映射）；两个 backend + Python 投影需同步（M）。
- 若只做"删除死字段 + typed 化 guard"，不动 emit 模型：**小-中**（~1–2 人周）。

---

## 2. 发射应该怎样表达（问题 2）

### 2.1 先把假三分法拆开

题面给的 A/B/C 不是同一维度的选项：

- **A（步骤 DAG + 原语，emitter 只做通用执行）** 是**语义选择**：发射由数据描述，机器通用执行。
- **B（保留 procedure 调用，细节在 C++）** 不是一种"表达方式"，而是**放弃表达**：
  把发射语义留在实现语言里。它只回答"谁实现"，不回答"声明了什么"。
- **C（由 TD 生成代码）** 是 **A 的一个 backend**：把同一份 A 的声明在构建期编译成
  matcher/emit 函数（这正是外部主流：IREE/CIRCT/GlobalISel 的 `-gen-*`）。

所以真正的决策是：**发射语义是否必须被声明？** 若必须（本文立场：必须，否则"TD 单一来源"是假的），
则 A 是语义，C 是执行 A 的一种方式，B 是当前的现实（且与 A/C 都冲突）。

**取舍标准**：

| 标准 | A（解释器） | B（当前：rule-id → C++ plan） | C（生成 C++） |
|---|---|---|---|
| 表达力 | 需覆盖循环/角色/结果序/掩码；不足则退化成 DSL | 图灵完备，但**不可见** | 同 A；不足会被生成代码掩盖 |
| 可验证性 | 高：声明 vs 发射计划可 diff | **无**：rule id 映射到任意代码 | 中：只能测行为 |
| 生成物复杂度 | 低（一个解释器 + 数据表） | 低（但复杂度在源文件，6900 行 switch） | 高（生成 C++，编译期+编译后都重） |
| 与外部工程一致 | 非主流（但 Cranelift ISLE 是"自研 DSL 编译"同源） | **外部无此形态** | **主流**（TD→C++） |
| 调试/评审 | 数据易读，行为需 trace | 行为易读，选择难读 | 生成代码难读 |

### 2.2 推荐：A（把发射声明为**结构化原语程序**）

**应该是什么**：一条 rule 的载荷是一个**小的结构化程序**，其语法是固定的：

```text
EmitProgram := [Step]
Step        := Primitive( op, partSel?, operands:[Role], resultView, dist?, maskPattern?, mult )
Role        := srcExpr | zero | mask | carrier | imm | mem | resultOf(stepIdx) | prev
iteration   := for part in PartsFor(binding), for chunk in ChunksFor(binding)
resultOrder := part_major | source_major
```

- 原语词汇表**闭集**（A0 §a 枚举的 32 个；现状 TD 只有 16 个 `E_*` def，见 `VMICommon.td:283-322`）。
- 迭代域是**结构化有限循环**（part/chunk），不是任意控制流。
- 同键分流由 `VariantAxis` + typed guard 表达（A0 §c.2 的方向）。
- 操作数角色 / 结果视图 / 结果序**必须在 schema 里**：A0 §a.3 已证明
  `conn="src0,src1->dst0,dst1"` 无法区分 `vintlv(zero,src)` 与 `vintlv(src,zero)`，
  也无法表达只取 low/high。

**理由**：
- 只有把 plan 变成数据，"TD 单一来源"才可验证（声明 == 发射），才不需要 shadow 第二实现。
- 结构化有限循环足够表达现有全部 plan shape（part-major / even-odd / factor / lane-stride /
  group-slot / bf16 pair 差异都在**参数**，不在控制流；见 §2.3 的聚类证据）。
- 若未来出现真正的数据相关控制流，A 会退化成 DSL 编译器——此时**升级路径是 C**（把 A 编译成 C++），
  而不是回退 B。

### 2.3 现状差距（关键）

1. **`emit` 不在产物里**：cast 表 backend 只投影 11 字段（`VMIRuleTableEmitter.cpp:189-201`），
   Python 投影 19 字段（`sources.py:453-476`）都不含 `emit`。
2. **选择是代码，不是数据**：`evalEmit`（3099-3350）以 `StringRef id == "R_..."` 链
   选择 ~35 个 `eval*` plan；这是 B 的极端形态（rule id 即 procedure 名）。
3. **procedure 库很薄**：`VMIRuleProcedureLib`（`VMIRuleEmitter.cpp:468-540`）只有 10 个方法
   （mask/seed/offset/addptr/bitcast/unpack/pack）；真正的发射细节在 6931 行的同文件 `eval*` 里，
   **不是 op-independent 的共享过程库**。
4. **plan shape 的聚类证据**：~35 个 `eval*`，但它们构造的 plan 收敛到约 10 个形状：
   single-vcvt-per-chunk、even/odd part-major、narrow-with-vor、same-width、bf16-pair(fast/strict)、
   packed-widen-factor(N=2/4)、narrow-lane-stride、group-slot widen/trunc、bitcast、alias+bitcast。
   形状数远小于 rule 数 → 形状应是**有限原语程序的模板**，rule 只提供参数。
5. **内存类是完全不同的模型**：`VMIMemoryRule.procedure` 是一个 string
   （`VMICommon.td:534-544`），运行时按名查 procedure。cast 与 memory **两套发射模型并存**，
   从未被决定（§8-14）。

### 2.4 改动量级

- 若走 A/C：**大**。需要 (i) plan-shape 数据化（~10 形状 + 参数），(ii) 解释器或生成器，
  (iii) `evalEmit` 的 ~35 个 rule-id 分支拆除，(iv) 声明的 plan 与发射 trace 的 diff 门禁。
  估计 6–10 人周（含验证）。
- 若只把 `procedure` 名升为 TD 字段（cast 对齐 memory）：**小**（1 人周），但只是把 B 显式化，
  不解决"声明不可验证"。

---

## 3. 合法性与代价模型：共用 key 空间还是独立工件（问题 3）

### 3.1 应该是什么：一个 cell 空间 + 三个关系

```text
Cell = (op, elementClass, srcBits, dstBits, counts, chunks, srcLayout, dstLayout, shapeAtoms)

Legal      : Cell -> bool + diagnostic            (LegalityRule: CellPredicate)
Cost       : (LoweringRule, Binding) -> Cost      (formula + penalty + chain coefficients)
Lowerable  : Cell -> EmitProgram                  (LoweringRule.match = CellPredicate)
```

**派生不变量（不再作为字段声明）**：
```text
lowerable(c)      := exists R. c in Exp(R)
executable(R)     := R.program is non-empty          // 替代 executable 开关
solverVisible(R)  := Legal(covers R) and R has cost   // 替代 solverVisible 开关
phase(c)          := min { p : covers_{<=p}(c) }      // 已是设计稿定义；从 rule 移出
```

**理由**：
- 现状的 `executable`/`solverVisible` 是两个可以互相不一致的布尔；它们的存在正是因为
  Legal 与 Lowerable 没有分开。
- allow-list（9 条 TD-only）是"legal 但不可发射"的错误编码。语义上应表达为
  `LegalityRule` 存在、`LoweringRule` 缺失（显式记 `unsupported(cell, reason)`），
  并让 `--check-coverage` 的失败信息直接说"这些 cell 合法但无实现"，而不是靠 pinned manifest 计数。
- Cost 的键是 (rule, binding)：现状用 `VMISolverCostRule` 第二个 carrier 以 rule id 为键抄一遍，
  正是键空间不统一的补丁。

### 3.2 现状差距

| 维度 | 现状 | 差距 |
|---|---|---|
| Legal 表示 | `VMILegalityRow{family,index,anchor,list<string> fields}`（位置化 PatternDSL token） | 不是 CellPredicate；是**历史表文本的位置快照** |
| Legal 身份 | `legality-rows.pinned.json`（28 families / 313 rows @ `09efc489b`） | 由 pinned commit 决定"什么算合法" |
| Legal vs Emit | 两套 schema；`--check-td-legality` 313/313 + 45/45 只比对 token | 不同构 → allow-list / executable 补丁 |
| Cost 键 | `VMISolverCostRule.ruleId` + `VMIEmitRule.intrinsicCost` 双份 | 同一事实两个载体 |
| Cost 公式体 | C++（`F_GroupSlotWiden` = arity*log2(ratio) 等） | 公式体可留过程，但**适用/系数/必需绑定**应数据（已部分做到） |
| Cell 判定 | Python `domains.py` 的 `cell`/`Exp`，仅用于 checking | 判定域不在 TD，检查器自证风险 |
| probe 域 | `layout_pairs(..., atoms)`，atoms 来自 pinned 手写表 | 语义域被历史表裁剪（§8-21） |

### 3.3 改动量级

- 统一 cell 空间并重述 legality：**大**（28 家族 / 313 行 positional token → typed predicate；
  需要新的 `LegalityRule` schema 与 `kLegalCastLayoutPatterns` 的等价重写）。
- 保留 pin 作为**回归快照**（非 oracle）、新增 cell 覆盖率：**中**。

---

## 4. 哪些产物应该是"生成的"，哪些是手写过程（问题 4）

**边界判据（一句话）**：**任何手写代码不得包含 rule id、op 名或 layout 名的分支。**
过程必须 op-independent、rule-id-independent。

| 类别 | 生成（TD → 产物） | 手写（过程） |
|---|---|---|
| 枚举/拼写 | opClass、layout kind、elementClass、packed class、plan-shape id、primitive op 名 —— **单一来源**，同时发 C++ enum 与 Python 名 | —— |
| 注册表/分派 | 每个 op 的候选表、排序键、match 函数骨架 | 匹配原语（类型判定、layout 原子比较） |
| 合法性 | Legal 断言表（22 家族 + cast legal） | 诊断文案渲染 |
| 代价 | 公式 id + 系数 + 必需绑定 + penalty | 公式体（closed set：group_slot_widen / mask_granularity） |
| 发射 | plan-shape 数据（形状 id + 参数 + 角色/视图/mult）；若走 C，则由 A 生成 emit 函数 | **原语实现**：mask 建立、地址算术、bitcast/unpack/pack/unpack-cancel、materialize、builder 调用；规范化（CSE/bitcast 折叠） |
| 求解器 | 比较层链（有序 criteria）、frontier 限额、吸收谓词 | 搜索算法（DP/Pareto/dominance/materialize）、continuation key |
| 验证 | 由 cell 空间生成的 probe/golden 骨架；canonical IR 期望 | 仿真/运行时 oracle 驱动 |
| 接口 | bindings 结构体、trace 记录结构 | —— |

**理由**：
- 现状把 primitives 藏在 C++（`createAllTrueMaskForVReg` 等）而把**选择**放在 C++（`evalEmit`），
  恰好把边界放反了：应生成选择、手写原语。
- 三处拼写（TD string、C++ enum、Python 名）必须合成一处，否则 typed 化无意义。

**改动量级**：**中**（枚举统一：1–2 人周；plan-shape 数据化计入 §2）。**边界判据本身可机检**，
可在 CI 用 grep/轻量 AST 落地（小）。

---

## 5. 范围边界：Layer-1（unified→legacy）不在本框架内（问题 5）

### 5.1 范围陈述

**本框架的范围 = legacy op 的发射 + 布局合法性 / 代价**。框架的键空间是 §1 的 cell，
定义的关系是 Legal / Preferred-Cost / Lowerable（§3.1）；它们的输入都是 legacy op，
不回答“unified op 如何变成 legacy op”。

**范围之外**是 `unified -> legacy` 这一层（含 `pto.vmi.vcvt` 的类型展开与方向选择、
`vsstb` 改名、`vload`/`vstore` 的 dist_mode/group/block_stride 分派）。它是**上游方言下沉**，
按其性质不是本框架的 cell 关系：

| 性质 | 内容 | 为什么不是本框架的关系 |
|---|---|---|
| 类型驱动分类 | vcvt 方向由 src/dst 元素类型与存储位宽决定（`VMILowerUnifiedToLegacy.cpp:175`） | 键是 (unified op, 类型关系)，不是 cell；值是 legacy op，不是发射程序 |
| 属性规范化 | 丢弃/改名/合成属性（saturate 规范化、dist_mode、group、num_groups；`getDiscardableAttributes` :972） | 重写 op 契约，不产生发射程序 |
| 结构性载荷合成 | vload/vstore 的 num_groups/pmode 等 | 结构性物化，不是 §2 的原语序列 |
| 诊断 | 拒绝与显式 skip 的分类诊断 | 由方言下沉层的 op 契约给出，不落在 layout/cost 谓词上 |

因此本框架**不为 Layer-1 建 record family、不设 dispatch backend**；
“Layer-1 是否进 TD”不是本框架的待决策项，而是一条**范围边界**。
这不是否定 Layer-1 的语义价值（它与 Layer-2 一样可以声明）：**用户决策（FINAL）**是
整个 `unified -> legacy` 层保持上游 C++ 实现，不迁入 TD，也不新增分派表——
出处在 `tools/vmi-rulegen/data/coverage/migration-manifest.json` 的
`excluded: pto.vmi.vcvt`（reason 引 A-14 §1.1），以及
`docs/designs/rulebase-td-skeleton/A14-final-scope-and-open-items.md` §1.1。
该决策把 `pto.vmi.vcvt` 移出 P1 的 H_op/H_sym 范围，但**不放松任何判据**。

**共享 legacy op 枚举：可选小改进，单独记录**。唯一值得记录的交叉项是 §4 的
“枚举/拼写单一来源”：把 legacy op 名（“extf”等）从 TD string / C++ StringSwitch / Python
三处收敛为一个枚举。它作为 §4 枚举统一项下的一个**小改进**单独记录/排期，
**不构成本层（Layer-1）的迁移项**，也不改变 Layer-1 的发射权威。

### 5.2 残留已清理

本层不再有“声明了但不驱动产品”的残留：`lib/PTO/Transforms/VMI/rules/VMIUnifiedDispatch.td`、
`VMICommon.td` 的 `VMIUnifiedDispatchRule` class、以及它唯一的消费者 `--check-dispatch`
（连同无其它消费者的 `vmi_rulegen/guards.py`）已删除；`pto-tblgen` 不注册
`-gen-vmi-dispatch`。回归由 `tools/vmi-rulegen/tests/test_manifests.py` 的
`Layer1ScopeBoundaryTest` 负向测试守住（断言 Layer-1 未被 TD 化）。

### 5.3 与其它问题的关系

- §1.1 的 Dispatch 关系是**框架外**的上游行为，仅作对照；本文以 §3.1 的
  Legal / Cost / Lowerable 三个关系描述本框架。
- §9 不再列 Layer-1 的决策项；§10 不再把 Layer-1 迁移列为风险；§8 不再把它记为隐含决策。

---

## 6. 验收应该是什么（问题 6）

### 6.1 应替换掉的机制（只服务"字节相同/历史身份"）

| 机制 | 位置 | 为什么应替换 |
|---|---|---|
| `hand-rows.pinned.json` 行身份 oracle（95 rows，`alias:line`） | `tools/vmi-rulegen/data/coverage/` | 覆盖被定义为**历史文件行号**，不是 cell 集合；新增/移动行即红线 |
| `legality-rows.pinned.json`（28 families/313 rows） | 同上 | 合法性的真相是 6 个 commit 前的表文本 |
| `--check-td-legality` 313/313 + 45/45 | `cli.py:252` / `td_legality.py` | 只证明 TD 重述了旧 token，不证明语义 |
| `tableIndex/tableSet` 顺序元数据（历史 findings 已部分删） | `VMICommon.td` 注释仍提及 | 用人工顺序换字节稳定 |
| 32 个 `.gen.inc` 的聚合 md5 门禁 | 各 findings | 字节门禁不可作为语义验收 |
| `--check-candidates` 的 `candidates=127 / probes=1063` 计数 | `checks.py` | 计数绑定历史手写表（atoms） |
| （已删）Python shadow L1/L2/L3 | closure-a | 删掉后 **`emit` 不再有任何一致性检查**（§2.3） |

### 6.2 目标验收（语义优先）

1. **Cell 完备性**：`Legal(cells) ⊆ ⋃ Exp(rules)` 在**统一 cell 空间**上计算。
   合法但无实现 → 必须失败，或显式 `unsupported(cell, reason)`。
   替代：pinned hand-rows 正向/反向覆盖。
2. **声明 == 发射**：对每个 cell 的 witness，取运行时的 plan trace（op/part/role/view/dist/mult）
   与 **TD 声明的 EmitProgram 在同一 binding 下的求值** 逐项比对。
   这是一个实现内部的 diff（不是第二个实现），替代已删的 shadow L1/L2。
3. **语义正确性 oracle**：
   - 结构：发射后 `CHECK-NOT: pto.vmi.` + 结果的 type/shape 合法；
   - 数值：对代表性 cell 用 CA model / CPU sim（本仓库已有 `camodel-isa-verification`、
     `pto-isa-cpu-sim-kernel-test` 能力）比对 golden 数值；
   - 契约：类型对合法性由 IR verifier + contract 表（`VMIHelpers.cpp`）判定。
4. **边界门禁**：CI 断言发射路径中不存在 rule id / op 名 / layout 名字符串分支；
   `VMIRuleProcedureLib` 的过程是 op-independent 的。
   替代 `--check-no-handwritten-emit` 的符号扫描（它只证明"某个符号不在"，不证明"选择是数据"）。
5. **负向/合法性**：illegal cell 必须被拒且诊断可机检（`expectedDiagnostic`），
   由 `LegalityRule` 的 typed predicate 生成，不依赖位置化 token。
6. **求解器**：验收是**决策 oracle**（给定输入 cell 图，期望的布局决策）+ 代价单调性单测 +
   criteria 链的显式声明，而不是冻结表字节。

### 6.3 保留但不是 oracle

- lit `vmi_new`（619 discovered / 567 passed / 52 failed @ closure-e）与 `vpto`（630/629/1）
  作为**回归**：失败集不得新增。
- 生成的 `.gen.inc` 仍应可复现（构建确定性），但"字节相同"不是验收。

### 6.4 迁移期的正确定位

用"声明 == 发射"（6.2-2）取代"字节不变"：后者在过渡期可作为**影子提示**（如 6.2-2 首次落地时
与旧输出对照），但不得写进每阶段的完成条件。现状的 `E_equiv` 定义为
"lit 全绿 ∧ `--check-drift` 全绿 ∧ assign/lower IR 逐字节等于归档基线"——应改为
"cell 完备 + 声明==发射 + 语义 oracle 全绿"。

### 6.5 改动量级

**大**（新门禁 + 仿真 oracle 接线 + 删 pinned oracle 的替代物），估 4–8 人周。
但这是唯一能阻止"补丁继续长"的投入。

---

## 7. 求解器里哪些应数据化，哪些必须留过程（问题 7）

求解器现状：`VMILayoutConflictSolver.cpp`（1172 行）frontier + `compareFrontierEntries` 5 层;
代价 `VMILayoutCostModel.cpp`（2248 行）; 偏好/公式 carrier 部分数据化。

| 部分 | 数据化？ | 理由 / 现状 |
|---|---|---|
| 比较**层链**（1 couplings → 2 compute-visible lane-strides → 3 lane-stride 权重 → 4 preference penalty → 5 materialization position） | **数据** | 这是 policy，不是算法。现状硬编码在 `VMILayoutConflictSolver.cpp:435-463`，注释即规格。每层应是一个 typed criterion ref（name + direction + metric ref） |
| 每层的 **metric 实现**（countDataCouplings / countComputeVisibleLaneStrideValues / sumLaneStrideFactors / materializationPositionScore） | **过程（closed set）** | op-independent，可复用；但必须注册为 criterion 名，不能藏在函数里被直接调用 |
| **preference penalty 值** | 数据 | 已是 TD（`preferencePenalty`），保持；但键应为 (rule, binding) |
| **intrinsic cost 公式选择 + 系数 + 必需绑定** | 数据 | 已部分做到（`VMICostFormula` / `VMISolverCostRule` / `ChainSurchargeV7`）；应合并为单一 carrier，去掉双份 |
| **cost 公式体**（group_slot_widen、mask_granularity） | **过程（closed set）** | 数学闭集，数据化只会变成表达式解释器；保持，但把适用条件数据化 |
| **吸收谓词** `absorbsLayoutInOwnLowering` | **数据（按 op class）** | 现状 C++ 硬编码，且与 TD `absorbsLayout` 重复且未对账（§8-19）；solver 与 lowering 必须共享同一事实 |
| **搜索算法**（frontier/Pareto/dominance/materialize/continuation key/pruning） | **过程** | 真算法，依赖 IR，不应数据化 |
| **frontier 限额**（maxFrontierEntries=128 / maxTransitions=4096） | **配置/数据** | 现状 C++ 默认值（`VMILayoutConflictSolver.h:37-43`），应由选项/policy 提供 |
| **cell→候选枚举** | **数据（共享 cell 空间）** | 现状由 `enumerateCandidates`/`Gen A` 提供；必须与 §3 的 cell 空间统一 |

**理由**：求解器的"policy"（比较什么、代价几许、偏好若干）与"mechanism"（如何搜索）应分离。
现状把 policy 写进 `compareFrontierEntries`，导致任何排序策略变更都要改 C++ 并重跑字节门禁。
**改动量级**：**中**（criteria 表 + 3–4 个 metric 注册；1–2 人周），搜索算法不动。

---

## 8. 当前实现隐含做出、但从未被显式决定的决策（评审重点产出）

> 判定"隐含"的口径：该决策没有出现在设计稿/README/决策记录里，却**必然**由实现或产物形状决定；
> 或设计稿明说 A、实现却是 B 且无记录。共 **21 条**。

1. **"TD 的 `emit` 只是元数据，发射权威是 C++。**"
   设计稿 §8.1 说 emit 是"可声明事实"，Gen B drive"解释器执行模板"；实现里 emit 不被任何
   C++/Python 消费者读取，发射由 `evalEmit` 的 rule-id 分支决定。从未记录这个反转。
2. **"rule id 就是 procedure 名。**" `evalEmit` 以 `StringRef id == "R_..."` 选择 plan
   （`VMIRuleEmitter.cpp:3102-3343`）。选择逻辑写死为字符串比较，从未决定"选择是否应数据化"。
3. **"一条 rule 有两个 packed class。**" 覆盖域名 `shape.packedClass` 与发射键
   `rulePackedClass`/`keyPackedClass`（`sources.py:443-452`）。语义上"元素类"应是一个格
   （Float ⊃ BF16F32），却用"双字段 + PC_Any 继承"表达。
4. **"`srcBits/dstBits` 是 list，但可执行表只允许一个 pair。**"
   `singleWidth` 对 >1 直接 fatal（`VMIRuleTableEmitter.cpp:124-135`）。多 pair rule
   （如 `R_FPI_NARROW_2X`）不可执行。list 语义与产物语义不一致。
5. **"`srcBits=[]/dstBits=[]` 表示 relation-only。**" 一个空列表的双关约定
   （`VMICommon.td:587-596`），把"任意宽度"与"由 guard 定宽"混为一谈。
6. **"`executable` 布尔决定一条 rule 是否是行。**" （`VMICommon.td:571-577`，
   backend `VMIRuleTableEmitter.cpp:169-175`）。合法性与可发射性未分离的补丁。
7. **"`solverVisible` 是独立开关。**" （默认 1；cast TD 中 0 处使用）。它本应是派生的，
   且"负规则不进 solver"这一语义从未以 predicate 表达。
8. **"`phase` 是 rule 的字段。**" 迁移记账进入了语义 record；manifest row 的 phase 又是派生的
   （`VMICommon.td:579-585`），两处 phase 通过 `phaseMismatches` 门禁对账。从未决定
   "迁移阶段是否属于语义模型"。
9. **"`rank` 与 `ruleKind` 同时存在并断言相等。**" （`RankOf`，`VMICommon.td:477-484`）。
   同一事实两种表示。
10. **"合法性是历史表文本的位置快照。**" `VMILegalityRow` 存 `(family,index,anchor,tokens)`；
    `--check-td-legality` 与 `legality-rows.pinned.json` 比对。从未决定合法性应表达为 cell 谓词。
11. **"Python/TD 双读取器是长期设计。**" `llvm-tblgen --dump-json` 投影（`sources.dump_records`）
    与 C++ backend 两套投影；设计稿只承认 shadow 已删，未决定"检查器读法与产品读法是否必须同源"。
12. **"执行顺序由 `(rank asc, priority desc, packedClassSpecificity, name)` 派生，
    其中 specificity 是 `Float → 1，其余 → 0` 的 0/1 值。**"
    （`VMIRuleTableEmitter.cpp:164-185`）。用 0/1 特例代替元素类子类型关系。
13. **"widthRelation 从 guards 派生，而宽度关系同时存在于 srcBits/dstBits 与 guards。**"
    （`VMIRuleTableEmitter.cpp:137-148`）。同一事实三处（空 list / guard / 派生 string）。
14. **"cast 与 memory 用两套发射模型。**" cast：rule id → C++ plan；memory：`procedure` string
    → 按名查表（`VMICommon.td:534-544`）。从未决定二者应否统一。
15. **"发射计划不需与 TD 声明对账。**" shadow 删除后无任何检查（closure-a）。
    从未显式决定"declared==emitted 的验证在范围外"。
16. **"原语词汇表只有 cast 需要的 16 个 `E_*`，真实原语在 C++。**"
    （`VMICommon.td:283-322` vs A0 §a 的 32 个；`create*` 在 C++）。从未决定
    "原语目录是否属于 schema"。
17. **"代价模型：`cost_base(emit)` 在产物中不存在。**" 设计稿 §4.1 定义 base+chain；
    产物 carrier 只有 formula+penalty+系数。从未显式收口"emit 不参与代价"。
18. **"求解器比较层是硬编码 policy。**" （`compareFrontierEntries` 5 层，注释即规格）。
19. **"吸收事实有两份且未对账。**" TD `absorbsLayout`（默认 1，无消费者）与 C++
    `absorbsLayoutInOwnLowering`（solver 使用）。从未决定哪份是真源。
20. **"guard 是自由字符串。**" `VMIGuard.expr`（`VMICommon.td:441-450`）与 `VariantAxis.guard`
    都是 string；F11 已列为 TODO 但从未拍板"typed predicate 是必须的"。
21. **"覆盖血缘锚定到 `alias:line`（pinned commit 的文件行号）。**"
    （`VMIEmitRule.handRows`，127 处）。位置化血缘使覆盖对代码移动敏感，且 probe 域
    `layout_pairs(..., atoms)` 由 pinned 手写表裁剪（`checks.py:177`）。从未决定
    "覆盖应是 cell 语义关系"。

> 另有若干"成对事实多源"的次级项（`evidence` 无消费者、`rejectReason` 无消费者、
> `alternativeOf` 无消费者、`prohibitions` 在 cast 中 0 处使用）已并入上表或 §1.3，不单列。

---

## 9. 待决策清单（选项 + 推荐 + 影响面）

| # | 决策点 | 选项 | 推荐 | 影响面 |
|---|---|---|---|---|
| D1 | 发射语义的表示（问题 2） | A 结构化原语程序 + 解释器 / A→C 生成 C++ / B 保留 rule-id→C++ | **A**；A 是语义，C 是 A 的 backend，B 不是设计 | 最大：schema + interpreter/codegen + 删 `evalEmit` 分支；6–10 人周 |
| D2 | Legal 与 Lowerable 是否分离（Q3） | 分离（cell 空间 + 两关系）/ 保持 executable 开关 / 用 unsupported 记录 | **分离**；`executable`/`solverVisible` 全部派生 | 大：legality 重述 + 删 allow-list |
| D3 | 合法性表示 | typed CellPredicate / 保持 positional token / 混合（predicate + 可读锚点） | **typed CellPredicate** | 大：28 家族重写 |
| D4 | 多 width pair rule | 键含 pair set、payload 为 pair 函数 / 每 pair 一条实例 / 禁止多 pair | **键含 pair set（或自动实例化）** | 中：去 `singleWidth` fatal |
| D5 | 元素类模型 | 单一 `ElementClass` 格 + 子类型 / 双 packed class 保持 / 并列 class 列表 | **单一格** | 中：去 `rulePackedClass`/`keyPackedClass` |
| D6 | `phase/rank/executable/solverVisible` | 全派生 + 迁移记账移出 rule / 保留为字段 / 部分派生 | **全派生**（迁移账本独立 manifest） | 小-中：schema 清理 + 检查器 |
| D7 | guard 类型 | typed predicate / 字符串表达式 / 字符串 + 白名单 | **typed predicate** | 中：schema + 两侧求值器 |
| D9 | 求解器比较层（Q7） | 数据（有序 criteria 表）+ 过程 metric / 保持硬编码 / 完全数据化（含 metric） | **数据链 + 过程 metric** | 中：1–2 人周 |
| D10 | 代价模型单一 carrier（Q3） | 合并 `VMISolverCostRule` 与 rule 字段 / 保持双份 / 移到 cell 空间 | **合并，键 (rule,binding)** | 中：schema + gen_solver + 对账门禁 |
| D11 | 覆盖/验收（Q6） | cell 完备 + declared==emitted + 语义/仿真 oracle / 保持 pinned manifest + 字节门禁 / 混合（pin 作回归） | **cell 完备 + declared==emitted；pin 降为回归快照** | 大：新门禁 + 仿真接线 |
| D12 | 边界门禁 | CI 断言无 rule-id/op 名分支 / 保持符号扫描 / 人工评审 | **CI 断言** | 小：策略 + 轻量检查 |
| D13 | 枚举/拼写单一来源 | TD→C++ enum + Python 名 / 保持三处 / Python 为真源 | **TD 单一来源** | 中：backend + Python 投影 |
| D14 | 原语目录是否入 schema（Q4/Q2） | 入（闭集 32 原语）/ 留 C++ / 只入 cast 需要的子集 | **入闭集** | 中：跟随 D1 |

> D8（Layer-1 是否进 TD）已删除：Layer-1 是 §5 的范围边界，不在本框架的待决策清单内。

**依赖顺序建议**：D6 → D5 → D3/D2 → D4 → D7 → D1 → D14 → D13 → D10 → D9 → D11 → D12。
其中 D11（新验收）应与 D1 同批推进，否则无法证明 D1 落地。

---

## 10. 风险与未决

| 风险 | 说明 | 缓解 |
|---|---|---|
| **A 的表达力边界** | 若出现数据相关控制流（如依据 numGroups 决定是否物化），结构化循环不够，会退化成 DSL 编译器 | 记录"何时升级到 C（生成）"的判据；先证明现有 ~10 个 plan shape 可覆盖 |
| **Cell 空间重述 legal 的等价性** | 313+45 行 positional token → predicate 可能引入语义差异 | 用 pin 作**一次性**等价快照迁移，之后弃用 |
| **求解器 policy 数据化后行为漂移** | 5 层链的顺序/方向若记错会改变决策 | criteria 表带 direction + metric 名；决策 oracle 覆盖 |
| **仿真 oracle 成本** | 全 cell 仿真不可行 | 抽样 + 契约（verifier）为主，仿真只覆盖代表性 cell |
| **本轮未做实证** | 本文是设计评审，未重跑生成器/lit；所有门禁数字引自 findings/README | 引用的数字均标注出处；D1 落地前需复核 |

**未决（需用户拍板）**：D1 的 A vs A→C 是否在本轮就确定 backend；D11 的 pin 是否整体退役。

---

## 附录 A. 关键证据锚点（HEAD `0e2df03a6`）

| 事实 | 锚点 |
|---|---|
| cast 表 backend 不投影 emit | `tools/pto-tblgen/VMIRuleTableEmitter.cpp:189-201` |
| runtime rule struct 无 emit | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:549-566` |
| evalEmit 以 rule id 选择 plan | `VMIRuleEmitter.cpp:3099-3350` |
| procedure 库仅 10 方法 | `VMIRuleEmitter.cpp:468-540` |
| emit plan trace struct | `VMIRuleEmitter.cpp:238-253` |
| Python 不投影 emit | `tools/vmi-rulegen/vmi_rulegen/sources.py:443-476` |
| VMIEmitRule 字段 | `lib/PTO/Transforms/VMI/rules/VMICommon.td:565-653` |
| VMILegalityRow 位置化 token | `VMICommon.td:557-563` |
| VMIMemoryRule.procedure | `VMICommon.td:534-544` |
| rank 派生 RankOf | `VMICommon.td:477-484` |
| executable 选择 | `VMIRuleTableEmitter.cpp:169-175` |
| packed specificity 0/1 | `VMIRuleTableEmitter.cpp:164-185` |
| singleWidth fatal | `VMIRuleTableEmitter.cpp:124-135` |
| 求解器 5 层比较 | `lib/PTO/Transforms/VMI/VMILayoutConflictSolver.cpp:435-463` |
| frontier 默认限额 | `include/PTO/Transforms/VMILayoutConflictSolver.h:37-43` |
| Layer-1 方向分类 | `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:175`、`:319` |
| Layer-1 不接产品（范围边界） | `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp` 是手写权威；`VMIUnifiedDispatch.td` 与 `--check-dispatch` 已随范围收口删除（§5） |
| 32 产物 = 28 legality + cast + mem + solver + costs | `lib/PTO/Transforms/CMakeLists.txt:409-487` |
| pinned manifest 规模 | `hand-rows.pinned.json`（95 rows，coverageReady=true）、`legality-rows.pinned.json`（28 families/313 rows）、`migration-manifest.json`（scope 79 / excluded 3） |
| shadow 已删 → 无 declared==emitted 检查 | `docs/designs/rulebase-td-skeleton/closure-a-shadow-removal-findings.md` |
| 9 条 TD-only 拆分 | `closure-d-td-only-lowerability-findings.md`、`closure-e-executable-rows-findings.md` |
| external TD 对标 | `external-td-alignment-gap.md` §3.5/§3.6/§6 |
| 32 原语 / 28 选路事实 | `docs/designs/vmi-lowering-rulebase-A0-emission-facts.md` §a/§b |

## 附录 B. 与既有设计稿的关系

本文**不推翻** main design（`vmi-lowering-rulebase-td-design.md`）与 A0；它指出二者
**声明的架构（A + 声明/过程边界）与落地实现（B，rule-id→C++）不一致**，
并把"从语义出发的目标设计"提升为：三个关系、一个 cell 空间、typed 词汇、数据化选择、语义验收。
本文与 `external-td-alignment-gap.md` 的差异：该文把 (b)(c)(f) 记为"刻意选择"、把 (e) 记为
"用户决定"从而不规划；本文按方法论要求**不把"行为不变"当设计约束**，因此对 (e)/(f) 给出
可执行的目标设计与改动量级。
