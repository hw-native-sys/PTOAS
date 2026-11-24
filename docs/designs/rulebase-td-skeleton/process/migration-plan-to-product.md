<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 迁移计划：从当前状态到产品迁移完成

> **性质**：**只写文档**。本文不改任何 .td / C++ / Python / 生成物 / process data 产物；不触碰构建。
> **权威树**：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`，HEAD `9e9e458f7`。除特别注明外，本文全部数字与
> `file:line` 锚点都相对该树与 HEAD。
>
> **上游依据（本文只做计划，不做方案）**：
> - `process/representation-spec.md`：形态 A（dag + let + 唯一 `ForEach`）与 C0–C9 对账检查器；
> - `process/predicate-mechanism-design.md`：命名谓词机制（7 谓词 def + `predicates` 列表 + 函数指针表）；
> - `process/form-A-feasibility-report.md`：C0–C9 实现记录、29/191 与 57/360 的**历史口径**（已被 G0/G1 刷新取代）；
> - `tools/vmi-rulegen/data/process/decisions.json`：DEC-1…DEC-18；
> - `refactor-process-design.md`：G0–G6 可执行流程、反将就门禁与成本表（§12.1）；
> - `process/gs-vocabulary-proposal.md`、`G1-backfill-round4-report.md`、
>   `closure-g6-dead-field-removal-findings.md`、
>   `process/readability-acceptance/2026-10-08-g3-readability.md`。
> - 伴生研究 `emission-representation-study.md`（TD 承载发射的候选与 M0–M4 估算；`refactor-process-design.md`
>   头部即引用之）。本文只借它的**量级/路径**，不采用其 C2「具名 plan 族」结论；形态仍是 user 已批准的形态 A。
>
> **诚实边界**：本文所有“人日”均为**估算**。有出处的直接标注出处；无出处的标为区间并注明
> “估算，待用户校准/待测”。所有计数以 `tools/vmi-rulegen/data/process/*.json` 与 TD/emitter
> 现状为准；本计划的作者**没有**重跑扫描写产物。

---

## 0. 一页速览

| 步 | 一句话目标 | 主要产出 | 可独立回退 | 估算人日 |
|---|---|---|---|---|
| **S1 证据回填** | 把 `[VMI-RE]` step 扩到带 operand id，并给 71 条无 trace 的 cast 规则补证据 ⇒ 解锁 C5/C7/C8 | 扩展的 trace 发射、重抽的 `emission-inventory.json`/`inventory-gaps.json`、lit 或探针 | 是（data + trace 发射 + lit） | 9–25 |
| **S2 覆盖率扩张** | 按原因消化 147 条 report 规则：memory 结构性、variants 去重、no-symbolic-skeleton 拆规则、priority/benefit 显式化 | 更新的 TD、刷新的 `form-a-scan.json`、必要时 `decisions.json` 批准 | 是（TD/data；词表/谓词改动同批） | 11–25 |
| **S3 TD 迁移阶段 1** | 把 61 条 `emitExpr` 按批写进 `.td`，emitter 仍走旧路径，用 trace 做 declared==emitted 对账 | `emitExpr` schema、`pto-tblgen` 投影、TD 声明、检查器改读 TD | 是（TD + 生成器；emitter 不动） | 8–14 |
| **S4 切换权威** | emitter 执行数据流表达式（解释器/plan 数据），删除 `emit`/`emitCount` 与 rule-id if 链 | 通用解释器、删除的 `evalEmit` 分派、更新产物 | 否（emitter+TD+产物；须 feature flag + 分批回滚 SHA） | 10–20 |
| **S5 收尾** | 未覆盖规则的处置（第二批迁移或逐名批准 `emitFunc`）、账本/文档同步、覆盖率定案 | 终态 `decisions.json`、刷新的 requirements/scan/classification、规范更新 | 是（文档 + data） | 5–10 |
| **S6 门禁** | 独立可读性评审、E2 golden（如需）、CI 检查（`--check-declared-emitted`/`--check-predicates`/七条口径） | readability-acceptance 记录、golden 集、CI 配置 | 是（文档 + CI） | 7–14 |

**关键路径（串行）**：S1（operand id + 最小 trace）→ S3（schema + 首批）→ S4（切换权威）→ S6（评审 + CI 收口）。
**必须先行的一次性裁决**：S2 中会改 rule id/variantId 的拆分（memory 路线、variants 去重）必须先定，
否则会破坏“rule id 与 variantId 不变”这条口径。

**总预计人日区间**：**≈ 50–105 人日**。其中产品迁移核心 S3+S4 ≈ **18–34 人日**（与
`refactor-process-design.md` §12.1 的 G5 = 22–38、`DEC-5` 批准的 18–35 人日同量级），
证据/覆盖/收尾/门禁 S1+S2+S5+S6 ≈ **32–74 人日**。区间宽度主要来自两个未决点：
S1 的 no-trace 证据路线（lit vs 合成探针）与 S2 的 memory 路线（emitFunc 批准 vs 扩词表）。

---

## 1. 现状盘点

> 口径：以下所有数字来自本树 HEAD `9e9e458f7` 的 `tools/vmi-rulegen/data/process/` 与源码实测；
> 只读，不重跑、不写入。

### 1.1 已完成

| # | 项 | 实测数字 | 文件锚点 | 决策/提交 |
|---|---|---|---|---|
| 1 | 形态 A 表示法规范（数据流 dag + let + 唯一 `ForEach` + exactly-one-of `{emitExpr, emitFunc}`） | 规范 771 行 + 3 条真实样例 + 附录 C | `process/representation-spec.md`、`process/representation-spec-form-A-samples.md` | DEC-7/DEC-8/DEC-9 |
| 2 | 命名谓词机制**已实现** | 7 个 `VMIPredicate` def / 42 条规则 `let predicates` / `selector` 在 rules 中 0 处 / `evalPoint` 已删 | `lib/PTO/Transforms/VMI/rules/VMICommon.td:499-517`（7 def）、`:578`、`:674`（字段）；`VMICastConvertRules.td`（42 处）；`VMIRuleEmitter.cpp:589`（include）、`:944`（`allPredicatesHold`）、`:951`（函数指针调用）；`tools/pto-tblgen/VMIRuleTableEmitter.cpp:285`、`tools/pto-tblgen/pto-tblgen.cpp:38`、`lib/PTO/Transforms/CMakeLists.txt:467`；`vmi_rulegen/checks.py:113`、`cli.py:114` | `predicate-mechanism-design.md`；commit `7ed86a651`（谓词成为唯一选择权威）、`0b24d7ab2`（删 `evalPoint`） |
| 3 | C0–C9 检查器**已实现且当前绿** | `--check-declared-emitted` OK，61 条声明 / 61 `emitExpr` / 0 `emitFunc`；`--check-emitfunc-approval` OK，0 批准 / 0 未批准使用；`--check-predicates` OK，predicateDefs 7 / referenced 7 / unused 0 / overlaps 0 | `vmi_rulegen/form_a.py`、`form_a_scan.py`；`cli.py:114/132/137`；`data/process/form-a-declarations.json`（61） | `form-A-feasibility-report.md`；`representation-spec.md` §3 |
| 4 | 词表收敛 | 闭集 trace op 12 个（`call` + 8 个表达式叶子 + 3 个 `pset`）；`BINDING_DOMAINS = {ResultChunks, GSChunks}`；`ON_DEMAND_LEAVES = {Vpack, Vsts}`；`ON_DEMAND_DOMAINS = {SourceChunks}`；`Chunks` 删除 | `vmi_rulegen/form_a.py:57,70,78,87,90`；`representation-spec.md` §1.3/§1.4 | DEC-12、DEC-13、DEC-14、DEC-15 |
| 5 | 词表/布局收敛：GS token 携带 `slots`/`laneStride`，trace step 携带 `slots`/`numGroups` | trace 378 路径 / 1206 步；step 键 `{op, part, slots, numGroups}` | `VMICommon.td:205-206`；`emission-inventory.json`；commit `96f593ab6`、`f814878bb`、`d97af2e81` | DEC-13.2；DEC-17（**部分**落地） |
| 6 | 8 个零消费者死字段删除 | 8 × 127 条记录；32 个 `.gen.inc` 逐字节不变 | `closure-g6-dead-field-removal-findings.md` | commit `a5b9a978e`、`ed613761c` |
| 7 | G0/G1 账本刷新 | `requirements.json` = **311** 条；`--check-classification`/`--check-registries`/`--check-escape-budget` 绿 | `data/process/requirements.json`（`meta.count=311`）；`G1-backfill-round4-report.md` | commit `e46bf796c`、`2bf89826b`、`0b1ab27a4` |
| 8 | DEC-18 既有 red 记录为**已接受、暂缓** | 103 无 `emit` / 88 GAP-TEST / 103 unresolved；`approvedEmitFuncs = []` | `data/process/decisions.json` DEC-18；`emission-inventory.json` 的 `counts`；`inventory-gaps.json` | DEC-18，HEAD `9e9e458f7` |

补充（已落地的口径收敛）：`--check-no-handwritten-emit` 侧 P8 报告记载 `H_op=0 / H_sym=0`
（`P8-final-migration-report.md` §2）；说明 Layer-2 手写发射路径（另一条迁移）已经收口，本计划
处理的是**表示法→产品的第二条迁移**，两者不要混算。

### 1.2 未完成

| # | 项 | 实测数字 | 现状锚点 | 归属步 |
|---|---|---|---|---|
| 1 | 产品 `.td` 仍写 `let emit = [...]` | **42** 个 `let emit =`（inventory 记 40 个非空）、**23** 个 `let emitCount =`、**0** 个 `emitExpr` | `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` | S3/S4 |
| 2 | `emitExpr` 只在工具数据里 | 61 条 `form-a-declarations.json`；TD 0 条 | `data/process/form-a-declarations.json` | S3 |
| 3 | emitter 仍按 rule id 的 C++ 分支发射 | `evalEmit` + 28 个直接分派 `eval*`（共 35 个函数定义）；memory 40+ 个 `matchAndRewrite` | `VMIRuleEmitter.cpp:3281`（`evalEmit` 定义）、`:3555`（无 plan 兜底） | S4 |
| 4 | 覆盖率 | 规则 **61/208** dag、**147** report；要求 **80/311** dag、**231** report | `data/process/form-a-scan.json` `counts` | S2/S5 |
| 5 | report 组成（147 条 rule） | `no-trace` 71（全部 cast）+ `structural-procedure` 69（全部 memory）+ `no-symbolic-skeleton` 6 + `variant-split` 1 | `form-a-scan.json` `counts.rules.reportReasons` | S1/S2 |
| 6 | report 组成（231 条 requirement） | `no-trace` 134 + `structural-procedure` 44 + `variant-split` 25 + `no-symbolic-skeleton` 17 + `diagnostic` 11 | 同上 `counts.requirements.reportReasons` | S1/S2 |
| 7 | trace 缺 operand id | step 键无 operand id；C5/C6/C7/C8 在 `metrics.unjudgedChecks` 中被标为部分不可判 | `emission-inventory.json` steps；`--check-declared-emitted` metrics | S1（DEC-17 余项） |
| 8 | E2 golden 缺位 | `--check-declared-emitted` 当前最强证据只有 E4 | `representation-spec.md` §8 第 5 条；`refactor-process-design.md` §12.2 | S6 |
| 9 | 独立可读性评审（≥3 人）未执行 | 读者表 1/2/3 全为“待填”；0/3 | `process/readability-acceptance/2026-10-08-g3-readability.md` §1/§4 | S6（DEC-11 **open**） |
| 10 | 未做的三块结构工作 | memory `guard` 谓词化 / variants 去重 / priority-benefit 显式化 | `predicate-mechanism-design.md` §8 步骤 5、§5.2、§11 | S2 |
| 11 | 103 无 `emit` / 88 GAP-TEST / 103 unresolved | 见 §1.1 第 8 行 | DEC-18 | S5（或显式接受为遗留） |

### 1.3 数字口径与冲突（必须记录，避免下游误用）

| 量 | 本文采用 | 冲突来源 | 处理 |
|---|---|---|---|
| 规则全集 | **208**（= 213 inventory records − 5 条 `executable=0`；cast 139 + memory 69） | `emission-representation-study.md` 的 **191**（= cast 生成表行 122 + memory 69，是“生成行”口径） | DoD 用 208；191 只在引用该研究时出现 |
| 要求总数 | **311**（G0/G1 重定基后） | `form-A-feasibility-report.md` §4/§5 与 `G1-backfill-round4-report.md` 的 **360** 是重定基前的旧数 | DoD 用 311；360 作废 |
| trace 规模 | 当前 `emission-inventory.json`：**378 路径 / 1206 步** | `representation-spec.md` §9 的 538 步 / 165 路径是更早/更窄快照 | S1 以当前文件为准 |
| `let emit` 赋值数 | **42** 个赋值，其中 40 个非空 | inventory 的 `declared.emit` 只记非空（40） | 两数并存，注明差异 |

---

## 2. 七条验收口径（每一步都必须沿用）

以下七条是 S1–S6 每步的**统一回归口径**（来源：任务书；与 `predicate-mechanism-design.md` §8.2
一致）。任一步若使其中任一条变红，该步不得合入。

1. **lit 失败集逐项一致**：步前/步后导出“测试名 → pass/fail”集合，逐项相等且无新增失败。
2. **生成表 diff 逐行可解释**：行数、行序不变时只允许新增/替换声明列；给出逐行映射，映射之外的变化算回归。
3. **`--check-candidates` 无新 tie**：`candidates / staticDuplicateKeys / probes / probeTies` 与基线相等。
4. **单测不新增失败**：`python3 -m unittest discover -s tools/vmi-rulegen/tests` 结果不新增失败。
5. **`approvedEmitFuncs` 保持 `[]`**：除非用户**逐名**批准；`--check-emitfunc-approval` 当前 0 批准 / 0 使用。
6. **scan 计数可解释**：`--scan-form-a` 的 `61/208`、`80/311`、`147` 及其原因直方图的变化要能逐条归因。
7. **`[VMI-RE]` rule id 与 variantId 不变**：拆分/改名若不改这两者，属记账变化；改了必须在同批显式声明并重锚。

---

## 3. 分步计划

### S1 证据回填：解锁 C5/C7/C8

**目标**
- (a) 把 `[VMI-RE]` trace 的 step 扩到携带 **operand id**（DEC-17 已批准；`slots`/`numGroups` 已在
  commit `d97af2e81` 落地，operand id 仍未落地）。
- (b) 给 **71 条无 trace 的 cast 规则**补证据（树内 lit，或已登记的合成探针），使 C7（trace 骨架）
  与 C8（实例覆盖）有路径可对账。

**输入**：`emission-inventory.json`（378 路径/1206 步，step 键 `{op,part,slots,numGroups}`）；
`form-a-scan.json` 的 `rules.reportReasons.no-trace=71`；DEC-17；`representation-spec.md` §3.5 第 2/6 条、§4.3；
`form-A-feasibility-report.md` §5「no-trace」行、§6 第 3 条。

**产出**
- 扩展后的 trace 发射（`VMIRuleEmitter.cpp` 的 `[VMI-RE]` 记录点，仅加字段）。
- 重抽并重冻结的 `emission-inventory.json`、`inventory-gaps.json`（GAP-TEST 计数下降）。
- 新增 `test/lit/vmi_new/**` 用例，或写入已登记的合成探针记录。

**改动范围**：emitter（**仅** trace 发射）、`test/lit/`、`data/process/`（重抽产物）。
**不动** TD、不动 `emitExpr`、不动 `evalEmit` 分派。

**验收条件**
- 七条口径全绿（§2）。
- `--check-declared-emitted` 的 `metrics.unjudgedChecks` 中 C5/C6/C7/C8 条目收窄，且变化可解释。
- `--check-inventory` 的 GAP-TEST 与 unresolved **不增加**；新增 trace 字段不改变 rule id / variantId。

**预计人日**
| 子项 | 估算 | 依据 |
|---|---|---|
| operand-id 探针 | 2–4 | `representation-spec.md` §4.3「可选探针」（原估 1–2 d 只做结构级，操作数级另加） |
| 71 条无 trace 的证据 | 7–21 | 0.1–0.3 人日/条**批量**（作者估算，**待用户定 lit vs 探针口径后校准**） |
| **合计** | **9–25** | — |

**依赖与前置**：无（是 S2/S3 的前置）。**风险**：trace 字段变化可能触及 lit 的 CHECK 行；
operand id 只能证明“消费关系”，不能证明数值/硬件语义（`representation-spec.md` §3.5 第 1/4 条）。

**需要用户裁决**：① DEC-17 余项（operand id）是否现在做；② 71 条无 trace 用树内 lit 还是
合成探针（`refactor-process-design.md` §7.3 的 G4 口径问题）；③ 是否先补 E2 golden 再回填。

**可独立回退**：是。纯 data + trace 字段 + lit 新增；revert 这些文件即可，emitter 分派不变。

---

### S2 覆盖率扩张：按原因消化 147 条 report

**目标**：把 147 条 report 规则按原因分路，降低结构性/无 trace 计数；本步的核心是一次性裁决
“哪些能 dag、哪些批准 `emitFunc`、哪些拆规则”。

**输入**：`form-a-scan.json`（147 条 report 及原因直方图）；`process/gs-vocabulary-proposal.md`；
`predicate-mechanism-design.md` §5.2/§8/§11；DEC-9（逐名批准）、DEC-16（多骨架拆 def）。

**产出**：更新的 TD 规则（拆 def / 收紧 layout）；刷新后的 `form-a-scan.json`；
必要时 `decisions.json` 的 `approvedEmitFuncs` 记录与 `form-a-emitfunc-proposals.json`。

**子项与各自验收**

| 子项 | 规模 | 路线 | 验收 |
|---|---|---|---|
| **S2a memory 结构性** | 69 条 memory 规则 / 57 个过程名 / 44 条要求 | (i) 用户**逐名**批准 `emitFunc`（过程体不可对账）；或 (ii) 扩地址/掩码词表（需新 ISA 语义证据） | (i) `--check-emitfunc-approval` 列出已批准名单、0 未批准使用；(ii) C0–C9 全绿 |
| **S2b variants 去重** | 1 条 `variant-split` 规则 / 25 条要求 | 按 `predicate-mechanism-design.md` §5.2：规则谓词已唯一决定变体时删变体；**需先扩 trace**证明 `variantId` 变化是记账 | 七条口径，尤其第 7 条（`variantId` 变化必须显式声明） |
| **S2c no-symbolic-skeleton 拆规则** | 6 条规则 / 17 条要求 | 按 DEC-16 的“收紧匹配 + 拆 def”路线（part-major 顺序另行拆分） | `--check-candidates` 无新 tie；`--check-predicates` 绿 |
| **S2d priority/benefit 显式化** | A6 残余 | R11/R13 的独立后续（谓词设计 §11） | 行序不变（排序键仍是 rank/priority/specificity/name） |

**验收条件**：七条口径；`--check-predicates` 绿（含 `E_PREDICATE_OVERLAP`/`E_PREDICATE_COVERAGE_GAP`）；
scan 计数按子项归因（dag↑ / 对应 reason↓）；`approvedEmitFuncs` 只在用户逐名批准后增长。

**预计人日**
| 子项 | 估算 | 依据 |
|---|---|---|
| S2a memory（route i 数据侧 / route ii 词表侧） | 3–5 / 5–10 | 词表 1–2 + 拆规则/同步 1–2 + 证据 1（`gs-vocabulary-proposal.md` §6 类比）；memory 地址算术面更大，故上调 |
| S2b variants 去重 | 2–4 | 需先扩 trace（作者估算） |
| S2c 拆规则 | 3–6 | 6 条 def 的拆分与影子重锚（作者估算） |
| S2d priority/benefit | 3–5 | 谓词设计 §11 列为独立后续（作者估算） |
| **合计** | **11–25** | 不含 memory 过程体的语义验证 |

**依赖与前置**：S2b 依赖 S1 的 trace；S2a/S2c 会改 rule id 或定义，必须在 S3 冻结前定案。
**风险**：新词表需 ISA 语义证据；`emitFunc` 过程体不可对账（`representation-spec.md` §3.5 第 1 条）；
拆 def 会改 `variantId`（第 7 条口径）。

**需要用户裁决**：① memory 走逐名 `emitFunc` 批准还是扩词表；② variants 去重是否进本迁移范围；
③ priority/benefit 是否纳入 DoD。

**可独立回退**：是（TD + data；词表/谓词改动与 checker 同批 revert）。

---

### S3 TD 迁移阶段 1：把 `emitExpr` 写进 `.td`（emitter 仍走旧路径）

**目标**：把 61 条已通过 C0–C9 的 `emitExpr` 从工具数据搬进 TD，作为**第二声明面**与
`[VMI-RE]` trace 做 declared==emitted 对账；emitter 本阶段**不改**，仍由 `evalEmit` 发射。

**输入**：`form-a-declarations.json`（61）；`representation-spec.md` §1.2/§4.3；
`tools/pto-tblgen/`（现有 `VMIRuleTableEmitter`/`VMIRuleMemTableEmitter`）；S1 的 trace。

**产出**：`VMIEmitRule` 的 `emitExpr` 字段与 exactly-one-of 约束；`pto-tblgen` 把 `emitExpr`
序列化成 DAG（节点+边+typed tags）写进生成物；`--check-declared-emitted` 改读 TD 声明。

**改动范围**：`VMICommon.td`（schema）、`VMICastConvertRules.td`（按批写声明）、
`tools/pto-tblgen/`（投影）、`vmi_rulegen/`（检查器读源）、必要时 CMake 新产物。**emitter 不动。**

**验收条件**
- 七条口径；`--check-declared-emitted` 对 TD 声明逐个绿（先 61 条，后扩）。
- `--check-candidates` 无新 tie；生成表 diff 逐行可解释（只新增 `emitExpr` 投影，行序不变）。
- `--check-predicates` 不受影响；`approvedEmitFuncs = []`。

**预计人日**
| 子项 | 估算 | 依据 |
|---|---|---|
| `emitExpr` schema + `pto-tblgen` DAG 投影 + 生成物 | 3–5 | `representation-spec.md` §4.3/§6.1 的“表达式载体 1.5–3 d”上调含生成器 |
| 61 条声明的分批搬运 + 检查器改读 TD | 5–9 | 0.1–0.15 人日/条（作者估算，机械搬运） |
| **合计** | **8–14** | 待测：TD 里嵌套 DAG 的 TableGen 类型可行性是本步最大未知 |

**依赖与前置**：S1（有 trace 才可对账）、S2 的 rule-id 定案。**风险**：表示法规范明确当前
“不是可编译的 TableGen”（`representation-spec.md` 头部）；TD 侧 DAG 类型需专门设计。

**需要用户裁决**：① 是否接受“声明面先落、发射面后切”的两阶段；② 分批顺序（按 op 族 vs 按 `eval*` 过程族）。

**可独立回退**：是。严格 TD + 生成器 + checker；emitter 未动，revert 即回到旧路径。

---

### S4 切换权威：emitter 执行表达式，删除 `emit`/`emitCount`

**目标**：把 `evalEmit` 的 rule-id if 链（+ 28 个 `eval*` 过程）换成**通用数据流解释器**
（或生成 plan 数据 + 解释器），由 TD 的 `emitExpr` 驱动；删除 `emit`/`emitCount`。

**输入**：S3 的 TD `emitExpr` 与其 DAG 投影；`representation-spec.md` §4.3 的
`evalEmit → 通用解释器` 落点；emitter 现有 `VMIRuleEmitPlan` 与 `emitStep`。

**产出**：解释器实现；`evalEmit` 与 28 个 `eval*` 分派退役；`emit`/`emitCount` 字段删除；
生成的 `.gen.inc` 与 CMake 依赖更新。

**改动范围**：`VMIRuleEmitter.cpp`（大）、TD schema、`pto-tblgen`、生成产物。
**这一步**是最不可分割的产品改造。

**验收条件**：七条口径；lit 失败集逐项一致（**不得**以逐字节相同作为出口，见 `refactor-process-design.md` §8.2）；
`H_op/H_sym` 不退化；`[VMI-RE]` rule id / variantId 逐项一致；feature flag（`vmi-rule-emit` off/shadow/drive）
可把新旧路径对切。

**预计人日**：**10–20**（作者估算）。依据：`emission-representation-study.md` §4.3 的 M1–M2
（投影 + if 链改按 plan 分派 5–8、族化 6–10）是同类量级；`representation-spec.md` §4.3 明确
“把 rule-id if 链 + 28 个 `eval*` 过程换成通用数据流解释器”。本步不含 memory handler 重写
（memory 由 S2a 的路线决定）。

**依赖与前置**：S3 覆盖所有待切规则；S1 trace。**风险**：83 条 part/chunk 循环的通用化；
变体分派；memory 侧仍走 handler 的一致性。

**需要用户裁决**：① 解释器 vs “plan 数据 + 解释器”的具体形态；② 是否允许先用影子/字节 diff
作过渡诊断（允许作诊断，禁止作出口）。

**可独立回退**：否（emitter+TD+产物一体）。必须按批 + feature flag；每批记录回滚 SHA
（`refactor-process-design.md` §8.3 的 `batch-gate/<batch>.json`）。

---

### S5 收尾：未覆盖规则的处置、账本与文档同步、覆盖率定案

**目标**：对 S1–S4 后仍未被覆盖的规则做**显式处置**（第二批迁移 / 逐名批准 `emitFunc` /
用户签名的 accepted-red），并刷新全部账本与规范。

**输入**：S1–S4 的产物；DEC-18；`requirements.json`；`form-a-scan.json`；
`evidence-classification.json`；`inventory-gaps.json`。

**产出**：终态 `decisions.json`（含 `approvedEmitFuncs` 与新的 accepted-red 决策）；
刷新后的 requirements/scan/classification/inventory-gaps；更新后的 `representation-spec.md`
（若词表/字段有变）；`P8` 之后的新迁移报告。

**改动范围**：文档 + process data（可能含少量 TD 拆分收尾）。**验收条件**：DoD（§6）全部满足；
`--check-inventory` 绿，或三类 red 由用户**重新**以理由接受。

**预计人日**：**5–10**（作者估算；主要是逐条归因与账本同步）。

**依赖与前置**：S1–S4。**风险**：最后 10% 的规则通常是最难的（no-symbolic-skeleton、通配视图）。

**需要用户裁决**：① 覆盖目标值（是否要求 208/208 全 dag）；② 哪些 red 允许作为显式遗留；
③ `approvedEmitFuncs` 名单。

**可独立回退**：是（文档 + data；如含 TD 拆分则同批 revert）。

---

### S6 门禁：独立可读性评审、E2 golden、CI 检查

**目标**：把“已完成”从作者自审升级为**独立**可判定；把七条口径接进 CI。

**输入**：S3/S4 的最终表示法（readability 样本必须用最终形态）；
`process/readability-acceptance/2026-10-08-g3-readability.md`（模板）；
`refactor-process-design.md` §6.3/§8.3；`representation-spec.md` §8。

**产出**
- `readability-acceptance/<date>.md`：≥3 名**未读过** `VMIRuleEmitter.cpp` 的工程师，
  对 3 条真实规则（含 1 条不规则/GS 规则）逐问作答；留原始答卷。
- E2 golden：按 `refactor-process-design.md` §1.3 的冻结 golden（期望来自旧实现的输出快照）。
- CI：`--check-declared-emitted` / `--check-emitfunc-approval` / `--check-predicates` +
  七条口径（lit 失败集、生成表 diff、`--check-candidates`、单测）。

**关于 `--check-plan-*`**：任务书提到的 `--check-plan-*` **尚未实现**；`representation-spec.md` §3
明确它们“本就未实现”，其职责已由 `--check-declared-emitted`（C0–C9）与 C9 独立入口
`--check-emitfunc-approval` 取代。本步以这三个既有入口接 CI，不新增 `--check-plan-*`。

**验收条件**：3 名 × 3 问 3/3；E2 golden 绿或用户显式豁免；CI 在回归时变红。
**预计人日**：独立评审 3–6（`refactor-process-design.md` §12.1 G3 的“3 人可读性验收”）；
E2 golden 2–4（`§12.2` 风险「E2 缺位」）；CI 2–4（作者估算）。**合计 7–14**。

**依赖与前置**：S3/S4 冻结表示法后才能组织评审。**风险**：找不到 3 名“陌生”读者；
golden 基线 commit 需与 pin 一致。

**需要用户裁决**：① 可读性口径（“序列本身在 TD 可读” vs “cell + 构件 + trace 实测可读”）；
② E2 是否必须先补；③ 读者排期与是否需要跨组借人。

**可独立回退**：是（文档 + CI 配置）。

---

## 4. 可独立回退说明

| 步 | 改动面 | 是否可独立回退 | 回退动作 |
|---|---|---|---|
| S1 | data + trace 发射 + lit | **是** | revert 重抽产物、trace 字段、新增 lit |
| S2 | TD 规则 + data（+ 词表/谓词同批） | **是** | revert TD 拆 def / 词表 / checker |
| S3 | TD schema + `pto-tblgen` + checker 读源 | **是（纯数据/TD）** | revert `.td` 字段、生成器投影、生成物；emitter 未动 |
| S4 | emitter + TD + 生成产物 | **否** | 只能按批回滚 + feature flag；每批记回滚 SHA |
| S5 | 文档 + data | **是** | revert 文档与账本 |
| S6 | 文档 + CI | **是** | revert 记录与 CI 配置 |

判据重申：S4 之外各步都能在不碰 emitter 的前提下回退；S4 是唯一“一动就是产品行为”的一步，
因此它的前置是 S1–S3 全部绿，且必须用 `vmi-rule-emit` 的 off/shadow/drive 开关做对切与分批。

---

## 5. 关键路径、并行与总人日

**串行关键路径**：
`S1(trace+最小证据) → S3(schema+首批 emitExpr) → S4(解释器切换) → S5(收尾) → S6(评审+CI 收口)`。

**可并行项**
- S2d（priority/benefit）与 S2c（拆规则）可在 S1 之后、S3 冻结前并行。
- S2a 的**决策**（memory 路线）必须早于 S3，但**实现**可与 S3 并行（互不碰同一文件面）。
- S6 的 E2 golden 可早于 S4 独立开展（`refactor-process-design.md` §11 建议先补最小 golden）；
  独立评审要等 S3/S4 的最终表示法，属于路径末端。
- S1 的 operand-id 探针与 71 条 lit 内部可并行（不同文件面）。

**串行约束**
- S2b（variants 去重）依赖 S1 的 trace。
- S2a/S2c 的拆 def 会改 rule id/variantId，必须在 S3 冻结前定案（否则反复重锚）。
- S4 必须等 S3 把要切的规则全部落到 TD。

**总人日区间**：**≈ 50–105 人日**。分解：
- 产品迁移核心 **S3+S4 = 18–34**（与 `DEC-5` 的 18–35、`refactor-process-design.md` §12.1 G5 的 22–38 同量级）。
- 证据/覆盖/收尾/门禁 **S1+S2+S5+S6 = 32–74**。
- 区间宽度主要来自 S1 的 no-trace 证据路线、S2 的 memory 路线；两者经用户裁决后可收窄。
- 说明：`DEC-5` 的 18–35 人日预算已用于前期 G0–G4/G6 与本已完成的 checker；本计划是**新增**预算，
  需用户决定是追加还是裁剪范围。

---

## 6. 完成定义（DoD）

**D1 产品 TD 的发射声明**
- 全树 `let emit =` 与 `let emitCount =` 出现次数为 **0**。
- 每条 `executable` 规则 **exactly-one-of** `{emitExpr, emitFunc}`；`emitFunc` 的名字
  ⊆ `decisions.json.approvedEmitFuncs`，且每条 `emitFunc` 带非空 `funcReason`。

**D2 emitter 由数据驱动**
- rule-id 的 `if` 链（`evalEmit`）已删除或改为数据流/plan 驱动；`VMIRuleEmitter.cpp` 内不存在
  “按 rule id 硬编码每个序列”的分派。
- `[VMI-RE]` trace 仍产出，且 rule id 与 variantId 与迁移前逐项一致（拆分除外，拆分须显式声明）。

**D3 覆盖率与账本**
- 规则 **208/208** 有明确处置：dag 可执行，或用户批准的 `emitFunc`，或显式 accepted-red。
- 要求 **311/311** 有明确处置；`no-trace` 计数为 0，或作为 accepted-red 由用户签名。
- `approvedEmitFuncs` 名单完整记录；`form-a-declarations.json`/`form-a-emitfunc-proposals.json`/
  `form-a-scan.json`/`requirements.json` 全部刷新且可复现。

**D4 验收数字（七条口径全绿）**
- §2 七条全部成立；`--check-declared-emitted`、`--check-emitfunc-approval`、`--check-predicates` 绿；
  `--check-candidates` 无新 tie；`--check-inventory` 绿，或三类 red 由用户**重新**接受并附理由。

**D5 门禁**
- 独立可读性评审：≥3 名陌生工程师 × 3 条真实规则 × 3 问 = 3/3，留原始答卷。
- E2 golden 绿，或用户显式豁免并登记为缺口。
- CI 覆盖 `--check-declared-emitted` / `--check-emitfunc-approval` / `--check-predicates`
  与七条口径，回归即红。

**D6 显式接受的遗留（需用户签名，写进 `decisions.json`）**
- `emitFunc` 过程体内部序列不可对账（`representation-spec.md` §3.5 第 1 条）。
- 语义/数值正确性、变体选择、掩码位宽硬件有效性不在 C0–C9 范围内（同 §3.5 第 4/5/10 条），由 E1/E2 承担。
- 通配视图（`AnyLayout`/`SameAsSrc`）、`Vdup` 的 `kind`、源下标算术、折叠树形状、
  以及（若届时仍未做）1800 projected field 的认证路径。

---

## 7. 需要用户裁决清单（汇总）

| # | 事项 | 类别 | 关联步 | 默认建议 |
|---|---|---|---|---|
| 1 | 总预算与范围：是否接受 ≈50–105 人日；S3+S4（18–34）与证据/门禁（32–74）是否分批批准 | 预算 | 全局 | 先批 S1+S3，S4 单批 gate |
| 2 | 71 条无 trace：树内 lit 还是合成探针 | 口径 | S1 | 树内 lit 优先；合成探针需登记且可被 G1 探针验证 |
| 3 | DEC-17 余项 operand id 探针是否现在做 | 范围/优先级 | S1 | 现在做（解锁 C5/C7/C8） |
| 4 | memory 69 条 / 57 名：逐名 `emitFunc` 批准还是扩地址/掩码词表 | 范围/口径 | S2a | 作者不替选；`emitFunc` 更短但过程体不可对账 |
| 5 | variants 去重（1 条 / 25 要求）是否进本迁移（会改 `variantId`） | 范围 | S2b | 先扩 trace 证明记账，再决定 |
| 6 | priority/benefit 显式化是否纳入 DoD | 范围 | S2d | 可独立后续 |
| 7 | 可读性口径：“cell+构件+trace” 还是 “序列本身在 TD” | 口径 | S6 | 必须先定（`refactor-process-design.md` §6.4） |
| 8 | 独立评审读者（≥3 名陌生工程师）的排期与来源 | 预算 | S6 | 跨组借人 |
| 9 | E2 golden：先补最小集还是降级为缺口 | 预算/优先级 | S6 | 先补最小集 |
| 10 | 覆盖目标值：是否要求 208/208 全 dag，或允许 `emitFunc`/accepted-red | 口径 | S5 | 允许经批准的例外 |
| 11 | 口径统一：DoD 采用 208/311（本文），确认 191/360 作废 | 口径 | 全局 | 采用 208/311 |
| 12 | `approvedEmitFuncs` 逐名批准名单 | 口径 | S2/S5 | 保持 `[]` 直到逐名批准 |

---

## 8. 停机时的精确剩余与下一步

**本文完成时（HEAD `9e9e458f7`）的精确剩余**
- S1 未开始：operand id 未落 trace；71 条 no-trace cast 规则无树内证据。
- S2 未开始：memory `guard` 谓词化、variants 去重、priority/benefit 显式化均未做。
- S3 未开始：TD 有 42 个 `let emit =`、23 个 `let emitCount =`、0 个 `emitExpr`。
- S4 未开始：`evalEmit` 仍按 rule id 分派。
- S5 未开始：DEC-18 三类 red 仍 accepted-deferred。
- S6 未执行：独立评审 0/3；E2 golden 缺位。

**下一个最小可执行动作（到命令级）**
1. 用户裁决第 2/3/4/10 项（§7）。
2. 若批准 operand id：在 `VMIRuleEmitter.cpp` 的 `[VMI-RE]` 记录点加 operand id 字段，
   重跑 `--dump-emission-inventory`，并对七条口径做一次基线导出（lit 失败集、`--check-candidates` 计数）。
3. 基线冻结后进入 S3 的第一批（建议先做 61 条中已有 trace 的 dag 规则）。

**续做入口**：先跑 §2 的七条口径与 `--check-declared-emitted`/`--check-predicates` 确认台账未手改，
再从 S1 的“未完成第一条”继续。停机只允许在仓库绿色状态（本文是纯文档新增，不产生构建影响）。

---

## 附录 A. 复现本文数字（只读）

~~~bash
# 现状计数（scan / declarations / proposals / requirements）
python3 - <<'PY'
import json
D="tools/vmi-rulegen/data/process"
print("requirements", json.load(open(D+"/requirements.json"))["meta"]["count"])
print("scan", json.load(open(D+"/form-a-scan.json"))["counts"])
print("declarations", json.load(open(D+"/form-a-declarations.json"))["meta"]["count"])
print("proposals", json.load(open(D+"/form-a-emitfunc-proposals.json"))["meta"]["count"])
PY

# 产品 TD 仍写 emit/emitCount、且 0 emitExpr
grep -rE 'let emit[[:space:]]*=' lib/PTO/Transforms/VMI/rules/ | wc -l   # 42
grep -rE 'let emitCount' lib/PTO/Transforms/VMI/rules/ | wc -l          # 23
grep -rn 'emitExpr' lib/PTO/Transforms/VMI/rules/ | wc -l              # 0

# 当前绿色的三个 form-A 入口
tools/vmi-rulegen/vmi-rulegen --check-declared-emitted
tools/vmi-rulegen/vmi-rulegen --check-emitfunc-approval
tools/vmi-rulegen/vmi-rulegen --check-predicates

# emitter 仍按 rule id 分派
grep -n 'VMIRuleEmitter::evalEmit' lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp   # 3281
~~~

> 本文只改文档：未触碰任何 `.td`、生成产物或产品代码；未引用任何 `ISO-*`/`GAP-*` 作为设计前提。
