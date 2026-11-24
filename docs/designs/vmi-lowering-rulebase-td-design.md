<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI Lowering Rulebase — TableGen 设计稿（第一类：cast/convert）

> 状态：**设计稿**。不改任何现有行为、不接进构建、不 commit 到功能分支之外。
> 交付物：本文件 + [rulebase-td-skeleton](rulebase-td-skeleton/README.md)（TD 片段与生成器/测试接口说明，**未接入 CMake/构建**）。
>
> **closure-h（工具专用字段删除）**：本稿 §2 的 `phase` / `handRows` /
> `ruleKind` / `solverVisible` / `prohibitions` / `emit` / `emitCount` /
> `evidence` / `bf16PairGuard` 与 `VMIVariantAxis.guard` /
> `VMIMemoryRule.guard` 已按"无产品消费者即删除"政策移除；依赖它们的
> `--hand-rows` / `--check-coverage` / `--freeze-hand-rows` 门禁同步移除。
> 见 [closure-h 记录](rulebase-td-skeleton/closure-h-tool-only-field-removal-findings.md)。
>
> **closure-i（位宽关系 guards → predicates）**：`VMIGuard` 类与
> `G_SameWidth` / `G_WidthChanging` / `G_NoMergePmode` 三个 def、两条
> `list<VMIGuard> guards` 字段、生成表的 `widthRelation` 列、`findS1Rule`
> 的关系特判与 `sources.py` 的 guards 投影已删除；位宽关系改由命名谓词
> `P_SameWidth` / `P_WidthChanging` 承载。见
> [closure-i 记录](rulebase-td-skeleton/closure-i-bitcast-width-predicate-findings.md)。

## 权威树与锚点（F1）

- **权威事实来源树**：本仓库（PTOAS-5）的 git worktree
  `.work/upstream-port/workspaces/port-upgrade-recon`，
  分支 `feature/vmi-layout-solver-cost-rework`，**commit
  `30ade73a3aa6c4c0d5de8d43119dee4e7faf8f85`（短：30ade73a3）**。
  只有这棵树含 `lib/PTO/Transforms/VMI/`（手写 14 张 `.inc`）与
  `lib/PTO/Transforms/VMIToVPTO/`（发射实现）。**本设计稿与骨架就放在这棵树的同路径下。**
- **下游移植目标**：主仓 worktree（PTOAS-5 根，分支
  `feature/vmi-layout-decision-layers` @ `0ba851d9f`）尚无
  `lib/PTO/Transforms/VMI/`，只有一个 4444 行的单体
  `lib/PTO/Transforms/VMILayoutSupport.cpp`，其 cast 表内联在 `:450-636`，
  内容与本树不同（缺 `typeClass`/BF16F32/DenseFP8ToF32/F4E2M1x2ToBF16x2/
  IntegerToUnsigned，多若干 mask 行；见 §1.4）。**移植顺序**：规则库先落在本权威树
  并完成 P0/P1，之后随 `lib/PTO/Transforms/VMI/` 整目录一起移植回主仓。
- **单一事实源**：主仓不再保留本稿与骨架的第二份拷贝（只留一行指针），避免双源漂移。

### 锚点语法与 alias 表（F1）

锚点是**可执行**的，不是注释。每个锚点都必须能由
`--check-anchors --commit 30ade73a3` 判定，判定所需信息全部包含在锚点内。

**正式锚点语法（anchor manifest 的一行）**

~~~text
<alias>:<line>[-<endLine>][#<symbol>][@{<regex>}]
~~~

- `alias`：表 A 的文件/表别名，必须是表 A 的键。
- `line` / `endLine`：1-based 行号或闭区间。
- `#<symbol>`：锚点所在的具名定义（函数 / struct / 表数组）。**load-bearing 锚点必填。**
- `@{<regex>}`：该行内容必须匹配的 ECMAScript 正则。省略时默认期望内容为
  `symbol` 的签名行（函数/struct）或表数组起始行。
- 正文里的行内简写（`VMI.cpp:122`、`CastTables.inc:130`、`legal:155`、`P10:368`）
  是正式锚点的简写；每个简写都必须在 manifest 里有一条同 `alias:line` 的正式条目。

**表 A：alias -> 权威树内路径（相对 commit `30ade73a3` 生效）**

| alias | 路径 |
|---|---|
| `VMI.cpp` | lib/PTO/IR/VMI/VMI.cpp |
| `VMIOps.td` | include/PTO/IR/VMIOps.td |
| `CastTables.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc |
| `preferred` | CastTables.inc 的表数组 `kPreferredCastLayoutPatterns` |
| `preferredLS` | CastTables.inc 的表数组 `kPreferredLaneStrideNarrowCastLayoutPatterns` |
| `high` | CastTables.inc 的表数组 `kHighPriorityCastLayoutPatterns` |
| `legal` | CastTables.inc 的表数组 `kLegalCastLayoutPatterns` |
| `mask` | CastTables.inc 的 mask granularity 表（:204-248） |
| `interleave` | CastTables.inc 的 interleave 表（:250-274） |
| `Bitcast.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportBitcast.inc |
| `SpineTables.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportSpineTables.inc |
| `GroupBroadcastTables.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportGroupBroadcastTables.inc |
| `GroupCapabilities.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportGroupCapabilities.inc |
| `SolverQueries.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportSolverQueries.inc |
| `RelationQueries.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportRelationQueries.inc |
| `SolverCosts.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportSolverCosts.inc |
| `PatternDSL.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportPatternDSL.inc |
| `Tables.inc` | lib/PTO/Transforms/VMI/VMILayoutSupportTables.inc |
| `P6` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals6.cpp |
| `P7` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp |
| `P10` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals10.cpp |
| `LowerUnified` | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp |
| `Planner.cpp` | lib/PTO/Transforms/VMI/VMILayoutPlanner.cpp |
| `Propagation.cpp` | lib/PTO/Transforms/VMI/VMILayoutPropagation.cpp |
| `ConflictSolver.cpp` | lib/PTO/Transforms/VMI/VMILayoutConflictSolver.cpp |
| `VMICommon.td` | docs/designs/rulebase-td-skeleton/VMICommon.td |

**判定与报错（`--check-anchors`，任一失败即返回非 0）**

| 条件 | 报错 |
|---|---|
| alias 不在表 A | `anchor <id>: unknown alias '<alias>'` |
| 文件在该 commit 不存在 | `anchor <id>: file '<path>' not found at <sha>` |
| 行号超出文件范围 | `anchor <id>: line <n> outside <path> (1..<total>)` |
| `#symbol` 不存在 | `anchor <id>: symbol '<symbol>' not found in <path>` |
| 行不在 symbol 定义范围内 | `anchor <id>: line <n> outside symbol '<symbol>' (<start>..<end>)` |
| 行内容不匹配 `@{regex}` | `anchor <id>: content mismatch at <path>:<n>; expected /<regex>/, got '<line>'` |
| 行内简写无 manifest 条目 | `anchor <alias>:<line>: no manifest entry (run --freeze-anchors)` |

**load-bearing 锚点 manifest（节选：只列评审 F1/F2/F4 质疑过的 11 条，不是全量；P0 冻结；正式锚点 = `alias:line[-end]` + `symbol` + `regex`）**

| id | anchor | symbol | regex |
|---|---|---|---|
| A01 | `VMI.cpp:122-153` | getVMIPhysicalArity | `getVMIPhysicalArity` |
| A02 | `legal:155` | kLegalCastLayoutPatterns | `ls\(2\), c\(\)` |
| A03 | `legal:156` | kLegalCastLayoutPatterns | `d\(2\), d\(4\)` |
| A04 | `legal:159` | kLegalCastLayoutPatterns | `d\(2\), d\(4\)` |
| A05 | `high:129` | kHighPriorityCastLayoutPatterns | `ls\(2\), c\(\)` |
| A06 | `P6:1936` | OneToNVMISIToFPOpPattern | `unsupported sitofp source/result width relation` |
| A07 | `SolverQueries.inc:201` | getSameWidthCastLayoutFact | `matching source/result layouts` |
| A08 | `SolverQueries.inc:207` | getSameWidthCastLayoutFact | `matching computable physical arity` |
| A09 | `Bitcast.inc:141` | getBitcastLayoutFactsForLayout | `legal width-changing bitcast source layout relation` |
| A10 | `P10:1684` | OneToNVMIVUnzipOpPattern | `matchAndRewrite\(VMIVUnzipOp` |
| A11 | `P10:1732` | OneToNVMIVZipOpPattern | `struct OneToNVMIVZipOpPattern` |

**alias 域与简写解析（F1 闭合）**：manifest 只登记 canonical alias。正文行内简写里，
`CastTables.inc:NN` 先按表 A 解析到具体子表别名 `preferred/preferredLS/high/legal`（按该 NN 落在
哪个数组的行区间判定），再登记为 `high:NN`/`legal:NN` 等；`VMI.cpp`、`P6`、`P10`、`SolverQueries.inc`、
`Bitcast.inc` 是文件级别名，直接用。`--freeze-anchors` 必须为正文每条简写产出 canonical 条目，
否则 `--check-anchors` 报 `anchor <alias>:<line>: no manifest entry`。完整 manifest 由该命令扫描产出；
上表只是节选，不是全量。

`--freeze-anchors`（P0 一次性）扫描本稿所有行内简写，产出 manifest 骨架并强制人工补齐
`symbol`/`regex`；manifest 入库后，正文改动必须同步 manifest，否则门禁失败。F1 已把原来指向
`VMI.cpp:79-153` 等失效锚点重导为 `VMI.cpp:122-153`（见 §1.4），并修正了
`P10:1684`（实为 `OneToNVMIVUnzipOpPattern` 的 `matchAndRewrite`；vzip 在 `:1732`）。
锚点集在 P0 冻结；锚点失效即门禁失败。

> 调研/实测依据：
> - `~/ptmp/op_layout_survey/{REPORT.md, ops.json, layout_tables.json}`（126 op 分类、逐 op 签名表、G1-G7）
> - `~/ptmp/layout_register_inflation/SUMMARY.md`（arity/重数公式）
> - `~/ptmp/conversion_premium/REPORT.md`（转换到发射序列、单价、一致性统计）
> - `~/ptmp/lowered_eval/REPORT.md`（V7 混合式：count + 4*#vor + 2*#(vintlv+vdintlv)）
> - 评审：`~/ptmp/design_review/REVIEW.md`（F1-F20）
>
> 注：正文与附录 A 引用的"设计日志 §19.x"是**外部背景记录**，**不在权威树内**，
> **不参与 `--check-anchors`**；锚点集只含表 A 的权威树路径。若某条 §19.x 结论要作为
> 事实来源，必须先复制进权威树并在 manifest 注册。

---

## 0. 摘要（一页）

现状是**同一份 layout 事实被手写成 14 张 C++ 静态表/查询**，加上**两处手写发射分派**：
`lib/PTO/Transforms/VMI/VMILayoutSupport*.inc`（合法性/偏好/代价）与
`lib/PTO/Transforms/VMIToVPTO/*.cpp`（发射序列）。二者靠注释和人工对齐，
已经产生七类结构性缺口（G1-G7）。OP 层的调研也确认规则天然分两层：
**unified 到 legacy 的分派层**（Category A-D，含 G7）与
**legacy 布局/发射层**（solver 用的那一层）。

本设计把这两层收进**一份 TableGen 规则库**，由**一个生成器**派生三份产物：

| 产物 | 消费者 | 作用 |
|---|---|---|
| **Gen A** 合法性 + 代价表 | VMILayoutSupport / VMILayoutPlanner | solver 枚举候选、定价、选布局 |
| **Gen B** lowering 驱动（§4.2） | VMIToVPTO、VMILowerUnifiedToLegacy | P0 断言手写发射；P1 起由解释器按 TD 规则驱动发射 |
| **Gen C** 一致性测试（lit） | lit / vpto 回归 | 每条规则对应**冻结 golden IR**的期望序列；漂移即失败 |

**声明/过程边界（§8）**：TD 不只声明 layout 合法性，也声明**发射**（有序步骤 /
每步重数 / 吸收条件 / 代价属性）。循环骨架、掩码建立、地址运算、规范化、候选选择
与失败回退留在**共享过程库**，由 TD 数据驱动执行，**禁止每 op 手写发射**。因此 P1 的
验收是"迁移即删手写 pattern"（§7.5），并以 TD 驱动发射占比 / 残留手写 pattern 数
度量迁移完成度（§8.4）。

**本稿不宣称第一类的条数**（F2）。第一类规则集合由
`--check-coverage` 对 pinned 手写表做**正向覆盖**后产出；任何"共 N 条"的计数
都是该门禁的输出，不是设计输入。P1 只做**最小子集**：8 条 Layer 1 分派（文件共 13 行，另 5 条 P2）
+ 约 24 条 dense cast 主干（§7.4）。group-slot / GS / factor-4 特化 / spine / mask 粒度
显式标注留 P2/P3，对应手写行在 P1 不得删除（§6.3、§6.6）。

其中最关键的一条能力边界是
**f32 -> bf16 的 c() -> c() SAT 1:1**：当前实现只发 vcvt{part=EVEN} 时，
物理结果其实是 **ls(2)**，因此规则库把这条写成 c() -> ls(2)（推荐写法 A），
不再保留"c() -> c() + 补压实"的活备选；选项 B 移到骨架 README 作为被否方案（§6.1）。

---

## 1. 现状与问题

### 1.1 手写表分布（F1/F17 修正后的锚点）

| 文件 | 内容 | 行锚点 |
|---|---|---|
| VMILayoutSupportTables.inc | ensure_layout / mask / load/store / group / vselr / vexpdif / histogram | 1-525 |
| VMILayoutSupportCastTables.inc | preferred:61-104、preferredLS:106-114、high-priority:116-137、legal:139-202、mask granularity:204-248、interleave:250-274 | 61-274 |
| VMILayoutSupportBitcast.inc | 变宽 bitcast 单行表（表在 :27） | 27-154 |
| VMILayoutSupportSpineTables.inc | spine-scoped cast（preferred:46、legal:73） | 46-88 |
| VMILayoutSupportGroupBroadcastTables.inc | group broadcast 源/结果布局 | 22-71 |
| VMILayoutSupportGroupCapabilities.inc | group 能力 | 1-131 |
| VMILayoutSupportSolverQueries.inc | fork 的 solver 枚举/同宽 cast fact（getCastLayoutFacts:97、getSameWidthCastLayoutFact:183、fork 行:351-372） | 97-210, 351-372 |
| VMILayoutSupportRelationQueries.inc | 同布局 relation 的 per-op 特例（getSameLayoutRelationSupport:110） | 110-203 |
| VMILayoutSupportSolverCosts.inc | cast / mask granularity 自带搬移代价 | 73-178 |
| VMILayoutSupportPatternDSL.inc | 手写谓词/布局 DSL（P1 后逐步被生成取代） | 18-403 |
| VMILayoutSupportMaterialization.inc | materialize 工具（**不在本设计删除范围**） | 1-610 |
| VMILayoutSupportQueryHelpers.inc | 查询辅助（**不在本设计删除范围**） | 1-368 |
| VMILayoutSupportSpineScoped.inc | spine 作用域查询 | 1-89 |
| VMILayoutSupportVexpdifQueries.inc | vexpdif 特例查询 | 1-130 |

> F17：原稿只列 9 张表；实际 14 张 `.inc`（另加 PatternDSL/Materialization/QueryHelpers/
> SpineScoped/VexpdifQueries）。Materialization 与 QueryHelpers 是纯工具，明确**排除**
> 在生成范围外；其余按 §7.1 阶段图纳入或标注。

发射侧是另一份事实：
- VMIToVPTOPatternInternals10.cpp:22（extf）、:547（truncf）、:1596（`OneToNVMIVUnzipOpPattern`）、:1684（VUnzip 的 `matchAndRewrite`）、:1732（`OneToNVMIVZipOpPattern`）
- 说明：`P10:1684` 是 **VUnzip** 的 `matchAndRewrite`；**vzip 在 `P10:1732`**（上面行已修正）
- VMIToVPTOPatternInternals6.cpp:14（extsi/extui）、:645（trunci）、:1536（fptosi）、:1712（fptoui）、:1866（sitofp）、:2032（bitcast）
- VMILowerUnifiedToLegacy.cpp:14-66（Category A-D 总表注释）、:1166-1229（vcvt 分派 if 链）

### 1.2 两层结构

~~~text
Layer 1 (unified -> legacy)      Layer 2 (legacy layout/emit)
  vcvt / vload / vstore / ...      extf / truncf / load / store / vintlv / group_*
  Category A-D + G7                合法性 + 偏好 + 代价 + 发射序列
  输入 : unified op + 属性         输入 : legacy op + dtype + shape + 两侧 layout
  输出 : legacy op / 规范化属性    输出 : solver 候选 / VPTO 发射序列
~~~

- solver 在 **Layer 2** 工作；unified v* op 先经 -vmi-lower-unified-to-legacy 改名/分派，
  再进 layout assignment。
- 两层必须**共享同一份事实**：分派规则的 op 名引用 Layer 2 的规则记录；
  shape predicate、layout pattern、costAttr、emit step 都是同一套 TableGen 类。

### 1.3 缺口 G1-G7

| 缺口 | 一句话 | 章节 |
|---|---|---|
| G1 | 求解器表与 lowering 同源但两分支有历史差异（fork-only 行、被删行） | §5 |
| G2 | 同一 op 在不同 dtype/规模走不同 lowering 形态 | §5 |
| G3 | 需要特例、无法用统一模板表达（等宽 cast、per-op relation、flag） | §5 |
| G4 | isSameLayoutOp 与 transfer/relation 边界不重合（FPToUI、vmull） | §5 |
| G5 | 掩码两套表/两个 op（layout vs granularity） | §5 |
| G6 | ODS summary 与实现矛盾（vintlv/vdintlv 被写成 transparent） | §5 |
| G7 | 有 ODS 但无 VMIToVPTO 直连 pattern 的 op（pre-lowering unified） | §5 |

### 1.4 F1：权威树一致性

- 权威树：本 worktree，commit `30ade73a3`（见头部）。
- 主仓目标树：`lib/PTO/Transforms/VMILayoutSupport.cpp` 单文件，cast 表内联在
  `:450-636`；缺 `typeClass`/BF16F32/DenseFP8ToF32/F4E2M1x2ToBF16x2/IntegerToUnsigned
  等类，mask 粒度表多行。两棵树的 cast 表**内容不同**，因此：
  1. 本稿只对本权威树成立；主仓版本作废（已删除，只留指针）。
  2. 所有锚点已按 commit `30ade73a3` 重导（例如 `lib/PTO/IR/VMI/VMI.cpp`
     的 `getVMIPhysicalArity` 从原稿的 `:79-153` 修正为 `:122-153`；
     `VMILayoutSupportSolverCosts.inc` 从 `:24-178` 修正为 `:73-178`）。
  3. 门禁 `--check-anchors --commit <sha>` 按**头部"锚点语法与 alias 表"**校验
     （alias 解析 -> 文件/行存在 -> symbol 范围 -> 正则匹配），报错文案见该节表；
     `--commit` 必须等于头部 pin 的 sha；manifest 由 `--freeze-anchors` 冻结。
     本次同时修正 `P10:1684`（VUnzip；vzip 在 `:1732`）并删除权威树内不存在的
     design log 路径引用（§19.x 改标为外部背景，不参与门禁）。

---

## 2. 类层次（TableGen）

骨架见 [rulebase-td-skeleton](rulebase-td-skeleton/README.md)。
本节给出**规范性**的类与字段定义；§6 给出第一类实例。

### 2.0 文件分层（砍简 3：4 个 schema 文件合并为 1）

~~~text
VMICommon.td            合并原 VMICommon + VMIShapePredicates + VMIEmitTemplates
                        + VMICostAttrs：elementBits/shapePred/layoutPattern/
                        mult/emitStep/costAttr+evidence+costFormula/guard/
                        Layer2 VMIEmitRule/Layer1 VMIUnifiedDispatchRule
VMICastConvertRules.td  Layer 2 第一类规则（P1 子集 + 显式 P2/P3 占位行）
VMIUnifiedDispatch.td   Layer 1 unified->legacy 分派（带 priority）
~~~

**第一类不需要的机制**：VMIOpDag/VMIPort **已删除**（F13）。第一类没有一条规则用 dag；
emit step 的 `conn` 字符串 + 规则两侧 layout 已足够。端口/变参/mask 端口模型降级为
附录草图，不进入规范 schema。

### 2.1 shape predicate

现存 PatternDSL.inc:18-133 已经是手写版 DSL；TableGen 把它变成字段。
字段与现存 helper 一一对应，**不新增物理概念**：

| TableGen 字段 | 现值域 | 对应现存实现 |
|---|---|---|
| elementBits | {8,16,32,64} 或 packed class（fp8/hif8/f4E2M1x2/bf16x2） | ElementBitsPattern + CastTypeClass |
| elementCount | 具体 N/G 列表 或 any | ElementCountPattern（N<> / G<> / anyN） |
| chunkCount | {1,2,4} 或 any | PhysicalChunkCountPattern（chunk<>） |
| blockClass | compact / ratio(n,d) / fullPartMultiple(k) / any | GroupBlockPattern（gbCompact/gb/gbFull） |
| groupSize | S 或 0=any | getGroupSizeFromNumGroups |
| numGroups | G 或 0=any | gs() 的 num_groups |
| slots | K 或 0=any | gs() 的 slots |
| laneStride | s 或 any | ls()/gs(8,s)/dls() |
| addressAlignment | any / contiguous / blockAligned | GroupMemoryPattern |
| memClass（补充） | any / contiguous / block-aligned | memAny/memContiguous/memBlockAligned |
| maskGranularity（补充） | b8/b16/b32/any | MaskGranularityPattern |
| packedClass | Any/Float/Integer/IntegerToUnsigned/BF16F32/DenseFP8ToF32/F4E2M1x2ToBF16x2 | CastTypeClass（补入 §2.1 字段表，F15） |
| pmode（补充字段，F11） | ""/merge/... | per-op pmode（survey §5.2） |
| spineOnly（补充字段，F11） | 0/1 | SpineTables/SpineScoped |
| sameLayoutWhenSameWidth（补充字段，F11） | 0/1 | Planner.cpp:1302-1339 的等宽判定 |

```tablegen
// 摘自 docs/designs/rulebase-td-skeleton/VMICommon.td（示意）
class VMIElementBitsPred<list<int> b> { list<int> bits = b; }
def EB_8        : VMIElementBitsPred<[8]>;
def EB_16_32    : VMIElementBitsPred<[16, 32]>;
def EB_ANY      : VMIElementBitsPred<[]>;

class VMIShapePred<
    VMIElementBitsPred elementBits_ = EB_ANY,
    list<int> elementCounts = [],        // [] = any
    list<int> chunkCounts = [],          // [] = any
    string blockClass = "any",
    int groupSize = 0,                   // 0 = any
    int numGroups = 0,                   // 0 = any
    int slots = 0,                       // 0 = any
    int laneStride = 1,
    string memClass = "any",
    string addressAlignment = "any",
    string maskGranularity = "any",
    VMIPackedClass packedClass = PC_Any,
    string pmode = "",
    bit spineOnly = 0,
    bit sameLayoutWhenSameWidth = 0> {
  /* ... fields above ... */
}
```

**形状谓词的匹配语义**与现存 matches*Pattern 一致：
空 list = any；非空 list = 集合成员；laneStride 对 group-slots 表示 carrier 内步进，
对 dense 表示 logical lane 的物理间距。

### 2.2 layout pattern（两侧，参数化 ls<n>/d<n>/gs<g,slots>）

```tablegen
class VMILayoutPattern<string kind_, int factor_ = 1, int slots_ = 0,
                       int laneStride_ = 1, string numGroupsFrom = "shape"> {
  string kind = kind_;
  int factor = factor_;
  int slots = slots_;
  int laneStride = laneStride_;
  string numGroups = numGroupsFrom;    // "shape" = 由查询时 anchor 提供
}
class C                : VMILayoutPattern<"contiguous">;
class LS<int s>        : VMILayoutPattern<"lane_stride", 1, 0, s>;
class D<int f>         : VMILayoutPattern<"deinterleaved", f>;
class DLS<int f,int s> : VMILayoutPattern<"deinterleaved", f, 0, s>;
class BD<int f>        : VMILayoutPattern<"block_deinterleaved", f>;
class GS<int g,int K,int s=1>: VMILayoutPattern<"group_slots", 1, K, s>;
class GSFit<int s>     : VMILayoutPattern<"single_carrier_group_slots", 1, 0, s>;

// F4：通配/同布局变量。Gen A 对 anchor 的每个具体布局 L 展开：
//   srcLayout = AnyLayout, dstLayout = SameAsSrc  =>  候选 (L, L)
class AnyLayout        : VMILayoutPattern<"any">;       // 匹配任意 anchor 布局 L
class SameAsSrc        : VMILayoutPattern<"same_as_src">; // dst := src（等式约束）
```

参数化 spelling 与现存 helper 完全同名：ls(2)、d(2)、dls(4,2)、bd(2)、gs(8)、gs(8,2)、gsFit()。
**两侧**指每条规则都写 srcLayout 与 dstLayout 两个 pattern。identity / same-layout 规则
（R_FPI_SAMEWIDTH、R_SI_32_32、R_BC_EQWIDTH、R_SWC_IDENTITY）必须用
`srcLayout = AnyLayout; dstLayout = SameAsSrc;`，不得落成默认 C -> C（F4）。

### 2.3 emit template：有序步骤 + 每步重数 + 免费标记

emit template 是一张**有序**步骤表；每条步骤带自己的重数表达式与免费标记。

```tablegen
class VMIEmitStep<string op_,      // "pto.vcvt" / "pto.vor" / "pto.vintlv" / ...
                  dag mult_,       // 见 §2.4
                  bit free_,       // 1 = 不占向量执行槽（折进访存/重解释）
                  string cost_,    // VMICostAttr 的 def 名（单一来源，F7/砍简）
                  string kind_,    // "cvt" / "merge" / "interleave" / "pack"
                                   // / "unpack" / "bitcast" / "store" / "mask"
                  string part = "",// vcvt 的 part 选择子（EVEN/ODD/P0..）
                  string conn = "") { // operand/result 连接（取代 dag，F13）
  string op = op_;
  dag mult = mult_;
  bit free = free_;
  string costAttr = cost_;   // 规则级不再有 costAttr（砍简 3）
  string kind = kind_;
  string part = part;
  string conn = conn;
}
```

发射模板是**声明数据**：循环展开、掩码/地址物化与规范化由 §8 的共享解释器完成，
规则本身不携带过程代码。

**免费标记**来自 §19.178：vbitcast/vzunpack/vsunpack/vlds-dist/vsts-dist/pset/addi 免费。
免费步骤仍然出现在模板里（Gen B 要发射它，Gen C 要 CHECK 它），但代价折叠按 §4.1 的公式计。

**N2（以事实为准）**：`pto.vpack` **不在**上述免费清单，且 §19.178 实测 `CostVpack`
oneTime=7，因此骨架 `E_Pack.free = 0`（原稿误写 1）。若写 free=1，`cost_base` 会把
packing 指令记 0，而 `cost_chain` 的 gamma 又恰为 0，两者叠加会把 packing 代价完全抹平。
`CostVpack` 的 7 只作 §6.4 的实测证据，不参与求和（§4.1）。

### 2.4 multiplicity expr

用 TableGen 内建 dag 表达 AST。叶子/算子覆盖 §5.4 的原语需求：

```tablegen
class MultLeaf<string kind_> { string kind = kind_; }
def MPerPart  : MultLeaf<"PerPart">;
def MPerChunk : MultLeaf<"PerChunk">;
def MPerIter  : MultLeaf<"PerIter">;
def MOne      : MultLeaf<"One">;
def MAritySrc : MultLeaf<"AritySrc">;
class MConst<int v> : MultLeaf<"Const"> { int value = v; }   // F9：数值常量
def MConst2 : MConst<2>;   def MConst4 : MConst<4>;           // 具名 def，才能作 dag 叶子
class MSumOverParts : MultOp<"SumOverParts">;                 // F9：对 parts 求和

class MultOp<string kind_> { string kind = kind_; }
def MAdd : MultOp<"Add">;  def MMul : MultOp<"Mul">;  def MMax : MultOp<"Max">;
def MCeil : MultOp<"Ceil">; def MLog2 : MultOp<"Log2">;
```

- **显式重数契约（F9，P1 前关口）**：`cost_base` 与 Gen B 的重数都来自**各 step
  `mult` 之和** `Σ_{s∈R.emit} eval(s.mult)`（C->D2/D4 的 2/4 条 per-part vcvt 各自
  `MPerPart`，求和即得 `2*p`/`4*p`，无需局部实例）。规则若写 `dag emitCount`，必须是
  该和的**完整表达式**（如 `(MMul MPerPart, MConst2)`），生成器**不得**按 chunk 数隐式
  缩放，并断言 `eval(R.emitCount) == Σ_s eval(s.mult)`。骨架关账（F9 残余）：63 条规则中
  **全部 27 条多步规则（|emit| ≥ 2）显式写 `emitCount`**（含 3 步 `Even+Odd+Vor` 的
  `(MAdd (MMul MPerPart, MConst2), MOne)`、`Vintlv+Bitcast` 的 `(MConst2)`）；单步规则的
  **豁免** = 缺省 `emitCount := 该唯一 step.mult`（=`Σ`），断言仍成立，生成器对多步缺失报错。
- **`emitCount` 与 `cost_base` 的组合语义（F9 残余收口，以事实为准）**：`cost_base`
  **不消费** `rule.emitCount`，只对每条 step 求 `base(s)*eval(s.mult)`（§4.1）。
  理由可判定：`base(s)` 与 `cost_chain` 都按**该 step 自己的** `free`/`kind` 取值，
  一个规则级总数无法在 free/kind 不同的 step 间分摊；若让 `cost_base` 消费规则级总数，
  就会与 `cost_chain` 的 per-kind 统计产生无法定义的双重计数。故单一事实源是
  **per-step `mult`**；`rule.emitCount` 降级为 **Gen B 的循环上界 + Gen C 的断言**：
  生成器必须断言 `eval(R.emitCount) == Σ_{s∈R.emit} eval(s.mult)`（单步规则缺省
  `emitCount = step.mult`，断言同样成立；多步规则未设置即生成器报错）。
- 重数在 Gen A/Gen B 里通过 shape 绑定求值（N/G/F/s/L/K），求值器是**纯函数**，与
  `lib/PTO/IR/VMI/VMI.cpp:122-153` 的 getVMIPhysicalArity 共用公式：

~~~text
arity_dense(N,bits,F,s) = sum_{p<F} ceil( ((M_p-1)*s + 1) / L ),  L = 2048/bits
arity_group(G,K)        = ceil(G/K)
~~~

### 2.5 端口模型不在第一类（F13）

原 `VMIOpDag/VMIPort` 已删除。真实 ODS 里 carry 是 mask 结果、channel_split/merge 与
vload/vstore 是 Variadic、vexpdif 是 3-in，用固定 `list<VMIPort>` 表达会出错
（原 §2.5 的 Dag2to2 把 vaddc 的 carry 写成第二个 vreg）。第一类（cast/convert）全部
是 1-in/1-out，`conn` 字符串足够；端口/变参/mask 端口留作后续类的草图，不进入本设计规范。

### 2.6 cost attribute / evidence / intrinsic formula（F8）

```tablegen
class VMIEvidence<string protocol_, string artifact_, string version_,
                  string date_> { /* 同前 */ }
class VMICostAttr<string name_, int oneTime_, int perOcc_, string unit_,
                  string linearity_, VMIEvidence ev_) { /* 同前 */ }

// F8：intrinsic 搬移代价是"生成函数引用 + 绑定环境"，不是一个自由字段。
class VMICostFormula<string id_, string kind_, list<string> requiredBindings_> {
  string id = id_;
  string kind = kind_;                 // "none" / "group_slot_widen" / "mask_granularity"
  list<string> requiredBindings = requiredBindings_;
}
def F_None            : VMICostFormula<"none", "none", []>;
def F_GroupSlotWiden  : VMICostFormula<"group_slot_widen", "group_slot_widen",
                                       ["sourceArity","widthRatio","numGroups"]>;
def F_MaskGranularity : VMICostFormula<"mask_granularity", "mask_granularity",
                                       ["maskGranularity","sourceArity"]>;

def Ev19_178 : VMIEvidence<"static-expand-N1-N8-instr_log.vf_execute_time",
                           "core0.veccore0.instr_log.dump", "19.178", "2026-10">;
def EvV7 : VMIEvidence<"lowered-IR-DAG-eval-hybrid",
                       "~/ptmp/lowered_eval/REPORT.md", "V7", "2026-10">;
```

- 原 `rule.evidence` **自由字符串已删除**（砍简 4）；规则改用
  `list<VMIEvidence> evidence` 引用上述 def（版本 + artifact），可机检（F11/F19）。
- 原 `rule.costAttr` **已删除**（砍简 3）；规则级代价只由 §4.1 的
  `base + cost_chain + intrinsicCost + preferencePenalty` 决定。每步 `costAttr` 只作
  §19.178 的**证据**，不参与求和（F7）。链附加费系数另有单一定义
  `ChainSurchargeV7 : VMIChainSurcharge<4,2,0,0,EvV7>`（VMICommon.td）。
- 原公式里的 `R.intrinsicRearrangementCost` 改为 typed `R.intrinsicCost`
  （`VMICostFormula` 引用），`R.preferencePenalty` 保留为 int 字段（默认 0）。

### 2.7 guard / verifier

```tablegen
class VMIGuard<string name_, string expr_, string reason_> {
  string name = name_;
  string expr = expr_;      // 谓词；P1 前替换为 typed VMIPredicate 引用（F11）
  string reason = reason_;
}
def G_SameWidth     : VMIGuard<"same_width", "srcBits == dstBits", "">;
def G_WidthChanging : VMIGuard<"width_changing", "srcBits != dstBits", "">;

// F3：一条**可机检**的禁止关系。Gen C 按 srcBits/dstBits/counts/shape/
// srcLayout/dstLayout/relation 精确构造必被拒的输入，并断言 expectedDiagnostic；
// Gen A 据此从候选集中移除被禁的 (src,dst)。
class VMIProhibition<list<int> srcBits_, list<int> dstBits_,
                     list<int> srcCounts_, list<int> dstCounts_,
                     VMIShapePred shape_, VMILayoutPattern srcLayout_,
                     VMILayoutPattern dstLayout_, VMILayoutRelation relation_,
                     string expectedDiagnostic_> { ... }
class VMILayoutRelation<string kind_> { string kind = kind_; }
def LR_Any      : VMILayoutRelation<"any">;      // probe layouts taken as written
def LR_Distinct : VMILayoutRelation<"distinct">; // require src != dst
def LR_Equal    : VMILayoutRelation<"equal">;    // require src == dst
```

规则可挂多个 guard；Gen A 在枚举候选时先求 guard，Gen B 在发射前再断言一次。
`ruleKind = "illegal"` 的规则必须带 **>=1 条 `prohibitions`**，其 `expectedDiagnostic`
**逐字等于实现里的诊断串**（不由规则作者改写）；Gen C 只按 prohibition 构造负输入。
`G_SameWidth` 挂全部四条 identity 规则；`G_WidthChanging` 挂 `R_BC_WIDENING_C`
（F4/N1，见 §3.2 的候选顺序）。
`pmode/spineOnly/sameLayoutWhenSameWidth` 已升为 §2.1 的 typed 字段（F11）；
`VMIGuard.expr` 的自由字符串文法连同 `legacyOp` 管道串是 **P1 前必须收口**的项
（F11，见 §9）。

### 2.8 顶层规则记录

```tablegen
class VMIEmitRule {
  string op = "";                 // legacy op 名（Layer 2 主键）
  string unified = "";            // 可选：unified spelling（Layer 1 引用）
  int priority = 0;               // 越大越先；同 op 内排序
  string variant = "";            // default / high / preferred / spine

  // F2/N9：本规则开始生效的 phase（P1/P2/P3）。**manifest 行的 phase 是派生值，
  // 不单独存储**：phase(row) = min { p : Exp(row) 被 { R : R.phase <= p } 并集覆盖 }。
  // 一条规则可以引用更早 phase 的行（不算冲突）。illegal 规则填其负门禁所属 phase。
  string phase = "P1";

  VMIShapePred shape = AnyShape;
  // P8-R4：可执行 Layer-2 候选键的 packed 类（VMIRuleDecl.packed）。它不能由
  // srcBits/dstBits 导出（extf 16->32 在 f16->f32 是 Float、bf16->f32 是 BF16F32，
  // 两条规则共用同一个 shape），故由规则显式声明；PC_Any = 继承 shape.packedClass。
  VMIPackedClass rulePackedClass = PC_Any;
  VMILayoutPattern srcLayout = C;
  VMILayoutPattern dstLayout = C; // 可为 SameAsSrc（F4）
  list<VMIEmitStep> emit = [];    // 有序
  list<VMIGuard> guards = [];
  bit absorbsLayout = 1;          // P1 前改为消费者谓词，见 §2.6/F10
  string physicalDstLayout = "";  // 非空 = 声明布局与物理布局不同（见 §6.1）
  string consumerContract = "";   // 消费契约（如 "pk_b32"）
  bit solverVisible = 1;          // 0 = 只给 lowering / 只作负测试

  // F3：负规则/禁止关系可机检
  string ruleKind = "legal";      // legal | illegal | identity | alternative
  string rejectReason = "";       // illegal 时必填（人类可读）
  list<VMIProhibition> prohibitions = []; // illegal 必带 >=1；probe + 实现诊断串
  string alternativeOf = "";      // F16：互斥备选指向被选规则；空 = 主规则

  // F8：代价拼接
  VMICostFormula intrinsicCost = F_None;
  int preferencePenalty = 0;

  list<VMIEvidence> evidence = [];// 砍简 4：VMIEvidence def 引用，不再是自由串

  // N1：宽度对。位置配对：srcBits[i] 配 dstBits[i]。
  //   []/[]   = 关系型（配 G_SameWidth / G_WidthChanging）
  //   [b]/[b] = 单个显式对
  //   等长 n>1 = 多对（如 R_FPI_NARROW_2X）
  // 非空且长度不匹配 = 非法，生成器拒绝。宽度对进入候选 match-key（§3.2）。
  list<int> srcBits = [];
  list<int> dstBits = [];

  // F4/N6：候选秩，TD 字段。RankOf 是**规范性映射**（TD def RankOf_*）：
  //   RankOf(identity)=0 < RankOf(legal)=1 = RankOf(illegal)=1 < RankOf(alternative)=2。
  // illegal 不进入候选集，但秩仍有定义（1），故断言是全函数、对负规则也可判：
  //   assert R.rank == RankOf(R.ruleKind).rank，对全部 63 条规则成立（含 3 条 illegal）。
  int rank = 1;

  // F2：行级覆盖源，表 A `alias:line[-end]` 锚点；反向覆盖由它计算（§6.6），
  // evidence 只作 provenance（文件级、不能定位到行）。
  list<string> handRows = [];

  string sameLayoutRole = "selfTransform"; // transparent|native|restricted|selfTransform|opaque
  string directKind = "";
  dag emitCount = ?;              // F9：Gen B 循环上界 + Gen C 断言，不进 cost（§2.4/§4.1）
  string odContractNote = "";
}
```

**规则实例写法**（可读性优先，避免超长位置参数）：

```tablegen
def R_XF_16_32_LS2_C : VMIEmitRule {
  let op = "pto.vmi.extf";
  let unified = "pto.vmi.vcvt";
  let variant = "high";
  let priority = 90;
  let shape = ShCastChunk1;        // chunk<1>（high:130，N8）
  let srcLayout = LS<2>;
  let dstLayout = C;
  let srcBits = [16];              // N1：逐规则填全宽度对
  let dstBits = [32];
  let rank = 1;                    // F4/N6：identity(0) < legal(1) < alternative(2)
  let emit = [E_CvtEven];
  let evidence = [EvCastTables, EvP10]; // 砍简 4：文件级 provenance（def 见 VMICommon.td）
  let handRows = ["high:130"];          // F2：行级覆盖源（表 A alias:line[-end]）
}
def R_FPI_SAMEWIDTH : VMIEmitRule {
  let op = "pto.vmi.fptosi";
  let sameLayoutRole = "transparent";
  let shape = ShCastAny;
  let srcLayout = AnyLayout;      // F4
  let dstLayout = SameAsSrc;      // F4
  let srcBits = [32];             // N1
  let dstBits = [32];
  let rank = 0;                   // identity 秩（N6）
  let emit = [E_CvtNoPart];
  let ruleKind = "identity";
  let guards = [G_SameWidth];
  let evidence = [EvP6];
  let handRows = ["SolverQueries.inc:183", "P6:1262-1288"];
}

> **N1/F2/F4 新增字段（骨架 VMICommon.td 同名）**
> - `srcBits`/`dstBits`（`list<int>`）：位置配对，空=关系型；非空长度不匹配即生成器报错。
> - `rank`（`int`）：候选秩，生成器断言 `rank == RankOf(ruleKind)`。
> - `handRows`（`list<string>`）：行级覆盖源，`--check-coverage` 的反向映射输入（§6.6）。
> - 原 `evidence` 保持文件级 provenance，不进覆盖映射（N5：示例不再引用不存在的
>   `EvCastTables130`/`EvP10_368`/`EvP6_1262`，改用真实 def `EvCastTables`/`EvP10`/`EvP6`）。
> - **P8-R4** `rulePackedClass`（`VMIPackedClass`）：可执行 `VMIRuleDecl.packed` 键的规则级
>   来源；`PC_Any` 继承 `shape.packedClass`。发射器 key 与 Gen A 的 candidate
>   predicate 共用 shape 时，规则必须显式覆盖该类，详见
>   [rulebase-td-skeleton/P8-R4-td-rule-source-pilot.md](rulebase-td-skeleton/P8-R4-td-rule-source-pilot.md)。
```

---

## 3. 两层规则

### 3.1 Layer 1：unified -> legacy 分派层（F12）

```tablegen
class VMIUnifiedDispatchRule {
  string unified = "";        // "pto.vmi.vcvt"
  int priority = 0;           // F12：越大越先；生成器按此排序
  string guard = "";          // dist_mode/group/pmode/saturate/...（P1 前 typed）
  list<string> legacyOp = []; // F11/F12：list，不再是 "a|b" 管道串
  string renameAttr = "";     // 需要落下的规范化属性
  string category = "";       // A/B/C1..C9/D
  string rule = "";           // 可选：强制指向某条 Layer 2 规则
  string reason = "";
}
```

分派必须**恰好命中一条**（`--check-dispatch`，F12）：对一批 (src,dst,unified) 探针断言
唯一命中。骨架 `VMIUnifiedDispatch.td` 共 **13** 行（F12 计数修正）：P1 scope 是下表 **8** 条，
其余 5 条（D_VCI、D_VSEL、D_VBRC、D_VSSTB、D_VLOAD_UNPACK）标 `phase="P2"`，不在 P1 迁移
范围。8 是 P1 scope，13 是文件总行数，两者不再混用。P1 的 8 条及 priority：

| RuleID | unified | guard | priority | legacyOp |
|---|---|---|---|---|
| D_VCVT_BITCAST_EQ | vcvt | 等宽 | 10 | bitcast |
| D_VCVT_FP_EXT | vcvt | is_float && src<dst | 30 | extf |
| D_VCVT_FP_TRUNC | vcvt | is_float && **src>dst**（修 16->8，F12） | 30 | truncf |
| D_VCVT_INT_EXT | vcvt | is_int && src<dst | 40 | extsi,extui |
| D_VCVT_INT_TRUNC | vcvt | is_int && src>dst | 40 | trunci |
| D_VCVT_FPI | vcvt | is_float(src) && is_int(dst) | 50 | fptosi,fptoui |
| D_VCVT_ITF | vcvt | is_int(src) && is_float(dst) | 50 | sitofp |
| D_VINTERPRET | vinterpret_cast | true | 60 | bitcast |

- **guard 重叠与 priority（F12 判据统一）**：唯一性 = “满足匹配的规则里
  `priority` 最大者唯一”；同一 `priority` 有两条匹配即失败。因此允许 guard 语义重叠，
  只要 priority 能打破并列（旧 tests/README 的 “overlapping guards fail” 作废）。
- **32->32 vcvt**（f32->si32）：同时满足 D_VCVT_FPI 与 D_VCVT_BITCAST_EQ；
  priority 50 > 10，FPI 唯一胜出。
- **fp 16->8**（修前 D_VCVT_FP_TRUNC guard 写死 src==32 会漏）：guard 改为
  `is_float(src) && is_float(dst) && src>dst`。
- `legacyOp` 是 list；Category A-D 与 G7 全部落在这层；Layer 2 不认识 unified 名。

### 3.2 Layer 2：legacy 布局/发射层

即 §2.8 的 VMIEmitRule。solver 只读 Gen A（合法性 + 代价 + 偏好/优先级），
lowering 只读 Gen B（同一 priority 顺序 → 解释器驱动入口）。**发射模板本身不参与 legality**，
但参与 Gen C、Gen B 断言（P0）与 Gen B 驱动发射（P1）。

**候选 match-key（normative，N1/F4）**：一条候选由
`K(R) = (op, srcBits, dstBits, shape, srcLayout, dstLayout)` 唯一标识。`K` 必须含
`srcBits/dstBits`，否则同 op 同 shape 同布局对的变宽规则互相不可分（核验列出的 15 组
match-key 冲突即由此而来）。对每个探针，候选先按 **`rank` 字段**升序
（**identity = 0 < legal = 1 < alternative = 2**），再按 `priority` 降序；故
**identity 规则优先于 widening/narrowing 规则**：等宽输入必须先被 identity 规则接住，
不得被更高 priority 的变宽规则抢走（这正是 R_BC_EQWIDTH 被 R_BC_WIDENING_C 覆盖的根因）。
`rank` 是 TD 字段而非生成器约定（F4/N6）；生成器断言 `rank == RankOf(ruleKind)`。
四条 identity 规则另挂 `G_SameWidth` 只匹配等宽；`R_BC_WIDENING_C` 挂 `G_WidthChanging`
只匹配变宽，两层保险。

`--check-candidates`（失败即拒，F4）：
1. **静态唯一性**：候选集合（`ruleKind ∈ {legal, identity}` 且 `solverVisible=1`）中，
   同 `(K(R), rank, priority)` 不得多于一条，违反即非 0 退出。骨架已按 N1 把 15 组
   同键冲突拆开（机械复核：候选 60 条，重复键 0 组）。
2. **探针唯一性（F4 闭合）**：探针是一个具体 cell
   `p = (op, packedClass, srcBits, dstBits, shape, srcLayout, dstLayout)`，论域见 §6.6。
   - **必须显式含 dst**：layout 绑定为 `srcLayout = L_src`；若候选写 `SameAsSrc` 则
     `dstLayout := L_src`，否则 `dstLayout` 取探针给定的 `L_dst`；`AnyLayout` 匹配任意 `L_src`。
   - **shape 绑定**：把 §2.1 每个字段取成一个具体值（有限域，见 §6.6）；规则按字段集合
     成员关系匹配（空 list / 0 / "any" = 全集）。探针的 shape 固定后才谈“命中”。
   - **胜出序**：对满足 `p ∈ Exp(R)` 且 `ruleKind != alternative` 的规则按
     `(rank 升序, priority 降序, RuleId 字典序)` 排序取首条；若首条与次条在
     `(rank, priority)` 并列，判失败。即判据是“极值唯一”，不是“命中条数为 1”。
   - **同键比较**：静态唯一性键 `Kc = (op, packedClass, srcBits, dstBits,
     canonical(shape), canonical(srcLayout), canonical(dstLayout))`；冲突当且仅当
     `Kc` 相等且 `rank` 相等且 `priority` 相等（第 1 条）。
   Layer 1 的 `--check-dispatch` 用同一“极值唯一”口径（按 `priority` 降序）。

### 3.3 两层如何共享同一份事实

| 事实 | 共享方式 |
|---|---|
| shape predicate | 同一 VMIShapePred 记录；Layer 1 的分派 guard 复用同一字段名 |
| layout pattern | 同一 VMILayoutPattern；分派规则的 legacyOp 指向 Layer 2 规则，不重复 layout |
| cost / 发射 | 只有 Layer 2 持有；Layer 1 通过 rule 引用间接使用 |
| 版本/取证 | 同一 VMIEvidence；分派规则不单独记版本，跟随其引用的 Layer 2 规则 |
| 关系 guard | 同一 VMIGuard，Layer 1（属性和排除）与 Layer 2（物理关系）共用 |

**单向依赖**：Layer 1 -> Layer 2 只允许引用，不允许反向。生成器在编译期检查
"每个 D_* 的 legacyOp 或 rule 都存在，否则报错"。

---

## 4. 生成物清单与消费者接口

生成器（规划名 tools/vmi-rulegen，本设计不实现）读入
docs/designs/rulebase-td-skeleton/*.td，用 MLIR 的 TableGen 后端（或独立的后端）
向三个方向发射。所有产物**当前未接入 CMake**。

```text
schema_version = "1.0"     # F19：schema 版本，随字段/语义不兼容改动递增
```

### 4.1 生成 A：solver 合法性 + 代价表

产物：build/.../VMIRuleSolver.gen.inc（文本 include 单元，被 VMILayoutSupport.cpp 包含）。
现有查询函数**签名不变**；Gen A 另发一个**新增**的候选枚举接口 `enumerateCandidates`
（见下方 NotPriceable 落点），solver 在 P1 迁到该接口。

**通用代价折叠（单一来源，F7/F8）** —— 只保留 **base + 链附加费**（V7 式）参与求和：

~~~text
base(s)       = 0 if s.free == 1 else 1          // V7 count：一条动态指令记 1
dyn(s)        = eval(s.mult, bindings)           // §2.4；显式，无隐式缩放
cost_base(R)  = SUM_{s in R.emit} base(s) * dyn(s)
dynKind(R,k)  = SUM_{s in R.emit, s.kind == k} dyn(s)
cost_chain(R) = alpha * dynKind(R,"merge") + beta * dynKind(R,"interleave")
              + gamma * dynKind(R,"pack")  + delta * dynKind(R,"store")
cost(R) = cost_base(R) + cost_chain(R) + evalFormula(R.intrinsicCost, bindings)
        + R.preferencePenalty
~~~

- **base 的定义**：`base = 1`（cycle 当量）/ 每条**动态**、**非免费** emit 指令；
  free=1 的步骤记 0。这就是 V7 的 `count`：
  `cost = count + 4*#vor + 2*#(vintlv+vdintlv)`。
- **`cost_base` 不消费 `R.emitCount`（F9 残余收口，以事实为准）**：求和只走每条 step 的
  `mult`（`dyn(s)=eval(s.mult)`），因为 `base(s)` 与 `cost_chain` 都按该 step 自己的
  `free`/`kind` 取值，规则级总数无法在异质 step 间分摊；`R.emitCount` 只由 Gen B 作
  循环上界、由 Gen C 断言 `eval(R.emitCount) == Σ_s eval(s.mult)`，不进 cost（§2.4）。
- **stepCost 降级为 evidence**：`VMIEmitStep.costAttr`（§19.178 的 oneTime/perOcc 实测
  单价）**只作证据记录，不参与求和**；不得再写 `cost_emit = SUM stepCost`。这消除了
  cost_emit 与 cost_chain 对同一因子（vor/interleave）的双重计数（F7/F8）。
- **系数单一来源**：alpha=4 / beta=2 / gamma=0 / delta=0 **只**写在 TD def
  `ChainSurchargeV7`（VMICommon.td）；生成器从 TD 读取，**不再**在 generator config
  里重复（旧稿的"doc + yaml + 死 def"三处来源作废）。改系数就新建 evidence 版本并重跑 Gen C。
- `evalFormula` 是纯函数：
  - `F_GroupSlotWiden` = sourceArity * log2(widthRatio)（SolverCosts.inc:73-117）；
    requiredBindings = {sourceArity, widthRatio, numGroups}（骨架已补 numGroups）。
  - `F_MaskGranularity` = 逐 carrier 步进（SolverCosts.inc:124-178）。

**部分赋值 / DP 消费契约（F8）**：cost 的每一项都有最小绑定集；solver 只能在绑定满足
时定价，否则该候选进入 pending，不得用 0 代替：

| 项 | 必需绑定 | 何时可用 |
|---|---|---|
| `cost_base` MPerPart | F（源物理 part 数）、anchor 布局 | anchor 布局绑定后 |
| `cost_base` MPerChunk | N/G、blockElems | N/G 绑定后 |
| `cost_base` MPerIter | 循环迭代数（动态） | 仅 Gen B/Gen C；Gen A 标 NotPriceable |
| `F_GroupSlotWiden` | sourceArity、widthRatio、**numGroups**（anchor 提供） | anchor 布局+N 绑定后 |
| `F_MaskGranularity` | maskGranularity、sourceArity | mask 查询绑定后 |
| `cost_chain` | R.emit 的步骤 kinds + mult | 规则选定且 mult 可求值后 |

**NotPriceable 的落点与语义（F8）**：Gen A 发一个**新增**接口（现有函数签名不变）：

~~~text
enum class VMICostState { Priced, NotPriceable };
struct VMIRuleCandidate {
  StringRef ruleId;
  VMIRuleBindings bindings;
  VMICostState state;
  int64_t cost;                      // 仅 state == Priced 时有效
  SmallVector<StringRef> missing;    // 仅 NotPriceable 时有效，取自 requiredBindings
};
SmallVector<VMIRuleCandidate> enumerateCandidates(op, anchorLayout, boundShape);
~~~

`NotPriceable` = 规则已匹配但缺 `missing` 里的绑定，**不是 0 代价**；solver 把它挂起
（pending），先用可定价候选扩展，绑定补齐后再比较。solver 在未绑定 numGroups 时不比较
含 `F_GroupSlotWiden` 的候选。

**solver 可见性**：solverVisible=0 的规则（负规则、G7 的 pre-lowering op）只进
Gen B/Gen C，不进 Gen A。

### 4.2 生成 B：lowering 驱动（P0 assert 模式 → P1 drive 模式）

产物：VMIRuleLoweringDispatch.gen.inc（同一份生成物，两种模式）。

**P0 — assert 模式（影子）**：保留现有手写 if 链（行为风险最低），生成器只发
**断言表** `VMI_RULE_ASSERT(RuleId, StepIndex, Op, Mult)`；每个迁移 op 在 emitter
入口调用 `CHECK_RULE(RuleId)`，每步断言步骤序号。断言必须覆盖**步骤总数与连续性**：
`VMI_RULE_STEP_COUNT(RuleId, N)` 且 index 覆盖 0..N-1；在 CI 的 **assertions 构建**
上运行（F6，P1 前）。

**P1 起 — drive 模式（normative）**：Gen B 不再只是断言，而是**驱动发射**。生成器
为每条规则生成"调用共享解释器"的入口，不为每个 op 展开 C++ 发射代码：

~~~text
lowerRule_<RuleId>(state, anchor) =
    Interp::run(ruleTable[RuleId], state, anchor, procedureLib)
~~~

解释器按 §8 执行：绑定 shape → 求值 `emit`/`mult` → 展开循环/掩码/地址 → 规范化 →
候选回退（§8.3）。手写发射路径在同一 commit 删除（§7.5 验收项 1）。

**切换规则**：规则按 `phase` 字段逐 op 切换；一个 op 从 assert 切到 drive，当且仅当
该 phase 启动且其手写发射路径在同 commit 删除。未迁移 op 仍走 assert 模式；已迁移 op
的 assert 入口由双轨检查禁止（§7.5 验收项 4）。

**同一事实源**：assert 表与 drive 入口都由同一份 `VMIEmitRule.emit/mult/guards` 派生；
解释器直接读生成记录，不复制字段；`--check-drift` 对两种模式产物都做逐字节 diff；
行为正确性由独立的 golden IR（§4.3/F5）判定，而非自证。Layer 1 的 rename/skip 同样
发一张表，替代 `VMILowerUnifiedToLegacy.cpp:1166-1229` 的 if 链。

### 4.3 生成 C：一致性测试（独立 oracle，F5）

产物：

1. **golden oracle（F5）**：P0 一次性冻结**当前手写 emitter 的实际输出**为
   `test/lit/vmi_new/rulebase/golden/<RuleId>.pto`（含 CHECK 序列与运行时/IR 期望）。
   入库后作为**独立 oracle**。Gen C 的期望序列**从 golden 读取**，不从 `R.emit` 重算。
   若规则与 golden 不一致，失败指向"规则/emitter 漂移"，而非自证。
2. **生成 lit**：`test/lit/vmi_new/rulebase/<RuleId>.pto`，输入 IR 由规则 shape 绑定
   构造最小 shape；CHECK 来自 golden；免费步骤也要 CHECK；`CHECK-NOT: pto.vmi.`。
   命名与归属：`rule_<RuleId>`；559 个既有 lit 不改名，新用例集中在 rulebase/ 子目录，
   与既有 lit 的对应关系由 `--check-coverage` 记录（F19）。
3. **负测试（F3）**：ruleKind=illegal 的规则生成 `<RuleId>_neg.pto`，
   输入按 `VMIProhibition` 的 probe 字段构造，必须被拒绝，CHECK 期望该 prohibition
   的 `expectedDiagnostic`（**逐字等于实现诊断串**）。
4. **覆盖/漂移/dispatch 检查**：见 §4.4。

### 4.4 生成器与测试接口

~~~text
tools/vmi-rulegen
  --td <dir>            输入 skeleton/*.td
  --gen-solver <out>    Gen A
  --gen-dispatch <out>  Gen B（P0 assert / P1 drive，§4.2）
  --gen-lit <dir>       Gen C lit（CHECK 来自 golden）
  --gen-golden <dir>    P0：冻结手写 emitter 输出为 golden oracle
  --emit-migration-metrics <out>  每 phase 输出 H_op/C_fwd/E_equiv/H_sym/R_td（§8.4）
  --check-anchors --commit <sha>   锚点对 pinned commit 有效（F1，语法见头部）
  --freeze-anchors      扫描正文行内简写，产出/刷新 anchor manifest（F1）
  --freeze-hand-rows --commit <sha> <out>  从 pinned 手写表机械产出覆盖行 manifest
                        （JSON；schema 见 coverage/hand-rows.schema.json）。与 --check-anchors
                        同口径 pin commit；必须写入 elementCount 与 oracle 派生的 per-row ops[]，
                        并按 §6.6.3 派生 phase
  --check-dispatch      对探针断言每个 (src,dst,unified) 恰有一条 Layer 1 规则命中（F12）
  --check-candidates    静态：候选同 (K(R), rank, priority) 不得多于一条（K 见 §3.2），
                        违反即失败；探针：每个 (op,srcBits,dstBits,shape,anchor layout)
                        恰有一条 Layer 2 候选胜出（rank 优先，见 §3.2；F4/N1）
  --check-coverage --hand-rows <json> [--phase P]
                        输入须 coverageReady=true 且 layout 行带 oracle 派生 ops[]；
                        正向：phase(row) <= P 的每行被 Rules_{<=P} 并集覆盖 Exp(row)；
                        反向：每条 legal/identity/alternative 规则 -> >=1 行且
                        Exp(rule) ⊆ Exp(row)；phase(row) 同时按 §6.6.3 复算比对（F2/N9）
  --check-no-handwritten-emit --phase <P>  双轨：按 migration manifest 断言该 phase 范围内
                        被迁移 op 的 forbidden 符号/注册表项为 0（§7.5/§8.4，可判定判据）
  --check-drift         重新生成 Gen A/B 并逐字节 diff
  --schema-version <v>  必须等于 .td 里的 schema_version（F19）
  --strict              任一 check 失败返回非 0
~~~

---

## 5. G1-G7 的合并方案

| 缺口 | 规则库表达 | 删除的旧代码 | 是否保留特例 / 理由 |
|---|---|---|---|
| **G1** | 同一 VMIEmitRule 同时喂 Gen A/B；差异表达为 solverVisible=0 与 guard；fork-only 行、被删行变成显式规则或负规则 | SolverQueries.inc:351-372 的过滤注释与 fork 行注入逻辑；Tables.inc:217-224 的"不得加回"注释（改为 ruleKind=illegal + Gen C 负测试） | 在，但可见性显式化。gsFit dense slots=1 兜底是物理性质 |
| **G2** | 一个 op 多条互斥 shape 规则 + priority；Gen B 生成选择顺序 | PatternInternals10/6.cpp 的 tryLower* 链顺序 | 保留 fp8 ls(4)->c 与 f4E2M1x2->bf16x2 特例 |
| **G3** | 等宽 cast -> identity 规则（emit=[]，free）；per-op relation -> VMIGuard；group_broadcast direct -> rule.directKind | getSameWidthCastLayoutFact 移入规则；getSameLayoutRelationSupport 特例改生成 guard 表 | 保留，但集中、版本化、有测试 |
| **G4** | rule.sameLayoutRole + sameLayoutWhenSameWidth | VMILayoutPropagation.cpp:213-225、:1069-1148；Planner.cpp:1302-1339 | FPToUI 仅等宽 same-layout、vmull restricted 变成字段 |
| **G5** | 两个独立记录类 VMI.MaskLayoutRule / VMI.MaskGranularityRule；Gen A 两张表 | CastTables.inc:204-248；SolverCosts.inc:119-178 | 否，必须分表 |
| **G6** | ODS summary 不参与规则；rule 加 odContractNote；Gen C 增加布局改变断言 | 不删代码；修正 VMIOps.td:1549,1567 的 summary（独立小 PR） | N/A |
| **G7** | Layer 1 的 VMIUnifiedDispatchRule；Layer 2 无行 | VMILowerUnifiedToLegacy.cpp:14-66 与 :1166-1229；Planner.cpp:187-197 | vsstb 改名、vload dist_mode=unpack 显式 skip |

**残留第二事实源（F14）**：在 P1 之前，下列仍为手写，归属如下（能力声明**不**声称
"能力声明 == 实际发射"）：

| 仍手写 | 归属/由哪层保证 |
|---|---|
| 手写 emitter（发射序列细节） | P0 保留（assert 对照）；P1 起迁移范围内**删除**，由解释器 + TD 产出（§8）；未迁移范围仍手写，由 Gen B 断言 + Gen C golden 约束（§4.2/§4.3） |
| RelationQueries 的 per-op 关系 guard | P1 前迁移为 VMIGuard（G3/G4） |
| SolverCosts 的 intrinsic 代价 | P1 前迁移为 VMICostFormula（F8） |
| ConflictSolver 的 absorb 名单 | P1 前建模为消费者谓词（F10）；本稿仅标注，不声称已生成 |
| ODS summary | G6 独立小 PR |
| PatternDSL 残留 helper | 随各阶段替换，Materialization/QueryHelpers 保留 |

---

## 6. 第一类：cast/convert 条目

覆盖 extf / truncf / extsi / extui / trunci / fptosi / fptoui / sitofp / vcvt / bitcast
的宽度对与布局对。emit 记法：

~~~text
Cvt:P          pto.vcvt {part=P}
BI             pto.vbitcast（免费）
IL / DIL       pto.vintlv / pto.vdintlv
OR             pto.vor（合并）
ZUNPK/SUNPK    pto.vzunpack / pto.vsunpack（免费）
PK             pto.vpack
Cvt(no part)   pto.vcvt 不带 part 选择子（等宽 fp<->int）
xN             步骤重数；p = 源物理 part 数（arity_dense），c = 源 chunk 数
~~~

每条规则的阶段是 **TD 字段** `phase`（§2.8，全 63 条规则已填），不是仅注释：
- **P1** = review §3 的最小可用子集（8 Layer1 + 约 24 dense 主干，共 24 条 Layer 2 P1 规则）。
- **P2/P3** = 显式后置；对应手写行在 P1 **不得删除**。行 phase 由 §6.6.3 从规则 phase 派生。

### 6.1 能力边界：c() -> c() 与 c() -> ls(2)（砍简 5：A/B 只留一个）

**结论（normative）**：

1. c() -> ls(2) 的能力 = **只发 vcvt{part=EVEN}（每源 part 一次）+ 消费端用 PK_B32**。
   - 物理事实：vcvt{part=EVEN}（f32 64 lanes -> bf16/f16 128-slot carrier）
     把逻辑 lane i 写到 16-bit 槽 2i（奇数槽为 0），即结果物理上是 **ls(2)**（§19.171）。
   - 消费契约：只有对裸 EVEN 结果用 **PK_B32** 才会密排；无 dist 的 NORM_B16 与
     vzunpack 路线都会写出空洞（§19.173，模拟器逐字节验证）。
   - 规则记 `dstLayout = LS<2>`、`physicalDstLayout = ""`（一致）、
     `consumerContract = "pk_b32"`；Gen C 用一条运行时/IR 测试固定"PK_B32 消费"。
2. c() -> c()（同宽-arities，1:1，SAT/strict）：**只保留推荐写法 A（物理如实 ls(2)）**。
   - 若实现只发 vcvt{part=EVEN}，则物理结果是 ls(2)，**不允许声明 c()**。
   - **选项 B**（保持 c() -> c()，emit 追加压实 [Cvt:EVEN]x2, BI->i16, DIL(LOW), BI->bf16）
     移到骨架 README 的"被否方案"，不再作为活规则；如需恢复，用
     `alternativeOf = "R_TF_32_16_C_LS2"` 明确标注为备选（F16）。
   - Gen C 的**静态**断言：当 shape 是"宽度比 2、源结果 arity 相等"时，
     emit 里没有 compaction 步骤（DIL/PK）却 dstLayout = C 的规则直接判失败。

### 6.2 宽度对 × 布局对矩阵

~~~text
extf   : 16->32 | 8->16 | 8->32 | 16->16(fp 同宽)
truncf : 32->16 | 32->8 | 16->8
extsi/extui : 8->16 | 16->32 | 8->32
trunci : 16->8 | 32->16 | 32->8
fptosi/fptoui : 等宽 | widening | narrowing
sitofp : 32->32 等宽 | 8->16 widening
bitcast : 等宽（任意同布局） | 变宽（仅 c->c）
vcvt   : Layer 1 分派，不单独产 layout 行
~~~

### 6.3 逐条：ruleKind / phase / emitTemplate / 重数 / costAttr

下表是**第一类条目**（新增行以 **†** 标记，直接回应 F2）。emit 重数的完整显式表达式
由 §2.4 契约与 `--check-coverage` 在 P0 产出；本表给记法。

#### 6.3.1 extf（加宽 / 同宽 fp）

| RuleID | 宽度对 | src -> dst | shape guard | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|---|
| R_XF_16_32_LS2_C | 16->32 | LS<2> -> C | chunk<1> | Cvt:EVEN | P1 | legal | CastTables.inc:130; P10:368 |
| R_XF_16_32_C_D2 | 16->32 | C -> D<2> | any | Cvt:EVEN,ODD | P1 | legal | CastTables.inc:99 |
| R_XF_8_16_C_D2 | 8->16 | C -> D<2> | any | Cvt:EVEN,ODD | P1 | legal | CastTables.inc:98 |
| **R_XF_8_16_LS2_C †** | 8->16 | LS<2> -> C | chunk<1> | Cvt:EVEN | P1 | legal | legal:155; high:129 |
| **R_XF_8_16_LS2_C_ANY †** | 8->16 | LS<2> -> C | anyN, anyChunk | Cvt:EVEN | P2 | legal | legal:155; P10:271-300 |
| R_XF_8_32_LS4_C | 8->32 | LS<4> -> C | chunk<1>, DenseFP8 | Cvt:P0 | P1 | legal | CastTables.inc:131 |
| **R_XF_8_32_LS4_C_ANY †** | 8->32 | LS<4> -> C | anyN, anyChunk, DenseFP8 | Cvt:P0 | P2 | legal | legal:172; P10:271-300 |
| R_XF_8_32_C_D4 | 8->32 | C -> D<4> | any | Cvt:P0..P3 | P1 | legal | CastTables.inc:100 |
| R_XF_8_32_LS2_D2 | 8->32 | LS<2> -> D<2> | packed | Cvt:P0,P2 | P1 | legal | CastTables.inc:171 |
| R_XF_BF16_F32_CC | bf16->f32 | C -> C | N<64,128,256>, BF16F32 | IL,BI | P1 | legal | CastTables.inc:72-74 |
| **R_XF_8_16_D2_D4 †** | 8->16 | D<2> -> D<4> | any | Cvt:EVEN,ODD | P2 | legal | legal:156 |
| R_XF_16_32_D2_D4 | 16->32 | D<2> -> D<4> | any | Cvt per pair | P2 | legal | legal:159 |
| **R_XF_16_16_C_C †** | 16->16 | C -> C | Float | Cvt(no part) | P2 | legal | legal:151（16->16 fp 整族） |
| R_XF_8_32_LS4_C_F4 | 8->32 | LS<4> -> C | anyN, anyChunk, F4E2M1x2 | Cvt:P0,BI | P2 | legal | CastTables.inc:88-92; legal:172; high:131 |
| R_XF_BF16_F32_GS8 | bf16->f32 | GS<8,8> -> GS<8,8> | N<2,4,8>, BF16F32 | IL,BI | P2 | legal | CastTables.inc:66-68 |

#### 6.3.2 truncf（收窄）

| RuleID | 宽度对 | src -> dst | shape guard | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|---|
| R_TF_32_16_C_LS2 | 32->16 | C -> LS<2> | 1:1 SAT | Cvt:EVEN | P1 | legal | CastTables.inc:93,135 |
| R_TF_32_16_D2_C | 32->16 | D<2> -> C | any | Cvt:EVEN,ODD,OR | P1 | legal | CastTables.inc:165 |
| R_TF_32_16_D4_D2 | 32->16 | D<4> -> D<2> | any | Cvt per chunk | P1 | legal | CastTables.inc:167 |
| R_TF_16_8_C_LS2 | 16->8 | C -> LS<2> | any | Cvt:EVEN | P1 | legal | CastTables.inc:108,134 |
| R_TF_16_8_D2_C | 16->8 | D<2> -> C | any | Cvt:EVEN,ODD,OR | P1 | legal | CastTables.inc:162 |
| R_TF_32_8_C_LS4 | 32->8 | C -> LS<4> | anyN, N<64> pref | Cvt:P0 | P2 | legal | CastTables.inc:94,174; high:136; preferredLS:113 |
| R_TF_32_8_D2_LS2 | 32->8 | D<2> -> LS<2> | anyN, N<128> pref | Cvt:P0,P2 | P2 | legal | CastTables.inc:95,175 |
| R_TF_32_8_D4_C | 32->8 | D<4> -> C | any | Cvt:P0..P3,OR | P2 | legal | CastTables.inc:173 |
| R_TF_16_8_D4_D2 | 16->8 | D<4> -> D<2> | any | Cvt per chunk | P2 | legal | CastTables.inc:164 |
| **R_TF_BF16_F32_GS8 †** | 32->16 | GS<8,8> -> GS<8,8> | N<2,4,8>, BF16F32 | IL,BI | P2 | legal | legal:148-149（原稿无 gs 行） |
| **R_TF_BF16_F32_CC †** | 32->16 | C -> C | N<64,128,256>, BF16F32 | IL,BI | P2 | legal | high:122; legal:144; preferred:75-77; preferredLS:109-111 |
| R_TF_32_16_C_C_A | — | — | — | — | 删除 | — | 折入 R_TF_32_16_C_LS2（§6.1） |
| R_TF_32_16_C_C_B | 32->16 | C -> C | paired | Cvt x2,BI,DIL,BI | 被否 | alternative | 移入骨架 README |

#### 6.3.3 extsi / extui（整数加宽）

extsi 与 extui 的 layout 表相同（共用 pattern），仅 vcvt element signedness 不同；
每条规则生成**两个实例**（extsi/extui）。下表以 extsi 名列出，extui 用 _U 后缀。

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_XI_8_16_C_D2 | 8->16 | C -> D<2> | Cvt:EVEN,ODD | P1 | legal | CastTables.inc:154 |
| R_XI_8_16_LS2_C | 8->16 | LS<2> -> C | Cvt:EVEN | P1 | legal | CastTables.inc:155 |
| R_XI_16_32_C_D2 | 16->32 | C -> D<2> | Cvt:EVEN,ODD | P1 | legal | CastTables.inc:157 |
| R_XI_16_32_LS2_C | 16->32 | LS<2> -> C | Cvt:EVEN | P1 | legal | CastTables.inc:158 |
| R_XI_8_32_C_D4 | 8->32 | C -> D<4> | Cvt:P0..P3 | P2 | legal | CastTables.inc:170 |
| R_XI_GS8_2_TO_GS8 | 8->16 | GS<8,2> -> GS<8> | ZUNPK/SUNPK | P2 | legal | CastTables.inc:181 |
| **R_XI_GS1_TO_GS1 †** | 8->16 | GS<1> -> GS<1> | ZUNPK | P2 | legal | legal:180 |
| **R_XI_GS1_TO_GS1_W †** | 16->32 | GS<1> -> GS<1> | ZUNPK | P2 | legal | legal:182 |
| **R_XI_GS8_2_TO_GS8_W †** | 16->32 | GS<8,2> -> GS<8> | ZUNPK | P2 | legal | legal:183 |
| **R_XI_GS1_TO_GS1_W4 †** | 8->32 | GS<1> -> GS<1> | ZUNPK | P2 | legal | legal:184 |
| **R_XI_GS8_4_TO_GS8 †** | 8->32 | GS<8,4> -> GS<8> | ZUNPK | P2 | legal | legal:185 |
| **R_XI_GS_IDENT_8_16 †** | 8->16 | GS<k> -> GS<k>, k∈{2,4,8}, Integer | ZUNPK | P2 | legal | legal:186-188 |
| **R_XI_GS_IDENT_16_32 †** | 16->32 | GS<k> -> GS<k>, Integer | ZUNPK | P2 | legal | legal:189-191 |
| **R_XI_GS_IDENT_8_32 †** | 8->32 | GS<k> -> GS<k>, Integer | ZUNPK | P2 | legal | legal:192-194 |

#### 6.3.4 trunci（整数收窄）

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_TI_16_8_D2_C | 16->8 | D<2> -> C | Cvt:EVEN,ODD,OR | P1 | legal | CastTables.inc:162 |
| R_TI_16_8_C_LS2 | 16->8 | C -> LS<2> | Cvt:EVEN | P1 | legal | CastTables.inc:163 |
| R_TI_32_16_D2_C | 32->16 | D<2> -> C | Cvt:EVEN,ODD,OR | P1 | legal | CastTables.inc:165 |
| R_TI_32_16_C_LS2 | 32->16 | C -> LS<2> | Cvt:EVEN | P1 | legal | CastTables.inc:166 |
| R_TI_32_8_C_LS4 | 32->8 | C -> LS<4> | Cvt:P0 | P2 | legal | CastTables.inc:174 |
| R_TI_GS8_TO_GS8_2 | 32->16 | GS<8> -> GS<8,2> | PK | P2 | legal | CastTables.inc:199 |
| **R_TI_GS1_TO_GS1 †** | 16->8 | GS<1> -> GS<1> | PK | P2 | legal | legal:195 |
| **R_TI_GS8_TO_GS8_2_16 †** | 16->8 | GS<8> -> GS<8,2> | PK | P2 | legal | legal:196 |
| **R_TI_GS8_2_TO_GS8_4 †** | 16->8 | GS<8,2> -> GS<8,4>, IntegerToUnsigned | PK | P2 | legal | legal:197 |
| **R_TI_GS1_TO_GS1_W †** | 32->16 | GS<1> -> GS<1> | PK | P2 | legal | legal:198 |
| **R_TI_GS1_TO_GS1_W4 †** | 32->8 | GS<1> -> GS<1> | PK | P2 | legal | legal:200 |
| **R_TI_GS8_TO_GS8_4 †** | 32->8 | GS<8> -> GS<8,4> | PK | P2 | legal | legal:201 |

#### 6.3.5 fptosi / fptoui

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_FPI_SAMEWIDTH | 32->32 | **AnyL -> SameAsSrc**（F4） | Cvt(no part) | P1 | identity | P6:1262-1288 |
| R_FPI_WIDEN_DENSE | 16->32 | AnyL -> SameAsSrc | Cvt:EVEN | P2 | legal | P6:1540-1564 |
| R_FPI_WIDEN_FACTOR | 8->16 | C -> D<2> | Cvt:EVEN,ODD | P2 | legal | P6:1566-1608 |
| R_FPI_NARROW_2X | 32->16/16->8 | D<2> -> C | Cvt:EVEN,ODD,OR | P2 | legal | P6:1329-1342 |
| R_FPI_NARROW_4X | 32->8 | C -> LS<4> | Cvt:P0..P3,OR | P2 | legal | P6:1624-1628 |

#### 6.3.6 sitofp

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_SI_32_32 | 32->32 | **AnyL -> SameAsSrc**（F4） | Cvt(no part) | P2 | identity | P6:1870-1892 |
| R_SI_8_16 | 8->16 | C -> D<2> | Cvt:EVEN,ODD | P2 | legal | P6:1894-1922 |
| R_SI_UNSUPPORTED | 其它 | — | 无（fail） | P2 | **illegal** | P6:1934-1937 |

R_SI_UNSUPPORTED：`ruleKind = "illegal"`；`prohibitions = [P_SI_UNSUPPORTED]`，
probe 为 **16->8**，`expectedDiagnostic = "unsupported sitofp source/result width relation"`
（**逐字取自 P6:1936**；旧串与实现不符，F3 修正）。

#### 6.3.7 bitcast

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_BC_EQWIDTH | 等宽 | **AnyL -> SameAsSrc**（F4） | （空） | P1 | identity | Bitcast.inc:67-69,114-117 |
| R_BC_WIDENING_C | 变宽（`G_WidthChanging`，F4） | C -> C | BI | P1 | legal | Bitcast.inc:27; P6:2032 |
| R_BC_WIDENING_NEG | 变宽 | 非 C | 无（fail） | P3 | **illegal** | Bitcast.inc:81-84 |

**F4/N1 修法**：`R_BC_EQWIDTH`（identity，`rank=0`）与 `R_BC_WIDENING_C`（legal，`rank=1`）
都写 C -> C；只靠 priority 会让高 priority 的 WIDENING_C 在**等宽** C->C 上胜出并错误
发射 `vbitcast`。现在两条都加 guard：EQWIDTH 挂 `G_SameWidth`、WIDENING_C 挂
`G_WidthChanging`，且候选排序先按 `rank` 字段（identity 优先），再按 priority。

R_BC_WIDENING_NEG：`prohibitions = [P_BC_WIDENING_NONCONTIG]`，probe 为
**16->32 且源布局 `ls(2)`（非 c()）**，`expectedDiagnostic = "requires a legal
width-changing bitcast source layout relation"`（Bitcast.inc:141，与实现一致）。

#### 6.3.8 等宽数值 cast identity（G3）

| RuleID | 宽度对 | src -> dst | emit | phase | ruleKind | 证据 |
|---|---|---|---|---|---|---|
| R_SWC_IDENTITY | 等宽 | **AnyL -> SameAsSrc**（F4） | （空） | P2 | identity | SolverQueries.inc:183-210 |
| R_SWC_MISMATCH_NEG | 等宽 | L1 != L2 | 无（fail） | P2 | **illegal** | SolverQueries.inc:200-202 |

R_SWC_MISMATCH_NEG：`prohibitions = [P_SWC_LAYOUT_MISMATCH, P_SWC_ARITY_MISMATCH]`。
两条 probe 分别命中实现的两条拒绝路径：布局不一致 -> `"same-width cast requires
matching source/result layouts"`（SolverQueries.inc:201）；同布局但 source N=64 /
result N=128 导致 arity 不一致 -> `"same-width cast requires matching computable
physical arity"`（SolverQueries.inc:207）。旧串 `...matching layout and arity` 与实现不符，已删。

#### 6.3.9 vcvt 分派（Layer 1，Category C2）

见 §3.1 的 8 条（带 priority）。全部为 **P1**。

### 6.4 costAttr 的实测值来源（§19.176-19.178）

| costAttr | 值 | 来源 | 备注 |
|---|---|---|---|
| CostVor | oneTime 2 | §19.178 | 取上界 2 |
| CostVzunpack / CostVsunpack / CostVbitcast | 0 | §19.178 | 免费 |
| CostVpack | oneTime 7 | §19.178 | — |
| CostVintlv / CostVdintlv | oneTime 7 + perOcc 1 | §19.178 | §19.176 的 +6 记为 v1 |
| CostVldsDist / CostVstsDist | 0 | §19.178 | dist 折进访存 |
| CostVstsOcc | oneTime 1 | §19.176 | 额外整条 vsts |
| CostPs / CostAddi | 0 | §19.178 | — |
| CostVcvt | oneTime 0 | — | **证据值**；`linearity` 是实测形状，不是 free 标记。vcvt 不在 §19.178 免费清单，`E_Cvt*.free=0`，base 仍记 1；`oneTime 0` 只表示实测单价 |

**版本与单一来源（F7）**：上表的 oneTime/perOcc 是**实测证据**，写进每步的
`costAttr` / `VMIEvidence`，**不参与 `cost(R)` 求和**。唯一进入求和的附加费是
`ChainSurchargeV7 : VMIChainSurcharge<4,2,0,0,EvV7>`（VMICommon.td），
`cost(R) = cost_base + cost_chain + intrinsicCost + preferencePenalty`（§4.1）。

### 6.5 absorbsLayout 与 pmode 例外

- 第一类 cast 规则在 P1 暂记 absorbsLayout = 1，但**这不是静态真值**：吸收是
  消费者相关谓词（ConflictSolver.cpp:313-328 的 absorbsLayoutInOwnLowering）。
  P1 前必须建模为 producer/consumer 谓词（F10），本节暂标注。
- pmode = merge 例外不在 cast 类：VMIGuard G_NoMergePmode 覆盖 **13** 个 op（核验修正 8→13，
  RelationQueries.inc:124-127）：VMIAddS/MulS/MaxS/MinS/ShlS/ShrS/Vcmp/Vcmps/Vexpdif/Vaxpy/
  Vlrelu/Vprelu/Vmula；第一类规则不挂它。
- 吸收**不等于免费**：absorb vs 代价正交。

### 6.6 覆盖口径与缺失行映射（F2/N9 闭合）

本节把 F2 的覆盖率判据写成**有限域上的集合运算**，使正向并集覆盖与反向 `Exp(rule) ⊆ Exp(row)`
可机械判定。所有集合都由生成器从 .td 与 manifest 枚举，不依赖人工散文。

#### 6.6.0 论域（有限，可枚举）

- **op 全集** `Ops2` = `{pto.vmi.extf, pto.vmi.truncf, pto.vmi.extsi, pto.vmi.extui, pto.vmi.trunci,
  pto.vmi.fptosi, pto.vmi.fptoui, pto.vmi.sitofp, pto.vmi.bitcast, same-width-cast}`（**10** 条）。
  **枚举来源**：`Ops2 = ∪_R OpExpansion(R)`，`OpExpansion(R) = {R.op} ∪ {R.op 的 signedness 孪生}`
  （`extsi↔extui`、`fptosi↔fptoui`）。只按 `VMIEmitRule.op` 字面去重只得 **8** 个（孪生 op 没有独立
  规则记录，靠展开成对产生），必须先做 `OpExpansion` 再求并才得到上表 10 个。Layer 1 的 unified
  名不进 cell。
- **packedClass 全集** `Classes = {Any, Float, Integer, IntegerToUnsigned, BF16F32, DenseFP8ToF32,
  F4E2M1x2ToBF16x2}`；`expandA(pc)={pc}`（仅当 `Compat` 为真，否则为空）；`Any` 是合法 cell 取值（"类由 op 与存宽导出"），
  `expandA(Any) = { pc ∈ Classes : Compat(pc, op, s, d) }`（见下方兼容约束），**不是**无条件展开成
  其余 6 类。
- **位宽全集** `Bits = {8,16,32,64}`。
- **layout 原子集** `Λ` = pinned 表出现的具体布局字面量
  `{c(), ls(2), ls(4), d(2), d(4), gs(1), gs(2), gs(4), gs(8), gs(8,2), gs(8,4)}`，由 freeze 工具
  从 manifest 的 `srcLayout/dstLayout` 字符串集合枚举。`expandΛ(c())={c()}`；`expandΛ(AnyLayout)=Λ`；
  `expandΛ(SameAsSrc)={ (L,L) : L ∈ Λ }`；参数化 pattern 展开为匹配原子（`LS<2>→{ls(2)}`）。
- **shape 值域** `Σ`：**只含被第一类规则/行实际用到的取值**（空/0/any = ⊤）：
  `counts ∈ {{2},{4},{8},{64},{128},{256},⊤}`；`chunks ∈ {{1},⊤}`；`packedClass ∈ Classes`；
  `slots ∈ {{0},{8},⊤}`；`numGroups ∈ {{0},{8},⊤}`；`laneStride ∈ {{1},{2},{4},⊤}`；其余字段 = ⊤。
  注意 `slots` 与 `laneStride` 不同轴：`LS<n>` 的 stride 记在 `laneStride`，`gs` 族的 `slots` 记在
  `slots`。`Σ` 是**闭集**：TD 里虽有 `ShCastChunk24`/`ShCastChunk4`（`chunks={{2,4}}`/`{{4}}`），
  但第一类无规则引用（属 P3 mask/interleave，§7.1），故不进入 `Σ`；新增取值必须同时新增引用它的
  规则/行，否则 `--check-coverage` 视为论域越界。
- **packedClass × (srcBits,dstBits) 兼容约束（cell 良定义）**：`packedClass` 不是与 `(s,d)` 独立的
  轴，而由 `(op,s,d)` 允许的具体元素类型对导出。`Compat(pc,op,s,d)` 是有限谓词，第一类闭集为
  （`Any` 为 ⊤；其余只在列出处为真）：

  | `pc` | 允许的 op | 允许的 `(s,d)` |
  |---|---|---|
  | `Any` | 任意 | 任意（`Bits²`） |
  | `Float` | extf（两侧浮点） | `(16,16)` |
  | `Integer` | extsi/extui（含孪生） | `(8,16),(16,32),(8,32)` |
  | `IntegerToUnsigned` | trunci（目标无符号） | `(16,8)` |
  | `BF16F32` | extf/truncf | `(16,32),(32,16)` |
  | `DenseFP8ToF32` | extf | `(8,32)` |
  | `F4E2M1x2ToBF16x2` | extf | `(8,32)` |

  `expandA` 只产出 `Compat` 为真的 `pc`，故 `Float×8→32` 这类无具体类型见证的 cell 不在 `U` 内，
  `LegalOracle` 无需对其作答。扩表必须伴随引用它的第一类规则/手写行。
- **关系型宽度论域（N1/F2）**：`srcBits=dstBits=[]` 时宽度集由 guard 取全：
  `G_SameWidth → {(b,b) : b ∈ Bits}`；`G_WidthChanging → {(s,d) : s,d ∈ Bits, s≠d}`；再与该规则
  的 `LayoutPairs` 求交（变宽 bitcast 只有 c()->c()）。
- **宽度定义性判据（可判定，含 illegal 豁免）**：对 `ruleKind ∈ {legal, identity, alternative}`
  （即进入候选集与 `Exp` 的规则），`srcBits` 与 `dstBits` 必须同时非空，或挂有 `G_SameWidth`/
  `G_WidthChanging` 之一；否则生成器 non-zero 退出。`ruleKind = "illegal"`（`solverVisible=0`）
  **豁免**：它们不进候选集、不进 `Exp`，`Exp(illegal) := ∅`，其宽度论域改由 `prohibitions[]` 定义
  `WidthSet(R) = ∪_p (p.srcBits × p.dstBits)`，且每个 `p` 必须显式非空，否则同样 non-zero 退出。
  这样 `R_BC_WIDENING_NEG`（`[]/[]`，probe `16→32`）与 `R_SWC_MISMATCH_NEG`（`[]/[]`，两个
  `32→32` probe）都有定义，判据无需人工解释即可机械判定。

#### 6.6.1 cell 与 Exp 的形式化定义

一个 **cell** 是 `cell = (op, pc, s, d, σ, L_src, L_dst)`，各分量取自 6.6.0 的有限域。

~~~text
OpExpansion(R) = {R.op} ∪ {R.op 的 signedness 孪生}      # extsi<->extui, fptosi<->fptoui
WidthSet(R)    = R 显式 (srcBits[i],dstBits[i]) 位置对, 或 关系型按 guard 展开（6.6.0）
LayoutPairs(R) = expandΛ(R.srcLayout) × expandΛ(R.dstLayout), 且 SameAsSrc 把 dst 绑定为 src

Exp(R) = { cell : op ∈ OpExpansion(R) ∧ pc ∈ expandA(R.shape.packedClass)
               ∧ (s,d) ∈ WidthSet(R) ∧ σ ∈ expandΣ(R.shape)
               ∧ (L_src,L_dst) ∈ LayoutPairs(R) }
~~~
（`ruleKind="illegal"` 不参与覆盖：约定 `Exp(illegal) := ∅`；其宽度论域见 6.6.0 的宽度定义性判据。）

`Exp(row)` 同形，字段取自 manifest 行：

- `Ops(row)`：`kind="layout"` 行**必须**携带 freeze 工具从手写查询 oracle 得到的显式 `ops[]`
  （见 6.6.2）；`tableOps[alias]` 只是 provenance，**不用于展开**。旧口径把 `tableOps[alias]`
  （8 个 cast op）当成每行都对所有 op 生效，正是 85/87 行正覆盖不可满足的根因。`kind="anchor"`
  用行内 `ops`。
- `WidthSet(row)`：`widths`（显式对）或 `widthRelation`（`equal → s=d`、`changing → s≠d`、`any → Bits²`）。
- `expandΣ(row)`：`counts` 非空取其集合，否则 `elementCount>0` 取 `{elementCount}`，否则 ⊤；
  `chunks` 同（`[srcChunk,dstChunk]` 分别约束两侧）。`typeClass` 缺省 = Any。

**比较**：`Exp(R) ⊆ Exp(row)` 与 `∪R (Exp(R)∩Exp(row)) = Exp(row)` 都是有限集上的包含/并集；
生成器按 op×宽度 分块枚举 `Exp(row)` 的笛卡尔积即可判定，无需 SMT。

#### 6.6.2 manifest 必须携带的字段与取值规则（`vmi-hand-rows/2`）

| 字段 | 必填性 | 取值规则 |
|---|---|---|
| `row`/`alias`/`line`/`endLine`/`symbol` | 必填 | 表 A 锚点；`endLine` 缺省 = `line` |
| `kind` | 必填 | `layout` \| `anchor` |
| `phase` | 必填 | **派生值**（6.6.3），禁止手填 |
| `srcBits`/`dstBits` | layout 必填（anchor 用 `widths`/`widthRelation`） | 与源表逐行相等；关系型填 `[]`/省略 |
| `typeClass` | 否（缺省 `Any`） | `Classes` 之一 |
| `elementCount` | preferred/preferredLS 行必填（schema 强制，0 也显式写出） | 源表第 3 字段 `PreferredCastLayoutPattern::elementCount`；0 = 无。**丢失即 `coverageReady=false`** |
| `counts` | high/legal 行填 | `N<...>` 列表；`[]` = ⊤ |
| `chunks` | high 行填 | `chunk<src>[,chunk<dst>]`，1~2 元；`[]` = ⊤ |
| `srcLayout`/`dstLayout` | 必填（schema 强制，anchor 也填） | `Λ` 或 `SameAsSrc`/`any` |
| `ops` | layout 行必填（frozen 输入由 schema 强制非空） | oracle 逐 `(op,row)` 判定可达得到的**精确** op 集；缺/空即 `coverageReady=false` |
| `widths`/`widthRelation` | anchor 行必填其一 | 显式对 / `equal`\|`changing`\|`any` |

`coverageReady=false` 的 manifest 只能作文档样例，不得作为门禁输入；`--check-coverage` 遇
`coverageReady=false`、缺 `ops`、或无覆盖行即非 0 退出（fail closed）。当前
[coverage/hand-rows.pinned.json](rulebase-td-skeleton/coverage/hand-rows.pinned.json) 已由
[tools/vmi-rulegen](../../../tools/vmi-rulegen/README.md) 以 `--oracle`（
`tools/vmi-rulegen/oracle/vmi-oracle.cpp`，链接既有 `libPTOASCompiler.so` 暴露三条查询）重冻：
`coverageReady=true`、87 条 layout 行的 `ops` 均为 pin 住 oracle 的逐 `(op,row)` 准入集
（例：同一 alias 的 87 行 op 集不再一刀切），preferred/preferredLS 的全部 `elementCount`
按源表补回（含 0），`phase` 按 6.6.3 派生。第④步收敛后 **0 条行** 处于
referencing-fallback：`--hand-rows` / `--check-coverage --phase P1|P2` 均 exit 0，phase drift 0。
该收敛按事实补齐/收窄了 4 处（见 §6.3、§6.6.4）：(a) `R_XF_8_16_LS2_C_ANY` /
`R_XF_8_32_LS4_C_ANY` 承接 legal:155 / legal:172 的 chunk=⊤ 实例（N8 后置项）；(b)
`R_TF_32_8_C_LS4` / `R_TF_32_8_D2_LS2` 的 elementCounts 放宽到 legal/high 行的 anyN 域；
(c) `R_XF_8_32_LS4_C_F4` 放宽到 legal:172 / high:131 的 anyN/anyChunk；(d)
`R_FPI_SAMEWIDTH` / `R_SI_32_32` 删去与 `getSameWidthCastLayoutFact`
（SolverQueries.inc:183-210，只裁决 same-width-cast）不相交的 `SolverQueries.inc:183` 锚点，
使 anchor 的宽度域收敛到其唯一引用规则 `R_SWC_IDENTITY`（G_SameWidth）的 `equal` 域。

**必填性与 schema `required` 的一致性（由 `hand-rows.schema.json` 强制）**：
- 顶层 required：`schema`、`commit`、`coverageReady`、`phaseRule`、`rowOpsRule`、`tableOps`、`rows`。
- 每行 required：`row`、`alias`、`kind`、`phase`、`srcLayout`、`dstLayout`。
- `kind=layout`：required `srcBits`、`dstBits`；`kind=anchor`：required `widths` 或 `widthRelation`
  之一（`anyOf`）；`alias∈{preferred,preferredLS}`：required `elementCount`。
- `ops`：当且仅当顶层 `coverageReady=true` 时，每个 `kind=layout` 行 required 非空 `ops`
  （`if coverageReady==true then rows[*].ops required`）。`coverageReady=false` 的 pre-tool 样例豁免，
  且该样例不得作为门禁输入（`--check-coverage` fail closed）。
- `counts`/`chunks` 仍"有值则填、`[]`=⊤"，不设 required（缺省与 `[]` 语义等价）。

**canonical JSON（freeze 输出与 byte-diff 的唯一字节口径）**：`--freeze-hand-rows` 与
`--check-drift`/`--check-coverage` 的"字节一致"按以下规范化序列化比较：
1. 递归按对象键的 Unicode 码点升序排序；数组保序，其中 `rows` 按 `(alias, line, endLine)` 升序，
   `ops` 去重后字典序升序，`counts`/`chunks`/`widths` 保持 TD/源表声明序。
2. 2 空格缩进，`\n` 换行，文件末尾恰一个 `\n`，行尾无空格，UTF-8 无 BOM。
3. 转义取 RFC 8259 最小集：仅 `"`、`\` 与 C0 控制字符转义，其余含非 ASCII 按 UTF-8 原样输出。
4. 数值一律 JSON 整数（无浮点、无前导零、无 `+`）；`srcBits`/`dstBits`/`line`/`endLine`/
   `elementCount`/`counts`/`chunks`/`widths` 均为整数。
5. 排除不确定性：不写时间戳、绝对路径、PID、构建号或哈希表迭代序；`commit` 为 pinned commit 串，
   `castTableArtifact` 为仓库相对路径。任何影响字节的非确定字段不得进入 manifest。

**第①步用真实 freeze 工具重做的验收口径**：

1. 行数与 pinned 表项数对齐：preferred 26 + preferredLS 6 + high 10 + legal 45 = 87 layout，
   加 8 anchor = 95；逐行 `srcBits/dstBits/srcLayout/dstLayout/typeClass` 与源一致。
2. 每条 preferred/preferredLS 行的 `elementCount` 等于源表第 3 字段。
3. 每条 layout 行的 `ops` 非空、`ops ⊆ tableOps[alias]`，且与 oracle 逐 cell 一致。
4. `phase` 等于 6.6.3 的派生值；不存在无覆盖行，`coverageReady=true`。
5. `--freeze-hand-rows --commit 30ade73a3 <out>` 产出与入库 manifest canonical JSON 字节一致（口径见上）；
   `--check-coverage --hand-rows <out>` 通过。

#### 6.6.3 phase 与分阶段 100%

- 规则 `phase` 是 TD 字段（§2.8）。累积集合 `Rules_{≤p} = { R : R.phase ≤ p }`（P1 规则在 P2/P3 仍在册）。
- **行 phase 派生**：`phase(row) = min { p ∈ {P1,P2,P3} : ∪_{R∈Rules_{≤p}} (Exp(R)∩Exp(row)) = Exp(row) }`。
  不存在满足条件的 p 时冻结工具报错，要求补规则或显式改判，不得静默冻结。旧核验中
  “每条 P1 行 vs 引用规则的 phase”得到的 17 处报告**不是不变量，已作废**：一条 P2 规则引用
  P1 行是允许的；行 phase 只看最早覆盖它的规则集合。
- **分阶段 100%**：`C_fwd(row) = |∪_{R∈Rules_{≤p}} (Exp(R)∩Exp(row))| / |Exp(row)|`（`p=phase(row)`）；
  阶段 p 完成 ⟺ 所有 `phase(row) ≤ p` 的行 `C_fwd(row)=1` ⟺ §6.6.4 正向且反向成立。晚 phase 的行
  在早 phase 既不参与也不门禁；无覆盖行不允许存在。

#### 6.6.4 正/反向判据与删除条件

1. **正向（并集覆盖，非 1:1）**：对每条 manifest 行，`∪_{R∈Rules_{≤phase(row)}} (Exp(R)∩Exp(row)) = Exp(row)`。
2. **反向（无捏造行）**：每条 `ruleKind ∈ {legal, identity, alternative}` 且 `solverVisible=1` 的规则，
   `R.handRows` 非空、每个 `alias:line[-end]` 在 manifest 存在、至少一条满足 `Exp(rule) ⊆ Exp(row)`；
   `illegal` 规则不映射行。
3. **删除条件**：某表某阶段可删 ⟺ 该表每行 `phase(row) ≤ p`、正向与反向均成立，且无只存在于
   手写侧的实例。1:1（每行恰 1 规则）**不是**删除条件。
4. 规则总数、逐行 `C_fwd` 由 `--check-coverage --hand-rows <json> --phase P` 在 P0 产出；稿内不写死数字。

**P1 后置清单（P1 不覆盖、行在 P1 保留；下表 phase 为派生结果，tools/vmi-rulegen 复算；
第④步收敛后每条后置项都有实际规则承载，manifest 无 fallback 行）**：

| 手写行 | 锚点 | 后置 phase | 计划 RuleID |
|---|---|---|---|
| 16->16 fp c->c（Float） | legal:151 | P2 | R_XF_16_16_C_C |
| extf 8->16 d(2)->d(4) | legal:156 | P2 | R_XF_8_16_D2_D4 |
| truncf 32->16 gs(8)->gs(8) BF16F32 | legal:148-149 | P2 | R_TF_BF16_F32_GS8 |
| extf/truncf gs(8)->gs(8) 短归约 | preferred:66-71 | P2 | R_XF_BF16_F32_GS8 / R_TF_BF16_F32_GS8 |
| group-slot 16->32 gs(8,2)->gs(8) | legal:183 | P2 | R_XI_GS8_2_TO_GS8_W |
| group-slot 8->32 gs(8,4)->gs(8) | legal:185 | P2 | R_XI_GS8_4_TO_GS8 |
| group-slot gs(1)->gs(1) 家族 | legal:180,182,184,195,198,200 | P2 | R_XI/TI_GS1_TO_GS1* |
| group-slot gs(k)->gs(k) Integer 家族 | legal:186-194 | P2 | R_XI_GS_IDENT_* |
| 16->8 gs(8,2)->gs(8,4) IntegerToUnsigned | legal:197 | P2 | R_TI_GS8_2_TO_GS8_4 |
| truncf 32->8 / d(4) / ls(4) 特化 | legal:173-175, high:136, preferredLS:113 | P2 | R_TF_32_8_*（elementCounts = anyN） |
| truncf 32->16 c()->c() BF16F32 | high:122, legal:144, preferred:75-77, preferredLS:109-111 | P2 | **R_TF_BF16_F32_CC**（本轮新增） |
| fp4 ls(4)->c | preferred:91-92, legal:172, high:131 | P2 | R_XF_8_32_LS4_C_F4（anyN/anyChunk） |
| mask 粒度表 | CastTables.inc:204-248 | P3 | MaskGranularityRule |
| interleave 表 | CastTables.inc:250-274 | P3 | Vintlv/VdintlvRule |
| 8->16 ls(2)->c 非 chunk<1> 实例 | legal:155 | P2 | **R_XF_8_16_LS2_C_ANY** |
| 8->32 ls(4)->c 非 chunk<1> 实例 | legal:172 | P2 | **R_XF_8_32_LS4_C_ANY**（DenseFP8）/ R_XF_8_32_LS4_C_F4（F4） |

**chunk 特化缺口（N8，已闭合）**：`R_XF_16_32_LS2_C` / `R_XF_8_16_LS2_C` /
`R_XF_8_32_LS4_C` 依 high:130 / high:129 / high:131 只覆盖 `chunk<1>` 实例（骨架
`ShCastChunk1` / `ShDenseFP8LS4`，与 §6.3.1 的 shape guard 一致）；legal:155 / legal:172 的
任意 chunk 实例由 P2 的 `R_XF_8_16_LS2_C_ANY` / `R_XF_8_32_LS4_C_ANY` 补齐（emit 仍是每物理
part 一次的同一 vcvt，见 P10:271-300）。legal:158 的 oracle `ops[]` 只含 extsi/extui
（其 extf 规则不引用该行），故 `R_XI_16_32_LS2_C` 已覆盖，无 extf 缺口。

**新增规则（†，直接回应 F2 的"缺行"）**：R_XF_8_16_LS2_C（P1）、R_XF_8_16_LS2_C_ANY、
R_XF_8_32_LS4_C_ANY、R_XF_8_16_D2_D4、
R_XF_16_16_C_C、R_TF_BF16_F32_GS8、R_TF_BF16_F32_CC、R_XI_GS8_2_TO_GS8_W、
R_XI_GS8_4_TO_GS8、R_XI_GS1_TO_GS1*、R_XI_GS_IDENT_*、R_TI_GS1_TO_GS1*、
R_TI_GS8_2_TO_GS8_4、R_TI_GS8_TO_GS8_4；其中 P1 只有 R_XF_8_16_LS2_C，其余明确 P2。
把 16 条"P1 但无 handRows 引用"的行归位：7 条挂到 P1 规则（high:120→R_XF_BF16_F32_CC、
legal:172/preferred:86/87→R_XF_8_32_LS4_C、preferred:80→R_XF_16_32_LS2_C、preferred:93→
R_TF_32_16_C_LS2、preferred:101→R_TF_16_8_D2_C），9 条挂到 P2 规则（high:122/124/126/136、
legal:144、preferred:75/76/77、preferredLS:113），10 条"仅被 P2 规则引用"的 P1 行按派生
phase 全部归 P2。

**评审缺失行对账（F2）**：评审列出 10 条"doc 列出而骨架缺失"的规则。逐条核对
`kLegalCastLayoutPatterns` 后：R_XF_16_32_D2_D4（legal:159）、R_XI_GS1_TO_GS1_W
(legal:182)、R_XI_GS1_TO_GS1_W4 (legal:184)、R_XI_GS_IDENT_8_16 (legal:186-188)、
R_XI_GS_IDENT_16_32 (legal:189-191)、R_XI_GS_IDENT_8_32 (legal:192-194)、
R_TI_GS1_TO_GS1 (legal:195)、R_TI_GS1_TO_GS1_W (legal:198)、R_TI_GS1_TO_GS1_W4
(legal:200) 共 **9 条真实行**，已补进骨架；第 10 条 **R_XF_8_32_D2_D4 为捏造行**
（原标 `CastTables.inc:156`，但 legal:156 实为 **8->16 d(2)->d(4)**，8->32 无
d(2)->d(4) 行），**已从本稿删除**；违反"无捏造行"的旧 §6.6.2 条目随之作废。

---

## 7. 迁移步骤（整类迁移 + 删旧路）

### 7.1 阶段划分

| 阶段 | 范围 | 接入 Gen | 删旧路 |
|---|---|---|---|
| **P0 影子** | 只搭规则库 + golden oracle，不改代码 | 生成 + 离线 diff + 锚点校验 | 无 |
| **P1 cast/convert（dense 主干）** | §7.4 的 8+24；bfloat/fp8/fp4 主干 | Gen A（dense cast 查询）+ Gen B（assert → drive，§4.2） | 仅 P1 覆盖到的手写行；group-slot/spine/mask 行保留 |
| **P2 剩余 dense + group-slot/GS** | gs 家族、D2_D4、16->16 fp、truncf 32->8 特化 | Gen A + Gen B | 对应手写行 |
| **P3 掩码/interleave** | create_mask/ensure_mask_*、vintlv/vdintlv | Gen A + Gen B | CastTables.inc:204-248,250-274；SolverCosts.inc:119-178 |
| **P4 访存** | load/store/masked/deinterleave/group_* | Gen A + Gen B | Tables.inc 访存段 |
| **P5 其它 group** | group_reduce/broadcast/store/... | Gen A + Gen B | Tables.inc group 段；GroupBroadcastTables.inc |

### 7.2 每步门禁与一致性测试门槛

**P0（影子）**
- **golden oracle 冻结（F5）**：把手写 emitter 的实际输出（IR + CHECK）入库为 golden；
  这是 P1 之后唯一的独立对照物。
- `--check-anchors --commit 30ade73a3` 通过（F1）。
- `--check-dispatch` 探针全部唯一命中（F12）。
- **Gen A 的 P0 oracle 是实例级合法性等价，不是逐行文本 diff（N3）**：对覆盖行
  manifest（§6.6）的每个 cell，Gen A 的 `enumerateCandidates` 必须判为 legal，表外实例
  判为 illegal（`--check-coverage` 正向）；规则与手写行**不是 1:1**（§6.6 已撤销 1:1）。
  P0 的 oracle 是手写**查询函数**的返回值，不是行文本（F20）。
- **合法性 oracle 指名（N3 闭合）**：cell 的合法性权威是 pinned commit 上手写查询函数的**返回值**，
  按 op 分派到三条：`op ∈ {extf,truncf,extsi,extui,trunci,fptosi,fptoui,sitofp}` → `getCastLayoutFacts`
  （SolverQueries.inc:97 起）；`op = same-width-cast` → `getSameWidthCastLayoutFact`（SolverQueries.inc:183）；
  `op = bitcast` → `getBitcastLayoutFactsForLayout`（Bitcast.inc）。记
  `LegalOracle(cell) = success(<对应查询>(cell))`，查询返回 `failure("…")` 即 illegal。
- **“实例不在表中即 illegal”的精确语义**：令 `TableLegal = ∪_{row:alias=legal} Exp(row)` ∪ 等宽/bitcast 的
  anchor 行（preferred/preferredLS/high 是偏好元数据，已在 legal 行内，不扩充合法性集）。判据是双射
  `∀ cell ∈ U : LegalOracle(cell) ⇔ cell ∈ TableLegal`，`U` 为 §6.6.0 的有限 cell 全集。于是
  `cell ∉ TableLegal ⇒ ¬LegalOracle(cell)`，且 `LegalOracle(cell) ⇒ cell ∈ TableLegal`；
  `--check-coverage` 对 `U` 每 cell 双向断言，任一反例即失败。三条查询对非法返回 `failure` 而非统一
  `illegal`，P0 由工具适配成同一布尔口径。
- **llvm-tblgen 冒烟**：parse VMICommon.td 并 dump 一条规则，验证 dag/字段可被读取（F18）。
- 不改 CMake。

**P1（cast/convert）**
- test/lit/vmi_new 全绿 + vpto 套件全绿。
- 记录基线四臂 **617/573/44**（Tn）不得变化；归档在
  [baseline/README.md](rulebase-td-skeleton/baseline/README.md)（N4；基线 commit 9e4e8b6ab，
  失败集 [baseline/lit-vmi_new-Tn.fails.txt](rulebase-td-skeleton/baseline/lit-vmi_new-Tn.fails.txt)，
  44 条）。assign/lower IR 与该基线**逐字节一致**。
- compute_y1 不得回归。
- **oracle 切换（F20）**：从 P1 起，覆盖检查改用 golden IR + dispatch 探针，
  不再用手写表做 oracle（表正在被删）。
- 关键门禁：R_TF_32_16_C_LS2 的正/负用例必须验证
  "声明 contiguous 但无压实步骤 = 失败"（§6.1 静态断言）。
- cost 只在**保持既有选择（zero-diff）**的意义上使用；P1 前冻结 §4.1 的 F7 裁定。
- **迁移即删手写发射（§7.5）**：P1 五条验收项全部满足，Gen B 处于 drive 模式（§4.2）。

**P2-P5（逐类）**
- 每类独立 PR：Gen A 表切换 + 旧表删除 + Gen B 驱动（§4.2/§7.5）；行为 zero-diff 才允许合并。
- 每类的"旧表删除"与"生成物接管"必须在**同一 commit**。
- 全部完成后，删除 PatternDSL.inc 里被生成器取代的手写 helper（保留 materialize/QueryHelpers）。

### 7.3 不删的东西

- **共享过程库**（地址规划、掩码建立/选择、循环骨架、规范化、候选回退）保留，
  由 TD 数据驱动执行（§8.2）；**删的是每 op 手写发射序列**，不是这些通用过程。
- getVMIPhysicalArity 等纯分析函数保留为共享库，生成代码调用它们而非复制。
- Materialization.inc / QueryHelpers.inc 是纯工具，明确不在生成范围。

### 7.4 P1 最小子集（评审 §3）

- **Layer 1（P1 8 条，带 priority）**：D_VCVT_BITCAST_EQ / FP_EXT / FP_TRUNC（修 guard）/
  INT_EXT / INT_TRUNC / FPI / ITF / D_VINTERPRET。骨架文件共 13 行，另 5 条
  （D_VCI/D_VSEL/D_VBRC/D_VSSTB/D_VLOAD_UNPACK）标 `phase="P2"`。
- **Layer 2 dense 主干（约 24 条）**：R_XF_16_32_LS2_C、R_XF_16_32_C_D2、
  R_XF_8_16_C_D2、**R_XF_8_16_LS2_C**、R_XF_8_32_LS4_C、R_XF_8_32_C_D4、
  R_XF_8_32_LS2_D2、R_XF_BF16_F32_CC、R_TF_32_16_C_LS2、R_TF_32_16_D2_C、
  R_TF_32_16_D4_D2、R_TF_16_8_C_LS2、R_TF_16_8_D2_C、R_XI_8_16_C_D2、
  R_XI_8_16_LS2_C、R_XI_16_32_C_D2、R_XI_16_32_LS2_C、R_TI_16_8_C_LS2、
  R_TI_16_8_D2_C、R_TI_32_16_C_LS2、R_TI_32_16_D2_C、R_FPI_SAMEWIDTH（F4）、
  R_BC_EQWIDTH（F4）、R_BC_WIDENING_C。
- group-slot / GS / factor-4 特化 / spine / mask 粒度显式留 P2/P3（§6.6），
  故 P1 不能删对应手写行。

### 7.5 P1 验收项：迁移即删手写发射（normative）

P1 的验收标准不止"行为零差异"，而是**迁移完成**：cast/convert 类不再由手写 pattern
发指令，发射由 TD 数据 + 共享解释器产出（§8）。以下**五条**与 §8.4 的**五指标一一对应**，
每条在 P1 合并前必须满足，结果随 phase 记录归档：

1. **删除手写发射（对应 `H_op = 0`）**：P1 范围内 cast/convert 的 per-op 手写发射必须
   删除，改由解释器 + TD 规则产出。范围**按 op 限定、不按整文件**：
   `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals6.cpp`（extsi/extui、trunci、
   fptosi/fptoui、sitofp、bitcast）、`VMIToVPTOPatternInternals10.cpp`（extf、truncf）
   与 `lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1166-1229` 的 vcvt 分派 if 链。
   **PatternInternals10.cpp 里同文件的 `VUnzip`/`VZip`（`P10:1596`/`P10:1732`）
   不在 cast/convert 范围，P1 保留**；因此本条不是"整文件只允许过程调用"，而是
   "被迁移 op 的发射入口只允许过程调用"，别类 op 各自在自身 phase 收口（消除旧稿
   与保留 VUnzip/VZip 的冲突）。
2. **覆盖率（对应 `C_fwd = 100%`）**：本 phase 范围内 pinned 手写行必须满足 §6.6 的
   **行展开并集覆盖 = 100%**（`--check-coverage`）。**不再要求"每行恰 1 规则"**；
   删表条件是并集覆盖 + 反向映射，见 §6.6 第 (1)(3) 条。
3. **行为等价（对应 `E_equiv = 1`）**：golden IR + `--check-drift` 全绿；assign/lower
   两版 IR 与记录基线（四臂 617/573/44，§7.2）**逐字节一致**；compute_y1 不回归。
4. **双轨检查（对应 `H_sym = 0`）**：`--check-no-handwritten-emit --phase P1` 按
   migration manifest 断言本 phase 被迁移 op 的 forbidden 符号/注册表项为 0
   （可判定判据见 §8.4）。
5. **Gen B 模式（对应 `R_td = 100%`）**：Gen B 必须已切到 **drive 模式**（§4.2），
   且 scope 内每个被迁移 op 的注册入口都指向生成的 `lowerRule_<RuleId>`；P0 的
   assert 模式对已迁移 op 不再接受。

**被迁移 op 的符号清单（`--check-no-handwritten-emit` 的 migration manifest 输入）**：

| op | 手写发射符号（forbidden） | owner TU | 注册点锚点 | 迁移后入口 |
|---|---|---|---|---|
| pto.vmi.extf | `OneToNVMIExtFOpPattern` | P10 | P7:679 | `lowerRule_<RuleId>` |
| pto.vmi.truncf | `OneToNVMITruncFOpPattern` | P10 | P7:689 | 同上 |
| pto.vmi.extsi | `OneToNVMIExtIOpPattern<VMIExtSIOp>` | P6 | P7:681 | 同上 |
| pto.vmi.extui | `OneToNVMIExtIOpPattern<VMIExtUIOp>` | P6 | P7:681 | 同上 |
| pto.vmi.trunci | `OneToNVMITruncIOpPattern` | P6 | P7:682 | 同上 |
| pto.vmi.fptosi | `OneToNVMIFPToSIOpPattern` | P6 | P7:682 | 同上 |
| pto.vmi.fptoui | `OneToNVMIFPToUIOpPattern` | P6 | P7:683 | 同上 |
| pto.vmi.sitofp | `OneToNVMISIToFPOpPattern` | P6 | P7:684 | 同上 |
| pto.vmi.bitcast | `OneToNVMIBitcastOpPattern` | P6 | P7:684 | 同上 |
| pto.vmi.vcvt（Layer 1） | `VMILowerUnifiedToLegacy.cpp:1166-1229` if 链 | LowerUnified | — | 生成的 dispatch 表 |
| **excluded** vunzip | `OneToNVMIVUnzipOpPattern`（**P1 保留**） | P10 | P7:680 | — |
| **excluded** vzip | `OneToNVMIVZipOpPattern`（**P1 保留**） | P10 | P7:680 | — |

---

## 8. Declaration / Procedure Boundary（声明/过程边界）

> Normative。若规则库只声明合法性，真正的指令流仍归手写 `VMIToVPTO` pattern 所有，
> TD 就只是"关键词"。本节把 lowering 拆成**声明数据**（TD，§8.1）与**共享过程库 /**
> **解释器**（§8.2），并规定**禁止每 op 手写发射**（§8.3）。P1 的落地验收见 §7.5。

### 8.1 可声明（进 TD）

per-op 事实只允许写在 TD 里：

| 事实 | TD 载体 |
|---|---|
| 合法性（legal / identity / illegal） | `VMIEmitRule.ruleKind` + `shape` + `guards` + `solverVisible`（§2.8） |
| 发射模板：有序指令序列 | `emit : list<VMIEmitStep>`；op/kind/part/conn，顺序即行序（§2.3） |
| 每步重数 | `VMIEmitStep.mult` / `VMIEmitRule.emitCount` 的显式 dag，禁止隐式缩放（§2.4/F9） |
| 吸收条件 | `absorbsLayout`（P1 前升级为 typed 消费者谓词，F10/§6.5） |
| 代价属性 | 每步 `costAttr`、`intrinsicCost`、`preferencePenalty`（§2.6/§4.1） |
| 布局对与物理布局 | `srcLayout`/`dstLayout`/`physicalDstLayout`/`consumerContract`（§2.2/§6.1） |
| Layer 1 分派 | `VMIUnifiedDispatchRule` 的 priority/guard/legacyOp/renameAttr（§3.1） |

发射模板是**数据不是代码**：它声明"发哪些指令、以什么顺序"，不声明如何迭代 part/chunk、
如何建立掩码、如何计算地址。

### 8.2 不可声明（留在共享过程库，由 TD 数据驱动执行）

下列算法与 op/shape 无关，由所有规则共用，只以 TD 记录 + anchor 绑定（shape、layout、
§4.1 的 bindings）为参数，**不得**按 op 复制。**执行者**（哪段代码/生成物负责）如下：

| 过程 | 职责 | 执行者（落地物，P1.0 前置件） |
|---|---|---|
| 循环骨架 | 按 `mult` 展开 part/chunk 迭代，绑定 N/G/F/s/L/K | `lib/PTO/Transforms/VMI/VMIRuleInterpreter.cpp`（新增） |
| 掩码建立 | ensure/create mask、粒度选择、`pmode` 处理 | 同上 + 现有 `VMIMaskGranularityAssignment` |
| 地址运算 | offset、lane/block stride、vlds/vsts dist、物理 carrier | 同上 + 现有地址分析 |
| 规范化 | 相邻 `vbitcast` 折叠、pack/unpack 配对消除、CSE、死步骤删除 | `VMILayoutFold.cpp`（既有），由解释器调用 |
| 候选选择与失败回退 | ruleKind/priority 排序、`NotPriceable` pending、无法物化时的回退 | Gen A 的 `enumerateCandidates` + `VMILayoutPlanner` |

**执行者落点（F14/§8 修复）**：解释器与过程库计划落在
`lib/PTO/Transforms/VMI/VMIRuleInterpreter.{h,cpp}`（新文件）；Gen B 生成的 drive
入口 `lowerRule_<RuleId>` 在 `build/.../VMIRuleLoweringDispatch.gen.inc`；被迁移 op
的 `VMIToVPTO` pattern 体迁移后只保留 `return lowerRule_<RuleId>(state, anchor);`。

**P1 进入前提（P1.0，显式依赖）**：上述新文件与过程库必须在 P1 前的一个独立 PR
（P1.0）落地并接入构建；本设计只定义其职责与接口，不实现。若 P1.0 未落地，§7.5 的
P1 验收不可执行——旧稿把它们称为"本设计不实现"，却同时把 drive 模式列为 P1 前提，
属于无出处的验收；此处把 P1.0 定为显式前置件，消除该矛盾。

### 8.3 形态：规则库 = TD 数据 + 共享解释器；禁止每 op 手写发射

~~~text
lowering(op, anchor) =
    for R in candidates(op, anchor) by priority:
        if not shapeMatch(R) or guardFails(R): continue
        bindings = bind(R, anchor)                // 共享
        steps    = eval(R.emit, R.mult, bindings) // 共享：循环/掩码/地址
        steps    = normalize(steps)               // 共享：bitcast/CSE/pack-unpack
        if canMaterialize(steps): return steps
    fallback()                                    // 共享
~~~

**禁止每 op 手写发射（normative）**：某 op 的规则迁移（phase 门禁）后，不得再保留该 op
的 per-op 手写指令序列；`VMIToVPTO` pattern 体只能调用共享过程库，Layer 1 的 `if` 链
（`VMI/VMILowerUnifiedToLegacy.cpp:1166-1229`）由生成的 dispatch 表替代。

### 8.4 迁移完成度度量（每 phase 必须输出）

每个 phase 结束时必须输出**可机检**的度量（不接受人工宣称），并写入 phase 记录。
所有量都由**符号扫描 + manifest 比对 + 既有测试结果**机械产出，**不依赖运行时逐次发射
记录**（旧稿 `R_td = E_td/E_total` 需要运行时计数，不可机械产出，作废）。定义：

- **scope**：本 phase 声明的 op 集合（P1 = §7.4 的 op），来自 `migration_manifest`。
- **migration manifest**（机器可读，入库）：每个 scope op 一条，字段
  `{op, rules[], owner_tu, forbidden_symbols[], forbidden_registrations[], required_drive_entry}`。
  例：`{op: pto.vmi.extf, owner_tu: P10, forbidden_symbols: [OneToNVMIExtFOpPattern],
  required_drive_entry: lowerRule_<RuleId>}`（完整清单见 §7.5）。
- **`H_op`**（残留手写发射路径数）：`|{op in scope : 任一 forbidden_symbols 在编译单元/
  注册表出现}|`；目标 **0**。产出者：`--check-no-handwritten-emit` 的符号扫描。
- **`H_sym`**（双轨残留符号/表项数）：`|forbidden_registrations ∩ 模式注册表|`；
  目标 **0**。产出者：dump 模式注册表并与 manifest 比对。
- **`C_fwd`**（行展开覆盖率）：`|union_R (Exp(R) ∩ Exp(row))| / |scope 内 Exp(row)|`
  （§6.6）；目标 **100%**。产出者：`--check-coverage --hand-rows`。
- **`E_equiv`**（行为等价）：`1` 当且仅当 golden lit 全绿 ∧ `--check-drift` 全绿 ∧
  assign/lower IR 逐字节等于归档基线 ∧ compute_y1 不回归，否则 `0`；目标 **1**。
  产出者：lit + `--check-drift` + 基线 diff。
  **归档基线（N4）**：[baseline/README.md](rulebase-td-skeleton/baseline/README.md)
  （基线 commit 9e4e8b6ab；Tn = 617/573/44；失败集
  [baseline/lit-vmi_new-Tn.fails.txt](rulebase-td-skeleton/baseline/lit-vmi_new-Tn.fails.txt)）。
  可判定判据：lit/vmi_new discovered=617 且失败集 ⊆ 归档失败集（无新增失败）。
- **`R_td`**（TD 驱动发射占比，改为 op 级、可机械产出）：`|{op in scope : 模式注册表中该
  op 的唯一入口是 required_drive_entry}| / |scope|`；目标 **100%**。产出者：
  `--emit-migration-metrics` 读注册表 dump + manifest。P0 基线：`R_td = 0`、
  `H_op = |scope|`。

**`--check-no-handwritten-emit` 的可判定判据**：它做且只做两件事，全部基于 manifest，
不试图"读懂函数体"：
1. **符号缺席**：对 scope 内每个 op，`forbidden_symbols` 中的符号在 `owner_tu` 及其注册
   点均不存在（`nm`/模式注册表 dump 断言缺席）。
2. **唯一入口**：模式注册表 dump 中该 op 的入口恰为 `required_drive_entry`
   （`lowerRule_<RuleId>`）。该入口由 Gen B 按**固定模板**
   `Interp::run(ruleTable[RuleId], state, anchor, procedureLib)` 生成，所以"入口只调用
   `Interp::run`"由生成器**构造保证**；检查器只比对注册表条目与该 `required_drive_entry`
   字符串，**不读取任何手写函数体**（消除"只调用 Interp::run"与"不试图读懂函数体"的冲突）。
   旧的 per-op pattern 类已删除（由判据 1 的符号缺席判定）。

因为 drive 模式下 op 专属指令序列只可能存在于 TD 数据里，**删掉 per-op pattern 类后内联
序列无处可放**；所以判据 (1)+(2) 即可判定"无手写内联序列"，无需源码级 AST 分析。旧稿
不可判定，正是因为它同时保留了旧 pattern 类、只做符号名扫描。

phase 完成条件（与 §7.5 五条一一对应）：scope 内
**`H_op = 0` ∧ `H_sym = 0` ∧ `C_fwd = 100%` ∧ `E_equiv = 1` ∧ `R_td = 100%`**。

---

## 9. 风险与未决

1. **手写 emitter 与模板的耦合**：P0 由 Gen B 断言 + Gen C golden（§4.2/§4.3）；
   P1 起迁移范围内删除手写发射，改由解释器执行模板（§7.5/§8.3）。解释器/过程库是
   **P1.0 显式前置件**（§8.2）；未落地则 P1 验收不可执行。
2. **代价系数版本化**：alpha/beta/gamma/delta 只在 TD def `ChainSurchargeV7`（单一来源）；
   更新必须新建 evidence 版本并重跑 Gen C。
3. **spine-scoped 行的存废**：port plan §2.2 倾向删 spine 分析；本稿标 spineOnly。
4. **G6 ODS 文案**：文档层，单独小 PR。
5. **生成器实现语言**：MLIR TableGen 后端最自然；备选独立 Python 解析器。
6. **cost 结构性不可修（F7，P1 前）**：§19.179 已证静态加权不能修细粒度判据选反；
   本稿把 cost 定位为"保持既有选择（zero-diff）"，不宣称改善排序；§4.1 单一口径落地。
7. **P1 剩余收口（F6/F9/F10/F11/F13/F14）**：
   - F6：Gen B 断言补步骤总数/连续性并在 assertions CI 跑。
   - F9：mult 必须写全并加 MConst/SumOverParts；禁止生成器隐式缩放。
   - F10：absorb 改为消费者谓词。
   - F11：guard 自由串 -> typed 谓词；legacyOp -> list；evidence -> VMIEvidence 引用。
   - F13：端口/变参/mask 端口模型仅作后续类草图（第一类不需要）。
   - F14：残留第二源表（§5）随各阶段收口。
8. **F15-F20**：doc/skeleton 漂移用 schema-lint（doc wins 机器化）、A/B 已收口、
   表清单已补（§1.1）、tblgen 冒烟已列入 P0、schema_version/evidence 版本/golden corpus/
   生成索引与 lit 命名已定义（§4）、oracle 阶段切换已定义（§7.2）。

---

## 附录 A. 与外部设计日志的对应（背景，非锚点）

> 下表 §19.x 来自**外部**设计日志（主仓分支 `feature/vmi-layout-decision-layers`），
> **不在权威树内、不参与 `--check-anchors`**；仅作背景对照。若要作为事实来源，须先
> 复制进权威树并在 anchor manifest 注册。

| 设计日志 | 本设计落点 |
|---|---|
| §19.171/19.172/19.173 1:1 SAT 不压实 | §6.1；R_TF_32_16_C_LS2 |
| §19.174 四臂 617/573/44 | §7.2 P1 门禁；树内归档 baseline/README.md（N4） |
| §19.175 extraParts 口径失效 | §4.1 候选而非唯一判据 |
| §19.176 vsts +1 / vintlv +6 | §6.4 CostVstsOcc / CostVintlv v1 |
| §19.178 五类单价表 | §6.4；免费标记；作 evidence 不参与求和；系数单一来源 `ChainSurchargeV7`（§4.1） |
| §19.179 加权结构性不可修 | §9.6；cost 定位为 zero-diff |
| §19.180 total 应留第一层 | §7.2 不改层序 |
| §19.181 cls 现场核对 | §6.5 absorbsLayout 证据 |

## 附录 B. 术语表

| 术语 | 含义 |
|---|---|
| Layer 1 / Layer 2 | unified->legacy 分派层 / legacy 布局-发射层 |
| Gen A / B / C | solver 表 / lowering 断言（P0）与驱动（P1）/ 一致性测试 |
| p | 源物理 part 数（arity_dense） |
| c | 源物理 chunk 数 |
| 免费标记 | 不占向量执行槽的 emit 步骤（§19.178） |
| 链附加费 | cost_chain = 4*#vor + 2*#(vintlv+vdintlv)（V7） |
| solverVisible | 规则是否进入 Gen A 合法性/代价表 |
| golden oracle | P0 冻结的手写 emitter 实际输出（独立于 R.emit） |
| ruleKind | legal / illegal / identity / alternative |
| phase | P1/P2/P3…；本阶段是否覆盖该规则 |
| 声明 / 过程边界 | TD 数据（声明）与共享解释器（过程）的职责划分（§8） |
| 共享过程库 / 解释器 | 展开循环、掩码、地址、规范化、候选回退的通用过程，由 TD 数据驱动（§8.2） |
| H_op / H_sym / C_fwd / E_equiv / R_td | 残留手写发射路径 / 双轨残留符号 / 行展开覆盖率 / 行为等价 / TD 驱动发射占比（§8.4，与 §7.5 一一对应） |
| migration manifest | scope op 的 forbidden 符号/注册项与 required drive 入口清单（§8.4） |
| base / 链附加费 | cost_base = base(非免费动态指令数)；cost_chain = 4*#vor + 2*#(vintlv+vdintlv)（V7） |
| assert 模式 / drive 模式 | P0 断言手写发射 / P1 起解释器按 TD 规则驱动发射（§4.2） |

## 附录 C. 修订记录（F1-F5/F8/F12 + 砍简）

| 项 | 修订 |
|---|---|
| F1 | 头部定死权威树/commit；**新增锚点语法（alias + symbol + regex）与表 A、判定报错表、`--freeze-anchors`**；修 `P10:1684` 为 VUnzip（vzip `:1732`）；删除权威树内不存在的 design log 路径引用 |
| F2 | **删除 1:1/计数口径**，改为"每条手写行 -> >=1 规则且规则并集覆盖该行全部 op 展开"（§6.6）；补 9 条真实缺失行（16->32 d2->d4、group-slot 家族）进骨架；删除捏造行 R_XF_8_32_D2_D4（legal:156 实为 8->16 d2->d4） |
| F3 | 负规则去掉自写诊断；新增 typed `VMIProhibition`（probe + 实现诊断串），三条负规则挂 prohibition；诊断对齐 P6:1936 / SolverQueries:201,207 / Bitcast.inc:141 |
| F4 | 加 AnyLayout/SameAsSrc + **四条 identity 挂 `G_SameWidth`**；`R_BC_WIDENING_C` 挂 `G_WidthChanging`；确立 **identity 优先于 widening** 的候选排序 + `--check-candidates` |
| F5 | P0 冻结手写 emitter 输出为 golden IR oracle；Gen C 期望从 golden 读；加步骤总数/连续性断言 |
| F7 | **单一来源**：只保留 `base + 链附加费`（V7 式）求和，定义 base=1/非免费动态指令；stepCost 降为 evidence；系数只在 `ChainSurchargeV7` |
| F8 | 加 typed VMICostFormula intrinsicCost + preferencePenalty；`F_GroupSlotWiden` 补 numGroups 绑定；给 `NotPriceable` 明确接口落点与语义（§4.1） |
| F12 | VMIUnifiedDispatchRule 加 priority + legacyOp list；修 FP_TRUNC guard 为 src>dst && is_float；加 `--check-dispatch` |
| 砍简 | 删 VMIOpDag/VMIPort、rule.costAttr、rule.evidence 自由串（改 VMIEvidence list）；A/B 只留 A + alternativeOf；Gen B P0 assert、P1 drive；4 schema 文件合并为 1；P1 最小子集锁定 |
| §8/§7.5 本轮收敛 | §8.2 补**执行者**（VMIRuleInterpreter/Gen B drive 入口）与 P1.0 前置件；§8.4 度量改为**可机械产出**（manifest/符号扫描/注册表 dump），删掉运行时 `R_td=E_td/E_total`；§7.5 五条与 §8.4 五指标一一对应（H_op/C_fwd/E_equiv/H_sym/R_td）；给 `--check-no-handwritten-emit` 可判定判据 + 迁移 op 符号清单；消解 §7.5 item1 与 P10 保留 VUnzip/VZip 的冲突（按 op 限定 scope） |
| 声明/过程边界 | 新增 §8（可声明/不可声明、形态 = TD 数据 + 共享解释器、禁止每 op 手写发射、迁移完成度度量）；§7.5 新增 P1 验收项；§4.2 Gen B 改为 P0 assert / P1 drive |
| N1（宽度对） | `VMIEmitRule` 增 `srcBits`/`dstBits`（位置配对；空=关系型），63 条规则逐条填全；候选 match-key 增宽度对，核验列出的同键冲突消除 |
| F4 收口 | 增 `rank` **TD 字段**（identity0 < legal1 < alternative2）；`--check-candidates` 改为静态唯一性 + 探针唯一性，失败即拒 |
| F2 收口 | 增 `handRows` 行级覆盖源；定义 `(srcBits,dstBits)->Exp(rule)`、`Exp(row)`、行级正/反向覆盖；新增 `--freeze-hand-rows`/`--hand-rows`（schema+冻结 manifest 在 `coverage/`） |
| N2 | `E_Pack.free` 1->0（以 §19.178 免费清单与 CostVpack=7 的事实为准） |
| N3 | §7.2 的"逐行 diff=0"改为实例级合法性等价，去掉与 §6.6 撤销 1:1 的冲突 |
| N4 | 归档 Tn 617/573/44 + 44 条失败集到 `baseline/`，§7.2/§8.4/附录 A 引用 |
| N5 | §2.8 示例改用真实 `EvCastTables`/`EvP10`/`EvP6` + `handRows`，删除悬空 `EvCastTables130` 等 |
| N6 | identity 秩升为 TD `rank` 字段 |
| N7 | §8.4 判据步骤 2 改为注册表字符串比对 + 生成器构造保证，消除"读函数体"矛盾 |
| N8 | R_XF_16_32_LS2_C shape 改 `ShCastChunk1`，与 §6.3.1 chunk<1> 一致；非 chunk<1> 实例列入后置清单 |
| cost/emitCount | `cost_base` 不消费 `rule.emitCount`；理由（per-step free/kind 不可分摊）写入 §2.4/§4.1 |
| N9（phase 收口） | `VMIEmitRule`/`VMIUnifiedDispatchRule` 增 **TD `phase` 字段**（63 条 Layer 2 + 13 条 Layer 1 全填）；定义 **行 phase 派生** `phase(row)=min{p: Rules_{≤p} 覆盖 Exp(row)}` 与分阶段 100%（§6.6.3）；Layer 1 明确 **8 是 P1、13 是文件总数**（§3.1/§7.4）；G_NoMergePmode **8→13**（§6.5）。旧"每条 P1 行 vs 引用规则 phase"的 17 处报告作废 |
| F4 收口（rank/探针） | 增 `VMIRankOf` def 与 `RankOf(identity)=0 < legal=1 = illegal=1 < alternative=2`，断言全函数可判；探针唯一性闭合：**探针含 dst、shape 有限绑定、胜出按 (rank,priority,RuleId) 极值唯一、静态键含 packedClass**；Layer 1 允许 guard 重叠但 priority 必须唯一（§3.2）|
| F2/Exp 闭合 | §6.6 重写：定义 `Ops2/Classes/Bits/Λ/Σ` 有限论域、关系型宽度取全、`Exp(rule)`/`Exp(row)` 集合式、`Ops(row)` 由 oracle 派生（`tableOps` 只作 provenance）、`Exp(rule) ⊆ Exp(row)` 与并集覆盖的机械判定；schema 升 `vmi-hand-rows/2`（增 `elementCount`/`ops`/`coverageReady`/`phaseRule`），pinned manifest 补回 **23 条 elementCount**、按派生重算 **22 条 phase**；第①步 freeze 工具 5 条验收口径（§6.6.2）|
| F2 行归位 | 新增 **R_TF_BF16_F32_CC**（P2，truncf c()->c() BF16F32）承接 high:122/legal:144/preferred:75-77/preferredLS:109-111；16 条"P1 无引用"行挂到 7 条 P1 + 9 条 P2 规则；10 条"仅 P2 引用"的 P1 行归 P2；`R_TF_32_16_C_LS2` 移除语义不相交的 preferredLS:109-111（§6.6）|
| N3 收口（oracle） | 指名合法性 oracle：`getCastLayoutFacts` / `getSameWidthCastLayoutFact` / `getBitcastLayoutFactsForLayout`；`TableLegal=∪_{alias=legal}Exp(row)` ∪ 等宽/bitcast anchor；判据 `∀cell∈U: LegalOracle(cell) ⇔ cell∈TableLegal`（表外即 illegal 的双向定义，§7.2）|
| minor 修正 | `CostVcvt.linearity` free→one-time（与 `E_Cvt*.free=0`、免费清单一致，§6.4/TD）；anchor manifest 标注**节选范围（11 条）与 alias 域**及 `CastTables.inc:NN`→子表别名解析规则（头部）；`--freeze-hand-rows --commit <sha> <out>` 统一（§4.4/§6.6）|
| emitCount 关账 | 27 条多步规则全部显式 `emitCount`（含 MAdd 混合式）；单步规则豁免=缺省唯一 step.mult；生成器对多步缺失报错（§2.4/§4.1）|
