<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI 发射表示法规范（G3，形态 A：数据流级）

> **状态更新（2026-10-12）**：本文的 `emitExpr`/`ForEach` 规范是历史设计，
> 不再是当前实现目标。当前方向改为 TableGen 原生 `DagInit` + 构建期静态计划；
> 旧文档保留用于解释为何放弃私有字符串 DSL，最新契约和正反实测见
> [static-plan-slot-contract-findings.md](static-plan-slot-contract-findings.md)。

> 状态：**规范 + 3 条真实样例 + 检查器设计；不落 .td、不改产品代码、不改生成产物**。
> 本文只改文档。所有 schema/语法块都是"将来要存在"的锚点，不是可编译的 TableGen。
>
> **表示法决定（DEC-7，owner=user，已批准）**：形态 **A（数据流级）**——
> 叶子 = 真实 op（`Pset`/`Vcvt`/`Vor`/`Load` 等）带 typed 参数；组合 = **dag**
> （参数顺序即顺序，不需要 `Seq`）；共享 = **let 绑定**（值名，引用即关系）；
> 重复 = 只保留一个量化构造 **`ForEach<domain>`**，仅用于大小随绑定而定的 domain；
> 数量与 arity 用**派生性质检查**（折叠组 `#Vor == #parts-1`、陈述的叶子 `part` ∈ 合法集、
> `stepCount == 1 + ResultChunks·(乘项)`）；**分支与变体不进表达式**，留在规则层（不同变体即不同规则）。
> 记录见 `tools/vmi-rulegen/data/process/decisions.json` 的 `DEC-7-REPRESENTATION`。
>
> **表示法修订（DEC-8，owner=user，已批准）**：过程式发射改为**记录级字段 `emitFunc`**
> （+ `funcReason` 说明），**表达式语言里不再有过程式 `Escape` 算子**；一条规则
> **exactly-one-of { `emitExpr`（声明式）, `emitFunc`（过程式） }**。
> `emitFunc` 与 memory 既有的 `procedure` 字段**同形**，故两张规则表统一到同一字段面。
> 表达式语言的叶子收敛为：**真实 op**（`Pset`/`Vcvt`/`Vor`/`VLoad`/`VStore`/…）
> + **唯一量化 `ForEach<domain>`** + **`let` 绑定**。记录同见 `DEC-8-EMITFUNC`。
>
> **发射策略（DEC-9，owner=user，已批准）**：**不设数量上限、不要求配额**。**默认必须**用
> 数据流 DAG（`emitExpr`）表达每条 `executable` 规则；某条规则或某个结构族**表达不了**时，
> **必须上报用户**（规则 id、cell、失败原因、可选方案与代价），由用户决定**批准一个 `emitFunc`**
> （并把该名字登记进 `decisions.json` 的 `approvedEmitFuncs`）或扩展词表/换设计。
> **未获批准不得写 `emitFunc`**（检查器 `E_EMITFUNC_UNAPPROVED`），**禁止静默 fallback**
> 到既有过程。`DEC-10` 由此收敛：混合规则同样"能 dag 就 dag，不能则上报"，**不引入 `Call`
> 叶子**（留作扩展点）。`DEC-11`（独立可读性评审）**仍为 open**。
>
> **词表收敛（DEC-12，owner=user，已批准）**：概念越少越好，**任何一个概念（domain/视图/叶子算子）
> 都必须有至少一条真实规则作为存在理由**，否则不进闭集。据此：删除 `Chunks` domain（在
> `sourceCount == resultCount` 时与 `ResultChunks` 等价，只增加歧义、不增加表达力）；`SourceChunks`
> 从闭集移出、改为“按需新增”（当前 0 条规则使用；出现必须按源侧迭代的规则时再引入，并引用该规则）；
> `ResultChunks` 保留（31 条在用）；GS 的循环 domain 定名 **`GSChunks`**（DEC-14-GS-DOMAIN-NAME 由
> `CarrierParts` 改名，语义与按需状态不变；`CarrierParts` 仅作历史名，备选名 `GroupCarrierParts`/
> `GSParts` 一并记为历史；`Groups`/`Slots`/`slots`/`laneStride` 只作布局事实，不作循环 domain）。
> 记录见 `DEC-12-CONVERGENCE` 与 `DEC-14-GS-DOMAIN-NAME`；§1.4 与 `gs-vocabulary-proposal.md` §2.1 同步。
>
> **检查器落地（本轮）**：`form_a.py` 把 DEC-12 落成三个集合——**闭集**
> `BINDING_DOMAINS = {ResultChunks}` 与 `CANONICAL_TRACE_OPS`（trace 实测的叶子 op + `Pset`）；
> **按需** `ON_DEMAND_DOMAINS = {SourceChunks, GSChunks}` 与 `ON_DEMAND_LEAVES = {Vpack, Vsts}`
> （声明时红，分别是 `E_DOMAIN_ON_DEMAND` / `E_LEAF_ON_DEMAND`，并说明所缺触发）；
> **已删除** `Chunks`（红 `E_DOMAIN_UNKNOWN`）。`Vdup` 的 `kind` 因 `[VMI-RE]` step 无 kind 字段而
> **未验证**（§3.5 第 11 条）。GS 视图三拼写（`gs*` / `gsfit(s)` / `GS_IDENT_2_4_8`）在形态 A 视图层
> 已同为 `kind=gs`，但工具侧合并会改匹配语义，列为待用户裁决（§8 第 8 条）。
>
> **决策沿革（如实记录）**：DEC-6 曾批准 (b) 三层形态（具名 plan + typed 参数 / TD 内嵌块 /
> C++ plan 库）。DEC-7 将其**取代**：形态 B（具名 plan、指令级）被判定"读不懂"不采用；
> 实验形态 I（`Seq/Split/Merge/PerChunk/ForEachPart/Reorder`）保留"关系写在规则内"的取向，
> 但去掉自造算子，收敛为本规范的形态 A。(b) 与 I/II 的全文留在 git 历史与
> `readability-experiment*.md`，**不再是本文前提**。
>
> **设计输入边界（硬约束）**：只以
> `tools/vmi-rulegen/data/process/requirements.json`（311 条）、
> `[VMI-RE]` trace（`tools/vmi-rulegen/data/process/emission-inventory.json`）与 TD 源
> `lib/PTO/Transforms/VMI/rules/**` 为输入。`isolation-register.json`、`design-gaps.json`、
> `evidence-classification.json` 中的 `ISO-*`/`GAP-*`/`detail`/`workaround` 条目**不作为本文前提**，
> 本文不引用任何 `ISO-*`/`GAP-*` 作为理由。
>
> **REQ id 重定基注记（G0/G1，commit `e46bf796c`）**：本文引用的要求 id 已在 G0/G1 刷新后按
> 311 条 `requirements.json` 重定基，旧 id（`REQ-4909`、`REQ-4852`、`REQ-5868` 等）**均已失效**，
> 不再指向本文所指的规则。按规则名 + cell 重新锚定：
> `RULE:R_TF_32_8_D4_C`（`pto.vmi.truncf`，32→8 bit，`D<4> → C`）→ 当前条目 `REQ-5908`；
> `RULE:R_GSLOT_GS`（`group_slot_load`，`gs*`）→ 当前条目 `REQ-5851`。
> 新 `REQ-5925` 现指 `RULE:R_TI_16_8_C_LS2`，与本规范此前所指无关。
> `R_XF_16_32_LS2_C` 在 311 条中仍**无任何 REQ（RULE/BRANCH 均无）**，本文如实标注。
>
> **未执行项（不得冒充）**：独立可读性评审（≥3 名未读过 `VMIRuleEmitter.cpp` 的工程师）
> **尚未执行**；语义对账检查器**尚未实现**；`emitFunc` 审批词表 `approvedEmitFuncs` 初始为
> **空**（`DEC-9` 已批准"逐名审批、无上限"的策略，但**尚无任何 `emitFunc` 获用户批准**）。
> 因此本文**不得宣布 G3 完成**（见 §8）。阅读对象：改规则/排错的编译器工程师、
> 审规则的 reviewer、迁移期做等价核对的工程师。

---

## 0. 一页速览

形态 A 把一条规则的发射声明写成**一张真实 op 的数据流图**，而不是一张有序 token 表、也不是
一个具名 plan 引用。

| 维度 | 形态 A 的答案 |
|---|---|
| 叶子 | 真实发射 op：`Pset`/`Vcvt`/`Vor`/`Vbitcast`/`Vintlv`/`Vzunpack`/`Vsunpack`/`Vdup` …，带 typed 参数；`Vpack`/`Vsts` **按需**（§1.3） |
| 组合 | dag（let 链即拓扑序；边 = 值引用；**无** `Seq`） |
| 共享 | `let %v = …`，同一值名可被多处引用（引用即消费关系） |
| 重复 | 唯一量化构造 `ForEach<domain, %i>`；**仅**合法于大小随绑定而定的 domain |
| 默认/例外 | **默认 `emitExpr`**（数据流 DAG）；`emitFunc` 是**需用户逐名批准的例外**，**无数量上限、无配额**（DEC-9） |
| 过程式 | 记录字段 `emitFunc = "<ProcName>"`（+ `funcReason`），**名字须 ∈ `approvedEmitFuncs`**，产出边界步 `call/<proc>`；**不是**表达式算子 |
| 声明式/过程式 | 每条规则 **exactly-one-of { `emitExpr`, `emitFunc` }** |
| 数量/arity | **派生**：陈述的叶子 `part` ∈ `View(layout, ratio, s)`（空 `part` = `UNIT`，不校验）、折叠组 `#Vcvt == #parts`、`#Vor == #parts-1`、`stepCount == f(domains)` |
| 分支/变体 | 不进表达式；不同变体 = 不同规则（规则层字段不变） |
| 权威载体 | 规则自身的 `emitExpr`，或用户批准的 `emitFunc`（恰好一个）；`emitCount` 删除、`evidence` 降级为 provenance |
| 新增工程 | 语义对账检查器 `--check-declared-emitted`（§3）**+** C9 独立入口 `--check-emitfunc-approval`（读 `approvedEmitFuncs`） |

一句话：**cell 与"发什么"默认都写在 TD 的一棵真实 op 数据流里；重数与 arity 靠派生性质核对；
遇到讲不清的结构序列，先按 §7 上报用户，只有拿到批准的 `emitFunc`（名字登记在
`approvedEmitFuncs`）才准把整条规则登记为 `emitFunc` + `funcReason`；未批准的过程式发射一律变红。**

---

## 1. 表示法（形态 A）

### 1.1 语义对象：数据流 DAG

一条规则的 `emitExpr` 表示一张**有向无环数据流图**：

- **节点** = op 实例（真实发射 op，§1.3）；
- **边** = 值引用：节点 B 的某个操作数引用节点 A 绑定的值名，即"A 的值被 B 消费"；
- **共享** = 同一个名字被多个节点引用（例如一个 `Pset` 掩码被同一 chunk 的多次 `Vcvt` 消费）；
- **顺序** = 由 def-use 关系诱导的偏序；文本按 **let 链**（A-normal form）书写，文本序是一个
  合法的拓扑序，也是 emit 的落地序。

**为什么不需要 `Seq`**：`Seq(a, b)` 只是"把两个节点按书写顺序排起来"。在 let 链里，
"书写顺序"已经由绑定顺序给出，而"数据依赖"由值引用给出；再引入 `Seq` 只会得到一个
与引用关系可能不一致的第二顺序源。规则样例（§2）里没有一处需要 `Seq`。

**掩码等无数据输出的 op 怎么排**：`Pset` 产出 `Mask` 值，`Vcvt`/`Vor` 把它作为操作数消费，
于是"先建掩码、再用掩码"由边自然表达，不需要隐式状态或 `Seq`。

### 1.2 语法

```text
decl       ::= "emitExpr" "=" expr                                  // 声明式（二选一）
             | "emitFunc" "=" IDENT "funcReason" "=" STRING          // 过程式（二选一）
expr       ::= "let" %v "=" node ";" expr    // 绑定（共享）
             | node                           // sink（表达式末节点）
node       ::= leaf | foreach
leaf       ::= OP "(" [ arg { "," arg } ] ")" // 真实 op 实例
foreach    ::= "ForEach" "<" dom "," %i ">" expr
arg        ::= %v                             // 值引用（边）
             | %i                             // domain 下标
             | LIT                            // typed 字面量：bits=N | part=P | dist=D
```

约束：

1. **exactly-one-of**：一条记录必须且只能给 `emitExpr` 或 `emitFunc` 之一；两者都给或都不给
   即 `E_EMIT_FORM`。给 `emitFunc` 时必须给非空 `funcReason`（`E_FUNCREASON_MISSING`）、
   过程名必须是已注册引用（`E_FUNCREF_UNKNOWN`），**且该名字必须出现在
   `decisions.json.approvedEmitFuncs` 中**（否则 `E_EMITFUNC_UNAPPROVED`；DEC-9）。
   未获用户批准时**不得**用 `emitFunc` 兜底，必须先走 §7 的上报流程。
2. **作用域**：操作数只能引用当前作用域内、且文本上更早绑定的名字（`ForEach` 体是新作用域，
   可引用外层名字，例如 prologue 掩码）。未绑定/后绑定即 `E_FREE_VALUE`。
3. **typed 参数**：每个叶子按 §1.3 的签名收参数；参数名必须存在、类型必须一致、必填必须给、
   不得重复。缺参/多参/类型错在解析期失败。
4. **叶子是真实 op**：`OP` 必须属于 §1.3 的封闭词汇表（"闭集"）；不得写入 `Split`/`Merge`/
   `Seq`/`Reorder` 一类的自造算子，也不得写入 `Call`/`Escape` 一类的边界算子（理由见 §1.7；
   `Call` 叶子按 `DEC-10`（由 `DEC-9` 收敛）**不采纳**，仅留作扩展点）。
5. **`ForEach` 只准绑定相关 domain**：`dom` 必须属于 §1.4 的 domain 闭集，且标记为
   `bindingDependent` 且非 `structural`；否则 `E_STATIC_FOREACH`/`E_STRUCTURAL_FOREACH`。

### 1.3 叶子算子与 typed 参数（闭集 + 按需）

**准入（DEC-12）**：叶子进入**闭集**的唯一理由是有真实发射实例。`emission-inventory.json`
实测闭集（全库 165 路径 / 538 步；复现见 §9）：

```text
{ call, pto.pset_b8, pto.pset_b16, pto.pset_b32, pto.vcvt, pto.vor,
  pto.vbitcast, pto.vintlv, pto.vdintlv, pto.vzunpack, pto.vsunpack, pto.vdup }
```

`call` 是 `emitFunc` 规则产出的**边界步**（§1.6），**不是** `emitExpr` 的叶子；其余
（含 `pto.pset_b{8,16,32}`）各有 ≥1 条 trace 实例。检查器以 `form_a.py` 的
`CANONICAL_TRACE_OPS` 为闭集权威，任何不在其中、也不在按需表里的叶子报 `E_LEAF_UNKNOWN`。

**按需（有 `VMIEmitStep` step def、0 条 `[VMI-RE]` 实例；声明时 `E_LEAF_ON_DEMAND`）**：

| 叶子 | 依据 | 缺口 |
|---|---|---|
| `Vpack` | `pto.vpack` step def（`VMICommon.td:319`） | 0 条 trace 实例；出现时必须引用那条规则作为存在理由 |
| `Vsts` | `pto.vsts` step def（`VMICommon.td:323`） | 0 条 trace 实例；出现时必须引用那条规则作为存在理由 |

`pto.vlds`/`pto.addi` 只有 cost 属性（`:410,413`）而无 step def，故不进任何集合。
DEC-8 的叶子收敛即本表：**真实 op + `ForEach` + `let`**；`VLoad`/`VStore`（`pto.vlds`/`pto.vsts`）
按同一门槛处理——`Vsts` 目前按需，`Vlds` 尚无 step def。

| 叶子 | typed 参数 | 产出 | 发射 op | 语义（一句话） |
|---|---|---|---|---|
| `Pset` | `bits ∈ {8,16,32}` | `Mask` | `pto.pset_b{bits}` | 建立 `bits` 位全真掩码 |
| `Vcvt` | `part ∈ Part`（可空） | `VReg` | `pto.vcvt` | 按 part 做一次类型转换 |
| `Vor` | —（二元） | `VReg` | `pto.vor` | 把两个 partial 按位或折成一个结果 |
| `Vbitcast` | —（单目） | `VReg` | `pto.vbitcast` | 位重解释为 source view |
| `Vintlv`/`Vdintlv` | — | `VReg`×2 | `pto.vintlv`/`pto.vdintlv` | 2 进 2 出交错/解交错 |
| `Vzunpack`/`Vsunpack` | — | `VReg` | `pto.vzunpack`/`pto.vsunpack` | 零/符号扩展解包 |
| `Vdup` | `kind ∈ {ZERO, BROADCAST, IOTA}`（**未验证**：trace step 只有 `(op, part)`，5 条实例只见 `pto.vdup`，kind 不可对账；见 §3.5 第 11 条） | `VReg` | `pto.vdup` | 物化种子/常量 |

`Part` 的取值就是 trace 里 `vcvt` 实际用到的 `part` 字段：`{EVEN, ODD, P0, P1, P2, P3}`。

**语义模式参数不进叶子**：`rounding`/`saturate`/`laneStride` 是**规则层的变体/布局事实**
（由 `variant`/`srcLayout`/`srcBits` 决定），不是表达式的 typed 参数。表达式只描述**结构**
（哪些 part、几次折叠、几个 chunk），不重复声明模式。这直接落实"分支与变体不进表达式"。

### 1.4 domain 闭集 + 按需

**原则（DEC-12）**：任何一个概念（domain/视图/叶子算子）都必须有**至少一条真实规则**作为
存在理由；没有实例的概念**不进闭集**。

**闭集（唯一可作 `ForEach`）**：

| domain | 下标含义 | 大小表达式 | 绑定相关？ | 结构性？ | 可作 `ForEach`？ |
|---|---|---|---|---|---|
| `ResultChunks` | 结果物理 chunk | `resultCount`（绑定的 `resultTypes` 数） | 是 | 否 | 是 |
| `GSChunks` | group-slot packet 的**物理载体 part** | `numGroups / slots`（= `P`；`part = g / slots`） | 是 | 否 | 是 |

`ResultChunks` 与 `GSChunks` 是当前的两个闭集 domain：前者由 dag cast 规则在用；后者由 DEC-15
（owner=user）解禁后的 7 条单骨架 GS 规则在用（§9）。

**按需（识别但未准入；声明时 `E_DOMAIN_ON_DEMAND` 并说明所缺触发）**：

| domain | 下标含义 | 大小表达式 | 当前实例 | 准入触发 |
|---|---|---|---|---|
| `SourceChunks` | 源物理 chunk | `sourceCount`（绑定的 `sourceParts` 数） | **0 条规则** | 出现“必须按源侧迭代”的规则时，引用那条规则作为理由 |

`GSChunks` 是 GS 物理载体循环的现行名字（DEC-12 定名 `CarrierParts`，DEC-14 改名 `GSChunks`；再原名为
`Groups`）；DEC-15（owner=user）批准解禁后它已进入闭集，由 `R_XF_16_32_GS` 等 7 条单骨架 GS 规则
作为其实例理由。历史名/备选名 `CarrierParts`（已被 `GSChunks` 取代）、
`GroupCarrierParts`/`GSParts` 仅作沿革记录。

**已删除（DEC-12；声明时 `E_DOMAIN_UNKNOWN`）**：

- `Chunks`：公共 chunk（`zip_equal`）。在 `sourceCount == resultCount` 时它与 `ResultChunks` 等价，
  只增加歧义、不增加表达力，故删除；需要按结果物理 chunk 迭代时一律写 `ResultChunks`。

**布局事实（不是 domain，不参与 `ForEach`；出现在 `ForEach<…>` 报 `E_STRUCTURAL_FOREACH`）**
（见 `gs-vocabulary-proposal.md` §2.1）：

- `Groups`（group 数 `numGroups`）、`Slots`（`slots ∈ {1,2,4,8}`；TD 类
  `GS<g,slots,laneStride>` 的 `slots` 参数绑定的就是它）、`laneStride`（lane stride；同类的
  `laneStride` 参数绑定的就是它）只进 mask 与尺寸计算；它们不是循环 domain，不得出现在
  `ForEach<…>` 里。
- **命名统一（DEC-13.2）**：本规范与 TD 一律用机器字段名 `slots` 与 `laneStride`。依据：
  `VMICommon.td:205-206` 的
  `class GS<int g, int slots, int laneStride = 1> : VMILayoutPattern<"group_slots", 1, slots, laneStride>`
  把 `slots` 绑到 `slots` 字段、`laneStride` 绑到 `laneStride` 字段；inventory 的 `shape` 字段名也是
  `slots`/`numGroups`/`laneStride`（`sources.py:428`）。TD 参数改名属纯重命名，生成表逐字节不变。

规则：

- **细胞静态重复一律展开（unroll）**，例如 `ratio = srcBits/dstBits = 4` 的 4 个 part 就写 4 个
  `Vcvt`。这样做是故意的：声明里的步数**肉眼可数**，而 `ratio`/`part 集`/`arity` 由 §3 检查，
  抄错立刻变红。若把 `ratio` 造成第二个 `ForEach`，就出现两个"重数声明"。
- `GSChunks` 是绑定相关的闭集 domain（DEC-15）：一个 GS cell 用
  `ForEach<GSChunks, %p>` 每个物理载体 part 发一次 `Vcvt`（或 unpack/bitcast 链）；
  多骨架规则按 DEC-16 收紧 `gs*` 匹配后拆 def，每个 def 只保留一套骨架。

### 1.5 叶子 `part` 的合法集

**`part` 是 `Vcvt` 的叶子参数**（可空；空 = `UNIT`），不是规则级视图。它的**合法取值集**
由 `(layout, 元素位宽比 ratio, lane-stride)` 诱导：检查器对每个**陈述了** `part` 的叶子校验其
取值属于该 cell 的合法集；`part` 为空的叶子记为 `UNIT` 且不做任何 `part` 校验。
`ratio = max(srcBits, dstBits) / min(srcBits, dstBits)` 给出**规范 part 列表**；layout
携带的 lane-stride（规范名 `laneStride`，TD 形式参数写作 `s`，如 `LS<s>`、`DLS<f,s>`）
决定每个 chunk 取列表里**每隔 `laneStride` 个**的 part。
这就是发射器 `VMIRuleEmitter.cpp` 的 part 事实：`evalNarrowWithParts` / `evalTruncIFactorBody`
读 `parts[partIndex * resultLaneStride]`，`evalPackedWidenLaneStrideSingle` /
`evalExtUIDenseLane` / `evalLaneStrideSingleVcvt` 取单 part，`extFactorParts` 为 stride-2 的
dense split 源取 `{P0,P2}`。视图来自现有 `VMILayoutPattern`（`VMICommon.td:192-228`）：

| 维度 | part 集（有序） | 说明 |
|---|---|---|
| `ratio == 1`（同宽 `C`） | `{UNIT}` | 连续，不切分 |
| `ratio == 2` | 规范列表 `{EVEN, ODD}` | 2x 关系（`D<2>` 与 2x lane-stride） |
| `ratio == 4` | 规范列表 `{P0, P1, P2, P3}` | 4x 关系（`D<4>` 与 4x lane-stride） |
| lane-stride `s > 1`（`LS<s>` / `DLS<f,s>`） | `{列表[i·s] : 0 ≤ i < len(列表)/s}` | 每 chunk 取每隔 `s` 个：2x/s=2 → `{EVEN}`；4x/s=4 → `{P0}`；4x/s=2 → `{P0,P2}` |
| 无 lane-stride（`C` / `D<f>` / `BD<f>`） | 规范列表全取 | 解交错/块解交错不额外选 part |
| GS 结构视图（TD `GS<g,slots,laneStride>` / `GSFit<s>` / `GS_IDENT_2_4_8`） | 每个物理载体 part 的**首个子元素**：ratio 2 → `{EVEN}`、ratio 4 → `{P0}`；ratio 4 且 laneStride 2 → `{P0,P2}` | DEC-13.1 把三个工具侧拼写合并为唯一原子 `gs*`（`sources._canon_anonymous` 全部投影为 `gs*`，`domains.expand_layout_atom` 只保留 `gs*` 展开）；DEC-15 解禁后 GS 视图可枚举：GS packet 把 group slot 放在 lane 上，故每个载体 part 只转换自身的首个子元素，而不是 dense 的完整 part 列表（`gs-vocabulary-proposal.md` §2.2） |
| `AnyLayout` / `SameAsSrc` | 通配，lane-stride 未知 | 空 `part` 的叶子直接接受；陈述了 `part` 的叶子无法判定，`E_PART_UNDECIDABLE`（§1.8 停手上报） |

**叶子 `part` 合法性**：每个**陈述了** `part` 的 `Vcvt` 的取值必须 ∈ 该 cell 的
合法集（`View(layout, ratio, s)`）；未陈述 `part` 的叶子不做校验。例如 `R_TF_32_8_D4_C`
（4x，无 lane-stride）的 4 个 `Vcvt` 用 `{P0,P1,P2,P3}`，通过；`R_TF_32_8_D2_LS2`（4x，
lane-stride=2）取 `{P0,P2}`，通过；写成 `P1`（不在合法集）则 `E_PART_VIEW_MISMATCH`。
折叠组仍要求 `#Vcvt == #parts` 与 `#Vor == #parts-1`（§3.4 C3）；发射序列仍与
`[VMI-RE]` trace 逐项对账（C7），所以叶子 `part` 抄错由 C2 与 C7 双重报错。

### 1.6 `emitFunc`（记录级过程式发射，需用户批准的例外）

记录（rule）在两种发射形态里**恰好给一个**，且**默认必须是声明式**：

- **声明式 `emitExpr`（默认）**：§1.1–§1.5 的数据流 DAG（真实 op + `ForEach` + `let`）。
  每条 `executable` 规则**先按此表达**；DEC-9 已批准**不设数量上限、不要求配额**，
  所以"规则多/表达式重复"不构成改用 `emitFunc` 的理由。
- **过程式 `emitFunc = "<ProcName>"`（例外）**：仅当整条规则（或它所属的结构族）**无法**
  用闭集 DAG 表达，且用户**已按 §7 流程批准**该名字时才合法：

```text
emitFunc   = "GroupSlotLoad";        // 名字必须 ∈ decisions.json.approvedEmitFuncs
funcReason = "group-slot address/mask materialization depends on
              numGroups/slots/source_group_stride; outside the closed grammar";
```

- **与 memory `procedure` 统一**：`emitFunc` 与 memory 既有的 `VMIMemoryRule.procedure`
  **同形**（类型化注册过程引用 + 人类可读理由），因此 `VMIEmitRule` 与 `VMIMemoryRule`
  收敛到**同一字段面**，不再各有一套"具名过程"写法。
- **语义**：整条规则由注册过程产出；trace 上表现为**边界步** `call/<ProcName>`（过程体的
  逐 group 物化、地址/掩码算术都不进闭集、也不在 trace 里逐步出现）。
- **约束**：exactly-one-of（§1.2 约束 1）；`funcReason` 非空；过程名已注册；**过程名已经用户
  批准**。违规分别是 `E_EMIT_FORM`、`E_FUNCREASON_MISSING`、`E_FUNCREF_UNKNOWN`、
  `E_EMITFUNC_UNAPPROVED`。
- **审批（DEC-9）**：`emitFunc` 是**用户逐名批准**的例外，合法名字集合就是
  `decisions.json.approvedEmitFuncs`（初始为空）。检查器报告**两件事**：已批准的 `emitFunc`
  名单，以及**未在名单里却被使用的 `emitFunc`**（后者直接红）。**无数量上限、无配额**；
  DEC-3 的 per-family 上限不再作为本表示法 `emitFunc` 的判定依据（见 §7）。
- **禁止静默 fallback**：表达不了时**不得**直接改写为 `emitFunc` 让检查器放过；必须先按 §7
  上报（规则 id、cell、失败原因、可选方案与代价），等待用户决定：批准该 `emitFunc` /
  扩展词表 / 换设计。检查器不知道"是否上报过"，它只认 `approvedEmitFuncs`。
- **过程体不可对账**：边界步只证明"调用了正确过程"；内部序列由过程语义 oracle + 测试覆盖。
  这是形态 A 的既定强度，不是缺陷，但必须如实写进读者预期（§3.5 第 1 条）。

### 1.7 为什么不引入 `Seq`/`Split`/`Merge`/`Reorder` 等自造词

1. **叶子必须等于发射事实**。读者拿到的 `[VMI-RE]` trace 就是真实 op 序列；如果表达式里出现
   `Split`/`Merge`/`Reorder`，读者要先学一层翻译才能和 trace 对上。形态 A 让表达式的叶子
   与 trace 的叶子**同词**。
2. **`Seq` 会制造第二个顺序源**。顺序在 let 链里已由绑定顺序 + 值引用共同给出；再加 `Seq`，
   两处不一致时无法判断谁是权威——这正是旧 `emit` 列表漂移的成因。
3. **`Split`/`Merge`/`Reorder` 承载的是派生量**。part 数来自 `ratio`，arity 来自 `|part 集|-1`，
   结果序来自 layout。把它们写进表达式，等于把同一事实声明两遍（一遍算子，一遍 cell），
   违背"同一事实不允许两个权威载体"。形态 A 改为**派生 + 检查**：`arity == ratio-1`、
   `part 集 == 视图`、`stepCount == f(domains)`。
4. **只保留一个量化构造**。`PerChunk` + `ForEachPart` 是两套重数语义；形态 A 收敛成
   `ForEach<domain>` 一个，且只服务于"细胞定不了大小"的 domain，静态重复一律展开。
5. **分支/变体本就不该进表达式**。不同 `variant` 是不同规则；把它塞进表达式就会重新引入
   条件语法（旧列表做不了这件事，也正是它欠指定的原因）。
6. **过程边界是记录字段，不是表达式算子**。把过程写成表达式算子会让"过程"与"真实 op 叶子"
   混在同一层语法里，并迫使表达式语法携带过程理由与审批。DEC-8 把过程式发射上提为记录级
   `emitFunc`，DEC-9 再把它收紧为**须用户逐名批准的例外**：表达式语法层只剩真实 op、
   `ForEach`、`let`；过程内部由注册过程负责，边界只在 trace 里表现为 `call/<proc>`。

`let`/`ForEach` 都不是自造语义：`let` 对应现有 `let`/`value name` 绑定写法，
`ForEach` 对应发射器里的真实 `for` 循环。结构过程边界改由**记录字段 `emitFunc`**
（与 memory 的 `procedure` 同形）承载，不再进入表达式语法。

### 1.8 表达不了则上报（DEC-9 强制流程）

若某条规则（或某个结构族）无法用 §1.1–§1.5 的 DAG 表达，作者**必须**输出一份上报，而**不是**
写 `emitFunc`。上报至少含四段：

```text
rule id   : R_GSLOT_GS
cell      : op="group_slot_load", resultLayout="gs*", guard="getGroupSlotLoadLayoutFact"
why       : numGroups/slots/source_group_stride 驱动地址与掩码物化，闭集无算术/分支语法
options   : (a) 批准 emitFunc "GroupSlotLoad"（代价：过程体不可对账，见 §3.5 第 1 条）
            (b) 扩展词表（代价：新增 op/domain 及其 ISA 语义证据）
            (c) 换设计（代价：拆规则或改 cell 覆盖）
recommend : 待用户选择；作者不得自行批准
```

用户答复后：批准 `emitFunc` 就把**过程名**写入 `approvedEmitFuncs` 并在规则里使用；批准扩展
词表就更新 §1.3/§1.4；换设计就改 cell/规则拆分。**在写进 `approvedEmitFuncs` 之前，规则里
出现 `emitFunc` 一律红（`E_EMITFUNC_UNAPPROVED`）**——不存在"先写着、以后再补批准"的通道。

---

## 2. 三条真实规则样例（形态 A）

完整 cell / trace / 求值 / 未表达边界见
[附录 C：形态 A 三条完整样例](representation-spec-form-A-samples.md)。本节给摘要。

### 2.1 `R_TF_32_8_D4_C`（纯 `emitExpr`，窄化：let mask 加 Vor(Vcvt 四个)）

- **cell**（`VMICastConvertRules.td:484-500`）：`pto.vmi.truncf`，32→8 bit，`D<4> → C`，
  `PC_F32ToDenseFP8`，无 variant。
- **表达式**：
  ```text
  let %ms = Pset(bits=32);
  ForEach<ResultChunks, %c> {
    let %mr = Pset(bits=8);
    let %p0 = Vcvt(part=P0, src=%src[%c], mask=%ms);
    let %p1 = Vcvt(part=P1, src=%src[%c], mask=%ms);
    let %p2 = Vcvt(part=P2, src=%src[%c], mask=%ms);
    let %p3 = Vcvt(part=P3, src=%src[%c], mask=%ms);
    let %f0 = Vor(%p0, %p1, mask=%mr);
    let %f1 = Vor(%f0, %p2, mask=%mr);
    let %r  = Vor(%f1, %p3, mask=%mr);
  }
  ```
- **发什么（可推导）**：`ratio = 32/8 = 4` ⇒ 源视图 `D<4>` part 集 `{P0..P3}`；
  每个结果 4 个 `Vcvt` + `4-1=3` 个 `Vor`；
  `stepCount = 1 + ResultChunks·(1 + 4 + 3) = 1 + 8·ResultChunks`。
- **为什么（证据 + 要求 id）**：`D<4>` 的 4 个交错 part 各一次窄化；`Vor` 把 4 个 partial 折成
  1 个连续结果；prologue `Pset(32)` 供所有 `Vcvt`，per-chunk `Pset(8)` 供 `Vor`。
  认证：`RULE:R_TF_32_8_D4_C`（`pto.vmi.truncf`，32→8 bit，`D<4> → C`；当前条目 `REQ-5908`，
  原 `REQ-4909` 已随 G0/G1 重定基失效）+ `REQ-0167/0168/0172/0174/0176/0178`（该规则当前 6 个
  BRANCH，注意这些是共享签名，须在 G4 重新绑定到本规则的变体/重数）。
- **[VMI-RE] trace**：`pto.pset_b32, pto.pset_b8, pto.vcvt P0, P1, P2, P3, pto.vor ×3`
  = **9 步**，`occurrences=3`，测试 `test/lit/vmi_new/vmi_layout_rematerialize_relation.pto`。
  代入 `ResultChunks=1` ⇒ 9，一致。

### 2.2 `R_XF_16_32_LS2_C`（纯 `emitExpr`，宽化：ForEach chunk 加 Vcvt part=Even，无 Merge）

- **cell**（`VMICastConvertRules.td:104-122`）：`pto.vmi.extf`，16→32 bit，`LS<2> → C`，
  `PC_Float`，`shape=ShCastChunk1`，`variant="high"`，`priority=90`。
- **表达式**：
  ```text
  let %m = Pset(bits=16);
  ForEach<ResultChunks, %c> {
    let %v = Vcvt(part=EVEN, src=%src[%c], mask=%m);
  }
  ```
- **发什么（可推导）**：宽化视图 `LS<2>` ⇒ 每 chunk 一个 `EVEN` `Vcvt`；**无 merge**
  （每 chunk 直接得到一个结果，arity=0）；`stepCount = 1 + ResultChunks`。
- **为什么（证据 + 要求 id）**：`sourceCount == resultCount` 的 `zip_equal`（
  `VMIRuleEmitter.cpp:1331-1362`）逐物理 chunk 一次 `EVEN`；`LS<2>` 是 lane-stride 视图。
  `sourceCount == resultCount` 时源侧与结果侧 chunk 数相同，故 domain 写 `ResultChunks`
  （DEC-12 已删除 `Chunks`）。**认证：权威 311 条中该规则 0 条 REQ**；8 个 lit 用例只因
  op/layout 间接命中。
- **[VMI-RE] trace**：3 条路径 `2 / 3 / 5` 步（`Pset(16)` + `Vcvt EVEN` ×`1/2/4`），
  `occurrences = 6/5/2`。代入 `ResultChunks = 1/2/4` ⇒ `2/3/5`，一致。

### 2.3 `R_GSLOT_GS`（纯过程式：`emitFunc = "GroupSlotLoad"`；**审批状态：待批准**）

- **cell**（`VMIMemoryRules.td:24-29`）：`op = "group_slot_load"`，`resultLayout = "gs*"`，
  `guard = getGroupSlotLoadLayoutFact`，无 variant。
- **记录（无 `emitExpr`，纯 `emitFunc`）**：
  ```text
  def R_GSLOT_GS : VMIMemoryRule {
    op = "group_slot_load";  resultLayout = "gs*";
    guard = "getGroupSlotLoadLayoutFact";  variant = "";

    emitFunc   = "GroupSlotLoad";  // 审批状态：待批准（DEC-9）——不在 approvedEmitFuncs
    funcReason = "group-slot address/mask materialization depends on
                  numGroups/slots/source_group_stride; outside the closed grammar";
  }
  ```
- **发什么（可推导）**：单条边界步 `call/GroupSlotLoad`；`stepCount = 1`；过程体
  （逐 `numGroups` 物化地址 + 掩码 vload，`slots∈{1,8}` 两条路径）**不进闭集、不在 trace**。
- **为什么（证据 + 要求 id）**：地址算术依赖 `numGroups`/`slots`/`source_group_stride`，闭集语法
  不可表达，故按 §7/DEC-9 上报并**申请**把**整条规则**登记为 `emitFunc` + `funcReason`。
  **本样例审批状态为"待批准"**：`"GroupSlotLoad"` 不在 `approvedEmitFuncs`，它只是上报/登记格式
  的示例，除非用户明确批准，否则不得视为已生效的例外。认证：`RULE:R_GSLOT_GS`（`group_slot_load`，`gs*`；当前条目 `REQ-5851`，原 `REQ-4852` 已失效）。
- **[VMI-RE] trace**：`call / GroupSlotLoad` = **1 步**，`occurrences=21`，9 个测试；
  与边界一致，过程体正确性靠过程 oracle + 测试（§3.5 第 1 条）。

---

## 3. 语义对账检查器（形态 A 的唯一新增工程）

### 3.1 名称与范围

- **检查名**：`--check-declared-emitted`（沿用稳定名），含子检查 `C0–C9`；
  `--check-emitfunc-approval` 是 C9 的独立入口（同一实现，便于单独卡审批）。
- **作用域**：每条 `executable` 规则；先判发射形态 **exactly-one-of { `emitExpr`, `emitFunc` }**，
  再对 `emitFunc` 判**用户批准**。`emitExpr` 规则走 DAG 对账；`emitFunc` 规则只走形态/理由/
  注册引用/审批与边界步检查，过程体不对账。`C0–C6/C9` 静态可跑（不需要 trace）；
  `C7/C8` 需要 `[VMI-RE]` trace。
- **目标**：给定**声明**与**trace**，判定 trace 是否实现了声明的数据流。

### 3.2 预备定义

- `EMITFORM(R)` → `emitExpr` | `emitFunc`；exactly-one-of（§1.6）。
- `FUNC(R)` → `emitFunc` 的注册过程名（仅过程式规则有）。
- `APPROVED_EMITFUNCS` → `decisions.json.approvedEmitFuncs` 的集合（用户批准的例外名单；
  初始为空）。它是 `emitFunc` 合法性的**唯一**权威，不是计数/配额。
- `PARSE(emitExpr)` → 数据流 DAG；节点带 `(op, typed tags, operands)`。
- `UNROLL(D, b)` → 用 domain 大小 `b` 展开 `ForEach`，按绑定顺序拓扑排序，得到叶子实例序列
  `[(op, part), …]`。
- `SYMBOLIC_STEPCOUNT(D)` → 以 domain 大小为变量的多项式 `f`（如 `1 + 8·ResultChunks`）。
- `VIEW(cell)` → 叶子 `part` 的合法有序集（§1.5）。
- `RESULT_GROUP(D)` → 为同一 sink 产出而折叠的一组 `Vcvt`+`Vor` 节点。

### 3.3 判定算法（伪码）

```text
CHECK_DECLARED_EMITTED(rule R, trace paths P):
  # ---- 形态：exactly-one-of（C0/C9）----
  assert exactly one of {R.emitExpr, R.emitFunc} set    else FAIL E_EMIT_FORM
  if R.emitFunc != None:                                # 过程式：无 DAG 可对账
    assert R.funcReason not empty                       else FAIL E_FUNCREASON_MISSING
    assert R.emitFunc in PROCEDURE_REGISTRY             else FAIL E_FUNCREF_UNKNOWN
    assert R.emitFunc in APPROVED_EMITFUNCS             else FAIL E_EMITFUNC_UNAPPROVED
    for p in P:
      assert p.steps == [("call", R.emitFunc)]          else FAIL E_EMITFUNC_BOUNDARY
    REPORT approvedEmitFuncs and unapproved uses        # 无上限、无配额（§7/DEC-9）
    return OK                                           # 过程体内部不对账（§3.5）

  D <- PARSE(R.emitExpr)

  # ---- 静态：可接纳性 ----
  for n in D.nodes:
    if leaf(n):
      assert n.op in LEAF_VOCAB          else FAIL E_LEAF_ON_DEMAND (on demand) / E_LEAF_UNKNOWN
    if ForEach(n):
      assert n.domain in DOMAIN_SET      else FAIL E_DOMAIN_ON_DEMAND (on demand) / E_DOMAIN_UNKNOWN
      assert n.domain.bindingDependent              else FAIL E_STATIC_FOREACH
      assert not n.domain.structural                else FAIL E_STRUCTURAL_FOREACH
  for use of %v in D:
    assert %v bound earlier in the same/outer scope else FAIL E_FREE_VALUE

  # ---- 静态：派生性质（数量与 arity）----
  V <- VIEW(R.cell)                       # (layout, ratio, lane-stride) legal part set
  for g in RESULT_GROUP(D):
    parts <- { n.part or UNIT | n in Vcvt(g) }
    for n in Vcvt(g) with n.part != None:
      assert V != None                              else FAIL E_PART_UNDECIDABLE
      assert n.part in V.partSet                    else FAIL E_PART_VIEW_MISMATCH
    if |Vor(g)| > 0:                                # only a folding group folds
      assert |Vcvt(g)| == |parts|                   else FAIL E_PART_COUNT_MISMATCH
      assert |Vor(g)|  == |parts| - 1               else FAIL E_ARITY_MISMATCH
  f <- SYMBOLIC_STEPCOUNT(D)

  # ---- 静态：mask 绑定一致使用 ----
  for m produced by Pset(pi):
    assert consumers(m) == valueConsumersInScope(D, m) else FAIL E_MASK_SCOPE
    # 且每个 Vcvt/Vor 的 mask 操作数必须指向某个 Pset 值

  # ---- trace 对账（逐观测路径）----
  for p in P:
    b <- SOLVE_BINDING(D, p)   # 解 domain 大小使 |UNROLL(D,b)| == p.stepCount
    if b == None:                                  FAIL E_TRACE_SHAPE (no binding fits)
    seq <- UNROLL(D, b)
    assert seq == p.steps   # 逐项 (op, part) 相等；不等附首个差异
                                                   else FAIL E_TRACE_SHAPE
    assert p.stepCount == EVAL(f, b)               else FAIL E_STEPCOUNT_FORMULA

  # ---- 实例覆盖 ----
  seen <- union over p of p.steps
  for inst in D.leafInstances:
    assert (inst.op, inst.part) in seen            else FAIL E_INSTANCE_MISSING
  return OK
```

`SOLVE_BINDING`：domain 大小都是 `p.stepCount` 的仿射函数（当前观测到的取值为
`{1,2,4,8,…}`），故直接反解；解不唯一时枚举并取使 `seq == p.steps` 的那个，全不匹配即
`E_TRACE_SHAPE`。

### 3.4 子检查、方法与失败语义（全部默认失败，非零退出）

| # | 检查名 | 输入 | 方法 | 失败语义 |
|---|---|---|---|---|
| C0 | `emit-form-and-leaf-vocabulary` | 静态 | exactly-one-of { `emitExpr`,`emitFunc` }；`emitFunc` 需非空 `funcReason`、名字已注册**且已批准**；`emitExpr` 的每个叶子 op ∈ §1.3 闭集 | `E_EMIT_FORM` / `E_FUNCREASON_MISSING` / `E_FUNCREF_UNKNOWN` / `E_EMITFUNC_UNAPPROVED` / `E_LEAF_UNKNOWN: R_X declares 'Split'` / `E_LEAF_ON_DEMAND: R_X declares 'Vpack'` |
| C1 | `domain-admissibility` | 静态 | ForEach 的 domain ∈ §1.4 闭集且绑定相关且非结构；按需 domain 给 `E_DOMAIN_ON_DEMAND`，已删除的 `Chunks` fall through 到 `E_DOMAIN_UNKNOWN` | `E_STATIC_FOREACH` / `E_STRUCTURAL_FOREACH` / `E_DOMAIN_ON_DEMAND` / `E_DOMAIN_UNKNOWN` |
| C2 | `leaf-part-legality` | 静态 | `part` 是叶子参数：每个**陈述了** `part` 的 `Vcvt` 取值 ∈ `VIEW(layout, ratio, s)`（§1.5）；`part` 为空的叶子不做校验；通配 cell 上的空 `part` 直接接受，非空 `part` 停手报 `E_PART_UNDECIDABLE`；折叠组还要求 `#Vcvt == #parts`，未合并宽化不判 | `E_PART_VIEW_MISMATCH` / `E_PART_UNDECIDABLE` / `E_PART_COUNT_MISMATCH` |
| C3 | `merge-arity` | 静态 | 折叠组（`#Vor > 0`）：`#Vor == #parts - 1`；未合并宽化（`#Vor == 0`）不判 | `E_ARITY_MISMATCH` |
| C4 | `stepcount-formula` | 静态+trace | `p.stepCount == EVAL(f, b)` | `E_STEPCOUNT_FORMULA: declared 1+8n, trace 5` |
| C5 | `mask-binding-scope` | 静态 | mask 只在绑定作用域内被消费；mask 操作数是 `Pset` 值 | `E_MASK_SCOPE` |
| C6 | `value-resolution` | 静态 | 每个操作数先定义后使用 | `E_FREE_VALUE` |
| C7 | `trace-skeleton` | trace | `emitExpr`：`UNROLL(D,b) == p.steps`（逐项 op+part）；`emitFunc`：`p.steps == [call/<func>]` | `E_TRACE_SHAPE`（附首个差异）/ `E_EMITFUNC_BOUNDARY` |
| C8 | `instance-presence` | trace | 每个声明叶子实例至少出现在一条路径（`emitFunc` 规则跳过） | `E_INSTANCE_MISSING` |
| C9 | `emit-func-approval`（`--check-emitfunc-approval`） | 静态+trace | `emitFunc` 的 proc/reason 已注册**且名 ∈ `approvedEmitFuncs`**；输出**已批准 `emitFunc` 名单**与**未批准却被使用的 `emitFunc`** | `E_FUNCREF_UNKNOWN` / `E_FUNCREASON_MISSING` / **`E_EMITFUNC_UNAPPROVED`**；**不设数量上限、不判定配额**（DEC-9） |

**实现状态（诚实标注）**：C0–C9 已由 `tools/vmi-rulegen/vmi_rulegen/form_a.py`
（`--check-declared-emitted` / `--check-emitfunc-approval`）与 `form_a_scan.py`（`--scan-form-a`）
实现；C5–C8 的不可判情形见 §3.5。其余
`--check-candidates`/`--check-coverage`/`--check-td-legality`/`--check-escape-budget`/`--check-classification`/`--check-registries`
不参与数据流对账。

### 3.5 检查器判不了的情形（需人工或探针）

1. **`emitFunc` 过程体内部序列**：trace 只有边界 `call/<proc>`；地址/掩码/逐 group 物化不可见。
   过程体**不可对账**，必须由过程语义 oracle + 针对性测试覆盖（`R_GSLOT_GS` 的 9 个用例只证明
   边界；含 `vmi_to_vpto_gs1_consumer_matrix.pto`，但 trace 不记录 `slots`，无法证明
   `slots=1`/`slots=8` 两条内部路径都被覆盖）。
2. **操作数身份（SSA 边）**：当前 `[VMI-RE]` 步只有 `(op, part)` 两个字段
   （实测 538/538 步都只有这两键），**没有**操作数引用。所以"某个 `Vcvt` 具体消费了哪个
   `Pset` 值"无法与 trace 对账；检查器只能核对**声明内部**的引用解析与 mask 作用域，
   以及 trace 的**产出/消费计数与先后**。要完整判定需扩展 trace（记录操作数 id）或
   由发射器导出数据流——这是一个**探针/工程改动**，不是纯文档能补的。
3. **折叠树形状**：`Vor` 可结合/可交换，trace 不记操作数，故只能核对 `Vor` 的**条数与顺序位**，
   不能核对具体的二元折叠树（左折 vs 平衡树）。
4. **语义/数值正确性**：rounding/saturation/饱和/异常值等由变体字段 + golden/E2 覆盖，
   数据流检查器不判。
5. **变体选择**：某个 cell 命中哪条规则属于规则层；检查器假定规则已被选中。
6. **未观测绑定/domain 取值**：没有 trace 路径覆盖的 domain 大小（如 `ResultChunks=8`）无法对账；
   71/122 cast 规则**无 trace**，是真实缺口。
7. **通配 cell 上的叶子 `part`**：`part` 是叶子参数，空 `part` 在任何 cell（含
   `AnyLayout`/`SameAsSrc`）直接接受且不校验；陈述了 `part` 的叶子在通配 cell 上无法判定其
   合法集，以 `E_PART_UNDECIDABLE` 停手上报（§1.8），不再要求先 concretize 整个 cell。
8. **物化步骤的必要性**：`Vdup` 零种子/常量掩码是硬件必需还是实现残留，检查器无法判定。
9. **源下标算术**：发射器的 `sourceIndex = partIndex·resultCount + chunk`（
   `VMIRuleEmitter.cpp:2026-2028`）是 executor 的 domain→part→source 映射，形态 A 不写它，
   检查器也不判它；它属于"执行器由 domain/view 派生"的部分。
10. **掩码位宽语义**：检查器核对声明的 `bits` 与 trace 的 `pset_b{bits}` 相等，
    但不判该位宽对硬件是否"正确"（需要 ISA 语义证据）。
11. **`Vdup` kind**：`[VMI-RE]` step 只有 `(op, part)`，没有 kind 字段；5 条 `pto.vdup` 实例只
    看得到 op，看不到 `ZERO`/`BROADCAST`/`IOTA`。检查器不判 kind（§1.3 标为**未验证**）；
    要判需扩 trace 记录 `kind`，或让 `pto-tblgen` 在 canonical `emit-expr.json` 里带上绑定（§4.3）。

---

## 4. 与既有字段的关系

### 4.1 `emit` / `emitCount` / `evidence` / `handRows` 在 A 下的处置

| 现有字段 | 处置 | 形态 A 的替代载体与理由 |
|---|---|---|
| `emit : list<VMIEmitStep>` | **替代（升级）** | 换成 `emitExpr`（形态 A 数据流）。有序 token 表既不能表达嵌套/重数/引用，运行时又 0 消费者且**已写错**（`R_TF_32_8_D4_C.emit` 5 token vs 真实 9 步）；保留第二份声明会重建"双声明不一致" |
| `emitCount : dag` | **删除** | `stepCount` 由 `SYMBOLIC_STEPCOUNT(emitExpr)` **派生**；留下它就有两个重数权威 |
| `evidence : list<VMIEvidence>` | **降级** | 保留为规则级 **provenance**，检查器**不读**；正确性输入只有 `(cell, emitForm, trace)`（`emitForm` = `emitExpr` 或 `emitFunc`） |
| `handRows : list<string>` | **删除** | 位置化血缘改由 cell 覆盖关系承担；不作 rule 字段、不作检查输入 |
| `procedure : string`（memory） | **并入 `emitFunc`** | 与 `emitFunc` **同形**（类型化注册引用 + `funcReason`），两张规则表统一到同一字段面；不再是自由字符串 |
| `variants` / `variant` | **保留** | 规则层；**不同变体即不同规则**，保证表达式无分支 |
| `guards`/`ruleKind`/`prohibitions`/`srcLayout`/… | **保留** | cell 与合法性事实，不变 |

`emitExpr` 与 `emitFunc` **互斥且穷尽**，但**不等权**：`emitExpr` 是默认写法，`emitFunc` 是
须用户逐名批准的例外（DEC-9，`approvedEmitFuncs`）。`emitFunc` 承接原先需要过程式写法
（含 memory `procedure`）的发射，`emitExpr` 只留数据流闭集。

补充：G6 已删除的 8 个零消费者字段（`absorbsLayout` 等）**不回补**；形态 A 不需要它们。
`executable`/`solverVisible`/`rank`/`phase` 仍是**派生量**（原文如此），不新增独立声明。

### 4.2 projected field 1800 的处置路径（A 下）

1. **schema 落地后重跑 G0 抽取**：`emit`（换成 `emitExpr`）、`emitCount`、`handRows` 的
   projected 条目消失；`evidence` 从"被检查的声明"降为 provenance，其条目改记 `detail`。
2. **新字段（`emitExpr`/`emitFunc`/`funcReason`、domain/view 标签）**：补一个**生成器侧变异探针**
   （改 TD 表达式或过程名 → 重跑 `pto-tblgen` → 断言生成表/派生检查变化）。按白名单，
   生成器检查**非独立**，只能记 `detail`，**不得**升为 requirement。
3. **变为派生的字段**（`stepCount`）：不再作为字段存在，条目消失。
4. 在重抽与探针完成前，这些条目保持 `gap`，**阻断 G4**；不允许默认当"生成器元数据"通过。

### 4.3 执行器与生成器侧需要的改动概览（不实现）

| 落点 | 形态 A 需要的改动 |
|---|---|
| ODS/TD | `VMIEmitRule.emit`（list）→ `emitExpr`（dag/typed 表达式）**或** `emitFunc`+`funcReason`（exactly-one-of，且 `emitFunc` 须 ∈ `approvedEmitFuncs`）；删 `emitCount`、`handRows`；`evidence` 降级；memory 的 `procedure` 并入 `emitFunc` |
| `pto-tblgen`（`VMIRuleTableEmitter`/`VMIRuleMemTableEmitter`） | `emitExpr` 序列化成 DAG（节点 + 边 + typed tags）；`emitFunc` 投影为过程名 + `funcReason`；两者写进 `.gen.inc` 并产出 canonical `emit-expr.json` 供检查器读 |
| `VMIRuleDecl`/`VMIRuleMemDecl` | 增加 `emitExpr`/`emitFunc` 句柄；两者 exactly-one-of（不再有 flat step 数组） |
| `evalEmit`（`VMIRuleEmitter.cpp:3114`） | 把 rule-id if 链 + 28 个 `eval*` 过程换成**通用数据流解释器**：绑定 cell/binding → 走 DAG → 产出 `VMIRuleEmitPlan`；`emitFunc` 规则按过程名分派到既有 C++ 过程 |
| trace 发射（`[VMI-RE]`） | **可选探针**：给 step 增加操作数 id，才能把 §3.5 第 2 条从"判不了"变成"可判" |
| `tools/vmi-rulegen` | 新增 `--check-declared-emitted`（C0–C9）与 C9 入口 `--check-emitfunc-approval`；读 `decisions.json.approvedEmitFuncs`；取代 (b) 计划里的 `--check-plan-*`（本就未实现） |
| 规则粒度 | 发射器里按变体/形状分派的不同序列，**必须拆成不同规则**；规则数增加是记账变化，不是行为变化 |

---

## 5. 可读性验收（3 条真实规则 × 3 问）

问题：**Q1 cell**；**Q2 发什么**（由表达式可推导的步数与 arity）；**Q3 为什么**（证据与要求 id）。
口径：**cell + 数据流表达式 + [VMI-RE] 实测可读**。

| 规则 | Q1 | Q2 | Q3 | 需读 C++ | 独立评审 |
|---|---|---|---|---|---|
| `R_TF_32_8_D4_C` | ✅ | ✅（`1+8n`，n=1→9） | ✅ | 否 | **未执行** |
| `R_XF_16_32_LS2_C` | ✅ | ✅（`1+n`，n=1/2/4→2/3/5） | ✅（无 REQ，证据缺） | 否 | **未执行** |
| `R_GSLOT_GS` | ✅ | ⚠️ 仅边界步（`emitFunc` 过程体不可见；审批待定，§7） | ✅ | 否 | **未执行** |

**诚实结论**：作者自审 3/3 可答；`R_XF_16_32_LS2_C` 缺 REQ 认证，`R_GSLOT_GS` 的 Q2 只能到
边界步。**独立读者验收（≥3 名未读过 `VMIRuleEmitter.cpp` 的工程师）尚未执行**，
`readability-acceptance/2026-10-08-g3-readability.md` 的读者表仍为空；
故本规范**不得宣布 G3 完成**。

---

## 6. 风险与代价

### 6.1 语义对账检查器的实现量级估算

| 组件 | 内容 | 估工（1 人） |
|---|---|---|
| 表达式载体 | `pto-tblgen` 侧序列化 DAG + 检查器侧加载/解析（复用 TableGen 类型检查） | 1.5–3 d |
| domain/view 派生 | §1.4/§1.5 闭集与 `VIEW(cell)`、`ratio` 推导 | 1–2 d |
| 符号求值 | `UNROLL` + `SYMBOLIC_STEPCOUNT` + `SOLVE_BINDING`（观测 domain 取值 `{1,2,4,8,…}`，仿射可解） | 2–3 d |
| trace 对账 | trace 加载、骨架逐项比对、mask 作用域、`emitFunc` 边界步 | 2–3 d |
| CLI/诊断/负向测试 | `--check-declared-emitted`、差异定位、每类失败一个负向用例 | 2–3 d |
| **合计** | | **≈ 8–14 d** |

量级判断：这是 G3 的**唯一新增工程**，占 DEC-5 预算（18–35 d）的约 1/3–1/2；其中 trace 对账
依赖 §3.5 第 2 条的探针才能做到"操作数级"，若只做结构级可提前 1–2 d 交付。

### 6.2 表达式复制 vs plan 复用的取舍（13 条 lane-stride）

实测：`evalLaneStrideSingleVcvt` 承接 **13 条**规则
（`R_{XF,TF}_*_C_LS2` 族；`emission-inventory.json` 的 `handlers[]` 可复现该计数）。

| 维度 | 形态 A（复制表达式） | 形态 B/II（具名 plan 复用） |
|---|---|---|
| lane-stride 规模 | 13 × ~3 行 ≈ **39 行**（每条自包含） | 1 个 plan + 13 × 2–4 行参数 |
| 共享语义改动 | 改 13 处 | 改 1 处 plan/C++ |
| 权威 | 规则自身表达式（单一） | plan 页成为第二权威；C++ plan 还带指令级序列 |
| 漂移防线 | `C2/C3/C4` 按 cell 派生校验；抄错即红 | 依赖 plan 页是否可求值 |
| 新增同形规则 | 复制表达式 + 改 cell | 绑同一 plan |

**结论**：DEC-7 选择**付复制成本**换单一权威与"叶子=真实 op"。允许的折中是
**TableGen 层的 `class`/`multiclass` 参数化**（按 `(bits, layout, part)` 实例化到每条规则）——
它是源码级复用，不产生运行时第二权威；但它只覆盖骨架完全相同的规则，结构不同的规则无法共享。
真正放大风险的不是文本量，而是 **71/122 cast 规则无 trace**：没有 trace 的复制是"无法对账的
复制"，必须先补测试（B4 前置）。

### 6.3 其他风险

1. **规则拆分成本**：现库把多序列塞进一条 rule（如 `resultBits*2==sourceBits`、
   `sourceIsPacked`、`resultLaneStride` 分支）。形态 A 要求"一变体一规则"，会提升规则数并暴露
   原本共享的签名；需一次 emitter 盘点。
2. **`emitFunc` 审批开销**：DEC-9 已取消数量上限与配额，代价从"计 escape"转为**逐名审批**：
   每个新 `emitFunc` 都要一次用户决策与一条 `approvedEmitFuncs` 记录；获批过程体仍不可对账
   （§3.5 第 1 条）。
3. **无法对账的复制**：无 trace 规则越多，C7/C8 的覆盖面越小（§3.5 第 6 条）。
4. **读者组织**：找不到未读过 emitter 的读者，§5 门槛无法留痕。

---

## 7. `emitFunc` 审批与上报流程（DEC-9，已批准）

**定位**：`emitFunc` 是**需用户逐名批准的例外**，不是预算内可自由动用的 escape。DEC-9 已批准
**不设数量上限、不要求配额**；因此本表示法**不再**用 DEC-3 的 `perFamily` 上限判定 `emitFunc`。

- **默认**：所有 `executable` 规则**先按 `emitExpr`（数据流 DAG）表达**。规则数量多、表达式
  重复，都不构成改用 `emitFunc` 的理由（重复成本的取舍见 §6.2）。
- **唯一合法来源**：`decisions.json.approvedEmitFuncs`（初始为空）。规则里出现不在名单里的
  `emitFunc` ⇒ `E_EMITFUNC_UNAPPROVED`（红）。**不存在静默 fallback**。
- **上报格式（表达不了时必填四段）**：
  1. **规则 id**：如 `R_GSLOT_GS`；
  2. **cell**：op、layout、guard、variant 等规则层事实；
  3. **失败原因**：为什么闭集 DAG（含 `ForEach`/domain/视图）表达不了，指到具体语法缺口；
  4. **可选方案与代价**：≥2 个（如 批准 `emitFunc` X / 扩展词表 / 换设计或拆规则），各写代价
     与影响面，供用户裁决；作者可给建议，但**不得自行批准**。
- **用户裁决后的落账**：
  - 批准 `emitFunc`：把**过程名**写入 `approvedEmitFuncs`，规则里才可用该 `emitFunc`；
  - 扩展词表：更新 §1.3 叶子/§1.4 domain 闭集，并补相应 ISA 语义证据；
  - 换设计：改 cell 覆盖或拆规则，之后仍须用 `emitExpr`。
- **检查器行为（C9 = `--check-emitfunc-approval`）**：读取 `approvedEmitFuncs`，报告
  **① 已批准 `emitFunc` 名单**、**② 未批准却被使用的 `emitFunc`**；后者直接失败。
  **不报告数量上限、不判定配额**，因为两者已由 DEC-9 取消。
- **与 DEC-3 的关系**：`escapeBudget.perFamily`（`check_escape_budget`）是 G2 期遗留机制，
  DEC-9 之后**不再作为本表示法 `emitFunc` 的判定依据**；`decisions.json` 保留该字段仅为兼容
  既有 G2 检查器。

---

## 8. 缺的输入（阻塞 G3 出口或 G4）

1. **独立可读性验收**（`DEC-11`，**仍 open**）：≥3 名未读过 `VMIRuleEmitter.cpp` 的工程师答卷，
   或明确豁免并记录（§5 作者自审不算）。
2. ~~`emitFunc` 计数单位与上限~~：**已由 `DEC-9` 关闭**——不设上限、不要求配额，改为逐名审批
   （§7）。此项**不再是缺的输入**。
3. ~~混合规则策略~~：**已由 `DEC-9` 收敛**（`DEC-10`，status=superseded）——混合规则同样
   "能 dag 就 dag，不能则上报"；**不引入 `Call` 叶子**（留作扩展点）。
4. **trace 操作数字段**（§3.5 第 2 条）：**DEC-17（owner=user）已批准**给 `[VMI-RE]` step 增加
   `slots`/`numGroups` 与 operand id，使 C5/C7/C8 可判；落地前"操作数与被消费关系一致"仍只能查到计数级。
5. **`E2` golden 缺位**：`--check-declared-emitted` 目前最强证据只有 E4。
6. **1800 projected field**（§4.2）：重抽与生成器侧探针未做，阻断 G4。
7. **规则拆分清单**（§6.3）：哪些 rule 含多序列、拆成几条，需要一次 emitter 盘点。
8. ~~**GS 视图拼写与命名收敛**~~：**已由 DEC-13 关闭**（13.1 三个工具侧原子合并为 `gs*`；
   13.2 TD 类参数 `K`/`s` 改名为 `slots`/`laneStride`）。GS domain 解禁（DEC-15）与多骨架
   拆规则路线（DEC-16）也已在 `decisions.json` 中批准。

### 8.1 已接受的既有 red（`DEC-18-ACCEPTED-RED`）

`--check-inventory` 当前报告的三类 red 是 G0/G1 刷新后的**既有状态**，已由用户在
`DEC-18-ACCEPTED-RED`（owner=user，status=`accepted-deferred`）中记为**已接受、暂缓关闭**；
它们**不是新增回归**，在关闭前不得用作回归信号：

| red | 计数 | 关闭条件 |
|---|---|---|
| 可执行规则无 `emit` 声明 | 103 | 逐名批准 `emitFunc`（`approvedEmitFuncs`）或补 `emit`/lit 覆盖；属后续独立决策 |
| 无 shadow 测试覆盖（GAP-TEST） | 88 | 补 lit/shadow 覆盖；属后续独立决策 |
| inventory 条目 unresolved（阻塞 G1） | 103 | 解决每条归属与锚点；属后续独立决策 |

`DEC-18` 只记录暂缓，不批准任何 `emitFunc`：`approvedEmitFuncs` 仍为 `[]`。

---

## 9. 复现与自检

本文所有数字都可以在权威树（分支 `feature/vmi-layout-solver-cost-rework`，HEAD `b0ed6392d`）复现：

```text
trace 步数与 op/part 集 : tools/vmi-rulegen/data/process/emission-inventory.json
                          (rules[].emitted[].steps[] 只含 op/part 两键；538 步 / 165 路径)
词表准入（闭集/按需）    : tools/vmi-rulegen/vmi_rulegen/form_a.py 的 CANONICAL_TRACE_OPS /
                          BINDING_DOMAINS / ON_DEMAND_LEAVES / ON_DEMAND_DOMAINS；
                          实测计数：Vpack/Vsts 各 0 步，Vdup 5 步且无 kind 字段
13 条 lane-stride        : rules[].handlers[] 含 HANDLER:...evalLaneStrideSingleVcvt
311 条认证               : tools/vmi-rulegen/data/process/requirements.json
cell / 发射器锚点         : lib/PTO/Transforms/VMI/rules/*.td 与
                          lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp
```

本文只改文档：未触碰任何 `.td`、生成产物或产品代码；未引用任何 `ISO-*`/`GAP-*` 作为设计前提。
