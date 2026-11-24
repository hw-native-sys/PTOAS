<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 独立检视（第二轮）：按 ISA 语义重算，扩展性是否真的成立

> **只读**：本文不改产品代码 / 构建 / TD。所有实验在
> `spike-extensible/` 与 `tools/vmi-rulegen` 现有入口上跑，另外在 `/tmp/review2/` 下写了
> 独立探针（未入库）。产品构建 / 全量 lit **未重跑**（见 §7 待查）。
>
> **权威树**：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`。起始 **HEAD `bf9567265`**（上一轮检视为
> `ec59b8541`）；检视期间 **B2 提交 `e1a1e8dc1`**、**B3 v1.1 提交 `a5beec06e`**，
> **Pset pattern 的驱动改动仍在工作树未提交**。本报告的产品锚点以撰写时快照为准（§8）；
> 由于改动并发落地，同一结论在提交前后可能已前进一步。
>
> **检视对象**：`process/edl-language-spec.md` v1.0（规范）、
> `process/extensible-emission-architecture.md`（设计）、
> `process/extensible-architecture-review.md`（上一轮对抗检视）、
> `process/capability-census.md` + `data/capability-census.json`（17 概念 / 144 def / 139 selectable）、
> `spike-extensible/`、产品 `VMIPrimitiveRegistry.cpp` + `VMIRuleEmitter.cpp:driveSteps`，
> 以及正在推进的 **B2/B3** 改动。
>
> **本轮采纳的新口径（用户提出，作为重算基准）**：
> census 的“概念”混了两类——**ISA 语义**（Pset 的 `pattern`、`Vzunpack` 的 `part`、
> `Vintlv` 的双结果）与**降级惯用法**（中间视图/类型、零向量、发射顺序、source 下标加法）。
> 后者不应被做成语言特性，应由**推导 / 原语 / 验收**解决。因此“缺什么”的清单按 ISA
> 语义重算，而不是按旧 emitter 的内部写法。

---

## 0. 结论速览

| 问题 | 结论 |
|---|---|
| ISA 层真正缺的能力 | **3 项**（Pset pattern、Vzunpack/Vsunpack 的 part、Vintlv/Vdintlv 双结果）+ **3 项 latent**（Vdup position、Vcvt rnd/sat、Plt 多类型结果）；带规则数的是前 3 项；其中 **Pset pattern 正由 B3 端到端落地**（§5.3） |
| 纯 ISA 缺口阻挡的规则 | **18** 条（只缺这 3 项）；任何 ISA 缺口触及 **38** 条；只缺惯用法的 **56** 条 |
| E1/E2/E3 独立复现 | 全部复现；但 E3 只在“复用已有 strategy”时是 1 条记录，且 `framework digest` 只覆盖 `eel/*.py` |
| 最强反例 | `Vintlv/Vdintlv` 双结果（21 条）破坏绑定/结果模型；结构最强是 `Plt`（多**类型**结果，规范 `[resolved]*results` 复制同一类型） |
| 被转移成本 | 新类型 ≥8 处 C++/TD；新 ISA op ≥6 处 + 5/9 已注册 op 在闭集里是 `Unsupported` |
| 是否把惯用法固化进语言 | **B2 没有**（只加 `emitForm`，已提交 `e1a1e8dc1`）；**B3 v1.1（已提交 `a5beec06e`）主动去固化**：删 `type=` 与类型代数、删 `Prefix(...)`，明写 view/零向量/顺序/srcindex 归推导·原语·验收，只留 ISA 的 `pattern`。方向正确（§5） |
| 抓错能力 | spike 抓错强（part/宽度/槽序/操作数接线/属性）；产品**抓不到** pattern 差异与操作数身份（工具自报 `unjudgedChecks`） |
| 扩展性成立条件 | 新增对象只复用已有 (op, strategy, type rule, operand field)、单绑定、无 pattern/无 seed；此时 E1 纯数据、E2/E3 = 类别管线代码 + 数据 |
| 不成立条件 | 命中任一 **真 ISA 能力**（多结果 / 多类型结果 / 新属性 / 新 operand 角色）时回到框架；命中 view/srcindex/order/seed 时回到**推导与验收**（不是语言特性） |
| 置信度 | 高：重算计数、三实验、反例、B2 diff、抓错实测；中：78 条 no-decl 的逐条归因；待查：产品全量 lit/构建、CA、ODS 派生、v2 替代 |

---

## 1. 按 ISA 语义重算：“真正缺的 ISA 层能力”清单

口径：`data/capability-census.json` 的 `per_rule[].primary_missing` 逐条重分类。
把 7 个 census blocker 分成两堆——**ISA 语义**（= Pset pattern / unpack part / 双结果）
与**惯用法**（= view / srcindex / order / seed）。实测重算（我直接读 JSON 聚合）：

```text
primary_missing 频次: K_view 46, K_srcindex 38, K_order 30, K_fanout 21, K_seed 18,
                      K_mask_pattern 12, K_unpack 5
只缺 ISA 语义的规则: 18
只缺惯用法的规则  : 56
任何 ISA 语义缺口  : 38
任何惯用法缺口    : 76
两者重叠          : 20
```

### 1.1 ISA 层真正缺的（有规则数）

| # | ISA 能力 | ISA 锚点（真实语义） | 之所以“缺” | 阻挡规则数 | 单独即缺 |
|---|---|---|---|---|---|
| 1 | **Pset 的 `pattern`**：`PAT_ALL / PAT_VL<n>` | `include/PTO/IR/VPTOOps.td:1799,1810,1825`（`StrAttr:$pattern`，b8/b16/b32） | EDL v1.0 `Pset(bits)` 只认 `bits`；实测 `Pset(bits=16, pattern=PAT_VL8)` → `unknown argument 'pattern'`；**B3（检视时未提交）已在 spec v1.1 + 校验 + step schema + drive 端到端落地（§5.3）**；仍缺 trace/reconcile | **12** | 11 |
| 2 | **Vzunpack/Vsunpack 的 `part`**：Index 操作数 | `VPTOOps.td:3702-3716`（`Index:$part`） | EDL 操作数必须是**值引用**，实测 `Vzunpack(src=%src[0], part=0)` → `operand part needs a value reference`；把 `part` 改成 attr 能发射，但那改变了 ISA 语义（Index 操作数 → 属性）；产品注册表 `Unsupported`（`VMIPrimitiveRegistry.cpp:112-114`） | **5** | 5 |
| 3 | **Vintlv/Vdintlv 的双结果** `(low, high)` | `VPTOOps.td:3730-3757`（`results = (outs ...:$low, ...:$high)`） | 规范 `letStmt` 是**单绑定**（`edl-language-spec.md:69-71`）；实测 `view=low` → `unknown argument 'view'`，`let %out[0] = Vintlv(...)` → `result slot 1 was never produced`；产品注册 `results=2` 但 `Unsupported`（`:108-110`），`driveSteps` 只产生单值 | **21** | 2 |

### 1.2 ISA 层 latent（真实存在、当前 0 规则命中，但一命中就要改语言/框架）

| # | ISA 能力 | ISA 锚点 | 缺口 |
|---|---|---|---|
| 4 | **Vdup `position`**（ZERO/BROADCAST/IOTA） | `VPTOOps.td:1784-1795`（`OptionalAttr<StrAttr>:$position`） | 产品用 `VMIRuleOperandRole::Zero`（`VMIRuleEmitter.cpp:62`）承载零种子，但 EDL 只有 `value/mask` 两种角色，注册表 `Vdup` 无操作数；`--check-declared-emitted` 自报 `{ZERO,BROADCAST,IOTA} is unverified` |
| 5 | **Vcvt `rnd`/`sat` 逐叶指定** | `VPTOOps.td:2869-2880`（`OptionalAttr<StrAttr>:$rnd,$sat`） | spike 可写（`attr rnd/sat`），但产品 `VMIRuleStepLeaf` 无此字段，值来自 binding（`bindings.rounding/saturate`，`VMIRuleEmitter.cpp:1521`）；逐叶覆盖今天写不出 |
| 6 | **Plt 多类型结果** `(mask, i32)` | `VPTOOps.td:1869-1898`（`outs B8Mask:$mask, I32:$scalar_out`） | EDL 类型解析对多结果复制同一类型：spike `interpreter.py:242` `[resolved] * prim.results`；实测 `Plt(type=mask8)` 得 `[mask8, mask8]`，无法产出 `(mask8, i32)` |

### 1.3 被重分类为惯用法（**不应**进语言）的 4 个 census 概念

| census 概念 | 重新定性 | 应由谁解决 | census `blocker` 数 |
|---|---|---|---|
| K_view 中间视图/类型 | 旧 emitter 的降级惯用法；ISA 事实是 op 的**结果类型** | 原语的 type rule / 推导 | 46 |
| K_srcindex source 下标加法 | 操作数接线的实现细节 | 绑定 + 原语签名 / 推导 | 38 |
| K_order 发射顺序（part-major） | 调度，不是语义 | 验收（顺序无关 SSA 同构） | 30 |
| K_seed 零向量角色 | 常量/零的物化方式 | 原语（常量原语） | 18 |

> 与上一轮的差别：上一轮把 7 个概念都算作“框架能力缺口”，得出 94/139 需改框架。
> 按 ISA 口径，**只有 3 项、纯 ISA 18 条、触及 38 条**；其余 56 条只缺惯用法，
> 应落到推导/原语/验收，而不是语言。

---

## 2. 独立复现 3 个新增成本实验，并核对“框架不变”

命令（我的独立探针，非重跑 report）：

~~~bash
cd <ws>/docs/designs/rulebase-td-skeleton/spike-extensible
python3 /tmp/review2/probe2.py     # 见 §8；仅在内存里加数据 / /tmp 临时 .edl
~~~

### 2.1 我自己的实测输出

~~~text
E1-MINE : R_MY_E1_SAME（6 行数据）isomorphic=True nodes=2 slots=1 | digest stable: True
E2-MINE : base error: unknown type 'u16x2' → 加 1 行 type 后 emitted nodes=2 | digest stable: True
          type 代数 5 形式全部失败:
          carrier(bf16,2)/view(bf16x2,f16)/widen(f16)/narrow(f32)/elem_bits(f16,8)
          → EelError: unknown type '<表达式>'
E3-MINE : Vadd builder=value 1 条记录 → emitted pto.vadd | digest stable: True
          Vadd builder=interleave/unpack/dup → EelError: unknown builder '<kind>'
          闭集实测: builders=['bitcast','mask','value']  type rules=['mask_bits','result_slot','same_as_src']
DIGEST  : 只 hash eel/*.py = ['__init__','data','errors','interpreter','isomorphism','legacy','model','primitives']
          改 eel/primitives.py（加 1 行 builder）→ digest 变（e8ffca5c… → 54f6758f…）
行数复核: eel/*.py 8 文件 1157 行（interpreter.py 258）；基础数据 3 文件 55 行；
          run_experiments.py 344 行；E1 +10 / E2 +2 / E3 +5（与 report 逐字一致）
~~~

### 2.2 核对“框架不变”的声称

- **E1（纯数据）成立**：我另写一条同形态规则（`R_MY_E1_SAME`，6 行）即同构，
  digest 不变。因为数据不在 digest 里——digest 稳定是**定义使然**，不是“任何扩展都不动框架”。
- **E2 只证明了“加一个裸类型名”**：规范 §3 的 5 种类型表达式在 spike 里**一个都没实现**
  （全部 `unknown type`）。E2 探针用的是裸名 `f16x2`，没碰到 view/carrier。
  所以“E2 = 加类型是数据”只覆盖最后一环；规范的 view 代数仍是蓝图。
- **E3 只证明了“复用已有 strategy”**：新增 op 若需要 `interleave/unpack/dup`，spike 直接
  `unknown builder`；而这三个 builder 在 `eel/primitives.py` 里，**在 digest 内**，
  一改 digest 就变。产品侧更直接：**9 条注册记录里 5 条（56%）是 `Unsupported`**
  （`VMIPrimitiveRegistry.cpp:106-114`），闭集 `{Mask,Vcvt,Bitcast,Vor,Unsupported}` 与规范
  §7 写的 `{value,mask,bitcast,interleave,unpack,dup}` **不是同一套**。
- `framework digest` 的边界 = `eel/*.py` 8 文件（`run_experiments.py:51-57`），
  与产品“框架”边界（闭集 strategy / type rule / `driveSteps` 分派）不一致。

> 结论：三个实验**都能复现**，但“框架不变”是**有条件的**——仅当新对象落在
> 现有 strategy、现有 type rule、单绑定、无新属性/角色的交集内。

---

## 3. 反例：ISA 层真实存在但 EDL / 产品写不出的形态

全部为我在 `/tmp/review2/` 下对 spike parser+interpreter 的**实测**（加内存数据，不改仓库）：

| 形态 | 探针写法 | 实测 | 必须改什么 |
|---|---|---|---|
| Pset pattern | `let %m = Pset(bits=16, pattern=PAT_VL8)` | `EelError: leaf Pset: unknown argument 'pattern'` | 原语 attr + 产品 `VMIRuleStepLeaf` 字段 + `driveSteps` Pset 分支 + trace 字段（否则不可判） |
| Vzunpack part | `let %z = Vzunpack(src=%src[0], part=0)` | `EelError: operand part needs a value reference` | EDL 需要“Index 操作数”概念（或承认用 attr 但语义漂移）；产品 strategy + 注册签名 + trace |
| Vintlv 双结果 | `let %lo, %hi = Vintlv(...)` / `let %lo = ...view=low` / `let %out[0] = Vintlv(...)` | 单绑定规范写不出；`view=low` → `unknown argument 'view'`；`%out[0]` → `result slot 1 was never produced` | 规范 `letStmt` 多绑定 + 注册 `results>1` 的结果落槽映射 + 产品 `driveSteps` 多结果 + trace 结果下标 |
| Plt 多类型结果 | `let %mask,%scalar = Plt(..., type=mask8)` | 结果为 `['mask8','mask8']`（ISA 需 `mask8, i32`） | 结果类型必须从“单值 `type=`”改为**逐结果 type rule**；产品同理 |
| 常量/零种子 | `let %z = Vdup(input=0, mask=%m)` | `EelError: operand input needs a value reference` | EDL 无常量操作数；零向量只能靠 `call` 逃逸或新构造 strategy |
| 类型 view（惯用法） | `type=carrier(bf16,2)` 等 | 全部 `unknown type` | **若**坚持把它做成语言代数，则要扩 `eval_type_expr`；按新口径建议改为原语 type rule |

**最强反例（有规则数）**：`Vintlv/Vdintlv` 双结果 low/high，**21 条** blocked。
它破坏的是语言/产品的**结果模型**（单绑定、单结果、单类型），不是某个属性；
产品 6 处 `create<VintlvOp|VdintlvOp>` 实际在用它（`VMIRuleEmitter.cpp:1757,1857,1917,2367`、
`VMIToVPTOPatternInternals10.cpp:54,214`；`VPTOOptimizeVcvt.cpp:416`）。
替代品 `Vintlvv2/Vdintlvv2`（`VPTOOps.td:3758,3773`）**只有 verifier、无 lowering、无使用**
（仅 `VPTOVintlvv2.cpp:17`），所以“换 v2 就绕开双结果”目前不是一条可走的路。

**结构性最强反例**：`Plt`——即使允许双绑定，`[resolved]*results` 也**永远无法**给两个结果
不同类型；这证明当前 EDL 的结果模型在 E3 粒度上不是“加一条记录”。

---

## 4. 被转移的成本：实际要动的文件清单（逐条锚点）

### 4.1 新增一个类型（以 `f16x2` 仿 `bf16x2`）— **≥8 处 C++/TD + 1 条规则**

| # | 文件:行（撰写时快照） | 性质 |
|---|---|---|
| 1 | `include/PTO/IR/PTOTypeDefs.td:434` `BF16x2Type`（`DataLayoutTypeInterface`） | ODS 类型 |
| 2 | `lib/PTO/IR/PTOTypeUtils.cpp:43` `isPTOBF16x2Type`；`:99` `isPTOLowPrecisionType`；`:135` 存储位宽 | C++ 谓词/位宽 |
| 3 | `include/PTO/IR/PTOTypeUtils.h:56` 声明 | C++ |
| 4 | `lib/PTO/Transforms/VMI/rules/VMICommon.td:69` `VMIPackedClass` / `PC_*` | TD |
| 5 | `VMIRuleEmitter.cpp:664` `getVMIRulePackedClass` | C++ |
| 6 | `VMIRuleEmitter.cpp:256` `vmiRuleMaskTypeForVReg`（掩码粒度） | C++ |
| 7 | `VMIRuleEmitter.cpp:2013` `createRuleVcvtResult`、`:2115` `vmiRuleNarrowSourceViewType`（硬编码 BF16x2 视图） | C++ 特判 |
| 8 | `lib/PTO/IR/VMIInternal.h:78` `involvesBF16x2`；`VPTOCANN900LLVMEmitterTypeHelpers.cpp:629` `classifyVcvtElemType` | 内部/后端表 |
| 9 | `VMICastConvertRules.td` cell + `emitExpr` | 数据 |

即“加类型 = 类型系统管线代码 + 规则数据”，不是纯数据；设计 §4 自己也只承诺**发射框架**零改动。

### 4.2 新增一条 ISA 指令 — **“恰好一处注册”只在 4 个闭集都复用时成立**

| # | 触发条件 | 必须改的文件:行 | 性质 |
|---|---|---|---|
| 1 | op 本体 | `include/PTO/IR/VPTOOps.td`（ODS def + verifier） | C++/ODS |
| 2 | 注册记录 | `VMIPrimitiveRegistry.cpp:97`（1 条） | 数据（E3 承认的那处） |
| 3 | 新构造形态 | `VMIPrimitiveRegistry.cpp:49` builder 枚举 + `VMIRuleEmitter.cpp:3506` `switch(spec.builder)` | C++ 框架 |
| 4 | 新类型推导 | `VMIPrimitiveRegistry.cpp:58` type-rule 枚举 + `VMIRuleEmitter.cpp:3460`（仍含 `op != "Vor"` 叶子名特判） | C++ 框架 |
| 5 | 新操作数角色 | `VMIRuleStepInterpreter.cpp:70` 字段 schema + `VMIRuleEmitter.cpp:3340` `vmiPrimitiveOperandToken` + `:62` `VMIRuleOperandRole` | C++ 框架 |
| 6 | trace 词表 | `tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp:592` `canonicalTraceOp`（`StringSwitch` 硬编码 8 个 `V*` + Pset 特判），构建期第二份叶子权威 | C++ 构建期 |
| 7 | 多结果 | 产品 `driveSteps` 只产生单值（`results[instance.slot]`），无结果下标 schema | C++ 框架 |

现状证据：注册表 9 条里 **5 条 `Unsupported`**；`driveSteps` 仍有 `op != "Vor"`
（`:3460`）与 `name == "Pset"`（`VMIPrimitiveRegistry.cpp:147`）两处叶子名分支；
`resolveOperand` 仍要求 `indexName == decl->index`（`:3413`），即加法 source 下标
（K_srcindex）在产品里**未落地**。

---

## 5. 惯用法是否被固化进语言？（B2 已提交，B3 正在推进）

### 5.1 B2（已提交 `e1a1e8dc1`）：只加 `emitForm`，没有加任何惯用法

检视时 B2 正在本工作树实现，随后以 `e1a1e8dc1`（vmi(s5): data-fy the interpreted-rule
set as emitForm）提交。快照 diff（4 文件，`+70/-35`）：

| 文件 | 改动 |
|---|---|
| `lib/PTO/Transforms/VMI/rules/VMICommon.td` | 新增 `VMIEmitForm`/`EF_Legacy`/`EF_Interpreted`，`VMIEmitRule.emitForm = EF_Legacy` |
| `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` | 25 条规则加 `let emitForm = EF_Interpreted` |
| `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` | 新增 `enum class VMIRuleEmitForm`、`VMIRuleDecl.emitForm`，删 `isStepTableDrivenRule`，`run` 改读 `emitForm` |
| `tools/pto-tblgen/VMIRuleTableEmitter.cpp` | 新增 `emitFormToken` 并渲染进表 |

**结论：B2 没有把 view/seed/order/srcindex 当特性加入。** 它只把一个 selection 事实
（legacy vs interpreted）从 C++ 白名单搬成 per-rule 数据，是干净的一次性迁移成本。

### 5.2 B3（已提交 `a5beec06e`）：主动去固化，只留 ISA 事实

B3 把 `edl-language-spec.md` 升到 **FROZEN v1.1**（82 行 diff），方向与新口径一致：

| 惯用法 | v1.0 怎么处理 | v1.1 怎么处理 | 判定 |
|---|---|---|---|
| **view / 中间视图** | §3 类型代数 `carrier/view/widen/narrow/elem_bits` + `type=` | **删除** `type=` 与整套类型代数；明写“中间视图/载体由结果类型 + 布局关系**推导**，绝不在 body 里声明” | 去固化（正确） |
| **srcindex / 加法下标** | §1/§2 加法索引 | 保留语法，但明确“**是书写方式，不是语义概念**”（§1 注） | 去语义化（正确），语法仍在 |
| **order / 发射顺序** | §9.1 顺序无关同构 | 同（不变），非目标里明写“顺序不承载语义” | 处理正确 |
| **seed / 零向量** | §7 `dup` strategy | 非目标里明写“零向量由**原语**提供，不是 body 字面量” | 去固化（正确），但仍未给出原语 |
| **pattern（ISA）** | §4 `PAT_ALL/PAT_VL<n>/Prefix(...)` | 收窄为闭集 ISA token `PAT_ALL/PAT_ALLF/PAT_VL{1,2,3,4,8,16,32,64,128}`，删 `Prefix`（Prefix 是 lowering 推导） | 只留 ISA（正确） |

v1.1 change log 原文（`a5beec06e`）：“re-scope to ISA-level facts only: Pset `pattern`, unpack
`part`, multi-result interleave are language/registry facts; intermediate views/types, zero
vector, emission order and source-index arithmetic are derivation / primitive / acceptance
concerns. Drop the `type=` clause and the `Prefix(...)` pattern form.”

### 5.3 B3 同时开始落地 Pset pattern（工作树未提交，端到端）

| 层 | 改动（工作树 diff） |
|---|---|
| spec | §4 闭集 token（已提交 `a5beec06e`） |
| build-time parser | `VMIRuleEmitStepsEmitter.cpp:586 isPsetPattern()` + `resolveLeaf` 校验（`:658`） |
| step schema | `VMIRuleStepInterpreter.cpp:78 VMIRuleStepLeaf.pattern` + 解析（`:254`） |
| step 记录 | `VMIRuleEmitter.cpp:243 VMIRuleEmitStep.maskPattern`，`step.maskPattern = leaf.pattern`（`:285`） |
| drive | `driveSteps` 按 `leaf.pattern` 调 `emitPatternMask`（`VMIRuleEmitter.cpp:3483` 附近） |
| 仍缺 | `[VMI-RE]` trace 不打印 `pattern=`（`:444-461`）；`vmiRuleStepReconcile`（`VMIRuleStepInterpreter.cpp:532`）未引用 `maskPattern`；生成表未重建 |

**注意（spike 与 v1.1 冲突，仍成立）**：spike 的 E2 探针与基础规则都用 `type=`
（`data/rules-e2-probe.edl:9`、`data/rules.edl:16-17`），v1.1 宣布 `type=` 不是产品面
（§11 对照表把 `type=f16x2` 标为 **not** a product surface）。因此 **E2 的 spike 证据在
v1.1 下作废**，需要用“类型由结果槽/布局推导”的探针重做，才能支撑“加类型 = 数据”的闭环。

---

## 6. 抓错能力：给定错误样例，验证确实会被抓

### 6.1 spike 抓得到的（实测 `True`）

~~~text
wrong part rejected    : True   (EVEN vs ODD)
wrong width rejected   : True   (R_XI s16/s32 vs R_XF f16/f32 结果)
swapped slot rejected  : True
swapped operand caught : True   (交换 Vor lhs/rhs)
attribute (pattern) difference caught: True  (PAT_ALL vs PAT_VL8，**若**能进 Node.attrs)
~~~

附带发现：spike `report.md` §8 限制 4 说“共享子表达式与两份复制比较相等”，
**实测为假**——`canonical()` 的 `nodes` 是全体节点下标的排序元组，副本数不同即不等
（shared nodes=1 vs duplicated nodes=2 → `not isomorphic`）。这是一处报告不准（偏保守）。

### 6.2 应当被抓、但实际抓不到的

1. **Pset pattern 差异**：EDL 写不出 `pattern`，产品 step schema 无字段，
   trace 不打印（census K_mask_pattern 锚点），所以 all-true 与 `PAT_VL8` **不可判**。
   设计 §1.4 自己承认“trace 不补 `pattern=` 就不可判”。
2. **操作数身份 / Vdup kind / 调度**：`--check-declared-emitted` 自报 `unjudgedChecks`
   （我实测输出）：operand ids 不比较、`Vdup {ZERO,BROADCAST,IOTA}` 不可验、
   schedule 与 Vor folding tree 不可观测。
3. **spike 的诊断码名存实亡**：规范 §10 的 8 个 `E_*` 在 `eel/` 中 0 实现（重复槽静默接受）。

---

## 7. 结论：扩展性成立 / 不成立的条件

**成立**：新增对象只复用已存在的 `(op, strategy, type rule, operand field)`、单绑定、
无 pattern、无 seed、无多结果。此时：

- E1（同形态规则）= 纯数据；
- E2（新类型）= 类型系统管线代码 + 数据（设计只承诺发射框架零改动）；
- E3（新 ISA op）= 恰好一条注册记录。

**不成立**：只要命中**真 ISA 能力**——多结果（`Vintlv/Vdintlv` 21 条）、多类型结果（`Plt`）、
新属性（`pattern` 12 条、`rnd/sat`、`position`）、新 operand 角色（`Vzunpack part` 5 条）——
成本就回到框架：闭集 strategy/type-rule/operand-role、步表 schema、构建期 parser、trace 词表。
纯 ISA 缺口至少挡 18 条，触及 38 条。

**命中的如果是惯用法**（view 46 / srcindex 38 / order 30 / seed 18，只缺惯用法 56 条），
按新口径**不应**再扩语言；应落到推导（结果类型）、原语（常量/零）、验收（顺序无关）。
现状：v1.0 曾把 view 与 srcindex 做成语言特性；**B3 v1.1（`a5beec06e`）已按新口径删除 view/`type=`、
`Prefix(...)`，并声明 seed/order 归原语/验收**——方向正确，但 spike 证据仍停留在 v1.0 的 `type=`。

**最强反例**：`Vintlv/Vdintlv` 双结果 low/high（21 条，产品 6 处实际使用，`Vintlvv2` 无
lowering 不可替代）。它证明“结果模型（单绑定/单结果/单类型）”本身是扩展性边界，
`Plt` 进一步证明“单类型”连多类型结果都表达不了。

**未核实 / 待查**：

1. 产品全量构建与 lit 是否仍绿（本工作树正被 B2/B3 并发修改，本文**未重跑**；
   只跑了三个 `vmi-rulegen` 检查，均绿；B3 的 pattern 落地尚未随生成表重建验证）；
2. CA 模型 / 数值 oracle 复用性与向量数（设计 §7.2 与 checklist §4 均标 gap）；
3. `pto-tblgen` 引入 MLIRTableGen 自动派生后端的可行性（只证明能 parse）；
4. 78 条 no-decl 的逐条概念归因（census 自述按 handler 推断，是上界）；
5. `Vintlvv2` 是否可经后端 lowering 作为双结果的替代（当前无 lowering）。

**置信度**：高——重算计数、三实验、反例、抓错、B2 diff 全部实测/锚点；
中——78 条 no-decl 归因；“纯 ISA 18 条”依赖 census 的 `primary_missing` 口径。

---

## 8. 复现（只读）

~~~bash
WS=.work/upstream-port/workspaces/port-upgrade-recon
cd $WS && git rev-parse HEAD                 # 起始 bf9567265；B2 e1a1e8dc1；B3 v1.1 a5beec06e；pattern drive 未提交
cd $WS/docs/designs/rulebase-td-skeleton/spike-extensible && python3 experiments/run_experiments.py
python3 /tmp/review2/probe2.py               # E1/E2/E3 + 反例 + 抓错（本报告 §2/§3/§6）
python3 /tmp/review2/probe3.py               # 反例修正版（builder/多结果/常量种子）
cd $WS/tools/vmi-rulegen && python3 vmi-rulegen --check-declared-emitted   # 绿 + unjudgedChecks
python3 vmi-rulegen --check-emitfunc-approval                              # 绿
python3 vmi-rulegen --check-predicates                                     # 绿
# 重算计数: python3 - <<'PY' ... data/capability-census.json per_rule 聚合（本报告 §1）
PY
~~~

快照 md5（撰写时工作树，之后继续变动）：`VMICommon.td 509054e7…`、
`VMIRuleEmitter.cpp d13231a3…`、`VMIPrimitiveRegistry.cpp b901be11…`、
`VMIRuleStepInterpreter.cpp 54933b95…`、`VMIRuleEmitStepsEmitter.cpp a28fb3f4…`。
`spike` framework digest `e8ffca5c…`。提交：B2 `e1a1e8dc1`、B3 v1.1 `a5beec06e`。
