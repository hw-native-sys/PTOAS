<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 对抗性检视：新架构的扩展性是否真的成立

> **只读**：本文不改产品代码 / 构建 / TD。所有实验在
> `spike-extensible/` 与 `tools/vmi-rulegen` 现有入口上跑；未重跑 lit/单测全量。
>
> **权威树**：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`，**实际 HEAD `ec59b8541`**（设计文档写
> `5c5f4dff6`，其后的产品提交是 `5c1ad3f1b`，即产品侧 primitive registry）。
> 全部 `path:line` 相对该树。
>
> **检视对象**：`process/extensible-emission-architecture.md`（下称设计）、
> `process/edl-language-spec.md` v1.0（下称规范）、`spike-extensible/`（下称 spike）、
> `process/capability-census.md`（139 规则 / 17 概念）、
> `lib/PTO/Transforms/VMIToVPTO/VMIPrimitiveRegistry.cpp` + `VMIRuleEmitter.cpp:driveSteps`（产品实现）。
>
> **可跑性**：spike `python3 experiments/run_experiments.py` 退出 0；
> `tools/vmi-rulegen/vmi-rulegen --check-declared-emitted / --check-emitfunc-approval /
> --check-predicates` 三者在本 HEAD 绿。仓库未被我改动（仅新增本文件）。

---

## 1. “扩展性”的可检验定义

设计把扩展性定义为**新增一件事允许改哪些文件**（设计 `:69-74` 表）。把它落成可证伪口径：

| id | 新增什么 | 设计允许改 | 设计禁止改 | 本文的可检验判据 |
|---|---|---|---|---|
| E1 | 一条规则（复用已有 ISA op） | 规则数据 | 任何框架 C++ | 追加数据后框架摘要不变 + 与 legacy SSA 同构 |
| E2 | 一个类型（复用已有 op） | 类型系统定义 + 数据 | 规则框架 C++ | 加类型后发射成功 + 发射框架 0 改 |
| E3 | 一条 ISA 指令 | **恰好一处**原语注册（通用机制的一部分） | 规则/解释器/类型规则 | 加 1 条注册后发射成功 + 框架 0 改 |
| E4 | 无隐藏约定 | —— | 顺序不得承载语义 | SSA 同构（op+操作数+类型+槽）+ 数值 oracle |

“框架”必须点名：spike 把它定义为 `eel/*.py`（`experiments/run_experiments.py:51-57`
只 hash 这 8 个文件）；产品侧对应 `VMIPrimitiveRegistry.cpp` 的闭集 strategy/type-rule
与 `driveSteps` 的分派（`VMIPrimitiveRegistry.cpp:52-80`、`VMIRuleEmitter.cpp:3527-3587`）。
**判据的强弱取决于“框架”的边界**——这是后文所有结论的关键。

已有基线（本 HEAD 实测）：`--check-declared-emitted` `declarations=61/emitExpr=61/ok=61`；
`--check-emitfunc-approval` `approved=0/used=0`；`--check-predicates` `9/9/0/0`。
与设计 `:20-21` 声称一致。

---

## 2. 独立复现 E1/E2/E3

命令（实测）：`cd docs/designs/rulebase-td-skeleton/spike-extensible && python3 experiments/run_experiments.py` → `EXIT=0`。
关键实测输出：

~~~text
E0  leaf names found in eel/interpreter.py: none
Base R_XF_16_32_LS2_C / R_TI_32_16_D2_C / R_BC_EQWIDTH / R_BC_EQWIDTH:identity  ISOMORPHIC
E1  R_XI_16_32_LS2_C: isomorphic=True nodes=2 slots=1; framework digest stable: True; data added lines: 10
E2  base error: unknown type 'f16x2'; emits after addition: True; framework digest stable: True; data added lines: 2
E3  base error: unregistered primitive; emits after addition: True (nodes=3); framework digest stable: True; registration added lines: 5
Neg wrong_part_rejected=True wrong_width_rejected=True swapped_slot_rejected=True
~~~

我另行用 `wc -l` 复核，**与 report 完全一致**：`eel/*.py` 8 文件 **1157** 行（解释器
`interpreter.py` **258** 行，`run_experiments.py` **344** 行）；基础数据 3 文件 **55** 行；
E1 `+10`、E2 `+2`、E3 `+5`（`report.md:159-169`）。所以“diff 行数一致、框架摘要稳定”**成立**。

但复现同时暴露了三个**证据边界**（设计未在 §7.3 标注）：

1. **摘要只覆盖 `eel/*.py`**（`run_experiments.py:51-57`）。E1/E2/E3 改的是 `data/*.edl`，
   摘要稳定是**定义使然**，不是“任何扩展都不动框架”。逐 op 行为实际落在
   `eel/primitives.py`（BUILDERS / TYPE_RULES，`primitives.py:91-95,134-138`），它**在摘要里**，
   只是这三个实验没碰它。
2. **E2 没有触碰类型代数**。规范 §3 声称 7 种类型表达式
   （`carrier/view/widen/narrow/elem_bits`，`edl-language-spec.md:163-171`），但 spike 的
   `eval_type_expr` 只实现 3 种：类型名、`$src[]`、`$result[]`（`primitives.py:141-169`）。
   E2 探针只用了一个**裸类型名** `type=f16x2`（`data/rules-e2-probe.edl:9`），
   没有证明 view/carrier 可用（见 §3 反例）。
3. **E3 只在“strategy 复用”时是 1 条记录**。spike 闭集 builder 只有 3 个
   （`value/mask/bitcast`），规范却写 6 个（`value/mask/bitcast/interleave/unpack/dup`，
   `edl-language-spec.md:239-256`），产品侧又是另一套 5 个
   （`Mask/Vcvt/Bitcast/Vor/Unsupported`，`VMIPrimitiveRegistry.cpp:52-58`）。三者不一致，
   真正的 K_seed/K_unpack/K_fanout 都落在未实现的 strategy 上（§3、§4）。

---

## 3. 反例：139 规则 / 17 概念里 EDL 目前表达不了的形态

我直接对 spike 的 parser+interpreter 构造探针（脚本在 `/tmp` 临时运行，未入库；结果如下）：

| 概念 | 探针写法 | 实测结果 | 结论 |
|---|---|---|---|
| K_view | `type=carrier(bf16,2)` / `type=view(bf16x2,f16)` / `type=widen(f16)` | `EelError: unknown type 'carrier(bf16,2)'` 等 | 规范 §3 的 5 种代数形式**未实现**；`eval_type_expr` 只有 3 形式 |
| K_mask_pattern | `Pset(bits=16, pattern=PAT_VL8)` | `EelError: leaf Pset: unknown argument 'pattern'` | spike 的 Pset 注册只有 `bits`（`data/primitives.edl:4-5`） |
| K_mask_pattern | `Prefix(slots*laneStride)`（设计 `:136` 自举例） | 索引文法只支持加法：`%src[%c*2]` → `expected '+'` | 乘法/绑定常量不在 `indexExpr` 文法内（`edl-language-spec.md:87`） |
| K_fanout | `Vintlv(..., view=low)` | `EelError: unknown argument 'view'` | 无 low/high 选择器；规范 `letStmt` 是**单绑定**（`:69-71`） |
| K_unpack | 复用 `builder=unpack` | spike `BUILDERS` 无 `unpack`（`primitives.py:91-95`） | 规范点名的 strategy 不存在于原型，产品也标 `Unsupported` |
| K_seed | `Vdup(seed=0)` 无 `type=` | `leaf Vdup is not bound to a result slot and declares no explicit type` | 闭集 type rule 无法给“无操作数产生者”定类型；加 `type=f16` 才行，但产品步表**没有 `type=` 字段** |
| K_order | 两个/嵌套 `ForEach` | spike **接受**（我不小心验证了它可跑） | 规范 §6 明令“至多一个、不得嵌套”（`:219-223`），原型比规范更宽 |
| K_fanout（二解） | `let %lo, %hi = ...` 多绑定 | spike **接受** | 规范文法只允许单 `bind`（`:69`），故规范表达不了 |
| K_escape | `call MyProc` | `EelError: unknown statement 'call MyProc'` | 规范 §8 有 `call`，spike parser 不实现（产品有 emitFunc，0 条 cast 规则用） |

**最强反例（K_view，46 条 blocker 规则）**：设计把“中间视图必须能写类型”作为 view 族的根因，
规范的 `view/carrier` 就是为此设的；但原型无法求值它们，产品步表
`VMIRuleStepLeaf`（`VMIRuleStepInterpreter.cpp:70-81`）也没有 `type=` 字段——
S4-step8 的 C 组 13 条“Vcvt→Vbitcast view”规则因此仍需改框架。
这与“E2 = 加类型是数据”直接冲突。

**次要反例（B4）**：规范 §2.1 规定重复槽是 `E_SLOT_DUPLICATE`
（`edl-language-spec.md:136-143`），但 spike 对两次写 `%out[0]` **静默接受**
（实测 nodes=2、无错）；规范 §10 的 8 个 `E_*` 诊断码在 `eel/` 中**一个都没有**实现。
（反过来说，产品 `VMIRuleStepInterpreter.cpp:487-513` 确实实现了 `E_SLOT_*`。）

---

## 4. 被转移的成本：E2/E3 的成功是否只是把活挪走

是，且设计自己部分承认（设计 §8.6、census §4 `:319-322`）。逐项列出实际改动面：

### 4.1 新增一个类型（如 `f16x2`）：**不是“类型表 + 数据”**

census §4 的 R1–R8 我逐条核对了锚点，全部存在：

| 层 | 文件:行（本 HEAD） | 性质 |
|---|---|---|
| MLIR 类型定义 | `include/PTO/IR/PTOTypeDefs.td:434`（`BF16x2Type` 旁） | C++/ODS |
| 存储位宽 | `lib/PTO/IR/PTOTypeUtils.cpp:129` | C++ |
| 谓词 | `lib/PTO/IR/PTOTypeUtils.cpp:43`；`include/PTO/IR/PTOTypeUtils.h:56,62` | C++ |
| packed class | `lib/PTO/Transforms/VMI/rules/VMICommon.td:70-86`；`VMIRuleEmitter.cpp:657` | TD + C++ |
| 视图特判 | `VMIRuleEmitter.cpp:2006 createRuleVcvtResult`、`:2108 vmiRuleNarrowSourceViewType` | C++ |
| 掩码粒度 | `VMIRuleEmitter.cpp:256 vmiRuleMaskTypeForVReg` | C++ |
| 合法性/后端表 | `lib/PTO/IR/VMIInternal.h:78-96`；`lib/PTO/Transforms/VPTO/VPTOCANN900LLVMEmitterTypeHelpers.cpp`（`VcvtElemKind`） | C++ |
| 规则 | `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` cell + `emitExpr` | 数据 |

即 **E2 ≈ ≥7 处 C++/TD + 1 条规则**。spike 的 E2 只验证了最后一行（且用一个产品存不下的
`type=`）。类型系统仍要写代码——“框架零改动”只在“只算发射框架”的狭义下成立。

### 4.2 新增一条 ISA 指令：**“恰好一处注册”只在 4 个闭集都复用时成立**

产品注册一条 op 需要同时满足：已有 builder strategy、已有 type rule、已有 operand field、
已在 trace 词表。否则要改：

| 触发条件 | 必须改的文件:行 | 性质 |
|---|---|---|
| 新 op 本身 | `include/PTO/IR/VPTOOps.td`（ODS def）+ 可能的 verifier | C++/ODS |
| 注册记录 | `VMIPrimitiveRegistry.cpp:97-116` | 1 条数据式记录 |
| 新构造形态 | `VMIPrimitiveBuilder` 枚举 `VMIPrimitiveRegistry.cpp:52-58` + `driveSteps` switch `VMIRuleEmitter.cpp:3527-3587` | C++ 框架 |
| 新类型推导 | `VMIPrimitiveTypeRule` `VMIPrimitiveRegistry.cpp:60-71` + `resolveResultType` `VMIRuleEmitter.cpp:3464-3494` | C++ 框架 |
| 新操作数角色 | `VMIPrimitiveOperandField` `:73-80` + 步表字段 `VMIRuleStepInterpreter.cpp:70-81` + token 映射 `VMIRuleEmitter.cpp:3340-3353` | C++ 框架 |
| trace 词表 | `tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp:592-604 canonicalTraceOp`（`StringSwitch` 硬编码 8 个叶子 + Pset 特判） | C++ 构建期 |

`canonicalTraceOp` 的 `StringSwitch` 是**第二份叶子权威**：产品注册表里没有它，
新 op 不发 trace 就无法对账。E3 的“1 条记录”对这些情况不成立。

### 4.3 其它被转移的成本

- **步表 schema**：`type=`、`pattern=` 都不在 `VMIRuleStepLeaf`（`:70-81`）。
  `edl-migration-checklist.md:163-166` 自认“B1 未做，留给 B3”，并说 B1 的 type-rule
  “只作为最后手段（same_as_src）”。也就是说规范 §3/§4 是**蓝图**，产品未落地。
- **B1 仍留叶子名分支**：`VMIPrimitiveRegistry.cpp:17-19` 头注释宣称
  “driveSteps has no per-leaf branch”，但 `driveSteps` 内 `resolveResultType`
  仍有 `next.leaf->op != "Vor"`（`VMIRuleEmitter.cpp:3481`），`vmiPrimitiveDeclaredOp`
  仍有 `if (name == "Pset")`（`VMIPrimitiveRegistry.cpp:147`）。设计 §2.3 的
  “删 resolveResultType 特判”未完成。
- **选择层**：K_typebranch（44 条）靠谓词/variant，新增轴 = `VMICommon.td` def +
  C++ `evalPred*` + 谓词表（`VMICommon.td:353-375`、`VMIRuleEmitter.cpp:1412-1475`），
  spike 完全不测。设计 §5 判其为“非瓶颈”，但没有实验支撑。
- **删除成本**：产品仍留 **34 个 `eval*` 过程、13 处 `evalEmit` 引用、25 条白名单**
  （实测；与 `edl-migration-checklist.md:102-105` 一致）——迁移不是小清理。

---

## 5. EDL 对 17 个概念的覆盖面

口径：census §1 的 17 概念（`capability-census.md:39-57`）。分三档：

| 档 | 数量 | 概念 | 说明 |
|---|---|---|---|
| A. EDL 有机制、有证据 | **9** | K_match、K_slot、K_share、K_domain、K_part、K_mask_alltrue、K_fold、K_typebranch、**K_srcindex** | 8 个是 census 的 supported；K_srcindex 由 spike 基础规则 `R_TI_32_16_D2_C` 实测（加法索引） |
| B. 规范声明了、原型/产品未实现 | **4** | K_view、K_mask_pattern、K_mask_runtime、K_escape | §3/§4/§8 有文本，但 `carrier/view`、`pattern=`、`Plt` 多结果、`call` 均无原型实现；产品 `type=/pattern=` 字段缺失 |
| C. EDL 根本没有表示 | **4** | K_order、K_fanout、K_seed、K_unpack | 无选择器 / 无 seed 角色 / 无 unpack strategy / 规范禁多 ForEach |

**回答“是否把框架不可扩展变成了数据语言不可扩展”**：对 C 档 4 个是；对 B 档 3 个
（view/pattern/runtime mask）是“规范扩了词、框架没扩实现”，成本仍在同一批 C++ 文件。
**census 的 7 个 blocker 里，EDL 真正新解决且已验证的只有 1 个（K_srcindex，38 条）**；
其余 6 个（`K_view` 46、`K_order` 30、`K_fanout` 21、`K_seed` 18、`K_mask_pattern` 12、
`K_unpack` 5）都要动框架。94 条 blocked 规则没有被 E1/E2/E3 覆盖。

---

## 6. 可读性 / 可验证性

### 6.1 “冻结”不彻底、有隐藏约定

1. **闭集没冻结**：规范 §7 的 builder 集写 6 个，spike 实现 3 个，产品实现
   5 个（含 `Unsupported`）——三份不一致；§7 的 type rule 集写
   `{result_slot, same_as_src, mask_bits, ...}`，末尾省略号出现在“frozen”规范里
   （`edl-language-spec.md:247-249`）。
2. **spike 比冻结规范更宽**：规范禁嵌套/多 `ForEach`、禁多绑定；spike 都接受
   （§3 实测）。即“冻结”的是文本，不是某个被验证的解释器。
3. **隐藏约定**：§9 说中间视图类型“取 merge 链末端 sink 的类型”，而产品的
   “merge 链”其实是硬编码 `Vor`（`VMIRuleEmitter.cpp:3481`）；§3 对多结果 op 用
   `[resolved] * results` 复制同一类型，无法表达 low/high 不同类型。
4. **诊断码名存实亡**：§10 的 8 个 `E_*` 在 spike 中 0 实现。

### 6.2 验收能否抓错

- **能抓（正例）**：spike 同构检查对错 part / 错宽度 / 错槽序**均拒绝**
  （实测 `wrong_part_rejected=True` 等）。我也验证了：只要 `pattern`/`rnd` 真的进了
  Node 属性，`compare` 会判为不同（`PAT_ALL` vs `PAT_VL8` → `False`；
  `rnd=` vs `rnd=RZ` → `False`）。
- **抓不到（反例，应当被抓到）**：
  1. **产品级 mask pattern 差异**：`VMIRuleStepLeaf` 无 `pattern` 字段，trace 也不打印
     （census K_mask_pattern 锚点），所以 `--check-declared-emitted` 的 C7/B13
     **看不见 all-true 与 PAT_VL8 的区别**。设计 §1.4 自己承认“trace 不补 `pattern=` 就不可判”。
  2. **spike 的 B4 重复槽**：规范要求 `E_SLOT_DUPLICATE`，spike 静默接受（§3 实测）。
  3. **产品自报的不可判项**：`--check-declared-emitted` 的 `unjudgedChecks` 明确写
     “steps carry no operand ids, so operand identity is not compared”、
     “Vdup: steps have no kind field, so {ZERO,BROADCAST,IOTA} is unverified”、
     “emitted schedule and the Vor folding tree are not observable”（本 HEAD 实测输出）。
     这正是 K_seed / K_order / 操作数身份的成本被转移到了“不可判”。

---

## 7. 结论

**“扩展性好”成立的条件**：新增对象只复用已存在的
（op、strategy、type rule、operand field、单一 `ForEach`、无 pattern、无需 `type=`、无 low/high、
无 seed、无 unpack），即 25 条已驱动规则所在的形态。此时 E1 确实纯数据，E2/E3 是
“类别管线代码 + 一条数据”。

**不成立的条件（本文主张）**：只要命中 17 概念里的 B/C 档，成本就回到框架：
闭集 strategy/type-rule/operand-role、步表 schema、构建期 parser、trace 词表、多 ForEach、
类型代数、谓词轴。设计把这称为“通用机制的一部分、罕见事件”，但 census 显示命中面是
**7 个 blocker 中的 6 个、94/139 条规则**——不是罕见事件。此时“框架不可扩展”
只是被改写成了“数据语言不可扩展，而它的扩展面又是同一批 C++ 文件 + 一份新增的
Python parser/interpreter（规范 §12 要求两实现同改）”。

**最强反例**：K_view。规范给出闭环类型代数 `carrier/view/widen/narrow/elem_bits`，
设计把 E2 定位成“加类型 = 数据”；但 spike 无法求值这些形式（`unknown type`），
产品步表没有 `type=` 字段，46 条 view 规则（S4-step8 C 组 13 条明确）仍需框架改动。
E2 的证据只覆盖了“加一个裸类型名”。

**置信度**：
- 高：E1/E2/E3 复现、行数一致、闭集三方不一致、产品未落地 `type=/pattern=`、
  `driveSteps` 仍有 `Vor`/`Pset` 叶子名分支、`--check-*` 绿——均为实测/锚点。
- 中：94 条 blocked 的逐条概念归因（census 自述 78 条无声明是按 handler 推断的上界）；
  “加新类型”的完整文件列（DataLayoutTypeInterface 等未逐条核）。
- 低/未核实（**待查**）：
  1. 全量 lit / 单测是否仍绿（本文未重跑；只跑了三个 vmi-rulegen 检查）；
  2. CA 模型 / 数值 oracle 能否复用、需要多少向量（设计 §7.2 与 checklist §4 都标 gap）；
  3. `pto-tblgen` 引入 MLIRTableGen 的自动派生后端（ODS 可行性报告只证明能 parse，
     未实现 backend，`ods-primitive-derivation-feasibility.md:62-81`）；
  4. 139 条规则在“补全 6 个概念”后的真实解锁数（本文未重算贪心）。

**下一步（精确）**：
1. 若要维持“E2/E3 是数据”的主张，必须先实现规范 §3 的类型代数与 §4 的 `pattern=`
   （`primitives.py:eval_type_expr` + Pset builder + 产品 `VMIRuleStepLeaf` 字段 + trace），
   再用 spike 补一个 **K_view / K_mask_pattern 探针实验**，才算完成 E2/E3 的证据闭环。
2. 给 `--check-declared-emitted` 补 operand id、Vdup kind、pattern、schedule 四类可判字段，
   否则“SSA 同构”抓不住 K_seed/K_order/K_mask_pattern。
3. 把 spike 的闭集与产品/规范三方对齐（builder 集、`E_*` 码、多 ForEach 禁令），
   否则“frozen v1.0”没有单一事实源。

---

## 8. 复现

~~~bash
WS=.work/upstream-port/workspaces/port-upgrade-recon
cd $WS && git rev-parse HEAD                      # ec59b8541
cd $WS/docs/designs/rulebase-td-skeleton/spike-extensible && python3 experiments/run_experiments.py
cd $WS/tools/vmi-rulegen && python3 vmi-rulegen --check-declared-emitted
python3 vmi-rulegen --check-emitfunc-approval
python3 vmi-rulegen --check-predicates
# 反例探针：对 eel parser/interpreter 调 parse_leaf / eval_type_expr / emit（脚本见本文 §3 表格）
~~~
