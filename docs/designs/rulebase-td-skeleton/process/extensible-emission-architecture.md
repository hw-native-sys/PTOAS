<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->


# 可扩展发射框架的架构设计（以"新增成本"定义）＋最小验证 spike

> **性质**：设计文档 + 独立 spike。**不改任何产品路径**：不碰 .td、不碰
> `lib/PTO/Transforms/VMIToVPTO`、不碰 `tools/pto-tblgen`、不碰生成产物、不接 CMake。
> spike 只在 `docs/designs/rulebase-td-skeleton/spike-extensible/` 下新增独立文件。
>
> **权威树**：`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon`，
> 分支 `feature/vmi-layout-solver-cost-rework`，HEAD `5c5f4dff6`（以实际 HEAD 为准）。
> 所有 file:line 锚点相对该树。基线检查：`--check-declared-emitted`（61/61）、
> `--check-emitfunc-approval`（0/0）、`--check-predicates`（9/9/0/0）在本树下绿。
>
> **只读证据**：capability-census.md/json（17 概念 / 139 规则 / 7 缺概念）、
> S4 系列 findings（step1–step8）、emit-expr-correctness-model.md、
> predicate-mechanism-design.md、migration-plan-to-product.md、
> emission-representation-study.md。本文不重跑扫描写产物，数字取自上述文件与本树实测。
>
> **spike 证据**：`spike-extensible/report.md`（E1/E2/E3 实测 + diff + 行数），
> 代码在 `spike-extensible/`。

---

## 0. 现状：为什么现在不可扩展（先写清问题）

### 0.1 现状架构（有据）

| 层 | 现状 | 锚点 |
|---|---|---|
| 数据语言 | TD 字符串 `emitExpr`：有序 let 链 + 至多一个 `ForEach<domain>`，结果写 `let %out[<index>] = leaf(...)` | `VMICommon.td:527`；schema 解析见 `VMIRuleEmitStepsEmitter.cpp:1-33` |
| 词表 | build-time 表达式叶闭集 8 个（Vcvt/Vor/Vbitcast/Vintlv/Vdintlv/Vzunpack/Vsunpack/Vdup）＋ Pset 特判；trace 词表 12 = call + 8 叶 + 3 pset | `VMIRuleEmitStepsEmitter.cpp:592-602`（canonicalTraceOp）；capability-census.md §1 |
| 步表 | 固定字段 `VMIRuleStepLeaf`：bind/part/src/mask/pos0/pos1/bits/slot | `VMIRuleStepInterpreter.cpp:70-81` |
| 驱动器 | `isStepTableDrivenRule` 白名单 25 条；`isStepLeafSupported` 只认 Pset/Vcvt/Vbitcast/Vor；`driveSteps` 每叶一个 if 分支 | `VMIRuleEmitter.cpp:3305-3335`、`:3359-3551` |
| 原语 | 手写过程库（emitAllTrueMask/emitVcvt/emitBitcast/VorOp builder）+ 28 个 eval* 过程 | emission-representation-study §1.2 |
| 类型/视图 | 按类型在 C++ 特判：掩码粒度、结果类型传播、中间视图 | `vmiRuleStepMaskVRegType` :3339；`resolveResultType` :3391-3413；`createRuleVcvtResult` :2001；`vmiRuleNarrowSourceViewType` :2103；`vmiRuleMaskTypeForVReg` :256 |
| 操作数 | 只认单个循环索引，且只认 src | `resolveOperand` :3420-3442（要求 indexName == decl->index） |
| 谓词 | 9 个手写 `evalPred*` 小函数，由 `VMIPredicate` def 引用；选规则前求值 | `VMIRuleEmitter.cpp:1412-1475`；`VMICommon.td:353-375`；`findS1Rule` |

### 0.2 不可扩展性的精确表述

**任一"超出当前已支持形态"的新发射形态，最少要同步改四处**：

1. build-time 语法/校验器：`VMIRuleEmitStepsEmitter.cpp`（词表、参数、pattern、索引表达式）；
2. 步表记录 schema：`VMIRuleStepInterpreter.cpp:70-81`（新字段才能承载新事实）；
3. 驱动器叶/类型解析：`VMIRuleEmitter.cpp:3359-3551`（新叶分支、新类型传播、新操作数解析）；
4. 对账：`[VMI-RE]` trace 与 C7（新字段才知道要打印/比较什么）。

这不是推断，是 S4 剩余 36 条逐族"最小补法"逐条列出的改法：
视图族要改 (a)(b)(c)(d)，掩码 pattern 族要改 (a)(b)(c)(d)，
unpack 要新增叶子并改 (a)(b)(c)，source-index 要改 (c) 与 (d)，
调度要放开 `symbolicStepCount` 的"至多一个 ForEach"
（S4-remaining-36-gap-list.md §1.5/§2.5/§3.5/§4.5/§5.5/§6.5/§8.1）。

**量化现状**（capability-census.md §0）：139 条 selectable 里 25 条已数据驱动；
36 条声明齐全但被 6 族事实阻塞；78 条无声明。17 个概念缺 7 个。
换句话说，**"已支持的 8 个概念"之外的任何新形态都要改 C++**。

### 0.3 用"新增成本"定义目标（本文的验收定义）

| id | 新增什么 | 允许改什么 | 禁止改什么 |
|---|---|---|---|
| E1 | 一条规则（复用已有 ISA op） | 规则数据 | 任何框架 C++ |
| E2 | 一个类型（复用已有 op，如 f16x2） | 类型系统定义 + 数据 | 规则框架 C++ |
| E3 | 一条 ISA 指令 | 恰好一处原语注册（C++），且是通用机制的一部分 | 规则/解释器/类型规则 |
| E4 | 无隐藏约定 | —— | 顺序不得承载语义；验收按 op+操作数+类型+结果槽的 SSA 同构，另加数值/仿真 oracle |

本文 §1–§5 给出机制，§6 给共存，§7 给实测 spike，§8 给代价。

---

## 1. 数据语言（发射 IR）：语法与语义

### 1.1 顶层三分

数据语言由三张表组成，**规则框架只读这三张表**：

1. **类型表**（types）：每个类型一条记录，字段 kind（vreg/mask）、elem、elem_bits、lanes、
   packed/of（打包）。存储位宽和打包关系在表里，不在代码里。
2. **原语注册表**（primitives）：每个 ISA op 一条记录，字段 op/op_template、operand 角色、
   results 数、attr schema、type rule、builder 策略。
3. **规则表**（rules）：match key + emit body。

spike 用最小行式记法（EDL）落地了三分：`spike-extensible/data/types.edl`、
`primitives.edl`、`rules.edl`。产品侧对应 TD 的 `VMIEmitRule.emitExpr`（body）、
新增 `VMIEmitRule.emitForm`（见 §6），类型表并入现有 MLIR 类型系统（§4）。

### 1.2 值、操作数与结果槽

- **值**：绑定名（`let %v = ...`）、绑定输入（`%src[<index-expr>]`）、结果槽（`%out[<slot-expr>]`）。
- **操作数**：按**原语签名**具名或位置传入。叶名不携带语义；语义在注册表里。
  例：`Vcvt(part=EVEN, input=%src[%c], mask=%m, type=$result[%c])`。
- **索引表达式**：可加项 = 常量、循环变量 `%i`、域基数 `Size(D)`，槽与源共用同一套表达式。
  这修掉了 `resolveOperand` 的单索引限制（S4 gap E）。
- **结果槽双射（B4）**：展开后每条 sink 叶子的 slot 实例必须恰好覆盖 `{0..N-1}`（N = 绑定
  resultTypes 数）。结果向量由映射组装，不由 `plan.results.push_back` 的执行先后决定。
  该不变量在本 HEAD 已落地：严格展开路径 `VMIRuleStepInterpreter.cpp:491-545`
  （E_SLOT_DUPLICATE / E_SLOT_TYPE / E_SLOT_BIJECTION）与 `driveSteps` 的
  `results[instance.slot]`（`VMIRuleEmitter.cpp:3533-3539`）；本设计沿用之
  （修 emit-expr-correctness-model G1）。

### 1.3 类型表达式（含视图/打包）

类型表达式是**闭环代数**，由固定解释器求值；新增类型 = 新增类型表项，不是新增表达式形式：

~~~text
T  ::= <type-name>            # 类型表查名
     | $src[<index>]          # 绑定源 part 类型
     | $result[<index>]       # 绑定结果类型
     | carrier(T, n)          # 把元素打包成 n 元载体（如 bf16 -> bf16x2）
     | view(T, <elem>)        # 按目标元素重解释（如 bf16x2 -> f16x2 视图）
     | widen(T) / narrow(T)   # 元素位宽翻倍/减半
     | elem_bits(T, n)        # 指定元素位宽的同族类型
~~~

- **中间值必须能写类型**。这正是现状 blocked 的 view 族（13 条）的根因：
  `resolveResultType`（:3391-3413）在"没有槽 + 消费者是 Vbitcast"时直接 failure；
  op 本身并不缺参数（`VPTOOps.td:2900-2911` 的 Vbitcast 只有 input，类型信息就是结果类型）。
  EDL 用显式 `type=` 表达，spike 的 E2 探针即此形态。
- **掩码位数从"位宽属性"派生**，不从 op 名硬编码：`Pset(bits=<int>)` 的解释器规则要求
  bits 等于某个绑定 part 的存储位宽，再由类型表取 `gran=b<bits>` 的掩码类型。
  spike 把这条规则放在 type rule `mask_bits`（框架闭集），产品侧对应
  `vmiRuleStepMaskVRegType`（:3339）的通用化。

### 1.4 掩码与 pattern

- **静态 pattern**：`Pset(bits=..., pattern=<pattern-expr>)`。pattern-expr 同样是闭环：
  `PAT_ALL`、`PAT_VL<n>`、`Prefix(<index-expr>)`（由绑定布局派生，如 `slots*laneStride`）。
  现状 10 条掩码族只能写 `bits`，`driveSteps` 的 Pset 分支无条件 `emitAllTrueMask`
  （:3453-3469），而旧路径实际用 `PAT_VL1/PAT_VL8`（:2299-2300）或
  `getStaticPrefixPattern(activeLanes)`（:2993）——数据语言补上 pattern 才能表达。
- **运行期掩码**：闭集新增叶 `Plt(activeLanes) -> (mask, scalar)`，对应
  `createRuntimePrefixMask`（VMIToVPTOConversionInternals.cpp:883-903）。
- **对账**：`[VMI-RE]` 的 step 增加 `pattern=` 字段；否则 pattern 写错不可判
  （S4-remaining-36 §1.5）。

### 1.5 循环与域

- 语法：`foreach <Domain> %i [%n]`；可多个/嵌套（现状 build-time 限制"至多一个"，
  见 `symbolicStepCount` `VMIRuleEmitStepsEmitter.cpp:898-949`）。
- **域基数是绑定的闭式函数，禁止拟合**：

~~~text
Size(ResultChunks, b) = |resultTypes(b)|
Size(GSChunks, b)     = |sourceParts(b)|
Size(SourceChunks, b) = |sourceParts(b)|
~~~

  B9 在本 HEAD 已落地：运行时域大小用闭式 `vmiRuleStepDomainSize`
  （`VMIRuleStepInterpreter.cpp:346-355`），工具侧 `_solve` 已改为确定性反解
  （`form_a.py:1081-1095`，docstring 写明 retired fit）。**遗留**：未带 slot 的 shadow 路径
  仍保留 legacy `min()` 绑定（`VMIRuleStepInterpreter.cpp:441` 注释），待全部声明带 slot 后
  退役。本设计以闭式为准（修 emit-expr-correctness-model G4）。
- **静态重复一律展开**（不引入第二个量化构造）。

### 1.6 组合/共享

- 值共享用 DAG + `let` 名，不引入 `Seq/Split/Merge`（representation-spec §1.7）。
- **顺序不作为语义载体**：语义 = SSA 数据流 + 结果槽向量；发射顺序是调度。
  解释器给出**确定性规范调度**（拓扑序 + 声明的遍历序）用于迁移期字节对照；
  验收关系是顺序无关的。
  这直接解决 F 族：`R_XI_16_32_D2_D4` 的 executor part-major 与声明 chunk-major
  "SSA 同构但顺序不同"（S4-step8 §3 F 行），在新验收下不算失败。

### 1.7 逃逸（调用具名过程）

- 记录级 `call <ProcName>`，带非空 `funcReason`，且名字 ∈ `approvedEmitFuncs`（逐名批准）。
- 与 memory 既有 `procedure` 同形；过程体不可对账（trace 只有边界步 `call/<proc>`），
  必须用过程语义 oracle + 测试覆盖（representation-spec §3.5 第 1 条）。
- **禁止静默 fallback**：写不出就上报（rule id / cell / 原因 / 方案 / 推荐），不得直接改写为 call。

### 1.8 可读性取舍

| 取舍 | 本设计选择 | 代价 |
|---|---|---|
| 叶名 | 与真实发射 op 同名（Vcvt/Vbitcast/...） | 读者需知道原语签名，但签名在注册表一页 |
| 顺序 | 不写入语义；解释器规范调度 | 读者不能从文本顺序推执行顺序，需看 SSA/槽 |
| 类型 | 显式 `type=` 只用于中间视图 | 多了类型表达式这一层语法 |
| 表达式 | 只保留 let + foreach + 叶子调用 | 无法表达任意算术/分支，需要时走 call 逃逸 |

---

## 2. 固定解释器

### 2.1 语义函数

~~~text
Lower(rule, binding) -> (SSA, slots, schedule)
~~~

确定性，与规则 id、叶名无关。通用执行规则：

1. **绑输入**：`binding.sourceParts` 变成 `%src[i]`；建空槽向量长度 |resultTypes|。
2. **展开域**：按 §1.5 闭式取基数，绑定循环变量与 `%n`。
3. **解析操作数**：按原语签名取具名/位置实参；`%src[<expr>]` 求值加法表达式；
   `%v` 查环境；mask 角色的实参必须是 mask 类型。
4. **求结果类型**：优先规则里的 `type=`；否则 sink 用绑定槽类型；否则查原语的 type rule。
5. **构造**：查原语的 builder 策略，调用之，得到 1..k 个结果值。
6. **落槽/绑定**：sink 的 slot 表达式求值后写向量；非 sink 写环境；最后查 B4 双射。

### 2.2 各求值器（全部查表 + 闭式）

- 域：§1.5 闭式。
- 类型表达式：§1.3 闭环代数；`type=` 里的类型名从类型表解析。
- 掩码：bits 属性 + 绑定位宽 + 类型表（type rule mask_bits）。
- 结果槽：§1.2 加法表达式 + 双射检查。
- 操作数：§2.1 第 3 步。

### 2.3 与现状 driveSteps 的差异

| 现状（不可扩展） | 本设计 |
|---|---|
| `isStepLeafSupported` 白名单 | 删；查原语注册表，注册表项的多少与发射形态无关 |
| `driveSteps` 每叶一个 if 分支 | 删；注册表给 builder 策略 |
| `resolveResultType` 按 op 特判 | 删；`type=` 或 type rule |
| `resolveOperand` 只认单索引 | 删；加法索引表达式 |
| `vmiRuleStepMaskVRegType` 位宽特判 | 通用化：bits + 类型表 |
| 叶集合在 build-time/驱动/工具三处各一份 | 单一注册表（build-time 校验与运行时驱动读同一份） |

### 2.4 spike 证据

- `spike-extensible/eel/interpreter.py` 中**不含任何叶名**（E0 检查输出
  `leaf names found in eel/interpreter.py: none`）。
- 固定解释器 258 行（含头/文档），驱动三条真实规则并与其 legacy 过程 SSA 同构
  （report §2）。E1/E2/E3 三次扩展均 `framework digest stable: True`。

---

## 3. 原语注册机制

### 3.1 注册记录（一处）

每条记录：`{op 或 op_template, operand 角色表, results 数, attr schema, type rule, builder 策略}`。
它同时承载"元数据"和"构造入口"，所以**新增一条 ISA 指令 = 恰好一处注册**。

- **理想（自动派生）**：`VPTOOps.td` 是 ODS（`include "mlir/IR/OpBase.td"`，
  见 VPTOOps.td:19），已携带 arguments/results/attr/assemblyFormat。
  新增一个 `pto-tblgen` 后端（或复用 MLIRTableGen）即可把
  `{mnemonic, operand 名与类型约束, result 数, attr 名与类型}` 生成成
  `VMIPrimitiveTable.gen.inc` + 一个生成的 `create` 分派（每 op 一行）。
  这样"加 ISA 指令 = 加 ODS def + 重跑生成"，没有手写注册。
  **可行性边界（待查）**：当前 `pto-tblgen` 只链 `LLVMTableGen`
  （tools/pto-tblgen/CMakeLists.txt:34），不解析 ODS；要自动派生需引入 MLIRTableGen
  或独立 `mlir-tblgen` 调用。本环境无 build，未实测。
- **退路（最小手写）**：一份 `VMIPrimitives.td`，每 op 一条记录，builder 从闭集策略里选。
  **为什么它不再随发射形态增长**：记录粒度是"ISA op"，不是"规则"也不是"发射骨架"。
  新增同形态规则（E1）复用已有记录，零注册；新增类型（E2）只动类型表；
  只有真正新增 ISA op（E3）才加一条记录。

### 3.2 builder 策略是闭集

- 常见 op 用通用构造（按 ODS operand/result 建 MLIR op）：策略 `value`。
- 特例（多结果取 low/high、identity 短路、mask 生产者）用少量命名策略：
  `mask`、`bitcast`、`interleave`、`unpack`、`dup`……
- 新增"策略"是罕见事件（只有 op 的构造方式新），且是通用机制的一部分；
  它不是 per-rule / per-shape 代码。

### 3.3 spike 证据

E3：新增 `Vadd`（复用 `value` 策略）只加 1 条注册记录（5 行含注释），
框架摘要不变，探针规则发射出 `pto.vadd`（report §5）。

---

## 4. 类型归位：新类型要动哪些文件，且它们不属于发射框架

### 4.1 新类型（如 f16x2）的产品改动面

| 文件/层 | 改什么 | 锚点 |
|---|---|---|
| MLIR 类型定义 | 元素类型/载体类型的 ODS 定义 | `include/PTO/IR/VPTOTypeDefs.td`、`PTOTypeDefs.td` |
| 位宽与谓词 | 存储位宽、isXxxType 谓词 | `lib/PTO/IR/PTOTypeUtils.cpp:129`（getPTOStorageElemBitWidth）、`:43`（isPTOBF16x2Type）、`PTOTypeUtils.h:56,62` |
| 合法性/匹配键 | packed class、legality 行 | `VMIPackedClass`（VMICommon.td:69）、`rulePackedClass`，`VMILegalityRules.td` |
| 后端表 | 生成表里该类型出现的形式 | `VMIRuleTableEmitter.cpp` 等 |

### 4.2 为什么它们不属于"发射框架"

- 这些文件定义的是 **MLIR 类型系统与硬件合法性**，被 layout assignment / 合法性检查 /
  地址分析等**多个** pass 共享，不是发射器专有。
- 发射框架对类型只有两个接口：**按名查类型表**、**用闭环类型代数计算**。
  因此新增类型对发射框架是"数据表多一行"，不是"框架多一个分支"。
- spike 证据：E2 只加 1 行类型记录（+1 行注释），规则框架 digest 不变，
  探针规则由 `unknown type 'f16x2'` 变为成功发射（report §4）。

---

## 5. 匹配/选择：谓词机制在这一版里的位置

- **正交**：谓词决定"选哪条规则"（选规则前求值），发射 body 决定"发什么"。
  谓词**不得**进入数据语言 body（predicate-mechanism-design §3.4）。
- **现状**：9 个 `VMIPredicate` def + 9 个手写小函数（VMICommon.td:353-375；
  VMIRuleEmitter.cpp:1412-1475），规则侧 `predicates` 列表是隐式合取。这已满足
  "加一个轴 = 加一个 def + 加进相关规则列表"，**不是 E1/E2 的瓶颈**。
- **本版取舍**：混合。
  - 乘积型产品键（bits/layout/packed/signedness）继续用**闭集枚举列**（现状 `SV_*`）；
  - 形状事实（group-slot 形状、bf16-reduce 等）用**命名谓词 + 小函数**；
  - **不**引入通用条件 DSL：它会把 layout/类型推导的第二套语义搬进选择层，
    与 emission body 的类型代数重复，且没有证据表明选择层是扩展性瓶颈。
- **预算**：`approvedEmitFuncs` 保持 `[]`；`--check-predicates` 继续查
  未用/重叠/双权威。

---

## 6. 与现有系统的关系：共存与迁移路径

### 6.1 feature flag 与按规则切换

- 现有开关：`vmi-rule-emit=off|shadow|drive`（`include/PTO/Transforms/Passes.td:1346`）。
- 现有按规则白名单：`isStepTableDrivenRule`（VMIRuleEmitter.cpp:3305-3330），25 条。
- **本设计把它数据化**：规则记录新增 `emitForm = legacy | interpreted`（或等价字段），
  白名单从 C++ 数组变成数据；切换粒度 = 规则，回退粒度 = 规则。
- 默认值：`legacy`（保持现状行为与生成产物逐字节不变），spike 只读独立目录。

### 6.2 双声明面与退役时机

- 迁移期：TD `emitExpr`（声明面）+ `evalEmit`（发射面）并存，用 `[VMI-RE]` trace 做
  迁移期对账（`declared==emitted`），并用 golden/字节 diff 作强 oracle。
- 退役条件（全部满足才删 `evalEmit`）：
  1. 该规则已切 `interpreted` 且 SSA 同构 + 迁移期字节相同；
  2. 已冻结 golden（emit-expr-correctness-model §4.2 E2）；
  3. 七条回归口径全绿（migration-plan §2）；
  4. 剩余无声明/阻塞规则有显式处置（D3：208/208）。
- **在条件 1–3 满足前，旧路径是唯一强 oracle，不得先删**。

### 6.3 与 memory 侧结构过程的关系

- memory 69 条走 `procedure` / 40+ 个 `matchAndRewrite`，其过程体不可对账。
  本设计**不**试图把地址/掩码算术塞进数据语言；它们继续走记录级 `call` 逃逸
  （与 `emitFunc` 同形），计入逐名审批。
- 发射框架的可扩展性主张只覆盖 cast 侧的声明式规则；memory 的收敛是独立工作
  （migration-plan S2a）。

---

## 7. 验证与验收

### 7.1 SSA 同构验收

定义（E4）：两个发射结果同构，当且仅当

- 输入类型序列相同；
- 对每个结果槽 i，其生产者的结构项相同；
- 全部节点的结构项多重集相同；

结构项 = (op, 规范化操作数, 结果类型, 已设属性)。**不含发射序号**，
所以 part-major/chunk-major 等无语义重排不算差异。

- 实现：spike `eel/isomorphism.py`。
- 判别力（负控制，report §6）：错 part / 错宽度 / 交换结果槽三类扰动均被拒。
- 产品侧：`[VMI-RE]` trace 需补 operand id 才能做操作数级对账（现无；
  emit-expr-correctness-model §3.5 第 2 条，标 gap）。

### 7.2 数值/仿真 oracle

- **迁移期**：旧路径输出为 golden，逐字节比对（现有 shadow/字节 diff 资产）。
- **切换后**：B 类静态不变量 + golden + lit 回归 + **CA 模型抽样**。
  CA 按 handler 族各取代表向量，覆盖 mask 位宽 8/16/32、ratio 2/4、
  lane-stride 1/2/4、part-major（S4-step3-ca-model-sampling-plan.md）。
- **诚实边界**：CA harness 是否可复用、需要多少向量，**待查**；本文不虚构覆盖数。
- spike **不做**数值/仿真，只做 SSA 形状（report §8 限制）。

### 7.3 E1/E2/E3 实验：步骤、判定、实际改动

实验在 `spike-extensible/` 下，命令：

~~~bash
cd docs/designs/rulebase-td-skeleton/spike-extensible
python3 experiments/run_experiments.py        # exit 0
~~~

| 实验 | 步骤 | 判定 | 实际改动（实测） |
|---|---|---|---|
| 基线 | 用 EDL 表达 R_XF_16_32_LS2_C / R_TI_32_16_D2_C / R_BC_EQWIDTH，与 legacy 过程比 SSA | 4/4 同构 | 见 report §2 |
| E1 | 追加 R_XI_16_32_LS2_C（同形态，真实规则） | 同构 + 框架摘要不变 | 规则数据 +10 行（含 3 注释），框架 0 行 |
| E2 | 追加类型 f16x2 + 探针规则 | 加前 unknown type，加后发射；框架摘要不变 | 类型表 +2 行（含 1 注释），框架 0 行 |
| E3 | 追加 Vadd 注册 + 探针规则 | 加前 unregistered，加后发射 `pto.vadd`；框架摘要不变 | 注册表 +5 行（含 1 注释），框架 0 行 |

- 框架一次性成本：`eel/*.py` 8 文件 1157 行（含 oracle 与同构检查），其中解释器本身 258 行。
- 基线数据 3 文件 55 行；实验驱动 1 文件 344 行。
- 逐字节 diff 与完整输出：`spike-extensible/report.md`、`experiments/last-run.txt`、
  `experiments/results.json`。

### 7.4 产品级验收如何扩展到 61/139

1. 先按 §6.1 把 `emitForm` 数据化，保留 25 条现状；
2. 用新数据语言重写 36 条阻塞族的声明（掩码 pattern / unpack / view / interleave / source-index），
   每族按七条口径 + §7.1 同构 + §7.2 golden/CA 收口；
3. 再补 78 条无声明规则；
4. 目标：139/139 有显式处置；每一步的"新增成本"按 E1/E2/E3 分类记录，作为扩展性度量。

---

## 8. 风险与代价

1. **解释器变成 DSL 的复杂度**：语法/语义/求值的规范面变大；必须像现在一样有
   build-time 校验器与单一 schema（避免出现第二解析器）。缓解：数据语言只保留
   let/foreach/叶子调用 + 闭环表达式；逃逸走 call。
2. **性能**：每叶查表 + 类型表达式求值，比现状硬编码 if 链慢。缓解：注册表在
   初始化时编译成数组/函数指针；连接数级别的小表；迁移后用真实负载测（现状
   emission-representation-study §1.2 的 28 过程分派也是常数级）。**未测**。
3. **与内存侧结构过程（emitFunc/procedure）的关系**：过程体仍不可对账；
   逃逸预算是逐名审批，不是数量上限。若不批准逃逸，memory 无法被覆盖。
4. **顺序语义 vs 迁移期字节**：验收宣布顺序无关，但迁移期 lit 与生成 IR 仍是顺序敏感的。
   必须有"规范调度"并逐字节对账，否则会出现大量无意义 lit churn。
5. **自动派生原语的构建成本**：`pto-tblgen` 目前不解析 ODS；引入 MLIRTableGen 的
   工作量与可行性**待查**（§3.1）。
6. **类型系统仍是 C++**：新类型要动 ODS/位宽/谓词/合法性（§4）。本设计只保证
   **发射框架**零改动，不保证"加类型零 C++"。
7. **无数值证明**：SSA 同构不等于硬件语义正确；必须靠 CA/golden（§7.2）。
8. **跨层同步**：TD schema、build-time 校验器、`pto-tblgen` 投影、检查器、trace 五处
   需同批改（ptoas-project-development 的多层同改要求）。

---

## 9. 本文解决/不解决；停机状态与下一步

**解决**：给出以新增成本定义的 E1–E4 目标；给出数据语言、固定解释器、原语注册、
类型归位、谓词定位、共存迁移、验证协议；并用独立 spike 实测 E1/E2/E3 成立、
三条真实规则与 legacy 过程 SSA 同构。

**不解决**：
- 不改任何产品路径（本任务边界）；`emitForm` 字段、`pto-tblgen` 注册后端、
  pattern/Plt/gap 族的声明重写都只是设计；
- 谓词选择层不重构（判为非瓶颈）；
- memory 结构过程不收敛；
- 数值/仿真与 CA harness 复用性**待查**；
- 自动派生原语的 MLIRTableGen 可行性**待查**。

**下一步（精确到动作）**：
1. 在 `VMICommon.td` 加 `emitForm`（或等价）字段，把 `isStepTableDrivenRule`
   的 25 条搬到数据；跑七条口径确认生成表/行为不变。
2. 按 §7.4 顺序先做"view 族"（13 条）与"掩码 pattern 族"（10 条）：
   给数据语言加 `type=` 与 `pattern=`，补 trace 字段，逐族字节 diff。
3. 评估 `pto-tblgen` 引入 MLIRTableGen 的成本，决定"自动派生"还是"手写注册表"。
4. 冻结 golden 后再进入删 `evalEmit` 的批次。

**仓库状态**：本任务只新增 spike 文件与本文档，未改产品代码/TD/产物；
`--check-declared-emitted`/`--check-emitfunc-approval`/`--check-predicates` 基线保持绿。
