<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 命名谓词机制设计（形态 A）：替换 selector 列与中心 deriveSelector

> **性质**：设计文档。**未改任何 .td / C++ / Python / 生成物 / 数据**，只新增本文档。
> **权威树**：`.work/upstream-port/workspaces/port-upgrade-recon`（`feature/vmi-layout-solver-cost-rework` @ `d97af2e81`）。
> **用户已拍板**：采用 **(A) 命名谓词机制**（LLVM 式“每谓词一个命名 def + 规则声明谓词列表”，R1/R2/R3/R10）。
> **依据**：调研 `process/industry-predicate-mechanisms.md`（R1–R19、A1–A9、§6 三轴推荐）；`design-first-review.md` D3/D7、§8-13/§8-20；`process/representation-spec.md`（形态 A、DEC-7/8/9/12/15、C0–C9）；`external-td-alignment-gap.md` §3.1（三读取器）/§3.6（数据表 + 运行时解释器）；现状实现 `VMICommon.td`、`VMIRuleEmitter.cpp`、`VMIRuleTableEmitter.cpp`、`tools/vmi-rulegen`。
> **引用口径**：外部机制主张一律引用 R#/A#；属我们的取舍标 **[设计选择]**；由现有事实外推标 **[推断]**。
> **边界**：本文只替换“可变体选择”的谓词载体；**不**改匹配键（op/srcBits/dstBits/srcLayout/dstLayout/packed）、不改行序（rank/priority/specificity/name）、不改 emit 模型（形态 A）。**谓词不进 `emitExpr`**（见 §3.4）。
>
> **修订 2026-10-09 — 删除 `evalPoint`**：用户裁定 `VMIPredicate` 不再携带求值时机字段。全部谓词一律在选规则之前求值，
> 只有选前（bind）事实可以作谓词；选后语义由 `variants` / `selectVariant` 承担。故 `evalPoint_` 参数、`evalPoint` 字段、
> 生成表 `VMIPredicateEntry.evalPoint` 列，以及生成器/`--check-predicates` 的 `E_PREDICATE_NOT_BINDABLE` 报错一并删除。
> 依据 DEC-12“概念必须有真实规则作存在理由”：7 个谓词全部是 bind，无任何 `postMatch` 实例。下文相应处已改为单字段形态；
> 保留的“bind / postMatch”措辞只用于描述 `variants` 侧的选后语义，不再属于谓词 schema。

---

## 0. 一页速览

| 问题 | 本设计的答案 | 依据 |
|---|---|---|
| 谓词怎么写 | TD 源 `def P_<name> : VMIPredicate<"cppFn">`，每条一个命名 def | R1 |
| 规则怎么声明 | `let predicates = [P_a, P_b];`，列表 = 该 entry 要求这些谓词全部成立 | R2 |
| 与或非 | And = 列表；Or = 多条 entry；Not = 互补具名 def | R3、DEC-7 |
| 组合子 | **不自建、不默认引入**。当前 3 轴规模 (c) 足矣；(a)/(b) 列为可选评估 | R3/R10、§2 |
| 求值 | 每谓词一个独立小函数（统一签名），输入为匹配前 bindings | R1、R16 |
| 注册 | TableGen 封闭 def 集合 + 生成器发射函数指针表；typo 是链接错误 | R1、R7 |
| 匹配 | `findS1Rule` 对候选求值 `all(predicates)`，与 srcBits/srcLayout/packed 并列 | R2/R7 |
| 三轴 | saturate → 布尔谓词；bf16-reduce → 一个小谓词函数（或等价列表合取）；符号性 → 闭集枚举匹配键 | §5 |
| 删除什么 | `deriveSelector`、`selectorMatches`、`selector` 列；guard/bf16PairGuard 并入谓词 | R19、A1/A5 |
| 新增轴改动 | 加一个 def + 加进相关规则列表；不动其他规则、不动匹配器结构 | R1/R2/R6/R10 |

一句话：**把“先派生的实例标签 + 与自由字符串列做 ==”换成“命名谓词 + 规则声明列表 + 生成出来的函数指针表”；中心化的只是生成出来的求值表，不是手写的分派 if 链**（R17 的负结论即此）。

---

## 1. 被取代的现状（证据）

### 1.1 selector 列与中心派生

- 规则侧：`VMICommon.td` 的 `VMIRuleTableEntry.selector`（`VMICommon.td:531-535`）与 `VMIEmitRule.selector`（`VMICommon.td:625-630`）都是自由 `string`；空串被注释明确为通配（an empty value is the any-selector wildcard）。
- 发射侧：`bind()` 在选规则前调用 `deriveSelector()` 派生实例串（`VMIRuleEmitter.cpp:1299-1305`），`findS1Rule` 用 `selectorMatches` 做等值（`VMIRuleEmitter.cpp:880-895`）。
- 派生侧：`deriveSelector()` 是一条中心 if 链（`VMIRuleEmitter.cpp:1340-1404`）：`carrier/lane`、`gs_reduce/gs_elementwise`、`dense/legacy`、`legacy_{src}_{dst}`。
- 生成侧：`VMIRuleTableEmitter::renderRow` 把 `selector` 渲染为第 12 列（`VMIRuleTableEmitter.cpp:196-201`），C++ 落到 `VMIRuleDecl.selector`（`VMIRuleEmitter.cpp:572-576`），Python 落到 `sources.py:463-466`。

这就是调研 R17/A1 的形态：**中心派生实例标签 + 与自由字符串列做 ==**，成熟系统里未找到先例（R17）。

### 1.2 三个轴与 23 个字面量

`VMICastConvertRules.td` 共 23 处 `let selector = "..."`，取值域恰好 9 个串：

| 轴 | 规则（def） | selector | deriveSelector 分支 |
|---|---|---|---|
| saturate | `R_TI_16_8_GS_LANE` / `R_TI_16_8_GS_CARRIER` | `lane` / `carrier` | `:1342-1346`（`saturate == NOSAT`） |
| bf16-reduce | `R_TF_BF16_F32_GS_ELEM` / `R_TF_BF16_F32_GS_REDUCE` | `gs_elementwise` / `gs_reduce` | `:1347-1357` + `groupSlotBf16ReduceHolds` `:1436-1458` |
| 符号性 | `R_XU_{8_16,16_32,8_32}_GS_DENSE` 与 4 个 `..._LEGACY_{UU,UI,IU,II}` | `dense` + 4 个 `legacy_*` | `:1358-1402` + `vmiRuleIntegerSignednessToken` `:1320-1334` |
| 符号性（ExtSI） | `R_XI_{16_32,8_32}_GS_DENSE/LEGACY` | `dense` / `legacy` | `:1390-1392`（ExtSI 无符号性轴） |

### 1.3 现状的失败模式（与 A1–A6 一一对应）

| 反模式 | 现状证据 | 后果 |
|---|---|---|
| A1 中心 if 链 | `deriveSelector` `:1340-1404` | 每加一轴都要改中心函数 |
| A2 自由字符串、值域不受 schema 约束 | `selector` 是 `string`；9 个取值只存在于 if 链与字面量 | 打错/漏填无法在 schema 层发现 |
| A3 隐式空串通配 | `selectorMatches` `:880-882`：`rule.selector.empty() || rule.selector == selector` | 漏填即静默变宽，不是报错 |
| A4 不可取反/组合 | `selectorMatches` 只有 `==` | 表达不了 not / and |
| A5 同一事实两处权威 | `deriveSelector` 与 `groupSlotBf16ReduceHolds`（handler 又 re-check）；`bf16PairGuard` 独立位 + `guardFails` `:1406-1415` 再算一遍 | 漂移风险；`design-first-review.md` §8-13/§8-20 已点名 |
| A6 优先级藏行序 | `findS1Rule` 取表序首个 `:890-912`；行序由 `(rank, priority, specificity, name)` 派生 `VMIRuleTableEmitter.cpp:177-186` | 本设计**不**改排序，只让“这条为什么命中”显式（§6.3） |

> 另有 `VMIGuard.expr`（`VMICommon.td:443-447`）、`VMIVariantAxis.guard`（`VMICommon.td:497-511`）两处自由字符串，以及 `VMIMemoryRule.guard`（`VMICommon.td:541-551`，值是 C++ 访问器名）。三者同属 A2/A5，本设计统一处理（§3.5）。

---

## 2. 决策：组合子要不要自己做

用户问题：组合子走 (a) 复用 MLIR `CPred/And/Or/Neg`、(b) 自建 TableGen dag 组合子 + 小递归求值器、(c) 不做组合子语法（组合即具名谓词）？**结论：(c)，(a)/(b) 只作可选评估，不默认引入。**

### 2.1 (a) 复用 MLIR 的 CPred/And/Or/Neg —— 不推荐

- 先例存在：MLIR 的 `Pred/CPred + And/Or/Neg/SubstLeaves/Concat` 是最完整的算子集（**R10**）。
- 代价高：`pto-tblgen` 目前只链接 `LLVMTableGen`，是自建 backend（`external-td-alignment-gap.md` §3.1(b)/§3.6）。引入 MLIR 组合子类（`mlir/include/mlir/TableGen/Predicate.h`、`OpBase.td`）等于给一个只读我们 TD 的工具加一层 MLIR 构建依赖。
- 更关键：`CPred` 的叶子体是 **C++ 表达式字符串**（R10），恰好把 A2/A5 的自由字符串重新引入谓词定义；为三个平凡的 dag 包装类引入整套机器，不划算。
- **结论**：不推荐。R10 可复用的是“有组合子”这件事，不是它的叶子载体。

### 2.2 (b) 自建 TableGen dag 组合子 + 小递归求值器 —— 暂不采用（保留升级路径）

- 形态：`(AllOf P_a P_b)` / `(Not P_a)` / `(AnyOf P_a P_b)` 用 TableGen 原生 `dag`（或匿名 class）表达；生成器展平为后序 id 序列，C++ 一个递归求值器。
- 成本：schema 约 3 个 class；生成器 flatten + 校验；C++ 递归求值约 30–50 行；Python 三读取器要解析同一嵌套（`external-td-alignment-gap.md` §3.1 的同步成本）。
- 先例：R1/R3（LLVM 命名谓词 + `all_of/any_of/not`）、R10（MLIR）。注意 LLVM 的组合子是**编译期展开成选码代码**，我们是**运行时求值**，属类比（调研 §6 已如此标注）。
- **结论**：暂不采用，作为既定后备（触发条件见 §2.4）。

### 2.3 (c) 不做组合子语法，组合即具名谓词 —— **推荐**

- And：规则侧 `predicates` **列表本身就是合取**，无需任何组合子 class。
- Not：互补事实各写一个具名 def（`P_SatNosat` / `P_SatActive`），否定在 def 内显式——这正是 LLVM Mips 同轴两侧两个独立 def 的做法（**R3**：`IsPTR64bit` / `IsPTR32bit`）。
- Or：由**多条规则 entry** 表达，每条一个谓词列表；这与 `representation-spec.md` DEC-7“不同变体 = 不同规则”和现状 selector 已把同一 key 拆成多个 def 的事实**同构**（§1.2），规则内不需要 Or。
- 组合谓词：某合取若只一条规则用，直接写一个小谓词函数（R16 的“候选 = 独立约束”）。

### 2.4 定案与升级触发条件

**定案 [设计选择]：采用 (c)。** 基础设施工资：一个新 class `VMIPredicate`、一个新字段 `predicates`、一个生成器列、一个 C++ 求值/匹配点、一个 Python 投影字段。没有新语法、没有递归求值器。

**升级到 (b) 的触发条件**（任一满足才引入组合子语法）：① 同一合取复合谓词被 ≥5 条规则引用且 def 名不再自解释；② 出现必须写在**单条规则内**的析取（多条 entry 会造成 emit 声明重复）；③ 需要嵌套否定（`not (A and B)`）而互补 def 要写多个。

**bf16-reduce 的 And 用 (c) 是否够**：**够。** 当前 `groupSlotBf16ReduceHolds` = `fastmathZNoSat` AND 布局事实（`:1436-1458`）。最小写法是**一个小谓词函数** `P_GsBf16Reduce`（体内复刻现函数），互补项写 `P_GsBf16Elementwise`；等价写法是把 `fastmathZNoSat` 拆成 `P_FastmathZNoSat` 后写成列表 `[P_FastmathZNoSat, P_GsBf16Reduce]`（列表即合取）。两种都不需要 `AllOf`/`Not` class（§5.2 以单函数为主）。

---

## 3. TD schema

### 3.1 谓词 def（TD 源）

确认口径：**定义在 TD 源** `VMICommon.td`，**规则声明在 TD 源**，两者同属规则库源码。

```tablegen
// VMICommon.td
// 一个命名谓词。fn 是 C++ 求值函数名（封闭注册表校验，typo 是链接错误）。
// reason 记录“为什么需要”。求值时机不是字段：谓词一律在选规则之前求值。
class VMIPredicate<string fn, string reason = ""> {
  string fn = fn;
  string reason = reason;
}

// pred 的“名字”就是 def 名（P_<name>），不存在第二个人类可读 name 字段。
def P_SatNosat : VMIPredicate<"evalPredSatNosat",
    "TruncI 16->8 GS: saturate == NOSAT takes the bitcast-only carrier route">;
def P_SatActive : VMIPredicate<"evalPredSatActive",
    "TruncI 16->8 GS: any other saturation takes the active-slot vcvt lane route">;
```

- `fn` **不是**自由字符串语义：生成器把它发射进函数指针表，写错即链接失败；`--check-predicates` 校验它 ∈ 注册表（§4.2、§9，对照 A2/A3）。
- 求值时机**不是**字段：谓词一律在选规则之前求值（`findS1Rule` 对 pre-selection bindings 求值）；只有选前事实可以作谓词，选后语义属 `variants`/`selectVariant`。
- `reason` 对应 R16/DEC-12“概念必须有真实规则作存在理由”；一个 def 无规则引用 ⇒ `E_PREDICATE_UNUSED`。

### 3.2 规则侧声明

```tablegen
class VMIEmitRule {
  ...
  // 命名谓词列表；语义 = 列表内全部为真（隐式合取 / AllOf）。
  // [] 只在“该 cover key 上唯一候选”时合法（见 §9 通配语义）。
  list<VMIPredicate> predicates = [];
  // 符号性：闭集枚举匹配键（不是谓词）。
  VMISignednessView srcView = SV_Any;
  VMISignednessView dstView = SV_Any;
  ...
}
def R_TI_16_8_GS_CARRIER : VMIEmitRule {
  let op = "pto.vmi.trunci";
  let srcBits = [16];  let dstBits = [8];
  let srcLayout = GS<8, 8>;  let dstLayout = GS<8, 8>;
  let rulePackedClass = PC_Integer;
  let predicates = [P_SatNosat];
}
def R_TI_16_8_GS_LANE : VMIEmitRule {
  ...  let predicates = [P_SatActive];
}
```

`VMIRuleTableEntry`（Gen A 未迁移的 bypass 记录）同样加 `predicates` 字段、删 `selector`，保证两张表字段面一致。

### 3.3 求值时机约束（无求值位置字段）

- 谓词一律在 `bind()` 阶段（`VMIRuleEmitter.cpp:1284-1302`）与 `findS1Rule` 之前求值——输入只有 `VMIRuleBindings`（op、类型、bits、rounding、saturate、part 类型）。**只有选前可得的事实允许做谓词。**
- 选后（命中后）语义不属于谓词 schema：它由 `variants` / `selectVariant` 承担，不能写进规则的 predicates 列表。
- **硬约束**：一个判据若在 `findS1Rule` 之前算不出来，这条规则**不能**拆成谓词规则；它只能保留为单条记录，发射走 `emitFunc`（形态 A 的逐名审批例外，DEC-8/DEC-9），由过程体内部决定分支。**本迁移不新增任何 emitFunc**：三轴判据全部来自 bindings，故全部在选前可得（§5）。

### 3.4 谓词不进 emitExpr

形态 A 的 `emitExpr`（`representation-spec.md` §1）只表达“发什么”（`Pset/Vcvt/Vor/ForEach` 数据流）；谓词只表达“这条 entry 何时被选中”。两者正交：谓词解决**规则选择**，emitExpr 解决**发射骨架**。因此：

- 谓词**不得**作为 `emitExpr` 的叶子或算子；`form_a.py` 的叶子闭集 `CANONICAL_TRACE_OPS` 与 domain 闭集 `BINDING_DOMAINS`（`form_a.py:57-99`）**不因谓词扩充**。
- 检查器 C0–C9 不判谓词（它假定规则已被选中，`representation-spec.md` §3.5 第 5 条）。

### 3.5 与既有 guard / variants / bf16PairGuard / VMIMemoryRule.guard 的关系

**目标：一个事实只有一个载体，且只被求值一次。**

| 既有字段 | 现状 | 本设计处置 | 时序 |
|---|---|---|---|
| `guards` / `VMIGuard.expr` | 自由串；C++ 只在 `widthRelation` 处派生宽度关系（`VMIRuleTableEmitter.cpp:138-149`） | `expr` 串删除或降为 `reason`；被求值的 guard 事实并入 `predicates`（宽度关系已由 `VMIRuleDecl.widthRelation` 承载，去重为一处） | 同 bind |
| `bf16PairGuard`（bit） | 独立位 + `guardFails` 命中后再算（`:1406-1415`） | 改成 `P_Bf16SameLayoutPair` 进入规则 predicates；删 `bf16PairGuard` 与 `guardFails` | bind（其事实只依赖类型与布局，bind 已有） |
| `variants` / `VMIVariantAxis.guard` | 自由串；`selectVariant` 命中后再算（`:1417-1430`） | 保留“命中后选发射变体”的语义，但 guard 串改为 `list<VMIPredicate>`，用**同一求值器**；若某变体已由规则 predicates 唯一决定，则**禁止**再声明该变体（避免同一事实两处权威） | 选后（命中后，不变） |
| `VMIMemoryRule.guard` | C++ 访问器名自由串（`VMIMemoryRules.td:28` 等） | 同一机制：改为 predicates；本轮只覆盖 cast 规则，memory 按同一形态跟进（§8 步骤 5） | bind |

**分工（谁前谁后）**：规则 `predicates`（参与 `findS1Rule`，决定**哪条 entry**）→ `selectVariant` 的变体选择（决定**选中后发哪个骨架**）→ 发射。**guard 在选中之后**（`guardFails`），**谓词一律在选规则之前**；本设计把能在选前求的 guard 事实前移为谓词，只把真正的选后语义留给 variants。

**避免两处权威**：① 一个事实只写一个谓词 def，任何地方需要都引用同一 def；② `selectVariant` 不再重算已在 bind 求得的事实，而读 `bindings` 缓存的谓词结果（现状 `groupSlotBf16ReduceHolds` 在 `deriveSelector` `:1354` 与 `selectVariant` `:1425` 各算一次，正是要消除的 A5）；③ 规则 predicates 与变体谓词若引用同一 def，`--check-predicates` 报 `E_PREDICATE_TWO_AUTHORITIES`。

### 3.6 符号性：闭集枚举匹配键（不是 9 个谓词）

[设计选择]，依据 R7（GCC `define_attr` 在 schema 声明值域）+ A9（不要把 signedness 做成 9 个谓词的笛卡尔积）：

```tablegen
class VMISignednessView<string v> { string view = v; }
def SV_Any      : VMISignednessView<"any">;       // 显式“该轴不约束”
def SV_Signed   : VMISignednessView<"signed">;
def SV_Signless : VMISignednessView<"signless">;
def SV_Unsigned : VMISignednessView<"unsigned">;
```

- 规则侧：`let srcView = SV_Unsigned; let dstView = SV_Signless;`（即现状 `legacy_unsigned_signless`）。
- 匹配器在 bind 时算 `(srcView, dstView)`，当作**匹配键的一列**，与 `srcBits/srcLayout/packed` 并列比较。`SV_Any` 是**显式声明**的值（不是空串），且受 shadow 检查（§9）。
- 值域扩展（新增一种 view）改 schema 枚举，不改中心函数、不加谓词。

---

## 4. 求值、注册与匹配

### 4.1 每个谓词一个独立小函数（统一签名）

`VMIRuleEmitter.cpp` 内新增一组静态函数，签名统一（输入 = 匹配前 bindings）：

```cpp
// 一个谓词 = 一个独立小函数；只读 bindings，无副作用，可在 findS1Rule 之前调用。
static bool evalPredSatNosat(const VMIRuleBindings &b);
static bool evalPredSatActive(const VMIRuleBindings &b);
static bool evalPredFastmathZNoSat(const VMIRuleBindings &b);
static bool evalPredGsBf16Reduce(const VMIRuleBindings &b);
static bool evalPredGsBf16Elementwise(const VMIRuleBindings &b);
static bool evalPredGsDenseShape(const VMIRuleBindings &b);
static bool evalPredGsLegacyShape(const VMIRuleBindings &b);
static bool evalPredBf16SameLayoutPair(const VMIRuleBindings &b);
```

- 函数体就是现有判据的**原样搬移**：`evalPredSatNosat` = `b.saturate && b.saturate.getValue() == "NOSAT"`（`:1344`）；`evalPredGsBf16Reduce` = 现 `groupSlotBf16ReduceHolds`（`:1436-1458`）；`evalPredGsDenseShape/LegacyShape` = 现 `deriveSelector` 的 `denseShape/legacyShape`（`:1376-1388`）。这保证“拆谓词 = 改名，不改计划”（现状注释 `:1336-1339` 的同一承诺）。
- 规则谓词不得引用 `bindings.rule`（它只能在选规则之前求值）；依赖已命中规则的选后语义只属于 variants。

### 4.2 注册表与生成器如何把谓词列表发射进生成表

- **闭集来源**：所有 `VMIPredicate` def 构成注册表。生成器按 def 名稳定排序赋 dense id，产出 `VMIPredicateTable.gen.inc`：`{PredId::SatNosat, &evalPredSatNosat, "P_SatNosat"}`。typo 的 fn 是**链接错误**（不是静默通配），这是与 A3 的本质区别。
- **行发射**：改 `VMIRuleTableEmitter::renderRow`（`:190-202`），把最后一列 selector 换成**谓词引用列** + `srcView/dstView` 词：

```text
Before:
{"R_TI_16_8_GS_CARRIER", VMIRuleOpClass::TruncI, 16, 8, "gs*", "gs*", "Integer", false, false, false, "", "carrier"},
After:
{"R_TI_16_8_GS_CARRIER", VMIRuleOpClass::TruncI, 16, 8, "gs*", "gs*", "Integer", false, false, false, "", "Any", "Any", {PredId::SatNosat}},
```

- `VMIRuleDecl` 相应把 `StringRef selector` 换成 `ArrayRef<VMIPredicateId> predicates` + `StringRef srcView, dstView`（`VMIRuleEmitter.cpp:572-576`）。
- **过渡期可选并存**：步 1 允许 selector 列与 predicates 列并存，步 3 删 selector（§8）。
- **行序不变**：排序键仍是 `(rank asc, priority desc, packed-class specificity, name)`（`VMIRuleTableEmitter.cpp:177-186`），谓词不进排序键（避免 A6 恶化；显式 benefit 化是 R11/R13 的后续，不在本设计）。

### 4.3 匹配器如何求值并参与匹配（必须在选规则之前）

`findS1Rule`（`:885-915`）改为：

```cpp
for (rule : getS1Rules()) {
  if (rule.opClass != opClass) continue;
  if (!layoutPairMatches(rule, ...)) continue;
  if (!packedClassAccepts(rule.packed, packed)) continue;
  if (!viewAccepts(rule.srcView, srcView) || !viewAccepts(rule.dstView, dstView)) continue;
  if (!allPredicatesHold(rule.predicates, bindings)) continue;   // 与 srcBits/srcLayout/packed 并列
  ... width relation / bits ...
}
```

`allPredicatesHold` 对 id 列表逐个查函数指针表并调用；任一为假即跳过。**求值发生在选规则之前**：否则同 cell 的两条 entry 无法区分，也过不了探针唯一性（`checks.py` 的唯一性/去重）。求值结果缓存在 bindings，供选后（variants）读取复用，避免重复求值。

### 4.4 三读取器同步

谓词进入三处（`external-td-alignment-gap.md` §3.1）：① `pto-tblgen` 的 `VMIRuleTableEmitter` 渲染 predicates；② `VMIRuleTable.gen.inc` 数据表；③ Python `sources.py` 投影 predicates（替换 `:463-466` 的 selector），供 `checks.py` 做静态唯一性/去重。三处读同一批 def；Python **不做**真值求值（与现状 selector 一样是“不透明分区标签”），真值只在 C++。

### 4.5 求值时机约束与 emitFunc 边界（重申）

规则 predicates 一律在选规则之前求值（§3.3）。若某判据在选前不可得：该规则不能拆，保留单条记录 + `emitFunc`（需用户逐名批准）。**本迁移不新增/不批准任何 emitFunc**，三轴判据全部在选前可得。

---

## 5. 三个轴的映射

### 5.1 saturate → 独立布尔谓词

```tablegen
def P_SatNosat : VMIPredicate<"evalPredSatNosat",
    "TruncI 16->8 GS: saturate == NOSAT takes the bitcast-only carrier route">;
def P_SatActive : VMIPredicate<"evalPredSatActive",
    "TruncI 16->8 GS: any other saturation takes the active-slot vcvt lane route">;

def R_TI_16_8_GS_CARRIER : VMIEmitRule { ... let predicates = [P_SatNosat]; }
def R_TI_16_8_GS_LANE    : VMIEmitRule { ... let predicates = [P_SatActive]; }
```

有直接先例（R2 规则侧列表；R3 取反用互补 def；R6 GCC 条件串）。`P_SatActive` 的求值体就是 `!evalPredSatNosat(b)`；写成独立 def 而非中央 Not 包装，符合 R3 的 Mips 两 def 形态。

### 5.2 bf16-reduce → 一个小谓词函数（等价列表合取）

**推荐（最省）**：一个小谓词函数复刻现 `groupSlotBf16ReduceHolds` 的合取（fastmathZNoSat AND 布局事实）：

```tablegen
def P_GsBf16Reduce : VMIPredicate<"evalPredGsBf16Reduce",
    "fastmath Z/NOSAT AND group-slot BF16 reduce layout facts">;
def P_GsBf16Elementwise : VMIPredicate<"evalPredGsBf16Elementwise",
    "complement of P_GsBf16Reduce for the same fastmath mode">;

def R_TF_BF16_F32_GS_REDUCE : VMIEmitRule { ... let predicates = [P_GsBf16Reduce]; }
def R_TF_BF16_F32_GS_ELEM   : VMIEmitRule { ... let predicates = [P_GsBf16Elementwise]; }
```

**等价写法（把合取摊在规则列表里，列表即 AllOf）**：`let predicates = [P_FastmathZNoSat, P_GsBf16Reduce];`。两种语义相同，都不需要组合子 class；推荐前者，因为它与现有函数一一对应、改动最小。

注意：现状两条 def 同时带 `variants = [VA_GsBf16Reduce, VA_GsElementwise]`（`VMICastConvertRules.td:1349/1363`），而分区其实由 selector 完成 ⇒ 同一事实两处权威。本设计规定：变体若已被规则 predicates 唯一决定则删除该变体；**但删除会改 shadow trace 的 variantId，故列为后续统一项，不放进“行为不变”的机械迁移**（§8）。

### 5.3 符号性 → 闭集枚举匹配键（不是 9 个谓词）

```tablegen
// 形状仍是谓词（互斥两分支）
def P_GsDenseShape  : VMIPredicate<"evalPredGsDenseShape",
    "numGroups equal, slots==laneStride==1, slots in {2,4,8}">;
def P_GsLegacyShape : VMIPredicate<"evalPredGsLegacyShape",
    "numGroups equal, slots equal in {1,8}, laneStride == ratio for slots==8">;

// 符号性是匹配键枚举列
def R_XU_16_32_GS_LEGACY_UI : VMIEmitRule {
  ...
  let predicates = [P_GsLegacyShape];
  let srcView = SV_Unsigned;
  let dstView = SV_Signless;
}
```

ExtSI（只接受 signed）无符号性轴：`srcView/dstView` 保持 `SV_Any`（显式），只有形状谓词。依据：R7（值域在 schema 声明）+ A9（不做 9 个谓词的笛卡尔积）；属我们的取舍。

### 5.4 映射总表

| 轴 | 现状 | 本设计 | 先例强度 |
|---|---|---|---|
| saturate | `selector = "carrier"/"lane"` | `P_SatNosat` / `P_SatActive` | 直接（R2/R3/R6） |
| bf16-reduce | `selector = "gs_reduce"/"gs_elementwise"` | 单函数 `P_GsBf16Reduce` / `P_GsBf16Elementwise`（或列表 `[P_FastmathZNoSat, P_GsBf16Reduce]`） | 直接（R2/R16；R3/R10 为列表合取语义） |
| 符号性 | `selector = "legacy_{src}_{dst}"` | `srcView/dstView` 闭集枚举列 | 混合（R7 直接；谓词笛卡尔积是类比，明确不采用，A9） |
| 形状 | `selector = "dense"/"legacy"` | `P_GsDenseShape` / `P_GsLegacyShape` | 直接（R2/R16） |
| 未来轴 | 改 `deriveSelector` + 新字面量 | 加一个 def + 加进相关规则列表 | 直接（R1/R2/R3/R6/R10） |

---

## 6. 扩展性与反模式对照

### 6.1 新增一个轴要改什么、不动什么

**改**：① 新增谓词 def 与其 C++ 求值小函数（乘积型则改为枚举列 + 词表）；② 需要它的**那几条**规则的 predicates 列表/枚举字段。

**不动**：其他任何规则；匹配器结构（只多一个函数指针表或枚举列比较）；生成器排序；形态 A 的 emit 表达式；C0–C9 检查器；form_a 闭集。

### 6.2 取反与与或如何表达（(c) 定案）

| 逻辑 | 表达 | 先例 |
|---|---|---|
| And | 规则 predicates 列表（隐式合取）；或单函数内部合取 | R2 |
| Not | 互补事实各一个具名 def | R3（Mips 同轴两 def） |
| Or | 多条规则 entry，每条一个谓词列表 | DEC-7“不同变体 = 不同规则”；现状 selector 已按此拆 def |
| 复合共享 | 写一个具名谓词 def，体内合取 | R16（独立约束） |

### 6.3 反模式对照表

| # | 反模式 | 本设计如何避免 |
|---|---|---|
| A1 | 中心 if 链维护 per-rule 属性 | 删 `deriveSelector`；集中在**生成出来的**函数指针表与匹配循环，不是手写分派（R1/R6/R10） |
| A2 | 自由字符串、无声明值域 | 谓词取值域 = `VMIPredicate` def 闭集；fn 经注册表校验且 typo 是链接错误；符号性用 schema 声明的枚举（R7） |
| A3 | 隐式空串通配 | 删除空串通配；`predicates = []` 仅在唯一候选时合法且必须显式写出；枚举 `SV_Any` 是显式声明值，受 shadow 检查（§9） |
| A4 | 不可取反/组合 | §6.2：列表合取、互补 def 取反、多条 entry 析取（R3） |
| A5 | 同一事实两处权威 | `bf16PairGuard`/`VMIGuard.expr` 并入谓词；variants 用同一求值器且禁止与规则谓词重复；`selectVariant` 读缓存（§3.5） |
| A6 | 优先级藏行序 | 不改排序；但“为什么命中”由规则 predicates 可读；优先级显式化（benefit）是 R11/R13 的独立后续 |
| A7 | 布尔开关补丁（executable/solverVisible） | 不在本设计范围（D2/D6）；谓词化后可由关系派生，作为后续 |
| A8 | 每谓词一列布尔字段导致稀疏膨胀 | 采用 `list<VMIPredicate>` 单列，而非每谓词一列；只有乘积型符号性用枚举列（R4/R5 的 Mips 动机） |
| A9 | signedness 做成 9 个谓词笛卡尔积 | 用 `srcView/dstView` 闭集枚举列（R7 类比，设计选择） |

---

## 7. 真实规则前后对照样例

（只读规则记录即可说出“这条在什么条件下被选中”。）

### 7.1 TruncI 16→8 GS（saturate）

**现在**（`VMICastConvertRules.td:1441-1463`）：

```tablegen
def R_TI_16_8_GS_LANE : VMIEmitRule {
  let op = "pto.vmi.trunci"; let srcBits = [16]; let dstBits = [8];
  let srcLayout = GS<8, 8>; let dstLayout = GS<8, 8>;
  let rulePackedClass = PC_Integer;
  let selector = "lane";              // 读者要跳去 VMIRuleEmitter.cpp:1340 才知道 lane 是什么
}
def R_TI_16_8_GS_CARRIER : VMIEmitRule {
  ...
  let selector = "carrier";           // 与 lane 互补，但记录里看不出互补关系
}
```

**谓词化后**：

```tablegen
def R_TI_16_8_GS_LANE : VMIEmitRule {
  ...
  let predicates = [P_SatActive];     // saturate != NOSAT：active-slot vcvt lane 路径
}
def R_TI_16_8_GS_CARRIER : VMIEmitRule {
  ...
  let predicates = [P_SatNosat];      // saturate == NOSAT：bitcast-only carrier 路径
}
```

读者在记录内即可读出互补关系（§5.1），无需读 C++。

### 7.2 TruncF BF16 GS（bf16-reduce）

**现在**（`:1342-1368`）：两条 def 都带 `variants = [VA_GsBf16Reduce, VA_GsElementwise]; let groupSlotBf16Variant = 1;` 且 `selector = "gs_elementwise"`（或 `"gs_reduce"`）。

**谓词化后**：

```tablegen
def R_TF_BF16_F32_GS_REDUCE : VMIEmitRule {
  ...
  let predicates = [P_GsBf16Reduce];      // fastmath Z/NOSAT 且 group-slot reduce 形状
}
def R_TF_BF16_F32_GS_ELEM : VMIEmitRule {
  ...
  let predicates = [P_GsBf16Elementwise]; // 互补路径
}
```

记录内即见“reduce 需要 fastmath Z/NOSAT 且 group-slot reduce 形状”；合取在谓词函数内，不依赖组合子语法。

### 7.3 ExtUI 16→32 GS（符号性枚举）

**现在**（`:1634-1692`）：

```tablegen
def R_XU_16_32_GS_DENSE        : VMIEmitRule { ... let selector = "dense"; }
def R_XU_16_32_GS_LEGACY_UU    : VMIEmitRule { ... let selector = "legacy_unsigned_unsigned"; }
def R_XU_16_32_GS_LEGACY_UI    : VMIEmitRule { ... let selector = "legacy_unsigned_signless"; }
def R_XU_16_32_GS_LEGACY_IU    : VMIEmitRule { ... let selector = "legacy_signless_unsigned"; }
def R_XU_16_32_GS_LEGACY_II    : VMIEmitRule { ... let selector = "legacy_signless_signless"; }
```

**谓词化后**：

```tablegen
def R_XU_16_32_GS_DENSE : VMIEmitRule {
  ...
  let predicates = [P_GsDenseShape];
  // srcView/dstView 保持 SV_Any（形状分支不看符号性）
}
def R_XU_16_32_GS_LEGACY_UI : VMIEmitRule {
  ...
  let predicates = [P_GsLegacyShape];
  let srcView = SV_Unsigned;
  let dstView = SV_Signless;
}
```

读者在记录内看到“legacy 形状 + unsigned 源 / signless 结果”，符号性是一列闭集枚举，不再需要拼 `"legacy_" + token + "_" + token`（`:1393-1399`）。

---

## 8. 迁移与验证计划

### 8.1 分步（每步独立、可回退）

| 步 | 内容 | 触及 |
|---|---|---|
| 0 | **冻结基线**：lit 全绿；生成表 hash/diff；`--check-candidates` 指标；`--scan-form-a` 计数；`approvedEmitFuncs==[]`；`tools/vmi-rulegen/tests` 单测 | 无（只记录） |
| 1 | **引入谓词 + 求值（selector 仍权威）**：加 `VMIPredicate` defs、规则 predicates 字段、求值函数与注册表；生成器发射谓词列（与 selector 并存过渡）；`findS1Rule` 仍用 `selectorMatches`，另加一致性断言 `allPredicatesHold(rule) == selectorMatches(rule, deriveSelector(b))` | VMICommon.td、VMICastConvertRules.td（加字段）、VMIRuleEmitter.cpp、VMIRuleTableEmitter.cpp |
| 2 | **谓词权威**：`findS1Rule` 改用 `allPredicatesHold` + `viewAccepts`；selector 列暂留交叉核对 | VMIRuleEmitter.cpp |
| 3 | **删列与中心函数**：删 `deriveSelector`、`selectorMatches`、各层 selector 字段/列；`sources.py` 改投影 predicates；`checks.py` 静态唯一性 key 由 selector 换 predicates，`_dedup_selector_siblings`→`_dedup_predicate_siblings`（`checks.py:130-146,243-260`）；form-a 的 selector 引用更新 | VMICommon.td、VMICastConvertRules.td、VMIRuleEmitter.cpp、VMIRuleTableEmitter.cpp、sources.py、checks.py、form_a*.py |
| 4 | **符号性枚举列**：加 `srcView/dstView` + 词表；12 个 ExtUI legacy def 从 `legacy_*` selector 迁到枚举列；删 `vmiRuleIntegerSignednessToken` 在 bind 的调用 | VMICommon.td、VMICastConvertRules.td、VMIRuleEmitter.cpp、生成器 |
| 5 | **(后续，可选)** memory `guard` 同机制谓词化 | VMIMemoryRules.td、VMIRuleMemTableEmitter.cpp、memory emitter |

### 8.2 每步“行为不变”的证据口径

1. **lit 失败集逐项一致**：步前/步后导出“测试名 → pass/fail”集合，要求**逐项相等且无新增失败**（DEC-2；`external-td-alignment-gap.md` §3.1 的三层 diff）。
2. **生成表 diff 逐行可解释**：步 1–2 只应新增谓词列（行数、行序不变）；步 3 只应删除 selector 列；步 4 只应把 `legacy_*` 串换成枚举词。逐行给出“selector 值 → 谓词 id/枚举值”的映射，映射之外任何变化都算回归。
3. **`--check-candidates` 无新 tie**：`candidates / staticDuplicateKeys / probes / probeTies` 四个计数与基线相等（`checks.py:130-159,243-260` 的 selector-sibling 去重改名为 predicate-sibling 后语义不变）。
4. **单测不新增失败**：`tools/vmi-rulegen/tests` 与 `pto-tblgen` 相关单测集合与结果不变；仅步 3 允许更新显式断言 selector 的测试（`test_form_a.py` 的 selector-split 用例）。
5. **不批准任何 emitFunc**：`decisions.json.approvedEmitFuncs` 前后都为 `[]`；`--check-emitfunc-approval` 报告 0 批准、0 未批准使用。三轴判据全部 bind 可得，无需例外（§3.3、§4.5）。
6. **`--scan-form-a` 计数不变**：`208 规则 / 61 dag / 147 report；311 需求 / 80 dag`（`test_form_a.py:556-669`）前后相等——谓词是规则层，不得扰动发射扫描。
7. **shadow trace 不变**：`[VMI-RE]` 的 rule id 与 variantId 对 23 个拆分子 def 逐项一致（步 1–3）。§5.2 的 variants 去重会改 variantId，故**不**在本批执行。
---

## 9. 错误处理

| 情形 | 检查项 / 失败名 | 语义 |
|---|---|---|
| 未知谓词（def 不存在、拼错） | `E_PREDICATE_UNKNOWN` | 规则列表引用的名字 ∉ `VMIPredicate` 闭集；TableGen 侧通常是名字解析错误，工具侧给可读诊断 |
| 谓词 fn 不在注册表 | `E_PREDICATE_FN_UNKNOWN` | `--check-predicates` 校验 fn ∈ 注册表；生成表的函数指针让 typo 成为链接错误 |
| 谓词列表矛盾 | `E_PREDICATE_CONTRADICTION` | 同一列表含互补 def（如 `P_SatNosat` 与 `P_SatActive`）或判定域为空 |
| 规则永不可满足 | `E_PREDICATE_UNSATISFIABLE` | 列表在探针/枚举域上恒假（对照 `check_candidates` 的探针展开） |
| 同一 cover key 谓词重叠 | `E_PREDICATE_OVERLAP` | 两条同 key（含 rank/priority）同级规则的谓词可能同时为真；对应 `selectVariant` 的“唯一变体”与 D7 |
| 覆盖缺口（无规则命中） | `E_PREDICATE_COVERAGE_GAP` | 同 cover key 的谓词并集不穷尽；`--check-candidates/--check-coverage` 报 |
| 隐式通配（未显式声明） | `E_PREDICATE_IMPLICIT_WILDCARD` | `predicates = []` 或 `SV_Any` 且该 key 上存在更具体兄弟规则；要求显式写出并证明唯一 |
| 谓词无人使用 | `E_PREDICATE_UNUSED` | 一个 def 无规则引用，违反 DEC-12“概念必须有真实规则作理由” |
| 同一事实两处权威 | `E_PREDICATE_TWO_AUTHORITIES` | 规则谓词与变体谓词引用同一 def，或同一事实既有谓词又有 `bf16PairGuard` |

**通配语义（明确不用隐式空串）**：谓词列表为空 = **无条件真**，但必须**显式**写 `predicates = []`，且 `--check-predicates` 要求该规则是其 cover key 上的唯一候选；否则 `E_PREDICATE_IMPLICIT_WILDCARD`。枚举列 `SV_Any` 同理：显式值 + shadow 检查。这与现状 `selector == ""` 的“漏填即静默变宽”（`:880-882`）相反。

---

## 10. 与工具侧的衔接

### 10.1 形态 A 的 selector 语义

形态 A 只规范 `emitExpr/emitFunc`；selector 属于**规则层**，是“该规则在哪个 cell/predicate 取值下被选中”。现状工具把它当作：`checks.py` 静态候选身份的一列（`selector` 进 `_static_uniqueness` key，`checks.py:139-140`），并用 `_dedup_selector_siblings` 把同 cover key 的 sibling 折叠为一个候选（`:243-260`），但**不进 cover key**（`sources.py:463-465` 注释明确）。谓词替换 selector 后一一对应：`_static_uniqueness` 的 selector → predicates；`_dedup_selector_siblings` → `_dedup_predicate_siblings`；cover key 公式不变。

### 10.2 C0–C9 与 form_a 闭集、扫描器

- **C0–C9 不新增谓词相关检查**：`form_a.py` 的对账是 `(cell, emitForm, trace)`，且明确“变体选择属于规则层，检查器假定规则已被选中”（`representation-spec.md` §3.5 第 5 条）。谓词正是那个被假定的规则层。两项跟进：① `form-a-scan` 的规则记录带上 predicates 与 `srcView/dstView`（供人读“何时被选中”）；② `effectiveCell` 的取值应带谓词定值域（避免扫描把同一 key 的 sibling 误当两条 cell）。
- **form_a 闭集不扩**：`CANONICAL_TRACE_OPS` 与 `BINDING_DOMAINS`（`form_a.py:57-99`）是**发射叶子/循环域**闭集；谓词既不是叶子也不是 domain，**不得**进这两个闭集。谓词有自己的闭集 = `VMIPredicate` def 集合，由 `--check-predicates` 校验（DEC-12 同理）。
- **扫描器**：`form_a_scan.py` 的 reason 分类里 `VARIANT_SPLIT`（`form_a_scan.py:33-58`）是现状“一个 def 覆盖多骨架”的报告；谓词化后原本靠 selector 拆分的多骨架 def 已有谓词与 trace，扫描应保持其为 dag（`test_form_a.py:640-726` 已断言 23 个 selector def 为 dag）。谓词化不得新增 `VARIANT_SPLIT` 报告。

### 10.3 生成器 / Python 三读取器

`pto-tblgen`（`VMIRuleTableEmitter`）→ `VMIRuleTable.gen.inc` → `sources.py` 三处同步 predicates（+ `srcView/dstView`），并新增注册表产物 `VMIPredicateTable.gen.inc`（`external-td-alignment-gap.md` §3.1/§3.6）。`--dump-json` 第二读取器继续作为独立校验视角。

### 10.4 CLI 检查项

- 新增 `--check-predicates`：闭集、矛盾、重叠、覆盖、隐式通配、fn 注册、未使用（§9 全部失败名）；谓词无求值时机字段，故不再校验 bind/postMatch。
- 既有 `--check-candidates` / `--check-coverage` 的 selector 语义替换为 predicate 语义（去重键改名）。
- `--check-declared-emitted` / `--check-emitfunc-approval` 不变（C0–C9 不判谓词）。

---

## 11. 剩余与下一步

**已定案**：schema（`VMIPredicate` + predicates 列表 + `srcView/dstView` 枚举）、组合子选 (c)、三轴映射、迁移五步与证据口径、错误名、工具侧衔接。

**剩余（本轮不做）**：① 实现五步迁移（§8.1），每步按 §8.2 留证；② variants 去重（§5.2）需先扩 trace 证明 variantId 变化是记账而非行为；③ `priority/benefit` 显式化（A6 残余，R11/R13）独立后续；④ memory `guard` 谓词化（步骤 5）；⑤ D3 typed CellPredicate 同向但不合并。

**下一步（若获批实现）**：从步骤 0 冻结基线开始；先落步骤 1（selector 仍权威 + 一致性断言），确认 §8.2 七条口径全部成立后再翻步骤 2。
