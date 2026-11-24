<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 设计：`VMIEmitRule.shape`（实现名 `staticPredicates`）改为具名静态谓词（`SP_*`）

> **性质**：设计文档。**本文不改任何 `.td`、C++、Python、生成物、pinned 数据或产物。**
> **权威树**：`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon`，
> 分支 `feature/vmi-layout-solver-cost-rework`，实际 HEAD `ce27e1a3e`（= 可行性测量提交；测量文档自身基于 `ad1ac72a5`，本文数字在 `ce27e1a3e` 上复测）。
> **依据（只读）**：
> * `process/shape-static-predicate-feasibility.md` —— 只读测量结论（下称 **可行性**，引用其 §/行号）；
> * `process/predicate-mechanism-design.md` —— 命名谓词机制（**运行时版**，下称 **谓词机制**）；
> * `process/representation-spec.md` —— 形态 A 表示法（下称 **表示法**）。
> **用户目标（原文）**：
> * 可读性：现在规则里只有一个代号（`let shape = ShCastChunk1`），含义要翻到参数化 def 才看得懂；
> * 目标是**把 shape 变成有名字的静态谓词，规则直接列出，读记录即可知道这条规则覆盖什么**。
> * 两条路（本设计走第 1 条）：(1) 静态谓词；(2) 删除字段改为从现有字段推导——**测量已否决 (2)**（发射行无法唯一推导，可行性 §3/§5）。
> **引用口径**：数字一律来自可行性文档或本次仓库实测（附录 B 给出命令）；属本文取舍标 **[设计选择]**，由现有事实外推标 **[推断]**。

> **实现改名注记（2026-10，用户决定）**：本文写作时保留字段名 `shape`；实现改用字段名
> **`staticPredicates`**（不再叫 `shape`，也不再叫 `shapePredicates`）。请把下文所有
> **字段名** `shape` / `VMIEmitRule.shape` / `list<VMIShapePred> shape` / `let shape =` /
> `declared["shape"]` / `cell.shape` / `FIELD:R_*.shape` 读作 **`staticPredicates`**；
> 谓词类 `VMIShapePred`、旧 `Sh*` def 名、"canonical shape" / "shape 轴" 等指称旧记录或
> 合并后形态的措辞不变。因此 §7.4 的"item id 不变"不成立：144 个 `FIELD:R_*.shape` 按
> 1:1 重键为 `FIELD:R_*.staticPredicates`，并整体重冻结（见该节"实现结果"）。
> 另有一处 §1.8 上报：§4 删除生成器兜底后，`shape`/`packedClass` 也离开了 pto-tblgen 的
> projection，故这 144 个字段项从 `gap`（projected）如实重分类为 `detail`（unprojected）；
> `--check-classification` 的 classified/expected 仍为 6128/6128。

> **测量搬回工具注记（2026-10，用户决定）**：用户决定采用**方案 A**：把覆盖测量彻底搬回
> 工具侧，产品 TD 不再保留 `VMIEmitRule.staticPredicates`。本文 §2–§7 的
> `staticPredicates` / `SP_*` 方案是历史设计，其产物已被下列实现取代：
>
> * `0fc237d85`：新增 `tools/vmi-rulegen/vmi_rulegen/shape_derivation.py`，从每条规则的
>   `(op, srcBits, dstBits, srcLayout, dstLayout, rulePackedClass)` 推导
>   `elementCounts / chunkCounts / slots / numGroups / laneStride / packedClass`。测量得到
>   127 个不同键覆盖 144 条规则（“退化为查表”）；未列出的键硬报错，不静默取默认。
>   唯一“同键不同覆盖”的一对 `R_XF_8_32_LS4_C`（chunk 1）与 `R_XF_8_32_LS4_C_ANY`
>   （chunk 任意）由工具侧 `SHAPE_OVERRIDES` 显式列出并注明依据。`E_SHAPE_AXIS_*` 校验
>   改为作用于推导结果。
> * `ab25f105f`：删除产品 TD 的 `VMIShapePred` 类、13 个 `SP_*` def、`VMIRuleTableEntry`
>   载体与 144 处 `let staticPredicates`；重新生成 34 个 `.gen.inc` 逐字节不变。
> * `ffa127e2f`：账本重冻结。144 个 `FIELD:R_*.staticPredicates` 条目保留 id 与 `detail`
>   分类，值改为工具推导结果；分类原因改为 “derived by the rulegen tool”。md5：
>   `emission-inventory` `3cad773f`→`02316775`、`inventory-gaps` `98e73479`→`df1673e6`、
>   `evidence-classification` `1fe5af9d`→`aaebbbc3`、`isolation-register` `59baeb83`→`ff55992e`、
>   `form-a-scan` `466c2693`→`43e5f502`、`form-a-declarations` `32b45f06`→`e2e9ad48`；
>   `requirements.json` / `design-gaps.json` 不变。
> * 等价性：144/144 规则的 shape 与 coverage class 逐字段相同；`rule_cover_key` 0 差异，
>   128 个 Kc 键、7 个多规则组不变；两条例外规则仍不同键、chunk 域仍为 `[1]` / `[]`。
> * 闸门不变：`--check-candidates` 144/0/1063/0、`--scan-form-a` 208/61/147 与
>   311/80/231、`--check-coverage` 87/0/144、`--hand-rows` 95/87/0、
>   `--check-declared-emitted` 61/61/61、`--check-classification` 6128；单测 214。

---

## 0. 一页速览

| 问题 | 本设计的答案 | 依据 |
|---|---|---|
| `shape`（实现名 `staticPredicates`）现在是什么 | 一个**纯构建期/工具期**的 TableGen 记录：运行期 0 消费者，生成器只用它 2 次，工具用它做域/覆盖键/探针 | 可行性 §2 行 100-113 |
| 为什么不能删字段改推导 | 已发射行无法区分 `R_XF_8_32_LS4_C` 与 `_ANY`（同 op、同 class、同布局、同变体）；唯一区别是 `chunkCounts=[1]` vs `[]` | 可行性 §3 行 141-147 |
| 本设计做什么 | `shape` 从**单个 def** 改为**具名静态谓词的有序列表**：`staticPredicates = [SP_ElemAny, SP_Chunk1, SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8];` | §2 |
| 词表多大 | 13 个 `SP_*` def（5 个轴：元素数 / chunk 数 / slot-group / lane-stride / 覆盖类），覆盖全部 144 条规则 | §2.2 |
| 与运行时 `P_*` 的关系 | `P_*` 是**运行期选规则前**求值的匹配谓词（C++ 函数指针）；`SP_*` 是**构建期/工具期**的静态分类标签，运行期不出现 | §2.1 |
| 等价性 | 144/144 规则重建出**逐字段相同**的 canonical shape 与 coverage class；19/19 旧 def 分解正确；Kc 128 个键 0 差异 | §3，实测 |
| `.gen.inc` | 2 条兜底规则显式补 `rulePackedClass`；5 条非可执行同名规则不补；生成器删兜底后 **139 行逐字节不变**（本次复测 `diff` IDENTICAL） | §4 |
| 删除 | 19 个旧 `VMIShapePred` def 全删（含 10 个零引用者）；3 个 TD 载体字段改写；1 个死字段族 | §6 |
| 账本 | 保留字段名 `shape` ⇒ `design-gaps.json` / `evidence-classification.json` 的 144 个 `FIELD:R_*.shape` **item id 不变**；只需重冻结 `emission-inventory.json`（144 个 declared 值）与 `form-a-scan.json`（144 个 cell 值） | §7.4 |
| 回退 | 每步独立可回退；最坏情况 `git revert` 单步不改任何产物 | §8 |

一句话：**把 `shape` 从“一个需要查表的代号”改成“规则自己列出的 5 个具名静态事实”，轴与值都是自然语言可读；工具按轴合并回原 canonical shape，因此所有下游（域、覆盖键、探针、生成器）看到的值不变。**

---

## 1. 现状清单

### 1.1 `VMIShapePred` 的字段与真实消费者

`VMIShapePred` 定义在 `lib/PTO/Transforms/VMI/rules/VMICommon.td:100-131`，19 个 def 在 `:134-183`。类有 15 个字段，但**只有 6 个被读取**：

| 字段 | 默认 | 是否被工具/生成器读取 | 消费者 |
|---|---|---|---|
| `elementCounts` | `[]`（top） | **是** | `sources.SHAPE_FIELDS`；`domains.rule_cells:167`、`rule_cover_key:249`、`_shape_matches:284`；`checks._rule_probes:250` |
| `chunkCounts` | `[]`（top） | **是** | 同上（`domains:168,250,287`、`checks:251`） |
| `slots` | `0` | **是** | 仅 `rule_cover_key` canonical_shape（`domains:251`） |
| `numGroups` | `0` | **是** | 仅 `rule_cover_key`（`domains:252`） |
| `laneStride` | `1` | **是** | 仅 `rule_cover_key`（`domains:253`） |
| `packedClass` | `PC_Any` | **是** | `sources._build_rule:463`（coverage class）；`VMIRuleTableEmitter.cpp:175`（可执行兜底）；`td_table._packed_class_name:53-58` |
| `elementBits` / `blockClass` / `groupSize` / `memClass` / `addressAlignment` / `maskGranularity` / `pmode` / `spineOnly` / `sameLayoutWhenSameWidth` | 各自默认 | **否** | 无任何 C++/Python 读取（`grep` 只命中 `legality.py` 的无关 `FieldSpec`、`VMILayoutFold.cpp` 局部变量） |

> 结论：`ShSameWidthFP` 里写的 `EB_16`（`VMICommon.td:182`）是**死参数**；9 个死字段可在本次一并删除（§6）。

### 1.2 19 个 `VMIShapePred` def 全表（名字、参数、解码含义、引用）

“引用”= 144 条 cast `VMIEmitRule` 中 `let shape` 显式或继承默认 `ShCastAny`（`VMICommon.td:653`）的条数；“显式”= 在 `VMICastConvertRules.td` 真正写出的条数。

| # | def | 参数（仅列非默认/被消费部分） | 解码含义 | 引用规则数 | 显式 | 零引用 |
|---:|---|---|---|---:|---:|:--:|
| 1 | `ShCastAny` | `<>` | 全 top：元素数任意、chunk 任意、无 slot/group、laneStride 1、coverage `PC_Any` | 125 | 25 | |
| 2 | `ShCastChunk1` | `chunkCounts=[1]` | chunk 数恰为 1 | 2 | 2 | |
| 3 | `ShCastChunk24` | `chunkCounts=[2,4]` | chunk 数 ∈ {2,4} | 0 | 0 | ✅ |
| 4 | `ShCastChunk4` | `chunkCounts=[4]` | chunk 数 = 4 | 0 | 0 | ✅ |
| 5 | `ShCastN64` | `elementCounts=[64]` | 元素数 = 64 | 0 | 0 | ✅ |
| 6 | `ShCastN128` | `elementCounts=[128]` | 元素数 = 128 | 0 | 0 | ✅ |
| 7 | `ShCastLS2` | `laneStride=2` | lane stride 声明值 2 | 9 | 9 | |
| 8 | `ShCastLS4` | `laneStride=4` | lane stride 声明值 4 | 2 | 2 | |
| 9 | `ShBF16F32CC` | `elementCounts=[64,128,256]`, `packedClass=PC_BF16F32` | BF16↔F32 same-layout，元素数 ∈ {64,128,256} | 2 | 2 | |
| 10 | `ShBF16F32GS8` | `elementCounts=[2,4,8]`, `numGroups=8`, `slots=8`, `packedClass=PC_BF16F32` | GS 8 组、slots 8 | 0 | 0 | ✅ |
| 11 | `ShDenseFP8LS4` | `chunkCounts=[1]`, `laneStride=4`, `packedClass=PC_DenseFP8ToF32` | 稠密 FP8 宽化、chunk 1 | 1 | 1 | |
| 12 | `ShDenseFP8Any` | `laneStride=4`, `packedClass=PC_DenseFP8ToF32` | 稠密 FP8 宽化、chunk 任意（合法行 top） | 1 | 1 | |
| 13 | `ShF4PairLS4` | `elementCounts=[128]`, `chunkCounts=[1]`, `laneStride=4`, `packedClass=PC_F4E2M1x2ToBF16x2` | FP4 对宽化、元素 128、chunk 1 | 0 | 0 | ✅ |
| 14 | `ShF4PairAny` | `laneStride=4`, `packedClass=PC_F4E2M1x2ToBF16x2` | FP4 对宽化、chunk 任意 | 1 | 1 | |
| 15 | `ShGs8ToGs8` | `slots=8` | GS slots 8 | 0 | 0 | ✅ |
| 16 | `ShGs8ToGs8_2` | `slots=8` | **与 #15 逐字段相同**（见 §1.4） | 0 | 0 | ✅ |
| 17 | `ShGs8ToGs8_2_IU` | `slots=8`, `packedClass=PC_IntegerToUnsigned` | GS slots 8、整数→无符号 | 0 | 0 | ✅ |
| 18 | `ShGsIdentInteger` | `packedClass=PC_Integer` | **与 #1 结构元组相同**，仅 coverage 类不同 | 0 | 0 | ✅ |
| 19 | `ShSameWidthFP` | `elementBits=EB_16`（死）, `packedClass=PC_Float` | **与 #1 结构元组相同**，仅 coverage 类不同 | 1 | 1 | |

来源：`llvm-tblgen --dump-json` 实测（附录 B 第 1 步）+ `VMICastConvertRules.td` 的 `let shape` 文本统计。

### 1.3 144 条规则的 shape 分布（实测）

`ShCastAny` 125（其中 100 条**不写** `let shape`，继承 `VMICommon.td:653` 的默认；25 条显式写出）、`ShCastLS2` 9、`ShCastLS4` 2、`ShBF16F32CC` 2、`ShCastChunk1` 2、`ShSameWidthFP` 1、`ShDenseFP8LS4` 1、`ShDenseFP8Any` 1、`ShF4PairAny` 1。合计 **144**。

按族看，非 `ShCastAny` 的 19 条集中在：`R_XF_16_32_LS2_C` / `R_XF_8_16_LS2_C`（Chunk1）、9 条 `*_LS2`、`R_TF_32_8_C_LS4` / `R_TI_32_8_C_LS4`（LS4）、2 条 BF16F32CC、`R_XF_8_32_LS4_C` / `_ANY`（DenseFP8）、`R_XF_8_32_LS4_C_F4`（F4Pair）、`R_XF_16_16_C_C`（SameWidthFP）。完整归族见附录 A。

### 1.4 10 个零引用 def（可行性 §1 行 78-80 一致）

`ShCastChunk24`、`ShCastChunk4`、`ShCastN64`、`ShCastN128`、`ShBF16F32GS8`、`ShF4PairLS4`、`ShGs8ToGs8`、`ShGs8ToGs8_2`、`ShGs8ToGs8_2_IU`、`ShGsIdentInteger`。

其中 **`ShGs8ToGs8` 与 `ShGs8ToGs8_2` 的结构元组+coverage 类完全相同**（`slots=8, numGroups=0, laneStride=1`，均 `PC_Any`），是真正的冗余；`ShGsIdentInteger` 与 `ShSameWidthFP` 的结构元组等于 `ShCastAny`，靠 coverage 类区分。这两点决定了它们的删除/替换口径（§3.1、§6）。

### 1.5 `PC_Any` 兜底与 2 条可执行规则

生成器 `VMIRuleTableEmitter.cpp:172-182`：

```cpp
const Record *override = rule.getValueAsDef("rulePackedClass");
const Record *packed =
    override->getName() == "PC_Any" ? rule.getValueAsDef("shape")->getValueAsDef("packedClass") : override;
```

144 条规则中 `rulePackedClass == PC_Any` 的共 **7 条**，其中可执行 (`executable=1`) **只有 2 条**（可行性 §1 行 51-74 一致）：

| 规则 | exec | `rulePackedClass` | `shape` | `shape.packedClass` | 生成表实际 token |
|---|:--:|---|---|---|---|
| `R_XF_16_16_C_C` | 1 | `PC_Any` | `ShSameWidthFP` | `PC_Float` | `Float` |
| `R_XF_8_32_LS4_C_ANY` | 1 | `PC_Any` | `ShDenseFP8Any` | `PC_DenseFP8ToF32` | `DenseFP8ToF32` |
| `R_FPI_NARROW_4X` | 0 | `PC_Any` | `ShCastAny` | `PC_Any` | —（不在表内） |
| `R_FPI_WIDEN_FACTOR` | 0 | `PC_Any` | `ShCastAny` | `PC_Any` | — |
| `R_SWC_IDENTITY` | 0 | `PC_Any` | `ShCastAny` | `PC_Any` | — |
| `R_XF_8_16_D2_D4` | 0 | `PC_Any` | `ShCastAny` | `PC_Any` | — |
| `R_XF_8_16_LS2_C_ANY` | 0 | `PC_Any` | `ShCastLS2` | `PC_Any` | — |

风险（可行性 §1 行 72-74）：若把后 5 条任一条改成 `executable=1`，`packedClassToken()` 会 fatal（`has no concrete packed class`）。

### 1.6 覆盖键 `Kc` 现状

`domains.rule_cover_key:243-260`：

```text
Kc = (op, key_packed_class(rule), srcBits, dstBits, canonical_shape, srcLayout, dstLayout)
canonical_shape = (elementCounts, chunkCounts, slots, numGroups, laneStride)
key_packed_class = rulePackedClass（非 PC_Any）否则 coverage class（= shape.packedClass）
```

实测：144 条规则给出 **128 个不同 Kc**，其中 7 个键各含多条规则，**全部**由运行期 `P_*` 谓词 / 符号性区分（`R_XU_*_GS_DENSE` vs 4 条 `LEGACY_*` 等），**不是** shape 区分。`R_XF_8_32_LS4_C` 与 `R_XF_8_32_LS4_C_ANY` **不在**这 7 组内——两者 `chunkCounts=[1]` vs `[]` 使 canonical_shape 不同，Kc 不同（附录 B 第 4 步实测 `same key? False`）。

> 关键：`chunkCounts` 是 Kc 唯一“载重”的 shape 轴。实测从 canonical_shape 删除 `laneStride` / `slots` / `numGroups` 都不增加 Kc 冲突（仍是 7 组 16 个多余条目），删 `chunkCounts` 才多出 1 组冲突（即 `LS4_C` / `_ANY`）。本设计**不**简化 Kc（要求“同一覆盖键”），但该测量支持 §8 的风险判断。

### 1.7 消费者清单（可行性 §2 行 84-98 的复核）

| # | 位置（HEAD `ce27e1a3e`） | 读取内容 | 类别 |
|---|---|---|---|
| 1 | `tools/pto-tblgen/VMIRuleTableEmitter.cpp:175` | `rulePackedClass==PC_Any ? shape.packedClass` | 生成器 |
| 2 | `tools/vmi-rulegen/vmi_rulegen/sources.py:448,451` | `shapes[record["shape"]["def"]]` | 工具 |
| 3 | `sources.py:478` | 投影 `SHAPE_FIELDS` 进 `rule["shape"]` | 工具 |
| 4 | `sources.py:463` | `shape.packedClass` → coverage class | 工具 |
| 5 | `emission.py:191,194,202,234` | shape def 名 + `SHAPE_FIELDS` 进 `declared["shape"]` | 工具（ledger 抽取） |
| 6 | `td_table.py:48-60` | 同一 `PC_Any` 兜底（行序/covered ids） | 工具 |
| 7 | `domains.py:167-168` | `elementCounts`/`chunkCounts` → `rule_cells` 域 | 工具（覆盖域） |
| 8 | `domains.py:247-254` | `canonical_shape` 进 `Kc` | 工具（候选唯一性） |
| 9 | `domains.py:275,283-290` | `_shape_matches` 探针过滤 | 工具 |
| 10 | `checks.py:250-251` | `elementCounts`/`chunkCounts` → 探针 | 工具 |
| 11 | `form_a_scan.py:339` | 机械拷贝 `declared["shape"]` 进 scan cell（无决策） | 工具（仅报告） |
| — | `lib/PTO/Transforms/VMI/`、`lib/PTO/Transforms/VMIToVPTO/` | **无** | 运行期 |

运行期零消费者的证据（可行性 §2 行 100-113）：`VMIRuleDecl`（`VMIRuleEmitter.cpp:594-617`）无 shape 字段；`VMIRuleTable.gen.inc` 行不含 shape；`grep -rn VMIShapePred lib/` 为空。

**TD 载体**（除 144 条规则外）：`VMIRuleTableEntry.shape`（`VMICommon.td:567`，当前 0 条记录）、`VMIProhibition` 的构造参数 `shape_`（`VMICommon.td:460,467`；4 个 def 在 `VMICastConvertRules.td:955,1007,1033,1035`，其 shape **无任何工具/C++ 读取**，是死字段）。

---

## 2. 静态谓词清单

### 2.1 命名、求值时机，与运行时 `predicates` 的区别

**[设计选择] 命名 `SP_<Axis><Value>`**（用户建议；与 spike 的 `SP_PsetSrc`/`SP_Vcvt0`（`docs/designs/rulebase-td-skeleton/spike/VMISpikeRules.td:42-48`）同名空间但**无重名**，且该 spike 不在任何构建 include 路径内，不构成冲突）。

| | 运行时 `P_*`（已落地） | 静态 `SP_*`（本设计） |
|---|---|---|
| 定义 | `class VMIPredicate<string fn, string reason>`（`VMICommon.td:499-502`） | `class VMIShapePred<...>`（改造后，`VMICommon.td:100`） |
| 载体 | 规则的 `list<VMIPredicate> predicates` | 规则的 `list<VMIShapePred> staticPredicates` |
| 求值 | **运行期**：`findS1Rule` 选规则**之前**，C++ 函数指针（`VMIRuleEmitter.cpp`） | **构建期/工具期**：TableGen 解析 + `pto-tblgen`/`vmi-rulegen` 静态读取；**运行期从不出现** |
| 值域校验 | `--check-predicates`，生成 `VMIPredicateTable.gen.inc` | `--check-candidates`（扩展）静态校验；不进 `.gen.inc` |
| 作用 | 决定同 key 的哪条 entry 被选中 | 决定该规则的**覆盖域/覆盖键/相位**（域、Kc、探针） |
| 运行期可见 | 生成表有谓词位掩码列（如 `0x1u`） | 生成表**无** shape 列 |

> 一句话：`P_*` 回答“此刻选哪条”，`SP_*` 回答“这条覆盖什么”。二者都用“具名 def + 规则列列表”的形态，但**求值时机与消费者完全不同**，命名前缀必须区分（`P_` vs `SP_`）。

### 2.2 词表（13 个，全部被 ≥1 条规则需要）

轴固定为 5 类；每个规则恰好每个轴一个谓词（共 5 个），列表即合取。合并后的 canonical shape 与 coverage class 由**轴标签**索引（故 `VMIShapePred` 增加 `string axis`，避免 `laneStride=1`/`PC_Any` 与默认值不可区分）。

| # | `SP_*` | axis | 语义（旧 shape 参数） | 需要它的规则数 | 典型规则 |
|---:|---|---|---|---:|---|
| 1 | `SP_ElemAny` | `elementCount` | `elementCounts=[]`（任意，旧默认） | 142 | `R_BC_EQWIDTH` |
| 2 | `SP_Elem64_128_256` | `elementCount` | `elementCounts=[64,128,256]` | 2 | `R_XF_BF16_F32_CC` |
| 3 | `SP_ChunkAny` | `chunkCount` | `chunkCounts=[]`（任意，旧默认） | 141 | `R_XF_8_32_LS4_C_ANY` |
| 4 | `SP_Chunk1` | `chunkCount` | `chunkCounts=[1]` | 3 | `R_XF_16_32_LS2_C` |
| 5 | `SP_SlotGroupAny` | `slotGroup` | `slots=0, numGroups=0`（任意） | 144 | 全部 |
| 6 | `SP_LaneStride1` | `laneStride` | `laneStride=1`（旧默认） | 130 | `R_XF_16_32_LS2_C` |
| 7 | `SP_LaneStride2` | `laneStride` | `laneStride=2` | 9 | `R_XF_8_16_LS2_C_ANY` |
| 8 | `SP_LaneStride4` | `laneStride` | `laneStride=4` | 5 | `R_XF_8_32_LS4_C` |
| 9 | `SP_CoverAny` | `coverageClass` | `packedClass=PC_Any` | 138 | `R_XF_16_32_LS2_C` |
| 10 | `SP_CoverBF16F32` | `coverageClass` | `packedClass=PC_BF16F32` | 2 | `R_TF_BF16_F32_CC` |
| 11 | `SP_CoverDenseFP8` | `coverageClass` | `packedClass=PC_DenseFP8ToF32` | 2 | `R_XF_8_32_LS4_C` |
| 12 | `SP_CoverF4Pair` | `coverageClass` | `packedClass=PC_F4E2M1x2ToBF16x2` | 1 | `R_XF_8_32_LS4_C_F4` |
| 13 | `SP_CoverFloat` | `coverageClass` | `packedClass=PC_Float` | 1 | `R_XF_16_16_C_C` |

**不引入**的候选谓词（否则违反谓词机制 §9 `E_PREDICATE_UNUSED` / DEC-12“概念必须有真实规则作存在理由”）：`SP_Elem64`、`SP_Elem128`、`SP_Elem2_4_8`、`SP_Chunk2_4`、`SP_Chunk4`、`SP_Slots8`、`SP_Slots8_Groups8`、`SP_CoverInteger`、`SP_CoverIntegerToUnsigned` —— 它们只被零引用 shape 使用，随旧 def 一起删除（§6）。

**[设计选择] 覆盖类作为谓词**（`SP_Cover*`）而非新增规则字段：这样“每个旧 shape 参数 → 一个谓词”是完整的，且规则记录内即可读出 coverage class。替代方案（把覆盖类做成显式字段 `coverageClass`，词表缩到 8 个结构谓词）记录在 §8.3 作为可选简化。

### 2.3 规则侧声明形态

```tablegen
// VMICommon.td（改造后）
class VMIShapePred<string axis_, list<int> counts_ = [], list<int> chunks_ = [],
                   int slots_ = 0, int numGroups_ = 0, int laneStride_ = 1,
                   VMIPackedClass packedClass_ = PC_Any> {
  string axis = axis_;              // elementCount | chunkCount | slotGroup | laneStride | coverageClass
  list<int> elementCounts = counts_;
  list<int> chunkCounts = chunks_;
  int slots = slots_;
  int numGroups = numGroups_;
  int laneStride = laneStride_;
  VMIPackedClass packedClass = packedClass_;
}

def SP_ElemAny      : VMIShapePred<"elementCount">;
def SP_Elem64_128_256 : VMIShapePred<"elementCount", [64, 128, 256]>;
def SP_ChunkAny     : VMIShapePred<"chunkCount">;
def SP_Chunk1       : VMIShapePred<"chunkCount", [], [1]>;
def SP_SlotGroupAny : VMIShapePred<"slotGroup">;
def SP_LaneStride1  : VMIShapePred<"laneStride", [], [], 0, 0, 1>;
def SP_LaneStride2  : VMIShapePred<"laneStride", [], [], 0, 0, 2>;
def SP_LaneStride4  : VMIShapePred<"laneStride", [], [], 0, 0, 4>;
def SP_CoverAny     : VMIShapePred<"coverageClass">;
def SP_CoverBF16F32 : VMIShapePred<"coverageClass", [], [], 0, 0, 1, PC_BF16F32>;
def SP_CoverDenseFP8: VMIShapePred<"coverageClass", [], [], 0, 0, 1, PC_DenseFP8ToF32>;
def SP_CoverF4Pair  : VMIShapePred<"coverageClass", [], [], 0, 0, 1, PC_F4E2M1x2ToBF16x2>;
def SP_CoverFloat   : VMIShapePred<"coverageClass", [], [], 0, 0, 1, PC_Float>;

class VMIEmitRule {
  ...
  // 具名静态 shape 谓词；列表 = 每轴恰好一个，按固定轴序写。
  list<VMIShapePred> staticPredicates = [];
  VMIPackedClass rulePackedClass = PC_Any;
}
```

规则示例：

```tablegen
def R_XF_8_32_LS4_C : VMIEmitRule {
  ...
  let staticPredicates = [SP_ElemAny, SP_Chunk1, SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8];
}
def R_XF_8_32_LS4_C_ANY : VMIEmitRule {
  ...
  let staticPredicates = [SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8];
}
```

### 2.4 不变式与校验（**[设计选择]**）

新增/扩展静态校验（不新增 emitFunc，不影响 C0–C9）：

1. **闭集**：`shape` 里每个元素必须是 13 个 `SP_*` def 之一（TableGen 名字解析天然保证）。
2. **每轴恰一个**：按 `axis` 计数，5 个轴各恰好 1 个；缺轴/重轴报 `E_SHAPE_AXIS_MISSING` / `E_SHAPE_AXIS_DUPLICATE`。空列表同样违法（对应运行时版本的 `E_PREDICATE_IMPLICIT_WILDCARD`）。
3. **序规范**：按固定轴序（elementCount, chunkCount, slotGroup, laneStride, coverageClass）比较，乱序报 `E_SHAPE_ORDER`（便于 diff/审阅）。
4. **重建一致**：工具重建出的 `(elementCounts, chunkCounts, slots, numGroups, laneStride, packedClass)` 必须与旧 shape 逐字段一致——由 §3.5 的校验脚本断言。
5. **可执行行不得依赖兜底**：`executable=1` 且 `rulePackedClass==PC_Any` 报 `E_EXEC_NO_PACKED_CLASS`（§4）。

---

## 3. 映射表与等价性证明

### 3.1 19 个旧 def → `SP_*` 分解表

`✅零引用` 表示该 def 无规则引用；其分解仅为**证明完整**而列，替换谓词**不引入**（§2.2 末尾）。所有分解已由脚本逐字段校验（§3.5，实测 **19/19 正确**）。

| # | 旧 def | `SP_*` 分解（轴序） | 处置 |
|---:|---|---|---|
| 1 | `ShCastAny` | `SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverAny` | 替换 |
| 2 | `ShCastChunk1` | `SP_ElemAny, SP_Chunk1, SP_SlotGroupAny, SP_LaneStride1, SP_CoverAny` | 替换 |
| 3 | `ShCastChunk24` ✅ | `… SP_Chunk2_4 …` | 删除，无替换 |
| 4 | `ShCastChunk4` ✅ | `… SP_Chunk4 …` | 删除，无替换 |
| 5 | `ShCastN64` ✅ | `SP_Elem64, …` | 删除，无替换 |
| 6 | `ShCastN128` ✅ | `SP_Elem128, …` | 删除，无替换 |
| 7 | `ShCastLS2` | `… SP_LaneStride2 …` | 替换 |
| 8 | `ShCastLS4` | `… SP_LaneStride4 …` | 替换 |
| 9 | `ShBF16F32CC` | `SP_Elem64_128_256, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverBF16F32` | 替换 |
| 10 | `ShBF16F32GS8` ✅ | `SP_Elem2_4_8, …, SP_Slots8_Groups8, …, SP_CoverBF16F32` | 删除，无替换 |
| 11 | `ShDenseFP8LS4` | `SP_ElemAny, SP_Chunk1, SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8` | 替换 |
| 12 | `ShDenseFP8Any` | `SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8` | 替换 |
| 13 | `ShF4PairLS4` ✅ | `SP_Elem128, SP_Chunk1, …, SP_CoverF4Pair` | 删除，无替换 |
| 14 | `ShF4PairAny` | `SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride4, SP_CoverF4Pair` | 替换 |
| 15 | `ShGs8ToGs8` ✅ | `… SP_Slots8 …` | 删除，无替换（与 #16 冗余） |
| 16 | `ShGs8ToGs8_2` ✅ | `… SP_Slots8 …` | 删除，无替换 |
| 17 | `ShGs8ToGs8_2_IU` ✅ | `… SP_Slots8 …, SP_CoverIntegerToUnsigned` | 删除，无替换 |
| 18 | `ShGsIdentInteger` ✅ | `SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverInteger` | 删除，无替换 |
| 19 | `ShSameWidthFP` | `SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverFloat` | 替换 |

### 3.2 逐规则等价（144/144，实测 0 不匹配）

定义分类 `C(rule) = (elementCounts, chunkCounts, slots, numGroups, laneStride, packedClass)`。把每条规则的旧 `shape` def 按 §3.1 分解、按轴合并（合并规则：每个轴取该轴唯一谓词的字段；coverage 轴取 `packedClass`），得到 `C_new(rule)`。

* 实测：对全部 144 条规则 `C_new(rule) == C_old(rule)`，**0 条不匹配**（附录 B 第 3 步）。
* 因为每个轴由恰好一个谓词供给、且无缺轴，合并是确定且全的；`elementCounts=[]` 用 `SP_ElemAny` 显式表达 top，`laneStride=1`/`PC_Any` 用 `SP_LaneStride1`/`SP_CoverAny` 显式表达默认值，不依赖隐式默认。
* `slots/numGroups/laneStride` 的一致性：可行性 §3 行 153-155 指出 `shape.laneStride` 与布局 lane stride 在 38/144 条不一致（如 `R_XF_16_32_LS2_C` 的 shape `laneStride=1` 而 `srcLayout=LS<2>`）。本设计**刻意保留**该声明值（`SP_LaneStride1`），因为它是 Kc 的一列且与 hand-row 相位/优先级绑定，不是布局的函数；可读性上会与 `srcLayout` 并列显示（§5 如实说明）。

### 3.3 class 等价

* 可执行行的 class token = `rulePackedClass`（改造后要求非 `PC_Any`，§4）。对这 2 条原兜底规则显式写出的值恰好等于旧 `shape.packedClass`（`PC_Float` / `PC_DenseFP8ToF32`），其余 137 条不改 `rulePackedClass`。
* 因此生成表 139 行的第 7 列逐字节不变（§4 实测）。
* 5 条非可执行 `PC_Any` 规则不进入生成表，`shape` 删掉后不再有任何兜底读取；它们的 coverage class 为 `PC_Any`（走 `SP_CoverAny`），工具重新验证后行为不变。

### 3.4 覆盖键 `Kc` 等价（实测 128 键 0 差异）

`Kc` 由 `(op, key_packed_class, srcBits, dstBits, canonical_shape, srcLayout, dstLayout)` 组成。改造后：
`key_packed_class` 与 `canonical_shape` 均由 §3.2 等价的 `C_new` 得到，其余分量不动。

* 实测：旧 Kc 128 个不同键、7 个多规则组；新 Kc 128 个不同键、同样 7 组，**0 组差异**；`R_XF_8_32_LS4_C` 与 `R_XF_8_32_LS4_C_ANY` 仍不同键（附录 B 第 4 步）。
* `rule_cells`（`domains:167-168`）、`_shape_matches`（`:275,283-290`）、`_rule_probes`（`checks:250-251`）是 `rule["shape"]`（重建 dict）的纯函数，故逐条不变；7 个 Kc 多规则组的区分仍由既有 `predicates` / `srcView`/`dstView` 承担，与 shape 改造正交。

### 3.5 全量校验方法

不依赖“读一遍 144 条”，而用可复现脚本断言（附录 B 第 2–4 步，脚本在 `/tmp`，不入库）：

1. `llvm-tblgen --dump-json` 取 144 条规则与 `shape` 字段；
2. 用 §3.1 的 def→`SP_*` 表重建 `C_new`，与 `C_old` 逐字段 `assert`；
3. 用 `vmi_rulegen.domains.rule_cover_key` 比较 `Kc`（需要按 §4 覆盖 `keyPackedClass`）；
4. `diff` 受控重生成的 `VMIRuleTable.gen.inc` 与构建产物（必须字节相同）；
5. `--check-candidates`、`--check-coverage`、`--check-classification`、`--scan-form-a`、单测（§7.2 口径）。

---

## 4. class 兜底处置

1. **显式化 2 条可执行规则**：`R_XF_16_16_C_C` 加 `let rulePackedClass = PC_Float;`，`R_XF_8_32_LS4_C_ANY` 加 `let rulePackedClass = PC_DenseFP8ToF32;`。
2. **生成器删兜底**：`VMIRuleTableEmitter.cpp:172-182` 的 `packedClassToken` 改为只读 `rulePackedClass`；对可执行记录若仍是 `PC_Any`（或 token 为 `Any`/空），保留现有 `PrintFatalError("… has no concrete packed class")`，即 **fatal 从“隐式兜底”变成“显式要求”**。
3. **工具同步**：`td_table._packed_class_name:48-60` 对可执行记录删除 shape 兜底；非可执行记录无需 class（不生成 token）。可选新增 `--check-candidates` 子断言 `E_EXEC_NO_PACKED_CLASS`。
4. **`.gen.inc` 零字节变化**：本次在 HEAD `ce27e1a3e` 用构建内的 `pto-tblgen -gen-vmi-rule-table` 重生成并与 `builds/port-upgrade-recon/.../VMIRuleTable.gen.inc` `diff`，结果 **IDENTICAL（139 行）**；其中 `R_XF_16_16_C_C` 行第 7 列 `Float`、`R_XF_8_32_LS4_C_ANY` 行 `DenseFP8ToF32`，与显式值一致。`VMIEmitSteps.gen.inc` 与其余产物不读 shape（`VMIRuleEmitStepsEmitter.cpp` 无 shape 引用），同样不变。
   * 注：可行性 §4 行 169 记的是“32 个产物”，当前构建目录实测有 **34 个 `.gen.inc`**（附录 B 第 5 步）；验收口径是“全部产物逐字节不变”，数量是环境细节。

---

## 5. 前后对照样例

### 5.1 `R_XF_16_32_LS2_C`（extf 16→32，`LS<2> → C`，`PC_Float`，chunk 1）

**旧**：
```tablegen
let shape = ShCastChunk1;   // 读者要跳去 VMICommon.td:135 才知道 = {elementCounts 任意, chunkCounts=[1]}
```
**新**：
```tablegen
let staticPredicates = [SP_ElemAny, SP_Chunk1, SP_SlotGroupAny, SP_LaneStride1, SP_CoverAny];
```
**只看记录能否说出覆盖范围？** 能：元素数任意、chunk 数恰 1、无 slot/group 约束、声明 laneStride 1、覆盖类 `PC_Any`。**注意**：规则同时写 `srcLayout = LS<2>`，而 `SP_LaneStride1` 是 shape 的声明字段（Kc 一列、hand-row 相位），二者不是同一个概念——本设计在 TD 注释里显式说明，避免新读者误读为布局 stride。这是**唯一**需要“额外一句话”的规则；其余规则无此歧义。

### 5.2 `R_XF_8_32_LS4_C` vs `R_XF_8_32_LS4_C_ANY`（同发射行，Kc 靠 chunk 区分）

**旧**（两者发射行完全相同，可行性 §3 行 141-147）：
```tablegen
// R_XF_8_32_LS4_C
let shape = ShDenseFP8LS4;   // chunkCounts=[1]
// R_XF_8_32_LS4_C_ANY
let shape = ShDenseFP8Any;   // chunkCounts=[]
```
**新**（差异一眼可见，就是 `SP_Chunk1` vs `SP_ChunkAny`）：
```tablegen
let staticPredicates = [SP_ElemAny, SP_Chunk1,    SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8];
let staticPredicates = [SP_ElemAny, SP_ChunkAny,  SP_SlotGroupAny, SP_LaneStride4, SP_CoverDenseFP8];
```
**只看记录能否说出覆盖范围？** 能，且能直接看出“为什么两条同发射行的规则 Kc 不同”——这正是旧代号 `ShDenseFP8LS4`/`ShDenseFP8Any` 完全看不出的信息。

### 5.3 `R_XF_16_16_C_C`（PC_Any 兜底之一）

**旧**：
```tablegen
let shape = ShSameWidthFP;   // elementBits=EB_16（死参数）；packedClass=PC_Float 藏在 def 里
```
**新**（顺带把兜底显式化，§4）：
```tablegen
let rulePackedClass = PC_Float;
let staticPredicates = [SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverFloat];
```
**只看记录能否说出覆盖范围？** 能：结构与 `ShCastAny` 相同，覆盖类 `PC_Float`，且生成表 class 直接来自本行 `rulePackedClass`，不再依赖 shape 兜底。

**可读性结论**：达成。19 条非默认 shape 的规则从“一个需查表的代号”变为“自然语言可读的 5 个轴事实”；125 条 `ShCastAny` 规则从“隐式默认”变为“显式 `SP_ElemAny/SP_ChunkAny/SP_SlotGroupAny/SP_LaneStride1/SP_CoverAny`”，略显冗长但消除了隐式默认（符合谓词机制 §9 的“显式通配”原则）。代价与取舍见 §8.2。

---

## 6. 删除清单

| 类别 | 删除/改写 | 数量 |
|---|---|---|
| `VMIShapePred` 旧 def | 19 个全删（§1.2 全表）；其中 10 个零引用（§1.4）删除后**无替换** | 19 |
| `VMIShapePred` 死字段 | `elementBits`、`blockClass`、`groupSize`、`memClass`、`addressAlignment`、`maskGranularity`、`pmode`、`spineOnly`、`sameLayoutWhenSameWidth`（§1.1，无任何消费者） | 9 |
| `VMIShapePred` 类定义 | 改写为 §2.3 的 7 字段 + `axis` | 1 类 |
| 新增静态谓词 | 13 个 `SP_*`（§2.2） | +13 |
| 规则字段 | `VMICastConvertRules.td` 的 42 处显式 `let shape = X;` 改为 `let staticPredicates = [...];`；102 条继承默认的改为显式 5 谓词列表（或保留类默认 = `[SP_ElemAny, SP_ChunkAny, SP_SlotGroupAny, SP_LaneStride1, SP_CoverAny]`，**[设计选择]** 建议显式写出以便审阅） | 144 |
| `rulePackedClass` | 2 条可执行规则显式补值（§4） | 2 |
| `VMIProhibition` | 4 个 def 的 `ShCastAny` 参数删除（该字段无消费者，可从类定义移除 `shape_`/`shape` 参数与字段） | 4+1 |
| `VMIRuleTableEntry` | `shape = ShCastAny` 默认改为 `list<VMIShapePred> staticPredicates = [];`（当前 0 条记录，仅 schema 一致性） | 1 |
| 生成器/工具 | `VMIRuleTableEmitter.cpp:172-182` 删兜底；`sources.py:448,451,463,478`、`emission.py:191,194,202,234`、`td_table.py:48-60`、`form_a_scan.py:339` 改为按键合并；`domains.py`/`checks.py` 的 `rule["shape"]` dict 消费点**不改** | §7 |

---

## 7. 迁移与验证

### 7.1 分步（每步独立、可回退）

| 步 | 内容 | 触及 | 验收 |
|---|---|---|---|
| 0 | **冻结基线**：记录 §7.2 全部指标；确认工作区绿色 | 无 | 下列基线全部成立 |
| 1 | **引入谓词 + 重建器**：改 `VMIShapePred` schema（加 `axis`、删死字段）；删 19 旧 def；加 13 `SP_*`；规则 `shape` 改列表（工具对列表做按键合并） | `VMICommon.td`、`VMICastConvertRules.td`、`sources.py`、`emission.py`、`td_table.py` | `.gen.inc` 逐字节不变；144 条重建 `C` 与旧值一致；`--check-candidates` 计数不变 |
| 2 | **class 兜底收紧**：2 条补显式 `rulePackedClass`；生成器/工具拒绝可执行行兜底 | `VMICommon.td`/cast rules、`VMIRuleTableEmitter.cpp`、`td_table.py` | `.gen.inc` 逐字节不变（139 行）；`executable=1 ∧ rulePackedClass=PC_Any` 为 0 |
| 3 | **清理 TD 载体**：`VMIProhibition` 删 shape 参数/字段；`VMIRuleTableEntry.shape` 改列表 | `VMICommon.td`、`VMICastConvertRules.td`（4 个 prohibition def） | 编译通过；`--check-td-legality` 不变 |
| 4 | **账本重冻结**：重生成并冻结 `emission-inventory.json`、`form-a-scan.json`（如涉）；核对 `design-gaps.json`/`evidence-classification.json` item id 未变 | `tools/vmi-rulegen/data/process/*.json` | 见 §7.4 |
| 5 | **回归**：lit + 单测 + 各 check | — | §7.2 全部逐项一致 |

### 7.2 每步“行为不变”的证据口径（沿用可行性 §0、谓词机制 §8.2）

本次在 HEAD `ce27e1a3e` 建立的基线（附录 B 命令）：

| 口径 | 基线 | 要求 |
|---|---|---|
| `.gen.inc` | `pto-tblgen -gen-vmi-rule-table` 重生成与构建产物 **IDENTICAL**（139 行） | 每步后仍 IDENTICAL；任何差异逐行解释 |
| 其余产物 | 构建目录 34 个 `.gen.inc` | 全部逐字节不变（shape 只有 `VMIRuleTable` 读） |
| `--check-candidates` | `{"candidates": 144, "probeTies": 0, "probes": 1063, "staticDuplicateKeys": 0}` | 四个计数相等，无新 tie |
| `--scan-form-a` | `rules total=208 dag=61 report=147`；`requirements total=311 dag=80 report=231` | 计数不变；`cell.shape` 值变化属预期（重冻结） |
| `--check-coverage` | `{"forwardRows": 87, "phaseMismatches": 0, "reverseRules": 144}` | 三项相等 |
| `--hand-rows` | `rows=95, layout=87, phaseMismatches=0, coverageReady=true` | 三项相等 |
| `--check-declared-emitted` | `declarations=61, emitExpr=61, ok=61, approvedEmitFuncs=[]` | 不新增 emitFunc / 不新增未批准 |
| `--check-classification` | `{"classified": 6128, "expected": 6128, "gaps": 3285, "requirements": 311}` | 相等（步 4 后若 item 变化须解释） |
| 单测 | `tools/vmi-rulegen/tests`：`Ran 207 tests ... OK` | 不新增失败；仅允许更新显式断言 `shape` 的 fixture（`test_checks.py:44`、`test_two_level_class.py:47,105`） |
| rule id / variantId | 规则 def 名、`[VMI-RE]` 的 rule id 与 variantId | 逐项不变（本设计不改规则名、不改 variants） |

### 7.3 与运行时谓词改造的边界

* 本设计**不**触碰 `predicates` / `srcView` / `dstView`（谓词机制已落地的部分），也不改 Kc 公式、不改行序、不改 emit 模型（表示法形态 A）。
* `SP_*` **不进** `emitExpr`，也不进 `CANONICAL_TRACE_OPS` / `BINDING_DOMAINS`（表示法 §3.4/§3.5）；`--check-declared-emitted` 的 C0–C9 不判 shape。

### 7.4 pinned JSON（144 个 `FIELD:R_*.shape`）重排影响

> **实现结果（字段名 `staticPredicates`）**：下表"现状/本设计后"是写作时保留字段名 `shape`
> 的计划；用户改为 `staticPredicates` 后按 1:1 重键整体重冻结。原文"item 不变"的结论因改名
> **不成立**，实测见本小节末尾的"实现结果"表。

| 账本 | 现状 | 本设计后 | 说明 |
|---|---|---|---|
| `design-gaps.json` | 144 条 `FIELD:<rule>.shape`（如 `FIELD:R_BC_EQWIDTH.shape`，`item` 字段） | **item 不变** | 字段名保留 `shape`（只改类型），条目语义 `field shape is projected; certification needs a probe` 不变 |
| `evidence-classification.json` | 144 条 `itemId=FIELD:<rule>.shape`，`kind=field`，`classification=gap` | **itemId 不变** | 同上；`--check-classification` 计数应保持 6128 |
| `emission-inventory.json` | 144 个 `declared/shape` = def 名字符串；144 个 `shape` = 字段 dict（共 502 处 `"shape"`） | `shape` dict **不变**；`declared/shape` 由字符串变 5 谓词列表 ⇒ **144 值变化** | 重冻结（`--inventory`/`--check-inventory` 路径） |
| `form-a-scan.json` | 144 个 `cell/shape` = def 名（文件共 211 处 `"shape"`） | 144 值变为谓词列表 | `--scan-form-a` 重生成并冻结（已实测扫描确定性：本次运行与仓库内 pinned 一致） |
| `form-a-declarations.json` | 3 处 `"shape"` | 随 declared 同步 | 重生成 |
| **编号重排风险** | — | **低**：因保留字段名 `shape`，`FIELD:*` item id 不 churn，`GAP-*` 不因 shape 重编号（可行性“待测”行 195 的担忧在本设计下不成立） | 若改字段名为 `shapePredicates`，则 144 itemId + GAP 编号全量重排——**不采用** |

**实现结果（`staticPredicates`，2026-10 实测）**：

| 账本 | 重键前 | 重键后 | md5 前 → 后 |
|---|---|---|---|
| `emission-inventory.json` | 144 `declared.shape` 字符串 + 144 规则级 `shape` dict | 144 `declared.staticPredicates` 谓词列表 + 144 规则级 `staticPredicates` dict | `7c863bef` → `3cad773f` |
| `inventory-gaps.json` | `meta.commit=4fe34e58f` | `meta.commit=c3e220db0`（仅此一行变化） | `e6c9d9a9` → `98e73479` |
| `evidence-classification.json` | 144 `FIELD:R_*.shape`，`classification=gap` | 144 `FIELD:R_*.staticPredicates`，`classification=detail` | `ee6e6261` → `1fe5af9d` |
| `design-gaps.json` | 144 `.shape` item，共 3286 | 144 条移入 isolation；共 3142 | `aa63b32b` → `7c7bff2b` |
| `isolation-register.json` | 2675 | 2819（+144） | `66412f3e` → `59baeb83` |
| `requirements.json` | 311 | 311（不变） | `7dfe9a2c`（不变） |
| `form-a-scan.json` | 208 `cell.shape`（139 非空） | 208 `cell.staticPredicates`（139 为列表） | `f29fe035` → `466c2693` |
| `form-a-declarations.json` | 3 处 `"shape"` | 随 declared 同步 | `e3cbe706` → `32b45f06` |
| `form-a-emitfunc-proposals.json` | — | 不变 | `144d58e9`（不变） |

**§1.8 上报**：144 个 `FIELD:R_*.staticPredicates` 不再是 `gap` 而是 `detail`，因此从
`design-gaps.json` 移入 `isolation-register.json`。原因是 §4 删除生成器兜底后
`shape`/`packedClass` 也离开了 `projection_fields` 的扫描集（projection 只看
`tools/pto-tblgen` 的 `getValueAs*` 读取），字段成为 unprojected；这是**如实**重分类，不是
本设计 §7.4 预期的"item 语义不变"。`--check-classification` 的 classified/expected 仍为
6128/6128、`requirements` 311 不变、`gaps` 3285 → 3141。若评审要求保留 `gap` 语义，需在
pto-tblgen 保留一个真实的 `staticPredicates` 读取（例如构建期 axis 校验）；本实现未擅自
引入该读取。

**编号重排**：`GAP-*`/`ISO-*`/`REQ-*` 是按 evidence item 顺序派生的索引；144 个 field item
重键后，3150 个 item 中 2862 个的 `GAP-*` 编号保持不变，其余只在 field item 插入/移出的
局部区间重编号。

---

## 8. 风险与回退

### 8.1 可独立回退的步骤

* 步 1（谓词引入 + 重建器）与步 2（兜底收紧）可分别 `git revert`；两者都不触碰运行期 `.gen.inc`。
* 步 3（清理 TD 载体）独立：只影响 prohibition/schema。
* 步 4（账本重冻结）是数据提交，`git revert` 即回退。
* 步 0 无改动。最坏情况整批回退到 HEAD `ce27e1a3e`。

### 8.2 主要风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 合并歧义 | `laneStride=1`/`PC_Any` 与默认值同值，若不按 `axis` 合并会“丢轴” | 强制 `axis` 标签 + 每轴恰一个校验（§2.4） |
| 可读性反降 | 125 条 `ShCastAny` 规则从 1 个名字变 5 个名字 | 保留类默认（可省略）与固定轴序；默认列表可写成一行；用户已明确的取舍 |
| `laneStride` 语义混淆 | shape 的 laneStride ≠ 布局 lane stride（38/144 不一致） | TD 注释显式说明；保留 `SP_LaneStride*` 以保 Kc 不变（§3.2） |
| Kc/探针语义漂移 | 若重建值有偏差，`rule_cells`/`Kc`/探针会静默改变 | §3.5 全量脚本在步 1 断言 144/144 + 128 键 0 差异；`--check-candidates`/`--check-coverage` 双闸 |
| 账本数值漂移 | 只应 `declared/shape` 值变化，不应有 item id/计数变化 | §7.4；步 4 前后对 `FIELD:*` 集合做集合相等断言 |
| 生成器 fatal 提前 | 若误把某非可执行 `PC_Any` 规则置为 executable，将 fatal | 这是**期望**的收紧；`--check-candidates` 前置报 `E_EXEC_NO_PACKED_CLASS` |
| 零引用 def 删除触发 process-gate | 可行性“待测”行 195 未实测 | 本设计保留字段名，item id 不 churn；步 3 后跑 `--check-classification` 验证 |

### 8.3 可选简化（不在本设计范围）

* **覆盖类改为规则字段** `coverageClass`：词表从 13 缩到 8 个结构谓词，但需新字段并改 `sources.py:463`；本设计选择谓词形式以保持“一个 def 一个参数”的完整分解。
* **Kc 去噪**：实测 `laneStride`/`slots`/`numGroups` 对 Kc 唯一性不载重（删掉不增冲突），可后续单独立项简化 Kc——但会改覆盖键，违反本设计“同一 Kc”的要求，故不并入。
* **`slotGroup` 轴当前只有 `SP_SlotGroupAny` 被引用**（144/144）：`SP_Slots8*` 随零引用 def 删除。若未来 GS slot 形状落地，再按同机制新增谓词。

---

## 附录 A. 144 条规则按 shape def 归族

| shape def | 规则数 | 规则 |
|---|---:|---|
| `ShCastAny`（含 100 条默认） | 125 | 其余全部（`R_BC_EQWIDTH` … `R_XU_8_32_LS4_C`） |
| `ShCastLS2` | 9 | `R_TF_16_8_C_LS2, R_TF_32_16_C_LS2, R_TF_32_8_D2_LS2, R_TI_16_8_C_LS2, R_TI_32_16_C_LS2, R_XF_8_16_LS2_C_ANY, R_XF_8_32_LS2_D2, R_XI_16_32_LS2_C, R_XI_8_16_LS2_C` |
| `ShCastChunk1` | 2 | `R_XF_16_32_LS2_C, R_XF_8_16_LS2_C` |
| `ShBF16F32CC` | 2 | `R_TF_BF16_F32_CC, R_XF_BF16_F32_CC` |
| `ShCastLS4` | 2 | `R_TF_32_8_C_LS4, R_TI_32_8_C_LS4` |
| `ShDenseFP8LS4` | 1 | `R_XF_8_32_LS4_C` |
| `ShDenseFP8Any` | 1 | `R_XF_8_32_LS4_C_ANY` |
| `ShF4PairAny` | 1 | `R_XF_8_32_LS4_C_F4` |
| `ShSameWidthFP` | 1 | `R_XF_16_16_C_C` |
| **合计** | **144** | |

## 附录 B. 复现命令（本文全部数字）

```bash
ROOT=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/builds/port-upgrade-recon
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-tblgen
cd "$ROOT"

# 1) TD 记录 + 19 个 shape def / 144 条规则 / 引用分布
$LLVM -I lib/PTO/Transforms/VMI/rules lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td \
      --dump-json -o /tmp/shape-probe/cast_records.json

# 2) 19 个旧 def 的 §3.1 分解正确性（19/19）
#    3) 144 条规则旧/新分类逐字段一致（0 不匹配）
#    4) Kc 128 键 0 差异；R_XF_8_32_LS4_C 与 _ANY 不同键
./.venv/bin/python /tmp/shape-probe/equiv.py     # 输出：0/19 与 0/144 与 0 差异

# 5) 受控重生成 .gen.inc 并对照构建产物（IDENTICAL，139 行）
$BUILD/tools/pto-tblgen/pto-tblgen -gen-vmi-rule-table -I lib/PTO/Transforms/VMI/rules \
      lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td -o /tmp/shape-probe/regen.inc
diff -u $BUILD/lib/PTO/Transforms/vmi-rule-tables/VMIRuleTable.gen.inc /tmp/shape-probe/regen.inc
find $BUILD -name '*.gen.inc' | wc -l          # 34

# 6) 基线闸
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python tools/vmi-rulegen/vmi-rulegen --check-candidates
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python tools/vmi-rulegen/vmi-rulegen --scan-form-a
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python tools/vmi-rulegen/vmi-rulegen --check-coverage \
      --hand-rows tools/vmi-rulegen/data/coverage/hand-rows.pinned.json
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python tools/vmi-rulegen/vmi-rulegen --check-classification
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python -m unittest discover -s tools/vmi-rulegen/tests

# 7) 账本统计（144 / 144 / 502 / 211 / 3）
grep -o 'FIELD:[^"]*\.shape' tools/vmi-rulegen/data/process/design-gaps.json | wc -l
grep -o 'FIELD:[^"]*\.shape' tools/vmi-rulegen/data/process/evidence-classification.json | wc -l
grep -o '"shape"' tools/vmi-rulegen/data/process/emission-inventory.json | wc -l
grep -o '"shape"' tools/vmi-rulegen/data/process/form-a-scan.json | wc -l
grep -o '"shape"' tools/vmi-rulegen/data/process/form-a-declarations.json | wc -l
```

**本文实测结论摘要**：19/19 分解正确；144/144 规则分类等价；Kc 128 键 0 差异；`.gen.inc` IDENTICAL；单测 207 OK；账本 shape item 数 144/144/502/211/3。