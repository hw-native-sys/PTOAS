<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# `VMIEmitRule.shape` 可行性测量：静态谓词 / 推导 / 保留现状

Status: 只读测量记录，输入到 rulebase-td 后续决策。**本文不改任何 `.td`、生成器、
工具、pinned 数据或产物。**

> **后续决定（2026-10）**：用户改用**方案 A**（把覆盖测量搬回工具侧），推翻了本文 §5 的
> “(a) 保留但改静态” 推荐：产品 TD 已删除 `staticPredicates` / `VMIShapePred` / `SP_*`，工具侧
> `shape_derivation.py` 改为按可执行匹配键查表推导，`R_XF_8_32_LS4_C` / `_ANY` 两条例外以
> 工具侧 override 表达。实现与验证见 `shape-static-predicate-design.md` 的 “测量搬回工具注记”。

测量基线（以实际 HEAD 为准）：

```text
repo   /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
branch feature/vmi-layout-solver-cost-rework
HEAD   ad1ac72a5  (测量期间从 e9f483fa5 前进两笔：4fe34e58f 删 cast-side variant，ad1ac72a5 同步 ledger；
       期间 VMI rules 目录工作区始终干净，形状数据不受影响。本文在 HEAD=ad1ac72a5 上复测一致。)
```

结论先行：**推荐 (a) 保留但改静态**。shape 不是可安全推导的字段（(b) 否决），原因见 §3；
保留其声明、把唯一“动态”耦合（`PC_Any` 兜底）显式化，代价最小且产物零字节变化。

## 0. 复现命令

```bash
# 1) 读 TD 记录（pinned LLVM 19.1.7）
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-tblgen
$LLVM -I lib/PTO/Transforms/VMI/rules lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td \
      --dump-json -o /tmp/shape-probe/cast_records.json

# 2) 受控重生成规则表并对照已构建产物
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/builds/port-upgrade-recon
$BUILD/tools/pto-tblgen/pto-tblgen -gen-vmi-rule-table -I lib/PTO/Transforms/VMI/rules \
      lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td -o /tmp/shape-probe/regen.inc
diff -u $BUILD/lib/PTO/Transforms/vmi-rule-tables/VMIRuleTable.gen.inc /tmp/shape-probe/regen.inc  # IDENTICAL

# 3) 静态消费扫描 + 可推导性比对（脚本在 /tmp，不入库）
python3 /tmp/shape-probe/analyze.py
python3 /tmp/shape-probe/derive2.py

# 4) 绿色基线
VMI_RULEGEN_TBLGEN=$LLVM ./.venv/bin/python -m unittest discover -s tools/vmi-rulegen/tests
#    -> Ran 207 tests ... OK
```

## 1. PC_Any 兜底规则：7 条（2 可执行）

`VMIRuleTableEmitter.cpp:172-182` 的 `packedClassToken()` 只在
`rulePackedClass == PC_Any` 时读 `shape.packedClass`。144 条 cast `VMIEmitRule`
中 139 条 `executable=1`，其中只有 **2 条**命中该兜底；另外 **5 条** `PC_Any`
且 `executable=0`，根本不进入生成表。

| # | rule | exec | 声明 shape | shape.packedClass | 生成表实际 class | 备注 |
|---|---|---|---|---|---|---|
| 1 | `R_XF_16_16_C_C` | 1 | `ShSameWidthFP` | `PC_Float` | `Float` | **靠兜底**；handRows legal:151 |
| 2 | `R_XF_8_32_LS4_C_ANY` | 1 | `ShDenseFP8Any` | `PC_DenseFP8ToF32` | `DenseFP8ToF32` | **靠兜底**；handRows legal:172 |
| 3 | `R_FPI_NARROW_4X` | 0 | `ShCastAny` | `PC_Any` | —（不在表内） | handRows legal:174 |
| 4 | `R_FPI_WIDEN_FACTOR` | 0 | `ShCastAny` | `PC_Any` | — | handRows legal:154 |
| 5 | `R_SWC_IDENTITY` | 0 | `ShCastAny` | `PC_Any` | — | identity，handRows SolverQueries.inc:183 |
| 6 | `R_XF_8_16_D2_D4` | 0 | `ShCastAny` | `PC_Any` | — | handRows legal:156 |
| 7 | `R_XF_8_16_LS2_C_ANY` | 0 | `ShCastLS2` | `PC_Any` | — | handRows legal:155 |

逐条核对（受控重生成，见 §0 第 2 步）：#1/#2 生成行分别为
`"Float"` / `"DenseFP8ToF32"`，与各自 shape 的 class 完全一致；#3-#7 因
`executable=0` 不在 `VMIRuleTable.gen.inc`（139 行）中。

风险点：若把 #3、#4、#6、#7 任一条置为 `executable=1`，生成器会在
`packedClassToken()` 报 fatal（“has no concrete packed class”），因为它们的
`shape.packedClass` 也是 `PC_Any`。

shape def 使用分布（144 条规则）：`ShCastAny` 125、`ShCastLS2` 9、`ShCastLS4` 2、
`ShBF16F32CC` 2、`ShCastChunk1` 2、`ShSameWidthFP` 1、`ShDenseFP8LS4` 1、
`ShDenseFP8Any` 1、`ShF4PairAny` 1。19 个 `VMIShapePred` def 中 **10 个零引用**
（`ShCastChunk24/4`、`ShCastN64/128`、`ShBF16F32GS8`、`ShF4PairLS4`、
`ShGs8ToGs8`、`ShGs8ToGs8_2`、`ShGs8ToGs8_2_IU`、`ShGsIdentInteger`）。

## 2. shape 的全部消费者

| # | 位置（HEAD ad1ac72a5） | 读取内容 | 类别 |
|---|---|---|---|
| 1 | `tools/pto-tblgen/VMIRuleTableEmitter.cpp:175` | `rulePackedClass==PC_Any ? shape.packedClass` | **生成器** |
| 2 | `tools/vmi-rulegen/vmi_rulegen/sources.py:451` | `shapes[record["shape"]["def"]]` | 工具 |
| 3 | `.../sources.py:478` | 投影 `SHAPE_FIELDS` 进 `rule["shape"]` | 工具 |
| 4 | `.../emission.py:194,202,234` | shape def 名 + `SHAPE_FIELDS` 进 `declared["shape"]` | 工具（ledger 抽取） |
| 5 | `.../td_table.py:53-58` | 同一 `PC_Any` 兜底（行序/covered ids） | 工具 |
| 6 | `.../domains.py:167-168` | `elementCounts`/`chunkCounts` → `rule_cells` 域 | 工具（覆盖域） |
| 7 | `.../domains.py:247-254` | `canonical_shape` 进覆盖键 `Kc` | 工具（候选唯一性） |
| 8 | `.../domains.py:275,283-290` | `_shape_matches` 探针过滤 | 工具 |
| 9 | `.../checks.py:250-251` | `elementCounts`/`chunkCounts` → 探针 | 工具 |
| 10 | `.../form_a_scan.py:339` | 机械拷贝 `declared["shape"]` 进 scan cell（无决策） | 工具（仅报告） |
| 11 | `tests/test_checks.py:44`、`tests/test_two_level_class.py:47,105` | 合成 fixture 里的 `shape` dict | **测试** |
| 12 | `docs/designs/vmi-lowering-rulebase-td-design.md:269,299,521,701`；`vmi-lowering-rulebase-A0-emission-facts.md:424`；`rulebase-td-skeleton/README.md:51`；`tools/vmi-rulegen/README.md:62` | §2.1 词汇/设计描述 | **文档** |
| — | `lib/PTO/Transforms/VMI/`、`lib/PTO/Transforms/VMIToVPTO/` | **无** | **运行期** |

运行期无消费者的证据（复核确认）：

* 运行期 `VMIRuleDecl` 结构（`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:594-617`）
  只有 id / opClass / sourceBits / resultBits / sourceLayout / resultLayout / packed /
  fastmathVariant / groupSlotBf16Variant / widthRelation / predicateMask / srcView / dstView，
  **没有 shape 字段**；`VMIRuleTable.gen.inc` 行也不含 shape 列。
* 对 `lib/PTO/Transforms/{VMI,VMIToVPTO}` 的 `shape` 命中全部是注释散文或
  `ShapedType`、`validateGroupedIotaShape` 等无关局部名，无一处读 TD 的 shape
  predicate。
* `VMIShapePred` 作为 C++ 类型在 `lib/` 中零出现（`grep -rn VMIShapePred lib/` 为空）；
  设计稿 §2.4 的 `bind(const VMIShapePred&,...)` 是未落地的 Layer-1 计划，不是现有消费者。

因此 shape 是**纯构建期/工具期**概念：生成器只用它的 `packedClass`（且只对 2 条规则），
工具用它的 def 名与 `SHAPE_FIELDS = (elementCounts, chunkCounts, slots, numGroups, laneStride)`。

## 3. 可推导性比对

把“分类”定义为 `(shape def 名, coverage class, elementCounts, chunkCounts, slots, numGroups, laneStride)`，
对 144 条 cast 规则做函数性判定：若同一组 head 字段下出现两个不同分类，则该分类不可由这些字段唯一推出。

| 推导输入（head 字段） | 分组键数 | 冲突键数 | 不一致规则数 | 一致规则数 |
|---|---:|---:|---:|---:|
| `(op, srcBits, dstBits, srcLayout, dstLayout)` | 117 | **7** | **15** | 129 |
| 再加 `rulePackedClass` | 128 | 0 | 0 | 144 |
| 再加 `predicates`/`srcView`/`dstView` | 144 | 0 | 0 | 144 |
| 再加 `variants`/`guards` 等 | 144 | 0 | 0 | 144 |
| 再加 `emit`/`rank`/`priority`…（除 shape 的全部字段） | 144 | 0 | 0 | 144 |
| **已发射行字段（`VMIRuleTable.gen.inc` 列，排除 record name）** | 122 | **1** | **2** | 137 |

7 个冲突组全部由 `rulePackedClass` 消解（即：形状差异恰好对应 packed 元类差异）：

| 冲突键 | 规则 A（shape / class） | 规则 B（shape / class） |
|---|---|---|
| extf 8→16 `ls(2)->c` | `R_XF_8_16_LS2_C` (`ShCastChunk1`, `PC_Float`) | `R_XF_8_16_LS2_C_ANY` (`ShCastLS2`, `PC_Any`) |
| extf 8→32 `ls(2)->d(2)` | `R_XF_8_32_LS2_D2` (`ShCastLS2`, `PC_DenseFP8ToF32`) | `R_XF_8_32_LS2_D2_F4` (`ShCastAny`, `PC_F4E2M1x2ToBF16x2`) |
| extf 8→32 `ls(4)->c` | `R_XF_8_32_LS4_C` (`ShDenseFP8LS4`, `PC_DenseFP8ToF32`) | `R_XF_8_32_LS4_C_F4` (`ShF4PairAny`, `PC_F4E2M1x2ToBF16x2`)，另有 `_ANY`(`ShDenseFP8Any`) |
| extf 16→32 `c->c` | `R_XF_16_32_CC` (`ShCastAny`, `PC_Float`) | `R_XF_BF16_F32_CC` (`ShBF16F32CC`, `PC_BF16F32`) |
| truncf 32→8 `c->ls(4)` | `R_TF_32_8_C_LS4` (`ShCastLS4`) | `R_TF_BF16X2_F4_C_LS4` (`ShCastAny`) |
| truncf 32→8 `d(2)->ls(2)` | `R_TF_32_8_D2_LS2` (`ShCastLS2`) | `R_TF_BF16X2_F4_D2_LS2` (`ShCastAny`) |
| truncf 32→16 `c->c` | `R_TF_32_16_CC` (`ShCastAny`, `PC_Float`) | `R_TF_BF16_F32_CC` (`ShBF16F32CC`, `PC_BF16F32`) |

**关键反例（否决 (b)）**：已发射行字段无法区分
`R_XF_8_32_LS4_C` 与 `R_XF_8_32_LS4_C_ANY`——两者 op=extf、class=`DenseFP8ToF32`、
8→32、`ls4->c`、无变体、非 GS，完全同键；唯一声明差异就是 shape 的
`chunkCounts=[1]`（P1 high/preferred 行）对 `[]`（P2 legal 覆盖行）。两者的相位、
handRows 与 emit 计划不同，但**运行期发射行相同**：表内按名字排序
`R_XF_8_32_LS4_C` 先命中，`_ANY` 行是冗余覆盖行。也就是说 shape 的 chunk 参数
只在工具的覆盖/候选键 `Kc`（`domains.py:247-254`）与相位推导中可见，不在运行期可见。

可推导性判断：
* **不是语义可推导**。去除 `rulePackedClass` 后 15/144 条冲突；带 `rulePackedClass`
  后 0 冲突只是因为 128 个键对 144 条规则，映射退化为稀疏查表，并且其中
  `rulePackedClass=PC_Any` 的取值本身又由 shape 供给（#1/#2），不构成独立推导。
* 从 shape 自身的“自然”字段也无法反推：`shape.laneStride` 与布局里的 lane stride
  有 38/144 条不一致（`ShCastChunk1` 记 1 而布局是 `ls(2)`；`ShCastAny` 记 1 而布局是
  `dls(4,4)` 等）。chunk/element 参数绑定的是 hand-row 优先/覆盖语义，不是布局的纯函数。

## 4. 去掉 shape 的影响清单与改动量

| 层 | 位置 | 改动 | 量 |
|---|---|---|---|
| TD schema | `VMICommon.td:100-131` 字段 + `:654` `shape = ShCastAny` + 19 个 `Sh*` def | 删字段/删 def（或保留 def 供 legality） | ~45 行 |
| TD 规则 | `VMICastConvertRules.td` 各 `shape =` 赋值 | 删 144 处 `let shape` | ~144 行 |
| 生成器 | `VMIRuleTableEmitter.cpp:172-182` `packedClassToken` 兜底 | 删兜底，要求 `rulePackedClass` 具体；#1/#2 显式补 class | ~5 行 |
| 工具 | `sources.py:451,478`；`td_table.py:53-58`；`emission.py:194,202,234`；`domains.py:167-168,247-254,275,283-290`；`checks.py:250-251`；`form_a_scan.py:339` | 删投影并把 `counts/chunks/Kc/_shape_matches/探针` 改成新载体或放宽检查 | ~50 行，含语义重设计 |
| pinned 数据 | `design-gaps.json`（144 个 `FIELD:*.shape`）、`evidence-classification.json`（144 个 itemId）、`emission-inventory.json`（502 处 `"shape"`）、`form-a-scan.json`（211 处）、`form-a-declarations.json`（3 处） | 重新 freeze + 因 index 编号全量重排（参照 closure-f/g6 的 ledger delta） | 5 个 JSON，体积级 diff |
| 测试 | `test_checks.py:44`、`test_two_level_class.py:47,105`；`test_emission_inventory.py` 计数 | fixture 与期望更新 | ~3 文件 |
| 行为风险 | 覆盖键 `Kc` 失去 `canonical_shape` | `R_XF_8_32_LS4_C`/`_ANY` 合并为同键 → `--check-candidates` 静态唯一性与 `--check-predicates` 会红 | 需补等价的显式区分字段 |

若只做“把 #1/#2 的 class 显式化”（推荐 (a)），则 `.gen.inc` 32 个产物保持字节不变
（兜底结果与显式值相同），工具/测试/ledger 均不变，改动仅 2 处 `let` + 生成器兜底收紧。

## 5. 结论

**推荐 (a) 保留但改静态。**

* **否决 (b) 去掉字段改为推导**：shape 不能从已发射行字段唯一推出——至少
  `R_XF_8_32_LS4_C` / `R_XF_8_32_LS4_C_ANY` 已发射行完全相同，shape 的
  `chunkCounts` 是二者在 TD 与覆盖键 `Kc` 中的唯一区分；无 `rulePackedClass` 时
  15/144 条冲突。任何“推导”最终都要重建这套 chunk/element/lane-stride 与
  hand-row 优先/覆盖语义的映射，复杂度不低于保留字段，还引入 5 个 ledger、
  3 个测试与候选唯一性检查的回归风险。
* **不建议原样保留 (c)**：(c) 能工作，但保留了两个隐患——(i) `PC_Any` 兜底让
  packed class 语义分散在 TD、C++ 生成器和 Python 工具三处（`VMIRuleTableEmitter.cpp:175`
  与 `td_table.py:53-58`、`sources.py:463-465`）；(ii) 5 条 `PC_Any` 规则一旦
  `executable=1` 即 fatal。
* **(a) 的最小落地范围**：保留 `shape` 作为声明式静态谓词（它本来就是 TableGen
  静态记录），把唯一的动态外观去掉——为 `R_XF_16_16_C_C` 显式写
  `rulePackedClass = PC_Float`、为 `R_XF_8_32_LS4_C_ANY` 显式写
  `rulePackedClass = PC_DenseFP8ToF32`，并让生成器/工具拒绝可执行规则上的
  `PC_Any` 兜底。产物字节不变；可选后续删除 10 个零引用 shape def。
  若期望“每条规则自带谓词字段”的更强静态形式，则属于 §4 的 (b) 规模，应单独立项。

### 待测

* 删除 10 个零引用 shape def 是否会触发 process-gate ledger（`--check-classification` 等）
  的 re-freeze 与编号重排；未实测。
* `R_XF_8_32_LS4_C` / `_ANY` 这一对冗余发射行是否存在影子运行可观测差异；未跑
  shadow/`msprof`，本文只声明二者发射行相同、名字序先者胜。
* `VMIRuleEmitSteps.gen.inc` 的 form-A 步骤表是否间接依赖 shape：已静态检查
  `VMIRuleEmitStepsEmitter.cpp` 与 `emitExpr` 路径均不读 shape，但未做 force-true
  探针实测。