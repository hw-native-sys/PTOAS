<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI Lowering Rulebase — A0 设计冲刺：发射事实模型 + TD schema 扩展 + 影子机制 + 分片工作量估计

> 状态：**设计文档（A0）**。只写文档；不改任何产品行为、不接 CMake、不改 TD 骨架的构建接线。
> 目标：把 P1-migration-findings.md 证明的"TD 发射词汇表不全 + 同一 rule key 按运行时选项分流"
> 两个阻塞根因，穷举成**可度量、可分片**的事实模型与 schema 扩展，作为 P1.0（解释器 + 共享过程库）
> 的实现依据。
> 前置证据：[rulebase-td-skeleton/P1-migration-findings.md](rulebase-td-skeleton/P1-migration-findings.md)（状态 BLOCKED）；
> 主设计稿：[vmi-lowering-rulebase-td-design.md](vmi-lowering-rulebase-td-design.md)（尤其 §2/§4.2/§8）。

## 权威树与锚点（本文沿用 A0 头部约束）

- 权威树：本仓库 worktree `.work/upstream-port/workspaces/port-upgrade-recon`，
  分支 `feature/vmi-layout-solver-cost-rework`，读写基线 commit
  `0d9029a37b31df74f5529cefa2c30f04a54d9d82`（短 `0d9029a37`）。
- 所有 `alias:line` 锚点都相对该树，可核对；正文给出的 `alias` 见下表。不确定处在行内标注 **[未决]**。
- 本文的 TD 片段是**示意/可解析**的（已用 `llvm-tblgen -print-records` 冒烟，见 §c.5），
  但**不接入 CMake**；真正入库需与 VMICommon.td 合并后统一版本号。

**A0 新增 alias 表（扩展主设计稿表 A；同名 alias 沿用主稿定义）**

| alias | 权威树内路径 |
|---|---|
| `P6` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals6.cpp |
| `P10` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals10.cpp |
| `LowerUnified` | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp |
| `MaskInt` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp |
| `DataLayoutInt` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTODataLayoutInternals.cpp |
| `MemoryInt` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMemoryInternals.cpp |
| `ConvInt` | lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp |
| `Passes.td` | include/PTO/Transforms/Passes.td |
| `ptoas.cpp` | tools/ptoas/ptoas.cpp |
| `ptoas_pipeline.cpp` | tools/ptoas/ptoas_pipeline.cpp |
| `VMICommon.td` | docs/designs/rulebase-td-skeleton/VMICommon.td |
| `CastRules.td` | docs/designs/rulebase-td-skeleton/VMICastConvertRules.td |
| `Dispatch.td` | docs/designs/rulebase-td-skeleton/VMIUnifiedDispatch.td |
| `golden_bf16_zero` | test/lit/vmi_new/vmi_to_vpto_bf16_pair_zero.pto |

---

## 0. 摘要（一页）

**根因（证据）**：P1-migration-findings.md:1-87 记录 `--check-no-handwritten-emit --phase P1`
exit 1（H_op=10），并归因于两件事：

1. **发射词汇表不全**：骨架 `VMICommon.td` 只有 16 个 emit step（`VMICommon.td:271-310`），
   没有 `vdup`；而真实 P1 输出含 `pset_b16 PAT_ALL` → `vdup 0.0:bf16` → `vintlv(zero,src)` →
   `vbitcast low/high`（golden_bf16_zero:111-116），零填充 `vdup` 与操作数角色都不在规则里。
2. **同一 rule key 按运行时选项分流**：`P10:1115-1117` 的
   `enableVmiFastmath && rounding=="Z" && saturate=="NOSAT"` 在 vcvt 序列与
   `vbitcast+vdintlv+vdup` 序列之间切换，pass 选项（`Passes.td:1341`、`ptoas.cpp:149`）
   不是任何 TD 字段/guard/键。

**A0 交付**：

- **§a 32 个发射原语**（T1 规则声明 11 个 + T2 过程库 21 个），逐条给语义/参数/`alias:line`/
  可否加性定价/是否布局相关；并单列**操作数角色、零填充、结果序**。
- **§b 28 条选路事实**（含 pass 选项、dtype、布局对、掩码粒度、结果视图、宽度关系），逐条给判定表达式、
  应作为 **key / variant / guard / procedure 输入** 的归属；fastmath 轴写成**三条件**并给出两条真实序列。
- **§c schema 扩展**：step 词汇、option/variant 键、operand roles/零填充/结果序、模板与重数；
  给出**已通过 `llvm-tblgen` 解析**的 TableGen 片段，并说明与 `VMIEmitRule`/`VMIRuleInterpreter` 的关系。
- **§d 共享过程库 API**：24 个函数签名与职责边界，把主设计稿 §8.2 可执行化；明确数据/过程分界。
- **§e 影子模式与删除标准**：解释器与手写 emitter 并行、三级 diff、覆盖率与 CI 门禁、删除判据。
- **§f 分片工作量估计**：按 op 类给规则数/原语数/事实数/工期；首发子类 **S1 = 稠密 extf/truncf
  （含 same-layout BF16 pair，即 fastmath 轴）**，基线 11 条规则、9 个原语、18 条事实，预计覆盖
  cast 相关 lit 用例的 ~55–65%；S1 影子扩面后规则 24 条、事实 19 条（含补行的 F22），实测见 shadow/REPORT.md。

**与 P1 findings 的关系**：findings 结论"P1.0 是 greenfield、过程库必须重建"在本文被落实为
§d 的显式 API 与 §f 的分片顺序；本文不宣称可直接删手写发射，而是给出删前必须满足的影子/覆盖率门禁。

---

## a. 发射步骤原语清单（穷举，带 alias:line）

### a.0 口径与分类

- **T1（规则声明原语）**：出现在某条 `VMIEmitRule.emit` 有序模板里的步骤，构成发射主序列。
- **T2（共享过程原语）**：由 §8.2 共享过程库建立/规范化/物化时产生，不由单条规则直接声明
  （掩码建立、地址、重解释展开、pack/unpack 物化、dist 访存）。
- **T3（未枚举）**：P5 group 类（group_reduce/broadcast/store、channel_split/merge、vcmax/vcadd 等）
  的原语不在 A0 范围；`P10`/`P6` 之外的 pattern 文件里出现的 `VcaddOp`/`Vgather2Op`/`VexpdifOp` 等
  标 T3，本文不主张穷举。**[未决]** T3 的完整枚举属于 P3–P5 各自的设计前置。
- **"可加性定价"**：该原语能否按主设计稿 §4.1 的 `base(s)*eval(s.mult)` 计入 `cost_base`；
  免费标记沿用设计稿 §2.3 的 free 清单（骨架注释见 `VMICommon.td:301-310`）。
- **"布局相关"**：该原语的 op/part/参数是否由 `srcLayout`/`dstLayout` 决定。

### a.1 T1 原语（规则声明，P1 cast/convert 主序列）

| id | op / 变体 | 语义 | 参数 | 出现位置（alias:line） | 可加性定价 | 布局相关 |
|---|---|---|---|---|---|---|
| E00 | `pto.vcvt` | 逐物理 part 的元素转换；part 选择源 lane 子集 | part∈{"",EVEN,ODD,P0..P3}；rnd；sat；mask 操作数；源视图（可先 bitcast） | P6:70, P6:727, P6:754, P6:821, P6:922, P6:1018, P6:1282, P6:1313, P6:1410, P6:1557, P6:1885, P6:1913; P10:196, P10:682, P10:722, P10:760, P10:799, P10:996, P10:1001 | 是，`free=0`（CostVcvt 仅证据，oneTime=0） | 是（part + 源视图 + mask 粒度） |
| E01 | `pto.vbitcast` | 等 footprint 物理重解释；也可取 intlv/dintlv 的 half | resultType | P6:689, P6:737, P6:1139, P6:2045; P10:202, P10:740; MaskInt:1658（`bitcastVReg`） | 否，`free=1` | 是（源/结果寄存器形状） |
| E02 | `pto.vor` | 合并多个 partial vcvt 结果（收窄的跨 part 合并） | mask 操作数 | P6:1027, P6:1322; P10:810; MaskInt:1839 | 是，`kind=merge`，链附加费 alpha | 否（由 narrow sourceFactor 触发） |
| E03 | `pto.vintlv` | 两 carrier 交织，产 low/high 两结果 | 结果类型对 | P10:144, P10:1788; DataLayoutInt:276, DataLayoutInt:301 | 是，`kind=interleave`，beta | 是（deinterleaved=2 → contiguous） |
| E04 | `pto.vdintlv` | 两 carrier 反交织，产 low/high 两结果 | 结果类型对 | P10:963, P10:1013, P10:1194, P10:1628 | 是，`kind=interleave`，beta | 是（BF16 pair / d2→c 物化） |
| E05 | `pto.vzunpack` | 零扩展解包到下一 carrier（免费） | partIndex（ConstantIndex） | P6:275; MaskInt:1689 | 否，`free=1` | 是（整数扩展 / group-slot） |
| E06 | `pto.vsunpack` | 符号扩展解包到下一 carrier（免费） | partIndex | P6:272 | 否，`free=1` | 是（extsi dense group-slot） |
| E07 | `pto.vpack` | 收窄打包到上一 carrier（**非免费**，N2） | part∈{"LOWER","HIGHER",...} | MaskInt:1703 | 是，`kind=pack`，gamma=0（`ChainSurchargeV7`） | 是（lane_stride 物化） |
| E08 | `pto.vdup` | 标量 splat 成向量；**零填充 seed** 或 **索引向量 seed** | scalar；mask；position（可空） | MaskInt:1212（zero vector）, MaskInt:1255, MaskInt:1279（index seed）, MaskInt:683 | 是，`free=0`（不在免费清单；P1 findings:47 称 "priced"） | 否（seed）；索引向量用于 group-slot |
| E09 | `pto.vsel` | 按 lane 掩码选择两向量 | mask | MaskInt:1282 | **[未决]** 免费清单未列，暂按 `free=0` | 是（group-slot 索引构造） |
| E10 | `pto.vci`（iota） | 生成 lane 索引向量基 | 起始值 | MaskInt:745 | **[未决]** 暂按 `free=0` | 是（动态 group mask） |

### a.2 T2 原语（共享过程库产生）

| id | op / 变体 | 语义 | 参数 | 出现位置（alias:line） | 可加性定价 | 布局相关 |
|---|---|---|---|---|---|---|
| E11 | `pto.pset_b8/b16/b32` | 建立全真掩码（PAT_ALL）或静态前缀掩码（PAT_ALLF / PAT_VL{1,2,3,4,8,16,32,64,128}） | 粒度；pattern 串 | ConvInt:818/824/830（PAT_ALL），ConvInt:867/872/877（任意 pattern）；pattern 取值 ConvInt:1000, ConvInt:1059-1077, ConvInt:22 | 否，`free=1` | 是（粒度=b8/b16/b32 由元素宽度决定） |
| E12 | `pto.pand` | 掩码逻辑与（合并 seed / group padding） | 另一掩码 | MaskInt:93, MaskInt:726 | **[未决]** 暂按 `free=0` | 否 |
| E13 | `pto.pnot` | 掩码取反（非前缀常量掩码） | — | MaskInt:1090 | **[未决]** | 否 |
| E14 | `pto.por` | 掩码逻辑或（run 合并） | — | MaskInt:1100 | **[未决]** | 否 |
| E15 | `pto.punpack` | 低粒度掩码展开到高粒度（紧凑谓词） | lower 控制 | MaskInt:43, MaskInt:56, MaskInt:59 | 否（折进访存） | 是（粒度转换） |
| E16 | `pto.vshrs` | 索引/余数右移 | 标量；mask | MaskInt:690, MaskInt:757, MaskInt:795 | **[未决]** | 是（动态 group mask） |
| E17 | `pto.vshls` | 索引左移 | 标量；mask | MaskInt:693, MaskInt:761 | **[未决]** | 是 |
| E18 | `pto.vsub` | 索引减 | mask | MaskInt:695, MaskInt:765 | **[未决]** | 是 |
| E19 | `pto.vmuls` | 索引乘标量 | mask | MaskInt:780 | **[未决]** | 是 |
| E20 | `pto.vadds` | 索引加标量 | mask | MaskInt:787 | **[未决]** | 是 |
| E21 | `pto.vadd` | 索引向量相加 | mask | MaskInt:800 | **[未决]** | 是 |
| E22 | `pto.vcmps` | lane-in-group 比较生成掩码 | 谓词；标量 | MaskInt:850 | **[未决]** | 是 |
| E23 | `arith.constant` (index) | 偏移常量 | 立即数 | MaskInt:1144, MaskInt:1153, MaskInt:1688; P6:270 | 否，`free=1`（addi 族） | 否 |
| E24 | `arith.addi` | 偏移加法（chunk/group offset） | — | MaskInt:1145, MaskInt:1156; ConvInt:1035; P0:692 | 否，`free=1` | 否 |
| E25 | `arith.muli` | group 行偏移乘（rowStride*group） | — | MaskInt:1155 | **[未决]** 暂按 `free=1` | 是（group row stride） |
| E26 | `pto.addptr` | 指针偏移（访存 base 推进） | offset | ConvInt:303; P1:69, P1:388, P1:893; P2:626, P2:950; P3:74, P3:532; P4:78, P4:174 | 否（addi 族，`free=1`） | 是（地址/stride） |
| E27 | `pto.vsts`（dist） | 分散/模式化向量存储 | dist token；offset；mask | P2:577, P2:762; P3:57, P3:155, P3:230, P3:312, P3:414, P3:472, P3:591, P3:755, P3:899, P3:1236, P3:1304 | dist 部分 `free=1`；额外整条 `CostVstsOcc` oneTime=1 | 是（dist 由 lane_stride/元素类型决定） |
| E28 | `pto.vlds`（dist） | 分散/模式化向量加载 | dist token；offset | P1:33, P1:220, P1:363, P1:866, P1:943, P1:1170; P2:90, P2:334; P3:1489, P3:1622 | dist 部分 `free=1` | 是 |
| E29 | `pto.vstsx2` | 双寄存器存储（x2 形式） | dist；offset | P2:824, P2:911; P3:384 | 是（一条指令记 1） | 是 |
| E30 | `pto.vldsx2` | 双寄存器加载 | offset | P1:272, P1:303, P1:306, P1:645 | 是 | 是 |
| E31 | `pto.vstus` / `pto.vstas` / `pto.vstur` / `pto.vstar` | 非对齐/对齐/点存/对齐加载家族 | align；offset | ConvInt:277（vstus）, ConvInt:285（vstas）; P4:1699（vstur）, P4:1702（vstar） | 是 | 是（对齐） |
| E32 | `pto.vldas` | 对齐加载 | offset | P1:392, P1:674 | 是 | 是（对齐） |

> **计数**：T1 11 个（E00–E10），T2 21 个（E11–E32），合计 **32**。
> 其中 P1 cast/convert 直接可达的是 E00–E08 + E11 + E23/E24（10 个）；E09/E10/E12–E22/E25
> 属于 P3 掩码类；E26–E32 属于 P4 访存类。

### a.3 操作数角色 / 零填充 / 结果序（P1 findings:43-48 的缺口）

真实发射不是"op 序列"这么粗：同一 op 的**操作数角色**和**结果选择**由模式决定，必须进 schema。

| 角色 | 语义 | 真实用例（alias:line / 值） |
|---|---|---|
| RO_Src0 / RO_Src1 | 源物理 part；顺序即语义 | vcvt 的 sourcePart（P6:70）；vintlv/vdintlv 的 lhs/rhs（P10:144-147, P10:963-965） |
| RO_Zero | **零填充 seed**：由过程库 `createZeroVector` 生成 | `vintlv(zero, src)`（P10:144-147，golden_bf16_zero:113）；`vdintlv(carrier, zero)`（P10:945-965） |
| RO_Mask | 掩码操作数：all-true 或前缀/动态掩码 | vcvt 的 mask（P6:70, P10:722）；seed mask（P10:322-330） |
| RO_Carrier | 重解释后的 carrier 视图 | `makeVcvtSourceView`（P10:727-742）；`bitcastVReg`（MaskInt:1647-1658） |
| RO_Imm / RO_Mem | 立即数 / 内存 | `arith.constant`（MaskInt:1144）；vsts/vlds 的 mem 操作数（P3:57） |

| 结果序/视图 | 语义 | 真实用例（alias:line） |
|---|---|---|
| RV_Both | 两输出（low, high）都使用 | vdintlv 两结果（P10:963-967 用 high；P10:1628-1633 low+high） |
| RV_Low | 只取 low | `materializeDeinterleaved2ToContiguous`（DataLayoutInt:276-281，`getLow()`） |
| RV_High | 只取 high | BF16 pair narrowing（P10:966-967，`pair.getHigh()`） |
| result ordering = **source-major** | 多源时先列完所有源的第 0 个结果，再列第 1 个 | P10:150-170（注释明确 "source-major"，防转置错位） |
| result ordering = **part-major** | 按 partIndex 外层、chunk 内层收集 | P6:93-104（`emitFactorExtension`）, P6:1404-1414 |

> **结论**：P1 的 `vintlv/vdintlv` 步骤必须是**三元组**（op, operandRole, resultView），
> 外加一个规则级 `resultOrder`；主设计稿 §2.3 的 `conn="src0,src1->dst0,dst1"` 字符串不足以区分
> `vintlv(zero,src)` 与 `vintlv(src,zero)`，也不足以表达只取 low/high。这是 §c 新增字段的依据。

---

## b. 选路事实清单（28 条）

### b.0 归属定义

- **Layer 1 key**：unified→legacy 分派的判据（`VMIUnifiedDispatchRule.guard`，Dispatch.td）。
- **Layer 2 key**：候选 match-key 的一部分，决定规则是否命中（`VMIEmitRule` 的 shape/layout/width/rank）。
- **variant**：命中同一 Layer 2 key，但**运行时选项/属性**不同导致不同 emit 模板（新概念，§c）。
- **guard**：命中后仍须为真的谓词（如 fastmath 轴的三条件），失败则回退到非 fast 分支。
- **procedure 输入**：不进规则键，由解释器/过程库在展开时求值（掩码、地址、dist、结果序）。

### b.1 pass 选项 / 属性事实

| id | 事实 | 判定表达式 | 归属 | 锚点 |
|---|---|---|---|---|
| F00 | fastmath pass 选项 | `enableVmiFastmath`（bool，默认 true） | **variant key** | Passes.td:1341-1345; ptoas.cpp:149-154; ptoas_pipeline.cpp:995 |
| F01 | rounding 属性 | `op->getAttrOfType<StringAttr>("rounding")`；缺省由结果元素类型决定：HiF8→`"A"`，否则 `"R"` | **variant key** + procedure | ConvInt:431-440 |
| F02 | saturate 属性 | `op->getAttrOfType<StringAttr>("saturate")` | **variant key** | P10:1104, P10:1218, P10:1321, P10:1443 |
| F26 | load-safety / stable-gather | `loadSafety`（"policy"/"warn"/"error"）、`enableStableGatherMaskedLoad` | Layer 1/2（**不在第一类**） | Passes.td:1346-1356 |

### b.2 dtype / 宽度 / 布局事实

| id | 事实 | 判定表达式 | 归属 | 锚点 |
|---|---|---|---|---|
| F05 | 源/结果元素类型 | `srcElem.isF32()` / `isBF16()` / `isPTOFloat8Type()` / `isPTOHiFloat8Type()` / `isPTOFloat4PackedType()` / `isPTOBF16x2Type()` | **Layer 2 key**（shape.packedClass / elementBits） | P10:1105-1108, P10:1219-1223, P10:400-407, P10:80-88 |
| F06 | packed 语义类 | `BF16F32 / DenseFP8ToF32 / F4E2M1x2ToBF16x2 / Integer / IntegerToUnsigned / Float` | **Layer 2 key**（shape.packedClass，VMICommon.td:68-75） | CastRules.td（各 rule 的 shape），VMICommon.td:68-75 |
| F07 | 宽度关系 | `srcBits` vs `dstBits`：`<`/==`/`>`；`dstBits==srcBits*2`；`dstBits==srcBits*4` | **Layer 2 key**（srcBits/dstBits + guard） | P6:148-183, P10:859-869 |
| F08 | 布局种类对 | `isContiguous()/isLaneStride()/isDeinterleaved()/isGroupSlots()/isBlockDeinterleaved()` 两侧组合 | **Layer 2 key**（srcLayout/dstLayout） | P10:1312-1317, P10:1333-1346, P10:1469-1476; P6:1247-1250 |
| F09 | lane stride | `fact_lane_stride(vreg)` := 稠密 `layout.getLaneStride()`（1/2/4）；经 `required=(lanes-1)*stride+1` 进入 `physical_arity` | **Layer 2 key** + procedure（`s1_rulebase.physical_arity`） | P10:1336, P10:870-872; P6:1513; VMI.cpp:140-150 |
| F10 | deinterleave factor | `layout.getFactor()`（2/4） | **Layer 2 key** | P10:342-349, P10:1369-1378 |
| F11 | group-slot 形状 | `isGroupSlots()` 且 `num_groups`、`slots∈{1,8}`、slot lane stride | **Layer 2 key**（shape.groupSize/numGroups/slots） | P10:1226-1233, P10:1264-1270 |
| F15 | 单 carrier group-slot / dense 视图 | `getVMICastDenseCarrierView(layout,elem) != null`；`isVMISingleGroupPerPartPacket(layout)`（slots==1） | **guard** + procedure | ConvInt:184-227; P10:289-296 |
| F14 | same-layout BF16 pair | `isBF16SameLayoutCastPair(srcVMIType,resultVMIType,srcLayout,resultLayout)` | **guard**（进入 vdintlv 路） | P10:1105-1110, P10:423-426 |
| F13 | 物理 part 比 | `sourceParts.size()` vs `resultTypes.size()`（1:1 / 2:1 / 1:2 / 1:4 / 4:2） | **Layer 2 key** + mult | P10:95-97, P10:122-126, P10:296, P10:315, P10:881, P10:912-917; P6:148-183 |
| F17 | 结果视图 = packed bf16x2 | `resultIsPackedBF16x2 = isPTOBF16x2Type(resultTypes.front())` → 先 vcvt 成 bf16，再 `vbitcast` 成 bf16x2 | **variant** + procedure | P10:79-90（`buildResultViewPlan`）, P10:462-466 |
| F19 | int signedness（extsi/extui） | `intTy.isSigned()` | **Layer 1 key** | LowerUnified:350-362 |
| F24 | vcvt 方向分类 | `classifyCvtDirection(srcElem,dstElem)` → widen_fp/narrow_fp/fptosi/fptoui/sitofp/widen_int/narrow_int | **Layer 1 key** | LowerUnified:175-198, LowerUnified:319-374 |

### b.3 fastmath 轴（P1 findings:53-57 的核心缺口）

**事实 F03（same-layout BF16 pair narrowing，`P10:1115-1124`）**：

~~~text
useNaNRelaxedFastPath := enableVmiFastmath && rounding=="Z" && saturate=="NOSAT"
if !useNaNRelaxedFastPath:
    lowerSameLayoutBF16PairNarrowingWithVcvt(...)   // vcvt 路
else:
    plan = buildBF16PairNarrowingPlan(...)
    lowerBF16PairNarrowingResults(...)              // vbitcast+vdintlv+vdup 路
~~~

**事实 F04（group-slot BF16 reduce narrowing，`P10:1236-1241`）**：

~~~text
applicable := enableVmiFastmath
           && supportedLogicalShape  (src f32 && dst bf16 && 等元素数 && reduce 元素数合法)
           && supportedLayouts       (两侧 group_slots && num_groups/slots/lane_stride 相容)
           && rounding=="Z" && saturate=="NOSAT"
           && !sourceParts.empty() && !resultTypes.empty()
           && sourceParts.size()==resultTypes.size()
~~~

**两条真实序列（golden_bf16_zero，逐字节可核）**：

| 分支 | 序列 | 证据 |
|---|---|---|
| fastmath=true（收窄 narrowing） | `vbitcast` ×2 → `vdintlv(F32_128_0, F32_128_1)` → `vbitcast` → `vcvt` | golden_bf16_zero:102-106（64 路亦见 :93-98） |
| fastmath=false（STRICT） | `vcvt(EVEN)` ×2 → `vbitcast` → `vdintlv` → `vcvt` | golden_bf16_zero:118-132 |
| 加宽 widening（零填充 seed，不受 fastmath 分流） | `vdup 0.0` → `vintlv(zero, src)` → `vbitcast low` → `vbitcast high` | golden_bf16_zero:111-116 |

> **TD 归属裁定**：F03/F04 不应做成两条不同 Layer 2 key（那会让候选枚举依赖 pass 选项，
> 破坏 Gen A 的静态唯一性），而应做成**同一 key 的两个 variant，由 guard 互斥**（§c.2）。
> 这正好回应主设计稿 §2.7 "guard 自由串需收口"与 §4.2 "assert 模式"的接口。

### b.4 L2 / 掩码 / 结果序事实

| id | 事实 | 判定表达式 | 归属 | 锚点 |
|---|---|---|---|---|
| F16 | 掩码粒度 | b8/b16/b32，由元素存储宽度决定 | **procedure 输入**（可升为 shape.maskGranularity guard） | ConvInt:811-835, ConvInt:837-850; Passes.td:1179-1196 |
| F18 | 掩码 pattern / active lanes | `fact_prefix_mask_pattern(active, lanesPerPart)`：`active>=lanes`→`PAT_ALL`；`active<=0`→`PAT_ALLF`；否则 `PAT_VL{active}`（n∈{1,2,3,4,8,16,32,64,128}） | **procedure 输入**（S1 稠密全活跃 → `PAT_ALL`） | ConvInt:994-1077, ConvInt:22; P10:1284-1288 |
| F18b | 动态前缀掩码 | active_lanes 非常量 → `createRuntimePrefixMask` | **procedure 输入** | ConvInt:996-1013 |
| F12 | 源视图重解释 | `fact_source_view(vreg)` := `packed-bf16x2-bitcast` 当且仅当 `isPTOBF16x2Type`；S1 稠密类型为 `identity`（无折叠） | **procedure 输入**（`s1_rulebase.fact_source_view`） | P10:727-742, P10:650-657 |
| F21 | 结果序 | `fact_result_order(op_class)` := `extf`→`source-major`，否则 `part-major`；落入 `Rule.result_order` | **规则级字段** `result_order` + procedure | P10:150-170; P6:93-104 |
| F22 | 操作数角色 / 结果视图 | `fact_operand_role(kind)`∈{RO_Src0,RO_Src1,RO_Zero,RO_Mask,RO_Carrier,RO_Imm}；`fact_result_view(usesLow,usesHigh)`→RV_Both/RV_Low/RV_High（§a.3） | **step.roles / step.view**（procedure 输入） | P10:144-147（vintlv zero/src）、P10:963-967（getHigh）、DataLayoutInt:276-281（getLow）、MaskInt:1647-1658（bitcastVReg） |
| F20 | vcvt part 选择 | 由宽度关系与布局决定：16→32/32→16 用 `EVEN`/`ODD`；8→32/32→8 用 `P0..P3`；同一 part 逐 chunk | **step.part** | P10:297-298, P10:310-317, P10:859-869, P10:1351, P10:1382; P6:151, P6:163, P6:176, P6:1544 |
| F23 | dist token | 由 lane_stride + 元素类型推出：`UNPK_B{8,16,32}`/`UNPK4`/`PK_B16`/`PK_B32`/`PK_B64`/`PK4_B32`/`1PT_B{8,16,32}`/`BRC_B{8,16,32}`/`X{n}_B{...}` | **procedure 输入** | MaskInt:1290-1444 |
| F27 | phase | 规则生效阶段 P1/P2/P3 | **Layer 2 field** | VMICommon.td:476; CastRules.td 各 rule |

> **计数**：F00–F27 共 **28 条**（含 F03/F04 两个复合轴、F18b 动态子条；**F22 于 S1 扩面时补行**，F09/F12/F18/F21 的判定表达式与归属本次收口）。
> 其中必须新增为 TD 键/variant 的是 **F00/F01/F02/F03/F04/F17**——这是 P1 阻塞的直接修复面。

---

## c. TD schema 扩展

### c.1 与现有 VMIEmitRule / VMIRuleInterpreter 的关系

- **不改**主设计稿 §2 的规则主键（op/shape/srcLayout/dstLayout/srcBits/dstBits/rank/priority/phase）。
- **新增**：
  1. `VMIEmitRule` 增 `variants : list<VMIEmitVariant>`、`optionKeyOrder : string`、
     `resultOrder`、`mask : VMIMaskSpec`（均有默认值，旧规则不变）。
  2. `VMIEmitStep` 增 `role0/role1`（`VMIOperandRole`）、`view`（`VMIResultView`）、
     `dist`、`maskPattern`（默认值，旧 def 不变）。下文 c.3 用类名 `VMIEmissionStep` 表示
     **扩展后的签名**；真正合并时**直接给 `VMIEmitStep` 加字段**，不新建并行类，
     以免 `VMIEmitRule.emit : list<VMIEmitStep>` 与之元素类型冲突。
  3. 新类 `VMIOptionKey`、`VMIEmitVariant`、`VMIMaskSpec`、`VMIOperandRole`、`VMIResultView`、`VMIResultOrder`。
- **VMIRuleInterpreter 的接口不变**（主设计稿 §4.2 `Interp::run(ruleTable[RuleId], state, anchor, procedureLib)`）；
  变更只是 `run` 内部先按 `variants` 的 `optionKeyOrder` 绑定 pass/attr，选出一个 variant 的 emit，
  再走原来的循环/掩码/地址/规范化。**Gen A 静态候选唯一性不受影响**：variant 在规则命中后才选择。

### c.2 option/variant 语义

- `VMIOptionKey.source ∈ {pass, attr, layout, dtype, shape}`。
- `VMIEmitVariant.guardExpr` 是**typed 谓词引用**（主设计稿 F11），本文用字符串示意，
  P1 前替换为 `VMIPredicate` 引用。
- 同一规则的所有 variant 的 `guardExpr` 必须**两两互斥且至少一个为真**（生成器断言）；
  这替代"同一 key 分裂成两条候选规则"。

### c.3 可解析 TableGen 片段（示意；已 tblgen 冒烟）

~~~tablegen
// A0 扩展：发射事实 schema（合并进 VMICommon.td 时去重命名）
class VMIOperandRole<string kind_> { string role = kind_; }
def RO_Src0    : VMIOperandRole<"src0">;
def RO_Src1    : VMIOperandRole<"src1">;
def RO_Zero    : VMIOperandRole<"zero">;    // interp 的 createZeroVector seed
def RO_Mask    : VMIOperandRole<"mask">;
def RO_Imm     : VMIOperandRole<"imm">;
def RO_Carrier : VMIOperandRole<"carrier">;
def RO_Mem     : VMIOperandRole<"mem">;

class VMIResultView<string kind_> { string kind = kind_; }
def RV_Low  : VMIResultView<"low">;
def RV_High : VMIResultView<"high">;
def RV_Both : VMIResultView<"both">;

class VMIResultOrder<string kind_> { string kind = kind_; }
def RO_PartMajor   : VMIResultOrder<"part_major">;
def RO_SourceMajor : VMIResultOrder<"source_major">;

class VMIOptionKey<string name_, list<string> values_, string source_> {
  string name = name_;
  list<string> values = values_;
  string source = source_;                 // pass | attr | layout | dtype | shape
}
def OptFastmath  : VMIOptionKey<"enableVmiFastmath", ["true","false"], "pass">;
def AttrRounding : VMIOptionKey<"rounding", ["R","Z","A","none"], "attr">;
def AttrSaturate : VMIOptionKey<"saturate", ["SAT","NOSAT","none"], "attr">;

class VMIEmissionStep<string op_, dag mult_, bit free_, string cost_,
                      string kind_, VMIOperandRole role0_ = RO_Src0,
                      VMIOperandRole role1_ = RO_Src1,
                      string part_ = "", VMIResultView view_ = RV_Both,
                      VMIResultOrder order_ = RO_PartMajor,
                      string dist_ = "", string maskPattern_ = ""> {
  string op = op_;
  dag mult = mult_;
  bit free = free_;
  string costAttr = cost_;
  string kind = kind_;
  VMIOperandRole role0 = role0_;
  VMIOperandRole role1 = role1_;
  string part = part_;
  VMIResultView view = view_;
  VMIResultOrder resultOrder = order_;
  string dist = dist_;
  string maskPattern = maskPattern_;
}

def ES_VCVT        : VMIEmissionStep<"pto.vcvt", (MPerPart), 0, "CostVcvt",
                                     "cvt", RO_Src0, RO_Mask, "EVEN">;
def ES_VBITCAST    : VMIEmissionStep<"pto.vbitcast", (MOne), 1, "CostVbitcast",
                                     "bitcast">;
def ES_VDUP_ZERO   : VMIEmissionStep<"pto.vdup", (MOne), 0, "CostVdup", "splat",
                                     RO_Imm, RO_Mask>;
def ES_VDINTLV_LOW : VMIEmissionStep<"pto.vdintlv", (MOne), 0, "CostVdintlv",
                                     "interleave", RO_Carrier, RO_Zero, "",
                                     RV_Low>;
def ES_VINTLV_HIGH : VMIEmissionStep<"pto.vintlv", (MOne), 0, "CostVintlv",
                                     "interleave", RO_Zero, RO_Carrier, "",
                                     RV_High>;

class VMIEmitVariant<string id_, list<VMIOptionKey> keys_, string guardExpr_,
                     list<VMIEmissionStep> emit_> {
  string id = id_;
  list<VMIOptionKey> keys = keys_;
  string guardExpr = guardExpr_;
  list<VMIEmissionStep> emit = emit_;
}
// F03：同一 key 的两个 variant，guard 互斥
def V_BF16_NARROW_FAST : VMIEmitVariant<"fastmath_z_nosat",
    [OptFastmath, AttrRounding, AttrSaturate],
    "enableVmiFastmath && rounding==\"Z\" && saturate==\"NOSAT\"",
    [ES_VBITCAST, ES_VDUP_ZERO, ES_VDINTLV_LOW, ES_VBITCAST, ES_VCVT]>;
def V_BF16_NARROW_VCVT : VMIEmitVariant<"strict_or_sat",
    [OptFastmath, AttrRounding, AttrSaturate],
    "!(enableVmiFastmath && rounding==\"Z\" && saturate==\"NOSAT\")",
    [ES_VCVT, ES_VCVT, ES_VBITCAST, ES_VDINTLV_LOW, ES_VCVT]>;

class VMIMaskSpec<string granularity_, string patternFrom_, bit dynamic_> {
  string granularity = granularity_;       // "b8" | "b16" | "b32" | "auto"
  string patternFrom = patternFrom_;       // "activeLanes" | "patAll" | "static"
  bit dynamic = dynamic_;
}
def MSK_PREFIX : VMIMaskSpec<"auto", "activeLanes", 0>;
def MSK_ALL    : VMIMaskSpec<"auto", "patAll", 0>;
~~~

### c.4 规则级扩展示例（与现有 VMIEmitRule 组合）

~~~tablegen
class VMIEmitRuleWithVariants : VMIEmitRule {
  list<VMIEmitVariant> variants = [];
  string optionKeyOrder = "enableVmiFastmath,rounding,saturate";
  VMIResultOrder resultOrder = RO_PartMajor;
  VMIMaskSpec mask = MSK_PREFIX;
  bit zeroFillSeed = 0;                    // 是否用 interp 的 zero vector 作 seed
}
def R_TF_BF16_F32_CC_V2 : VMIEmitRuleWithVariants {
  let op = "pto.vmi.truncf";
  let srcBits = [32];
  let dstBits = [16];
  let variant = "preferred";
  let emit = [];                           // 基线模板；合并后直接写扩展 step
  let variants = [V_BF16_NARROW_FAST, V_BF16_NARROW_VCVT];
}
~~~

> 上述两个片段已用
> `/home/mouliangyu/projects/github.com/vpto-dev/llvm-project-llvm21/build-shared-21/bin/llvm-tblgen -print-records`
> 冒烟：独立片段 EXIT=0（25 个 def 被解析）；与真实骨架组合（`include "VMICommon.td"` +
> 派生 `VMIEmitRuleWithVariants`）EXIT=0，`R_DEMO` 正确继承全部 26 个骨架字段并新增 `variants`。
> **注意**：v1 的字符串 `guardExpr` 只是示意，P1 前必须 typed 化（主设计稿 F11 未收口项）。

### c.5 新增 cost 证据

- 需补 `CostVdup`（`vdup` 不在 §19.178 免费清单，P1 findings:47 称 "priced"，但骨架没有该 costAttr）。
  **[未决]** 其 oneTime 实测值无树内证据，P1.0 需补测量；在此之前按 `base=1` 记。
- 需补 `CostVsel/CostVci/CostPand/CostPnot/CostPor/CostPunpack` 的 free 标记——文档标 [未决]，
  不可在 P1.0 前写死。

---

## d. 共享过程库 API（把主设计稿 §8.2 可执行化）

### d.0 数据 vs 过程分界

- **数据（TD）**：合法性、有序 emit 模板、每步 mult、variant guard、resultOrder、mask spec、
  cost 公式、Layer 1 分派。**过程不复制这些数据**。
- **过程（解释器 + 库）**：绑定 shape/layout/option → 求值 emit/mult → 展开 part/chunk →
  建立掩码/地址 → 规范化 → 物化结果 → 候选回退。过程只读数据。

### d.1 解释器核心（新增 `lib/PTO/Transforms/VMI/VMIRuleInterpreter.{h,cpp}`）

| 函数 | 签名（示意） | 职责 | 现实现对应（alias:line） |
|---|---|---|---|
| `bind` | `FailureOr<VMIBindings> bind(const VMIShapePred&, VMILayoutAttr src, VMILayoutAttr dst, const VMIShapeInfo&, const VMIOptionEnv&)` | 绑定 N/G/F/s/L/K 与 pass/attr 选项 | 主设计稿 §2.4 求值器；P6/P10 各 build*Plan |
| `selectVariant` | `const VMIEmitVariant* selectVariant(const VMIEmitRule&, const VMIBindings&)` | 按 optionKeyOrder 求 guardExpr，选唯一 variant | P10:1115-1124, P10:1236-1241 |
| `guardFails` | `bool guardFails(const VMIGuard&, const VMIBindings&)` | 发射前复断言 | VMICommon.td:415-424 |
| `evalEmit` | `FailureOr<SmallVector<VMIExpandedStep>> evalEmit(ArrayRef<VMIEmissionStep>, const VMIBindings&)` | 展开 part/chunk 循环，绑定 mult，展开 src 视图 | P10:237-257, P6:87-108 |
| `normalize` | `SmallVector<Value> normalize(ArrayRef<Value>, const VMIBindings&)` | 相邻 bitcast 折叠、pack/unpack 消除、CSE、死步骤 | `VMILayoutFold.cpp`（既有） |
| `emitStep` | `FailureOr<Value> emitStep(const VMIExpandedStep&, const VMIBindings&, PatternRewriter&)` | 按 op/part/role 建一条指令 | P6/P10 全部 `create<VcvtOp>` 等 |
| `run` | `LogicalResult run(StringRef ruleId, PatternRewriter&, ConversionState&, Anchor&)` | 总入口（Gen B drive 入口调用） | 主设计稿 §4.2 |

### d.2 掩码过程（对应 `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp`）

| 函数 | 签名 | 职责 | 锚点 |
|---|---|---|---|
| `allTrueMaskForVReg` | `FailureOr<Value> createAllTrueMaskForVReg(Location, VRegType, PatternRewriter&)` | 按元素宽度建 `pset_b8/b16/b32 PAT_ALL` | ConvInt:811-835 |
| `patternMask` | `FailureOr<Value> createPatternMask(Location, MaskType, StringRef, PatternRewriter&)` | 静态 pattern 掩码 | ConvInt:861-881 |
| `prefixMaskForActiveLanes` | `FailureOr<Value> createPrefixMaskForActiveLanes(Location, MaskType, int64_t, PatternRewriter&)` | PAT_ALLF/PAT_ALL/PAT_VL{n} 或动态 | ConvInt:996-1013, ConvInt:1059-1077 |
| `zeroVector` | `FailureOr<Value> createZeroVector(Location, VRegType, PatternRewriter&)` | 零填充 seed（vdup） | MaskInt:1202-1215 |
| `laneRangeMask` | `FailureOr<Value> createLaneRangeMask(Location, MaskType, int64_t, int64_t, PatternRewriter&)` | lane 区间掩码 | MaskInt:1217-1232 |
| `groupSlotIndexVector` | `FailureOr<Value> createGroupSlotIndexVector(Location, VRegType, int64_t groupSize, int64_t baseGroupSlot, PatternRewriter&, int64_t slotLaneStride=1)` | group-slot 索引（vdup+vsel） | MaskInt:1234-1286 |
| `materializeConstantMaskChunk` | `FailureOr<Value> materializeConstantMaskChunk(Location, MaskType, ArrayRef<int8_t>, PatternRewriter&)` | 常量掩码块 | MaskInt:1107-1137 |
| `materializeDynamicGroupMaskChunk` | `FailureOr<Value> materializeDynamicGroupMaskChunk(Location, MaskType, ..., PatternRewriter&)` | 动态 group 掩码（vci/vshrs/vshls/vsub/vmuls/vadds/vcmps/pand） | MaskInt:821-860 |

### d.3 地址与 dist 过程（对应 `MaskInt` + `MemoryInt`）

| 函数 | 签名 | 职责 | 锚点 |
|---|---|---|---|
| `chunkOffset` | `Value createChunkOffset(Location, Value baseOffset, int64_t laneOffset, PatternRewriter&)` | 常量 lane 偏移 → arith.addi | MaskInt:1139-1146 |
| `groupChunkOffset` | `Value createGroupChunkOffset(Location, Value baseOffset, Value rowStride, int64_t group, PatternRewriter&)` | rowStride*group + base | MaskInt:1148-1158 |
| `loadDistToken` | `std::optional<std::string> getDenseLaneStrideLoadDistToken(VMIVRegType)` | `UNPK_B{8,16,32}`/`UNPK4` | MaskInt:1301-1320 |
| `storeDistToken` | `std::optional<std::string> getLaneStrideStoreDistToken(VMILayoutAttr, Type)` | `PK_B16/B32/B64`/`PK4_B32` | MaskInt:1322-1353 |
| `pointStoreDistToken` | `std::optional<std::string> getPointStoreDistToken(Type)` | `1PT_B{8,16,32}` | MaskInt:1426-1434 |
| `broadcastLoadDistToken` | `std::optional<std::string> getScalarBroadcastLoadDistToken(Type)` | `BRC_B{8,16,32}` | MaskInt:1436-1444 |
| `addPtr` | `Value addPtr(Location, Value base, Value offset, PatternRewriter&)` | `pto.addptr` | ConvInt:303; P1:69 |

### d.4 物化 / 重解释 / 规范化过程（对应 `MaskInt` + `DataLayoutInt`）

| 函数 | 签名 | 职责 | 锚点 |
|---|---|---|---|
| `bitcastVReg` | `FailureOr<Value> bitcastVReg(Location, Value, Type, PatternRewriter&)` | 恒等短路 + `vbitcast` | MaskInt:1647-1659 |
| `unpackToNextCarrier` | `FailureOr<Value> unpackToNextCarrier(Location, Value, unsigned sourceBits, int64_t partIndex, PatternRewriter&)` | `vzunpack` | MaskInt:1679-1691 |
| `packToPreviousCarrier` | `FailureOr<Value> packToPreviousCarrier(Location, Value, unsigned resultBits, StringRef part, PatternRewriter&)` | `vpack` | MaskInt:1693-1706 |
| `materializeContiguousToLaneStride` | `FailureOr<SmallVector<Value>> materializeContiguousToLaneStride(Operation*, ValueRange, TypeRange, Type, int64_t laneStride, PatternRewriter&)` | 连续→lane_stride（unpack/vpack/bitcast） | MaskInt:1781-1819 |
| `materializeLaneStrideResultList` | `FailureOr<SmallVector<Value>> materializeLaneStrideResultList(Operation*, ValueRange, TypeRange, unsigned, unsigned, VRegType, int64_t, PatternRewriter&)` | lane_stride 结果物化（vpack+vor） | MaskInt:1937-1956 |
| `materializeDeinterleaved2ToContiguous` | `FailureOr<SmallVector<Value>> materializeDeinterleaved2ToContiguous(Operation*, ValueRange, TypeRange, PatternRewriter&)` | d2→c（vintlv low/high） | DataLayoutInt:241-284 |
| `materializeDeint4ToDeint2` | `FailureOr<std::optional<SmallVector<Value>>> materializeDeint4ToDeint2(Operation*, ValueRange, TypeRange, VMILayoutAttr, VMILayoutAttr, PatternRewriter&)` | d4→d2（vintlv low） | DataLayoutInt:316-345+ |

### d.5 候选选择与回退（Gen A + Planner）

| 函数 | 签名 | 职责 | 锚点 |
|---|---|---|---|
| `enumerateCandidates` | `SmallVector<VMIRuleCandidate> enumerateCandidates(op, anchorLayout, boundShape)` | 规则候选 + NotPriceable 挂起 | 主设计稿 §4.1 |
| `materializeResults` | `void replaceOpWithFlatConvertedValues(PatternRewriter&, Operation*, ValueRange, TypeConverter&)` | 1:N 结果扁平替换（结果序的最终落点） | MaskInt:1561, P10:171/218/254 |
| `fallback` | `LogicalResult fallback(Operation*, ConversionState&)` | 无法物化时回退路径 | 主设计稿 §8.3 |

> **边界裁定**：`build*Plan` 类（P6/P10 里的 `buildPhysicalPlan`/`buildFactorPlan`/`buildNarrowingPlan` 等）
> 是**数据派生**，应被 §d.1 `bind/evalEmit` 吸收；`materialize*` 与 `create*Mask` 是**过程**，保留并参数化。
> 这条分界就是 §f 的工作量来源：规则数据 + 过程参数，不重写 per-op if 链。

---

## e. 影子模式与删除标准

### e.1 三阶段影子流程

| 阶段 | 手写 emitter | 解释器 | 对照物 | 门禁 |
|---|---|---|---|---|
| S0 冻结 | 权威 | **不存在** | P0 冻结 `golden/<RuleId>.pto`（F5） | `--gen-golden` + `--check-anchors` |
| S1 观察（影子） | 仍产出真实 IR | 并行逐规则计算 plan，**不发射**或发射到影子区 | 手写 IR 的 op 三元组 | `--check-drift` |
| S2 驱动 | 删除（scope 内） | 唯一发射者 | golden + 基线逐字节 | `--check-no-handwritten-emit` |

**S1 的 diff 分三级**（由弱到强，逐级成为 CI 门禁）：

1. **L1 步骤签名序列**：`(op, part, role0, role1, view, dist)` 序列逐项相等。
2. **L2 结构等价**：在上述基础上加**结果 Type 列表与顺序**，并要求 `replaceOpWithFlatConvertedValues`
   的输入个数/次序相同。
3. **L3 逐字节 IR**：对 `pto-test-opt ... | mlir-print-op-generic` 的输出做字节 diff；
   免费步骤（vbitcast/pset/addi）也必须出现，防"省了免费步骤"。
   证据锚点：`test/lit/vmi_new/vmi_to_vpto_bf16_pair_zero.pto` 已具备 fastmath true/false 两套 CHECK，
   可作为 L1/L2/L3 的第一批 golden。

### e.2 覆盖率与 CI 门禁

- 沿用主设计稿 §8.4 五指标：`H_op=0 ∧ H_sym=0 ∧ C_fwd=100% ∧ E_equiv=1 ∧ R_td=100%`。
- 新增 **variant 覆盖率**：`VC = |{rule : 所有 variant 都被某 golden 触发}| / |{rule : 有 variants}| = 100%`。
  产出者：`--check-variants`（需扩展 `tools/vmi-rulegen`；本文不实现）。
- 新增 **原文一致性**：golden 中每个 `pset` 的 pattern 串（PAT_ALL vs PAT_VL64）必须与 `VMIMaskSpec`
  派生值一致，防止 golden 只覆盖一种 seed。
- 现有 P1 门禁的失败面（P1-migration-findings.md:22-29）：`--check-no-handwritten-emit --phase P1`
  当前 exit 1（H_op=10）；`lit/vmi_new` 617 discovered / 565 passed / 52 failed。
  A0 不改变这些数字，只给出达到 0 的路径。

### e.3 何时允许删除手写路径

删除某 op 的 per-op 手写发射（主设计稿 §7.5）当且仅当：

1. 该 op 的所有规则在 S1 下 **L3 逐字节 diff 连续 N 次 CI（建议 N=10）为零**；
2. 该 op 的 variant 覆盖率 = 100%，且 fastmath 双分支各有 golden；
3. `C_fwd=100%`（行展开并集覆盖，非 1:1）；
4. migration manifest 里该 op 的 `forbidden_symbols` 已生效，且注册入口改为 `lowerRule_<RuleId>`；
5. 删除与 Gen B drive 切换在**同一 commit**。

反例（明确禁止）：仅为让符号扫描通过而给函数改名、把内联序列搬到另一文件、或把过程库
写成新的 per-op if 链（主设计稿 §8.3）。A0 的 §d 边界就是判据：过程签名必须 op 无关。

---

## f. 分片工作量估计

### f.1 全量账本（skeleton 实测）

`CastRules.td` 实测 **65 条 `def R_*`**（24 条 `phase="P1"`、40 条 `"P2"`、1 条 `"P3"`），
`Dispatch.td` **13 条 `def D_*`**（8 条 P1）。注意主设计稿 §2.8 正文写 "63 条"，
与骨架 65 条不一致——**[未决] 需在 P1.0 前对齐**（很可能是 2 条 `†` 行未计入正文）。

| op 类 | 规则数 | 主要原语 | 关键事实 | 估计人日（规则建模 + 过程接线 + 影子验证） |
|---|---|---|---|---|
| extf | 15 | E00,E01,E02,E03,E04,E07,E08,E11,E23,E24 | F05–F10,F13,F14,F15,F17,F20,F21,F22 | 8–10 |
| truncf | 11 | E00,E01,E02,E04,E05,E07,E08,E11 | F00–F04,F07,F08,F13,F14,F17,F21 | 8–10 |
| extsi/extui | 14（×2 实例） | E00,E01,E05,E06,E07 | F05,F07,F11,F15 | 6–8 |
| trunci | 12 | E00,E01,E02,E05,E07 | F05,F07,F11,F15 | 5–7 |
| fptosi/fptoui | 5（×2） | E00,E01,E02 | F05,F07,F08,F13,F20 | 4–5 |
| sitofp | 3 | E00,E01 | F05,F07,F24 | 3–4 |
| bitcast | 3 | E01 | F05,F07 | 3–4 |
| same-width cast | 2 | E00 | F05,F07 | 2–3 |
| Layer 1 分派 | 13 | — | F19,F24 | 3–4 |
| **合计** | **65 + 13** | 32（含共享） | 28 | **~42–55 人日**（含 P1.0 过程库 8–10 人日） |

> **口径**：人日为**单人**估算，含写规则、接线过程、跑影子/覆盖率；不含修产品行为、
> 不含 group 类 P5。样本量小，标 **[未决] 需 P1.0 复核**。

### f.2 首发子类 S1：稠密 extf/truncf（含 same-layout BF16 pair）

**选它的理由**：它同时命中 P1 findings 的两个根因（`vdup` 缺失 + fastmath 轴），
且不含 group-slot/fp8/fp4 的物化复杂度，是最小可验证切片。

**S1 规则（基线 11 条，扩面后 24 条）**：

- extf 基线：`R_XF_16_32_LS2_C`、`R_XF_16_32_C_D2`、`R_XF_8_16_C_D2`、`R_XF_8_16_LS2_C`、`R_XF_BF16_F32_CC`
- truncf 基线：`R_TF_32_16_C_LS2`、`R_TF_32_16_D2_C`、`R_TF_32_16_D4_D2`、`R_TF_16_8_C_LS2`、`R_TF_16_8_D2_C`、`R_TF_BF16_F32_CC`
- 扩面新增 13 条（均为稠密，逐条锚 handRows + 代码）：同布局 BF16 pair 的非 c 形式
  `R_XF_BF16_F32_{LS2,D2,D4,LS4}_{LS2,D2,D4,LS4}` 与 `R_TF_BF16_F32_{LS2,D2,D4,LS4}_{...}`
  （hand row high:120-127 / legal:142-149、SolverQueries.inc:183、VMILayoutSupportBF16.cpp:22）；
  same-width `R_TF_16_16_CC`（legal:151、P10:744-768）；同布局非 BF16 `c()->c()`
  `R_XF_16_32_CC`、`R_TF_32_16_CC`（probe 口径，P10:307-320 / P10:853-887）；
  deint4 交叉 `R_XF_16_32_D2_D4`、`R_TF_32_16_D4_C`（legal:159 / legal:173）。

**S1 需补齐的原语（9 个）**：E00 vcvt、E01 vbitcast、E02 vor、E03 vintlv、E04 vdintlv、
E08 vdup、E11 pset、E23 arith.constant、E24 arith.addi。

**S1 需补齐的事实（18 条，扩面后含 F22 共 19 条）**：F00、F01、F02、F03（fastmath 轴）、F05、F06（BF16F32）、F07、F08、
F09、F12、F13、F14、F16、F18、F20、F21、F22、F27；本次收口 F09/F12/F18/F21 的判定表达式与归属，F22 补行并实现。

**S1 明确排除**：F04（group-slot reduce）、F10/F15（deinterleaved4 复合、单 carrier gs）、
F17 之外的 fp8/fp4 packed（DenseFP8/F4E2M1x2）、F23（dist 访存）。这些留给 S2/S3。

**S1 在影子模式下预期覆盖的用例比例**：

- 口径：`test/lit/vmi_new` 共 609 个 `.pto`，其中 155 个含 `pto.vmi.extf|truncf|vcvt`（实测）。
- S1 覆盖"稠密非 group-slot 非 fp8/fp4"的 cast 用例。**估计 55–65%**（约 85–100 / 155）；
  余下 35–45% 落在 group-slot（`*_group_slot_*`、`gs`）、deint4、fp8/fp4 测试里。
- **[未决]** 这是估算，不是实测。测量方法（P1.0 落地后执行）：
  对每个含 cast 的 lit 用例，断言其输入是否命中 S1 规则的 shape/layout 键；
  `C_fwd` 用 `--check-coverage --phase S1` 机械产出。**不得**把估计写入验收。

### f.3 建议的 P1.0 顺序（与 P1 findings 呼应）

1. **P1.0a**：落地 `VMIRuleInterpreter.{h,cpp}` + §d 过程库骨架（不接发射，只做 bind/eval/normalize）。
2. **P1.0b**：补 `CostVdup` 与 E09–E22 的 free 标记测量（§c.5 的 [未决]）。
3. **P1.0c**：实现 S1 的 L1 影子 diff（op/part/role/view 序列），跑通 golden_bf16_zero 的 fastmath 双分支。
4. **P1.0d**：S1 达到 L3 逐字节 + variant 覆盖 100% 后，按 §e.3 删除 S1 的手写发射。
5. **S2**：truncf 32→8 / fp8 / fp4 packed / d4 复合；**S3**：group-slot/GS；**S4**：P3 掩码 + P4 访存。

---

## 附录 A. 未决项清单（P1.0 前必须收口）

| # | 未决 | 影响 | 建议 |
|---|---|---|---|
| U1 | 65 vs 63 规则计数差 | 覆盖/phase 统计 | P1.0 前对齐正文与骨架 |
| U2 | `CostVdup`/E09–E22 的 free 与单价无树内证据 | cost_base 正确性 | 补 19.178 式测量；在此之前不写死 |
| U3 | `guardExpr` 仍是字符串 | 可机检性 | 按主设计稿 F11 typed 化 |
| U4 | S1 覆盖率 55–65% 是估计 | 验收 | 用 `--check-coverage --phase S1` 实测后替换 |
| U5 | T3（P5 group 类）原语未枚举 | "穷举"边界 | 明确本文只穷举 T1/T2+P3/P4，P5 另开 |
| U6 | `--check-variants` 尚无实现 | 影子门禁 | P1.0 扩展 `tools/vmi-rulegen` |
| U7 | F16 掩码粒度目前由 pass 预先赋值 | guard 归属 | 确认是否升为 `shape.maskGranularity` guard 或保持 procedure 输入 |

## 附录 B. 与主设计稿 §8.2 的逐项对应

| 主设计稿 §8.2 过程 | 本文落点 |
|---|---|
| 循环骨架 | §d.1 `evalEmit`（P10:237-257, P6:87-108） |
| 掩码建立 | §d.2（ConvInt:811-1077, MaskInt:1107-1286） |
| 地址运算 | §d.3（MaskInt:1139-1158, ConvInt:303） |
| 规范化 | §d.1 `normalize`（VMILayoutFold.cpp） |
| 候选选择与回退 | §d.5（主设计稿 §4.1 `enumerateCandidates`） |
