<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 规则发射能力普查（只读）— capability census

> **只读交付**：本普查不改 TD、生成器、工具、数据或产物；仅新增本文件与 data/capability-census.json。
> 每个主张都带锚点（file:line / 声明原文 / structured data）；无法核实的标注为待查。

- 权威树：/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
- 分支 / HEAD：feature/vmi-layout-solver-cost-rework / 2dcf3d539753fd9e86bee04603770772d80a9352（以实际 HEAD 为准）
- 分母口径：VMICastConvertRules.td 有 **144** 个 def R_，其中 **5** 条 executable=0（TD-only），
  可选中（selectable）**139** 条；**61** 条有 emitExpr（与 form-a-declarations.json 逐字相同），
  其中 **25** 条已由 isStepTableDrivenRule 驱动（VMIRuleEmitter.cpp:3305-3330），**36** 条声明齐全但走 evalEmit；
  余下 **78** 条无声明（全部有 evalEmit 分支）。

## 0. 一页速览

- 概念清单 **17** 条（§1）：已支持 8 条（K_match/K_slot/K_share/K_domain/K_part/K_mask_alltrue/K_fold/K_typebranch），
  缺 6 条语法能力 + 2 条半支持（K_seed/K_unpack 语法可写但不可 drive），另有 K_mask_runtime（latent）与 K_escape（cast 0 条）。
- 139 条里 **45** 条其所需概念今天全部支持（25 已驱动 + 20 条只差 trace 证据）；
  **94** 条被阻塞：概念级 blocker 频次 {'K_view': 46, 'K_srcindex': 38, 'K_order': 30, 'K_fanout': 21, 'K_seed': 18, 'K_mask_pattern': 12, 'K_unpack': 5}（集合可重叠）。
- 另有 **7** 条（6 条 no-symbolic-skeleton + 1 条 variant-split）除概念外还需拆 def（form-A-small-class-diagnosis §1.2/§1.6）。
- 边际收益排序（贪心逐步解锁）：K_srcindex > K_view > K_mask_pattern；补全 7 个概念后理论上限 139/139（假设证据齐备）。
- 新类型推演：**f16x2 = 条件成立**（沿用现有 handler 且不需新视图才是纯数据）；**int4 打包 = 不成立**（子字节强制新掩码粒度/part 词表/拆规则）。
- 最终判断 **(a) 缺的是有限几个概念**（7 个，附 7 条拆规则与类型系统管线两处边界），置信度中高。

## 1. 概念清单（taxonomy）

概念从实现与 [VMI-RE] trace 归纳；capability 三档：supported（可写且可 drive）、
grammar_absent（声明语法写不出）、drive_absent（语法可写、解释器不执行）。

| # | id | 概念 | capability | 需要条数 | blocker 条数 | 单概念即可解锁 | 证据锚点 |
|---|---|---|---|---|---|---|---|
| 1 | K_match | 匹配键 / 布局 / 宽度对 / packed class / rank（规则选择） | supported | 139 | 0 | 0 | VMICommon.td:453-520 (VMIEmitRule); VMIRuleEmitter.cpp:1252-1340 (bind -> findS1Rule) |
| 2 | K_slot | 显式结果槽 %out[i] 与加法/Size 槽表达式 | supported | 139 | 0 | 0 | VMIRuleStepInterpreter.cpp:70-92,369-406; VMIRuleEmitStepsEmitter.cpp:1268-1277 (encodeSlotExpr) |
| 3 | K_share | 值共享（let 复用、同一掩码被多次消费） | supported | 139 | 0 | 0 | representation-spec.md §1.1; VMIRuleStepInterpreter.cpp:83-92 (scope/env) |
| 4 | K_domain | 绑定相关迭代域 + 基数（ResultChunks/GSChunks/SourceChunks，单 ForEach） | supported | 139 | 0 | 0 | VMIRuleStepInterpreter.cpp:87-92,348-356; VMIRuleEmitStepsEmitter.cpp:667-700 (checkDomain) |
| 5 | K_part | Vcvt part 选择（EVEN/ODD/P0..P3/{P0,P2}/空） | supported | 100 | 0 | 0 | VMIRuleEmitStepsEmitter.cpp:639-646; VMIRuleEmitter.cpp:3470-3480 (driveSteps Vcvt) |
| 6 | K_mask_alltrue | 全真掩码 Pset(bits) | supported | 73 | 0 | 0 | VMIRuleEmitter.cpp:290-293 (default PAT_ALL),:3453-3469 (drive Pset) |
| 7 | K_fold | Vor 折叠/归并 | supported | 29 | 0 | 0 | VMIRuleEmitter.cpp:330-336 (vmiRuleVorStep); driveSteps Vor 分支 |
| 8 | K_typebranch | 按类型/变体的规则级分支（signedness/NOSAT/fastmath/GS dense-legacy） | supported | 44 | 0 | 0 | VMIRuleEmitter.cpp:1479-1500 (selectVariant); VMICommon.td:404-417 (VMIVariantAxis) |
| 9 | K_mask_pattern | 静态前缀掩码 Pset(pattern=PAT_VL*) | grammar_absent | 12 | 12 | 11 | VMIRuleEmitter.cpp:2286-2311 (PAT_VL1/PAT_VL8),:280-286 (maskPattern 字段); VMIRuleEmitStepsEmitter.cpp:579-581,625-636 (解析器只认 bits); :427-462 (trace 不打印 pattern) |
| 10 | K_mask_runtime | 运行期前缀掩码 pto.plt（activeLanes 越出静态表） | grammar_absent | 0 | 0 | 0 | VMIToVPTOConversionInternals.cpp:22,936-955,1001-1009; VMIRuleEmitStepsEmitter.cpp:592-603 (canonicalTraceOp 无 Plt); VMIRuleEmitter.cpp:3333-3335 |
| 11 | K_view | 中间的 VRegType / 源结果视图重解释（bf16x2<->bf16、signed/unsigned alias、carrier） | grammar_absent | 48 | 46 | 17 | VMIRuleEmitter.cpp:2001-2033 (createRuleVcvtResult),:2097-2140 (vmiRuleNarrowSourceViewType),:3388-3413 (resolveResultType failure) |
| 12 | K_fanout | 多结果 fan-out：Vintlv/Vdintlv 取 low/high | grammar_absent | 21 | 21 | 2 | VMIRuleEmitter.cpp:324-355 (view),:1742-1749,:2358-2362; VMIRuleStepInterpreter.cpp:70-81 (leaf 无 view 字段) |
| 13 | K_srcindex | 源操作数索引表达式/顺序（chunk+resultCount、partIndex*resultCount+chunk、交错源序） | grammar_absent | 38 | 38 | 19 | VMIRuleEmitter.cpp:3420-3442 (refi index==decl->index),:2212-2213,:2573-2577 |
| 14 | K_order | 发射顺序/调度（part-major 跨 loop、source-major） | grammar_absent | 30 | 30 | 11 | VMIRuleEmitter.cpp:1570-1600 (evalEvenOddPartMajor part-major); VMIRuleEmitStepsEmitter.cpp:895-949 (单 ForEach) |
| 15 | K_seed | 常量种子 / zero 角色（Vdup 0 / Vintlv(zero,..)） | drive_absent | 20 | 18 | 0 | VMIRuleEmitter.cpp:268-278 (appendVMIRuleZeroVectorSteps),:1731-1733; VMIRuleEmitter.cpp:3333-3335 (Vdup 不在 drive 叶集); VMIRuleStepInterpreter.cpp:70-81 (无 zero 角色) |
| 16 | K_unpack | 载体解包链 Vzunpack/Vsunpack（增长类型 + part=0 操作数） | drive_absent | 5 | 5 | 5 | VMIRuleEmitter.cpp:350-365 (step 构建),:2798-2840 (dense 链); VMIRuleEmitStepsEmitter.cpp:592-603 (语法识别) vs VMIRuleEmitter.cpp:3333-3335 (不可 drive) |
| 17 | K_escape | 结构性逃逸 / 具名过程 emitFunc（地址、掩码算术、逐 group 物化） | supported | 0 | 0 | 0 | VMICommon.td:459-460 + representation-spec.md §1.6; VMIMemoryRules.td procedure 行; cast 规则 0 条 |

> K_domain/K_match/K_slot/K_share 是每条规则的结构前提（139）；K_mask_runtime 现行语料 0 条命中，
> 但 evalTruncIGroupSlot/evalExtUIGroupSlot/evalExtSIGroupSlot 的 getStaticPrefixPattern
> 在 slots*laneStride 不属于 {1,2,3,4,8,16,32,64,128} 时落到 createRuntimePrefixMask
> （VMIToVPTOConversionInternals.cpp:22,936-955），潜在上限 24 条——待查语料是否触发。

## 2. 逐规则映射

口径：required_concepts = 该规则发射路径所需概念（声明规则按 S4 六族，无声明规则按 evalEmit handler 路径，
是上界）；primary_missing = 当前不可表达/不可驱动的概念（声明规则取 S4 族主缺口，驱动规则为空）。
完整机读版见 data/capability-census.json 的 per_rule。

### 2.1 状态分布

| 状态 | 条数 | 说明 |
|---|---|---|
| driven（已数据驱动） | 25 | isStepTableDrivenRule 白名单，逐字节验证过 |
| declared_not_driven | 36 | 有 emitExpr，因缺概念未进 drive 批 |
| no_decl | 78 | 无声明；原因 no-trace 71 / no-symbolic-skeleton 6 / variant-split 1 |
| td_only（executable=0） | 5 | coverage/solver 记录，非执行行 |

blocker 性质交叉表（blocker_kinds）：

| blocker 组合 | 条数 |
|---|---|
| none | 25 |
| evidence | 20 |
| evidence+vocabulary | 51 |
| vocabulary | 36 |
| structure+vocabulary | 7 |

### 2.2 全部 139 条 selectable 逐条映射

| rule | status | handler | required | primary_missing | scan_reason | split? |
|---|---|---|---|---|---|---|
| R_BC_EQWIDTH | driven | evalBitcast | domain,match,slot | - | - |  |
| R_BC_WIDENING_C | driven | evalBitcast | domain,match,slot | - | - |  |
| R_XI_16_32_LS2_C | driven | evalExtSIDenseLane | domain,match,slot | - | - |  |
| R_XI_8_32_C_D4 | driven | evalExtSIFactor | domain,match,slot | - | - |  |
| R_XU_16_32_LS2_C | driven | evalExtUIDenseLane | domain,match,slot | - | - |  |
| R_XU_8_16_LS2_C | driven | evalExtUIDenseLane | domain,match,slot | - | - |  |
| R_XU_8_32_LS4_C | driven | evalExtUIDenseLane | domain,match,slot | - | - |  |
| R_FPI_16_16_SAMEWIDTH | driven | evalFpToSiSameWidth | domain,match,slot | - | - |  |
| R_FPI_32_32_SAMEWIDTH | driven | evalFpToSiSameWidth | domain,match,slot | - | - |  |
| R_XF_16_32_GS | driven | evalGroupSlotWiden | domain,match,slot | - | - |  |
| R_XF_8_32_GS | driven | evalGroupSlotWiden | domain,match,slot | - | - |  |
| R_FS_16_32_LS2_C | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_FS_16_8_C_LS2 | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_FS_32_16_C_LS2 | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_FS_32_16_GS | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_FU_16_8_C_LS2 | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_TF_32_16_C_LS2 | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_XF_16_32_LS2_C | driven | evalLaneStrideSingleVcvt | domain,match,slot | - | - |  |
| R_TF_32_8_C_LS4 | driven | evalNarrowLaneStrideSingle | domain,match,slot | - | - |  |
| R_XF_8_32_C_D4 | driven | evalPackedWidenFactor | domain,match,slot | - | - |  |
| R_XF_8_32_LS2_D2 | driven | evalPackedWidenFactor | domain,match,slot | - | - |  |
| R_XF_8_32_LS4_C | driven | evalPackedWidenLaneStrideSingle | domain,match,slot | - | - |  |
| R_SF_32_32_SAME | driven | evalSameWidth | domain,match,slot | - | - |  |
| R_TF_16_16_CC | driven | evalSameWidth | domain,match,slot | - | - |  |
| R_TI_16_8_GS_CARRIER | driven | evalTruncIGroupSlot | domain,match,slot | - | - |  |
| R_XF_BF16_F32_GS | declared_not_driven | evalBf16PairWidening | domain,fanout,match,seed,slot,view | fanout | - |  |
| R_XI_16_32_D2_D4 | declared_not_driven | evalExtSIFactor | domain,mask_alltrue,match,order,part,slot | order | - |  |
| R_XI_16_32_GS_DENSE | declared_not_driven | evalExtSIGroupSlot | domain,match,part,slot,unpack | unpack | - |  |
| R_XI_16_32_GS_LEGACY | declared_not_driven | evalExtSIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_XI_8_16_GS | declared_not_driven | evalExtSIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_XI_8_32_GS_DENSE | declared_not_driven | evalExtSIGroupSlot | domain,match,part,slot,unpack | unpack | - |  |
| R_XI_8_32_GS_LEGACY | declared_not_driven | evalExtSIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_XU_16_32_GS_DENSE | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,unpack | unpack | - |  |
| R_XU_16_32_GS_LEGACY_II | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_16_32_GS_LEGACY_IU | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_16_32_GS_LEGACY_UI | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_16_32_GS_LEGACY_UU | declared_not_driven | evalExtUIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_XU_8_16_GS_DENSE | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,unpack | unpack | - |  |
| R_XU_8_16_GS_LEGACY_II | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_16_GS_LEGACY_IU | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_16_GS_LEGACY_UI | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_16_GS_LEGACY_UU | declared_not_driven | evalExtUIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_XU_8_32_GS_DENSE | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,unpack | unpack | - |  |
| R_XU_8_32_GS_LEGACY_II | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_32_GS_LEGACY_IU | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_32_GS_LEGACY_UI | declared_not_driven | evalExtUIGroupSlot | domain,match,part,slot,view | view | - |  |
| R_XU_8_32_GS_LEGACY_UU | declared_not_driven | evalExtUIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_TF_BF16_F32_GS_ELEM | declared_not_driven | evalGroupSlotBf16Reduce, evalGroupSlotTruncElementwise | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_TF_BF16_F32_GS_REDUCE | declared_not_driven | evalGroupSlotBf16Reduce, evalGroupSlotTruncElementwise | domain,fanout,match,seed,slot,view | fanout | - |  |
| R_TF_32_16_GS | declared_not_driven | evalGroupSlotTruncElementwise | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_TF_BF16X2_F4_C_LS4 | declared_not_driven | evalNarrowLaneStrideSingle | domain,match,part,slot,view | view | - |  |
| R_TF_32_8_D2_LS2 | declared_not_driven | evalNarrowWithParts | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | - |  |
| R_TF_32_8_D4_C | declared_not_driven | evalNarrowWithParts | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | - |  |
| R_TF_BF16X2_F4_D2_LS2 | declared_not_driven | evalNarrowWithParts | domain,match,part,slot,view | view | - |  |
| R_TF_BF16X2_F4_D4_C | declared_not_driven | evalNarrowWithParts | domain,match,part,slot,view | view | - |  |
| R_TF_32_16_D2_C | declared_not_driven | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | - |  |
| R_XF_8_32_LS4_C_F4 | declared_not_driven | evalPackedWidenLaneStrideSingle | domain,match,part,slot,view | view | - |  |
| R_TI_32_16_D2_C | declared_not_driven | evalTruncIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | - |  |
| R_TI_32_8_D2_LS2 | declared_not_driven | evalTruncIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | - |  |
| R_TI_16_8_GS_LANE | declared_not_driven | evalTruncIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_TI_32_8_GS | declared_not_driven | evalTruncIGroupSlot | domain,mask_pattern,match,part,slot | mask_pattern | - |  |
| R_TF_BF16_F32_CC | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | variant-split | Y |
| R_TF_BF16_F32_D2LS2_D2LS2 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_D2LS4_D2LS4 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_D2_D2 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_D4LS2_D4LS2 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_D4LS4_D4LS4 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_D4_D4 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_LS2_LS2 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_TF_BF16_F32_LS4_LS4 | no_decl | evalBf16PairNarrowing | domain,fanout,mask_alltrue,match,order,part,seed,slot,srcindex,view | fanout,order,seed,srcindex,view | no-trace |  |
| R_XF_BF16_F32_CC | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-symbolic-skeleton | Y |
| R_XF_BF16_F32_D2LS2_D2LS2 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_D2LS4_D2LS4 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_D2_D2 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_D4LS2_D4LS2 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_D4LS4_D4LS4 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_D4_D4 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_LS2_LS2 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_XF_BF16_F32_LS4_LS4 | no_decl | evalBf16PairWidening | domain,fanout,match,order,seed,slot,view | fanout,order,seed,view | no-trace |  |
| R_TF_32_16_D4_C | no_decl | evalDeinterleaved4ToContiguous | domain,fanout,fold,mask_alltrue,match,order,part,slot,srcindex,view | fanout,order,srcindex,view | no-trace |  |
| R_FS_16_32_C_D2 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_FS_16_32_D2_D4 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_SF_8_16_C_D2 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_SF_8_16_D2_D4 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_SF_8_16_GS | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_SF_8_16_LS2_C | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_XF_16_32_CC | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_XF_16_32_C_D2 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-symbolic-skeleton | Y |
| R_XF_16_32_D2_D4 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_XF_8_16_C_D2 | no_decl | evalEvenOddPartMajor | domain,mask_alltrue,match,order,part,slot | order | no-trace |  |
| R_XI_8_16_LS2_C | no_decl | evalExtSIDenseLane | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XI_8_32_LS4_C | no_decl | evalExtSIDenseLane | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XI_16_32_C_D2 | no_decl | evalExtSIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_XI_8_16_C_D2 | no_decl | evalExtSIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_XI_8_16_D2_D4 | no_decl | evalExtSIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_XI_8_32_LS2_D2 | no_decl | evalExtSIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_XU_16_32_C_D2 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_XU_16_32_D2_D4 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_XU_8_16_C_D2 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_XU_8_16_D2_D4 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_XU_8_32_C_D4 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_XU_8_32_LS2_D2 | no_decl | evalExtUIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_FS_16_16_SAME | no_decl | evalFpToSiSameWidth | domain,mask_alltrue,match,slot | - | no-trace |  |
| R_FS_32_32_SAME | no_decl | evalFpToSiSameWidth | domain,mask_alltrue,match,slot | - | no-trace |  |
| R_TF_32_8_GS | no_decl | evalGroupSlotTruncElementwise | domain,mask_pattern,match,part,slot | mask_pattern | no-trace |  |
| R_FPI_WIDEN_DENSE | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_FS_16_32_GS | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_FS_16_8_GS | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_FU_16_8_GS | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TF_16_8_C_LS2 | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_8_16_LS2_C | no_decl | evalLaneStrideSingleVcvt | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TF_16_8_D4_D2 | no_decl | evalNarrowWithParts | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_TF_32_16_D4_D2 | no_decl | evalNarrowWithParts | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FS_16_8_D2_C | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FS_16_8_D4_D2 | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FS_32_16_D2_C | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FS_32_16_D4_D2 | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FU_16_8_D2_C | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_FU_16_8_D4_D2 | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_TF_16_8_D2_C | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_TF_32_16_CC | no_decl | evalNarrowWithVor | domain,fold,mask_alltrue,match,part,slot,srcindex | srcindex | no-trace |  |
| R_XF_8_32_LS2_D2_F4 | no_decl | evalPackedWidenFactor | domain,mask_alltrue,match,part,slot,view | view | no-symbolic-skeleton | Y |
| R_XF_8_32_LS4_C_ANY | no_decl | evalPackedWidenLaneStrideSingle | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_16_16_C_C | no_decl | evalSameWidth | domain,mask_alltrue,match,slot | - | no-trace |  |
| R_TF_32_16_D2_D2LS2 | no_decl | evalSpineCompositeNarrowing | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TF_32_16_D4_D4LS2 | no_decl | evalSpineCompositeNarrowing | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TF_32_8_D2_D2LS4 | no_decl | evalSpineCompositeNarrowing | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TF_32_8_D4_D4LS4 | no_decl | evalSpineCompositeNarrowing | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_16_32_D2LS2_D2 | no_decl | evalSpineCompositeWidening | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_16_32_D4LS2_D4 | no_decl | evalSpineCompositeWidening | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_8_32_D2LS4_D2 | no_decl | evalSpineCompositeWidening | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_XF_8_32_D4LS4_D4 | no_decl | evalSpineCompositeWidening | domain,mask_alltrue,match,part,slot | - | no-trace |  |
| R_TI_16_8_C_LS2 | no_decl | evalTruncICarrier, evalTruncILaneStride | domain,mask_alltrue,match,part,slot,view | view | no-symbolic-skeleton | Y |
| R_TI_32_16_C_LS2 | no_decl | evalTruncICarrier, evalTruncILaneStride | domain,mask_alltrue,match,part,slot,view | view | no-symbolic-skeleton | Y |
| R_TI_32_8_C_LS4 | no_decl | evalTruncICarrier, evalTruncILaneStride | domain,mask_alltrue,match,part,slot,view | view | no-symbolic-skeleton | Y |
| R_TI_16_8_D2_C | no_decl | evalTruncIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_TI_32_16_D4_D2 | no_decl | evalTruncIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_TI_32_8_D4_C | no_decl | evalTruncIFactor | domain,fold,mask_alltrue,match,part,slot,srcindex,view | srcindex,view | no-trace |  |
| R_TI_32_16_GS | no_decl | evalTruncIGroupSlot | domain,mask_pattern,match,part,slot,view | mask_pattern,view | no-trace |  |

## 3. 分布与边际收益

### 3.1 每个概念的规则覆盖

| 概念 | 被需要（139 分母） | 是 blocker | 单独补齐即解锁 | 覆盖档 |
|---|---|---|---|---|
| K_match | 139 | 0 | 0 | 广覆盖 |
| K_slot | 139 | 0 | 0 | 广覆盖 |
| K_share | 139 | 0 | 0 | 广覆盖 |
| K_domain | 139 | 0 | 0 | 广覆盖 |
| K_part | 100 | 0 | 0 | 广覆盖 |
| K_mask_alltrue | 73 | 0 | 0 | 广覆盖 |
| K_fold | 29 | 0 | 0 | 广覆盖 |
| K_typebranch | 44 | 0 | 0 | 广覆盖 |
| K_mask_pattern | 12 | 12 | 11 | 广覆盖 |
| K_mask_runtime | 0 | 0 | 0 | 长尾 |
| K_view | 48 | 46 | 17 | 广覆盖 |
| K_fanout | 21 | 21 | 2 | 广覆盖 |
| K_srcindex | 38 | 38 | 19 | 广覆盖 |
| K_order | 30 | 30 | 11 | 广覆盖 |
| K_seed | 20 | 18 | 0 | 广覆盖 |
| K_unpack | 5 | 5 | 5 | 中段 |
| K_escape | 0 | 0 | 0 | 长尾 |

### 3.2 blocker 频次（谁挡路）

| 概念 | blocker 条数 | 单独 blocker（该规则只缺它） |
|---|---|---|
| K_view | 46 | 17 |
| K_srcindex | 38 | 19 |
| K_order | 30 | 11 |
| K_fanout | 21 | 2 |
| K_seed | 18 | 0 |
| K_mask_pattern | 12 | 11 |
| K_unpack | 5 | 5 |

**广覆盖（>=10）**：K_view 46、K_srcindex 38、K_order 30、K_fanout 21、K_seed 18、K_mask_pattern 12。
**中段**：K_unpack 5。**长尾（1-2 条）**：在规则粒度上没有 1-2 条的概念；长尾只出现在
requirement/路径粒度——K_mask_runtime 现行 0 条（latent，潜在 24 条）。

### 3.3 边际收益排序（贪心逐步解锁）

贪心顺序按当前剩余 blocker 中单独补齐即可解锁的规则数选下一个概念：

| 步 | 概念 | 本步解锁 | 累计解锁 |
|---|---|---|---|
| 1 | K_srcindex | 19 | 64/139 |
| 2 | K_view | 26 | 90/139 |
| 3 | K_mask_pattern | 12 | 102/139 |
| 4 | K_order | 11 | 113/139 |
| 5 | K_unpack | 5 | 118/139 |
| 6 | K_fanout | 3 | 121/139 |
| 7 | K_seed | 18 | 139/139 |

**按单概念直接解锁（该规则只缺它）前三**：K_srcindex 19、K_view 17、K_order 与 K_mask_pattern 并列 11。
**按贪心逐步增量**：K_srcindex +19、K_view +26、K_seed +18（K_seed 因与其他概念强共现，只有前六个补齐后才显现）、K_mask_pattern +12、K_order +11、K_unpack +5、K_fanout +3。
说明：两种排序都依赖 primary_missing 口径；它们衡量概念补齐的边际，不含 trace 证据与拆规则的成本。

## 4. 新增类型推演

### case_f16x2 — packed pair of f16, 4 bytes, 仿 bf16x2

- R1 IR 类型定义: include/PTO/IR/PTOTypeDefs.td:433-440 (BF16x2Type 旁) + DataLayoutTypeInterface
- R2 存储位宽: lib/PTO/IR/PTOTypeUtils.cpp:129-148 getPTOStorageElemBitWidth -> 32
- R3 谓词: PTOTypeUtils.cpp:43 isPTOBF16x2Type 同形 + isPTOLowPrecisionType:96-100
- R4 packed class 数据: VMIRuleEmitter.cpp:657-711 getVMIRulePackedClass + VMICommon.td:69-86 PC_*
- R5 规则: VMICastConvertRules.td cell + emitExpr（若沿用现有 handler 即纯数据）
- R6 视图特判（若需要）: VMIRuleEmitter.cpp:2001-2033 createRuleVcvtResult / :2103-2111 vmiRuleNarrowSourceViewType 硬编码 BF16x2 -> 新类型需新代码
- R7 掩码粒度/part 映射: VMIRuleEmitter.cpp:246-258 vmiRuleMaskTypeForVReg; 按 32/16/8 可复用
- R8 校验与后端: lib/PTO/IR/VMIInternal.h:78-96; VPTO...EmitterTypeHelpers.cpp:623-731 VcvtElemKind 表

- 落在清单：emission 侧需求落在 K_view/K_part/K_mask_*/K_typebranch；R1-R3/R6-R8 是类型系统管线，不在发射概念清单内
- **结论**：仅当新类型的 cast 对沿用现有 handler 且无需新视图时成立；否则 = 加代码

### case_int4 — packed 2x i4（1 byte）或 i4 元素

- R1' 类型/存储位宽 4 或 8；子字节宽度
- R2' isPsetBits 仅 {8,16,32}（VMIRuleEmitStepsEmitter.cpp:579-581）-> 无 4-bit Pset 粒度
- R3' vmiRuleMaskTypeForVReg 对 4-bit 落 b16 兜底（VMIRuleEmitter.cpp:246-258）-> 错误掩码
- R4' part 选择按 sourceBits==8?P0:EVEN 的硬编码启发（:2090,:2105 等）对 4-bit 失效
- R5' ratio=8 需要新 part 词表（现闭集仅 EVEN/ODD/P0..P3）-> K_part 扩词 + 规则拆分
- R6' packed class + 新规则

- 落在清单：K_part/K_mask_alltrue/K_typebranch 落在清单；但掩码粒度枚举 {8,16,32} 与 part 闭集是清单外的词表常量
- **结论**：不成立：子字节类型强制新掩码粒度、新 part 词表与规则拆分，不是纯数据

**回答 加新类型 = 加数据**：只在类型系统已存在、且该类型的 cast 对沿用现有 handler 与视图时为真。
类型的 IR 定义、存储位宽、谓词、后端 VcvtElemKind 表、以及 emitter 的视图特判都是**代码**（不在发射概念清单里）；
而 cast 的发射形态需求（视图/part/掩码/类型分支）全部落在 §1 清单。因此加新类型 = 类型管线代码 + 规则数据，
而不是纯数据。

## 5. 结论

**(a) 缺的是有限几个概念**（以 139 为分母，blocker 频次为权重）：

| # | 缺的概念 | 性质 | 阻挡规则数 |
|---|---|---|---|
| 1 | K_view 中间值类型/视图 | grammar_absent | 46 |
| 2 | K_srcindex 源索引表达式/顺序 | grammar_absent | 38 |
| 3 | K_order 发射顺序（part-major） | grammar_absent | 30 |
| 4 | K_fanout 多结果 low/high | grammar_absent | 21 |
| 5 | K_seed 常量种子/zero 角色 | drive_absent | 18 |
| 6 | K_mask_pattern 静态前缀掩码 | grammar_absent | 12 |
| 7 | K_unpack 载体解包链 | drive_absent | 5 |

这不是从单点推断：每个数字都是 139 条逐条映射的聚合（§2.2 / JSON per_rule），
且 36 条声明规则的缺口与 S4 六族一一对应（S4-remaining-36-gap-list.md §1-§6）。

**边界（不构成 (b)，但必须计入工作量）：**

- **7 条需拆规则**而非加概念：R_TI_16_8_C_LS2、R_TI_32_16_C_LS2、R_TI_32_8_C_LS4
  （saturate 分派出的 NOSAT/SAT 两骨架，VMIRuleEmitter.cpp:3417-3424）、R_XF_16_32_C_D2
  （part-major，:1570-1600）、R_XF_8_32_LS2_D2_F4（part-major x 可变 sourceCount，:1072-1130）、
  R_XF_BF16_F32_CC（非均匀交错链，:1715-1768）、R_TF_BF16_F32_CC（variant-split）
  ——诊断见 form-A-small-class-diagnosis.md §1.2（7 条全部 (d)：真实表示缺口）与 §1.6。
- **71 条 no-trace** 缺的是树内证据（lit/probe），不是词汇；补概念前必须补 trace 才能逐字节验证。
- **类型系统管线**（IR 定义/位宽/谓词/后端表/视图特判）是代码，add-new-type != add-data。

**未核实（待查）**：

- intermediate VRegType 的规范拼写
- R_TI_*_C_LS2 的 NOSAT/SAT 两骨架在语料命中分布
- R_XF_8_16_LS2_C 等无 trace 规则的绑定分支
- 78 条无声明规则的 per-rule 概念需求按 handler 路径推断（无 trace 证实），是上界。

**置信度**：高——计数、handler 归属、S4 六族带锚点；中——78 条 no-decl 的逐条概念归因（证据门控）。
若拆规则不被接受，则 §5 边界第一条的 7 条会升级为对当前模型（单 ForEach 周期 DAG）的
扩展需求，判断将偏向 (b)。

## 6. 复现（只读）

```bash
cd /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
git rev-parse HEAD   # 2dcf3d539753fd9e86bee04603770772d80a9352
# 计数与逐条映射来自：
#   tools/vmi-rulegen/data/process/{emission-inventory,form-a-scan,form-a-declarations}.json
#   + lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp / VMIRuleStepInterpreter.cpp
#   + tools/pto-tblgen/VMIRuleEmitStepsEmitter.cpp / lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td
python3 /tmp/census/gen.py   # 生成两份产物（脚本只在 /tmp）
```
