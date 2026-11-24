<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# G3 可读性验收记录——①②③ 三条样例

> 依据：`../representation-spec.md` §5 与
> `../../refactor-process-design.md` §6.3。
> 口径：**cell + 具名构件 + [VMI-RE] 实测可读**（非"序列本身在 TD 可读"）。
> 读者只允许看：表示法规范、plan 一页语义、[VMI-RE] trace 字段定义；**不得打开**
> `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`。

## 1. 读者

| 角色 | 姓名/组 | 前置声明（未读过 emitter） | 日期 | 签名 |
|---|---|---|---|---|
| 读者 1 | 待填 | ☐ | | |
| 读者 2 | 待填 | ☐ | | |
| 读者 3 | 待填 | ☐ | | |

> **本记录仅为模板 + 作者自审**：独立读者验收**尚未执行**。按硬约束，未过此门槛不得宣布 G3 完成。

## 2. 样本与问题

问题：**Q1 cell**；**Q2 发什么**（op + part + role + 重数）；**Q3 为什么**。
三条样例覆盖 ①②③ 各一，均为真实规则且被 requirements.json 认证。

| 规则 | 层 | 认证 REQ | 允许的参考材料 |
|---|---|---|---|
| `R_TF_32_8_D4_C` | ① | REQ-5908, REQ-0167/0168/0172/0174/0176/0178 | 规范 §2 + `Plan_Cast_PackedFactorNarrow` 一页语义 |
| `R_TF_16_16_CC` | ② | REQ-0093, REQ-0096 | 规范 §2 + 闭集原语表 |
| `R_GSLOT_GS` | ③ | REQ-5851 | 规范 §2 + `PlanProc_Mem_GroupSlotLoad` 一页语义 |

> **REQ id 重定基（G0/G1，commit `e46bf796c`）**：上表 id 已按 311 条 `requirements.json` 重定基；
> 原 `REQ-5925` 现指 `R_TI_16_8_C_LS2`、`REQ-5868` 已删除，`REQ-0088/0091` 亦不再认证 `R_TF_16_16_CC`。

## 3. 逐问结果（作者自审）

### 3.1 ① R_TF_32_8_D4_C — 期望答案

- **Q1**：`pto.vmi.truncf`；32→8 bit；`D<4> → C`；`PC_F32ToDenseFP8`；无 variant（单一 plan）。
- **Q2**：`pset_b32; per chunk { pset_b8; vcvt P0; vcvt P1; vcvt P2; vcvt P3; vor ×3 }`；重数 = chunk 数。
- **Q3**：`D<4>` 的 4 个交错 part 各一次窄化 `vcvt`；`merge=vor` 折 3 次成 1 个连续结果；
  `resultOrder=part_major` 定结果序。
- **trace 对照**：`"pset_b32, pset_b8, vcvt P0,P1,P2,P3, vor x3"`（9 步）→ 一致。

| 读者 | Q1 | Q2 | Q3 | 需读 C++？ | 备注 |
|---|---|---|---|---|---|
| 作者自审 | ✅ | ✅ | ✅ | 否 | |
| 读者 1/2/3 | 待填 | 待填 | 待填 | 待填 | |

### 3.2 ② R_TF_16_16_CC — 期望答案

- **Q1**：`pto.vmi.truncf`；16→16 bit；`C → C`；`PC_Float`；无 variant。
- **Q2**：`pset_b16; vcvt`；重数 1。
- **Q3**：同宽同位恒等 cast，无需拆分/合并；全掩码后一次 `vcvt`。
- **trace 对照**：`"pset_b16, vcvt"`（2 步）→ 一致。
- **提升触发**：若另一规则声明同一签名，`--check-plan-promotion` 要求提升为 ①。

| 读者 | Q1 | Q2 | Q3 | 需读 C++？ | 备注 |
|---|---|---|---|---|---|
| 作者自审 | ✅ | ✅ | ✅ | 否 | |
| 读者 1/2/3 | 待填 | 待填 | 待填 | 待填 | |

### 3.3 ③ R_GSLOT_GS — 期望答案

- **Q1**：`group_slot_load`；结果布局 `gs*`；`guard = getGroupSlotLoadLayoutFact`；无 variant。
- **Q2**：单条边界步 `call/GroupSlotLoad`；过程内部（按 numGroups 逐组地址/掩码物化）不在 trace。
- **Q3**：地址算术依赖 `numGroups`/`slots`/`source_group_stride`，闭集语法不可表达 → 结构性 ③ + 理由 + 预算。
- **trace 对照**：`"call / GroupSlotLoad"`（occurrences=21，9 个测试）→ 边界一致。

| 读者 | Q1 | Q2 | Q3 | 需读 C++？ | 备注 |
|---|---|---|---|---|---|
| 作者自审 | ✅ | ⚠️ 仅边界步 | ✅ | 否 | ③ 的既定强度：序列在 C++ plan 库 |
| 读者 1/2/3 | 待填 | 待填 | 待填 | 待填 | |

## 4. 结论

- 作者自审：3 条 × 3 问全部可答且无需读 C++（③ 的 Q2 按既定强度只答到边界步）。
- **独立读者（≥3 名）未执行 → 验收未通过 → G3 未完成。**
- 待办（精确）：
  1. 组织 ≥3 名未读过 `VMIRuleEmitter.cpp` 的工程师，按 §2 的允许材料独立作答；
  2. 在 §3 的三张表填入逐问结果与"是否需读 C++"；
  3. 若任一问答需要读 emitter，记录失败点并回到 `../representation-spec.md` 重设计；
  4. 由用户拍板可读性口径（严格时序 vs cell+构件+trace）。
