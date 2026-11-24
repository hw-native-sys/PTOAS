<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 附录 A：形态 I 三条完整样例（TD 类型化组合表达式）

> 主文：[`readability-experiment.md`](readability-experiment.md)。
> 状态：**原型示意；不落 .td、不编译、不改产品代码**。算子与记录都是“将来要存在”的锚点。
> trace 全部取自 `tools/vmi-rulegen/data/process/emission-inventory.json`（已跟踪）。
>
> **词表注记（DEC-12，已批准）**：本文写于 DEC-12 之前，其中的 `Chunks`/`SourceChunks` domain
> 已被本次词表收敛取代：`Chunks` 删除（读作 `ResultChunks`），`SourceChunks` 暂缓（0 使用）。
> 原文保留为历史记录；以 `decisions.json` 的 `DEC-12-CONVERGENCE` 与 `representation-spec.md` §1.4 为准。

## A.0 共享算子求值规则（读者只需这一页）

求值器把表达式折算为 `(有序步骤, 符号步数)`：

| 算子 | 求值 |
|---|---|
| `MaskSet(w)` | 1 步 `pset_w` |
| `Split(r)` | 产出 `r` 个 part；不产步；`r` 由 cell 的 `srcBits/dstBits` 派生 |
| `Vcvt(part, from, to, role)` | 1 步 `vcvt part`；`part` 取自 `Split` 的第 i 个 |
| `Merge(op, arity)` | `arity` 步 `op`（二元折叠链）；`arity = len(parts)-1` |
| `PerChunk(body, count)` | `count` 次 body；`count` 是绑定（cell 不固定） |
| `ForEachPart(split, body)` | `len(parts)` 次 body |
| `Load/Store(layout, role)` | 1 步 `call/<role>` 或 dist 步；`Escape` 体不进闭集 |
| `Reorder(mode)` | 不产步；约定结果序 |

以下记录用同一 `class VMIComposeRule` 承载；`emitExpr` 是表达式树，不是 `list<VMIEmitStep>`。

---

## A.1 R_TF_32_8_D4_C（truncf 32→8，D<4> → C）

### A.1.1 记录

~~~tablegen
// 形态 I 原型；cell 字段沿用现有 VMIEmitRule 命名
def R_TF_32_8_D4_C : VMIEmitRule {
  let op = "pto.vmi.truncf";
  let srcBits = [32]; let dstBits = [8];
  let srcLayout = D<4>; let dstLayout = C;
  let rulePackedClass = PC_F32ToDenseFP8;
  let phase = "P2"; let rank = 1;

  // 关系全在表达式：分支/变体不进表达式
  let emitExpr =
    Seq<
      MaskSet<32>,                                   // prologue mask
      PerChunk<count = ResultChunks>(
        Seq<
          MaskSet<8>,                                // per-result mask
          ForEachPart<
            Split<factor = Ratio<srcBits, dstBits>>, // 32/8 = 4 -> P0..P3
            Vcvt<part = Part, from = SrcBits, to = DstBits, role = Narrow>>,
          Merge<op = Vor, arity = PartsMinusOne>,    // 3
          Reorder<mode = PartMajor>>>;
}
~~~

### A.1.2 求值

`Ratio(32,8) = 4` ⇒ `parts = {P0,P1,P2,P3}`；`PartsMinusOne = 3`。

~~~text
steps(binding) = [pset_32]
                 ++ for chunk in 0..ResultChunks:
                      [pset_8] ++ [vcvt P0, vcvt P1, vcvt P2, vcvt P3] ++ [vor, vor, vor]
stepCount(binding) = 1 + ResultChunks * (1 + 4 + 3) = 1 + 8*ResultChunks
~~~

### A.1.3 与 [VMI-RE] 对照

| 项 | 值 |
|---|---|
| 实测路径 | `pset_b32, pset_b8, vcvt P0, vcvt P1, vcvt P2, vcvt P3, vor, vor, vor` |
| 实测步数 | 9（1 条路径，`occurrences=3`） |
| 表达式代入 `ResultChunks=1` | 9；part 序列与折叠次数一致 |
| 结论 | 形状与符号计数一致；精确 9 需 binding `ResultChunks=1` |

### A.1.4 表达式**没有**表达的内容（诚实边界）

- 共享 handler 的 `resultBits*2==sourceBits`（2x 分支）被 `Ratio` 吸收，但若同一 rule 在不同 binding 下真的是 2x，
  表达式无法表达——它假设 rule 的 cell 固定了 ratio。
- `sourceIsPacked` ⇒ 额外 `vbitcast` 步骤（`VMIRuleEmitter.cpp:2030-2038`）不在表达式内。
- `resultLaneStride` 对 `sourceFactor` 的影响（`:1984-1995`）不在表达式内。
- `Order(PartMajor)` 是约定名，其展开序（P0..P3 后 3 个 vor）由算子页固定。

---

## A.2 R_XF_16_32_LS2_C（extf 16→32，LS<2> → C）

### A.2.1 记录

~~~tablegen
def R_XF_16_32_LS2_C : VMIEmitRule {
  let op = "pto.vmi.extf";
  let srcBits = [16]; let dstBits = [32];
  let srcLayout = LS<2>; let dstLayout = C;
  let rulePackedClass = PC_Float;
  let shape = ShCastChunk1;
  let variant = "high"; let priority = 90;

  let emitExpr =
    Seq<
      MaskSet<16>,
      PerChunk<count = SourceChunks>(
        Vcvt<part = Even, from = 16, to = 32, role = Widen, laneStride = 2>>;
}
~~~

### A.2.2 求值

~~~text
steps(binding) = [pset_16] ++ for chunk in 0..SourceChunks: [vcvt EVEN]
stepCount(binding) = 1 + SourceChunks
~~~

### A.2.3 与 [VMI-RE] 对照

| 路径 | 实测 | 表达式代入 |
|---|---|---|
| 1 | `pset_b16, vcvt EVEN` = 2（occ 6） | `SourceChunks=1` ⇒ 2 |
| 2 | `pset_b16, vcvt EVEN, vcvt EVEN` = 3（occ 5） | `SourceChunks=2` ⇒ 3 |
| 3 | `pset_b16, vcvt EVEN ×4` = 5（occ 2） | `SourceChunks=4` ⇒ 5 |

| 项 | 值 |
|---|---|
| 结论 | `1 + SourceChunks` 完全覆盖三条路径；精确值需 binding |
| 认证 | 权威 311 条 `requirements.json` 中该规则**无任何 REQ 条目** |

### A.2.4 表达式**没有**表达的内容

- 为何取 `EVEN`：这是 lane-stride 宽化的算子签名约定（`laneStride=2` + `part=Even`），写入算子页一次；
  当前实现注释在 `VMIRuleEmitter.cpp:1328-1330/1358`。
- `SourceChunks` 的上界（实测到 4）规则不声明；表达式只给 `1+n` 律。
- 8 个 lit 用例的绑定分布是 trace 事实，不是表达式能推的。

---

## A.3 R_GSLOT_GS（group_slot_load，结构性 call）

### A.3.1 记录

~~~tablegen
def R_GSLOT_GS : VMIComposeRule {
  let op = "group_slot_load";
  let resultLayout = "gs*";
  let guard = "getGroupSlotLoadLayoutFact";

  // 不含分支与变体的硬约束下，唯一可写的是不透明结构算子
  let emitExpr =
    Op<Load, role = Structural,
       signature = Load<layout = GroupSlots, slots = OneOrEight,
                         groups = NumGroups, sourceGroupStride = FromOperand>,
       body = Escape<GroupSlotLoad>>;
}
~~~

### A.3.2 求值

~~~text
steps = [call / GroupSlotLoad]      // 边界步，body 不进闭集
stepCount = 1
~~~

### A.3.3 与 [VMI-RE] 对照

| 项 | 值 |
|---|---|
| 实测 | `call / GroupSlotLoad`，1 步，`occurrences=21`，9 个测试 |
| 表达式 | 边界步一致；body 不可见 |
| 结论 | 只能答到边界；与形态 II 的 `cxxProc` 等价（两形态收敛） |

### A.3.4 为什么这里 I 退化

要“说清关系”就必须写出 `slots==8 / slots==1` 分派与逐 `numGroups` 的地址/掩码物化
（`VMIRuleEmitter.cpp:3426-3429`、`VMIToVPTOPatternInternals1.cpp:1231-1253`），
这既引入分支又变成程序 IR（前轮已否），所以只剩 `Escape` 一条路；`Escape` 即 `cxxProc`。
