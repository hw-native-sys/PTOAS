<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 附录 B：形态 II 三条完整样例（cell → 具名 plan + typed 参数）

> 主文：[`readability-experiment.md`](readability-experiment.md)。
> 状态：**原型示意；不落 .td、不编译、不改产品代码**。plan 注册表沿用
> `process/representation-spec.md` §1 的 `VMIPlanDef` / `VMIPlanParamSpec` / `VMIPlanStepCount`。
> C++ 片段是**由现有 emitter 改写的伪码**，用于回答“序列在谁手里”，不是可编译产品代码。
> trace 全部取自 `tools/vmi-rulegen/data/process/emission-inventory.json`（已跟踪）。

## B.0 plan 页必须给什么（本实验的判定线）

形态 II 的 TD 行只有 cell + plan 名 + typed 参数。要回答 Q2/Q3，plan 页至少要给：

1. `params`：名字、类型、值域（否则参数不可校）；
2. `stepCount`：**静态区间或绑定公式**（否则读者与检查器都不知道重数）；
3. `body`：有序构件序列（否则只能读 C++）。

下面每条给“理想 plan 页（含 body+formula）”与“现状 C++ 才是真相”两列，便于对照信息依赖。

---

## B.1 R_TF_32_8_D4_C（truncf 32→8，D<4> → C）

### B.1.1 TD 行（只写 cell 到 plan 名）

~~~tablegen
def R_TF_32_8_D4_C : VMIEmitRule {
  let op = "pto.vmi.truncf";
  let srcBits = [32]; let dstBits = [8];
  let srcLayout = D<4>; let dstLayout = C;
  let rulePackedClass = PC_F32ToDenseFP8;
  let phase = "P2"; let rank = 1;
  let plan = Plan_Cast_PackedFactorNarrow;
  let planParams = [PlanParamIntList<"parts", [0,1,2,3]>,
                    PlanParamStep<"merge", E_Vor>,
                    PlanParamEnum<"resultOrder", "part_major">];
}
~~~

### B.1.2 注册页（理想形态）

~~~text
Plan_Cast_PackedFactorNarrow   layer=named   family=cast
  params: parts:int_list(required), merge:step(required), resultOrder:enum(required)
  stepCount: formula  1 + chunks * (1 + len(parts) + (len(parts)-1))
  body:
    pset(src);
    per chunk (count = resultChunks):
      pset(dst);
      vcvt(part = parts[i]) for i in 0..len(parts);
      merge(params.merge) x (len(parts)-1)
    order: params.resultOrder
~~~

### B.1.3 对应 C++ plan（由 `evalNarrowWithParts` 改写）

~~~cpp
// VMIRuleEmitter.cpp:1972-2059
parts = (resultBits > 0 && resultBits*2 == sourceBits) ? {EVEN,ODD} : {P0,P1,P2,P3};
resultLaneStride = resultLayout.isContiguous() ? resultLayout.getLaneStride() : 1;
sourceFactor = len(parts) / resultLaneStride;
sourceIsPacked = isPTOBF16x2Type(source.getElementType());
pset(src);
for (chunk = 0; chunk < resultCount; ++chunk) {
  pset(result);
  partials = [];
  for (partIndex = 0; partIndex < sourceFactor; ++partIndex) {
    if (sourceIsPacked) partials.push(bitcast(vcvtSource));   // extra step
    partials.push(vcvt(parts[partIndex * resultLaneStride], ...));
  }
  merged = partials.front();
  for (partial : drop_begin(partials)) merged = vor(merged, partial);   // len-1 steps
}
~~~

### B.1.4 与 [VMI-RE] 对照及缺口

| 项 | 值 |
|---|---|
| 实测 | `pset_b32, pset_b8, vcvt P0..P3, vor×3` = 9 |
| 理想 plan 页代入 `chunks=1, len(parts)=4` | 9，一致 |
| 若 plan 页只给名字不给 body/formula | 读者必须打开 B.1.3；且现状声明 `emit` 只有 5 token、`emitCount` 运行时 0 消费者 |
| 结论 | 形态 II 的 TD 行单独**不可**答 Q2；plan 页补足后与形态 I 等价 |

---

## B.2 R_XF_16_32_LS2_C（extf 16→32，LS<2> → C）

### B.2.1 TD 行

~~~tablegen
def R_XF_16_32_LS2_C : VMIEmitRule {
  let op = "pto.vmi.extf";
  let srcBits = [16]; let dstBits = [32];
  let srcLayout = LS<2>; let dstLayout = C;
  let rulePackedClass = PC_Float;
  let shape = ShCastChunk1;
  let variant = "high"; let priority = 90;
  let plan = Plan_Cast_LaneStrideSingleVcvt;
  let planParams = [PlanParamEnum<"part", "EVEN">,
                    PlanParamEnum<"dist", "from_layout">];
}
~~~

### B.2.2 注册页（理想形态）

~~~text
Plan_Cast_LaneStrideSingleVcvt   layer=named   family=cast
  params: part:enum{EVEN,ODD,P0,P1,P2,P3}(required), dist:enum(required)
  stepCount: formula  1 + chunks          // binding-dependent; 实测 2/3/5
  body:
    pset(src);
    per chunk (count = sourceChunks == resultChunks):
      vcvt(part = params.part)
~~~

### B.2.3 对应 C++ plan（由 `evalSingleVcvtPerChunk` 改写）

~~~cpp
// VMIRuleEmitter.cpp:1331-1362（evalLaneStrideSingleVcvt -> part="EVEN"）
if (sourceCount == 0 || sourceCount != resultCount) return failure();
pset(src);
for ((source, result) : zip_equal(sourceParts, resultTypes))
  plan.steps.push(vcvt("EVEN", source, result));
~~~

### B.2.4 与 [VMI-RE] 对照及缺口

| 项 | 值 |
|---|---|
| 实测 | 3 条路径：2 / 3 / 5 步（`pset_b16` + `vcvt EVEN` ×1/2/4） |
| 现状 TD 声明 | `emit = [E_CvtEven]`（1 token），**无 `emitCount`**；运行时 emit 0 消费者 |
| 理想 plan 页代入 `chunks=1/2/4` | 2 / 3 / 5，一致 |
| 关键缺口 | 重数只在 C++ 的 `sourceCount==resultCount` + zip 里；plan 页若不写 `1+chunks`，TD 行与声明都不含重数 |
| 认证 | 权威 311 条无该规则的 REQ；两形态同样缺证据 |

---

## B.3 R_GSLOT_GS（group_slot_load，结构性 call）

### B.3.1 TD 行

~~~tablegen
def R_GSLOT_GS : VMIMemoryRule {
  let op = "group_slot_load";
  let resultLayout = "gs*";
  let guard = "getGroupSlotLoadLayoutFact";
  let cxxProc = PlanProc_Mem_GroupSlotLoad;
  let planParams = [PlanParamIntList<"maxSlots", [1,8]>];
  let planReason =
      "group-slot address/mask materialization depends on numGroups/slots/stride;"
      " beyond the closed plan grammar";
}
~~~

### B.3.2 注册页（结构性 proc，无闭集 body）

~~~text
PlanProc_Mem_GroupSlotLoad   layer=cxx_proc   family=mem
  symbol: lowerGroupSlotLoadParts
  params: maxSlots:int_list {1,8}
  stepCount: 1 (boundary call only; body not traceable)
~~~

### B.3.3 对应 C++ proc（现状真相）

~~~cpp
// VMIToVPTOPatternInternals1.cpp:1231-1253 委托；VMIRuleEmitter.cpp:3426 声明
slots = getGroupSlotLoadSlots(op, source, resultVMIType, resultTypes, numGroups);
if (slots == 8) return lowerGroupSlotLoadSlots8(...);   // per-group address + mask vload
if (slots == 1) return lowerGroupSlotLoadSlots1(...);
// trace boundary (VMIRuleEmitter.cpp:3846-3852): single step {op="call", part=rule->procedure}
~~~

### B.3.4 与 [VMI-RE] 对照及缺口

| 项 | 值 |
|---|---|
| 实测 | `call / GroupSlotLoad` = 1 步，`occurrences=21`，9 个测试 |
| 边界 | 一致（planId/proc 与 trace 的 `call/<proc>` 对齐） |
| 内部序列 | 不可见；靠 proc oracle + 测试，`representation-spec.md` §3 明示 ③ 为边界级 |
| 与形态 I 的关系 | 形态 I 在此退化为 `Escape<GroupSlotLoad>`，语义等价；两形态信息依赖同为 3 |

---

## B.4 反例（形态 II 若不留意的坑）

1. **plan 页与 C++ 双真相**：若 plan 页写了 body 而 C++ 另有实现，两者漂移即重建 `emit` 的旧问题；
   `representation-spec.md` §1.3 的“同一事实不允许两个权威载体”必须适用。
2. **stepCount 写单值**：lane-stride 实测 2/3/5，任何单值声明都会与 trace 冲突；必须公式/区间。
3. **边界步等于证明**：`call/<proc>` 只证明“调了正确过程”，不证明过程内部序列；须配过程测试与 oracle。
