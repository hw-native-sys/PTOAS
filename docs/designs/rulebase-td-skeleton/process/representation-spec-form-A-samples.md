<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 附录 C：形态 A 三条完整样例（真实 op 数据流）

> 主文：[representation-spec.md](representation-spec.md) §1（语法/domain/视图）与 §2（摘要）。
> 状态：**原型示意；不落 .td、不编译、不改产品代码**。表达式是形态 A 的书写示意；
> cell 字段沿用现有 `VMIEmitRule`/`VMIMemoryRule` 命名。
> **表示法修订（DEC-8）**：过程式发射是记录字段 `emitFunc`（+ `funcReason`），
> 表达式里**不再有 `Escape` 算子**；一条规则 exactly-one-of { `emitExpr`, `emitFunc` }。
> **发射策略（DEC-9，已批准）**：默认必须用 `emitExpr`（数据流 DAG）；`emitFunc` 是**需用户
> 逐名批准的例外**（`decisions.json.approvedEmitFuncs`）；表达不了时**先上报**，禁止静默 fallback；
> 本文 C.3 的 `"GroupSlotLoad"` **尚未获批准**，只作上报/登记示例。
> **词表收敛（DEC-12）与 GS domain 改名（DEC-14），已批准**：删除 `Chunks` domain，`SourceChunks`
> 暂缓（0 使用），GS 循环 domain 先定名 `CarrierParts`（DEC-12）后改名为 **`GSChunks`**（DEC-14，
> 语义与按需状态不变，`CarrierParts` 仅作历史名）；本文原用 `Chunks` 的样例统一改读 `ResultChunks`。
> trace 全部取自 `tools/vmi-rulegen/data/process/emission-inventory.json`（已跟踪）。
> **REQ id 重定基（G0/G1，commit `e46bf796c`）**：本文引用的要求 id 已按 311 条 `requirements.json` 重定基，
> 旧 id（如 `REQ-4909`、`REQ-4852`）**均已失效**；改按规则名 + cell 重新锚定（见 C.1 / C.3）。
> 发射器锚点相对权威树 `.work/upstream-port/workspaces/port-upgrade-recon`，HEAD `ef3ccfb1e`。

## C.0 求值规则（读者只需这一页）

形态 A 的发射折算为 `(有序叶子实例序列, 符号步数 f(domains))`：

- 记录形态：`emitExpr`（声明式 DAG）与 `emitFunc`（过程式）**恰好给一个**。
- 叶子（`Pset`/`Vcvt`/`Vor`/…）= 1 个 trace 步；typed 参数直接抄进对应字段。
- `let` 不产步；被引用的值名表达消费关系。
- `ForEach<dom>`：按 `dom` 大小重复体；大小来自运行期绑定。
- `emitFunc = "<ProcName>"`：1 条边界步 `call/<ProcName>`（本文例 3）；**名字须 ∈ `approvedEmitFuncs`**。
- `stepCount` = 展开后的叶子数（`emitExpr`）或 1（`emitFunc`）；arity/part 集由主文 §3 检查器派生核对。

---

## C.1 `R_TF_32_8_D4_C`（纯 `emitExpr`，窄化：let mask 加 `Vor(Vcvt` 四个`)`）

### C.1.1 记录（形态 A 示意）

```text
def R_TF_32_8_D4_C : VMIEmitRule {
  // ---- cell（规则层，不变）----
  op = "pto.vmi.truncf";  srcBits = [32];  dstBits = [8];
  srcLayout = D<4>;       dstLayout = C;
  rulePackedClass = PC_F32ToDenseFP8;
  phase = "P2";  rank = 1;

  // ---- 形态 A 表达式 ----
  emitExpr =
    let %ms = Pset(bits=32);
    ForEach<ResultChunks, %c> {
      let %mr = Pset(bits=8);
      let %p0 = Vcvt(part=P0, src=%src[%c], mask=%ms);
      let %p1 = Vcvt(part=P1, src=%src[%c], mask=%ms);
      let %p2 = Vcvt(part=P2, src=%src[%c], mask=%ms);
      let %p3 = Vcvt(part=P3, src=%src[%c], mask=%ms);
      let %f0 = Vor(%p0, %p1, mask=%mr);
      let %f1 = Vor(%f0, %p2, mask=%mr);
      let %r  = Vor(%f1, %p3, mask=%mr);
    };
}
```

### C.1.2 求值

`ratio = srcBits/dstBits = 32/8 = 4` ⇒ 源视图 `D<4>` 的 part 集 `{P0,P1,P2,P3}`；
每个 result group：4 个 `Vcvt` + `4-1=3` 个 `Vor`。

```text
steps(b)      = [pset_32] ++ for c in 0..ResultChunks:
                  [pset_8] ++ [vcvt P0, P1, P2, P3] ++ [vor, vor, vor]
stepCount(b)  = 1 + ResultChunks * (1 + 4 + 3) = 1 + 8*ResultChunks
partSet       = {P0,P1,P2,P3} == View(D<4>)
arity         = 3 == |partSet| - 1
```

### C.1.3 与 `[VMI-RE]` 对照

| 项 | 值 |
|---|---|
| 实测路径 | `pto.pset_b32, pto.pset_b8, pto.vcvt P0, P1, P2, P3, pto.vor, pto.vor, pto.vor` |
| 实测步数 | 9（1 条路径，`occurrences=3`） |
| 表达式代入 `ResultChunks=1` | 1 + 8*1 = 9；part 序列与折叠次数一致 |
| 测试 | `test/lit/vmi_new/vmi_layout_rematerialize_relation.pto` |
| 认证 | `RULE:R_TF_32_8_D4_C`（truncf 32→8，`D<4>→C`；当前条目 `REQ-5908`，原 `REQ-4909` 已失效）；`REQ-0167/0168/0172/0174/0176/0178`（该规则当前 6 个 BRANCH，共享签名） |

### C.1.4 表达式**没有**表达的内容（诚实边界）

- `sourceIsPacked == true` 时发射器插入额外 `vbitcast`（`VMIRuleEmitter.cpp:2030-2038`）。
  这是变体分支；形态 A 要求它**成为另一条规则**，本表达式只覆盖非 packed。
- `resultBits*2 == sourceBits` 的 2x 窄化分支（`:1975-1976`，parts=`{EVEN,ODD}`）不在此规则内；
  4x 由本规则的 cell 固定（`:1977-1979`）。若同一条 def 同时命中 2x/4x，必须拆规则。
- `resultLaneStride`（`:1984-1995`）对 `sourceFactor` 的影响：`D<4>→C` 时 result 布局连续、
  laneStride=1，故 `sourceFactor=4`；它是布局派生量，不写进表达式。
- 源下标算术 `sourceIndex = partIndex*resultCount + chunk`（`:2026-2028`）由 executor 派生，
  表达式不写（检查器也不判，见主文 §3.5 第 9 条）。
- `sourceCount == sourceFactor*resultCount`、`failed(mask)` 等 guard 不产生指令，属规则层前置。

---

## C.2 `R_XF_16_32_LS2_C`（纯 `emitExpr`，宽化：`ForEach` chunk 加 `Vcvt part=EVEN`，无 Merge）

### C.2.1 记录（形态 A 示意）

```text
def R_XF_16_32_LS2_C : VMIEmitRule {
  // ---- cell ----
  op = "pto.vmi.extf";  srcBits = [16];  dstBits = [32];
  srcLayout = LS<2>;    dstLayout = C;
  rulePackedClass = PC_Float;  shape = ShCastChunk1;
  variant = "high";  priority = 90;  phase = "P1";  rank = 1;

  // ---- 形态 A 表达式 ----
  emitExpr =
    let %m = Pset(bits=16);
    ForEach<ResultChunks, %c> {
      let %v = Vcvt(part=EVEN, src=%src[%c], mask=%m);
    };
}
```

### C.2.2 求值

宽化视图 `LS<2>`（lane-stride）⇒ 每结果物理 chunk 一个 `EVEN` `Vcvt`，**无 merge**（arity=0）。

```text
steps(b)     = [pset_16] ++ for c in 0..ResultChunks: [vcvt EVEN]
stepCount(b) = 1 + ResultChunks
partSet      = {EVEN}  (per chunk)
arity        = 0
guard        = sourceCount == resultCount          // 不产步
```

### C.2.3 与 `[VMI-RE]` 对照

| 路径 | 实测 | 表达式代入 |
|---|---|---|
| 1 | `pset_b16, vcvt EVEN` = 2（occ 6） | `ResultChunks=1` ⇒ 2 |
| 2 | `pset_b16, vcvt EVEN, vcvt EVEN` = 3（occ 5） | `ResultChunks=2` ⇒ 3 |
| 3 | `pset_b16, vcvt EVEN ×4` = 5（occ 2） | `ResultChunks=4` ⇒ 5 |

```text
结论: 1 + ResultChunks 完全覆盖三条路径；精确值需 binding。
认证: 权威 311 条中该规则无任何 REQ 条目（RULE/BRANCH 均无）。
```

### C.2.4 表达式**没有**表达的内容（诚实边界）

- 为何取 `EVEN`：`evalLaneStrideSingleVcvt` 固定 `part="EVEN"`（`VMIRuleEmitter.cpp:1359-1362`）；
  这是 lane-stride 宽化视图的约定，写在视图闭集里一次。
- `ResultChunks` 的上界不声明；表达式只给 `1+n` 律，实测到 4。
- 8 个 lit 用例的 binding 分布是 trace 事实，不是表达式能推的。
- `sourceCount == resultCount` 是前置 guard（`:1335`），不是发射步骤。

---

## C.3 `R_GSLOT_GS`（纯 `emitFunc = "GroupSlotLoad"` + `funcReason`；**审批状态：待批准**）

### C.3.1 记录（形态 A 示意）

```text
def R_GSLOT_GS : VMIMemoryRule {
  // ---- cell ----
  op = "group_slot_load";  resultLayout = "gs*";
  guard = "getGroupSlotLoadLayoutFact";  variant = "";

  // ---- 过程式发射（无 emitExpr；审批状态：待批准，DEC-9）----
  emitFunc   = "GroupSlotLoad";   // 待批准：当前不在 decisions.json.approvedEmitFuncs
  funcReason = "group-slot address/mask materialization depends on
                numGroups/slots/source_group_stride; outside the closed grammar";
}
```

### C.3.2 求值

```text
steps     = [call / GroupSlotLoad]      // 边界步，过程体不进闭集
stepCount = 1
arity     = n/a                          // 过程式规则不做 part/arity 派生核对
approval  = "待批准"                     // "GroupSlotLoad" ∉ approvedEmitFuncs（DEC-9）
```

### C.3.3 与 `[VMI-RE]` 对照

| 项 | 值 |
|---|---|
| 实测 | `call / GroupSlotLoad`，1 步，`occurrences=21`，9 个测试 |
| 记录 | `emitFunc` 名与边界步一致；过程体不可见 |
| 审批 | `"GroupSlotLoad"` **待用户批准**（不在 `approvedEmitFuncs`）——本文只演示上报/登记，不预设它已获批 |
| 结论 | 只能答到边界；与形态 II 的 `cxxProc` 等价（两形态在此收敛） |
| 认证 | `RULE:R_GSLOT_GS`（`group_slot_load`，`gs*`；当前条目 `REQ-5851`，原 `REQ-4852` 已失效） |

### C.3.4 为什么这里上报申请整条 `emitFunc`

要"说清关系"就必须写出 `slots==8 / slots==1` 分派与逐 `numGroups` 的地址/掩码物化
（`VMIRuleEmitter.cpp:3426-3429`、`VMIToVPTOPatternInternals1.cpp:1231-1253`）；
这既引入分支又变成程序 IR（DEC-7 已否），所以在闭集语法内无法表达，**整条规则**申请登记为
`emitFunc` + `funcReason`（表达式里不再有 `Escape` 算子，DEC-8）。
过程体正确性由过程语义 oracle + 测试覆盖；9 个用例只证明边界。
（9 个用例含 `vmi_to_vpto_gs1_consumer_matrix.pto`，但 trace 不记录 `slots`，
故无法证明 `slots=1`/`slots=8` 两条内部路径都被覆盖。）

**审批状态（DEC-9）**：这属于"表达不了则上报"的情形；按流程须列出规则 id、cell、失败原因、
可选方案与代价交用户裁决。本文的 `"GroupSlotLoad"` **尚未获批准**，`approvedEmitFuncs` 为空，
因此**不得**把它当作已生效的例外。

---

## C.4 汇总

| 规则 | 形态 | 批准状态 | 叶子词汇 | 量化 | stepCount 律 | trace | 独立评审 |
|---|---|---|---|---|---|---|---|
| `R_TF_32_8_D4_C` | `emitExpr` | n/a（默认声明式） | `Pset`×2, `Vcvt`×4, `Vor`×3 | `ForEach<ResultChunks>` | `1 + 8n` | 9 步，一致 | 未执行 |
| `R_XF_16_32_LS2_C` | `emitExpr` | n/a（默认声明式） | `Pset`, `Vcvt` | `ForEach<ResultChunks>` | `1 + n` | 2/3/5，一致 | 未执行 |
| `R_GSLOT_GS` | `emitFunc = "GroupSlotLoad"` | **待批准**（不在 `approvedEmitFuncs`） | — | — | `1` | 1 步，边界一致 | 未执行 |

**注意**：三条样例的**独立可读性评审均未执行**（`DEC-11` open）；`R_XF_16_32_LS2_C` **无 REQ 认证**；
`R_GSLOT_GS` 的 Q2 只能到边界步，且其 `emitFunc` **尚未获用户批准**（`DEC-9`，`approvedEmitFuncs`
为空）。本文不得据此宣布 G3 完成。
