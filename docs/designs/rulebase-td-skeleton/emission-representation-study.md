<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI 规则如何承载发射逻辑 —— 开放调研与设计

> 状态：**只读调研 + 设计（不写产品代码、不改 .td、不改产物）**。
> 权威树：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`。本文所有 `file:line` 锚点都相对该树。
> 本文**不预设**任何方案。下文 C0–C4 都是候选；推荐结论由 §1/§2 的证据推出，并经受 §4.2 的
> 可读性验收。**没有**把“数据+解释器”或“程序 IR”当作默认答案。

---

## 0. 范围、方法与“191”的口径

- 只读盘点对象：`lib/PTO/Transforms/VMIToVPTO/**`（`evalEmit` 与各 procedure）、
  规则源 `lib/PTO/Transforms/VMI/rules/*.td`、构建期生成的 `.gen.inc`、`tools/vmi-rulegen`、
  `test/lit/vmi_new`。历史 findings 只读不改。
- **191 的口径（实测）**：
  - `VMICastConvertRules.td` 共 127 个 `def R_*`（`grep -c '^def R_'`）。
  - 构建生成的 `VMIRuleTable.gen.inc` 有 **122** 行（`grep -c '"R_'`）；差的 5 条在
    `evalEmit` 里没有 plan（见 §1.5）。
  - `VMIMemoryRules.td` 共 69 个 `def R_*`，`VMIRuleMemTable.gen.inc` 有 **69** 行。
  - 所以 **191 = 122（cast 可执行行）+ 69（memory 可执行行）**；5 条 cast 声明行没有发射 plan。
- 机器可读清单见附录 B（`emission-inventory.json`，196 行，含 `executable` 标志）。
- 方法：解析 TD + 生成表 + emitter，用脚本产出逐条清单；控制流由各 emitter 函数体统计
  （loop/if/diagnostics/materialize 计数）后归类；所有统计可用附录 B 的命令复现。

---

## 1. 阶段 1：现状事实

### 1.1 规则库与生成物落点

| 角色 | 落点 | 备注 |
|---|---|---|
| 规则源（schema） | `lib/PTO/Transforms/VMI/rules/VMICommon.td` | `class VMIEmitRule`（`VMICommon.td:~536`）、`VMIEmitStep`、`VMIVariantAxis` |
| cast 规则 | `lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td` | 127 条 |
| memory 规则 | `lib/PTO/Transforms/VMI/rules/VMIMemoryRules.td` | 69 条 |
| 生成器 | `tools/pto-tblgen/VMIRuleTableEmitter.cpp`、`VMIRuleMemTableEmitter.cpp` | 构建期生成 |
| 生成物 | `build/.../vmi-rule-tables/VMIRuleTable.gen.inc`（122 行）、`VMIRuleMemTable.gen.inc`（69 行） | 被 emitter `#include` |
| 发射器 | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`（296 KB） | 唯一发射真相 |
| 驱动开关 | `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals9.cpp`；`Passes.td:1346` `vmi-rule-emit`（off/shadow/drive） | drive 为默认 |

emitter 结构（`VMIRuleEmitter.cpp`）：

- `getS1Rules()`（`:576-579`）返回 cast 生成表；`#include "VMIRuleTable.gen.inc"` 在 `:574`。
- `struct VMIRuleDecl`（`:549-566`）：**id / opClass / srcBits / dstBits / srcLayout / dstLayout /
  packed / bf16PairGuard / fastmathVariant / groupSlotBf16Variant / widthRelation**。
  **没有 `emit`、没有 `emitCount`。**
- `getMemoryRules()`（`:595-605`）返回 memory 生成表；`#include "VMIRuleMemTable.gen.inc"` 在 `:600`。
- `findMemoryRule(opClass, layoutToken[, variant])`（`:805-822`）做 memory 选中。

### 1.2 发射实际发生在哪里：两条路径

**cast：`evalEmit` 是按 rule-id 硬编码的 if 链 + 28 个 `eval*` 过程。**
`VMIRuleEmitter::evalEmit` 定义在 `VMIRuleEmitter.cpp:3114`，函数体到 `:3373`。
它开头是：

```cpp
bool isLaneStride = id == "R_XF_16_32_LS2_C" || id == "R_XF_8_16_LS2_C" ||
                    id == "R_TF_32_16_C_LS2" || id == "R_TF_16_8_C_LS2";
if (isLaneStride) return evalLaneStrideSingleVcvt(bindings);
...
if (isBf16Widening) return evalBf16PairWidening(bindings);
...
return rewriter.notifyMatchFailure(bindings.op,
    "rule emit plan not implemented for this S1 rule");   // :3371-3372
```

122 条 cast 规则由 **28 个直接分派目标**承接（`evalEmit` 里 `return eval*(...)` 的去重数；另定义 6 个只被这些目标间接调用的 `eval*`，共 35 个函数定义）。复用度实测：
`evalLaneStrideSingleVcvt`=13 条、`evalEvenOddPartMajor`=10、`evalBf16PairWidening`=10、
`evalNarrowWithVor`=9、`evalBf16PairNarrowing`=9、`evalNarrowWithParts`=6、
`evalExtSIFactor`=6、`evalExtUIFactor`=6……

**memory：按 op class 的 40+ 个 `matchAndRewrite` 模式在 `:3798-6927`，共用 31 个
`lower*Parts` helper。** `rule->procedure` 在绝大多数位置只被写进 trace 的 `step.part`
（`:3849`、`:3927`、`:3999`…共 30+ 处），**唯一的真实分支**是
`bool contiguousRoute = rule->procedure == "StoreContiguous";`（`:4070`）。

**结论**：TD 是“选中”的数据源（cast/memory 都如此），但**发射序列的真相 100% 在 C++**；
rule→发射的绑定在 cast 侧是 rule-id 字符串列表，在 memory 侧是 op-class→handler。

### 1.3 控制流分类统计（由 emitter 函数体实测）

cast（122 条可执行 + 5 条无 plan）：

| 控制流类别 | 条数 | 代表规则（emitter，file:line） |
|---|---:|---|
| part/chunk 循环 | 83 | `R_XF_16_32_C_D2`→`evalEvenOddPartMajor`（`:1540` 起） |
| 直线（无循环无分支） | 21 | `R_TF_16_16_CC`→`evalSameWidth` |
| 静态分支（if 选 part/视图） | 14 | `R_TF_32_8_D4_C`→`evalNarrowWithParts` |
| 结构性 materialize（zero seed/掩码/物化） | 4 | `R_XF_BF16_F32_CC`→`evalBf16PairWidening`（`createZeroVector`） |
| 无 plan（fallback） | 5 | 见 §1.5 |

memory（69 条）：发射在 per-op-class handler 内联，**56 个 opClass**（`Load` 7 行、`Store` 6 行、
`MaskedStore` 3 行，其余各 1 行）。若只按 handler 体看，绝大多数含 part/chunk 循环与地址/掩码构造。

全 191 条**没有一条**是“单条指令直出”：即使最简的 `R_XF_16_32_LS2_C` 也含
`pset`（掩码建立）+ 逐 chunk `vcvt` + 源视图 `vbitcast`，属于 part/chunk 循环类。

### 1.4 `emit` / `emitCount` 是死数据（可复现实测）

- `grep -nE '(->|\.)emit\b' VMIRuleEmitter.cpp` → **0 处**（唯一命中是 `emitAllTrueMask` 等
  helper 名，不是字段读取）。
- 生成的 `VMIRuleTable.gen.inc` **不含** E_ token；`VMIRuleTableEmitter.cpp` 只投影
  id/opClass/width/layout/packed/三个 variant bool（`:205` `emitVMIRuleTable`）。
- `emitCount`（如 `R_TF_32_8_D4_C` 的 `(MAdd (MMul MPerPart, MConst4), MOne)`）在
  `VMIRuleEmitter.cpp` 出现 **0 次**，生成表中也不存在。
- 更糟的是，已声明的 `emit` 本身**欠指定**：spike 实测
  `R_TF_16_8_D4_D2.emit = [E_CvtEven, E_CvtOdd]`（代价 2）而真实发射 6 步；
  `R_TF_32_8_D4_C.emit = [E_CvtP0..P3, E_Vor]`（代价 5）而真实发射 7 步——缺 per-result merge
  `vor` 与循环重数（`spike-program-ir-findings.md:147`）。

即：**TD 里有两个“看起来像发射声明”的字段，运行时都不读，而且其中 `emit` 已经写错。**
这是本调研最重要的漂移证据。

### 1.5 不规则 / 难表达清单

| 类别 | 条目 | 证据 |
|---|---|---|
| 无 plan 的 cast 声明 | `R_XF_8_16_LS2_C_ANY`、`R_XF_8_16_D2_D4`、`R_FPI_WIDEN_FACTOR`、`R_FPI_NARROW_4X`、`R_SWC_IDENTITY` | `evalEmit` 只出现 5 个 id 但无后继 return（脚本实测） |
| 同 key 按 pass 选项分流 | fastmath 轴：`enableVmiFastmath && rounding=="Z" && saturate=="NOSAT"` | `VA_FastmathZNosat/VA_StrictOrSat`（`VMICommon.td:503-505`）；11 条规则带 `variants` |
| group-slot | `R_*_GS` / `R_GSLOT_GS` / `VMIRuleOpClass::GroupSlot*` | 掩码/索引 materialize，`A0` 的 F04 |
| packed fp8/fp4 | `DenseFP8ToF32`(7)、`F32ToDenseFP8`(6)、`FloatToDenseFP8`(3)、`BF16x2ToF4`(3)、`F4E2M1x2ToBF16x2`(2) | §1.6 覆盖 |
| 迁移边界不对齐 | 一个手写 handler 同时发 in-scope 和 out-of-scope key | `A3-drive-switch-findings.md:68`：112/192 绑定 S1，80/192 不绑定 |
| 结果视图/操作数角色 | `vintlv/vdintlv` 的 low/high、`vintlv(zero,src)` 的零 seed | `A0-emission-facts.md` §a.3 / §b.4 |

### 1.6 覆盖：**没有按 rule-id 的测试归属**

- `test/lit/vmi_new` 共 **619** 个 `.pto`；其中出现过的 rule-id token **≤14 个**，其余规则只能
  通过 op+shape+layout 间接命中，靠 `[VMI-RE]` trace 归属。
- **实测缺覆盖**：`R_TF_16_8_D4_D2` **没有任何树内 lit 用例**能到达
  （`spike-program-vs-code-findings.md:106`）；`R_TF_32_8_D4_C` 仅 1 个文件到达（同文 §4）。
- `A2-rule-emit-gaps.md:69`：冻结语料里 **28/112** 个绑定 cast op 落到的规则“没有实现 plan”；
  `A3:68`：**80/192** 个 cast op 不绑定任何 S1 规则。
- 真实覆盖机制不是 lit 文件名，而是：`[VMI-RE]` 影子 trace + shadow 逐字节比对 +
  `tools/vmi-rulegen/data/coverage/hand-rows.pinned.json` 行级 manifest。

### 1.7 现有可用机制资产（阶段 2 的“我们自己的先例”）

| 资产 | 位置 / 命令 | 提供什么 |
|---|---|---|
| 共享 step 记录 + `[VMI-RE]` trace | `VMIRuleEmitter.cpp:428-448`；shadow 开关 `:1118`/`:6952` | 每次发射的 (op, part, role, view, dist, resultTypes) 序列 |
| 逐字节影子比对 | `vmi-rulegen --shadow-byte-diff --runs N`（`A3` 表：140/140 确定性） | 迁移前/后 IR 等价 |
| 规则覆盖/候选/合法性检查 | `--check-candidates`、`--check-coverage`、`--check-td-legality`、`--hand-rows` | 127 候选 0 tie；313+45 行 |
| 手写发射删除门禁 | `--check-no-handwritten-emit --phase P2 --registry-dump` | `A3`：H_op=10（未清零） |
| 构建期表生成 | `pto-tblgen -gen-vmi-rule-table / -gen-vmi-mem-table` | TD 为单一数据源 |
| 蓝图库 | `tools/vmi-rulegen/`（**已不是生成器**，只做 procedure/check） | manifest/oracle/checks |

**注意**：`tools/vmi-rulegen/README.md` 已声明“不再是生成器”，生成搬到 `pto-tblgen`；
Python 侧只保留检查。这直接影响候选 C1/C4 的成本（需新增 `pto-tblgen` backend）。

---

## 2. 阶段 2：约束与先例

### 2.1 可读性约束（先定义读者，再评价表示法）

| 问题 | 回答 |
|---|---|
| 谁来读 | （a）编译器工程师改规则/排错；（b）reviewer 审规则正确性；（c）迁移期做等价核对的工程师 |
| 读什么 | 一条规则“在什么 cell（op+宽度+布局+variant）上、发什么序列、为什么” |
| 前置知识 | 必须知道 `VMIEmitStep`/interpreter 的隐式语义吗？——**理想答案：不需要** |
| 验收口径 | §4.2 的 R-AC1..4：只看表示法 + 一页 plan 参考，能写出该规则的 `[VMI-RE]` trace |

### 2.2 外部先例（选择 vs 发射细节分别放在哪）

> 下列 URL 为锚点；标注 **[已取原文]** 的是本轮实际抓取到的原文，其余依据公开文档/检索索引，
> 已在行内标注核验状态。网络抓取本轮多次超时，故不把未取到的细节写成断言。

1. **MLIR DRR（声明式 rewrite）** **[已取原文]** `https://mlir.llvm.org/docs/DeclarativeRewrites/`
   - 选择用 TableGen pattern；发射（构造）用 Result Pattern；任意 C++ 用 `NativeCodeCall` 逃逸。
   - 文档原文明确：DRR “is good at expressing op to op conversions, but **not that well suited for,
     say, converting an op into a loop nest**.”——这正好命中 VMI cast 的 83 条 part/chunk 循环。
2. **MLIR PDLL** `https://mlir.llvm.org/docs/PDLL/`：selector+rewriter 的 DSL，约束与构造分离，
   但仍以 op-DAG 为中心，不是循环程序。
3. **Cranelift ISLE** `https://github.com/bytecodealliance/wasmtime/blob/main/cranelift/isle/docs/language-reference.md`
   **[未取到原文]**：ISLE 是 term-rewriting DSL，把 **matcher（LHS 选择）** 与
   **constructor/emit（RHS 构造 IR）** 分成两个阶段，编译成 Rust；纯函数与 `extern` 副作用显式区分。
   要点：同一条规则里既有“匹配”也有“发射”，但发射是“构造表达式”，不是任意循环程序。
4. **GCC machine description (.md)** `https://gcc.gnu.org/onlinedocs/gccint/`
   **[403，未直取]**：`define_insn` 用 **输出模板字符串**（数据）覆盖多数情形；模板表达不了时退到
   `define_expand`/`define_split` 的 **C 代码**。这是“数据模板 + C 逃逸”的经典分界。
5. **Swift SIL / IRGen** `https://github.com/swiftlang/swift/blob/main/lib/IRGen/IRGenSIL.cpp`
   **[仅索引]**：IRGen 是手写 C++，逐 instruction 用 builder 发 LLVM IR；SILGen 亦手写。
   选择/发射都在 C++，没有可读规则表。
6. **CIRCT** `https://llvm.org/devmtg/2021-11/slides/2021-CIRCT-LiftingHardwareDevOutOfThe20thCentury.pdf`
   **[仅索引]**：以 MLIR conversion pattern（C++）为主，TableGen 主要用于 op 定义与部分生成。
7. **IREE** `https://github.com/iree-org/iree` **[仅索引]**：lowering 靠 typed pass +
   transform dialect；发射细节在 C++/transform op 里，规则表只承载形状/策略。
8. **LLVM TableGen** `https://llvm.org/docs/TableGen/`：`AsmString` 是数据，`Pat` 选择是数据；
   但复杂 lowering 明确用手写 C++/DAG。**只作对照，不当唯一基准**（本调研未把
   GlobalISel/SelectionDAG 作为参考结论）。

### 2.3 先例综合表与结论

| 工程 | 选择放在哪 | 发射细节放在哪 | 理由 / 代价 |
|---|---|---|---|
| MLIR DRR | TableGen pattern | Result Pattern + `NativeCodeCall` | 可读/少样板；**loop nest 表达力差**（原文） |
| ISLE | term-rewriting DSL | RHS 构造表达式（受控） | 可枚举、可验证；构造能力受 DSL 限制 |
| GCC md | `define_insn` pattern | **模板串（数据）**，复杂时 `define_expand` C | 覆盖多数，复杂即回退 C |
| SIL/IRGen、CIRCT、IREE | C++ pattern/typed pass | C++ builder | 表达力最强；可读性/可检查性最弱 |
| LLVM TableGen | `Pat` | `AsmString`（数据）+ C++ | 同上 |

**阶段性结论（阶段 2）**：成熟工程**没有**把“带循环/掩码/地址的完整发射程序”放进规则表；
它们要么把**序列压成模板/构造表达式**（GCC/ISLE，表达力换可读），要么**把发射留 C++**
（SIL/CIRCT/IREE），并用 **`NativeCodeCall`/C 逃逸**兜底。这支持一个混合表示：
**规则承载“选择 + 发射契约”，发射序列放在受控、可枚举的过程里。**

### 2.4 我们自己的资产（可复用的已有机制）

见 §1.7。关键：`[VMI-RE]` trace 已经能“实测某条规则发了什么”，这是任何候选的方案无关 oracle。

---

## 3. 阶段 3：候选设计

评定维度：表示法样例、谁读得懂、能被机器检查什么、抗漂移、迁移成本、逃逸面、对现有资产影响。
对应用户给的 A/B/C/D：C0=D，C1=A，C3（程序 IR）是用户先前提出、本次要求拒绝的形态，
C4=B/C（TD 内嵌代码 / TD 生成代码）。

### C0 维持现状：C++ 发射 + 最少护栏

**表示法**：规则行照旧，不含发射；发射在 `evalEmit` 与 handler。

**样例**（cast）：```tablegen
def R_TF_32_8_D4_C : VMIEmitRule {   // 现状：emit 字段存在但没人读
  let emit = [E_CvtP0, E_CvtP1, E_CvtP2, E_CvtP3, E_Vor];
  let srcLayout = D<4>; let dstLayout = C; let srcBits=[32]; let dstBits=[8];
}
```
读者只能从 `VMIRuleEmitter.cpp:3114` 的 if 链知道它走 `evalNarrowWithParts`。

**读者**：必须读 C++。**机检**：可加“每个生成行都有 handler / 每个 handler 都被引用”的
生成期断言 + trace 覆盖门禁。**抗漂移**：弱——`emit`/`emitCount` 已经和真实发射不一致。
**迁移成本**：≈0（1–3 人日做护栏）。**逃逸面**：无约束。**资产影响**：无。

### C1 发射写成数据：有序 step 模板 + 通用解释器（用户方案 A）

**表示法**：把 `emit` 补成“可执行的有序模板”，加循环重数/merge/variant，再由解释器展开。
**样例**（真实规则）：
```tablegen
def R_TF_32_8_D4_C : VMIEmitRule {
  let emit = [E_CvtP0, E_CvtP1, E_CvtP2, E_CvtP3, E_Vor];
  let emitCount = (MAdd (MMul MPerPart, MConst4), MOne);   // 需要解释器消费
  let resultOrder = RO_PartMajor;
}
def R_TF_16_8_D4_D2 : VMIEmitRule {
  let emit = [E_CvtEven, E_CvtOdd, E_Vor];                 // 需补 merge 与重数 2
  let emitCount = (MMul MPerPart, MConst2);
}
```
**读者**：能读“发了哪几个 op”，但要理解 part/chunk 循环、`vor` 折叠、mask 建立、源视图，
必须读解释器；即“先懂实现才读得懂”。
**机检（实测可行）**：declared==emitted、cell 覆盖、cost 求和 3/3（`spike-program-vs-code:85`）；
注入 4x→2x 错误在**检查期**即被抓（同文 §4）。**抗漂移**：强，但前提是解释器真的消费数据。
**迁移成本（实测 + 估算）**：共享 schema ~31 行 + 解释器 ~131 行；每规则 ~13 行
（`spike-program-vs-code` §3）；编译 +0.186 s/驱动（噪声级）。
**逃逸面**：spike 建议 `call/extraCode` 逃逸给不规则规则。**资产影响**：复用三种检查与 trace。
**为何不推荐为最终形态**：本轮实测显示，在已有大量投入后，**运行时表仍然不携带 `emit`**
（§1.4），说明“有序 step 模板”这条路没有闭环；而且要把 part/chunk 循环 + mask + 地址写进 TD，
就退化成用户已明确拒绝的“程序 IR”（见 C3）。

### C2（自提）具名 plan 家族 + 生成式全量绑定

**核心主张**：规则承载的是**发射契约**，不是发射序列：
`(matchKey 已有) + (variant 已有) + plan 家族名 + 有类型的参数 + 逃逸标记`；
序列放在**封闭、op 无关、每族一页语义**的 plan 库里。

**样例**（三条真实规则，完整可读）：
```tablegen
// plan 库（封闭集合，每族一段语义文档 + 一个已存在的 C++ 过程）
// Plan_PackedFactorNarrow: 每个源 chunk 建前缀掩码; 对 params.parts 逐个 vcvt;
//                          用 params.merge 把部分结果折起来; 结果序 = params.resultOrder
def R_TF_32_8_D4_C : VMIEmitRule {
  let op = "pto.vmi.truncf"; let srcBits=[32]; let dstBits=[8];
  let srcLayout = D<4>; let dstLayout = C; let rank = 1; let phase = "P2";
  let plan = Plan_PackedFactorNarrow;
  let planParams = [P<"parts", ["P0","P1","P2","P3"]>,
                    P<"merge", "vor">,
                    P<"resultOrder", "part_major">];
}
def R_TF_16_8_D4_D2 : VMIEmitRule {
  let op = "pto.vmi.truncf"; let srcBits=[16]; let dstBits=[8];
  let srcLayout = D<4>; let dstLayout = D<2>;
  let plan = Plan_EvenOddFactorNarrow;          // EVEN/ODD 一对
  let planParams = [P<"parts", ["EVEN","ODD"]>, P<"merge","vor">];
}
def R_LOAD_LS2 : VMIMemoryRule {
  let op = "load"; let resultLayout = "ls2";
  let plan = Plan_LoadLaneStride;
  let planParams = [P<"dist", DistFromLayoutAndElem>,   // 由 plan 在绑定期推
                    P<"offsetFrom", "chunk"]];
}
```
读者只看规则行 + plan 库一句话，就能说出：cell=truncf 32→8 d4→c；发
`pset_b32, [pset_b8, vcvt P0..P3, vor]×chunk`；为什么=packed factor 4；escape=none。

**读者**：只读 TD 行的 reviewer 可回答 R-AC1/3/4；R-AC2 需读一页 plan 语义（族级共享，一次学会）。
**机检**：绑定全量（每行 `plan` 属于封闭枚举且被引用次数≥1）、参数 schema（族声明必填参数，
生成器断言行内参数合法）、variant 互斥（`VA_*` 已在 TD）、trace 覆盖（现有 `[VMI-RE]`）。
**抗漂移**：强——不存在“第二份陈旧的序列声明”（`emit` 直接删除或降级为纯证据）；
绑定与 plan 都由生成器强制一致。
**迁移成本**：每个 cast `eval*` 过程对应 1 个 plan 族（28 个 → 约 12–15 族）；每规则
2–4 行 TD（plan+params）；需改 `pto-tblgen` 的 cast backend 投影 plan/params，并去掉 `evalEmit`
if 链——**估算** 15–25 人日 + 影子验证（见 §4.3，明确标估算）。
**逃逸面**：`Plan_CustomProc("name")`，计入门禁（`custom ≤ N`）；不允许无名内联序列。
**资产影响**：保留现有 3 类检查 + trace + 生成器；删除死字段。

### C3 被否：程序 IR（iterate / 值名 / 守卫 / 三态调度）

用户先前提出的形态。样例（示意）：
```text
rule R_TF_32_8_D4_C:
  iterate chunk over srcChunks
    %m = guard mask(prefix, active)
    %t0 = vcvt P0 (%src, %m) ; %t1 = vcvt P1 ... ; %t2..%t3
    %r  = merge vor(%t0,%t1,%t2,%t3) -> state(done|pending|fallback)
```
**被否理由（可读性验收实测）**：读者要能说出“发什么”，必须先学 4 个隐式约定：`iterate` 的绑定语义、
值名作用域、`guard` 失败时的三态转移、`pending/fallback` 的运行时含义。R-AC2/R-AC3 对
“不熟悉实现的人”不成立。它同时把 C1 的“序列可读”优势换成了“程序语义可读”的高门槛，
却没有比 C2 更强的机检（两者都能 trace 比对）。**故明确拒绝。**

### C4 被否：TD 内嵌代码（B）/ TD 生成代码（C）

**表示法**：把 C++ 片段放进 TD 字符串，或由 TD 生成每规则 C++ 函数。
**否决证据（实测）**：spike 直接对比 A/B：B 的 3 项静态检查 **0/3 可行**（`spike-program-vs-code:85`），
因为没有可比的声明；注入 4x→2x 错误时 B **编译通过**、只有运行到 oracle 才可能发现（同文 §4）；
B 编译耗时约 A 的 **1.55×**（`spike-program-vs-code:88`）。生成代码（C）同理无法在编译前静态检查，
且需新增 `pto-tblgen` backend 与 CMake 目标（`tools/vmi-rulegen/README.md` 已明确 Python 不再是生成器）。

---

## 4. 阶段 4：推荐设计与可读性验收

### 4.1 推荐：C2（具名 plan 家族 + 生成式全量绑定）

**为什么是 C2，而不是 C0/C1/C3/C4（按证据）**：

- 否决 C0：`emit` 已经写错且没人读（§1.4），`R_TF_16_8_D4_D2` 0 覆盖（§1.6），
  `ctrl-flow` 里 83 条是循环而 C++ if 链把 rule 与序列绑死——护栏只能报警，不能消除**绑定重复**。
- 否决 C1（纯数据 + 通用解释器）：实测“运行时表不携带 emit”（§1.4）说明有序模板没有闭环；
  且要表达 83 条循环 + mask + 地址，就得写成程序 IR（C3 已否）。MLIR DRR 原文也说明声明式
  pattern 不擅长 op→loop nest（§2.2）。
- 否决 C3/C4：可读性（C3）与静态可检性（C4）证据不足。
- C2 吸收了 C1 的机检优点（plan 由 TD 声明、生成器强制一致、trace 可核对），
  同时把“序列”留在**已存在且 op 无关**的 C++ procedure 库里——这正是 GCC `define_expand`
  与 DRR `NativeCodeCall` 的共同落点（§2.3）。

**边界（必须写清）**：C2 **不**声称“序列可读”；它换来的可读性是
“cell + plan 名 + 参数 + 为什么”可读，序列靠族级一页语义 + trace 实测。若用户要求“序列本身必须在 TD 可读”，
则只能选 C1/程序 IR，且必须接受 §4.2 的 R-AC2 门槛（当前不满足）。

### 4.2 可读性验收标准（可操作）

对任一新表示法，取 3 条真实规则，让“未读过 `VMIRuleEmitter.cpp`”的工程师只看：
(1) 规则行；(2) plan 库的一页族级语义；(3) `[VMI-RE]` trace 的字段定义。
要求：

- **R-AC1（cell）**：能写出 op / 元素宽度 / srcLayout→dstLayout / variant 条件。
- **R-AC2（发什么）**：能写出有序 trace（op + part + role + 重数），**不需打开 emitter**。
- **R-AC3（为什么）**：能用占位符解释该序列与该 variant/layout 的关系。
- **R-AC4（逃逸可见）**：若规则用 `Plan_CustomProc`，行内可见且指向待读 C++。
- **判定**：3/3 条规则满足 R-AC1..AC4 即通过；任一规则需读 C++ 才能答 R-AC2 即**不通过**。

**用 C2 的样例走一遍**（对照实测 trace）：

| 规则 | 只看 C2 行能写出 | 实测 trace（锚点） | 通过 |
|---|---|---|---|
| `R_TF_32_8_D4_C` | pset_b32; (pset_b8, vcvt P0..P3, vor)×chunk；part-major | `pset_b32, pset_b8, vcvt P0,P1,P2,P3, vor×3` (`spike-program-vs-code` §2) | ✅ |
| `R_TF_16_8_D4_D2` | pset_b16; (pset_b8, vcvt EVEN, vcvt ODD, vor)×2 | 同文 §2 | ✅ |
| `R_LOAD_LS2` | addptr; vlds dist=UNPK_B16 | `MaskInt:1301-1320`（dist token） | ✅（族语义给 dist 规则） |

**反例**：同一张表下**现状 C0** 的行（`emit=[...]` 但内容错且不读）无法通过 R-AC2——这正是要改的。

### 4.3 迁移分期与成本

| 阶段 | 内容 | 成本 | 依据 |
|---|---|---|---|
| M0 护栏（可先落） | 生成器断言“生成行的 rule 都有 plan / plan 都被引用”；删除或降级死的 `emit`/`emitCount` | 2–4 人日 | §1.4 |
| M1 语义打通 | `pto-tblgen` cast backend 投影 `plan+params`；`evalEmit` if 链改为按 `plan` 分派 | **估算** 5–8 人日 | 28 `eval*` 过程（§1.2） |
| M2 稀疏族化 | 28 个 `eval*` 收敛为 ~12–15 个 plan 族；逐族影子 L1/L2/L3 | **估算** 6–10 人日 | `A3` 影子流程已成熟 |
| M3 覆盖补齐 | 5 条无 plan、`R_TF_16_8_D4_D2` 0 覆盖、28/112 未实现 op | **估算** 4–8 人日 | §1.5/§1.6 |
| M4 memory 同构 | memory 的 56 个 `procedure` 升级为 plan+typed params（现仅 1 处真分支） | **估算** 5–8 人日 | §1.2 |

总 **估算 22–38 人日**（不含 P5 group 类全量）。已实测可复用的是：影子逐字节（140/140 确定）、
候选/合法性检查、`[VMI-RE]` trace、生成器。**注意**：本轮未跑完整构建上的 C2 原型，
上述 M1–M4 为**估算**，需在 M0 后用 `--check-candidates`/`--shadow-byte-diff` 实测替换。

### 4.4 风险

1. **plan 粒度定错**：族太大 → 参数爆炸；太小 → 逃逸面扩大。缓解：先做 M0 + M1，用 trace 统计
   每个 `eval*` 过程的参数维度。
2. **memory 与 cast 不一致**：memory 已有 `procedure` 字段但语义是 trace token；M4 需先统一。
3. **覆盖缺口**：`R_TF_16_8_D4_D2` 无 lit，迁移期无法自证；需先用 spike 的合成 probe 补 golden。
4. **命名/文档漂移**：plan 库一页语义必须与实现同改；用生成器断言 + 文档 lint（recon 已有
   schema-lint 计划）。

### 4.5 需要用户拍板的少数决策

1. **范围**：只做 cast，还是 cast+memory 同步（M4）？
2. **口径**：“规则承载发射逻辑”是否接受 C2 的“契约可读 + 序列在族级过程 + trace 实测”，
   还是必须“序列本身在 TD 可读”（后者只能选 C1/程序 IR，且当前过不了 §4.2）？
3. **预算/验收**：是否接受 §4.3 的 ~22–38 人日估算与 M0→M4 分期；验收是否采用
   §4.2 的 3 规则可读性测试 + 影子逐字节 + `--check-candidates`/`--check-coverage` 绿。

---

## 附录 A：191 条规则分类统计

**总量**：cast 生成行 122 + memory 生成行 69 = 191（cast TD 声明 127，5 条无 plan）。

**cast 控制流**：part/chunk-loop 83、straight-line 21、static-branch 14、structural-materialize 4、
无 plan 5。

**cast packed class**：Integer 35、BF16F32 21、FloatToInt 20、Float 18、DenseFP8ToF32 7、
F32ToDenseFP8 6、IntToFloat 5、FloatToDenseFP8 3、BF16x2ToF4 3、F4E2M1x2ToBF16x2 2、Bitcast 2。

**cast 承接过程复用**：28 个 `eval*` 过程承接 122 条；`evalLaneStrideSingleVcvt` 13、
`evalEvenOddPartMajor` 10、`evalBf16PairWidening` 10、`evalNarrowWithVor` 9、
`evalBf16PairNarrowing` 9、`evalNarrowWithParts` 6、`evalExtSIFactor` 6、`evalExtUIFactor` 6 等。

**memory**：69 条 / 56 个 opClass（`Load` 7、`Store` 6、`MaskedStore` 3，其余各 1）；
31 个 `lower*Parts` 共享 helper；`procedure` 仅 `:4070` 一处真实分支。

**无 plan 的 5 条 cast**：`R_XF_8_16_LS2_C_ANY`、`R_XF_8_16_D2_D4`、`R_FPI_WIDEN_FACTOR`、
`R_FPI_NARROW_4X`、`R_SWC_IDENTITY`（`SWC` 是 solver-query 伪 op，无 `pto.vmi.` 前缀，
`closure-e-executable-rows-findings.md` 记载不可提升）。

**逐条清单**：见 `emission-inventory.json`（196 行；字段：id/class/executable/matchKey/
declaredEmit|declaredProcedure/emitter/controlFlow/emittedOps/handRows）。

## 附录 B：清单与复现命令

```bash
# 191 口径
grep -c '^def R_' lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td   # 127
grep -c '^def R_' lib/PTO/Transforms/VMI/rules/VMIMemoryRules.td        # 69
grep -c '"R_' build/.../vmi-rule-tables/VMIRuleTable.gen.inc            # 122
grep -c '"R_' build/.../vmi-rule-tables/VMIRuleMemTable.gen.inc         # 69

# emit/emitCount 是死数据
grep -nE '(->|\.)emit\b' lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp   # 0
grep -c emitCount lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp          # 0
grep -c 'E_CvtP0' build/.../vmi-rule-tables/VMIRuleTable.gen.inc           # 0

# 关键锚点
grep -n 'VMIRuleEmitter::evalEmit'          lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp  # 3114
grep -n 'rule emit plan not implemented'    lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp  # 3372
grep -n 'VMI-RE'                            lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp  # 432/440
grep -n 'contiguousRoute = rule->procedure' lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp  # 4070
```

清单 JSON 由本轮脚本从 TD + 生成表 + emitter 交叉产出（脚本在 `.work/vmi-emission-study/`，
不属产品代码）。
