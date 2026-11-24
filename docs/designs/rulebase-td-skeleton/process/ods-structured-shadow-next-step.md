<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# ODS 结构化 DAG 影子验证：阶段记录

## 本阶段结论

路径 A 已足够开始实现，但第一步仍应是影子校验。`pto-tblgen` 在同一个
`RecordKeeper` 中直接读取 MLIR ODS `Operator`/`TypeDef` 记录，因此不需要解析
mlir-tblgen 的 C++ 中间产物，也不需要为每个 PTO op 手写 C++ 映射。

ODS 可直接提供 operation mnemonic、operand/result/attribute 名称及约束；这些信息
可用于生成 schema、检查 DAG 节点并构造通用 `OperationState`。ODS 不提供 VMI
布局语义、ValueRef 的绑定规则、结果物理类型推导、循环/slot 展开、mask 物化或
发射顺序。因此“通用 executor”仍是必需的，但它按 schema 和数据驱动，不能按
`Vcvt`/`Vor`/`Pset` 写逐 op `if`/`switch`。

## 真实 ODS 嵌套图验证

scratch 文件：`/tmp/ptoas-dag-probe/valueref-mult.td`。它只 include 真实
`PTO/IR/PTOOps.td` 和 `VMICommon.td`，定义一个临时 `StructuredRule`，其主体是：

```tablegen
(PTO_VorOp
  (PTO_VcvtOp "%src0":$input,
    (PTO_PsetB16Op "PAT_ALL":$pattern, "%mask":$result):$mask,
    "EVEN":$part, "%tmp0":$result):$lhs,
  (PTO_VcvtOp "%src1":$input, "%mask":$mask,
    "ODD":$part, "%tmp1":$result):$rhs,
  "%mask":$mask, "%out":$result)
```

实际命令（已在工作树构建的 `pto-tblgen` 上重跑）：

```bash
BIN=.work/build-recon/tools/pto-tblgen/pto-tblgen
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
"$BIN" -gen-structured-dag-shadow \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I "$LLVM/mlir/include" -I "$LLVM/build-shared/include" \
  /tmp/ptoas-dag-probe/valueref-mult.td \
  -o /tmp/ptoas-dag-probe/valueref-mult-rerun.out
```

退出码为 `0`。输出确认：`pto.vor` 嵌套两个 `pto.vcvt`；第一个节点嵌套
`pto.pset_b16`；两个 `vcvt` 共享字符串 ValueRef `%mask`；图外输入为 `%src0`
和 `%src1`；multiplicity `(MMul MPerPart, MConst2)` 被读取为
`MMul(def:MPerPart, def:MConst2)`。将 `$part` 改成不存在的名称时，shadow
backend 退出码为 `1` 并报告该名称不属于 ODS op，证明校验不是文本回显。

另一个 scratch `/tmp/ptoas-dag-probe/ratio-shadow.td` 定义了相同的 `vcvt` 图，
分别使用 `(MMul MPerPart, MConst2)` 和 `(MMul MPerPart, MConst4)`；命令同上，
退出码均为 `0`，输出分别保留 `EVEN` 与 `P0`。这只证明 ratio 是可读取的声明，
不会凭空生成 2/4 个 Operation；实际实例数和 slot 必须由 lowering 阶段的统一
executor 计算。

## 对动态 vreg 展开的限制

`MPerPart`/`MPerChunk` 只描述展开轴，不能单独给出物理槽。现有
`VMIToVPTOTypeConverter::convertType`（`lib/PTO/Transforms/VMIToVPTO/
VMIToVPTOConversionInternals.cpp`）已经在 **lowering 编译期** 调用
`getVMIPhysicalArity`（`lib/PTO/IR/VMI/VMI.cpp:122`），并把一个逻辑 VMI
类型转换为 `SmallVector<Type>`；`OneToNPatternRewriter`/adaptor 随后携带
对应的 `OneToNTypeMapping` 和 `ValueRange`。新 executor 应复用这套映射，
不再重新计算 arity，也不存在设备运行时的 arity 计算。

仍需区分两件事：OneToN 映射给出一个逻辑值对应的物理 SSA 值数量；规则里的
`MPerPart`/`MPerChunk` 决定每个物理 part/chunk 要实例化多少个 ODS operation。
后者需要通用的编译期 slot/part 索引展开器。ODS 的 `PTO_VectorType` 约束不会
产生具体 `VRegType(elementCount, elementType)`；具体结果类型应直接取现有
`OneToNTypeMapping`，必要时由统一 type factory 生成，而不是由每个 op 手写。

## OneToN slot 绑定 scratch

`/tmp/ptoas-dag-probe/expand_oneton.py` 是一个不参与构建的最小脚本。它接收
调用者已经提供的 `one_to_n.input/mask/result` SSA 槽列表，按
`(MPerPart * 2)` 展开 `pto.vcvt`，从不读取 VMI 类型，也不计算 physical arity。
输入 `/tmp/ptoas-dag-probe/oneton-plan-ratio2.json` 的结果为：

```text
parts supplied by OneToN mapping: 2
expanded operation count: 4
0: input=%src.0 mask=%mask.0 result=%out.0
1: input=%src.1 mask=%mask.1 result=%out.1
2: input=%src.0 mask=%mask.0 result=%out.2
3: input=%src.1 mask=%mask.1 result=%out.3
```

这验证了新 executor 的正确职责边界：消费 OneToN 已有的 `ValueRange`/mapping，
只解释规则 multiplicity 和节点连接；实际 `part/chunk` 顺序不能由这个 toy
脚本臆测，必须沿用现有 `OneToNTypeMapping::getConvertedValues` 及各 lowering
helper 的既有顺序。

## 下一步实现边界

1. 先把 ODS schema + ValueRef + multiplicity 作为 shadow metadata 输出，默认路径不变。
2. 迁移一条单 `vcvt` 规则，比较旧路径与新路径的 `[VMI-RE]` op/slot/type trace。
3. 再验证共享 `%mask`、嵌套 `vor(vcvt, vcvt)` 和 ratio-2/ratio-4 的
   OneToN 映射与 op multiplicity；失败时回退旧路径。
4. 只有影子结果逐条等价后，才接入通用 executor；最后删除临时 `ods*` 字段和字符串
   `emitExpr` parser。此阶段不改 ODS、默认生成行为或 ABI。

## 本轮推进：ODS 创建 helper 与 Vor 对账

本轮把 `VMIRuleEmitter` 中原先仅供 `Vcvt` 影子路径使用的 ODS 查找逻辑抽成
`createODSOp`。helper 通过生成的 `PTOODSOpSchema.gen.inc` 查找 operation，校验
固定 operand/result 数量、拒绝未声明属性和 variadic 槽，然后用 `OperationState`
创建 operation。`Vcvt` 的 operation 名来自 `VMIPrimitiveRegistry`，解释器的
`Vor` 也通过同一 registry 的 `emitOp` 调用 helper；因此新增嵌套 `Vor` 不需要再加
按 op 名称的 C++ builder 分支。默认非影子路径仍使用既有 ODS builder。

实测命令：

```bash
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_layout_assignment_group_broadcast_multi_consumer.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto=vmi-rule-emit=shadow \
  -o /tmp/ptoas-dag-probe/vor-after.mlir
```

构建退出码为 0；该样例命中 `R_TF_32_16_D2_C`，trace 仍为
`pset_b32, pset_b16, vcvt(EVEN), vcvt(ODD), vor`，输出含有预期的
`pto.vor`，并保持既有 operand/result 形状。由于没有保留改动前的旧二进制，未声称
逐字 IR 比较。作为边界记录，当前提交上的
`vmi_to_vpto_truncf_bf16x2_d4_multichunk.pto` 默认路径本身也失败：命中
`R_TF_BF16X2_F4_D4_C` 后反复 fallback 并留下 `pto.vmi.truncf`；因此它不能作为
本轮 helper 的回归基线，需另开规则覆盖问题。

本轮又把生成 schema 中的 `PTO_VectorType`/
`PTO_PhysicalVRegTypeConstraint` 和 `PTO_MaskTypeConstraint` 约束接入 helper：
物理 vreg 和 mask 的 operand/result 类型在创建前会被检查，其他约束暂交给正常
MLIR verifier。重新构建并运行同一 `R_TF_32_16_D2_C` 样例退出码为 0，trace
仍命中 5 步。下一步是把一条已通过的嵌套 Vor 规则从 shadow opt-in 迁移到结构化
executor；期间继续保留旧路径和逐字 IR 对账。

### 迁移试跑的阻塞点

尝试把 `R_TF_32_16_D2_C` 临时切换为 `EF_Interpreted` 后，构建成功但 IR 对账失败。
该规则的 TD 使用 `ForEach<ResultChunks>` 和 `%src[%c]`，而实际 OneToN 绑定为
2 个 source、1 个 result；旧路径按 source chunk 使用 `%24/%25`，结构化解释器按
result chunk 重复使用 `%24`。因此 TD 的循环域不能只看 `ResultChunks`，必须由
规则声明的 operand/result 绑定关系和 OneToN slot 映射共同确定。试跑已撤销，默认
行为没有改变。运行 shadow 试跑时还触发了现有断言，说明正式迁移前必须先增加
shadow 的失败隔离和 source/result 展开校验。

### OneToN source 域前置校验

已在 `VMIRuleStepInterpreter` 增加保守契约：若 TD 叶子使用
`refi:src[%index]`，声明循环域的大小必须等于实际 `sourceParts.size()`；否则
解释器返回 `E_SOURCE_DOMAIN_MISMATCH`，不创建任何物理 op。对上述
`R_TF_32_16_D2_C` 实测 `vmi-rule-emit=steps` 输出：

```text
[VMI-RS-INVARIANT] rule=R_TF_32_16_D2_C variant= code=E_SOURCE_DOMAIN_MISMATCH indexed source binding requires loop domain size 2, got 1
```

同一构建下，现有一一映射的 `vmi_to_vpto_extf.pto` 以 `vmi-rule-emit=steps`
运行退出码为 0。该校验只阻止错误展开，不定义多 source 合并语义；后者需要在
TD 中增加显式 source-group/slot 映射，继续复用 OneToN 已提供的物理 SSA 顺序。

## 第一条真实 lowering 基线

已构建真实入口：

```bash
ninja -C .work/build-recon pto-test-opt
```

退出码为 `0`。随后执行：

```bash
.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_extf.pto \
  -vmi-lower-unified-to-legacy \
  -vmi-to-vpto=vmi-rule-emit=shadow \
  -o /tmp/ptoas-dag-probe/extf-shadow.mlir \
  2> /tmp/ptoas-dag-probe/extf-shadow.err
```

退出码为 `0`。真实 `[VMI-RE]` 记录命中 `R_XF_16_32_C_D2`，步骤为：

```text
pto.pset_b16
pto.vcvt part=EVEN  result=!pto.vreg<64xf32>
pto.vcvt part=ODD   result=!pto.vreg<64xf32>
```

对应输出 IR 为：

```text
%0 = pto.pset_b16 "PAT_ALL" : !pto.mask<b16>
%1 = pto.vcvt %arg0, %0 {part = "EVEN"} : !pto.vreg<128xf16>, !pto.mask<b16> -> !pto.vreg<64xf32>
%2 = pto.vcvt %arg0, %0 {part = "ODD"}  : !pto.vreg<128xf16>, !pto.mask<b16> -> !pto.vreg<64xf32>
```

这条基线说明第一条真实迁移不需要重新求 arity：`adaptor.getSource()` 已给出
物理 source `ValueRange`，`getConvertedResultTypes()` 已给出两个结果类型。新
结构化 executor 的最小接口应接收这两个集合、共享 mask ValueRef 和 `EVEN/ODD`
属性，然后生成同样的三步；结果替换继续调用
`replaceOpWithFlatConvertedValues`。下一步只做 shadow adapter，不改变现有
`VMIRuleLoweringDispatch` 的默认路径。

## 结构化计划与真实 trace 对账

为验证这条边界，scratch 中增加了：

```text
/tmp/ptoas-dag-probe/compare_structured_trace.py
/tmp/ptoas-dag-probe/extf-structured-plan.json
```

计划固定声明 `vmi_to_vpto_extf_f16_to_f32` 的三个 ODS 节点：
`pto.pset_b16`、`pto.vcvt(EVEN)`、`pto.vcvt(ODD)`，并把 `src0/mask` 角色和
结果类型写成结构化字段。实际命令：

```bash
python3 /tmp/ptoas-dag-probe/compare_structured_trace.py \
  /tmp/ptoas-dag-probe/extf-structured-plan.json \
  /tmp/ptoas-dag-probe/extf-shadow.err
```

输出为：

```text
structured plan matches [VMI-RE] trace: 3 steps
```

这仍是 shadow 对账，不是产品 executor；它证明第一条真实规则的 ODS 节点、
共享 ValueRef、operand role、part 属性和结果类型已经有足够信息完成逐步匹配。
下一步才是把同一份计划接入一个不改变默认路径的 C++ adapter，并用
`OneToNTypeMapping` 提供的实际 `ValueRange` 替代 scratch 中的字符串。

## 多 chunk 对账

对 `test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto` 使用同样的命令，退出码为
`0`。真实 trace 为 5 步：一个 `pset_b16`，随后 `EVEN` 两步和 `ODD` 两步；
结果 IR 的 operand 顺序为：

```text
EVEN: %arg0, %arg1
ODD:  %arg0, %arg1
```

对应 scratch 文件为：

```text
/tmp/ptoas-dag-probe/extf-multichunk-structured-plan.json
/tmp/ptoas-dag-probe/extf-multichunk-operands.json
/tmp/ptoas-dag-probe/check_vcvt_operand_order.py
```

命令：

```bash
python3 /tmp/ptoas-dag-probe/compare_structured_trace.py \
  /tmp/ptoas-dag-probe/extf-multichunk-structured-plan.json \
  /tmp/ptoas-dag-probe/extf-multichunk-shadow.err
python3 /tmp/ptoas-dag-probe/check_vcvt_operand_order.py \
  /tmp/ptoas-dag-probe/extf-multichunk-operands.json \
  /tmp/ptoas-dag-probe/extf-multichunk-shadow.mlir
```

输出分别为 `structured plan matches [VMI-RE] trace: 5 steps` 和
`vcvt physical operand order matches: 4 operations`。这也暴露了一个校验边界：
`[VMI-RE] r0=src0` 是抽象角色名，不区分 `%arg0/%arg1`；slot 顺序必须从
`OneToNTypeMapping`/最终 IR 单独校验，不能只依赖 trace 文本。

## 真实 OneToN 物理绑定 shadow adapter

`VMIRuleEmitter::run` 在 `shadow` 模式成功绑定规则后，现直接打印调用者传入的
`sourceParts` 和 `resultTypes`，不再从 VMI 类型推算 arity，也不创建额外 op。
这一步只改诊断；`drive` 与 `shadow` 的生成 IR 仍逐字相同。使用指定的根目录
构建产物（工作树内部另有一个同名旧构建目录，不能混用）：

```bash
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
BIN=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
"$BIN" test/lit/vmi_new/vmi_to_vpto_extf.pto -vmi-lower-unified-to-legacy \
  -vmi-to-vpto=vmi-rule-emit=shadow -o /tmp/ptoas-dag-probe/extf-shadow2.mlir \
  2> /tmp/ptoas-dag-probe/extf-shadow2.err
"$BIN" test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-rule-emit=shadow \
  -o /tmp/ptoas-dag-probe/extf-multichunk-shadow2.mlir \
  2> /tmp/ptoas-dag-probe/extf-multichunk-shadow2.err
```

三条单 chunk 样例均打印 `sources=%1` 和两个
`!pto.vreg<64xf32>` 结果类型；多 chunk 样例打印：

```text
[VMI-RE] physical func=vmi_to_vpto_extf_multichunk rule=R_XF_16_32_C_D2 sources=%1#0,%1#1 results=!pto.vreg<64xf32>,!pto.vreg<64xf32>,!pto.vreg<64xf32>,!pto.vreg<64xf32>
```

这里 `%1#0/%1#1` 是 pass 中当前 SSA 打印名；最终输出中的对应源为
`%arg0/%arg1`，不能把这两个阶段的文本名字当作永久标识。最终四条 `vcvt`
按 `EVEN(arg0), EVEN(arg1), ODD(arg0), ODD(arg1)` 排列。再次运行两个
`drive` 命令，并分别对 `drive`/`shadow` 输出执行 `diff -u`，均无差异；
scratch 检查输出为 `structured plan matches [VMI-RE] trace: 3 steps`、
`structured plan matches [VMI-RE] trace: 5 steps` 和
`vcvt physical operand order matches: 4 operations`。这验证 adapter 能拿到
真实的物理输入槽和结果类型，尚未验证通用 `OperationState` executor 的创建、
类型约束和失败回滚。下一阶段应先针对这一条规则实现该 executor 的可选路径，
并以逐字 IR 对账为放行条件。

## 第一条 ODS-backed `OperationState` 试验

本步把 `R_XF_16_32_C_D2` 标成一个 shadow-only 试验记录。构建时
`pto-tblgen -gen-ods-op-schema` 直接读取 `PTOOps.td`/`VPTOOps.td`，生成
`PTOODSOpSchema.gen.inc`；运行时只查这个 schema 的 `pto.vcvt` 条目，确认
`operandCount=2`、`resultCount=1`，再用现有 OneToN 传入的具体 `Value` 和
`resultType` 填充 `OperationState`。`rnd/sat/part` 属性也由当前 binding 生成，
因此没有从 ODS 约束猜具体物理类型。Pset 物化、slot 展开和结果替换仍沿用已有
路径。

实测使用 `ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt`，
再分别对单 chunk 与多 chunk 样例运行 `vmi-rule-emit=shadow` 和 `drive`，
生成临时 MLIR 后执行 `diff -u`，两组均无输出；多 chunk 输出仍为
`EVEN(arg0), EVEN(arg1), ODD(arg0), ODD(arg1)` 四个 `vcvt`。

这证明 ODS schema + `OperationState` 能替换单个物理 op 的 typed builder，且
不改变 OneToN arity、SSA 顺序或 ABI。当前仍是单规则、单 primitive 的 shadow
适配器，`OperationState` 路径不应扩展到 `Pset/Vor`，直到属性策略、结果槽和
嵌套 DAG 都有独立对账；下一步是把 operation name、operand field 顺序和属性
名从 primitive/schema 描述统一传入通用 helper，去掉 helper 内的 `pto.vcvt`
特例，再迁移一个带 `Vor` 的规则。

## 语法边界更正

`%src[%c]`、`%out[%c]`、`ForEach<...>` 和 `Vor(...)` 都是 PTOAS 现有
`emitExpr` 私有语法，不是 TableGen/ODS 原生构造。尝试把下标扩展为
`%src[%n + %c]` 已撤销；这会继续扩大旧 DSL 的语义面。下一版应直接使用
TableGen 原生 `DagInit`/记录字段表达 source group 与 result slot，再由
`pto-tblgen` 读取，而不是继续给 `emitExpr` 加语法。

## 原生 `DagInit` 字段试验：source group 与 result slot

为确认 source group/result slot 不需要回到 `emitExpr` 私有下标语法，新增了仅在
`/tmp` 使用的 scratch 文件 `/tmp/ptoas-dag-probe/explicit-slots.td`。它没有改动
产品 TD，定义的是独立的 TableGen `StructuredRule<dag body, dag sourceGroups,
 dag resultSlots>`；`emit` 保存嵌套 `pto.vor(pto.vcvt, pto.vcvt)`，`sources` 保存
`(sourceGroup "%src0":$part0, "%src1":$part1)`，`results` 保存
`(resultSlot "%tmp0":$slot0, "%tmp1":$slot1, "%out":$slot2)`。

用临时带 PR386 头的 TableGen probe 直接读取 `DagInit` 字段，命令为：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 /tmp/ptoas-dag-probe/dag-fields-probe.cpp -o /tmp/ptoas-dag-probe/dag-fields-probe \
  $($LLVM/bin/llvm-config --cxxflags) $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/dag-fields-probe -gen-dag-fields-probe \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/explicit-slots.td -o /tmp/ptoas-dag-probe/explicit-slots-fields.out
```

退出码为 `0`，实测输出为：

```text
rule=R_ExplicitSlots
emit operator=PTO_VorOp args=4
  0: value=(PTO_VcvtOp "%src0":$input, "%mask":$mask, "EVEN":$part, "%tmp0":$result) name=lhs
  1: value=(PTO_VcvtOp "%src1":$input, "%mask":$mask, "ODD":$part, "%tmp1":$result) name=rhs
sources operator=sourceGroup args=2
  0: value="%src0" name=part0
  1: value="%src1" name=part1
results operator=resultSlot args=3
  0: value="%tmp0" name=slot0
  1: value="%tmp1" name=slot1
  2: value="%out" name=slot2
```

结论：TableGen 原生 `DagInit` 能把嵌套多 op、source group 和 result slot 分成
可独立读取的字段；`pto-tblgen` 不需解析 C++ 中间产物，也不需扩展 `%src[...]`
语法。它只提供声明数据，仍不能从 ODS 自动推导 slot 展开、OneToN 物理顺序或
发射策略；这些应由统一 executor 消费已有 `OneToNTypeMapping` 后解释。该实验
仍是 scratch/shadow 验证，没有接入默认生成路径。

## Vor shadow gate 修正与默认路径对账

审查发现：若 `driveSteps` 中的 Vor 无条件调用 `createODSOp`，即使输出 IR 等价，默认
`vmi-rule-emit=drive` 也会改变构造实现，越过“先 shadow、默认行为不变”的边界。
因此已将 Vor 的 ODS `OperationState` 构造限制在 `trace`（shadow 对账）路径；默认
路径恢复 `VorOp` typed builder。该改动不改变 schema，也不宣称 Vor 已完成通用 executor
迁移。

重新构建并实测：

```bash
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
BIN=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt
for mode in drive shadow; do
  "$BIN" test/lit/vmi_new/vmi_to_vpto_extf.pto -vmi-lower-unified-to-legacy \
    -vmi-to-vpto=vmi-rule-emit=$mode -o /tmp/ptoas-dag-probe/gate-extf-$mode.mlir \
    2>/tmp/ptoas-dag-probe/gate-extf-$mode.err
done
for mode in drive shadow; do
  "$BIN" test/lit/vmi_new/vmi_to_vpto_extf_multichunk.pto -vmi-lower-unified-to-legacy \
    -vmi-to-vpto=vmi-rule-emit=$mode -o /tmp/ptoas-dag-probe/gate-multi-$mode.mlir \
    2>/tmp/ptoas-dag-probe/gate-multi-$mode.err
done
diff -u /tmp/ptoas-dag-probe/gate-extf-drive.mlir /tmp/ptoas-dag-probe/gate-extf-shadow.mlir
diff -u /tmp/ptoas-dag-probe/gate-multi-drive.mlir /tmp/ptoas-dag-probe/gate-multi-shadow.mlir
```

四次运行退出码均为 `0`，两次 `diff -u` 均为空。shadow trace 仍为单 chunk
`pset_b16, vcvt(EVEN), vcvt(ODD)`，多 chunk 为 `pset_b16, vcvt(EVEN)*2,
vcvt(ODD)*2`。当前结论应准确表述为：`OperationState` 已验证单物理 Vcvt 和
shadow-only Vor 构造；Pset、展开循环、结果替换及完整嵌套 DAG executor 仍保留在
既有路径。

## 生成期 ODS 绑定校验实测

为避免运行时仅凭 primitive 名和序位“碰巧匹配”，复跑了已有的
`-gen-vmi-ods-bindings` backend。它在同一个 `RecordKeeper` 中读取真实
`PTO/IR/PTOOps.td` 与 VMI 规则，不消费 C++ 中间产物：

```bash
BIN=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-tblgen/pto-tblgen
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
"$BIN" -gen-vmi-ods-bindings \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I "$LLVM/mlir/include" -I "$LLVM/build-shared/include" \
  lib/PTO/Transforms/VMI/rules/VMIODSBindings.td \
  -o /tmp/ptoas-dag-probe/VMIODSBindings.gen.inc
```

退出码为 `0`，输出记录为：

```text
static constexpr Entry kEntry0 = {"R_XF_16_32_LS2_C", "pto.vcvt", "VcvtOp"};
static constexpr unsigned kEntryCount = 1;
```

该 backend 已验证 `odsOp=pto.vcvt` 以及 `input/mask`、`result`、`part` 都存在于
真实 ODS；把任一字段改成不存在的名字会在生成期失败。当前声明只覆盖
`R_XF_16_32_LS2_C`，而 `R_XF_16_32_C_D2` 的 `odsStateShadow=1` 尚未声明
`ods*` 字段，因此后者仍是 primitive/schema 的单物理构造试验，不能称为完整 TD
驱动。下一步应先为一条规则补齐原生结构化声明，再让 executor 消费该声明；默认
路径继续保持不变。

## 真实 `VMIEmitRule` 记录上的原生 DAG 字段 scratch

为确认结构化字段能挂在现有规则类上，而不是只能存在于独立的
`StructuredRule`，在 `/tmp/ptoas-dag-probe/vmi-rule-structured.td` 中定义了
`StructuredVMIProbe<dag body, dag sourceGroups, dag resultSlots> : VMIEmitRule`。
它保留现有 `op = "pto.vmi.extf"`，额外记录 `structuredEmit`、
`structuredSources`、`structuredResults` 三个原生 `dag` 字段；没有修改产品
`VMICommon.td` 或任何规则。

临时 probe 源码为 `/tmp/ptoas-dag-probe/vmi-rule-fields-probe.cpp`，命令为：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 /tmp/ptoas-dag-probe/vmi-rule-fields-probe.cpp \
  -o /tmp/ptoas-dag-probe/vmi-rule-fields-probe \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/vmi-rule-fields-probe -gen-vmi-rule-fields-probe \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/vmi-rule-structured.td \
  -o /tmp/ptoas-dag-probe/vmi-rule-fields.out
```

退出码为 `0`。关键输出为：

```text
rule=R_StructuredProbe op=pto.vmi.extf
structuredEmit operator=PTO_VorOp args=4
  0: value=(PTO_VcvtOp "%src0":$input, "%mask":$mask, "EVEN":$part, "%tmp0":$result) name=lhs
  1: value=(PTO_VcvtOp "%src1":$input, "%mask":$mask, "ODD":$part, "%tmp1":$result) name=rhs
structuredSources operator=sourceGroup args=2
  0: value="%src0" name=part0
  1: value="%src1" name=part1
structuredResults operator=resultSlot args=3
  0: value="%tmp0" name=slot0
  1: value="%tmp1" name=slot1
  2: value="%out" name=slot2
```

第一次试跑未声明 `def sourceGroup; def resultSlot;` 时，TableGen 真实报错
`Variable not defined: 'sourceGroup'`；补充这两个普通记录定义后通过。这说明
`sourceGroup`/`resultSlot` 是记录作者定义的 DAG operator 名，不是 PTOAS 私有
表达式语法，也不需要 C++ 中间产物。该 scratch 仍只读取和打印字段，不参与构建、
不改变默认发射；下一步才是决定这些 metadata 记录的最小正式类名和校验规则。

## 真实规则 DAG 的递归 ODS 校验 scratch

在上述真实 `VMIEmitRule` 派生记录基础上，又编译了
`/tmp/ptoas-dag-probe/vmi-rule-ods-validate.cpp`。该 probe 递归读取
`structuredEmit` 的 `DagInit`，要求每个 DAG operator 是 MLIR ODS `Op`，并检查每个
命名参数属于该 op 的 operand/result/attribute 集合。

合法输入的命令与结果：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ -std=c++17 \
  -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/vmi-rule-ods-validate.cpp \
  -o /tmp/ptoas-dag-probe/vmi-rule-ods-validate \
  $($LLVM/bin/llvm-config --cxxflags) \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/vmi-rule-ods-validate -gen-vmi-rule-ods-validate \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/vmi-rule-structured.td \
  -o /tmp/ptoas-dag-probe/vmi-rule-ods-validate.out
```

输出：

```text
validated R_StructuredProbe
validated_rules=1
```

把嵌套 `PTO_VcvtOp` 的 `$result` 故意改为 `$bogus` 后，命令退出码为 `1`，真实
错误为：

```text
error: argument 'bogus' is not declared by 'pto.vcvt'
```

因此原生 DAG 不只是可打印字段，已经可以在生成期递归校验真实 ODS schema。该校验
目前仍是 `/tmp` scratch；产品生成器和默认 lowering 均未改变。
