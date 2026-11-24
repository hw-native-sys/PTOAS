<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMI 发射设计转向：TableGen 静态计划编译

> **方向修订（2026-10-12）**：优先由 TD 模式膨胀生成每个规则族的专用
> C++ lowering 函数；下文“优先静态计划表 + 固定 apply 内核”是旧候选，
> 不再是当前实施建议。`getVMIPhysicalArity` 的公式可生成，但当前
> 设计合法 `elementCount` 域是七种固定长度；当前内部 IR 还接受额外
> 长度，但新方案直接将它们视为非法输入，不提供静态 cell；见
> [td-static-expansion-arity-boundary.md](td-static-expansion-arity-boundary.md)。

> 2026-10-12 的 slot policy 复核发现：下文早期单节点
> `repeatFactor=2` scratch 把 `ODD` 和 source-major 顺序硬编码在 Python 中，
> 不能证明真实 extf 发射。已用三个原生 DAG 根和真实 OneToN/IR 对账修正，
> 见 [static-plan-slot-contract-findings.md](static-plan-slot-contract-findings.md)。

## 决策

不把 `emitExpr` 扩展成通用语言解释器。采用传统 TableGen/MLIR
Declarative Rewrite Rules 的方式：`pto-tblgen` 在构建期读取原生 `DagInit` 和
ODS `Operator`，验证并编译成静态计划；lowering 运行时只绑定物理 SSA 槽并创建
已经编译好的 ODS operation。

这里仍需要一段固定的运行时 apply 内核，因为 OneToN 物理值、结果类型和实际槽位
只有 lowering 时存在。它不是通用 executor：不解析字符串、不执行 `select/lookup`
语言、不按 rule 名称分派，也不解释任意控制流。

## 布局参数命名与静态域

新规则 TD 继续使用 ODS 已有的 `VMILayoutAttr.slots` 字段。它是 layout
参数，表示每个 physical chunk 承载 1 个或 8 个 reduce 结果；发射图中的
`resultSlot` 仍表示 SSA 结果索引，二者是不同字段。静态生成器只接受
`lane_stride ∈ {1,2,4}`（省略即 1）、`num_groups ∈ {1,2,4,8}` 和
`slots ∈ {1,8}`。对 group layout，物理 arity 固定为
`ceil(num_groups / slots)`，并要求 `elementCount == num_groups`。现有
verifier 的开放正数域和旧测试不在本轮改变，迁移时再收紧。

## 两层职责

### 构建期：`pto-tblgen` 静态编译

输入是规则记录中的原生 DAG 和显式展开字段，例如：

- 嵌套 ODS op、命名 operand/result/attribute；
- source group 与 result slot 的静态连接；
- 展开轴的声明（part/chunk/group）及固定映射；
- primitive 的 ODS operation、字段序位和结果数。

生成器在构建期完成：

1. ODS op 存在性、operand/result/attribute 名称和固定 arity 校验；
2. DAG 无环、引用可达、result producer 合法性校验；
3. primitive 签名到 ODS 字段的序位绑定；
4. slot 公式、展开域和结果数的静态检查；
5. 生成整数 ID、字段索引、拓扑顺序和诊断源位置。

输出可以是 `.gen.inc` 中的静态计划表，也可以是每条规则的专用 C++ 发射函数。
优先使用静态计划表加一个固定 apply 内核，必要时再对热点规则生成专用函数；两者
都不需要运行时字符串查找。

### Lowering 运行时：固定 apply 内核

运行时只接收：

- 已选规则的静态计划 ID；
- `adaptor.getSource()` 提供的 OneToN 物理 source `ValueRange`；
- `getConvertedResultTypes()` 提供的结果类型；
- 当前规则的属性值和物理布局事实。

它只做：

1. 按生成的整数索引取 source/mask/result 槽；
2. 按静态拓扑顺序创建 ODS operation；
3. 将静态 slot 写入结果数组；
4. 校验运行时槽数量和类型，失败则报告规则/节点/槽位。

mask 物化、OneToN 映射和结果替换仍是 lowering 的运行时职责，但不再由规则各自
手写 builder 或表达式解释器决定。

## 与传统 TD 的关系

这与 MLIR 的 declarative rewrite 生成器相同：TD 描述匹配和重写结构，TableGen
生成 C++，真正的 SSA 操作仍在 rewrite 时创建。ODS 只提供 operation schema；
source group、slot、展开域属于 VMI 规则 TD 的额外静态数据，不能仅从 ODS 自动
推导。

因此“静态编译”不等于“只写 ODS 就能得到完整 VMI lowering”，而是：

```text
ODS schema + VMI native DagInit
        --pto-tblgen-->
validated static plan / generated C++
        --lowering runtime binding-->
VPTO SSA
```

## 放弃通用解释器后节省的复杂度

- 删除 `emitExpr` 字符串 parser、运行时 token 解码和动态 `StringMap` 查找；
- 删除运行时 `select/lookup/template/derive` 等通用语言算子；
- 把未知 op、错误字段、slot 重复、DAG 环等错误提前到生成期；
- 不再为每个 primitive 编写 C++ builder 分支，ODS schema 和静态字段索引统一生成；
- 保留一个固定的 operation creation/apply 内核，避免每条规则复制完整 C++ emitter。

## 不能删除的运行时事实

构建期无法知道具体 OneToN 物理 SSA 数量、运行时结果类型和当前 rewriter 的
`Value`。因此不能让 `.td` 单独生成最终 SSA；必须保留运行时绑定层。这个层只
处理数据，不承载新的规则语言。

## 迁移路径

1. 用 scratch 的 native `DagInit` 编译器验证嵌套 `Vor(Vcvt, Vcvt)`、共享 mask、
   source group 和 result slot；保留现有旧路径。
2. 为一条已通过的规则生成静态计划 `.gen.inc`，与旧 `[VMI-RE]` trace 和最终 IR
   做逐字对账。
3. 把固定 apply 内核接到该规则的 shadow 路径；OneToN 槽位和结果类型全部来自
   lowering，禁止重新计算 arity。
4. 逐批切换规则；每批通过 SSA/slot 对账后，删除对应的旧 `evalEmit` 分支。
5. 全部规则切换后删除 `emitExpr` parser；保留 `emitFunc`/过程边界只用于确实
   无法由静态 ODS DAG 表达的操作，并要求显式注册和审计。

当前结论：**应放弃“复杂 executor 语言”，但保留一个很小的运行时 apply 内核；
核心逻辑转移到 TableGen 的静态编译阶段。**

## 最小静态编译闭环实测

scratch 文件：

- `/tmp/ptoas-dag-probe/static-plan-compiler.cpp`
- `/tmp/ptoas-dag-probe/apply-static-plan.py`
- `/tmp/ptoas-dag-probe/vmi-rule-structured.td`

编译器直接读取真实 `PTO/IR/PTOOps.td` 与 `VMIEmitRule` 派生记录，把嵌套 DAG
编译成整数节点 ID、ODS 字段索引、外部引用和拓扑依赖；没有运行时字符串解析。

命令：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
c++ $($LLVM/bin/llvm-config --cxxflags) -std=c++17 \
  -I/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I$LLVM/include /tmp/ptoas-dag-probe/static-plan-compiler.cpp \
  -o /tmp/ptoas-dag-probe/static-plan-compiler \
  $($LLVM/bin/llvm-config --ldflags --libs TableGen Support) \
  -L$LLVM/lib -lMLIRTableGen -Wl,-rpath,$LLVM/lib
/tmp/ptoas-dag-probe/static-plan-compiler -gen-static-plan \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/vmi-rule-structured.td \
  -o /tmp/ptoas-dag-probe/static-plan.out
```

退出码为 `0`，输出为：

```text
plan rule=R_StructuredProbe root=2 nodes=3
node id=0 op=pto.vcvt operand=0:input:ext:src0 operand=1:mask:ext:mask attr=2:part:EVEN result=result:tmp0
node id=1 op=pto.vcvt operand=0:input:ext:src1 operand=1:mask:ext:mask attr=2:part:ODD result=result:tmp1
node id=2 op=pto.vor operand=0:lhs:node:0 operand=1:rhs:node:1 operand=2:mask:ext:mask result=result:out
structuredSources operator=sourceGroup args=2
  slot=part0 ref="%src0"
  slot=part1 ref="%src1"
structuredResults operator=resultSlot args=3
  slot=slot0 ref="%tmp0"
  slot=slot1 ref="%tmp1"
  slot=slot2 ref="%out"
```

`apply-static-plan.py` 用 `/tmp/ptoas-dag-probe/physical-bindings.json` 提供
`src0=%arg0`、`src1=%arg1`、`mask=%mask0`，只按静态节点 ID 绑定值，输出：

```text
0: pto.vcvt operands=[(0, 'input', '%arg0'), (1, 'mask', '%mask0')] attrs=[(2, 'part', 'EVEN')] result=%tmp0
1: pto.vcvt operands=[(0, 'input', '%arg1'), (1, 'mask', '%mask0')] attrs=[(2, 'part', 'ODD')] result=%tmp1
2: pto.vor operands=[(0, 'lhs', '%tmp0'), (1, 'rhs', '%tmp1'), (2, 'mask', '%mask0')] attrs=[] result=%out
```

这证明最小 apply 层只需要绑定当前物理 SSA 值并沿静态拓扑创建 op；它不解释
`emitExpr`，也不重新计算 OneToN arity。当前 scratch 尚未生成真正的 C++
`OperationState` 调用，也尚未把 `sourceGroup/resultSlot` 的动态 slot 数绑定到
真实 `OneToNTypeMapping`，这些是接入产品前的下一步验证。

## 动态物理长度：静态 repeat 元数据试验

> 本节是读取 repeat 元数据的早期可行性试验，其输出顺序与真实
> `evalEvenOddPartMajor` 不一致；不能作为结果槽或 ABI 正确性的证据。

静态计划不能把物理数量硬编码为 2；OneToN 可能提供不同数量的 source/result
槽。scratch `/tmp/ptoas-dag-probe/static-plan-ratio.td` 因此把重复轴独立记录为
`structuredRepeat`：

```tablegen
(PTO_VcvtOp "%src":$input, "%mask":$mask, "EVEN":$part, "%out":$result)
(sourceGroup "%src":$source)
(resultSlot "%out":$result)
(repeatSource "sourceParts":$axis, (MMul MPerPart, MConst2):$factor)
```

DAG 本身只表达逻辑 source/result 角色，不再写 `%src[%i]` 或 `%out[%i]`。静态
probe 重新编译后输出：

```text
plan rule=R_StaticRatio2 root=0 nodes=1
node id=0 op=pto.vcvt operand=0:input:ext:src operand=1:mask:ext:mask attr=2:part:EVEN result=result:out
structuredSources operator=sourceGroup args=1
  slot=source ref="%src"
structuredResults operator=resultSlot args=1
  slot=result ref="%out"
structuredRepeat operator=repeatSource args=2
  slot=axis ref="sourceParts"
  slot=factor ref=(MMul MPerPart, MConst2)
```

apply scratch 绑定两个 OneToN source 槽和四个 result 槽，按静态 repeat 元数据输出
四个固定形态的 operation：

```text
vcvt input=%arg0 mask=%mask0 part=EVEN result=%out0
vcvt input=%arg0 mask=%mask0 part=ODD  result=%out1
vcvt input=%arg1 mask=%mask0 part=EVEN result=%out2
vcvt input=%arg1 mask=%mask0 part=ODD  result=%out3
```

这个试验的关键修正是：物理索引不进入 DAG 语法；DAG 声明逻辑角色，静态计划声明
展开轴，运行时只遍历已有 OneToN `ValueRange`。因此不会重新引入旧
`emitExpr` 的下标 DSL。正式实现仍需把 repeat 元数据编译成整数枚举和结果 slot
映射，并对真实 `getConvertedResultTypes()` 做数量校验。

## 静态计划的最小闭集格式

> 以下结构体是首版草案。实际 extf 需要另外表示三个根的阶段边界、
> `EVEN/ODD` 两种属性、part-major 展开顺序和结果槽双射；详见上述复核。

静态计划不保存可执行表达式，只保存生成器已经解析完成的枚举和索引：

```cpp
struct StaticPlanNode {
  uint16_t opId;             // primitive/ODS operation 的生成期 ID
  uint16_t operandBegin;
  uint8_t operandCount;
  uint16_t attrBegin;
  uint8_t attrCount;
  uint16_t resultSlot;       // 逻辑结果槽，或 kNoSlot
};
struct StaticPlanOperand {
  uint8_t odsFieldIndex;     // ODS operand 序位
  uint8_t role;              // external/source/mask/node-result
  uint16_t valueIndex;       // source slot、mask ID 或 node ID
};
struct StaticPlanRepeat {
  uint8_t axis;              // sourceParts/resultTypes/none
  uint8_t factor;            // 固定 1/2/4 等，生成期检查
  uint16_t nodeBegin;
  uint16_t nodeCount;
};
```

`opId`、`odsFieldIndex`、`axis` 和 `role` 均由 `pto-tblgen` 生成；`.gen.inc` 不保留
`"pto.vcvt"`、`"input"`、`"%src"` 这类运行时字符串。`StaticPlanRepeat` 只允许
有限的展开轴和常量 factor，不能携带任意表达式或循环体。`resultSlot` 的最终物理
索引由 `OneToN` 数组长度和生成期 slot policy 组合得到；运行时只做边界检查。

固定 apply 内核的伪代码是：

```cpp
for (const StaticPlanRepeat &repeat : plan.repeats) {
  for (unsigned i = 0; i < physicalCount(repeat.axis); ++i) {
    for (unsigned n = 0; n < repeat.factor; ++n) {
      for (const StaticPlanNode &node : nodes(repeat)) {
        Value operands[kMaxOperands];
        bindGeneratedOperands(node, i, n, physical, operands);
        Operation *created = createByOpId(node.opId, operands, attrs(node));
        bindResult(node.resultSlot, created->getResult(0));
      }
    }
  }
}
```

这里的 `createByOpId` 是一个固定的 schema 驱动入口，不是按规则名分派；ODS
operation 的 builder、operand/result 序位和约束已经由生成器固化。若某个新 op 需要
新的构造策略，新增的是一次性的 primitive builder/schema 能力，而不是每条规则的
解释器分支。

## 设计取舍

- **允许**：有限展开轴、常量 multiplicity、静态 DAG 依赖、共享外部 ValueRef、
  固定属性 token、OneToN 物理数组绑定。
- **禁止**：字符串表达式、运行时 `lookup/select/template`、任意动态索引、按
  rule ID 的 C++ `if/switch`、隐式 min(sourceCount,resultCount) 推导。
- **逃逸**：不能静态表达的语义显式标为 `emitFunc`/过程边界；它必须有注册 ID、
  原因和独立 trace，不能悄悄回退成解释器。

这样计划表的复杂度是 ODS DAG 节点数和有限重复轴的线性数据，而不是随规则数量
增长的一门运行时语言。
