<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->

# ODS 驱动的结构化发射设计

## 目标

规则应直接引用已有 ODS operation，表达多 op 数据流、共享 SSA 值和不同长度
VMI vreg 的物理展开；不为 `Vcvt`、`Vor`、`Pset` 等 op 各写一个 C++ builder
或 dispatch 分支。现有 `emitExpr` 字符串 DSL 和 rule 级 `ods*` 字段只作为
迁移期原型，不是目标语法。

## 能力边界

ODS `Operator` 提供 operation 名称、operand/result/attribute 名称和约束。
例如 `PTO_VcvtOp` 的 `input/mask`、可选 `rnd/sat/part` 和 `result`
定义在 `include/PTO/IR/VPTOOps.td:2869` 附近；`PTO_PsetB16Op` 的
`pattern -> result` 定义在同文件 `:1810` 附近。ODS 不提供 lowering 数据流、
布局语义、结果物理类型推导或运行时循环。

固定图可以用原生 TableGen `DagInit` 表达，例如一个嵌套树的形态：

```text
(PTO_VorOp
  (PTO_VcvtOp input=$src0 mask=$mask part="EVEN")
  (PTO_VcvtOp input=$src1 mask=$mask part="ODD"))
```

这只是结构化记录的示意，当前仓库尚未声明该字段或执行器。共享值、多结果
和物理槽位不能只靠树复制，必须使用命名 ValueRef/graph record；两个节点
引用同一个 `$mask` 就表示同一个 SSA value，而不是重复生成 `Pset`。

## 动态 VMI vreg 展开

VMI 物理部件数由运行时类型计算，而不是 ODS 约束推导。`getVMIPhysicalArity`
位于 `lib/PTO/IR/VMI/VMI.cpp:122`，依赖 `VMIVRegType` 的
`elementCount/elementType/layout` 以及 lane stride。规则节点因此需要一个
结构化的 multiplicity/slot 映射；现有 TD 已有 `MPerPart`、`MPerChunk` 等
`dag` multiplicity 记录（`VMICommon.td:176`），可作为展开轴的输入。

运行时流程应是：

```text
匹配到 VMI rule
  -> 计算 source/result/mask 的 physical arity
  -> 按 node 的 multiplicity 展开实例
  -> 用 slot/index 映射选择每个实例的输入和结果槽
  -> 从 ODS Operator schema 校验名字和约束
  -> 通用 OperationState/OpBuilder 创建具体 PTO op
```

这里唯一需要新增的 C++ 是 op 无关的通用 executor、ValueRef/slot evaluator
和属性/类型工厂；不应出现 `if (op == Vcvt)` 之类的逐 op 映射。ODS constraint
只能验证 `PTO_VectorType`，不能自动产生具体 `VRegType(elementCount, elementType)`，
所以 result type 必须由输入/结果绑定或显式 TypeExpr 提供。

## 与 MLIR DRR 的关系

MLIR DRR/声明式 rewrite 适合固定数量、固定形状的嵌套 op；它可以覆盖
`vor(vcvt(...), vcvt(...))` 的静态例子。它不能根据运行时
`getVMIPhysicalArity` 创建 N 个物理 op，也不能替代本层的 slot/layout 计算。
因此 DRR 可用于固定图的校验或小型静态规则，动态展开必须走通用 executor。

## 迁移顺序

1. 新增结构化 node/ValueRef 记录，只做 ODS schema 校验和 metadata 输出。
2. 迁移一条单 `vcvt` 规则，shadow 对账旧 `emitExpr` 的 op、输入、结果槽和类型。
3. 加入共享 ValueRef，验证一个 `Pset` 被多个节点复用。
4. 接入 `MPerPart/MPerChunk` 和运行时 slot 映射，覆盖不同长度 vreg。
5. 迁移嵌套 `vor(vcvt, vcvt)`、多结果和 ratio-4 规则。
6. 新路径稳定后删除字符串 parser 及临时 `odsOp/odsOperands/odsResults/odsAttrs`。

每一步保留旧路径作为默认 fallback，直到生成的 PTO IR 与旧路径逐条一致；
这样不会改变默认行为或 ABI。

## 真实 ODS 记录验证

在工作树中直接运行：

```bash
mlir-tblgen -print-records \
  -I include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  include/PTO/IR/PTOOps.td > /tmp/ptoas-dag-probe/pto-records.txt
```

命令退出码为 0，记录中可见：

```text
def PTO_PsetB16Op { // Op PTO_Op PTO_MicroOp PTO_VectorMicroOp
def PTO_VcvtOp     { // Op PTO_Op PTO_MicroOp PTO_VectorMicroOp
def PTO_VorOp      { // Op PTO_Op PTO_Op PTO_BinaryVecOp
```

这证明真实 PTO ODS records 能被 TableGen 读取；后续 shadow backend 可以在同一
`RecordKeeper` 中用 DAG operator 的 `DefInit` 查找这些 records。当前尚未把新的
结构化字段接入产品 TD，也尚未宣称动态 executor 已实现。

随后用独立 shadow action `-gen-structured-dag-shadow` 验证了真实 DAG 节点：

```tablegen
include "PTO/IR/PTOOps.td"
class StructuredRule<dag body> { dag emit = body; }
def R : StructuredRule<
  (PTO_VcvtOp "%src":$input, "%mask":$mask,
               "EVEN":$part, "%out":$result)>;
```

命令退出码为 0，输出 `pto.vcvt(input, mask, part, result)`。把 `$part` 改成
`$bogus` 时退出码为 1，并报告该名字不属于 `pto.vcvt` 的 operand/result/attr。
该 action 只做 shadow 输出，不接入默认 VMI 规则生成。

## 多 op 嵌套实测

使用同一个 shadow action 构造了真实的嵌套 DAG：`PTO_VorOp` 的两个输入
分别是 `PTO_VcvtOp(EVEN)` 和 `PTO_VcvtOp(ODD)`，并共享同一组 scratch
参数名。命令仍为 `-gen-structured-dag-shadow`，退出码为 0，输出的结构为：

```text
pto.vor(
  lhs = pto.vcvt(input = ?, mask = ?, part = "EVEN", result = ?)
  rhs = pto.vcvt(input = ?, mask = ?, part = "ODD", result = ?)
  mask = ?
  result = ?
)
```

这里的 `?` 是 scratch TD 中未绑定的 DefInit 在 TableGen 打印时的形式；
节点本身、嵌套关系和参数名已被 `DagInit` 保留并通过 ODS 校验。实际规则
接入时，`?` 位置必须由 VMI 输入/结果 ValueRef 和 slot 映射填充，不能依赖
TableGen 的文本打印结果。
