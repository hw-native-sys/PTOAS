<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
# 路径 A 的节省项

路径 A 指 `pto-tblgen` 直接链接 `MLIRTableGen`，从 `RecordKeeper` 构造 `mlir::tblgen::Operator/TypeDef`；不解析生成的 C++，也不改变 ODS 的默认生成目标。

这里的 **builder 有两个不同含义**：ODS 的 `OpBuilder` 是 MLIR 根据 `include/PTO/IR/VPTOOps.td` 生成的构造函数/API；`VMIPrimitiveBuilder` 是 `lib/PTO/Transforms/VMIToVPTO/VMIPrimitiveRegistry.cpp` 中 VMI 发射器使用的策略枚举（见 `VMIRuleEmitter.cpp:3576-3639`）。后者不是 `VPTOOps.td` 的字段。

这不等于每个 op 都必须手写 C++ 调用。仓库确实另有一套 VMI rule TD：`lib/PTO/Transforms/VMI/rules/VMICommon.td` 定义 `VMIEmitStep`，`VMICastConvertRules.td` 的 `emitExpr` 写出 `Vcvt(part=..., src=..., mask=...)`，再由 `pto-tblgen -gen-vmi-emit-steps` 生成 `VMIEmitSteps.gen.inc`。这里的 “step” 是 VMI 规则层的发射记录，不是 ODS op 字段。若让 ODS backend 与这套规则记录对接，`input <- src`、`mask <- mask`、`part <- part` 等适配关系可以生成；但这些来源来自 VMI rule TD 的 `emitExpr`，不是 `VPTOOps.td`。`Bitcast` 的“类型相同则省略操作”、`Pset` 的 bits/pattern 求值仍属于 VMI 规则语义。

## 对“必须手写 builder 映射”的修正

这不是基础限制，而是当前实现的选择。MLIR 可以用 ODS 生成的 schema（或 `OperationState` 的通用接口）按 op 名、结果类型、operand 列表和属性字典创建任意 ODS op；不必为 `Vcvt`、`Vor`、`Vbitcast` 各写一个 `switch` 分支。以 `Vcvt` 为例，ODS 已给出 `input/mask/rnd/sat/part` 的顺序、类型和可选性，规则只需声明 `src -> input`、`mask -> mask`、`part -> part`，其余属性从规则环境取值或留空，生成器即可构造 op。

更接近 LLVM 指令选择的目标形态是：

```text
ODS:  pto.vcvt(input, mask, rnd?, sat?, part?) -> result
规则: emit pto.vcvt(src=%src[c], mask=%v1, part=EVEN) -> %out[c]
生成器: 按 ODS 名字/索引/约束填 OperationState 并 create
```

因此可以逐步删除 `VMIPrimitiveBuilder::{Vcvt,Bitcast,Vor}` 这类逐 op 策略枚举。只保留真正不是“构造一个 ODS op”的通用节点：循环展开、事实/类型推导、`Pset` 按 bits 选择 `pset_b8/b16/b32`、以及可选的 identity/bitcast 规范化。若某个 ODS custom builder 有额外语义，应把该语义声明成 ODS 元数据或通用 pattern 节点，而不是新增一个 per-op C++ 分支。

建议迁移顺序：ODS backend 生成 op schema → `emitExpr` 直接引用 ODS mnemonic 并按名字绑定参数 → 通用 emitter 通过 schema 创建 op → 构建期检查未绑定/多绑定/类型不匹配 → 最后删除 primitive registry 中重复的 operand/result/emitOp 字段和逐 op dispatch。这样 ODS 真正成为指令定义的唯一来源，VMI TD 只描述选择、数据流和必要的类型/事实推导。

## 能省下的重复维护

以当前 `VMIPrimitiveRegistry.cpp` 为例（`lib/PTO/Transforms/VMIToVPTO/VMIPrimitiveRegistry.cpp:67-116`），生成的 metadata 表可以接管：

- `emitOp`/ODS mnemonic（例如 `pto.vcvt`）；
- operand/result 的名字、顺序、数量和 ODS type constraint；
- ODS 属性名、属性类型、可选性；
- 生成期 name/arity/result-count/attribute/type-constraint 交叉校验；
- ODS TypeDef 的 C++ 类型名、mnemonic、参数列表等类型壳信息。

因此当前 registry 中 `VMIPrimitiveOperand` 数组和 `results` 字段不必再手写；`emitOp` 也不必重复写。新增或修改 ODS 签名时，VMI metadata 会随 ODS 重新生成，避免“ODS 改了、registry 没改”的漂移。当前可直接观察到 registry 仅有 9 条 primitive，而 `VPTOOps.td` 有 283 个 op；A 不会把 283 个 op 全部变成 VMI primitive，仍需一份选择/策略映射。

## 不能省下的内容

- `VMIPrimitiveBuilder`（`Mask/Vcvt/Bitcast/Vor/Unsupported`）；
- `VMIPrimitiveTypeRule`（`ResultSlot/SameAsSource/MaskBits`）；
- EDL operand role 到 step-table field 的映射（`Src/Mask/Pos0/Pos1`）；
- EDL leaf 名（`Vcvt`）到 ODS mnemonic（`pto.vcvt`）的命名映射，除非制定稳定命名规则；
- primitive 纳入 VMI 的选择集合、VMIFact、布局/发射计划、DAG/Plan，以及现有 8 类 VMI `.gen.inc` 的规则数据。

## 实际成本与收益边界

需要给 `pto-tblgen` 增加 `MLIRTableGen` 链接和 `MLIR_INCLUDE_DIRS`，新增一个输出 metadata 的 backend，并在构建时让 registry/校验使用该输出。收益集中在 schema 单一来源和漂移检查；不会删除现有 VMI 解释器、builder、typeRule 或规则表。建议先生成 `VMIPrimitiveODS.gen.inc` 只做交叉校验，确认所有现有 primitive 的签名匹配后，再让 registry 引用生成的 operand/result/attr metadata。
