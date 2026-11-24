<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
# 路径 A 原型：ODS schema 驱动的通用 op 构造

## 目标

验证“ODS 定义指令，规则只写 pattern，生成器按 schema 构造 op”不需要为每个 VPTO op 增加 C++ builder dispatch。本原型只读 ODS，不修改 `pto-tblgen` 默认行为、产品代码或 TD。

## 实测命令

```bash
WT=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
mlir-tblgen --print-records "$WT/include/PTO/IR/PTOOps.td" \
  -I "$WT/include" -I "$LLVM/build-shared/include" \
  -I "$LLVM/mlir/include" -I "$LLVM/build-shared/tools/mlir/include" \
  > /tmp/ptoas-ods-generic-records.txt
```

随后用 Python 只抽取 `PTO_VcvtOp`、`PTO_VorOp`、`PTO_VbitcastOp` 的 `opName`、`arguments` 和 `results`。命令退出码为 0；抽取结果为：

```text
vcvt    input:PTO_VectorType mask:PTO_MaskTypeConstraint rnd:sat:part:anonymous_1327 -> result:PTO_VectorType
vor     lhs:PTO_VectorType rhs:PTO_VectorType mask:PTO_MaskTypeConstraint -> result:PTO_VectorType
vbitcast input:PTO_VectorType -> result:PTO_VectorType
```

这证明生成器可以用 ODS record 建立通用 `OpSchema{mnemonic, operands, results, attrs}`，并不需要读取 `--gen-op-defs` 生成的 C++。

## 目标数据流

```text
VPTOOps.td
  -> MLIRTableGen RecordKeeper / Operator
  -> OpSchema
  -> 通用构造器（OperationState 或生成的 schema adapter）
  -> pto.vcvt / pto.vor / pto.vbitcast
```

规则侧只声明绑定，例如：

```text
emit pto.vcvt(src=%src[c], mask=%v1, part=EVEN) -> %out[c]
```

通用构造器按 ODS 名称绑定 `input <- src`、`mask <- mask`、`part <- EVEN`，把 `rnd/sat` 从规则环境填入或留空，再以 result rule 提供结果类型。未绑定的必需 operand、未知 attr、类型约束不匹配都应在生成期报错。

## 需要新增的声明，而不是逐 op C++ 分支

ODS 已提供 op schema；VMI 规则 TD 仍需提供规则特有信息：

- pattern 中使用哪个 ODS mnemonic；
- 每个 ODS operand/attr 的来源（规则值、binding fact、常量或空）；
- result type 的来源/推导；
- 是否允许 identity、是否需要额外规范化节点。

这些可以成为 `emitExpr` 的统一 named binding 语法，或独立的 `VMIEmitOp` record。它们不应再编码成 `VMIPrimitiveBuilder::Vcvt/Vor/Bitcast` 的逐 op C++ `switch`。

## 保留的通用语义

通用 emitter 仍需实现循环展开、事实/布局推导、结果槽检查、`Pset` 按 bits 选择 `pset_b8/b16/b32`，以及 bitcast identity 规范化。这些是规则解释器语义，不是 ODS builder 的职责。

## 后续实施顺序

1. 在 `pto-tblgen` 增加可选的 `MLIRTableGen` backend，输出 `VMIODSOpSchema.gen.inc`；
2. 用 schema 对现有 `VMIPrimitiveRegistry` 做 name/arity/result/attr/type constraint 校验；
3. 将一条 `Vcvt` `emitExpr` 改为 named binding，并由通用 `OperationState` 路径构造；
4. 对 `Vor`、`Vbitcast` 做同样迁移并比较 IR/golden；
5. 删除 registry 中重复 schema 与逐 op dispatch，保留通用规则语义。

本轮原型未改产品代码，因此没有行为或 ABI 变化。
