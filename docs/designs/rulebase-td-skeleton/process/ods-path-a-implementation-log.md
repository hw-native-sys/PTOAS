<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
# 路径 A 第一阶段实现记录

> 历史实现记录：文中的 `-gen-vmi-ods-bindings` 与
> `ptoas-vmi-ods-bindings` 是当时的可选试验目标，现已移除。当前产品保留
> `-gen-ods-op-schema` 与 `-gen-vmi-static-group-slot-widen`；后者只读取
> PTO ODS 和独立静态物理图，不再读取旧 cast rule TD。

## 已实现

新增 `-gen-vmi-ods-bindings` backend 与 `VMIODSBindings.td` bridge。第一条迁移
entry 为 `R_XF_16_32_LS2_C`，声明 `pto.vcvt` 的 `input/mask` 操作数、`result`
结果和 `part` 属性。生成器用 MLIR `Operator` 记录校验这些名字，输出
`VMIODSBindings.gen.inc`；旧 `emitExpr`/VMI 表仍保持原路径。

`pto-tblgen` 新增可选 backend `-gen-ods-op-schema`。它直接使用 MLIR 19 的 `mlir::tblgen::Operator` 和 `RecordKeeper`，读取 `PTOOps.td` 聚合得到的 PTO ODS records，输出 `PTOODSOpSchema.gen.inc`。每个 op 的 schema 包含：

- 完整 operation name（例如 `pto.vcvt`）和 C++ class name；
- operand/result 名称、ODS constraint 名称、optional/variadic 标志；
- attribute 名称、attribute constraint、optional/default 标志和值。

新增 `PTOAS_ENABLE_ODS_SCHEMA_GEN` CMake 选项，默认 `OFF`。打开时提供 `ptoas-ods-op-schema` 目标；它只生成独立 schema artifact，不接入 VMI emitter，不改变默认 ODS/VMI 生成行为或 ABI。

## 实测命令与结果

```bash
ninja -C .work/build-recon ptoas-vmi-ods-bindings
ninja -C .work/build-recon ptoas-vmi-rule-tables
```

输出包含：
`R_XF_16_32_LS2_C -> pto.vcvt -> VcvtOp`，entry count 为 1；VMI 既有 8 类
`.gen.inc` 全部生成成功。

```bash
cmake -S .work/upstream-port/workspaces/port-upgrade-recon \
  -B .work/build-recon -G Ninja -DPTOAS_ENABLE_ODS_SCHEMA_GEN=ON
ninja -C .work/build-recon ptoas-ods-op-schema
```

结果：退出码 0，生成 `.work/build-recon/lib/PTO/Transforms/ods-schema/PTOODSOpSchema.gen.inc`，6,895 行；包含：

```text
pto.vbitcast -> VbitcastOp, 1 operand, 1 result, 0 attrs
pto.vcvt     -> VcvtOp,     2 operands, 1 result, 3 attrs
pto.vor      -> VorOp,      3 operands, 1 result, 0 attrs
```

构建过程中发现并修复了 CMake 多路径 include 展开问题：`LLVM_INCLUDE_DIRS`/`MLIR_INCLUDE_DIRS` 必须逐路径生成 `-I` 参数，否则后续路径会被 `pto-tblgen` 当作额外位置参数。

关闭选项后重新配置并运行 `ninja -C .work/build-recon pto-tblgen` 成功，证明旧生成链保持可用。

## 审查边界

本阶段只证明 ODS schema backend 和构建接线，不声称已经完成通用 `OperationState` 发射。下一阶段应增加 schema 消费者，先迁移一条 `Vcvt` pattern，并以旧路径生成的 VPTO IR/golden 做等价性比较；通过后再迁移 `Vor`/`Vbitcast`，最后删除 registry 中重复 schema 和逐 op dispatch。

## 变更文件

- `tools/pto-tblgen/PTOODSOpSchemaEmitter.{h,cpp}`：ODS schema backend；
- `tools/pto-tblgen/pto-tblgen.cpp`：backend 注册；
- `tools/pto-tblgen/CMakeLists.txt`：MLIRTableGen 依赖；
- `lib/PTO/Transforms/CMakeLists.txt`：可选生成目标；
- `CMakeLists.txt`：选项 `PTOAS_ENABLE_ODS_SCHEMA_GEN`；
- 本记录文档。
