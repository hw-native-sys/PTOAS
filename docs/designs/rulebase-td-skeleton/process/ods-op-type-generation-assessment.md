<!-- Copyright (c) 2026 Huawei Technologies Co., Ltd. -->
# ODS 生成 op/type 定义评估（实测，基线 `efbb5dde3626cf772996ffba623ce1211d75bd9f`）

1. **可生成（op）**：`PTOOps.td` 聚合 `VPTOOps.td`；ODS 可给出 mnemonic、命名 operands/roles、结果个数与名称、属性名/类型、result type constraint（锚点：`include/PTO/IR/VPTOOps.td:1784-1798,2869-2884`；MLIR `Operator` 记录）。
2. **可生成（type）**：TypeDef 可给出 C++ 类型名、mnemonic、参数及 interface（`VPTOTypeDefs.td:23-45`）；标量/packed 类型名与 mnemonic 可给出（`PTOTypeDefs.td:381-440`）。
3. **只能部分投影**：VReg 的 `elementCount/elementType`、Mask 的 `granularity` 可映射到元素/粒度；packed 注释与 mnemonic 可提示 packing，但 ODS 没有规范化 `storageBits`、`packedOf/elementOf/viewOf` 字段，不能可靠生成这些关系。
4. **ODS 确实没有**：builder 策略、`typeRule`、EDL role/slot 语义、布局/发射语义、`VMIFact`（activeLanes/lanesPerPart/slots/bits/packed）、DAG/Plan；证据：`ods-isolation-findings.md:3-10`、`vmi-emission-plan-language-design.md:2.2`。
5. **路径 A（推荐，后续替换）**：给 `pto-tblgen` 链接 `MLIRTableGen`、加入 `MLIR_INCLUDE_DIRS`，backend 迭代 `mlir::tblgen::Operator/TypeDef`；代价是 MLIR 依赖、standalone 配置与 `pto.vcvt`→`Vcvt` 命名映射；生成 metadata `.gen.inc` 可与现有 8 类并存，策略表仍手写。
6. **路径 B（可行但不推荐）**：消费 `mlir-tblgen` 输出；若消费 `--gen-op-*`/`--gen-typedef-*` 文件才需要解析生成的 C++，而 `--print-records` 可避免 C++、但只是无稳定 schema 的 TableGen 文本记录；两者都易受版本/格式漂移影响，另有临时文件依赖；仍需同样的命名映射与 `.gen.inc` 合并规则。
7. **路径 C（立即可做）**：生成 ODS↔VMI 投影/交叉校验表（name、arity、operand/result constraints、attrs）；成本最低、无需改变生成器默认行为，可先发现漂移再替换 registry 元数据，不能生成 builder/typeRule/layout/Plan。
8. **最小验证命令**：`mlir-tblgen --gen-op-defs include/PTO/IR/PTOOps.td -I include -I $LLVM/build-shared/include -I $LLVM/mlir/include -I $LLVM/build-shared/tools/mlir/include > /tmp/ptoas-ods-check/PTOOps.cpp.inc`；退出 0，192712 行；输出含 `VcvtOp::build(... input, mask, rnd, sat, part)`（实测行 91913）。
9. **类型验证命令**：`mlir-tblgen --gen-typedef-defs include/PTO/IR/PTOTypeDefs.td ... > /tmp/ptoas-ods-typecheck/PTOTypeDefs.cpp.inc`；退出 0，1056 行，含 `VRegType/MaskType/HiF8Type/F4E1M2x2Type`；未出现 packed 关系字段（实测）。
10. **结论**：能用既有 ODS 生成 op schema 与部分 type 壳/约束；不能用 ODS 单独重造 VMI primitive/typeRule 或布局发射定义，附录 A 的 `VMIType/VMIPrimitive/VMIFact/DAG/Plan` 仍需本层。
11. **迁移路径**：先生成 C 表并在构建期对 registry 做 name、arity、结果数、attrs、约束交叉校验；保持现有 8 类 `.gen.inc`、ABI 与 builder/typeRule 不变；通过后再把 registry 的重复 schema 改为生成引用。
12. **验证范围**：本次仅新增本报告与 `/tmp` scratch 输出，未改 TD、生成器或默认构建；无法由 ODS 推导的字段标为“本层保留”。
