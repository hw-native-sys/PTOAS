<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# 多指令与多物理值规则的业界做法（2026-10-12）

## 问题与评判标准

现有 `VMIStaticPhysicalGraph` 证明了 cast 和四路交错可以走同一生成器，
但单条规则必须写 `onceNodes/bodyNodes`、每个输入/输出的 `indices`、
结果类型符号等。这里评判的是**规则作者的负担**，不是生成器行数。
简化必须保留可见的数据流和物理 chunk 对应关系；不能让 C++ 根据规则名
补出隐含的连接策略。下列资料来自公开项目源码/官方文档，均在本日访问。

| 系统 | 规则作者直接写什么 | 多值/展开怎样处理 | 对本项目的边界 |
| --- | --- | --- | --- |
| LLVM GlobalISel | `match`/`apply` 的机器指令 DAG；legalizer 先把不合法操作、类型整形成可选择的 MIR | `G_MERGE_VALUES` / `G_UNMERGE_VALUES` 是显式 IR；选择器读整形后的 MIR | 借鉴“先整形再选择”；其 MIR 规则不是直接可用的 MLIR OneToN 模式 |
| MLIR TableGen DRR | ODS op 组成的 `Pattern<source, [results]>`；`$name__N` 引用第 N 个结果 | 支持多结果替换，但文档明确列出 variadic 打包/拆包、嵌套多结果和 loop nest 的局限 | 适合固定物理图；不能宣称它直接解决 VMI 物理 chunk 展开 |
| MLIR PDLL | 命名结果 `op.resultName`、`ValueRange`/`TypeRange`、多个 rewrite 操作；可 AOT 编译 | 比 DRR 易读；需要时可调用 native rewrite | 更适合研究规则表面写法；原生 `OneToNConversionPattern` 的 operand/result mapping 尚无直接适配证据 |
| Cranelift ISLE | 带类型的 term rewrite、`let`、显式取 high/low 物理寄存器 | CLIF 访问声明由 meta generator 生成；ISA 指令与 SSA 表示由 `inst.isle` 桥接；编译为 Rust | 证明规则可明写物理拆分又保持可读；引入另一门语言和 Rust 工具链不可直接照搬 |
| MLIR Vector | `vector.interleave` / `deinterleave` 把语义保留成 IR op | 通用 unroll pattern 用 extract/insert 逐位置展开；另有 shuffle lowering | 借鉴可检查的中间表示；不是把 `pto.vintlv` 的物理 chunk 关系藏进 builder |
| GCC machine description | RTL `define_insn`、`define_split`、`define_expand` | split 可输出多条指令；expand 允许手写 C 生成 | 多指令能力确实存在，但 C 逃逸正是我们要避免的规则作者负担 |

## 可直接核对的例子

1. [GlobalISel Pipeline](https://github.com/llvm/llvm-project/blob/main/llvm/docs/GlobalISel/Pipeline.md) 把 legalizer 与 instruction selector 分开；
   [Legalizer](https://github.com/llvm/llvm-project/blob/main/llvm/docs/GlobalISel/Legalizer.md)
   明列 `G_MERGE_VALUES`、`G_UNMERGE_VALUES`、`G_EXTRACT`。其
   [MIR pattern 文档](https://github.com/llvm/llvm-project/blob/main/llvm/docs/GlobalISel/MIRPatterns.md)
   也注明 `GICombinePatFrag` 的单 root、multi-def 等限制。
2. [MLIR DRR 文档](https://github.com/llvm/llvm-project/blob/main/mlir/docs/DeclarativeRewrites.md)
   的 `Supporting multi-result ops` 给出 `$results__0`；`Strengths and Limitations`
   明确说 op DAG 适合 op→op，难表达 loop nest 和 variadic 打包/拆包。
3. [PDLL 文档](https://github.com/llvm/llvm-project/blob/main/mlir/docs/PDLL.md)
   解释为何从 TableGen DRR 转向更直观的命名结果；同时提供 `ValueRange`
   与 AOT C++ 生成。其 native rewrite 章节仍展示了必须注册或内嵌 C++ 的
   逃逸口。当前 [OneToN pattern API](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Transforms/OneToNTypeConversion.h)
   则另外提供 `operandMapping/resultMapping` 给专门的 C++ callback。
4. [Cranelift ISLE 集成文档](https://github.com/bytecodealliance/wasmtime/blob/main/cranelift/docs/isle-integration.md)
   说明生成 CLIF 访问声明、纯 SSA 规则和 `inst.isle` 桥接。
   [x64 的 i128 加法规则](https://github.com/bytecodealliance/wasmtime/blob/main/cranelift/codegen/src/isa/x64/lower.isle)
   明写 `ValueRegs` 的 0/1 两半、`iadd128` 的四个输入，随后以
   `with_flags(add, adc)` 串联；物理对应关系在规则里可见。
5. [Vector Interleave ODS](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/Vector/IR/VectorOps.td)
   声明抽象交错语义；[LowerVectorInterleave.cpp](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/Vector/Transforms/LowerVectorInterleave.cpp)
   用位置迭代器展开为 extract/interleave/insert，或降为静态 shuffle mask。
6. [GCC `md.texi`](https://github.com/gcc-mirror/gcc/blob/master/gcc/doc/md.texi)
   说明 `define_expand` 可直接调用 `emit_insn()`，`define_split` 可供
   多指令输出；它没有消除过程式 escape hatch。

## 对 PTOAS 的结论

- **数据流**：ODS DAG / PDLL / ISLE 都提供比当前七列表规则更自然的显式
  def-use 写法；`vintlv` 的两个结果应直接按 ODS 结果名或等价的明确引用连接。
- **物理映射**：现有 ODS 只定义单个 `pto.vcvt`、`pto.vintlv` 的签名，
  不包含 VMI `sourceParts` 的拆分、组交错与结果拼接。任何方案都必须
  在 TD、模式源语言或可检查的中间 IR 里显式放置这层事实。
- **优先研究**：先验证“显式物理化表示 + 现成 op pattern”能否在不新增
  逐规则 C++ 构造逻辑的条件下，同时覆盖 cast 的共享 mask 和 intlv
  的四节点、双结果、跨 chunk 连接。对比 PDLL 与原生 DRR 的规则正文长度、
  OneToN 适配代码量、调试性和 ABI；保留现有原型作对照。
- **已查明部分边界**：本地 LLVM 19 的普通 PDL replace 不调用
  `OneToNPatternRewriter::replaceOp` 的 `resultMapping` 重载；真实 ODS
  variadic 组不能在 PDLL 中用 `[0]` 直接索引。实测见
  [真实 VMI root 的 PDLL 边界](real-vmi-root-pdll-boundary.md) 与
  [真实中介 op 试验](real-bridge-op-trial.md)。PDLL 经通用 bridge 与
  `OneToNPatternRewriter`、`OneToNTypeMapping` 协作的产品路径尚未验证。
  若仍需通用桥，必须在原型中证明桥只传递显式映射，不解释规则名，
  且用户能从规则正文读出 cast 与 intlv 的完整数据流。
