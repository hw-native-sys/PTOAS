<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# Pattern 聚合 lowering 与 layout 契约

> 状态：以下是目标契约，不是已接通的 PDLL lowering。此前用
> `pto.lowering.demo_extf4` / `demo_channel_split4` 代替真实 VMI root 的演示
> 已撤回；真实 ODS root 与 OneToN 接口的实测见
> [真实 VMI root 的 PDLL 边界](real-vmi-root-pdll-boundary.md)。

## 目的

`VMILayoutSupport` 不应继续作为一份独立的“支持表”。它与实际 lowering 分开维护，
所以同一形状可能在 allocator 中被判定合法，却没有对应的发射 DAG，或 lowering 能发射
却没有候选 layout。本契约把一条 pattern 定为唯一事实源；旧 support API 只能在迁移期
由这份事实生成兼容投影，最终删除。

## 一条 pattern 必须包含的四部分

```text
Pattern {
  match:      VMI op、元素位宽、输入/输出 layout 谓词、形状谓词
  graph:      真实 ODS op 的 DAG（节点、SSA 边、属性、结果顺序）
  physical:   logical port -> OneToN source/result range 的静态连接规则
  layouts:    一个或多个 {input port layout, output port layout, priority, cost}
}
```

`graph` 决定实际会创建哪些 VPTO op；`physical` 只描述如何把 lowering 已经提供的
`ValueRange` 接到 DAG，不重新计算 physical arity；`layouts` 同时供 allocator 枚举、
verifier 校验和 lowering 选择。任何只有 `layouts` 没有 `graph` 的行不再是可执行
pattern；任何只有 `graph` 没有 `layouts` 的行不能进入 layout allocator。

## 两个真实例子

下述 `graph` / `physical` 是待实现的目标形状，不能据此宣称相应 PDLL pattern
已在 PTOAS pass 中执行，或其 layout 候选已由 pattern 自动生成。

### `vcvt`

现有 `R_XF_16_32_LS2_C`（`VMICastConvertRules.td:106`）已经具备大部分聚合信息：

```text
match:    op=extf, bits=16->32, src=ls(2), dst=c
graph:    pto.pset_b16; ForEach<ResultChunks> pto.vcvt(part=EVEN)
physical: vcvt.src[c] = sourceParts[c]; vcvt.result[c] = resultTypes[c]
layouts:  (ls(2), c, priority=normal, cost=0)
```

这里 `srcLayout`/`dstLayout` 与 DAG 在同一条 TD 记录中；生成器可以同时产生静态发射
计划和 `VMICastLayoutFact` 投影。现有 `VMIRuleSolver.gen.inc` 中的同一关系
`bits<16>(), bits<32>(), ls(2), c()`（生成文件第 24 行）只能作为迁移期对账结果，
不能继续作为第二份手写事实。

### `channel_split`

当前 `R_CHSPLIT_S`（`VMIMemoryRules.td:268`）只有 `resultLayout="*"` 和
`procedure="ChannelSplit"`；真正的约束和 lowering 分散在：

* ODS verifier：`VMIArith.cpp:386` 要求结果 contiguous，源为 contiguous 或
  `deinterleaved(channels)`；
* lowering：`VMIToVPTOPatternInternals7.cpp:17` 调用
  `materializeDataLayoutConversion`；
* layout allocator：`VMILayoutAssignment.cpp:1515` 和 planner 的 channel-split 分支。

迁移后的单条 pattern 应把这些内容合并为：

```text
match:    op=channel_split, channels = N/M >= 2 derived from the op ports
graph:    channel_split bridge -> (vdintlv/vintlv parity DAG chosen by layout)
physical: sourceParts[i] -> resultParts[i] for contiguous C>=8;
          C=2/4 dC source -> contiguous results is a direct forward;
          short sources pad with the last source part and share repeated
          pure subproblems instead of copying one vdintlv tree per leaf
layouts:  (c, c) for every legal C; (d(2), c)/(d(4), c) only for C=2/4.
          Other legal placements compose with the generic ensure_layout
          relation at the boundary, not a channel-specific layout rule.
```

这里的 `bridge` 不是新的 PTO 公共 op；它首先表示 pattern 的物理端口契约。
若采用中介 op 路径，必须把它实现为真实内部 ODS op，由通用 OneToN 转换创建，
再由 pattern 消去，不能只用模拟 ODS 代替产品验证。若某个 layout 需要真实重排，
DAG 必须列出真实 `pto.vdintlv`/`pto.vintlv` 节点，生成器不能只写一个
“support=true”标志再让 C++ 按规则名猜测。

## 生成与迁移边界

`pto-tblgen` 已能在同一 `RecordKeeper` 读取 PTO ODS 和 VMI rule records；因此可从
同一 pattern 生成：

1. ODS 节点的整数 op/operand/result/attribute 索引和拓扑序；
2. `OneToN` 端口连接与结果排列检查；
3. layout candidate/fact 表和 lowering legality verifier；
4. 过渡期的 `VMILayoutSupport` 兼容函数。

运行时只绑定 `adaptor.getSource()`、`getConvertedResultTypes()` 和当前 `Value`，
不解析字符串、不重新求 arity、不按 `Vcvt`/`ChannelSplit` 名称分支。`layouts` 中的
候选数量可以大于一，allocator 仍按 cost/priority 选择一个关系。

## 删除 `VMILayoutSupport` 的迁移顺序

1. **影子生成**：为每条可执行 pattern 生成 `PatternLayoutFact.gen.inc`，同时保留旧
   support 查询；逐条比较候选集合、优先级、cost 和 lowering trace。
2. **单一查询入口**：让 planner/assignment 只调用 pattern registry；旧
   `VMILayoutSupport` 改为由 registry 生成的兼容适配器，不再有独立表格。
3. **规则覆盖**：先迁移 `vcvt`，再迁移 `channel_split`、`channel_merge` 和
   interleave；每条 pattern 必须通过 ODS DAG、OneToN slot 和最终 IR 对账。
4. **删除旧表**：所有调用点切到 registry 后，删除 `VMILayoutSupport*Tables.inc`、
   solver query 的重复匹配代码和仅为这些表保留的 API；保留通用 layout 数据类型，
   不改变 ABI 或已生成 VPTO 指令序列。

## 当前验证锚点

* `docs/designs/rulebase-td-skeleton/process/pdll-bridge-op-probe.md`：
  模拟 ODS 的语法/数据流实验；不验证真实 VMI root 的 OneToN lowering。
* `docs/designs/rulebase-td-skeleton/process/real-vmi-root-pdll-boundary.md`：
  真实 ODS root 编译实验，以及普通 PDL replace 与 OneToN replacement 的边界。
* `docs/designs/rulebase-td-skeleton/process/ods-structured-shadow-next-step.md`：
  `pto-tblgen` 直接读取 ODS/VMI `RecordKeeper`，以及 `vcvt`/`vor` 的 OneToN 对账。
* `include/PTO/Transforms/VMILayoutSupport.h:75-170`：现有 fact 结构可作为过渡期
  输出类型，但不再是事实来源。

本文件只新增设计记录；没有修改默认生成器、TD、产品代码或 ABI。
