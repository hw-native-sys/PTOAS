<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Lowering 专用端口 op

固定端口桥接统一位于 `PTOLoweringOps.td`：`pto.lowering.part1/part2/part4`
将一个带 layout 的逻辑 VMI vreg 映射为 1/2/4 个物理 vreg；
`pto.lowering.pack1/pack2/pack4` 按显式操作数顺序进行反向桥接。
六个 op 均校验实际物理 arity、元素类型和物理载体类型，且只在
`vmi-parts-trial` 的 PDLL 重写中使用。它们是降低过程中的 SSA 端口，
不代表新的 VMI 语义或 VPTO 指令，也不计入布局成本。

`VMIParts4Trial.pdll` 使用这些固定端口 op 表达数据流；
`pto-pdll-layoutgen` 将 part 端口映射为 root operand scaffold，
将 pack 的每个操作数按顺序映射为物理图输出。OneToN 转换在同一
pass 内展平并消去桥接 op，最终 IR 不应包含 `pto.lowering.*`。
`packN` 仍产生一个逻辑结果，用于适配 MLIR 19 的 PDLL replacement；
命名和固定 arity 本身没有改变该限制。

既有可变端口 `pto.vmi.pack` 仍由通用 VMI type converter 用作 target
materialization，并非 PDLL 图中的端口。本次迁移不改变这条默认路径。

## vcvt 根规则来源

`VMICvtTrialPatterns.pdll` 现在直接保存 2,320 条固定根规则及其图分发。
`VMIParts4Trial.pdll` 包含它，并提供被多条规则复用的 Rewrite helper。
构建不再使用 `VMICvtTrialPatterns.td`、`llvm-tblgen -dump-json` 或
`gen_vcvt_trial_pdll.py` 生成这些规则。layout 表仍由编译后的 PDLL
投影，因此匹配范围和物理图的来源一致。

`test/lit/vmi_new/Inputs/VMICvtTrialPatterns.json` 是迁移时从旧 TD
导出的只读覆盖快照，供历史矩阵测试核对字段；它不是规则输入。
新增或修改根规则时应编辑 PDLL，并通过 layout 投影与实际 lowering
测试确认对应签名和 VPTO 输出。
早期 process 记录中对 TD 展开流程的描述只反映当时的试验，不再是
当前构建路径。移除这层后，PDLL 没有 `defm/foreach` 批量展开能力，
固定签名目前逐条列出；后续若需减少重复，应先明确可审查的规则来源
和数据流表达，再决定是否引入新的批量机制。
