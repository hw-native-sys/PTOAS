<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 结构桥合同：`pack` / `unpack`

## 结论

`pto.vmi.pack` 和 `pto.vmi.unpack` 是 VMI 到 OneToN VPTO 转换使用的内部物化桥，
不是用户语义 root，也不描述一个可供 layout solver 选择的物理算法。ODS 定义在
`include/PTO/IR/VMIOps.td` 的 `VMIUnpackOp`/`VMIPackOp`：前者把一个逻辑 VMI
value 投影为 variadic physical parts，后者把 variadic physical parts 聚合为一个
逻辑 VMI value。两者的合法性由 OneToN 转换得到的实际 part 数决定。

因此它们不应新增 `patterns/pack.py` 或 `patterns/unpack.py`，也不应进入
`DEFAULT_ROOTS` 或 `OWNED_ROOTS`。两者仍保留在 126 个 ODS root 审计清单，
归类为公共结构基础设施，独立验收。语义 root 的 VMIPAT fragment
只声明逻辑 ODS operands/results；通用实例化层负责按生成的 arity 插入、消除和
验证结构桥。仍需迁移的是桥前后的公共 OneToN 结构转换接口，而不是为每个
`N/T/layout` 复制 identity 图。

## 源码锚点

* `include/PTO/IR/VMIOps.td:720`：ODS 的 variadic `parts`/single `result` 形状。
* `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp` 的
  `materializeVMIToVPTO`/`materializeVPTOToVMI`：分别创建 `VMIUnpackOp` 和
  `VMIPackOp`，说明它们是转换物化，而不是输入 VMI 语义。
* `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp` 的
  `lowerUnpackParts`/`lowerPackParts`：只做 part 数检查、flatten 和 identity
  forwarding。
* `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` 的
  `OneToNVMIRuleUnpackOpPattern`/`OneToNVMIRulePackOpPattern`：当前唯一的结构桥
  emitter；规则键是共享的 `*`，不读取 layout token。

## 实测验证

在工作树 `/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon` 执行：

```sh
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output /tmp/pack-unpack-arity.inc \
  --output /tmp/pack-unpack-patterns.inc \
  --summary /tmp/pack-unpack-summary.json
```

输出为 `VMIPAT_OK rules=136141 ops=703`；摘要统计 `pto.vmi.pack 0`、
`pto.vmi.unpack 0`。这不是遗漏：生成器的 `Graph` 只为语义 root 注册 ODS 图，
而转换过程自动产生的结构桥不在 `register_rules` 中。

### 2026-11-10 复核纠正

此前把 constant/add/memory_footprint 三个测试中的 unpack 描述为“自动产生”是错误结论。
这些 lowering-only 输入本身手写了 unpack；在其前面额外加入 layout assignment，
违反现有阶段合同，不能用于证明正常编译链缺少 bridge relation。

OneToN 的 materializeVPTOToVMI/materializeVMIToVPTO 仅注册在
VMIToVPTOConversionInternals.cpp 的 converter 中。VMILayoutAssignment.cpp
在分配结束调用 validateVMILayoutAssignedIR；其不允许物理化前存在 pack/unpack。
实测给 planner 临时增加 bridge relation 后，三个输入均到达并触发：

    VMI-PASS-INVARIANT: VMI pack/unpack helper appears before VMI-to-VPTO physicalization

日志位于 .scratch/bridge-{constant,add,memory_footprint}.log；临时 planner 分支已撤销。
正确正例须从 logical ABI 参数、语义 op、call/return 开始，执行 assignment→VPTO，
由 OneToN 在物理化期间处理桥。提前手写 bridge 应作为阶段拒绝测试。
因此不增加虚假的 bridge layout 候选，也不删除现有 stage invariant。

## 迁移边界

1. 每个语义 root 必须从同一个 VMIPAT 图生成 relation、arity、cost 和 lowering。
2. OneToN 结构桥保留为通用 C++ 转换基础设施；其 part-count 合同只能调用生成的
   arity，不得按 root 写隐式 layout/发射分支。
3. 严格验收必须包含自动插入 pack/unpack 的跨 op 链；“语义 root 单独生成成功”
   不能算端到端完成。
4. 只有在所有消费者都能通过公共桥完成 assignment→VPTO 后，才删除旧 root 的
   layout relation、cost 和 physical emitter。结构桥本身保留在 126 个 ODS root 中。
