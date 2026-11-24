<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in
# compliance with the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
-->

# VMIPAT 第一阶段：shift/carry 实测记录

## 生成器闭环

在工作树 `.work/upstream-port/workspaces/port-upgrade-recon` 中执行：

```text
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon \
  vmipat/VMIPATPatterns.gen.inc vmipat/VMIPhysicalArity.gen.inc
```

结果为 `VMIPAT_OK rules=1605 ops=709`。当前生成摘要中，`pto.vmi.vshl` 与
`pto.vmi.vshr` 各有 36 条规则；`vaddc`、`vsubc`、`vaddcs`、`vsubcs`
各有 9 条规则。生成条目只证明 Python 图、ODS schema、物理 arity 和 C++
片段可以同时生成，不等价于默认 lowering 已迁移。

## 最小真实试验

`/tmp/vmipat_shift_carry.pto` 包含两个真实 VMI root：带显式 predicate 和
`pmode="zero"` 的 signless `i32` `vshl`，以及 signless `i32` 双结果
`vaddc`。执行：

```text
pto-test-opt /tmp/vmipat_shift_carry.pto \
  -vmi-mask-granularity-assignment \
  -vmi-layout-assignment=ptodsl-vcvt-trial=true \
  -vmi-to-vpto=ptodsl-vcvt-trial=true
```

退出码为 0。输出包含：

```text
pto.vbitcast %arg1 : !pto.vreg<64xi32> -> !pto.vreg<64xsi32>
pto.vshl %arg0, %0, %arg2 : !pto.vreg<64xi32>, !pto.vreg<64xsi32>, !pto.mask<b32> -> !pto.vreg<64xi32>
%result, %carry = pto.vaddc %arg0, %arg1, %arg2 : !pto.vreg<64xi32>, !pto.vreg<64xi32>, !pto.mask<b32> -> !pto.vreg<64xi32>, !pto.mask<b32>
```

同一输入分别执行默认命令
`-vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto` 与上面的
trial 命令，二者都退出 0，规范化 stdout 的 `diff` 为空。该证据证明这两个
签名在 direct/trial 路径上可执行且图一致；`vaddc` 等 root 在
`VMILowerUnifiedToLegacy` 中没有 legacy 等价物，因此不能把这次结果描述成
legacy-vs-trial 对照。

## 当前迁移边界

- shift 规则只覆盖 verifier 合法的同元素类型 contiguous `iW/siW/uiW`，并在
  VPTO shift-count 不是 signed 类型时显式生成 `pto.vbitcast`；不生成旧的
  混合 signedness 非法格子。
- carry 规则覆盖 `i32/si32/ui32` contiguous、`b32` mask 和多结果顺序；
  物理结果按所有 vector parts 后接所有 carry parts 返回。
- carry 族的四个 root 已加入默认白名单。`vmi_to_vpto_carry.pto` 的四个真实 root
  在默认和显式 trial 路径上均退出 0，规范化 stdout `diff` 为空；`vmi_carry_verifier_invalid.pto`
  保持非法类型、lane count 和 granularity 的 verifier 回归。该切换只覆盖上述 contiguous
  合法签名，未生成的布局和属性仍保留 C++ fallback。
- 默认 root 的切换必须按矩阵文档的五项门槛逐 root 进行，不能用 `1605` 这个
  候选总数替代覆盖率证明。
