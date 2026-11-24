<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 第一阶段：mask 默认连续子集实测记录

生成器为 `mask_and`、`mask_or`、`mask_xor`、`mask_not` 产生 contiguous 规则，覆盖
`b8/b16/b32` 的合法完整 chunk。在显式 trial 路径执行：

```text
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt -j1
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv \
  test/lit/vmi_new/vmi_vmipat_mask_logic_trial.pto \
  test/lit/vmi_new/vmi_bitwise_interface_split.pto
```

完整矩阵用例与原有 mask 回归均通过。对完整矩阵运行旧统一 lowering 和 VMIPAT trial
后，规范化 MLIR 输出均为 2237 字节且 `cmp` 返回 0；生成规则的物理 arity、`PAT_ALL`
predicate setup 和 `pand/por/pxor/pnot` 语义操作逐 chunk 对齐。因此四个 root 的
contiguous、b8/b16/b32（合法 N）子集已加入 `DEFAULT_ROOTS`。非 contiguous 或未生成的
签名继续走旧 C++ fallback，不能据此宣称 root 全覆盖，也不删除 fallback。
