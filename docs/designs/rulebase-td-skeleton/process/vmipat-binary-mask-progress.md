<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository for the full text of the License.
-->

# VMIPAT 二元显式 mask 覆盖进展

本次改动修复了生成器对 ODS `Variadic<...>:$mask` 的绑定限制。二元 VMI
op 的 mask 是可选的 variadic operand；无 mask 时规则仍只有两个数据源组，
有 mask 时规则增加一个 mask 源组。生成器不增加 C++ 专用 lowering 分支，
物理 mask 与数据 chunk 按位置配对并由同一 ODS 图校验。

实测命令：

```text
python3 -B tools/vmipat-gen/vmipat_gen.py \
  --ods-json .work/build-recon/vmipat/PTOOps.json \
  --arity-output /tmp/mask-a.inc --output /tmp/mask-p.inc \
  --summary /tmp/mask-s.json
VMIPAT_OK rules=1305 ops=709

ninja -C .work/build-recon pto-test-opt -j1
status=0

pto-test-opt test/lit/vmi_new/vmi_vmipat_binary_mask.pto \
  -vmi-lower-unified-to-legacy -vmi-layout-assignment \
  -vmi-to-vpto -verify-each
status=0
```

`vadd` 的 `128xf16 + b16` 生成一条 `pto.vadd`；`vdiv` 的 `128xf32 + b32`
展开为两条 `pto.vdiv`，均无 `pto.vmi.*` 残留。当前覆盖仍限于 contiguous
布局和已列出的 element count/type；显式 `pmode`、非 contiguous 布局及其余
ODS 合法类型尚未完成旧新语义图对账，因此不能退役二元族旧 fallback。
