<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software; you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. See LICENSE in the root of the software repository.
-->


# VMIPAT root 注册与默认接线快照（native606）

> 2026-11-18 更新：`pto.vmi.shuffle` 已删除；下文涉及该 op 的数量和状态仅为历史快照。当前删除范围与验证见 [shuffle 退役记录](vmipat-shuffle-retirement.md)。


数据来自 native592 Python/ODS 注册审计及 native594 实际 relation 筛选条件审计。
126 个 ODS root，101 个直接注册 root，905615 条 pattern；904824 条默认 lowering/relation 双启用，791 条 constant 双禁用。
**这些数量只证明注册与接线，不证明合法域完整、默认编译通过或运行时正确。**

已有 catalog SHA256：`7690dee9b6733506586b88a245ab686c13eaaf2fa11725cd2c9b444d30f47b37`。native578 正式重建已在 native623 完成（session7351 RC0）；native612 重建 catalog 的 SHA 与上述一致。native623 正式工具的17项边界检查和成本测试通过，仍不代表全域验收。
证据：`.scratch/native592-root-audit/{registration.json,effective-gates.json,effective.log}`；具体家族验收见 [迁移计划](vmipat-full-migration-plan.md)。

| ODS root | 注册数 | 默认 lowering | 默认 relation | 当前路径 |
|---|---:|---:|---:|---|
| `pto.vmi.active_prefix_index` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.andi` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.bitcast` | 28841 | 28841 | 28841 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.broadcast` | 28476 | 28476 | 28476 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.channel_merge` | 725 | 725 | 725 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.channel_split` | 725 | 725 | 725 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.cmpf` | 4068 | 4068 | 4068 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.cmpi` | 10170 | 10170 | 10170 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.compress` | 2825 | 2825 | 2825 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.compress_store` | 2825 | 2825 | 2825 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.constant` | 4859 | 4068 | 4068 | VMIPAT；owned，仅表示无旧 emitter fallback；791 条属性合同未批准，双禁用 |
| `pto.vmi.constant_mask` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.create_group_mask` | 996 | 996 | 996 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.create_mask` | 16362 | 16362 | 16362 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.deinterleave_load` | 417 | 417 | 417 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.ensure_layout` | 53121 | 53121 | 53121 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.ensure_mask_granularity` | 17667 | 17667 | 17667 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.ensure_mask_layout` | 5889 | 5889 | 5889 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.expand_load` | 5760 | 5760 | 5760 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.extf` | 462 | 462 | 462 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.extsi` | 112 | 112 | 112 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.extui` | 448 | 448 | 448 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.fptosi` | 3516 | 3516 | 3516 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.fptoui` | 624 | 624 | 624 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.gather` | 3616 | 3616 | 3616 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_broadcast` | 54450 | 54450 | 54450 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_broadcast_load` | 18062 | 18062 | 18062 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_iota` | 4374 | 4374 | 4374 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_load` | 23924 | 23924 | 23924 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_addf` | 4356 | 4356 | 4356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_addi` | 13098 | 13098 | 13098 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_maxf` | 4356 | 4356 | 4356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_maxi` | 13068 | 13068 | 13068 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_minf` | 4356 | 4356 | 4356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_reduce_mini` | 13068 | 13068 | 13068 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_slot_load` | 1728 | 1728 | 1728 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.group_store` | 34096 | 34096 | 34096 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.interleave_store` | 417 | 417 | 417 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.iota` | 5670 | 5670 | 5670 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.load` | 7958 | 7958 | 7958 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.mask_and` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.mask_not` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.mask_or` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.mask_xor` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.masked_load` | 8100 | 8100 | 8100 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.masked_store` | 8730 | 8730 | 8730 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.not` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.ori` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.pack` | 0 | 0 | 0 | 结构桥接，独立验收 |
| `pto.vmi.pge` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.plt` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.pset` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.reduce_addf` | 4520 | 4520 | 4520 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.reduce_addi` | 13560 | 13560 | 13560 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.reduce_maxf` | 4520 | 4520 | 4520 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.reduce_maxi` | 13560 | 13560 | 13560 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.reduce_minf` | 4520 | 4520 | 4520 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.reduce_mini` | 13560 | 13560 | 13560 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.scatter` | 6780 | 6780 | 6780 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.select` | 1356 | 1356 | 1356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.shuffle` | 332993 | 332993 | 332993 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.sitofp` | 142 | 142 | 142 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.store` | 7666 | 7666 | 7666 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.stride_load` | 5676 | 5676 | 5676 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.stride_store` | 6278 | 6278 | 6278 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.truncf` | 8315 | 8315 | 8315 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.trunci` | 1124 | 1124 | 1124 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.unpack` | 0 | 0 | 0 | 结构桥接，独立验收 |
| `pto.vmi.vabs` | 1356 | 1356 | 1356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vadd` | 2712 | 2712 | 2712 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vaddc` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vaddcs` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vadds` | 1356 | 1356 | 1356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vand` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vaxpy` | 226 | 226 | 226 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vbrc` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcadd` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vchist` | 112 | 112 | 112 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vci` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcmax` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcmin` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcmp` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcmps` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vcvt` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vdhist` | 112 | 112 | 112 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vdintlv` | 354 | 354 | 354 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vdiv` | 452 | 452 | 452 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vexp` | 452 | 452 | 452 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vexpdif` | 41 | 41 | 41 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vgather` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vgatherb` | 0 | 0 | 0 | 用户明确不支持；物理 op 保留 |
| `pto.vmi.vinterpret_cast` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vintlv` | 354 | 354 | 354 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vln` | 452 | 452 | 452 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vload` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vlrelu` | 226 | 226 | 226 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmax` | 2712 | 2712 | 2712 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmaxs` | 1356 | 1356 | 1356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmin` | 2712 | 2712 | 2712 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmins` | 1356 | 1356 | 1356 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmul` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmula` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmull` | 18 | 18 | 18 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vmuls` | 904 | 904 | 904 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vneg` | 2486 | 2486 | 2486 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vnot` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vor` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vprelu` | 226 | 226 | 226 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vrelu` | 678 | 678 | 678 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vscatter` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vsel` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vselr` | 3381 | 3381 | 3381 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vshl` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vshls` | 1017 | 1017 | 1017 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vshr` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vshrs` | 1017 | 1017 | 1017 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vsqrt` | 452 | 452 | 452 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vsstb` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vstore` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vsub` | 2712 | 2712 | 2712 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vsubc` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vsubcs` | 339 | 339 | 339 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vunzip` | 9918 | 9918 | 9918 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.vxor` | 0 | 0 | 0 | 统一层规范化；目标路径须单独验收 |
| `pto.vmi.vzip` | 9918 | 9918 | 9918 | VMIPAT；owned，仅表示无旧 emitter fallback |
| `pto.vmi.xori` | 2034 | 2034 | 2034 | VMIPAT；owned，仅表示无旧 emitter fallback |
