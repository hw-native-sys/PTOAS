<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMI root 全量迁移清单（ODS 基线）

## 删除迁移开关后的 ODS/catalog 对账

基线 `557b06b54`：读取实际构建的 `vmipat/PTOOps.json` 与
`VMIPATCatalog.bin`，得到 **125 个 ODS root、100 个 catalog root、574092 条候选**。
Catalog 没有 ODS 之外的 root。输出保存在
`.scratch/post-switch-root-reconciliation.json`；候选数不代表合法域完整性。

| 未直接注册的类别 | root（省略 `pto.vmi.`） | 当前源码依据 |
|---|---|---|
| 规范化入口，共22个 | pge, plt, pset, vand, vbrc, vcadd, vci, vcmax, vcmin, vcmp, vcmps, vcvt, vgather, vinterpret_cast, vload, vnot, vor, vscatter, vsel, vsstb, vstore, vxor | `VMILowerUnifiedToLegacy.cpp:1073` 起逐项 dyn_cast 分发；这些不是另一套 VPTO emitter |
| 结构桥，共2个 | pack, unpack | `VMIToVPTOPatternInternals7.cpp:282` 注册结构转换 |
| 用户明确不支持，共1个 | vgatherb | 保留不支持边界，不新增读取语义 |

当前没有无法归类的缺失 root。此对账只证明入口归属：22个规范化分支的
全类型/属性语义、100个生成 root 的完整合法签名、多维成本与端到端证据
仍需结合端到端证据核实。此前892项非分片回归结果为889通过、3失败；
3项失败已在 `9b6c07f1e` 修复并通过定向回归，不能将原运行记为892通过。
2026-11-19 改用仓库现有测试批量验收：`llvm-lit -j 8 -v <build>/test/lit
--filter '(?i)vmi'` 选中1954项（含现有分片与VPTO目录中的VMI用例）。
本轮结果记录在 `.scratch/vmi-existing-suite-results.json` 与同名 `.log`；
该运行因用户要求不提交重型枚举测试而主动终止，不能作为完整回归通过证据。
随后删除迁移期间添加的分片/全域验收设施，保留常规静态 lit；
E2B、indexed memory、combined layout 的4个保留静态 case 已通过（5.21秒）。
已删除1051个本分支新增的分片入口和26个非分片重型wrapper；专用脚本清理中。
按 `origin/main` 文件清单选出的422个现存VMI case另行回归，
记录为 `.scratch/original-vmi-lit-results.json`：420通过、2失败，324.15秒。
失败为 `vmi_bf16x2_direct_load_vcvt_llvm.pto` 与
`vmi_f4x2_to_bf16x2_vcvt_llvm.pto` 的packed cast指令形态断言，尚未修复。

## 历史盘点

> 2026-11-18 更新：`pto.vmi.shuffle` 已删除；下文涉及该 op 的数量和状态仅为历史快照。当前删除范围与验证见 [shuffle 退役记录](vmipat-shuffle-retirement.md)。


> 历史盘点表：下方“盘点中”、生成器字符串是否出现、旧 fallback 状态不是当前结论。
> 当前源码审计与验收见 [全量迁移计划](vmipat-full-migration-plan.md)。native592 正在重新运行 ODS/注册表对账；没有以历史表判定缺失或完成。

本表由构建时 ODS JSON 生成：`PTOOps.json` 中识别到的 `vmi.*` 根共 **126** 个。
`known` 只表示生成器源码已有 root 字符串，不等于全域覆盖或已接管；最终状态必须经过合同、严格 assignment→VPTO、CLI 和旧实现删除四道门。

| owner 包 | ODS root | 生成器已出现 | 当前状态 |
|---|---|---:|---|
| R construct/reduce | `vmi.active_prefix_index` | 否 | 盘点中 |
| C elementwise | `vmi.andi` | 是 | 盘点中 |
| T conversion | `vmi.bitcast` | 是 | 盘点中 |
| R construct/reduce | `vmi.broadcast` | 是 | 盘点中 |
| L layout/reorder | `vmi.channel_merge` | 是 | 盘点中 |
| L layout/reorder | `vmi.channel_split` | 是 | 盘点中 |
| C elementwise | `vmi.cmpf` | 是 | 盘点中 |
| C elementwise | `vmi.cmpi` | 是 | 盘点中 |
| M2 indexed/compress | `vmi.compress` | 否 | 盘点中 |
| M2 indexed/compress | `vmi.compress_store` | 否 | 盘点中 |
| R construct/reduce | `vmi.constant` | 否 | 盘点中 |
| R construct/reduce | `vmi.constant_mask` | 否 | 盘点中 |
| R construct/reduce | `vmi.create_group_mask` | 否 | 盘点中 |
| R construct/reduce | `vmi.create_mask` | 是 | 盘点中 |
| M1 memory/group | `vmi.deinterleave_load` | 否 | 盘点中 |
| L layout/reorder | `vmi.ensure_layout` | 否 | 盘点中 |
| L layout/reorder | `vmi.ensure_mask_granularity` | 否 | 盘点中 |
| L layout/reorder | `vmi.ensure_mask_layout` | 否 | 盘点中 |
| M2 indexed/compress | `vmi.expand_load` | 否 | 盘点中 |
| T conversion | `vmi.extf` | 是 | 盘点中 |
| T conversion | `vmi.extsi` | 是 | 盘点中 |
| T conversion | `vmi.extui` | 是 | 盘点中 |
| T conversion | `vmi.fptosi` | 是 | 盘点中 |
| T conversion | `vmi.fptoui` | 是 | 盘点中 |
| M2 indexed/compress | `vmi.gather` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_broadcast` | 否 | 盘点中 |
| M1 memory/group | `vmi.group_broadcast_load` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_iota` | 是 | 默认候选/关系已接入；有限 810 格，未 owned，旧 fallback 保留 |
| M1 memory/group | `vmi.group_load` | 是 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_addf` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_addi` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_maxf` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_maxi` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_minf` | 否 | 盘点中 |
| R construct/reduce | `vmi.group_reduce_mini` | 否 | 盘点中 |
| M1 memory/group | `vmi.group_slot_load` | 是 | 盘点中 |
| M1 memory/group | `vmi.group_store` | 是 | 盘点中 |
| M1 memory/group | `vmi.interleave_store` | 否 | 盘点中 |
| R construct/reduce | `vmi.iota` | 是 | 盘点中 |
| M1 memory/group | `vmi.load` | 否 | 盘点中 |
| C elementwise | `vmi.mask_and` | 是 | 盘点中 |
| C elementwise | `vmi.mask_not` | 是 | 盘点中 |
| C elementwise | `vmi.mask_or` | 是 | 盘点中 |
| C elementwise | `vmi.mask_xor` | 是 | 盘点中 |
| M1 memory/group | `vmi.masked_load` | 否 | 盘点中 |
| M1 memory/group | `vmi.masked_store` | 否 | 盘点中 |
| C elementwise | `vmi.not` | 是 | 盘点中 |
| C elementwise | `vmi.ori` | 是 | 盘点中 |
| L layout/reorder | `vmi.pack` | 否 | 公共结构桥；保留在126项审计，独立验收 |
| R construct/reduce | `vmi.pge` | 否 | 盘点中 |
| R construct/reduce | `vmi.plt` | 否 | 盘点中 |
| R construct/reduce | `vmi.pset` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_addf` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_addi` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_maxf` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_maxi` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_minf` | 否 | 盘点中 |
| R construct/reduce | `vmi.reduce_mini` | 否 | 盘点中 |
| M2 indexed/compress | `vmi.scatter` | 否 | 盘点中 |
| C elementwise | `vmi.select` | 是 | 盘点中 |
| L layout/reorder | `vmi.shuffle` | 否 | 盘点中 |
| T conversion | `vmi.sitofp` | 是 | 盘点中 |
| M1 memory/group | `vmi.store` | 否 | 盘点中 |
| M1 memory/group | `vmi.stride_load` | 否 | 盘点中 |
| M1 memory/group | `vmi.stride_store` | 否 | 盘点中 |
| T conversion | `vmi.truncf` | 是 | 盘点中 |
| T conversion | `vmi.trunci` | 是 | 盘点中 |
| L layout/reorder | `vmi.unpack` | 否 | 公共结构桥；保留在126项审计，独立验收 |
| C elementwise | `vmi.vabs` | 是 | 盘点中 |
| C elementwise | `vmi.vadd` | 是 | 盘点中 |
| C elementwise | `vmi.vaddc` | 是 | 盘点中 |
| C elementwise | `vmi.vaddcs` | 是 | 盘点中 |
| C elementwise | `vmi.vadds` | 是 | 盘点中 |
| C elementwise | `vmi.vand` | 否 | 盘点中 |
| F fused/special | `vmi.vaxpy` | 是 | 盘点中 |
| R construct/reduce | `vmi.vbrc` | 否 | 盘点中 |
| R construct/reduce | `vmi.vcadd` | 否 | 盘点中 |
| F fused/special | `vmi.vchist` | 否 | 盘点中 |
| R construct/reduce | `vmi.vci` | 否 | 盘点中 |
| R construct/reduce | `vmi.vcmax` | 否 | 盘点中 |
| R construct/reduce | `vmi.vcmin` | 否 | 盘点中 |
| C elementwise | `vmi.vcmp` | 否 | 盘点中 |
| C elementwise | `vmi.vcmps` | 否 | 盘点中 |
| T conversion | `vmi.vcvt` | 否 | 盘点中 |
| F fused/special | `vmi.vdhist` | 否 | 盘点中 |
| L layout/reorder | `vmi.vdintlv` | 否 | 盘点中 |
| C elementwise | `vmi.vdiv` | 是 | 盘点中 |
| C elementwise | `vmi.vexp` | 是 | 盘点中 |
| F fused/special | `vmi.vexpdif` | 否 | 盘点中 |
| M2 indexed/compress | `vmi.vgather` | 否 | 盘点中 |
| M2 indexed/compress | `vmi.vgatherb` | 否 | 盘点中 |
| T conversion | `vmi.vinterpret_cast` | 否 | 盘点中 |
| L layout/reorder | `vmi.vintlv` | 否 | 盘点中 |
| C elementwise | `vmi.vln` | 是 | 盘点中 |
| M1 memory/group | `vmi.vload` | 否 | 盘点中 |
| F fused/special | `vmi.vlrelu` | 是 | 盘点中 |
| C elementwise | `vmi.vmax` | 是 | 盘点中 |
| C elementwise | `vmi.vmaxs` | 是 | 盘点中 |
| C elementwise | `vmi.vmin` | 是 | 盘点中 |
| C elementwise | `vmi.vmins` | 是 | 盘点中 |
| C elementwise | `vmi.vmul` | 是 | 盘点中 |
| F fused/special | `vmi.vmula` | 是 | 盘点中 |
| F fused/special | `vmi.vmull` | 否 | 盘点中 |
| C elementwise | `vmi.vmuls` | 是 | 盘点中 |
| C elementwise | `vmi.vneg` | 是 | 盘点中 |
| C elementwise | `vmi.vnot` | 否 | 盘点中 |
| C elementwise | `vmi.vor` | 否 | 盘点中 |
| F fused/special | `vmi.vprelu` | 是 | 盘点中 |
| C elementwise | `vmi.vrelu` | 是 | 盘点中 |
| M2 indexed/compress | `vmi.vscatter` | 否 | 盘点中 |
| C elementwise | `vmi.vsel` | 否 | 盘点中 |
| L layout/reorder | `vmi.vselr` | 是 | 盘点中 |
| C elementwise | `vmi.vshl` | 是 | 盘点中 |
| C elementwise | `vmi.vshls` | 是 | 盘点中 |
| C elementwise | `vmi.vshr` | 是 | 盘点中 |
| C elementwise | `vmi.vshrs` | 是 | 盘点中 |
| C elementwise | `vmi.vsqrt` | 是 | 盘点中 |
| M1 memory/group | `vmi.vsstb` | 否 | 盘点中 |
| M1 memory/group | `vmi.vstore` | 否 | 盘点中 |
| C elementwise | `vmi.vsub` | 是 | 盘点中 |
| C elementwise | `vmi.vsubc` | 是 | 盘点中 |
| C elementwise | `vmi.vsubcs` | 是 | 盘点中 |
| L layout/reorder | `vmi.vunzip` | 是 | 盘点中 |
| C elementwise | `vmi.vxor` | 否 | 盘点中 |
| L layout/reorder | `vmi.vzip` | 是 | 盘点中 |
| C elementwise | `vmi.xori` | 是 | 盘点中 |

## 验收规则

- 分母固定为本表 126 个 `vmi.*` root；内部桥接/规范化 root 也保留，不能从清单消失。
- “生成器已出现”不是完成标志；只有该 root 的全部合法签名具备同源 relation、arity、成本和 lowering，并通过未标布局的 assignment→VPTO 与 CLI，才可进入严格接管。
- 旧 C++ layout/cost/emitter 删除必须在对应包的严格矩阵和跨 op 测试通过后串行进行。
- `N={1,2,4,8,64,128,256}`、group={1,2,4,8}、slots={1,8} 等有限域沿用迁移计划；域外输入单独验证拒绝。
