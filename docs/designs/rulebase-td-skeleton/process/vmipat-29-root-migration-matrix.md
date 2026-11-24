<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 第一阶段 29-root 迁移矩阵

## 目标定义

“迁移完成”是 root 的闭环状态，而不是生成器中出现了规则。一个 root 只有在以下五项都具备时才可以加入默认路径并评估删除旧 C++ fallback：

1. ODS operands/results/attributes 与 verifier 合同已经列出；
2. pattern 覆盖允许的 element count、element type、layout 和属性组合；
3. physical arity 由同一生成输入导出，并与每个 pattern entry 一致；
4. 生成图与旧 lowering（没有旧路径时与 direct oracle）完成规范化 IR 对账；
5. 默认、显式 trial、非法输入和未覆盖输入都有回归证据。

未满足任一项的 root 只能标为 candidate，仍由旧路径兜底。

## 当前生成矩阵（实测）

命令：

```text
python3 -B tools/vmipat-gen/vmipat_gen.py \
  --ods-json /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/vmipat/PTOOps.json \
  --arity-output /tmp/current-a.inc --output /tmp/current-p.inc \
  --summary /tmp/current-s.json
```

输出：`VMIPAT_OK rules=1682 ops=709`。摘要按 root 统计如下；这些数字代表候选条目数，不代表闭环完成数。

| 族 | root | 条目数 | 当前覆盖边界 | 状态 |
|---|---|---:|---|---|
| 二元逐元素 | `vadd`, `vsub`, `vmul`, `vdiv`, `vmin`, `vmax` | 50, 50, 44, 10, 50, 50 | contiguous；显式/隐式 predicate；列出的整数、浮点类型 | 6 个 root 已切默认（连续子集） |
| 一元逐元素 | `vabs`, `vneg`, `vrelu`, `vsqrt`, `vexp`, `vln`, `not` | 22, 46, 16, 10, 10, 10, 36 | contiguous；列出的类型；BF16 `vabs` 保留 legacy | `vneg`/`vabs`/`vrelu`/`vsqrt`/`vexp`/`vln`/`not` 已切默认（连续子集） |
| 位运算 | `andi`, `ori`, `xori` | 10, 10, 10 | contiguous；无 mask/pmode 的列出类型，物理位运算加每 chunk `pset` | 已切默认（连续子集）；带 mask/pmode 和未列出类型继续 fallback |
| 掩码逻辑 | `mask_and`, `mask_or`, `mask_xor`, `mask_not` | 6, 6, 6, 6 | contiguous；b8/b16/b32 | 已切默认（连续子集）；其他布局继续 fallback |
| 移位 | `vshl`, `vshr` | 36, 36 | contiguous；同元素类型 `iW/siW/uiW`；shift count 必要时 bitcast 为 signed carrier | 已切默认（连续子集）；其他布局继续 fallback |
| carry | `vaddc`, `vsubc`, `vaddcs`, `vsubcs` | 9, 9, 9, 9 | contiguous；`i32/si32/ui32`、b32；多结果物理配对 | 已切默认（连续子集）；其他布局继续 fallback |
| 动态选择 | `vselr` | 159 | contiguous；所有已验证的 source/index 存储宽度匹配；N 由 ODS 合同限定 | 已切默认（仅 contiguous 单 chunk 子集）；多 chunk、非 contiguous 仍 fallback |
| 多结果布局 | `channel_split` | 6 | `f32`, N=128 二路与 N=256 四路 contiguous；`f16/bf16`, N=256 二路 contiguous；以及匹配的 deinterleaved identity | 已切默认（已验证子集）；其余 layout 继续 fallback |
| 类型转换 | `vcvt` | 951 | c、d2 及少量 deinterleaved/lane-stride；列出的 17 个属性组合 | exact bucket 已切换：浮点扩宽、same-width、整数窄化、整数扩宽 108 格、canonical FP8 窄化 364 格、b16 ls2→c 扩宽 14 格、f32→b16/f16 ls2 窄化 112 格、b16 d2→d4 扩宽 10 格；其余 9 格 fallback |

总数为 29 roots、1682 entries。除 `vcvt` 的少量非 contiguous 形态和其他未列出的布局外，当前候选图不能证明任意非 contiguous layout 已迁移。

## 推荐推进目标

按风险而不是按条目数推进，每批完成后才切换默认路径：

- **G1：连续一元/二元/位运算/掩码**。先补齐 layout/type/attribute 矩阵和 canonical 对账；每个 root 单独加入默认白名单，保留不匹配签名 fallback。
- **G2：移位与 carry**。固定 ODS 接受的 signedness，给多结果 carry 建立 direct oracle；禁止用非法混合 signedness 规则充数。
- **G3：`vselr` 与 `channel_split`**。分别验证 index 宽度合同和四路结果顺序、ABI 及 physical arity；两者只对已证明的连续布局子集切默认。
- **G4：`vcvt`**。按转换族和 layout（c、d2、deinterleaved、lane-stride）分批，逐批对账后切默认；不能用候选条目总数替代 951 条目的实际覆盖核验。

每个 G 阶段的验收是该阶段 root 全部通过五项闭环门槛；未通过的 root 不删除 C++ fallback，也不从矩阵统计中扣除。当前已据实切换默认的范围是连续布局的算术、unary、vreg bitwise、mask logic、shift、carry、`vselr` 子集和四路 `channel_split` 子集；复杂 `vcvt` 及其他 root 仍未完成，29-root 全覆盖尚未完成。
