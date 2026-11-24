<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 第一阶段默认路径闭环记录

## 当前范围

生成器当前输出 `1682` 条实例、`29` 个 root。默认白名单接入 28 个已完成连续布局子集
对账的 root：二元逐元素 `vadd`、`vsub`、`vmul`、`vdiv`、`vmin`、`vmax`，以及
`vneg`、`vabs`、`vrelu`、`vsqrt`、`vexp`、`vln`，以及 vreg bitwise `andi`、`ori`、`xori`。
`not` 和 `vselr` 的连续布局子集也已加入；四个 mask logic root、`vshl`/`vshr` 和四个
carry root 的 contiguous 子集也已加入；
`channel_split` 已加入二路 `f32 N=128`、四路 `f32 N=256`、二路 `f16/bf16 N=256` contiguous 子集，以及匹配的 deinterleaved identity；
这些 root 的非 contiguous layout 仍保留旧路径，不因该子集切换就宣称 root 全覆盖。
`vcvt` 未加入 root 白名单；已验证的浮点扩宽、same-width、整数窄化、整数扩宽和
canonical FP8 窄化签名
通过 exact pattern ID 白名单切换，未命中的转换继续走旧 fallback。整数扩宽的 108 个
direct/trial/legacy 对账单元格现在均能在规范化前命中 exact pattern，并完成完整输出对账；
其余 integer widening 签名仍保留旧 fallback。
截至当前生成器快照，`vcvt` 的 942 个 exact ID 已进入默认表；剩余 9 个候选不满足默认
闭环条件，继续保留 fallback。

## 实测证据

```text
python3 -B tools/vmipat-gen/vmipat_gen.py \
  --ods-json /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/vmipat/PTOOps.json \
  --arity-output /tmp/current-a.inc --output /tmp/current-p.inc \
  --summary /tmp/current-s.json
VMIPAT_OK rules=1682 ops=709

ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt -j1
status=0
```

默认路径的 `pto-test-opt` 构建通过；加入 `vneg` 后其连续布局专用 lowering 用例、整数
neg/relu 用例和 unary trial 用例共 5 项通过，加入 `vabs` 后 6 项相关回归也通过；加入
`vrelu` 后 `vmi_to_vpto_unary_math.pto` 与 `vmi_to_vpto_integer_neg_relu.pto` 的默认和
trial 规范化输出一致，非法 BF16 用例仍由 verifier 拒绝。移位、掩码逻辑和 `vselr`
均做过默认白名单候选实验；加入 `vsqrt`、`vexp`、`vln` 后，
同一 unary math 用例的默认/trial 规范化输出 `diff` 为空，
整数非法用例仍通过 verifier 回归。mask logic 的完整 b8/b16/b32 矩阵与旧统一 lowering
规范化输出完全一致，`cmp` 返回 0。
加入 `andi`、`ori`、`xori` 后，extended binary 与 bitwise interface split 两项回归通过，
`vmi_vmipat_extended_binary_trial.pto` 的默认/trial 规范化输出 `diff` 为空；带 mask、
`pmode` 和未列出的类型仍不匹配生成规则并保留 fallback。
`vmi_vmipat_unary_trial.pto` 的 `not` 默认/trial 规范化输出 `diff` 为空，mask interface
split 与非法 mask 回归通过。
`vmi_ptodsl_channel_split_trial.pto` 的四路 split 默认/trial 规范化输出 `diff` 为空，
二路、非法 count 和 layout 回归通过。
`vselr` 的 7 个连续布局合法签名完成默认/trial 规范化输出对账；宽度不匹配、短 N、
多 chunk 三类非法输入回归通过。invalid 用例中第一个 split 的 ODS 宽度诊断先于布局支持
诊断，测试按实际诊断顺序断言。多 chunk 和非 contiguous 形态仍不匹配该生成规则。
对应聚焦回归命令为：

```text
PTOAS_BUILD_DIR=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon \
LLVM_BUILD_DIR=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared \
  /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vselr.pto \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vselr_invalid.pto \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_vselr_layout_invalid.pto
```

结果：`3` 个用例全部通过。
完整 `ninja ... test/lit/check-pto` 实测失败 85/2069；失败涉及旧 layout、标量移位、
复杂 vcvt 等场景，因此该批切换已撤回。生成器本身的可复现实测为上面的
`VMIPAT_OK rules=1682 ops=709`，摘要文件 `/tmp/current-s.json` 按 root 统计实例。

`vadd/vsub/vmul/vmin/vmax` 的默认与 trial 物理操作序列一致；移位、掩码逻辑和 `vselr`
的连续子集也已完成规范化 SSA 图及类型对账。移位的混合 signedness 组合
还受 ODS verifier 的同元素类型约束，不能据此宣称非法组合已覆盖。

## 尚未完成

当前默认白名单只改变选择入口，旧 C++ emitter 仍保留作不匹配签名的 fallback。要完成第一阶段，
还需对 29 个 root 逐族完成语义图对账、覆盖矩阵核验，再逐项评估旧 emitter 的退役；生成器
条目数量不等于运行时选择和 ABI 已完成迁移。
