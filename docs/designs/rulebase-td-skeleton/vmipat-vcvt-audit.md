<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# VMIPAT `vcvt` 审计记录

## 当前证据

在 `feature/vmi-layout-solver-cost-rework` 工作树中运行：

```bash
python3 -B tools/vmipat-gen/vmipat_gen.py \
  --ods-json /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/vmipat/PTOOps.json \
  --arity-output /tmp/current-a.inc --output /tmp/current-p.inc --summary /tmp/current-s.json
```

输出为 `VMIPAT_OK rules=1682 ops=709`，其中 `pto.vmi.vcvt` 有 951 条候选规则；其中 942 个
exact pattern ID 已进入默认白名单，9 个仍保留 fallback。生成成功不等于默认路径已闭合。

已运行并通过的真实矩阵包括：

* same-width：105 个 f16/bf16 与整数签名；
* integer widen：108 个签名；cross-signed widen：68 个签名；
* f16/bf16 到整数：83 个签名、166 条 root、1572 个 oracle/trial 实例；
* FP8 contiguous、c→d2、lane-stride 及 b16 c→d2/d2→d4 的专门矩阵。

这些 checker 均比较了生成 layout 表、physical op 顺序、属性、trial 与 direct/legacy 输出；通过项的规范化 VPTO IR 一致。

## 不能切换整个 `vcvt` root

把 `pto.vmi.vcvt` 加入 `DEFAULT_ROOTS` 的临时实验中，38 个聚焦 lit 仅 13 个通过、25 个失败。失败覆盖默认行为变化、旧路径拒绝行为变化，以及 FP8、整数窄化和多 layout 矩阵差异。因此 951 条候选不能作为 root 级默认迁移证明；旧 C++ fallback 必须保留。

当前已增加由 Python 生成的 exact pattern-id 默认表，并在
`vmi-lower-unified-to-legacy` 标记匹配 pattern 后，由 layout assignment 和
`vmi-to-vpto` 消费该标记。首个默认 bucket 是 f16/bf16、contiguous 到
deinterleaved-2、N=2/4/8/64/128/256；N=1 仍未默认切换，因为其完整流水线还会在
`pto.vmi.unpack` 处失败。

第二个默认 bucket 是 contiguous same-width：f16↔bf16、si32→f32、f32→si32 和
f16→si16，包含已验证的 rounding/saturate 组合与全部合法元素计数。生成器为该 bucket
产生 278 个 exact IDs（连同首个 bucket），默认与 trial/legacy 的 280 个实测签名输出一致。

第三个默认 bucket 是 contiguous integer narrowing 的饱和转换：si32→si16、
si32→ui16、ui32→si16、ui32→ui16、si16→ui8、ui16→ui8、si32→ui8 和
ui32→ui8，覆盖 N=1/2/4/8/64/128/256，共 56 个 exact IDs。生成器检查
`DEFAULT_PATTERN_IDS` 中 56 个 ID 全部有对应规则（`VMIPAT_OK rules=1682 ops=709`），
独立 checker 的 56 个签名 `bad=0`；端到端 lit 同时通过选择、layout assignment 与
VPTO lowering，并确认没有残留 `pto.vmi.*`。该 bucket 使用 `lane_stride=2` 的真实
verifier 合同；不把不支持的 `lane_stride=4` 伪装成已验证支持。

integer widening 的旧矩阵 checker 中，108 个单元格的 direct、legacy 与旧 trial VPTO
输出字节一致，另有 9 个负例/属性输入和 1 个 store 通过。加入对应 108 个 VMIPAT
exact ID 后重建，完整 `vmi-lower-unified-to-legacy`、mask/layout assignment、
`vmi-to-vpto` 流水线的 default/trial 输出 108/108 字节一致；选择阶段的 108 个输出
均带 `pto.ptodsl_pattern`，证明模式在规范化为 `extui/extsi` 前被选中。前一轮
`ui8→ui16` 与 `si16→si32` 未命中的观察已被本次完整矩阵复核推翻；当时的具体
原因未确证。生成器的 115 个 integer-widen 候选中仅这 108 个同号扩宽
签名切入默认；另外 7 个 `si16→ui32` LS2→C 候选虽有 direct-only 18-cell 对账，
但 default legacy pass 会生成 verifier 拒绝的 `pto.vmi.extsi`（结果为 unsigned），
因此不能加入默认表，继续保留 direct/trial opt-in。

FP8 narrow 的 canonical bucket 也已完成默认切换：f32→f8E4M3FN/f8E5M2 使用
`contiguous→lane_stride=4`，f16/bf16→同两种 builtin FP8 使用
`contiguous→lane_stride=2`；覆盖 checker 中的默认 rounding、允许的显式 rounding、
SAT/NOSAT 与全部七种元素计数，共 364 个 exact IDs。实测 checker 通过 224 个布局
条目、448 个 legacy/trial 单元、7 个非法输入和 2 个 store；另以完整默认流水线复核
364/364 个签名均带 `pto.ptodsl_pattern` 且 default/trial VPTO 输出相同。HiF8、
非 canonical layout 与 FP8 reverse/widen 仍未切换。

随后补齐两组小计数 bucket：f16/bf16 的 `lane_stride=2→contiguous` 扩宽覆盖
全部七种 N（14 IDs），f32→f16/bf16 的 `contiguous→lane_stride=2` 窄化覆盖
R/A/H/Z、SAT/NOSAT 和全部七种 N（112 IDs）。逐签名 default/trial 完整流水线
规范化输出均一致；b16→f32 `contiguous→deinterleaved=2` 的 N=1 仍在 unpack
阶段失败，未加入默认表。

另有 `deinterleaved=2→deinterleaved=4` 的 f16/bf16 扩宽 10 格（N=4/8/64/128/256）
通过 default/trial 完整流水线对账并加入 exact 默认表；当前仍有两个 N=1 `c→d2`
候选因完整流水线在 unpack 阶段失败未切换，另有 7 个 signless `si16→ui32` widen
候选因 legacy 生成 verifier 拒绝的 unsigned `extsi` 未进入默认表。

## 最小端到端复核

对 `N=64`, contiguous `f16/bf16` 到 deinterleaved-2 的最小模块运行：

```bash
pto-test-opt /tmp/vcvt_exact_full.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto -verify-each
```

退出码为 0，输出为一个 `pset_b16` 和 EVEN/ODD 两条 `pto.vcvt`。同一签名在不经过 unified-to-legacy 的旧单独 `vmi-to-vpto` 流程中不能代表完整默认迁移；该差异是选择阶段边界，而不是生成器失败。

## 当前结论

`vcvt` 的 Python pattern、physical arity、layout/cost 和 trial lowering 已能对大量有限签名生成并通过对账；首个 exact bucket 已完成默认端到端回归，但整个 `pto.vmi.vcvt` root 尚未满足删除 C++ lowering 的闭环条件。后续仍需按 checker 已覆盖的 bucket 逐组切换，并为每组补充 legacy/direct/trial 回归。
