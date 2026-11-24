<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT 全量 pattern 检视（2026-10-20）

基线提交：`35a16bc59`，包含当前工作区删除 `REGISTRATION_ORDER` 的改动。
以下为检视时发现的问题；文末记录后续修复及验证。

## 发现

1. **P2：cost 把不产生指令的 view 算作指令。**
   `tools/vmipat-gen/vmipat_framework.py:173` 对每个图节点累加
   `instructionTotal` 和对应 role。`patterns/shift.py:21` 的 `vbitcast`
   因此增加 semantic 成本；`patterns/binary.py:113` 的 `pbitcast`
   增加 predicateSetup 成本。
   实测 `vshl_i32_64` 为 total=3/semantic=2，而 `vshl_si32_64`
   为 total=2/semantic=1，差值来自 view。
   后端 `lib/PTO/Transforms/VPTOScheduler/VPTOSchedModel.cpp:162`
   将这两种 op 的 microOps 和 latency 都设为 0；
   `VPTO/VPTOCANN900LLVMEmitterScalarPatterns.cpp:176` 的 pbitcast
   lowering 直接替换成输入。
   当前 `VMI/VMILayoutCostModel.cpp:186` 也累计这些诊断计数，
   但 semantic/predicateSetup 在该文件 197–202 行不计入布局转换目标，
   所以本次没有证据表明它改变了布局转换总分。
   修复应保留 view 的 SSA 依赖，并区分图节点数量与指令成本，
   不能只删掉图节点或只修改 total：当前 costRoles 与节点逐项对应。

2. **编写范式还没有在全部文件中落实。**
   bitwise.py:13、shift.py:13、masks.py:36、carry.py:50
   仍经字符串、分派函数或工厂才能找到物理 op。
   它们已有 decorator，但读者不能像 binary 的直接 `pto.vadd(...)`
   或 unary 的 `pto.vneg` 绑定那样直接看到目标。
   这是可维护性问题，本次未发现这些分派产生错误图。
   integer_widen.py:22 的七列位置表还把类型/layout 重复编码进 stem，
   注册时又逐 count 包装；integer_narrow.py:32 也有逐 count 的注册层。
   后续宜保留并列合法组合和可见递推，减少命名及注册包装。

3. **默认接管范围仍是迁移开关，不能当作全量支持声明。**
   `vmipat_gen.py:47` 单独维护 vcvt 的默认 pattern ID 集合；
   `include/PTO/Transforms/VMIPTODSLTrialPatterns.h:150` 按 ID 判定默认资格。
   因此修改这些 pattern 的 name 时也必须更新开关，否则可能退回旧 lowering。
   当前 951 条 vcvt 中 942 条默认启用，9 条仅 trial。
   integer_narrow.py:33 只覆盖 SAT；bitwise/shift/masks/carry/unary
   的当前域主要是完整 contiguous chunk。29 个 root 不等于所有合法 layout
   和属性组合均已迁移，不能据此删除全部旧 C++ lowering。

## 文件范围

| 模块 | 检视结果 |
| --- | --- |
| binary.py | 六对直接递推可见；masked view 的成本有上述问题 |
| unary.py | 直接物理 op 绑定、masked/unmasked 递推；当前主要为完整 contiguous chunk |
| vcvt.py | 转换形态分列；未发现重新混入 vdintlv/vintlv |
| integer_narrow.py | SAT 及 selector 数据流明确；注册包装可减薄 |
| integer_widen.py | selector 外循环、chunk 内循环；位置表及注册包装仍偏重 |
| channel_split.py | vdintlv 属于 split 本身语义；图通过 verifier |
| bitwise.py | 字符串物理 op 分派仍隐藏在 helper 中 |
| shift.py | 同上；signedness view 造成成本虚增 |
| carry.py | 多结果按 vectors、carries 分组返回；仍有工厂和字符串分派 |
| masks.py | unary/binary 分派及 root→physical 映射仍藏在注册层 |
| vselr.py | operand/result 类型域及索引分片图通过校验 |

## 实测

以下命令从实际工作树运行；产物位于现有 build 的 scratch 内。

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/pattern-review/arity.inc" \
  --output "$BUILD/vmipat-scratch/pattern-review/patterns.inc" \
  --summary "$BUILD/vmipat-scratch/pattern-review/summary.json"
# VMIPAT_OK rules=7552 ops=709
python3 -m py_compile tools/vmipat-gen/patterns/*.py
git diff --check
```

完整 match signature（root/source types/result types/attrs）重复数为 0；
没有重复 ID，默认 ID 均能在当前 catalog 中找到。
从 inc 中抽出所有 module 的函数，合并到一个 module，运行：

```bash
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  "$BUILD/vmipat-scratch/pattern-review/all-fragments.mlir" -o /dev/null
# exit 0；7,552 个函数，4,725,066 bytes
```

相关 15 项 lit 均通过：binary_arithmetic_trial、binary_mask、
extended_binary_trial、binary_extended_types、unary_trial、mask_logic_trial、
mask_logic_full_trial、channel_split_default、vcvt_exact_default、
vcvt_same_width_default、vcvt_integer_narrow_default、vcvt_integer_widen_default、
vcvt_fp8_narrow_default，以及 vmi_to_vpto_carry、vmi_to_vpto_vselr。
使用 LLVM 19 build-shared/bin/llvm-lit 和 `$BUILD/test/lit/vmi_new/` 下的测试路径，
输出为 `Passed: 15 (100.00%)`。直接使用源码测试路径时 lit 配置初始化失败，
改用已有 build 配置后成功。

这些检查证明当前生成图的物理 op、类型、SSA 合法，以及上述回归用例通过；
没有对全部实例做数值执行，不能据此宣称所有 lane/chunk 映射数值正确。
建议保留 view 与实际指令分开的成本定义，并将剩余模块统一到可见物理 op
的编写范式；生成图与回归结果作为后续重构对照。

## 后续处理

已将 `vbitcast/pbitcast` 标成 `view` role；Python 图成本和 C++ 物理图成本
都不再计它们为指令。C++ 仍逐节点核对 role 数量，并单独核对非 view
节点数与 `instructionTotal`，因此不会误把生成图长度当作指令数。
bitwise、shift、masks、carry 改成直接绑定物理 op 的 decorator 函数；
integer_narrow/widen 每种合法组合只注册一次，后者用有字段名的 case 表。
生成规则仍为 7,552 条；与上述基线逐项比对，仅 370 条含 view 的规则
的 `cost` 和 `roles` 改变，op、match 类型、属性、ID、顺序及 arity 未改变。
增量编译已通过 `cmake --build "$BUILD" --target pto-test-opt -j4`；
筛选后的 18 项相关 lit 测试均通过，其中新增
`vmi_vmipat_view_cost.pto` 覆盖含 view 的选择与 lowering。
另用脚本逐项核对 7,552 条规则的 `instructionTotal = roles 数量 - view 数量`
及各成本分量；规范化的前后物理图完全相同。
`check_changed_code.py --repo . --base HEAD` 输出
`checked_files=10 errors=0 warnings=0`；`git diff --check` 和 Python 编译通过。
