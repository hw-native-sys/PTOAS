<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# 从真实 PDLL root 导出布局影子表

`VMIParts4Trial.pdll` 中每条真实 root pattern 都调用 `TrialSignature`，
参数给出 root op、一个或两个源类型、逻辑结果类型与逻辑结果数。
构建先用 `mlir-pdll -x=mlir` 把该文件编成 PDL IR，再由
`pto-pdll-layoutgen` 通过 MLIR PDL op API 读取 root 和签名属性，
用 PTO 类型解析器生成构建目录里的 `VMIPartsTrialLayouts.json`。
生成器不按 pattern 名称或 VMI op 名称分支；缺少/重复签名、类型
不能解析、结果数无效时会失败。表由同一份可执行 pattern 导出，
不维护第二份手写合法 layout 行。

当前每个具体 root 类型/layout 签名是一行。统一 `vcvt` 的固定根规则
现在直接保存在 `VMICvtTrialPatterns.pdll`；共享图和其他 root pattern
保存在 `VMIParts4Trial.pdll`。下表是早期 176 行阶段的历史测量，
当前精确签名由 `VMIPartsTrialLayouts.json` 与
`test/lit/vmi_new/Inputs/check_pdll_layout_table.py` 逐行校验。

| Root / 图族 | 元素数 N | 源→结果 layout | 行数 |
| --- | --- | --- | ---: |
| `channel_split` | 256 | `c→c` | 1 |
| 旧 `extf`, f16/bf16→f32 | 64/128/256 | `c→d(2)` | 6 |
| 统一 `vcvt`, f16/bf16→f32 | 1/2/4/8/64/128/256 | `c→d(2)` | 14 |
| 统一 `vcvt`, f16/bf16→f32 | 1/2/4/8/64/128/256 | `ls(2)→c` | 14 |
| 统一 `vcvt`, f16/bf16→f32 | 4/8/64/128/256 | `d(2)→d(4)` | 10 |
| 统一 `vcvt`, f32→f16/bf16 | 1/2/4/8/64/128/256 | `c→ls(2)` | 14 |
| 统一 `vcvt`, f32→f16/bf16 | 2/4/8/64/128/256 | `d(2)→c` | 12 |
| 统一 `vcvt`, si32→f32、f32→si32、f16→si16 | 1/2/4/8/64/128/256 | `c→c` | 21 |
| 统一 `vcvt`, FP8/HiF8→f32 | 4/8/64/128/256 | `c→d(4)`，七种源类型 | 35 |
| 统一 `vcvt`, FP8/HiF8→f32 | 1/2/4/8/64/128/256 | `ls(4)→c`，七种源类型 | 49 |

`extf/vcvt` 的单个逻辑结果随后由 `pack` 展开为一至四个物理结果；
表中的逻辑结果数不能当作物理 arity 使用。JSON 还保留每个源/结果
的完整 VMI 类型字符串、元素个数、元素类型和 layout。

工作树根目录实测：

```bash
ninja -j 16 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
jq '{rows:(.entries|length),roots:([.entries[].rootOp]|group_by(.)|map({op:.[0],count:length}))}' /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit --filter='vmi_to_vpto_vcvt|vmi_pdll_layout_table'
```

构建退出 0；`jq` 返回 `rows: 176`，包含 1 个 channel split、
6 个旧 `extf` 和 169 个统一 `vcvt` 精确签名；聚焦 vcvt/布局表
llvm-lit 为 14/14 通过。FP8/HiF8 的 84 个实例逐函数比较 trial
与 legacy 两 pass 的 VPTO 输出，并检查每次确实命中 trial。
测试比较完整的签名集合，防止漏行、多行或 layout 漂移。
生成目标是 `PTO_VMIPartsTrialLayoutGen`，也作为
`PTOTransforms` 的依赖，所以正常构建会更新影子表。

这一步只生成 **可执行 pattern 的精确布局签名影子表**。当前试验规则
没有声明 layout 专属的 cost/priority；布局分配器没有读取 JSON。
更具体地，`isVMILayoutCastOp()` 排除统一 `VMICvtOp`，planner 将它作为
pre-lowering op 跳过，因此 `vmi-oracle` 的 cast 查询 admitted 也不代表
allocator 已为统一 root 枚举该候选
（`VMILayoutOpClasses.cpp:24-27`、`VMILayoutPlanner.cpp:187-197,875-900`）。
下一步须给 pattern 明确 cost/priority，将影子表接入统一 root 的候选
查询，并与旧查询逐行对账。不能把当前 176 行当作完整支持集。
