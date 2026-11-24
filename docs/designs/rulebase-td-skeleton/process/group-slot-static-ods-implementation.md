<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# Group-slot widen：ODS DAG 静态编译与原生 TableGen 记录试验

## 接线与边界

`VMIStaticGroupSlotWiden.td` 的两个记录引用现有 ODS `PTO_PsetB16Op`、
`PTO_PsetB8Op`、`PTO_VcvtOp`，分别绑定真实规则
`R_XF_16_32_GS` 和 `R_XF_8_32_GS`。`multiclass` 用 `defm` 展开两条
规则；每条记录的 `seed` 与 `repeatedBody` 是真实 ODS DAG。
`PTO_PsetB16Op:$seed` 命名结果；`PTO_VcvtOp` 在 mask 位置引用
`$seed`，数据流边由 TD 明确表达。记录的 `sourceRange`、
`resultTypeRange` 分别绑定 OneToN 已给出的 `sourceParts` 与
`resultTypes`；`sourceSymbol`、`resultTypeSymbol` 将同索引元素绑定为
body 的 `$input`、`$resultType`。`(returnType $resultType)` 指定 Vcvt 的
物理结果类型，`outputSymbol` 指向 body 的 `$converted`。ODS DAG 放在
独立 TD，由
`VMIODSBindings.td` 同时 include ODS 和 VMI 规则。现有八类表仍可只读
`VMICastConvertRules.td`；将 DAG 直接放入该文件的首轮构建失败为
`Variable not defined: 'PTO_PsetB16Op'`，因此需要这个双入口桥。

`pto-tblgen -gen-vmi-static-group-slot-widen` 在构建期用 MLIRTableGen
`Operator` 验证节点、ODS 字段、类型约束、属性类型和数据流，输出统一的
物理图函数和记录驱动分派；不会为某个 ODS op 手写构造器。
`$seed`、`$input` 是 TableGen DAG 的节点命名及引用语法；`returnType`
来自 MLIR `PatternBase.td`。本轮去掉了自定义 DAG 算子 `emitSequence`
与 `zipParts`。`seed`/`repeatedBody` 的执行次序、两个 range 的同索引
配对仍是本项目 backend 对这些记录字段定义的语义；ODS/TableGen
没有内建 OneToN 展开。
生成方法用现有 `createODSOp` 按 ODS op 名、有序 operands、结果类型和
属性建 `OperationState`；不会在运行时解释 DAG。结果类型和 physical arity
仍来自现有 OneToN 绑定，这一阶段尚未由同一 TD 生成类型投影。
两条规则均通过同一生成图入口返回 `VMIRuleEmitPlan`，保留 `[VMI-RE]`
trace 和 ABI；未覆盖的规则仍回退到已有路径。当前实现已由静态 TD records 的
`ruleId` 生成匹配函数和分派函数，`VMIRuleEmitter::run` 不再列举这两个 ID。
当前 backend 已验证两种不同的 ODS DAG 形状（单结果 cast 与多结果嵌套
`Vintlv`）；它仍限制为有限静态 arity，新增形状应继续复用图 schema，不能
复制逐规则 C++ 分支。

原生 TableGen 能展开**记录数量**：scratch `foreach n = [1, 2, 8, 16]
in def cell_#n : ArityCell<n>;` 经 `llvm-tblgen -print-records` 得到
`cell_1/cell_2/cell_8/cell_16`。它不会为运行时某个 VMI 类型自动
计算 OneToN chunk 数并把 `sourceParts[i]` 接到 ODS 操作数；这里仍从
现有 OneToN 绑定取实际 range，并由生成的 C++ 循环处理。只枚举这
四种 arity 无法覆盖未枚举的情况，也不能据此宣称物理 arity 已全面
静态化。

## 原生 TableGen 的交错 chunk 试验

前述 `multiclass` 改造只解决规则记录复用，当前产品 backend 仍把
`sourceParts[i]` 与 `resultTypes[i]` 同索引配对。它没有实现交错连接；
不能把 `multiclass` 当成交错策略已落地的证据。

原生 `!range`、`!foreach`、`!mul`、`!add` 可以在 TableGen 阶段
为有限的物理 arity 生成实际下标。scratch `/tmp/ptoas-native-chunk-ods.td`
同时引用真实 ODS `PTO_VintlvOp`，核心记录为：

```tablegen
class InterleaveChunks<int pairs_> {
  int pairs = pairs_;
  dag physicalOp = (PTO_VintlvOp $lhs, $rhs);
  list<int> lhsChunks = !foreach(i, !range(pairs_), !mul(2, i));
  list<int> rhsChunks = !foreach(i, !range(pairs_), !add(!mul(2, i), 1));
  list<int> lowOutputs = !foreach(i, !range(pairs_), !mul(2, i));
  list<int> highOutputs = !foreach(i, !range(pairs_), !add(!mul(2, i), 1));
}
foreach n = [1, 2, 4, 8] in def intlv_#n : InterleaveChunks<n>;
```

将上段 TD 保存为 `/tmp/ptoas-native-chunk-ods.td` 后实测：

```bash
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-tblgen \
  -print-records /tmp/ptoas-native-chunk-ods.td \
  -I include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
  | rg -A8 '^def intlv_4'
# intlv_4: lhsChunks=[0,2,4,6], rhsChunks=[1,3,5,7],
# lowOutputs=[0,2,4,6], highOutputs=[1,3,5,7]。
```

这只证明 TableGen 能把有限下标表及 ODS 节点放进同一记录。要实际
lower `Vintlv`，生成器仍需通用地按 ODS operand/result 槽读取这些
下标，验证每个值的来源、类型及输出覆盖，然后生成 C++；当前
`VMIStaticODSEmitter` 尚不读取这四个列表。对于规定的有限布局和
elementCount 域，可由类型转换的同一 arity 事实选择静态实例；
若允许运行时未枚举的长度，TableGen 本身不能替它计算实例。

## 本轮统一物理图成果

当前 `VMIStaticGroupSlotWiden.td` 已改为 `VMIStaticPhysicalGraph`：cast
和 `R_CHANNEL_MERGE4` 交错连接都使用同一套 `onceNodes/bodyNodes`、
`VMIChunkBinding`、ODS DAG 结果槽引用和静态下标表。交错图的四个真实
`PTO_VintlvOp` 节点通过 `$even__0/$odd__1` 连接；`!range/!add/!mul`
展开 `4N -> 4N` 的输入和输出排列。生成器只通用地遍历 ODS `Operator`
记录、校验 operand/result 约束、属性和 SSA 边，再生成 `OperationState`；
没有按 `Vintlv` 或 `Vcvt` 编写各自的构造器。cast 的少量 `VMIRuleEmitPlan`
兼容入口由记录自动生成，仅负责把同一图结果接回旧 trace/ABI。

`R_CHANNEL_MERGE4` 的 `deinterleaved=4 -> contiguous` 已在
`materializeDeint4DataToContiguous` 中按 `sourceParts` 数量选择
`N=1/2/4/8` 的图；未枚举数量继续使用旧循环回退。cast 图也由同一个
`emitStaticODSGraph` 入口选择，不再依赖 shadow/trace 开关。这样两类 TD
同时命中同一个 ODS 图编译器，且保留旧路径作为未覆盖形态的兼容边界。

本轮实测：`pto-test-opt` 构建成功；
`vmi_to_vpto_group_slot_widen.pto` 和
`vmi_to_vpto_channel_merge4_contiguous.pto` 均 `PASS 1/1`。cast 运行日志
出现 `[VMI-STATIC] rule=R_XF_16_32_GS chunks=8`，交错测试输出四个
`pto.vintlv`，顺序为 `even -> odd -> low -> high`。changed-code checker
为 `checked_files=5 errors=0 warnings=0`，`git diff --check` 通过。

## 实测

工作树为 `.work/upstream-port/workspaces/port-upgrade-recon`，构建目录为
`.work/build-recon`。命令及结果：

```bash
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon ptoas-vmi-rule-tables
# 成功；旧 VMI 表及新 VMIStaticGroupSlotWiden.gen.inc 同时生成。
ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt
# 成功。
pto-test-opt test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto \
  -vmi-to-vpto=vmi-rule-emit=drive -o /tmp/ptoas-group-slot-drive.mlir
pto-test-opt test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto \
  -vmi-to-vpto=vmi-rule-emit=shadow -o /tmp/ptoas-group-slot-shadow.mlir \
  2>/tmp/ptoas-group-slot-shadow.trace
diff -u /tmp/ptoas-group-slot-drive.mlir /tmp/ptoas-group-slot-shadow.mlir
# exit 0，逐字相同。
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-tblgen \
  -print-records lib/PTO/Transforms/VMI/rules/VMIODSBindings.td \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
  | rg -A9 '^def S_R_XF_(16|8)_32_GS'
# 两条 def 均含 seed、repeatedBody、两个 range 和三个 symbol 字段。
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit \
  -v /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto
# PASS: 1/1。
```

shadow trace 中 `widen_gs_slots1` 为 9 步（1 个 `pset_b16`、8 个
`vcvt(EVEN)`），`widen_gs8_lane_stride4` 为 2 步（`pset_b8`、
`vcvt(P0)`）；新增的 `widen_gs_f8_slots1` 也为 9 步（1 个
`pset_b8`、8 个 `vcvt(P0)`）。shadow trace 的 `[VMI-STATIC]`
分别报告 `R_XF_16_32_GS chunks=8` 和 `R_XF_8_32_GS chunks=8`，
证明两个专用生成函数执行了多 chunk 循环。`vmi-rule-emit=steps` 对此前
6 函数输入报告
`checked=6 rules=3 mismatches=0 invariantFailures=0`。本轮修改后
`llvm-lit` 同一用例仍 PASS 1/1。去掉两个 DAG 算子后的新旧生成 `.inc`
逐字相同。scratch 中同步把 `$seed` 定义和
引用改成 `$predicate`，生成成功且与基线 `.inc` 逐字相同；只把
Vcvt mask 引用改为 `$input`，生成期退出 1 并诊断
`ODS operand type rejects SSA reference '%input'`；改为 `$missing`
诊断 `unbound SSA reference '%missing'`；只把 `outputSymbol` 改为
`missing` 则诊断 `outputSymbol must reference the repeated body result`。

变体的可复现命令（在工作树根目录执行）：

```bash
python3 - <<'PY'
from pathlib import Path
source = Path('lib/PTO/Transforms/VMI/rules/VMIStaticGroupSlotWiden.td').read_text()
root = Path('/tmp/ptoas-native-graph-check')
root.mkdir(exist_ok=True)
variants = {
    'renamed': source.replace('$seed', '$predicate'),
    'wrong_type': source.replace('$input, $seed, part_', '$input, $input, part_', 1),
    'unbound': source.replace('$input, $seed, part_', '$input, $missing, part_', 1),
    'wrong_output': source.replace('string outputSymbol = "converted";', 'string outputSymbol = "missing";', 1),
}
for name, content in variants.items():
    (root / f'{name}.td').write_text(content)
    (root / f'{name}_bridge.td').write_text(
        'include "PTO/IR/PTOOps.td"\n'
        'include "VMICommon.td"\n'
        'include "VMICastConvertRules.td"\n'
        f'include "{name}.td"\n')
PY
for name in renamed wrong_type unbound wrong_output; do
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-tblgen/pto-tblgen \
    -gen-vmi-static-group-slot-widen /tmp/ptoas-native-graph-check/${name}_bridge.td \
    -I /tmp/ptoas-native-graph-check -I include -I lib/PTO/Transforms/VMI/rules \
    -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
    -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
    -o /tmp/ptoas-native-graph-check/${name}.inc
done
# exit 0: renamed；其余三个各自 exit 1，诊断见上。
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-tblgen/pto-tblgen \
  -gen-vmi-static-group-slot-widen lib/PTO/Transforms/VMI/rules/VMIODSBindings.td \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
  -o /tmp/ptoas-native-graph-check/baseline.inc
cmp /tmp/ptoas-native-graph-check/baseline.inc \
    /tmp/ptoas-native-graph-check/renamed.inc
# exit 0。
```

直接在源码测试目录运行 `llvm-lit` 的第一次尝试失败，因为该路径没有
构建目录的 `lit.site.cfg.py`；上面的构建目录路径通过。现有测试还保留了
`num_groups=16` 的多物理 chunk 内部用例；它超出当前公开新设计的
`num_groups={1,2,4,8}`，本阶段为保证旧行为仍覆盖它，不将其写入新的
合法域承诺。
