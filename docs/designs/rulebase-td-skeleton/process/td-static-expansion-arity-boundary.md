<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# TD 模式膨胀与 VMI physical arity 的静态化边界

## 修正的实现方向

优先让 `pto-tblgen` 从 ODS schema 与 VMI 规则 TD **生成每个规则族的专用
C++ lowering 函数**，而不是生成计划表再由通用 apply 内核解释。TD 的
`multiclass`/记录参数负责膨胀布局、part、连接图与固定的索引策略；生成器
把这些声明编译成直接的 `rewriter.create<Op>` 或经 ODS schema 验证的
`OperationState` 调用。运行时执行的是普通 C++，没有 DAG walker、规则语言
求值或按 rule 名称分派。

例如相邻配对 TD 记录可以生成如下形态的代码；这是**目标代码示意**，
当前 scratch 尚未输出可编译 C++：

```cpp
if (sourceParts.empty() || sourceParts.size() % 2 != 0) {
  return failure();
}
for (size_t group = 0; group < sourceParts.size() / 2; ++group) {
  auto pair = rewriter.create<VdintlvOp>(
      loc, pairResultTypes(group), sourceParts[2 * group],
      sourceParts[2 * group + 1]);
  low.push_back(pair.getLow());
  high.push_back(pair.getHigh());
}
```

这里的循环是生成的 C++ 中固定的连接形态。它在 PTOAS 编译输入 IR 时按
实际 OneToN 长度创建有限个物理 op；不是设备运行时循环，也不是 executor。
`getVMIPhysicalArity` 的**计算规则**也可由 TD 的类型/layout 记录生成，
从而让同一份声明驱动 OneToN 类型展开与发射连接。不能只替换发射侧的
arity 求法，否则类型转换和结果槽可能漂移。

## 哪些可以在构建 PTOAS 时完全膨胀

- ODS op 的字段序位、固定属性、result 数及约束：直接由 ODS 读取；
- 合法布局形态：`deinterleaved` 和 `block_deinterleaved` 的 factor 只接受
  `2` 或 `4`（`lib/PTO/IR/VMI/VMIHelpers.cpp` 的 layout verifier）；
- 固定图：四槽两层 `vintlv`/`vdintlv` 的节点、依赖和结果排列已在
  [四 chunk 试验](ods-interleave-four-graph-probe.md) 编译为整数索引；
- 固定连接族：`partMajor`、同索引、相邻两槽配对等已验证形态可由 TD
  参数生成不同专用函数；实际支持的闭集仍需逐规则核对。

## 设计合法域与当前内部 IR 的差异

用户明确限定的 VMI/PTODSL `elementCount` 合法域是
`{1, 2, 4, 8, 64, 128, 256}`；
`docs/isa/vmi-isa/00-architecture-overview.md` 的 “Legal L” 表也列出这七种。
**对这个合法域，TD 可以按 elementCount 再膨胀**；每条规则进一步筛选
适用的布局、元素类型和长度组合，生成固定 arity、物理槽连接与专用发射函数。
此前“不能枚举 elementCount”的结论忽略了这层公开契约，现撤回。

当前 `VMIVRegType`/`VMIMaskType` 的 ODS 参数仍将 `elementCount` 存为
`int64_t`，verifier 只检查正数；这代表实现尚未把公开七值约束编码进类型
检查。新设计把 `{1, 2, 4, 8, 64, 128, 256}` 作为唯一合法生成域，
额外长度（如现有内部测试中的 `100`、`512`）直接视为非法输入，不纳入
新 TD 规则覆盖。若最终收紧 verifier，应同步更新 ODS/C++/测试；本轮只
记录设计边界，不修改既有实现。

合法长度也不保证每条规则都适用。以 `C -> D<2>` 为例，`R_XF_16_32_C_D2`
要求 `resultCount == 2 * sourceCount`：`L=2,4,8,64,128` 给出
`1 -> 2`，`L=256` 给出 `2 -> 4`，而 `L=1` 是 `1 -> 1`，必须被该规则
在构建期排除。`num_groups`、lane stride 和结果槽排列同样属于规则适用
条件，不能只由 elementCount 单独决定。

### Group layout 参数闭集（新 TD 语义）

静态生成层的 `lane_stride` 域是 `{1, 2, 4}`：省略字段等价于
`1`，显式值只能是 `2` 或 `4`。`num_groups` 域是 `{1, 2, 4, 8}`。
现有 ODS/IR 的 `VMILayoutAttr` 已把这个参数命名为 `slots`；设计继续沿用
该字段名，域为 `{1, 8}`。它表示一个 physical chunk 承载的 reduce 结果数，
是 layout 参数，不是发射图结果数组。

`slots` 是布局容量，`resultSlot` 是发射图中的 SSA
结果索引，二者不能混用。group layout 的静态 physical arity 为
`ceil(num_groups / slots)`，使用 `num_groups` 而非外层 VMI
`elementCount`。每个合法 group 记录还需满足 `elementCount == num_groups`；
现有 `VMIVRegType::verify` 已检查这一关系
（`lib/PTO/IR/VMI/VMIHelpers.cpp:418-455`）。该闭集是生成器契约，
本轮不收紧现有 verifier；当前实现仍接受更宽的正数域，旧测试在
收紧时迁移。

## 下一步验收

先选 `R_XF_16_32_C_D2` 或四槽 `ensure_layout` 的一个真实入口，让 scratch
在七种合法长度中枚举适用 cell，生成**可编译的专用 C++ 函数**，其结构
直接包含节点创建、固定 source/result 索引和完整结果槽校验；逐 cell 与
现有 arity 函数、单/多 chunk IR 对账，并将非法长度作为负向门禁。下文
scratch 已证明同一份 TD arity cell 可生成类型投影函数与专用发射函数，
二者均通过语法编译；接入实际 OneToN 类型转换和 lowering 后的行为对账
仍为**待查**。

## 七长度静态代码生成 scratch（2026-10-12）

`/tmp/ptoas-dag-probe/static-extf-cpp-probe.td` 在原生 ODS DAG 上声明
`legalElementCounts = [1, 2, 4, 8, 64, 128, 256]`。独立的
`static-extf-cpp-probe` 通过 MLIRTableGen `Operator` 读取并校验三个节点的
ODS op、字段与 `EVEN/ODD` 属性，然后按 TD 长度记录生成专用
`emitR_StaticExtfContract_L*` C++ 函数。生成物在
`/tmp/ptoas-dag-probe/static-extf-generated.cpp`，**不参与产品构建**。

实测步骤（命令在上述 scratch 中运行）：

```bash
python3 /tmp/ptoas-dag-probe/make_static_extf_cpp_probe.py
c++ -std=c++17 -I$MLIR_SRC/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/static-extf-cpp-probe.cpp \
  -o /tmp/ptoas-dag-probe/static-extf-cpp-probe \
  $($LLVM_BUILD/bin/llvm-config --cxxflags --ldflags --libs TableGen Support) \
  -L$LLVM_BUILD/lib -lMLIRTableGen -Wl,-rpath,$LLVM_BUILD/lib
/tmp/ptoas-dag-probe/static-extf-cpp-probe -gen-typed-extf-cpp-probe \
  -I include -I lib/PTO/Transforms/VMI/rules -I $MLIR_SRC/include \
  -I $LLVM_BUILD/include /tmp/ptoas-dag-probe/static-extf-cpp-probe.td \
  -o /tmp/ptoas-dag-probe/static-extf-generated.cpp
c++ -std=c++17 -fsyntax-only -Iinclude -I$PTO_BUILD/include \
  -I$MLIR_SRC/include -I$LLVM_SRC/include \
  -I$LLVM_BUILD/tools/mlir/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/static-extf-generated.cpp
```

这里 `MLIR_SRC=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir`，
`LLVM_SRC=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm`，
`LLVM_BUILD=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared`，
`PTO_BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon`。
四个命令均退出 `0`。生成物包含六个可编译函数：`L=2,4,8,64,128` 各有
`1 -> 2` 固定槽，`L=256` 有 `2 -> 4` 固定槽，顺序为
`EVEN0, EVEN1, ODD0, ODD1`；`L=1` 在生成文件中标为规则不适用。
把 TD 列表额外加入 `100`，TableGen backend 退出 `1` 并报告
`error: element count is outside the seven legal lengths`。

真实 lowering 对同一组 scratch IR 的实测命令是
`$PTO_BUILD/tools/pto-test-opt/pto-test-opt cell_L.pto
-vmi-lower-unified-to-legacy -vmi-to-vpto`；`L=2,4,8,64,128,256`
分别输出 `2,2,2,2,2,4` 个 `pto.vcvt`，`L=1` 报
`VMI-RESIDUAL-OP: failed to convert all VMI ops/types to VPTO`。这与该规则的
物理 arity 前置条件一致。scratch 的 arity 公式目前直接写在 probe backend
里；**尚未**由 TD 同时驱动 OneToN 类型转换和生成函数，且仅完成语法编译，
未接入真实 lowering 执行。后续 scratch 将 arity 关系声明在 TD 并对
类型投影与发射两个消费者统一生成，见下一节。

## 单一 TD arity 声明的双消费者试验（2026-10-12）

继续在 `/tmp/ptoas-dag-probe/shared-arity-probe.td` 试做。该文件只为
`f16 C -> f32 D<2>` 定义七个 `StaticExtfShape<L>` 记录；`sourceArity`
与 `resultArity` 用 TableGen 原生 `!div/!add/!sub` 从物理 vreg 的
`2048` bit、元素存储位宽 `16/32`、结果 factor `2` 和 `L` 求出，
没有逐长度填写 arity。规则另声明 `requiredResultsPerSource = 2`。
这组 scratch 参数是物理与布局事实的临时承载，不表示 ODS 已含有
完整 VMI arity 语义；正式记录应复用已有 ODS/type/layout 数据并补足
ODS 缺少的关系。它也只覆盖这一个规则族，尚未推广到 mask、group slots
或 block deinterleaved。

同一个 `arityCells` 列表经 MLIRTableGen backend 输出两种消费者：

1. `kTypeProjection` 与 `projectExtfTypes`，按 cell 给出 OneToN 所需的
   `!pto.vreg<128xf16>`/`!pto.vreg<64xf32>` 个数；
2. 六个 `emitR_SharedExtfContract_L*` 专用函数，使用相同 cell 的
   source/result arity 作入口检查并固定 `EVEN`、`ODD` 的 result 槽序。

实测命令与结果：

```bash
# cwd = 指定的 port-upgrade-recon 工作树；LLVM/MLIR/PTO 路径同上节
c++ -std=c++17 -I$MLIR_SRC/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/shared-arity-cpp-probe.cpp \
  -o /tmp/ptoas-dag-probe/shared-arity-cpp-probe \
  $($LLVM_BUILD/bin/llvm-config --cxxflags --ldflags --libs TableGen Support) \
  -L$LLVM_BUILD/lib -lMLIRTableGen -Wl,-rpath,$LLVM_BUILD/lib
/tmp/ptoas-dag-probe/shared-arity-cpp-probe -gen-shared-arity-cpp-probe \
  -I include -I lib/PTO/Transforms/VMI/rules -I $MLIR_SRC/include \
  -I $LLVM_BUILD/include /tmp/ptoas-dag-probe/shared-arity-probe.td \
  -o /tmp/ptoas-dag-probe/shared-arity-generated.cpp
c++ -std=c++17 -fsyntax-only -Iinclude -I$PTO_BUILD/include \
  -I$MLIR_SRC/include -I$LLVM_SRC/include \
  -I$LLVM_BUILD/tools/mlir/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/shared-arity-generated.cpp
python3 /tmp/ptoas-dag-probe/check_shared_arity_real_ir.py
```

三个 C++/TableGen 命令退出 `0`；生成文件含七个 `kTypeProjection`
cell、`projectExtfTypes` 和六个专用发射函数，并通过语法编译。对已有
`pto-test-opt` 输出的函数签名，Python 对账对 `L=2,4,8,64,128,256`
均报告 `PASS`，分别为 `1->2`（前五项）与 `2->4`（最后一项）。
`L=1` 的 type projection 是 `1->1`，该规则被 `1:2` 条件排除；现有
lowering 对这个单独用例报 `VMI-RESIDUAL-OP`。将 TD 中的
`resultArity` 故意加一，backend 退出 `1`：
`TD arity cell disagrees with VMI physical arity formula`；加入 `AC100`
同样退出 `1`：`arity cell is outside the seven legal lengths`。

这验证了**一个 TD arity 声明可同时生成类型投影和发射槽检查**，且
生成的 C++ 能与现有 ODS builder 签名一起编译。当前
`projectExtfTypes` 只是可编译的独立函数，未挂到产品的
`VMIToVPTOTypeConverter::addConversion`；专用发射函数也未实际创建 IR。
因此“二者共同替代现有 OneToN/lowering 且保持所有语义”仍是下一阶段
集成验证，不能由本试验直接断言。

## 规则无关的类型投影：101 个静态 cell（2026-10-12）

`/tmp/ptoas-dag-probe/global-type-projection.td` 将合法 L 列为
`[1,2,4,8,64,128,256]`，独立于任一发射规则声明 23 个代表性
类型/layout 族：`f32/f16/i8` contiguous，`f32` deinterleaved 2/4、
block deinterleaved 4、contiguous lane stride 2/4、deinterleaved 2 +
lane stride 2、`num_groups` 为 1/2/4/8 且 `slots` 为
1/8 的 group layout（含 stride 2/4），以及 `b16` mask 的 contiguous、
deinterleaved 2、contiguous lane stride 2。这个选择覆盖现有 OneToN
公式的 dense、split、block、group slots 与 mask granularity 分支；
**不是所有 element type 或所有合法 layout 参数的穷举**。

TableGen backend 在读取自定义族记录前，对仓库 ODS 的
`VMIVRegType`、`VMIMaskType`、`VRegType`、`MaskType`、`VMILayoutAttr`
记录核对参数名；物理容量采用当前 `VMI.cpp::getDataLanesPerPart`
的 `256 * 8 = 2048` bit（`VPTOTypeDefs.td` 也描述 vreg 为 256B），
存储位宽采用 `PTOTypeUtils.cpp::getPTOStorageElemBitWidth` 的
`f32=32/f16=16/i8=8`。`VMILayoutAttr` ODS 本身只列出
`kind/factor/blockElems/slots/laneStride`；其中 `slots` 是旧实现字段，
对应新 TD 的 `slots`。物理 arity、part/chunk 顺序
及 mask carrier granularity 仍需 VMI 类型投影语义；本 scratch 依据
`VMI.cpp::getVMIPhysicalArity`、`VMIHelpers.cpp::getDenseLogicalLanesInPart`
和 `getVMIMaskPhysicalGranularity` 实现。

复现命令（工作目录为指定工作树，变量路径见上一节）：

```bash
c++ -std=c++17 -I$MLIR_SRC/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/global-type-projection.cpp \
  -o /tmp/ptoas-dag-probe/global-type-projection \
  $($LLVM_BUILD/bin/llvm-config --cxxflags --ldflags --libs TableGen Support) \
  -L$LLVM_BUILD/lib -lMLIRTableGen -Wl,-rpath,$LLVM_BUILD/lib
/tmp/ptoas-dag-probe/global-type-projection -gen-global-type-projection \
  -I include -I $MLIR_SRC/include -I $LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/global-type-projection.td \
  -o /tmp/ptoas-dag-probe/global-type-projection.tsv
python3 /tmp/ptoas-dag-probe/check_global_type_projection.py
python3 /tmp/ptoas-dag-probe/check_global_slot_mapping.py
/tmp/ptoas-dag-probe/global-type-projection -gen-global-type-projection-cpp \
  -I include -I $MLIR_SRC/include -I $LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/global-type-projection.td \
  -o /tmp/ptoas-dag-probe/global-type-projection-generated.cpp
c++ -std=c++17 -fsyntax-only \
  /tmp/ptoas-dag-probe/global-type-projection-generated.cpp
```

上述命令均退出 `0`。TSV 含 101 个 cell；Python 逐族生成只有 VMI
类型的 identity 函数，调用现有 `$PTO_BUILD/tools/pto-test-opt/pto-test-opt
-vmi-to-vpto`，对比转换后的参数与返回物理类型及数量，得到
`PASS=101 FAIL=0`。槽顺序另按 `VMI.cpp` 的 part-major/chunk 公式
独立对账，输出 `PASS slot-order equations 101/101 cells`；这是**公式级**
对账，尚未逐 lane 调用真实 `mapLogicalLaneToPhysical`。C++ backend 从
同一份 TD 生成 101 行 `kGlobalTypeProjections`，`-fsyntax-only` 通过。
负例：TD 加 `L=100` 时退出 `1`，报告
`illegal or duplicate VMI elementCount`；将 deinterleaved factor 改为
`3` 时退出 `1`，报告 `invalid deinterleave factor`。新增负向 scratch 拒绝
`lane_stride=3`、`num_groups=16`、`slots=2/4`，分别报告
`invalid lane_stride: expected 1, 2, or 4`、`invalid num_groups: expected 1, 2, 4, or 8`、
`invalid slots: expected 1 or 8`，退出码均为 `1`。

**待查的集成边界**：当前 layout verifier 仅限制 lane stride 为正数，
`num_groups/slots` 也没有全局闭集；仅有七种 L 不能推出全部布局可枚举。
正式生成可以先覆盖规则 TD 实际声明的有限 layout 族，并对未覆盖组合
给出显式诊断；若要让全局 OneToN 转换完全静态化，必须先确定布局参数的
合法域，或为未枚举的域保留独立的结构化公式路径。实际
`VMIToVPTOTypeConverter::addConversion` 接线、packed 元素类型和逐 lane
映射仍未完成，本轮不改变产品行为。

## Group-slot widen shadow（2026-10-12）

在 `/tmp/ptoas-dag-probe/group-slot-shadow.td` 中，用真实 ODS
`PTO_PsetB16Op`/`PTO_PsetB8Op`/`PTO_VcvtOp` 声明三条 group-slot widen
cell。图固定为一个 `PAT_ALL` mask 节点加一个按
`zipParts(sourceParts, resultTypes)` 展开的 `vcvt` 节点；`slots` 只参与
OneToN physical part 数量，不写入 ODS DAG 的 operand 索引。

命令：

```bash
/tmp/ptoas-dag-probe/static-plan-compiler -gen-static-plan \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/group-slot-shadow.td \
  -o /tmp/ptoas-dag-probe/group-slot-shadow.out
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_group_slot_widen.pto -vmi-to-vpto \
  -o /tmp/ptoas-dag-probe/group-slot-widen-real.mlir
python3 /tmp/ptoas-dag-probe/check-group-slot-shadow.py \
  /tmp/ptoas-dag-probe/group-slot-shadow.out \
  /tmp/ptoas-dag-probe/group-slot-widen-real.mlir
```

三条命令退出码均为 `0`。checker 输出：

```text
PASS widen_gs8_lane_stride2: pset=pset_b16/PAT_ALL vcvt=1 part=EVEN
PASS widen_gs16_lane_stride2: pset=pset_b16/PAT_ALL vcvt=2 part=EVEN
PASS widen_gs8_lane_stride4: pset=pset_b8/PAT_ALL vcvt=1 part=P0
PASS widen_gs_slots1: pset=pset_b16/PAT_ALL vcvt=8 part=EVEN
```

这证明 group-slot 规则也能由 ODS DAG 加有限展开轴表达；但
`zipParts`、`sourceParts` 和 `resultTypes` 仍是 VMI 规则层字段，不能由 ODS
自动推出。checker 只验证计划结构与现有 lowering 的 op/part/数量，不替换
产品路径，也未覆盖任意 `num_groups` 或未声明的 slots 值。

## Group-slot narrowing shadow（2026-10-12）

`/tmp/ptoas-dag-probe/group-slot-narrow-shadow.td` 验证 narrowing 的另一条
真实规则：ODS DAG 固定一个 `PTO_PsetB32Op`，再按
`zipParts(sourceParts, resultTypes)` 展开 `PTO_VcvtOp`；`rnd=R`、`sat=SAT`
和 `part=EVEN` 都由 DAG 字段绑定。`slots` 的规则派生只影响 mask pattern：
`slots=1 -> PAT_VL1`，`slots=8 -> PAT_VL8`。

实测命令：

```bash
/tmp/ptoas-dag-probe/static-plan-compiler -gen-static-plan \
  -I include -I lib/PTO/Transforms/VMI/rules \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  /tmp/ptoas-dag-probe/group-slot-narrow-shadow.td \
  -o /tmp/ptoas-dag-probe/group-slot-narrow-shadow.out
$PWD/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_group_slot_truncf_slots1.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto \
  -o /tmp/ptoas-dag-probe/group-slot-narrow-slots1.mlir
$PWD/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_group_slot_truncf_slots8.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto \
  -o /tmp/ptoas-dag-probe/group-slot-narrow-slots8.mlir
python3 /tmp/ptoas-dag-probe/check-group-slot-narrow-shadow.py \
  /tmp/ptoas-dag-probe/group-slot-narrow-shadow.out \
  /tmp/ptoas-dag-probe/group-slot-narrow-slots1.mlir \
  /tmp/ptoas-dag-probe/group-slot-narrow-slots8.mlir
```

命令退出码均为 `0`，checker 输出：

```text
PASS vmi_to_vpto_group_slot_truncf_slots1: pset_b32/PAT_VL1 vcvt=8 part=EVEN rnd=R sat=SAT
PASS vmi_to_vpto_group_slot_truncf_slots8: pset_b32/PAT_VL8 vcvt=1 part=EVEN rnd=R sat=SAT
```

`slots=8` 的真实输入先经过 `group_slot_load`，因此最终 IR 还包含该 load
物化的一个 `PAT_VL8`；shadow 计划自身只有一个 mask 节点。该试验说明
`slots` 到 mask pattern 的有限派生可以在 TD 中静态展开，但 pattern 选择仍是
VMI 规则语义，ODS 只能校验 `pattern/rnd/sat/part` 字段和 operation schema。

## BF16 group-reduce 多节点 shadow（2026-10-12）

`/tmp/ptoas-dag-probe/bf16-group-shadow.td` 验证真实
`evalGroupSlotBf16Reduce` 的多节点结构。seed 阶段是共享的
`pto.pset_b16 PAT_ALL -> pto.vdup`；part 阶段按
`zipParts(sourceParts, resultTypes)` 展开：

```text
vbitcast(source) -> carrier
vdintlv(carrier, sharedZero) -> low, high
vbitcast(high) -> result
```

scratch backend 直接用 MLIR `Operator` 校验五个 ODS 节点的字段和序位，确认
`vdintlv` 的 `rhs` 绑定同一个 `zeroCarrier`，并拒绝不存在的字段。适用性元数据
固定为 `num_groups={2,4,8}`、`slots={1,8}`、`rounding=Z`、`saturate=NOSAT`、
source/result group layout 与 lane stride 相同、fastmath 开启。

实测命令：

```bash
LLVM_BUILD=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
MLIR_SRC=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir
c++ -std=c++17 -I$MLIR_SRC/include -I$LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/bf16-group-shadow.cpp \
  -o /tmp/ptoas-dag-probe/bf16-group-shadow \
  $($LLVM_BUILD/bin/llvm-config --cxxflags --ldflags --libs TableGen Support) \
  -L$LLVM_BUILD/lib -lMLIRTableGen -Wl,-rpath,$LLVM_BUILD/lib
/tmp/ptoas-dag-probe/bf16-group-shadow -gen-bf16-group-shadow \
  -I include -I lib/PTO/Transforms/VMI/rules -I $MLIR_SRC/include -I $LLVM_BUILD/include \
  /tmp/ptoas-dag-probe/bf16-group-shadow.td \
  -o /tmp/ptoas-dag-probe/bf16-group-shadow.out
$PWD/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  test/lit/vmi_new/vmi_to_vpto_group_slot_truncf_bf16_zero.pto \
  -vmi-lower-unified-to-legacy -vmi-to-vpto=vmi-fastmath=true \
  -o /tmp/ptoas-dag-probe/bf16-group-real.mlir
python3 /tmp/ptoas-dag-probe/check-bf16-group-shadow.py \
  /tmp/ptoas-dag-probe/bf16-group-shadow.out \
  /tmp/ptoas-dag-probe/bf16-group-real.mlir
```

命令退出码均为 `0`，输出：

```text
PASS group_reduce_result_2_slots1: seed=1 parts=2 vdintlv=2 high-only=1 returns=2
PASS group_reduce_result_4_slots1: seed=1 parts=4 vdintlv=4 high-only=1 returns=4
PASS group_reduce_result_8_slots8_stride2: seed=1 parts=1 vdintlv=1 high-only=1 returns=1
PASS group_reduce_result_8_slots8_stride1: seed=1 parts=1 vdintlv=1 high-only=1 returns=1
```

反例对账同样通过：关闭 `vmi-fastmath` 时上述四个 case 均回到 `vcvt`；
`SAT` 和 source/result stride 不匹配的 case 也不生成 `vdintlv`。把 DAG 中
`rhs` 字段改成不存在的 `bogus`，TableGen backend 退出 `1` 并报告
`field not in ODS op: bogus`。

该试验证明静态 DAG 可以表达共享 seed、三节点嵌套链、只取多结果中的 `high`
以及按 OneToN part 数展开；但 fastmath、rounding、saturate 和 layout 相等性
仍是 VMI 规则适用条件，不能从 ODS schema 自动推导。
