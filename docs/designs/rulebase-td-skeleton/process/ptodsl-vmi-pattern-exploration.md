<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI pattern 编译期投影探索

> 当前状态（2026-10-15）：默认构建先从 ODS 导出 op schema，再由
> `tools/vmipat-gen/vmipat_gen.py` **一次运行**生成 arity 与 pattern
> 两份 `.inc`，随后编译 PTOIR、PTOTransforms、ptoas。Python 直接计算
> pattern 端口；C++ probe 不参与生成。当前 catalog 有 1005 条候选，其中
> 53 条是相对 952 条基线新增的候选。下文保留迁移前的探索记录。

### unary 声明改写与整数形态增量（2026-10-15）

`patterns/unary.py` 现在沿用 `vcvt.py` 的具名 `@pattern` 函数：root、
N、输入/输出类型和逐物理 part 的 VPTO 数据流直接写在同一处；公共
`pset_b8/b16/b32 PAT_ALL` 构造由小函数复用。保留原有 39 条规则的
名称、顺序、cost 和 fragment，加入 `vabs/vneg` 的 `si8×256` 与
`si16×128/256` 六条候选，以及 `not` 的 `si8/si16/si32` 六条候选；
本轮再加入 `vabs bf16×128/256` 两条候选，生成日志为
`VMIPAT_OK rules=1005 ops=709`。
这些新候选均为完整 contiguous 物理 chunk；显式 mask 和部分 chunk
仍走旧路径。`vmi_vmipat_unary_trial.pto` 新增 `vabs si8×256` 与
`vneg si16×256`，实测选择对应规则并得到一条和两条 VPTO op。
`vabs bf16×256` 实测选择对应规则并得到两条 `pto.vabs`。

曾试加 `vnot` 的 VReg 形态，但真实三段 pass 链报
`VMI-RESIDUAL-OP: dual-form bitwise op must be split`。原因是 trial
匹配公开 `pto.vmi.vnot` 后会阻止旧 pass 将其拆成 VReg 专用
`pto.vmi.not`；当前 VMI-to-VPTO 预检不接受未拆分的 root。现已改为
让 pattern root 使用规范化后的 `pto.vmi.not`：统一 lowering 先按输入
类型拆分公开 root，trial 开启时把标记转移到 VReg 形态，随后 layout
assignment 选择 `unary_not_*`，VMI-to-VPTO 再执行 `pset + pto.vnot`。
Mask 形态继续走 `pto.pnot` 旧路径。

### 历史：初次纳入无显式 mask 的 unary pattern（2026-10-15）

`patterns/unary.py` 声明真实 `pto.vmi.vabs/vneg/vrelu/vsqrt/vexp/vln`
到同名 VPTO op 的物理图，`vmipat_gen.py` 同一次生成 layout 候选、
`predicateSetup/semantic` cost 和 lowering fragment。初次新增 39 条覆盖
连续布局且每个物理 chunk 恰好填满的 `f16/f32`，以及 `vabs/vneg/vrelu`
的 `si32` 形态；`f16` 计数为 128/256，`f32/si32` 为 64/128/256。
每个图共享一条 `pset_b16/b32 PAT_ALL`，每个物理 chunk 发射一条 unary
VPTO op。此范围内 `PAT_ALL` 与旧路径的隐式全有效 mask 一致。

匹配器只接受一个源 operand、无 `pmode` 属性的 root；因此显式 mask、
部分 chunk 和未列出的类型继续走原有 lowering。ODS 的 variadic mask
只用于校验 root schema；生成图的输入仍只有 source。OneToN 试用
pattern 现在按 catalog 的 root 名注册，共用同一个 fragment 克隆路径，
没有为六个 op 编写单独的 C++ 构造函数或分派。此扩展仍受原有
`ptodsl-vcvt-trial=true` 试验开关控制；默认路径不变。开关名后续可以
单独重命名，此次保留以免改变 CLI 合同。

实测 `cmake --build "$BUILD" --target PTOASCompiler pto-test-opt -j4`
通过，生成日志为 `VMIPAT_OK rules=991 ops=709`。对照旧快照，前 952
条的 metadata 和 `pto-test-opt` 规范化 fragment 全等
（`OLD_PREFIX_EQUAL rows=952 canonical_bytes=401783`）；991 条 fragment
全部经真实 PTOIR parser/verifier 验证
（`ALL_FRAGMENTS_VERIFIED rows=991 canonical_bytes=418695`）。
`vmi_vmipat_unary_trial.pto` 实测 `vabs f32×128` 选择
`unary_vabs_f32_128` 并产生两条 `pto.vabs`，`vneg f16×256` 产生两条
`pto.vneg`，`vrelu si32×64` 产生一条 `pto.vrelu`；32×f32 部分 chunk
仍生成 `PAT_VL32`，显式 mask 仍直接传给原有 `pto.vabs`。
新用例与 10 个既有 trial/unary lit 用例合计 11/11 通过。
再按生成的 `summary.json` 构造全部 39 个真实 root，执行同一三段 pass
链，逐函数核对物理 op 个数，结果为
`UNARY_END_TO_END_OK rules=39 physical_ops=81`。这项核对也验证了
`vsqrt/vexp/vln` 及所有声明的类型和长度，而不只覆盖上述三个示例。

### 单阶段生成：Python 是 arity 与 pattern 的事实源

`arity_contract.py` 的表达式节点同时被 Python 求值、被渲染为
`getVMIPhysicalArity(Type)` 的 C++ 定义。`physical_parts_vreg()` 与
`physical_parts_mask()` 直接给出物理端口类型；`vmipat_gen.py` 对每条
pattern 的输入、输出调用 Python 计算，不再调用 PTOIR probe。
生成函数仍在运行时从 PTOIR 类型对象读取元素数、元素位宽及 layout
字段；这些是 ODS/PTOIR 已有的类型信息，不是第二份 arity 公式。

构建依赖是 `llvm-tblgen --dump-json → Python 同时写出
build/vmipat/{VMIPhysicalArity.gen.inc,VMIPATPatterns.gen.inc} → PTOIR →
PTOTransforms → ptoas`。`pto-vmi-pattern-probe` 只在编译完成后用于对账；
`pto-test-opt` 解析/验证生成的物理图也在编译后执行。实测
`Generating VMI arity and pattern catalogs from Python` 在 `PTOIR`
编译前出现，输出 `VMIPAT_OK rules=952 ops=709`；旧新 catalog 的
952 条元数据和规范化物理图相同，10 个相关 lit 用例通过。另将
Python 与新 `PTOIR` probe 对 112 个 vreg、mask、block 和 group
类型比较，输出 `PYTHON_PTOIR_EQUAL cases=112`；额外 21 个 group
和带 stride 的 mask 类型输出 `PYTHON_PTOIR_EXTRA_EQUAL cases=21`。
`cmake --build "$BUILD" --target PTOASCompiler -j4` 已链接生成
`python/ptoas/mlir/_mlir_libs/libPTOASCompiler.so`；仓库中的 `ptoas`
是配置时生成的 Python wrapper，没有同名 Ninja 目标。

当前单阶段生成仍输出**两份** `.inc`，因为一个由 PTOIR 编译、一个由
PTOTransforms 编译；它们来自同一次 Python 运行。Python 的完整 arity
合同覆盖已分配布局的 vreg/mask；pattern 候选仍只允许声明的七种
elementCount。未分配 layout 和 `pred` mask 的处理仍由 PTOIR verifier
负责。

## 历史：ODS-backed vmipat 初次接入（2026-10-15）

`vmipat_framework.py` 负责读取 `llvm-tblgen --dump-json` 的 ODS op
operand/result/attr schema，提供 `pto.vcvt(...)` 等按 ODS 字段名检查的
符号 SSA 调用、pattern 注册与 cost role 计数。
`patterns/{vcvt,integer_narrow,integer_widen,channel_split}.py` 只写有限
VMI 签名、物理数据流和每条指令的 cost role；新增 op 可在独立模块注册，
无需添加按 op 名分派的 C++ builder。ODS 中不存在的候选 layout、
语义图、cost 分类仍由 pattern 声明。当前接口仅支持固定端口、无 region
的物理 op；ODS 中的 variadic/region op 尚未实现图构造。

默认构建顺序为 `llvm-tblgen` 导出 ODS JSON → `vmipat_gen.py` 生成
952 条候选 → `pto-vmi-pattern-probe --verify-module` 用 PTOIR 解析并
verify 全部物理图 → 生成构建树内 `VMIPATPatterns.gen.inc` →
`PTOTransforms` 编译消费该文件。`include/PTO/Transforms/VMIPTODSLTrialPatterns.h`
保留公开结构/匹配接口及兼容名称，但 include 的是唯一命名的生成文件，
不会命中同目录下旧快照。生成器只需 Python 标准库、`llvm-tblgen` 和
链接 PTOIR 的 probe，不依赖 PTODSL Python binding 或 `PTOTransforms`。

当前 catalog 的 952 行由 780 条浮点及其他 vcvt、56 条整数收窄、
115 条整数扩宽和 1 条四结果 channel split 组成。`type_expansion.py`
只计算这些候选涉及的五种 dense/stride layout，生成时对每个唯一
VMI 类型调用 PTOIR probe 逐项核对物理类型；它尚未接管全域
`getVMIPhysicalArity()`，mask、block/group layout 和任意合法函数边界
仍由 PTOIR 处理。

从工作树根运行：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
cmake --build "$BUILD" --target ptoas-vmi-pattern-catalog-check -j4
python3 -S tools/vmipat-gen/compare_catalog.py \
  --oracle include/PTO/Transforms/VMIPTODSLTrialPatterns.inc \
  --candidate "$BUILD/lib/PTO/Transforms/vmipat/VMIPATPatterns.gen.inc" \
  --pto-test-opt "$BUILD/tools/pto-test-opt/pto-test-opt"
```

实测生成输出 `VMIPAT_OK rules=952 ops=709`，其中 `ops=709` 是可见
ODS schema 数，不能理解为已支持 709 个 root lowering。差分输出
`METADATA_EQUAL rows=952`、`FRAGMENTS_EQUAL rows=952
canonical_bytes=401783`：候选顺序、匹配字段、cost/role 及经
`pto-test-opt` 规范化的物理图与旧快照相同。`pto-test-opt` 及其
`PTOTransforms` 链接构建通过；以构建树 lit 配置运行
`vmi_ptodsl_{vcvt_trial,vcvt_short_trial,vcvt_samewidth_trial,
vcvt_integer_fp8_trial,channel_split_trial}`、整数窄化精确矩阵和
整数扩宽矩阵共 7 个用例，全部通过。给 probe 输入零结果的
`pto.vcvt` module 时退出 1，报告 `requires one result`，证实生成期
确实调用了真实 ODS verifier。`git diff --check` 与仓库 changed-code
检查均通过。

### 全域 physical arity 的独立生成合同（2026-10-15）

`VMIPATPatterns.gen.inc` 只存 op 候选，不能让 `PTOIR` 从它推导类型
arity：生成该 catalog 的 probe 自身链接 `PTOIR`，反向依赖会形成
`PTOIR → probe → PTOIR` 循环。现在 `tools/vmipat-gen/arity_contract.py`
在 `PTOIR` 构建前、无 PTOIR 可执行依赖地生成
`build/lib/PTO/IR/VMIPhysicalArity.gen.inc`；`VMI.cpp` include 该文件，
所以 `getVMIPhysicalArity(Type)` 的定义来自生成产物。OneToN converter、
mask 路径、布局验证和其他调用点仍通过原函数符号使用同一合同。
随后 probe 链接新 `PTOIR`，pattern 生成器用 probe 返回的物理类型列表
建立 `src` 和结果端口；有限五布局的 Python arity 公式已删除。

这一步是**单来源与构建顺序迁移**：生成的函数保留原有通用 arity
算法，覆盖 vreg、mask、block deinterleaved、group slots、任意正
elementCount 和已分配布局；不是由有限的 952 条 op pattern 枚举出
全域类型表，也没有改动类型 ABI 或收紧旧 verifier。ODS 提供类型和
layout 字段，但没有记录 physical arity 算法，因此这份跨 op 合同仍需
单独编写。其生成源目前是 C++ 函数模板，尚未变成可由 ODS 自动推导
的声明式规则。

实测顺序：`Generating VMI physical arity contract` → 编译 `PTOIR` →
链接 `pto-vmi-pattern-probe` → `VMIPAT_OK rules=952 ops=709` →
链接 `pto-test-opt`，退出 0；block mask、group slots、mask layout、
函数边界及 vcvt 等 9 个聚焦 lit 用例通过。直接调用新 probe，
`256xf16 contiguous` 返回 2 个物理 vreg，`64xf16
block_deinterleaved=2` 返回 2 个，`8xf32 num_groups=8` 在
`slots=1/8` 时分别返回 8/1 个；旧 verifier 仍接受的 `130xf16
contiguous` 返回 2 个，说明这次没有悄悄收紧类型域。

## 历史：PTODSL catalog 与构建校验（2026-10-14）

## 正式源码与构建校验（2026-10-14）

规则模块和公共生成器现位于
[`tools/ptodsl-vmi-pattern-gen/`](../../../../tools/ptodsl-vmi-pattern-gen/)，
不再由 `process/scratch` 提供构建输入。`PTOTransforms` 仍编译检入的
`include/PTO/Transforms/VMIPTODSLTrialPatterns.inc`；默认构建的
`ptoas-vmi-pattern-catalog-check` 目标在独立的
`pto-vmi-pattern-probe` 和本构建的 Python MLIR 绑定完成后，重新 trace
所有规则并逐字核对快照。
规则或快照变化会使校验重新运行；失配会使构建失败。

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
cmake --build "$BUILD" --target ptoas-vmi-pattern-catalog-refresh -j4
cmake --build "$BUILD" --target ptoas-vmi-pattern-catalog-check -j4
```

首次刷新输出 `CATALOG_OK rules=952`，新旧目录只相差生成器路径注释。
生成器查询物理端口不再运行 `pto-test-opt`，而是调用只链接 `PTOIR`
的 `pto-vmi-pattern-probe`；该工具直接使用
`getVMIPhysicalArity()` 和 `getDataLanesPerPart()`。例如：

```text
pto-vmi-pattern-probe '!pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>>'
=> ["!pto.vreg<128xf16>"]
```

`pto-test-opt` 仍可由显式差分测试命令使用，但不再是 catalog 生成或
校验的依赖。当前 PTODSL trace 本身仍导入链接了 `PTOTransforms` 的
Python MLIR 绑定，所以 `.inc` 还不能在完全构建 `PTOTransforms` 之前
自动生成；这是一条独立于端口查询的剩余依赖。构建命令用 Python `-S`
和本工作树的 `PYTHONPATH`，避免系统 editable 安装指向其他 PTOAS
工作树。若再拆出不依赖 `PTOTransforms` 的 PTODSL trace 绑定，才可将
refresh 目标改为构建树内的自动 `.inc` 输出。

### 物理端口归属与去除 probe 的顺序（2026-10-15）

`VMIPTODSLTrialPatterns.inc` 的每条 fragment 已有物理 `func.func` 参数及
返回类型；但生成器先调用 `physical_parts()` 查询源与结果类型，随后才
创建 block 参数、执行 PTODSL trace，并将 fragment 写入 `.inc`。因此
不能反过来用最终 `.inc` 为**本次** trace 提供参数个数。锚点：
`tools/ptodsl-vmi-pattern-gen/ptodsl_vmi_pattern_probe.py` 的
`specialize()`、`trace()` 和 `render_catalog()`。

物理分片数是 VMI **SSA 类型**的全局表示合同，不能由各 op pattern
独立决定。`VMIToVPTOTypeConverter` 会在 root 以外转换函数参数、返回值
及其他 VMI op；当前对 `VMIVRegType` 使用 `getVMIPhysicalArity()`、
`getVMIPhysicalDataElementType()` 和 `getDataLanesPerPart()`。同一
`!pto.vmi.vreg<NxT, layout>` 无论流经 `vcvt` 还是 `channel_split`，
必须展开成同一组物理类型。pattern 的职责是限定候选 root 签名，并将
这些物理输入接成具体指令图及物理结果顺序；例如 `channel_split`
pattern 显式连接两级 `vdintlv`，并返回四个结果。
锚点：`lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp`
的 `VMIToVPTOTypeConverter`、`VMIPartsTrial.cpp` 的 fragment 端口核对，
以及 `tools/ptodsl-vmi-pattern-gen/ptodsl_channel_split_patterns.py`。

建议分三步迁移，保持现有 VMI ABI 和 lowering 行为：

1. 保留 pattern 文件中的逻辑 `VReg[N, element, layout]` 签名及同条规则
   的 lowering/cost；保留现有 PTOIR 公式作为全局类型权威。
   `pto-vmi-pattern-probe` 暂作生成期读取这份合同的轻量接口，生成时
   继续核对所有 fragment 端口与 OneToN converter。它不定义第二套
   拆分算法，也不参与最终 `ptoas` 的运行时选图。
2. 先将 trace 所需的 Python IR/PTODSL 绑定与 `PTOTransforms` 解耦，
   打断 `PTOTransforms → .inc → Python binding → PTOTransforms` 构建环；
   再把 catalog 输出移到构建树，由 CMake 生成后编译，而不是检入源码
   树并在构建末端仅校验。当前链接锚点：
   `lib/Bindings/Python/CMakeLists.txt` 中 `PTOASCompiler` 的
   `PTOTransforms`，及 `lib/PTO/Transforms/CMakeLists.txt` 的 catalog
   check/refresh 目标。即使做到这一步，端口查询仍需先于 trace。
3. 不新增第二套 TD/合同语言。ODS 已定义 VMI 类型和 layout 的字段；
   物理展开应由一个跨 op 共用的 `VMIPhysicalTypeConverter` API 派生，
   生成器通过轻量 Python binding（过渡期可调用 `probe`）查询它，C++
   OneToN converter 也调用同一实现。先在有限、已覆盖的类型域对照
   PTOIR 公式，再逐域替换；未覆盖类型及 VMIMask 继续用现有公式或明确
   拒绝。不能只从 952 条 op 候选倒推出整个 VMI 类型宇宙的展开规则。
   全域覆盖、函数边界及非 `vcvt` op 的等价性尚待验证。

所以短期保留 `probe` 更稳妥；最终可以让生成器直接使用同一个轻量
类型 API 的 Python binding，去掉查询进程，而无需引入新的 TD 文件。
这里的“类型展开合同”是一个实现不变量，不是新的输入语言：ODS/MLIR
类型参数和 pattern 的 `VReg[N, element, layout]` 是唯一声明，物理端口
列表是对该声明调用统一 converter 后得到的派生值。
无论选哪种，`.inc` 是已特化 pattern 的编译结果，不应成为自身
生成过程的输入。

### 类型展开规则试验（2026-10-15）

pattern 作者仍只写 `VReg[N, T, layout]`，不写 `ports`。独立的
`tools/ptodsl-vmi-pattern-gen/ptodsl_vmi_type_expansion.py` 在同一 pattern
工具中定义 `expand_vreg(N, T, layout)`：先按 storage bits 得到每个
2048-bit 物理 vreg 的 lane 数，再按 contiguous、deinterleaved 或
lane stride 算每个 layout part 占用的物理 vreg 数。source 与每个
result 分别调用同一规则；规则不接收 op 名，也不接收另一端的类型。

生成器目前**先使用此规则的结果**创建 trace 参数和预期结果，再对
每个唯一类型调用 PTOIR `pto-vmi-pattern-probe` 逐项比较物理类型；
不一致即失败。新模块已列入 CMake 的 catalog 校验依赖。它覆盖当前
候选所用的五种 dense layout 拼写和 8/16/32-bit 元素类型，尚不处理
block deinterleaved、group slots、VMIMask 或整个 VMI 类型域；
`STORAGE_BITS` 也是过渡期的本层声明，需继续与 PTOIR 核对。
这轮只迁移物理端口类型/arity 的生成；逻辑 lane 到物理位置的映射
仍由 PTOIR 负责，相同的端口类型列表不能替代该映射合同。
生成器只接受公开合同的 `N ∈ {1,2,4,8,64,128,256}`；当前内部
VMI 类型 verifier 仍接受其他正数，不能据此扩大 pattern 的合法域。

从工作树根运行：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
PYTHONPATH="$BUILD/python:ptodsl:lib" \
PTO_VMI_PATTERN_PROBE="$BUILD/tools/pto-vmi-pattern-probe/pto-vmi-pattern-probe" \
.venv/bin/python -S tools/ptodsl-vmi-pattern-gen/ptodsl_vmi_pattern_probe.py \
  --check-catalog include/PTO/Transforms/VMIPTODSLTrialPatterns.inc \
  --emit-type-catalog "$BUILD/vmi-pattern-type-expansion.json" \
  --skip-lowering --quiet
```

实测 `CATALOG_OK rules=952`；生成的 JSON 含 221 个唯一逻辑类型及各自
的物理类型列表。比如 `256xf16, contiguous` 为 2 个
`!pto.vreg<128xf16>`，`256xf32, deinterleaved=2` 为 4 个
`!pto.vreg<64xf32>`。此前对 90 个组合的试验包含 `N=130`，
但它不属于公开七长度合同；该成功结果只说明旧 IR 的 verifier 和
物理展开公式仍接受此内部长度，不能作为新机制的支持证据；例如当前
probe 对 `130xf16, contiguous` 仍返回两个 `!pto.vreg<128xf16>`。
修正后逐项运行 `pto-vmi-pattern-probe`，将
`N={1,2,4,8,64,128,256}`、`T={f16,f32,ui8}` 与五种 layout 的
105 个结果同 `expand_vreg` 比较，输出
`TYPE_EXPANSION_OK cases=105 invalid_rejected=4`；负例
`N={0,3,130,512}` 均抛出 `ValueError`。pattern 注册入口对
`N=(130,)` 同样抛出 `ValueError`，现有 952 条规则照常注册。
`cmake --build "$BUILD" --target ptoas-vmi-pattern-catalog-check -j4`
退出 0。下一阶段需要让 C++ OneToN converter 消费同一
生成结果，并验证未被 op pattern 覆盖的函数类型、mask 和 layout；
在此之前不能声称 pattern 机制已成为全局物理表示的唯一权威。

### `.inc` 接管物理 arity 的边界（2026-10-15）

当前 `VMIPTODSLTrialPatterns.inc` 只有 op 候选和物理 fragment，未生成
全域类型展开表。`--emit-type-catalog` 另导出的 JSON 实测有 221 个
候选涉及的 vreg 类型，但 mask、block deinterleaved、group slots 均为
0 条。例如合法的 `64xf16, block_deinterleaved = 2` 不在目录中，而
`pto-vmi-pattern-probe` 返回两个 `!pto.vreg<128xf16>`。
`VMIToVPTOTypeConverter` 的 vreg 和 mask 分支都调用
`getVMIPhysicalArity()`；`lib/PTO/IR/VMI/VMI.cpp` 定义的同一函数还被
其他 lowering、layout 查询与验证调用。因此直接用现有候选 `.inc`
替换会漏掉没有 op pattern 的函数边界类型及上述布局。

构建上也不能让 `PTOIR` 消费当前 catalog：catalog trace 使用 Python
binding，binding 链接 `PTOTransforms`，而 `PTOTransforms` 链接 `PTOIR`；
当前生成器又通过 probe 调用旧 arity 函数逐类型对账。接管前应先从
独立于 op pattern 和 probe 的类型展开来源生成完整、可由 `PTOIR`
消费的 `.inc`，覆盖 vreg、mask 与合法 layout 域，并对函数边界及
旧测试做等价性验证。旧内部 IR 中的 `N=130` 不应进入新合法域；迁移
这些测试和收紧 verifier 需要与全局替换一同处理。在此之前，现有
221 条类型记录只能作候选覆盖域的交叉校验，不能取代全局函数。

### 先解开 pattern trace 的构建依赖（2026-10-15）

pattern trace 只创建/解析类型和 op、构建 `func.func`，再调用
`module.operation.verify()`；不运行 `PTOTransforms` 的 pass。
ODS 生成的 `_pto_ops_gen.py` 提供 Python op builder，但 PTO 自定义类型
和属性的 Python 构造器来自 `PTOModule.cpp`/`PTOCAPI`，类型解析、dialect
注册及 verifier 仍需 `PTOIR`。所以最小 trace 依赖是 MLIR Python CAPI、
ODS Python builder、PTO 类型绑定与 `PTOIR`，不是单独的 TD 输出。

当前 `lib/Bindings/Python/CMakeLists.txt` 把 `PTOIR`、`PTOTransforms`、
`PTOASCompilerImplementation` 一起嵌进 `PTOASCompiler` common CAPI；
`python/pto/dialects/pto.py` 从 `ptoas._core` 取得类型绑定，
`ptodsl/ptoas/__init__.py` 又在包导入时主动加载 `_core`。
实测只执行 `import ptoas.mlir.ir; import ptoas.mlir.dialects.pto`，
输出 `core_imported True`、`core_has_main True`、
`pto_vreg_from_core True`。因此仅改 generator 的 CMake `DEPENDS`
不能断开实际二进制依赖。

建议将 common CAPI 缩成 IR-only DSO（MLIR CAPI + `PTOCAPI` +
`PTOIR`），让 ODS Python 模块和单独的 PTO 类型绑定模块依赖它；把
编译器实现与 `PTOTransforms` 放到后构建的 runtime DSO，保留现有
`ptoas._core` 的公开入口。`ptoas` 包加载和 `pto.py` 的类型导入需改为
IR-only 模块优先，完整 `_core` 按需加载；同一 Python 进程中的两个
模块必须共用一个 MLIR CAPI/Context，不能静态复制两套运行时。
然后让 `PTOIR + IR-only Python + PTODSL + probe` 先生成/校验 catalog，
再构建 `PTOTransforms` 与完整编译器。wheel/在线构建的模块清单和
RPATH 也要同步调整。此处是依赖图设计，拆分后的链接与导入试验待做。

### 独立 `vmipat` DSL 候选（2026-10-15）

另一条解环路径是不让 pattern 生成器导入 `ptodsl.pto` 或
`ptoas.mlir`。保留现有 Python 函数形态中的 `@pattern`、
`VReg[N,T,layout]`、物理分片循环和 `pto.vcvt`/`pto.vdintlv`
调用，但让 `vmipat` 的 `pto` 只构建符号 SSA 图，不创建 MLIR IR。
`pto-tblgen` 已能从 ODS 生成包含 op 名、operand/result 序位及属性的
`PTOODSOpSchema.gen.inc`；可从同一 `Operator` 记录增加结构化 schema
输出给 `vmipat`，避免解析 C++ `.inc` 或手写逐 op builder 映射。
符号图记录具体物理端口类型、节点、属性、结果连接和 cost role；
由只链接 `PTOIR` 的构建期工具创建/验证真实 MLIR，再生成同一份候选
表与 lowering `.inc`。类型展开仍必须由独立的跨 op 合同提供，不能
由 `vcvt` 或 `channel_split` 的 pattern 猜测。

预期构建顺序是 `pto-tblgen/ODS → schema → vmipat 符号图 → PTOIR 图验证
与 .inc 生成 → PTOTransforms → 完整 Python 绑定`。这样规避上节的
Python DSO 拆分，但需要实现受限的符号值/多结果连接、schema 导出和
通用图验证器；Python 层不得另造 MLIR 类型系统或按 op 名写专用 C++
映射。先用 `f16 → f32` 的多分片 `vcvt` 和四结果 `channel_split` 做
scratch 差分：两者都能生成原有 fragment、候选 layout/cost 和最终
VPTO，才决定是否用它替换当前 PTODSL trace。下面记录两条规则的
独立 scratch 试验；正式构建集成仍待做。

### 独立 `vmipat` 的两条真实图试验（2026-10-15）

试验源码是 [`process/scratch/vmipat_probe.py`](scratch/vmipat_probe.py)，
不参与默认构建。它用 `llvm-tblgen --dump-json` 读取**当前**
`PTOOps.td` 包含的 VMI/VPTO ODS records；通用 `Graph.emit()` 按 ODS
字段名核对 operand、可选/必填 attr、固定 result 数，再构建符号 SSA。
`vcvt` pattern 明确写出 `EVEN/ODD × source chunk`；`channel_split`
pattern 明确写出四条两级 `vdintlv` 及四路结果顺序。成本由图节点的
显式 role 计数，不按 op 名猜用途。生成过程中只用 Python 标准库和
既有纯 Python `expand_vreg()`，没有导入 PTODSL 或 MLIR Python binding。

从工作树根运行（输出位于仓库本地构建目录，未加入产品构建）：

```bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
"$LLVM/bin/llvm-tblgen" --dump-json -I include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I "$LLVM/include" include/PTO/IR/PTOOps.td -o /tmp/pto-vmipat-ods.json
python3 -S docs/designs/rulebase-td-skeleton/process/scratch/vmipat_probe.py \
  --ods-json /tmp/pto-vmipat-ods.json --out-dir "$BUILD/vmipat-scratch"
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  "$BUILD/vmipat-scratch/cvt_f16_to_f32_c_d2_256.mlir"
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  "$BUILD/vmipat-scratch/split4_f32_c_256.mlir"
```

实测 `llvm-tblgen` 与生成器均退出 0。生成器输出：
`cvt_f16_to_f32_c_d2_256: inputs=2 outputs=4 nodes=5`，成本
`instructionTotal=5, semantic=4, predicateSetup=1`；
`split4_f32_c_256: inputs=4 outputs=4 nodes=4`，成本
`instructionTotal=4, semantic=4`。`N={0,3,130,512}` 全部拒绝。
对两条规则涉及的四个逻辑类型逐一运行
`$BUILD/tools/pto-vmi-pattern-probe/pto-vmi-pattern-probe '<type>'`，
PTOIR 返回的端口数分别为 2、4、4、1，类型列表与 scratch 相同。
两份 fragment 经 `pto-test-opt` 解析、ODS verifier 和规范打印均退出 0。
使用当前检入 catalog 中同名片段作独立参照，以同一 `pto-test-opt`
规范化后逐字比较，分别输出 `canonical_equal=True bytes=756` 和
`canonical_equal=True bytes=864`；共享 mask、四条 `vcvt` 与
四条嵌套 `vdintlv` 的输入连接、输出顺序一致。
`llvm-lit -s -j2` 运行现有 `vmi_ptodsl_vcvt_trial.pto`、
`vmi_ptodsl_channel_split_trial.pto`，2/2 通过。试验还输出
`vmipat-trial.json` 和同现有 `VMIPTODSLTrialPattern` 字段顺序的
`vmipat-trial.inc`，供审阅 layout/cost/lowering 的同源投影。

边界：scratch 仍借用当前纯 Python 类型展开表，未替换 PTOIR 全域
arity 合同；ODS JSON 来自 `llvm-tblgen`，正式流程宜在 `pto-tblgen`
增加结构化 schema 后端。`pto-test-opt` 只在**生成后验证**片段，
不是生成依赖；本次没有把新 `.inc` 编进 `PTOTransforms` 或单独执行
新 catalog 的 allocator/OneToN 端到端测试。现有 catalog 的两条片段
与新片段规范化相同且其 lit 通过，是可替换性的有限证据，不能等同于
完成构建解环。正式迁移须先让构建树里的 schema、图、类型合同及
`.inc` 在 `PTOTransforms` 前生成，再以同名 catalog 做完整差分，最后
移除 PTODSL trace 对 `PTOTransforms` 的构建依赖。

### ODS 自动接口试验（2026-10-15）

同一 scratch 生成器现从 ODS record 为每个 op 暴露可调用的
`pto.<mnemonic>(...)` 符号接口。它按 ODS 的 operand、attr、result
字段名生成可查询签名，并由通用适配器记录 SSA；规则作者不再调用
`graph.emit()`。例如实测签名为：

```text
pto.pset_b16(*, pattern, result, role)
pto.vcvt(input, mask, *, rnd=None, sat=None, part=None, result, role)
pto.vdintlv(lhs, rhs, *, low, high, role)
```

当前 `vcvt` 规则的物理数据流是：

```python
mask = pto.pset_b16(pattern="PAT_ALL", result="!pto.mask<b16>", role="predicateSetup")
outputs = tuple(pto.vcvt(part, mask, result=result_types[0], part=selector,
                         role="semantic")
                for selector in ("EVEN", "ODD") for part in graph.inputs)
graph.finish(outputs)
```

`channel_split` 则用 `pto.vdintlv(lhs, rhs, low=lhs.type,
high=rhs.type, role="semantic")` 连接原有两级图。`result`、`low/high`
仍需显式提供物理类型：ODS 只约束为 `PTO_VectorType`，没有给出
`vcvt` 的目标元素类型和 lane 数推导式。`role` 是 pattern 的成本归属，
也不能从 ODS mnemonic 唯一推断。两条规则的调用和顺序均未写逐 op
C++ builder 分支。

以本节前述 `llvm-tblgen --dump-json` 和生成器命令重跑，输出
`ODS_API names=709 region_ops=7 variadic_ops=49`；
`vmipat-ods-api.json` 保存 709 个可查签名。逐一经 Python 属性访问
并调用 `inspect.signature()`，得到 `ODS_API_ACCESS_OK 709`；
`pto.and/or/vmi.not/yield` 用机械别名 `and_/or_/not_/yield_`，
无别名冲突。未知 attr 与缺失 operand 的负例均被拒绝。
两条生成片段由 `pto-test-opt` 规范化后与检入 catalog 的对应片段
再次逐字相同；成本数与上节一致。

这是动态 ODS 接口与固定结果数物理图的验证，不是完整 Python stub
或正式模块。49 个 variadic op 和 7 个带 region 的 op 都有接口签名，
但调用会明确报 `NotImplementedError`；复杂属性默认值、region 图和
所有 op 的物理类型推导未覆盖。若正式采用，需由 `pto-tblgen`
导出结构化 schema，并给这些 ODS 形态补齐通用构图能力，再在构建树
生成 `.inc`；不能仅凭 709 个签名声称 709 个 lowering 已可用。

## 目标合同

ODS 继续定义 VMI/VPTO op 和类型的 IR 合同。每条 VMI pattern 在同一
PTODSL 来源中给出 root、有限的类型/元素数/layout/属性适用域、合法性
条件、候选优先级和物理 SSA lowering 图。layout 分配器需要在 lowering
之前查询**全部合法候选**，包括同一签名的多个备选实现及其分维成本；
不能依赖 TileLib 式的运行时只选一个模板，也不能维护第二份支持表。

建议的编译期路径是：

1. 从 ODS 类型合同和 pattern 明示的有限取值域枚举具体签名。任意
   Python 谓词不能反向求出支持集；只能在完整有限域上求值。无法
   静态枚举的条件不得悄悄进入支持表。
2. 对每个合法签名特化并 trace PTODSL lowering，取得带明确输入/输出
   物理端口的 SSA 图。静态展开 chunk 循环；动态循环、未解析调用、
   不确定的结果数和不合法的物理 op 应使该候选生成失败。
3. 以这份**已验证的特化图**为唯一中间产物，同时投影候选记录和
   lowering 片段。记录包含完整 root 签名、属性条件、目标架构、
   pattern 身份、物理端口类型、cost 向量及对应片段身份。同一签名的
   备选 pattern 分别保留，不在生成阶段合并成一行。
4. planner 查询候选记录并保存选中的 pattern 身份；lowering 使用该
   身份对应的片段做通用 SSA 代入和结果替换，不重新独立匹配一套
   lowering 规则。ODS verifier 和 OneToN 类型转换继续验证边界。

这个方案仍需要一层通用的 C++/MLIR 片段导入与 SSA 替换机制，但不应
为每个 `vcvt` 类型或 layout 手写 builder 分支。是否能沿用现有 in-process
PTODSL service，还是必须提前编译并序列化片段，待最小试验决定。

## 成本来源

从特化图的结果反向遍历，只计入可达的真实物理 op：多结果 op、共享
mask 建立各计一次；`pto.lowering.partN/packN` 等端口不计为指令。
`instructionTotal` 和 semantic、predicate setup、layout interleave、
deinterleave、unpack、pack、merge 等计数应随候选一起产生。指令用途
不能只按 op mnemonic 判断；一条 op 属于语义还是 layout 转换需要在
同一 pattern 中显式标注，并在生成时检查每个可达物理 op 恰有一个角色。
硬件延迟权重与候选排序仍属于 cost model 策略，不能从 op 数直接推出。

## 与现有 TileLib 的差额

`lib/TileOps/a5/tcvt.py` 已将 dtype、shape 谓词和 Python lowering
放在同一模板中。工作树根目录实测：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
PYTHONPATH="ptodsl:$BUILD/python:$BUILD/python/ptoas/_runtime/share/ptoas:lib" \
  python3 -m ptodsl.tilelib.render --op pto.tcvt --target a5 \
  --tile src=1x64@ub:f32 --tile dst=1x64@ub:i32
```

命令退出 0，选择 `template_tcvt_f32_to_i32_1d`，生成的 MLIR 含
`scf.for` 与 `pto.vcvt`（Python 同时打印一条 `runpy` 导入警告）。
这仅证明模板特化及产图。当前 `tilelib/_render_runtime.py` 创建的是
无返回值 `func.func`，并由 `ExpandTileOp` 导入 helper/call；它没有
VMI layout spec、多物理结果的局部 rewrite，也没有供 planner 使用的
完整候选和 cost 投影。动态 `scf.for` 的文本 op 数更不能当执行指令数。

## 最小证伪试验

限定真实 `pto.vmi.vcvt` 的 f16→f32、N=64/128、两个已确认合法的
layout 关系。用少量 PTODSL pattern 来源覆盖这些格子，验证：

- 所有生成的候选都能 trace、通过 ODS verifier 和 OneToN 端口检查；
- 候选表逐项列出签名、属性、pattern 身份和分维 cost，无多行漏行；
- planner 查询返回这些候选并将选择的身份传给 lowering；
- lowering 使用同一特化图替换真实 VMI root，最终 VPTO 与现有路径
  逐项比较，图中的物理 op 计数与 cost 投影一致。

在上述四项完成前，不能宣称 PTODSL 已解决 VMI 的支持表、cost 与
lowering 聚合。现有 PDLL 影子表也尚未接入 allocator，见
[PDLL 成本投影](pdll-vcvt-cost-projection.md)。

## 真实 vcvt 四格闭环试验（2026-10-14）

当时的独立脚本现已移至
[`tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_flat_probe.py`](../../../../tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_flat_probe.py)，
使用真实 `pto.vmi.vcvt`。每个 `@pattern` 只声明 root 与
有限 N 域；函数注解声明源/结果的逻辑 VMI 元素类型和 layout，函数体
直接写共享 mask、`vcvt` 的物理数据流及每条 op 的 cost role。
`@pattern`、`VReg`、`semantic` 和 `predicate_setup` 是此脚本的 Python
试验辅助 API，不是 PTODSL 内建语法。它将两个声明特化为四条具体
`Rule`，以 `pattern`
作为候选身份；用 PTODSL 构建物理 `func.func`，ODS verifier 验证片段，
从 `func.return` 反向切片，要求每个可达物理 op 恰有显式 cost role。
候选查询精确匹配源类型、结果类型和空属性条件，选中身份后，通用
`Operation.create`/SSA value 映射将同一片段导入真实 root，接上
`pto.lowering.partN/packN`，替换 root。没有按格子编写 C++ builder。

其中 c→d2 的完整作者写法（一次覆盖 N=64/128）：

```python
@pattern("pto.vmi.vcvt", N=(64, 128))
def cvt_f16_to_f32_c_d2(src: VReg[N, f16, C]) -> VReg[N, f32, D2]:
    mask = predicate_setup(pto.pset_b16(pto.PAT.ALL))
    even = semantic(pto.vcvt(src[0], pto.f32, mask, part=pto.VcvtPartMode.EVEN))
    odd = semantic(pto.vcvt(src[0], pto.f32, mask, part=pto.VcvtPartMode.ODD))
    return even, odd
```

注解里的 `VReg` 是逻辑 VMI 类型；函数参数 `src` 在特化时绑定为按
OneToN 类型转换得到的**物理分片序列**。脚本对每个逻辑类型生成
`func.func @arity_probe`，由当前 `pto-test-opt` 转换该函数签名，再以
结构化 MLIR `FunctionType` 读取物理输入/输出类型；因此无需手写
`ports` 或物理 vreg 的 lane 数。trace 时逐项检查返回值的物理类型，
数量不合则失败。此试验只查询、构造无属性 root；尚未实现属性条件语法。

从工作树根运行的命令（用 `.venv` 避开系统 Python 指向其他 PTOAS
工作树的 editable finder）：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
PTO_TEST_OPT="$BUILD/tools/pto-test-opt/pto-test-opt" \
PYTHONPATH="ptodsl:$BUILD/python:$BUILD/python/ptoas/_runtime/share/ptoas:lib" \
  .venv/bin/python tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_flat_probe.py
```

退出码 0。四格片段及原始 VMI root 均通过 Python ODS verifier；
`pto-test-opt -vmi-to-vpto=vmi-parts-trial=true` 对导入图与现有 PDLL
trial root 产生逐字相同的最终 VPTO，且最终 `pset_b16`、`vcvt` 数量
与投影 cost 相同，无残留 VMI/bridge op：

| 候选 ID | 源 → 结果 layout、N | 输入/输出物理端口 | instructionTotal | semantic | predicateSetup | layout 各类 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cvt_f16_to_f32_c_d2_64` | c → d2，64 | 1/2 | 3 | 2 | 1 | 0 |
| `cvt_f16_to_f32_c_d2_128` | c → d2，128 | 1/2 | 3 | 2 | 1 | 0 |
| `cvt_f16_to_f32_ls2_c_64` | ls2 → c，64 | 1/1 | 2 | 1 | 1 | 0 |
| `cvt_f16_to_f32_ls2_c_128` | ls2 → c，128 | 2/2 | 3 | 2 | 1 | 0 |

失败路径也已实测：导入桥接 op 后调用当前 Python `module.verify()`，
报 `unregistered operation 'pto.lowering.part1'`；当前 Python 扩展比
`pto-test-opt` 旧一天。默认 `-vmi-to-vpto` 未注册
`OneToNPartsTrialPattern`，会留下 `pto.vmi.pack` 并报
`VMI-RESIDUAL-OP`；使用 trial pass 后成功。这些不是语义图失败，
但正式接入需同步 Python registry，并明确公共桥接消解路径。

此独立试验用当前 OneToN pass 的输出间接取得物理端口数和类型；
生成目录随后被下面的 opt-in 编译器路径消费。只覆盖无
rounding/saturate 的 f16→f32，所有 layout 成本为零，不能据此证明
非零转换成本、属性分发或同签名多候选择优。

## Opt-in 编译器接入实测（2026-10-14）

`tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_flat_probe.py --emit-catalog`
从四条 PTODSL 特化图
生成 `VMIPTODSLTrialPatterns.inc`；其中同一条记录持有 root 类型签名、
ID、分维指令数和已验证的物理 MLIR 片段。`--check-catalog` 实测通过。
统一 op 前处理只对这四条可匹配的无属性 `pto.vmi.vcvt` 保留 root；
layout planner 从目录枚举候选，物理成本图读取同一记录的指令角色
计数，提交选中 ID；OneToN 按 ID 通用克隆片段并核对物理端口。
没有为四个格子分别编写 C++ builder，默认三个 pass 的行为不变。

从工作树根运行：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
"$BUILD/tools/pto-test-opt/pto-test-opt" test/lit/vmi_new/vmi_ptodsl_vcvt_trial.pto \
  -vmi-lower-unified-to-legacy=ptodsl-vcvt-trial=true \
  -vmi-layout-assignment=ptodsl-vcvt-trial=true \
  -vmi-to-vpto=ptodsl-vcvt-trial=true
```

命令退出 0：N=64/128 的 `c→d2`、`ls2→c` 均输出与片段一致的
`pset_b16`/`vcvt`，无 VMI 残留。只运行前两段时，IR 分别写出四个
`cvt_f16_to_f32_*` ID。第五个源/结果均未指定 layout 的真实 root 由
allocator 选中 `c→d2`，再得到两条 `vcvt`。若前处理启用 trial 而
layout pass 未启用，现报 `VMI pattern trial requires the layout pass
option`。默认 pass 链同一输入退出 0，第五格仍走现有
`vzunpack`/`vcvt` lowering。`llvm-lit -sv --filter
vmi_ptodsl_vcvt_trial $BUILD/test/lit` 通过 1/1。

主 CLI 也已接入默认关闭的 `--ptodsl-vcvt-trial`。实测命令：

```bash
"$BUILD/tools/ptoas/ptoas" --pto-arch=a5 --pto-backend=vpto \
  --emit-vpto --ptodsl-vcvt-trial \
  test/lit/vmi_new/vmi_ptoas_cli_pipeline.pto -o -
```

退出 0。对该真实 load/cvt/store 函数再加
`--mlir-print-ir-after=vmi-layout-assignment`，IR 显示 allocator 选中
`cvt_f16_to_f32_ls2_c_128`；最终函数的两条 `vcvt` 均为 EVEN 且共享
`pset_b16`。同文件的带 rounding/saturate 转换继续走原有路径。

这仍是有限范围的真实接入：目录由脚本显式生成并以 `--check-catalog`
校验，尚未加入 CMake 自动再生；只支持四条目录记录，属性条件和
非零 layout 转换指令尚未接入。成本图保存 semantic、predicate setup
及总指令数，但当前 solver 的主排序仍以布局转换/既有偏好为准，
不能据此宣称它已按总指令数选择最便宜的候选。

扩大验证：构建完成后以 `llvm-lit -s -j 8 --filter
'vmi_layout_assignment|vmi_to_vpto|vmi_ptoas_cli_pipeline|vmi_ptodsl_vcvt_trial'
$BUILD/test/lit` 运行 446 项，399 通过、47 失败；两个本次新增/修改
的回归均通过。失败多发生在未启用 trial 的既有布局及 FP4 转换用例。
旧的 2026-10-10 `pto-test-opt` 对 `vmi_layout_assignment_cast_roundtrip`
也给出同样的 contiguous/deinterleaved 断言失败；但旧二进制可通过
`vmi_to_vpto_extf_f4x2_to_bf16x2_ls4`，所以不能将全部 47 项判为
已存在失败。扩大回归的差异仍需在同一源码基线的独立构建中定位；
本试验的结论限于上述已实测的四格接入与 CLI 用例。

## 纯转换 `vcvt` 目录扩充（2026-10-14）

上述四格是原始试验基线。第一批按具体 `N` trace 出 171 条候选：
f16/bf16→f32 的 `c→d2`、`ls2→c`、`d2→d4` 各 19 条，共 38 条；
f16→bf16 的 `c→c` 在无 rounding、显式 R、显式 A 三种属性条件下
各 7 条，共 21 条；f32→f16/bf16 的 `c→ls2` 按 R/A/H/Z 和
SAT/NOSAT 展开 112 条。`N` 仅取 1/2/4/8/64/128/256；`d2→d4` 从 4 起。
短向量 `c→d2` 的 N=1 用单结果图，N=256 的多 chunk 图按物理端口展开。
原先四个 f16→f32 ID 保持不变。生成目录的每条记录现在包含精确的
rounding/saturate/pmode 条件，C++ 按选中 ID 和 root 的完整属性核验。

第二批增加 245 条 `c→c` 同宽候选：bf16→f16 在省略/R/A/H/Z
rounding 与 SAT/NOSAT 下为 70 条，si32→f32 无可选属性为 7 条，
f32→si32 与 f16→si16 各在省略/R/A/F/C/Z rounding 与
SAT/NOSAT 下为 84 条。前两批共 416 条。

第三批增加 364 条 canonical FP8 纯转换：f32→f8E4M3FN/f8E5M2
的 `c→ls4` 各 70 条，f16/bf16→上述两类型的 `c→ls2` 各 56 条；
属性按物理 verifier 交集枚举，省略 rounding 使用 R。整数扩宽模块从
现有精确 PDLL JSON 筛出 7 个显式 signed/unsigned 类型对的 115 条
纯 `pset/vcvt` 根；整数收窄模块添加 8 个类型对的 56 条 SAT、
`c→ls2/ls4` 根。总计 951 条，涉及 30/92 个合法类型对的部分格，
不代表这 30 对的全部 layout/属性都已覆盖。两个模块分别在
`tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_integer_widen_probe.py` 和
同目录的 `ptodsl_vcvt_integer_narrow_probe.py`，由主探针注册。

这些图只含共享 `pset_b8`/`pset_b16`/`pset_b32` 与实际 `pto.vcvt`，不纳入通过 `vdintlv`
改变布局的旧 rewrite。脚本逐条核对 OneToN 物理输入/输出、ODS
验证、最终 VPTO 和归属成本；当前成本图仍只允许 `semantic` 与
`predicateSetup`，所以含 bitcast、merge、FP8/FP4 载体或布局转换
的图不能由这 171 条推论。特别是 f16→bf16 物理 API 当前不接受 H；
现有 PDLL 中的 H 分支需另行核实。当时目录由手动生成并提交，
目前已有 CMake 校验目标；其余已保留的合法类型对仍待逐格迁移及验证。

目录的 `sourceType`/`resultType` 虽然存为 MLIR 类型字符串，layout
分配并非字符串比较：relation provider 用 `parseType` 得到
`VMIVRegType`，取其 `VMILayoutAttr` 填入输入/输出端口；成本图按同一
`patternId` 读取整数 cost 列。当前 OneToN rewrite 按具体 op 类型/布局/属性
重新匹配目录中的物理 IR 片段，不向 root 写回 pattern ID。
因此 layout、cost、lowering 共享生成目录，但类型和片段仍在
编译时重新解析文本。若转为正式生成路径，应生成结构化类型/layout
字段，并评估把物理片段预解析或编译成构造代码；本试验尚未量化解析开销。

本轮实测生成命令为 `PTO_TEST_OPT=$BUILD/tools/pto-test-opt/pto-test-opt
PYTHONPATH=ptodsl:$BUILD/python:$BUILD/python/ptoas/_runtime/share/ptoas:lib
.venv/bin/python tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_flat_probe.py
--emit-catalog include/PTO/Transforms/VMIPTODSLTrialPatterns.inc`（从工作树根执行）。
前两批脚本退出 0，416/416 条 `TRACE` 与 `LOWER` 比对通过；
扩至 951 后所有 951 条 `TRACE` 通过，整数新增 171/171 条
`LOWER` 通过。FP8 扩充轮在 729 条 `LOWER` 后因并行重链
`pto-test-opt` 遇到一次可执行文件 `PermissionError`；稳定构建后从
最后成功 ID 续跑 51 条，合计前 780/780 条 `LOWER` 通过。
目录 951 条，`vdintlv/vintlv/vzunpack/vdunpack`
无命中。`ninja -C $BUILD pto-test-opt` 与聚焦
`llvm-lit --filter vmi_ptodsl_vcvt $BUILD/test/lit` 通过 4/4；
同宽和整数/FP8 代表用例的默认与 trial 最终 VPTO 整段 `diff -u`
均退出 0。951 条目录是生成后检入的试验产物，约 2.1 万行；
运行时仍重复解析类型和片段文本，正式化前需测量编译时开销。
短向量试验单列测试，因为默认旧 lowering 对 N=1 的 `c→d2` 会残留
`pto.vmi.extf`，不能把该失败归给 PTODSL trial。

## 按 op 分文件与第二个多结果 root（2026-10-14）

规则注册已与公共 trace/目录投影分开：浮点和同宽 `vcvt` 图在
`tools/ptodsl-vmi-pattern-gen/ptodsl_vcvt_patterns.py`，整数收窄和扩宽仍各有模块，
四通道 split 图在同目录 `ptodsl_channel_split_patterns.py`；
`ptodsl_vmi_pattern_probe.py` 保留有限域展开、OneToN 端口探测、
物理 SSA 验证、成本角色核查、候选目录生成及差分执行。后续新增 op
应增加规则模块，并复用这些公共步骤。旧 `vcvt_flat_probe.py` 文件名
保留为兼容入口。整数扩宽的 115 个签名现在由
19 个显式类型/layout 声明展开，生成时不再读取 PDLL JSON；旧 JSON
仅可作独立对照资料。原有 951 条 vcvt ID 的注册顺序未变；
`--check-catalog` 校验当前生成文件逐字同步。目录结构新增 op 名、
逻辑结果数及按物理 op 顺序排列的 cost role。

第二个实例使用真实 `pto.vmi.channel_split`，签名为
`256xf32 contiguous -> 4 x 64xf32 contiguous`，对应现有 ODS 的
单输入、variadic 结果。规则函数明确写出四条嵌套 `pto.vdintlv` 的
SSA 连接和 `(c.low, d.low, c.high, d.high)` 返回顺序；这四条都是
split 的语义指令，成本向量是 `instructionTotal=4, semantic=4`，
各类 layout 转换成本为 0。新候选 ID 是 `split4_f32_c_256`。
片段导入和成本图均读取同一目录记录；成本图逐个读取片段 op 的
SSA 输入、输出和生成时标注的 cost role，多结果物理端口按 OneToN
结果顺序归还。C++ 没有为这条规则写物理 `vdintlv` builder。

从工作树根实测：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
PTO_TEST_OPT="$BUILD/tools/pto-test-opt/pto-test-opt" \
PYTHONPATH="ptodsl:$BUILD/python:$BUILD/python/ptoas/_runtime/share/ptoas:lib" \
  .venv/bin/python tools/ptodsl-vmi-pattern-gen/ptodsl_vmi_pattern_probe.py \
  --lower-prefix integer_widen \
  --check-catalog include/PTO/Transforms/VMIPTODSLTrialPatterns.inc
ninja -C "$BUILD" pto-test-opt -j4
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  test/lit/vmi_new/vmi_ptodsl_channel_split_trial.pto \
  -vmi-lower-unified-to-legacy=ptodsl-vcvt-trial=true \
  -vmi-layout-assignment=ptodsl-vcvt-trial=true \
  -vmi-to-vpto=ptodsl-vcvt-trial=true
```

目录校验退出 0，打印 952 条 `TRACE` 和 115 条整数扩宽 `LOWER`；
split 单独运行时 `TRACE` 报四条语义指令，`LOWER` 报 trial VPTO
逐字一致。当时中间 IR 确有 `pto.ptodsl_pattern = "split4_f32_c_256"`；当前实现已删除该属性，
无额外 `ensure_layout`，最终 IR 恰有四条嵌套 `vdintlv` 和四个结果。
聚焦 lit：新 split、旧 parts split、四个 vcvt 用例均通过。
最终重编 `pto-test-opt` 和 `PTOASCompiler` 后，筛选 split、vcvt、
parts split 与 CLI 的 8 个 lit 用例通过 8/8。新增完整 CLI 用例
`vmi_ptodsl_channel_split_cli_trial.pto` 使用无 layout 的 VMI 表面类型，
执行 `vload -> channel_split -> 四路 vstore`；中间 IR 选中上述 ID，
最终有四条 `vdintlv`，默认与 trial 输出的整段 `diff -u` 为空。
已分配 layout 的 pass 级测试文件不能直接作为 CLI 输入，因为 CLI
会先检查表面类型边界。源码合规脚本报告
`checked_files=12 errors=0 warnings=0`。更宽的名称筛选还包含既有
`vmi_ptodsl_vunzip_vzip_validation`，该 Python 用例因当前
`_VMINamespace` 缺少 `vunzip` 属性失败；它不属于本试验的验证通过项。

当前公共目录模型仍限定一个 VReg 输入、结果都是同一种 VReg 类型、
只处理已列出的 root 属性；前处理的 opt-in 工作列表也仍需按 op
接入。`--ptodsl-vcvt-trial` 名称保留以免改变已有 CLI/Pass 选项，
但现在同时驱动 split 试验。目录仍是手动生成的试验产物，C++ 运行时
仍解析片段文本；不能据此推断任意多输入、异构结果或零解析开销。
