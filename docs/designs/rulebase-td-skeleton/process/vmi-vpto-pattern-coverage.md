<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

> 2026-11-18 更新：`pto.vmi.shuffle` 已删除；下文涉及该 op 的数量和状态仅为历史快照。当前删除范围与验证见 [shuffle 退役记录](vmipat-shuffle-retirement.md)。


# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMI→VPTO pattern 覆盖对账表（当前口径与历史记录）

## 当前入口（native592）

实时状态以 [全量迁移计划](vmipat-full-migration-plan.md) 顶部及最新流水为准。
下文 native20、native403/404 及逐族条目均为历史快照，不能据其中“当前”、
“仍有 fallback”或旧规则数量推断现有源码状态。

| 检查项 | 当前证据 | 尚不能推出的结论 |
|---|---|---|
| 语义 lowering 入口 | `VMIToVPTOPatternInternals9.cpp` 只注册 structural 与 VMIPAT；`VMIPATConversionPatterns.cpp:346` 按生成 root 注册 | 注册入口统一不等于每个合法签名已有图 |
| 布局查询 | `VMILayoutSupport.cpp` 及其 query include 从生成 catalog 枚举 | 类名保留不代表旧独立布局表仍存在 |
| 手写分类/seed | native578 已删除；正式重建 session7351 进行中 | 尚未证明删除后的正式 CLI 全域通过 |
| vselr | native569 正式完整矩阵通过：3381 图 strict/default，483 签名 snapshot/check | 不外推其他 op；不代表设备数值验收 |
| channel | native435 已接入1450图，native463正式78格LLVM闭环 | native590冻结native554产物split/merge各400格全部匹配、exact通过；native578正式批次待回归 |
| memory | native553 group900/non-group3465默认assignment→lowering→LLVM通过；native569四项相关lit复验通过 | native591 group masked-load900条默认ID/VPTO/LLVM/设备对象通过；不外推其他访存家族或运行时数值验证 |
| 明确不支持 | 用户裁定 `pto.vmi.vgatherb` 不支持，物理 `pto.vgatherb` 保留 | 不新增读取语义，不计为待迁移项 |
| constant | 自定义元素数值属性合同仍未确定 | 有生成拒绝条目或旧fallback不等于可执行支持 |

下一验收是 native578 正式重建及默认回归；全量完成还需要逐族合法域与
对应默认候选、arity、cost、lowering、后端验收证据逐项对应，不能用图数替代。

## 历史缺口记录（native403/404，已被后续批次部分更新）

当时 channel 矩阵包含合法短形态拒绝；vselr159图/483格也不足以证明完整域。
后续补全与真实验收见上表及全量迁移计划。保留历史结果用于追溯，
不把历史拒绝数归为非法输入数。

## 2026-11-10 当前注册与接管快照（native20 构建中）

当前 Python 注册表与权威 `build-recon/vmipat/PTOOps.json` 对账：126 个
ODS root，100 个有直接注册图，534777 条具体签名，64 个 root 标记为
生成实现独占。逐 root 数量见 `vmipat-root-status-snapshot.md`，刷新输出
为 `.scratch/native20-root-status-refresh.log`。

这些数字表示注册和接管状态，**不表示全部合法域通过验证**。26 个未直接
注册的 root 包含规范化别名、pack/unpack、ensure_layout，以及明确不支持的
`pto.vmi.vgatherb`（native267 用户裁定，不计作待迁移项）；其余项需逐项验证。Shuffle 已有注册图，但完整默认域与旧路径删除仍待审查。

最新已结束的 indexed 全族验收：1078 条规则通过默认/严格布局分配→lowering，
19 个 LLVM 方案及49个真实 tf32 类型签名通过 LLVM 发射；证据为
`.scratch/native19-indexed1078-full.log`。这些结果不证明所有其他 memory 域已完成。
三个 mask root 的1080图/108无布局签名通过删除前验收；它们与独立
group_broadcast 的旧路径已删除，native20 构建及删除后验收仍待完成。
Group_broadcast 当前36300图/550无布局签名复验仍在运行。
Constant 自定义元素属性合同未修改，未支持项不能计作成功。

后续逐族进展与失败证据以同目录 `vmipat-full-migration-plan.md` 为准。

## 复合 cast 布局候选接入（2026-10-28）

`VMILayoutSupportSpineTables.inc` 原先只供方向 spine 专用查询。当前工作树移除了
`preferCastSpineRoundTrip`、方向链识别和专用查询；f32↔f16/bf16、
f32↔六种标准 FP8
的 D2/D4 复合关系进入通用合法性查询，并由 `patterns/cast.py` 产生逐片
`vcvt` 图。生成图的类型、N、舍入和饱和属性决定候选能否进入 solver；
`patternId` 保留到物理成本图，具体布局由求解器选择。旧表中的 8/32
`CastTypeClass::Any` 还覆盖整数、HiF8 和其他 8 位类型；现收窄到有图的
标准 FP8，避免验证器接受默认发射合同尚未证实的组合。

整数 16↔32 的 D4↔D2 行原已属于普通合法表，不需要重新注册。
浮点复合行由 VMIPAT 图覆盖；相同端口布局对只保留有图的关系，避免旧表
近似成本和真实图重复竞争。该阶段 `VMILayoutConflictSolver` 曾将物理图重排 `total` 作为第一比较项。
native20 已改为先比较 `instructionTotal + intrinsicRearrangements`，再比较
重排、内存动作、数据耦合与 lane stride，避免忽略语义指令和原生访存。
`total` 仍只表示重排维度，不能解读成所有 VPTO 指令数。普通表中的
旧 `preferred` 偏好曾在成本打平时参与排序；下文的“其他特例表平权”
改动已移除这个排序键，也没有 spine 名称或四段 cast 链的特判。

## 其他特例表平权（2026-10-29）

`VMILayoutOpRelation` 和 solver 不再携带 `preferencePenalty`。cast、
`vintlv/vdintlv`、dense store、`vexpdif`、group slot load、VMIPAT 图的
旧 preferred 标记不再给平局关系排序。solver 先比较物理重排，再比较
物理内存读写次数、数据耦合、计算可见 lane stride 和 stride 权重；
这些值来自候选图或布局，不来自表项名称。物理内存读写作为成本键是
必要的：`group_slot_load` 的 slots=8 用一条 `vsldb` 读取八组，
slots=1 用八条 `vlds`，二者重排成本均为零。

group store 现在从 `kGroupSlotMemoryLayoutPatterns` 与
`kGroupStoreLayoutPatterns` 枚举所有可直接发射的候选，再通过现有
`getGroupStoreLayoutFactsForLayout` 检查来源布局是否可物化；
group broadcast 从 `kGroupBroadcastLayoutPatterns` 枚举 source 候选。
因此候选池里已有别的布局时，也不会仅因优先项查询而漏掉合法行。
group reduce、group load 和其余 memory 关系继续走原有合法性查询；
`vselr`、histogram、deinterleave load 的 preferred 查询对应唯一
关系，并非多个候选间的优先级。旧 seed API、表中的 preferred/High/
Fallback 元数据仍供旧种子查询和其他支持查询使用；
`VMILayoutAssignment::applyLayouts` 只提交 cost plan，旧种子不参与
最终决策。清理 seed API 要另做调用者审计。

实测：`ninja -C $BUILD -j 4 pto-test-opt` 成功。`llvm-lit -s -j 8
--filter 'vmi_layout_assignment_' $BUILD/test/lit/vmi_new` 在干净
`349b816d9` 上为 95 项、76 PASS/19 FAIL；本改动及对应布局断言更新后
仍为 76 PASS/19 FAIL，失败集合相同。新增变动的五项用例均经
assignment→VPTO 运行；其中 group slot load、vexpdif/group store、
load/truncf 与 dense store 的输出已对照具体物理指令。此前这些
测试锁定旧偏好选出的布局，新断言锁定成本选出的可发射关系。
另对 split→merge、复合 cast、整数扩宽、truncf 和 bitcast 的五项
VMIPAT 用例做定向 lit，5 PASS；split→merge 的零额外指令断言仍通过。
本轮没有对所有表项逐格证明成本准确；尤其语义指令数不参与第一层
物理重排目标，若要比较总 VPTO 指令成本，还需单独校准目标函数。

实测：`ninja -C $BUILD -j 4 pto-test-opt PTOASCompiler` 成功，生成器报告
`VMIPAT_OK rules=46216 ops=703`。`llvm-lit -s -j 4` 对
`vmi_vmipat_composite_cast_candidates.pto`、`vmi_layout_assignment_cast_roundtrip.pto`、
`vmi_vmipat_truncf_layout_assignment.pto` 和
`vmi_bitcast_class_edge_spine_crossing.pto`、
`vmi_vmipat_bitcast_default_layouts.pto` 为 5 PASS。第一项从显式
D4/D2 输入出发，经过 assignment、layout verifier 和 VPTO lowering，
验证 f16/bf16/两种 FP8 的代表性转换及往返；后两项还验证无显式源布局时由 solver
选择连续/LS2 方案并完整发射。显式 D4/D2 用例证明候选可用，
不代表 solver 在无边界约束时必选它们。
六种 FP8 与所有属性/N 的生成图均已登记，但端到端测试只覆盖上述代表类型，
剩余类型与属性组合待查。全目录 `llvm-lit -q -j 8 .../test/lit/vmi_new`
执行 571 项中的大部分后手动中止，已执行部分有 39 FAIL；该结果
不能视作完整回归，失败项也未逐项归因。`fused_quant_dequant_vmi_opt.pto` 在本 feature 分支仍报
`no complete legal VMI layout plan`；此前临时撤掉复合候选后也报错，
但尚无干净 HEAD 的独立重现，因此根因待查。完整回归尚有失败，
不能宣称整个 VMI 路径已完全迁移。

## spine 布局候选的设计纠正（2026-10-28）

本节的 VMIPAT 实测以 `feature/vmi-layout-solver-cost-rework` 为基线；
另对照 2026-10-28 抓取的 `origin/master@9e5b819f6`。主线
`VMILayoutConflictSolver.cpp::compareFrontierEntries` 已将物理图的
`total` 排在第一、`memoryTotal` 第二，之后才比较数据耦合、
lane stride 和偏好。下文指出的“总指令成本没有直接参与排序”
只适用于本 feature 分支，**不能当作主线现状**。主线还没有
`tools/vmipat-gen`，不能据此说主线缺少某个 VMIPAT 图。
主线仍保留 `preferCastSpineRoundTrip` 和隔离的 spine 表，但
`VMILayoutRelations::buildCast` 通过普通 `getCastLayoutFacts*` 枚举
cast 候选；`VMILayoutAssignment::applyLayouts` 提交 cost plan，未消费
旧 `dataLayoutSeeds`。主线 roundtrip 测试文件也已改为断言物理成本
选出的连续布局。故“spine 偏好决定主线布局”的说法同样不成立；
保留的名称和表是待清理残留，而不是主线 solver 的一项真实偏好。

spine 不是一个需要先识别并启用的编译偏好。`D4→D4+LS2/LS4`
（N=128 时包括 `D2→D2+LS2/LS4`）应由各 cast 的 VMIPAT
物理图分别给出合法 relation，与普通 cast 图平等进入同一个布局
solver。相邻 cast 共享中间 value 的布局，整条链的转换、物理指令
及其他 consumer 的物化成本决定最终方案；无需先匹配
`<up,down,up,down>` 或要求窄化结果只有一个 consumer。

迁移前的现状（历史记录，当前工作树已按上节修改）：`VMILayoutSupportSpineTables.inc` 把复合行隔离在
`getSpineScopedCastLayoutFact*`，`VMILayoutAssignment.cpp` 仍有
`preferCastSpineRoundTrip`、`collectDirectionSpineLegs`、
`collectSpineScopedCasts` 和专用 seed 查询；`patterns/cast.py` 目前
只为浮点 extf 注册 `C→D2`、truncf 注册 `C→LS2`，没有上述复合图。
默认 `VMILayoutPlanner.cpp::enumerateRelations` 在图命中时返回图 relation，
否则回退普通 cast 表；两条路径都没有枚举 spine 专用表。
本 feature 分支的 `VMILayoutConflictSolver.cpp::compareFrontierEntries` 先比较数据耦合数、
计算可见 lane stride、stride 权重，再比较 preference penalty；图中
普通 `vcvt` 总数不是该排序的直接比较项。迁移时要校准物理图成本
与 solver 排序，确保候选按完整成本竞争，而不是换一种隐藏偏好。

实测命令（`BUILD` 为 `.work/build-recon` 的绝对路径，工作目录为该工作树）：
`$BUILD/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/vmi_layout_assignment_cast_roundtrip.pto -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-prefer-cast-spine-round-trip=true -o /tmp/spine-on-assigned.mlir`；
第二次将 `true` 改为 `false`，输出改为 `/tmp/spine-off-assigned.mlir`。
两次均退出 0，输出 SHA-256 同为
`27b35097c84a90d3dfaed302a6acb916e89a1d05ab2ca0326ea759a4d719dc9c`。
这证明该样例的旧开关当前不改变 assignment，不能证明全局无影响。
同样例追加 `-vmi-to-vpto`，两次均退出 1，报
`VMI-RESIDUAL-OP`，其中 f8 扩宽残留 `pto.vmi.extf`；因此不能把旧
spine 测试计作新架构端到端成功。

迁移计划（其中复合图和专用 spine 清理已在当前工作树完成）：先在 VMIPAT 为普通与复合布局提供真实可发射图，验证
`assignment→layout verifier→VPTO`；再用无额外 consumer 和有额外
consumer 的链分别检查候选选择、物化可达性与成本，并记录实际选中
图 ID/成本；最后移除专用 spine 表、识别开关及失效 seed。当前仍需
对成本相近且有额外 consumer 的案例补充选择证据。主线
`vmi_layout_assignment_cast_roundtrip.pto` 的文件头已声明由物理成本
选择布局，并为两条嵌套 roundtrip 断言连续布局及最终发射；这是
测试中的预期，本文没有在 `origin/master` 构建产物上重跑它。

## trunci 生成关系接入（2026-10-28）

`pto.vmi.trunci` 加入默认 relation root，生成目录有 935 条
`trunci` 图。`vmi_vmipat_trunci_layout_assignment.pto` 从 C 布局
si32 输入与未标注 si16 结果验证 SAT/NOSAT 两条路径：assignment
都推得 LS2；SAT 最终发射一条 `vcvt`，NOSAT 发射一条 `vbitcast`；
layout verifier 接受，shadow 模式无 `[VMI-RE]` trace。生成图对
N=64、C→LS2 的 SAT 记录 semantic=1、predicateSetup=1，NOSAT
记录 instructionTotal=0（view 不计指令成本）。
`ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功；
`llvm-lit -s -j 4 --filter '(trunci|integer_narrow|integer_cast_layout)'`
为 10 PASS。935 条图未逐项端到端核验；旧 C++ cast 传播、
布局种子和未命中图的 relation/发射回退仍在。

## truncf 生成关系接入（2026-10-28）

`pto.vmi.truncf` 加入默认 relation root。当前图域仅有 140 条：
f32→f16/bf16 的 C→LS2，覆盖生成器声明的元素数、舍入及饱和组合。
`vmi_vmipat_truncf_layout_assignment.pto` 从 C 输入与未标注结果
分别验证 SAT/R 和 NOSAT/Z：assignment 推得 LS2，layout verifier
接受，最终每例发射一条 `part = "EVEN"` 的 `vcvt`；shadow 模式
无 `[VMI-RE]` trace。`ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler`
成功；相关 `llvm-lit --filter '(truncf|load_truncf|bf16_f32_preference)'`
为 25 PASS、3 FAIL。把此 root 临时撤回并重建后，同三例仍然
3 FAIL，随后已恢复门控并重建。bf16x2、f8 等图域外路径仍由旧
C++ relation/发射处理；传播、种子和回退均尚未迁走。

## extf 有限图域的生成关系接入（2026-10-28）

`pto.vmi.extf` 加入默认 relation root，并把独立 cast relation ID
从 1 条扩到生成目录全部 12 条：f16/bf16→f32、C→D2、
N∈{2,4,8,64,128,256}。已有的未标注结果用例
`vmi_vmipat_vcvt_exact_default.pto` 实测 assignment 推得 D2，
layout verifier 接受，最终每个源物理片发射 EVEN/ODD 两条 `vcvt`。
从生成图读取的 N=2/64 cost 都是 semantic=2、predicateSetup=1；
运行时选中 ID 与 cost 分项仍无直接断言。
`ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功；
`llvm-lit -s -j 4 --filter '(extf|layout_assignment_widen|vcvt_exact)'`
为 14 PASS、1 FAIL。失败用例是图域外的
`vmi_to_vpto_extf_f4x2_to_bf16x2_ls4.pto`，旧 C++ 发射残留
`pto.vmi.extf`；此前文档已列此类兼容路径问题，不能视为
12 条生成图的验证通过。旧传播、种子与未命中图的回退仍保留。

## 整数扩宽生成关系接入（2026-10-28）

`pto.vmi.extsi` 和 `pto.vmi.extui` 加入默认 relation root；
生成目录各有 54 条图。`vmi_vmipat_integer_extension_layout_assignment.pto`
从未标注结果布局验证 si16→si32 的 C→D2 与 ui8→ui16 的 LS2→C：
assignment 推导目标，layout verifier 接受，最终分别发射 EVEN/ODD
两条与 EVEN 一条 `vcvt`，shadow 模式无 `[VMI-RE]` trace。
`ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功；
`llvm-lit -s -j 4 --filter '(extsi|extui|integer_widen|integer_cast)'`
为 5 PASS、2 FAIL。`vmi_explicit_integer_cast_reduction_paths.pto`
是前轮基线失败；`vmi_to_vpto_extui_compact_vl4.pto` 在布局分配前
被既有 verifier 拒绝：signless i8→ui32 的扩宽语义不明确。
旧 C++ cast 传播、布局种子和未命中图的 relation/发射回退仍在；
108 条图未逐项端到端核验。

## fptoui 生成关系接入（2026-10-28）

`pto.vmi.fptoui` 加入默认 relation root。当前生成目录有 624 条
`fptoui` 图，分别覆盖 f16→ui8 和 f16→signless i8 的可匹配签名；
`lookupVMIFpToUIContract` 把 signless 整数按无符号语义处理。
`vmi_vmipat_fptoui_layout_assignment.pto` 从 C 布局输入、未标注结果
分别验证这两种类型：assignment 推导出 LS2，layout verifier 接受，
最终各发射一条 `part = "EVEN"` 的 `vcvt`；shadow 模式无
`[VMI-RE]` trace。`ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler`
成功；`llvm-lit -s -j 4 --filter '(fptoui|fptosi|sitofp|vcvt)'`
为 56 PASS、1 FAIL，失败的 `vmi_ptodsl_vcvt_trial.pto` 在前两轮
已复现。624 格未逐项端到端核验，旧 C++ cast 传播、布局种子及
未命中图的 relation/发射回退仍在。

## fptosi 生成关系接入（2026-10-28）

`pto.vmi.fptosi` 也加入默认 relation root。生成目录有 3,516 条
`fptosi` 图，覆盖多种舍入、饱和、类型和布局签名；这只是图数量，
不代表 3,516 格都完成端到端验证。`vmi_vmipat_fptosi_layout_assignment.pto`
用未标注结果分别验证 f32→si32 的 C→C 和 f16→si32 的 C→D2：
assignment 推断目标布局，layout verifier 接受，最终分别发射一条
与 EVEN/ODD 两条 `vcvt`。shadow 模式无 `[VMI-RE]` trace。
旧 C++ cast 传播、布局种子和未命中图的 relation/发射回退仍在。
实测 `ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功，
该新增 lit 用例 1 PASS；`llvm-lit -s -j 4 --filter
'(fptosi|vcvt|cast)' "$BUILD/test/lit/vmi_new"` 为 104 PASS、7 FAIL，
失败名单与下节仅开放 `sitofp` 时相同，未观察到新增失败。
运行时选中 ID 与 cost 分项仍待直接观测。

## sitofp 生成关系接入（2026-10-28）

`pto.vmi.sitofp` 已加入 VMIPAT 默认 relation root：匹配图的源/结果
布局关系由生成目录枚举，relation 携带图 ID，cost 从该图的动作读取，
最终发射复用该图的 fragment。生成目录有 112 条 `sitofp` 图，
覆盖 `si32→f32` 的同布局类和 `si8→f16` 的 C→D2、D2→D4；
这是生成图的范围，不等于所有 verifier 接受的签名或完整 cast 迁移。
未命中图的签名仍回退旧 C++ relation；cast 传播、布局种子、
未命中图的发射回退也尚未替换。

`vmi_vmipat_sitofp_layout_assignment.pto` 现在用三个函数验证
`si32→f32` 的 D2→D2、C→C 和 `si8→f16` 的 C→D2：
结果端口均不标注布局，assignment 推导后再运行
`-pto-validate-vmi-layout-ir -vmi-to-vpto -verify-each`；
前两者分别输出两条和一条 `vcvt`，扩宽输出 EVEN/ODD 两条。
同一用例的 shadow 模式检查无 `[VMI-RE]` 旧 emitter trace，
作为三条代表签名实际走生成发射路径的额外证据。
实测 `ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功，
`VMIPAT_OK rules=45248 ops=703`；该 lit 用例 1 PASS。
同组 `llvm-lit -s -j 4 --filter '(sitofp|cast|vcvt|conversion)'`
为 99 PASS、7 FAIL。3 个失败此前已记录为基线；另 4 个
（bitcast width changing boundary、explicit integer cast reduction paths、
ptodsl vcvt trial、group broadcast slots1 four block）在临时撤回
`sitofp` root 并重建后仍然 4 FAIL，随后已恢复 root 并重建。
本次没有新增失败；运行时选中 ID 和 cost 分项仍缺直接观测。
为避免 112 条图的 ID 集线性查找拖慢关系枚举，默认图 ID 门控改为
二分查找；生成器对三个 ID 数组均使用 `sorted()` 输出。

## cast 未标注端口的生成关系试接（2026-10-28）

`extf_f16_to_f32_c_d2_64` 现在即使结果端口尚未写布局，也可由
`VMILayoutPlanner.cpp::enumerateRelations` 从 VMIPAT 图给出候选。
新增的 `@inferred_result` 用例从 `64xf16 contiguous → 64xf32` 的未标注结果
推得 deinterleaved=2，并发射一条 `pset_b16` 与 EVEN/ODD 两条 `vcvt`；
`patternId` 随关系进入 `VMILayoutCostModel.cpp::buildPTODSLRelation`，
物理发射继续由同一图的 fragment 完成。生成器单独输出
`kVMIPATCastRelationPatterns`，避免 bitcast 的显式端口门控一并放宽。
八类 cast 均已对命中的生成图开放 relation；每类仍有未逐项验证的图，
图域外签名继续依赖 C++ 布局关系和 cost；
原 C++ cast verifier、传播、发射回退仍在，**本项不是全量替换**。

实测 `ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功，
`VMIPAT_OK rules=45248 ops=703`；新增 `-pto-validate-vmi-layout-ir`
的 `vmi_vmipat_vcvt_exact_default.pto` 端到端检查 PASS，原有
`vmi_vmipat_sitofp_layout_assignment.pto` 与
`vmi_layout_assignment_widen.pto` 同组 3 PASS。当前检查只观察最终布局与
VPTO 发射，尚未提供运行时选中 ID/cost 分项的直接断言。
另试开全部八类 cast root 后，38 个用例约 6 分钟未完成，故中止并撤回；
单开 sitofp root 的 20 例为 17 PASS、3 FAIL，3 个失败在撤回后
原基线重测仍失败。两次试开均未保留为默认构建行为。

## cast 测试口径修正（2026-10-27）

删除仅以预先标注的布局直接运行 `-vmi-to-vpto` 的
`vmi_vmipat_trunci_route.pto` 和 112 格 `sitofp` 发射矩阵及其辅助脚本。
这类测试覆盖物理输出，但没有让布局分配器选择 cast 的布局关系，
因此不能证明 layout、cost、lowering 的端到端接通。新增
`vmi_vmipat_sitofp_layout_assignment.pto`：输入为已知 D2、结果不带
布局，先检查 assignment 推导出 D2，再检查 VPTO 发射两条对应的
`vcvt`。`trunci` 的真实分配路径由
`vmi_layout_assignment_trunci_lane_stride.pto` 等现有用例继续覆盖。
此测试仍不直接观察 planner 选中的 pattern ID 或 cost 分项；
上一节所称“首项检查 relation 门控 ID 已注册”仅是静态门控检查。


## cast relation 接入进度（2026-10-27）

已把 `extf_f16_to_f32_c_d2_64` 加入生成目录的独立 relation 门控；
这是 `64xf16 contiguous → 64xf32 deinterleaved=2` 且端口布局明确的
`pto.vmi.extf` 签名。`VMILayoutPlanner.cpp::enumerateRelations` 现在给该签名
附上生成图 ID，`VMILayoutCostModel.cpp::buildRelation` 据此解析同一图的
`costRoles`（2 次 semantic、1 次 predicateSetup），最终
`OneToNVMIPATPattern` 也从该 ID 的 fragment 发射。未匹配的 cast、端口布局
未明确的 cast，继续走原 cast 表的候选枚举与 C++ cost。这里的 cost 是图中的
物理动作成本；是否改善全局布局选路仍需对更多签名逐项核对。

实测 `ninja -C "$BUILD" -j 4 pto-test-opt PTOASCompiler` 成功，目录输出
`VMIPAT_OK rules=45248 ops=703`。用 LLVM 19 的 `llvm-lit -s -j 4`
分别运行 `vmi_vmipat_vcvt_exact_default.pto`、
`vmi_vmipat_vcvt_same_width_default.pto`、
`vmi_vmipat_vcvt_integer_widen_default.pto`、
`vmi_to_vpto_integer_narrow_vmipat_default.pto`、
`vmi_to_vpto_truncf_vmipat_default.pto`，5 PASS；首项还检查 relation
门控 ID 已注册。`vmi_layout_assignment_cast_roundtrip.pto` 和
`vmi_layout_assignment_group_load_block8_truncf.pto` 在接入前后均失败，
因此未记为本次回归。尝试把所有 5,447 个 cast 图一次放入 relation 门控后，
更宽测试出现失败；未完成逐项归因，已撤回该扩大门控。本节覆盖下方接入前
的同源核对；下方历史测量仍作为接入前基线。

## 当前门控与回退口径（2026-10-27）

本节以当前 `tools/vmipat-gen/vmipat_gen.py` 和构建目录的
`vmipat/PTOOps.json` 重新统计，覆盖下方历史阶段记录。实测命令（从工作树根执行）：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/current-audit-arity.inc" \
  --output "$BUILD/vmipat-scratch/current-audit-patterns.inc" \
  --summary "$BUILD/vmipat-scratch/current-audit-summary.json"
# VMIPAT_OK rules=45248 ops=703
cmp "$BUILD/vmipat/VMIPATPatterns.gen.inc" \
  "$BUILD/vmipat-scratch/current-audit-patterns.inc"
cmp "$BUILD/vmipat/VMIPhysicalArity.gen.inc" \
  "$BUILD/vmipat-scratch/current-audit-arity.inc"
# 两次 cmp 均退出 0
```

用同一 `load_schemas(PTOOps.json)`、`register_rules(schemas)` 逐条按
`op ∈ DEFAULT_ROOTS 或 id ∈ DEFAULT_PATTERN_IDS` 统计：

| 层次 | 当前数量 | 实际含义 |
|---|---:|---|
| ODS VMI root | 126 | ODS 声明数；其中 85 个 root 没有 VMIPAT 图 |
| VMIPAT catalog | 41 root、45,248 图 | 生成的具体签名；并非 ODS 合法域全集 |
| 默认发射门控 | 41 root、45,248 图 | 29 个 root 由 `DEFAULT_ROOTS` 开放，其余通过 ID 开放；当前生成目录中“仅 trial”图为 0 |
| 默认独立 layout relation 门控 | 4 root、23,103 图 | bitcast 22,654 图按 ID、channel merge/split 各 224 图按 root，另有 1 条 extf 图按 ID；bitcast 和 extf 均要求显式端口布局 |
| C++ 兼容路径 | 数量待查 | 没有匹配图、未获得具体 layout 或统一层先规范化/降为 legacy 的输入仍可能进入旧路径 |

上述“默认”是**可被选择的静态门控**，不是运行次数或 root 全域闭环。
`VMILowerUnifiedToLegacy.cpp` 只在 `useVMIPATPatterns(op)` 且完整签名命中时
保留该 op；`VMIPATConversionPatterns.cpp` 再检查具体 layout、属性和唯一匹配，
才克隆物理 fragment。`VMILayoutPlanner.cpp` 对未找到生成 relation 的签名
仍回退旧 relation；`VMILayoutSupportBitcast.inc` 的 bitcast 事实则直接查询
生成目录。因此“有图”“可默认发射”“layout/cost 同源”“实际命中”必须分别记录。
直接以 `pto.vmi.vcvt` 作为输入，也不能推断最终仍以该 root 匹配：
统一→legacy 阶段可能先将它改成 `extf/truncf/...` 等 root。

当前 41-root 图数按族核算：bitcast 25,949；channel merge/split 各 224；
cmpf 1,716、cmpi 4,500、select 593；cast
（extf/extsi/extui/fptosi/fptoui/sitofp/truncf/trunci）5,447；
其余算术、mask、移位等合计 6,595。`pto.vmi.vcvt` **没有直接 VMIPAT 图**，
旧表的“951 条 vcvt 图”是过期口径。上述有图的各族进入默认发射门控，
但未覆盖的具体签名仍由现有 C++ 路径处理或报不支持。
实测 `llvm-lit -v` 的 bitcast route、vcvt exact/same-width 和
channel merge 四个聚焦测试均通过；它们证明代表签名可执行，
不是 45,248 图逐项运行覆盖。2026-10-27 的七组 bitcast 全矩阵并发
在 256.58 秒后中止，七组均无通过结论。PDLL trial 选项及旧 rule TD
已在前两次退役提交中删除；下文涉及它们的对账只保留为历史证据，
不能算入当前 VMIPAT 覆盖。

## cast 的 layout、cost、lowering 同源核对（2026-10-27）

选用现有 `vmi_vmipat_vcvt_exact_default.pto` 中
`64xf16 contiguous → 64xf32 deinterleaved=2` 作代表签名。
从当前 `current-audit-summary.json` 查到
`extf_f16_to_f32_c_d2_64`，其图成本为
`instructionTotal=3, semantic=2, predicateSetup=1`。
实测命令与关键输出：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
cd /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/upstream-port/workspaces/port-upgrade-recon
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  test/lit/vmi_new/vmi_vmipat_vcvt_exact_default.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -verify-each
# pto.vmi.vcvt → pto.vmi.extf，保持 contiguous → deinterleaved=2
"$BUILD/tools/pto-test-opt/pto-test-opt" \
  test/lit/vmi_new/vmi_vmipat_vcvt_exact_default.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto=vmi-rule-emit=shadow -verify-each
# 一个 pto.pset_b16 "PAT_ALL"、两条 pto.vcvt {part = "EVEN"/"ODD"}
# 没有 [VMI-RE] trace
```

| 阶段 | 代表签名的事实 | 锚点 |
|---|---|---|
| 统一分发 | `vcvt` 先变成 `extf`；当前无直接 `vcvt` 图 | `VMILowerUnifiedToLegacy.cpp::lowerVCvt`；上述第一条命令 |
| layout relation | cast 未列入 `DEFAULT_RELATION_ROOTS/DEFAULT_RELATION_PATTERN_IDS`；`VMILayoutPlanner.cpp::enumerateRelations` 进入 `isVMILayoutCastOp` 分支，从 `VMILayoutSupportCastTables.inc` 取事实，构造的 relation 不带 `patternId` | `vmipat_gen.py:58-82`；`VMILayoutPlanner.cpp:1406-1588` |
| cost | `VMILayoutCostModel.cpp::buildRelation` 只有非空 `patternId` 才调用 `buildPTODSLRelation`；这里走通用 `buildCast`，并另计 C++ 表的 `intrinsicRearrangementCost`。生成图的 `predicateSetup=1` 未作为这条 cast relation 的图动作导入 | `VMILayoutCostModel.cpp:539-551,769-775,1824-1900` |
| lowering | `OneToNVMIPATPattern` 对完整签名匹配后克隆生成 fragment；旧 rule cast pattern 仍注册，作为未匹配签名的兼容路径 | `VMIPATConversionPatterns.cpp:27-108`；`VMIToVPTOPatternInternals7.cpp:816-824`；上述第二条命令 |

因此这个已覆盖 cast 签名的**发射图已接入**，但 layout relation 和
cost 尚未从同一图派生。最终 IR 与图的动作相符、旧 emitter 无 trace，
再结合默认 pattern benefit 200 与旧 rule cast pattern benefit 2，
支持该代表签名命中 VMIPAT；当前 IR 不保存 pattern ID，也没有运行时
cost 分项输出，不能把“同一个 ID 贯穿三阶段”作为已实测结论。
本轮仅作核对，未改生成器、solver 或 lowering。

## bitcast 布局查询改为读取 pattern 目录（2026-10-23）

删除 `patterns/bitcast.py::render_domain_cpp()` 及其生成的两个 C++ 谓词。
`bitcast`/`vinterpret_cast` 的 op verifier 直接检查有限元素数与总存储位数，
不解释 layout。布局支持查询按完整源/结果类型和候选布局在生成的 VMIPAT
目录中查找默认 pattern，物理 lowering 仍匹配同一目录。
因此 stride=3、slots=2、变宽 D2 或源/结果布局不同可通过 op verifier，
但布局验证报 `bitcast signature has no generated VMIPAT pattern`。旧的 width-changing
bitcast 表不再参与默认构建，TD 记录仅保留作历史审计。
实测 `ninja -C "$BUILD" pto-test-opt PTOASCompiler -j 4` 成功；
`llvm-lit -s -j 6 --filter bitcast --filter-out matrix "$BUILD/test/lit/vmi_new"`
为 23 PASS；`vmi_vmipat_bitcast_group_slots_matrix` 为 1 PASS、1,928 格。
生成目录查询使用一次性签名索引；其他三个大型矩阵本轮未重跑。
非矩阵全集与 `bitcast-emitter-migration.json` 逐名对账：原有 702 项
PASS/FAIL 状态变化 0，新增两项布局域测试通过；当前为 610 PASS、
94 个既有 FAIL。
旧 `VMILayoutAssignment` 对变宽 bitcast 仍会请求 contiguous；本轮从
verifier 移走布局解释，并让支持查询读取 pattern 目录。将布局表示改成透明字符串
之前，还需迁移该布局分配启发式及 `VMILayoutAttr` 本身的解析。

## bitcast 发射迁移（2026-10-23）

有限域内的 `pto.vmi.bitcast` 现在由生成的 VMIPAT fragment 在默认和
`vmi-parts-trial=true` 两种模式发射。`OneToNVMIRuleCastOpPattern<VMIBitcastOp>`
和 `VMIRuleEmitter::evalBitcast` 已移除；其他 cast 的 S1 rule emitter 保留。
迁移前四组矩阵用旧 emitter 作独立 oracle，实测 4 PASS，逐格对账
`1928+3374+3374+3374=12050` 格。迁移后同四组矩阵再次 4 PASS，
脚本的两种模式都使用生成图，因此这次验证的是默认与 trial 模式的一致性，
独立旧路对照证据来自迁移前运行。有限元素数由 op verifier 检查，
具体布局由 pattern 目录判断；`vinterpret_cast` 先规范化为 bitcast。旧 S1 TD 中的 bitcast 规则记录
尚保留作历史审计数据，不再作为 bitcast 发射入口。
实测迁移后 `ninja -C "$BUILD" pto-test-opt PTOASCompiler -j 4` 成功；
`llvm-lit -s -j 2 --filter 'vmi_vmipat_bitcast_(group_slots_matrix|ls2_d2_matrix|ls4_d4_matrix|bd2_bd4_matrix)' "$BUILD/test/lit/vmi_new"`
为 4 PASS，bitcast 非矩阵定向为 21 PASS。非矩阵全集与迁移前
`bitcast-finite-final.json` 逐名比较：702 项相同，状态变化 0；迁移后
`bitcast-emitter-migration.json` 为 608 PASS、94 个既有 FAIL。

## bitcast 有限域决定（2026-10-23）

本轮选择以 VMIPAT 已生成的有限图域收紧 `bitcast` 与
`vinterpret_cast`，并迁移旧测试：源、结果元素数各限于
`{1,2,4,8,64,128,256}`；等宽支持 contiguous stride=1/2/4、
deinterleaved factor=2/4 且 stride=1/2/4、block deinterleaved factor=2/4，
以及 group 数等于源元素数且为 1/2/4/8、slots=1/8、stride=1/2/4；
变宽只支持 contiguous stride=1。以上是生成图当前覆盖的布局范围；
布局可用性现由生成 pattern 目录回答，元素数由 op verifier 单独检查。
`vmi_bitcast_finite_domain_invalid.pto` 覆盖 N=130/32 的语义拒绝；
`vmi_bitcast_layout_pattern_domain.pto` 覆盖 stride=3、slots=2 和变宽
deinterleaved 的布局拒绝；group 数与逻辑元素数一致
已由 `VMIVRegType` 验证器保证。

实测 `ninja -C "$BUILD" PTOASCompiler pto-test-opt -j 4` 成功，输出
`VMIPAT_OK rules=45152 ops=709`；
`llvm-lit -q -j 8 --filter bitcast --filter-out matrix "$BUILD/test/lit/vmi_new"`
21 PASS、0 FAIL。非矩阵全集 702 项中 608 PASS、94 FAIL；与保存的旧 JSON 共同用例
相比，`vmi_compact_group_reduce.pto` 从 PASS 变 FAIL，两条已更新的 bitcast
测试从 FAIL 变 PASS。针对 compact 用相同构建配置把相关生产文件暂时切到
`HEAD` 并重建后，该测试依然 FAIL；恢复本轮代码后再次重建。单函数调试
进一步确认失败发生在布局 solver 的 frontier=288 上限：仅将其临时提高到
10000 即通过；这是旧 JSON 与当前 HEAD 构建状态不一致，不能归因于有限域
修改。`vmi_to_vpto_bf16_pair_zero.pto` 在旧基线已经 FAIL，移除非法的
`64xbf16→32xbf16x2` 后依然因既有 `truncf` residual 而 FAIL。

以下“开放域审计”记录的是收紧前的可执行行为，不能再作为当前支持域。

## bitcast 路由与开放域审计（历史，2026-10-23）

新增 `test/lit/vmi_new/vmi_vmipat_bitcast_route.pto` 用已有
`vmi-rule-emit=shadow` 观察实际发射路径；其 lit 命令为
`pto-test-opt %s -vmi-layout-assignment -vmi-to-vpto=vmi-rule-emit=shadow -verify-each`，
实测 `llvm-lit -v "$BUILD/test/lit/vmi_new/vmi_vmipat_bitcast_route.pto"` 为
1 PASS。`128xf16→128xbf16` 的
`lane_stride=2` 没有 `[VMI-RE]` trace，且产生 2 条 `vbitcast`，证明生成
VMIPAT fragment 命中；`lane_stride=3` 打印 `rule=R_BC_EQWIDTH`、产生 3 条
view；`num_groups=8, slots=2` 同样命中旧规则、产生 4 条 view。后两例的
`-vmi-layout-assignment -verify-each` 也各自成功，并保留原显式布局。
此前矩阵的完整 IR 对账证明输出一致；本测试额外证明所选发射路径。

当前开放域来自 `lib/PTO/IR/VMI/VMIHelpers.cpp` 的
`VMILayoutAttr::verify` 对相应数字只检查 `lane_stride>0`、`slots>=0`、
`num_groups>0`，`VMIVRegType::verify` 对数量只检查 `elementCount>0`；
`lib/PTO/Transforms/VMI/VMILayoutSupportBitcast.inc` 的 `getBitcastLayoutFact`
对等宽且同布局的 bitcast 不限制这些数字。
另用构建目录 scratch 的 `n130.pto` 实测 `130xf16→130xbf16` contiguous：
`pto-test-opt n130.pto -vmi-layout-assignment -verify-each` 与
`pto-test-opt n130.pto -vmi-to-vpto=vmi-rule-emit=shadow -verify-each` 均返回 0；
后者打印 `R_BC_EQWIDTH`，并发射 2 条 `vbitcast`。这与设计期望的有限
`N={1,2,4,8,64,128,256}` 不一致。当前 Python VMIPAT 图目录仅枚举该
有限 N、stride=1/2/4、group slots=1/8，故不能删除旧 bitcast emitter。
直接把 VMI 类型的全局 verifier 收紧到这组 N 或 slots 会破坏现有测试：
`vmi_bitcast_width_changing_boundary.pto` 使用 32 个元素，
`vmi_to_vpto_group_reduce_s256_broadcast.pto` 使用 512 个元素，
`vmi_to_vpto_group_slot_integer_unpack.pto` 使用 slots=2。当时提出的下一步是先把
生成图从“枚举每个 N/布局参数”扩展为可匹配这类参数化签名的通用 bitcast
图；本轮有限域决定取代了这条参数化扩域路线。

## bitcast 布局组合增量（2026-10-23）

`patterns/bitcast.py` 现覆盖等宽转换的 group slots × lane stride=1/2/4，及
deinterleaved=2/4 × lane stride=1/2/4；其余已覆盖的 contiguous、lane stride、
block deinterleaved 和宽度变化 contiguous 路径继续保留。新增 3,856 个 group slots
stride 图和 6,748 个 deinterleaved stride 图，bitcast 合计 25,949 图；生成器总计
45,152 图、40 root。`DEFAULT_PATTERN_IDS` 与所有 bitcast 图逐项核对，缺失 0，
指向不存在图的 ID 0。实测命令：

```bash
ninja -C "$BUILD" pto-test-opt -j 4
# VMIPAT_OK rules=45152 ops=709；构建成功
python3 test/lit/vmi_new/Inputs/check_vmipat_bitcast_equal_width.py \
  "$BUILD/tools/pto-test-opt/pto-test-opt" group_slots_stride
# BITCAST_GROUP_SLOTS_STRIDE pairs=241 cells=3856 selected=all physical_ir=equal
python3 test/lit/vmi_new/Inputs/check_vmipat_bitcast_equal_width.py \
  "$BUILD/tools/pto-test-opt/pto-test-opt" d2ls2 d2ls4
# BITCAST_D2LS2_D2LS4 pairs=241 cells=3374 selected=all physical_ir=equal
python3 test/lit/vmi_new/Inputs/check_vmipat_bitcast_equal_width.py \
  "$BUILD/tools/pto-test-opt/pto-test-opt" d4ls2 d4ls4
# BITCAST_D4LS2_D4LS4 pairs=241 cells=3374 selected=all physical_ir=equal
```

矩阵脚本检查显式布局在 assignment 后保持一致、生成 VMIPAT 与旧 C++ emitter
的完整物理 IR 一致，以及每个物理 part 的 `vbitcast` 数量。旧路径通过
`-vmi-to-vpto=vmi-parts-trial=true` 隔离：该模式不注册 VMIPAT，PDLL catalog
没有 bitcast root，因此 bitcast 由既有 C++ rule emitter 发射。完整新增矩阵
10,604 格已按这一口径复跑，逐格 VPTO IR 相同。
`llvm-lit -q -j 8 --filter-out 'vmi_vmipat_bitcast_.*matrix' -o
"$BUILD/vmipat-scratch/bitcast-full/vmi-nonmatrix.json" "$BUILD/test/lit/vmi_new"`
实测 700 项：605 PASS、95 FAIL；与先前 704 项基线的 700 个共同用例逐名比较，
状态变化 0。四个既有 bitcast 大矩阵未在这轮过滤运行中重复；它们的完整签名
与新图不重叠，生成器唯一性检查对 45,152 条图通过。首次不带过滤的 707 项
运行因多组大矩阵并发耗时而中断，不能视作完整通过。

## 目的与口径（旧目录快照）

这张表把 `include/PTO/IR/VMIOps.td` 导出的全部 VMI root（实测 126 个）列成
迁移清单。当时 VMIPAT catalog 由 `tools/vmipat-gen` 生成；28 个 root 的已匹配签名
默认可选择。下方“vcvt 按 pattern ID 门控”的叙述属于旧快照，当前
`vcvt` 无直接图，见文首口径。旧表中的 layout 描述仅作待核验线索。
`待查` 表示当前没有从生成表或源码确认该签名，不代表支持所有 layout。

以下为本次增量前的 DSL 目录快照，保留原始实测命令与结果：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/compare-ls/arity.inc" \
  --output "$BUILD/vmipat-scratch/compare-ls/patterns.inc" \
  --summary "$BUILD/vmipat-scratch/compare-ls/summary.json"
# VMIPAT_OK rules=34548 ops=709
```

`summary.json` 有 34,548 条规则和 40 个 VMI root；`ops=709` 是加载的 ODS
schema 数，不是物理指令数。
这是生成器实际注册的图，不是 ODS 合法组合总数。

当时统计的 40 个 root 包括旧口径下的 `vcvt`、逐元素 unary/binary/bitwise/shift、四个 `mask_*` root、规范化后的
`not`、`vselr`、`cmpf/cmpi/select`、`extf/truncf/extsi/extui/fptosi/fptoui`、carry 和 `channel_split/channel_merge`；这些是候选条目总数，不代表每个 root 已完成默认迁移。

`mask_not/mask_and/mask_or/mask_xor` 使用 `Mask[N, granularity, layout]`
端口，arity 由同一个 Python `arity_contract.py` 计算；layout planner、cost model 和 OneToN
执行器都按实际 mask physical parts 传递。实测 `mask_and<256xb16>` 展开为两个 `pand`，
`mask_not<256xb8>` 展开为一个 `pnot`，均无 VMI 残留。旧 C++ mask emitter
仍保留作为不匹配签名的回退；已生成签名默认走 VMIPAT，删除旧路径仍需逐项 ABI 对账。

`channel_merge` 已按真实 legacy lowering 的有限域扩展到 224 条图：25 个可执行元素类型
（包括 `!pto.f8E8M0` 与 `!pto.bf16x2`）、2/4 路、合法元素数和连续/D2/D4 结果的组合。
其中 200 条是直接转发物理分片，24 条是显式 `vintlv` 图；两路多分片结果按
`zip(lhsParts, rhsParts)` 产生 low/high，四路 f32/32-bit 结果按两级交错产生四个结果。
`patterns/channel_merge.py` 只用有限 Python 循环展开，数据流仍在四个普通 pattern body 中可见。
`DEFAULT_RELATION_ROOTS` 从 Python 生成独立 layout-assignment 的迁移集合，现纳入
channel_merge/channel_split；bitcast 的 12,050 个非连续关系格通过 pattern ID 接入关系入口，
其余签名保留既有入口。bitcast 的 contiguous 3,295 格与这 12,050 格都进入默认 pattern
选择。cost model 根据 relation 的 pattern ID 读取图；layout assignment 不向 IR 保存 ID，
lowering 按具体 op、端口类型/布局和属性重新匹配图。未匹配签名仍使用既有 relation/lowering。
8 个显式布局函数的独立 assignment、unified→assignment 两种入口均选中对应布局关系，
完整物理 IR 与直接旧 lowering 逐字节相同，回归保存在 `vmi_vmipat_channel_merge_trial.pto`。
同一测试还检查未覆盖的 `2×64xf16 C→128xf16 D2` 继续回退、直接返回输入分片。

`bitcast` 已先纳入 storage bits 守恒的 contiguous 图、等宽的 lane_stride=2/4、
deinterleaved=2/4、block_deinterleaved=2/4 图，以及 verifier 接受的 group-slots
图，共 15,345 条 trial 图。每个物理 part 只生成一个 `pto.vbitcast` view，同元素类型
直接转发。对 8 组等宽类型对、7 个合法 N、7 类普通布局和 8 个 group-slots 组合的
105 格批量探测中，direct/trial 各接受 57 格、拒绝 48 格，接受格的输出 IR 逐字节相同；
group-slots 只在 `N=num_groups` 且 `num_groups` 为 1/2/4/8 时通过 verifier。
对显式 `pto.ptodsl_trial` 的 `N=8, num_groups=8, slots=1` 样例运行
`pto-test-opt /tmp/bitcast_relation.pto -vmi-layout-assignment`，实际选择
`num_groups = 8, slots = 1` 的输入输出布局；当前实现不再向 IR 写入 pattern ID。
默认 pattern ID 在 contiguous 之外开放全部等宽 LS2/D2、LS4/D4、BD2/BD4：241 个同宽类型对 ×
7 个合法 N × 6 种布局 = 10,122 格；group-slots 另有 241 个类型对 × 4 种 group 数 ×
2 种 slots = 1928 格，总计 12,050 格。只有源/结果布局都显式给定时，这些 ID 才进入生成关系入口；
未标布局及未命中的类型/布局继续使用既有 relation。生成 summary 与默认 ID 集合逐项核对：
LS2/D2 的 3374 个 ID 均有图，成本各维均为 0，物理分片数分别为 1/2/4/8；
LS4/D4 的 3374 个 ID 也均有图，成本各维均为 0，物理分片数分别为 1/2/4/8/16。
BD2/BD4 的 3374 个 ID 同样均有图，成本各维均为 0，物理分片数分别为 1/2/4。
group-slots 的 1928 个 ID 均有图，成本各维为 0，物理分片数分别为 1/2/4/8。
`probe_bitcast_ls2_d2.py` 的 scratch 矩阵把每格 direct/trial 的 VPTO IR 逐字节对账，
3374 格全部相同，并检查 `vbitcast` 数量；同样的 `probe_bitcast_ls4_d4.py` 对 LS4/D4
的 3374 格也全部相同；`probe_bitcast_bd2_bd4.py` 对 BD2/BD4 的 3374 格亦全部相同。
仓库回归 `vmi_vmipat_bitcast_ls2_d2_matrix.pto`、`vmi_vmipat_bitcast_ls4_d4_matrix.pto` 和
`vmi_vmipat_bitcast_bd2_bd4_matrix.pto` 各自对 3374 格核对默认 assignment 的布局、
默认 lowering 与直接旧 lowering 的完整物理 IR。`vmi_vmipat_bitcast_group_slots_matrix.pto`
对另 1928 格做同样核对。`vmi_vmipat_bitcast_default_layouts.pto` 检查 group-slots 默认选择，
以及未标布局的 unified `vinterpret_cast` 经规范化由旧关系表分配 contiguous。
width-changing 非 contiguous 继续受现有 `c()->c` 表约束。旧 C++ 后备路径由
`OneToNVMIRuleCastOpPattern<VMIBitcastOp>` 调用 `VMIRuleEmitter::evalBitcast` 发射
`pto.vbitcast`；此前 `-vmi-to-vpto=vmi-rule-emit=shadow` 实测 `equal_width` 命中
`R_BC_EQWIDTH`，`width_change` 命中 `R_BC_WIDENING_C`，两者各发射一条 view step。
这些签名有生成的物理 fragment，默认 lowering 的高优先级 VMIPAT pattern 会按具体签名
选中；C++ emitter 仍保留给未匹配签名和旧路径。逐字节对账证明输出相同，不能仅凭
相同输出独立证明每次都命中了哪条 rewrite；删除 C++ 分支前仍需覆盖审计。
旧成本模型的 bitcast 物理动作已从 semantic 改为 view，与生成图一致。
本轮 group-slots 接入后的全量 `llvm-lit -q -j 16 .../test/lit/vmi_new` 实测 704 项：
609 PASS、95 FAIL。与下述 703 项基线逐名对账，旧 703 项状态完全相同，新增的
group-slots 矩阵回归为 PASS。
本轮 BD2/BD4 接入后的全量 `llvm-lit -q -j 16 .../test/lit/vmi_new` 实测 703 项：
608 PASS、95 FAIL。与下述 702 项基线逐名对账，旧 702 项状态完全相同，新增的
BD2/BD4 矩阵回归为 PASS。
本轮 LS4/D4 接入后的全量 `llvm-lit -q -j 16 .../test/lit/vmi_new` 实测 702 项：
607 PASS、95 FAIL。与下述 700 项基线逐名对账，旧 700 项状态完全相同，新增的
LS2/D2、LS4/D4 两份矩阵回归均为 PASS。
本轮扩展后的全量 `llvm-lit -q -j 16 .../test/lit/vmi_new` 实测 700 项：605 PASS、95 FAIL；
相对前一轮 604 PASS、96 FAIL，逐名对账仅 `opt/mhc_pre_apply_mix_bwd_vmi_opt.pto`
从 FAIL 变为 PASS，没有新增失败。

原 `vmi_bitcast_equal_width_layout_class.pto` 曾把 load heuristic 选出 lane_stride=2
作为前提；实测旧成本模型先选 contiguous，再尝试无合法实现的
`contiguous→lane_stride=2 ensure_layout`。根因是成本模型在跨 op 的 operand
边界没有先检查 `getEnsureLayoutFact()`，仍继续估算物理转换，令 solver 误认为
该计划可行。现已在边界拒绝无 fact 的转换；store 内部为发射而做的物理整理
仍按原逻辑计价，例如 128xf32 deinterleaved=4 的 group broadcast 结果由 store
直接消耗，不产生 `ensure_layout`。`vmi_layout_assignment_plain_load_bitcast_store.pto`
验证旧输入同时通过 assignment、layout validator 和物理 lowering，选择全 contiguous
且不插 `ensure_layout`。`vmi_bitcast_equal_width_layout_class.pto` 继续以显式
lane_stride=2 隔离测试 bitcast 自身的关系；该测试仍覆盖旧成本模型修复。
前一轮全量 `llvm-lit -q -j 16 .../test/lit/vmi_new` 实测 699 项：603 PASS、96 FAIL；
与修改前记录的 695 项（598 PASS、97 FAIL）按测试名对账，新增 4 项均 PASS，
旧测试仅 `vmi_bitcast_equal_width_layout_class.pto` 从 FAIL 变为 PASS，其余状态相同。

`channel_split` 同样按旧 lowering 的有限域扩展到 224 条图：25 个元素类型，
2/4 路、合法 N、连续/D2/D4 source。200 条 D2/D4 图直接转发物理分片；
18 条两路连续图按 `[所有 low][所有 high]` 返回 `vdintlv` 结果；
6 条四路连续图按 `even.low, odd.low, even.high, odd.high` 返回两级 `vdintlv` 结果。
四个普通 pattern body 显式给出数据流，有限 Python 循环只展开元素和 N。
`vmi_vmipat_channel_split_matrix.pto` 用 400 个候选格对账：224 个旧 lowering 可执行，
176 个拒绝；逐格核对修改前 IR、默认 relation + lowering、trial、unified→legacy + lowering。
这里的 `vdintlv` 是 split 语义所需的物理拆分，记为 semantic 指令。
本批 `ninja -C "$BUILD" pto-test-opt -j4` 通过；split 的 3 个聚焦 lit 与
整数窄化 vcvt 复跑通过。首次全量 lit 与重链接并发，695 项中 1 项因执行文件
暂时不可执行而失败；该项构建完成后单独复跑通过，其余状态与前次基线一致。

默认开放时曾发现无 layout 的 split→merge 多发 `vintlv`：semantic 指令不计入 layout
转换成本，两种图原先会打平。当时生成 relation 根据图的 instructionTotal 派生偏好：
零指令为 0，需发指令为 1。上面的平权改动已移除这项偏好；
identity 与 semantic-only 图若其余成本均相同，目前由稳定枚举顺序决定，
这不是总指令数优化的证明。
原有 `vmi_to_vpto_channel_split_merge.pto` 的零额外指令预期保持通过。
本批构建 `ninja -C "$BUILD" pto-test-opt -j 4` 通过，两个相关 lit 用例通过。
全量 `vmi_new`（`llvm-lit -q -j 16 -o final.json "$BUILD/test/lit/vmi_new"`）
实测 695 项、598 PASS / 97 FAIL；与改动前 `baseline.json` 按测试名逐项比较，
状态变化为 0。两份结果保存在 `.work/build-recon/vmipat-scratch/channel-merge/default-review/`；
97 项为基线已有失败，未归因于本批。

## 历史选择边界（2026-10-21，非当前统计）

本节以下至“全量清单”前保留当时的门控与对账记录；
`40 root`、`9 条仅 trial`、PDLL 对照及旧 TD 路径均已过期。
当前值和可执行路径以前面的“当前门控与回退口径”为准。

| 范围 | 数量 | 选择含义 |
|---|---:|---|
| ODS `pto.vmi.*` root | 126 | ODS 中声明的 root 总数 |
| 有 VMIPAT catalog 的 root | 40 | 仅这些 root 产生了可解析图；其余 86 个没有 VMIPAT 图 |
| `DEFAULT_ROOTS` | 28 | 对已生成且完整匹配的签名，默认路径可选 VMIPAT；不代表该 root 的所有 ODS/布局组合都覆盖 |
| `vcvt` catalog | 951 | 942 个 ID 默认，9 个 ID 仅 trial；vcvt 按稳定 ID 门控，不在 `DEFAULT_ROOTS` |
| `cmpf/cmpi/select` | 6,809 | c/d2/d4/bd2/bd4/ls/group；cmpf 1,716、cmpi 4,500、select 593；按已对账 pattern ID 默认选择 |
| `extf` | 12 | f16/bf16 contiguous→f32 deinterleaved=2，N=2/4/8/64/128/256；按精确 ID 默认选择 |
| `truncf` | 140 | f32 contiguous→f16/bf16 contiguous,lane_stride=2；N=1/2/4/8/64/128/256，默认/显式 rounding+saturate；按精确 ID 默认选择 |
| `extsi/extui` | 108 | 各 54 条显式 signed/unsigned 整数扩宽图；按精确 ID 默认选择 |
| `vcvt` 整数 SAT 窄化 | 56 | 8 个显式 signed/unsigned 类型对；contiguous→lane_stride=2/4；N=1/2/4/8/64/128/256；按精确 ID 默认选择 |

当时 catalog 的逐 root 计数（`default/trial` 按选择门控统计）如下。这里的 `default` 是
生成器的默认 pattern 集合，`trial` 是未进入默认选择的图；bitcast 的 15,345 格已经全部
进入默认集合，非连续其中 12,050 格另外进入 relation 集合：

| root | 规则 | default | trial |
|---|---:|---:|---:|
| `pto.vmi.andi` | 10 | 10 | 0 |
| `pto.vmi.channel_merge` | 224 | 224 | 0 |
| `pto.vmi.channel_split` | 224 | 224 | 0 |
| `pto.vmi.bitcast` | 15,345 | 15,345 | 0 |
| `pto.vmi.cmpf` | 1716 | 1716 | VMIPAT 2244 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；旧 emitter/驱动/表项已删除，OWNED_ROOTS禁止旧relation回退；删除后16项compare/select回归通过，9,559格默认全矩阵通过（exit0） |
| `pto.vmi.cmpi` | 4500 | 4500 | VMIPAT 6480 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；cmpi 旧发射注册已删除，默认缺图不回退；6,480格默认矩阵exit0，predicate preflight仍保留 |
| `pto.vmi.extf` | 12 | 12 | 0 |
| `pto.vmi.extsi` | 54 | 54 | 0 |
| `pto.vmi.extui` | 54 | 54 | 0 |
| `pto.vmi.truncf` | 140 | 140 | 0 |
| `pto.vmi.fptosi` | 3516 | 3516 | 0 |
| `pto.vmi.fptoui` | 624 | 624 | 0 |
| `pto.vmi.mask_and` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_not` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_or` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_xor` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.not` | 36 | 36 | 0 |
| `pto.vmi.ori` | 10 | 10 | 0 |
| `pto.vmi.select` | 593 | 593 | VMIPAT 835 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；旧 emitter/驱动/表项已删除，OWNED_ROOTS禁止旧relation回退；删除后16项compare/select回归通过，9,559格默认全矩阵通过（exit0） |
| `pto.vmi.vabs` | 22 | 22 | 0 |
| `pto.vmi.vadd` | 1151 | 1151 | 0 |
| `pto.vmi.vaddc` | 9 | 9 | 0 |
| `pto.vmi.vaddcs` | 9 | 9 | 0 |
| `pto.vmi.vcvt` | 951 | 942 | 9 |
| `pto.vmi.vdiv` | 207 | 207 | 0 |
| `pto.vmi.vexp` | 10 | 10 | 0 |
| `pto.vmi.vln` | 10 | 10 | 0 |
| `pto.vmi.vmax` | 1277 | 1277 | 0 |
| `pto.vmi.vmin` | 1277 | 1277 | 0 |
| `pto.vmi.vmul` | 935 | 935 | 0 |
| `pto.vmi.vneg` | 46 | 46 | 0 |
| `pto.vmi.vrelu` | 16 | 16 | 0 |
| `pto.vmi.vselr` | 159 | 159 | 0 |
| `pto.vmi.vshl` | 36 | 36 | 0 |
| `pto.vmi.vshr` | 36 | 36 | 0 |
| `pto.vmi.vsqrt` | 10 | 10 | 0 |
| `pto.vmi.vsub` | 1277 | 1277 | 0 |
| `pto.vmi.vsubc` | 9 | 9 | 0 |
| `pto.vmi.vsubcs` | 9 | 9 | 0 |
| `pto.vmi.xori` | 10 | 10 | 0 |

`default` 只表示选择器允许走 VMIPAT（见 `tools/vmipat-gen/vmipat_gen.py:31-125` 和生成的
`VMIPTODSLTrialPatterns.h`）；它不表示 ODS verifier、layout solver 或物理 VPTO 合同已经对
该 root 的全部类型、`N`、属性和 layout 证明。没有匹配 ID 时控制流继续既有
lowering 路径；该路径能否执行需按具体签名验证。

当时 9 个仅 trial 的 `vcvt` ID 是（当前目录不再生成 `vcvt` root 图）：
`cvt_f16_to_f32_c_d2_single_1`、`cvt_bf16_to_f32_c_d2_single_1`，以及
`integer_widen_SignedToUnsignedSI16UI32LS2C_{1,2,4,8,64,128,256}`。
它们暂不升为 default：前两条在标准
`-vmi-lower-unified-to-legacy -vmi-to-vpto` 路径中会留下 `pto.vmi.extf` residual；后七条的
legacy pass 以 `requires signed integer source and result element types` 拒绝
`si16→ui32`，而 direct VMIPAT 路径可以生成并通过逐字节对账。因此这些条目只能在显式
trial/direct 配置下使用，不能假设默认 pipeline 已支持它们。
`cmpf/cmpi/select` 的 6,809 条 c/d2/d4/bd2/bd4/ls/group 规则已经按精确 ID 进入默认门控；其它 layout 和 `pred` mask 尚无图。
在启用默认门控前，实测 d2/d4 批量对账脚本给出 `CASES 1932 DEFAULT_SELECTED 1932 IR_MATCH 1932 FAILURES 0`；
此前 contiguous 脚本给出 `CASES 966 MATCH 966 FAILURES 0`；
当时默认路径走既有 C++，trial 路径走新图，逐字比较了完整物理 IR。
默认预筛改由生成器从 ID 白名单推导 root；实测 dense 新增签名全部默认选中；block_deinterleaved=2/4 全量探针 1932/1932 成功；lane_stride 对账 `CASES 875 MATCH 875 FAILURES 0`，
而新候选仍须经完整签名和 ID 检查。
`pred` 带 assigned layout 的探针在解析阶段报 `pred mask must not carry layout`；
生成器的 `physical_parts_mask` 也未定义 `pred` 的 arity，此项仍待独立设计。
前置 mask-granularity assignment 将 pred 改成 `b8/b16/b32` 后，才进入本表的
concrete-mask 合同；pattern 不自行猜测 pred 的物理粒度。

`extf` 的 12 条图由 `patterns/cast.py` 注册；一个 `pset_b16` 供每个物理输入
共享，结果顺序为所有 EVEN chunk 后接所有 ODD chunk。实测
`python3 -S tools/vmipat-gen/vmipat_gen.py --ods-json "$BUILD/vmipat/PTOOps.json"
--arity-output "$BUILD/vmipat/VMIPhysicalArity.gen.inc"
--output "$BUILD/vmipat/VMIPATPatterns.gen.inc"` 输出
`VMIPAT_OK rules=14373 ops=709`；`pto-test-opt /tmp/vmipat_extf_valid.pto
-vmi-lower-unified-to-legacy -vmi-layout-assignment` 有 12 个 extf pattern ID；
追加 `-vmi-to-vpto` 后与默认门控启用前的旧 C++ 输出
`/tmp/extf_default.out` 逐字节比较，`cmp` 返回 0。探针用 extf→cmpf 的真实
SSA 链验证消费关系。N=1 的旧路径报 `VMI-RESIDUAL-OP`，不在本批默认集合。

`truncf` 新增 140 条图，覆盖 f32 contiguous→f16/bf16 contiguous、`lane_stride=2`
以及全部合法 N。每个输入 chunk 共享一个 `pset_b32`，每个 chunk 发出一条
`vcvt {part = "EVEN", rnd, sat}`；默认缺省 rounding 按旧路径的 f16/bf16 规则固定为 `R`。
实测生成器输出 `VMIPAT_OK rules=14513 ops=709`；8 个代表性用例（f16/bf16、N=2/256、
默认与显式属性）全部带上 `truncf_*` pattern ID，启用默认 pattern 后与旧 C++ 输出
逐字节相同（`cmp` 返回 0）。

整数 SAT 窄化由 `patterns/integer_narrow.py` 注册 56 条图，覆盖
`si32/ui32→si16/ui16`、`si16/ui16→ui8` 和 `si32/ui32→ui8` 这 8 个显式类型对，
只接受 `saturate = "SAT"`；结果布局分别是 `lane_stride=2`（16→8、32→16）和
`lane_stride=4`（32→8）。物理图为每个输入 chunk 一条 `vcvt`，16→8/32→16 使用
`EVEN`，32→8 使用 `P0`，predicate 按源 storage bits 共享。真实 SSA 探针
`/tmp/vmipat_integer_narrow_probe.pto` 覆盖 8 对×N=1/256 共 16 例；运行
`pto-test-opt -vmi-lower-unified-to-legacy -vmi-layout-assignment` 后均带精确
`int_narrow_sat_*` ID，追加 `-vmi-to-vpto` 与旧路径输出逐字节相同，消费端 `cmp` 全部为
`0`。聚焦回归用例为
`test/lit/vmi_new/vmi_to_vpto_integer_narrow_vmipat_default.pto`，llvm-lit 结果为
`1 passed`。signless `i8/i16`、`NOSAT`、legacy `trunci` 仍不在此合同内。

`extsi/extui` 由 `patterns/integer_extension.py` 以同一套布局/selector 形态各注册
54 条图。覆盖 `si/ui8→si/ui16`、`si/ui16→si/ui32`、`si/ui8→si/ui32` 的
C→D2、D2→D4、LS2→C、C→D4、LS2→D2、LS4→C 合法组合；一个 source-bit `pset`
供每个 chunk 共享。实测 108 个 root×类型×布局×N 格子全部在
`-vmi-lower-unified-to-legacy -vmi-layout-assignment` 后选中精确 ID，追加
`-vmi-to-vpto` 后与未选择 pattern 的 direct lowering 输出逐字节相同：
`TOTAL 108 SELECTED 108 EQUAL 108 FAIL 0`。聚焦 lit 用例覆盖 C→D2、C→D4、
LS2→C、LS4→C，结果 `1 passed`。signless 输入有额外的 unsigned carrier `vbitcast`，
本轮没有把它并入这些图；group/slots 形态也尚未覆盖。

`fptosi/fptoui` 按 `lookupVMIFpToSiContract` / `lookupVMIFpToUIContract` 的有限类型对
注册 4140 条图：`fptosi` 3516 条（f32→si32、f16→si16 同宽；f16/bf16→si32 扩宽；
f32→si16、f16→si8 窄化），`fptoui` 624 条（f16→ui8 与直接 f16→i8 窄化）。
同宽注册 C→C、LS2/LS4、D2/D4、D2/D4 加 LS2/LS4、BD2/BD4 和既有 group/slots；
扩宽注册 C→D2、D2→D4、LS2→C；窄化注册 C→LS2、
D2→C、D4→D2。后两种布局的图明确用每个结果 chunk 的前后两个源 chunk
分别做 EVEN/ODD `vcvt`，然后用 `vor` 合并；源 mask 共享，结果 mask 按结果 chunk 创建。
`rounding` 缺省为 R，显式支持 R/A/F/C/Z；需要饱和的类型对支持 SAT/NOSAT，
f16→si32 不允许饱和属性。实测从生成器 `summary.json` 构造 744 个真实 VMI 函数，
`-vmi-lower-unified-to-legacy -vmi-layout-assignment` 命中 744 个精确 ID；
带 VMIPAT 的 `-vmi-to-vpto` 输出与清除选择属性后走旧 lowering 的输出逐字节相同，
`physical_equal True selected_vcvt 1362 direct_vcvt 1362`。
新增 396 个窄化签名从生成器 summary 构造真实 VMI 函数，
`pto-test-opt fpint-merged-all.pto -vmi-lower-unified-to-legacy -vmi-layout-assignment`
全部选中；在相同输入上追加 `-vmi-to-vpto`，与清除选择属性后的旧 lowering
输出逐字节一致：`rules 396 fptoui 132`、`selected 396`、
`physical_equal True selected_vcvt 1176 direct_vcvt 1176 selected_vor 588 direct_vor 588`。
group/slots 扩宽和窄化按 `num_groups=N∈{1,2,4,8}`、`slots∈{1,8}`
注册 432 条：slots=1 的源/结果都为单位 stride；slots=8 的扩宽由源 stride=2
到结果 stride=1，窄化由源 stride=1 到结果 stride=2。另有同宽转换的
`f32→si32`、`f16→si16`，在相同 group/slots 布局和 stride=1/2/4 下
注册 576 条。真实探针先验证了 40 个变宽布局和 48 个同宽布局，均通过
verifier、layout assignment、旧 lowering；从生成器 summary 构造全部
1008 个属性签名后，默认选择 `selected 1008`，与清除选择属性后的旧 lowering
逐字节一致：`physical_equal True selected_vcvt 2394 direct_vcvt 2394
selected_pset 1008 direct_pset 1008`。
`test/lit/vmi_new/vmi_to_vpto_fptosi_vmipat_default.pto` 的 SSA 用例覆盖同宽、扩宽、
有符号/无符号稠密窄化；`vmi_to_vpto_fp_to_int_merged_vmipat_default.pto`
检查 D2→C、D4→D2 的有符号/无符号 `vor` 连接；
`vmi_to_vpto_fp_to_int_group_slots_vmipat_default.pto` 检查单/多物理 chunk、
同宽 stride=4 和变宽 group packet，lit `1 passed`。
本批新增 1680 条普通非 C→C 同宽签名和 312 条直接 `fptoui f16→i8` 签名。
从生成器 summary 构造的 2376 个真实 VMI 函数（2064 个同宽、312 个直接 signless）
全部通过 verifier 与 layout assignment，并默认选中 VMIPAT；带选择属性的物理输出和
清除属性后旧 lowering 的输出逐字节相同：`physical_equal True`，两侧均有 6600 条
`vcvt`。直接 f16→i8 的 `vcvt` 返回 `!pto.vreg<256xi8>`，不需附加 `vbitcast`；
既有规范化路径先经 unsigned carrier，再 bitcast 回公开 i8，其额外 `vbitcast` 应保留。
聚焦回归 `vmi_to_vpto_fp_to_int_samewidth_signless_vmipat_default.pto` 验证 D4/BD2 同宽、
D2→C 合并和 group/slots signless 图；连同已有三份 fp-to-int lit，结果 `4 passed`。

`num_groups = 1/2/4/8, slots = 1/8` 已加入 compare/select 候选图。实测生成器从
`13257` 增至 `14361` 条；新增 288 个 cmpf、720 个 cmpi、96 个 select group
签名，覆盖全部已注册谓词和 f16/bf16/f32、i/si/ui8/16/32 类型。1,104 个签名
均完成 verifier、layout assignment、OneToN 检查；`cmpf_g4s1` 展开 4 个
`pset_b32 + vcmp`，`cmpf_g4s8` 展开 1 个，select 对应展开 4/1 个 `vsel`。
临时移除 group 默认 ID 得到的旧 C++ lowering，与恢复后的默认路径逐字节相等：
2,394 个 `vcmp`、2,394 个 `pset`、228 个 `vsel`，失败 0。三份
compare/select lit 为 `3 passed`；未覆盖的 group 形态仍回退旧 lowering。

全量旧 C++ 对账的可复现过程（只临时改构建目录中的生成物，完成后恢复并重编）：

```bash
python3 /tmp/vmipat_compare_group_matrix.py
# CASES 4418 OPS 1104；脚本生成 /tmp/vmipat_group_full.pto
OPT="$BUILD/tools/pto-test-opt/pto-test-opt"
"$OPT" /tmp/vmipat_group_full.pto -vmi-lower-unified-to-legacy \
  -vmi-layout-assignment -vmi-to-vpto > /tmp/group_full_default.out
# 从 "$BUILD/vmipat/VMIPATPatterns.gen.inc" 的
# kVMIPTODSLDefaultPatterns[] 中临时删除这 1104 个 group ID，再构建 pto-test-opt。
"$OPT" /tmp/vmipat_group_full.pto -vmi-lower-unified-to-legacy \
  -vmi-layout-assignment -vmi-to-vpto > /tmp/group_full_oracle.out
cmp /tmp/group_full_default.out /tmp/group_full_oracle.out
# exit 0；旧构建的 layout assignment 输出含 0 个 pattern/trial 属性。
python3 -S tools/vmipat-gen/vmipat_gen.py --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat/VMIPhysicalArity.gen.inc" \
  --output "$BUILD/vmipat/VMIPATPatterns.gen.inc"
ninja -C "$BUILD" pto-test-opt
# 恢复后的 layout assignment 输出含 1104 个 pattern/trial 属性；
# 完整 VPTO 输出仍与 /tmp/group_full_oracle.out 字节相等。
```

因此，下面的 126-root 清单是迁移库存，不是“已有 lowering”或“所有 layout 支持”声明；
当前未列入 41-root catalog 的 85 个 root 统一记为“无 VMIPAT 图；其他 lowering 待逐项验证”。
下表保留历史 layout 线索，仅供后续逐项核验；具体签名是否运行时命中仍需测试。

## 全量清单

| ODS VMI root | 家族 | 历史 layout 线索（待逐项复核） | 当前 VMIPAT 状态 |
|---|---|---|---|
| `pto.vmi.active_prefix_index` | 构造/生产 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.andi` | 掩码 | assigned layout / verifier；具体 layout 待查 | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.bitcast` | 转换/view | 有限 N 与布局域；等宽同布局，变宽 contiguous stride=1 | VMIPAT 图 25,949 条，全部进入 default；发射由生成 fragment 负责，旧 `evalBitcast` 已移除 |
| `pto.vmi.broadcast` | 构造/生产 | scalar / 单lane vreg，12元素×有限N×源/结果layout | 新增21,816图；代表完整pipeline通过，旧C++已移除，删除后全矩阵验收中 |
| `pto.vmi.channel_merge` | 布局/重排 | 25 类型、合法 N、2/4 路 C/D2/D4；短物理分片合同需完整覆盖 | 当前224图；400格中176拒绝含合法短向量缺图，不能算全覆盖。Pure缺失已修正，canonical重建中；native403正在补齐合法缺图，旧224接受格仅为子集证据 |
| `pto.vmi.channel_split` | 布局/重排 | 25 类型、合法 N、2/4 路 C/D2/D4；短物理分片合同需完整覆盖 | 当前224图；400格中176拒绝含合法短向量缺图，不能算全覆盖。Pure缺失已修正，canonical重建中；native403正在补齐合法缺图，旧224接受格仅为子集证据 |
| `pto.vmi.cmpf` | 比较/选择 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 2244 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；旧 emitter/驱动/表项已删除，OWNED_ROOTS禁止旧relation回退；删除后16项compare/select回归通过，9,559格默认全矩阵通过（exit0） |
| `pto.vmi.cmpi` | 比较/选择 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 6480 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；cmpi 旧发射注册已删除，默认缺图不回退；6,480格默认矩阵exit0，predicate preflight仍保留 |
| `pto.vmi.compress` | 构造/生产 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.compress_store` | 访存 | *；VMIRuleMemTable | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.constant` | 构造/生产 | builtin 元素的可执行常量合同；自定义元素合同尚缺 | 1818 条默认规则；native21 的 default assignment/lowering/DAG/residual 与 126 种无布局签名通过。707 条缺合同明确排除，非 OWNED，保留 fallback；证据见 vmipat-full-migration-plan.md |
| `pto.vmi.constant_mask` | 构造/生产 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.create_group_mask` | 构造/生产 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.create_mask` | 构造/生产 | 216种N/粒度/layout；动态及完整常量前缀 | 11724图；旧发射已删除，11940格常量与216格动态默认矩阵通过，24960例图语义通过 |
| `pto.vmi.deinterleave_load` | 访存 | *；VMIRuleMemTable + DeinterleaveLoad layout facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.ensure_layout` | 布局/重排 | kEnsureLayoutPatterns；具体 element/layout rows 由 VMIRuleSolverEnsure.gen.inc 给出 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.ensure_mask_granularity` | 布局/重排 | VMIPAT 完整有限 mask 转换域，含 residual stride/slots | 两 root 合计19908候选、39816语义用例、208批严格及默认 direct/assignment→lowering/DAG 通过（native24）。此前源码已设 OWNED，扩大域默认验收完成；见迁移计划 |
| `pto.vmi.ensure_mask_layout` | 布局/重排 | VMIPAT 完整有限 mask 转换域，含 residual stride/slots | 两 root 合计19908候选、39816语义用例、208批严格及默认 direct/assignment→lowering/DAG 通过（native24）。此前源码已设 OWNED，扩大域默认验收完成；见迁移计划 |
| `pto.vmi.expand_load` | 访存 | 5376候选已注册：336 runtime contiguous、4704非连续、336 static AllActive | native24非连续4704严格及默认 assignment→lowering/DAG/18816语义用例通过；336无布局签名默认流程通过。static已接入源码，1344 producer输入与参考图仅解析验证通过，新catalog正向/反向/read-safety验收待完成；非 OWNED，旧实现保留 |
| `pto.vmi.extf` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 12 条，f16/bf16 c→f32 d2、N=2/4/8/64/128/256，默认按 ID 选择；其他签名待逐项验证 |
| `pto.vmi.extsi` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 54 条，显式 signed 整数扩宽的 dense/stride 组合默认按 ID 选择；其他签名待逐项验证 |
| `pto.vmi.extui` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 54 条，显式 unsigned 整数扩宽的 dense/stride 组合默认按 ID 选择；其他签名待逐项验证 |
| `pto.vmi.fptosi` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 3516 条，同宽 C/LS/D/BD/group、扩宽 C→D2/D2→D4/LS2→C/group、窄化 C→LS2/D2→C/D4→D2/group 默认按 ID 选择；其余待迁移 |
| `pto.vmi.fptoui` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 624 条，f16→ui8 和直接 f16→i8 的 C→LS2/D2→C/D4→D2/group 默认按 ID 选择；其余待迁移 |
| `pto.vmi.gather` | 访存 | c；VMIRuleMemTable + gather shape verifier | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_broadcast` | 归约 | VMIPAT 生成布局候选、cost、lowering；OWNED | 36,300 条规则；旧 standalone C++ 路径删除后 native20 全域验证 RC0：physical/direct/assigned 通过，550 个无布局签名默认 assignment→lowering/DAG/residual 通过；192 个代表样例语义通过。group_broadcast_load 不包含在此结论内 |
| `pto.vmi.group_broadcast_load` | 访存 | VMIPAT 17952条完整有限域规则；默认 root/relation 已接线 | native24 严格 assignment→lowering/DAG、71808语义用例通过；100个物理后端代表通过。默认实测首条失败于缺 relation，源码 gate 已修正，待新 catalog 复验；非 OWNED，旧 facts/emitter 保留 |
| `pto.vmi.group_iota` | 构造/生产 | VMIPAT 4374 条合法规则，group 属性独立于布局 num_groups | 与 iota 合计10044条 strict/default 与1836个无布局签名通过；旧 contiguous-only fact、planner 分支及 emitter 已从源码删除。删除后构建与回归待验收 |
| `pto.vmi.group_load` | 访存 | *；旧 GroupLoad facts 仍在 | 704 个候选图；642 个默认候选（含 block 与低精度）严格 assignment→VPTO 矩阵通过，4 项回归通过；tf32/f8E8M0 的 62 图因缺 LLVM payload 不启用；旧 fallback 保留 |
| `pto.vmi.group_reduce_addf` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_reduce_addi` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_reduce_maxf` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_reduce_maxi` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_reduce_minf` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_reduce_mini` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.group_slot_load` | 访存 | 1728签名；25种ptr/23种identity memref元素 × groups1/2/4/8 × slots省略/1/8 × stride1/2/4 | 全域签名无缺失/额外项、逻辑root与物理图verifier通过，8640地址/有效lane语义检查通过。旧768签名默认typed DAG及192无布局selected DAG通过，100个后端代表通过。新增960签名原生验收待重新生成；旧实现保留 |
| `pto.vmi.group_store` | 访存 | VMIPAT 23488候选：14976 exact、5616 packed、2896 optimized；旧 GroupStore facts/emitter 尚在 | 三族完整严格 assignment→lowering、forced/natural typed DAG 已通过；全部2896 optimized物理recipe设备对象通过，exact/packed另有102个后端代表通过。默认全部ID已在源码启用，但新catalog默认全域验收待完成；非 OWNED，不得据严格或物理图测试删除旧路径。详见迁移执行计划 |
| `pto.vmi.interleave_store` | 访存 | *；VMIRuleMemTable + InterleaveStore facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.iota` | 构造/生产 | VMIPAT 5670 条合法规则，完整有限 N/type/layout/order 域 | 与 group_iota 合计10044条 strict/default assignment→lowering/DAG/语义通过；1836个无布局签名通过；7个当前图后端代表通过。旧专属 lowering/layout/cost 已从源码删除，OWNED 已添加；删除后构建与回归待验收，见迁移计划 |
| `pto.vmi.load` | 访存 | c、ls2、ls4、d2*、d4*、bounded；VMIRuleMemTable | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.mask_and` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_not` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_or` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.mask_xor` | 掩码 | 有限 N；b8/b16/b32；可表示的 C/D2/D4/BD2/BD4、stride、group-slots | 四 root 共 864 签名，严格及默认 assignment→VPTO 矩阵通过；旧 emitter 已删除，缺图不回退旧 relation；跨族成本回归尚待清理 |
| `pto.vmi.masked_load` | 访存 | c；VMIRuleMemTable + DenseMaskedLoad facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.masked_store` | 访存 | c、ls2、ls4；VMIRuleMemTable + DenseMaskedStore facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.not` | 掩码 | c→c（完整 chunk，规范化 root） | VMIPAT 图 36 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.ori` | 掩码 | assigned layout / verifier；具体 layout 待查 | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.pack` | 布局/重排 | 输入/输出物理 arity 合同；独立 layout rows 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.pge` | 构造/生产 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.plt` | 构造/生产 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.pset` | 构造/生产 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_addf` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_addi` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_maxf` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_maxi` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_minf` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.reduce_mini` | 归约 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.scatter` | 访存 | *；VMIRuleMemTable + scatter shape verifier | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.select` | 比较/选择 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 835 个签名；root 级默认发射与 relation 已启用，含 D2/D4/group 与 stride 组合；三 root 共 9,559 格严格 assignment→VPTO 通过；旧 emitter/驱动/表项已删除，OWNED_ROOTS禁止旧relation回退；删除后16项compare/select回归通过，9,559格默认全矩阵通过（exit0） |
| `pto.vmi.shuffle` | 布局/重排 | 生成 exact/generic 候选与旧路径共存 | 275625 个 generic 签名及 13522 个 exact 候选；默认无布局代表用例通过。native23 四分片全域 physical/assignment/lowering/DAG 验证运行中，尚无全量通过结论；旧 C++ 未删除，非 OWNED |
| `pto.vmi.sitofp` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 112 条，全部进入默认发射门控；未列出签名仍需旧路径核验 |
| `pto.vmi.store` | 访存 | c、ls2、ls4、d2*、d4*、*；VMIRuleMemTable | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.stride_load` | 访存 | contiguous pointer；旧 native relation/lowering 仍在 | 已有175条block图及新增175条exact-read候选，均未默认启用；exact候选已纳入源码与lit，18900例oracle、175个ODS及LLVM recipe通过，25+23项证明回归通过。whole-block候选已纳入partial-mask裁剪及786条unsigned读取范围证明，5298例footprint oracle通过；默认E2E与inactive-lane合同尚未完成，不能删除旧路径 |
| `pto.vmi.stride_store` | 访存 | contiguous pointer；aligned32 生成候选，其他地址仍为旧 native | 175 条 aligned VMIPAT 图；native21 全175种无布局签名选择、默认/严格 lowering 通过，共205条物理store，无转换残留；1750例写地址/mask oracle通过。任意地址未覆盖，非 OWNED，旧 fallback 尚未删除 |
| `pto.vmi.truncf` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 140 条，f32 c→f16/bf16 c+ls2，默认按 ID 选择；其他签名待逐项验证 |
| `pto.vmi.trunci` | 转换 | cast tables：c、d2/d4、ls2/ls4、gs*（具体类型对/元素数见 gen.inc） | VMIPAT 图 935 条，全部进入默认发射门控；未列出签名仍需旧路径核验 |
| `pto.vmi.unpack` | 布局/重排 | 输入/输出物理 arity 合同；独立 layout rows 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vabs` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 22 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vadd` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 1151 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vaddc` | 进位 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 图 9 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vaddcs` | 进位 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 图 9 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vadds` | vector-scalar | 有限 N；contiguous、D2/D4、BD2/BD4、lane-stride、group-slots；mask 与 data 同 layout、同物理 arity；类型受 verifier 约束 | VMIPAT 835 个具体签名；四 root 共 2,965 格严格 assignment→VPTO 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；跨族回归与物化依赖仍待清理 |
| `pto.vmi.vand` | 位运算 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vaxpy` | 特殊/融合 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vbrc` | 构造/生产 | 统一层属性分发；legacy/layout fact 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcadd` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vchist` | 特殊/融合 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vci` | 构造/生产 | 统一层属性分发；legacy/layout fact 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcmax` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcmin` | 归约 | assigned layout / verifier；具体 layout 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcmp` | 比较/选择 | 统一层属性分发；legacy/layout fact 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcmps` | 比较/选择 | 统一层属性分发；legacy/layout fact 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vcvt` | 转换 | c→d2、ls2→c、d2→d4、c→c、c→ls2/ls4、c→d4、ls2→d2、ls4→c | 当前无直接 VMIPAT 图；统一→legacy 先改写为具体 cast root，之后仅对已生成签名可由 VMIPAT 发射 |
| `pto.vmi.vdhist` | 特殊/融合 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vdintlv` | 布局/重排 | kVdintlvLayoutPatterns（5 rows） | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vdiv` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 207 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vexp` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vexpdif` | 特殊/融合 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vgather` | 访存 | contiguous direct；Gather facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vgatherb` | 访存 | 明确不支持（native267 用户裁定） | 不新增 VMIPAT 图或新语义；保留物理 `pto.vgatherb` |
| `pto.vmi.vinterpret_cast` | 转换 | 统一层先规范化为 bitcast；独立 layout 行待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vintlv` | 布局/重排 | kVintlvLayoutPatterns（5 rows） | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vln` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vload` | 访存 | dist/group/block_stride 分支；统一层 layout 由 legacy 目标决定 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vlrelu` | 特殊/融合 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vmax` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 1277 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vmaxs` | vector-scalar | 有限 N；contiguous、D2/D4、BD2/BD4、lane-stride、group-slots；mask 与 data 同 layout、同物理 arity；类型受 verifier 约束 | VMIPAT 835 个具体签名；四 root 共 2,965 格严格 assignment→VPTO 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；跨族回归与物化依赖仍待清理 |
| `pto.vmi.vmin` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 1277 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vmins` | vector-scalar | 有限 N；contiguous、D2/D4、BD2/BD4、lane-stride、group-slots；mask 与 data 同 layout、同物理 arity；类型受 verifier 约束 | VMIPAT 835 个具体签名；四 root 共 2,965 格严格 assignment→VPTO 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；跨族回归与物化依赖仍待清理 |
| `pto.vmi.vmul` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 935 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vmula` | 特殊/融合 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vmull` | 特殊/融合 | assigned layout / shape verifier；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vmuls` | vector-scalar | 有限 N；contiguous、D2/D4、BD2/BD4、lane-stride、group-slots；mask 与 data 同 layout、同物理 arity；类型受 verifier 约束 | VMIPAT 460 个具体签名；四 root 共 2,965 格严格 assignment→VPTO 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；跨族回归与物化依赖仍待清理 |
| `pto.vmi.vneg` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 46 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vnot` | 位运算 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vor` | 位运算 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vprelu` | 特殊/融合 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vrelu` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 16 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vscatter` | 访存 | contiguous direct；Scatter facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vsel` | 比较/选择 | 统一层属性分发；legacy/layout fact 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vselr` | 比较/选择 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 图 159 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vshl` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 36 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vshls` | vector-scalar shift | i/si/ui8/16/32；scalar i16；有限 N 与同 layout mask；兼容物理 arity | VMIPAT 648 签名；两 root 共 1,296 格严格 assignment→VPTO 通过，未标布局链 lit 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；共享物化依赖仍待清理 |
| `pto.vmi.vshr` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 36 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vshrs` | vector-scalar shift | i/si/ui8/16/32；scalar i16；有限 N 与同 layout mask；兼容物理 arity | VMIPAT 648 签名；两 root 共 1,296 格严格 assignment→VPTO 通过，未标布局链 lit 通过；旧 emitter/preflight 已删除，默认 relation fallback 已关闭；共享物化依赖仍待清理 |
| `pto.vmi.vsqrt` | 逐元素算术 | c→c（完整 chunk） | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vsstb` | 访存 | block_stride；StrideStore facts | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vstore` | 访存 | dist/group/block_stride 分支；统一层 layout 由 legacy 目标决定 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vsub` | 逐元素算术 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | VMIPAT 图 1277 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vsubc` | 进位 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 图 9 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vsubcs` | 进位 | assigned layout / shape verifier；独立 layout row 待查 | VMIPAT 图 9 条；默认选择集合（仅匹配完整签名） |
| `pto.vmi.vunzip` | 布局/重排 | 与 d(2/4) layout support 相关；具体 row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vxor` | 位运算 | 与结果/掩码 physical arity 对齐；独立 layout row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.vzip` | 布局/重排 | 与 d(2/4) layout support 相关；具体 row 待查 | 无 VMIPAT 图；其他 lowering 待逐项验证 |
| `pto.vmi.xori` | 掩码 | assigned layout / verifier；具体 layout 待查 | VMIPAT 图 10 条；默认选择集合（仅匹配完整签名） |

## 如何用这张表推进

1. **冻结覆盖单元**：每一行至少补齐 `root + element/type predicate + source/result layout + N`；
   `anyN()` 或一个 family token 不能直接当作可执行实例。
2. **先迁移图形稳定的族**：逐 chunk unary/binary、mask binary、compare/select、carry、
   `vintlv/vdintlv` 和 memory 的固定 layout 子族。每条 DSL pattern 直接列真实 ODS 物理节点、
   SSA 边、结果顺序和 cost；不要让 C++ 按 rule 名猜连接策略。
3. **再处理复杂族**：group load/store、reduce、shuffle、gather/scatter、`vexpdif`、`vmull`
   等需要把现有 procedure 的分支拆成多个显式 layout 行；每个行都要有可执行 graph。
4. **统一层单独标界**：`vload/vstore/vcvt/vcmp/vsel/...` 的统一→legacy 分发如果保留，必须在
   表中作为一条可见的 stage；不能把 legacy pattern 的存在误写成 unified root 已被 DSL 接管。
5. **迁移验收**：对每个已填行生成 layout fact、arity、cost 和 fragment，跑真实
   `pto-test-opt` parser/verifier，再与旧 C++ lowering 的 VPTO 序列逐 case 对账；全部通过后，
   才把 `VMILayoutSupport` 的对应行改为 registry 投影。

### 下一批迁移

先对当前 85 个无 VMIPAT 图的 root 核验现有 C++ lowering 与 layout 事实；优先选
`cmpf/cmpi/select` 的其余签名、`vintlv/vdintlv` 和固定 layout 的访存子族。
对当前已有 41 个 root，则按 `(root, 类型, N, 属性, layout)` 查漏；当前规则数不能说明
全集已经覆盖。每条新增规则都要对比图、cost、默认门控和 OneToN 产物，
再决定是否扩大默认接管范围。

## 主要锚点

本节此前的 34,548 图、40-root 和 bitcast C++ 回退说明是迁移中的
历史快照；当前口径见文首。尤其 bitcast 的旧 `evalBitcast` 已删除，
不应把历史 trial/旧 emitter 逐字节对账当成当前双路径对照。

layout assignment 不再向 IR 写入 `pto.ptodsl_pattern`。lowering 用具体 op 名、
输入输出类型/布局和属性直接匹配 VMIPAT。现有默认 root 与 pattern ID 集合仍限定
自动接管范围；`pto.ptodsl_trial` 仍允许显式试验其余生成图。直接运行
`vmi-to-vpto` 时，带完整布局的默认签名也会进入 VMIPAT，因而旧直接调用的发射
序列需要按真实 VPTO 行为重新核验。
当时生成目录的 34,548 条规则按这些字段分组，没有重复匹配键。
当时按生成器门控实测其中 34,539 条默认可选、9 条仅 trial；40 个 catalog root
都至少有一条默认规则。这些数量只描述已生成集合。
`vmipat_gen.py` 现于输出 `.inc` 前检查完整具体签名唯一性；属性比较与 C++ matcher
一致，`pmode` 缺省和 `pmode="zero"` 视作同一键。实测命令：

```bash
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/unique-check/arity.inc" \
  --output "$BUILD/vmipat-scratch/unique-check/patterns.inc" \
  --summary "$BUILD/vmipat-scratch/unique-check/summary.json"
# VMIPAT_OK rules=34548 ops=709
cmp "$BUILD/vmipat/VMIPATPatterns.gen.inc" \
  "$BUILD/vmipat-scratch/unique-check/patterns.inc"
# 退出码 0，输出逐字节相同
```

用两个不同 ID、相同 bitcast 端口/属性的临时 `Rule` 调用唯一性校验，实测报错
`ValueError: duplicate concrete VMI signature: first and second`；`pmode` 缺省与显式
`zero` 的重复也报错。这项检查针对布局已经
确定的具体签名；布局未确定时，一个 root 可以合法地对应多条候选 relation。

bitcast 尚不能整类删除旧 C++ lowering。以
`!pto.vmi.vreg<8xf16, #pto.vmi.layout<num_groups = 8, slots = 8, lane_stride = 2>>`
到同布局的 `8xbf16` 为例，在 `pto-test-opt - -vmi-to-vpto -verify-each` 中成功得到
一条 `pto.vbitcast : !pto.vreg<128xf16> -> !pto.vreg<128xbf16>`；
同一完整源类型在 `summary.json` 中的 bitcast 规则数是 0。锚点：
`VMILayoutSupportBitcast.inc:getBitcastLayoutFact` 允许同布局等宽转换，
`patterns/bitcast.py:register` 尚未展开 group-slots + lane-stride 组合。
下一步先补这类实际合法的布局图并逐格对账，再审计 deinterleaved + lane-stride
等组合；旧分支需等全量支持域闭合后才能删除。

- ODS root 全集：`include/PTO/IR/VMIOps.td:48-1784`。
- DSL 生成器和 pattern 入口：`tools/vmipat-gen/vmipat_gen.py`、`tools/vmipat-gen/patterns/*.py`。
- 当前 catalog：`$BUILD/vmipat/VMIPATPatterns.gen.inc`（本次实测 45,248 条规则、41 个 root）。
- C++ rule 注册：`lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp:553-910`。
- 统一→legacy 分发：`lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1015-1268`。
- 当前 memory 选择/layout 来源：`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`、
  `lib/PTO/Transforms/VMI/VMILayoutSupport*.inc`；旧 `VMIMemoryRules.td` 已删除。
- 当前 cast 选择/layout 来源：`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp`、
  `lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc`；旧 `VMICastConvertRules.td` 已删除。

全量清单 126 行已用当前 `register_rules(load_schemas(PTOOps.json))` 逐 root
核对：41 个有图 root 全在表中，85 个无图 root 均标为无图，
有图行的图数无差异。该核对只验证静态 catalog 与清单，
不证明未测签名的运行时路径。


### vselr 接管更新

159个图已接入默认relation与OWNED root，旧物理emitter、专用planner/cost
分支删除。483格删除前后对照通过（159成功/324拒绝），成功格的未标注layout
输入亦推导出相同IR。旧support表、assignment专用seed已删除，preflight查询生成catalog。
删除后483格对照与159隐式布局格通过，真实load→vselr→store CLI回归通过。


### vshl/vshr 全域生成接管

两root共3114图（9整数类型×合法N×有限C/D/BD/组及stride组合，
mask需物理粒度可表示且arity一致）。显式count signed view与predicate view
位于shift.py的数据流。旧UnifiedMasked实例、count helper及未注册历史
shift emitter删除，默认relation和OWNED_ROOTS开启。3114格严格与删除后默认
assignment→VPTO矩阵exit0；4项回归含layout sink全PASS。最终CLI重建及load→vshr→store回归通过，
尚无设备数值证据；其他op家族旧layout/lowering仍待迁移。


### carry/borrow 接管更新

四root合计516图，默认relation/OWNED已开启；旧carry驱动、procedure、
注册和专用结果拼接helper删除。严格与删除后默认516格通过，后者完整IR
与旧快照一致。真实vaddc carry→vsubcs carry-in→store CLI通过，
2项pass回归通过。preflight已查询生成catalog，独立物理合同检查删除；无设备数值验证。


## unary 与规范化 bitwise 全域接管验收

unary七root vabs/vneg/vrelu/vsqrt/vexp/vln/not：5852生成签名，合法N与
C/D/BD/group slots/stride域；masked仅物理mask可表示且arity相等。
bf16 abs为显式复合图。strict及删除旧驱动后默认assignment→VPTO全矩阵
通过；旧same-layout分类删除，preflight改查catalog。CLI bf16 load→abs→store
通过，无设备数值验证。dual vnot保留规范化入口，未新增重复pattern。

andi/ori/xori：4671签名，旧直接lowering与strict assignment→VPTO均exit0；
7项unary/bitwise回归全PASS，含两个生产CLI。已移除三旧驱动、独立
same-layout分类并接入OWNED/preflight；删除后构建及默认矩阵仍待验收。
group_store新增fp8 one-block/full-chunk/g2slots8（stride1/2/4）102签名，
当前1043图，198格strict矩阵通过；其余域与旧fallback仍未闭合。
详细命令/日志与进度以vmipat-full-migration-plan.md末尾为准，不以图数计完成率。

## bitcast生成候选接管更新（native269）

上述2026-10-23段落为历史证据。当前已将bitcast设为owned root，25949条现有图全部进入默认relation/lowering gate（含此前遗漏的3295条contiguous关系）；删除具体类型对的旧preflight包装及旧bitcast成本分支。布局域外签名由通用owned诊断拒绝，不再使用历史`bitcast signature has no generated VMIPAT pattern`文本。生成gate主审通过；新二进制端到端仍待下一批构建。

## native271 组合memory与compact布局接入（待native验证）

load/store/masked_load/masked_store已新增D2/D4×lane_stride2/4共9024条候选；masked_store仅aligned32，其他非scalar读写有aligned/stream候选。N=1读取单元素；较短非scalar读图读取完整256B载体并声明ReadEnvelope，tight memref需覆盖该范围，未知extent的裸指针沿用现有Unknown政策，调用方不能假定只读取逻辑字节数。store按有效元素/谓词界限写入。bitcast新增2892条compact无slots别名后共28841条，旧候选不撤回。二进制重建中；测试数量不作为native完成证据。
