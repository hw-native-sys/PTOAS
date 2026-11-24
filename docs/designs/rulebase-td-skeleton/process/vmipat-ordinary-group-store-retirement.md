# 收回普通 store 的 group-layout 扩展

基线：origin/master `297a791c7c4f632f7c1fc02bf4f777a313b4ea2a`。
主线 `lib/PTO/Transforms/VMI/LayoutSupport/VMILayoutSupportTables.inc:255`
的 `kDenseStoreLayoutPatterns` 只列 contiguous、lane_stride、deinterleaved；
`VMILayoutSupport.cpp:1654` 逐项匹配，不接收 group layout。
这与独立 `pto.vmi.group_store` 的合同不同。

原 `vmi_vmipat_memory_low_precision_default.pto` 有六处要求 vsts，实际
VMIPAT 发射 vstus + vstas。逐个抽出六个 store，主线 assignment 和直接
lowering 均拒绝，不存在可用来证明 vsts 预期的主线输出。
证据：`.scratch/low-precision-lit/*.assign.log`、`*.direct.log`。

删除 `memory_basic.py` 的整个 `memory_group_store` 注册（1728 条），
而非针对 tf32/f8E8M0 或六个函数特判。group-layout gate 5256 → 3528，
memory default gate 9025 → 7297。独立 group_store 和 masked_store 未改。
保留其他 load/masked family 不意味着已经核对其全域与主线一致。

低精度正例移除 40 个依赖普通 group-layout store 的函数及其检查；
新增 `vmi_store_group_layout_invalid.pto` 验证六种原失败输入在 assignment
阶段拒绝。注册单测检查普通 store 不再接收 num_groups 布局。
验证：pto-test-opt 与 PTOASCompiler 构建成功，catalog 416024 → 414296。
`VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json python3 tools/vmipat-gen/test_memory_defaults.py`
18/18 通过。low_precision_default（含 LLVM 输出）、block_mask_granularity、
新增 group_layout_invalid 共三项分别通过。负例诊断匹配缺少布局转换图的
正文，不固定候选 ID；主线拒绝原因是没有合法布局行，两边均拒绝。
日志：`.scratch/low-precision-lit/{build,compiler-build,unit,lit,negative-lit}.log`。
首次构建误用不存在的 ptoas target，随后改用 PTOASCompiler；负例首次
被 lit 的 UNSUPPORTED 指令解析误伤，随后改为实际诊断正文并复跑。
合规扫描被既有 `.scratch/native16-pinned/.../__init__.py` 越界软链接阻断；
修改文件 diff --check 通过。没有运行全量 lit，没有提交。
