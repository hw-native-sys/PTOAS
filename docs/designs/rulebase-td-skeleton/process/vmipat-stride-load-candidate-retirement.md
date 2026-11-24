# 收回 contiguous stride-load 的新增 gather 候选

基线为本地 origin/master `297a791c7c4f632f7c1fc02bf4f777a313b4ea2a`。
主线 `VMIToVPTOPatternInternals4.cpp:46` 的 stride_load 按物理 part
发射 vsldb；没有 contiguous exact-gather 竞争方案。

`vmi_to_vpto_block_mask_granularity.pto` 两边分配结果均为 contiguous、全激活
mask。迁移版额外注册的 gather 把索引计算标为 semantic，主目标不计价；
两种图同为四次读取，solver 同价保留先枚举方案。不是缺失 vsldb pattern。
本轮删除 memory_basic.py 中 contiguous exact-gather 的 pointer/memref 注册，
共 336 条（175+161）。不调整 solver 或 cost model，保留 vsldb 的安全门禁。
其他 layout 的图及其共用 gather helper 不在本轮删除范围，不能据此宣称全域对齐。

同步删除专属 gather oracle，更新注册清单/计数/测试；原 exact lit 保留通用
read-contract 测试并改为验证 offset=1 的 contiguous 输入不能获得 gather fallback。
未知/部分 mask 或不满足 vsldb 安全条件的输入不因本次修复获得新算法。

证据位于 `.scratch/reduction-cost/block-mask-current/`：
- main/current.assigned.mlir、main/current.lowered.mlir：修复前真实对照。
- forced-fast.lowered.mlir：仅在 scratch 指定现存 fast ID，得到四条 vsldb。
- build.log：pto-test-opt 构建成功，416360 → 416024 rules。
- lit-final.log、lit-rerun.log：block-mask、element-alignment、stride control、
  footprint、read-contract/rejection、residual oracle 共六项通过（分批运行）。
- lit.log：两个综合 memory default 测试仍停在 group-store ID 预期；与
  all-failures 旧日志一致。本轮不修改这些无关失败的预期。

执行命令：`cmake --build <build-recon> --target pto-test-opt -j8`；
`llvm-lit -v -j4 <build-recon>/test/lit --filter '(vmi_to_vpto_block_mask_granularity|vmi_vmipat_memory_(default_gate|residual_default|element_alignment|residual_oracle)|vmi_vmipat_stride_load_(exact|control_contract|footprint))'`。
合规扫描仍因既有 `.scratch/native16-pinned/.../__init__.py` 软链接越界而中断；
不能声明全仓合规。本轮没有提交。

最终清理后的 `build-final.log` RC0，仍为 416024 rules。设置
`VMIPAT_TEST_ODS_JSON=<build-recon>/vmipat/PTOOps.json` 后运行
`python3 tools/vmipat-gen/test_memory_defaults.py`（17/17）及
`python3 tools/vmipat-gen/test_memory_residual_defaults.py`（9/9）通过。
首次未设置该环境变量的运行报告 SkipTest，未计为通过。
