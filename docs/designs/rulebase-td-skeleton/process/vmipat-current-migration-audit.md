# VMIPAT 当前迁移验收（2026-11-18）

源码基线：`a758940fe`。本记录用于重新核对当前状态，不累加历史批次通过数。

## 2026-11-18 内存 oracle 导入修复验收

九个 checker 改为从 `vmipat_framework` 直接导入 `AttrLiteral`；生成器不再转导出该类。修复含变异图的属性构造，未修改 pattern、合法域、成本或 lowering。

命令（`<LLVM>` 为本机 LLVM build-shared/bin，`<build>` 为 build-recon）：

```sh
<LLVM>/llvm-lit -v -j4 --timeout=1800 --filter='vmi_vmipat_(block_load_default|memory_layout_oracle|memory_residual_oracle|memory_masked_lane_stride|stride_store_live_mask|stride_load_exact|stride_load_footprint|stride_load_control_contract|iota_contract)\.pto' --output=.scratch/migration-current-regressions/oracle-imports.json <build>/test/lit
VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json python3 test/lit/vmi_new/Inputs/check_vmipat_block_store.py <build>/tools/pto-test-opt/pto-test-opt
```

两进程均退出 0；lit 9/9 PASS（300.47s）；block-store 输出 `BLOCK_STORE rules=2688 domain=pass gate=pass oracle=pass mutations=6150 physical=pass`。日志分别为同目录 `oracle-imports.log`、`block-store-oracle-import.log`。这是独立 checker 通过，不代表 `vmi_vmipat_block_store_default.pto` 完整通过，其 assignment 断言仍待核对。上轮 Iota 的 relink PermissionError 在本次复验中未出现。

九个 Python 文件的定向合规扫描无 findings，`git diff --check` 通过；完整扫描会被 scratch 中越界符号链接阻断，未据此声称全库合规。测试仅修正模块归属，无新增输入信任边界、控制流或重复逻辑；不涉及发布、容器或 C++ ABI 规则。

## Element-alignment 候选选择修正

`check_vmipat_memory_element_alignment.py` 的 f16 lane_stride=2 store 原先强制直接候选，当前 solver 选择 contiguous scatter 加同步 data/mask conversion。实测 assignment 与 lowering 均退出 0，输出见 `.scratch/migration-current-regressions/element-narrow-store.lower.mlir`：ppack、vbitcast/vpack 之后四条 scatter 消费转换后的 value/mask，四个 16 元素区间按 block_stride 寻址。两候选均要求 aligned2 + not_aligned32（`patterns/memory_basic.py` 的 lane_stride_narrow_store_unaligned、`patterns/stride_store_scatter.py` 的 stride_store）；对齐合同不要求固定 layout。

测试允许该明确替代候选，并检查 assignment 中 data/mask 两个 ensure 的结果确实连接到同一个 stride_store；保留原直接候选、所有错位/未知地址负例及无残留检查。未改产品候选或成本。定向 lit 1/1 PASS（7.37s）；随后运行 `python3 test/lit/vmi_new/Inputs/check_vmipat_memory_element_alignment.py <build>/tools/pto-test-opt/pto-test-opt --strict` 退出 0：default 18 正例、18 负例，strict 18 正例。日志为同目录 `element-alignment-current.log` 和 `element-alignment-strict.log`。定向合规扫描无 findings，diff-check 通过。本检查证明对齐筛选及实际改写接线，不是独立设备数值验证或全域最优成本证明。

## Reduction 六项父级复验

检查并更新 addf/addi assignment、addf/addi/maxf 多 chunk、group addi widening 六项测试。输入改用公开 PAT_ALL 与 VMI return，移除手工 legacy unpack；RUN 均经过 layout assignment、lowering 和 verify-each。单块检查源/mask/live-mask 到 vcadd 的 SSA；多块检查不同 mask 的分块归约与 lane-zero 合并、等价 PAT_ALL mask 的 source 合并，以及返回值和无 VMI 残留。i16 widening 用例检查每块 i32 部分和先合并再 bitcast 的实际边界；不据此推断最终低 16 位结果必然区分所有替代结合顺序。

父级命令：`<LLVM>/llvm-lit -v -j4 --filter='(vmi_layout_assignment_reduce_add[fi]|vmi_to_vpto_reduce_(addf|addi|maxf)_multichunk|vmi_to_vpto_group_reduce_addi_widen_combine)\.pto' <build>/test/lit`，退出 0，6/6 PASS（0.86s）。日志 `.scratch/migration-current-regressions/reduction-parent-review.log`。仅更新测试，无产品改动；该结果是端到端 IR 接线验证，不代表全部 reduction 合法域或设备数值验收。

## Block-store 完整用例复验

N=1/bd2 与 N=8/bd4 的 f32 有效元素都位于首个32B块。`arity_contract.data_windows` 与 `mask_windows` 对两种 layout 和 contiguous 返回完全相同的 `(logical, physical)` 坐标；实测 lowering 转换为 identity，使用 PAT_VL1/PAT_VL8 的 vsts，masked-store 再与输入 mask 求交。旧测试强制 vsstb 不符合平等候选选择。更新小N assignment的ensure→store SSA及实际vsts/predicate检查；大N直接vsstb/stream检查保留。

`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_block_store_default.pto' <build>/test/lit` 退出0，1/1 PASS（59.42s）；包含默认/strict assignment→lowering、LLVM发射与2688规则/6150变异的独立checker。日志 `.scratch/migration-current-regressions/block-store-full-current.log`。坐标检查首次误传整数32给mask_windows导致KeyError，改用API要求的`b32`后两组data/mask identity检查通过。未改产品行为，不声称设备执行验证。46项失败复验中该项先于测试修改已执行失败，因此该批结果不能算入本次单项修复。

## Memref x2 默认路径验收与最新失败批次

46项旧失败复验结束：17 PASS/29 FAIL（382.03s），结果 `.scratch/migration-current-regressions/remaining-after-oracles-reductions.json`；block-store 在该批先失败、随后单独修正并通过，不将两个时间点混为冻结全量结果。

`vmi_vmipat_memory_wave_x2_memref.pto` 仍要求默认CLI报旧legacy memref错误；实际默认命令已退出0。将其改为默认/strict共用正向检查：memref→pointer ABI、zero offset、vldsx2 low/high→vstsx2对应位置和PAT_ALL mask，禁止VMI及unrealized残留。`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_memory_wave_x2_memref.pto' <build>/test/lit` 1/1 PASS（0.63s）。日志为同目录`x2-memref-current.log`，实际默认IR为`x2-memref-default.mlir`。仅修正旧失败预期，不改变产品；不等于设备数值验证。

## Float-cast LLVM 集成检查

实际kernel的bf16→f32在assignment→lowering阶段已选择zero-low-half vintlv+bitcast（不是LLVM发射遗漏vcvt）。原LLVM检查只按顺序搜索intrinsic名字，既可能匹配无调用的声明，也强制了另一种候选。改为六个kernel各自的函数label和call检查；bf16路径跟踪zero→vintlv→extractvalue→bitcast→store。独立函数参数测试的EVEN/ODD vcvt检查保留，两种上下文分别验证。

`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_float_cast_completion_default.pto' <build>/test/lit` 退出0，1/1 PASS（1.54s）。日志 `.scratch/migration-current-regressions/float-cast-current.log`，LLVM输出`cast-current.ll`。未改产品pattern，不声称特殊浮点值的设备数值验收。Interleave的LLVM存储合并差异尚待处理。

## 当前接线

- `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals9.cpp:60` 只注册结构转换和 VMIPAT；不能据此断言全部合法输入已覆盖。
- `lib/PTO/Transforms/VMI/VMILayoutSupport.cpp:149` 从 root catalog 查询布局候选；完整逐函数权威性审核仍待完成。
- `lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp:795` 按 relation.patternId 查询物理图并计价；全域成本一致性仍待验收。
- `lib/PTO/IR/VMI/VMI.cpp:104` 引入生成的物理类型展开；保留 getVMIPhysicalArity 名称不意味着手写展开仍在。
- 当前构建 catalog 为 VMIPAT04，573753 条记录、100 个 root。按二进制 header 和每条记录 opName 字段独立统计。注册数不是合法域覆盖率。

## 当前回归

主任务在 `ninja -C <build-recon> pto-test-opt PTOASPythonPackage -j16` 成功后启动：

```sh
PTOAS_LIT_OUTPUT_ROOT="$PWD/.scratch/migration-current-regressions/lit" \
PTOAS_LIT_RUN_ID=migration-current-20261118 \
<LLVM>/bin/llvm-lit -v -j 4 --timeout=1800 --filter=vmi_new/ \
  '--filter-out=\.shard-' \
  --output="$PWD/.scratch/migration-current-regressions/results.json" \
  <build-recon>/test/lit
```

发现 885 项非分片测试；运行句柄 54213。二进制/catalog SHA256 及源码提交保存在
`.scratch/migration-current-regressions/snapshot.json`；日志同目录 `lit.log`。
960 项分片另需按 manifest 独立聚合，不能算作本次 885 项已覆盖。

审计子任务意外启动的 1845 项重复批次已由主任务停止，未完成且不作验收证据；
其旧日志 `.scratch/migration-current-audit/lit.log` 仅作排障记录。
主任务保留独立输出目录的 885 项批次，避免重复消耗。超时上限为每项 1800 秒。
现有测试即使全部通过，也须核对它们是否覆盖全部合法布局及 assignment → lowering。
custom constant 不扩展，vgatherb 不支持；解析缓存优化暂缓。

## 当前注册 root 清单

### 本轮验收边界与失败处理

- 885 项回归已结束：780 PASS、105 FAIL，耗时 3193.37 秒，进程退出 1；数量已从 `results.json` 核对。960 分片未包含，不能引用本轮为全绿或全域验收证据。
- `vmi_layout_assignment_call_argument_boundary.pto` 的 assignment → lowering（含 `-verify-each`）独立运行退出 0；原测试首先失败在禁止内部 `ensure_mask_layout` 的断言。输出保存为 `.scratch/migration-current-regressions/call-boundary.lower.mlir`。这只证明 IR 合法与转换可执行，不证明数值等价。
- `vmi_layout_assignment_create_group_mask_s32_dynamic.pto` 的 unified-to-legacy → mask assignment → layout assignment → rematerialize → lowering（含 `-verify-each`）独立运行退出 0；输出为同目录 `dynamic-mask.lower.mlir`。原测试要求特定布局与候选 ID，须先核对语义和成本再修改断言。
- `test/lit/vmi_new/Inputs/check_vmipat_reductions.py` 文件说明及 `verify_concrete_rules` 明确采用选中候选的生成图与桥接组合进行精确图对账。该检查证明 lowering 与生成图一致，不能独立证明生成图实现了 reduction 数值语义。完整验收仍需独立语义证据。
- 15 份 manifest 均通过 `matrix_shard.load_manifest` 和重算 domain fingerprint 的内部一致性检查；这不证明 manifest 与当前 catalog 合法域相等，也不代表 960 个分片已运行。
- 修复顺序：保留当前批次源码/工具快照；分类编译失败、语义错误、成本选择变化及过时结构断言；对实际缺陷修复 pattern/framework，对结构断言补足合同证据后更新；随后重新验证受影响家族。不得通过机械更新 CHECK 消除失败。

### 后续失败复现（同一二进制，未改产品与测试源码）

- 将 `vmi_to_vpto_compress_store.pto` 和 `vmi_to_vpto_compress_store_multichunk_invalid.pto` 的 store 包在 `pto.vecscope` 内，保存至 `.scratch/migration-current-regressions/*.scoped.pto`；分别执行 `<build-recon>/tools/pto-test-opt/pto-test-opt <scoped.pto> -vmi-to-vpto -verify-each`，两次退出 0。输出为同目录 `compress-single.mlir`、`compress-multi.mlir`。多 chunk 图只有一次初始 `sprclr "AR"`，两次 `vsqz`/`vstur` 按 SSA align 链串接，最后一次 `vstar`；旧“多 chunk 不支持”断言失效。此实验只证明合法作用域下的 IR 转换，不是独立数值验证。AR 合同见 `patterns/indexed_memory.py::_reset_ar`，不能为迁就旧输入删掉复位。
- `vmi_vmipat_cast_completion_registry.pto` 第一条 RUN 执行无工具参数的 `test_cast_lowered_dataflow.py`，导入 `check_vmipat_cast_completion.py:51` 时立即读取 `REGISTERED_IDS`，触发 `registration_test_support.production_rules`，因没有 ODS 路径抛出 `SkipTest` 并退出失败。该单测仅检查 SSA parser fixtures，不需要注册 catalog；待将注册查询延后到真正使用的集成检查，不能把这个失败当成 cast lowering 错误。
- 历史排查曾将 load/store/masked-store 的旧吸收断言失败归为“待恢复 layout fold”；该方向已撤销，不能继续据此实施。`402fd0cf8` 已删除独立 LayoutFold pass、注册、构建及默认 pipeline 接线。内存实现由 VMIPAT 候选平等参与 solver 选择；显式 ensure 可合法保留并由 VMIPAT lowering。仅精确 A→B→A 的普通 op fold 保留，见本文后续删除记录。

### 本轮新增核对

- reduction 当前 Python 注册、提交 manifest、构建二进制 catalog 的 ID 集合逐项相等，均为 106695 个唯一 ID；fingerprint 为 `31527556b7e3af4c0afd7e3dc9f5b9c83ff5b13afbe045baf255def6d1d4a0a5`。结果存于 `.scratch/migration-current-regressions/reduction-domain-current.json`。这只证明三个 ID 域一致，不证明数值语义，也不代表分片执行完成。
- `lit.cfg.py` 未设置 `VMIPAT_TEST_ODS_JSON`，无工具参数的注册检查无法从 argv 推导构建目录。执行 `VMIPAT_TEST_ODS_JSON=<build-recon>/vmipat/PTOOps.json python3 test/lit/vmi_new/Inputs/check_vmipat_group_store_domain.py` 退出 0：exact=22272、packed=8352、optimized=3472、rules=34096，`domain=independent default_ids=complete`。输出为 `.scratch/migration-current-regressions/group-store-domain-env.log`；待由 lit 的 `config.ptoir_obj_root` 设置路径，避免测试依赖外部手工环境。
- 回归尚在运行时发现 HEAD 新增 `31213f1f1`，修改了 `vmi_to_vpto_group_store_slots1_1pt.pto` 和迁移计划。产品源码/二进制未因此改动，但不能再把本批称为完全冻结的测试源码快照。该项需单独按提交前后版本复验，提交来源和执行时序正在核对。

### 注册数量（仅接线证据）

本轮追加验证：cast checker 的 scratch 副本将 `REGISTERED_IDS` 的模块级导入改为模块引用、在两处实际查询时读取属性；执行 `PYTHONPATH="$PWD/test/lit/vmi_new/Inputs:$PWD/tools/vmipat-gen" python3 .scratch/migration-current-regressions/cast-import-fix/test_cast_lowered_dataflow.py` 退出 0，输出 `lowered-dataflow probe: 3 accepted shapes, 5 rejected shapes`。待应用补丁为同目录 `cast-import-fix.patch`，正式源码未改，集成注册检查仍待重跑。

`vmi_to_vpto_ensure_layout_dense_composed.pto` 在原命令的 unified-to-legacy 后加入 `-vmi-layout-assignment`，末尾加入 `-verify-each`，完整转换退出 0（`dense-composed-assigned.mlir`）。`memory_basic.py:2092` 的直接 lane-stride store 有 `aligned32` 条件，原输入没有对应证明；assignment 能插入到 stream-store 布局的转换。此结果不证明直接布局候选全覆盖，也不证明 lane 数值等价；旧 CHECK 的特定 vintlv/vzunpack 图仍须独立更新与验证。

| Root | 候选数 |
|---|---:|
| `pto.vmi.active_prefix_index` | 339 |
| `pto.vmi.andi` | 2034 |
| `pto.vmi.bitcast` | 28841 |
| `pto.vmi.broadcast` | 28476 |
| `pto.vmi.channel_merge` | 725 |
| `pto.vmi.channel_split` | 725 |
| `pto.vmi.cmpf` | 4068 |
| `pto.vmi.cmpi` | 10170 |
| `pto.vmi.compress` | 2825 |
| `pto.vmi.compress_store` | 2825 |
| `pto.vmi.constant` | 4068 |
| `pto.vmi.constant_mask` | 339 |
| `pto.vmi.create_group_mask` | 996 |
| `pto.vmi.create_mask` | 16362 |
| `pto.vmi.deinterleave_load` | 417 |
| `pto.vmi.ensure_layout` | 53121 |
| `pto.vmi.ensure_mask_granularity` | 17667 |
| `pto.vmi.ensure_mask_layout` | 5889 |
| `pto.vmi.expand_load` | 5760 |
| `pto.vmi.extf` | 462 |
| `pto.vmi.extsi` | 112 |
| `pto.vmi.extui` | 448 |
| `pto.vmi.fptosi` | 3516 |
| `pto.vmi.fptoui` | 624 |
| `pto.vmi.gather` | 3616 |
| `pto.vmi.group_broadcast` | 54450 |
| `pto.vmi.group_broadcast_load` | 18062 |
| `pto.vmi.group_iota` | 4374 |
| `pto.vmi.group_load` | 23924 |
| `pto.vmi.group_reduce_addf` | 4372 |
| `pto.vmi.group_reduce_addi` | 13107 |
| `pto.vmi.group_reduce_maxf` | 4372 |
| `pto.vmi.group_reduce_maxi` | 13116 |
| `pto.vmi.group_reduce_minf` | 4372 |
| `pto.vmi.group_reduce_mini` | 13116 |
| `pto.vmi.group_slot_load` | 1728 |
| `pto.vmi.group_store` | 34096 |
| `pto.vmi.interleave_store` | 417 |
| `pto.vmi.iota` | 5670 |
| `pto.vmi.load` | 7958 |
| `pto.vmi.mask_and` | 339 |
| `pto.vmi.mask_not` | 339 |
| `pto.vmi.mask_or` | 339 |
| `pto.vmi.mask_xor` | 339 |
| `pto.vmi.masked_load` | 8100 |
| `pto.vmi.masked_store` | 8730 |
| `pto.vmi.not` | 2034 |
| `pto.vmi.ori` | 2034 |
| `pto.vmi.reduce_addf` | 4520 |
| `pto.vmi.reduce_addi` | 13560 |
| `pto.vmi.reduce_maxf` | 4520 |
| `pto.vmi.reduce_maxi` | 13560 |
| `pto.vmi.reduce_minf` | 4520 |
| `pto.vmi.reduce_mini` | 13560 |
| `pto.vmi.scatter` | 6780 |
| `pto.vmi.select` | 1356 |
| `pto.vmi.sitofp` | 142 |
| `pto.vmi.store` | 7666 |
| `pto.vmi.stride_load` | 5760 |
| `pto.vmi.stride_store` | 6278 |
| `pto.vmi.truncf` | 8418 |
| `pto.vmi.trunci` | 1124 |
| `pto.vmi.vabs` | 1356 |
| `pto.vmi.vadd` | 2712 |
| `pto.vmi.vaddc` | 339 |
| `pto.vmi.vaddcs` | 339 |
| `pto.vmi.vadds` | 1356 |
| `pto.vmi.vaxpy` | 226 |
| `pto.vmi.vchist` | 112 |
| `pto.vmi.vdhist` | 112 |
| `pto.vmi.vdintlv` | 354 |
| `pto.vmi.vdiv` | 2034 |
| `pto.vmi.vexp` | 452 |
| `pto.vmi.vexpdif` | 41 |
| `pto.vmi.vintlv` | 354 |
| `pto.vmi.vln` | 452 |
| `pto.vmi.vlrelu` | 226 |
| `pto.vmi.vmax` | 2712 |
| `pto.vmi.vmaxs` | 1356 |
| `pto.vmi.vmin` | 2712 |
| `pto.vmi.vmins` | 1356 |
| `pto.vmi.vmul` | 2034 |
| `pto.vmi.vmula` | 2034 |
| `pto.vmi.vmull` | 18 |
| `pto.vmi.vmuls` | 904 |
| `pto.vmi.vneg` | 2486 |
| `pto.vmi.vprelu` | 226 |
| `pto.vmi.vrelu` | 678 |
| `pto.vmi.vselr` | 3381 |
| `pto.vmi.vshl` | 2034 |
| `pto.vmi.vshls` | 1017 |
| `pto.vmi.vshr` | 2034 |
| `pto.vmi.vshrs` | 1017 |
| `pto.vmi.vsqrt` | 452 |
| `pto.vmi.vsub` | 2712 |
| `pto.vmi.vsubc` | 339 |
| `pto.vmi.vsubcs` | 339 |
| `pto.vmi.vunzip` | 9918 |
| `pto.vmi.vzip` | 9918 |
| `pto.vmi.xori` | 2034 |

## 第一批回归修复验证

- lit 配置现在从 `config.ptoir_obj_root` 提供 ODS JSON；cast fixture 导入延后查询生产注册表。两项 compress_store 测试增加 vecscope、layout assignment 和 verify-each；多 chunk 由过时拒绝测试改为检查两次 squeeze/store 的 SSA align 串接、一次初始 AR 清零与最终 flush。保留逻辑地址和每段 value/mask 对应关系。
- 精确 filter `vmi_vmipat_(cast_completion_registry|group_store_domain)|vmi_to_vpto_compress_store`：3 PASS、1 FAIL。group_store_domain 和两项 compress_store 通过；cast 的 3 个接受/5 个拒绝 fixture 通过，但后续集成阶段暴露调用已删除的 `gen.registered_completion_pattern_ids`，仍须修复，不算该项通过。日志 `.scratch/migration-current-regressions/fixes-lit.log`。
- 合规脚本 `check_changed_code.py --repo . --base HEAD` 被既有未跟踪 `.scratch/native16-pinned` 中指向 LLVM 仓库的符号链接阻止；不能声称该检查通过。`git diff --check` 通过。源码范围仅测试配置/检查器与回归输入，无产品 ABI 或 CLI 改动。

## group_store 回归预期审核

- 接入 compact_small 和 lane_stride 两份测试修正：前者去掉同类型恒等 bitcast 预期，直接检查 vpack 结果写入；后者检查 assignment 的 ls2→ls1 ensure_layout，以及 lowering 的 ui16 carrier→LOWER vpack→PAT_VL8 NORM_B8 写入，保留禁止多余 store 的检查。不修改产品实现。
- 精确 filter `vmi_to_vpto_group_store_(compact_small|lane_stride|slots1_1pt)|vmi_to_vpto_compress_store`，5/5 PASS（2.75s）。日志 `.scratch/migration-current-regressions/group-store-fixes-lit.log`。这证明这五项当前回归通过，不代表全域或数值验证完成。
- layout-fold 草案仍未接入：相同 read_envelope 文本在布局变化后是否保证相同实际访存范围尚未证明，不能用文本相等替代安全证据。

## Cast 检查器恢复与旧拒绝用例修正

- 删除对已移除 `registered_completion_pattern_ids` 的调用；测试通过现有 Registry 和 ODSOps 注册 completion 子集，分别断言 7710/48/35 条且 ID 唯一。产品生成器未增加兼容接口。
- `vmi_vmipat_cast_completion_registry` 精确 lit 通过（99.16s）：含 7793 条 physical graph 验证、8 个未分配布局 root 和 5 个显式布局代表项 assignment→lowering，以及既有数据流/lane oracle 检查。仍非完整 cast 合法域的独立数值证明。日志 `.scratch/migration-current-regressions/cast-checker-fix-lit.log`。
- N=1 extf 原用例期待 residual failure，但当前 lowering 成功；改名 `vmi_vmipat_extf_n1.pto` 并检查输入→PAT_ALL/EVEN vcvt→返回的完整 SSA。fragment_storage 的八个 Python 测试已通过，修正 lit 仍期待四项的过时计数。

## Nested ensure 生命周期修复

- `VMILayoutFold.cpp` 原实现将共用 inner ensure 多次放入待删除列表，可能访问已删除操作。改为不修改 IR 的 walk 找一对逆向转换，退出 walk 后替换/删除，再重新查找；仍有其他用户的 inner 保留。每轮删除 outer，循环严格减少操作数。
- 新增 `vmi_layout_fold_shared_inverse.pto`：两条共享 inverse 返回同一输入、inner 仍被直接返回时保留两种情况；`pto-test-opt -vmi-layout-fold -verify-each` 经 lit 通过。完整访存 fold 草案尚未接入。
- `cmake --build <build-recon> --target pto-test-opt -j4` 成功。首次同时指定 ptoas 失败：当前配置不存在该 target，未据此声称 CLI 构建完成。日志 `fold-lifetime-build.log`。
- 合规 checker 的库函数对 tracked diff 及新增 lit 文件作 scoped 检查，3 个受支持源码文件仅报 G.FMT.11-CPP：多行 if 在 VMILayoutFold.cpp:53 已有完整大括号，属 regex 误报。未遍历既有 scratch 符号链接，不等同于完整仓库检查。

## Histogram assignment→lowering 回归修正

- 九项 vchist/vdhist 测试原先直接 unpack 为物理类型，跳过 assignment。直接加 assignment 暴露 unpack 无布局关系；将函数边界改为逻辑 VMI 返回值，移除显式 unpack，让 OneToN 展开结果，并加入 verify-each。保留 bin 0/1、acc/source/mask→结果 SSA 与 mixed-result bitcast 检查，常量预期由 arith.constant 更新为生成图实际使用的 pto.constant。
- 内核链检查保留 0/256 输入地址、44-lane tail 和累计 SSA；新候选用 vdintlv 分离偶奇 lane，再由 INTLV_B16 双源 store 恢复原顺序。检查两个返回值各自通过 bitcast/低高分离进入相应 store operand，检查零偏移和全有效 b16 store mask。
- 精确 `vmi_to_vpto_v[cd]hist` 9/9 PASS（0.30s）；`vmi_vmipat_histogram_runtime_chains` 1/1 PASS（13.75s，四条默认/限定 root RUN）。日志 `histogram-fixes.log`、`histogram-chains-fix.log`。这是 IR 链验证，未执行 simulator。

## 删除旧 memory 空壳

- rg 检查唯一剩余 kMemoryAccessAlignmentBytes 仅定义无使用，删除 VMIToVPTOMemoryInternals.cpp、VMIToVPTO.cpp include 和 CMake textual-unit 列表项。未改变生成图或内存合同。
- pto-test-opt 构建 exit 0；精确 compress_store/shared_inverse/histogram_runtime_chains 4/4 PASS（14.12s），日志 dead-memory-build.log、dead-memory-lit.log。scoped lib diff 合规检查两文件零 findings；git diff --check 通过。

## Signed SAT narrowing regression (2026-11-18)

- Updated `vmi_vmipat_integer_narrowing_signed_sat.pto` after inspecting actual assignment and physical SSA. Loads now carry generated candidate IDs. The singleton selects contiguous/ls4 narrowing between boundary ensures; lane zero is unchanged and the final `PAT_VL1`/`1PT_B8` store writes only that element. The arithmetic mask is `PAT_ALL`, which does not expand the memory write footprint.
- Preserved signed clamp limits 127/-128, clamp→bitcast→store SSA, multichunk store counts, and prohibitions on unsigned narrowing. No production behavior changed.
- Command: `<LLVM>/bin/llvm-lit -v <build-recon>/test/lit --filter vmi_vmipat_integer_narrowing_signed_sat`; **1/1 PASS, 1.37s**, including layout assignment, VPTO lowering and LLVM emission. Log: `.scratch/migration-current-regressions/sat-fix.log`. This is compiler IR validation, not device numerical execution; full-suite status is still the recorded baseline.

## Interleave layout conversion regression (2026-11-18)

- Three `vmi_to_vpto_ensure_layout_{vdintlv,vintlv,deint4}.pto` tests now run layout assignment before lowering with `verify-each`, returning logical VMI values through function boundary conversion instead of explicit unpack.
- The generated graphs use bit-preserving f32↔i32 views around interleave instructions. Checks retain the original c↔d2 and c↔d4 connection trees and now also check every d2→d4 input pair and output ordering, rather than only counting two vdintlv operations. No product changes.
- `<LLVM>/bin/llvm-lit -v <build-recon>/test/lit --filter 'vmi_to_vpto_ensure_layout_(vdintlv|vintlv|deint4)'`: **3/3 PASS, 0.67s**; log `.scratch/migration-current-regressions/interleave-fix.log`. IR dataflow verification only; not a full-domain numerical proof.

## Layout fold integration in progress (2026-11-18)

- Integrated the scratch catalog-based load/store fold into `VMILayoutFold.cpp` for real build/behavior validation; not yet accepted or committed. It queries exact generated candidates and prices the neighborhood using `evaluateVMILayoutPlanCost`, retaining shared ensures in both before/after costs. Existing inverse-pair lifetime fix is preserved.
- Initial `cmake --build <build-recon> --target pto-test-opt -j4` passed. `<LLVM>/bin/llvm-lit -v <build-recon>/test/lit --filter 'vmi_layout_fold_'`: 3/5 PASS, 2 FAIL (3.38s). Load/all-ensure, mixed-use and inverse tests pass. Masked-store and deint4 FOLD checks pass; their LOWER checks fail on integer views, mask intersections and fused store forms. These require semantic review before changing expectations.
- Remaining acceptance: shared helper retention, stale selection diagnostics, read-envelope policy preservation, cost-increasing alternatives, precise store addresses/masks/data order, scoped compliance. No claim that this integration is complete. Logs: `.scratch/migration-current-regressions/fold-integration-{build,lit}.log`.
- Attempted parallel cast/memory review did not run: agent responses only requested a task despite supplied instructions. No agent edits or validation evidence exist for those batches; parent must complete them or retry delegation successfully.

### Fold integration follow-up

- Latest source rebuilt successfully. Existing five fold tests now pass (3.27s): updated masked/deint4 checks trace integer views, paired data/mask interleave trees, all-active intersections, and each write's SSA offset. Unmasked d4 uses two fused INTLV_B32 stores at element offsets 0/128; masked d4 uses four stores at 0/64/128/192. This verifies intended linear element ordering rather than preserving the former instruction count.
- Added `vmi_layout_fold_shared_store.pto`: store bypasses its ensure but the return still uses the retained ensure; lowering verifies. Added `vmi_layout_fold_stale_selection.pto`: a nonexistent selected implementation reports an error instead of silently choosing another. Both pass (0.88s), log `fold-boundaries-lit.log`.
- Acceptance remains open for read-envelope policy cases, cost-increase rejection, compliance and broader regression. All fold integration changes remain uncommitted until these gates are resolved.

### Fold read-policy and scoped compliance evidence

- `vmi_layout_fold_read_policy.pto` passed all three RUN lines (0.61s): unknown pointer-envelope load folds to a generated d2 candidate, lowers under `load-safety=policy`, and is still rejected under `load-safety=error`. This covers preserving an Unknown obligation; changed-envelope and Disproven cases remain separate pending gates.
- Scoped compliance library scan ran `scan_changed_lines(parse_diff(git diff))` and `scan_file_constraints` for changed files plus the three new lit files. Seven G.FMT.11-CPP findings at VMILayoutFold.cpp lines 51/65/90/122/200/227/270 were inspected: every conditional has braces. These are regex false positives on nested/multiline conditions, not unbraced bodies. No suppression added. This is not a full static analyzer or complexity gate result.
- Reviewed `PlanGraphBuilder::build`: relation insertion order does not require producer-before-consumer ordering because buildOp resolves the graph. Actual cost-increase rejection is still to be exercised, not inferred from this inspection.

### Reviewed memory regressions and fold follow-up (2026-11-18)

- Memory subtask now completed and parent reviewed the three test diffs. Lane-stride load keeps its unaligned rejection and checks the generated aligned32 constraint. Stride-store now checks the existing element-aligned scatter candidate: block b writes active lanes i at dst + off + 8*b*stride + (i-8*b), intersected with the original predicate. Renamed the positive test to `vmi_vmipat_stride_store_unaligned_scatter.pto`. No product contract was broadened.
- Dense composed conversion now includes assignment and verifies two 128-element f16 streams / one 256-element f8 stream, pointer/alignment threading and flush. These are compiler IR checks, not numerical execution.
- Parent expanded regression: fold, ensure-layout and the two alignment tests **16/16 PASS, 1.65s** before the positive-test rename; `.scratch/migration-current-regressions/fold-expanded-lit.log`. Includes the newly recorded Disproven-read case: logical indices fit but rounded physical read exceeds the static memref, so folding does not hide the error.
- Fold source header now records catalog ownership and read-policy responsibility. Include cleanup initially failed because generated pass registration needs dialect headers and conversion lookup needs VMILayoutSupport.h; restored those direct dependencies and rebuilt. Cost-negative and changed-Unknown-envelope acceptance gates remain open.

- Reviewed memory regression changes committed locally as `41e69dc11` (no push). Rebuilt fold source successfully; expanded focused suite **17/17 PASS, 1.63s** after adding the cost rejection test (`fold-reviewed-lit.log`).
- `vmi_layout_fold_cost_increase.pto` demonstrates a supported d2 f32 N=64 direct store that lowers via init_align/vstus/vstas; fold instead keeps ensure→ordinary vsts. Checks both standalone fold and assigned fold, plus fold→lowering and assignment→fold→lowering. Final four-RUN test **1/1 PASS, 2.58s** (`fold-cost-final-lit.log`). This is a real eligible alternative rather than an absent-candidate rejection; exact numeric cost dimensions are not asserted by this lit.
- Re-ran scoped changed-line compliance after formatting: eight brace warnings at lines 51/64/87/118/194/221/263/301 are multiline/nested-condition regex false positives; inspected bodies are braced. Full complexity/static-analysis acceptance is still pending, as is changed-Unknown-envelope rejection coverage. Fold integration remains uncommitted; full migration remains incomplete.

### Fold final review and group-store repair (2026-11-18)

- Parent reran `<LLVM>/bin/llvm-lit -v -j4 <build-recon>/test/lit --filter 'vmi_layout_fold_|vmi_layout_gate_group_store_support_invalid|vmi_to_vpto_ensure_layout_dense_composed'`: **13/13 PASS, 2.08s**; log `.scratch/migration-current-regressions/fold-final-review.log`. This is a focused batch, not an updated full-suite result.
- New `vmi_layout_fold_read_contract.pto` preserves a contiguous N=2 f32 load plus conversion: the original Unknown envelope is 32 bytes and the d2 alternative is 512 bytes. Policy lowering succeeds with a remark; strict lowering rejects. Existing equal-envelope, Disproven, cost-increase, stale-ID and shared-helper tests remain covered.
- Reviewed group-store group-count independence test now checks assignment's dense-alias conversion and all four row streams: source starts 0/2/4/6, two stored elements each, destinations `off + row * stride`, and each stream's alignment/flush SSA. No pattern or semantic contract changed.
- Installed lizard 1.26.1 only under `.scratch/review-tools`; `PYTHONPATH=.scratch/review-tools python3 -m lizard lib/PTO/Transforms/VMI/VMILayoutFold.cpp` reports 279 NLOC, average function NLOC 31.8 and CCN 9.9; selectGraph CCN=16 and preferFold CCN=19. These exceed changed-code targets. Fold is therefore **not ready to commit** despite passing focused tests; cohesive simplification and independent safety review remain required. No full static-analyzer compliance claim.

### Historical-failure rerun (2026-11-18)

- Re-ran the 102 still-existing files from the original 105 failures, with current `pto-test-opt`, `llvm-lit -v -j4 --timeout=1800`, an exact filename filter and JSON output. Result: **28 PASS / 74 FAIL, 216.79s**, exit 1. Evidence: `.scratch/migration-current-regressions/failed-recheck.{json,log}`. Three old filenames no longer exist. This batch does not include formerly passing tests or shards; it is not a new all-suite pass count.
- Independent static fold review reported no concrete lifetime/selection/read-contract defect; it did identify a missed optimization: store folding considers data and mask bypass together and can miss a profitable supported subset. Static review is not numeric proof; complexity remediation remains open.
- Parent reviewed compact-small and lane-stride group-store assertions against actual SSA and the generated patterns, then reran both: **2/2 PASS, 1.28s** (`.scratch/group-store-test-repair/parent-final.log`). Checks now bind input packing, destination address, active count/mask and flush state; all RUNs verify IR and lowering excludes residual VMI. These files already passed before strengthening, so this is validation improvement, not two new failure fixes.

### Rebuilt fold and reviewed group-load batch (2026-11-18)

- Build handle 97877 completed with exit 0 after the eligibility-query simplification. Parent reran `llvm-lit -v -j4 <build-recon>/test/lit --filter 'vmi_layout_fold_|vmi_layout_assignment_group_load_s16_(compact_stride12|stride_store|unaligned_stride)'`: **14/14 PASS, 17.59s**, log `.scratch/migration-current-regressions/fold-recheck.log`.
- Reviewed the three group-load tests against `patterns/group_load_dense_layouts.py`: 8 rows of 16 f32 values, exact scalar reads at off + row*stride + column; stride 12 intentionally overlaps rows. Tests bind 128 reads, first/last addresses, d4 lane insertion, data/mask conversion and reduction-to-store SSA. No runtime numerical verification is claimed.
- Fold now shares eligibleGraphs between existing and replacement queries. Current lizard metrics are 272 NLOC, mean function length 27.4, mean CCN 8.6. Complexity gate remains open; passing this batch does not complete fold review or the full migration.

### Observable vmull consumer conflict (2026-11-18)

- `vmi_layout_assignment_vmull.pto` previously left both consumers unused; full lowering erased the entire second function body. The fixture now returns the reduction and both unzip outputs, so assignment and lowering must retain the conflict graph.
- Checked `patterns/multiply_wide.py` part-wise input/mask pairing and low-parts-before-high-parts result order. New SSA assertions follow both physical multiplies, high-part deinterleave, masked low-part reductions, predicate round trip, zero-filled unzip outputs and all five returned physical values. Both RUNs use verify-each and lowering rejects residual VMI.
- Parent `llvm-lit -v <build-recon>/test/lit --filter vmi_layout_assignment_vmull.pto`: **1/1 PASS, 3.09s**; `.scratch/migration-current-regressions/vmull-final.log`. This improves end-to-end compiler evidence, not simulator numerical coverage. Initial direct invocation used an incorrect build/bin path (exit 127); the actual executable is build-recon/tools/pto-test-opt/pto-test-opt.

### Integer-extension regression review (2026-11-18)

- Parent reviewed `integer_extension.py` unsigned physical views and `integer_extension_natural.py` half-unpack selection against the two updated tests. Signed si16->si32 now selects contiguous vsunpack; signless extui selects zero-unpack or explicitly unsigned vcvt, with separate layout adapters. Tests bind values through conversion to return and exclude signed widening in the zero-extension case.
- Original LLVM fixture exported vectors from the function, incompatible with current vecscope constraints. A separate load/extend/store fixture now runs assignment->VMIToVPTO->ptoas LLVM emission; original vector-return fixture remains for layout boundary assertions. LLVM checks are instruction acceptance evidence, not execution/numerical proof.
- Parent exact filter `vmi_vmipat_integer_extension_(signless_default|layout_assignment).pto` passed **2/2, 1.99s**, log `.scratch/migration-current-regressions/integer-extension-parent.log`; diff whitespace check passed. Scope is tests only.
- Prior followups to completed agents sometimes returned their previous result without executing new work. Created new `s32_memory_regressions` and `fold_simplification` agents with explicit file ownership; do not count their work until actual diffs and evidence are reviewed.

### Exponent-difference chain (2026-11-18)

- Reviewed exp_difference.py same-width zipped part graph and reductions.py reassociated partial combine. Updated obsolete group-result slots=1 expectation to the selected no-slots layout; bound two vexpdif input/mask triples, both masked reductions, lane-zero combine and returned SSA. Both RUNs verify IR; lowering globally excludes VMI and unexpected vldsx2.
- Parent exact vmi_layout_assignment_vexpdif.pto lit: **1/1 PASS, 4.61s**, `.scratch/migration-current-regressions/vexpdif-final.log`; diff check clean. No production change or numerical execution claim.
- New s32_memory_regressions and fold_simplification agents both terminated asking for a task without executing the supplied task. No edits/evidence from either; their assigned work remains open and must not be counted as active progress.

### Sub-block memory batch (2026-11-18)

- Parent reproduced all five s32/group block batch failures: 5/5 FAIL, 19.57s, `.scratch/migration-current-regressions/s32-baseline.log`. Four remain to repair.
- Sub-block ui8 N64 g8 now selects gload_dense_ui8_deinterleaved4_g8_ptr_64, so the result has four physical parts. Reviewed exact scalar-load generation and d4 coordinate map: logical 60..63 = row7 columns4..7, located at lane15 in respective parts0..3.
- Updated test checks assignment relation, exactly64 BRC_B8 reads, first address and final four affine addresses, lane15 predicates and all four returned SSA values. Parent lit **1/1 PASS, 0.54s**, three RUNs, `.scratch/migration-current-regressions/sub-block-final.log`. No production change, no numerical simulator claim.

### s32 group-load store chains (2026-11-18)

- Reviewed stride40/stride34 N256 f32 g8 assignments: exact scalar d4 load, matching d4 mask, native vcgadd group reduction, compact-result adapter and eight-value stream store. Each row reads32 elements, so neither stride requires reading the row gap.
- Tests now bind mask deinterleave order (low-low, high-low, low-high, high-high), 256 reads, first/last addresses off and off+7*stride+31, final read merge, four reduction inputs, balanced sum and returned stream state/flush. verify-each and global no-residual-VMI checks cover full assignment->lowering.
- Parent two-test batch **2/2 PASS,32.73s**, six RUNs; `.scratch/migration-current-regressions/s32-store-final.log`. Diff check passed. Broadcast-reduce and block-granularity cases remain open; this is compiler dataflow evidence, not complete numeric execution.

### s32 broadcast/reduce chain (2026-11-18)

- Parent reviewed group_broadcast.py compact alias: slots=0 reads group lanes0..7 regardless of lane_stride spelling. Current assignment chooses d4 scalar load/reduction, compact alias adapter, contiguous broadcast, d4 adapter/multiply, second reduction and compact stream store. The old assertion incorrectly rejected unaligned-capable vstus/vstas as though they required block-load alignment.
- Test now binds full assignment chain and 256 scalar reads, first four vcgadd data/mask pairs, eight broadcast index/SSA pairs, reused data in four multiplies, second reductions and final sum/store/flush. Broadcast-to-multiply physical adapter details are observed in emitted IR, but not every adapter lane is independently asserted here; no full numerical claim.
- Parent exact lit **1/1 PASS,39.19s**, `.scratch/migration-current-regressions/s32-broadcast-final.log`. No product changes. Block-granularity remains the final open case of this five-test batch.

### Block-granularity current graph inspection (2026-11-18)

- Parent ran assignment->lowering->verify-each for all three functions in vmi_stride_group_load_block_granularity.pto; process16586 finished exit0. Saved `.scratch/migration-current-regressions/block-granularity.mlir`. This does not mean its stale FileCheck passes.
- Actual scalar read counts are64/128/256. N64 reconstructs contiguous data from four d4 parts and uses one vcgadd; N128 reconstructs d2 and uses two vcgadd plus vadd; N256 uses four vcgadd plus balanced vadd. All write8 results through vstus/vstas. Old assertions requiring8 vcadd and7 vdup for each function no longer describe the selected graphs. Replacement assertions remain pending.
- Refreshed plan's current progress section to distinguish historical open group_store entries from reviewed commits, and to retain full-domain, numerical, helper-audit and fold-complexity gates.

### Block-granularity regression completed (2026-11-18)

- Reviewed all three assignment→lowering graphs: N64 d4→contiguous with one vcgadd, N128 d4→d2 with two vcgadd and sum, N256 d4 with four vcgadd and balanced sum. Checks bind first/last addresses, exact64/128/256 reads, data/mask reduction SSA and eight-result stream store/flush.
- Command: `<LLVM>/bin/llvm-lit -v <build>/test/lit --filter '^PTOIR :: vmi_new/vmi_stride_group_load_block_granularity.pto$'`. Latest saved result `.scratch/migration-current-regressions/block-final.log`: **1/1 PASS,59.49s**. Initial copied constant24 assertion was corrected to32 before the final run; `git diff --check` passes.
- This closes the five-file s32/block repair batch with individually verified results; no new full-suite count or numerical-execution claim. VMILayoutFold remains uncommitted and its complexity gate remains open.

### Fold pricing separation and next-family reproduction (2026-11-18)

- Extracted complete-neighborhood candidate ranking into `cheapestNeighborhood` with an explicit pattern/cost result; read eligibility and shared-helper pricing remain unchanged. Native command `cmake --build <build> --target pto-test-opt -j 8` succeeded (log `fold-simplify-build.log`).
- `<LLVM>/bin/llvm-lit -v -j 3 <build>/test/lit --filter 'vmi_layout_fold'`: **11/11 PASS,2.22s**, `fold-simplify-test.log`. Lizard mean CCN improves8.6→7.9, still above target5; production changes remain uncommitted pending cohesive simplification. Diff check passes. Compliance checker again fails on pre-existing escaping scratch symlink `native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py`; no full compliance claim.
- Reproduced group-reduce s16_store/s32_store/half_block/slots8/slots8_store via lit filter `vmi_layout_assignment_group_reduce_(s16_store|s32_store|half_block|slots8)`: **0/5 PASS,3.58s**, `group-reduce-current.log`. Failures currently surface in assignment FileCheck; lowering semantics still require review, not presumed correct.
- Fresh reduce subtask again returned a request for instructions without performing edits; parent ran this reproduction. Control-flow subtask dispatched separately; no result counted until verified.

### Group-reduce assignment and physical dataflow batch (2026-11-18)

- Five previously failing fixtures now inspect the selected graphs rather than obsolete slots/operation-count assumptions. f32 N64 uses one native vcgadd; N128/N256 deinterleave data and masks together into2/4 parts, reduce each, combine under PAT_VL8, then alias compact group results to the stream-store layout. Checks bind every split result, corresponding predicate, balanced sum and store state/flush. The return-only N64 fixture now also runs assignment→lowering.
- f16 N64 half-block selects eight separate group parts, not a padded VLane reduction. Checks bind ppack, all eight [8*g,8*(g+1)) mask intervals, masked vcadd inputs and ordered eight-value return. No product or pattern behavior changed.
- Commands: `<LLVM>/bin/llvm-lit -v -j 3 <build>/test/lit --filter 'vmi_layout_assignment_group_reduce_(s16_store|s32_store|slots8)'`: **4/4 PASS,2.50s**; same command filtered to `vmi_layout_assignment_group_reduce_half_block`: **1/1 PASS,7.23s**. Logs `group-reduce-f32-final.log`/`group-reduce-half-final.log`; all RUN pipelines use verify-each and lowering rejects residual VMI/unrealized casts. `git diff --check` passes.
- Additional logical-model evidence: `python3 tools/vmipat-gen/test_reductions_semantics.py ReductionSemanticsTest.test_native_vcgadd_candidates_match_logical_groups`: **1 PASS,4.204s**, covering55 native candidates with active/empty masks. This uses the test's local schema model and does not prove target floating-point rounding or device execution; compiler SSA checks above use the actual native executable.
- Full-domain/shard/numerical and remaining-helper gates remain open. Control-flow agent edits are separate pending review, not included in this batch.

### Control-flow assignment and physical dataflow review (2026-11-18)

- Reviewed the agent edits to `group_slots_cf_join`, `group_slots_scf_for`, and `group_slots_fanout`; strengthened them before acceptance. The join now binds vldsx2 halves → vadd → vcgadd → branch yield. The loop binds stream-load state and both data halves through deinterleave and reduction to its carried value and store. Fanout binds original data/masks, both reductions, every group selection in the broadcast, its assembly/deinterleave, multiplication, and both stream stores/flushes.
- All pipelines use `-verify-each`; lowering FileCheck forbids residual VMI types/ops and unrealized casts throughout the output. The first independent run was 2/3 PASS because the new LOAD1 capture greedily included another result; restricted it to one SSA name and reran.
- Command: `PTOAS_LIT_OUTPUT_ROOT="$PWD/.scratch/migration-current-regressions/lit" PTOAS_LIT_RUN_ID=controlflow-review-fixed <LLVM>/bin/llvm-lit -v -j 3 --filter='vmi_layout_assignment_group_slots_(cf_join|fanout|scf_for)' <build>/test/lit`: **3/3 PASS, 38.62s**, `.scratch/controlflow-review-fixed.log`. Direct native IR inspection is recorded in `.scratch/controlflow-review-{cf_join,fanout,scf_for}.mlir`.
- This is compiler dataflow evidence, not device numeric validation. No product/pattern changes in this batch; full migration gates remain open. `git diff --check` passes. The changed-code scanner still aborts on the pre-existing escaping `.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py` symlink (`.scratch/controlflow-compliance.log`); no full compliance claim.

## Iota 当前全域复验（2026-11-18）

修复 `Inputs/check_vmipat_iota.py` 从框架直接导入 `AttrLiteral`，不恢复生成器的旧兼容导出。
`vmi_to_vpto_iota_group2.pto` 加强 mask/data/address 的 SSA 检查，覆盖 vci → 两条 vadds → vdintlv → INTLV_B32 vstsx2；后两步保持 contiguous lane 顺序。此测试不单独证明任意 mask 下所有输出的数值语义。

在工作树执行（OPT 为 build-recon/tools/pto-test-opt/pto-test-opt）：

```sh
python3 test/lit/vmi_new/Inputs/check_vmipat_iota.py "$OPT" --output-dir .scratch/migration-current-regressions/iota-full
python3 test/lit/vmi_new/Inputs/check_vmipat_iota.py "$OPT" --output-dir .scratch/migration-current-regressions/iota-default --default
python3 test/lit/vmi_new/Inputs/check_vmipat_iota.py "$OPT" --output-dir .scratch/migration-current-regressions/iota-unassigned --unassigned
```

三次进程均退出 0；日志同目录 `iota-full.log`、`iota-default.log`、`iota-unassigned.log`：
- strict/default 均 `registered=10044 missing=0 extra=0`、`IOTA_NEGATIVE rejected=4`、`graphs=10044 dag=pass semantics=pass`。
- unassigned 为 `IOTA_UNASSIGNED PASS signatures=1836`。
- group2 focused lit 为 1/1 PASS（0.52s），日志 `iota-group2-fixed.log`。

独立域定义来自 `Inputs/vmipat_iota_contract.py::domain`；负例含结果交换、重复结果、错误偏移和错误降序。
实际编译器 assignment/lowering 的 DAG 与结果别名经过核对，独立 lane 模型检查采样 base 的逻辑语义及舍入；不声称设备浮点数值执行已覆盖。上述是当前家族证据，不替代完整非分片与 960 分片验收。

## Group-mask / broadcast 消费链复核（2026-11-18）

三项 `vmi_layout_assignment_{create_group_mask_s16,create_group_mask_s32_dynamic,broadcast_dense_group_users}.pto` 更新为当前候选的数据流断言：s16 contiguous 数据转 d2，s32 d2 数据转 d4；每个 part 的 mask 连接 select/native vcgadd，部分和合并后仅写八个有效结果。broadcast 的 copy/product 路径共用原始输入，copy 的两条 interleaving store 分别绑定正确的偶/奇 part。删除历史 scratch 补丁说明及非默认 rematerialize 接线，保留 assignment→lowering→verify-each。

父级独立运行 `<LLVM>/bin/llvm-lit -v -j 3 --filter='vmi_layout_assignment_(create_group_mask_s16|create_group_mask_s32_dynamic|broadcast_dense_group_users)\.pto$' <build-recon>/test/lit`，使用独立 `PTOAS_LIT_OUTPUT_ROOT` / `PTOAS_LIT_RUN_ID`，结果 **3/3 PASS，93.03s**；日志 `.scratch/group-mask-parent.log`。

复核发现旧模型采样的 `count/2` 在多组情况下常已经超过 group_size，未充分检查部分组。`tools/vmipat-gen/test_r_semantics.py` 现在按每组长度加入 half、size-1、size、size+1，保留负数、零、一和超大值。执行：

```sh
VMIPAT_TEST_ODS_JSON=<build-recon>/vmipat/PTOOps.json VMIPAT_R_FAMILY=patterns.create_group_mask python3 tools/vmipat-gen/test_r_semantics.py RSemanticsTest.test_all_graphs
```

**996 图 PASS，36.895s**，日志 `.scratch/group-mask-boundaries.log`。期望值直接按 `i % group_size < clamp(active, 0, group_size)` 计算；这是逻辑模型证据，不是设备执行，也不替代 group reduction 全域数值验收。未修改产品 pattern 或 lowering。

## Call boundary 当前验证（2026-11-18）

- `vmi_layout_assignment_call_argument_boundary.pto` 已按实际候选补足 SSA 检查：函数与调用 ABI 保持 contiguous，callee 对 data/mask 同步转换 d4，四个 vcgadd 合并后 stream store 八个结果并 flush。caller 检查四块 load 的偏移与十个实参顺序。
- 命令：`<LLVM>/bin/llvm-lit -v --filter=vmi_layout_assignment_call_argument_boundary <build-recon>/test/lit`；1/1 PASS，5.69s，日志 `.scratch/call-boundary-lit.log`。assignment/lowering 独立输出为 `.scratch/call-boundary-current.{assign,lower}`，均退出 0。
- 证明范围：assignment→lowering 的 ABI、数据与 mask SSA 连接和无残留 VMI/cast；不作为设备数值执行证据，不替代完整回归。

## Mask 剩余三项复验（2026-11-18）

- 更新 intlv_mask_f16、mask_producers_assigned、block_mask_granularity 的实际 SSA 消费链，均经过 mask/layout assignment → lowering 与 verify-each。输入合同未修改，未改产品代码。
- 父级命令：`<LLVM>/bin/llvm-lit -v -j 3 --filter='vmi_layout_assignment_intlv_mask_f16|vmi_mask_producers_assigned|vmi_to_vpto_block_mask_granularity' <build-recon>/test/lit`；3/3 PASS，5.52s，日志 `.scratch/migration-current-regressions/mask-parent-review.log`。
- 核查数据流：f16 ls2 以32位carrier展开后交错/去交错；四个constant mask分别驱动四路select；动态group mask限制到[0,4]；block store逐块scatter的地址与mask连接，block load经vsldb后四块串联stream store/flush。
- 子任务独立SSA模型报告：block读写各256 lane，constant mask四lane，group active=-2..7，active-prefix所有256个8位mask。日志 `mask-remaining-semantics.log`；属于逻辑模型证据，父级本次复验是IR回归，均非设备执行。

## Vadds 与旧接口复核（2026-11-18）

- vadds pilot 的 SELECT 未允许 assignment 产生的 selected 属性，导致旧断言失败；实际转换退出0。更新候选检查并绑定每个物理part的source/scalar/mask及return，lit 1/1 PASS（0.91s），日志 `.scratch/vadds-current-lit.log`。
- 旧接口审计需包含文本包含单元：`VMILayoutSupportSolverQueries.inc:63` 实际调用 getCastElementBits；此前“无调用”的说法错误，已保留。mask-granularity fact 的两条查询API及专属类型/helper没有外部调用，清理后的构建正在验证。
- 74项旧失败用例当前复验已启动，日志 `.scratch/migration-current-regressions/remaining-current.log`，进程5723。本批执行期间vadds测试随后更新，且旧mask API清理开始重建工具，不能将此批描述为冻结源码/二进制验收；仅用于确定剩余失败。

- mask旧API清理删除189行；`ninja -C <build-recon> pto-test-opt -j16`退出0，日志 `.scratch/dead-mask-api-build.log`。fold与mask定向14/14 PASS（5.69s），日志 `.scratch/dead-mask-api-test.log`。fold产品修改仍未提交，以上测试使用其工作树版本。
- 74项旧失败复验终态：28 PASS/46 FAIL，326.77s，JSON `remaining-current.json`。vadds随后单项通过，不能将其机械相减宣称全量结果。

## Interleave 默认路径地址复核（2026-11-18）

- `vmi_vmipat_interleave_default.pto` 的 `vdintlv_forward_c_d2_f32` 原来把两个结果存到同一地址；现分别写 0/128 个 f32（0/512 字节），使两组输出可观察。
- assignment 选择 `vdintlv_f32_d1_d2_128`，随后两个 ensure-layout 接入生成的 deinterleaved store；在 VMIPAT lowering 阶段已生成两条 vstsx2，不能归因于 LLVM 后续合并。LOWER 检查绑定每组 vdintlv 结果、bitcast、地址和 store。
- 首次 LLVM 检查失败原因是独立 store 顺序变为 512 后 0；改用 DAG 检查两处地址，不固定无语义意义的先后。未改产品代码或输入类型合同。
- 命令：`<LLVM>/bin/llvm-lit -v -j1 --filter='vmi_vmipat_interleave_default.pto' <build-recon>/test/lit`；**1/1 PASS，3.03s**，日志 `.scratch/migration-current-regressions/interleave-current.log`。覆盖 assignment→lowering→LLVM，不代表设备数值验证或全量通过。

## 布局折叠未提交实现复核（2026-11-18）

- 本次直接检查 `VMILayoutFold.cpp` 的 candidate/read-contract/SSA lifetime，以及 `VMILayoutCostModel.cpp::PlanGraphBuilder`。后者先登记全部关系，再递归构建依赖，因此传入 ensure 与 load 的列表次序不是执行顺序；共享 ensure 同时保留在替换方案和 IR 中。
- `matchesVMIPATOperandConditions` 在没有 fact 回调时仍调用 `isVMIPATAllActiveMask`；不能把默认 nullptr 说成完全不检查 all-active。lowering 的额外 fact 集可能覆盖更多情况，暂未证明 fold 的匹配集合与 lowering 完全一致。
- 运行 `<LLVM>/bin/llvm-lit -v -j4 --filter='vmi_layout_fold_' <build-recon>/test/lit`：**11/11 PASS，2.16s**；日志 `.scratch/migration-current-regressions/fold-review-current.log`。使用已有当前构建工具，未改产品源码、未重新链接。
- scoped changed-code 检查报告7条 brace regex 命中，逐条查看均有大括号（含跨行条件），属于误报。全仓扫描仍受 scratch 逃逸 symlink 限制，不声称全量静态分析通过。
- Lizard：311 NLOC、16函数、平均函数17.6 NLOC、平均CCN 5.1；不满足 skill 的文件长度/平均复杂度门槛，故产品改动和八项测试仍不提交，需要有意义的控制流简化。尚未验证该改动的完整迁移回归与所有 read-policy 组合。
- 子任务没有实际执行审查（完成状态仍回复缺少任务）；本节审查为父级直接完成，不计独立审查通过。

## 2026-11-19 撤回偏离候选架构的访存 fold

用户指出 fold 已关闭后核查：当前工作树 `ptoas_pipeline.cpp:1012` 仍注册精简 pass，HEAD 仅消除逆向 ensure；本轮未提交实验另行恢复了 load/store 吸收。这是把旧测试失败错误认作必须恢复的能力，不能作为 VMIPAT 全量迁移门槛。已将三个 tracked 文件恢复 HEAD、六个新增实验测试移至 `.scratch/withdrawn-memory-fold/`，同时保留 tracked.patch。后续以 assignment 的平等候选及实际 SSA/地址/读安全验证替换旧吸收预期。

撤回前构建 session 51101 exit 0；`fold-simplify-tests.log` 为 9 PASS/2 FAIL，load/read_policy 崩溃。最后版本直接 walk 时删除后继 ensure 有迭代器失效风险，不应沿用此前通过结果；整套实验已撤回，未提交产品改动。完整目标及全量验证仍未完成。

## 2026-11-19 显式 load 布局约束回归

将 `vmi_layout_fold_load.pto` 改名为 `vmi_layout_assignment_load_conversion.pto`，RUN 改为 unified→assignment→canonicalize/CSE→lowering。源码 `VMILayoutPlanner.cpp::enumerateRelations` 明确将显式结果布局作为 hard pin，旧用例显式 contiguous 结果不能被重写为 D2。新断言检查生成 load/conversion ID、共享转换以及 mixed consumer；lowering 沿 offset×8、+0/+64、两次 vlds、整数 view/vdintlv/返回值逐项检查 SSA，并全局禁止 VMI 残留。定向 llvm-lit **1/1 PASS，1.24s**；这不是全域候选或数值正确性证明。

并行派发 assigned_store_tests 后，子任务返回“未收到可执行具体任务”，未修改文件；该派发不计为已完成审查或迁移。两项 store 旧测试仍待迁移。

## 2026-11-19 masked-store assignment 数据流

将旧 `vmi_layout_fold_masked_store.pto` 迁移并改名为 `vmi_layout_assignment_masked_store_conversion.pto`。RUN 使用 unified→assignment→canonicalize/CSE→lowering，不调用 fold；逐项绑定 data/mask ensure 的生成 ID、vbitcast/vintlv/pintlv、PAT_ALL 交集、offset×8 与 +0/+64 地址及两次 store。定向 llvm-lit **1/1 PASS，0.83s**，未改产品合同。

D4 两用例通过真实 assignment/lowering，输出保存于 `.scratch/migration-current-regressions/store-deint4-{assigned,lowered}.mlir`。普通 store 的显式 D4→C 后又插入 C→D2，选择 `memory_deinterleaved_store_f32_ptr_256`，最终两次 vstsx2；masked-store 保持 C 并四次 vsts。仅证实可执行 lowering，尚未证实前者的候选/成本合理性，D4 旧测试暂未改断言。不能通过恢复 fold 来消除这条链。

## 2026-11-19 D4 直接候选对照实测

对旧 D4 store 用例只删除手写 D4→C ensure，并令 store 直接消费原 D4 值，保存 `.scratch/migration-current-regressions/d4-direct-input.pto`。运行 `pto-test-opt <input> -vmi-lower-unified-to-legacy -vmi-layout-assignment -canonicalize -cse -verify-each` 成功，选中 `memory_full_d4_store_f32_ptr_256`，无 ensure；再运行 `pto-test-opt <assigned> -vmi-to-vpto -verify-each` 成功。输出分别为 `d4-direct-assigned.mlir` 和 `d4-direct-lowered.mlir`。图先 interleave 通道0/2、1/3，低半与高半分别在 offset×8+0/+128 用 INTLV_B32 vstsx2 写回。直接候选已接通，不需要恢复访存 fold。

源码依据：`patterns/memory_deinterleaved.py::register_full_d4_store` 声明上述图；`VMILayoutPlanner.cpp::enumerateRelations` 保留显式结果 pin；`VMILayoutConflictSolver.cpp::compareVMILayoutScopeCosts` 首先比较 instructionTotal+intrinsicRearrangements，再比较 total/memory/couplings。该对照证明显式中间 ensure 改变了选择问题，并不证明所有候选的计价全域正确。旧 D4 测试仍待拆分为直接候选与显式转换边界两类回归，不能只删掉后者的覆盖。

## 2026-11-19 D4 回归迁移完成

旧 `vmi_layout_fold_deint4.pto` 改名为 `vmi_layout_assignment_deint4_store.pto`，同时保留显式转换 ordinary/masked store，并新增不带中间 ensure 的直接 D4 store。三函数均通过 assignment→lowering；FileCheck 绑定全部 SSA 和写地址，并用 NEXT 防止跳过额外操作。直接候选两次 vintlv 后将通道0/2及1/3交错，低/高半分别写 +0/+128；显式普通路径检查 D4→C→D2 的全部连接，masked 路径检查四通道数据/mask 同步交错和 +0/+64/+128/+192。这是当前选型的回归，不是最优性证明或设备数值验证。

## 当前剩余回归复验与 group-tail 接线（2026-11-19）

撤回 memory fold 后重新运行前次29项失败：4 PASS、25 FAIL、137.666s，记录为 `.scratch/migration-current-regressions/remaining-current.{json,log}`。这是部分失败集的刷新，不是全量基线；首个 FileCheck 失败不能证明后续 RUN 都可执行。通过项为 interleave、float_cast_completion、block_store、memory_wave_x2_memref。

`vmi_layout_assignment_masked_load_group_tail_s32.pto` 当前独立 assignment/lowering 均成功。选择 D2 load → D4 ensure → select → native vcgadd → group slots8 ensure → store；不依赖 memory fold。旧断言强制 D4 load 且禁止 ensure，与平等候选不符。更新测试检查选中图的 SSA、两条128元素 x2 load 的 +0/+128 地址、偶/奇分片分别 vdintlv 后的0/1/2/3通道顺序、每条 select 与 vcgadd 共用 mask、三条 vadd 合并四个部分和、PAT_VL8 单条存储。RUN 加 verify-each，禁止残留 VMI 和 vstus。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_masked_load_group_tail_s32.pto' <build>/test/lit`，1/1 PASS，94.96s。这证明 IR 接线，不证明设备数值或全局成本最优。后续还需处理其余家族回归及全量合法域验收；不恢复已关闭的 memory fold/rematerialization 来满足旧断言。

## Cast 与 group 多消费者父级复验（2026-11-19）

子任务限定修改两个 cast 测试，父级审核并合并验证：bf16 的 FAST:/STRICT: 说明注释误被 FileCheck 当作指令；改为普通说明，并让 fast/strict 发射检查先经过 assignment 与 verify-each。sitofp 的返回 D2 函数仍检查 vcvt→bitcast→vdintlv→两个返回值；kernel 中连续 store 使逆向 ensure 消除，实际 LLVM vcvt 结果直接进入 vsts，更新该断言和夹具说明。

`vmi_layout_assignment_dense_group_reduce_multi_consumer.pto` 的当前选择是 D2 load：copy 分支直接消费原始 low/high，reduction 分支单独 D2→D4，归约后用 PAT_VL8 store。更新完整 SSA/地址检查：两条 x2 load 的 +0/+128，四通道转换，reassoc 合并后三次 vadd 和一次 vcgadd，两个独立输出指针，copy 使用原始 load 而非归约结果。不恢复 post-assignment memory fold。这里的浮点结合变化由输入 reassoc 允许。

父级命令：`<LLVM>/llvm-lit -v -j2 --filter='(vmi_layout_assignment_dense_group_reduce_multi_consumer|vmi_vmipat_sitofp_implicit_ensure|vmi_vmipat_bf16_paired_candidate).pto' <build>/test/lit`，3/3 PASS（61.64s），日志 `.scratch/migration-current-regressions/group-multi-cast-parent.log`。`git diff --check` 通过。仅测试/说明修改，没有新增产品实现、外部输入边界或构建接线；不声称全库合规扫描或设备数值验证。29项剩余集中的25个失败已逐项修正4项（含上一轮group-tail）；其余21项仍待处置，此数不是新一次全量跑测结论。

## Dense-mask 双消费者接线复验（2026-11-19）

`vmi_layout_assignment_masked_load_dense_group_users.pto` 实测 assignment 与 lowering 均退出0：D2 load→D4 select，copy 使用 `memory_full_d4_store_f32_ptr_256`，reduction 使用 native vcgadd 候选并经 slots8 ensure 存储。更新旧的直接D4 load/四条vsts断言；完整物理检查绑定四个PAT_ALL mask、零广播、load的+0/+128地址、D2→D4通道顺序、四个select结果同时连接到copy重排和reassoc归约、两条x2 copy store及单条PAT_VL8 sum store。没有恢复访存fold。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_masked_load_dense_group_users.pto' <build>/test/lit`，1/1 PASS（106.59s），日志 `.scratch/migration-current-regressions/group-dense-test.log`，实际IR为同目录`group-dense.{assign,lower}.mlir`。`git diff --check`通过。此为IR接线验证，不是设备数值或全域成本验收。此前25项失败中的5项已单独验证修正，其余20项待处理，未据此改写全量基线。计划中两处仍称访存fold“未提交/已通过”的旧状态已改为已撤回，避免再次据其恢复旧路径。

## Stride 多载体存储候选与 rematerialization 接线澄清（2026-11-19）

`vmi_to_vpto_stride_load_multichunk.pto` 默认assignment→lowering仍使用两条vsldb，unsigned i16→index之后计算`stride * 64`得到第二载体地址。失败来自末端store改选contiguous→D2转换+INTLV_B32 x2 store。补上每个load的PAT_ALL mask、两个load结果→bitcast→vdintlv→even/odd→x2 store的完整SSA检查，保留常量和动态stride的地址检查。偶/奇拆分后交错写回保持原始128元素顺序；未改产品代码或恢复memory fold。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_to_vpto_stride_load_multichunk.pto' <build>/test/lit`，1/1 PASS（0.44s）。实际IR `.scratch/migration-current-regressions/stride-multichunk.lower.mlir`；diff-check通过。这是编译IR验证，不是设备数值验收。此前失败集剩19项尚未处理，非新全量基线。

重新查看`tools/ptoas/ptoas_pipeline.cpp:1004`发现assignment前的`createVMILayoutRematerializeWeakProducersPass()`仍在默认路径。assignment后的`createVMILayoutRematerializePass()`没有默认接线；不能将两者统称已关闭，也不能据此直接删除weak-producer用例。两项旧remat测试仍需分别核对默认行为与显式pass行为，本轮未修改它们。

## Lane-stride masked store 显式转换回归（2026-11-19）

`vmi_lane_stride_masked_store.pto` 两条 RUN 从旧 memory-fold 预期改为 unified→assignment→lowering，并启用 verify-each。保留输入中的显式 data/mask ensure：f16 stride2 选择一次 vpack/ppack，ui8 stride4 选择两次 vpack/ppack；mask 与 PAT_VL64 相交，写地址分别保持 offset×16+0、offset×32+0。检查生成 candidate ID、每条物理指令 SSA、类型和最终 store，不再要求 PK_B32/PK4_B32 fold。源码依据 `patterns/ensure_layout.py::_register_pack` 与 `patterns/ensure_masks.py::_lane_stride_pack`，没有修改产品行为。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_lane_stride_masked_store.pto' <build>/test/lit`，1/1 PASS（1.26s，包含两条RUN）；日志 `.scratch/migration-current-regressions/ls-masked-test.log`。`git diff --check` 通过。证明 assignment→lowering 的IR连接，不是设备数值验收；当前失败集尚有18项未完成复验，完整非分片基线仍未重跑。默认精简 VMILayoutFoldPass 仍只消除逆向 ensure，不能与已移除的访存 fold 混称。

## Noslots fused-zero 部分谓词与存储消费（2026-11-19）

`vmi_vmipat_noslots_masked_fusedzero_default.pto` 旧断言固定 vstus；当前 assignment 选择 compact alias→contiguous 的 aligned store。按真实数据流检查各 load 组的最终 typed vector 进入 vmula/vaxpy，运算和清零 vsel 共用同一 aligned mask，vsel 的结果进入原 destination/零偏移的 vsts。store 使用 PAT_VL4/PAT_VL8，不能错误沿用计算 mask 而跳过应写零的逻辑lane。依据 `patterns/fused_elementwise.py::_zero_inactive` 的 pmode=zero 合同，输入mask由原全active改成3/4、5/8 active，使清零影响实际写回范围；assignment检查对应active3/active5及aligned-store候选ID。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_noslots_masked_fusedzero_default.pto' <build>/test/lit`，1/1 PASS（1.61s，全部四条RUN，包含LLVM生成）；日志 `.scratch/migration-current-regressions/noslots-fused-test.log`。diff-check通过。没有产品代码改动，也没有恢复旧fold；这是编译和IR连接证据，不是设备数值证明。load构造和mask重排的全部中间指令并未在本测试逐条枚举，不能将此结果说成完整mask语义证明。剩余失败集17项仍待完成独立复验，完整基线未重跑。

并行新任务 `noslots_remaining_review` 实际仅将另一测试五处vstus改为vsts并报告lit通过，父级要求进一步检查SSA和两个select同输入造成的可观察性缺口，尚未合并为完成证据。`gather_current_review` 返回请求任务而未执行，未计入进度；此前旧cast子任务同样未产出新的改动。

## Noslots pointwise 五内核父级评审（2026-11-19）

父级接管 `vmi_vmipat_noslots_remaining_default.pto`，没有仅接受子任务的五处vstus→vsts替换。两个select原来真/假值都是同一个输入，现改为分别从src/other指针加载。五个内核检查各load组最终typed vector进入vadd/vadds/select、两个比较输入及lt条件、root结果进入正确destination、零偏移与PAT_VL2/4/8 store；保留mask/compare生成候选检查和LLVM生成RUN。不再把任意vsel或任意store出现当作消费链证明。内部mask重排仍未在此测试全量逐指令模拟，设备数值验证未完成。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_noslots_remaining_default.pto' <build>/test/lit`，1/1 PASS（2.47s，全部四条RUN）；日志 `.scratch/migration-current-regressions/noslots-remaining-parent.log`；diff-check通过。产品代码未改。此前失败集16项尚未完成复验，这不是新的全量基线。

## Gather chunk sweep 接入 assignment 与 OneToN（2026-11-19）

`vmi_to_vpto_gather_chunk_sweep_i32_i32.pto` 原RUN绕过assignment，并手工unpack返回物理寄存器；实际加assignment失败于`no generated layout relation for pto.vmi.unpack`。改为函数返回逻辑VMI类型，让OneToN处理返回ABI，删除四处手写unpack。2/4分片×全active/动态mask四函数均经过unified→assignment→lowering→verify-each。NEXT逐条绑定物理参数顺序、零passthru构造、每个index/mask对应的gather与vsel、返回值顺序，共12个gather；全局禁止VMI与unrealized cast残留。

旧全active禁vsel断言与当前 `patterns/indexed_memory.py::gather_b32`（始终选择gather/passthru）及 `indexed_layouts.py::_gather_body` 不符。保留真实pattern语义，不引入手写C++优化或恢复旧fallback。命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_to_vpto_gather_chunk_sweep_i32_i32.pto' <build>/test/lit`，1/1 PASS（0.41s），日志 `.scratch/migration-current-regressions/gather-sweep-test.log`。这证明layout assignment和物理IR连接，不证明设备数值、最优cost或全域合法性；此前剩余失败集15项待处理，完整基线未重跑。

## Memory footprint 与 zip/unzip assignment 回归（2026-11-19）

`vmi_to_vpto_memory_footprint.pto` 改为assignment→lowering：load函数返回逻辑类型，store用逻辑D2→C ensure替代旧pack/unpack重新解释64/128元素的物理夹具。保留memref<144xf16>、offset8、读取128元素的边界；完整NEXT检查castptr/addptr/vldas/vldus长度、vdintlv及PAT_VL64零填充、最终返回值。store完整检查两D2载体低半interleave、原动态offset、长度128的vstus与同一align/base输出的vstas；全局禁止vldsx2/vstsx2，未放宽访存要求。

`vmi_to_vpto_vunzip_vzip.pto` 同样加入assignment/verify-each，保留十个宽度/布局/分片用例。两个单载体unzip的失败是生成图对同一源重复创建了两个相同bitcast（`patterns/zip_unzip.py::unzip`分别调用_view），原检查要求共享一个SSA。新检查绑定两view均来自同一参数及返回low/high，不改变产品行为；双载体和D2配对原检查保留。本测试不证明全域布局或数值正确性，重复view优化也未在本轮实现。

命令：`<LLVM>/llvm-lit -v -j2 --filter='(vmi_to_vpto_memory_footprint|vmi_to_vpto_vunzip_vzip).pto' <build>/test/lit`，2/2 PASS（0.85s），日志 `.scratch/migration-current-regressions/footprint-zip-test.log`；diff-check通过。此前失败集13项待处理，完整基线与分片验收仍未完成。

## Channel-stream 默认路径与通道顺序回归（2026-11-19）

`vmi_vmipat_channel_stream_load.pto` 删除已失效的 `--vmi-vmipat-only`，使用默认 assignment→lowering、verify-each。检查四条vldus的base/align更新链、D4四个通道、逆向interleave顺序，以及最终PAT_VL8的vsts消费。读取范围为元素[1,257)，在memref<264xf32>内，最终只写8个逻辑元素；没有恢复memory fold。保留原Python图检查（576规则×3偏移），该检查覆盖load图坐标/读取范围，不是设备执行。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_vmipat_channel_stream_load.pto' <build>/test/lit`，1/1 PASS（0.84s，两条RUN）；实际IR `.scratch/migration-current-regressions/channel-stream.lower.mlir`。当前跟踪失败集剩12项待处理，未重跑全量基线。此前store_deint子任务实际没有执行，未计入完成进度。

## Deinterleaved store 接入 assignment 并核对完整写入链（2026-11-19）

`vmi_to_vpto_store_deint.pto` 三函数统一加入layout assignment和verify-each。D2的128/256元素分别检查1/2条INTLV_B32 store，256元素按channel-major参数配对(0,2)/(1,3)，地址为offset×8+0/+128。D4依据 `memory_deinterleaved.py::register_full_d4_store` 检查四个输入的整数view、0/2与1/3 interleave，再将low/high分别连接两条INTLV_B32 store；保持256元素的逻辑顺序和写入范围，不再要求旧四条普通vsts。完整NEXT检查地址、PAT_ALL和SSA消费，全局禁止VMI/转换cast残留；没有产品改动或恢复fold。

命令：`<LLVM>/llvm-lit -v -j1 --filter='vmi_to_vpto_store_deint.pto' <build>/test/lit`，1/1 PASS（0.30s）。实际IR `.scratch/migration-current-regressions/store-deint.lower.mlir`，diff-check通过。该结果是assignment→lowering的IR证据，不是设备数值验证或所有store域验收；当前跟踪失败集还有11项待处理，完整基线未重跑。

## 非load producer 的D2→D4归约链（2026-11-19）

`vmi_layout_assignment_non_load_s32_reduce.pto` 实际默认候选为D2 load/broadcast/vadd、显式D2→D4 ensure、native_vcgadd归约，以及noslots→slots8 ensure/group_store。旧断言要求所有producer直接D4、归约直接返回slots8；更新为候选ID及每条SSA的精确检查。lower检查offset×8、两个load的+0/+128、四个bias广播及逐载体add、D2→D4通道顺序、reassoc三次加法合并再vcgadd、同一destination/offset的PAT_VL8 store。后处理 `vpto-combine-reductions` 在reassoc合同下将四路vcgadd/合并变为先合并再vcgadd；没有恢复layout fold。

两项初始复现（此项与sparse compare）均FAIL，88.81s；本项修正后完整lit 1/1 PASS（62.81s，两条RUN）。命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_non_load_s32_reduce.pto' <build>/test/lit`；原始IR `.scratch/migration-current-regressions/nonload.{assign,lower}.mlir`。这是IR接线和候选证据，非设备数值/成本最优性证明；剩余跟踪失败10项待处理，非新全量基线。

## Mask共享producer默认路径与常量膨胀发现（2026-11-19）

`vmi_layout_assignment_mask_remat.pto` 删除已移除的vmipat-only开关和非默认post-assignment rematerialize RUN，使用granularity→weak-producer→assignment→lowering。动态mask现在直接选择b16/b32 contiguous；constant_mask选择b32 contiguous和b16 D2→C。assignment完整检查候选与SSA，lower对动态active的[0,128]截断、两条b32 plt的剩余长度链、b16 plt、各select两输入和OneToN返回顺序作NEXT检查；constant路径绑定最终四个compare mask、b16 interleave、三个select和返回顺序。constant内部逐lane构造未在此测试独立验证，不能据通过宣称mask全语义已验收。

实测输出 `mask-remat.lower.mlir` 共2517行，大部分来自全true constant_mask逐lane构造（`patterns/constants.py`与`residual_mask_graphs.py`），这是待解决的生成图/成本问题，不用后置rematerialize掩盖。命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_mask_remat.pto' <build>/test/lit`，1/1 PASS（3.56s，全部三条RUN），diff-check通过。跟踪旧失败剩9项，但新增常量图膨胀问题尚未修复，完整目标不因此缩小。sparse compare子任务仍返回未执行状态，不能计入进度。

## Constant-mask splat 由VMIPAT候选消除逐lane膨胀（2026-11-19）

`patterns/constants.py` 增加339个DenseSplat约束的mask候选，和generic保持同一合法签名域。绑定value[0]、广播到实际mask carrier、在精确valid predicate下与0比较；true/false均可用，padding/residual holes始终false。普通非splat仍匹配generic；没有新增C++映射或后处理选型。ODS/公开API/数值合同不变。新独立图checker使用数据layout坐标oracle检查339签名×true/false=678例，包括全部物理空洞，且检查只绑定value[0]。

`ninja -C <build> -j8 pto-test-opt`成功，生成574092规则/702 ODS接口；日志 `.scratch/migration-current-regressions/mask-splat-build.log`。同一共享mask输入新工具输出42行（旧2517行），两个constant_mask均由solver选contiguous splat，消除原b16 D2转换；记录 `.scratch/migration-current-regressions/mask-splat.{assign,lower}.mlir`。新 `vmi_vmipat_mask_splat.pto` 验证true/false选新候选、非splat不选新候选，以及物理SSA返回。共享mask回归现在可逐条NEXT检查全部常量构造。

验收：constants Python unittest 10/10 PASS（0.285s）；lit mask_remat/mask_splat/constant_nonsplat 3/3 PASS（3.86s，包含678图检查）；diff-check通过。标准合规扫描仍被已有scratch越界符号链接阻断，直接调用同一scanner对两个变更Python完整文件扫描0 findings；不宣称全仓合规。设备数值、所有成本维度及全catalog分片仍未完成。旧失败集仍9项，未因这次优化改写完整基线。

## Zero-gap扩宽候选不依赖旧memory fold（2026-11-19）

`vmi_zero_gap_extui_load.pto` 删除显式layout-fold调用，增加assignment候选及完整lower SSA检查。ui8→ui16的128元素与ui16→ui32的64元素选择bounded vsldb（均读取128字节）+lower-half vzunpack；ui8→ui32的64元素选择lane_stride4 UNPK4 load（读取64字节）+bitcast。三条链保持off×32元素偏移、各自destination及完整结果mask，不再强制三种UNPK load，也不禁止合法vzunpack。源码依据 `memory_basic.py` bounded_load/read-envelope和register_lane_stride，扩宽候选来自生成表；无产品改动或恢复fold。

命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_zero_gap_extui_load.pto' <build>/test/lit`，1/1 PASS（0.74s，两条RUN，verify-each）；IR `.scratch/migration-current-regressions/zero-gap.{assign,lower}.mlir`，diff-check通过。这是候选与IR连接证据，不证明设备数值或候选成本最优；跟踪旧失败剩8项待处理，完整基线未重跑。

## Reverse-row 默认候选的实际 SSA 验证（2026-11-19）

`vmi_layout_assignment_group_scalar_reverse_rows.pto` 核对实际 D2/lane_stride4 group_load 和 combined store 候选，保留负 stride=-32、四组32元素及严格 load-safety。新增独立 checker 回放生成的物理 SSA，验证128个读取地址恰为[0,128)，写回值顺序为各组96/64/32/0起始的连续32元素；拒绝重复写、未知指令、非预期指针与store distribution。该检查不调用产品图 evaluator，也不恢复layout fold。

命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_group_scalar_reverse_rows.pto' <build>/test/lit`，1/1 PASS（0.94s）；实际IR为 `.scratch/migration-current-regressions/reverse.lower.mlir`。前轮变异检查中stride符号、最终interleave输入顺序、第二store偏移三种错误均被拒绝。父级复核并补充拒绝store distribution变化；同一合规scanner限定新增Python完整文件扫描0 findings，diff-check通过。全仓scanner既有scratch越界符号链接限制仍在，本轮不宣称全仓合规或设备数值验证。跟踪失败余7项；完整非分片基线及全catalog验收尚未重跑。


## 2026-11-19 删除独立 LayoutFold

默认流水线在本次修改前仍调用精简的 `createVMILayoutFoldPass()`；此前“整个 pass 关闭”的表述不准确。删除独立实现、注册和 CMake/CLI 接线，改由 `VMIEnsureLayoutOp::fold` 返回精确 A→B→A 的原始 SSA value。MLIR 管理共享中间值生命周期；A→B→C 保留。未恢复 memory folding、后置 rematerialize 或 sink 的默认接线。

实际命令与结果：

- `ninja -C <build> -j8 pto-test-opt PTOASCompilerImplementation` 退出0；随后 `ninja -C <build> -j8 PTOASCompiler` 退出0，实际 Python CLI 共享库已重链，不能只用静态库构建声称 CLI 已更新。日志 `remove-layout-fold-build.log`、`remove-layout-fold-cli-build.log` 位于 `.scratch/migration-current-regressions/`。
- `<LLVM>/llvm-lit -v -j2 --filter='vmi_(ensure_layout_canonicalize|layout_assignment_store_candidate|layout_rematerialize_relation)\.pto' <build>/test/lit` 父级复验 **3/3 PASS（1.63s）**，日志 `remove-layout-fold-parent-lit.log`。共享 inverse、仍有其他用户的 inner、非 inverse、D2 cast/mul/store 候选 SSA 均有断言。
- 首次三项为2 PASS/1 FAIL，历史 optional rematerialize relation 仍强制旧 vldsx2。实际 contiguous load→f16 ensure→D4 extf 输出两条 vlds 和显式 vdintlv；更新为 load offsets 0/128、bitcast/dintlv、EVEN/ODD→P0/P1/P2/P3→vor→return 的 SSA 接线，mul 链检查对应四对 operands。保留原 REMAT 断言，不通过恢复 memory fold 迎合旧预期；此用例不算默认路径覆盖。
- `pto-test-opt -vmi-layout-fold` 返回 unknown argument；源码 include/lib/tools/test 中已无此 pass 引用。git diff-check通过。定向合规扫描唯一报告是 VMIArith.cpp 的嵌套函数调用 if 条件误报缺 braces；实际分支有完整 braces，已人工核对。无新增 unsafe API、所有权转移或手动 erase。

本批证明独立 pass 退休及对应 IR 回归，不代表全量非分片、960分片或设备数值验收完成。


## Weak-producer 默认路径 SSA 验收

`vmi_layout_assignment_rematerialize_weak_producers.pto` 删除额外的后置 rematerialize RUN，保留默认使用的 pre-assignment weak-producer clone→assignment→lowering。实测三份 create_mask（reduce D2、score C、exp C）和两份 iota；同一 vadd 的两个 operand 仍共享同一 iota。旧检查误要求 exp/iota 都为 D2，当前 solver 选择 C 并在 reduction 前转换。

新 ASSIGN 检查独立 clone 与所有消费者、显式 data ensure、两路 store 地址；LOWER 跟踪两块 iota→vadd→vmuls→dintlv→vstsx2 与 exp→iota/vadd→dintlv→两个 vcgadd→PAT_VL8 合并/store，包含各自 predicate 与返回 remainder 的使用。禁止残留 VMI/虚拟 cast。不改变产品候选或成本。

`<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_rematerialize_weak_producers.pto' <build>/test/lit` **1/1 PASS（16.03s）**；实际输出 `weak-current.{assign,lower}.mlir` 和日志 `weak-current.log` 位于 `.scratch/migration-current-regressions/`。git diff-check通过。它证明实际 IR 接线，不证明设备浮点数值；原历史7项跟踪失败中的这一项已修复，另外6项尚在核对，仍待重新运行完整非分片基线。


## Group reduce→broadcast→reduce 默认候选接线验收（2026-11-19）

`vmi_layout_assignment_group_reduce_s32_broadcast_reduce.pto` 的旧断言强制 C/slots1、八次 vcadd 和逐元素 store；当前 assignment 选择 D4 native vcgadd、compact 八组结果、C broadcast、D4 mul/reduce 和 gstore_f32_g8s8_stream_8。核对 `patterns/reductions.py::_register_native_vcgadd`、`group_broadcast.py` 的 compact group lane、`group_store.py::register_stream_packet`；不修改候选、cost 或恢复 memory fold。

更新两条 verify-each RUN，ASSIGN 检查所有显式 ensure 与消费者，LOWER 检查四路 data/mask 同序 D4 变换、两轮 vcgadd/PAT_VL8 合并、八个索引的广播和上下半区拼接、四对 mul、八元素 vstus 及 vstas flush 指针/align。全输出拒绝 VMI/unrealized cast。实际命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_layout_assignment_group_reduce_s32_broadcast_reduce.pto' <build>/test/lit`：1/1 PASS（10.86s）。在既有真实 lower 输出中分别交换归约 mask、改最后广播索引7→6、改 store count8→7，FileCheck 三项均拒绝。输出与反例在 `.scratch/migration-current-regressions/group-reduce-chain.*.mlir` 和 `group-chain-negative-*.mlir`。

本次为 IR 数据流回归证据，不是设备数值验证。历史跟踪六项中的本项修复，其余五项和新完整非分片基线仍待验收；不据此宣布全量迁移完成。git diff-check通过。

## Sparse compare 与 compact stream store 接线复验（2026-11-19）

`vmi_group_sparse_compare.pto` 当前默认 CLI 选择 b16 分组 row reduction，而非旧断言的 b32 pbitcast/VCG。新检查绑定输入 load、动态 active 的 [0,64] clamp、compare 与 prefix 相交、全部八个 [8*g,8*(g+1)) 区间、ui16 widened sum 的低半字/f16 max 的 lane0、每对 group 的广播与目的偏移 0/16/32/48。实际命令 `<LLVM>/llvm-lit -v -j3 --filter='vmi_(group_sparse_compare|group_execution_paths|vmipat_stride_group_layouts|vmipat_stride_narrow_unaligned|layout_assignment_dense_store_group_slots)\.pto' <build>/test/lit`：1/5 PASS（89.68s），唯一通过项为 sparse compare；其余四项仍是待处理的失败，详见 `five-current.log`。将真实输出分别改成错误 group mask、错误 store pair、绕过动态 prefix，三项 FileCheck 反例均被拒绝。

`vmi_layout_assignment_dense_store_group_slots.pto` 已单独修正：assignment 从 compact 八组结果显式 ensure 到 slots8，physical 图保持同一 vcgadd 结果，vstus count=8，vstas 使用更新后的 align/base。两条 RUN 均 verify-each；LOWER 连续检查完整图并拒绝 VMI/unrealized 残留。独立 lit **1/1 PASS（1.26s）**，`dense-store-current.log`。以上无产品代码变更，属于 layout assignment 到物理 IR 的接线证明，不是设备数值验证或成本最优性证明。历史剩余五项中本轮两项通过，另外 group_execution、stride_group、stride_narrow 三项继续处理；仍需全量新基线。

## Group execution 五种默认 CLI 形态（2026-11-19）

`vmi_group_execution_paths.pto` 更新 i16 N64/g1、i16 N128/g2、ui16/f16 N64/g8、f32 N8/g1 的实际 SSA 检查。八组路径采用四个物理块，每块含相邻两组；验证 clamp 到 [0,N] 后的 quotient/remainder、每块 count、两段 mask、各自 load/row reduction/广播与 store 地址。i16 验证 widened row sum 低半字选择；f32 N8 的 PAT_VL1 block load 读取一个完整 32B 块，PAT_VL8 限定八个有效结果（与 micro-ISA block predicate 合同一致）。不再强制旧 vcgadd 选择。

命令 `<LLVM>/llvm-lit -v -j1 --filter='vmi_group_execution_paths\.pto' <build>/test/lit`：**1/1 PASS（59.37s）**，`group-execution-final.log`。基于真实输出分别修改第二块动态 prefix、交换第一块 store 数据、第二组广播误用第一组结果，三个 FileCheck 反例均拒绝。父级独立复跑前述 reduce→broadcast→reduce 测试 **1/1 PASS（10.70s）**，`group-chain-parent.log`，并审核其 D4 data/mask 同序和归约合并接线。仅 IR 回归，不证明设备数值或全域成本正确性；历史剩余 stride 两项仍在处理，全量基线尚未启动。

## 最后两项历史 stride 回归（2026-11-19）

`vmi_vmipat_stride_group_layouts.pto` 删除已撤销的 vmipat-only 重复 RUN，assignment 检查九个函数的 mask/data ensure 及 store 输入，保留 generated checker 两组各12规则和 LLVM 检查。compact group4 LOWER 绑定 gather→select→scatter 的 source/dest/offset 与四元素边界。`vmi_vmipat_stride_narrow_unaligned.pto` 的 f16-ls2 ptr/memref 当前选择 C scatter，检查 pack/ppack、unsigned stride×16、四段地址递推与 scatter 数据来源；其他 narrow 路径检查和 LLVM RUN 保留。

子任务 2/2 PASS（7.00s），父级审核后独立命令 `<LLVM>/llvm-lit -v -j2 --filter='vmi_vmipat_stride_(group_layouts|narrow_unaligned)\.pto' <build>/test/lit` 再次 **2/2 PASS（6.87s）**，日志 `stride-parent.log`。group 测试使用既有默认 load-safety 策略，未据此验收严格访存安全。physical新增详查只覆盖 compact4 和 narrow f16-ls2 路径，其他形态靠既有 checker/局部断言，不声称全部物理边逐条检查。

至此上一轮跟踪的六项历史失败均已独立复验通过；下一步冻结当前源码与工具启动新的完整非分片基线。不是将这些局部结果相减后宣称全量全绿，960分片、全域cost、设备数值与残留helper审计继续开放。


## 新完整基线运行中与只读验收预检（2026-11-19）

源码及工具快照 `.scratch/migration-baseline-20261119/snapshot.json` 对应 `765900ff1`。使用独立 output root/run-id `migration-baseline-20261119`，`llvm-lit -v -j8 --timeout=1800 --filter=vmi_new/ --filter-out=\.shard- --output=<scratch>/results.json <build>/test/lit` 已实际启动887项非分片；本记录时仍在运行，不能填写最终通过数。

运行中旧子任务误改 `vmi_layout_rematerialize_relation.pto` 的检查，主任务中止子任务并将差异保存到同目录 `interrupted-agent-remat.patch`，恢复HEAD字节；没有改产品/构建。该项另用独立 output root 和 run-id 重跑：1/1 PASS（2.44s），`remat-recheck.{log,json}`。因此不能声称整段运行期间测试源码完全未变化；最终验收需连同这项独立复验记录审阅。

`shard-preflight.json` 记录15份manifest经 `matrix_shard.load_manifest` 检查、总计960分片，与960个实际 `.shard-*.pto` 文件数量一致，并列出各家族必需phase。只是清单内部一致性，尚未执行本轮960分片，也不证明manifest覆盖全部合法域；后续使用 `aggregate_lit.py --lit-output <fresh-root> --run-id <fresh-id>` 拒绝缺失/重复/过期记录。

调用链初查：`VMILayoutPlanner.cpp::requiresVMIPATOnly`、`PTOValidateVMIIR.cpp::verifyLayoutSemanticSupport`、`VMIToVPTOPatternInternals8.cpp::verifySupportedVMIToVPTOOp` 仍保留迁移开关；`VMIPATCatalog.cpp::isVMIPATOwnedRoot` 已按catalog根存在性判断所有权。须核对无catalog根及结构op的诊断后再统一清理，不能仅因存在该开关宣称仍有手写逐op emitter。该清理不涉及恢复LayoutFold。


## 完整分片已启动与catalog成本字段全扫（2026-11-19）

重新计算四个构建产物SHA256，与887项基线快照逐项相等；HEAD `8029d9523` 相对产品基线 `765900ff1` 仅变更本审计文档。新快照在 `.scratch/migration-shards-20261119/snapshot.json`。实际启动命令：

```sh
PTOAS_LIT_OUTPUT_ROOT="$PWD/.scratch/migration-shards-20261119/lit" \
PTOAS_LIT_RUN_ID=migration-shards-20261119 \
<LLVM>/llvm-lit -v -j8 --timeout=1800 --filter='vmi_new/.*\.shard-' \
  --output="$PWD/.scratch/migration-shards-20261119/results.json" <build>/test/lit
```

发现960项，独立日志 `migration-shards-20261119/lit.log`。和887项非分片并行运行，总计16个lit worker；本记录时两批均未结束，不预填结果，也不拼接历史分片记录。运行结束须再执行聚合检查，不能仅用lit退出码替代manifest phase验收。

直接mmap读取本轮 `VMIPATCatalog.bin` 的VMIPAT04记录，按 `catalog_schema.FIELD_NAMES` 定位字段，逐条统计显式costRoles：semantic、predicateSetup、interleave、deinterleave、unpack、pack、merge、memoryRead/Write/Setup与对应数值字段相等，instructionTotal等于排除view/scalar后的角色数，且无未知角色。结果 **574092条、100 roots、12750种角色序列、0字段不一致**，保存为 `.scratch/migration-baseline-20261119/catalog-cost-audit.json`。这是全部catalog计数字段的内部一致性证据；没有验证每个fragment的语义角色标注正确性、C++组合图CSE后的cost或solver最优性。

## 2026-11-19 arity 输入边界实测（修复待完成）

全量非分片与分片测试仍在原进程运行，未重启或改动共享源码/构建产物。对 `arity_contract.py` 的补充检查发现：`validate_layout_domain` 拒绝非法 stride，但 `physical_arity` 直接调用 `parse_layout`，生成的 `getVMIPhysicalArity` 也未先限定 stride，随后执行有符号乘法。

独立最小输入 `.scratch/arity-domain-audit/overflow.pto` 使用合法 N=4、f32、`contiguous, lane_stride = 4611686018427387904`，对该 vreg 构造零结果 `pto.vmi.unpack`。命令 `<build>/tools/pto-test-opt/pto-test-opt .scratch/arity-domain-audit/overflow.pto -verify-each` **退出0**；同一输入的 Python `physical_arity(4,64,layout)` 返回216172782113783809，`validate_layout_domain(4,layout)` 则抛出“VMI layout lane stride must be 1, 2 or 4”。原始输出保存于同目录 `result.txt`。首次尝试误用不存在的 `<build>/bin/pto-test-opt`，未运行；上述结论来自已纠正路径的真实执行。

这证明非法布局可经分片计算被误接受；源码中 `(logicalLanes - 1) * stride + 1` 超出 int64，属于需修复的算术边界问题，但尚未运行 sanitizer。修复方向是 Python arity 合同先验证有限域、生成等价 C++ 检查；保留一般 layout attr 的可解析范围，不在 C++ verifier 另写布局合法性表。修复、合法域等价性与回归尚待完成，不计入迁移完成证据。

## 2026-11-19 非分片全量结果与 producer 验收缺口

原会话81347已终止，退出1；`migration-baseline-20261119/results.json` 记录887项：**881 PASS、6 FAIL，2028.63秒**。失败为 `vmi_vmipat_{constant_default,constant_full_gate,producer_default_semantics,producer_masks_default,producer_semantics,producers_all}.pto`。前四项输出直接指向 `_registry` 的过期计数：constant_mask 实际678，预期339。`producers_all` 的原始 `full.log` 同样报错；`producer_semantics` 的 FileCheck 截断 traceback，独立以 `VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json python3 test/lit/vmi_new/Inputs/check_producer_shard.py semantics <build>/tools/pto-test-opt/pto-test-opt` 重跑并保留完整 stderr，确认同一入口错误（`.scratch/migration-baseline-20261119/producer-semantics-raw.log`，退出1）。这六项未完成自己的后续验收，不能推断更新计数后必然全绿。此前记录的测试源短暂变更和还原复验限制仍适用。

scratch producer 草案的审阅确认改动不止计数：新增339个 splat 候选需要与generic相同的339个类型/layout签名配对；完整可执行域应从60192增至60531，unassigned输入从910增至931，独立语义键从576增至702。scratch日志显示678个mask候选的assignment/lowering/SSA语义检查通过，但N=1时两候选都匹配，草案仍以pattern名拼接选择预期generic图；这种命名依赖需要修正，且该路径本身不证明N=1 splat候选实际被选中。791个不支持的constant负例仍保留，不扩展custom constant合同。

后续必须同步 `check_vmipat_producers.py`、`check_producer_shard.py`、两套prepare脚本、两个manifest及其contract tests/生成lit，先验证独立域和分片完整性，再使用新run-id运行受影响家族。不得只修改EXPECTED计数或拼接不同manifest版本的记录。原960分片运行尚未结束，保持测试源码和构建产物冻结，当前草案未合入。

## 全量分片中的 grouped-store 数值失败定位（2026-11-19）

会话94842本轮再次轮询确认仍运行，日志已到613/960；没有重启或修改共享测试/构建。多项 `group_store_exact_graphs` 在组合图数值检查的 `_compare` 报 `vcmps reads an undefined lane`。独立scratch复制检查器补充上下文，实际重跑 shard 62（`--default-roots --shard-index 62 --shard-count 64`）复现：root `gstore_exact_ui8_deinterleaved2_lane_stride2_g128_memref_256`，solver候选 `gstore_exact_ui8_deinterleaved4_g128_memref_256`，bridge `ensure_layout_gather_ui8_deinterleaved_2_lane_stride_2_to_deinterleaved_4_256`。`vcmps` 的 `%v21` tag 输入在lane0的defined位为0，seed=True，role=layoutRearrangement。证据 `.scratch/group-store-compare-audit/repro-instrumented.log`。因此不能仅加“seed关闭则跳过”解决；仍需区分坐标计算模型缺口、无效点位的未定义值传播、或真实转换错误。本记录不宣称lowering错误，也不放宽有效输出/存储检查。

producer scratch已移除N=1通过pattern名字拼接预期图的做法，改为分别检查未固定候选的direct语义和显式固定候选的物理图。独立678条constant_mask gate退出0：unassigned 42签名、default 678条、semantic_rules/checks各2034、subset=not-needed、excluded=0，日志 `.scratch/producer-mask-gate-fix/pinned-review.log`。该证据仅覆盖mask家族；manifest同步和其他producer全量复验未完成，草案仍未合入。

### grouped-store 检查器根因与scratch修复验证

进一步打印组合图确认tag完全来自 `vci`、移位与位运算；检查器 `_shift` 把左移补入低位零、无符号右移补入高位零标成未定义，导致确定的坐标最终变成未定义tag。scratch仅修复这两处定义位传播，不更改compare、store或候选图。`PYTHONPATH=.scratch/group-store-compare-audit:test/lit/vmi_new/Inputs:tools/vmipat-gen python3 .scratch/group-store-compare-audit/test_shift_defined.py` 对4-bit有符号/无符号、所有已知位集合和值、0..4移位量及双向移位，枚举所有具体输入推导准确已知位，**5120项PASS**。

相同shard62重跑退出0：348规则、5568 cases、696 numeric_compositions、0 skipped；strict/default forced与solver各348，132 bridges，chunk/mask/numeric/stride负向检查PASS，root_native/physical PASS。证据 `.scratch/group-store-compare-audit/fixed.log`；干净修复补丁 `shift-defined.patch`，暂未应用到tracked测试。结果中 `complete_domain=false`、`poison_sensitivity=false`，因此仅证明该分片和移位模型，不能宣称整个grouped-store域或所有poison控制已经验收。原全量分片仍在运行（本轮观察到766/960），不覆盖原失败记录。

### Original full shard run terminated; repair validation in progress

The `migration-shards-20261119` run completed at unchanged product baseline:
960 selected tests, 704 PASS, 256 FAIL, 5160.04 seconds. The four failed
families each contain 64 shards: group_packed_store, group_store_exact_graphs,
producer_default and producer_rules. The other eleven families passed their
64 shards. `aggregate_lit.py` returned 2 and rejected missing fresh records;
this is not full migration acceptance. Evidence is in
`.scratch/migration-shards-20261119/{results.json,lit.log,aggregate.log}`.

The packed-store root checker still called the extended `root_verify` API
without ensure_candidates, bridge_cache and numeric_stats; its graph-only
phase passed but root phases did not execute. Producer checks stopped at stale
registry counts. The exact group-store numeric checker omitted defined bits
introduced by shift zero-fill; the isolated failing shard previously passed
with that correction. The correction is now applied to the shared numeric
checker, with a 5120-case exhaustive known-bit regression. A fresh 65-test run
(all 64 exact-store shards plus the regression) is running under
`store-oracle-fixed`; its results must be evaluated separately from the original
run. No arity rebuild is performed during this test run.

The isolated shard's poison_sensitivity=false means the targeted N=8/i32/
stride=4 mutation was absent from that shard. Invoking the control on all eight
matching registered graphs rejected padding selectors in every case; this is
oracle-control evidence, not device-execution proof.

### Arity overflow regression recheck

The current `tools/ptoas/ptoas --emit-pto-ir` executable also accepts
`.scratch/arity-domain-audit/vmi_unpack_stride_overflow_invalid.pto` (exit 0):
N=4 f32, contiguous lane_stride=4611686018427387904, zero-result unpack.
The first attempted command used the nonexistent `bin/ptoas` path (exit 127);
the corrected executable is under the build tree's `tools/ptoas/`.
This is actual CLI evidence, beyond the earlier minimal C++ guard harness.
The finite-domain fix remains staged in scratch until the shared store run
finishes; no rebuilt-binary rejection is claimed yet. Layout kind, split factor,
and non-group slots are already checked by `VMILayoutAttr::verify`; the new
generated guard must bound stride and group axes before arity arithmetic.

### Store oracle fixed full-family result

`.scratch/store-oracle-fixed/results.json`: 65/65 PASS, 1339.99 seconds,
including all 64 exact-store shards and the 5120-case defined-bit regression.
Scoped compliance API scan of both modified/new numeric checker files found
zero findings; global scratch traversal remains unsuitable due to external symlinks.
Integrated Python-owned arity finite-domain guard and boundary regressions;
5 layout-domain and 4 arity-generation unit tests PASS. Pre-fix Python arity
failed 8 invalid-domain subcases; corrected source rejects them. Real rebuilt
CLI validation remains pending. Initial build target `ptoas` does not exist;
corrected build targets are `pto-test-opt PTOASCompiler`.
Packed-store adapter now passes actual ensure-layout candidates/cache/stats
to shared root verification; real strict/default execution remains pending.

### Rebuilt arity and producer acceptance synchronization

The corrected build (`pto-test-opt PTOASCompiler`) completed successfully.
`.scratch/arity-domain-audit/lit-results.json` records 4/4 PASS in 240.69s:
illegal unpack arity, huge-stride overflow rejection, created-mask arity, and
packed-store shard 000 (graphs plus strict/default root verification).
All 64 packed-store shards are now running under `packed-full-fixed`; this
is not yet full-family acceptance.

Producer manifest comparison against HEAD preserves every old rule/signature
and adds 339 constant-mask splat rules and 21 stripped-layout signatures.
All candidates of those 21 new signatures are constant-mask splat patterns.
The 480 baseline and 96 compact semantic-key digests remain unchanged;
126 splat keys must equal the generic mask key set with a `splat` suffix.
The synchronized control tests include rejection of a missing splat key.
32 shard controls passed; 13 default controls passed before the subsequent
execution-count synchronization and are being rechecked.
Actual producer execution exposed stale acceptance counts: direct and
strict-assigned lowering both run numeric checks, with default-assigned
lowering adding a third execution. The gates now require 2/3 executions per
semantic key (1404/2106), respectively. Earlier focused runs failed these
stale gates and must not be reported as passing. Fresh focused validation
is running under `producer-fixed-v2`; complete producer shards remain pending.
Scoped changed-Python compliance scan found zero findings; no claim is made
about unavailable full analyzer metrics.

### Current ownership and producer focused results

Current binary catalog/ODS inspection (`.scratch/ownership-current-audit.json`)
finds 574092 rows, 100 catalog roots and 125 ODS VMI roots, with no catalog root
missing from ODS. The 25 ODS-only roots comprise pack/unpack, explicitly
unsupported vgatherb, and 22 unified interfaces with concrete `dyn_cast`
normalization branches in `VMILowerUnifiedToLegacy.cpp:1073` onward. This is
root coverage evidence, not proof that every legal layout is represented.
`VMIToVPTOPatternInternals9.cpp` registers only structural and VMIPAT patterns;
`isVMIPATOwnedRoot` is derived from catalog presence. The staged CLI gate still
has three users: relation enumeration, assigned-layout validation, and
lowering preflight. Its removal awaits family acceptance; no native emitter
was added or layout-fold pass restored.

The refreshed focused producer run completed 5 PASS / 1 FAIL in 261.60s:
702-key strict semantics (1404 actual executions), default semantics (2106),
strict/default shard 000, and shard controls pass. Its one failure was a stale
literal in default controls; after correction all 13 default unit controls
pass (8.052s). The failed run remains failed in its JSON. A fresh 129-test run
(`producer-full-fixed`) now covers all 128 producer shards plus that control.
The nonshard baseline JSON was also checked directly: 881 PASS / 6 FAIL;
all six were producer tests. Two semantic entries are now revalidated above;
the remaining constant/mask entries are running separately. The mask entry
must include all 2013 rules / 129 unassigned signatures after adding splats.

### Full acceptance batches in progress

Exact-store record aggregation now passes independently of lit status:
`aggregate_lit.py --lit-output .scratch/store-oracle-fixed/lit
--run-id store-oracle-fixed --family group_store_exact_graphs` reports
64 shards / 22272 rules and `LIT_AGGREGATE_ALL_OK`.
The remaining old producer failure recheck finished 5/5 PASS in 582.45s,
including full default mask-domain execution (2013 rules, 129 signatures),
constant default/dataflow, and both excluded-contract controls. Evidence:
`.scratch/producer-old-failures-fixed-results.json`.

A fresh complete nonshard VMI run is active under
`.scratch/migration-acceptance-current/`: 889 selected tests, 4 workers.
`snapshot.json` records HEAD, tracked patch hash, new test hashes and hashes
of pto-test-opt, libPTOASCompiler.so and VMIPATCatalog.bin. This supersedes
piecemeal baseline subtraction when it completes; no all-green claim yet.

### Packed-store family accepted and verified fixes saved

`.scratch/packed-full-fixed-results.json`: 64/64 PASS, 1739.89s.
`aggregate_lit.py --lit-output .scratch/packed-full-fixed/lit
--run-id packed-full-fixed --family group_packed_store` independently accepts
all 64 records / 8352 rules. No old records were copied into this run.
Arity-domain and exact/packed-store checker fixes were saved in local commit
`f28643db1` (7 files); producer changes remain uncommitted pending full runs.
The commit only records existing tested bytes: active test source and build
artifacts were not changed, and the pre-commit snapshot remains the execution
baseline. No push was performed.

Residual source audit: `VMILayoutSupport.cpp` prices generated ensure graphs;
`VMILayoutSupportSolverQueries.inc` obtains cast facts from generated patterns;
`VMILayoutCostModel.cpp:915` rejects non-ABI relations without pattern identity.
`VMILayoutPlanner.cpp:1058` redundantly checks generatedOnly inside its own
true branch and retains unreachable migration fallback commentary. These are
retirement cleanup targets after current acceptance; the solver's ABI transport
and search-budget fallback are not old per-op lowering implementations.

Current catalog cost-counter audit covers all 574092 rows and 12750 unique
role sequences, with zero counter/role mismatches. Artifact:
`.scratch/migration-acceptance-current/cost-counter-audit.json`. This checks
serialization consistency, not role semantic correctness or post-CSE cost.
The remaining 768 shards are running against the rebuilt arity guard under
`migration-remaining-current` (8 workers); this includes exact-store again
because its previous full run predated the arity rebuild. Producer and packed
families use their separate fresh run IDs and will be aggregated separately;
records from those runs are not copied into one synthetic all-green run.
A Python-registration/catalog signature audit is also running. Its initial
inline invocation failed with an unterminated string literal, then was
corrected; only a completed successful audit may be used as evidence.

### Registration/catalog contract comparison

`.scratch/migration-acceptance-current/catalog-registration-audit.json` now
records successful comparison of all 574092 production-registered candidates
with the built binary catalog: exact IDs, root names, all source/result type
strings and result counts agree; no missing or duplicate candidates. This is
stronger than matching aggregate counts but does not establish independent
legal-domain completeness. The generator unit suite was started with explicit
`VMIPAT_TEST_ODS_JSON` so registration tests cannot silently skip for lack of
ODS metadata. The current full nonshard run has passed `vmi_vmipat_cost_roles`;
full batch outcomes are still pending.

The generator discovery run exposes optional skips beyond the ODS environment
variable. Explicit native-tool rerun of `test_noslots_masked_alignment`,
`test_vdiv_helpers`, and `test_vdiv_selector_graphs` passes 23/23 in 10.057s,
with `VMIPAT_TEST_OPT`, `PTO_TEST_OPT` and scratch output supplied. Explicit
`test_layout_metadata.py --ods-json <build>/vmipat/PTOOps.json` passes 11/11.
Logs are `generator-native-tests.log` and `layout-metadata-tests.log` under
`migration-acceptance-current`. The full discovery run remains in progress;
these reruns do not imply its unseen tests passed.

### Producer complete-family acceptance

producer-full-fixed-results.json: 129/129 PASS, 2516.60s (64 strict/unassigned
shards, 64 independent default shards and the default control).
Fresh record aggregation independently accepts producer_rules 60531 and
producer_unassigned 931, each with 64 records and matching fingerprints:
.scratch/producer-full-fixed-aggregate.log. The 791 unsupported custom/tf32
constant fixtures remain excluded-contract negatives, not newly supported
patterns.

Generator discovery found stale compact constant-mask counts (72 actual vs
36 expected), twice because the test is inherited by the graph suite. Updated
that count and added exact equality/uniqueness checks of generic and splat
domains over N, granularity and compact layout. The complete related module
passes 18/18 in 5.701s (compact-fixed-tests.log). This test-only edit does not
alter active lit inputs or compiler artifacts; it follows the saved baseline
snapshot. Discovery remains a failed run and its remaining failure is pending
diagnosis.

The third generator failure is independently reproduced in constants-only
RSemanticsTest: constant_f8E4M3_c_splat_2 received nonuniform values [9,26]
and returned its required splat [9,9]. The test did not honor the candidate's
dense_splat attribute predicate. Its fixture now uses uniform data only for
those candidates; generic candidates retain per-element data. Full constants
pure-graph rerun is active (constant-graph-fixed.log). This is distinct from
the completed real assignment/lowering producer acceptance and does not expand
the executable custom constant contract.

Constants-only graph semantics rerun completed: 4746 registered graphs,
1 suite PASS in 23.178s. This model-level check includes generated graphs
whose custom attributes remain unsupported at the executable producer boundary;
it does not change the custom constant contract. The 18 compact tests and
all changed Python files also pass the scoped compliance prefilter (0 findings).
Producer manifests, all 128 bounded lit entries and the independent semantic
checks are ready for a local checkpoint after the 129/129 native run and both
manifest aggregations. Active full-family runs continue on unchanged bytes.

Producer checkpoint committed locally as d0fbb3971; no push. Initial generator
suite reached its terminal result: 431 tests in 1311.808s, 3 failures (the two
compact count instances and the nonuniform splat fixture), 7 optional skips.
All three failures have targeted passing reruns above; a new complete discovery
run now uses native tool/output environment and the metadata module's explicit
ODS path, verbose output, and rejects any remaining skip. It writes
migration-acceptance-current/generator-fixed-tests.log. The original failed
suite remains preserved and is not relabeled passing.

### Remaining coverage-map requirement

Syntactic manifest/catalog audit reports 343687 of 574092 catalog IDs directly
listed in shard manifests (manifest-catalog-coverage.json). This is not a
missing-pattern count: channel and forced/natural ensure manifests use signature
IDs, and other families use nonshard checks. Those mappings still need explicit
coverage evidence. In particular, vmi_vmipat_binary_full_layouts.pto contains
six representative functions, not all binary candidates. Its name and a green
lit result cannot substantiate full binary-domain execution. Before declaring
all-pattern migration complete, reconcile nonshard checker selection with the
remaining catalog IDs and add bounded end-to-end checks for actual gaps.

### Full nonshard baseline passed

migration-acceptance-current/results.json: 889/889 PASS, 3032.72s.
This is a completed current full nonshard run, not subtraction of historical
failures. Other full shard and generator batches still remain in progress.

Binary all-candidate acceptance prototype lives in .scratch/binary-acceptance.
Initial path derivation incorrectly selected repository/build-recon and failed
before running; corrected to .work/build-recon. First 32 registered candidates
pass real layout-assignment followed by lowering and exact physical graph
comparison. Four disjoint shards now enumerate the entire binary registration;
precisionType is supplied from each vdiv candidate's predicate. Selection is
pinned for this candidate-emission proof, so it does not independently prove
unselected solver choice or numerical arithmetic semantics. Formal test
integration and broader selection checks remain pending actual full results.

### Binary full-domain IR acceptance integrated

All four scratch pinned shards and all four default-choice shards pass, each
partition containing 3729 candidates (14916 total across six binary roots).
Added check_vmipat_binary_full.py plus four bounded binary_e2e lit entries.
The formal run is 4/4 PASS in 102.06s (.scratch/binary-formal-results.json).
Every candidate runs real layout assignment and lowering both with and without
an implementation ID, then compares the complete emitted physical graph with
the generated candidate graph. Vdiv selector predicates are explicitly bound.
Root counts and unique IDs are guarded; the partition is deterministic and
covers every registered binary candidate. This is end-to-end IR consistency,
not an independent arithmetic numerical oracle or device test. Scoped new
Python compliance prefilter reports zero findings; git diff --check passes.
The preceding 889-test baseline predates these four new entries; it is not
relabeled as an 893-test run.

### Unary/bitwise full-domain integration in progress

The binary acceptance engine is generalized to check_vmipat_elementwise_full.py
with explicit per-family registry and expected root counts. Eight new lit
entries cover all 7910 unary and 6102 bitwise candidates; existing four binary
entries use the same engine. The 12-entry formal run is active under
.scratch/elementwise-formal-v2, and the old binary-only script has no test
callers and was removed. Scoped new Python prefilter has zero findings.
An initial inline edit failed before changing files and accidentally launched
only the four unchanged binary entries (4/4 PASS in 102.23s); that run is not
unary/bitwise evidence. The corrected run discovers exactly 12 entries.

Elementwise formal v2 completed: 12/12 PASS in 182.01s. The common checker
covers binary 14916, unary 7910 and bitwise 6102 registered candidates, each
with pinned and default assignment/lowering and full physical graph comparison.
Evidence: .scratch/elementwise-formal-v2-results.json. This closes the identified
whole-family IR coverage gaps for those three registrations; numerical/device
semantics and independent legal-domain completeness remain separate claims.

Elementwise full-domain tests saved locally as b320e2d5a (no push).
Current remaining-run aggregation independently accepts eight completed
families, each with 64 fresh records: channel_split_matrix (400 signature
entries), ensure_layout_graphs (53121), ensure_layout_strict_forced (49075),
ensure_layout_strict_natural (49075), group_broadcast_load (17952),
group_broadcast_load_unassigned (1632), group_load_dense (16320), and
 group_store_exact_graphs (22272). Evidence:
.scratch/migration-remaining-completed-aggregate.log. Counts represent each
manifest's domain; overlapping rules/signatures are not summed as unique
catalog coverage. Indexed, reduction and residual-mask families remain running.

The common elementwise checker now renders all result ports and registered
root attributes, and supports scalar operands through the existing ScalarSpec
contract. Added four bounded entries per family for carry (1356), compare/select
(15594), vector-scalar (7006), and fused (2712). A 28-entry run including all
previous three families is active in elementwise-expanded; none of these new
four families is declared accepted until the run completes. No pattern or
product C++ change was required for these new test consumers.

### Completed expanded elementwise and generator acceptance

The expanded formal run completed with exit code 0: 28/28 PASS in 469.93s
(.scratch/elementwise-expanded-results.json and elementwise-expanded.log).
All 55596 registered candidates across binary, unary, bitwise, carry,
compare/select, vector-scalar and fused families execute both pinned and
unpinned concrete-layout assignment/lowering with full physical graph comparison.
This proves generated/native IR consistency, not independent arithmetic semantics
or complete unassigned-layout search. The generator suite also completed with
exit code 0: 433 tests in 2109.298s, OK, no skipped tests reported
(.scratch/migration-acceptance-current/generator-fixed-tests.log).

Coverage follow-up: check_vmipat_cast_completion.py:999 verifies generated
physical fragments for its completion union, but :1002 selects 26 concrete
current-lowering examples and :1039 runs the separately constructed chain cases.
check_vmipat_cast_candidate_assignment.py:35 uses explicit small candidate sets.
Neither is evidence that every registered cast candidate traverses assignment
and lowering. Full cast candidate acceptance remains required; retain the
existing numerical and unassigned cases alongside that additional coverage.
The remaining 768-shard run is still live and is not declared accepted.
Independent vmi-layout-fold pass remains deleted; the op-local
VMIEnsureLayoutOp::fold is distinct and is not a restored pipeline pass.

### Correction: input selection annotation does not pin assignment

Full cast prototype inspected all 14846 registrations (8 roots); 14843 have
no conditions and 3 require vmi_fastmath=true. The first 32-case batch failed
exact graph comparison: extf_bf16_to_f32_d2_1 was legally reselected to a vcvt
implementation instead of its input vintlv/bitcast implementation. Evidence:
.scratch/cast-full-pipeline/run.log; VMILayoutPlanner.cpp:1185 commits the
solver-selected pattern over the input annotation.

Consequently all earlier references here to "pinned assignment" in the
28-test elementwise run are withdrawn. Those runs prove pipeline graph
consistency for their concrete input cases with and without an initial ID;
they do NOT prove assignment preserves each candidate ID or that every
candidate implementation was executed. No product bug follows from the cast
difference: equal-status candidates must remain selectable by the solver.
A corrected scratch run separately checks exact per-candidate direct lowering
and real assignment/lowering without residual VMI. The latter's successful
compilation alone does not prove graph identity or numerical correctness.
It is in progress, not accepted. Existing numerical/unassigned cast tests
remain necessary; do not weaken them to make this prototype pass.

### Full cast pipeline exposes a verifier/catalog disagreement

Added four formal cast_e2e shards and check_vmipat_cast_full.py covering all
14846 registrations across 8 roots. Direct emission checks exact physical
graphs; unannotated assignment checks actual registered selection, logical
signature, exact candidate ports and legal bridge SSA through producer_assignment.
Explicit fastmath=true binds the three state-qualified candidates. The initial
formal run failed because the generic function parser rejects module attributes;
the wrapper now validates the exact state before stripping only the envelope
for function parsing. Formal v2 remains failing, not accepted.

The independent sequential scratch run passed through offset 5312 then failed
at the real VMI verifier: truncf_bf16_to_f8E4M3B11FNUZ_c_ls2_rounding_c_saturate_nosat_1
is rejected with "rounding attr must be R, A, H, or Z". Pattern registration
uses R/A/F/C/Z for 16-bit-to-fp8 conversions; VMIHelpers.cpp's
lookupVMIFpToFpContract returns null for this differing-width pair, so
VMICvt.cpp:96 applies the generic RAHZ fallback. This is an unresolved product
contract mismatch, not an accepted unsupported exclusion. Physical vcvt
contract must be checked before choosing the correction. Evidence:
.scratch/cast-full-pipeline/direct-and-assigned.log and cast-full-formal-v2 logs.
Scoped changed/new Python prefilter reports zero findings; diff check passes.
Elementwise tests now also compare direct candidate emission and call the
input-ID pipeline "annotated" instead of "pinned"; the 28-entry rerun is live.

Physical contract confirmation: VPTOVcvtInternal.h:210 and :232 both specify
RAFZC for f16/bf16 -> e4m3/e5m2. VMIHelpers now records the same pair-specific
rounding/saturation contract; both unified vcvt and retained truncf verifiers
consume it. C/F are accepted and H rejected for these pairs; f32 narrowing
keeps its separate contract. No ABI, layout rules, Python signature or CLI
option changes. Added positive unified/retained and negative H verifier tests.
Object-only build started while the frozen 768-test binary finishes; linking
is deferred so that active acceptance does not mix executable versions.

The strengthened elementwise run completed 28/28 PASS in 512.07s
(.scratch/elementwise-direct-results.json). This adds exact direct execution of
each annotated implementation to the prior full pipeline checks. Cast formal
v2 failed 4/4 on the confirmed rounding contract mismatch; preserve that result.

Scoped C++ prefilter reports one G.FMT.11-CPP match on VMIHelpers.cpp:125.
Manual inspection confirms the two-line if has an opening brace at :126 and
closing brace at :130: regex false positive, no suppression added. Object
compilation succeeded. Indexed (15052 domain entries) and reductions (106695)
now independently aggregate all 64 fresh records each under
migration-remaining-current; .scratch/migration-next-completed-aggregate.log.
An initial aggregation used a test-prefix instead of the residual manifest
name and was rejected; residual aggregation must use residual_mask_matrix.

Frozen remaining run completed exit 0: 768/768 PASS in 6298.53s
(.scratch/migration-remaining-current-results.json). All twelve selected
families now have fresh 64-record aggregation: prior eight plus indexed,
reductions, residual_mask_matrix (23556) and zip_unzip_graphs (19836).
Evidence for the latter two: migration-residual-completed-aggregate.log and
migration-zip-completed-aggregate.log. This run used the pre-rounding-fix
binary throughout; it does not prove the new verifier fix. Native relink
pto-test-opt/PTOASCompiler started only after this run terminated successfully.

### Cast full-domain acceptance after contract correction

Rebuilt pto-test-opt and PTOASCompiler successfully; corrected cast run is
7/7 PASS in 262.11s (.scratch/cast-full-fixed-results.json). Four disjoint
shards cover all 14846 cast candidates with exact direct graph comparison,
real unannotated assignment, selected-candidate signature/port/bridge checks,
and lowering with no residual VMI. Three focused tests cover the new rounding
contract and existing unrelated rounding rejection. This is compiler IR
acceptance, not an independent numerical oracle for every cast mode.
The original failed runs remain as regression evidence. The shared contract
change affects unified vcvt and retained truncf verification, no layout or ABI.

Elementwise direct/annotated/default checks saved as 8dc5d763e. Bitcast now has
an active full-domain scratch prototype over 28841 candidates using the same
assignment validator, but is not yet accepted or integrated as a formal family.
Remaining migration switch audit confirms default registration only installs
structural and VMIPAT patterns; planner lines 1058-1093 contain a redundant
nested generatedOnly guard and unreachable migration comments. Full flag
retirement must synchronize test callers and reject unsupported VMI roots
without rejecting structural func/SCF/CF operations; no compatibility no-op.

### Bitcast and remaining pure compute acceptance in progress

Formal bitcast family adds 8 shards, 28841 unique registrations: 27233
equal-width and 1608 differing-width rows. It reuses the cast pipeline checks
for exact direct graphs, actual selected signature/ports/bridge dataflow and
residual-free lowering. Output: .scratch/bitcast-full-formal-results.json when
complete. The overlapping scratch prototype was intentionally interrupted
(session exit130), not counted as a pass. No product/catalog changes.

Extended common elementwise acceptance with shift (4068), masks (1356),
multiply_wide (18), exp_difference (41), histogram (224): 5707 candidates in
11 bounded lit shards. Initial registration-inspection command passed a string
to load_schemas and failed before checking; corrected Path invocation produced
these counts and confirmed no additional condition fixtures are needed.
Formal run .scratch/elementwise-extra-results.json is live; seven entries
passed at this checkpoint. Scoped Python prefilters: zero findings; diff check
passes. All counts describe registered-domain IR consistency, not independently
proved completeness of hardware semantics or device numerical coverage.

Extra compute run completed exit0: 11/11 PASS in 291.64s, covering 5707
registered candidates (.scratch/elementwise-extra-results.json). Bitcast formal
run remains live with the first four of eight shards passed.

Memory coverage inspection: check_vmipat_group_slot_loads.py:88-105 interprets
all 1728 generated graphs across five offset/stride cases, but never invokes
the native tool after locating its ODS file. check_vmipat_memory_wave.py
explicitly proves at least one selection per root, not whole-domain coverage.
A group-slot prototype now runs all 1728 real logical roots through default
assignment and lowering and compares the complete generated/native physical
graph, supplementing rather than replacing the existing address oracle.
Evidence will be .scratch/cast-full-pipeline/group_slot.log; no pass claim yet.

Bitcast formal acceptance completed 8/8 PASS in 868.75s, exit0:
.scratch/bitcast-full-formal-results.json. All 28841 registrations execute
exact direct emission plus actual default assignment/lowering with checked
selected signature/ports/bridge dataflow. Equal and unequal width domains
remain independently counted. Extra compute tests saved as 4c0748154.

Group-slot scratch acceptance completed all 1728 entries. Integrated the
native loop into the existing independent address oracle rather than replacing
it: it compares each entire physical graph after default assignment/lowering
and requires the actual selected ID. Formal existing lit entry passes 1/1 in
20.88s (.scratch/group-slot-native-results.json). Existing five offset/stride
oracle executions per rule remain intact. No product code changed.

### Remove unreachable planner migration branch

VMILayoutRelationProvider::enumerateRelations already enters the generated
branch only when generatedOnly is true. Removed its nested identical guard
and the unreachable relation-return/default-migration tail. Preserved missing
candidate diagnostics and structural return handling. Removed a stale legacy
fallback comment from pmode matching; no candidate, cost or ABI changes.
Native pto-test-opt/PTOASCompiler rebuild succeeds; five targeted lit tests
(cast selection, binary, group-slot, combined memory and unsupported cast)
pass 5/5 in 21.48s, exit0. Evidence: planner-dead-branch-build.log and
planner-dead-branch-results.json. Scoped C++ prefilter reports no findings.
The migration CLI flag still exists; this cleanup does not claim its retirement.

Next memory gap is source-backed: vmi_vmipat_memory_combined_layouts.pto:27
runs its graph oracle with --stride 41, while the checker registers 10368 rows.
The fixture's assignment/LLVM checks cover explicit examples only. Complete
native acceptance must bind aligned32/not_aligned32 and read-envelope conditions,
including ptr and memref inputs, then compare actual selected graph composition.
Do not count the sampled oracle as whole-domain pipeline evidence.

### Combined-memory full oracle and native prototype

Ran check_vmipat_memory_combined.py with the built pto-test-opt and no
--stride/--limit. Exit0, MEMORY_COMBINED_OK: 10368 rules, four layout families
of 2592 each, 31104 numerical checks, 51712 rejected mutations. The oracle
separately proves 48 drop_bound cases redundant rather than calling them
rejected; full evidence .scratch/combined-full/oracle.log. Removed --stride 41
from the formal lit entry and required rules=10368; formal rerun is active.

The independent native prototype in .scratch/combined-full/check.py registers
all 10368 rows, uses real 8192-element identity memrefs or pointer inputs,
binds aligned32 offsets to zero and leaves stream offsets dynamic, then runs
actual assignment and lowering. It has no graph-identity/selected-ID check
yet, so a successful completion would prove compilation and no residuals only.
It remains live under .scratch/combined-full/run.log; do not conflate it with
the complete numerical graph oracle or full lowered-graph semantic proof.

The non-sampled combined-memory formal lit completed exit0, 1/1 PASS in
67.02s (.scratch/combined-full-formal-results.json), including its existing
assignment/lowering/LLVM examples and now the full 10368-row numerical oracle.
This does not promote those examples to whole-domain native coverage.
Full native compile prototype is still live. A separate direct graph prototype
binds real aligned index constants in both expected and actual functions and
uses the existing memref-adapting canonical DAG comparison. Its first launch
failed before execution due to import-path ordering; corrected run is tracked
as .scratch/combined-full/direct-v2.log, not yet accepted.

### Combined native full-domain prototype results

Default assignment/lowering prototype completed exit0 for all 10368 rows
(.scratch/combined-full/run.log). Direct graph comparison also completed exit0
for all 10368 after two checker corrections (.scratch/combined-full/direct-v5.log).
Both sides run canonicalize so commutative pto.addi operand ordering is not
mistaken for a graph mismatch. The existing identity-memref adapter is retained.

The generic DAG comparator incorrectly resolved only ports #0 and #1 of a
%name:N result group. vldus has three results; its #2 updated-pointer uses
retained raw module-local SSA names, so identical graphs with renamed values
failed comparison. It now resolves all N results. Added a focused check for
renamed third results and rejection of a swapped result port, both with and
without integer interning. No physical memory operations or effects are removed
from comparison. Formal focused regression is running under graph-result-ports.
Import-order failures in direct-v1/v2 occurred before native execution and are
not accepted evidence. v3/v4 graph mismatches are retained for diagnosis.
Full native checks still need formal integration and comparison of the actual
solver-selected composition; direct emission and compile success are separate.

Multi-result comparator regression and existing group-slot native test completed
2/2 PASS in 26.48s, exit0 (.scratch/graph-result-ports-results.json). Scoped
changed/new Python prefilter: zero findings. The corrected comparator now
resolves every generic result port while preserving result order and side effects.
A new assigned-graph scratch run starts from the same concrete combined-memory
fixtures and compares the physical graph after actual assignment; this may
reveal solver reselection/composition and is not presumed to retain input IDs.
Evidence: .scratch/combined-full/assigned.log; not accepted until complete.

Assigned graph trial failed at small-N masked stores because the solver
legitimately selected a different generated candidate and inserted bridges.
Example f0 in .scratch/combined-full/assigned.mlir: N=1 bf16 memref D2/ls2
selects memory_lane_stride_masked_store_bf16_memref_ls2_1, with both
ensure_mask_layout and ensure_layout to contiguous/ls2. N=2 selects another
representation. This is not proof of incorrect output; comparing against the
original direct graph was too strict. Preserve solver freedom. The required
next check reconstructs both value and mask bridge graphs plus the actual
selected store graph. check_vmipat_store_composition.py already provides
clone/prune/composition utilities for group_store, but its single value-bridge
interface must be generalized for masks before reusing it here. No product
fallback or special-case selection was added to bypass the discrepancy.

Added compose_operand_graphs to the existing store composition test utility.
It accepts explicit bridge rule/graph pairs keyed by operand index, validates
logical and physical port types and scalar witnesses, and clones value/mask
bridges plus selected candidate into one expected graph. It rejects missing
bridges and does not silently support result-layout changes. Existing grouped
store composition callers are unchanged. Scratch real N=1 bf16 masked-store
case constructs both operand0 value and operand3 mask bridges, verifies its
7-node physical graph and rejects omission of either bridge. Evidence:
.scratch/combined-full/compose.log. Native graph comparison is separately
tracked in compose-native.log; full combined-family integration remains open.

Full combined composition prototype now reconstructs expected graphs from the
actual selected ID and registered value/mask bridge signatures. It verifies
root port types, bridge argument identity, constant witnesses, absence of
unaccounted assigned nodes and return wiring; unknown/ambiguous bridges fail
closed. It has passed the earlier small-N masked-store mismatch region and
continues through the 10368-row domain (.scratch/combined-full/composition-all.log).
No full result is claimed yet. The focused formal operand-composition test
passes 1/1 in 6.07s, exit0: two bridges compose successfully, omission of either
and swapping the value/mask bridge are rejected. Native one-case graph equality
was independently established in compose-native.log. The helper also checks
candidate physical input types, not only arity. Formal all-family integration
and broader controls are still outstanding; these are test-only changes.

Operand-composition regression is now a normal main-based test helper with
explicit registration, bridge selection and rejection helper; no scratch-path
or saved IR dependency. The cleaned version executes successfully against the
built native tool, exit0. Scoped changed/new Python prefilter has zero findings,
and diff check passes. Full combined composition trial remains live beyond
6200 rows with no failure observed; it is not yet declared complete.

Full scratch assigned-composition run completed exit0 for all 10368 combined
memory rows (.scratch/combined-full/composition-all.log). The test reconstructs
value and mask bridges plus actual selected candidate and matches the whole
physical DAG, including memory effects. It does not force input candidate IDs.

Integrated check_vmipat_combined_full.py and four deterministic 2592-row lit
shards. Each performs exact direct candidate comparison plus unannotated
assignment, ABI/operand/bridge/return wiring checks and full selected-composition
comparison. The formal version intentionally removes the input selected ID for
its assignment leg; the scratch leg had an overwritten annotation. Missing or
ambiguous bridge signatures fail closed. Per-batch graph cache bounds memory.
Formal run is active under .scratch/combined-e2e-results.json; no formal pass
claim yet. Scoped new Python prefilter zero findings, diff check passes.

### Combined-memory formal native acceptance completed

Four formal shards pass 4/4 in 262.39s, exit0
(.scratch/combined-e2e-results.json). All 10368 registered combined-memory
candidates execute exact direct lowering and unannotated assignment followed
by exact composition/native DAG comparison. Expected compositions include
actual selected memory candidate plus independently registered value/mask
bridges. Per-function ABI, operands, scalar witnesses, bridge provenance,
returned SSA and all assigned nodes are checked. This complements the full
31104-case numerical graph oracle; it does not add device execution evidence.

Scratch negative controls applied to the actual N=1 assigned function reject
wrong mask input, offset changed from0 to1 and unknown selected ID; positive
composition still passes (.scratch/combined-full/controls.log). Scoped checker
zero findings and diff check pass. Generalized formal negative controls remain
a possible follow-up; existing operand composition regression remains active.

### Dense stride full-family acceptance started

The only prior stride-layout oracle lit caller used --limit16
(vmi_vmipat_stride_dense_layouts.pto:28); registration contains5376 rules.
Added deterministic eight-way oracle sharding with fixed5376 unique-ID guard;
subset filters cannot combine with full-domain shards. Each672-row shard runs
10752 numeric cases (four masks, two offsets, strides1/65535) plus existing
mutation controls. Formal eight-shard run active in stride-oracle-formal.
The overlapping unsharded oracle was intentionally interrupted after formal
launch; it is not a completed pass.

Independent scratch native audit registers all5376 rows, compares direct
candidate graphs and actual assignment/lowering graphs. It is running under
.scratch/stride-full/native.log and has passed its initial batches. No silent
candidate substitution or composition acceptance is used: any DAG difference
fails for investigation. Whole-family pass not yet claimed.

Dense stride oracle formal run completed8/8 PASS in264.95s
(.scratch/stride-oracle-formal-results.json):5376 rules and86016 numerical
cases plus existing mutation checks. Initial native direct/assigned equality
failed at small-N block-layout stride_store after2208 rows; the failure is
in the assignment comparison, not direct emission. Reused the checked operand
composition pipeline so actual solver-selected alternatives and bridges are
compared. Four formal stride_dense_e2e shards now cover1344 rows each; active
in stride-native-formal. Superseded scratch composition run was interrupted
intentionally (exit130) after formal launch, not counted as a pass. No product
candidate changed. Scoped Python prefilter zero findings; diff check passes.

Stride native formal first run failed4/4 in43.97s because several bridge
signatures have multiple registered implementations. This was the intended
fail-closed ambiguity guard, not a demonstrated product lowering error.
Extended the composition checker to run standalone ensure-layout assignment
when a signature is ambiguous and require its selected ID to belong to the
exact signature candidate set. This follows the existing grouped-store bridge
query approach; no arbitrary first candidate is accepted. Full DAG comparison
still detects any disagreement with actual lowering. Second formal run active
under .scratch/stride-native-v2-results.json. Original failure retained.

Stride native second formal run completed 4/4 PASS in 216.00s; session
63554 subsequently returned exit 0. All 5376 dense stride candidates passed
direct emission and actual assignment/composed-lowering graph comparison
(.scratch/stride-native-v2-results.json). Together with the eight oracle
shards this closes this family coverage gap, not whole-migration acceptance.
The subsequent function-count guard reordering only validates probe length
before indexing; the completed run predates that guard-only edit. No layout
fold pass was restored. Next gap: stride_group oracle callers still sample
12 entries each; full numerical and native assignment coverage remains open.

### Group stride full-family coverage

Registration audit finds 3456 unique rules: 1728 stride_load and 1728
stride_store. Added eight full-domain oracle shards (432 rules and 6912
numeric cases each), rejecting subset filters in shard mode. Formal run:
`llvm-lit -v -j4 <build-recon>/test/lit --filter stride_group_oracle.shard
-o .scratch/stride-group-oracle-results.json`; live session 65336, log
.scratch/stride-group-oracle.log. No pass claimed yet. Full native
assignment/composition coverage for this family remains to be added.
Delegation failed with agent thread limit reached; no new agent started.

Group stride formal acceptance completed: oracle 8/8 PASS in 69.74s
(session 65336 exit 0), 3456 rules / 55296 numerical cases with existing
mutation controls; actual direct and assignment/composed lowering 4/4 PASS
in 107.96s (session 29682 exit 0). Results are in
.scratch/stride-group-oracle-results.json and
.scratch/stride-group-native-results.json. Native runner now selects dense
or group registration and reuses the same full DAG comparison; no per-op
product logic was added. Scoped changed Python scan: zero findings;
git diff --check passed. This does not establish device execution coverage.

Next audited gap: check_vmipat_memory_layout_completion.py verifies all
dense deinterleaved numerical graphs then calls physical_verify; it does
not run those roots through layout assignment and actual lowering. Add
full native candidate/composition coverage before claiming that family
accepted. The migration-only CLI flag remains pending final retirement.

### Complete deinterleaved module native acceptance

Registration inspection finds 7263 unique rows: load2548, store2027,
masked_load1344, masked_store1344. Includes dense D2/D4 and block D2/D4.
Existing block_load/block_store scripts check full numerical graphs and
physical fragment validity, but not actual root assignment. Added four
formal deinterleaved_e2e shards through the shared combined composition
checker. Each row checks direct selected emission and unannotated assignment
followed by native lowering, including any selected operand bridges.
Command: `llvm-lit -v -j4 <build-recon>/test/lit --filter
deinterleaved_e2e.shard -o .scratch/deinterleaved-native-results.json`.
Session89023 is running; .scratch/deinterleaved-native.log retains output.
No result claimed yet. Scoped new-Python checker zero findings; diff check
passes. No product behavior or layout-fold pass changed.

Deinterleaved native formal run completed 4/4 PASS in151.63s,
7263 candidates, direct emission plus actual assignment/composed lowering.
Session89023 returned exit0; JSON .scratch/deinterleaved-native-results.json.
Existing independent numerical oracles remain required evidence alongside
this graph comparison; this is not hardware-execution proof. Overall
migration acceptance and migration-only CLI retirement remain incomplete.

### Basic memory full-module native coverage

Registration contains16175 unique rows across8 roots: masked_store4698,
store2951, load2914, stride_store1862, masked_load1572, stride_load1344,
deinterleave_load417, interleave_store417. Added eight native direct and
actual assignment/composition shards. Initial run8/8 FAIL in72.59s:
solver selected combined-layout masked-store candidates absent from the
test candidate lookup (KeyError); original evidence retained in
.scratch/basic-memory-native-results.json. This is not evidence of product
lowering failure. Expanded comparison lookup to combined, deinterleaved,
dense/group stride modules, with the same strict graph comparison.
Second run command: llvm-lit -v -j4 <build-recon>/test/lit --filter
basic_memory_e2e.shard -o .scratch/basic-memory-native-v2-results.json.
Session41474 running; log .scratch/basic-memory-native-v2.log; not yet
accepted. Scoped new-Python prefilter zero findings.

Basic memory second run completed8/8 FAIL in293.65s, session41474
exit1. Failures now reach direct stride_load candidates requiring
AllActiveMask (memory_basic.py:819), while the generic fixture supplies
an unproven mask argument. Selected-ID rejection is expected for that
fixture; do not weaken product matching. Next fix must materialize an
all-active producer and account for its graph in both expected direct and
assigned compositions. No basic-memory pass or completion is claimed.
New formal shard files remain uncommitted pending this correction.

Basic-memory fixture now supplies create_mask(N) for each generated
all_active_mask condition, selecting the unique full-count range candidate
with matching logical type. Expected direct/composed physical graphs clone
that producer; assigned SSA validates producer ID, exact N and mask type
before replacing its result by the original ABI placeholder for bridge
analysis, then restores the physical producer graph. Wrong-count and
wrong-selection focused structural controls rejected; positive wiring passed.
Scoped Python checker zero findings and diff check pass. Third formal run
started with the same eight-shard llvm-lit command, output
.scratch/basic-memory-native-v3-results.json and .log, session64807.
Run remains live; neither this family nor the whole goal is accepted yet.

Third run exposed a fixture graph error: full-count create_mask templates
may ignore their scalar input; unconditionally cloning an arith.constant
then violates Graph.finish dead-node validation. Witness cloning now only
creates the scalar when producer nodes consume it. Edit occurred while
third-run workers were live: that run is mixed-revision evidence and must
not serve as final acceptance even if later shards pass. Poll64807 to
terminal, retain failures, then rerun the corrected frozen implementation.

Third run terminal:8/8 FAIL in293.08s, exit1, all reported dead
arith.constant nodes. Fourth run launched after source freeze, same eight
shards, .scratch/basic-memory-native-v4-results.json/.log, session17139.
Focused real-native probe verifies memory_stride_load_bf16_memref_1 with
create_mask(N): direct and assigned composition PASS (session93808 exit0).
Changing active count to0 is rejected by native selected-candidate matching
(session47398 exit0). These probes monkeypatched the batch dispatcher to
execute ONE rule; their inherited BASIC_MEMORY_E2E total line is NOT
full-family evidence. Only explicit focused messages are valid. Scoped
changed/new Python prefilter zero findings, diff check passed.

Basic memory frozen fourth run completed8/8 PASS in575.96s,
16175 unique candidates across8 roots; session17139 exit0. Evidence:
.scratch/basic-memory-native-v4-results.json and .log. Every candidate
checks direct lowering plus actual solver assignment/operand composition;
all_active_mask candidates use checked create_mask(N) producer graphs.
Previous three failures remain recorded; no product matcher was relaxed.
Independent numerical oracles complement this native graph equality, which
is not device execution evidence. Whole-goal acceptance remains open.

Shared-helper no-witness regression: stride_group_e2e.shard-000-of-004
1/1 PASS in170.64s (864 rules), session75593 exit0;
.scratch/mask-witness-regression-results.json. Scoped Python prefilter
zero findings, diff check passes. This closes the changed-helper regression
check; no additional broad rerun required for this test-only batch.

### Migration-switch retirement preparation

Audited requiresVMIPATOnly: three C++ consumers plus declaration/CLI
definition remain; native conversion registers only structural and VMIPAT
patterns. Test references span190 files, including dynamic flag construction
and duplicated default/strict invocations. Do not merely erase CLI definition.
Converted nine-root memory-wave CLI acceptance to default-only selection,
residual checking and LLVM emission; removed duplicate strict invocations
and assertions without weakening default checks. llvm-lit filter
vmi_vmipat_memory_wave_default_strict:1/1 PASS in7.99s, session28738
exit0, .scratch/memory-wave-default-results.json. Scoped Python prefilter
zero findings, diff check passes. Global switch and remaining callers
still await coordinated retirement; whole goal remains incomplete.

### Literal lit migration flag retirement

Removed literal --vmi-vmipat-only arguments from RUN lines in152 lit
files, preserving checks and pass order. File manifest:
.scratch/retire-flag-lit-files.txt. Main validation command llvm-lit -v -j4
<build-recon>/test/lit --filter "vmi_vmipat_|vmi_to_vpto_" --filter-out shard
-o .scratch/default-flag-retirement-results.json (562 tests, session85715).
Thirteen changed paths outside that filter are separately selected by exact
stem regex, session49315, .scratch/default-flag-extra-results.json.
Both runs active; no pass count claimed. Python-generated flags and C++
flag definition remain; this checkpoint does not claim switch removal.

Literal-flag supplementary run completed13/13 PASS in166.43s,
session49315 exit0, .scratch/default-flag-extra-results.json. Main562
run remains live (85715); no aggregate acceptance yet.

Dynamic caller review: check_vmipat_interleave.py:268 gates additional
selected-ID assertions on --default, so retirement must make those checks
unconditional for assigned mode, not simply remove the branch.
check_vmipat_producers.py:697-759 repeats default/strict assignment and
lowering, while check_producer_shard.py:500 asserts2 assignments and3
semantic lowering counts per rule. Consolidate runs and update those
counters/manifests together; preserving old counts by duplicate execution
would conceal obsolete test structure. No source changes made during the
active562-test run, to keep its evidence on a frozen implementation.

Ownership retirement audit read the actual VMIPAT04 binary using the
current catalog_binary HEADER/RECORD schema:574092 rows,100 roots. All21
remaining literal flag roots in test helpers occur in the binary, including
pto.vmi.constant. Evidence .scratch/flag-catalog-ownership.json. The old
text kVMIPATDefaultRoots list has99 roots and omits constant; it is not the
authority for current isVMIPATOwnedRoot (which searches catalog rows).
Dynamic f-string/root-list callers still need their own review; this check
does not prove those or semantic domain completeness. Main regression85715
continues; supplementary13 tests already passed.

Prepared .scratch/retire-vmipat-cli.patch for the four C++ interface/
consumer files; git apply --check passes. Patch removes flag storage and
requiresVMIPATOnly declaration/definition, changes three consumers to
unconditional catalog ownership, and removes stale staged-migration prose.
Not applied or compiled: dynamic Python callers must retire in the same
change, after the currently running frozen literal-flag regression.
Structural noncatalog ops retain their existing control-flow/ABI handling.
Indexed dynamic root sets resolve to gather/scatter/expand_load/compress/
compress_store; cast facts uses trunci/fptosi/fptoui and graph composition
uses ensure_layout/ensure_mask_layout, all existing catalog roots.

Prepared .scratch/retire-vmipat-bridge-callers.patch for shared graph
composition, store composition and reductions bridge queries. Removes
only migration flags; preserves independent solver-selected bridge IDs,
root/signature validation and full graph comparisons. All three patched
texts parse with Python ast; git apply --check passes. Not applied while
regression85715 is live. Current completed test count55/562, no reported
failures; full result pending.

Prepared .scratch/retire-vmipat-cast-caller.patch: removes the repeated
strict cast lowering call, retaining default selected-ID, exit-status and
residual checks. Python syntax and git apply --check pass; not applied.
Regression85715 remains live; indexed_layouts completed,56/562 reported
PASS. Active group_store/producer checks confirmed through process listing.

Prepared .scratch/retire-vmipat-interleave-callers.patch (four files):
interleave removes --default and makes assigned selected-ID checks
unconditional; its sole lit caller is synchronized. Channel/histogram
remove the common.STRICT mutation and invoke default passes directly.
Python ast and git apply --check pass, patch not applied. Main regression
progressed72/562 PASS with no reported failures; process sampling showed
active native assignment/lowering and numeric oracle CPU work, not a stall.

Prepared .scratch/retire-vmipat-vselr-caller.patch: remove default/strict
switch and shared STRICT mutation, keep one complete default run of3381
rules and15663 lane cases with direct/assigned graph comparisons. Lit
retains GRAPH_DEFAULT checks and drops the duplicate graph invocation.
Python syntax and git apply --check pass; not applied during frozen run.
Main regression85715 advanced97/562 PASS, no reported failure.

Literal-flag retirement frozen main run completed562/562 PASS in2384.11s,
session85715 exit0; supplemental13/13 PASS in166.43s. JSON files
.scratch/default-flag-retirement-results.json and default-flag-extra-results.json.
Together cover all152 changed lit files plus surrounding regression tests.
These tests still may invoke migration flags inside Python helpers; this
is acceptance of literal RUN-line removal, not complete switch retirement.
Prepared vexpdif default-only caller patch also passes syntax/apply check.
Next apply reviewed helper patches, verify their default paths, then finish
remaining dynamic callers and remove C++ flag definition in one build.

Applied five prepared Python caller patches (bridge/cast/interleave/
vselr/vexpdif), twelve files total. Initial targeted lit9 tests:6 PASS,
3 FAIL in89.36s. Channel/histogram/vselr removals accidentally converted
single-element argument tuples into strings; syntax checking did not catch
this, native CLI rejected character-wise arguments. Corrected trailing
commas. Channel/histogram rerun2/2 PASS in14.28s, session67784 exit0;
.scratch/default-helper-fixed-results.json. vselr plus reductions shard000
now running session49524, .scratch/default-helper-vselr-results.json/.log.
Original failure remains in default-helper-retirement-results.json.
Scoped Python scan on9 files:zero findings; no full analyzer claim.
C++ flag deletion remains unapplied pending remaining dynamic callers.

Default helper cleanup accepted: initial targeted run6/9 PASS, three
argument-tuple regressions corrected; channel/histogram rerun2/2 PASS
(14.28s), vselr+reductions shard000 rerun2/2 PASS (139.62s), session49524
exit0. Original failures retained. Interleave/cast/vexpdif/composition
checks passed in initial batch. Nine Python files scoped checker zero
findings; diff check passes. Removes duplicated strict runs and global
STRICT mutations while preserving default graph/assignment assertions.
Remaining dynamic callers and C++ migration flag still need retirement.

Stride-store domain checker now uses only default assignment/lowering;
removed --strict-only and duplicate lowering. Preserved336 candidate
signatures, pointer/memref equality, nonidentity-subview rejection and391
physical-store assertion. Filter vmi_vmipat_stride_store_live_mask matched
two tests:2/2 PASS in39.58s, session85570 exit0; evidence
.scratch/stride-store-default-retirement-results.json. Scoped Python
checker zero findings and diff check pass. Global migration flag remains.

Constant numerical checker now evaluates default lowering once instead
of duplicating strict mode; all lane/raw-bit/order/cost assertions retained,
reported totals now count actual single executions. Constant and nonsplat
lit2/2 PASS in1.17s (15817 exit0). Memory element-alignment checker removes
--strict and propagation through helper functions; retains18 positive and18
negative probes,1/1 PASS in7.47s (28855 exit0). Evidence:
.scratch/constant-default-retirement-results.json and
.scratch/alignment-default-retirement-results.json. Scoped Python prefilter
zero findings; diff check passes. Global switch still pending removal.

Ensure-mask checker now invokes default direct and assigned lowering
once each. Removed STRICT root override and --default option; synchronized
its lit caller. Independent lane semantics, canonical graph comparison and
no-residual checks remain; ENSURE_MASKS_DEFAULT reports the assigned pass.
Python syntax, scoped prefilter (zero findings) and diff check pass.
Formal run llvm-lit --filter vmi_vmipat_ensure_masks_graphs active at
session35605; .scratch/ensure-masks-default-retirement-results.json/.log.
No pass or commit claimed while the test is running.

Ensure-mask default retirement run completed1/1 PASS; session35605
exit0, result JSON records successful formal lit execution.

Removed migration flags from stride-narrow address probes and zip/unzip
native comparison. Targeted lit stride_narrow_oracle plus zip_unzip shard000
2/2 PASS in44.72s, session26547 exit0;
.scratch/narrow-zip-default-retirement-results.json. All signature, byte
semantics, mutation and selected graph checks retained. Zip shard proves
the changed invocation, not a new full64-shard acceptance. Scoped Python
checker zero findings; diff check passes.

Group-broadcast-load helper now runs default assigned graph validation
and forced-candidate direct emission once each. Removed --default-roots
and the migration flag; synchronized64 lit callers, manifest phases and
contract snapshot to forced-roots/assigned-roots. Candidate IDs/domain
fingerprint unchanged (17952). Shard000 formal1/1 PASS in23.51s,
session84770 exit0; .scratch/group-brc-default-retirement-results.json.
Contract suite13 tests OK in7.932s; scoped Python prefilter zero findings,
diff check passes. This verifies changed invocation/phase contract, not a
new full64-shard acceptance or whole migration completion.

Expand helper retirement: static native checker removes --default and
strict root flag, retains four producer forms, negative-mask and tight-
envelope checks. Formal1/1 PASS in163.73s, session99152 exit0;
.scratch/static-expand-default-retirement-results.json. General layout
checker removes duplicate strict/default root invocation and --default-roots,
keeps --roots as default assignment+lowering+full graph check. Its lit caller
is synchronized; session11350 active,
.scratch/expand-layout-default-retirement-results.json/.log. No general
expand pass claimed yet. Syntax/scoped Python checks pass, zero findings.

Expand retirement follow-up: session11350 terminated with formal lit failure
in359.50s because FileCheck still required the removed strict_roots field.
The checker itself completed5088 default roots,20352 semantic cases and
3171480 graph nodes, physical/root_native/semantics PASS. Removed that stale
assertion. Replayed the original EXPAND_LAYOUT line from
.scratch/expand-layout-default-retirement.log through FileCheck against the
updated test: exit0. This is assertion replay, not a fresh full lit pass.
The skipped second RUN was executed separately with
`python3 test/lit/vmi_new/Inputs/check_vmipat_expand_unassigned.py <build>/tools/pto-test-opt/pto-test-opt --workdir .scratch/expand-default-unassigned-final`
and FileCheck --check-prefix=UNASSIGNED: session68479 exit0,
EXPAND_UNASSIGNED PASS signatures=336; log
.scratch/expand-default-unassigned-final.log. Static formal1/1 PASS remains
as recorded above. Scoped Python syntax/compliance zero findings and
`git diff --check` pass. Only test invocations/assertions and this audit
changed; no layout-fold pass or product behavior changed. The referenced
cross-layer-sync.md and testing-and-examples.md files are absent in this
worktree; applicable project skill guidance was read instead.

Default-path retirement continued for iota, VMULL and dense group_load.
Iota removes --default and its duplicate strict invocation; preserves10044
finite-layout graphs,1836 layout-free signatures and4 corruption controls.
Formal iota contract1/1 PASS161.90s, session27669 exit0.
VMULL assigned roots now run without migration override; deleted the
strict_unassigned implementation identical to default_gate. Keeps18 rules,
both predicate forms, layout-free assignment, physical sharding, six real
load/vmull/store LLVM kernels and mutation checks. Formal1/1 PASS11.53s,
session38341 exit0. Summary now records assigned instead of strict_assigned;
no caller depends on the removed duplicate strict_unassigned field.
Dense group_load removes four override arguments while preserving forced
and natural selection, graph/address oracle and envelope checks. Shard000
formal1/1 PASS68.61s, session53066 exit0; this is invocation regression,
not a new64-shard acceptance. Commands used llvm-lit -v -j1 <build>/test/lit
--filter with vmi_vmipat_iota_contract.pto, vmi_vmipat_vmull_full.pto and
group_load_dense.shard-000-of-064.pto respectively. Evidence .scratch/
iota-default-retirement-results.json, vmull-default-retirement-results.json,
group-load-dense-default-retirement-results.json and matching .log files.
Changed Python syntax/scoped compliance zero findings; git diff --check
passes. No native/product implementation changed; global migration switch
still pending remaining caller cleanup and final deletion/build checks.

Group-store default retirement in progress: exact root_verify now performs
forced emission and natural assignment/composed lowering once each without
the migration flag. Removed --default-roots and synchronized64 shard callers;
summary drops duplicate strict counters. Optimized removes --default and its
duplicate full-domain run, keeping forced/natural graphs and numeric checks.
Packed group-store shares root_verify: synchronized its removed keyword too;
its historical mode labels are not yet retired. Exact shard000 has PASS in
the current lit output. Optimized3472 full-domain test remains running in
session90416; .scratch/group-store-default-retirement.log/results JSON.
Packed shard000 started separately in session43256;
.scratch/group-packed-default-retirement.log/results JSON. No completion or
commit claimed for this batch until both sessions terminate successfully.
Changed Python syntax passes; initial scoped prefilter zero findings before
the packed call-site correction. Final scoped check remains due.

Group-store retirement verification completed: session90416 exit0,
exact shard000 plus optimized3472 full-domain roots2/2 PASS663.14s.
Packed shared-call regression session43256 exit0, shard0001/1 PASS179.70s.
Evidence .scratch/group-store-default-retirement-results.json and
.scratch/group-packed-default-retirement-results.json (logs use the same
prefix without -results). Natural compositions and forced graph checks remain;
exact/packed representative shards do not constitute fresh full64-shard runs.
Final changed Python syntax/scoped compliance zero findings; diff check passes.

Indexed retirement follow-up: removed override arguments from both indexed
checkers, including layout-free helper and non-contiguous assigned composition.
Updated obsolete documentation that claimed default used handwritten lowering.
Preserved supplied-layout, layout-free and DAG comparison checks. Formal
vmi_vmipat_indexed_memory.pto plus indexed_layouts_default.shard-000-of-064.pto
2/2 PASS85.54s, session66450 exit0; evidence
.scratch/indexed-default-retirement-results.json/.log (log omits -results).
Additional layout-free helper gate vmi_vmipat_indexed_memory_default.pto
started in session87126; .scratch/indexed-unassigned-retirement-results.json
and .scratch/indexed-unassigned-retirement.log. Do not claim its result yet.
Scoped changed Python prefilter zero findings before final docstring update;
syntax/diff checks pass. Indexed batch remains uncommitted pending this gate.
Remaining literal test override producers are check_vmipat_producers.py,
check_vmipat_ensure_layout_native.py and check_producer_shard.py.

Indexed layout-free gate completed: session87126 exit0, formal
vmi_vmipat_indexed_memory_default.pto1/1 PASS248.54s, including both
--default DAG and --unassigned RUN lines. Together with the previous2/2
scoped regressions, the changed indexed invocations are verified. Final
Python syntax/scoped prefilter zero findings and diff check pass. This is
not fresh full non-contiguous64-shard coverage or hardware validation.
Producer cleanup audit found duplicate assignment in default mode: current
counters expect2 assignments and3 semantic lowerings per selected rule;
removal must retain direct plus assigned checks and adjust these to1 and2,
including semantic summary fixtures (2106 becomes1404 for702 keys).

Producer override retirement in progress: ProducerAcceptance no longer takes
a default-mode parameter or builds --vmi-vmipat-only. Retains direct emission,
pinned graph comparison and one natural assigned lowering; removes duplicate
assigned/unassigned execution. Adapter layout-free helper also runs once,
preserving exact function sets, assigned types and residual checks. Counters
now require1 assignment and2 semantic lowerings per rule;702-key expected
actual_rules becomes1404. Initial contracts failed on an outdated fake
constructor; synchronized it and reran70 tests OK21.500s. Removed unused
RULE_DEFAULT and its obsolete test; phase labels remain historical manifest
names, not alternative product paths. Focused contract rerun session3602.
Real default shard000 and702-key semantic gate are running session2955;
.scratch/producer-default-retirement-results.json and corresponding .log.
Syntax/scoped prefilter zero findings before final comment/constant cleanup;
diff check passes. Batch uncommitted until real gates finish.

Migration switch removed from product code. Deleted requiresVMIPATOnly,
its CLI list, three override conditions and unused CommandLine include.
Catalog root ownership alone now controls generated-contract enforcement;
selected-ID mismatch, read contracts and structural conversion remain intact.
Producer default shard000 +702-key semantics2/2 PASS171.56s (session2955);
ensure forced/natural shard0002/2 PASS127.22s (session95289). Producer contract
suite70 tests OK21.500s; after deleting the obsolete RULE_DEFAULT assertion,
focused12 tests OK8.138s. Historical strict manifest labels remain labels
only; no checker sends the removed product switch.
`ninja -C <build> -j4 pto-test-opt PTOASCompiler` exit0 (session81602),
.scratch/remove-vmipat-switch-build.log; both native tool and Python CLI shared
library relinked, no warning/error matches. Invoking pto-test-opt with
--vmi-vmipat-only=pto.vmi.vadd now exits1 with Unknown command line argument.
Post-build llvm-lit filter vmi_vmipat_(structural_bridge|selected|vmull_full)
|vmi_to_vpto_scf_|vmi_to_vpto_memory_default_selected
|vmi_to_vpto_cmp_predicate_unsupported_invalid:10/10 PASS11.32s,
session11641 exit0; .scratch/switch-removal-native-results.json/.log
(log omits -results). Covers structural ABI/control flow, invalid selection,
read selection and real VMULL LLVM kernels; not a new whole-suite acceptance.
Scoped prefilter reports only G.FMT.11-CPP on Internals8.cpp:67; inspected
`if ((pure || writeOnly) && ownedRoot) { ... }` has complete braces: nested
parentheses regex false positive. Python syntax/diff checks pass. No ownership,
allocation, external-input parsing or unsafe APIs added; removed branches and
duplicate checks reduce complexity. Full analyzer/whole-goal audit still due.

Post-switch completion audit started at557b06b54 (working tree clean except
scratch before this record). Current-source authority evidence:
- VMIToVPTOPatternInternals9.cpp:60 registers only structural and VMIPAT
  patterns; Internals7.cpp:282 enumerates function/SCF/CF and pack/unpack ABI
  adapters. Semantic emission is OneToNVMIPATPattern, not per-op emitters.
- VMI.cpp:104 includes VMIPhysicalArity.gen.inc; arity_contract.py:345 emits
  getVMIPhysicalArity from shared Python expressions/domain guard. Function
  name survival is not evidence of a handwritten arity fallback.
- VMILayoutPlanner.cpp:898 enumerates catalog relations; :1124 permits only
  ABI return/call endpoints outside catalog, otherwise fails. Cast queries in
  VMILayoutSupportSolverQueries.inc:23 enumerate the same catalog.
- VMILayoutCostModel.cpp:915 rejects semantic relations lacking patternId;
  :1271 prices the generated fragment. Physical op role accounting and
  conversion composition remain shared consumer code, not per-root tables.
- VMIPATCatalog.cpp:186 and :230 are binary/text backend implementations of
  catalog root lookup; neither supplies handwritten semantic alternatives.
These anchors establish current wiring, not full legal-domain or numerical
coverage. Need reconcile every canonical root plus intentional normalization,
unsupported vgatherb/custom-constant boundary, candidate completeness,
multidimensional cost consistency, and end-to-end evidence before completion.
Started post-switch non-shard VMI regression:
`llvm-lit -v -j4 <build>/test/lit --filter 'vmi_new/.*\.pto$' --filter-out 'shard-'`
892 tests selected; session35476 live, .scratch/post-switch-vmi-unsharded.log
and .scratch/post-switch-vmi-unsharded-results.json. No pass count claimed yet.
This scope includes all selected non-shard tests and differs from earlier
562-test batches; do not combine counts or reuse their completion claim.

Full serialized cost consistency audit: decoded current VMIPATCatalog.bin
with catalog_binary.HEADER/RECORD and catalog_schema.FIELD_NAMES; for each
row independently counted costRoles and compared instructionTotal (excluding
view/scalar), semantic, predicateSetup, interleave/deinterleave, unpack/pack,
merge, memoryReads/Writes/Setups; rejected unknown roles.574092 rows,
12750 distinct role strings,0 mismatches, session94620 exit0. Machine-readable
result .scratch/post-switch-cost-consistency.json. layoutRearrangement is
preserved in costRoles and consumed by physicalKindForRole; it has no dedicated
CatalogRecord integer field. C++ derives scope composition cost from actions.
Scope limit: serialized counters agree with role strings; this does not prove
roles describe intended semantics, whole-scope dedup costs, or final machine
instruction counts. Existing check_vmipat_cost_roles.py runs Python graph-role
unit suites with real ODS, not an independent native solver-cost comparison.
C++ appendPTODSLActions (VMILayoutCostModel.cpp:625) checks role/node length,
instructionTotal, memory counts and view constraints before pricing. Remaining
completion audit must distinguish these checks from semantic/numeric evidence.
Post-switch892-test run session35476 still active;33 PASS messages observed,
no failure messages at observation time. No aggregate completion claimed.

Arity audit:14 Python contract tests (test_arity_generation, test_layout_domain,
test_mask_carriers) pass; actual VMIPhysicalArity.gen.inc exactly matches
arity_contract.render_cpp(),4414 bytes. Found probe-only stale mask carrier
calculation bits*stride rejecting residual strides. Changed its physical-port
query to getVMIMaskPhysicalBitWidth; probe rebuilt exit0 (session93208).
Manual mask<128xb32,layout<contiguous,lane_stride=4>> now emits eight b32
parts. First manual spelling omitted contiguous and correctly failed parsing.
This tool fix is uncommitted: formal regression and scoped check still due.
The --lane-map helper independently retains bits*stride and needs review for
residual logical-lane capacity before claiming the entire probe synchronized.
Product type conversion was not changed.892-test regression session35476
remains live; do not restart or claim completion from partial progress.

Probe mask carrier repair completed: both physical-port and --lane-map queries
now call generated getVMIMaskPhysicalBitWidth; removed independent bits*stride
carrier dispatch input and unused MathExtras include. Lane-map still reports
physical carrier capacity (64 for b32), with lane-stride mappings delegated to
existing mapLogicalLaneToPhysical/mapPhysicalLaneToLogical/isPaddingLane.
Probe rebuild exit0 session68018. New vmi_vmipat_probe_mask_carrier.pto checks
eight b32 parts forN128/stride4 and exact lane/padding mapping forN8/stride4;
existing group-slot mapping plus new test2/2 PASS0.07s session99218 exit0,
.scratch/probe-mask-contract-lit.log. Scoped C++ prefilter zero findings and
diff check pass. Only diagnostic probe changed; no product arity redefinition.
New test is additional to the already-running892-test snapshot, not counted
retroactively in that batch. Full goal remains under audit.

Dead-emitter audit: VMIToVPTO directory pattern classes are now CF/SCF and
pack/unpack structural adapters plus OneToNVMIPATPattern; no old semantic
per-op conversion class found. No ptodsl_trial/ptodsl_pattern/emitExpr/
VMIRuleSolver implementation references in include/lib/tools. Found obsolete
ensure_masks.py documentation naming deleted C++ tables as current domain
sources. Corrected it: specialized recipes precede ensure_masks_residual
(vmipat_gen.py:138-139), which fills missing typed signatures. Local
_physical_bits>32 excludes a specialized recipe, not a legal residual-stride
VMI type. Compared old/new AST after stripping docstrings: executable AST
identical; syntax/scoped prefilter/diff checks pass. No graph regeneration or
additional semantic test needed for comment-only change. Session35476 remains
live with51 observed passes and no observed failures; aggregate result pending.

Native cost validation freshness audit: pto-vmi-data-cost-test and
pto-vmi-mask-cost-test link PTOTransforms separately and were not explicit
targets of the earlier switch-removal build. Started
`ninja -C <build> -j2 pto-vmi-data-cost-test pto-vmi-mask-cost-test`
in session77576; .scratch/post-switch-cost-tools-build.log. Pattern comment
mtime triggers catalog regeneration (--jobs16 generator observed live), so
build remains in progress; no restart or success claimed. After completion,
run vmi_mask_implicit_cost, vmi_to_vpto_data_layout_cost and
vmi_solver_budget_fallback explicitly to bind evidence to rebuilt tools.
Data-cost test compares all scope-cost dimensions and covers conversion,
fragment ordering, stable ties, continuation-cache observability and solver
budget behavior; these are targeted consumer checks, not all-candidate
semantic-role proof.892-test session35476 remains active (59 passes observed
at this checkpoint); separate native-cost rerun is required even if those
lit entries finish before the new executables are linked.

Cost-tool rebuild found a real stale test dependency: session77576 exit1,
pto-vmi-mask-cost-test referenced deleted kVMIPATPatterns and lacked the
AsmParser header declaring parseType. Fixed by including AsmParser.h and
using public getVMIPATPatterns(). Initial failure retained in
.scratch/post-switch-cost-tools-build.log. Rebuild session73481 exit0,
.scratch/post-switch-cost-tools-build-fixed.log. Explicit rebuilt native
cost tests (vmi_mask_implicit_cost, vmi_to_vpto_data_layout_cost,
vmi_solver_budget_fallback)3/3 PASS0.33s, session52071 exit0;
.scratch/post-switch-native-cost-results.json/.log (log omits -results).
Scoped C++ prefilter zero findings; diff check passes. Existing tests suffice
for API compile repair; no new test that merely mirrors implementation.
Whole892-test run session35476 continues separately; no complete result yet.

Lit dependency audit found pto-vmi-pattern-probe registered in lit.cfg.py and
used by existing/new lane-map tests but absent from PTOIR_TEST_DEPENDS.
Added it to test/lit/CMakeLists.txt so check-pto builds a current probe instead
of relying on a previous executable. Existing CMake tree reconfigure exit0
(session98155), .scratch/lit-probe-dependency-configure.log. `ninja -t query
 test/lit/CMakeFiles/check-pto` now includes
`|| tools/pto-vmi-pattern-probe/pto-vmi-pattern-probe`. Scoped prefilter zero
findings, diff check passes; no extra semantic rerun for a build-edge-only
change. Post-switch regression session35476 remains live;128 observed passes
at this checkpoint, no observed FAIL lines. Completion still unproven.

Post-switch non-shard regression completed: session35476 exit1,
889 PASS/3 FAIL out of892,2827.63s. Failures: producer_default_controls
expected13 tests after obsolete RULE_DEFAULT test removal (actual12 OK);
mask_remat and residual_mask_shard_controls imported removed STRICT through
check_vmipat_residual_masks. Fixed count assertion and removed residual
checker's indirect flag/import (historical root-mode labels retained).
Producer controls focused1/1 PASS8.23s session50989 exit0,
.scratch/producer-controls-count-fix-results.json/.log. Residual controls and
mask_remat show PASS in ongoing session70882; residual shard000 still running.
Evidence .scratch/residual-mask-switch-fix-results.json/.log. Original full
result stays889/3, never rewritten as892/0. Changed Python syntax/scoped
prefilter zero findings, diff check passes. Search test/tools Python/PTO
found no remaining STRICT imports/calls or literal removed-switch arguments.
Batch uncommitted pending residual shard completion.

Residual fix session70882 completed exit0: controls, mask_remat and
residual-mask shard000 all PASS (3/3). All three original failures now have
focused passing reruns; this is full-run889/3 plus separate repair evidence,
not a new full-suite run. Residual shard verifies direct and assigned paths.

Manifest/current-catalog reconciliation: decoded574092 binary rows and compared
all15 committed manifests. Ten pattern-ID manifests have zero missing IDs:
ensure_layout_graphs53121,group_broadcast_load17952,group_load_dense16320,
group_packed_store8352,group_store_exact_graphs22272,indexed_layouts_default15052,
producer_rules60531,reductions_graphs106695,residual_mask_matrix23556,
zip_unzip_graphs19836. Evidence .scratch/post-switch-manifest-catalog.json.
Five remaining manifests use semantic signatures/hashes, not pattern IDs:
channel_split_matrix400,ensure natural/forced49075 each,
group_broadcast_load_unassigned1632,producer_unassigned931. Their direct-ID
nonmatches are expected and cannot be called missing graphs or validation.
Historical result JSONs were inspected: migration-remaining-current-results
contains exactly12 families x64 PASS shards (768); producer-full-fixed-results
contains64 producer_rules +64 producer_default +1 control PASS; packed-full-
fixed-results contains64 packed PASS. These are historical scopes predating
switch deletion. Recent changed-helper representative reruns validate changed
invocations but do not turn these old runs into new full-domain executions.
No new numerical or signature-completeness claim follows from ID membership.

## Channel default-path coverage after migration-switch removal

At baseline `ff367f290`, the channel manifest contains 400 semantic cells,
not catalog IDs. `check_channel_matrix_shard.py::cell_id` joins element,
channel count, N and layout. Its domain covers C=2/4 only; it is not evidence
for all legal channel counts. The full 64-shard run passed (173.92s):

```sh
<LLVM>/llvm-lit -v -j4 <build>/test/lit --filter 'channel_split_matrix.shard-' -o .scratch/post-switch-channel-full-results.json
<LLVM>/llvm-lit -v <build>/test/lit --filter 'vmi_channel_all_counts.pto' -o .scratch/post-switch-channel-types-results.json
```

The large-channel test previously covered only i8/f16/f32. It now enumerates
all 25 STORAGE_BITS types: 13 legal C>=8 shape triples, split and merge,
650 cases. The separate trial reported `CHANNEL_ALL_COUNTS triples=13
cells=650 assignment=pass lowering=pass lanes=pass no_vmi=pass`; the formal
lit test also passed. Each case runs default layout assignment and lowering,
then checks emitted physical interleave/deinterleave SSA against independent
lane identities. Only the type domain is shared with the generator; the
oracle does not import channel patterns/tree code. This proves the tested
large-channel unassigned signatures, not every possible assigned layout or
device execution. C=2/4 shard checks compare actual physical IR across pass
paths; equality alone is not an independent numerical oracle.

An initial anchored lit filter matched no tests (exit2); corrected filter
above executed one test successfully. Scoped Python compliance scan returned
zero findings after correcting the checker API call to use Path objects;
`git diff --check` passed. No product behavior or LayoutFold pass changed.

## Channel complete-count oracle and signature reconciliation

Extended the actual assignment→lowering lane oracle from C>=8 to every legal
C>=2: 21 shape triples × 25 types × split/merge = 1050 cases. Initial execution
failed at merge C=2,N=2,f8E4M3 because the checker assumed contiguous ABI, while
the solver legally selected deinterleaved=2 and returned the input registers.
The checker now reads the assigned boundary layout, maps physical streams to
logical lanes independently, and lowers that exact assigned module. It accepts
contiguous or explicit D2/D4 and rejects unknown layouts. No product change.
Formal lit `--filter vmi_channel_all_counts.pto` passed 1/1 in 220.53s;
`.scratch/post-switch-channel-all-counts-fixed-results.json` records success,
and `post-switch-channel-all-counts-results.json` retains the original failure.
Scoped changed-code compliance and diff-check passed.

Direct decoding of the current VMIPAT04 binary catalog (574092 rows) using its
schema yields `.scratch/post-switch-signature-links.json`:
- producer_unassigned: all 931 signatures reference existing representatives
  and 60531 existing candidate IDs; this checks references, not hash semantics.
- ensure_layout forced/natural: exact equality of 49075 signature keys derived
  from catalog source/result types, spanning 53121 candidates; no missing/extra.
- group_broadcast_load_unassigned: exact equality of 1632 signature keys,
  spanning 18062 catalog candidates. The older candidate manifest contains
  17952 IDs: 110 extra group_e2b_load candidates need separate evidence review.
  An initial scratch mapping incorrectly treated serialized contiguous_memref
  descriptors as pointers; corrected mapping recognizes the descriptor prefix.
These membership checks are not substitutes for current full execution or
independent semantics. No LayoutFold restored; migration goal remains active.


## 2026-11-19: restore the existing solver objective

User requirement: migration must preserve the cost model. A changed case is
acceptable only with evidence of a previously omitted charge; candidate expansion
or prioritizing instruction count is not sufficient justification.

Commit 324b25ef5 changed the comparison from rearrangements first to
instructionTotal + intrinsicRearrangements first. The current correction restores
rearrangements, memory, couplings, compute-visible lane strides, stride-factor sum,
and materialization position. The pilot upper bound now uses rearrangement cost;
the instruction-count pre-transition pruning was removed because it is not a valid
bound for this objective. Instruction counts remain diagnostic fields.

PTOASCompiler and pto-vmi-data-cost-test rebuilt successfully. The existing native
cost test passed. The two unchanged packed-cast lit cases now produce 1 PASS and
1 FAIL (.scratch/restore-cost-lit.log): bf16x2_direct_load_vcvt passes, proving its
previous failure depended on the changed objective. f4x2_to_bf16x2 still selects
LS2 -> D2 rather than the expected D4 path. This residual is not accepted as a
missing-charge correction: the migration also added packed LS2/D2 candidates and
paired stores, and their equivalence to the original candidate/cost contract
still needs investigation. No FileCheck expectations were changed.

The generic compliance script could not finish because it traversed an existing
untracked .scratch symlink outside the checkout; this is not a passing compliance
result. git diff --check passed. No commit made for this incomplete repair.

## 2026-11-19: accepted packed widening selection change

Follow-up investigation corrects the unresolved candidate-expansion hypothesis
above. The old legal cast table already contained 8->32 LS2->D2 (origin/main
VMILayoutSupportTables.inc:241; 324b25ef5^ VMILayoutSupportCastTables.inc:152).
The old cost graph also charged the full D2 store as memory writes without
standalone interleaves (324b25ef5^ VMILayoutCostModel.cpp:1751). This is not an
omitted-charge correction. The original regression was written for the preferred
C->D4 assignment (origin/main VMILayoutSupportTables.inc:193 and
VMILayoutAssignment.cpp:691). With candidates competing equally, current LS2->D2
has zero standalone rearrangements, while the current full D4 store has two.
The historical D4 store expected by this test used four interleaves and four
single stores; current D4 lowering also changed to paired stores.

The user explicitly accepted this selection change after that explanation.
Updated vmi_f4x2_to_bf16x2_vcvt_llvm.pto to describe N=256 without a misleading
D4 function name and check two UNPK_B8 loads, P0/P2 conversion pairs, their SSA
connections to two INTLV_B32 stores, LLVM byte offsets 0/512, and absence of
standalone vintlv. The input remains unassigned and runs the real CLI assignment
and lowering pipeline. No cost-model changes in this update.

Validation: llvm-lit -j 2 -v on the existing vmi_bf16x2_direct_load_vcvt_llvm.pto
and vmi_f4x2_to_bf16x2_vcvt_llvm.pto: 2 PASS / 0 FAIL, 1.84 seconds. This is focused
IR regression evidence, not runtime numerical validation or a full-suite pass.


## 2026-11-19: charge layout routing inside memory and reduction patterns

User authorized fixing analogous omitted charges without changing the solver objective.
Changed only explicit graph roles in group_store, group_store_exact, group_store_packed,
group_load, group_slot_load, memory_basic and reductions. Exact/stream row selectors
and their index vectors are layoutRearrangement; independently loaded or reduced
payload assembly is merge. Reduction arithmetic remains semantic. Slot-to-contiguous
mask/data routing and lane-stride store block extraction are charged as routing.
No graph operands, instructions, memory envelopes, or candidate gates were changed.
No solver or FileCheck edits are included in this repair.

Reviewed remaining semantic vselr/interleave sites by their use: channel split/merge,
logical gather/interleave, compress/expand and prefix computation implement root
semantics; bf16 zero-bit insertion implements numeric widening. They are not
automatically reclassified by physical opcode. Group broadcast's logical replication
stays semantic. This audit does not establish every existing role in the catalog is
correct; those purposes must continue to be checked at each graph's call site.

Validation commands (from this worktree, using the existing build-recon):
- `ninja -C <build> -j4 PTOASCompiler pto-test-opt`: success; final generation
  reports 574092 rules, 702 ops, 256.409 seconds. Both native entrypoints rebuilt.
- `python test/lit/vmi_new/Inputs/check_vmipat_cost_roles.py <build>/tools/pto-test-opt/pto-test-opt`:
  34 tests pass, including exact-store extraction, stream-row extraction, slot-load
  merge, and reduction semantic-versus-result-placement checks.
- CLI fa4_vsstb_cast_layout_opt with `--pto-arch=a5 --pto-backend=vpto --emit-vpto
  --vpto-scheduler=off`: 4 vcvt, 4 vpack, 4 vsstb, no vselr/vsts. Earlier output
  contained 252 vselr and 256 point writes. Evidence `.scratch/cost-role-fa4.mlir`.
- First synchronized 422-test run: 361 pass / 61 fail, 305.39 seconds. Failures
  stop at FileCheck layout/sequence expectations. This cannot be compared directly
  with the earlier 416/6 run: that run used stale pto-test-opt. No claim is made
  that all 61 differences are explained or accepted. Final-version run recorded below.
- Generic compliance entrypoint is blocked by a pre-existing untracked scratch
  symlink outside the repository. Calling its same scan functions on the eight
  changed Python files reports zero findings; `git diff --check` passes. No new
  control flow in production patterns; Python/license rules apply, C++/CLI/ODS API
  changes are unnecessary for role metadata only. No runtime numerical validation.

Final synchronized run: `llvm-lit -j8 -v -o .scratch/cost-role-lit-final-results.json
<422 build-tree paths from .scratch/original-vmi-lit-paths.txt>`: **365 PASS / 57 FAIL**,
300.36 seconds. All 57 first failures are FileCheck expected-layout/sequence mismatches;
this is not proof that all subsequent pipelines succeed. Logs and JSON are in
`.scratch/cost-role-lit-final*`. No expectation was relaxed. Outstanding work is to
attribute each remaining selection difference before accepting it; the earlier six
CLI failures were not a synchronized full-suite baseline. No commit made while
these regressions remain unresolved.


### Synchronized role-only baseline investigation (2026-11-20)

The earlier 416 PASS / 6 FAIL result used a stale pto-test-opt and must not be
used as a role-change baseline. A controlled comparison now uses the current
native objects, including the restored solver objective, for both versions.
Only the seven modified pattern Python files are restored from HEAD in a scratch
copy of the generator. No product source or test expectation is changed.

Reproduction and evidence are under `.scratch/cost-role-ab/`:
- `generator/vmipat_gen.py --ods-json <build>/vmipat/PTOOps.json --jobs 16
  --arity-output catalog/VMIPhysicalArity.gen.inc --output catalog/VMIPATPatterns.gen.inc
  --binary-output catalog/VMIPATCatalog.bin
  --representation-metadata-output catalog/VMIPATRepresentationMetadata.gen.inc`
  produces 574092 rules / 702 ops in 196.97 seconds (`generation.log`).
- Arity, pattern declarations, and representation metadata are byte-identical
  to the current generated files. The binary catalog supplies the changed roles.
- `python3 .scratch/cost-role-ab/run_baseline.py <build>` links a scratch
  compiler library and pto-test-opt using the existing native objects and the
  baseline catalog assembly object. Actual link argv are in `link-commands.json`.
  The pto-test-opt archive's original catalog member is not selected because
  the baseline object already defines the catalog symbols. The CLI uses a
  scratch Python tree containing the baseline compiler library.
- The original 422 lit tests run with these tools: **345 PASS / 77 FAIL**, 283.50s.
  Current corrected-role result: **365 PASS / 57 FAIL**, 300.36s.
  `baseline-results.json`, `baseline-lit.log`, and `transitions.json` establish
  **20 FAIL→PASS, 57 FAIL→FAIL, 345 PASS→PASS, zero PASS→FAIL**.
  This establishes test-status attribution, not numerical equivalence or
  correctness of every role classification.
- Of the 57 remaining failures, 50 have identical FileCheck diagnostic tuples
  (source line, column, message); seven fail at changed checks. See
  `diagnostic-comparison.json`. Identical diagnostics do not imply identical IR.

Concrete observations:
- `vmi_to_vpto_group_store_slots1_1pt` and
  `vmi_to_vpto_gather_chunk_sweep_i32_i32`: focused before/after compiler runs
  return zero and produce byte-identical output. Missing integer vbitcast views
  in the former and intervening PAT_VL1 instructions in the latter therefore
  predate these role corrections. Semantic acceptability remains unproven.
- `vmi_layout_assignment_group_reduce_s32_store`: baseline already selects
  contiguous generic reduction, not the D4 native reduction expected by lit.
  Role correction changes compact output plus stream store into slots=1 output
  plus exact point store. Compact result placement contains seven vdup and seven
  vsel operations previously marked semantic; slots=1 returns separate results.
  The absence of the expected D4 selection predates this correction and still
  needs independent candidate/cost analysis. Before/after IR is retained here.
- Additional bulk first-failing-stage reruns were stopped after the full-suite
  baseline supplied the test-status comparison; their partial files are not a
  complete comparison and must not be reported as one.

No solver changes, test expectation updates, or commits were made during this
investigation. Next work should explain pre-existing selection/lowering
mismatches, especially the native reduction candidate, before changing tests.

### Native D4 reduction selection investigation (2026-11-20)

Investigated `vmi_layout_assignment_group_reduce_s32_store.pto` with a scratch
native probe linked against current `libPTOTransforms.a`, `libPTOIR.a`, and the
current catalog. No product code, solver objective, or FileCheck changed.

Reproduction artifacts: `.scratch/reduction-cost/{probe.cpp,compile.sh,link.sh,
input.mlir,cost.out,cost.err}`. Input was obtained with
`pto-test-opt test/lit/vmi_new/vmi_layout_assignment_group_reduce_s32_store.pto
-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment`.
Compile with `bash .scratch/reduction-cost/compile.sh`; run `link.sh` from the
canonical build directory, then run
`.scratch/reduction-cost/probe .scratch/reduction-cost/input.mlir`.
The probe enumerates real relations and appends reduction and store relations
using `appendVMILayoutPhysicalRelation`, fixing function input representations
to contiguous in the plan without pinning their IR operand types.
An initial experiment explicitly annotated the operand types and restricted
relation enumeration to 9 candidates; that was not the original test input.
The corrected unannotated input enumerates 103 reduction and 26 store relations.
Scratch compile failures (unused helper under `-Werror`, then unavailable
`parseAttribute` declaration) were corrected; final compile/link/probe exit 0.

| Complete reduction → store candidate | Rearrangements | Memory writes / setups | Semantic actions | Counted instructions |
| --- | ---: | ---: | ---: | ---: |
| `group_reduce_addf_f32_c_g8s1ls1_256` → `gstore_exact_f32_num_groups8_slots1_lane_stride2_g8_ptr_8` | 0 | 8 / 0 | 24 | 57 |
| `group_reduce_addf_f32_d4_g8s0ls1_native_vcgadd_256` → `gstore_f32_g8s8_stream_8` | 8 | 2 / 1 | 7 | 19 |
| `group_reduce_addf_f32_c_g8s0ls1_256` → `gstore_f32_g8s8_stream_8` | 14 | 2 / 1 | 38 | 100 |

The native D4 fragment itself has zero rearrangements; its 8 conversion actions
are four data and four predicate deinterleaves. The contiguous slots1 fragment
returns each group result as a separate part, so no result placement is needed.
`VMILayoutConflictSolver.cpp::compareVMILayoutScopeCosts` compares rearrangements
before memory, and does not rank by `instructionTotal`. Thus the measured current
choice is consistent with the retained objective; D4 is present and strictly
loses on its first dimension. These are cost-model action counts, not simulator
latency measurements. The old lit's forced D4 expectation is inconsistent with
these available candidates and the current objective. The controlled role-only
baseline also failed that expectation before this round of charge corrections;
this experiment does not establish which historical change first invalidated it.
No test expectation was updated pending user review.

### Per-block BF16 group-max failure isolation (2026-11-20)

Re-ran `test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto`
with `-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -pto-validate-vmi-layout-ir`, using both the canonical
`build-recon/tools/pto-test-opt/pto-test-opt` and the controlled pre-role catalog
binary `.scratch/cost-role-ab/build/tools/pto-test-opt/pto-test-opt` described
above. Both commands exited 0. Outputs are saved as
`.scratch/reduction-cost/max-{before,after}.mlir` (stderr alongside them).
`diff -u` exited 0: the entire assigned IR is byte-identical, not merely the
first FileCheck diagnostic.

The first mismatch is test line 84: expected `extf_bf16_to_f32_d2_256`
(D2 -> D2), actual `extf_bf16_to_f32_d2_d4_256` (D2 -> D4). The actual
reduction still consumes D4, choosing `group_reduce_maxf_f32_d4_g8s1ls1_256`,
followed by group-slots1 truncf and group broadcast. Thus this case is not an
instance of the preceding contiguous group-add selection. The cast source
(`tools/vmipat-gen/patterns/cast.py:442,708,918`) defines both the selector-based
D2 -> D4 widening and the same-layout BF16 interleave construction. Their
availability alone does not prove the global plan optimal.

This isolates the failure from this round's action-role corrections. It does
not establish when the older expected plan ceased to win, nor prove the native
max candidate's complete downstream cost. No production code or FileCheck
expectation was changed; those historical/whole-chain questions remain open.

#### Completed whole-chain comparison

The follow-up `.scratch/reduction-cost/max-probe.cpp` parses the saved assigned
IR, removes ensure operations by forwarding their operands, removes selected
IDs and type layout pins, then re-enumerates the real relation provider. It
reconstructs the selected plan from the saved IDs and prices the entire graph
with `appendVMILayoutPhysicalRelation`, including implicit operand conversions.
All unrelated choices stay fixed. The reduction/cast/broadcast domains have
103/8/99 relations; enumerating native extrema candidates against every cast
and broadcast relation yields 3168 priceable combinations. This is a local
whole-graph comparison, not a proof of global optimality over unrelated ops.

| Plan | Rearrangements | Reads+writes+setup | Couplings | Compute-visible strides | Stride sum | Counted instructions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actual D4 generic, slots1 cast/broadcast | 4 | 5 | 4 | 0 | 8 | 408 |
| Native D4 vcgmax, C->LS2 cast, slots8/LS2 broadcast | 4 | 5 | 4 | 0 | 10 | 121 |
| Native chain with test-expected D2->D2 extf | 6 | 5 | 6 | 0 | 10 | 122 |

Both first two plans' common stride sum is 8 from the two final LS4 FP8
results. The native chain adds 2 from the BF16 scale cast result. Slots1
keeps only lane 0 of each carrier, so its cast result has no stride; its
broadcast operand can acquire stride2 through a zero-instruction layout view.
`sumLaneStrideFactors` counts producer value layouts, not consumer use layouts.
The compute-visible-stride rule excludes cast-produced values in both plans.
Consequently the existing comparison at `VMILayoutConflictSolver.cpp:485`
prefers slots1 at the stride-sum tie-break. Instruction counts do not participate.
The source action roles are consistent with purpose: per-group reduction and
broadcast are semantic computation, while converting D2 to D4 is rearrangement.
No missing charge was demonstrated here.

A second check feeds the actual and native alternatives into the real
`solveVMILayoutConflictComponent`, keeping other ops single-choice. It returns:

```
PAIR_SOLVER
group_reduce_maxf_f32_d4_g8s1ls1_256
truncf_f32_to_bf16_g8s1_rounding_r_saturate_nosat_8
group_broadcast_bf16_g8s1ls2_to_c_256
```

Commands: `bash .scratch/reduction-cost/max-compile.sh`; run
`max-link.sh` from build-recon; then
`.scratch/reduction-cost/max-probe .scratch/reduction-cost/max-after.mlir >
.scratch/reduction-cost/max-cost.out 2> .scratch/reduction-cost/max-cost.err`.
Final compilation/link/probe exited 0; stderr is empty. Initial scratch compile
rejected unspecified SmallVector inline capacity for large records; explicit
capacity fixed it. No production source was edited.

The first FileCheck failure and subsequent native-max expectation now have
separate concrete explanations: direct D2->D4 avoids two conversion actions;
slots1 wins the retained stride tie-break against the best native chain with
other choices fixed. This is not evidence of missing native support or a new
role-accounting regression. Updating the test would acknowledge these existing
policy consequences; changing selection to favor native solely for 121 versus
408 counted instructions would change the objective and is outside this task.

### Current upstream baseline correction (2026-11-19)

User explicitly requested current mainline as baseline. `git ls-remote --symref origin HEAD refs/heads/master refs/heads/main` reports HEAD -> master at `3ffcf6c7e2046641db64be9346d3885ddd6ad701`. `git fetch origin main` fails (no such remote ref); `git fetch origin master` succeeds. Local origin/HEAD -> origin/main is stale. Neither migration checkpoint 324b25ef5 nor local origin/main is the requested baseline.

At this exact master revision, `test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto` expects contiguous load/extf, contiguous group_reduce_maxf -> group slots1, and contiguous broadcast. These are source test expectations, not newly reproduced binary output. The migration test's native D4 expectation is not current upstream's expectation.

Concrete migration discrepancies:
- `lib/PTO/Transforms/VMI/Layout/VMILayoutCostGraph.h:131` charges Compute actions in total and weights scoped actions. `VMILayoutCostOperations.cpp:47,541` explicitly charges group reduction arithmetic; `:1375` charges replicated carrier arithmetic beyond a common dense baseline. Current migration `lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp:184` excludes all Semantic actions from total. Restoring comparator order alone did not restore current upstream cost semantics.
- Upstream `LayoutSupport/VMILayoutSupportTables.inc:208` plus `VMILayoutSupport.cpp:296` allow native D4 -> packet and dense contiguous -> slots1; they do not supply the migration's generic D4 -> slots1 row for this shape. The new row is emitted by `tools/vmipat-gen/patterns/reductions.py:395` and labels row reductions and combines semantic.
- Executed Python using production `arity_contract.data_windows(256,32,layout)` to count each of 8 contiguous groups' carrier intersections: contiguous -> [1]*8, 8 row reductions, 0 combines; D4 -> [4]*8, 32 row reductions, 24 combines. Current pattern excludes these extra arithmetic actions from first-priority cost. This is an added candidate plus lost computation charging, not proof of unchanged mainline semantics.

Earlier 121-vs-408 comparison only compared current candidates and the migration checkpoint's comparator. It does not establish why current upstream selects its plan. Full latest-master build/replay and complete cross-version cost comparison remain unperformed. Do not update lit expectations or claim mainline parity from the role-only A/B. No product or test changes made in this investigation.


### Single-lit current-master replay (2026-11-20)

Scope is exclusively `per_block_bf16_group8_quant_vmi_opt.pto`. Earlier advice
above to accept the changed expectation is withdrawn: it did not compare the
requested current master and did not establish unchanged cost semantics.

Built unmodified `origin/master` 3ffcf6c7e2046641db64be9346d3885ddd6ad701
in `.scratch/current-master-3ff/{source,build}`; resumed Ninja after interrupted
sessions. `build-final.log` records successful completion. Both versions use
identical input modules (comparison strips comments/blank lines).

Commands (from this worktree):

```sh
.scratch/current-master-3ff/build/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -pto-validate-vmi-layout-ir > .scratch/current-master-3ff/assigned.mlir 2> .scratch/current-master-3ff/assigned.err
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/FileCheck .scratch/current-master-3ff/source/test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto --check-prefix=ASSIGN < .scratch/current-master-3ff/assigned.mlir
/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -pto-validate-vmi-layout-ir > .scratch/current-master-3ff/migration-assigned.mlir 2> .scratch/current-master-3ff/migration-assigned.err
```

All three exited 0. Mainline actually selects contiguous load/extf/reduction,
matching its ASSIGN checks. Migration again selects D2 load, D2->D4 extf,
generic D4->slots1 reduction. Migration output SHA256 is
`09b419a4aea22ae3b4e556b24104c1710a2b72b499a9f0e56839899b6f6dc402`,
identical to the earlier role-isolation result.

Scratch `plan-price.cpp` reads the actual assigned layouts, records consumer
port layouts before removing ensures, enumerates real provider relations, and
prices the reconstructed full plan using appendVMILayoutPhysicalRelation.
Mainline requires passing observed polymorphic layouts to its provider; the
initial attempt without that failed to find truncf. Explicit SmallVector
capacity also fixed an initial scratch compile error. Final probes succeed.

| Full plan | Cost implementation | total | memory reads+writes |
| --- | --- | ---: | ---: |
| Mainline assigned port layouts | Mainline | 12 | 6 |
| Mainline assigned port layouts | Migration | 3 | 6 |
| Migration actual selection | Migration | 4 | 5 |

Artifacts: `.scratch/reduction-cost/main-plan-main-cost.out`,
`main-plan-migration-cost.out`, `pair-main.out`.
Mainline cumulative total: extf adds 2, group reduction adds 8, bitcast input
conversions add 2. Migration: extf and group reduction add 0, vintlv adds 1,
bitcast input conversions add 2. These totals do not implement the same model.

`pair-main.cpp` puts both sets of real per-op candidates into the existing
migration solver (4096 frontier / 16384 transitions). It selects contiguous
load/extf/reduction at total 3, not the actual full-domain D4 plan at total 4.
It may use the LS2 broadcast input through a free view; this does not affect
that distinction. Thus the full-domain D4 result cannot be explained by the
final comparator preferring it over the mainline port combination. Search
fallback tracing is being checked separately; this table alone does not prove
which search stage discarded the cheaper plan.


Final search trace: a scratch copy of migration VMILayoutConflictSolver.cpp
adds only one stderr line immediately before returning the validated pilot.
It is compiled and linked ahead of the canonical transforms archive into
`.scratch/reduction-cost/trace-opt`, using the actual pto-test-opt link command.
An initial reuse of the smaller probe link omitted MLIR pass libraries and
failed; using `ninja -t commands pto-test-opt` corrected the scratch link.
No canonical object, source, or executable was replaced.

Running trace-opt with the same single-lit command exits 0 and reports:

```text
AUDIT fallback reason=1 transitions=16384 pilot-total=4
```

Reason 1 is TransitionBudgetExhausted. Trace output is byte-identical to the
canonical migration output. This closes the direct selection cause: exact
search exhausted its transition budget and returned the pilot's D4 plan.
The contiguous plan is still legal and has lower current primary cost (3 vs
4); the narrowed-domain solver actually selects it. Therefore the changed
output is not evidence that the comparator considers D4 globally cheaper.

Two independent migration issues are established: (1) bounded full-domain
search returns a poorer pilot plan for this input, and (2) current-master cost
semantics were not preserved (verified reduction compute removed from total,
and different intrinsic accounting). New generic D4 reduction candidates
also enlarge the domain and make the omitted compute significant (32 row
reductions plus 24 combines vs 8 row reductions in contiguous).
Do not change this lit's expected output to bless the result. Preserve the
mainline objective while repairing its VMIPAT cost representation, and repair
candidate/search handling so the legal cheaper contiguous alternative is not
lost to this fallback. Merely counting all instructions or increasing limits
would not establish a semantic-preserving fix. This investigation did not
change product code or test checks, and only ran this lit's ASSIGN pipeline;
it does not claim the VPTO RUN line or the broader lit suite passed.

### Why current master finishes but migration exhausts (2026-11-20)

Scope remains only `per_block_bf16_group8_quant_vmi_opt.pto`; baseline is
`origin/master@3ffcf6c7e2046641db64be9346d3885ddd6ad701`.
Scratch tools copy each solver, print phase/domain/frontier/transition counts,
and link against that version's existing libraries. Product sources unchanged.
Commands: `.scratch/reduction-cost/{main,migration,live,order}-stages-opt
 test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto
 -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
 -vmi-layout-assignment -pto-validate-vmi-layout-ir` (joined on one line).
Logs and IR are `.scratch/reduction-cost/<variant>-stages.{err,mlir}`;
compile/link scripts are beside them. All four invocations exit 0; migration
variants use validated pilot fallback, so exit 0 does not mean exact completion.

| Exact-search observation | Current master | Migration |
| --- | ---: | ---: |
| load domain | 4 | 10 |
| extf domain | 6 | 13 |
| create_mask domain before reduction | 4 | 11 |
| group_reduce_maxf domain | 2 | 103 |
| group_broadcast domain | 3 | 99 |
| frontier entering reduction | 48 | 1045 |
| transitions before reduction | 76 | 3421 |
| exact result | finishes entire component at 331 | fails inside reduction at 16384 |

Migration expands scalar broadcast's 11 layouts before the compute chain;
master delays broadcast until after vmul. Master's `getTopologicalOrder()` sorts
all predecessor lists by producer depth; migration only defers isolated roots
for single-result consumers, explicitly excluding multi-result vintlv.
Single-variable scratch `order` uses master's depth ordering with migration's
unchanged domains/cost/state merging: frontier before reduction becomes 95
(exactly 1045/11); reduction takes 95*103=9785 transitions, reaches 10095;
group_broadcast reaches 13374; next mask reaches 14705; vmul exhausts 16384.
Thus ordering amplifies the problem, but correcting it alone is insufficient.
The much larger relation domains still exhaust the same budget.

Single-variable scratch `live` substitutes master's live-value constraint
fingerprint while retaining migration ordering/domains/cost: same 1045 states,
same reduction-stage exhaustion. This missing merge refinement does not explain
this particular first exhaustion. Do not claim it fixes this case.

Cost semantics additionally differ as documented above (same mainline plan
prices 12 vs 3). No isolated cost-model intervention was run here, so its share
of the transition increase is not quantified. Do not attribute all state growth
to cost pruning, or present this as budget-only behavior with identical tables.
Migration trace IR SHA256 matches the canonical migration output:
`09b419a4aea22ae3b4e556b24104c1710a2b72b499a9f0e56839899b6f6dc402`.
No cost model, lit expectation, or production solver was modified.

### Candidate expansion source (2026-11-20)

The migration is not just a representation change. `patterns/broadcast.py:15`
provides 11 dense layouts (C/LS2/LS4, D2/D4 each with strides 1/2/4, BD2/BD4).
`patterns/reductions.py:491` cross-products those with nine group output
spellings (slots omitted/1/8 times strides 1/2/4), then adds native peers.
For this case the provider dump reports 103 group-max relations: 99 generic
port tuples plus four native vcgmax alternatives with existing port tuples
(D4/BD4 to compact/slots8). There are exactly 99 unique port tuples.
`patterns/group_broadcast.py:117` similarly produces 9*11=99 relations.
Slots=0 in Python means the omitted compact spelling, not an explicit slots=0.

Scratch `domain-dump{,-main}` parses assigned IR, removes ensures and assigned
result layouts, and dumps providers. Output `domain-{migration,main}.out`.
Mainline provider yields three reduction pairs: C->G8S1, D4->G8S8,
BD4->G8S8; broadcast has G8S1->C and G8S8->C/D2/BD2.
These raw provider counts (3 and 4) differ from the preceding solver-stage
counts (2 and 3), which are measured after domain propagation. Do not conflate
the two. The expanded domains include new lowering coverage, layout spellings
with equivalent data placement, and same-port alternative algorithms; the
counts alone do not prove that all 103 are semantically distinct or required.
No product edits or expectation updates were made for this investigation.


### Remove expanded grouped layout pairs (2026-11-20)

User requested deletion of the newly expanded candidates. `patterns/reductions.py`
now registers grouped source/result pairs from current mainline
`origin/master@3ffcf6c7e2046641db64be9346d3885ddd6ad701`:
block-ratio native pairs and the contiguous dense-row fallback. It no longer
crosses every source layout with all group-slot/stride spellings.
`patterns/group_broadcast.py` likewise registers the mainline grouped broadcast
pairs, including the integer low-halfword rows. Ordinary row reductions are
unchanged. Existing native and generic implementations on the same retained
pair remain cost competitors. No solver, cost model, or lit expectations changed.

For the sole target `per_block_bf16_group8_quant_vmi_opt.pto`, rebuilt provider
output (`.scratch/reduction-cost/domain-after-removal.out`) shows reduction
103 -> 5 candidates (three distinct pairs, two extra native peers), broadcast
99 -> 4. Reduction pairs are C -> G8slots1, D4/BD4 -> G8slots8.

Commands and results:

- `ninja -C <build-recon> pto-test-opt -j 8` and
  `ninja -C <build-recon> libPTOASCompiler.so -j 8`: succeeded. VMIPAT generation
  reports 470028 rules, 702 ops, 154.307 seconds.
  The initial request for the `ptoas` Ninja target failed because the CLI is a
  Python wrapper; its native target is `libPTOASCompiler.so`.
- `llvm-lit -sv <build-recon>/test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto`:
  FAIL at ASSIGN line 84, expected extf D2 -> D2, selected D2 -> D4.
- Running the second RUN command separately with the rebuilt CLI successfully
  emits VPTO; its FileCheck fails at line 121 (expected scale carrier sequence).
  Logs: `.scratch/reduction-cost/remove-expanded-{lit.log,vpto.err,vpto-check.log}`.
- Relinked scratch `migration-stages-opt` against the rebuilt library and ran
  the same assignment pipeline. Reduction now completes at 9438 transitions;
  broadcast completes at 12298; the next mask reaches 15928; vmul hits 16384.
  Thus this deletion removes the reduction-stage explosion but does not yet
  eliminate budget exhaustion. Other domains remain wider (load 10, extf 13,
  masks 11), and no claim of recovered mainline selection is made.
- Full changed-code checker is blocked by an existing scratch symlink escaping
  the repository (`.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py`).
  Its same scanning functions were applied only to the two changed Python
  files; a comment-width issue was corrected. `git diff --check` passes.

The retained pair contract is in Python and drives both support and lowering;
no C++ compatibility table was added. The single lit remains failing, and its
expectations have intentionally not been updated.


### Remove other expanded candidates affecting the group8 quant lit (2026-11-20)

Baseline remains `origin/master` at `3ffcf6c7e2046641db64be9346d3885ddd6ad701`.
The scope is `per_block_bf16_group8_quant_vmi_opt.pto`; no cost model or lit
expectations were changed.

- Removed ordinary-memory BD2/BD4 and D2/D4 × lane-stride registrations, their
  combined-memory module, CMake dependencies and obsolete inventory tests.
  Mainline `VMILayoutSupportTables.inc:239` bounds dense memory to C, lane-stride
  and plain D2/D4. The load domain in this case returns from ten to four.
- Removed f32→f16/bf16 group truncf slots8 stride2→stride4. Mainline cast rows
  contain slots8→slots8 stride2, not this extra pair.
- Bounded `patterns/ensure_layout.py` to the mainline conversion pairs
  (`VMILayoutSupportTables.inc:25`, matcher `VMILayoutSupport.cpp:1828`).
  Realizability by a gather no longer adds a supported pair. Mask residual
  recipes are similarly restricted to explicit layout/granularity rows;
  specialized and residual implementations share that domain.
- Mainline polymorphic mask/broadcast/binary enumeration receives planner-wide
  layouts. An isolated query returning one row does NOT imply contiguous-only
  support. These operators were retained; restricting connectivity prunes their
  propagated domains to the same four layouts as mainline in this component.
- Catalog: 470028→385293 rules. Instrumented full search completes at 2804
  transitions (budget 16384), rather than exhausting at vmul. Reduction retains
  native/generic implementations on identical legal port tuples.
- Assigned layouts now agree with current mainline: C load/extf/reduce/broadcast/
  vmul, group slots1 scale, and LS4 output narrowing. Intermediate ensure-op
  placement and VMIPAT IDs differ. Logs are in
  `.scratch/reduction-cost/remove-other-expanded-{build2.log,stages.mlir,stages.err}`;
  baseline output is `main-candidates.mlir` in the same directory.
- The lit still fails ASSIGN line82 (expects D2 load); separate VPTO FileCheck
  fails line110 for the corresponding DINTLV load. Actual CLI VPTO emission
  succeeds. These expectations were deliberately not updated.
- Python memory inventory/scatter checks: 18 passed. Scoped compliance scan:
  zero findings; scoped `git diff --check` passed.
- `pto-vmi-data-cost-test` passes after replacing combined-layout cache fixtures
  with supported D2→C/LS2 conversions. The fixture still checks key projection,
  coexistence, solver choice, endpoint reuse and cross-block cache visibility;
  it no longer asserts the removed recipe's prefix cost ordering. C→BD2 now
  has a negative support assertion. No production solver/cost code changed.
