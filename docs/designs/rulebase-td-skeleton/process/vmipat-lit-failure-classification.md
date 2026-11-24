# 全量 lit 失败分类与原因追踪

基于 `.scratch/reduction-cost/full-lit-after-domain-cleanup.log`：2289 项，2095 通过、193 失败、1 unsupported；964.70 秒。未修改产品代码、cost model 或测试预期。主线对照基准为 `origin/master` 的 `3ffcf6c7e2046641db64be9346d3885ddd6ad701`。

## 分类口径

分类按首次可见失败，不等同于根因；同一测试后续 RUN 可能未执行。编译拒绝包括负例诊断变化，不可全部算作合法输入回归。FileCheck 布局/选择按失败断言内容分类，其余仍须查看输出。

- FileCheck：布局/选择：106
- FileCheck：发射/其他：53
- Python 检查：7
- 编译拒绝：26
- solver fixture：1

## 已核实的原因

1. `cast_completion_registry`：checker 在 `Inputs/check_vmipat_cast_completion.py:139` 固定要求 7710；当前 cast 注册实际 7630。diff 删除了 `cast.py` 的 grouped slots8 LS2→LS4 注册（80 行差额）；不是编译器崩溃。
2. `cost_roles`：`tools/vmipat-gen/test_cost_roles.py:107` 仍索引 C→block-D2 gather ID；当前 `patterns/ensure_layout.py:29` 的域过滤已排除该关系，因此 KeyError。
3. `operand_composition`：`Inputs/check_vmipat_operand_composition.py:17` 导入已删除 `patterns.memory_combined_layouts`，在执行编译前就失败。另有 `check_vmipat_basic_memory_full.py` 同类残留。
4. 三个 producer/residual control：仍要求 64 个分片入口，文件已删除，glob 返回 0；独立重跑还确认 producer 两组读取已删除的 `vmi_vmipat_producer_default_semantics.pto`、`vmi_vmipat_producers_all.pto`、`vmi_vmipat_producer_semantics.pto` 导致 3 个 FileNotFoundError。producer 合并运行 53 个子测试：2 failure + 3 error；residual 28 个子测试：1 failure。完整输出见 scratch 的 `*-control-diagnosis.log`。
5. `stride_narrow_oracle`：`Inputs/check_vmipat_stride_narrow.py:722` 的求和集合遗漏 `layoutRearrangement`，框架 `vmipat_framework.py:371` 则计入。日志 total=28、分类求和=23、非 view/scalar 节点=28，差额为该分类的 5 个节点；此失败不要求改变成本模型。
6. `solver_budget_fallback`：fixture 以 N=1 f16 的 C/LS2/D4 三种 vabs 关系假定均可定价（`pto-vmi-data-cost-test.cpp:739`）；输入固定 C（:668），D4 分支需要 C→D4。但 `ensure_layout.py:47` 仅允许 f16 N=256 的该转换。已确认 fixture 与收紧后的转换域冲突；不是“搜索再次耗尽”。

## 编译拒绝的下一组证据

- block load/store、combined memory 测试显式固定 block-D 或 D+LS；相关内存注册删除后只剩普通候选，导致 hard-pinned result 拒绝或缺少 operand 转换。这些是确实编译拒绝，不是 FileCheck 格式变化。
- `sitofp_ensure_layout` 显式请求 N=64 f32 C→D2；`channel_split8/merge8` 请求 N=8 f32 D2↔C。当前 `ensure_layout.py:46` 仅允许 N=128/256，因此没有关系；是否应保留这些测试必须结合主线合法域判断，不能恢复全组合来消除失败。
- `group_cast_ensure_composition.pto:24` 请求已删除的 grouped slots8 LS2→LS4 truncf，故 root 本身无关系。
- `block_load_read_safety_invalid` 最后一段是负例：现在先因 hard-pinned result 拒绝，未到原先期望的 read-envelope 检查；不是负例输入被错误接受。

## 主线重放与已定位差异（本轮实测）

基线二进制：`.scratch/current-master-3ff/build/tools/pto-test-opt/pto-test-opt`。
从 `failure-blocks.json` 提取每个失败 RUN 的 `+ .../pto-test-opt ...`，用 `shlex.split` 解析，保留输入及 pass 参数，仅替换可执行文件；每条设置 90 秒超时，4 个进程并发。当前和主线的 argv/exit/stdout/stderr 保存在 `.scratch/reduction-cost/filecheck-replay/`。这不是重新运行完整 lit：只重放失败处的编译命令，不能推断后续 RUN 通过。

- 26 项编译拒绝：24 项主线也拒绝整份输入，2 项主线成功。24 项中可能存在主线更早失败、当前更晚失败，不能据此删除整份测试；详见 `mainline-replay/results.json`。
- 两项 BF16 (`vmi_to_vpto_bf16_same_layout_intlv`、`vmi_vmipat_float_cast_retirement_default`) 在主线追加 `-vmi-to-vpto -verify-each` 后都 exit=0，且无 `pto.vmi.` 残留。当前分别缺少 f32 LS2→bf16 LS2 和 bf16 LS4→f32 LS4 的关系。`cast.py:919` 的 BF16 extf 同布局注册遗漏 plain LS4；`:760` 起的 NaN-relaxed truncf 仅注册 contiguous。主线前者的 `vdintlv` 提取 F32 高半字实现截断，不能笼统归为禁止的布局搬运。主线成功只证明有可执行路径，未证明其全部数值行为。
- 159 项 FileCheck 失败中的 147 项已用 pto-test-opt 双版本重放：39 项除 selected 属性外逐字一致，41 项 VMI 类型/操作序列不同，20 项为完全 lowering 后的输出差异，47 项主线拒绝输入。精确清单分别为 `exact-except-selected.json`、`filecheck-159-signatures.json`。39 项原有断言仍失败，说明它们要求的不是当前主线结果；不能把“与主线一致”扩大为完整端到端测试通过。
- 余下 12 项走 CLI；首次因基线缺少 Python 包失败，随后执行 `ninja -C .scratch/current-master-3ff/build -j4 PTOASPythonPackage` 成功补齐（335 个构建步骤）。重跑后 9 项主线编译成功，3 项因 vload dist_mode/语法差异拒绝；9 项中 `vmi_to_vpto_short_vector_narrow_store` 的失败处 FileCheck 主线通过，其余 8 项主线也不满足当前断言。`cli-results.json` 保存命令与输出。额外重放的 `vmi_short_read_safe_candidate_llvm` 依赖已不存在的 lit 临时输入，不能用这个 CLI 结果判断支持性。

### 两项主线 FileCheck 通过、当前失败的选择差异

`vmi_group_reduce_addi_i16`：主线一条 vcgadd，当前八条 vcadd 加谓词构造，返回 carrier 从 1 个变为 8 个。实际 catalog 同时包含 `group_reduce_addi_i16_c_g8s1ls1_128`（instructionTotal=60）和 `group_reduce_addi_i16_c_g8s8ls2_native_vcgadd_128`（instructionTotal=1）。在 scratch 中把 assignment 输出改为后一 ID 和对应 slots8/LS2 类型后，`-vmi-to-vpto -verify-each` exit=0，确实发射 vcgadd。因此不是缺少 native lowering。当前成本比较只看 rearrangements、memory、couplings（`VMILayoutConflictSolver.cpp:39`），随后比较 lane stride（:485）；两图前三级均为 0，slots1 的 stride1 胜过 native 的 stride2。总指令数不参与排序。主线实际结果为 slots8/LS2。根因已找到：主线 `Layout/VMILayoutCostOperations.cpp:541` 用 `getGroupReductionComputeCount` 添加 Compute 动作，compact 分支按每组归约计 8，native 分支计 1；`Layout/VMILayoutCostGraph.h:154` 将 Compute 累加到 total。当前 `VMILayoutCostModel.cpp:37` 已没有 Compute 枚举，归约图全用 semantic，total 均为 0。因此不是主线原本就平价，而是迁移漏掉原有计价语义后才进入 stride 比较。恢复这一语义与另加指令数优化目标是两回事。

`vmi_vmipat_stride_load_alignment`：主线两条 vsldb，当前两条 vgather2_bc 加地址计算。catalog 中 fast 图 instructionTotal=2、exact 图=11，但两者 memoryReads=2、rearrangements=0；exact 图多出的角色为 semantic/predicateSetup，不参与现有优先级。scratch 将 selected ID 从 `memory_stride_load_exact_f32_128` 改为 `memory_stride_load_f32_128` 后 lowering exit=0，确实发射两条 vsldb；全有效、对齐和 read-envelope 没有阻止这条图执行。主线 `VMIToVPTO/VMIToVPTOPatternInternals4.cpp:46` 的 stride_load 实现仅发射 vsldb，没有 gather 同签名竞争；迁移增加了 exact gather 候选。该差异属于相同 layout 下新增实现候选的等价成本选择，不能宣称 solver 漏计布局搬运，也不能擅自加指令数权重。完整记录见 `forced-candidates/catalog-rows.json`、`.mlir/.out/.err`。

### 主线命令接口差异

47 项主线拒绝中有 9 项首先报 pass 不认识 `load-safety`，不代表不支持输入。去掉该 pass 参数做诊断重跑（不视为等价 policy 验证）：4 项成功、5 项转为具体 layout/read-envelope 拒绝，详见 `policy-free-diagnostic.json`。另有 vload/vstore dist_mode、文本语法差异，必须与真正无 lowering 区分；首诊断分类见 `mainline-refusal-groups.json`。

### 成本合同迁移的横向缺口

主线 Compute 还用于 native extf/extsi/extui（`VMILayoutCostOperations.cpp:1569`）、deinterleave_extf（:696/:702）、超出 dense arity 的普通计算 carrier（:1385）、block-mask permutation（`VMILayoutCostMaterialization.cpp:171`）。当前没有该角色，须逐类核对迁移，不能只修一条 i16 测试。另一个确定的代码差异：主线 `VMILayoutCostGraph.h:213` 按外层 scf.for 迭代次数加权 total 和 memoryTotal，当前 `VMILayoutCostModel.cpp:180` 直接逐 action 加 1，虽然 action 仍保存 scope，却未用于计价。尚未将具体 loop lit 的变化归因到此，不能声称所有 41 项都是它导致。

### 尚待完成的根因核对

41 项布局/转换链差异已记录第一处分叉（`layout-differences.json`），尚不能一概归为 cost model 或表项错误。47 项主线拒绝还需拆到单函数确认；20 项 lowering 输出差异需核对真实指令和数据流；12 项 CLI 已补全环境并重放，但成功输出仍需数据流核对。本轮没有修改产品代码、cost model 或任何 FileCheck 预期。

## 逐项清单（193 项）

| 分类 | 测试 | RUN 类型 | 首个证据 |
|---|---|---|---|
| FileCheck：发射/其他 | vmi_new/opt/compute_mrope_f16_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/compute_mrope_f16_vmi_opt.pto:135:11: error: CHECK: expected string not found in input // CHECK: pto.vlds {{.*}} : !pto.ptr<f16, ub> -> !pto.vreg<128xf16> |
| FileCheck：发射/其他 | vmi_new/opt/fused_quant_dequant_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/fused_quant_dequant_vmi_opt.pto:49:10: error: VPTO: expected string not found in input // VPTO: %[[SCALE_ALIGN:[^ ]+]] = pto.init_align |
| FileCheck：发射/其他 | vmi_new/opt/mhc_pre_apply_mix_bwd_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/mhc_pre_apply_mix_bwd_vmi_opt.pto:243:11: error: CHECK: expected string not found in input // CHECK: pto.vsts {{.*}} {dist = "1PT_B32"} : !pto.vreg<64xf32>, !pto.ptr<f32, ub>, !pto.mask<b32> |
| FileCheck：发射/其他 | vmi_new/vmi_compact_load_store_group_alias.pto | 正向 RUN | test/lit/vmi_new/vmi_compact_load_store_group_alias.pto:125:11: error: LOWER: expected string not found in input // LOWER: pto.vsts {{.*}} {dist = "1PT_B32"} : !pto.vreg<64xf32>, !pto.ptr<f32, ub>, !pto.mask<b32> |
| FileCheck：发射/其他 | vmi_new/vmi_explicit_integer_cast_reduction_paths.pto | 正向 RUN | test/lit/vmi_new/vmi_explicit_integer_cast_reduction_paths.pto:96:11: error: LOWER: expected string not found in input // LOWER: %[[U2DST0:.*]] = pto.addptr %arg1, %c0 : <ui8, ub> -> <ui8, ub> |
| FileCheck：发射/其他 | vmi_new/vmi_fastmath_state_precedence.pto | 正向 RUN | test/lit/vmi_new/vmi_fastmath_state_precedence.pto:33:10: error: FAST: expected string not found in input // FAST: %[[LO:.*]], %[[HI:.*]] = pto.vdintlv |
| FileCheck：发射/其他 | vmi_new/vmi_group_execution_paths.pto | 正向 RUN | test/lit/vmi_new/vmi_group_execution_paths.pto:126:15: error: CHECK-DAG: expected string not found in input // CHECK-DAG: %[[STRIDE:[^ ]+]] = arith.constant 4 : i16 |
| FileCheck：发射/其他 | vmi_new/vmi_group_reduce_addi_i16.pto | 正向 RUN | test/lit/vmi_new/vmi_group_reduce_addi_i16.pto:25:11: error: CHECK: expected string not found in input // CHECK: pto.vcgadd {{.*}} : !pto.vreg<128xi16>, !pto.mask<b16> -> !pto.vreg<128xi16> |
| FileCheck：发射/其他 | vmi_new/vmi_group_sparse_compare.pto | 正向 RUN | test/lit/vmi_new/vmi_group_sparse_compare.pto:38:15: error: CHECK-DAG: expected string not found in input // CHECK-DAG: %[[C16:[^ ]+]] = arith.constant 16 : index |
| FileCheck：发射/其他 | vmi_new/vmi_layout_assignment_constant_remat.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_constant_remat.pto:53:11: error: LOWER: expected string not found in input // LOWER: %[[F0:.*]] = pto.vbitcast %[[SPLAT0]] : !pto.vreg<64xui32> -> !pto.vreg<64xf32> |
| FileCheck：发射/其他 | vmi_new/vmi_layout_assignment_group_slot_load.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_slot_load.pto:94:11: error: CHECK: expected string not found in input // CHECK: %[[VIEW:.*]] = pto.vmi.ensure_layout %[[OUT]] |
| FileCheck：发射/其他 | vmi_new/vmi_layout_assignment_group_slots_cf_join.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_slots_cf_join.pto:48:16: error: CHECK-SAME: expected string not found in input // CHECK-SAME: -> (!pto.vreg<64xf32>) |
| FileCheck：发射/其他 | vmi_new/vmi_layout_assignment_multi_return_conversion.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_multi_return_conversion.pto:37:11: error: CHECK: expected string not found in input // CHECK: pto.vzunpack |
| FileCheck：发射/其他 | vmi_new/vmi_ptoas_cli_pipeline.pto | 正向 RUN | test/lit/vmi_new/vmi_ptoas_cli_pipeline.pto:136:16: error: DEFAULT128: expected string not found in input // DEFAULT128: %[[LO:.*]], %[[HI:.*]] = pto.vdintlv |
| FileCheck：发射/其他 | vmi_new/vmi_ptodsl_vcvt_integer_fp8_trial.pto | 正向 RUN | test/lit/vmi_new/vmi_ptodsl_vcvt_integer_fp8_trial.pto:49:11: error: CHECK: expected string not found in input // CHECK: %[[ZERO:.*]] = pto.constant 0 : index |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_block_mask_granularity.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_block_mask_granularity.pto:330:11: error: LOWER: expected string not found in input // LOWER: %[[F2V6:[^, :]+]] = pto.constant 0 : i16 |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_gather_chunk_sweep_i32_i32.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_gather_chunk_sweep_i32_i32.pto:75:16: error: CHECK-NEXT: is not on the line after the previous match // CHECK-NEXT: %[[ALL:.*]] = pto.pset_b32 "PAT_ALL" : !pto.mask<b32> |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_group_broadcast_load_four_group_f32_layout_assigned.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_broadcast_load_four_group_f32_layout_assigned.pto:59:11: error: LOWER: expected string not found in input // LOWER: dist = "E2B_B16" |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_group_store_dense_alias.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_store_dense_alias.pto:69:11: error: LOWER: expected string not found in input // LOWER: %[[BYTES:.*]] = pto.vlds {{.*}} {dist = "UNPK_B8"} |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_group_store_slots1_1pt.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_store_slots1_1pt.pto:26:19: error: CHECK-COUNT: expected string not found in input (1 out of 8) // CHECK-COUNT-8: pto.vbitcast %arg{{[0-7]}} : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_iota_group2.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_iota_group2.pto:38:11: error: CHECK: expected string not found in input // CHECK: %[[LOW:.*]], %[[HIGH:.*]] = pto.vdintlv %[[ADD0]], %[[ADD1]] |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_memory_roots_llvm.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_memory_roots_llvm.pto:60:18: error: LLVM-COUNT: expected string not found in input (1 out of 8) // LLVM-COUNT-8: call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %{{[A-Za-z0-9_.]+}}, ptr addrspace(6) %1, i32 {{[0-9]+}}, i32 5, i32 0, <256 x i1> undef) |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_quant_dequant.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_quant_dequant.pto:343:11: error: CHECK: expected string not found in input // CHECK: %[[QLO:.*]], %[[QHI:.*]] = pto.vldsx2 %[[QSRC]][%[[QSADD]]], "DINTLV_B32" : !pto.ptr<f32, ub>, index -> !pto.vreg<64xf32>, !pto.vreg<64xf32> |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_short_vector_narrow_store.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_short_vector_narrow_store.pto:73:12: error: STRIDE: expected string not found in input // STRIDE: pto.vsldb |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_store_deint.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_store_deint.pto:59:16: error: CHECK-NEXT: is not on the line after the previous match // CHECK-NEXT: [[ALIGNED:%[a-zA-Z0-9_]+]] = arith.muli [[OFFSET]], [[EIGHT]] : index |
| FileCheck：发射/其他 | vmi_new/vmi_to_vpto_stride_load_multichunk.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_stride_load_multichunk.pto:68:11: error: CHECK: expected string not found in input // CHECK: %[[CTRL:.*]] = pto.constant 0 : i16 |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_channel_stream_load.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_channel_stream_load.pto:47:16: error: CHECK-NEXT: expected string not found in input // CHECK-NEXT: [[INT0:%[a-zA-Z0-9_]+]] = pto.vbitcast [[FLOAT0]] : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_load_cli.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_cli.pto:38:11: error: CHECK: expected string not found in input // CHECK: %[[BLO:.*]] = pto.vbitcast %[[ADDLO]] : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_load_read_envelope.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_read_envelope.pto:31:11: error: CHECK: expected string not found in input // CHECK: %[[DST:.*]] = pto.addptr %arg1, %c0 : <f32, ub> -> <f32, ub> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_load_read_safety_selection.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_read_safety_selection.pto:52:16: error: SAFE-LOWER: expected string not found in input // SAFE-LOWER: pto.vsstb |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_load_stream.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_stream.pto:38:11: error: CHECK: expected string not found in input // CHECK: %[[DST:.*]] = pto.addptr %arg1, %c0 : <f32, ub> -> <f32, ub> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_scalar_rows_reverse.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_scalar_rows_reverse.pto:48:11: error: CHECK: expected string not found in input // CHECK: %[[BC1:.*]] = pto.vbitcast {{.*}} : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_scalar_rows_store_chain.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_scalar_rows_store_chain.pto:49:11: error: CHECK: expected string not found in input // CHECK: %[[BC0:.*]] = pto.vbitcast %[[ADD0]] : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_short_row_chain.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_short_row_chain.pto:52:11: error: CHECK: expected string not found in input // CHECK: %[[V0:.*]] = pto.vbitcast {{.*}} : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_dynamic_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_dynamic_stride.pto:26:11: error: CHECK: expected string not found in input // CHECK: %[[AV:.*]] = pto.vbitcast %[[A]] : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_fp8.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_fp8.pto:41:11: error: CHECK: expected string not found in input // CHECK: %[[V0:.*]] = pto.vbitcast %[[P0]] : !pto.vreg<256xf8E5M2> -> !pto.vreg<256xi8> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_optimized_view.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_optimized_view.pto:151:12: error: KERNEL: expected string not found in input // KERNEL: pto.vmi.group_store %{{.*}} {num_groups = 8 : i64, pto.vmipat.{{selected}} = "gstore_exact_i32_num_groups8_slots1_lane_stride2_g8_memref_8"} |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_short_rows.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_short_rows.pto:34:11: error: CHECK: expected string not found in input // CHECK: %[[C1:.*]] = arith.constant 1 : index |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_short_stride_memref.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_short_stride_memref.pto:45:12: error: FORCED: expected string not found in input // FORCED: %[[SRC:.*]] = pto.vbitcast %arg0 : !pto.vreg<256xi8> -> !pto.vreg<64xui32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_slots1.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_slots1.pto:43:11: error: LOWER: expected string not found in input // LOWER: %[[F0:.*]] = pto.vbitcast %arg0 : !pto.vreg<128xf16> -> !pto.vreg<128xi16> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_group_store_slots1_memref.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_slots1_memref.pto:17:11: error: CHECK: expected string not found in input // CHECK: %[[A:.*]] = pto.vbitcast %arg0 : !pto.vreg<64xf32> -> !pto.vreg<64xi32> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_histogram_runtime_chains.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_histogram_runtime_chains.pto:31:12: error: VDHIST: expected string not found in input // VDHIST: %[[BITS0:.*]] = pto.vbitcast %[[OUT0]] : !pto.vreg<128xui16> -> !pto.vreg<128xi16> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_interleave_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_interleave_default.pto:289:12: error: LOWER: expected string not found in input // LOWER: %[[HI_EVEN:.*]], %[[HI_ODD:.*]] = pto.vdintlv |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_iota_cli.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_iota_cli.pto:27:11: error: CHECK: expected string not found in input // CHECK: %[[C64:.*]] = arith.constant 64 : i32 |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_load_return_join.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_load_return_join.pto:39:11: error: LOWER: expected string not found in input // LOWER: pto.vlds |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_memory_basic.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_basic.pto:98:11: error: CHECK: expected string not found in input // CHECK: pto.vdintlv |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_memory_read_envelope.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_read_envelope.pto:74:11: error: CHECK: expected string not found in input // CHECK: pto.vsstb %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_noslots_family_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_noslots_family_default.pto:112:11: error: LOWER: expected string not found in input // LOWER: pto.vsts %{{.*}}, %{{.*}}[%{{.*}}], %{{.*}} |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_noslots_masked_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_noslots_masked_default.pto:137:11: error: LOWER: expected string not found in input // LOWER: pto.vsts %{{.*}}, %{{.*}}[%{{.*}}], %{{.*}} |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_noslots_remaining_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_noslots_remaining_default.pto:87:16: error: LOWER-NEXT: expected string not found in input // LOWER-NEXT: %[[VALID:.*]] = pto.pset_b16 "PAT_VL4" : !pto.mask<b16> |
| FileCheck：发射/其他 | vmi_new/vmi_vmipat_stride_load_alignment.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_stride_load_alignment.pto:29:19: error: CHECK-COUNT: expected string not found in input (1 out of 2) // CHECK-COUNT-2: pto.vsldb |
| FileCheck：发射/其他 | vpto/soft_postupdate_loop-address-cast.pto | 正向 RUN | test/lit/vpto/soft_postupdate_loop-address-cast.pto:67:11: error: CHECK: expected string not found in input // CHECK: pto.vlds {{.*}} -> !pto.vreg<256xui8>{{$}} |
| FileCheck：发射/其他 | vpto/vmi_short_read_safe_candidate_llvm.pto | 正向 RUN | test/lit/vpto/vmi_short_read_safe_candidate_llvm.pto:43:11: error: CHECK: expected string not found in input // CHECK: call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %[[BITS0]], ptr addrspace(6) %[[DST]], i32 0, i32 5, i32 0, |
| FileCheck：布局/选择 | vmi_new/opt/blockquant_bf16_group4_scale_expand_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/blockquant_bf16_group4_scale_expand_vmi_opt.pto:65:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[AMAX_D4:.*]] = pto.vmi.ensure_layout %[[AMAX]] : !pto.vmi.vreg<4xf32, #pto.vmi.layout<num_groups = 4, slots = 1>> -> !pto.vmi.vreg<4xf32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/opt/compute_single_row_vf_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/compute_single_row_vf_vmi_opt.pto:92:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK32:.*]] = pto.vmi.create_mask %{{.*}} {pto.vmipat.selected = "create_mask_b32_d2_active128_128"} : index -> !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/opt/compute_y1_to_fp8_fp16_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/compute_y1_to_fp8_fp16_vmi_opt.pto:122:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[SCALE_LS2:.*]] = pto.vmi.ensure_layout %[[SCALE]] {{.*}} -> !pto.vmi.vreg<8xf16, #pto.vmi.layout<num_groups = 8, slots = 1, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto | 正向 RUN | test/lit/vmi_new/opt/per_block_bf16_group8_quant_vmi_opt.pto:82:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[X:.*]] = pto.vmi.load %[[SRC]][%[[OFF]]] {pto.vmipat.selected = "memory_deinterleaved_load_bf16_ptr_256"} : !pto.ptr<bf16, ub> -> !pto.vmi.vreg<256xbf16, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_bitcast_width_changing_boundary.pto | 正向 RUN | test/lit/vmi_new/vmi_bitcast_width_changing_boundary.pto:93:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[M:.*]] = pto.vmi.ensure_layout %[[C]] |
| FileCheck：布局/选择 | vmi_new/vmi_deinterleave_load_layout_propagation.pto | 正向 RUN | test/lit/vmi_new/vmi_deinterleave_load_layout_propagation.pto:50:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[ACTIVE:.*]] = pto.vmi.ensure_mask_layout %arg3 : !pto.vmi.mask<256xb32, #pto.vmi.layout<contiguous>> -> !pto.vmi.mask<256xb32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_group_store_tf32_memref_llvm.pto | 正向 RUN | test/lit/vmi_new/vmi_group_store_tf32_memref_llvm.pto:35:14: error: ASSIGNED: expected string not found in input // ASSIGNED: pto.vmi.ensure_layout |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_bf16_f32_preference.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_bf16_f32_preference.pto:68:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: : !pto.vmi.vreg<256xbf16, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<256xf32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_broadcast_dense_group_users.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_broadcast_dense_group_users.pto:49:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[V0:[^, :]+]] = pto.vmi.broadcast %arg4 {pto.vmipat.selected = "broadcast_f32_d2_scalar_256"} : f32 -> !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_call_argument_boundary.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_call_argument_boundary.pto:49:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %[[MASKARG]] |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_cast_roundtrip.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_cast_roundtrip.pto:146:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[FP8_WIDE:.*]] = pto.vmi.extf %{{.*}} {pto.vmipat.selected = "extf_bf16_to_f32_d2_256"} : !pto.vmi.vreg<256xbf16, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_create_group_mask_s16.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_create_group_mask_s16.pto:37:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[DATA:.*]] = pto.vmi.ensure_layout %[[RAW]] : !pto.vmi.vreg<128xf32, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<128xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_create_group_mask_s32_dynamic.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_create_group_mask_s32_dynamic.pto:45:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[V0:[^, :]+]] = pto.vmi.create_group_mask %arg3 {group_size = 32 : i64, num_groups = 8 : i64, pto.vmipat.selected = "create_group_mask_b32_d4_g8_256"} : index -> !pto.vmi.mask<256xb32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_deint4_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_deint4_store.pto:71:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.store %[[R0]], %[[R1]][%[[R4]]] {pto.vmipat.selected = "memory_full_d4_store_f32_ptr_256"} : !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 4>>, !pto.ptr<f32, ub> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_dense_f16_f32_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_dense_f16_f32_store.pto:170:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<128xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_dense_group_reduce_multi_consumer.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_dense_group_reduce_multi_consumer.pto:39:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: selected = "memory_deinterleaved_load_f32_ptr_256" |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_dense_store_group_slots.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_dense_store_group_slots.pto:33:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: pto.vmipat.selected = "group_reduce_addf_f32_c_g8s0ls1_native_vcgadd_64" |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_f32_f8_store_reduce.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_f32_f8_store_reduce.pto:39:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[X32_0:.*]] = pto.vmi.load %{{.*}} {pto.vmipat.selected = "memory_deinterleaved_load_f32_ptr_256"} : !pto.ptr<f32, ub> -> !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_f8_compute_f8.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_f8_compute_f8.pto:43:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[X8:.*]] = pto.vmi.load %{{.*}} {pto.vmipat.selected = "memory_aligned_load_f8E4M3FN_ptr_256"} : !pto.ptr<f8E4M3FN, ub> -> !pto.vmi.vreg<256xf8E4M3FN, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_broadcast_multi_consumer.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_broadcast_multi_consumer.pto:53:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[X:.*]] = pto.vmi.load %{{.*}} {pto.vmipat.selected = "memory_aligned_load_f32_ptr_128"} : !pto.ptr<f32, ub> -> !pto.vmi.vreg<128xf32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_block8_truncf.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_block8_truncf.pto:55:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[SUM:.*]] = pto.vmi.group_reduce_addf %[[D2]], %{{.*}} {num_groups = 8 : i64, pto.vmipat.selected = "group_reduce_addf_f32_d2_g8s0ls1_native_vcgadd_128", reassoc} |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s16_compact_stride12.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s16_compact_stride12.pto:34:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s16_stride_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s16_stride_store.pto:35:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s16_unaligned_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s16_unaligned_stride.pto:35:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s32_stride_broadcast_reduce.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s32_stride_broadcast_reduce.pto:44:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s32_stride_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s32_stride_store.pto:35:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_load_s32_unaligned_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_load_s32_unaligned_stride.pto:36:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_half_block.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_half_block.pto:29:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.mask<64xb16, #pto.vmi.layout<contiguous, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_maxf_quant.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_maxf_quant.pto:71:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.create_mask %{{.*}} {pto.vmipat.selected = "create_mask_b32_d2_active256_256"} |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_s16_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_s16_store.pto:32:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_s16_truncf_broadcast_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_s16_truncf_broadcast_store.pto:36:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK_D2:.*]] = pto.vmi.ensure_mask_layout %arg1 : !pto.vmi.mask<128xb32, #pto.vmi.layout<contiguous>> -> !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_s32_broadcast_reduce.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_s32_broadcast_reduce.pto:42:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_s32_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_s32_store.pto:32:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_slots8.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_slots8.pto:28:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_slots8_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_slots8_store.pto:33:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_reduce_typed.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_reduce_typed.pto:37:15: error: CHECK-DAG: expected string not found in input // CHECK-DAG: %[[MI32_D2:.*]] = pto.vmi.ensure_mask_layout %arg5{{.*}} -> !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_scalar_reverse_rows.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_scalar_reverse_rows.pto:33:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: pto.vmipat.selected = "gload_dense_f32_deinterleaved2_lane_stride4_g4_ptr_128" |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_slots_fanout.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_slots_fanout.pto:44:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg1 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_group_slots_scf_for.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_group_slots_scf_for.pto:50:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_intlv_lane_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_intlv_lane_stride.pto:97:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: #pto.vmi.layout<contiguous, lane_stride = 2> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_intlv_mask_f16.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_intlv_mask_f16.pto:32:18: error: ASSIGN-LABEL: expected string not found in input // ASSIGN-LABEL: func.func @vmi_layout_assignment_intlv_mask_f16(%arg0: !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>>, %arg1: !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous>>) -> (!pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous, lane_stride = 2>>, !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous, lane_stride = 2>>) { |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_iota_remat.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_iota_remat.pto:36:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[IOTA_C:.*]] = pto.vmi.iota %[[BASE]] {pto.vmipat.selected = "iota_f32_from_f32_c_128"} : f32 -> !pto.vmi.vreg<128xf32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_mask_granularity_f32_f16_store.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_mask_granularity_f32_f16_store.pto:34:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<128xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_mask_remat.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_mask_remat.pto:65:17: error: ASSIGN-NEXT: expected string not found in input // ASSIGN-NEXT: [[V4:%[a-zA-Z0-9_]+]] = "pto.vmi.constant_mask"() <{value = dense<true> : tensor<128xi1>}> {pto.vmipat.selected = "constant_mask_b32_c_splat_128"} : () -> !pto.vmi.mask<128xb32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_masked_load_dense_group_users.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_masked_load_dense_group_users.pto:47:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: selected = "create_mask_b32_d4_active256_256" |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_masked_load_group_tail_s32.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_masked_load_group_tail_s32.pto:44:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: selected = "create_group_mask_b32_d4_g8_256" |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_non_load_s32_reduce.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_non_load_s32_reduce.pto:44:17: error: ASSIGN-NEXT: expected string not found in input // ASSIGN-NEXT: [[V8:%[a-zA-Z0-9_]+]] = pto.vmi.create_mask [[V6]] {pto.vmipat.selected = "create_mask_b32_d4_active256_256"} : index -> !pto.vmi.mask<256xb32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_reduce_addf.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_reduce_addf.pto:26:16: error: CHECK-SAME: expected string not found in input // CHECK-SAME: -> !pto.vmi.vreg<1xf32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_reduce_addi.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_reduce_addi.pto:26:16: error: CHECK-SAME: expected string not found in input // CHECK-SAME: -> !pto.vmi.vreg<1xi32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_reduce_minmaxf.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_reduce_minmaxf.pto:35:16: error: CHECK-SAME: expected string not found in input // CHECK-SAME: -> !pto.vmi.vreg<1xf32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_rematerialize_weak_producers.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_rematerialize_weak_producers.pto:57:17: error: ASSIGN-SAME: is not on the same line as the previous match // ASSIGN-SAME: !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_store_prefer_lane_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_store_prefer_lane_stride.pto:129:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: !pto.vmi.vreg<64xf16, #pto.vmi.layout<contiguous, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_vexpdif.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_vexpdif.pto:36:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<1xf32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_widen_dense_reduce_multi_consumer.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_widen_dense_reduce_multi_consumer.pto:58:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[R0:.*]] = pto.vmi.group_reduce_addf %[[T1]], %[[MASK]] {num_groups = 1 : i64, pto.vmipat.selected = "group_reduce_addf_f32_d2_g1s0ls1_128", reassoc} : !pto.vmi.vreg<128xf32, #pto.vmi.layout<deinterleaved = 2>>, !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<1xf32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_widen_f16_store_reduce.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_widen_f16_store_reduce.pto:42:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[SUM0:.*]] = pto.vmi.group_reduce_addf %[[X32]], %[[MASK0]] {num_groups = 8 : i64, pto.vmipat.selected = "group_reduce_addf_f32_d2_g8s0ls1_native_vcgadd_128", reassoc} : !pto.vmi.vreg<128xf32, #pto.vmi.layout<deinterleaved = 2>>, !pto.vmi.mask<128xb32, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_layout_assignment_widen_reduce_priority.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_assignment_widen_reduce_priority.pto:29:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[INPUT:.*]] = pto.vmi.ensure_layout %arg0 |
| FileCheck：布局/选择 | vmi_new/vmi_layout_equal_cost_memory_cast_compute.pto | 正向 RUN | test/lit/vmi_new/vmi_layout_equal_cost_memory_cast_compute.pto:38:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: {num_groups = 4 : i64, pto.vmipat.selected = "gslot_si8_g4s1l2_4"} |
| FileCheck：布局/选择 | vmi_new/vmi_mask_producers_assigned.pto | 正向 RUN | test/lit/vmi_new/vmi_mask_producers_assigned.pto:50:18: error: ASSIGN-LABEL: expected string not found in input // ASSIGN-LABEL: func.func @constant_mask_assigned(%arg0: !pto.vmi.vreg<4xf32, #pto.vmi.layout<contiguous>>, %arg1: !pto.vmi.vreg<4xf32, #pto.vmi.layout<contiguous>>) -> !pto.vmi.vreg<4xf32, #pto.vmi.layout<deinterleaved = 4>> { |
| FileCheck：布局/选择 | vmi_new/vmi_ptoas_cli_integer_vneg_layout.pto | 正向 RUN | test/lit/vmi_new/vmi_ptoas_cli_integer_vneg_layout.pto:118:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[L:.*]] = pto.vmi.load %arg0[%{{.*}}] {{.*}} : !pto.ptr<i8, ub> -> !pto.vmi.vreg<1xi8, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_stride_group_load_block_granularity.pto | 正向 RUN | test/lit/vmi_new/vmi_stride_group_load_block_granularity.pto:70:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<64xf32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_compaction_deint_invalid.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_compaction_deint_invalid.pto:68:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[CIDX:.*]] = pto.vmi.ensure_layout %[[IDX]] |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_constant.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_constant.pto:45:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: {pto.vmipat.selected = "constant_f32_d2_splat_128"} |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_expand_load_all_active.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_expand_load_all_active.pto:61:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.expand_load %arg0[%c0], %[[STATIC_MASK]], %arg1 {pto.vmipat.selected = "expand_static_f32_ptr_64"} |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_extui_compact_vl4.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_extui_compact_vl4.pto:52:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[L0:.*]] = pto.vmi.group_slot_load %arg0[%arg2], %[[C1]] {{.*}} : !pto.ptr<ui8, ub> -> !pto.vmi.vreg<4xui8, #pto.vmi.layout<num_groups = 4, slots = 1, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_fp_to_int_merged_vmipat_default.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_fp_to_int_merged_vmipat_default.pto:46:12: error: SELECT: expected string not found in input // SELECT: pto.vmi.fptoui %{{.*}} {pto.vmipat.selected = "fptoui_f16_to_ui8_d2_c_rounding_z_saturate_nosat_256", rounding = "Z", saturate = "NOSAT"} : !pto.vmi.vreg<256xf16, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<256xui8, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_fp_to_int_samewidth_signless_vmipat_default.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_fp_to_int_samewidth_signless_vmipat_default.pto:48:12: error: SELECT: expected string not found in input // SELECT: pto.vmi.fptoui %{{.*}} {pto.vmipat.selected = "fptoui_f16_to_i8_c_ls2_default_saturate_sat_128", saturate = "SAT"} : !pto.vmi.vreg<128xf16, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<128xi8, #pto.vmi.layout<contiguous, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_group_broadcast_slots1_four_block.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_broadcast_slots1_four_block.pto:71:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<4xf32, #pto.vmi.layout<num_groups = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_group_reduce_gb4_contiguous_slots1.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_reduce_gb4_contiguous_slots1.pto:39:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[STORE_VALUE:.*]] = pto.vmi.ensure_layout %[[RED]] |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_group_slot_load.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_slot_load.pto:170:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.group_store %{{.*}}, %arg1[%arg2], %c32 {num_groups = 8 : i64, pto.vmipat.selected = "gstore_exact_ui16_num_groups8_slots1_lane_stride2_g8_ptr_8"} |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_gs1_consumer_matrix.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_gs1_consumer_matrix.pto:70:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[BR1:.*]] = pto.vmi.ensure_layout %[[RED1]] |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_gs1_dense_join.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_gs1_dense_join.pto:44:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[RED4:.*]] = pto.vmi.ensure_layout %[[RED]] : !pto.vmi.vreg<4xf32, #pto.vmi.layout<num_groups = 4, slots = 1>> -> !pto.vmi.vreg<4xf32, #pto.vmi.layout<deinterleaved = 4>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_integer_casts.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_integer_casts.pto:477:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.group_store %{{.*}}, {{.*}}[{{.*}}], %c1 {num_groups = 8 : i64, pto.vmipat.selected = "gstore_exact_ui8_num_groups8_slots1_lane_stride2_g8_ptr_8"} |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_memory_default_selected.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_memory_default_selected.pto:109:13: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "expand_static_f32_ptr_64" |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_quant_fp8.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_quant_fp8.pto:36:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[X:.*]] = pto.vmi.load %{{.*}} {pto.vmipat.selected = "memory_deinterleaved_load_f32_ptr_256"} : !pto.ptr<f32, ub> -> !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_quant_fp8_attrs.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_quant_fp8_attrs.pto:36:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[PACKED:.*]] = pto.vmi.truncf %{{.*}} {pto.vmipat.selected = "truncf_f32_to_f8E4M3FN_d2_ls2_composite_rounding_h_saturate_sat_256", rounding = "H", saturate = "SAT"} : !pto.vmi.vreg<256xf32, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<256xf8E4M3FN, #pto.vmi.layout<contiguous, lane_stride = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_reduce_addf_store.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_reduce_addf_store.pto:52:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[REDUCE0:.*]] = pto.vmi.group_reduce_addf %[[SUM]], %[[MASK32]] {num_groups = 1 : i64, pto.vmipat.selected = "group_reduce_addf_f32_c_g1s0ls1_64", reassoc} : !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>>, !pto.vmi.mask<64xb32, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<1xf32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_to_vpto_truncf_bf16x2_dynamic_tail.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_truncf_bf16x2_dynamic_tail.pto:46:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[D2:.*]] = pto.vmi.ensure_layout %[[PAIR]] |
| FileCheck：布局/选择 | vmi_new/vmi_vcvt_fp8_f16_bf16_two_step.pto | 正向 RUN | test/lit/vmi_new/vmi_vcvt_fp8_f16_bf16_two_step.pto:121:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.ensure_layout |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_cast_completion_integer.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_cast_completion_integer.pto:52:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[S0:.*]] = pto.vmi.ensure_layout %arg0 : !pto.vmi.vreg<1xui8, #pto.vmi.layout<num_groups = 1, slots = 1>> -> !pto.vmi.vreg<1xui8, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_cast_completion_sitofp.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_cast_completion_sitofp.pto:55:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[S1:.*]] = pto.vmi.ensure_layout %arg0 : !pto.vmi.vreg<1xsi8, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<1xsi8, #pto.vmi.layout<deinterleaved = 2>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_cast_completion_truncf.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_cast_completion_truncf.pto:92:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[S3:.*]] = pto.vmi.ensure_layout %arg0 : !pto.vmi.vreg<64xf32, #pto.vmi.layout<deinterleaved = 2>> -> !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_constant_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_constant_default.pto:44:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "constant_f32_c_splat_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_constant_default_dataflow.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_constant_default_dataflow.pto:29:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "constant_f32_d2_splat_2" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_constant_noslots_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_constant_noslots_default.pto:49:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "constant_f32_g8_splat_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_constant_retirement_default_llvm.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_constant_retirement_default_llvm.pto:31:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "constant_f32_c_splat_64" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_group_load_low_precision_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_low_precision_default.pto:47:10: error: GATE: expected string not found in input // GATE: pto.vmipat.selected = "gload_dense_tf32_deinterleaved2_lane_stride4_g8_ptr_256" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_group_masked_store_scatter.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_masked_store_scatter.pto:50:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: pto.vmipat.selected = "memory_group_masked_store_scatter_f32_ptr_g8s0ls2_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_group_store_short_stride.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_short_stride.pto:91:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.ensure_layout %{{.*}} : !pto.vmi.vreg<2xsi8, #pto.vmi.layout<num_groups = 2, slots = 8, lane_stride = 4>> -> !pto.vmi.vreg<2xsi8, #pto.vmi.layout<num_groups = 2, slots = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_group_store_single_and_short_byte.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_single_and_short_byte.pto:49:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.ensure_layout %{{.*}} : !pto.vmi.vreg<1xui8, #pto.vmi.layout<num_groups = 1, slots = 8>> -> !pto.vmi.vreg<1xui8, #pto.vmi.layout<num_groups = 1, slots = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_group_store_slots8_lane_stride2_unaligned_invalid.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_store_slots8_lane_stride2_unaligned_invalid.pto:35:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.ensure_layout %{{.*}} : !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8, slots = 8, lane_stride = 2>> -> !pto.vmi.vreg<8xf32, #pto.vmi.layout<num_groups = 8, slots = 8>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_integer_extension_dense_group_slot_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_integer_extension_dense_group_slot_default.pto:103:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.extui {{.*}} {pto.vmipat.selected = "extui_i8_to_ui16_c_c_unpack_1"} |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_integer_extension_layout_assignment.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_integer_extension_layout_assignment.pto:32:17: error: ASSIGN-SAME: expected string not found in input // ASSIGN-SAME: -> !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_integer_extension_signless_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_integer_extension_signless_default.pto:70:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[EXT:.*]] = pto.vmi.extui %arg0 {pto.vmipat.selected = "extui_i8_to_i16_c_c_unpack_2"} |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_integer_narrowing_signed_sat.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_integer_narrowing_signed_sat.pto:96:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[G_SRC:.*]] = pto.vmi.group_slot_load %arg0[%arg2], %[[G_ONE]] {num_groups = 1 : i64, pto.vmipat.selected = "gslot_si32_g1s0l1_1"} : !pto.ptr<si32, ub> -> !pto.vmi.vreg<1xsi32, #pto.vmi.layout<num_groups = 1>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_mask_splat.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_mask_splat.pto:32:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "constant_mask_b32_c_splat_128" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_memory_default_gate.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_default_gate.pto:199:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "memory_group_store_f32_ptr_g8s0ls1_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_memory_low_precision_cli.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_low_precision_cli.pto:46:10: error: SAFE: expected string not found in input // SAFE: pto.vmipat.selected = "gload_dense_tf32_deinterleaved2_lane_stride4_g1_ptr_256" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_memory_low_precision_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_low_precision_default.pto:430:10: error: GATE: expected string not found in input // GATE: pto.vmipat.selected = "memory_aligned_store_tf32_ptr_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_memory_low_precision_policy.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_low_precision_policy.pto:67:10: error: GATE: expected string not found in input // GATE: pto.vmipat.selected = "memory_deinterleaved_store_tf32_ptr_256" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_memory_residual_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_residual_default.pto:218:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "memory_group_store_f32_memref_g8s0ls1_8" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_noslots_bitcast_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_noslots_bitcast_default.pto:47:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[E0:.*]] = pto.vmi.ensure_layout %[[B0]] : !pto.vmi.vreg<4xi16, #pto.vmi.layout<num_groups = 4, lane_stride = 4>> -> !pto.vmi.vreg<4xi16, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_noslots_masked_fusedzero_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_noslots_masked_fusedzero_default.pto:50:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmipat.selected = "memory_aligned_store_i32_ptr_4" |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_sitofp_complete_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_sitofp_complete_default.pto:106:12: error: ASSIGN: expected string not found in input // ASSIGN: pto.vmi.ensure_layout {{.*}} : !pto.vmi.vreg<8xsi32, #pto.vmi.layout<num_groups = 8>> -> !pto.vmi.vreg<8xsi32, #pto.vmi.layout<contiguous>> |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_stride_group_layouts.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_stride_group_layouts.pto:173:12: error: ASSIGN: expected string not found in input // ASSIGN: %[[MASK:.*]] = pto.vmi.ensure_mask_layout %arg4 |
| FileCheck：布局/选择 | vmi_new/vmi_vmipat_vcvt_integer_widen_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_vcvt_integer_widen_default.pto:31:12: error: SELECT: expected string not found in input // SELECT: %[[EXT:.*]] = pto.vmi.extsi %arg0 {pto.vmipat.selected = "extsi_si16_to_si32_c_c_unpack_64"} |
| FileCheck：布局/选择 | vmi_new/vmi_zero_gap_extui_load.pto | 正向 RUN | test/lit/vmi_new/vmi_zero_gap_extui_load.pto:54:17: error: ASSIGN-NEXT: expected string not found in input // ASSIGN-NEXT: [[V10:%[a-zA-Z0-9_]+]] = pto.vmi.load [[SRC8]][[[V7]]] {pto.vmipat.selected = "memory_lane_stride_load_ui8_ptr_ls4_64"} : !pto.ptr<ui8, ub> -> !pto.vmi.vreg<64xui8, #pto.vmi.layout<contiguous, lane_stride = 4>> |
| Python 检查 | vmi_new/vmi_vmipat_cast_completion_registry.pto | 正向 RUN | ValueError: patterns.cast: expected 7710 unique completion rows, got 7630 rows and 7630 IDs |
| Python 检查 | vmi_new/vmi_vmipat_cost_roles.pto | 正向 RUN | KeyError: 'ensure_layout_gather_f32_contiguous_to_block_deinterleaved_2_128' |
| Python 检查 | vmi_new/vmi_vmipat_operand_composition.pto | 正向 RUN | ImportError: cannot import name 'memory_combined_layouts' from 'patterns' (unknown location) |
| Python 检查 | vmi_new/vmi_vmipat_producer_default_controls.pto | 正向 RUN | 23: AssertionError: 0 != 64 |
| Python 检查 | vmi_new/vmi_vmipat_producer_shard_controls.pto | 正向 RUN | 38: AssertionError: 0 != 64 |
| Python 检查 | vmi_new/vmi_vmipat_residual_mask_shard_controls.pto | 正向 RUN | 8: AssertionError: 0 != 64 |
| Python 检查 | vmi_new/vmi_vmipat_stride_narrow_oracle.pto | 正向 RUN | AssertionError: memory_stride_ls_store_f8E4M3_ptr_ls2_1: instructionTotal 28 != counted 23 != nodes 28 |
| solver fixture | vmi_new/vmi_solver_budget_fallback.pto | 正向 RUN | solver budget relations are priceable |
| 编译拒绝 | vmi_new/vmi_layout_gate_helper_materialization_shape_invalid.pto | 正向 RUN | within split at test/lit/vmi_new/vmi_layout_gate_helper_materialization_shape_invalid.pto:30 offset :8:14: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_layout_gate_store_support_invalid.pto | 正向 RUN | within split at test/lit/vmi_new/vmi_layout_gate_store_support_invalid.pto:1 offset :21:5: error: VMI-UNSUPPORTED: candidate memory_stream_store_f32_ptr_128 requires an operand layout conversion with no generated ensure_layout / ensure_mask_layout row |
| 编译拒绝 | vmi_new/vmi_to_vpto_bf16_same_layout_intlv.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_bf16_same_layout_intlv.pto:52:15: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_to_vpto_channel_merge8_d2_via_ensure.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_channel_merge8_d2_via_ensure.pto:34:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_to_vpto_channel_split8_d2_via_ensure.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_channel_split8_d2_via_ensure.pto:24:14: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_to_vpto_ensure_mask_layout_partial_invalid.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_ensure_mask_layout_partial_invalid.pto:23:14: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_to_vpto_group_reduce_legacy_slots_invalid.pto | 正向 RUN | test/lit/vmi_new/vmi_to_vpto_group_reduce_legacy_slots_invalid.pto:22:12: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_bitcast_authority_default.pto | 正向 RUN | test/lit/vmi_new/Inputs/bitcast_authority_kernel.pto:66:10: error: VMI-UNSUPPORTED: candidate memory_aligned_load_f16_ptr_128 would rewrite a hard-pinned memory result layout |
| 编译拒绝 | vmi_new/vmi_vmipat_block_load_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_block_load_default.pto:30:10: error: VMI-UNSUPPORTED: candidate memory_aligned_load_f32_ptr_128 would rewrite a hard-pinned memory result layout |
| 编译拒绝 | vmi_new/vmi_vmipat_block_load_error_policy.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_block_load_error_policy.pto:27:10: error: VMI-UNSUPPORTED: candidate memory_aligned_load_f32_ptr_128 would rewrite a hard-pinned memory result layout |
| 编译拒绝 | vmi_new/vmi_vmipat_block_load_read_safety_invalid.pto | 含负例 RUN，须逐段核对 | within split at test/lit/vmi_new/vmi_vmipat_block_load_read_safety_invalid.pto:56 offset :11:10: error: VMI-UNSUPPORTED: VMI generated physical read is not proven safe: physical read envelope exceeds static memref extent |
| 编译拒绝 | vmi_new/vmi_vmipat_block_store_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_block_store_default.pto:28:5: error: VMI-UNSUPPORTED: candidate memory_aligned_store_f32_ptr_128 requires an operand layout conversion with no generated ensure_layout / ensure_mask_layout row |
| 编译拒绝 | vmi_new/vmi_vmipat_ensure_layout_default_boundary.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_ensure_layout_default_boundary.pto:30:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_float_cast_retirement_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_float_cast_retirement_default.pto:39:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_group_cast_ensure_composition.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_cast_ensure_composition.pto:24:11: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_group_load_divisors.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_group_load_divisors.pto:111:5: error: VMI-UNSUPPORTED: candidate memory_aligned_store_f32_ptr_128 requires an operand layout conversion with no generated ensure_layout / ensure_mask_layout row |
| 编译拒绝 | vmi_new/vmi_vmipat_masked_scatter_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_masked_scatter_default.pto:48:1: error: VMI-UNSUPPORTED: candidate memory_masked_store_scatter_hif8x2_ptr_256 requires an operand layout conversion with no generated ensure_layout / ensure_mask_layout row |
| 编译拒绝 | vmi_new/vmi_vmipat_memory_boundary_composition.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_boundary_composition.pto:38:5: error: VMI-UNSUPPORTED: candidate memory_aligned_store_f32_ptr_64 requires an operand layout conversion with no generated ensure_layout / ensure_mask_layout row |
| 编译拒绝 | vmi_new/vmi_vmipat_memory_combined_layouts.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_combined_layouts.pto:32:10: error: VMI-UNSUPPORTED: candidate memory_aligned_load_f32_ptr_64 would rewrite a hard-pinned memory result layout |
| 编译拒绝 | vmi_new/vmi_vmipat_memory_layout_completion.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_layout_completion.pto:195:19: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_memory_retirement_default.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_memory_retirement_default.pto:107:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_reductions.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_reductions.pto:38:15: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_sitofp_ensure_layout.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_sitofp_ensure_layout.pto:23:12: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_sitofp_implicit_ensure.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_sitofp_implicit_ensure.pto:24:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_vselr_layout_boundary.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_vselr_layout_boundary.pto:26:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |
| 编译拒绝 | vmi_new/vmi_vmipat_vselr_layout_boundary_domain.pto | 正向 RUN | test/lit/vmi_new/vmi_vmipat_vselr_layout_boundary_domain.pto:34:10: error: VMI-UNSUPPORTED: VMIPAT-only root has no generated layout relation |

## 计价规则直接对照（2026-11-22）

基线为本地 origin/master `3ffcf6c7e2046641db64be9346d3885ddd6ad701`；本节直接检查源码，不以输出差异反推规则。没有改产品代码或测试预期。
主线源码以下简写为 `.scratch/current-master-3ff/source/` 下同名路径。

| 规则 | 主线 | 当前 | 结论 |
| --- | --- | --- | --- |
| 总成本 | Compute、Interleave、Deinterleave、Unpack、Pack、Merge 每动作计 1，乘 scopeWeight；另加加权 intrinsic | 删除 Compute；其他五类及新增 LayoutRearrangement 每动作计 1；intrinsic 原值相加 | Compute 和频率计价丢失 |
| 免费动作 | Semantic 不进 total | semantic、predicateSetup 不进 total；view/scalar 连 instructionTotal 也不计 | 不能把全部 semantic 改为收费；新增角色必须核对原动作归属 |
| memory | read/write 次数乘 scopeWeight 得 memoryTotal，作为第二比较项 | read+write+setup 的静态次数作为第二项 | 丢权重且新增 setup 费用，不等价 |
| coupling | merge+interleave+deinterleave+intrinsic，静态计数、饱和加法 | merge+interleave+deinterleave，静态计数 | 去掉 intrinsic；当前生产关系无非零 intrinsic 赋值，其原费用需逐图核对 |
| 循环 | 所有祖先 scf.for 次数相乘；常量正 step 用 ceil((upper-lower)/step)，空循环 0，未知或非正 step 估 2；乘法/累加饱和 | 保存 scope，但不用于计价 | 明确迁移遗漏；不是新的优化目标 |
| solver 后续顺序 | compute-visible stride 数、stride factor 和、preferencePenalty、较晚 materialization | 前两项与 placement 保留；删除 preferencePenalty | preference 删除符合此前用户要求，不能恢复旧偏好 |
| 指令数 | 不作为全指令数优化目标 | instructionTotal 只作诊断，不直接参与优劣排序 | 不应加总指令数目标来掩盖 Compute 缺失 |
| 同布局实现选取 | 旧各类手写 relation/实现 | fragment 按 total/memory/coupling 比较，再按 ID 字典序 | 新的实现预选；缺失费用会先影响这里，随后影响全局 solver |

代码锚点：主线 `lib/PTO/Transforms/VMI/Layout/VMILayoutCostGraph.h:132`（累计）、`:192`（循环）、`VMILayoutConflictSolver.cpp:396`（coupling）、`:461`（顺序）。当前 `lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp:37`（类别）、`:180`（累计）、`:630`（图角色接入）、`VMILayoutConflictSolver.cpp:39`（前三层）、`:65`（实现预选）、`:485`（后续层）。stride 吸收 op 列表也已核对：主线 `VMILayoutOpClasses.cpp:24` 与当前 solver `:365` 等价。

Python 并没有另一套完整 solver 计价：`tools/vmipat-gen/vmipat_framework.py:370` 仅统计角色，且不接受 Compute；`vmipat_gen.py:260` 起把计数和逐节点 costRoles 写入 catalog；C++ CostModel `:630` 起读取角色并建图，`:180` 汇总。因此 Compute 缺失横跨 Python 角色合同与 C++ 累计，不能只补一个 pattern。

主线 Compute 全部使用点：`VMILayoutCostOperations.cpp:546` group reduce、`:696/:702` deinterleave_extf、`:1385` 普通计算超出 dense baseline 的 carrier、`:1569` native widening；`VMILayoutCostMaterialization.cpp:171` block-mask permutation。恢复时必须对应这些原收费规则，不能给所有语义指令统一收费。

本节完成通用规则、比较顺序和角色传递链的对照；不是所有 pattern 角色逐条审计，也不声称 193 个失败已全部归因。具体各图的 LayoutRearrangement、新增 memorySetup、旧 intrinsic 的对应数量仍需逐类核对。主线 total 实质为已计价计算加重排，当前注释将它简化为纯重排并声称 Preserve original objective，与源码不符。


## 主线计价恢复实施记录（2026-11-22）

基线仍为 origin/master `3ffcf6c7e2046641db64be9346d3885ddd6ad701`。
本次不是“全部对齐完成”：已恢复 Compute、scf.for 权重、memoryTotal 第二目标、
intrinsic coupling；未恢复用户要求移除的 preferencePenalty。

Python 中普通 carrier 算术仅额外 part 收费；native extf/extsi/extui、group-reduce
收费动作显式标 Compute。BF16 same-layout interleave 和整数 group-slot unpack 标
intrinsic。block-mask b32 C↔BD2/BD4 已移植主线 encode/gather/compare 发射图，
四种计数与主线公式一致；没有对旧 predicate tree 人工套用主线价格。

验证命令（build 指 `.work/build-recon`，LLVM 工具来自 build-shared）：
- `ninja -C <build> -j4 pto-test-opt pto-vmi-data-cost-test` 成功。
- `VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json python3 -m unittest discover -s tools/vmipat-gen -p test_memory_cost_roles.py`：14 通过。
- 同命令 `-p test_cost_roles.py`：10 通过，覆盖 block-mask 计数及软件 divide 额外 carrier 归一化。
- `llvm-lit -v <build>/test/lit/vmi_new/{vmi_group_reduce_addi_i16,vmi_to_vpto_data_layout_cost,vmi_layout_equal_cost_memory_cast_compute}.pto`：2 通过、1 失败。
  i16 group-reduce 恢复一条 vcgadd；成本测试覆盖空循环、常量循环、未知循环及嵌套乘积。
- `llvm-lit -v --filter='(group_reduce|block_mask|integer_extension|extf|truncf|loop)' <build>/test/lit/vmi_new`：71 中 51 通过、20 失败。
  其中 dense_group_slot_registry 的 unpack→intrinsic 校验已更新并独立复跑通过（25.8 秒）。
  其余失败未修改 FileCheck 期望；没有重跑全量，不能声称之前 193 个失败已解决。

剩余差异必须区分成本恢复与发射变化：
- `group_slot_load.py:load` 对 slots8 采用逐组 vlds + vsel，主线
  `VMIToVPTOPatternInternals1.cpp:1184` 用 unit-stride vsldb；主线
  `VMILayoutCostOperations.cpp:814` 按结果 arity 计读取，再收费 lane-stride 变换。
  当前逐组读取不能计为一次来伪装等价；需在 ReadEnvelope/对齐合同内恢复对应发射候选，
  然后验证同一 memory→cast→compute 链。目前该链依然选择不同布局。
- block-mask 现有长 FileCheck 锁定旧 predicate tree，恢复主线向量图后检查不匹配；
  输出已通过 `-verify-each`，但尚未更新这份期望，不计为通过。
- BF16 等其他 lowering/支持域差异沿用前述分类，不能由 Compute 修复覆盖。

完整日志保存在 `.scratch/reduction-cost/cost-align-*.log`。代码检查标准入口受到
既有 `.scratch/native16-pinned` 越界符号链接影响而中止，另以同一检查器的扫描函数
限定成本相关目录中的 35 个现有改动文件检查：0 errors、0 warnings；不宣称全树合规。

## 成本修复后失败复核（2026-11-22）

范围：上一轮相关测试剩余 19 项，加 equal_cost_memory_cast_compute，共 20 项；
不是全量剩余失败数。最终二进制逐项 llvm-lit 重跑：20/20 失败，0.64 秒。
基线 origin/master 仍为 `3ffcf6c7e2046641db64be9346d3885ddd6ad701`。
证据目录 `.scratch/reduction-cost/classify-final/`：`lit.log`、`results.json`、
`<测试名>.<RUN行号>.{mainline,current}.{out,err,check}`。
每个直接 RUN 用相同当前输入和原 pass 参数分别运行两个 pto-test-opt，然后以原 FileCheck 检查。
其中 signless 用 LLVM split-file 先拆分，正确结果单列 `signless.{assign,lower}.*`；
results.json 中该测试的 `%t` 未展开结果作废，不作为编译失败证据。

下表按主要问题分组，组内仍可能有发射差异，不能把“布局与主线一致”解释成全部实现等价。

| 分类 | 数量 | 用例（省略 .pto） | 核实结果 |
| --- | ---: | --- | --- |
| 布局选择已与主线一致，原检查要求另一布局/实现 | 12 | vmi_layout_assignment_group_reduce_{slots8,slots8_store,typed,s16_store,s16_truncf_broadcast_store,s32_store,s32_broadcast_reduce,maxf_quant}；vmi_layout_assignment_dense_group_reduce_multi_consumer；vmi_to_vpto_group_reduce_gb4_contiguous_slots1；vmi_to_vpto_extf_vmipat_default；vmi_to_vpto_truncf_bf16x2_dynamic_tail | 比较实际类型/数据流而非 selected 字符串。slots8 要求无 slots 的旧拼写；s32/gb4/multi/maxf 要求旧 D2/D4 链，两个版本均选 C→slots1；typed/s16 系列两个版本均选 D2→slots8。extf 两版本均用 BF16 interleave，检查却要求 BF16 vcvt；dynamic_tail 两版本均没有检查要求的 D2 预转换。 |
| 与主线不同的候选/费用路径 | 4 | vmi_layout_assignment_group_reduce_half_block；vmi_vmipat_integer_extension_dense_group_slot_default；vmi_vmipat_integer_extension_signless_default；vmi_layout_equal_cost_memory_cast_compute | 下文分别说明，不能更新预期来宣称对齐。 |
| 布局一致但 memory 发射显著不同 | 1 | vmi_to_vpto_block_mask_granularity | ASSIGN 两版本均通过；LOWER 两版本均不符合当前检查。当前相对主线少 4 vsstb、4 vsldb，多 32 vscatter、4 vgather2_bc 等。不能仅因第一个失败为 i16/i32 常量就归为旧 mask 检查。 |
| 当前可编译、基线整文件拒绝 | 2 | vmi_vmipat_cast_completion_truncf；vmi_layout_assignment_group_load_block8_truncf | 前者主线拒绝 bf16x2→f4E1M2x2 的 relation；当前 D2/D4→f8 直接转换，不符合要求先转 C 的检查。后者主线 no complete legal plan；当前 group_load D4→D2，LOWER 通过但 ASSIGN 不通过。不能称为相对主线编译退化，也不能据整文件拒绝证明其中每个子函数均不受支持。 |
| 两版本都拒绝、测试却要求成功 | 1 | vmi_to_vpto_group_reduce_legacy_slots_invalid | 固定无 slots 的 group-reduce 结果不匹配合法 relation；主线报 no registered group_slots layout support，当前报 no generated layout relation。不是新增编译失败。 |

四个真实路径差异的源码原因：

1. **half_block：缺少主线候选。** 主线 f16 N64 选 C/LS2→slots8，发射 vzunpack＋vcgadd；
   当前 C→slots1，发射 8 vcadd。`patterns/reductions.py:194` 的 `_native_group_windows`
   要求每个 group 填满整个 VLane，LS2 的间隔点位不满足；`:235` 明确排除了 half/quarter-block。
   主线 `VMIToVPTO/VMIToVPTOPatternInternals4.cpp:2083` 则把 HalfBlock 映到 OneBlockVcgadd。
   这是候选域差异，不是 Compute 恢复失败。恢复前需要核实 padding/mask 数值语义，不能直接放宽判定。
2. **dense integer：转换成本与主线仍不同。** 主线 `Layout/VMILayoutCostMaterialization.cpp:292`
   对 C↔group-slots 各收一次 Pack/Unpack；当前 `patterns/ensure_layout.py:164` 的 alias
   在有效点位相同直接返回输入，无发射也无费用。因而当前可免费进入 C，执行 natural unpack，
   再免费返回 slots8；主线直接 slots8 intrinsic unpack。直接 intrinsic 与 C unpack 总价可相同，
   但前者有 intrinsic coupling、后者 unpack 不计 coupling，所以当前绕路占优。
   不能对零发射图假造一条指令成本；需明确如何保持既定主线成本语义。
3. **signless：多数旧预期本身已不符合主线，另有零成本别名选择差异。** 正确拆分后两个版本
   assignment/lowering 均成功。C→D2、g8s8ls2→g8s8ls4→g8s8、LS2→D2 都与主线一致；
   仅 LS2→C 的函数当前绕经等位置 group-slots，主线直接 vcvt。原因与上项 alias 收费差异相关；
   不应把整份文件描述成 signless 类型拒绝。
4. **equal_cost：不止费用表。** 当前 group_slot_load 使用 4 vlds＋3 vsel，主线一次 vsldb；
   当前 load 输出 slots8LS4、cast 后绕 C 做 vabs，主线全链 slots8。
   `patterns/group_slot_load.py` 与主线 `VMIToVPTO/VMIToVPTOPatternInternals1.cpp:1184`
   发射合同不同，再叠加第 2 项免费 alias。不能把四次读取计一次来匹配主线。
   两者对最终 solver 最优解的独立贡献尚未做反事实隔离，不宣称唯一原因。

布局已一致的 12 项仍有发射维护问题：slots8 lower 文本完全相同；s32_store、gb4、multi
主要多出逐组地址 constant/muli/addi；s32_broadcast、s16_truncf_broadcast 的通用
`patterns/group_broadcast.py:63` 逐组 vselr/vsel 图明显多于主线；maxf_quant 当前多 2 vcmax，
其冗余来源待进一步核查。这些差异不改变已核实的布局一致结论，但还不能全部标为纯测试残留。

建议处理顺序：先解决 alias 计价合同和 half-block 候选缺失，再恢复经过读范围证明的
vsldb/vsstb 发射，随后处理 broadcast/reduce 冗余；最后更新已经证明与主线相符的旧检查。
本轮只新增分析记录，没有修改产品或 FileCheck 期望，也未重跑全量测试。

### C↔slots8 费用与实际发射核对（2026-11-22）

结论修正：同 stride、单 carrier 的 C↔slots8 是**主线成本多计**，并非当前漏记真实指令。
主线 `VMIToVPTO/VMIToVPTODataLayoutInternals.cpp:158` 判断
`isVMISingleCarrierGroupSlotAlias` 后直接 `forwardIdentityLayoutParts`，返回原 Value；
`LayoutSupport/VMILayoutSupportGroupSlots.cpp:127` 明确两侧 group/lane 的位置相同。
但 `Layout/VMILayoutCostMaterialization.cpp:292` 仍为该路径添加 Pack/Unpack。
因此不应在 VMIPAT 零发射图中补虚构费用来机械对齐主线。

实测来自已有 dense_group_slot_default 的 assignment 输出，提取其中 14 条 ensure_layout，
逐条作为独立函数保留原输入/输出类型，两个二进制均执行 `-vmi-to-vpto -verify-each`。
命令：`<mainline或current pto-test-opt> .scratch/reduction-cost/classify-final/existing-dense-bridges.mlir -vmi-to-vpto -verify-each`。
两边 exit 0：12 条同 stride 桥接在两边都是直接 return 参数、零指令；另外 2 条
N=1 的跨 stride 桥接主线分别产生 1/2 条 vzunpack（附类型 view），当前直接透传，
因为唯一有效元素始终在 lane0。这两条属于额外的实现优化，不能混称同 stride 透传。
输入与双方完整输出保存为 `existing-dense-bridges{,.mainline,.current}.mlir`。

还核实了一个独立差异：将当前已分配布局的完整 IR（只移除 selected 属性）送主线
`-vmi-to-vpto -verify-each`，主线拒绝第一个 ui8→ui16 C→C extui：
`source/result layouts do not match a legal cast table row`。
证据 `dense-assigned-mainline-lowered.err`。因此当前绕 C 路径不仅费用不同，
还使用了新增 `integer_extension_natural.py` 的 C→C unpack 候选；主线不具备这一候选。
现有测试中 ui8→ui16 G8、i8→i32 G2、ui16→i32 G4、si16→si32 G8 的最终 unpack
数据流与主线直接 slots8 扩宽相同（常量 op 拼写不同），不能仅凭 VMI 中多了 ensure 就认为增加指令。
这一发现补正上节 dense integer 的归因：免费 alias、候选域、intrinsic/unpack coupling
分类均需分别核对；不能把整项差异都称为计价迁移错误。
本次未修改产品或测试预期。

### Alias / integer cost / group-slot block load 修正（2026-11-22）

- `patterns/integer_extension_natural.py` 的语义 widening unpack 从本轮开始前的
  `unpack` 改为 `intrinsic`，与 dense group-slot replacement recipe 一致。
  主线 `VMILayoutCostOperations.cpp:1566` 明确 replacement recipe 计 intrinsic、
  native widening 计 Compute；不改 C++ cost objective，不给 alias 虚构指令费用。
  新增 Python 检查遍历 natural integer 图，验证每条 unpack 均计 intrinsic。
- `patterns/group_slot_load.py` 新增 144 条 unit-stride、slots8/stride1 block 候选，
  发射一次 vsldb。必须证明有效地址 aligned32，并提供 ReadEnvelope(32, logicalBytes)。
  stride2/4 可由既有独立布局转换承载；不把布局转换塞入 load 图。
  `docs/isa/micro-isa/03-vector-load-store.md:290` 明确块 mask 不缩小 32B 读取且必须对齐。
  主线 slots8 load 仅检查 unit stride，缺少这些证明；因此旧 equal_cost case 的动态
  offset 不应强行恢复 vsldb。此前将该差异直接称作“退化需恢复”不够准确。
- 新增 `vmi_vmipat_group_slot_load_block.pto`，strict assignment→lowering 验证：
  memref<8xf32> offset0 选 vsldb；memref<4xf32> offset0、memref<9xf32> offset1
  保留四次精确标量读取。原 scalar-packet checker 区分 1728 条 exact 与144条 guarded
  block 合同，仍逐条验证 exact 的数据位置和读取范围，不放宽旧 FileCheck。
- 更正上一节 signless 的执行状态：保存的 mainline stderr 实际在 N1 LS2→D2 残留
  VMIExtUI，整文件 lowering 失败。不能将诊断内的部分已降级 IR 当作完整成功结果。
  当前同一文件完整 assignment→lowering exit0，结果见 signless-after-fix.mlir。
  LS2→C 的 slots8 路由仍输出 unsigned vcvt + PAT_VL16，覆盖所有有效位置。

验证命令与结果：

- `ninja -C <build-recon> -j4 pto-test-opt`：成功；生成385437条规则。
- `VMIPAT_TEST_ODS_JSON=<build-recon>/vmipat/PTOOps.json python3 tools/vmipat-gen/test_cost_roles.py`：11/11通过。
  最初误用 vmipat-scratch 的旧 ODS JSON，缺 vgather2_bc，未执行测试；改用实际构建输入后通过。
- `llvm-lit -v <build-recon>/test/lit/vmi_new --filter='(group_slot_load|integer_extension_dense_group_slot_default|integer_extension_signless_default|equal_cost_memory_cast_compute)'`：12项，7通过5失败，21.90秒。
  失败为 layout_assignment_group_slot_load、to_vpto_group_slot_load、equal_cost_memory_cast_compute、
  integer_extension_dense_group_slot_default、integer_extension_signless_default；均未更新旧期望。
  dense N1 仍选 native vcvt；signless 仍与旧 ASSIGN 期望不符；equal_cost 的未知对齐阻止块候选。
- 完整日志：`.scratch/reduction-cost/alias-load-fix-{build,lit-final}.log`。
  scoped changed-code扫描4个Python文件0 findings，git diff --check通过。
  全树检查仍被既有 `.scratch/native16-pinned` 越界符号链接阻止，不宣称全树通过。

本轮无 ODS/ABI/CLI/Python前端合同变更；仅 pattern 发射候选、成本标注及回归验证。
没有重跑全量 lit，没有将上述5项标为解决，也没有提交。

### N=1 semantic widening cost experiment (2026-11-23)

The natural contiguous and dense group-slot integer extension patterns now mark
single-live-element `vsunpack`/`vzunpack` as `compute`, rather than `rearrange`:
only lane zero is observable and widening remains charged once per instruction.
N>1 classification is unchanged. No solver priority or FileCheck was changed.

Validation: `VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json python3 -m unittest
 discover -s tools/vmipat-gen -p test_cost_roles.py` passed all 11 tests;
`ninja -C <build> pto-test-opt -j8` passed. Binary catalog inspection confirmed
`extui_i8_to_ui16_c_c_unpack_1` and `extui_i8_to_ui16_g8s8_1` have
`scalar,compute`, while `extui_i8_to_ui16_ls2_c_1` retains
`predicateSetup,view,compute`.

The existing `vmi_vmipat_integer_extension_dense_group_slot_default.pto` lit
still fails: the N=1 case continues selecting vcvt and emits the same
pset/vbitcast/vcvt sequence. Removing the rearrangement penalty makes the local
costs equal; it does not guarantee selection of unpack. Therefore the earlier
explanation that the coupling penalty alone explains this failure was incomplete.
The remaining scope selection/tie behavior needs tracing before changing the
expected output. Logs: `.scratch/reduction-cost/n1-{compute-build,lit}.log` and
`n1-compute.ir`. The compliance checker could not finish because an existing
`.scratch/native16-pinned/.../__init__.py` path resolves outside the repository;
`git diff --check` passed.

#### N=1 tie traced to completion

Temporary runtime tracing in `FrontierConflictSolver::extend` (removed after
capture) produced `.scratch/reduction-cost/n1-trace.log`. Both pilot and exact
search enumerate, in order: dense unpack, LS2 vcvt, dense LS2 vcvt, contiguous
unpack. All have `(total,memory,rearrangements,computeStride,strideSum,position)`
`(1,0,0,0,0,0)` at the cast stage. Dense candidates share one continuation key;
contiguous-result candidates share another. `insertPareto` retains the first
entry when `compareFrontierEntries` returns zero. Thus contiguous unpack is
merged into the earlier LS2 vcvt state; dense unpack survives separately.

At return, dense unpack has position score 0; LS2 vcvt has score 1 because its
contiguous result needs a zero-instruction alias to the explicit packet return
layout. Both now have the same continuation key. The final tie breaker prefers
a larger position score, so vcvt replaces dense unpack. This score counts layout
attribute differences without checking whether a conversion emits instructions.
The LS2 is an operand-use layout, not a value layout, so the value-only stride
sum is also zero. No missing candidate or extra charged unpack remains after
the N=1 role correction. The selected physical IR is valid; its preference is
caused by existing tie/alias bookkeeping, not a lower instruction cost.

### Zero-instruction alias position fix (2026-11-23)

`VMILayoutConflictSolver::getMaterializationPositionScore` now ignores conversions
whose selected generated VMIPAT pattern has `instructionTotal == 0`. Data and
mask conversions use the same existing catalog queries as physical costing;
there is no N=1, cast-op, or layout-name exception. Physical cost comparison is
unchanged. Unknown conversions are not presumed free.

Rebuilt with `ninja -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt -j8`.
Ran `llvm-lit -v /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/test/lit/vmi_new/vmi_vmipat_integer_extension_dense_group_slot_default.pto`:
**1/1 passed**, including assignment and lowering RUN lines. Six unpack cases
retain packet layouts without gratuitous alias bridges; N=1 i8->ui16 now emits
one vzunpack, matching the actual mainline physical output. The N=1 si8->si32
case still selects one vcvt over two unpacks. Updated assignment checks to verify
layouts/dataflow instead of generated IDs; physical lowering checks unchanged.
Logs and assigned/lowered IR: `.scratch/reduction-cost/alias-position-*`.
This is targeted validation, not a new full-suite result.

### Signless extension default: isolated baseline comparison (2026-11-23)

Reproduced `vmi_vmipat_integer_extension_signless_default.pto` after the alias
position fix: ASSIGN still fails in all five functions. Ran LOWER FileCheck
independently: it also has five mismatches. No expectations or product code
changed during this investigation.

Split `assignment.pto` into individual functions and ran each with both current
`pto-test-opt` and `.scratch/current-master-3ff/build/tools/pto-test-opt/pto-test-opt`,
using `-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto -verify-each`.
The baseline source is an extracted tree without `.git`; git commands inside it
resolve the enclosing checkout and must not be used to identify its revision.
Its `VMILayoutCostOperations.cpp` SHA256 matches `git show 3ffcf6c7e:<path>`.

- i8->i16 C->D2 and ui8->i16 C->D2: baseline and current VPTO are textually
  identical, each selecting EVEN/ODD vcvt. Test expects vzunpack then vdintlv.
  Two compute vcvt actions cost total=2, couplings=0. Unpack (N=2, rearrange)
  plus vdintlv costs total=2, couplings=2, so the former wins the existing
  coupling tie-break. Mainline native widening charges Compute per result
  carrier (`Layout/VMILayoutCostOperations.cpp`, buildCastConversion).
- i8->i16 LS2->C: baseline/current VPTO textually identical, PAT_ALL+EVEN vcvt.
  Test expects PAT_VL16 and packet-layout alias bridges.
- i8->i32 g8s8ls2: same physical dataflow and PAT_VL32 in baseline/current;
  differences are constant dialect/placement and SSA numbering. Test expects
  PAT_ALL and a contiguous intermediate instead of the packet layout.
- N=1 i8->i32 LS2->D2: baseline individually fails VMI-RESIDUAL-OP; current
  emits one unsigned P0 vcvt with PAT_ALL. Test expects PAT_VL32 and packet
  aliases. Only lane zero is live, and `_register_tiny_ls2_d2` explicitly
  supplies this one-part graph. Do not claim mainline successfully lowers it.

Artifacts: `.scratch/reduction-cost/signless-next-lit.log`,
`signless-next-lower-check.log`, `signless-next-new.ir`, and per-function
`signless-next/*.old.{ir,err}`. Whole baseline module failure is not treated as
successful lowering evidence. This investigation stops before updating lit.

#### Signless lit expectations updated (2026-11-23)

With user approval, updated the five ASSIGN cases to check layout types and
SSA dataflow without pattern IDs. LOWER now checks EVEN/ODD unsigned vcvt
results for the two C->D2 cases, PAT_ALL for direct LS2->C and N=1 LS2->D2,
and PAT_VL32 for the group-slot LS4 conversion. Retained unsigned source/result
views, return ordering, and the negative signed-conversion LLVM checks.
No product code changed. Full single-file `llvm-lit -v` passed (1/1, 0.84s),
including assignment, VPTO lowering, and LLVM emission. `git diff --check`
passed. Log: `.scratch/reduction-cost/signless-updated-lit.log`.

### Correction: provenance of extf default lit (2026-11-23)

`vmi_to_vpto_extf_vmipat_default.pto` is a feature-branch test introduced by
`ddaca95c8a2184798c44f28b7710129562eeb077` (56 added lines), not a mainline
regression test. `git ls-tree` finds no such path at either baseline
`3ffcf6c7e2046641db64be9346d3885ddd6ad701` or local `origin/master`
`297a791c7c4f632f7c1fc02bf4f777a313b4ea2a`. The original feature test already
expected four BF16 vcvt operations and selected the C->D2 pattern explicitly.
Running the baseline executable on this feature test input establishes only
an output comparison; it does not establish a failing mainline lit. Earlier
wording implying that mainline's own test had stale expectations was incorrect.
Current ASSIGN passes and LOWER fails. Baseline/current assignment layouts
match (ignoring generated selection metadata); both emit a C->D2 adapter and
same-layout BF16 interleave widening. Artifacts: `extf-next-{old,new}.ir` and
`extf-next-{old,new}-assign.ir` under `.scratch/reduction-cost/`.
No test expectation was changed in this investigation.

User requested removal of this feature-only test after the provenance correction.
Deleted `test/lit/vmi_new/vmi_to_vpto_extf_vmipat_default.pto`; no lowering,
layout selection, or cost implementation changed. This removes the test rather
than making its previously failing expectations pass.

### Dynamic tail restored; next slots8 failure (2026-11-23)

Restored the mainline dynamic-tail test's C->LS4, two P0 casts and two PK4_B32
stores. Kept checks for current index-width clamping and store-mask intersections.
The complete `vmi_to_vpto_truncf_bf16x2_dynamic_tail.pto` lit passed (1/1).

Next reproduced `vmi_layout_assignment_group_reduce_slots8.pto`: mainline's
original check includes `num_groups = 8, slots = 8`, but this branch changed it
to `num_groups = 8` without slots. Baseline and current both select the former.
The current LOWER checks pass independently (one vcgadd, then return); ASSIGN
fails on the missing slots field in the expectation. The branch also introduced
a misleading comment describing deinterleave and store aliasing although this
input has no store and the selected lowering is directly vcgadd. No edits to
this next test yet.

### Slots8 expectation corrected; slots8 store investigated (2026-11-23)

Corrected the slots8 test to retain `slots = 8` and replaced the inaccurate
comment with the direct vcgadd behavior. Complete lit passed (1/1).
The next `vmi_layout_assignment_group_reduce_slots8_store.pto` still fails:
this branch replaced mainline's direct slots8 reduce->store checks with a
no-slots reduce plus ensure_layout. Actual baseline/current both retain slots8
and feed group_store directly. Current LOWER checks pass independently.
Physical output comparison shows the same vcgadd->vstus(count=8)->vstas(count=0)
flow; differences are constant dialect/placement and addptr type printing.
Artifacts: `.scratch/reduction-cost/slots8-store-{old,new}.ir`.
No changes to the store test yet.

### Slots8 store corrected; typed reduction investigated (2026-11-23)

Restored the slots8 store check to direct reduce->group_store dataflow and
corrected its comment. Complete lit passed (1/1).
Next reproduced `vmi_layout_assignment_group_reduce_typed.pto`. Relative to
origin/master, this branch added three selected-pattern-ID assertions containing
`g8s0` and removed `slots = 8` from all three result layout checks. Baseline and
current both select D2 inputs and slots8 results for f16, widened si16, and i32.
Assignment IR differs in independent adapter placement and generated selection
metadata, not the operand/result layouts or dependencies. Artifacts:
`.scratch/reduction-cost/typed-{old,new}.ir`. This test has only an assignment
RUN; no end-to-end lowering result is claimed. No edits to this next test yet.

### Typed reduction corrected; s16 store investigated (2026-11-23)

Removed the typed test's three generated ID assertions and restored slots=8
result layouts. Complete lit passed (1/1).
Next reproduced `vmi_layout_assignment_group_reduce_s16_store.pto`: its branch
expectations require a no-slots result followed by ensure_layout to slots8,
whereas mainline checks require direct slots8 reduction->store. Current ASSIGN
fails on that difference; current LOWER passes independently. Baseline/current
physical dataflow agrees: data/mask deinterleave, two vcgadd, vadd with PAT_VL8,
then vstus(count=8) and vstas(count=0). Current adds integer bit views around
data deinterleave and differs in independent instruction ordering, constant
representation and addptr printing. Artifacts: `s16-store-{old,new}.ir` under
`.scratch/reduction-cost/`. No changes to this next test yet.

### S16 store corrected; broadcast chain exposes emission expansion (2026-11-23)

Corrected s16 store's direct slots8 dataflow check and comment; full lit passed.
Next `vmi_layout_assignment_group_reduce_s16_truncf_broadcast_store.pto` fails
ASSIGN because branch expectations demand g8s0 and an LS2 adapter before
broadcast. Baseline/current instead agree on slots8 reduce -> contiguous f32
broadcast -> LS2 f16 truncf -> store. However this is not only a stale check:
current LOWER passes its branch-modified eight-vselr assertion, whereas actual
baseline emits two vselr. Baseline constructs indices lane>>4 and (lane>>4)+4
with vci/vshrs/vadds. VMIPAT group_broadcast.py `_register_case.lower` loops
per group, broadcasts each scalar lane using vdup/vselr, then assembles each
output with masks and vdup/vsel. Thus eight groups produce eight vselr plus
assembly rather than one indexed selection per output register. This emission
expansion is inside the selected broadcast implementation, not a changed layout.
Artifacts: `.scratch/reduction-cost/s16-broadcast-old.ir` and
`s16-broadcast-{old,new}-lower.ir`. No edits to this next test or pattern yet.

### Mainline broadcast lowering audit (2026-11-23)

Read the complete mainline path before selecting a replacement implementation:
`VMIToVPTOPatternInternals5.cpp:974` delegates to `lowerGroupBroadcastParts`
(`VMIToVPTOPatternInternals1.cpp:2012`). Layout contracts come from
`LayoutSupport/VMILayoutSupportGroupBroadcastTables.inc` and shape validation
from `VMIToVPTOPatternInternals7.cpp:1635`. The selector and materialization
implementation is `VMIToVPTOPatternInternals1.cpp:1375-2047`.
These implementation/table/shape files have no diff between extracted baseline
3ffcf6c7e and local origin/master 297a791c7; their cost operation differs only
in an unrelated named-constant cleanup.

Mainline dispatch is not a per-test optimization:

| Condition | Mainline lowering |
| --- | --- |
| FullPartMultiple block class | Constant selector; slots1 directly uses register vdup LOWEST, slots8 uses cached constant-index vdup then vselr per output chunk |
| Contiguous unit stride, nonconstant | Shared vci ramp divided by groupSize using vshrs |
| Contiguous lane stride, nonconstant | Shared ramp divided by groupSize*resultLaneStride |
| Deinterleaved/block-deinterleaved, nonconstant | Shared ramp divided by vcgBlockElems (32-byte block lanes) |
| Source stride >1 | Shift the shared ramp left, and scale baseSlot by source stride |
| slots8 | Add scaled baseSlot to shared ramp; cache selectors by base index; one vselr per output chunk |
| slots1, nonconstant | Map valid result lanes to source chunks; vdup LOWEST per participating source and vsel with lane masks |

Block classification order matters: Compact is tested before FullPartMultiple.
Do not replace the constant criterion with only groupSize>=physicalLanes.
Mainline validates every live lane against firstGroup+lane/period and checks
that slots8 references remain in one source chunk. Padding lanes are ignored.
The selector uses storage-width unsigned indices but preserves payload types.
Mainline source validation explicitly limits index widths to 8/16/32 even though
the layout table's default width list includes 64; table presence alone is not
proof of executable 64-bit support. Current _layout_pairs mirrors the table
rows but the emitted graph ignores the selector classification and caching.
Its generic per-group vselr + masked merge replaces both mainline slots8 ramps
and slots1 direct vdup. Thus fixing only this N=128 test would miss the cause.

Cost: mainline `PlanGraphBuilder::buildGroupBroadcast` at
`Layout/VMILayoutCostOperations.cpp:483` records one Semantic action per output
carrier. Semantic does not contribute to the primary total in
`VMILayoutCostGraph.h:151`; current `VMILayoutCostModel.cpp:217` retains that
policy. Current emitted semantic helpers change diagnostic instruction counts,
but are not a new primary compute penalty. Do not change solver weights/roles
as a shortcut for restoring the emitter.

For the failing N=128 f32 G=8 slots8->C case, groupSize=16: mainline reuses
vci(0)>>4, selects once at base0 and once at base4. Current emits eight constant
selectors and masked merges. Both use the same assignment layouts. The next
implementation should port the above mainline branches and selector reuse into
Python pattern construction, preserve the supported layout candidate set, and
validate live-lane mappings across all existing broadcast entries. Keep the
64-bit table/lowering discrepancy explicit; do not silently shrink or broaden
that contract. This audit changed no pattern, cost model, or lit expectation.

### Group broadcast implementation and exhaustive check (2026-11-23)

Implemented the audited branches in `tools/vmipat-gen/patterns/group_broadcast.py`.
There is no new C++ selector or emission fallback. `slots=1` uses register
`vdup LOWEST` and merges participating groups with `vsel`. `slots=8` constructs
one shared ramp (or constant indices), scales it by source stride, caches each
base offset, and emits one `vselr` per output carrier. C uses period groupSize,
LS uses groupSize*laneStride, D/BD uses 32-byte block lanes. Full-carrier groups
use constant indices unless the earlier compact table row matches.

Supported rows mirror the mainline table: compact C; quarter/half-block LS4/LS2;
one-block C/LS2 and source-stride2/4 C; two-block C/D2/BD2; four-block
C/LS2/D4/BD4; full-carrier multiples C and slots1 D2/D4. The integer8 and
integer16 source-stride extensions remain subject to their original table
conditions. N is 1/2/4/8/64/128/256, G is 1/2/4/8 and divides N; widths are
8/16/32. Mainline's source verifier rejects 64-bit indices.

A table row alone is insufficient: mainline rejects partial output carriers
outside compact/LS rows. Removed 320 such generated combinations (1977 ->1657).
Compact exemption also depends on source stride and type, and the first matching
row: the integer16 compact extension follows the general one-block stride2 row.
This is a general support-boundary correction, not a failing-case exception.
Native integer/f16/bf16/f32 payloads preserve their types. Existing FP8/tf32/custom
support retains unsigned same-width views because physical vdup/vselr verifiers
do not uniformly accept those native payloads; these are not claimed as native
mainline support.

Validation artifacts under `.scratch/reduction-cost/`:

- `VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json VMIPAT_R_FAMILY=patterns.group_broadcast python3 tools/vmipat-gen/test_r_semantics.py`: 1657 graphs pass every valid lane; also checks slots8 has exactly one vselr/output and slots1 has none.
- `<build>/tools/pto-test-opt/pto-test-opt broadcast-all-fragments.mlir -o /dev/null`: all 1657 physical graphs verify.
- Same executable with `broadcast-all-assigned.mlir -vmi-to-vpto`: all 1657 assigned combinations lower successfully (`broadcast-new-all.mlir`).
- Baseline executable with `broadcast-native-assigned.mlir -vmi-to-vpto`: all 921 native combinations succeed. Current succeeds on the identical file; per-function counts of vdup/vsel/vselr/vci/vshrs/vshls/vadds agree in all 921 functions. This count comparison supplements, not replaces, live-lane correctness.
- `ninja -C <build> pto-test-opt -j 4`: passes; catalog generation 130.50s.
- `llvm-lit -sv <build>/test/lit --filter='(group.*broadcast|broadcast.*group)'`: 22 tests, 15 pass, 7 fail, 7.40s. Both changed regressions (s16_truncf_broadcast_store and slots1_four_block) pass. No full-suite pass is claimed.

Remaining lit failures were replayed against both executables, without changing
checks to conceal them: dense_group_users, multi_consumer, group_load_s32_stride,
and group_reduce_s32 fail current branch checks on baseline too (stale layout or
expanded emission assertions; group_load also differs upstream). no_e2b passes
baseline but currently selects slots1 via the preceding group load, so vdup/vsel
replaces its expected vselr; that assignment difference remains outside this
emitter correction. partial_packet's `load-safety` option is absent on baseline;
four_group_f32_layout_assigned contains a dist_mode rejected by baseline. These
seven need separate input/assignment/check reconciliation, not broadcast emitter
exceptions. Logs are `<test-name>.<RUN-line>.{old,new}.log` and
`broadcast-lit-final.log`.

Cost model and solver weights were not modified. Scoped diff whitespace checks
pass. The required repository changed-code checker could not complete because
an existing scratch symlink escapes the repository
(`.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py`); see
`broadcast-compliance.log`. No commit was made for this correction.


### Remaining seven broadcast-related failures: causal audit (2026-11-23)

This audit changes no product code or lit expectations. Evidence is retained in
`.scratch/reduction-cost/seven/`. Baseline executable is
`.scratch/current-master-3ff/build/tools/pto-test-opt/pto-test-opt` (3ffcf6c7);
current executable is `.work/build-recon/tools/pto-test-opt/pto-test-opt` from
the repository root. Compared relevant baseline sources with local
`origin/master` 297a791c: planner, conflict solver, broadcast table and lowering
Internals0/1 are byte-identical. CostOperations differs only by replacing a
literal `2` with `mlir::pto::kValue2` in deinterleave_extf, unrelated here.
This is a local-ref comparison, not a claim of fetching remote HEAD.

Common replay, using each executable and each of the seven inputs:
`pto-test-opt INPUT -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment`;
append `-vmi-to-vpto -vpto-combine-reductions` for physical output. Files are
`TEST.{old,new}.{assign,lower}.{ir,err}`. Exact RUN/FileCheck failure logs also
remain in the parent directory. Special-case replays are described below.

| Test suffix | Actual cause and evidence | Repair direction |
| --- | --- | --- |
| broadcast_dense_group_users | Both versions choose contiguous throughout, slots1 reduction; branch checks demand D2/D4. The test has scalar broadcast, no group_broadcast op. Additionally, current create_group_mask loses the mainline constant-active branch: for active=32/group_size=32 it emits a per-lane index construction, adding 256 vdup and 252 vsel. Source: patterns/create_group_mask.py:46-85, versus baseline Internals0.cpp:1957-1977 selecting lowerConstantMask. Thus it is not merely a stale check. | Restore constant group-mask emission, then restore layout checks to actual mainline C/slots1; avoid freezing scalar SSA plumbing. |
| group_broadcast_multi_consumer | Load/reduction/multiply branch is D2 in both, not C as the branch check expects. Mainline couples both broadcasts to D2; current chooses D2 for multiply and C for cast, then f16 LS2 with two PK_B32 stores instead of EVEN/ODD vcvt + vor + one dense store. This is a solver search change, not a broadcast emission bug or changed weights. Baseline Planner.cpp:92-132 groups identical relation domains; ConflictSolver.cpp:1043-1095 constrains later members in both searches. Current ConflictSolver.cpp:1261-1268 restricts grouping to pilot only. The trace multi-main-trace.log shows second broadcast domain=3 but only one transition per frontier entry (78->80), confirming coupling. | Keep the distinction explicit: adopting independent exact choices changes behavior even with identical pricing. Do not label this a missing broadcast pattern. Branch assertions need replacement after this behavior is accepted. |
| group_load_s32_stride_broadcast_reduce | Mainline chooses BD4 with four vsldb; current chooses C with 256 scalar BRC loads and slots1 reductions. New group_load.py:338 requires aligned32; input offset is arbitrary. Scalar fallback is eligible, block path is not. This changes the whole optimal downstream layout. Scratch control changes only offset to off*8; current returns four vsldb. | Resolve the added alignment eligibility against the intended mainline memory contract; do not change cost weights or bless 256 reads through FileCheck. |
| group_reduce_s32_broadcast_reduce | Mainline and current both choose C -> slots1 -> C. Both emit 16 vcadd, 8 vdup, 4 vsel, 4 vmul, 8 vsts. Branch checks were rewritten to require D4 adapters and vcgadd. Mainline test diff confirms the prior C assertions were replaced on this branch. | Restore semantic C/slots1 assertions; tolerate equivalent scalar address construction and omit IDs. |
| group_slot_broadcast_no_e2b | Mainline emits one vsldb followed by four vselr. Current adds aligned32 to the unit-stride block candidate (group_slot_load.py:94-96); arbitrary offset fails it, selecting eight BRC loads into slots1, then eight vdup/four vsel. A scratch off*8 control restores one vsldb/four vselr. No E2B occurs in either version. Baseline Internals1.cpp:1184-1240 checks unit stride but does not check address alignment. | Same alignment-contract issue as group_load; the broadcast graph correctly follows the source layout it receives. |
| group_slot_broadcast_partial_packet | Exact current RUN with precombine and load-safety=error succeeds through lowering. G2/G4 each read one PAT_VL1 block, then vci>>5 or >>4 and one vselr; checks still require two/four vselr and forbid vshrs, i.e. the superseded per-group emitter. Baseline cannot run identical command (no load-safety option); omitting it still fails because precombine creates a memref group_broadcast_load unsupported there. Without precombine baseline broadcast also emits one vselr per function. | Update broadcast instruction expectations while keeping the strict bounded-read checks. Do not claim exact baseline pipeline passes. |
| group_broadcast_load_four_group_f32_layout_assigned | Original unified dist_mode=brc input is rejected by baseline. Scratch four-canonical.pto uses the equivalent group_broadcast_load/store internal syntax: baseline bf16 emits E2B, but f32 already emits four BRC loads. Current emits four BRC loads for both. E2B pattern group_broadcast_load_e2b.py:31-32 requires ReadEnvelope(bits, groups*bits/8): eight physical source elements versus only four logical ones. Bare pointer has no tail extent proof; aligned offset alone does not provide it. | Separate bf16 eligibility change from the f32 expectation that does not match baseline. Decide padded-read contract; do not manufacture extent proof from alignment. |

Extra controls and pricing:

- `pto-test-opt four-canonical.pto -vmi-mask-granularity-assignment -vmi-layout-assignment -vmi-to-vpto`: both executables succeed; outputs `four-canonical.{old,new}.ir`.
- Exact partial-packet flags: `-vmi-lower-unified-to-legacy -vmi-pre-assignment-combine -vmi-mask-granularity-assignment -vmi-layout-assignment=load-safety=error -vmi-to-vpto=load-safety=error`; current succeeds, `partial-exact.new.ir`. Baseline replay without safety options fails on memref, `partial-exact.old.err`.
- `plan-price-main multi-{old,new}-noid.ir`: existing scratch tool replays each fixed layout plan through baseline relation enumeration and pricing. Old plan total=7, memory=3, coupling=1; new plan total=6, memory=4, coupling=0. Logs `multi-{old,new}-oldprice.log`. The one-unit difference is the cast vor merge; extra packed store is secondary memory cost. No weight change is needed for this ordering.
- `main-stages-opt ...multi_consumer.pto -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment -vmi-layout-assignment -o /dev/null` uses the existing scratch instrumented baseline solver; its candidate/transition trace is `multi-main-trace.log`. Together with source inspection it explains why baseline cannot choose the independently cheaper mixed broadcast plan.
- Aligned-offset controls are `group_slot_broadcast_no_e2b-aligned.new.ir` and `group-load-aligned.new.ir`. A first group-load control based on stripping assigned IR was invalid because it left an ensure_mask_layout with identical endpoint types; it was discarded and rerun from original unassigned input. No product/test input was changed.

Conclusion: these seven are not seven remaining broadcast emitter defects.
They contain obsolete expectations, a missing constant-mask lowering branch,
a real exact-search change, added memory alignment restrictions, and a padded
E2B-read restriction. Full lit was not rerun in this read-only investigation;
last measured related suite remains 15/22. No commit made.


### Create-group-mask mainline lowering restoration (2026-11-23)

Scope: `create_group_mask.py`; ordinary `create_mask` remains unchanged.
Constant operands now select disjoint clamped ranges and generate consecutive
true predicate runs. Empty/full packets use one pset; arbitrary prefixes use
plt; separated runs use pnot/pand/por. Dynamic b32 C/D2/D4/BD2/BD4 for N>=64
use vci and vector arithmetic. D2/D4 first generate contiguous predicates and
apply the existing predicate deinterleave graph, whose roles restore conversion
pricing without changing the cost model. Index values are clamped before i32
narrowing. Existing extended/small carrier domains retain the fallback.

Validation artifacts: `.scratch/reduction-cost/create-mask-audit/` and
`create-mask-focused.log`. Rebuilt pto-test-opt; catalog generation took 139s.
N=256 dynamic C/BD2 emit four vci and four vcmps, no vdup/vsel; D2 adds two
pdintlv_b32 and D4 adds four. The s32 dynamic assignment returns to mainline C.
The s16 assignment still differs from mainline BD2 because of the independently
identified load alignment eligibility change; that memory contract is outside
this fix. Tests assert mask dataflow without new pattern-ID dependencies.
The wider mask-producer test has an unrelated constant_mask function-signature
expectation failure. The compliance checker remains blocked by the existing
`.scratch/native16-pinned/python/ptoas/mlir/_mlir_libs/__init__.py` escaping symlink.
No verifier-domain change or cost-model weight change is included.

Focused configured lit run (`--filter=create.*mask`): **9/9 passed**, 94.82s.

### Mainline-consistent expectation repairs (2026-11-23)

The full run after create-group-mask repair discovered 2290 tests: 2106 passed,
183 failed, 1 unsupported (753.98s). This is the last full-suite measurement.
Audited those failures against local origin/master `297a791c7c4f632f7c1fc02bf4f777a313b4ea2a`;
the baseline executable is revision `3ffcf6c7e2046641db64be9346d3885ddd6ad701`.
Relevant planner/conflict solver/cost sources were compared as described above;
no remote HEAD refresh is claimed. Audit evidence is under
`.scratch/reduction-cost/expectation-audit/`: `results.json`, per-test
`main.pto`, `*.old.ir`, `*.new.ir`, compiler errors and FileCheck diagnostics.
The initial replay classified 96 tests without a mainline counterpart, 20 with
complex RUN commands, 56 differing, and 11 passing mainline checks on both tools.
These are replay categories, not proof that all differences are defects.

Restored checks only where review confirmed mainline-consistent layouts and
relevant lowering. Current RUN pipelines and noncomment inputs are preserved.
Checks allow selected-pattern metadata without binding to its private IDs.
The vexpdif repair only adds the actual slots=1 layout field. No compiler,
solver, candidate eligibility or cost-model changes are included in this batch.

Repaired tests:

- `vmi_layout_assignment_call_argument_boundary`
- `vmi_layout_assignment_f8_compute_f8`
- `vmi_layout_assignment_mask_granularity_f32_f16_store`
- `vmi_to_vpto_iota_group2`
- `vmi_layout_assignment_group_reduce_s32_store`
- `vmi_layout_assignment_vexpdif`
- `vmi_layout_assignment_reduce_addf`
- `vmi_layout_assignment_reduce_addi`
- `vmi_layout_assignment_dense_store_group_slots`
- `vmi_to_vpto_group_reduce_gb4_contiguous_slots1`
- `vmi_to_vpto_gs1_consumer_matrix`
- `vmi_layout_assignment_reduce_minmaxf`

Focused configured lit command: `llvm-lit -v <build-recon>/test/lit --filter
"(<the twelve stems above>)\.pto$"`; exact results are in `fixed-lit.log`.
All **12/12 pass**. No native rebuild is needed for expectation-only changes.
The full suite has not been rerun; do not report an inferred remaining count as
a new full-suite measurement.

Excluded from blanket expectation repair: mask_remat (real constant-mask
lowering difference), intlv_mask_f16, group_slots_fanout, iota_remat,
blockquant_bf16_group4_scale_expand_vmi_opt, group_reduce_maxf_quant and
block_mask_granularity. Passing broad mainline checks alone was not used to
accept those differences. The trial mask_remat ID relaxation was reverted.
Complex pipelines and tests without a mainline counterpart remain outside the
proven expectation-only category. No commit made in this batch.

### Interleave all-active restoration (2026-11-23)

Mainline `297a791c`, `VMIToVPTOPatternInternals4.cpp:946` onward:
`zeroInactiveResults` skips statically all-active masks; contiguous, lane-stride
and zero-copy paths all call it. The previous Python module comment claiming
mainline ignored masks was wrong and is corrected. Both interleave roots now
register mutually exclusive `AllActiveMask` / `NotProvenAllActiveMask` branches
for the same layout domain. The latter includes unknown masks and is the
complement of the same native proof query, not proof of a false lane.
No solver or cost-model changes. Merely adding a guarded fast candidate was
insufficient: dense paths tied under the existing objective and could retain
clearing; the final implementation makes eligibility mutually exclusive.

Built `pto-test-opt` successfully (catalog generation 141.49s).
Python `test_interleave_default test_all_active_mask`: 10/10 pass with
`VMIPAT_TEST_ODS_JSON=<build>/vmipat/PTOOps.json`.
Configured lit filter `(vmi_interleave_all_active|vmi_layout_assignment_intlv_mask_f16)\.pto$`:
2/2 pass (0.30s). The new test has 18 combinations: both roots, dense/strided/
forwarding layouts, full/partial/dynamic masks. The original f16 test checks
logical-full masks in a partially occupied physical register, with no zero dup.
`check_vmipat_interleave.py <pto-test-opt> --assigned`: 708 generic graphs,
354 roundtrips, 2124 predicate checks; graph/direct/explicit-pmode/assigned
lowering all pass. Guarded graphs are exercised through the native lit pipeline.

Broader `vmi_vmipat_interleave_default` retains a pre-existing failure in the
`vdintlv_forward_c_d2_f32` store expectation (expects physical vdintlv/vstsx2);
the dynamic mask branch involved is unchanged. Do not relax that store check
as part of this repair. Mainline replay of the entire new test fails on dynamic
lane-stride mask conversion, so no blanket mainline-executable pass is claimed;
mainline source explicitly establishes the mask-clearing rule above.
Evidence: `.scratch/reduction-cost/interleave-{build2,lit2,native-matrix}.log`.
Compliance scan remains blocked by the pre-existing escaping scratch symlink
listed above. Changed logic uses validated single-mask operands and existing
bounded proof traversal; no new address/index arithmetic or external inputs.
No full-suite rerun or commit in this repair.

### Expectation rescreen after interleave repair (2026-11-23)

Corrected `vmi_vmipat_interleave_default` forwarding stores: mainline and
current output both store [a0,b0,a1,b1] at element offsets 0/64/128/192 after
mask clearing. Commit 416ec0ba3 had changed the check to vdintlv + vstsx2.
Keep distinct destination checks at both VPTO and LLVM levels.

Rescreen explicitly includes branch-only tests: lack of a mainline test file
is not grounds for skipping execution of its input with the baseline tool.
Among 169 failures observed during the fresh full run, replayed the failing
simple pto-test-opt stage with both binaries. 15 have identical stage output
apart from VMIPAT selection metadata. Lowering those outputs and applying
canonicalize/CSE proves identical complete VPTO for two more tests:
`vmi_to_vpto_fp_to_int_merged_vmipat_default` (direct D4 -> D2 merged casts)
and `vmi_vmipat_vcvt_integer_widen_default` (direct C -> D2 EVEN/ODD vcvt).
Corrected their checks, preserving result layout and dataflow assertions.
All three focused configured lit tests pass (3.39s). No lowering, solver or
cost-model changes. Relevant baseline lowering sources have no diff between
3ffcf6c7 and local origin/master 297a791c.

The other 13 stage matches are NOT claimed as complete behavior matches:
10 have different canonical VPTO and 3 fail lowering. Other replay categories:
59 different stage outputs, 68 compilation failures, 26 complex pipelines,
1 shell-redirection command requiring separate review. These are screening
categories, not root-cause conclusions. Evidence in
`.scratch/reduction-cost/rescreen/results.json`, per-test old/new outputs,
`rescreen-fixed.log`, and full-run `rescreen-lit.log`/`rescreen-lit.json`.
The full run began before the two cast expectation fixes; use their focused
rerun results separately rather than adjusting the full-run totals by inference.
