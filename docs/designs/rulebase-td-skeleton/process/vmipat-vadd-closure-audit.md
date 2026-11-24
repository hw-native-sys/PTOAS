# vadd VMIPAT 闭环审计（2026-10-17）

本轮核对了 ODS、VMI verifier、旧 lowering、Python catalog 以及三条实际执行路径。当前生成器已能为 `pto.vmi.vadd` 生成双数据 operand、可选 mask、`pmode` 缺省/zero、合法元素类型与 element count 的 contiguous pattern；`pto-test-opt` 实测 default、trial、direct 均命中并产生 `pto.vadd`。

## 已证实

- ODS 在 `include/PTO/IR/VMIOps.td` 声明固定 `lhs/rhs`、variadic mask、optional `pmode` 和单 result。
- verifier 在 `lib/PTO/IR/VMI/VMIArith.cpp` 接受 `i8/i16/i32/f16/bf16/f32`，拒绝 bf16x2，mask 至多一个且 `pmode` 仅缺省或 `zero`。
- 当前生成器命令输出 `VMIPAT_OK rules=1682 ops=709`，其中 vadd 有 50 条 contiguous 规则。
- `test/lit/vmi_new/vmi_vmipat_binary_trial.pto` 实测两输入在 N=64/128 上生成每个 physical part 一条 `pset_b32 + vadd`；`vmi_vmipat_binary_mask.pto` 实测显式 mask 直接逐 part 配对。
- 单独 probe 了 N=1/2/4/8/64/128/256 与 contiguous、lane_stride 2/4、deinterleaved 2/4、block_deinterleaved 2/4；旧 lowering 均能完成转换（588 个组合，84 个含明确 vadd 输出的代表性组合核对通过）。

## 本轮新增验证

- 生成器已将具体 `N` 通过 `ContextVar` 显式传入 lowering，并新增 vadd 的静态 deinterleaved/block-deinterleaved 规则；catalog 从 1682 增至 1782 条，其中 vadd 从 50 增至 150 条。
- 重新构建 `pto-test-opt` 成功。对 N=64/128 的 deinterleaved、block-deinterleaved vadd，trial/direct 输出均为逐 physical part 的 `pset PAT_VL* + pto.vadd`，与旧 lowering 的代表性输出一致；显式 mask 仍逐 part 直连。

## 未完成与阻塞

旧 lowering 对非 contiguous layout 的 predicate 不是固定 `PAT_ALL`：lane_stride 可能使用 `plt_b*` 运行时前缀 mask；f16/i8 等还会 `pset_b32/b16 + pbitcast`；deinterleaved/block/group-slots 依赖每个 part 的 active lane 数（例如 `PAT_VL32`、`PAT_VL8`）。当前 Python graph 没有把具体 `N`、layout、part index 注入 lowering，也没有 ODS 图节点表达动态 `plt` 的 scalar/result 合同，因此把这些 layout 直接加入 vadd 会产生错误 mask 或隐藏状态。

因此本轮不能宣称 vadd root 全覆盖，也不能删除 `OneToNUnifiedMaskedOpPattern<VMIVaddOp, VaddOp>` fallback。下一实现门槛是先扩展 Python pattern API，使 count/layout/part 成为显式展开参数，并支持 `plt_b8/b16/b32` 的多结果节点；随后逐格对账旧 IR 与生成图，再关闭 fallback。

## 2026-10-17 增量实测

- contiguous vadd 已由分散的 3 条示例规则改为 verifier 支持的 `i8/i16/i32/f16/bf16/f32`，并覆盖 `i8/si8/ui8/i16/si16/ui16/i32/si32/ui32` 存储类型、`N=1/2/4/8/64/128/256`、有/无 mask；生成 1032 条规则。
- 对生成 catalog 分批执行 `pto-test-opt -vmi-lower-unified-to-legacy=ptodsl-vcvt-trial=true -vmi-layout-assignment=ptodsl-vcvt-trial=true`，1130 条当前 vadd 规则全部选择命中；再加 `-vmi-to-vpto=ptodsl-vcvt-trial=true`，1130 条均无残留 `pto.vmi.*`。
- 新增 `test/lit/vmi_new/vmi_vmipat_vadd_contiguous_matrix.pto`：f16/i8 的 `N=64` 尾块、显式 mask、`pmode=zero`、f32 `N=1` 的选择和 lowering 检查通过。
- 新增 `test/lit/vmi_new/vmi_vmipat_vadd_invalid.pto`：`pmode="merge"` 被 verifier 拒绝，FileCheck 通过。
- ODS 图框架新增通用 typed attribute literal，可表达 `pto.constant -> pto.plt_b*` 多结果节点；已用独立 fragment 解析验证，未加入 vadd 专用 C++ 分支。
- 静态 lane-stride 已纳入：i8/si8/ui8 的 ls2/ls4、f16 的 ls2，覆盖全部合法 N 和有/无 mask；真实 default/trial lowering 产生与旧路径一致的 `pset + pbitcast + pto.vadd`（或直接 mask + pbitcast）。
- 尚未完成：f16 ls4、f32 ls2/ls4 的动态 `plt_b16/b32` 图，以及这些布局的显式 mask 合同；因此仍不能移除 `OneToNUnifiedMaskedOpPattern<VMIVaddOp, VaddOp>` fallback。

## 2026-10-18 动态 lane-stride 复核

- 修正 Python binary graph 的 lane-stride active-lane 计算：按 concrete data arity 分配逻辑前缀；旧算法按 mask carrier 容量切分，会在 `i8/ls2/N=256` 等组合产生 `PAT_VL0`。
- 重新生成 `VMIPATPatterns.gen.inc` 后，`vadd` 共 1137 条（历史快照，后续补入可物理表达的显式 mask 规则）；direct `-vmi-to-vpto=ptodsl-vcvt-trial=true` 分批覆盖 1137/1137，无残留 `pto.vmi.*`。
- 先前对 `i8/ls2/N=256` 的 `PAT_VL0` 报错来自误用顶层旧 build-recon binary；正确工作树 build-recon 刷新后该错误消失。
- 正确工作树中 default、vmi-parts-trial、direct rule 三路径均已对历史 catalog 的 1137 条规则逐批通过；因此 vadd pattern 本身不再需要旧 C++ fallback。

## 2026-10-18 最终闭环复核

- 正确工作树与构建目录：`.work/upstream-port/workspaces/port-upgrade-recon` / `.work/build-recon`。
- 生成命令输出 `VMIPAT_OK rules=2783 ops=709`；summary 中 `pto.vmi.vadd` 为 **1151** 条，覆盖双数据 operand、可选 mask、缺省/`pmode=zero`、ODS verifier 接受的元素类型与 `N=1/2/4/8/64/128/256`，以及 contiguous、deinterleaved、block-deinterleaved、group-slots、已验证 lane-stride 矩阵。
- 逐批执行 `pto-test-opt -vmi-lower-unified-to-legacy=ptodsl-vcvt-trial=true -vmi-layout-assignment=ptodsl-vcvt-trial=true`：1151/1151 通过；再加 `-vmi-to-vpto=ptodsl-vcvt-trial=true`：1151/1151 通过且无残留 `pto.vmi.*`。
- 逐批执行 `pto-test-opt -vmi-layout-assignment=ptodsl-vcvt-trial=true`：1151/1151 通过；direct `-vmi-to-vpto=ptodsl-vcvt-trial=true`：1151/1151 通过。
- `vmi_vmipat_vadd_contiguous_matrix.pto` 实测通过；`vmi_vmipat_vadd_invalid.pto` 实测按预期拒绝 `pmode="merge"`。Python 编译、`git diff --check`、changed-code compliance 均通过（`errors=0 warnings=0`）。
- 旧 `OneToNUnifiedMaskedOpPattern<VMIVaddOp, VaddOp>` 已审计：vadd 的生成 pattern 已覆盖所有当前合法且可执行组合，fragment 直接表达 predicate setup、physical `vadd` 与结果 arity。当前 fallback 仍保留在通用 arithmetic pattern 注册中，作为未标记/未来新增形态的安全回退；本轮不删除它，也不把“全量 catalog 通过”误写成已完成 fallback 删除。

- 显式 mask 边界复核：`f32` 的 lane_stride 2/4 与 `f16` 的 lane_stride 4 没有可表达的物理 mask granularity（`physical_parts_mask` 拒绝 carrier width > b32）；正确工具实测 layout assignment 报 `VMI-LAYOUT-CONTRACT: no complete legal VMI layout plan exists`。这些是 verifier 接受但当前无物理执行合同的组合，不计入 1151 条“合法且可执行”规则，fallback 保留。
