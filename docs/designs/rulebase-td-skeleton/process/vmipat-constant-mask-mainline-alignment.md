# Constant mask 的主线对齐（2026-11-30）

基线为 `origin/master` 的 `72e84642c`，使用 `.scratch/mainline-72e84642-lit-audit/build/tools/pto-test-opt/pto-test-opt` 实测。

## 范围与根因

`patterns/constants.py` 的 non-splat 分支此前用逐元素 vdup/vsel 构建整数向量，最后 vcmps 生成 predicate；主线使用物理 true lane 的连续区间。已有 `constant_mask_values` 仅在 Python 提供 root_attributes 时生效，实际 C++ 绑定只替换 scalar，未改变图。问题不是单个布局或 solver cost 权重。

现在所有 constant_mask 的 b8/b16/b32、合法 N、contiguous/deinterleaved/block_deinterleaved/group 与合法 lane_stride 均使用同一规则：每片 prefix（含空/全真）直接构造；非 prefix 用共享 ALL、区间端点 prefix、pnot/pand、por 合并。原有 `granularity * lane_stride <= 32` 域限制保留。

## 编译接线

Python pattern 提供物理 lane→逻辑 dense-i1 下标和完整 prefix/interval/union 模板。片段中的 `pto.vmipat.dense_runs` 是编译内部绑定元数据，不是用户 op。`VMIPATDenseRuns.cpp` 只读取 dense 内容、找连续 true 区间、克隆模板，不解释 layout、不构造 PTO 指令。其复杂度有物理 lane 数（最多 256）上界。

`bindVMIPATAttributes` 在 cost 和 lowering 的共同入口展开同一片段。展开后的每条指令沿用 Python 的 role；cost model 校验并使用展开后的角色序列，保留原计价权重。最终发射移除内部 role 注解。catalog 的 instructionTotal 仍描述未绑定模板；实际计价不得拿它替代展开后的图。

## 验证

- `cmake --build ../../../build-recon --target pto-test-opt -j 8` 成功；该构建已没有名为 `ptoas` 的 Ninja target，初次同时请求它失败，随后使用真实 target。
- `.scratch/bitcast-next/mask-domain.pto` 共 1146 个组合，两边运行 `-vmi-layout-assignment -vmi-to-vpto -verify-each`，完整输出 `cmp` 相同（39072 行）。覆盖所有合法 N、native granularity/layout，以及空、全真、半前缀、交替、周期稀疏、首尾置位。
- 永久 lit `vmi_vmipat_constant_mask_runs.pto` 调用独立 SSA 位语义验证器，同样检查 1146 个组合，明确拒绝 vdup/vsel/vcmps 绕路。
- `test_constant_mask_runs.py` 四项通过，包含 8-lane 全部 256 个 payload、稀疏、多片和 payload 不泄漏。
- 已有 nonprefix、mask_splat、r_producers CHECK 更新为主线 predicate 数据流；原始 `vmi_mask_producers_assigned` 无需修改即可通过。

## 其他发现（未当作本次通过项）

旧 `check_vmipat_producers.py --root pto.vmi.constant_mask` 在进入 lowering 前即因独立域清单要求 b64/b128 carrier 而失败；其实际图构造已改为使用真实 payload，但未扩大产品域来满足旧清单。另一个 vector constant splat 单测仍要求两片共享一条 predicate，与现有每片独立构造不同，本次未改 vector constant lowering。

全工作树合规扫描被既有 `.scratch/native16-pinned` 外链阻断。对本次相关文件调用同一检查器后，C++多行条件的括号检查报错经人工核实均有大括号；本次引入的超长注释已修正。工作树其他既有修改的长行未作为本次修复范围。
