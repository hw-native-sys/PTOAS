# VMI→VPTO 并行迁移审查（2026-10-16）

本轮把逐 chunk 二元运算、比较/选择、交错/合并分给三个子任务。它们共享同一工作树，主任务逐项审核 ODS、生成器、layout 关系、OneToN 接口和真实工具输出。审查结果是：当前 catalog 的端口契约仅支持单个 VReg 输入；本轮不能把这些子族记为已迁移。未合入不完整源码，原有 1005 条规则和默认路径保持不变。

| 子族 | 已确认的物理图/候选 | 阻塞的通用契约 | 本轮结论 |
|---|---|---|---|
| 逐 chunk 二元运算 | 临时试验为 `vadd/vsub/vmul/vmin/vmax/vand/vor/vxor` 写出 34 条完整 contiguous 候选；`vadd f32x128` 图为 `pset_b32` 与两个 `pto.vadd(lhs[i], rhs[i], pred)` | catalog 只有 `sourceType`，matcher 要求 `getNumOperands()==1`，layout relation 只创建 operand 0，OneToN 只取 `getConvertedValues(..., 0)` | 生成/fragment 可行；**尚未接入实际 trial**，不能计为覆盖 |
| 比较/选择 | ODS 有 `cmpf/cmpi/select/vselr` root；mask 结果和多逻辑输入均为真实接口 | catalog 的 `resultType`/`sourceType` 固定 VReg；`cmpf/cmpi` 必需 `predicate` attr；当前 `Registry`、matcher 和 cost relation 无多端口/Mask 契约 | 待通用多端口合同后迁移，未提交候选 |
| 交错/合并 | `vintlv/vdintlv` 已有各 5 条 layout rows，现有 C++ 处理结果顺序 | 需要把输入组、输出组、交错顺序显式放进 pattern；现有 catalog 和 OneToN trial 均按单输入/单 VReg 结果读取 | 待通用多结果和端口顺序合同后迁移，未提交候选 |

## 实测命令与输出

- 基线：`python3 -S tools/vmipat-gen/vmipat_gen.py --ods-json /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/vmipat/PTOOps.json --arity-output /tmp/vmipat-a.inc --output /tmp/vmipat-p.inc --summary /tmp/vmipat-s.json` → `VMIPAT_OK rules=1005 ops=709`。
- 临时二元模块与通用 Python 多输入试改：同一命令 → `VMIPAT_OK rules=1039 ops=709`；summary 显示新增 34 条，`binary_vadd_f16_256` 输入/输出 physical parts 为 4/2，cost 为 `instructionTotal=3, semantic=2, predicateSetup=1`。生成的 SSA 文本为 `pto.vadd(%arg0,%arg2,%v0)` 和 `pto.vadd(%arg1,%arg3,%v0)`；代码样本保存在 `/tmp/vmipat-pointwise.py`，不参与构建。
- `cmake --build /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon --target PTOASCompiler -j4` → 成功；`pto-test-opt /tmp/vadd.pto -vmi-lower-unified-to-legacy=ptodsl-vcvt-trial=true -vmi-layout-assignment=ptodsl-vcvt-trial=true -vmi-to-vpto=ptodsl-vcvt-trial=true` → 退出 0，但输出为旧路径的两个 `pto.pset_b32` 加两个 `pto.vadd`，且 selection 阶段没有 `pto.ptodsl_pattern`，证实候选未被选择。
- 回退临时改动后重跑基线，输出恢复 `VMIPAT_OK rules=1005 ops=709`；`git status --short` 仅有本轮开始前的两个无关未跟踪文档。

## 下一步设计门槛

先一次性扩展通用 pattern 契约：ODS root 的逐 operand/逐 result 类型（VReg、Mask 及必需 attrs）、每个 operand 的 physical 端口分组、layout relation 的全部端口、cost materialization 的多输入、OneToN 映射的全部 converted operand 分组，以及 fragment 返回值与多结果映射。用一个二元、一条 mask 结果、一条双结果交错 pattern 共同验收，且要求真实 selection 标记、fragment 执行和旧 lowering VPTO 序列对账通过。之后再批量纳入各族，避免只增加 catalog 数字却没有生效。

锚点：`tools/vmipat-gen/vmipat_framework.py`、`tools/vmipat-gen/vmipat_gen.py`、`include/PTO/Transforms/VMIPTODSLTrialPatterns.h:18-88`、`lib/PTO/Transforms/VMI/VMILayoutPlanner.cpp:1265-1290`、`lib/PTO/Transforms/VMI/VMILayoutCostModel.cpp:573-610`、`lib/PTO/Transforms/VMIToVPTO/VMIPartsTrial.cpp:81-125`、`include/PTO/IR/VMIOps.td:160-181`。交错 layout rows 见 `lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc` 和对应生成表；具体双结果图需下一轮实测。
