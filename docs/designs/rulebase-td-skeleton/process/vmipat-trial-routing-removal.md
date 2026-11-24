# VMIPAT trial routing removal

本次清理冻结了 VMIPAT 的默认匹配路径。生成目录中的
`VMIPATPatterns.gen.inc` 现在按具体 root、类型/布局签名和属性匹配；不再
通过 `pto.ptodsl_trial` 属性或 `--ptodsl-vcvt-trial` 开关改变候选集合。

旧的 `VMIPTODSLTrialPatterns.inc` 已删除，其中的 unified `pto.vmi.vcvt`
候选也已删除。`pto.vmi.vcvt` 仍由 unified-to-legacy 的 `lowerVCvt` 分派到
legacy cast root；VMIPAT 只覆盖已冻结的 legacy cast roots。

独立的 `vmi-parts-trial` 仍保留。它是固定端口 PDLL 的实验/对账开关，与
VMIPAT 的默认签名匹配无关。

实测：

* `python3 -S tools/vmipat-gen/vmipat_gen.py ...` 输出 `VMIPAT_OK rules=44201 ops=709`；
* 不带任何 trial 选项，`pto.vmi.extf` 生成两个 `pto.vcvt`，`pto.vmi.vadd`
  生成 `pto.vadd`，均无残留 `pto.vmi.*`；
* `cmake --build .work/build-recon --target PTOASCompiler pto-test-opt -j4` 通过；
* 合规检查 `checked_files=22 errors=0 warnings=0`。

提交：`a090a84fb`。

## 清理后回归与当前覆盖（2026-10-26）

在 `bc75ad933` 后重跑 `a090a84fb` 改过的 17 个 lit 文件，并补测
12 个受影响的旧默认用例和一个 `N=1` 负例：合并执行
`llvm-lit -s -j 8 <build-recon/test/lit/vmi_new/对应文件>`，实测
**30/30 通过**。这里 30 是本次聚焦文件数，
不是整个 `vmi_new` 测试集。修正的断言检查具体的 `extf/truncf/trunci/
extui/extsi/fptosi/sitofp` root；`channel_merge` 用例删除了属性清理后
失效的 `sed 's///'` 命令。`N=1` 的 `f16→f32 c→d2` 仍会报
`VMI-RESIDUAL-OP`，现由 `vmi_vmipat_extf_n1_unlowered.pto` 明确验证，
不能计入已完成的端到端签名。

从 `register_rules(load_schemas(PTOOps.json))` 读取当前生成目录，按
`DEFAULT_ROOTS/DEFAULT_PATTERN_IDS` 统计以下九类 legacy cast root 的
**有限签名规则行**；这些数字不是完整的 verifier 合法域，也不保证
所有上下文可完成 lowering：

| root | 生成 | 默认选用 | 当前判断 |
| --- | ---: | ---: | --- |
| `extf` | 12 | 12 | 仅 f16/bf16→f32 `c→d2`；N=1 未生成 |
| `truncf` | 140 | 140 | f32→f16/bf16、`c→ls2`；默认与旧输出对账 |
| `trunci` | 935 | 935 | cast 表有限域内可执行签名已覆盖；新增 280 条完整 VPTO IR 与旧路径逐字节对账 |
| `extui` / `extsi` | 各 54 | 各 54 | 有限扩宽图 |
| `fptosi` | 3516 | 3516 | 有限属性、布局组合 |
| `fptoui` | 624 | 624 | 有限属性、布局组合 |
| `sitofp` | 112 | 112 | 有限图全集进入默认集合；完整 VPTO IR 与切换前逐字节对账 |
| `bitcast` | 25949 | 25949 | 其中 22654 行也作为关系候选；仍需按签名核验 |

因此旧的 `OneToNVMIRuleCastOpPattern`/`VMIRuleEmitter` 仍服务未覆盖或
未默认选择的签名。三类的新图已经接入生成器和 CMake，生成器实测输出
`VMIPAT_OK rules=44968 ops=709`。上一轮逐个把 `trunci` 的 623 个图
规范化为物理 IR，与切换前直接 `-vmi-to-vpto` 的完整 IR 比较，
**623/623 字节相同**；这覆盖输入接线、merge 链、结果顺序、类型和属性。
`sitofp` 的 112 个直接输出在切换前后也 **112/112 字节相同**。
上一轮首批切换的聚焦 lit **34/34** 通过；本轮新增默认集合的回归结果见下文。
默认选择现在由两类有限图的注册 ID 直接产生，并以 655/112 条的
数量门槛拒绝意外扩容；生成和默认数都已核对。若重写规则但维持数量，
仍须重新执行完整 IR 对账。
直接签名差分只验证显式布局的 root 输入，不能推出所有布局分配上下文
也已经迁移完成。

`trunci` 的 `slots=8` 组布局已补入四组可执行关系：`ui32→ui16`
`ls1→ls2`、`i32→ui8` `ls1→ls4`、`ui16→ui8` `ls1→ls2` 和
`ls2→ls4`，各含 N=1/2/4/8 与 SAT/NOSAT。独立探针枚举
216 个组合，旧路径接受 32、拒绝 184；32 个生成图与旧物理 IR
逐字节一致，默认切换后的 32 个输出也逐字节一致，拒绝集合未变。
当前 `getVMIPhysicalDataElementType` 仍返回逻辑元素类型；之前
“宽承载类型无法表达”的判断不准确。NOSAT、D2/D4 与单槽 group
的已生成图也已默认启用。`sitofp` 的
si8→f16 `ls2→c` 与部分 group-slot 形态同样被明确排除，因为旧 VPTO
路径无法完成或端口数不一致。

本轮聚焦回归：`test_integer_narrowing.py` **8/8**，五个相关
lit **5/5**。先前 `vmi_layout_assignment_trunci_lane_stride.pto`
的 ASSIGN 断言漏掉了 `trunci` 到 `group_store` 间由布局分配插入的
`ensure_layout`；更新断言后，ASSIGN 与 LOWER 两条 RUN 均通过。
这是 store 消费者所需的布局转换，最终 VPTO 仍含原有 `vpack` 和
`vsts`，并未证明可删除该转换。

额外尝试了按文件名筛选的 239 个 `vmi_new` 用例。该批包含耗时很长的
矩阵脚本，约 17 分钟后人工终止，lit 报 `Passed 5 / Failed 22 /
Skipped 212`，**不能当成全量通过或全量失败结论**。22 个已报告失败
中 12 个在旧 DP 基线 `baseline/four_arm_verdict.result.json`；其余
10 个包括 packed FP4 `extf/truncf` 用例；其中两个独立复现为
`VMI-RESIDUAL-OP`，其余失败原因待查。这 10 个不在该旧基线中，
其引入时间待查；该批次当时只改测试和文档，未改这些用例所跑的产品代码。扩展回归需要按图族
拆批次运行并建立当前基线。

## `trunci` 有限域补齐（2026-10-26）

从 cast 布局表组合出 1,908 个候选（N=1/2/4/8/64/128/256，
16→8、32→16、32→8，SAT/NOSAT），运行
`python3 -S .scratch/audit_trunci_domain.py <build-recon>/tools/pto-test-opt/pto-test-opt
<build-recon>/vmipat-scratch/trunci-domain-audit-post.json`：旧路径可执行 935，
现有 VMIPAT 图覆盖 935，缺图和有图却被拒绝均为 0。新增 280 条
包含 `si32→si8` 的 dense/factor SAT 路径及 group slots=1/8 的可执行类型组合。
其中 `si32→si8` 借 `ui32→ui8` 的 `vcvt`，并用 `vbitcast` 保持逻辑类型；
没有插入布局转换。

先以旧二进制保存 280 条完整 VPTO IR，再用
`python3 -S .scratch/compare_trunci_missing.py <worktree> <pto-test-opt>
<trunci-domain-audit.json> <trunci-missing-baseline.json>` 对比生成的物理图：
**280/280 完整 IR 相同**。重建后用
`python3 -S .scratch/compare_trunci_default.py <pto-test-opt>
<trunci-domain-audit.json> <trunci-missing-baseline.json>` 对比默认 lowering：
**280/280 相同**。重建输出 `VMIPAT_OK rules=45248 ops=709`；
`test_integer_narrowing.py` **9/9**，相关 lit **7/7**。

本节数字更新上表 `trunci` 行：有限图 **935/935**；前述 655/655
是上一轮快照。`docs/isa/vmi-isa/00-architecture-overview.md` 的
“Legal L” 表已经规定公开 VMI/PTODSL 的 N 仅为
`{1,2,4,8,64,128,256}`，N=32/130/512 均不属于这个合法域，
无需为它们扩展 VMIPAT 图。旧 IR 接受这些 N 是实现差异：
`VMIVRegType::verify()` 只检查 N>0，`VMITruncIOp::verify()`
也不检查七值域；旧 lowering 对 `ui32→ui16 c→ls2 SAT` 的
N=32/130/512 实测成功。架构文档当前仍将这些额外正数 N
称为内部 IR 兼容输入，故 935 只证明公开有限域内、上述 cast 表
布局组合的覆盖，尚不能单凭此删除 `trunci` 的 C++ fallback。
后续应先核对并迁移内部 IR 旧用例，再按既定有限域统一收紧
`VMIVRegType`/`VMIMaskType` 的类型 verifier，
同时审计 cast 表之外的签名；不应为非法 N 参数化生成图。

## `trunci` TD 合法关系全表审计（2026-10-26）

以 `VMILegalityRules.td` 中 `kLegalCastLayoutPatterns` 及
`kSpineScopedLegalCastLayoutPatterns` 的宽度、类型类别、N、源/结果布局字段
直接生成 `trunci` 的候选；只取 8/16/32 位整数、源宽大于结果宽、
N∈`{1,2,4,8,64,128,256}`、SAT/NOSAT。`getTruncISupport()`
经 `getNarrowCastSupport()` 查询这两张表；另一个 BF16 特例只接收浮点。
22 条相关 TD 行展开为 **2,202** 个不同签名，分别运行
`python3 -S .scratch/audit_trunci_td_rows.py <pto-test-opt> <output.json>`：
默认和以 `--legacy-only` 禁用非 bitcast VMIPAT 的旧路径均接受 **935**、
拒绝 **1,267**；935 条全部有默认 VMIPAT 图，缺图和有图却拒绝均为 0。
其中 15 条 TD 行有实际可执行签名，其余 7 条在此类型/N/属性域内
没有成功的完整 lowering，不能只凭合法布局行数宣称可执行。

用 `--trace-routing` 逐条运行 `-vmi-to-vpto=vmi-rule-emit=shadow`，
935 条成功输出均没有 `[VMI-RE]`；`--legacy-only` 路径的 935 条
则全部打印旧规则 trace。再运行
`python3 -S .scratch/compare_trunci_all_routes.py <pto-test-opt>`，
默认 VMIPAT 与旧规则输出的完整 VPTO IR **935/935 字节相同**。
当时 `vmi_vmipat_trunci_route.pto` 固定了 signed dense SAT 与 group-slot SAT
的直接发射路由，lit **1/1** 通过。该用例随后删除：它的输入和结果布局
均已标注，无法验证布局分配。当前应以 `vmi_layout_assignment_trunci_lane_stride.pto`
等包含未定布局、同时检查 assignment 和 VPTO 的用例作为集成回归。

所以 `trunci` 在上述公开 N、整数类型、SAT/NOSAT 与现有 TD 布局合同内
已没有 VMIPAT 缺口。此审计是单个、显式布局 root 的证据；审计时
内部 IR 尚接受非法 N，现已收紧，但布局分配后的多 op 上下文尚需
单独回归。
删除 `trunci` 的旧 C++ 规则路径前，应先对齐 VMI 类型的有限 N verifier、
迁移兼容用例，再验证布局分配上下文与整条编译路径。

### N 约束归属与收紧影响

N 是 `VMIVRegType`/`VMIMaskType` 的类型参数，不属于单条 `trunci`
op 的语义。不能在 `VMITruncIOp::verify()` 独立添加七值检查；
统一入口是 `lib/PTO/IR/VMI/VMIHelpers.cpp` 的两个类型 verifier，
它们原先都只检查 `elementCount>0`，现共用七值检查。ODS 在
`include/PTO/IR/VMITypeDefs.td` 已为两种类型声明 `genVerifyDecl=1`。
以 `!pto.vmi.(vreg|mask)<数字x` 扫描工作树内 `test/lit` 与 `test/vpto`
的文本：至少 **118** 个 lit 文件、**12** 个 vpto 用例文件含七值域外
vreg，至少 **64** 个 lit 文件、**9** 个 vpto 用例文件含七值域外 mask；
文件集合可能重叠，计数是文本命中而非测试结果。常见 N 有 16、32、
100、512，也有 3、10、96、129、300、768、1024。
因此类型 verifier 的收紧是跨所有 VMI op 的迁移，需先逐个区分
公开输入、内部中间值、负例与兼容测试，更新相应生成端和用例；
不能把该工作塞进 `trunci` 的局部 verifier，也不能仅凭此审计
直接删掉整类旧 cast 路径。

### VMI 类型 N 合同收紧（2026-10-26）

`VMIVRegType::verify()` 与 `VMIMaskType::verify()` 现在共用七值检查，
只接受 `1,2,4,8,64,128,256`；两种类型的 0、32、130、512 负例
由 `vmi_type_element_count_invalid.pto` 覆盖。bitcast 原先重复的七值
检查已去掉，域外 N 的诊断现在归类型 verifier；
`vmi_bitcast_finite_domain_invalid.pto` 同步更新。C API 的 VMI 类型
构造改用 `getChecked()`，Python 的 `get()` 收到空类型时抛出
`ValueError`。`pto-test-opt`、`PTOASCompiler`、`PTOASPythonCore`
构建通过，三项类型/bitcast/Python 定向 lit 均通过。Python 验证需
使构建树位于 `sys.path` 首位（本地命令用 `python3 -S`），否则可能
误加载其他工作树或安装版的 `ptoas`。

此变更使域外 N 的旧 IR 在类型解析阶段报错。此前扫描的
`test/lit/vmi_new` 旧 fixture 大量使用 16、32、100、512 等域外 N；
其中一些曾被改写成 64 或 128，改变了有效 lane 或物理图，
无法继续声称覆盖原行为。按本轮决定，删除 120 个相关旧 lit 文件，
保留 `vmi_type_element_count_invalid.pto` 与
`vmi_bitcast_finite_domain_invalid.pto` 作为类型域拒绝回归。
其中 106 个文件在删除前仍含域外 N，另 14 个曾被直接改写为合法 N，
但原测试语义已经改变。按文件删除的部分旧 fixture 也包含合法 N
子场景，因此本次减少的测试覆盖不只限于非法 N 场景。
`test/vpto` 与 `test/dsl-st` 的旧输入不在这次删除范围。

此次内部构造审计还发现 `group_broadcast_load` fallback 根据
`num_groups` 构造 group-slot VMI 类型；op verifier 仅检查正数和整除，
因此合法 result N 能配上域外 num_groups。该构造现复用类型层的
合法 N 检查，再以 `getChecked` 构造，
不再通过未检查的 `get` 触发断言。实测合法结果 N=256、
`num_groups=16`、deinterleaved=2 的输入报
`fallback requires num_groups to be a legal VMI logical lane count`；
新增定向 lit 1/1 通过，两个既有合法 group_broadcast_load 用例
2/2 通过；`pto-test-opt`、`PTOASCompiler`、`PTOASPythonCore`
重建通过。尚未证明所有 fallback 路径覆盖完毕。
整数归约拒绝测试原用裸 `python3`，会加载别的工作树的
`ptoas`；改为 `%python -S` 后定向 lit 1/1 通过。

2026-10-26 清理范围：删除 `test/lit/vmi_new` 中使用域外 N
且不专门验证类型域拒绝的旧 fixture，以及先前将域外 N 改为合法 N
但改变原测试语义的 fixture。`test/vpto` 与 `test/dsl-st` 中仍有
512-lane 正例，不能缩成 256 后声称保持原行为；这些测试需单独
决定后续处理方式。清理后的 `vmi_new` 共发现 596 项；全量运行
遇到耗时矩阵用例后中止，尚不能宣称整组通过。已观察到使用合法 N
的独立布局/lowering 失败，包括 `vmi_compact_group_broadcast.pto`
报 `no legal VMI layout relation`，以及 bf16x2→f4x2 truncf 留下
`pto.vmi.truncf`。类型域、bitcast、Python、fallback、整数归约
五项聚焦 lit 通过（5/5）；全量失败的基线状态待查。

### 清理后 `vmi_new` 回归分诊（2026-10-26）

按用例名称分两组运行 `llvm-lit`：普通组排除名称包含 `matrix`、
`_trial`、`vmipat_.*graphs` 和 `integer_reductions_i8_invalid` 的
59 项；它在 30 秒单项时限下有 476 通过、60 失败、1 超时。
耗时组在 45 秒单项时限下有 46 通过、13 超时、0 失败。
超时只表示本轮预算不足，不是功能失败。两组结果位于构建目录的
`vmi-domain-{ordinary,matrix}-results.json`。

普通组的 60 个失败中，57 个在删除前的
`vmi-type-domain-lit-30.log` 已同名失败且首条错误一致；这只能证明
它们在删除旧 lit 前已经出现，不能证明它们是更早版本的基线失败。
其余三个旧日志未跑到：

* `vmi_histogram_scatter_seven_lanes.pto` 的 Python 驱动动态生成
  N=96 的成功用例和 N=33 的 load-safety 用例，静态 `.pto` 扫描
  无法发现。现删除这两个域外 N 场景，保留七个合法 N 的矩阵；
  聚焦 lit 实测 1/1 通过。
* `vmi_bitcast_width_changing_boundary.pto` 的 `ASSIGN-SAME`
  FileCheck 未匹配，以及 `vmi_to_vpto_extf_multichunk.pto` 的
  `TRIAL-COUNT` 数量未匹配，输入均为合法 N 且本轮未修改；
  更早版本的基线状态待查。

失败主要聚在布局/输出断言（含 43 个 FileCheck 不匹配）、
bf16x2/f4x2 转换残留（10 个）、布局关系缺失（5 个），另有
Python `vunzip` API 缺失和 signless 整数扩宽拒绝各一项。
`vmi_compact_group_broadcast.pto` 实际报
`no legal VMI layout relation is registered for pto.vmi.group_broadcast`；
`vmi_to_vpto_truncf_bf16x2_to_f4x2_contiguous.pto` 报
`failed to apply conversion patterns` 并残留 `pto.vmi.truncf`。
这两个失败在删除前日志里已经出现。本轮只修正由共享 N 合同
直接导致的动态测试驱动失效，其余问题应按各自的布局或 lowering
合同单独处理。

后续定向修复（2026-10-27）：`VMILayoutPlanner` 现允许 `Compact`
group block 的部分物理寄存器连续候选，`vmi_compact_group_broadcast.pto`
通过。bf16x2→f4x2 `truncf` 的 form-A 声明改为先 bitcast 源块，
再以 b16 掩码执行 `vcvt`，合并时仍使用 b8 掩码。两路和四路声明使用
显式的 `%src_groupN[%c]`，解释器按 `N * 结果块数 + %c` 选取
factor-major 源物理块，并验证源组数与物理绑定的 arity。这修复了
`d2_lane_stride2` 和 `d2_multichunk` 重复读取同一源块的问题。

重建 `pto-test-opt` 和 `PTOASCompiler` 后，相关 20 项 lit 测试
16 项通过、4 项失败。通过项包括 compact group broadcast、
bf16x2→f4x2 contiguous/variants、d2 lane-stride 和 multichunk、
d4 packed4。剩余失败是已有的 `group_broadcast_multi_consumer`
和 `group_broadcast_slots1_four_block` 布局/断言差异，
`extf_f4x2_to_bf16x2_ls4` lowering 残留，以及
`truncf_bf16x2_d2_dynamic_mask` 的 ASSIGN 阶段掩码布局断言。
本次未运行整套 1992 项 lit 测试。
