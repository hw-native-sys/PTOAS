<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# 与外部工程 TD 用法的对齐差距与收口计划（VMI rulebase）

> **性质**：状态与差距审计 + 收口计划，**只写文档**，不改代码、不改产物、不改历史 findings。
> **权威树**：.work/upstream-port/workspaces/port-upgrade-recon
> **分支**：feature/vmi-layout-solver-cost-rework；**HEAD**：d7b63d7cde9370874b4c3b1000239592a217dfad
> **证据口径**：正文 `file:line` 相对本 HEAD。命令与产物是仓库内既有记录（findings 文档、
> 生成器 README、CI workflow）；**本报告未重新执行生成器或 lit**，因此所有门禁数字都标注了出处。
> 不确定/未验证项集中在 附录 B，请先读该节再看结论。

## 0. 摘要（一页）

- 在“TD 只定义数据/元数据、语义写在实现语言、构建时生成、版本 pin、CI 构建加测试”这五点上，
  我们与外部工程（CIRCT / IREE / Torch-MLIR / ONNX-MLIR / Cranelift ISLE / GCC）**一致**；
  并且已经把 cast(118)/memory(69)/legality(358)/solver-cost 的**可执行来源**迁到 TD。
- 我们比外部工程**多**六件事：(a) Python 语义镜像与第二读取器 `--dump-json`；(b) 冻结 golden
  manifest 当 oracle；(c) `tableIndex/tableSet` 显式顺序元数据；(d) 9 条 TD-only allow-list；
  (e) Layer-1 unified→legacy 仍是手写 C++；(f) 生成物是**数据表**而非 C++ API/注册表，故 C++ 侧有
  运行时解释器 `VMIRuleEmitter`。
- 其中 (b)(c)(f) 是**刻意选择**（属于设计本身，不是欠账）；(e) 是**用户决定的现状**（不做）；
  (d) 是**已量化的可接受 allow-list**（唯一真正欠账）；(a) 是**仅供 shadow 校验**的第二实现，
  应长期保持“校验”定位。
- 收口顺序建议：**(c)(b)(f)(e) 不动 → (d) 走产品变更批 → (a) 视需要加固**。
- 我们**没有**在“外部 TD 坐标系”上发生方向性走偏；差异集中在一点：**我们把 TD 当“数据 + 解释器”，
  外部更多把 TD 当“生成 C++ API/类/注册表的元代码”**。

---

## 1. 校准基准：外部工程的 TD 用法

> 本节是“标尺”，不是“必须照抄的模板”。外部工程的 TD 用法并不统一：从“自建 tblgen 生成 C++ API”
> 到“自研 DSL 生成 Rust”，都有；因此判定我们“达标/偏差”时按**同类最近邻**（CIRCT、IREE 系）比较。

### 1.1 基准表

| 工程 | TD 的角色 | 生成/执行产物 | 公开证据（本次核查来源） |
|---|---|---|---|
| CIRCT | 自建 circt-tblgen 驱动 + 项目专属 backend；TD 同时携带 schema 与实现元数据 | C++ 方法/格式、注册表、Python 包装、注解与内建声明 | llvm/circt `tools/circt-tblgen/`：`circt-tblgen.cpp`、`FIRRTLAnnotationsGen.cpp`、`FIRRTLIntrinsicsGen.cpp`、`RTGInstructionMethodsGen.cpp`、`RTGInstructionFormat.cpp`、`RTGInstructionPythonWrappers.cpp` |
| Swift SIL | 用户给定基准：TD 生成 op 类 | op/指令类 | **未验证**：本次在 swiftlang/swift main 未找到 TableGen 后端；现机制是 `include/swift/SIL/SILNodes.def`（宏表）+ `lib/SIL/IR/SILInstructions.cpp`。详见 附录 B |
| IREE / Torch-MLIR / ONNX-MLIR | ODS（`.td`）声明 op，mlir-tblgen 生成 C++ API | op 类、builder、verifier、注册表；ONNX 有生成物 `ONNXOps.td.inc` | IREE `compiler/src/iree/compiler/Dialect/Flow/IR/FlowOps.td`；Torch-MLIR `include/torch-mlir/Dialect/Torch/IR/TorchOps.td`；ONNX-MLIR `src/Dialect/ONNX/ONNXOps.td.inc` 与 `AdditionalONNXOps.td` |
| VADL / OpenVADL | 处理器/ISA 描述语言；论文以 TableGen 类/定义描述立即数与指令 | ISS、编译器、链接器 | OpenVADL/openvadl（Java/Gradle，`vadl-frontend`）；VADL 论文出现 TableGen 类/定义。**实现内 TD 机制未逐文件核对**（附录 B） |
| Cranelift ISLE | **自研 DSL（非 TD）**，静态类型项重写，编译到 Rust | Rust 匹配树 | bytecodealliance/wasmtime `cranelift/isle/isle/README.md`（“ISLE is a domain specific language … compiled down into Rust source”） |
| GCC `.md` | 机器描述 `.md`，由 gen* 程序处理 | C（`insn-*.c`） | gcc/doc/md.texi、gcc/genemit.cc 等（GCC 内部手册；生成器源码本次未逐文件复核） |

### 1.2 对标尺的解读（影响判定口径）

- **“生成什么”比“用不用 TD”更重要**。CIRCT、IREE 系生成的是**可执行的 C++ API/类/注册表**；
  Cranelift 干脆不用 TD，而是自研 DSL 生成 Rust。也就是说“外部工程”里**没有**一种主流做法是
  “TD 生成纯数据表、运行时解释”。
- **TD 的数据/元数据边界是共识**。ODS 的 schema/traits、CIRCT 的 record、GCC `.md` 的操作数约束，
  都是“声明”；真正的算法（匹配、代价、发射）在实现语言里。
- **因此我们是否存在“方向性偏差”**，要看产物形态（第 3.6 节 与 第 6 节），而不是看“用了多少 TD”。

### 1.3 明确不作为基准的 LLVM in-tree：GlobalISel / SelectionDAG

- GlobalISel、SelectionDAG 的 TableGen 后端（`-gen-global-isel`、`-gen-dag-isel`）与
  `llvm/utils/TableGen/` 都**在 LLVM in-tree**，不是“外部工程”，**只作对照、不作基准**。
- 对照意义：它们同样是“TD 描述 + 生成 C++ 执行体（Matcher/selector）”，**没有**“数据表 + 解释器”
  这一层；在这点上它们的坐标与 IREE 系相同，与我们的 (f) 相反。
- 依据：LLVM 文档 `llvm/docs/GlobalISel/InstructionSelect.html` 及 `llvm/utils/TableGen/` 目录
  （上游文档/仓库结构；本次未逐文件复核源码，附录 B）。

---

## 2. 我们与外部工程一致的方面

| # | 一致点 | 我们的证据 | 外部对应 |
|---|---|---|---|
| 1 | TD 定义数据与元数据，不写算法 | `lib/PTO/Transforms/VMI/rules/VMICommon.td:9-42`（schema、shape/layout/emit/cost/guard 记录类） | ODS schema/traits；CIRCT record |
| 2 | 语义写在实现语言里 | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:14-56`（shared procedure library + emitter） | CIRCT/IREE 生成 C++；ISLE 编译成 Rust |
| 3 | 构建时生成，产物不进版本库 | `CMakeLists.txt:236-238`（`add_subdirectory(tools/pto-tblgen)`）、`lib/PTO/Transforms/CMakeLists.txt:386-513`（`add_custom_command` 输出 `.gen.inc`） | mlir-tblgen / tblgen 构建时生成 |
| 4 | 生成器版本 pin | `tools/pto-tblgen/CMakeLists.txt:26-28`（非 19.1.7 直接 `FATAL_ERROR`）、`.github/workflows/ci.yml:289-298`（CI 断言 `LLVM version 19.1.7`） | 各工程 pin LLVM 大版本 |
| 5 | CI 构建 + 测试 | `.github/workflows/ci.yml:282-305`（oracle gate + `unittest`），另有 lit 套件 | 各工程 CI 均构建并跑测试 |
| 6 | 自建生成器驱动（CIRCT 同构） | `tools/pto-tblgen/pto-tblgen.cpp:11-24` + 5 个 `-gen-vmi-*` backend（`tools/pto-tblgen/README.md:25-31`） | `circt-tblgen` 自建 backend |

**小结**：TD 作为“声明源”、构建时生成、pin、CI 这五点，我们与外部工程**结构同构**，且 TD 已经不是
“设计稿”而是**构建的真实输入**。

---

## 3. 我们比外部工程多出来的部分（逐条证据与影响）

### 3.1 (a) Python 语义镜像 + 第二读取器 `--dump-json`

**事实与证据**

- 影子解释器：`tools/vmi-rulegen/vmi_rulegen/interp.py:11-17`（“S1 shadow interpreter … returns
  declarative EmitStep records”）；共享过程库 `vmi_procedures.py:11-17`；S0 冻结/S1 观测
  `shadow.py:11-18`。
- 第二读取器：`tools/vmi-rulegen/vmi_rulegen/sources.py:177-185` 的 `dump_records()` 用
  `llvm-tblgen --dump-json` 读同一批 TD 记录；`td_table.py:11-30` 把它投影到 `Rule` 模型
  （**只投影、不再渲染**，这是 P8-R4 batch10 的收敛）。
- 版本敏感已在 README 中声明：`tools/vmi-rulegen/README.md:106-108`（不同 LLVM 大版本可能
  重排 `--dump-json` 输出，即使投影行一致）。

**外部做法**：IREE/Torch-MLIR/ONNX-MLIR/CIRCT/Swift 的产品执行体**就是**生成物，不维护第二套语义。

**影响**

- 收益：能做 L1（步骤签名）/L2（结果类型与顺序）/L3（整模块字节）三层 diff，并可在**不改默认路径**
  的前提下预测发射；这是外部工程通常没有的“独立第二视角”。
- 成本：**双实现漂移**风险；`--dump-json` 的 tablegen 版本耦合；每次 schema/规则变化要同时改 C++
  与 Python 两侧。
- 边界：Python 侧**不渲染产品**（`tools/vmi-rulegen/README.md:13-20`），因此它现在是“校验器”，
  不是“产品来源”。这一定位必须保持。

### 3.2 (b) 冻结 golden manifest 作为 oracle

**事实与证据**

- 覆盖/身份 oracle：`tools/vmi-rulegen/data/coverage/legality-rows.pinned.json`、
  `hand-rows.pinned.json`、`migration-manifest.json`（`scope` 79 条，`excluded` 3 条）；
  校验命令见 `tools/vmi-rulegen/README.md:60-104` 与 `.github/workflows/ci.yml:299-305`。
- 行为 oracle：`tools/vmi-rulegen/data/shadow/golden/**`（每个用例的 assign/bind/lower
  `*.generic.mlir`）+ `report.json` / `byte-diff.json` / `rule-emit.json`。
- 设计依据：设计稿 §4.4 要求“独立 oracle、非自证”；`gen_solver.py:11-25` 也明确 manifest 是
  `--check-drift` 的独立快照。

**外部做法**：外部工程主要用 lit/单元测试与 TableGen 自带 `-gen-*` 输出对照；把历史字节冻结成
**机器可读 manifest 并当 oracle** 的做法不常见。

**影响**

- 收益：提供**非自证**判据（改动 TD 若与历史行身份不符就会红），这是外部工程常缺的强度。
- 成本：每次合法产品变更都要通过对应的 `--freeze-*` 在同一 change 内更新 manifest；否则红。
- 备注：`migration-manifest.json` 的 `description` 仍写“At P0 no op is migrated”，`commit` 仍是
  `30ade73a3`，属于冻结时的措辞/基线，不影响 oracle 语义（本次不改）。

### 3.3 (c) `tableIndex` / `tableSet` 顺序元数据

**事实与证据**

- 字段定义：`lib/PTO/Transforms/VMI/rules/VMICommon.td:540-542`（基类）与 `:570-578`（“P8-R4
  batch 8: executable-table ordering metadata … 行序来自 `tableIndex`，从不来自 `def` 顺序”）。
- 生成器强制 0..N-1：`tools/pto-tblgen/VMIRuleTableEmitter.cpp:176-182`、
  `VMIRuleMemTableEmitter.cpp:137-143`（`tableIndex set is not 0..N-1` 直接报错）。
- 测试：`tools/vmi-rulegen/tests/test_td_table.py:18-20`（覆盖 `tableSet`/`tableIndex` 排序）。
- 用法文档：`tools/vmi-rulegen/README.md:80-83`（新增/修改规则必须显式声明两个字段）。

**外部做法**：ODS/CIRCT 一般不显式编号，依赖 `def` 顺序或按名字排序。

**影响**

- 收益：在 TableGen `def` 顺序变化、跨 LLVM 大版本时，**产品字节序仍稳定**；这是“逐字节不变”验收的
  前提。
- 成本：每条新增/移动规则要手动维护 `tableIndex`，合并冲突面变大；本质上是“用人工顺序换字节稳定”。

### 3.4 (d) 9 条 TD-only allow-list（TD 里有、可执行表里没有）

**事实与证据**

- 记录清单与理由：`lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td:40-62`（文件头 allow-list 注释）。
- 量化来源：`docs/designs/rulebase-td-skeleton/P8-R4-batch7-findings.md:15-41` ——
  这 9 条分别是 `R_FPI_SAMEWIDTH`、`R_FPI_WIDEN_DENSE`、`R_FPI_WIDEN_FACTOR`、
  `R_FPI_NARROW_4X`、`R_SWC_IDENTITY`、`R_XF_16_16_C_C`、`R_XF_8_16_D2_D4`、
  `R_XF_8_16_LS2_C_ANY`、`R_XF_8_32_LS4_C_ANY`；删除任意一条都会掉
  `forwardRows<87` 或产生 phase mismatch。
- 同期还退休了 24 条可无损退休的 TD-only 记录（batch7 :15-19）。

**外部做法**：当 TD 是唯一来源时，不会出现“TD 有、运行没有”的记录；这类残留在外部通常意味
“生成物不完整”。

**影响**

- 收益：保住了 legality/coverage 的行身份与历史 anchor，避免伪造覆盖。
- 风险：读者会把 9 条 TD-only 误读成“已迁移”。它已用文件头注释显式标注，但仍是**语义缺口**：
  TD 声称的 9 个 cell 在运行时不产生对应可执行规则。

### 3.5 (e) Layer-1 unified→legacy 仍是手写 C++

**事实与证据**

- 手写实现仍在：`lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp`（未迁 TD）。
- TD 侧无产品消费者：`lib/PTO/Transforms/VMI/rules/VMIUnifiedDispatch.td:11` 自述
  “NOT WIRED INTO THE BUILD”，且所有 `-gen-vmi-*` backend 表里
  **没有** dispatch backend（`tools/pto-tblgen/README.md:25-31`）。
- 唯一的读者是校验命令：`tools/vmi-rulegen/vmi_rulegen/cli.py:325` 用 `dump_records(..., DISPATCH_TD_FILE)`
  支撑 `--check-dispatch`（`tools/vmi-rulegen/README.md:46`）。
- 决策记录：`tools/vmi-rulegen/data/coverage/migration-manifest.json` 的 `excluded` 中 `pto.vmi.vcvt`
  的理由为“Layer-1 unified->legacy authority frozen as-is by the A-14 section 1.1 user decision”。

**外部做法**：CIRCT/IREE 系会把这类分派也生成执行体；我们按用户决定保留上游手写。

**影响**

- 收益：行为冻结、风险最低；分派分类（`is_float`/storage bits/`num_groups`/`dist_mode`）与
  诊断顺序不被重写。
- 风险：TD 里有 13 条 `VMIUnifiedDispatchRule` 声明，但**不驱动任何产品**，是“声明了但不用”的
  潜在误导点（已在文件头标注 NOT WIRED）。

### 3.6 (f) 生成物是数据表，不是 API/注册表 → C++ 侧有运行时解释器 `VMIRuleEmitter`

**事实与证据**

- 产物形态：`tools/pto-tblgen/README.md:25-31` 的五个 backend 全部输出 `.gen.inc` **数据/聚合
  初始化器**；`:82-99` 给出四个产物 hash（如 `0ac6db0e…` `VMIRuleTable.gen.inc`）。
- C++ 解释器：`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:14-56` 明确“共同过程库 + 由数据驱动的
  发射器”，并保留“An honesty boundary … falls back to the hand-written pattern”。
- 设计依据：设计稿 `docs/designs/vmi-lowering-rulebase-td-design.md` §8.3 “规则库 = TD 数据 + 共享
  解释器；禁止每 op 手写发射”。

**外部做法**：IREE/CIRCT/Swift 生成可执行的 C++ API/类/注册表；ISLE 生成 Rust 代码；运行时**没有**
表解释层。

**影响**

- 收益：改规则=改 TD/数据，共享过程（mask/地址/归一化/CSE/候选回退）只实现一次；这是“声明/过程边界”
  的核心价值。
- 成本：运行时解释开销；实现复杂度集中在 `VMIRuleEmitter`；`--shadow-rule-emit` 的 L1/L2 计划
  diff 也依赖这层解释器。

---

## 4. 收口方案（逐条：做什么 / 代价与风险 / 验收 / 建议顺序）

> **验收总原则**：除非明确标为“产品变更批”，任何收口都要求**四产物 hash 与全部行为/门禁逐字节不变**。
> 引用数字为既有记录：`docs/designs/rulebase-td-skeleton/P8-R4-batch10-findings.md:62-79`、
> `P8-R4-batch7-findings.md:43-55`、`tools/pto-tblgen/README.md:82-99`。

| 顺序 | 条目 | 建议动作 | 是否产品变更 | 主要代价/风险 |
|---|---|---|---|---|
| 1 | (d) 9 条 allow-list | 补齐可执行行后退休 TD-only 记录（或正式接受） | **是** | 改 cast 表；需重跑 A/B、shadow、lit 名称基线 |
| 2 | (a) Python 镜像 | 固定为 shadow-only 并加“禁止产品路径 import”护栏；或最终删除第二实现 | 否 | 删除会失去 L1/L2；保留有漂移风险 |
| — | (b)(c)(f) | **不做**（刻意选择） | 否 | 见 第 5 节 |
| — | (e) Layer-1 | **不做**（用户决定） | 否 | 见 第 5 节 |

### 4.1 (d) 9 条 TD-only 记录

- **做什么**：为 `legal:151/154/155/156/172/174` 及 `P6:1262-1288/1540-1564` /
  `SolverQueries.inc:183` 对应的 cell 补上**可执行** `VMIEmitRule`（若物理上不可执行，则把该 cell
  从可执行覆盖口径中显式移除并记录理由），然后删除这 9 条 TD-only 记录。
- **代价与风险**：这是**产品变更**——cast 表可能新增/变化，`--check-candidates`/`--check-dispatch`
  计数会变；需要重新冻结相关 manifest（同一 change 内）。风险点是“为了删 TD-only 而造出假的可执行行”。
- **验收**：`--check-coverage` `forwardRows=87` / `reverseRules=127` / `phaseMismatches=0`；
  `--hand-rows` `coverageReady=true`；`--check-td-legality` `313/313 + 45/45`；
  lit `vmi_new` 失败名集合**不新增**；`--shadow-*` 三门全绿；改动需在提交信息里显式声明产品字节变化。
- **顺序**：**第 1**（唯一真正欠账；也是唯一需要产品变更的收口）。

### 4.2 (a) Python 语义镜像与第二读取器

- **做什么**：保持“校验器”定位——在 Python 包导入路径上禁止被产品源码引用，并在 README 明确
  “`interp.py/vmi_procedures.py` 只服务 shadow”；如果长期成为维护负担，再评估删除第二实现、
  改用 golden probe 覆盖同样的 L1/L2。
- **代价与风险**：删除会失去“计划级”diff（`--shadow-rule-emit` 的 L1/L2 97/103），只剩 L3 字节；
  保留则需接受双实现漂移风险。
- **验收**（不动产品）：`--shadow-run` `L1=L2=L3=1.0`（288/288 bound、95/95 cases）；
  `--shadow-rule-emit` `36/36` modules、103/103 functions；`--shadow-byte-diff` `380/380`
  deterministic；四产物 hash 不变。
- **顺序**：**第 2**（加固可选，不紧急）。`--dump-json` 第二读取器建议**保留**：它是让检查
  “非自证”的独立读法，删掉会退回“生成器自证”。

### 4.3 (b) 冻结 golden manifest oracle —— 不做

保留。它是设计 §4.4 要求的独立 oracle，也是我们相对外部工程**更强**的一点；收口动作只需维持
“合法变更必须同 change 重新冻结”的纪律，不需要削平。验收：`--check-td-legality`、`--check-coverage`、
`--check-drift` 对当前 manifest 全绿。

### 4.4 (c) `tableIndex/tableSet` —— 不做

保留。去掉它就必须依赖 `def` 顺序，直接与“逐字节不变”冲突。代价是人工顺序维护，属于**用人力换
字节稳定**的自觉选择。验收：`test_td_table.py` 通过；四产物 hash 不变。

### 4.5 (e) Layer-1 —— 不做（用户决定）

按 `migration-manifest.json` 的 `excluded` 理由（A-14 1.1）保持现状。若将来反转，条件是：
新增 `-gen-vmi-dispatch` backend + 表驱动分派 + 复刻分类与诊断顺序，且行为逐字节不变
（`--check-dispatch` 13/269 全绿）。本次**不规划**。

### 4.6 (f) 数据表 + 解释器 —— 不做

这是设计 §8.3 的刻意架构（共享解释器、禁止每 op 手写发射），不是欠账。除非未来出现“解释开销不可
接受”的实测证据，否则不改成“生成 C++ API/注册表”。验收基线：`--shadow-*` 三门 + lit 名称基线。

---

## 5. 明确列为「不做」的清单与理由

> 目的是避免读者把下列差异误读成欠账。

| 项 | 状态 | 理由（出处） |
|---|---|---|
| Layer-1 unified→legacy 保持手写 C++ | **不做** | 用户决定，`migration-manifest.json` `excluded` `pto.vmi.vcvt` 条目（A-14 1.1） |
| (b) 冻结 manifest oracle | **刻意保留** | 设计 §4.4 独立 oracle；相对外部工程是强度而非负担 |
| (c) `tableIndex/tableSet` | **刻意保留** | `def` 顺序无跨版本契约；删了破坏字节稳定 |
| (f) 运行时数据表解释器 | **刻意保留** | 设计 §8.3 声明/过程边界的核心形态 |
| vunzip / vzip | **不做（P1 外）** | 设计 §7.5；`migration-manifest.json` `excluded` 理由 |
| Python 侧渲染/字节比对 | **已删除** | P8-R4 batch10 已删 `S1_RULES`/`MEMORY_RULES`/`_LEGALITY_ROW_DATA` 与渲染器；见 `P8-R4-batch10-findings.md:36-44` |
| 其它已知残余（P8-R3：memory shadow 仅 cast） | **本表外，独立跟踪** | `P8-final-migration-report.md:281-292` |

---

## 6. 一页结论：我们当前在外部 TD 坐标系里的位置

| 维度 | 外部主流（IREE/CIRCT/Swift） | 我们 | 判定 |
|---|---|---|---|
| TD 的角色 | 数据/元数据/schema | 数据/元数据/schema | **达标** |
| 语义位置 | 实现语言（C++/Rust） | C++ + Python 影子 | **达标**（多一个影子，(a)） |
| 生成时机 | 构建时 | 构建时（pto-tblgen + CMake） | **达标** |
| 产物形态 | C++ API/类/注册表 | 数据表 + 运行时解释器 | **偏差（刻意，(f)）** |
| 行序来源 | `def`/名字顺序 | 显式 `tableIndex` | **偏差（刻意，(c)）** |
| 验收 oracle | lit/单测 | 冻结 manifest + shadow | **偏差（刻意，(b)）** |
| TD 单一来源 | 是 | Layer-1 手写 + 9 条 TD-only | **偏差（(e) 刻意 / (d) 欠账）** |
| 版本 pin | 有 | LLVM 19.1.7 显式 pin | **达标** |
| CI | 构建 + 测试 | 构建 + 测试 + oracle gate | **达标** |

- **达标（结构同构）**：TD 数据化、构建时生成、版本 pin、CI 构建加测试，以及“自建 tblgen 驱动 +
  项目 backend”（与 CIRCT 同类）。
- **偏差但属刻意选择**：产物形态是数据表+解释器（(f)）、显式顺序元数据（(c)）、冻结 oracle（(b)）、
  Layer-1 保持手写（(e)）。
- **真正的欠账**：只有 (d)——9 条 TD-only 记录；它的收口是**产品变更批**，需显式声明字节变化。
- **相对位置**：我们不在“TD 只当文档”的落后象限，也不在“TD 生成完整 C++ API”的外部主流坐标上，
  而是稳定处在**“TD 数据 + 共享解释器”**这一档；这是设计选择，不是能力缺失。若要对齐外部主流，
  唯一值得做的是逐步扩大“生成物是 API/注册表”的比例（即 §4.6 的反向），本报告**不建议**在本轮做。

---

## 附录 A. 证据复核命令（既有记录，本报告未重新执行）

~~~text
# 构建时生成四个产物（真实 CMake 依赖）
cmake --build <ptoas-build> --target ptoas-vmi-rule-tables

# manifest oracle / 候选 / 分派 / 覆盖
tools/vmi-rulegen/vmi-rulegen --tblgen <llvm-tblgen> \
  --check-td-legality --check-candidates --check-dispatch
tools/vmi-rulegen/vmi-rulegen --tblgen <llvm-tblgen> \
  --hand-rows tools/vmi-rulegen/data/coverage/hand-rows.pinned.json
tools/vmi-rulegen/vmi-rulegen --tblgen <llvm-tblgen> \
  --check-coverage --hand-rows tools/vmi-rulegen/data/coverage/hand-rows.pinned.json

# 行为门禁
tools/vmi-rulegen/vmi-rulegen --shadow-run
tools/vmi-rulegen/vmi-rulegen --shadow-rule-emit   --pto-test-opt <bin>
tools/vmi-rulegen/vmi-rulegen --shadow-byte-diff --runs 10 --pto-test-opt <bin>
llvm-lit -s -j 32 test/lit/vmi_new
llvm-lit -s -j 16 test/lit/vpto
~~~

产物 hash 与门禁数字出处：`tools/pto-tblgen/README.md:82-99`、
`P8-R4-batch10-findings.md:62-79`、`P8-R4-batch7-findings.md:43-55`。

## 附录 B. 不确定/未验证项，以及已发现的文档漂移

### B.1 外部基准中未验证的部分

1. **Swift SIL**：用户基准写“TD 生成 op 类”。本次在 swiftlang/swift main 上：
   `utils/TableGen`、`lib/TableGen` 均不存在（GitHub API 404）；SIL 指令类现在由
   `include/swift/SIL/SILNodes.def`（宏表）与 `lib/SIL/IR/SILInstructions.cpp` 承担。
   **结论：该条标注为“未验证”，不作为强基准。** 若用户掌握特定版本/分支的 TD 后端，请补充。
2. **VADL**：OpenVADL 是 Java/Gradle 工具链（`vadl-frontend` 等），仓库内未直接检索到 `.td`；
   “用 TableGen 描述立即数/指令”来自 VADL 论文（WeissFinal/KasperFinal）的描述，**实现内 TD 机制
   本次未逐文件核对**。
3. **GCC**：`gcc/doc/md.texi` 与 gen* 生成器是公开事实，但本次未逐文件复核 `genemit.cc` 等源码
   （网络抓取超时）。
4. **LLVM in-tree GlobalISel/SelectionDAG**：以上游文档为准，本报告只用其“无运行时表解释层”这一
   结构性对照，未逐文件核对。

### B.2 仓库内已发现的文档漂移（本次未改，建议单独修正）

- TD 文件头仍写 “NOT WIRED INTO THE BUILD”，与 CMake 事实不符：
  `VMICommon.td:11`、`VMICastConvertRules.td:11`、`VMIMemoryRules.td:11`、
  `VMILegalityRules.td:11`、`VMIUnifiedDispatch.td:11`
  （CMake 实际把前四个当作真实目标依赖：`lib/PTO/Transforms/CMakeLists.txt:396-461`）。
- `VMIRuleEmitter.cpp:27-30`、`:568-571`、`:595-597` 仍写“产物由
  vmi-rulegen --emit-cpp-rule-table 生成、--check-cpp-rule-table 校验新鲜度”，与现状
  （pto-tblgen 构建时生成、Python 渲染器已删）不符。
- `tools/vmi-rulegen/vmi_rulegen/legality.py:36` 写 “the generator is not wired into CMake”，
  在 Python 生成器意义上成立，但 C++ 生成器已 wired，措辞易误读；
  `sources.py:14` 的 “nothing is wired into CMake” 同理（指该 Python 模块）。
- `docs/designs/rulebase-td-skeleton/README.md:27-35` 的“权威树 / commit 30ade73a3”是迁移前快照，
  与本 HEAD 已不一致（该 README 自身已标注为“pre-relocation snapshot”）。
- `tools/vmi-rulegen/data/coverage/migration-manifest.json` 中的冻结描述
  (“At P0 no op is migrated”) 与 `commit` 属历史基线，oracle 语义不受影响。

> 这些漂移**不影响**本报告结论，也不影响运行时门禁；列出是为了“诚实、可核对”，并给后续单独修正
> 留下明确锚点。按任务约束，本报告**不修改**它们。
