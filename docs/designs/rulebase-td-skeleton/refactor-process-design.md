<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# VMI 发射表示法改造：可执行流程设计（G0–G6）

> **性质**：只做**流程设计**，不做方案设计。本文**不选** A/B/C/D，**不给**任何 schema，**不写**产品代码，
> **不改** .td 与生成产物，**不动**历史 findings。所有命令与检查名都是"将来要存在"的可执行锚点；
> 本轮不执行它们，只规定它们是什么、放哪里、谁负责、出口判据是什么。
>
> **权威树**：.work/upstream-port/workspaces/port-upgrade-recon
> **分支**：feature/vmi-layout-solver-cost-rework
> **既有材料**：docs/designs/rulebase-td-skeleton/{design-first-review.md,
> emission-representation-study.md, emission-inventory.json, external-td-alignment-gap.md}，
> 各 P*/A*/closure-* findings，tools/vmi-rulegen/tests/test_manifests.py 的边界/负向测试，
> 以及 Layer-1 的"范围边界 + 负向测试"先例（A14-final-scope-and-open-items.md §1.1、
> migration-manifest.json 的 excluded、Layer1ScopeBoundaryTest）。
>
> **本文与 emission-representation-study.md 的分工**：那份研究给的是**事实与候选**；本文给的是
> **如何把事实判成要求、把要求做成可读、可映射、可验收、可防复开的改造**。研究里已给出的候选
> （C0–C4）不在本文的决策范围内。

---

## 0. 一页速览

| 门 | 名称 | 输入 | 产物（位置见 §2） | 出口判据（检查名） | 失败怎么办 |
|---|---|---|---|---|---|
| G0 | 机器抽取 | ODS、TD、VMIToVPTO/**、test/lit/**、生成的 .gen.inc | emission-inventory.json | --dump-emission-inventory 幂等；--check-inventory 0 漏项 | 抽取不了 ⇒ 记 inventory-gaps，空字段标 unresolved，禁止下游使用 |
| G1 | 独立证据分类 | G0 清单 | evidence-classification.json | --check-classification：100% 分类、每条要求 ≥1 个独立检查 | 无独立检查 ⇒ 降级为细节/将就或转 G6 缺口 |
| G2 | 需求集 + 隔离登记册 | G1 | requirements.json、isolation-register.json | --check-registries：无重叠、字段齐、5 条种子将就在册 | 判不了 ⇒ 进 design-gaps.json（默认失败） |
| G3 | 表示法设计 + 可读性验收 | 仅 requirements.json | 表示法规范（人写）+ readability-acceptance/ | 3 条真实规则 × 3 问，3/3 通过；--check-design-premises | 可读性不过 ⇒ 拒收表示法，禁止迁移 |
| G4 | 全量映射 | 表示法 + G0 清单 | mapping.json | --check-mapping-complete、--check-branch-counts、--check-rule-tests、--check-escape-budget | 未映射 ⇒ 缺口，该批不得进 G5 |
| G5 | 分批迁移与验收 | mapping.json | 每批 batch-gate/*.json | 语义 oracle + 声明==发射；**不以逐字节相同为要求** | 任一 oracle 红 ⇒ 整批回滚并记账 |
| G6 | 变更与防复开 | 全部登记册 | design-gaps.json、decisions.json、负向测试 | --check-gap-closure、--check-decisions、--check-no-impl-reason | 未登记变更 ⇒ CI 红 |

一句话原则：**默认失败**——未注册、未映射、未引证、未测试，任何一项都是红；**将就永远不会因为
"现在就是这么实现的"而变成要求**。

---

## 1. 共同约定（对所有 G 生效）

### 1.1 名词

- **条目（item）**：G0 清单里可被单独指认并单独变异的最小事实，如"某 rule 的某字段"、"某 handler 的
  某个分支"、"某条诊断"、"某条测试归属"。每个条目有稳定 ID：OP:<op> / RULE:<RuleId> /
  FIELD:<RuleId>.<field> / BRANCH:<handler>#<n> / DIAG:<owner_tu>:<string> / TEST:<path> /
  CELL:<op>/<layout>/<width>。
- **登记册**：requirements.json（要求）、isolation-register.json（细节/将就）、
  design-gaps.json（未设计区）、decisions.json（决策）。条目**恰好属于一个**登记册。
- **独立检查**：不读取被检对象自己的声明、独立于实现、且**在删/改被检条目时会变红**的检查。
  白名单见 §1.3；不在白名单里的检查**不能**替要求作证。
- **证据分级**：见 §4.3。要求必须有 E1–E4 之一，E5 单独不作数。
- **默认失败**：登记册缺条目、清单有项未映射、要求无引证、规则无测试、分支未计数——任一即
  非零退出。不存在"默认通过、抽查再补"。
- **canonical JSON**：递归键排序、2 空格缩进、LF、UTF-8、仅整数数值、不含时间戳/主机路径（沿用
  hand-rows.pinned.json 的既有约定）。所有产物都要能被 --check-drift 字节比对。
- **禁止以现有实现为理由**：任何要求/决策的理由不得只写"因为 VMIRuleEmitter.cpp 是这么做的"、
  "因为生成表里有这一行"。要求必须引独立检查；决策必须引范围/口径/独立证据。该约束由
  --check-no-impl-reason 机检（§9.4）。

### 1.2 本轮不做什么（防越界）

- 不在本文出现任何候选表示法的取舍词（"plan""program IR""数据+解释器"只作为**别人研究的对象**
  被引用，不作为本文结论）。
- 不定义任何 .td 字段、VMIRule* 结构或生成器接口的 schema；G4 的 mapping.json 是**流程台账**，
  不是产品 schema。
- 不创建产品目录、不落任何 .gen.inc、不改 CMake；所有"产物位置"是**将来** G0–G5 的落点约定。

### 1.3 独立检查白名单（G1 的判据基础）

| 检查 | 命令/入口（将来） | 独立？ | 证据级 | 说明 |
|---|---|---|---|---|
| CA model / CPU sim 数值 | camodel-isa-verification、pto-isa-cpu-sim-kernel-test 流程 | 是 | E1 | 只看数值/IR 语义，不看发射声明 |
| 冻结 golden（语义 IR） | Gen C --gen-golden（tests/README.md 契约） | 是 | E2 | 期望来自旧实现的**输出快照**，不是同一条规则再生成 |
| 契约/verifier 负向 lit | test/lit/vmi_new/*_invalid.pto、CHECK: 诊断 | 是 | E3 | 类型/形状非法必须被拒 |
| 语义正 lit | test/lit/vmi_new、test/lit/vpto（llvm-lit） | 是 | E4 | 变异后失败名集合变化才算数 |
| --check-candidates（探针唯一性） | tools/vmi-rulegen/vmi-rulegen | 半独立 | E4− | 计数绑 atoms；可作辅助，不可单独作证 |
| hand-rows.pinned.json 行身份 | --hand-rows / --check-coverage | **否** | — | 覆盖被定义为历史文件行号，位置化自证 |
| legality-rows.pinned.json | --check-td-legality | **否** | — | 只证明 TD 重述旧 token |
| tableIndex/tableSet 排序 | test_td_table.py | **否** | — | 人工顺序换字节稳定 |
| .gen.inc md5 / --check-drift | 生成器 | **否** | — | 字节门禁不是语义验收 |
| --check-no-handwritten-emit | emitpaths.py | **否** | — | 只证明"某符号不在" |
| emit / evidence 字段自身 | — | **否** | — | 无消费者，不能自证 |

> 白名单本身是 G1 门口的**用户拍板口径之一**（§11）：把哪些检查算独立、E1 是否强制，属于口径。

---

## 2. 产物位置与责任

| 产物 | 位置（约定） | 生成方式 | 进 CI？ | 谁看 |
|---|---|---|---|---|
| emission-inventory.json | tools/vmi-rulegen/data/process/ | --dump-emission-inventory 从 TD+源码+lit 重算 | 是（幂等 + 覆盖断言） | 机读，无人手改 |
| inventory-gaps.json | 同上 | G0 抽取失败项 | 是（非空即阻断该条目下游） | 评审 |
| evidence-classification.json | 同上 | G1 变异探针结果 | 是（100% 分类断言） | 人工裁定边界案 |
| requirements.json | 同上 | G2 从 G1 投影 | 是 | 人工评审语义陈述 |
| isolation-register.json | 同上 | G2 从 G1 投影 + 人工补理由/影响面/复议条件 | 是（字段完整性） | 人工评审 |
| design-gaps.json | 同上 | 任意阶段发现未设计区即追加 | 是（--check-gap-closure） | 人工派单 |
| decisions.json | 同上 | G6 每次局部决定追加（含 Layer-1 先例） | 是（--check-decisions） | 人工评审 |
| mapping.json | 同上 | G4 | 是（--check-mapping-complete） | 人工评审 escape |
| 表示法规范 | docs/designs/rulebase-td-skeleton/process/representation-spec.md | G3 人写 | 否（评审对象） | 人工 |
| 可读性验收记录 | docs/designs/rulebase-td-skeleton/process/readability-acceptance/ | G3 人写 + 3 名陌生工程师答卷 | 否（门槛留痕） | 人工 |
| 批次门记录 | docs/designs/rulebase-td-skeleton/process/batch-gate/<batch>.json | G5 | 是（oracle 结果） | 人工签核 |
| 负向/边界测试 | tools/vmi-rulegen/tests/、test/lit/vmi_new/ | G6 | 是 | — |

---

## 3. G0 机器抽取

### 3.1 输入
- include/PTO/IR/VMIOps.td（op 全集，实测 132 个 def）；
- lib/PTO/Transforms/VMI/rules/{VMICommon,VMICastConvertRules,VMIMemoryRules,VMILegalityRules}.td
  （规则声明：cast 127、memory 69、legality 家族、schema 113 个 def）；
- tools/pto-tblgen/VMIRule*Emitter.cpp（TD→生成表的**投影规则**，决定哪些字段真进产品）；
- lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp 及同目录 *.cpp（handler、分支、诊断）；
- test/lit/vmi_new/**、test/lit/vpto/**（测试全集；实测 vmi_new 619 个）；
- 构建产物 build/**/vmi-rule-tables/VMIRuleTable.gen.inc（122 行）、VMIRuleMemTable.gen.inc（69 行）。

### 3.2 产物
tools/vmi-rulegen/data/process/emission-inventory.json（canonical JSON）。至少记录：
- meta：commit、llvm-tblgen 版本（必须 19.1.7）、TD def 计数、生成行计数；
- ops[]：VMIOps.td 中每个 op 的 def 锚点与 pto.vmi.* 名；
- rules[]：{id, class, executable, sourceAnchor(file:symbol:line), matchKey, declared{每个 TD 字段→值
  或 none}, projection{进入生成表的字段}, handlers[], controlFlow, branches[], diagnostics[], emitted[]
  (从 [VMI-RE] trace), tests[]}；
- coverage：每个 rule 被哪些 lit 文件经 [VMI-RE] 到达；每个 lit 文件到达哪些 rule；
- unresolved[] + inventory-gaps.json。

> **现状必须先修的 G0 缺口（实测）**：现有 emission-inventory.json 对
> R_TF_32_8_D4_C 记 declaredEmit: []，而 TD 明写 emit = [E_CvtP0..P3, E_Vor]；
> 全部 196 行的 emittedOps 都是空。也就是说**当前清单没有真正抽出"声明"与"实际发射"**。
> G0 出口判据之一就是这两个字段必须非空（或显式 unresolved 入 gap），否则不得进 G1。
> 这本身就是流程要治的漂移。

### 3.3 抽取规则（机读、可复现）
1. **op 全集**：解析 VMIOps.td 的 def VMI*Op : VMI_Op<"...">。
2. **rule 全集**：grep -c 计数 + llvm-tblgen --dump-json
   （复用 tools/vmi-rulegen/vmi_rulegen/sources.py:177 dump_records）取字段与锚点；生成行用
   grep 对账（cast 122 / mem 69）。
3. **handler 绑定**：cast 从 evalEmit（VMIRuleEmitter.cpp:3114）的 id 分支集合与
   return eval*(...) 提取；memory 从 findMemoryRule(...) + rule->procedure 提取。
4. **分支/循环**：对每个 handler 函数体做 AST 级/轻量正则统计 if/for/while/早退，
   产出 branches[]（条件文本 + 行号）与 controlFlow 分类；与现有分类口径对齐。
5. **诊断**：抽取 notifyMatchFailure/emitError 的字符串字面量与所属 handler。
6. **覆盖**：对每个 lit 用例以
   pto-test-opt '-vmi-lower-unified-to-legacy,-vmi-mask-granularity-assignment,-vmi-layout-assignment,-vmi-to-vpto=vmi-rule-emit=shadow'
   跑一遍，抓 [VMI-RE] trace 的 rule= 与 steps=，反推 rule→tests。
7. **投影对账**：对每个 TD 字段标 projected:true|false（是否进 .gen.inc）；projected:false 且
   runtime 0 读取 ⇒ 直接预标 suspect:no-consumer，交 G1。

### 3.4 命令（将来）

    # 构建（真实 CMake 依赖）
    cmake --build <build> --target ptoas-vmi-rule-tables
    python3 tools/vmi-rulegen/vmi-rulegen --tblgen "$LLVM_DIR/bin/llvm-tblgen" \
      --dump-emission-inventory --commit "$(git rev-parse HEAD)" \
      -o tools/vmi-rulegen/data/process/emission-inventory.json
    python3 tools/vmi-rulegen/vmi-rulegen --tblgen "$LLVM_DIR/bin/llvm-tblgen" \
      --check-inventory --inventory tools/vmi-rulegen/data/process/emission-inventory.json
    # 现状可用的替代锚点（本轮已验证存在）
    grep -c '^def R_' lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td   # 127
    grep -c '^def R_' lib/PTO/Transforms/VMI/rules/VMIMemoryRules.td       # 69

### 3.5 出口判据
- --check-inventory：清单重跑**字节幂等**；ops、rules、handlers、diagnostics 四个集合
  在"源码 / 生成表 / 清单"三处**互相对齐**（每个生成行有清单条目，每个清单条目有落点，每个 handler
  至少被一条规则引用，每条诊断有 owner）；
- unresolved 为空的条目才允许进入 G1；非空条目进 inventory-gaps.json 且**默认失败**（阻断）。

### 3.6 失败处理
- 静态抽不出的（如数据相关控制流）：标 unresolved，写清"要什么工具才能抽"；由用户决定补工具
  还是把该条目排除出范围（§11-G0）。
- 三处不一致：例如生成表有行但 TD 无对应 def，⇒ 立即开 G6 缺口，不允许"以生成的为准"。

### 3.7 本门用户拍板点
- **范围**：只抽 cast/convert，还是 cast+memory+legality 全抽？（memory 69 行的 handler 是 per-op
  内联，抽取成本更高。）
- **口径**：覆盖是否以"经 shadow trace 到达"为准；legality 家族是否纳入清单。
- **优先级**：Layer-1（lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp）按 A14 §1.1 既有决定
  **排除在抽取范围外**，只需在清单里留一条 excluded 记录——除非用户要反转。

---

## 4. G1 独立证据分类（移除/变异测试）

### 4.1 方法：唯一分类手段是"删掉它 / 变异它，看哪些独立检查变红"

对 G0 的**每个条目**（不是每条规则）构造一个**探针**：

1. 在**隔离的探针树**里对条目做最小变异（删除、置反、换一个合法值、交换顺序、改计数）；
2. 跑**独立检查白名单**（§1.3）里的每一项，记录红/绿；
3. 分类：
   - 有 ≥1 个独立检查变红 ⇒ **要求（requirement）**，必须记录是哪一个检查、哪次探针、红的具体输出；
   - 0 个独立检查变红 ⇒ **实现细节**（纯记账/命名/顺序，无语义外溢）或**可疑将就（workaround）**；
4. 每个条目把探针写成可重放的一段：probe-<id>.sh + observed.json（命令、返回码、失败名集合）。

> 探针**不改产品树**：在临时 worktree（git worktree add）或 #ifdef 变异构建里做，跑完即弃。
> 变异构建的口径与 spike-program-ir-findings.md 的 gate 模式一致（默认产物不变，才允许合并"变异"）。

### 4.2 判据表

| 删/变异后变红的检查 | 分类 | 备注 |
|---|---|---|
| E1 仿真数值 / E2 golden / E3 负向契约 / E4 语义 lit（失败名变化） | 要求 | 记最低证据级 |
| 只有 --check-coverage / --hand-rows 变红 | 将就（位置化覆盖） | 该检查**不独立**，不计作要求；同时产生"覆盖应是 cell 关系"的**需求缺口** |
| 只有 --check-td-legality / md5 / --check-drift 变红 | 细节或将就 | 历史字节/行身份，不是语义 |
| 全部绿（连位置检查都不红） | 细节（无用）或将就（伪语义） | 见 §4.4 |
| 探针无法构造 / 结果不可复现 | 未知 | 进 design-gaps.json，默认失败 |

### 4.3 证据分级

| 级别 | 含义 | 例子 |
|---|---|---|
| E1 | 仿真数值一致 | CA model / CPU sim 的数值金标准 |
| E2 | 冻结 golden（语义 IR） | Gen C golden；spike-program-ir-findings.md 的 IR md5 oracle |
| E3 | 契约/负向测试（含诊断串） | test/lit/vmi_new/*_invalid.pto 的 CHECK: |
| E4 | 语义正 lit（变异后失败名集合变化） | test/lit/vmi_new 具体用例 |
| E5 | 仅 spec/文档陈述 | 设计稿文字，无法机检 |
| E0 | 写不出任何出处 | 直接不能作要求 |

规则：**要求 ≥ E1–E4 之一**；E5 单独只配做"实现细节"；E0 ⇒ 隔离登记册里的将就或未知。
分级顺序是 G1 门口的用户口径（是否把 E1 设为强制、E2 当前是否可用——注意
closure-a-shadow-removal-findings.md 已删除 shadow golden，**E2 目前缺位**，必须显式报告）。

### 4.4 "将就"与"实现细节"的区分

- **实现细节**：条目本身没有语义主张，或它的语义主张完全被另一个要求覆盖（如某个仅用于 trace
  打印的字段）。
- **可疑将就**：条目**看起来承载语义**（名字像声明、像契约、像顺序），但没有任何独立检查绑它；
  或者它与另一处事实**重复且不对账**；或者它存在只是为了保住某个位置化的门禁。将就必须写：
  reason（为什么形成）、blastRadius（影响哪些规则/检查/产物）、reconsideration（什么证据下
  可删/可升级）。
- **需求缺口**：如果条目**意图**有独立证据支持、但实现没有让任何独立检查绑住它，则在
  requirements.json 里生成一条"应有该声明/该检查"的缺口要求（例如：应有"声明==发射"的检查）；
  这**不是**把将就当依据，而是把"将就所掩盖的缺口"显式化。

### 4.5 产物与命令

    python3 tools/vmi-rulegen/vmi-rulegen --tblgen "$LLVM_DIR/bin/llvm-tblgen" \
      --classify-evidence --inventory .../emission-inventory.json \
      --probe-log .../probes/ --out .../evidence-classification.json
    python3 tools/vmi-rulegen/vmi-rulegen --check-classification \
      --classification .../evidence-classification.json --inventory .../emission-inventory.json

### 4.6 出口判据
- G0 每个条目**100%** 有分类，且属于 {requirement, detail, workaround, gap} 之一；
- 每个 requirement 至少引 1 个白名单独立检查 + 至少 1 条可重放探针；
- 每条探针可复现（命令 + 返回码 + 失败名集合）；
- 已知的 5 条种子将就（§9.1）**都被分类为 workaround 或 gap**，除非某个独立检查在删除它们时
  真的变红——若变红，必须把"红的是什么"写成要求，而不是把字段保留下来。

### 4.7 失败处理与用户拍板
- 若一个条目在"删掉后变红"的只有位置化/字节检查：不得升格为要求；用户需裁定该检查是否接受为
  独立（默认不接受）。
- 若 E2（golden）缺位导致大量条目只能给 E4：用户需裁定是否先补 golden（预算/优先级）。

---

## 5. G2 需求集与隔离登记册

### 5.1 输入 / 产物
- 输入：evidence-classification.json。
- 产物 1 requirements.json：每条 REQ-<n>，字段：statement（只用语义词，不写实现符号）、
  items[]（G0 条目 ID）、evidence{grade, checks[], probes[]}、cells[]（受影响的 op/layout/
  width）、acceptance（将来在 G4/G5 用哪个检查验收）、owner。
- 产物 2 isolation-register.json：每条 ISO-<n>，字段：kind ∈ {detail, workaround}、
  reason、blastRadius、reconsideration、owner、anchor（G0 条目 ID）。
- 产物 3 design-gaps.json：分类不了/探针不可复现/需求缺口未闭环的条目。

### 5.2 硬规则
1. requirements.json **只由 G1 的 requirement 构成**；细节与将就一律进隔离登记册，绝不进需求。
2. 隔离登记册的条目**不得**被任何 REQ 的 evidence 或 statement 引用（--check-registries
   机检）。
3. 五条种子将就（§9.1）必须在隔离登记册中有对应条目（当前状态由 G0 重新定位；定位不到 ⇒ 缺口）。
4. 每条 REQ 写不出证据出处 ⇒ 自动降级为 detail/workaround（机检 + 人工确认）。

### 5.3 命令 / 出口 / 失败

    python3 tools/vmi-rulegen/vmi-rulegen --project-registries \
      --classification .../evidence-classification.json \
      --requirements .../requirements.json --isolation .../isolation-register.json
    python3 tools/vmi-rulegen/vmi-rulegen --check-registries \
      --requirements .../requirements.json --isolation .../isolation-register.json

出口：条目**恰好**属于一个登记册；字段齐；无 REQ 引用隔离项；五条种子在位。
失败：判不了的条目进 design-gaps.json 并**阻断**依赖它的 G3/G4 工作。

### 5.4 用户拍板点
- **范围/优先级**：某条可疑将就本轮是"接受现状（登记）"、"退休（产品变更批）"还是"升级为要求"。
  这是典型的产品/预算决策。
- **口径**：blastRadius 的粒度（按规则、按 op、按批）。

---

## 6. G3 表示法设计（可读性验收）

### 6.1 输入边界
**只**允许以 requirements.json 为设计输入。隔离登记册里的任何字段（emit、emitCount、
executable、tableIndex、handRows…）**不得**作为表示法的前提或"现状依据"。这是反将就的
第一道闸：--check-design-premises 扫描表示法规范与设计讨论记录，若出现隔离条目 ID 作为理由即红。

### 6.2 表示法规范（人写，产物）
process/representation-spec.md 至少回答：表示法给谁读、每条的语法、可表达的语义范围、
escape 的种类与可见性、以及"表示法不打算表达什么"。**本文不规定它长什么样。**

### 6.3 可读性验收（可操作，人工门槛）

按研究 §4.2 的口径落地为流程：

- **读者**：≥3 名**未读过** lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp 的工程师。
- **只给**：(1) 表示法规范；(2) 族级/构件的语义参考页（若表示法有）；(3) [VMI-RE] trace 字段定义。
- **样本**：3 条真实规则，且**必须包含 1 条不规则规则**（用于检查 escape 是否可见），例如
  R_TF_32_8_D4_C（part/chunk + merge）与一条 memory/group-slot 规则。
- **问题（3 问）**：
  - Q1 cell：op / 元素宽度 / srcLayout→dstLayout / variant 条件；
  - Q2 发什么：有序步骤（op + part + role + 重数），**不打开 emitter**；
  - Q3 为什么：用占位符解释该序列与该 variant/layout 的关系。
- **通过线**：3 条 × 3 问全过；任何一问需要读 C++ 即**不通过**。
- **留痕**：readability-acceptance/<date>.md（读者、样本、逐问结果、原始答卷）。

### 6.4 出口 / 失败 / 用户拍板
- 出口：可读性 3/3；--check-design-premises 绿；escape 面被枚举且每个 escape 映射到一个 REQ
  或一个已登记缺口；设计规范明确列出它**不**满足哪些要求（未满足即缺口）。
- 失败：不通过 ⇒ 表示法拒收，**禁止进入 G4/G5**；回到 G3 重设计或由用户改口径。
- 用户拍板：**口径**——"序列本身在 TD 可读"还是"cell + 命名构件 + trace 实测可读"；这两者是不同
  的验收线，必须先定，否则 G3 无出口。（这是研究 §4.5 已列的口径问题。）

---

## 7. G4 全量映射（100% 覆盖）

### 7.1 输入 / 产物
- 输入：表示法规范 + G0 emission-inventory.json + requirements.json。
- 产物 mapping.json：G0 **每个条目**一行：
  {itemId, disposition: "represented:<construct>" | "escape:<kind>", reason, reqIds[], checkIds[]}。
  escape 必须指向一个已登记缺口/要求，并带 owner 与覆盖它的检查。

### 7.2 硬门禁（全部默认失败）
1. --check-mapping-complete：set(G0 itemIds) == set(mapping itemIds)，无多无少无未知。
2. --check-branch-counts：对每个 handler/规则，branches[] 与 emitted[] 的**计数断言**——
   表示法声明的分支/重数必须等于 shadow trace 实测；不等即红。这是"分支计数断言"。
3. --check-rule-tests：每条规则至少 1 个测试：能给出到达它的 lit 用例，或一个已登记的合成探针；
   且该测试**变异敏感**（G1 探针里验证过）。
4. --check-escape-budget：escape 按类别计数，超过用户给定上限即红；不允许无名 escape。

### 7.3 出口 / 失败 / 用户拍板
- 出口：100% 映射；escape 全部登记且预算内；每条规则有测试；分支计数全绿。
- 失败：有未映射条目 ⇒ 记缺口，**该规则批次不得进 G5**；不允许"先迁移后补映射"。
- 用户拍板：**范围/优先级**——哪些不规则项允许 escape（以及 escape 预算）；**口径**——"每条规则
  至少一个测试"是否接受合成探针替代树内 lit。

---

## 8. G5 迁移与验收（分批）

### 8.1 批次定义
按 REQ 分组（避免按"现有 handler"分组，否则又把实现当范围）。每批声明：目标 REQ、涉及规则、
要删除的手写发射路径、要新增/更新的测试、回滚点。

### 8.2 等价判据（明确不把逐字节相同当要求）
每批必须同时满足：
1. **语义 oracle**：E1–E4 全绿（仿真抽样 + golden + 负向契约 + 语义 lit，失败名集合**不新增**）；
2. **声明 == 发射**：表示法声明的序列与 [VMI-RE] 实测逐项一致（E4+E2）；
3. **cell 完备**：Legal(cells) ⊆ 并集 represented(cells)，合法但无实现必须失败或显式 unsupported；
4. **边界/负向**：非法 cell 被拒且诊断可机检；
5. **反将就**：本批不得新增未登记的决定；触及的将就要么登记、要么退休并在 G6 加负向测试。

> **逐字节相同只允许作为过渡期的诊断输出（例如首次落地时与旧输出对照），禁止写进任何批次的
> 完成条件**（design-first-review.md §6.4 的既有结论）。任何"因为 md5 相同所以通过"的记录
> 一律作废。

### 8.3 命令 / 产物 / 失败

    llvm-lit -s -j 32 test/lit/vmi_new
    llvm-lit -s -j 16 test/lit/vpto
    python3 tools/vmi-rulegen/vmi-rulegen --tblgen "$LLVM_DIR/bin/llvm-tblgen" \
      --check-candidates --check-coverage --hand-rows ...
    python3 -m unittest discover -s tools/vmi-rulegen/tests

产物：process/batch-gate/<batch>.json（REQ、规则、oracle 结果、删除的符号、回滚 SHA）。
失败：任一 oracle 红 ⇒ **整批回滚**，记录红在哪个检查、哪个用例；不得带红推进。

### 8.4 用户拍板点
- **优先级/预算**：批次顺序（先规则族还是先语义风险高的 op）；仿真抽样深度；
- **口径**：E2（golden）是否在本批之前补齐。

---

## 9. G6 变更与防复开

### 9.1 五条种子将就（流程必须识别、必须不得成为设计依据）

| # | 种子 | 流程必须做的动作 | 依据（现状证据） |
|---|---|---|---|
| 1 | emit / emitCount 运行时 0 读取且计数错误 | G0 抽其真值；G1 删除探针（预期 0 独立检查红）；G2 入隔离登记册，并生成"应有声明==发射检查"的**需求缺口** | emission-representation-study.md §1.4；VMIRuleEmitter.cpp 无字段读取；emit 对 R_TF_32_8_D4_C 写 5、实际 7 |
| 2 | tableIndex / tableSet 顺序元数据（曾存在，历史 findings 已部分删） | G0 重新定位当前状态；在位则 G1 变异（换序）预期只有字节/排序检查红 ⇒ 将就；已删则登记为历史决策 | external-td-alignment-gap.md §3.3、design-first-review.md §6.1 |
| 3 | allow-list 与 executable=0（TD 有、可执行表无） | G0 抽出 9 条 TD-only 记录与 executable 字段；G1 删除探针（预期只有覆盖/行身份红）⇒ 将就 + "合法性与可发射性应分离"的需求缺口 | external-td-alignment-gap.md §3.4；VMICastConvertRules.td:40-62；VMICommon.td:580 |
| 4 | 为过 lit 的特判 | G0 **必须给出锚点**（文件+行+被绕过的检查）；G1 变异（撤掉特判）看哪个独立检查红。**定位不到 ⇒ 开 G6 缺口（默认失败），禁止凭记忆写锚点** | 任务背景给定；本轮未在源码中定位到唯一锚点，故按缺口处理 |
| 5 | spike 的 5 个通用守卫 | G0 从 VMISpikeProgramBypass.cpp / spike-program-ir-findings.md §5 抽出 5 条 guard；G1 逐条变异 ⇒ 全部为 shared 实现细节（非 per-rule escape），登记；同时为"全规则 escape 计数"生成需求缺口 | spike-program-ir-findings.md §5：unknown rule / ratio mismatch / packed source / non-unit result stride / arity mismatch |

> 这五条**只**用于验证流程的识别能力；它们本身不是表示法的输入。任何要求若把其中一条作为理由，
> --check-registries / --check-design-premises 直接红。

### 9.2 未设计区处理协议（设计缺口登记）
- 任何阶段发现"清单里有、表示法/需求里没有"的条目 ⇒ 立即写 design-gaps.json
  （id, statement, discoveredBy, blocks[], owner, status），并**阻断**依赖它的 G5 批次。
- --check-gap-closure：status=open 的缺口不得与"已迁移"同时存在；缺口关闭必须有独立检查或
  用户裁定的范围决定（记入 decisions.json）。

### 9.3 决策登记册 + 负向测试（Layer-1 先例为模板）
- 每个**局部决定**（范围边界、口径、将就的去留、escape 批准）写入 decisions.json：
  {id, decision, alternatives, rationale, owner, independentBasis, negativeTests[]}。
- rationale 不得只写实现现状；independentBasis 必须是范围/口径/独立检查/仿真之一。
- **负向测试**：每个边界决策在 tools/vmi-rulegen/tests/ 落一个"防止复开"的测试，模板即
  test_manifests.py::Layer1ScopeBoundaryTest（"tblgen 无 backend"、"TD 家族已删"、"checker 无
  consumer"、"CLI 无 flag"）。退休一条将就，就加一组同类负向测试。

### 9.4 变更控制
- 任何 REQ 变更 ⇒ 版本号 +1，**重跑**受影响条目的 G1 探针（防止"改完不再验"）。
- --check-no-impl-reason：扫描登记册的 reason/rationale，命中"因为现有实现/生成表/历史 md5"
  等模式即红。
- --check-drift：所有过程产物 canonical JSON 重算比对，防止手改台账。

### 9.5 用户拍板点
- **范围**：pinned 行身份 oracle（hand-rows/legality-rows）整体退役还是降为回归快照
  （design-first-review.md §6.1/§6.4 与 §10 未决）。
- **口径**：负向测试的粒度；决策登记册是否需要用户逐条签核。

---

## 10. 反将就机制（汇总，全部默认失败）

| # | 机制 | 检查名 | 现状证据（为什么需要） |
|---|---|---|---|
| 1 | 未注册/未映射/未引证即红 | --check-registries、--check-mapping-complete、--check-classification | emit/evidence 无消费者仍留在 TD |
| 2 | 分支计数断言 | --check-branch-counts | R_TF_32_8_D4_C 声明 5、实测 7；83 条 part/chunk 循环 |
| 3 | 每条规则 ≥1 测试 | --check-rule-tests | R_TF_16_8_D4_D2 0 树内用例；R_TF_32_8_D4_C 仅 1 文件到达 |
| 4 | 局部决定必须登记 | --check-decisions | Layer-1 之前的 --check-dispatch 曾被"声明了但不用" |
| 5 | 设计条目必须写证据出处，写不出即降级 | --check-classification + evidence{grade} | emit 欠指定；9 条 TD-only 伪覆盖 |
| 6 | 隔离项不得作设计前提 | --check-design-premises | 为过 lit 的特判、allow-list 容易被当"现状依据" |
| 7 | 要求必须有"删/变异后变红"的独立检查 | G1 探针 + 白名单 | positional oracle 自证长存 |
| 8 | 禁止以现有实现为理由 | --check-no-impl-reason | 研究 §1.4 的漂移正是"实现即事实"造成 |
| 9 | 未设计区阻断迁移 | --check-gap-closure | R_TF_16_8_D4_D2 无 golden 时曾靠 spike 合成 probe |
| 10 | 不把逐字节相同当要求 | --check-batch-equivalence 拒绝字节门禁作为 exit | design-first-review.md §6.4 |

---

## 11. 用户拍板清单（只列范围 / 口径 / 预算 / 优先级）

| 门 | 事项 | 类别 | 默认建议（可由用户否决） |
|---|---|---|---|
| G0 | 抽取范围：cast only / cast+memory / 含 legality | 范围 | cast+memory（memory 的 handler 绑定是另一套，早晚要抽） |
| G0 | 覆盖口径：是否以 shadow trace 到达为准 | 口径 | 是 |
| G1 | 独立检查白名单与证据分级顺序；E1 是否强制 | 口径 | E1 强制仅对代表性 cell，其余 E2–E4 |
| G1 | 是否先补 E2 golden（shadow 已删） | 预算/优先级 | 先补最小 golden 集再开展 G1 |
| G2 | 五条种子的去留：接受登记 / 退休 / 升格 | 范围/预算 | 先登记；退休走独立产品变更批 |
| G3 | 可读性口径：序列在 TD 可读 vs cell+构件可读 | 口径 | 必须先定，流程不替选 |
| G3 | 读者样本与人数（≥3 陌生工程师） | 预算 | ≥3 |
| G4 | escape 预算与允许 escape 的不规则项 | 范围/口径 | 先设 0 逃逸硬上限，超出必须用户批准 |
| G5 | 批次顺序与仿真抽样深度 | 优先级/预算 | 先规则族后高风险 op |
| G5 | golden 冻结基线选哪个 commit | 口径 | 取当前 HEAD，与 pin 一致 |
| G6 | pinned 行身份 oracle 是否整体退役 | 范围 | 降为回归快照（不立即删） |

---

## 12. 成本与风险（[实测]=有记录，[估算]=估算）

### 12.1 成本 [估算]，单位人日，供预算拍板

| 项 | 估算 | 依据 |
|---|---|---|
| G0 抽取器（含 shadow 覆盖扫描、分支抽取） | 3–6 | 复用 dump_records/[VMI-RE]/grep，重建 emitted 字段 |
| G1 探针（按条目类批量，非逐条目） | 5–10 | 变异构建 + oracle；每类一次 |
| G2 登记册工具 | 1–2 | canonical JSON + 交叉引用检查 |
| G3 表示法设计 + 3 人可读性验收 | 3–6 | 组织 + 3 名读者 |
| G4 映射与四门禁 | 3–5 | 196 条目映射 + escape 审核 |
| G5 迁移（若沿用研究 §4.3 的 M0–M4 量级） | 22–38 [估算] | emission-representation-study.md §4.3 |
| G6 决策登记 + 负向测试 + 变更控制 | 3–6 | 复用 Layer-1 模板 |
| **合计（不含 G5 产品迁移）** | **18–35** | — |

> 对照：design-first-review.md §6.5 估"新门禁 + 仿真接线 + 删 pinned oracle"为 4–8 人周（≈20–40
> 人日）；external-td-alignment-gap.md 的收口 (d) 是一条产品变更批。两处量级与上表一致。

### 12.2 风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 探针成本失控 | 逐条目变异不可行 | 按条目**类**批量探针；单条目只在争议时单独跑 |
| 检查自证 | positional/字节检查冒充独立 | §1.3 白名单 + --check-classification |
| E2 缺位 | shadow 已删，golden 不在 | G1 门口先补最小 golden，或降级为缺口 |
| 可读性验收组织难 | 找不到"陌生"读者 | 跨组借人；记录前置阅读声明 |
| 口径漂移 | 读者/证据级随项目变 | 口径写入 decisions.json，变更走 §9.4 |
| 逐字节回潮 | 迁移期最容易"拿 md5 当验收" | §8.2 明文禁止 + --check-batch-equivalence |
| 仿真成本 | 全 cell 仿真不可行 | 抽样 + 契约为主（研究 §10 同结论） |
| LLVM 版本敏感 | --dump-json 可能重排 | 固定 19.1.7（CI 已 pin），canonical JSON 比对 |

---

## 13. 可执行性证明：用 R_TF_32_8_D4_C 走一遍 G0–G4

样本：cast 规则 **R_TF_32_8_D4_C**（pto.vmi.truncf，f32 d4 → f8E4M3 c）。
锚点：lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td:487；
handler：VMIRuleEmitter.cpp:3114（evalEmit）→ :3219 return evalNarrowWithParts(bindings)；
定义 VMIRuleEmitter.cpp:1972。以下数字均来自既有实测记录，**G1 的探针结论标注为"待复核"**。

### 13.1 G0：清单条目（抽取结果）

| 条目 ID | 事实 | 出处 |
|---|---|---|
| RULE:R_TF_32_8_D4_C | class=cast，executable=true，sourceLine=487 | inventory |
| FIELD:....phase | "P2" | TD:488 |
| FIELD:....emitCount | (MAdd (MMul MPerPart, MConst4), MOne) | TD:489 |
| FIELD:....op | "pto.vmi.truncf" | TD:490 |
| FIELD:....priority | 20 | TD:491 |
| FIELD:....shape | ShCastAny | TD:492 |
| FIELD:....srcLayout/dstLayout | D<4> / C | TD:493-494 |
| FIELD:....emit | [E_CvtP0,E_CvtP1,E_CvtP2,E_CvtP3,E_Vor] | TD:495 |
| FIELD:....srcBits/dstBits | [32] / [8] | TD:499-500 |
| FIELD:....rank | 1 | TD:501 |
| FIELD:....handRows | ["legal:173","preferred:103"] | TD:502（inventory 同） |
| FIELD:....rulePackedClass | PC_F32ToDenseFP8 | TD:503 |
| FIELD:....evidence | [EvCastTables] | TD:496 |
| BRANCH:evalNarrowWithParts#1 | resultBits*2==sourceBits ⇒ {EVEN,ODD} | :1975 |
| BRANCH:evalNarrowWithParts#2 | resultBits*4==sourceBits ⇒ {P0..P3}（**本规则命中**） | :1977 |
| BRANCH:evalNarrowWithParts#3 | else ⇒ notifyMatchFailure("no narrowing part relation") | :1981 |
| BRANCH:evalNarrowWithParts#4 | resultLaneStride<=0 或 parts 不是 stride 整数倍 ⇒ "bad result lane stride" | :1989-1995 |
| BRANCH:evalNarrowWithParts#5 | arity 不等 ⇒ "bad narrowing arity" | :1999-2003 |
| BRANCH:evalNarrowWithParts#6 | sourceIsPacked（bf16x2）⇒ 插入 vbitcast（**本规则为假**） | :2005, 2018-2025 |
| EMIT:R_TF_32_8_D4_C | pset_b32; pset_b8; vcvt P0,P1,P2,P3; vor×3（trace 9 步，动态代价 7） | spike-program-vs-code-findings.md §2 |
| DIAG:VMIRuleEmitter.cpp:3372 | "rule emit plan not implemented for this S1 rule"（全局兜底） | :3372 |
| TEST:test/lit/vmi_new/vmi_layout_rematerialize_relation.pto | 树内唯一到达它的文件（3 个函数）；**无**用例按 rule-id 命名 | spike-program-vs-code-findings.md §4 |

**G0 现状缺口**：现有 emission-inventory.json 对本条给的是 declaredEmit: []、emittedOps: []、
handRows: ["legal:173","preferred:103"]、emitter: evalNarrowWithParts。也就是说 emit/emitCount
与真实发射**没有被抽出来**。按 §3.5，这一条现在**不能进 G1**，必须先修抽取器（或标 unresolved）。

### 13.2 G1：逐条分类（"待复核"=按现有证据的预判，执行时以探针为准）

| 条目 | 探针（删/变异） | 预期变红的独立检查 | 预期分类 | 证据级 |
|---|---|---|---|---|
| RULE:R_TF_32_8_D4_C（cell 可选且可降） | 删 def | E4：唯一 lit 用例失败/诊断变化 | **要求** | E4 |
| EMIT（P0..P3 + vor×3 的顺序与重数） | 交换 P0/P1 或删一个 vor | E2/E4：spike 已做过 EVEN/ODD 交换的 liveness 对照，IR 变化 | **要求** | E2→E4 |
| FIELD:....emit（[P0..P3,Vor]） | 删字段 | 无（runtime 0 读取；生成表不投影；cost 5≠7 欠指定） | **将就** + 需求缺口"应有声明==发射" | E0 |
| FIELD:....emitCount | 删字段 | 无 | **将就** | E0 |
| FIELD:....handRows（legal:173/preferred:103） | 移动行/改行号 | 只有 --check-coverage/--hand-rows 红（位置化，不独立） | **将就** + 需求缺口"覆盖应是 cell 关系" | E0 |
| FIELD:....phase（P2） | 删/改 | 只有 phaseMismatches 红（派生记账） | **实现细节**（迁移账本） | E0 |
| FIELD:....priority（20） | 20→80 | --check-candidates/probe 变红（半独立）；具体数值是细节 | **细节**（数值）；排序关系另立要求 | E4− |
| FIELD:....shape=ShCastAny/rulePackedClass | 改成别类 | 生成表行序/选中变化；候选/probe 红 | **要求**（选择语义）或细节取决于是否被独立 cell 检查绑住 | E4− |
| FIELD:....evidence=[EvCastTables] | 删 | 无消费者 | **将就**（无消费者） | E0 |
| BRANCH#1/#6（ratio 2 / packed 源） | 置假/删 | 本规则的独立检查**不会**红（本规则 ratio 4、非 packed） | **实现细节**（共享 handler 的泛化） | E0 |
| BRANCH#3（no part relation） | 删 | 需有构造非法 ratio 的负向测试；当前无 ⇒ 不红 | **细节/缺口**（负向缺失） | E0/E3 |
| BRANCH#4/#5（bad stride / bad arity） | 删 | 同上，需负向用例 | **细节**（负向缺失记缺口） | E0/E3 |
| DIAG:3372（全局兜底） | 删 | 需有"未实现规则"的负向测试 | **细节**（负向缺失记缺口） | E0 |

**该样本里被判为将就的条目**：emit、emitCount、handRows（位置化血缘）、evidence
（无消费者）；另加 phase 作为实现细节。emit 与 handRows 在登记为将就的同时各生成一条**需求缺口**：
"必须有声明==发射的独立检查"、"覆盖必须表达为 cell 关系"。这正是任务要求"将就不得成为设计依据"
的可执行落点。

### 13.3 G2：需求 / 隔离登记册（本条样本的投影）

requirements.json（示意，非 schema）：
- REQ-1 该 cell（truncf f32 d4→f8 c，F32ToDenseFP8）必须可选且可降；证据 E4/E1；验收 --check-cell。
- REQ-2 该 cell 的发射语义（P0..P3 部分序 + 每结果一次 merge）必须被声明并独立核对；证据 E2；
  验收 --check-branch-counts（声明==发射）。
- REQ-3 覆盖必须表达为 cell 关系而非文件行号；证据（缺口）；验收 --check-coverage 新定义。

isolation-register.json（示意）：
- ISO-emit（workaround）：理由=历史声明字段、运行时 0 读取且欠指定；影响面=127 cast 规则 /
  生成表不投影 / cost 计数；复议=当 REQ-2 的声明载体落地后可退休。
- ISO-emitCount（workaround）：理由=同上，计数公式与真实 7 步不符。
- ISO-handRows（workaround）：理由=位置化血缘，代码移动即红线。
- ISO-evidence（workaround）：理由=无消费者。
- ISO-phase（detail）：理由=迁移账本混入语义记录。

design-gaps.json：BRANCH#3/#4/#5 与 DIAG:3372 的负向覆盖缺失；TEST：该规则无按 rule-id
命名的用例（只有 1 个间接文件）。

### 13.4 G3：可读性验收（流程怎么判它）

- 样本入选：R_TF_32_8_D4_C（规则）+ 一条 memory 规则（不规则）。
- 用**现有** TD 行做对照：Q2（发什么）**必然不过**——因为 emit 只有 5 个 token、缺每个 result 的
  vor 与循环重数，且运行时无人读（研究 §1.4）。这说明流程会**拒绝现状**，而不是拿现状当基准。
- 通过线仍为 3 规则 × 3 问；任一问需读 VMIRuleEmitter.cpp:1972 即不通过。

### 13.5 G4：全量映射（本条样本示意）

| G0 条目 | 处置 | 理由 / 检查 |
|---|---|---|
| RULE:R_TF_32_8_D4_C | represented:<cell 选择> | REQ-1，--check-cell |
| EMIT（P0..P3、vor×3、重数） | represented:<序列构件> | REQ-2，--check-branch-counts |
| BRANCH#2（ratio 4 的 part 映射） | represented:<part 映射> | REQ-2 |
| BRANCH#1/#6（本规则不命中） | escape:shared-handler | 登记，--check-escape-budget（≤ 用户上限） |
| BRANCH#3/#4/#5、DIAG:3372 | escape:shared-diagnostic 或缺口 | 负向覆盖补齐后转 represented |
| FIELD:....emit/emitCount/handRows/evidence | **不映射**（已在隔离登记册） | 由 --check-design-premises 阻止其成为前提 |
| TEST:...rematerialize_relation.pto | represented:<测试归属> | --check-rule-tests |

出口：本条 100% 条目有处置；escape 计入预算；--check-branch-counts 对 EMIT 给出"声明 7 == 实测 7"
（而不是现状的 5）。任何未结项 ⇒ 缺口，该规则批次不得进 G5。

### 13.6 走查结论
- 该样本在 G0 就暴露两个抽取缺口（emit/emittedOps 未抽）；在 G1 被判出 **4 条将就 + 1 条细节 +
  2 条需求缺口**；在 G3 之前就**明确否决**用现状字段作表示法；在 G4 要求 100% 映射与分支计数。
- 流程的所有硬约束（默认失败、删/变异判据、证据分级、隔离项不得作前提、逐字节不作要求）都在
  一条真实 op 上给出了可执行的动作，而不是口号。

---

## 14. 停止与续做协议

- 任一阶段因上下文或预算停下时：**只允许在仓库绿色状态下停**（本文是纯文档新增；不产生构建影响）。
- 停下时必须留下**精确剩余清单**：已完成的 G、未完成条目的 ID 列表、下一个最小可执行动作
  （到命令级）、以及当前所有登记册的路径。
- 续做入口：先跑 --check-drift 确认台账未手改，再从"未完成条目的第一个 G 门"继续。
- 禁止在停机时留下半成品产品代码/.td/产物；所有中间探针在临时 worktree，停机即弃。

---

## 附录 A. 本文引用的事实锚点（只读，未改）

| 事实 | 锚点 |
|---|---|
| cast 127 / memory 69 / 生成 122+69=191 | emission-representation-study.md §0、附录 A |
| emit 无消费者、emitCount 0 次、欠指定 | emission-representation-study.md §1.4；spike-program-vs-code-findings.md §5 |
| R_TF_32_8_D4_C 声明 5 vs 实测 7；仅 1 lit 到达 | spike-program-vs-code-findings.md §2/§4；spike-program-ir-findings.md §6 |
| 5 个 spike 通用守卫 | spike-program-ir-findings.md §5 |
| 9 条 TD-only allow-list / executable=0 | external-td-alignment-gap.md §3.4；VMICastConvertRules.td:40-62；VMICommon.td:580 |
| tableIndex/tableSet 顺序元数据 | external-td-alignment-gap.md §3.3；design-first-review.md §6.1 |
| 应替换的验收机制清单 | design-first-review.md §6.1 |
| Layer-1 范围边界 + 负向测试模板 | A14-final-scope-and-open-items.md §1.1；test_manifests.py::Layer1ScopeBoundaryTest |
| 独立 oracle / Gen C 契约 | tests/README.md；generators/README.md |
| CI oracle gate（pin 19.1.7） | .github/workflows/ci.yml（manifest gate 段） |
| evalNarrowWithParts | VMIRuleEmitter.cpp:1972；分派 :3219 |
| R_TF_32_8_D4_C TD | VMICastConvertRules.td:487-503 |
| R_LOAD_LS2 memory 对照 | VMIMemoryRules.td:30-35；handler VMIRuleEmitter.cpp:3870-3925 |
