# VMIPAT 框架重组计划

状态：组件拆分、职责目录迁移及本地验证已完成，验证结果见末尾记录。日期：2026-12-10。

## 目标与范围

本轮目标是重组现有 VMIPAT，明确编写入口、模块职责和依赖方向，消除新增规则需要修改多层框架的问题。保留已有 pattern 数据流、支持范围、计价和 lowering 语义，以及代码共享和参数表压缩能力。

本轮不以建设新的复杂校验机制为目标。现有校验优先搬迁、归并和复用，不要求增加全图 verifier、新的校验语言或独立分析系统。只有现有校验碎片无法合理统一，或局部重写明显比保留旧实现更简单时，才重写对应部分；实施记录必须说明旧逻辑所在位置、无法复用的原因和替代后的覆盖范围。调研发现的校验覆盖不足不自动升级为本轮新增需求。

## 目标职责

| 部分 | 归属 | 职责 |
| --- | --- | --- |
| 物理表示规则 | 可编写 | 依据 N、T、layout 定义物理类型列表及已有的位置关系；不同 op 共用 |
| @pattern | 可编写 | 支持范围、约束引用、lowering 数据流、cost 角色 |
| 约束库 | 可编写 | 规则参数检查、短 C++ 谓词、已有 C++ 分析函数绑定与组合 |
| ODS 接口 | 框架 | 从 ODS 暴露 op、type、attribute 及其签名信息 |
| 模型与注册 | 框架 | 类型规格、SSA 图、pattern 注册和有限域展开、类型化约束调用 |
| 自动校验 | 框架 | 集中现有绑定、SSA、结果类型、候选和合同检查；报告作者错误 |
| C++ 生成 | 框架 | 从共用模型生成物理展开、候选查询、条件、cost 和 lowering |
| 构建及 C++ 接入 | 集成 | 调度生成阶段，向 solver 和 OneToN 提供生成结果及分析上下文 |

约束自己的参数检查属于约束定义，例如 ConstantRange 的 minimum <= maximum。where 中不存在的 operand、SSA/物理结果不匹配等属于框架自动校验，作者不需要再编写对应谓词。

## 现状与调整

| 当前实现 | 调整 |
| --- | --- |
| vmipat_framework.py 混合 ODS schema、op 接口、Graph、类型规格、具体约束和注册模型 | 按上述职责拆分，公共入口保持易用，避免为每个小类建立单独文件 |
| pattern_registration.py、vmipat_gen.py、native_conditions.py 分别按具体约束类别处理 | 统一声明和调用模型，具体语义归约束库，逐步删除重复白名单和专用分支 |
| NativeFunction 已支持部分有类型调用 | 复用作为基础；补齐实际迁移所需的属性、上下文等参数绑定，以及短 C++ 函数定义入口 |
| arity_contract.py 混合公式、物理类型、窗口和 C++ 输出；type_expansion.py 混合域和工具 | 分离可编写表示规则与执行/生成逻辑，保留同源的 arity、mask/data windows，不重新设计表示语言 |
| vmipat_gen.py 手写大量不同签名的 register 调用 | 统一模块注册方式；具体 pattern 库由应用层装配，通用生成器不依赖具体 pattern |
| native_lowering_render.py、native_lowering_metadata.py 从 CLI 导入 write_if_changed | 公共文件输出工具下沉，消除后端对 CLI 的反向依赖 |
| native_lowering_metadata.py 同时生成副作用信息和 dense mask lowering | dense 模板归 lowering，副作用信息归分析，继续复用已有共享机制 |
| VMIPATPatterns.cpp 同时包含匹配接入和具体约束函数 | 将约束实现与通用接入分离，显式传递分析上下文 |
| 构建接线分散于 IR、Transforms 和工具 CMake | 明确生成阶段及依赖，集中适合集中管理的接线，避免引入循环依赖 |

当前 ODS checker 检查 root 的类型和属性约束，不能据此宣称每个 lowering 节点或自定义 verifier 已在生成期完整验证。重组时保留并准确说明该边界；不把补齐所有校验作为本轮前提。

## 组织与依赖

建议职责目录如下，实际文件数量由内聚性决定，不要求机械地逐项建文件：

```text
definitions/
  representations/   # 物理表示规则
  patterns/          # @pattern
  constraints/       # 约束定义及 C++ 绑定
framework/
  ods/               # ODS 元数据与接口
  model/             # 类型、SSA、调用、注册模型
  validation/        # 现有校验的归并
  codegen/           # 各类 C++ 生成及共享机制
driver.py            # 装配、调度、输出发布
```

依赖方向：编写库使用公共接口；校验和生成器消费共用模型；driver 装配它们。公共模型不导入具体 pattern；后端不导入 driver。C++ 约束实现位于适合的现有 C++ 源码目录，不为了目录对称强行放到 Python 包下。

保留真实构建顺序：

```text
ODS 导出与物理展开生成 → PTOIR → ODS 类型检查工具
                                      ↓
                           pattern 校验与代码生成
                                      ↓
                              Transforms / ptoas
```

统一组织不意味着强行合并为一次生成命令。物理展开生成不能依赖完整 pattern 校验。

## 实施顺序

### 1. 保存基线和职责清单

- 记录当前提交、相关 lit 范围、构建命令和生成产物大小。
- 记录现有查询候选、cost 和 lowering 的比较方式，优先使用现有测试及生成结果，不新增庞大的临时 manifest。
- 对待移动符号标明归属和消费者，列出需要删除的反向依赖。

### 2. 拆清模型与依赖

- 分离 ODS 接口、SSA/类型模型、注册和具体约束定义。
- 将文件发布工具从 CLI 移出，更新现有调用方。
- 统一公共导入入口和模块注册接口，迁移所有现有 pattern，避免留下长期兼容双轨。

### 3. 统一约束

- 基于现有 NativeFunction/NativeCall 建立共用调用路径。
- 支持短 C++ 函数体与外部函数绑定，函数体交给 C++ 编译器，不解析 C++ 语义。
- 将 Positive、ConstantRange、属性和状态等具体规则迁到约束库；按实际使用补齐参数模型。
- 保留 allow_dynamic、默认属性、取反、分析上下文、读取证明状态及诊断的现有语义。
- 清除注册、root 校验和生成器中已被统一模型替代的具体规则分支。

### 4. 归并现有校验与物理表示

- 搬迁和合并现有校验碎片，明确每项检查唯一负责的位置。
- 优先保留现有执行时机，避免因移动代码重复构图或重复运行 ODS checker。
- 仅在无法合理复用时局部重写，并记录原因；不扩大为新的复杂验证框架。
- 分离物理表示规则和生成逻辑，确保 Python pattern 展开与生成 C++ 仍从同源定义派生。

### 5. 整理后端、C++ 接入和构建

- 理顺 dense lowering、副作用元数据、cost、查询的职责，保持共用 pattern/graph 来源。
- 分离 C++ 约束实现和匹配接入，保留现有 solver/OneToN 合同。
- 更新 CMake 依赖、测试导入和编写手册，删除被替代的旧实现及过时接线。

## 验收

- 新增普通 pattern 不需要修改通用框架或手工补注册调用参数。
- 在已有参数能力内新增约束，只需编写定义和实现，不需要修改多层白名单或按名字分派。
- 类型展开仍由共享规则决定，不引入每个 pattern 手写的 arity/ports 合同。
- 现有支持范围、cost、候选顺序和 lowering 行为保持一致；差异必须定位，不以重组为由更改 CHECK。
- 运行现有相关 lit 和构建检查，覆盖生成端及 layout assignment 到 lowering 的接入。
- 比较生成规模、ptoas 体积、构建时间与代表性 .pto 编译时间，避免破坏已有共享和索引优化。
- 手册能分别说明三类编写入口；模块头注释明确职责，框架依赖方向清楚，不遗留两套并行实现。

## 进度记录

- 已完成：现有模块、约束分支、生成路径及构建依赖调研；记录本计划。
- 首轮已实施：从 vmipat_framework.py 提取 ods_api.py、graph_model.py、pattern_model.py、constraint_definitions.py；公共入口只导出对象，内部模块直接引用所属模块。
- 首轮已实施：提取 artifact_output.py，清除两个 lowering 后端对 CLI 的 write_if_changed 反向导入；更新 CMake 依赖和编写手册。
- 基线：4a300416b3220f1ea2f2eaad9f3ecd5fc7f5ece9；本地记录位于 .work/reorganization/，不提交临时产物。
- 已验证：现有生成器 lit 修改前后均为 11 项通过；changed-code 检查 22 个代码文件，0 errors / 0 warnings。
- 已实施：所有模块统一 `register(pattern, pto)`；具体库由 `definitions/patterns/__init__.py` 保序装配，类型改为直接导入。
- 已实施：root/候选校验归 `pattern_validation.py`，构图归 `graph_building.py`，端口展开归 `representation.py`，catalog 投影归 `catalog_projection.py`。后端和测试不再从 CLI 导入模型工具。
- 已实施：`CppPredicate` 与外部 `NativeFunction` 共享类型化实参、签名检查和调用路径。Positive/NonConstant/ConstantRange、地址、dense/enum 属性、fastmath 均已迁移；属性定义解析和固定值声明由约束自身提供。
- 已实施：`arity_contract.py` 保留 Python 表示规则与求值，`native_representation.py` 负责 C++ 输出；保留原构建依赖顺序。
- 已实施：dense 模板和共享表由 `native_dense_lowering.py` 生成，副作用标记由 metadata writer 管理；保留原产物边界。
- 已实施：C++ 约束函数与条件生成物移至 `VMIPATConstraints.cpp`，匹配接入使用头文件声明，未引入 `.cpp` include。
- 有意保留：读取 footprint 图校验和 policy/三态证明消费者。它们不是 bool 谓词，强制统一会丢失 Unknown/Disproven 和图证明语义；未添加新的校验系统。
- 有意保留：公共 API facade；它只有显式导入，是 pattern 作者的稳定入口，没有旧实现或双轨行为。
- 本计划本身不包含提交、推送或更新 MR 的动作。

### 首轮验证结果

- 54 个搬迁的类/函数 AST 与 HEAD 对应定义一致，未修改函数体。
- `cmake --build <build-recon> --target pto-test-opt PTOASPythonPackage -j 8` 成功。
- 252,948 条规则完成生成，生成阶段约 165 秒；17 个已有 `.inc` 共 45,173,151 字节，SHA-256 均与本轮修改前一致。该时间不是冷构建性能对比。
- `llvm-lit <build-recon>/test/lit/vmi_new <build-recon>/test/lit/vmipat-gen -q`：915 项，911 通过、4 失败。构建后单独复跑这 4 项，失败相同。
- `vmi_to_vpto_mask_logic`、`vmi_to_vpto_integer_cast_reduce` 在归一化前运行 layout assignment，分别遇到 vnot/vcadd 被拒绝。
- `vmi_to_vpto_dual_form_unsplit_invalid` 仍检查旧的 vand 诊断；`vmi_to_vpto_masked_store_select_alignment_invalid` 仍检查 `1,2=aligned32`，实际为结构化 AlignedAddress 诊断。
- 本轮未改 C++ 运行逻辑或上述测试，生成文件也完全一致；这些失败不由本轮模块搬迁引入，本轮保留原 CHECK，未将相关测试修复混入重组。
- 构建日志含 LTO 串行 LTRANS 的工具链警告；changed-code 检查为 0 errors / 0 warnings。未运行远程门禁。

### 本轮校验边界与误报记录

- 标量、属性和状态的原有语义已迁至约束库。短 C++ 内容属于受信任源码，交给 C++ 编译器，不解析或执行 Python 表达式文本。
- 现有 root ODS 检查、SSA/结果类型、候选唯一 ID、read contract 校验仅搬迁。没有扩展成完整 lowering ODS verifier。
- changed-code 的 G.FMT.11-CPP 对 `VMIPATConstraints.cpp` 中带复合条件和花括号的 if 报错：规则正则在嵌套右括号处提前匹配。已逐项查看，每个条件体都有花括号；原函数体从旧文件搬迁，未加抑制，也不修改 checker。
- 新增短谓词测试通过 lit 的 RUN 调用 C++ 编译器和可执行文件，未增加 Python 子进程测试入口。

### 最终验收记录

- 最终构建 `pto-test-opt PTOASPythonPackage -j 8` 成功，包含新的约束翻译单元及全部生成结果。
- 最终相关 lit 共 916 项：912 通过、4 失败；失败集合与首轮基线完全一致，未修改这些 CHECK。生成器测试共 12 项，全部通过，包含短 C++ 谓词的编译和执行。
- 与首轮保存的 17 个生成文件逐项比较：16 个 SHA-256 相同，仅 `VMIPATConditions.gen.inc` 从 408,721 增至 414,055 字节。候选、cost、lowering、物理表示及 dense 元数据没有变化。
- 生成 252,948 条规则、777 个 op，最终生成阶段 166.93 秒（首轮 165.29 秒）。重复候选的约束定义先去重再构造，消除了中途观察到的重复生成开销。这是同机观察值，不是隔离的冷构建性能测试。
- 当前 `pto-test-opt` 为 46,332,936 字节，实际编译库 `libPTOASCompiler.so` 为 60,002,152 字节；`ptoas` 启动脚本不代表编译器体积。该阶段尚未保存旧二进制；后续独立构建对比见下一节。
- `git diff --check` 通过。changed-code 检查 96 个文件，9 项 G.FMT.11-CPP 均为上节所述复合 if 正则误报；逐项核对均有花括号，0 warnings。
- 未提交、推送或更新 MR；未触发远程门禁。本轮仅完成本地重组、功能验证及文档更新。


### 重组前后独立构建对比

- 基线为 `4a300416b3220f1ea2f2eaad9f3ecd5fc7f5ece9`，新版为本轮工作树快照。两者分别从空构建目录构建，复用相同 LLVM，Release、关闭 ccache、`-j8`，目标为 `pto-test-opt PTOASPythonPackage`；不包含 CMake 配置和 LLVM 构建时间。
- 两版均构建成功。旧版 1,765.01 秒（29 分 25 秒），新版 2,045.16 秒（34 分 05 秒），本次新版增加 15.9%。其中 VMIPAT 生成阶段分别为 205.62 / 343.45 秒。机器同时运行其他 CI 构建及模拟器任务；这是一次共享机器测量，不能将差距直接归因于重组，也不能据此宣称冷构建无退化。
- `pto-test-opt`：46,332,560 → 46,332,936 字节（+376）；`libPTOASCompiler.so`：60,002,000 → 60,002,152 字节（+152）。
- 使用各自构建的 ptoas 启动器，A5/VPTO/emit-vpto，交替先后顺序测 12 轮，丢弃前 2 轮，以下为剩余 10 轮中位数；quant、mix_bwd 两版都关闭 scheduler，其余使用默认配置。

| case | 重组前 | 重组后 |
| --- | ---: | ---: |
| compute_single_row_vf_vmi_opt | 606.4 ms | 597.7 ms |
| rope_f16 | 506.7 ms | 480.3 ms |
| rope_f32 | 516.5 ms | 486.4 ms |
| per_block_bf16_group8_quant_vmi_opt | 477.1 ms | 478.8 ms |
| mhc_pre_apply_mix_bwd_vmi_opt | 495.9 ms | 497.1 ms |

- 五个 case 的完整 VPTO 输出逐字节一致。此次样本未观察到明显的 `.pto` 编译耗时退化；共享机器上的小幅变化不能作为加速结论，也不代表所有程序。
- 原始日志、构建体积、运行时样本和输出保存在忽略目录 `.work/reorganization/comparison/`。未提交、推送或更新 MR。

### 冷构建差异复核

- 单独重跑两版生成命令（相同参数、`--jobs 1`、全新输出目录）：旧版 230.56 秒，新版 205.33 秒；用户态 CPU 时间分别 230.05 / 204.98 秒，CPU 利用率均 99%，无 major fault 或 swap。生成内容与各自冷构建产物一致。
- 反向先后顺序的分阶段测量：旧版总计 235.47 秒，新版 224.76 秒；构图及其校验 138.13 / 132.60 秒，lowering 收集及共享 47.77 / 46.03 秒，catalog 写出 4.82 / 5.39 秒，条件生成 0.674 / 0.707 秒。
- 原冷构建中新版在生成开始前已多用 111.54 秒；未改动的 PTO.cpp 编译也从 486.37 增至 624.52 秒。343.45 秒的生成耗时未在独立复测中重现，证据指向共享机器环境波动；没有历史 CPU 调度/频率记录，不能精确归因或声称已证明完全无退化。
- 两版的主要生成成本均为单进程展开 252,948 条规则、构造图及 lowering 共享处理，不是本轮模块拆分新增的工作。
- 按用户后续要求，本记录随重组代码纳入 MR !612；上述“未提交”描述指对应验收阶段状态。

### 职责目录迁移验收

- 实际落地 `definitions/{representations,patterns,constraints}` 和 `framework/{ods,model,validation,codegen}`；入口为 `driver.py`，公共编写 API 为 `vmipat_framework.py`。旧路径没有兼容转发模块。
- CMake、测试导入及编写手册同步迁移；框架没有导入具体 pattern 或 driver。表示与约束消费者仍使用共享定义，未引入插件或依赖注入架构。
- 36 个核心模块、60 个 pattern 模块在排除导入和路径文本后 AST 一致。完整生成 252,948 条规则、777 个 op；9 个候选/cost/lowering 产物逐字节一致，物理表示与 arity 仅来源注释路径变化。
- `pto-test-opt PTOASPythonPackage -j8` 构建成功；相关 lit 916 项，912 通过，4 项既有失败集合不变。12 项生成器测试全部通过。
- changed-code 检查 119 个代码文件，0 errors / 0 warnings；diff whitespace 检查通过。
- 构建复查时 Ninja 报构建记录截断并恢复，导致重建；恢复后的构建成功。此次没有将重建耗时作为冷构建性能结果。

- 目录迁移随后 rebase 到主线 `a95ed0ab2`，仅手工合并 PTOTypeUtils.cpp 双方新增的 include。重新构建成功；相关 lit 920 项，916 通过，仍为相同的 4 项既有失败。

### 残留清理

- 删除无人调用的 memory defaults 清单，库装配入口归入 `definitions/patterns/__init__.py`。
- 删除 `Signature.layout` 旧兼容别名及未使用的导入。
- `LaneProofKind/LaneProof` 通用模型归入 `framework/model/lane_proof.py`；具体指令绑定仍位于 `definitions/constraints/lane_proof.py`。更新所有消费者和构建依赖，保持证明语义不变。

- 原生工具按既定职责归位：ODS 导出工具和 TD 输入移入 `framework/ods/`，类型检查工具移入 `framework/validation/`。根目录保留公共 API、driver 和 CMake；不新增组件，构建依赖保持不变。
