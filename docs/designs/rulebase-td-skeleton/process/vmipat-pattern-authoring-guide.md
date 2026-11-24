<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# VMIPAT pattern 编写手册

全量迁移的任务分配、严格接管验收与旧实现删除顺序以
[VMIPAT 全量迁移执行计划](vmipat-full-migration-plan.md) 为准。
下文的历史试点不再定义任务完成边界；执行单位为完整家族与全部合法签名。

## Mask 物理位置：使用共享合同

`arity_contract.py` 的 `mask_carrier`、`physical_parts_mask` 和 `mask_windows`
共同定义物理类型、分片数和逻辑点位。不要在 pattern 中再次假设
`physicalBits = granularityBits * lane_stride`：物理 mask 只有 b8/b16/b32。
例如 b32、stride4 的 carrier 是 b32，每个 carrier 放 16 个有效逻辑点，
位于物理位置 0、4、…、60；N64 因此展开为四个 carrier。
这不是新 op 字段，N/T/layout 仍唯一决定展开结果。

逐点 `pand/por/pxor/pnot` 可使用 PAT_ALL；无效点结果无需清零。
但 reduction、计数和访存必须显式排除无效点。`ExactMaskedRead` 校验实际
点位集合及 root-mask 依赖；跨过空洞的连续前缀不能证明读取安全。
使用 `mask_windows` 编排图后，测试应通过独立的数据字节坐标计算核对，
不能把同一 helper 的结果当作独立 oracle。

新增或修改 mask 表示时，至少运行 `test_mask_carriers.py`、
`test_read_contract.py`、动态 create-mask 分支检查，以及真实
layout assignment → lowering 的 typed SSA/副作用比较。独立图验证通过
不代表已接通默认 pipeline；全量迁移计划分别记录这些门槛。

## 模块状态：显式 Rule 谓词，不按 root 特判

有些生成关系依赖整个 pipeline 的状态，而不是 IR 属性。当前唯一实现的状态是
`vmi_fastmath`：它记录在**最外层 module** 的 `pto.vmi_fastmath` 上，缺席表示
开启（历史默认）。一个 Rule 需要状态限定时，显式传
`state=(ModuleState("vmi_fastmath", True),)`，不要把条件写进 lowering 的
Python 分支，也不要在 C++ 里按 root 名判断。

状态谓词随 Rule 序列化到生成 catalog 的 `stateConditions` 字段，并由
`matchesVMIPATPattern` 在比较任何端口之前检查；布局 relation 查询、solver
计价、layout 校验和 lowering 共用同一个 matcher，所以它们看到同一状态。未知
状态名在两侧都 fail closed。状态约束不是根属性条件：不要把它塞进 `attrs=`；
也不要为某个 cast 在 C++ 增加特例。

状态限定候选必须是真实物理图，并照常由 `Graph.cost()` 计价；不要为了让候选
胜出把它标成不真实的 role。普通 cast 仍不得用 `vdintlv`/`vpack` 做布局搬移；
只有像 NaN-relaxed f32→bf16 这样**状态限定且结果本来就 dense**的快速路径，
才允许把 deinterleave 作为值构造的一部分，并在测试中明确区分两种语义。

## 给批量迁移作者的工作合同

这份手册可以交给 AI 按**独立 root/数据流家族**批量迁移。批量的是类型、N、
layout 和属性的有限笛卡尔积，不是凭 ODS 名称自动猜出 lowering。每个批次由
一名作者负责一个 `patterns/*.py` 文件或互不重叠的函数段；先列出可执行合同，
再写可读的物理数据流，最后逐格验证。当前注册数以
[`vmipat-root-status-snapshot.md`](vmipat-root-status-snapshot.md) 的实测快照为准，
本手册不复制会随迁移变化的数量。有图、默认启用和完整接管是不同状态；
无图 root 还要区分规范化入口与 OneToN 基础设施，不能直接按数量推算工作量。

### 先确定真正的迁移对象

1. 从 [`vmi-vpto-pattern-coverage.md`](vmi-vpto-pattern-coverage.md) 找到未覆盖的
   root/签名，再读 `include/PTO/IR/VMIOps.td`、对应 `lib/PTO/IR/VMI` verifier、
   `VMILayoutSupport*` 的合法布局和 `VMIToVPTO` 的旧发射。列出
   `(root, N, 元素类型, 属性, 每个端口 layout, 地址/对齐条件)`；没有证据的格子
   标为待查，不自行补出“合理”行为。
2. 跟踪 `VMILowerUnifiedToLegacy.cpp`。例如统一 `vcvt` 先变成具体 cast root；
   `vnot` 的 predicate-only 形式变成 `mask_not`，而 vreg 形式仍保留统一 op。
   应给实际进入 assignment→VPTO 的 root 写图，
   不给已被规范化掉的 root 复制一套 pattern。
3. 区分四个结果：**有图**、**默认发射可选**、**独立 layout relation 可选**、
   **端到端实际命中**。`DEFAULT_ROOTS` 只容纳整个 root 的可执行域都已证明的
   root；其他生成图通过 `DEFAULT_PATTERN_IDS` 进入默认发射；独立 relation 则
   另由 `DEFAULT_RELATION_ROOTS`、`DEFAULT_RELATION_PATTERN_IDS` 和 cast
   relation 集合控制。`VMILayoutPlanner.cpp::enumerateRelations` 只有图
   relation 命中时才从图给出候选，未命中时可能回退旧查询。不能只看
   `summary.json` 的图数就宣称替代了旧 layout 表。
4. 默认门控按**可执行家族**从注册派生。`memory_defaults.py` 对
   `memory_basic` 的实际 dry registration 声明 lowering、root、layout 形状、
   指针/identity-memref 端口形式、地址/读合同和存储类型，再解析出具体 ID；
   它不复制第二份 ID 字符串矩阵。不要把整个 memory root 直接放进
   `DEFAULT_ROOTS`：同一 root 仍可能有未进入声明的 lowering 家族（例如
   `aligned_load`、`masked_store`）、未证明的地址形式、scatter 替代图或其它
   未迁移签名。`tf32`/`!pto.f8E8M0` 的 `vlds`/`vsts` ABI 已由 CANN900
   emitter 映射为 `i32`/`i8`，不得再以 payload 缺失为由排除；是否进入默认
   仍按注册图谱逐家族取证。家族计数是门控的一部分，注册增长必须同步修改
   声明和测试。
5. 同一 root 的不同 lowering 模块要分别声明。`patterns/memory_deinterleaved.py`
   只注册 partial/stream 的 `deinterleaved = 2/4` 图，`memory_basic.py` 注册
   对齐 full D2/D4 与 x2 图；把整个 `pto.vmi.load`/`store` 放进 `DEFAULT_ROOTS`
   会越过两者仍保留的非默认形状。`memory_deinterleaved_defaults.py` 按
   pattern 前缀、dense split factor、物理分片数和 load/store 方向声明 18 个
   recipe 家族（1887 图），未匹配、重叠或计数漂移都直接失败。
   `group_load` 的 block-deinterleaved 合法域由 C++ 表
   `gb(2) -> bd(2)`、`gb(4) -> bd(4)` 加 `num_groups` 正整数因子决定：
   f32 的 `(2,128,8)`、`(2,256,16)`、`(4,256,8)` 三元组必须全部注册。只按
   `factor` 枚举会漏掉 `(2,256,16)`，因为同一个 factor 的 group 行数由
   `count / num_groups` 决定；新增行必须同时覆盖 aligned `vsldb` 图和
   unaligned 逐元素 BRC/vsel 图。

### 一批的交付清单

| 交付物 | 作者必须写出的证据 |
|---|---|
| 合同矩阵 | ODS、verifier、布局支持、旧发射四个锚点；列出接受、拒绝、待查的具体签名 |
| 图源码 | `@pattern` 函数内显式连接物理 SSA；有限维度用循环展开，语义不同的图并列写，不能把 per-root C++ 特判搬到 Python 分派中 |
| 生成对账 | 规则 ID 唯一，物理 arity、所有端口类型、属性、role/cost、图节点和新增条目数均与预期一致 |
| 默认与 relation 门控 | 逐个列出新增 ID；确认默认发射和独立 layout relation 是否各自启用，保留未覆盖签名的既有行为 |
| 端到端测试 | 同一输入先做 `-vmi-layout-assignment`，再做 `-vmi-layout-assignment -vmi-to-vpto`；断言选出的 layout、物理 op 顺序/数据流、结果分片或访存地址，且无意外 VMI 残留 |
| 差异检查 | 对旧可执行签名比较规范化 VPTO IR；不同输出必须解释语义和成本差异。非法/域外输入仍应保持原有拒绝或回退 |
| 覆盖记录 | 更新覆盖表的精确签名数、通过数、未迁移边界和真实命令/输出 |

新建 `patterns/<family>.py` 时，集成者还要在 `vmipat_gen.py` 导入并调用
`<family>.register(...)`，并把文件加入 `lib/PTO/IR/CMakeLists.txt` 的
`_ptoas_vmipat_sources`，否则本地直接运行脚本和 Ninja 增量构建可能使用
不同输入。由已有家族模块调用子模块注册也可以，但子模块同样必须加入构建依赖。
已有模块只扩展 `register` 和对应 case，优先保留一条图的显式
数据流；所有新增源码、脚本和 `.pto` 测试都使用相邻文件的 PR386 OAT.3 头。

`@pattern` 函数必须能直接读出关键数据流：取哪个 part/lane、如何计算地址、
发射哪些 op、结果交给谁。不要让函数只剩 `Emitter(...).write(...)` 或
`emit_whole_graph(...)`。纯坐标映射、签名枚举和小型常量缓存可以共享；
它们不能把整条 lowering 隐藏在另一层。允许函数稍长，以保持 SSA 连接可见。

同一个完整匹配签名可以有多个实现，例如直接存储和逐元素精确存储。
各实现使用不同 pattern ID，分别生成图和成本，由 solver 记录所选 ID，
lowering 再核对实际端口。目录只禁止重复 ID，不按签名或注册顺序丢弃候选。
只用于单实现家族审计的 `validate_unique_signatures` 不应当作整个目录的限制。

只允许在合同矩阵已经确认的范围内将图加入默认门控；部分签名优先按 ID 门控，
完整核验后才考虑按 root 门控。完整 root 级覆盖与旧
fallback 删除是独立审计：还需证明该 root 的所有合法签名、控制流、属性和
边界，不能因为单批测试通过就删除 C++。若旧路径本身失败，应记录失败点，
以现有 ODS/物理 op 合同和可执行测试确认新图；不要把失败的旧 IR 当作 oracle。

### 可以并行的批次与冲突边界

| 批次 | 例子 | 可并行范围 | 特别验收 |
|---|---|---|---|
| 同构逐分片 | 尚未覆盖的普通逐元素、mask、简单构造 root | 每个 root 单独文件或独立函数段 | 同位置端口 arity、显式 mask、`pmode` |
| 重排与多结果 | `vintlv/vdintlv`、`pack/unpack` 等实际未规范化的 root | 每个数据流家族 | 输出顺序、跨 chunk 连接、layout 转换成本 |
| 访存 | `load/store`、group、masked/stride 等 | 按地址/对齐合同分批；同一 root 的候选不能由两个作者同时改 | 内存空间、边界、偏移单位、对齐分支、读写次数 |
| 融合与复杂算子 | reduce、histogram、scatter 等 | 先由负责人做一条代表图并冻结接口，之后展开同形矩阵 | 旧发射多步语义、物理 op 合法性、成本分类 |

不建议把所有剩余 root 一次性交给 AI：共享的 `vmipat_gen.py` 默认/关系 ID
集合、同 root 的签名去重，以及 `VMILayoutPlanner` 旧关系回退都会产生合并冲突
或假阳性。先按表格完成一批 2–3 个互不重叠的 root，由负责人审查合同与
端到端证据，再扩大并行数。作者交付时附上确切的已覆盖签名集合；总图数只是
构建产物规模。

前一轮手册试点选择 `vadds/vmuls` 两个 scalar 算术 root 的代表签名，再扩展同构类型和
layout；迁移前覆盖表中二者均无图，且统一层明确让其保留到 VPTO lowering
（`VMILowerUnifiedToLegacy.cpp` 顶部 Category D）。`VMIOps.td` 的
`VMI_VecScalarOp` 给出 `src/scalar/mask -> result`，
`VMIArith.cpp::VMIAddSOp::verify/VMIMulSOp::verify` 给出不同类型域，
`VMIToVPTOPatternInternals4.cpp::VMIVecScalarLowering` 展示同位置分片对应
一条物理 op，`test/lit/vmi_new/vmi_to_vpto_vector_scalar_ops.pto`
已有 f32、N=256 的端到端旧路径见证。下方试点只接通 `vadds` 的 10 个
连续布局签名；`vmuls` 仍待独立实现，不代表承诺全域接管。`vmaxs/vmins` 可在
首批的标量端口、mask 和属性合同确认后另开一批。访存和跨分片重排另选批次，
不要把不同数据流塞进同一套笛卡尔积。

当前迁移批次已回到 `group_store`。批量展开以物理数据流相同为边界：
连续布局的 full chunk 按 group/chunk 发 `vsts`；D2 full chunk 按
`part_index=group*chunks_per_group+chunk` 将低半区和高半区分片配对，
发 `vstsx2 INTLV`。这些是并列图族，各自在合法元素类型、N、组数上
展开，不为每个签名手写一段 lowering。D2 新增 17 图，生成器实测
`VMIPAT_OK rules=46682 ops=703`；17 格 assignment→VPTO 矩阵产生
25 条 `vstsx2`、无 VMI 残留，旧规则 shadow trace 为 0。
`vadds/vmuls` 是前一轮手册试点，不是当前批量迁移的优先目标。
下一批继续审计 `group_store` 的 one-block、其余多分片布局及 packed-byte
未知地址路径；签名域不同或地址证明不同的图需先分别核实合同。

首批试读发现的关键区别：`vadds` verifier 接受 8/16/32 位整数及
f16/bf16/f32；`vmuls` verifier 只接受 16/32 位整数及 f16/f32
（`VMIArith.cpp`）。ODS 签名相同不等于合法类型域相同；作者必须分别核验
`VMILayoutSupportRelationQueries.inc::getSameLayoutRelationSupport`、物理 VPTO
verifier 及 mask carrier，再决定可展开的 N/layout。当前覆盖表这两行的
独立 layout row 原均为“待查”，故先提交代表签名及 relation 证据。

### 首批试点对账：`vadds` 的连续布局

`patterns/vector_scalar_add.py` 只展开 f16/i16 的 `N=128/256` 与
f32/i32 的 `N=64/128/256`，共 10 条。每条 `src[i]`、单个 scalar、
`mask[i]` 接到一条 `pto.vadds`，结果顺序等于分片顺序。生成摘要实测
`VMIPAT_OK rules=46665 ops=703`（迁移前 46655）；f32、N=256 的
`sourceGroups` 为 4 个 `!pto.vreg<64xf32>`、1 个 `f32`、4 个
`!pto.mask<b32>`，`resultParts` 为 4 个 `!pto.vreg<64xf32>`，成本为
`instructionTotal=4, semantic=4`。10 个 ID 分别列入默认发射和独立
relation 门控；无图的其他签名仍经旧路径查询。`vmi_vmipat_vadds_pilot.pto`
在带显式布局的四个代表输入上运行 assignment→VPTO，lit 为 1 PASS，
验证物理 `vadds` 的类型、条数和无残留 VMI。完整合法布局域与其余类型待查。

每批先提交一张简短矩阵，便于 AI 作者和集成者对同一批的边界达成一致：

| root | 类型 / N / 属性 | 输入→输出 layout | 物理图与 arity 证据 | 判定 |
|---|---|---|---|---|
| `pto.vmi.<root>` | 精确有限集合 | 每个端口各写一个 layout | ODS、verifier、旧 lowering、布局支持的锚点 | 接受 / 拒绝 / 待查 |

只把“接受”行交给生成器展开；“待查”行保留在批次报告，不能被默认门控
包含。以生成前后的 `summary.json` 按 `(op, sources, results, attrs,
operandConditions)` 对账。生成器的 `validate_unique_signatures` 会按具体
签名拒绝重复图，并把缺省 `pmode` 与 `pmode="zero"` 视作同一签名；
pattern ID 只用于定位和门控，不作为签名唯一性的替代。

### 可直接交给 AI 的任务文本

> 只迁移指定 root 的指定签名矩阵。先读取本手册、覆盖表、ODS、verifier、
> layout support 和旧 lowering，输出接受/拒绝/待查矩阵及锚点。用现有
> `@pattern`、`VReg/Mask/Scalar` 和 ODS `pto.*` 节点写一条可读物理数据流，
> 对有限 `N/T/layout/attrs` 批量展开；在并列 case 行显式绑定物理 op，不通过
> root 字符串反射选择物理 op。
> 检查 ID 唯一、arity、cost role、默认发射与独立 relation 两个门控。提供
> assignment→VPTO 的合法/非法用例、旧路径对账和生成摘要差异。只更新自己
> 负责的 pattern 文件与测试；共享的 `vmipat_gen.py`、覆盖表由集成者合并。
> 任何缺证据签名列为待查，不打开默认门控，也不删除旧 C++ fallback。

集成者统一检查重复签名、ID 和 relation；构建并运行全部新用例与相邻回归后，
再提交共享门控及覆盖记录。这样 AI 可以批量做同形展开，复杂合同仍由证据和
评审决定。

### 集成者的最短验收命令

在本工作树运行；`BUILD` 是工作树外既有的 `.work/build-recon`，产物只写入
构建树。`--summary` 必须显式指定，不能读取可能过期的旧摘要。

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -B tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/author-audit-arity.inc" \
  --output "$BUILD/vmipat-scratch/author-audit-patterns.inc" \
  --summary "$BUILD/vmipat-scratch/author-audit-summary.json"
ninja -C "$BUILD" -j 8 pto-test-opt
cmp "$BUILD/vmipat/VMIPATPatterns.gen.inc" \
  "$BUILD/vmipat-scratch/author-audit-patterns.inc"
cmp "$BUILD/vmipat/VMIPhysicalArity.gen.inc" \
  "$BUILD/vmipat-scratch/author-audit-arity.inc"
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit \
  -s -j 8 "$BUILD/test/lit/vmi_new/<new-test>.pto"
git diff --check
python3 .agents/skills/enforce-ptoas-code-compliance/scripts/check_changed_code.py \
  --repo . --base HEAD
```

`cmp` 只证明手工生成与构建生成一致；新增用例的 `llvm-lit` 必须检查布局分配、VPTO
物理图和非法边界。对一批声明的所有有限签名，再用临时输入矩阵逐格跑
assignment→lowering；计数 `func.func`/物理 op/残留 VMI 只能证明命中，
访存地址和跨 chunk 对应关系仍要由聚焦 FileCheck 断言。

## 一条 pattern 要写什么

在 `tools/vmipat-gen/patterns/` 中，作者分别写 **合法组合** 和 **物理数据流**。
合法组合列出 VMI root、元素类型、layout、元素个数 `N`、是否有显式 mask；
数据流函数接收已按 `N/T/layout` 展开的物理 SSA value 组，返回结果组。
`vmipat_gen.py` 将有限组合逐项实例化，同时生成 layout/cost/lowering catalog；
`arity_contract.py` 决定每组的物理分片数量。生成器从 ODS JSON 校验 op 名、
operand、result 和 attribute 签名，所以 pattern 不重复声明 PTO op 接口。

`@pattern(root, N=...)` 默认用函数名作 ID 前缀，并自动追加属性条件和具体 `N`。
循环中反复定义同名函数时，可以在 decorator 上写 `name=`，例如：

```python
@pattern(root, N=counts, name=f"{target}_{element}")
def lower(source: logical) -> logical:
    ...
```

这会生成 `vneg_f16_128` 之类的稳定 ID；前缀须区分同一 root 下不同的类型、
layout 或数据流。`name=` 只决定 ID，不改变约束或 lowering。不要修改函数的
`__name__`，也不要使用随机名；重复 ID 会使生成器报错。
所有 `patterns/` 模块都把 `@pattern(...)` 放在数据流函数定义处。循环展开
pattern 时，先用局部注册函数固定本次的 op、selector 等值，再在该函数内定义
带装饰器的数据流函数；不要让 lowering 在生成器执行时读取已变化的循环变量。

### 显式 variadic 端口声明

当合法 arity 很大但端口数据流同构时，不要让 Python 函数签名成为隐藏上界，也
不要伪造 `__signature__`。`@pattern(..., sources=..., results=...)` 可以直接
声明逻辑端口序列：

```python
# channels 取 2 或 4；channel 是 contiguous，result 是对应的 D2/D4。
@pattern("pto.vmi.channel_merge", N=(count,),
         sources=(channel,) * channels, results=result)
def forward(*channel_parts):
    return tuple(part for channel in channel_parts for part in channel)
```

`sources`/`results` 接受单个 spec，或按端口顺序给出的 spec 序列；此时函数的位置
参数只负责接收物理 part group（`*parts` 或每源一个位置参数均可），不再参与签名
推导。空序列 `sources=()` / `results=()` 分别表示没有输入或没有输出。
属性仍用同名关键字参数绑定；显式 `sources` 不能与操作数注解并用，显式
`results` 不能与返回注解并用。注册时检查实际位置参数与属性关键字能否绑定。`N`、固定
count、layout 合法域仍由框架统一校验，`Rule`、matcher、layout relation、cost 和
lowering 仍由生成器统一产生。不要在 pattern 中按 C 写 C++、执行字符串定义函数，
或添加 root-specific emitter。

框架支持 variadic 端口不代表每个 root 都支持任意端口数。当前 channel split/merge
与主线的可执行域一致：只支持 2/4 channels；D2/D4 直接透传，contiguous 形态
要求每个 channel 填满完整物理寄存器。contiguous 图中的交错节点标为
`interleave`/`deinterleave`，与等价的布局转换同类计价；不能标成免费 `semantic`。

以 `binary.py` 为例，vadd 的作者声明只有五类组合。case 表紧挨着
`_register_vadd_unmasked` 和 `_register_vadd_masked`；两条递推与 unary 一样，
在函数定义处使用 `@pattern(...)` 注册，输入和结果类型写在函数签名中：

```python
VADD_COMMON_CASES = ((ALL_TYPES, COMMON_LAYOUTS, True),)
VADD_LANE_CASES = (
    ((("i8", 8), ("si8", 8), ("ui8", 8)), LANE_LAYOUTS, True),
    ((("f16", 16),), (("contiguous, lane_stride = 2", LEGAL_COUNTS),), True),
    ((("f16", 16),), (("contiguous, lane_stride = 4", LEGAL_COUNTS),), False),
    ((("f32", 32),), LANE_LAYOUTS, False),
)
```

`True/False` 只表示该组是否生成显式 mask 版本。它不是 lowering 选择规则。
同文件中相邻的 `_register_vadd_unmasked` 与 `_register_vadd_masked` 函数才是两条
物理数据流：前者每个分片构造 `pset_b*` 后执行 `pto.vadd`；后者使用对应的 mask
分片，需要时 `pbitcast`，再执行物理 op。`return tuple(results)` 明确给出
所有物理结果。`role="semantic"`、`role="predicateSetup"` 直接决定 catalog 的
多维 cost；`vbitcast/pbitcast` 使用 `role="view"`，保留 SSA 图节点但不增加
指令成本。`costRoles` 仍与图节点逐项对应，`instructionTotal` 只数实际指令。

Solver 统一比较图的物理工作量：`instructionTotal` 加尚未迁完的旧 relation
固有重排次数；随后比较重排次数、内存动作等已有维度。相同布局可以有不同
实现，不能只按重排次数排序而忽略语义指令和访存。view 与 scalar 仍按上述
口径不计数。新排序已接入源码，原生回归验收中；不按 pattern 名称给予优先级。

新增图节点时必须标注相应 role。不要以 pattern id 或布局名称推断数据流。

## 从 root 属性构造图中的常量

`attrs` 表示匹配条件。若 lowering 需要读取任意 dense 属性中的值，使用
`AttrElement`，不为每个值注册 pattern，也不在 C++ 中按 root 编写映射：

```python
value = pto.constant(value=AttrElement("value", logical_lane, "i32"),
                     result="i32", role="scalar")
```

这里读取 root 的 `value` 属性第 `logical_lane` 项。生成图保存类型正确的
占位值与绑定信息；通用 lowering 在克隆图前完成绑定，并检查属性、索引与类型。
整数可以零扩展到更宽载体；浮点转整数载体保留相同位宽的原始位，不做数值转换。
`DenseI64ArrayAttr` 也可用同一机制读取，例如 `AttrElement("indices", lane, "i64")`；
每项保留 64 位，较窄载体会被拒绝，需要在图中显式转换。
它不隐含 packing 或多个元素合并。常量的分片放置、mask 与组合仍须在 pattern
中显式编写。参见 `patterns/constants.py`。缺失属性或不合法绑定必须失败。

需要按 root 属性的语义选择 pattern 时，使用独立的 `attribute_conditions`，
不要把语义条件塞进 `attrs`，也不要用 `attributeConstraints` 的打印文本比较。
条件由 typed predicate 表达，例如：

```python
from vmipat_framework import DenseSplat

@pattern("pto.vmi.constant", N=(count,), name="constant_f32_c_splat",
         attribute_conditions={"value": DenseSplat()})
def lower() -> result:
    ...
```

`DenseSplat()` 只匹配真正的 `DenseElementsAttr::isSplat()`；属性缺失、非 dense
属性、以及元素数与结果相同但 payload 非 splat 的 dense 属性都不匹配。它与
`where` 的操作数条件、`attributeConstraints` 的精确文本相等是三个独立机制。
生成器把它写入 descriptor 的独立字段，C++ 端由通用
`matchesVMIPATAttributeConditions` 解释 `name=predicate`，布局候选与 lowering
调用同一个 matcher，不允许按 root 名称写特例，也不允许未知谓词默认放行。

mask 常量使用三个互斥分支：`DenseBoolSplat(True)`、`DenseBoolSplat(False)`
和 `DenseNonSplat()`。前两者直接构造 predicate，不绑定标量或生成向量比较；
所有有效点位按 layout 映射，padding 和空洞保持 false。最后一项只接受 dense
且非 splat 的属性。三者共享布局查询和 lowering 的通用属性 matcher。

`patterns/constants.py` 的向量常量 splat specialization 用
`AttrElement("value", 0, "i<bits>")` 只绑定 splat 的第零个值，用全有效
`pset_b* PAT_ALL` 和每个物理结果一条 `vdup`（必要时加 `vbitcast` view）覆盖
所有有效 lane；padding lane 未定义，无需逐 lane `vsel`。通用逐元素 pattern
仍保留给非 splat payload，两个候选由图成本选择，splat 图在 N128 f32 D2
上只有两条语义 `vdup`，不得用 preferred/override 强制。符号/浮点原始位仍由
已有的整数载体和 `AttrElement` 绑定规则保留；`tf32` 与非 builtin string splat
仍因存储合同未批准而留在 blocked 集合，不注册 splat specialization。
常量通过共享的 `patterns.broadcast.layouts_with_compact_groups` 同时枚举
`num_groups = C` 的无 slots 历史别名，通用与 splat 两个候选都会覆盖这些
layout；该枚举器是 opt-in 的共享 helper，其他家族在自己的 masked/placement
合同完成前不会被动扩域。

## 访存 root 与标量输入

标量 operand 可用有限类型域，例如 `Scalar[("index", "i32", "i64")]`。
注册器展开具体签名，lowering 通过输入的 `Value.type` 获取实际类型；固定
`Scalar["index"]` 的长度或控制端口不随之改变。多个类型域独立做笛卡尔积。
地址常量、加法和乘法必须与 offset 同型，stride 转换必须保留符号语义；
参见 `memory_basic.py` 的 `add_element_offset` / `cast_element_offset`。
类型域的首项沿用原 pattern 名，其余由框架补唯一类型后缀；无需手写 ID。
当前结果端口要求具体类型，不能直接声明一个待绑定的类型域。


`group_slot_load.py` 展示了非向量输入的写法：`Scalar["index"]` 和
`Scalar["!pto.ptr<f32, ub>"]` 各对应一个物理 SSA value，不占布局 port。
`attrs={"num_groups": groups}` 匹配整数属性；
`where={"source_group_stride": 1}` 匹配 ODS 具名操作数上的整型常量，
`where={"source_group_stride": "positive"}` 匹配正的整型常量。
`where={"row_stride": "positive_if_constant"}` 接受动态 SSA；若能直接识别为
整型常量则要求大于零。它不证明运行时值为正，只用于合同本来就允许动态值、
但拒绝非正常量的操作。slots=1 group_store 使用此条件，地址仍由图中的
`muli`/`addi` 显式计算。
ODS 校验会拒绝不存在的操作数或属性。合法内存域仍由 VMI verifier 与
layout support gate 验证；新增 pattern 时需核对二者，不能只凭类型宽度放行。

`from vmipat_framework import AllActiveMask` 后可用
`where={"mask": AllActiveMask(), "source,offset": ReadEnvelope(32, 8)}`，
其中 `AllActiveMask()` 只接受一个逻辑 mask 操作数，要求全部逻辑 lane 可证明为真。
证明来源限于全真的 `constant_mask`，或常量 `active_lanes >= N` 的 `create_mask`；
可穿过最多 32 层保持逻辑 lane 数的合法 `ensure_mask_layout` / `ensure_mask_granularity`。
动态、含 false lane、来源未知或超过证明深度的 mask 不匹配。不同合法 layout 的全真
逻辑 mask 仍可满足此条件，但这不代表物理 padding 位为真，也不允许读取 padding 地址。
需要与全 active 分支互斥的 fallback 时，使用
`where={"mask": NotProvenAllActiveMask()}`（从 `vmipat_framework` 导入）。
它表示“无法证明全部逻辑 lane 为真”，包括动态/未知 mask，**不表示已证明有 false lane**。
两者使用同一个 native proof query，包括 assignment 传播的事实。比如 interleave：
全 active 分支直接返回重排结果，fallback 按 mask 选择结果或零；不要靠名字或 cost
让全 active 分支胜出，因为现有 cost model 不一定区分这些额外指令。

使用整块读取的候选仍须提供与实际读取范围一致的 `ReadEnvelope`，并在图中满足必要的
有效 lane 限制；全有效条件不会替代地址、读取范围或结果语义检查。

访存节点用 `role="memoryRead"` 或 `role="memoryWrite"`，生成 catalog 的
`memoryReads/memoryWrites` 和 `instructionTotal`；地址计算与常量节点用
`role="scalar"`，保留在 lowering 图中，但目前不计入物理指令成本。
`slots=1` 的八组加载因此计 8 次读，`slots=8` 的一条 `vsldb` 计 1 次读
加 1 次 `predicateSetup`。这里的成本口径是物理向量/访存动作，不覆盖标量
地址计算；若 solver 以后要区分地址计算，需在成本模型中明确新增维度。
`pto.vlds`、`pto.vsldb` 的 `updated_base` 是 ODS 可选结果，pattern 只声明
需要的主结果即可。

零结果的访存 root（例如 `group_store`）把返回注解写为 `-> ()`，函数末尾
`return ()`；图必须至少有一个 `role="memoryWrite"` 节点。框架生成返回
`void` 的物理 fragment，并从其中的写入节点计算成本。`group_store.py` 的
`slots=1` 规则按每组一条 `pto.vsts` 直接展示地址、mask 和 store；布局
关系仅对完整匹配的显式 layout 签名启用，其他布局继续由既有查询处理。
`slots=8` 的整包写入还需要静态地址证明：
`where={"row_stride": 1, "destination,offset": "aligned32"}` 在匹配时对
ODS 的目的指针和元素偏移调用同一地址分析，选择直接 `vsts` 图；
`not_aligned32` 与它互斥，覆盖明确未对齐和无法证明对齐的地址，选择
`init_align -> vstus -> vstas` 流式图。图中显式写出地址、对齐状态、
写入和结束节点。`init_align` 用 `memorySetup` 计一次实际指令，
`vstus` 与 `vstas` 各用 `memoryWrite` 计一次写入动作。
无 SSA 结果的状态设置（例如 `pto.sprclr(spr="AR", role="memorySetup")`）
也保留在图中，计入 setup 而非写入成本；有结果但无人使用的 setup 仍报死节点错误。
成对地址条件支持 aligned2/4/32/64/128 及对应的 not_aligned 条件。
例如 `("aligned4", "not_aligned32")` 要求地址已证明 4 字节对齐，且未证明
32 字节对齐。后者单独使用包含未知对齐地址，不能替代前者的自然对齐保证。
数字是字节数，偏移仍按指针元素计数；not_aligned 包含无法证明对齐的地址。
必须按实际 distribution 合同选择：当前 NORM/DINTLV、PK/UNPK、PK4/UNPK4
均要求 32B（VPTOMemoryDistContract::getRequiredAlignmentBytes 对后两类封顶 32B）。
128B/64B 是后两类的完整访问范围，不是地址对齐。stream 使用相同字节数的反条件。
对齐不能证明读取范围安全：尾部 UNPK 仍读取完整包，必须另有边界证明。
PK_B64 的 b32 predicate 每个逻辑输出占两个位；组数 G 对应 PAT_VL(2*G)。

读取图可以显式声明物理访问范围：
`where={"source,offset": ("aligned32", ReadEnvelope(128, 8))}` 表示
32B 对齐、物理读取 128B、语义输入只有 8B。相同 operand 对的 tuple 是条件并列，
不会隐藏图中的地址递推。`ReadEnvelope(P, L, 32)` 另外计入流式读取的 32B
前缀及尾部取整。P/L 都由 Python pattern 的类型和展开数推导。
布局枚举保留此条件；被选中图的 lowering 根据 load-safety 策略处理证明结果。
证明区分 Proven、Unknown、Disproven，使用静态 identity memref 的范围和
常量或有限循环 offset；未知指针、无法追溯的 view 以及算术溢出不能当作证明成功。
对齐与读边界是两个独立条件，不能用前者代替后者。

若主线的某条物理路线只允许特定读安全策略，可从 `vmipat_framework` 导入
`LoadPolicy`，在同一地址条件中加入 `LoadPolicy("non_error")`（policy/warn）
或 `LoadPolicy("error")`。例如短向量的完整寄存器读取声明
`where={"source,offset": ("aligned32", ReadEnvelope(256, 128), LoadPolicy("non_error"))}`。
布局分配与 lowering 均使用各自的同名 load-safety 选项检查此条件；直接调用两个
pass 时必须传入相同选项。这个条件只限制路线可用性，不改变成本或读取边界证明。
精确范围的备用路线仍可保留，以处理静态范围不足以容纳完整寄存器读取的情况。

索引读取使用另一种合同，图中的地址和 mask 仍然显式编写：

```python
@pattern("pto.vmi.gather", N=(count,),
         where={"source,indices,mask": ExactMaskedRead()})
```

`ExactMaskedRead` 证明物理读取不会访问 padding lane 或夹带额外读取，
不证明运行时索引一定在分配范围内，也不证明图的地址与 root 语义相同；
后者必须由独立的地址/内存访问 oracle 验证。不要为动态索引虚构固定字节范围。
root 本身的 ODS 副作用合同也必须完整。寄存器数据重排这类确实无副作用、
可推测执行的 op 应声明 `[Pure]`；访存 root 应实现真实的
`MemoryEffectOpInterface`，不能为了通过检查标为 Pure。MLIR 对没有效果接口的
op 会保守处理，**缺少声明不表示无副作用**。通用 lowering 检查先用 root 的
效果接口区分纯计算、纯写和读取，再验证匹配图的读取合同；物理图存在且签名
匹配，也可能因为 root 合同缺失而被拒绝。例：`channel_split/channel_merge`
补齐 `[Pure]` 后才能通过这条路径，不需要为它们添加 C++ 特例。
对应实现见 `VMIToVPTOPatternInternals8.cpp::verifySupportedVMIToVPTOOp`。

生成器从 ODS 的 Pure/NoMemoryEffect 检查非读取节点，成本 `role` 不能充当
内存效果证明。当前仅支持逐 lane 读取的 `vgather2`/`vgather2_bc`；
完整分片可直接使用 root mask，尾分片须显式用 `plt_b*` 或
`pset_b* PAT_VL` 与 root mask 求交。
`pand` 的执行谓词必须是同类型 PAT_ALL，不能把 root mask 只接在第三个 operand。
生成器检查前缀长度、每个 mask 分片及隐藏读取；连续 mask（包括 lane_stride
被物理 granularity 吸收的情况）仍使用普通前缀。稀疏 lane 位置（例如
`lane_stride=2/4`）必须把位置格子写进 mask：可由常量 `vci`/`vdup`/`vand`
和 `vcmps` 组成纯整数 lane 谓词，生成器会独立求值它的最大 lane 集合，
要求该集合不超出布局的稀疏有效位置。root mask 仍是必需项，partial 分片
还需要覆盖其 occupied 范围的 prefix；删除 root、去掉必要 prefix、放宽
位置谓词或使用运行时位置值都会被拒绝。不得为某个 root 名称写特例，也不得
用放大的 `ReadEnvelope` 代替。group/deinterleaved 的其它位置映射尚未扩展，
不能套用本机制或宣称这些合法布局已迁移。

逐行读取要逐行描述地址，不能用连续范围替代动态行步长：

```python
where={"source,offset,row_stride": tuple(
    ReadEnvelope(row_bytes, row_bytes, 32, stride_multiplier=group)
    for group in range(groups))}
```

每项对应 `offset + group * row_stride`，偏移和步长以源元素为单位；
范围长度仍以字节为单位。`stride_multiplier` 是非负 int64 编译期整数。
图中每行明确建立 `addptr → vldas → vldus`；行内继续传递 updated_base
和 updated_align，下一行重新建立状态。合同不替代这些 SSA 数据流。
证明用带溢出检查的范围乘加，允许已证明安全的负步长和零步长；
未知动态范围保持 Unknown，由选中图的 load-safety 策略处理。

短 slots8 packet 可以逐元素 BRC 后用显式 lane mask/vsel 合并。
`vsldb` 的 prefix predicate 不会缩短一个已启用的 32B 块；
`vstsx2 INTLV_*` 忽略 predicate，短 store 也不能靠 prefix mask 限制写入。


## 新增同形 binary root

1. 先查 `include/PTO/IR/VMIOps.td` 的 root 签名、`lib/PTO/IR/VMI/VMIArith.cpp`
   的 verifier，以及目标物理 op 的 ODS 签名。确定元素类型和属性边界。
2. 把类型域、layout 域和是否带显式 mask 写入该 root 自己的 case 表，例如
   `VSUB_COMMON_CASES`、`VSUB_LANE_MASKED_CASES`、
   `VSUB_LANE_UNMASKED_CASES`。不同 root 并列声明，不能从通用 root 表推导。
3. 给该 root 写一对相邻的 `_register_<root>_unmasked` 和
   `_register_<root>_masked` 函数，函数体直接调用对应的物理 op，例如
   `pto.vsub(left, right, predicate, ...)`。每个函数只负责一条数据流和 pattern
   元数据绑定，保持在 30 行以内；读者无需通过 `getattr(pto, root)` 或注册分派
   反推数据流。
4. 用 `_mask_counts` 检查数据和 mask 的物理 arity 相等。`b16` lane-stride 4
   与 `b32` lane-stride 2/4 当前没有可表达的物理 mask carrier，因此这些
   组合仅生成无显式 mask 版本。不要用 `zip` 的截断来掩盖数量不一致。
5. 运行生成器、比对 catalog，并用 `pto-test-opt` 测试 pattern 选择和完整
   VMI→VPTO lowering；非法类型或 layout 应保留既有 verifier/回退行为。

一个声明行可以展开为许多实例。`N` 目前只取
`1/2/4/8/64/128/256`；例如 vadd 的上述五类组合展开为 1151 条规则。
这些是构建产物，不需要在源码中手写 1151 条。

现有 binary 六个 root 的物理图相同，但源码保留六对直接递推式。
每个 root 的 case 表紧邻自己的 unmasked/masked 函数；`_rows` 只展开类型和
layout 轴。`register()` 按旧 catalog 的顺序直接注册：公共 root、vadd lane、
lane masked、lane unmasked。同一 row 的两条函数依次注册；调用顺序不选择
物理 op，也不隐藏数据流。

## 验证命令

以下命令从实际工作树运行，`BUILD` 指向已有构建目录：

```bash
BUILD=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon
python3 -S tools/vmipat-gen/vmipat_gen.py \
  --ods-json "$BUILD/vmipat/PTOOps.json" \
  --arity-output "$BUILD/vmipat-scratch/arity.inc" \
  --output "$BUILD/vmipat-scratch/patterns.inc" \
  --summary "$BUILD/vmipat-scratch/summary.json"
cmake --build "$BUILD" --target pto-test-opt -j4
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/llvm-lit -sv \
  "$BUILD/test/lit/vmi_new/vmi_vmipat_binary_arithmetic_trial.pto" \
  "$BUILD/test/lit/vmi_new/vmi_vmipat_binary_mask.pto" \
  "$BUILD/test/lit/vmi_new/vmi_vmipat_extended_binary_trial.pto"
```

比较既有实现时，将改动前后的 `summary.json`、`VMIPhysicalArity.gen.inc`、
`VMIPATPatterns.gen.inc` 逐字比较；这会同时检查规则顺序、pattern id、图、
cost 和类型展开。相关用例还要确认 root 被选中、lowering 输出不含 `pto.vmi.*`。
`summary.json` 由显式 `--summary` 命令生成；构建目录中同名旧文件可能过期。
改变 view 的成本标注时，预期只有含 view 的规则的 `roles` 与 `cost` 变化；
op、类型、属性、pattern ID、生成顺序、物理图与 arity 均应保持一致。

## 一元 root 的写法

一元 root 在 `register` 中逐行并列写出 root、对应物理 op 和合法元素类型：

```python
cases = (
    ("pto.vmi.vneg", "vneg", pto.vneg,
     ("i8", "si8", "ui8", "i16", "si16", "ui16", "i32", "si32",
      "ui32", "f16", "f32")),
    ("pto.vmi.vrelu", "vrelu", pto.vrelu, ("si32", "f16", "f32")),
)
```

`COMPLETE_COUNTS` 把元素位宽映射到可执行的完整 chunk；例如 8 bit 只列
`N=256`，16 bit 列 `128/256`，32 bit 列 `64/128/256`。每行的 `pto.<op>`
直接绑定给物理递推，避免通过 root 名称反射选择 op。公共无 mask 递推是
`for part -> pset_b* -> physical(part, predicate)`；有 mask 递推是
`for (part, part_mask) -> [必要时 pbitcast] -> physical(part, part_mask)`。
新增同形 root 时增加一行绑定即可；只有物理图不同才另写并列递推，不能把差异
藏进按 root 或类型继续分派的条件分支。

## 其他现有 pattern 的写法

`bitwise.py` 对每种 root/位宽写一个带 `@pattern` 的函数；函数体直接调用
`pto.vand/vor/vxor`，读者可从签名和函数体同时看到类型域及物理数据流。
`shift.py` 按 root、位宽和元素类型展开 masked/unmasked 两条并列递推，
直接绑定 `pto.vshl/vshr`。shift count 的 `vbitcast` 是物理签名所需的 view，
应标 `role="view"`；真实的 predicate setup 和 shift 仍分别标注成本。
`masks.py` 将 `mask_not/and/or/xor` 的数据流并列放在同一位宽作用域；
`carry.py` 对四条带双结果的指令也使用并列递推，结果按所有 vector part、
所有 carry part 的顺序返回。

`integer_narrowing.py` 按类型对给一条 `@pattern(..., N=counts)`，
`integer_extension.py` 按带字段名的 case 给一条 `@pattern(..., N=counts)`；
单条规则的多个 N 由 decorator 展开。生成器延迟执行函数体，所以循环中的
类型、selector 和物理 op 需由局部注册函数绑定，不能直接捕获变化的循环变量。
pattern ID 用于 solver 记录所选候选和 lowering 查找；名称必须唯一，但不参与启用审批。

## 生成规则与接管范围

正式注册是 layout、cost 和 lowering 的共同事实源。`register_rules()` 收集的
每条候选同时进入两个消费者；C++ 直接查询 catalog 的 root 索引。
不再维护 `DEFAULT_PATTERN_IDS` 或独立 relation 启用名单，也不使用家族数量锁。
新增 pattern 只需接入正式注册，并通过图校验和贯通测试；不需要另登记 ID。

不支持的类型、layout 组合不注册；运行时属性、operand、模块状态限制写在
pattern 匹配条件中。custom/tf32 constant 尚无获准的存储合同，因此不注册。
试验候选由测试单独注册，不混入生产 catalog。当前所有正式 root 都由生成
lowering 接管；找不到匹配签名应失败，不回退旧 C++ lowering。

catalog 使用 VMIPAT04 格式，不含独立准入表或 per-ID 白名单。root 归属由候选索引决定；
patternID 仍用于记录 solver 选中的具体实现。生成器与 reader 同步更新，旧格式必须重新生成。

匹配器仍检查端口类型、layout、属性、operand 与模块状态；pattern 没写属性
不代表任意属性都匹配。缺省 `pmode` 与 `pmode="zero"` 仍按 matcher 合同等价。
注册规模不证明全部合法域已覆盖，也不证明每条候选实际被 solver 选中。

改动 pattern 后，用同一份 ODS JSON 重跑摘要并检查四件事：

1. ODS 签名、VMI verifier、物理 VPTO op 合同是否都接受该类型与属性组合；
   ODS 声明本身不是完整可执行性证明。
2. 新 ID 是否唯一；改 `name=` 后更新引用具体候选名称的测试。
3. 新行的物理 arity、layout relation、cost 和 fragment 是否同时生成；`anyN()` 或
   layout family 名不能替代实际可执行的 `(类型, N, 属性, layout)` 签名。
4. 选择和 OneToN lowering 是否都通过 `pto-test-opt`，输出是否没有未预期的
   `pto.vmi.*`；只通过生成器 verifier 不足以证明 lowering 可用。

## 比较与选择的连续布局图

`compare_select.py` 的三组并列递推分别是 `cmpf`、`cmpi` 和 `select`。
`cmpf` 声明 f16/bf16/f32 和 12 个基础或 ordered 谓词；`cmpi` 声明
i/si/ui 8/16/32 和 10 个谓词；`select` 声明同一组 12 种数据类型。
三组包含 contiguous、deinterleaved=2/4、block_deinterleaved=2/4、lane_stride=2/4 和 `N=1/2/4/8/64/128/256`，mask 粒度等于元素宽度。
`@pattern(..., attrs={"predicate": predicate})` 固定每条比较规则的精确谓词；
ordered 浮点谓词映射为对应物理 `cmp_mode`。

比较图逐分片写 `pset_b* -> [整数关系比较需要时 vbitcast lhs/rhs] -> vcmp`；
`select` 将同位置的 mask、true、false 分片接给 `vsel`。整数 view 节点标为
`role="view"`，图中可见而成本不计数。历史上在启用默认门控之前，生成的
1,428/3,780/497 条规则与旧 C++ 完整物理 IR 逐字对账：`python3 /tmp/vmipat_compare_diff.py
$BUILD/tools/pto-test-opt/pto-test-opt` 输出 `CASES 1932 DEFAULT_SELECTED 1932 IR_MATCH 1932 FAILURES 0`；此前 contiguous 对账为 `CASES 966 MATCH 966 FAILURES 0`，lane_stride 对账为 `CASES 875 MATCH 875 FAILURES 0`。
当前三个 root 均由正式注册接管；布局候选、成本和发射直接消费完整生成签名。不要再维护
逐 ID 白名单，也不能借旧 same-layout relation 或旧 emitter 掩盖缺图。
当前生成域为 cmpf 2244、cmpi 6480、select 835 个签名，包含 groups1/2/4/8、
slots1/8 和数据/mask物理arity一致的stride组合。新增签名必须遵守相同合同。

VMI 逻辑 mask 的粒度与元素宽度一致；lane-stride 展开后物理 mask 可以更宽，
图用 `pbitcast` 显式连接。不能把逻辑类型与物理类型不同误判为非法。
`pred` 由 `-vmi-mask-granularity-assignment` 具体化，统一 op 先经
`-vmi-lower-unified-to-legacy`。新增端到端测试应包含这两步所需的规范化，
参考 `vmi_layout_assignment_mask_select_store.pto` 的严格 VMIPAT-only RUN。

删除三个 root 的旧 emitter 后，9559格默认 assignment→VPTO 矩阵及16项
compare/select lit通过。历史逐字对账只作迁移证据；新增图仍须测试真实流程。

### 有界且整除的常量输入

`where={"row_stride": ConstantRange(group_size, 65535 * group_size,
multiple_of=group_size)}` 要求原始 operand 可解析成整数常量，位于闭区间且
是 `group_size` 的整数倍；动态值不匹配。`ConstantRange` 来自
`vmipat_framework`，生成的通用 matcher 不识别具体 op 名称。
派生值的数据流写在 pattern 中，例如 `pto.divi` 与 `pto.index_cast`，
条件只决定可匹配范围，不隐式生成值或决定 lowering。

### Identity memref 端口

`IdentityMemRef["!pto.ptr<f32, ub>"]` 声明ranked identity memref输入，
允许任意shape，但元素和地址空间必须匹配。Python图收到单个物理pointer，
因此与pointer版本使用同一显式地址图。通用OneToN适配用已有
`materializeBufferPointer`生成castptr，不添加op名称分支。不匹配非identity
layout或unranked memref，避免忽略stride/offset元数据。生成表保留该端口
约束；它不意味着所有memref都可以当指针处理。


### 连续 memref 端口

`ContiguousMemRef["!pto.ptr<f32, ub>"]` 接受上述 identity 输入，以及
rank1、stride=1、静态 descriptor offset 的视图。pattern 看到的单个 pointer
指向视图首元素，显式访问 offset 相对于该首元素计算。通用适配先通过
castptr 取 aligned base，再加 descriptor offset；castptr 本身不改变语义。
非单位 stride 和动态 descriptor offset 不匹配，不能静默丢弃元数据。
subview 的结果 descriptor offset 已包含父视图位移；reinterpret_cast 的
结果 offset 则替换原 offset。适配器读取结果 descriptor，不能再叠加父 offset。

`aligned32` / `not_aligned32` 等对齐谓词接受上述静态连续视图，并按
首元素地址加访问 offset 判断。`not_aligned32` 表示“不保证32字节对齐”，
也包含地址来源未知的情况，不能将它理解为已经证明地址不对齐。
pattern 自身仍须声明 ContiguousMemRef 才能匹配这些视图；现有优化
store 候选的端口迁移与默认端到端验收尚未完成。

此端口只描述地址适配，不证明访问安全。仍需 ReadEnvelope 等读取合同；
静态连续视图按自身 extent 检查，不能用底层较大 allocation 掩盖越界。
现有 cost 排除 scalar/view 节点，地址适配的 constant/addptr 也不计入
向量 instructionTotal；若要衡量标量地址指令，应统一扩展成本维度。

### 没有向量输入的构造图

`patterns/broadcast.py` 的scalar图以 `Scalar[element]` 接收输入，结果
分片数由 `physical_arity(count, 2048 // bits, layout)` 计算。图显式
生成pset，再逐结果分片生成vdup；单lane向量版本显式指定LOWEST。
源布局和结果布局分别声明，不从pattern名称推断连接。

批量注册中的lowering在稍后生成阶段执行。闭包读取的element/bits/arity
必须绑定在每次注册调用的局部作用域中；直接捕获外层不断变化的循环变量
会让所有图使用最后一次迭代的值。类型注解是在函数定义时取值，不能保护
函数体中的闭包。生成器的物理结果合同检查会拒绝这种类型/数量错配。


### 常量与运行时输入的互斥图

`where={"active_lanes": "nonconstant"}` 匹配非整数常量输入；`where`
中的整数或`ConstantRange(minimum, maximum)`匹配整数常量。
范围端点允许int64负值；步长必须为正。matcher识别arith.constant和
pto.constant。create_mask用这两类互斥条件分别生成运行时算术图和
常量pset/plt图；不能让无条件通用图与常量图同时匹配同一签名。


### 零 operand 的图

`@pattern`允许无参数lowering函数；图可以直接创建物理常量并返回。
ODS仍校验源端口数，不能用空函数签名隐藏实际输入。无operand不等于
无属性：constant_mask的必填dense value仍必须建立属性合同；当前零
输入支持本身不会自动绑定它，生成器会拒绝缺少该属性的规则。


### 可选的常量范围检查

`ConstantRange(minimum, maximum, multiple_of=8, allow_dynamic=True)` 在操作数为
整数常量时检查闭区间和整除条件；动态 SSA 值仍可匹配。默认
`allow_dynamic=False`，要求操作数为常量。它不证明指针基址对齐或内存范围。
例如 group_load 的整块路径使用该约束保留旧 offset 合同：已知 offset 必须
为 8 个 f32 元素的倍数，未知 offset 放行；row_stride 则仍要求已知常量。


### iota 的顺序属性

`attrs={"order": ("ASC", "DESC")}` 可批量展开显式顺序候选；
不声明 `order` 的候选匹配该属性缺省的 root。二者由生成表分别记录，
matcher 检查实际字符串，重复签名检测也包含 `order`。缺省与显式 ASC
语义相同，但编写时分别声明，避免丢掉 DESC 或意外匹配任意顺序。

`group_iota` 等 root 的整数 `group` 属性使用 `attrs={"group": (2, 4, 8)}`
批量声明；生成表按整数精确匹配，并把该值纳入重复签名检查。它与
`num_groups` 是不同 ODS 属性，不通过名字转换或 root 专用逻辑解释。

整数 iota 的非零 chunk offset 也先在 scalar 上计算，再传给 VCI/ramp。
显式 `si*`/`ui*` 通过 MLIR 标准 `builtin.unrealized_conversion_cast` 桥接
到同位宽 signless integer；加减后恢复原类型，不增加向量 `vadds`。
`VMIPATEmissionOps.td` 只聚合 PTO 与 MLIR builtin 的原始 ODS，接口仍由
`ODSOps` 生成；这些桥接沿用主线类型转换的消除路径，不新增运行时映射。

浮点 iota 迁移必须保留主线的逐指令舍入顺序。普通连续/交错布局先调整
scalar chunk base，再发射浮点 ramp；lane-stride/group-slot 路径使用浮点
`vci(0)`、步长缩放和 `vadds`。浮点 `group_iota` 的子 VL 分组使用完整
浮点 ramp、组偏移和区间 `vsel`，相同 chunk 继续共享 SSA。
不能将这些步骤换成“整数逻辑索引 → vcvt → 加 base”并声称等价：例如
f32 base=16777216 的 D2 逻辑索引 3（从 0 计数），主线逐步舍入得到16777218，
一次加入完整索引得到16777220。测试同时检查主线的独立舍入公式与真实
assignment→lowering；理想实数公式不能替代既有浮点指令序列的兼容性合同。

## Memory 家族注册与验证

memory 家族的正式注册直接提供 layout 和 lowering。`memory_*defaults.py`
等历史分类 helper 目前只供测试核对家族范围，不再参与生产生成或启用。
新增 memory pattern 不需要扩展这些历史名单；应验证实际地址、mask 和读取安全条件。

批量注册 packed storage 时必须检查 memref 元素合法性：
`!pto.hif8x2` 与 `!pto.bf16x2` 不是合法 memref 元素类型，identity-memref
变体必须跳过。遗漏该检查会在函数边界产生非法 `memref<...x!pto.bf16x2>`；
生成图和物理 fragment 可能仍然通过，但 surface IR 无法解析。本次修正移除了
dense、full-x2 和 D2 三处遗漏，共 122 条非法注册。

默认测试必须断言 `pto.vmipat.selected` 的实际生成 ID。只证明默认 pipeline
返回 0 不能区分“命中生成图”和“回退旧路径”；memory wave checker 现已要求
每个 memory root 的 `DEFAULT_SELECTED` 计数非零，并保留 strict 计数用于
对照。残余家族的图/地址/mask/值 oracle 位于
`test/lit/vmi_new/Inputs/check_vmipat_memory_residual.py`；stride/masked
channel 家族继续由各自的永久 checker 覆盖。

## 每组实际端口布局唯一确定 lowering

对一个具体 op，属性、地址、掩码和读取安全条件都满足后，每组输入和输出布局只能匹配一条 pattern。
solver 比较不同布局组合的成本。同一组合有两个匹配时，编译报出两个 pattern 名称。
直接 lowering 已分配布局的 op 也遵守这条规则。

例如 `128xf32` 的 `contiguous → deinterleaved=2` 已有一条 `vdintlv` 实现。
只在缺少直接转换的签名上注册通用 gather。依赖运行时事实的两个实现应写出互斥的匹配条件。

### 唯一匹配检查的当前验证记录（2026-11-30）

检查位于布局关系枚举、直接 lowering 匹配及隐式布局转换查询中，不增加全局 pass。
`vmi_layout_assignment_load_conversion.pto` 已通过；通用 gather 不再覆盖已有直接转换。
全量 lit（`.scratch/unique-full.json`）为 2714 PASS、89 FAIL、1 UNSUPPORTED。
相比此次检查前的 2728 PASS、75 FAIL，有 16 个新增失败、2 个修复。
19 个失败用例明确报告歧义（其中 3 个原先也失败）：bf16 fastmath/普通窄化、
group slot load 的 block/通用读取、expand load 的 indexed/static 实现。
这些是尚需收紧匹配条件的现存重叠，不能通过修改 CHECK 或重新按成本选其中一条解决。
此次全量使用初版类型签名判重；改为实际端口布局后已重跑 load_conversion（通过）
和 fastmath_state_precedence（仍明确报歧义），尚未重新跑全量。

### BF16 普通窄化与 fastmath 的互斥域（2026-11-30）

同时存在高半部提取实现时，普通 scalar、paired 和 group slots=1 窄化的
Z/NOSAT 行要求 `ModuleState("vmi_fastmath", False)`；提取行要求 true。
其他 rounding/saturate 组合不限制 fastmath。只有普通实现的布局保留原匹配域。
此条件写在 Python pattern 注册中，两条 lowering 的指令图保持原样。

重建成功。12 个此前报告 bf16 歧义的 lit 重跑结果为 9 PASS、3 FAIL，
均不再报告 bf16 歧义；fastmath_state_precedence 的 strict/fast 两条 RUN
及 bf16_paired_candidate 的 fastmath + R/SAT 均通过。
剩余失败为 regular_cast_family（N=1 ensure_layout 检查）、
group_slot_bf16_cast、ptoas_cli_pipeline，尚需分别核对 CHECK 与实际 IR。
未修改这三条 CHECK。结果保存于 `.scratch/bf16-unique-after.json`。

### 按用途区分语义与布局搬运成本

保持 solver 原有目标：先比较收费计算与重排，再比较循环加权的访存（不含 setup）；不能用 instructionTotal
替代目标以掩盖漏计。每个节点的 role 描述它在当前图中的用途，不由 op 名推断。

- 为 store 提取物理 lane 的 vselr，以及专供它使用的索引 vdup：layoutRearrangement。
- group_load/group_slot_load 把独立读取的值拼成结果 carrier 的 vsel：merge。
- group-reduce 归约本身、部分结果合并以及 packet 组装使用 compute；普通 row reduction 保留 semantic。
- memory 图将 slots=1 数据或 mask 拼成连续 carrier，属于布局搬运；读写本身仍为 memoryRead/memoryWrite。
- group_broadcast 的逻辑复制、cast 的数值转换、用户 mask 的条件选择和地址计算，
  不能仅因使用 vdup/vsel/vintlv 就改成布局成本。例如 bf16 扩宽的零位插入属于数值表示转换。

验证应同时覆盖“应计的搬运”和“不应改价的语义计算”，并跑经过 layout assignment
的仓库 lit；不为恢复某条旧 FileCheck 强制候选或修改 solver 优先级。


### 主线成本角色合同（2026-11-22）

`semantic` 是不收费的语义基线，`compute` 是明确收费的额外计算。
逐 carrier 算术仅超出 contiguous carrier 数的部分使用 `carrier_compute_role` 标为
`compute`；native widening 与 group-reduce 按各自实际动作收费。
BF16 same-layout interleave、整数 group-slot unpack 使用 `rearrange`，它同时进入
主成本和 coupling 比较；零常量和 predicate setup 不收费。

C++ 对这些角色统一累计：主成本按 enclosing scf.for 次数加权，常量循环取实际次数，
空循环为 0，未知次数为 2，多层相乘并饱和。次级比较是同样加权的 memoryRead/Write，
不包含 memorySetup；随后比较 merge/interleave/deinterleave/rearrange。
`instructionTotal` 仅诊断，不能用作新的选择目标。此前移除的 preferencePenalty 不恢复。

### Grouped read 的内存输入边界

`pto.vmi.group_slot_load` 和 `pto.vmi.group_broadcast_load`（BRC/E2B）沿用主线的 pointer-only 合同，source 写为 `Scalar["!pto.ptr<T, ub>"]`。不要为这两个 root 自动注册 `IdentityMemRef` 或 `ContiguousMemRef` 的对应项；这会扩大主线可执行域。普通 load 或 expand_load 的支持条件另行核对，不能套用该结论。

### 仅用于已有 layout 的 lowering

`@pattern(..., assignment=False)` 保留该图用于直接 lowering，但不向 layout
分配器提供候选；默认值为 `True`。这不是成本或优先级，不能用于让某条图在同价时胜出。
例如 group reduction 的 dense fallback：主线在同一 source layout 已有原生表项时，
不向分配器提供 fallback，但允许已分配为该布局的 IR 直接 lowering。Python 家族展开
根据整个 source-layout 表项集合决定此标记，C++ planner 只读取生成字段，不判断具体 op。
