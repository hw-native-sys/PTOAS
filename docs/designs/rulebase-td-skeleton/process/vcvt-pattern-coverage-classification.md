<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# VMI vcvt pattern 迁移分类（2026-10-13）

本文只分类迁移工作和验证边界，不宣布 PDLL 已完整覆盖 vcvt。这里的
`pto.vmi.vcvt` 是逻辑 root；rewrite 中的 `pto.vcvt` 是物理指令。
旧 `extf/truncf/fptosi/...` 仍是当前 lowering 的入口，统一 root
按源/结果类型选择相同的转换方向
（`include/PTO/IR/VMIOps.td:1400-1440`、
`lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals7.cpp:808-826`）。

## 分类时的 PDLL 基线

以下先列 `c2df82302` 的 PDLL/布局影子表基线，再列本轮增量。
`lib/PTO/Transforms/VMIToVPTO/VMIParts4Trial.pdll:93-145` 只有两张
`extf` 固定图。`ExtF2` 接受 `128x{f16,bf16}` contiguous，生成一个
`pset_b16`、两个 EVEN/ODD `pto.vcvt`，输出 `128xf32` deinterleaved=2；
`ExtF4` 接受 `256x{f16,bf16}` contiguous，生成一个 `pset_b16`、四个
`pto.vcvt`，输出 `256xf32` deinterleaved=2。故基线是 **2 张图、4 个
extf 类型/layout 签名**；布局影子表另有 1 个 `channel_split` 签名，
总共 5 行，不应计为 vcvt 覆盖
（`docs/designs/rulebase-td-skeleton/process/pdll-root-layout-table.md:19-31`）。
`test/lit/vmi_new/vmi_to_vpto_extf.pto:50-75` 与
`vmi_to_vpto_extf_multichunk.pto:40-60` 核对了两张图的物理指令和次序。
试验开关是 `vmi-parts-trial=true`，默认转换仍另行注册
（`lib/PTO/Transforms/VMIToVPTO/VMIToVPTOPatternInternals9.cpp:81-89`）。
基线 PDLL **没有** `pto.vmi.vcvt` root，也没有其他元素类型或布局的
已验证 pattern。

`6604be331` 首批新增 `ExtF2_64` 和直接以统一 `pto.vmi.vcvt`
为 root 的 `CvtF2_64`。随后受控试验扩到 51 条 PDLL pattern，
生成 74 行精确签名：1 个 `channel_split`、6 个旧 `extf`、67 个
统一 `vcvt`。统一转换覆盖 f16/bf16→f32 的 `c→d(2)`、`ls(2)→c`、
`d(2)→d(4)`，以及 f32→f16/bf16 的 `c→ls(2)`、`d(2)→c`，
仅限下表与布局表文档列出的 N。另有三个 N64 FP8/HiF8→f32
精确签名试验；它们的默认 direct pass 残留统一 root，但 PDLL trial
成功，输出与 legacy 两 pass 完全相同。PDLL 的无返回值 `Rewrite` 保留
每个图的显式物理接线，各 pattern 只声明精确签名和选用的图。
`test/lit/vmi_new/vmi_to_vpto_extf_64_trial.pto` 和
`vmi_to_vpto_vcvt_64_trial.pto` 分别检查两个 root 的两种源类型：
`ninja -j16 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt`
退出 0；从 build tree 运行包含所有相关 trial 的聚焦 llvm-lit
14/14 通过；新增 FP8/HiF8 与布局表两项也单独 2/2 通过。
批量试验逐字比较默认与 trial 输出；N=1 的
`c→d(2)` 则分别断言旧 lowering 残留和新 trial 单结果图成功。
这些是固定图实例，不能外推到其他类型或布局。

## 判定一条候选的四道门

1. **逻辑语义**：先按 `VMICvtOp::verify()` 的方向、等长、rounding、
   saturate、pmode 和具体类型对判断；老 root 则用各自 verifier。
   ODS 的 `VMI_VRegTypeConstraint` 本身不是合法类型对清单
   （`include/PTO/IR/VMIOps.td:1434-1440`、
   `lib/PTO/IR/VMI/VMICvt.cpp:539-580`）。
2. **物理指令**：`pto.vcvt` 的类型对、mask granularity、`rnd/sat/part`
   与源/结果总 bit 数必须通过 verifier。宽度差 2 倍时 `part` 取
   EVEN/ODD，4 倍时取 P0..P3；某些同宽路径无 `part`
   （`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:156-175,360-464`）。
3. **布局候选**：`VMILayoutSupport::getCastLayoutFacts()` 先按源/结果
   storage bits、类型类和元素数匹配合法关系，再过滤不能计算内部重排
   cost 的候选（`lib/PTO/Transforms/VMI/VMILayoutSupportSolverQueries.inc:96-180`）。
   构建产物 `VMIRuleSolver.gen.inc` 标注 45 条 cast-legality *规则行*；
   它们含 `anyN()`，不是 45 个完整实例，也不能证明每条都有 PDLL 图。
   **已指定布局可通过验证**又是另一集合：BF16/F32 同布局、
   f32 `d(4)`→bf16 `c`、spine 复合布局有额外的局部验收路径，
   不应自动增加普通 allocator 的候选
   （`lib/PTO/Transforms/VMI/VMILayoutSupportBF16.cpp:18-21,88-108`、
   `lib/PTO/Transforms/VMI/VMILayoutSupportSpineTables.inc:15-25`）。
4. **物理 arity 与尾部**：`getVMIPhysicalArity()` 随元素数、元素 bit 数、
   split factor、block 和 lane stride 变化；相同宽度关系不保证相同
   输入/输出端口数（`lib/PTO/IR/VMI/VMI.cpp:122-152`）。必须按精确
   类型测量，且核对 padding 是否仍落在 padding 位置。现有 `parts1/2/4`
   只提供固定 1/2/4 输出，`pack` 校验目标 arity
   （`include/PTO/IR/VMIOps.td:722-749`、
   `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOMaskInternals.cpp:1569-1582`）。

## 静态图形态分组

下表是**待逐项筛选的图族**，不是已验证实例清单。布局缩写：
`c`=contiguous，`ls(k)`=lane_stride=k，`d(k)`=deinterleaved=k，
`gs`=group_slots；完整候选以生成的 cast-legality 表及查询结果为准
（`lib/PTO/Transforms/VMI/VMILayoutSupportCastTables.inc:34-40,93-109`）。

| 转换方向 / 宽度 | 当前 layout 规则族 | 物理图分类依据 | 状态 |
| --- | --- | --- | --- |
| 扩宽 8→16、16→32、8→32 | `c→d(2/4)`、`ls(2/4)→c/d(2)`、`d(2)→d(4)`；部分 `gs→gs` | `part` 选择、每个源 chunk 对应的结果数、pack 次序；`ls`/`gs` 可能需额外物理 op | 基线仅 16→32 `c→d(2)` 四例执行过 PDLL；8→16 浮点行不能作为当前可 lowering 实例 |
| 收窄 16→8、32→16、32→8 | `d(2/4)→c/d(2)`、`c→ls(2/4)`；部分 `gs→gs` | 是否合并多个源、是否需 mask/OR/pack；rounding/saturate 属于类型对合同 | 待抽取固定图并验证 |
| 特定同宽或同布局 | 浮点 16→16 `c→c`；BF16↔F32 的限定元素数 `c→c` 或短 `gs→gs` | 逐类型检查物理 `pto.vcvt` 合同；不可由宽度相等推断免重排 | 有普通候选与只验收预指定布局两种入口；PDLL 待验证 |
| 整数、浮点/整数互转 | 上述宽度族中还需按 signedness 和 `rnd/sat` 分流 | 物理 `pto.vcvt` 类型对及属性可能不同；按相同指令图形态合并可复用的签名 | 待逐类型对核验 |
| 尾部、小元素数、多 chunk | 由同一布局规则匹配后再过 arity/padding 门 | 固定端口数、尾部有效 lane、输出顺序均需单独验收 | 不能从 `anyN()` 或现有 128/256 测试外推 |

上述宽度/布局族来自构建产物
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/vmi-rule-tables/VMIRuleSolver.gen.inc:14-59`；
该文件由 TD rulebase 生成，不能直接编辑。它同时包含 BF16↔F32
的特殊 `N<64,128,256>()` 和 group-slot `N<2,4,8>()` 行，说明
元素数例外应保留在候选筛选中。用户指定的目标元素数集合为
`1/2/4/8/64/128/256`；内部 IR 仍允许一般正长度，不能把目标集合
误写为全局 verifier 限制（`include/PTO/IR/VMIOps.td:342`）。

## 覆盖行与可执行实例的反例

在此工作树执行（`vmi-oracle` 只查 cast layout facts）：

```bash
env LD_LIBRARY_PATH=/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/python/ptoas/mlir/_mlir_libs \
  tools/vmi-rulegen/oracle/bin/vmi-oracle \
  <(printf '%s' '{"schema":"vmi-oracle-request/1","queries":[{"id":1,"kind":"cast","srcElem":"f16","dstElem":"f32","srcCount":64,"dstCount":64,"srcLayout":"c()","dstLayout":"d(2)"},{"id":2,"kind":"cast","srcElem":"f8E4M3FN","dstElem":"f16","srcCount":64,"dstCount":64,"srcLayout":"c()","dstLayout":"d(2)"},{"id":3,"kind":"cast","srcElem":"i16","dstElem":"f32","srcCount":64,"dstCount":64,"srcLayout":"c()","dstLayout":"d(2)"}]}')
```

退出码 0，三项均 `admitted:true`，各返回 `c→d(2)`、`ls(2)→c`、
`d(2)→d(4)` 三个 facts。这**只证明布局查询按宽度放行**。
`f8E4M3FN→f16` 没有 VPTO `vcvt` 类型合同，现有 TD 也明示 8→16
浮点 `extf` 行只是 coverage/solver 记录
（`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:331-339`、
`lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td:83-90`）。
查询中的 `i16` 是 signless；统一 `vcvt` 要求 int→fp 源为显式 signed，
故该查询也不是可执行实例（`lib/PTO/IR/VMI/VMICvt.cpp:369-375`）。
`si16→f32` 则已通过统一 root 的**verifier-only** 正例
（`test/lit/vmi_new/vmi_conversion_contract_matrix.pto:11-26`），但旧
`sitofp` verifier 只接受 `si32→f32` 或 `si8→f16`
（`lib/PTO/IR/VMI/VMICvt.cpp:200-226`）；不能由 verifier 通过推出
当前 lowering 可用。oracle 的元素拼写接口没有 `si16` 项，以上
第三项也不能替代 signed 查询
（`tools/vmi-rulegen/oracle/vmi-oracle.cpp:168-183`）。

统一 root 的实际 pass 也暴露了两处交集缺口。将上述 `f16→f32 c→d(2)`
按 `N=1/2/4/8/64/128/256` 分别组成单函数 module，执行
`printf '%s\n' "$ir" | /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt - -vmi-lower-unified-to-legacy -vmi-to-vpto`：
退出码依次为 `1/0/0/0/0/0/0`，物理 `pto.vcvt` 数依次为
`0/2/2/2/2/2/4`。N=1 的失败是 `VMI-RESIDUAL-OP`，因此 `anyN()`
不是全元素数可执行承诺。`getVMIPhysicalArity()` 会按 layout factor
逐 part 求和；短向量未使用的 part 不产生物理寄存器
（`lib/PTO/IR/VMI/VMI.cpp:122-152`），所以 N=1 不能直接沿用
两物理结果的图，另做单结果图前还需验证有效 lane/padding。
另一个例子是 `f16→!pto.hif8` 带
`rounding="R", saturate="SAT"`：统一 VMI verifier 接受，但 N=128
`d(2)→c` 经同一 pass 链失败，物理 verifier 报
`'pto.vcvt' op rnd attr is not valid for this vcvt type pair`。物理合同只
允许该 pair 的 `A/H`（`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:211-212`），
统一 verifier 对一般 fp 窄化放行 `R/A/H/Z`
（`lib/PTO/IR/VMI/VMICvt.cpp:408-421`）。这两项应作为修正候选/诊断
的独立工作，不能用新增 PDLL 行掩盖。

普通 allocator 候选和预指定布局验收也不能混算：BF16/F32 同布局
有额外验收，但候选仍由 cast 表决定
（`lib/PTO/Transforms/VMI/VMILayoutSupportBF16.cpp:18-21`）；
`f32 d(4)→bf16 c` 明确只在已有 producer 指定 `d(4)` 时接受
（同文件 `:88-108`）。spine 复合行仅在匹配的 `<up,down,up,down>`
链中走专用查询；普通 cast 候选查询看不到它们
（`lib/PTO/Transforms/VMI/VMILayoutSupportSpineTables.inc:15-39`、
`VMILayoutSupportSpineScoped.inc:20-75`）。

## 扩展顺序与验收

先以 `(root 方向, 具体源/结果元素类型, 源/结果 layout, 元素数,
物理输入/输出 arity, 属性合同)` 生成候选矩阵，逐项过四道门；未通过
的标为拒绝或待查，不能自动生成 pattern。按**相同固定数据流图**合并
类型/元素数实例；接线或 op 数不同则静态展开另一张图。PDLL 的
`Rewrite` 有复用片段的语法，但现有试验没有 `defm` 式枚举展开
（`docs/designs/rulebase-td-skeleton/process/pdll-fixed-parts-trial.md:119-122,157-159`）。
本轮还试过把两路物理图抽成返回 `Op` 的 `ExtF2Graph`，供 64/128
两条 pattern 调用：MLIR 19 编译通过，最终 VPTO 输出与原来一致，
但 `mlir-pdll -x=mlir` 的每条 PDL rewrite 中出现两份
`parts1`/`pset_b16`/EVEN-ODD `vcvt`，第一份为未被 replacement 使用的
死图。故已撤回这次抽取；若后续从 PDL IR 自动计指令成本，必须先
按 replacement 的活跃依赖切片，不能直接数所有 `pdl.operation`。
构建时同一 PDLL 源分别生成 C++ pattern 和供布局表工具读取的 PDL IR
（`lib/PTO/Transforms/CMakeLists.txt:54-73`）；每添实例需核对 generated
layout 行与实际 lowering。`34ac452f1` 基线布局表测试断言 74 行，扩展时须
同步改为新精确集合（`test/lit/vmi_new/Inputs/check_pdll_layout_table.py:16-40`）。
在逐项差分旧 lowering、VPTO verifier、无残留 VMI 与 layout 候选集
通过前，新增行只算**验证/影子覆盖**，不算 allocator 或默认 lowering
的替换完成。

### 本轮实测边界与下一批图

直接以统一 `vcvt` 为 root 的 `CvtF2_64` 已接入试验开关。
`pto-test-opt test/lit/vmi_new/vmi_to_vpto_vcvt_64_trial.pto -vmi-to-vpto`
与附加 `-vmi-to-vpto=vmi-parts-trial=true` 均退出 0；后者打印两次
`[VMIPartsTrial] "vcvt pack2"`，两次输出（去掉 trace）均为一个
`pset_b16` 和 EVEN/ODD 两个 `pto.vcvt`，无残留 VMI。
`llvm-lit` 在 build tree 对这些首批试验与布局表测试是 3/3 通过。
后续扩展后的整组聚焦测试为 14/14 通过，加入 FP8/HiF8 后
影子表为 74 行。

在 `/tmp/ptoas-unified-vcvt-batch` 的不参与构建 scratch 中，运行
`python3 gen.py UnifiedBatch.pdll`，再以 MLIR 19 的 `mlir-pdll`
加 `-x=mlir -o UnifiedBatch.pdl.mlir`，依次添加 LLVM 源树
`mlir/include`、LLVM build tree `tools/mlir/include`、PTOAS 工作树
`include`、PTOAS build tree `include`、工作树
`lib/PTO/Transforms/VMIToVPTO` 五个 `-I`，输入 `UnifiedBatch.pdll`。
这条命令与 `-x=cpp` 均退出 0；
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-pdll-layoutgen/pto-pdll-layoutgen UnifiedBatch.pdl.mlir UnifiedBatchLayouts.json`
也退出 0。只加 PTOAS 的两个源码 include 路径会报
`Could not find include file 'mlir/IR/OpBase.td'`。该 JSON 新增 6 条
`pto.vmi.vcvt` 签名；生成 PDL IR 的
三条 pattern 分别含 `2/2/4` 个 `pto.vcvt`，无重复死图。
scratch 的 C++ include 未注册，不能据此算 N128/256 已运行。
该静态展开方法只是可读图的批量实例化试验，不是完整的通用生成器。
实际产品试验改用了无返回值的 PDLL `Rewrite WidenB16One/Two`：
签名 pattern 只调用对应图，`mlir-pdll -x=mlir` 生成的图各自只有
所需的物理 `pto.vcvt`，解决了返回 `Op` helper 重复创建死图的问题。
N=1 `c→d(2)` 单独用一输出图；其默认 pass 残留，但 trial 成功。
收窄图的 root 绑定 `saturate` 并传至物理 `sat`，`DefaultRoundR`
只让缺省/`R` 命中；测试覆盖 SAT/NOSAT 和非 `R` 默认回退。
N=256 `d(2)→c` 明确连接 `(src0,src2)` 和 `(src1,src3)`，不是相邻
配对。具体图和精确签名以 PDLL 与布局 JSON 为准。

以旧 `extf/truncf` 作为物理图探针，`N=[1,2,4,8,64,128,256]`
时，f16→f32 `c→d(2)` 的 `pto.vcvt` 数为
`[失败,2,2,2,2,2,4]`，`ls(2)→c` 为 `[1,1,1,1,1,2,4]`，
`d(2)→d(4)` 为 `[失败,失败,4,4,4,4,4]`；反向 f32→f16
`d(2)→c` 为 `[失败,2,2,2,2,2,4]`，`c→ls(2)` 为
`[1,1,1,1,1,2,4]`，`d(4)→d(2)` 为
`[失败,失败,4,4,4,4,4]`。这些是**代表类型对**的 pass 实测，
不是整数、FP8/FP4 或所有属性的推论。
BF16↔F32 的已指定同布局还需区分 `Z/NOSAT`：例如 N64/128/256
f32→bf16 `c→c` 用 `vdintlv`，没有 `pto.vcvt`；`SAT` 路径则分别
发 1/2/4 个 `pto.vcvt`（`VMILayoutSupportBF16.cpp:18-109`）。
此外，当前构建的现有
`test/lit/vmi_new/vmi_to_vpto_extf_f4x2_to_bf16x2_ls4.pto`
单独运行 llvm-lit 失败，`pto.vmi.extf` 残留并报 `VMI-RESIDUAL-OP`。
先确认这一基线问题，再承诺 FP4 图覆盖。
全量 `llvm-lit -q <build>/test/lit/vmi_new` 在当前工作树为
**560/624 通过、64 失败**；抽查的 `vmi_to_vpto_extui_compact_vl4.pto`
因实际出现 `ensure_layout` 和 `lane_stride` 而与 FileCheck 预期不符。
本轮 PDLL 只在显式 trial 开关注册；这组失败尚未逐一归因，
不能将它们计为本轮通过，也不能据此认定为本轮造成。

下一批应先做可重复执行的精确候选清单，并对每行记录 verifier、
layout、物理 contract、实际 lowering 和成本图的结果。随后按同图
静态展开 PDLL，优先完成已能降低的普通 layout；`gs`、spine、
BF16 专用图和 FP4 基线问题各自验收。只有对应 PDLL 图与布局表
同源导出、每行都通过差分和 VPTO verifier，才把布局分配器切到
新表；默认 lowering 最后逐图替换。

### 批量声明与 FP8 待扩展矩阵

`/tmp/ptoas-vcvt-defm.td` 试验用 `VCvtPattern` class、五个 multiclass
与 `foreach/defm` 定义现有 f16/bf16/f32 图族，另两条 `def` 定义
FP8/HiF8 试验。实测 `llvm-tblgen -dump-json` →
`/tmp/ptoas-vcvt-defm-gen.py` → `mlir-pdll -x=mlir/-x=cpp` →
`pto-pdll-layoutgen` 全部退出 0；47 条统一 `vcvt` pattern 产生
67 个布局签名，与当前构建产物中的统一 `vcvt` 行逐项一致。
该 scratch 生成器仍从现有 PDLL 抽取 helper 并逐条核对旧 pattern。
工作树随后将这 47 条 pattern 的声明迁至
`lib/PTO/Transforms/VMIToVPTO/VMICvtTrialPatterns.td`，由
`llvm-tblgen -dump-json` 和 `gen_vcvt_trial_pdll.py` 在构建目录生成
`VMICvtTrialPatterns.pdll`。`VMIParts4Trial.pdll` 仍显式定义物理图，
在文件末尾 include 生成的 pattern；C++ 与 PDL IR 两条编译路径均
依赖这一产物。graph ID、类型与 layout 拼写仍是 TD 中受审查的
静态声明，并未从 ODS 或 verifier 自动推导。实测
`ninja -j16 -C /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon pto-test-opt`
退出 0；JSON 有 47 条 `VCvtTrialPattern`，影子布局表仍是
`channel_split/extf/vcvt = 1/6/67` 共 74 行，聚焦 lit 15/15 通过。
这证明批量声明和现有图共存，不证明新增类型、layout 或属性合法。

另对七种 FP8/HiF8 源类型、两种布局、七个 N 做 98 项
`-vmi-lower-unified-to-legacy -vmi-to-vpto -verify-each` 探针：
`c→d(4)` 的 N=4/8/64/128/256 共 35 项通过，N=1/2 的 14 项
因物理结果 arity 为 1/2 而残留；`ls(4)→c` 的 49 项全部通过，
N≤64/N128/N256 分别发 1/2/4 条 `P0` `vcvt`。七种类型的成功图
同构，但直接统一 root 默认 pass 仍在 FP8 分类处残留
（`lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp:7582-7586`）。
后续以 `VMICvtTrialPatterns.td` 的 `foreach/defm` 将全部 84 个
legacy 成功实例接入 PDLL trial：七种源类型的 `c→d(4)` 覆盖
N=4/8/64/128/256，`ls(4)→c` 覆盖全部七个 N。新增的 48 条
pattern 展开为 84 个精确签名；两个矩阵测试逐函数以 `-verify-each`
比较 trial 与 legacy 的完整 VPTO 输出，并逐函数核对一次预期 trace。
构建后的布局表由 74 行变为 155 行，其中统一 `vcvt` 148 行，
聚焦 vcvt/布局表 lit 13/13 通过。`vmi-oracle` 可解析五种源类型，
其 70 个布局查询均 admitted；其中 `c→d(4)` 的 N=1/2 虽被布局
表放行，却因物理结果 arity 不匹配而未生成 pattern。其余两种 FP8
类型未被 oracle CLI 映射；solver 的 `Any, anyN` 行和 C++ 类型分类
支持独立 cast 查询，但仍缺 CLI 实测。统一 `VMICvtOp` 被布局规划器
作为 pre-lowering op 跳过，所以上述查询成功并不等于 allocator
已为统一 root 枚举候选
（`VMILayoutOpClasses.cpp:24-27`、`VMILayoutPlanner.cpp:187-197,875-900`）。
此批只扩展受控试验，不改变默认 lowering 或 allocator。

### 同宽标量的首批静态图

`si32→f32`、`f32→si32`、`f16→si16` 的 `c→c` 各覆盖七个指定 N，
TD 的 21 个实例选择 1/2/4 端口显式 PDLL 图。前者固定物理
`rnd=R` 且 VMI verifier 禁止显式 rounding；后两者透传
`SAT/NOSAT`，只让缺省或显式 `R` 命中，其他舍入回退默认路径。
`test/lit/vmi_new/vmi_to_vpto_vcvt_same_width_matrix_trial.pto` 对
35 个 N/属性实例逐项比较 direct、legacy、trial 的完整 VPTO 输出，
检查 trace 与物理 `vcvt/pset` 数量，并验证非 R 回退和非法属性拒绝。
构建影子表增加 21 行至 176 行，其中统一 `vcvt` 169 行；聚焦
vcvt/布局表 lit 14/14 通过。这些同宽图尚未给统一 root 增加
allocator 候选，也未覆盖其他同宽 layout 或舍入方式。

### 2026-10-13 FP4 批次后的覆盖快照

`8e130da80` 将 `bf16x2 ↔ f4E1M2x2/f4E2M1x2` 的六种稠密
layout 关系和七个指定 N 编成 126 条 TD/PDLL trial 行。构建产物
`VMIPartsTrialLayouts.json` 此时共 302 行，其中统一 `vcvt` 295 行；
FP4 的 126 行只对应 84 个不同类型/layout 签名，因为 42 个收窄
签名各有显式 rounding 与缺省 rounding 两个互斥 pattern。影子表
尚不序列化属性谓词，故不能直接去重后交给 allocator。
`check_vcvt_fp4_trial.py` 对 294 个属性/长度物理图检查 source chunk、
`part`、`rnd`、`vor` 的 SSA 与返回值接线；`ls2→d2` 的 12 个旧路径
成功签名与 trial VPTO 字节一致。其余 FP4 图只验证了受控 trial，
不宣称与旧路径或硬件数值等价。命令、边界和失败对照见
`pdll-vcvt-fp4-dense-trial.md`。

新增的 `vcvt-fp8-narrow-audit.md` 对 f32/f16/bf16→FP8/HiF8 的
63 个默认无布局类型×N 组合运行旧 lowering：56 个成功，7 个
`bf16→HiF8` 到物理 verifier 才因无类型合同失败。可用 rounding
集合按类型对不同；直接统一 root 的 FP8 窄化仍残留。
`vcvt-integer-family-process.md` 逐项区分 23 个物理整数源类型合同、
19 个统一 VMI 可表示类型对和 16 个可分派到合法旧 op 的类型对；
这些数均不是 PDLL 的执行覆盖数。标量浮转整 `A/F/C/Z` 的 direct
探针在 `vcvt-scalar-contract-matrix-probe.md`，当前 trial 仍只覆盖
缺省/`R`。这些审计给出下一批可复用图的输入，不应把 type pair
合同直接乘以所有布局和 N。

布局候选和成本仍有共同接线门槛：统一 `VMICvtOp` 被 planner 当作
pre-lowering op 跳过；影子表缺属性谓词及成本角色，不能替换
`VMILayoutSupport`。`pdll-vcvt-cost-projection.md` 已用真实 ODS/PDLL
证明无返回的 `CostRole` 标注能留在 PDL SSA 图中，但活跃图切片、
每物理 op 角色校验、solver 成本对账与完整 pass 差分尚未实现。
group-slot、spine 复合关系、BF16 同布局特殊路径也不属于上述
302 行的全量可执行证明。最终切换默认 lowering 和 allocator 前，
必须逐 `(类型对, N, layout, 属性)` 对账 verifier、物理 arity、
trial/旧或 direct VPTO、成本与候选集合。
