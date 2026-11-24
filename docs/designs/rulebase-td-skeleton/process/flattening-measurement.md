<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# G3 扁平化（(d) 方案）测量：表规模、生成/编译代价与动态分支处置

> 状态：**只读测量**——不改产品代码、不改 `.td`、不改生成产物；合成文件只写在 `/tmp`。
> 权威树：`.work/upstream-port/workspaces/port-upgrade-recon`，分支
> `feature/vmi-layout-solver-cost-rework`（测量期间 worktree 从 `a5b9a978e` 前进到
> `3107d2afa`；trace 输入在 resync 后复核未变）。
> 机读结果：[flattening-measurement.json](docs/designs/rulebase-td-skeleton/process/flattening-measurement.json)（同目录）。
>
> 本记录是 [representation-spec.md](docs/designs/rulebase-td-skeleton/process/representation-spec.md)
> （(b) 三层形态：① 具名 plan + typed 参数 / ② TD 内嵌块 / ③ C++ plan 库）的对照数据。
> **背景**：(d) 方案把 emit 控制流扁平化为一条条 TD step 记录，循环用 TD
> `foreach`/`multiclass` 在生成期展开。本题只量化规模与代价，**不做选型**。

## 0. 结论速览

| 量 | 值 |
|---|---|
| 全表 flat 记录数（观测绑定，中心估计） | **≈ 1.2k**（cast 1130 + memory 69） |
| 全表 flat 记录数（观测绑定，p90 / 最大法上界） | **1.69k / 3.18k** |
| 每千条：`llvm-tblgen -print-records` 时间 | **3.79 ms** |
| 每千条：单 TU 编译时间（`clang++ -std=c++17 -O2`） | **17.3 ms** |
| 每千条：生成 `.inc` / 目标文件 | **52.7 KB / 142 KB** |
| 动态分支 488 条的处置：静态展开 / 拆变体 / guard / call 逃逸 | **34 / 18 / 337 / 99** |
| 判定 | (d) 在 **≤ 1 万条**记录时生成/编译代价可忽略；真正阻碍是 **93 个运行时循环**、**18 个变体轴**与 **trace 只覆盖 51/122 cast 规则**，而非表规模 |

---

## 1. 全表扁平化记录数

### 1.1 口径与方法

- **数据源**：`tools/vmi-rulegen/data/process/emission-inventory.json` 的 `rules[].emitted[]`
  就是 `[VMI-RE]` trace。每个 `emitted` 条目是一条**已观测的发射路径**，`steps[]`
  是展开后的真实指令序列（part/chunk 循环在 trace 里已逐次展开，例如
  `R_TF_32_8_D4_C` = `pset_b32, pset_b8, vcvt P0..P3, vor×3` = 9 步）。
- **flat 记录数** = 一条规则所有观测路径的 `len(steps)` 之和（复现该规则全部已观测路径
  所需的最小 flat 记录数）。`occurrences`（运行期触发次数）**不计入表规模**。
- **universe**：`docs/designs/rulebase-td-skeleton/emission-inventory.json` 明确
  `castGeneratedRows=122`、`memoryGeneratedRows=69`（合计 191；`VMICastConvertRules.td`
  有 127 个 `def`，其中 5 个 `executable=0`）。
- **外推方法**：trace 覆盖 cast 51/122、memory 56/69。对未覆盖的 **可执行** 规则，按
  **同控制流类别**（loop / conditional / straight-line）取已覆盖规则的统计量填补：
  中心用均值、下界用中位数、上界用组内最大值。另用「declared `emit` 长度 × 平均展开比」
  做交叉核对。

### 1.2 cast（122 条可执行）

| 控制流 | 已覆盖规则 | flat 记录（观测） | 均值 | 单规则最大 |
|---|---:|---:|---:|---:|
| loop | 17 | 165 | 9.71 | 38 |
| conditional | 24 | 262 | 10.92 | 56 |
| straight-line | 10 | 55 | 5.50 | 14 |
| **合计（51 条）** | **51** | **482** | **9.45** | **56** |

观测路径总数 109（分布：20 条规则 1 条、17 条 2 条、8 条 3 条、4 条 5 条、1 条 4 条、1 条 7 条）。
最大单规则：`R_XU_8_32_GS`（56 条记录 / 4 条路径）、`R_TF_BF16X2_F4_D4_C`（38）、
`R_TF_BF16_F32_CC`（26）。

**外推到 122 条**（未覆盖 71 条按同控制流统计量填补）：

| 统计量 | cast 合计 | 说明 |
|---|---:|---|
| 中心（均值） | **1130** | 主估计 |
| 中位数 | 902 | 保守下界 |
| p90 | 1621 | 偏上 |
| 最大法上界 | 3114 | 每条未覆盖规则取组内最大 |
| declared-emit 交叉核对 | 615 | 71 条中仅 14 条有 `emit`，故这是**下界**（study 已证 `emit` 欠指定） |

### 1.3 memory（69 条）

每条 `VMIMemoryRule` 的 trace 都是**单条 `call/<procedure>` 边界步**
（69 条全部如此，`max steps = 1`）：过程内部（地址 / 掩码 / 逐 group 物化）在
trace 里不可见，正是 (b) 的 ③（C++ plan 库）承载的结构性逃逸。因此：
**memory 的 flat 记录数 = 69 条边界记录**；把过程体摊平既非 trace 所能覆盖，
也不在 (d) 的 `foreach` 能力范围内（`numGroups`/`slots`/`stride` 是运行期绑定）。
未覆盖的 13 条（`R_LOAD_D4`、`R_LOAD_LS2/LS4`、`R_MLOAD_C`、`R_PACK_S`、
`R_REDUCE*_S`、`R_UNPACK_S`、`R_LOAD_DENSE_FALLBACK`）同样按 1 条边界记录计。

### 1.4 总计与外推公式

| 口径 | cast | memory | 总计 |
|---|---:|---:|---:|
| 中心（均值） | 1130 | 69 | **1199** |
| 中位数 | 902 | 69 | 972 |
| p90 | 1621 | 69 | 1690 |
| 最大法上界 | 3114 | 69 | **3183** |

未覆盖规则按控制流类别的填充量（用于审计）：

    cast_total = 482 (已观测)
               + 42×mean(loop=9.71) + 15×mean(conditional=10.92) + 14×mean(straight-line=5.50)
               = 482 + 407.8 + 163.8 + 77.0 = 1130.4
    cast_upper = 482 + 42×38 + 15×56 + 14×14 = 3114
    total      = cast_total + 69(memory 边界) = 1199.4

### 1.5 不确定性与「完整表」的真实量级

- **中心估计是"已观测绑定"的下界，不是完整 (d) 表**。trace 只覆盖 51/122 cast 规则、
  109 条路径；71 条未覆盖规则中 57 条连 `emit` 都没有。
- **循环决定完整表规模**：`for` 分支的 trip count 来自运行期绑定
  （`sourceParts`/`sourceCount`/`resultCount`/`resultsPerSource`/`chunk`）。
  legality 行的 `elementCount` 取值域为 `{0,2,4,8,64,128,256}`（28 family、313 行），
  即单条规则绑定空间可达数十至数百。生成期把所有绑定都展开，完整表 plausibly 落在
  **10^4–10^5 条**，而不是 1.2k。因此第 2 节把 1 万 / 5 万作为真实压力点。

---

## 2. 生成与编译代价

### 2.1 测量装置（只读 + /tmp 合成）

- 工具链：`llvm-tblgen` / `clang++` = LLVM **19.1.7**（`vpto-dev/llvm-project/build-shared/bin`）；
  真实表基线用仓库自带的 `pto-tblgen`（`build-recon/tools/pto-tblgen/pto-tblgen`，同 LLVM 19.1.7）。
- **合成 `.td`**：`class FlatStep<...>` + 顶层
  `foreach i = 0...8 in def R_SYN_xxxxx_s # i : FlatStep<...>;`
  （每规则 8 条记录，N ∈ {1200, 3200, 10000, 50000}）。这正是 (d) 的生成期循环展开形状。
- **合成 `.inc`**：与真实 `VMIRuleTable.gen.inc` 同构的裸 initializer list
  （`{rule, index, op, part, role, guard}`，8 字段结构体），编进最小 TU。
- 计时：每个数据点取 5 次（5 万编译取 3 次）的中位数；未控制 CPU 频率抖动，量级足够。

### 2.2 真实表基线（`pto-tblgen` + 编译）

| 产物 | 后端 | 时间（中位） | 字节 | 行数 |
|---|---|---:|---:|---:|
| `VMIRuleTable.gen.inc` | `pto-tblgen -gen-vmi-rule-table` | 4.14 ms | 13,852 | 132 |
| `VMIRuleMemTable.gen.inc` | `pto-tblgen -gen-vmi-mem-table` | 2.92 ms | 5,849 | 79 |
| 两表合计 | — | ~7.1 ms | **19,701** | 191 |
| 真实 cast `.td` 的 `-print-records` | `llvm-tblgen` | 5.28 ms | 141,037 | — |
| 真实两表编译（TU，`-O2`） | `clang++` | **36.5 ms** | 目标文件 **37,480** | 191 |

> 注：真实表通过 emitter 的 `struct { const char* … }` 数组消费，行宽约 103 B/行源码、
> 196 B/行目标文件。真实行的字段比合成 `FlatStep` 宽，故合成目标文件字节数是**偏乐观**的
> 代理（下述每千条按合成本身汇报，另给真实行宽换算）。

### 2.3 合成 flat 表的实测标度

| 记录数 N | `llvm-tblgen -print-records` | record-dump 字节 | 编译（`-O2`） | `.inc` 字节 | 目标文件字节 |
|---:|---:|---:|---:|---:|---:|
| 1,200 | 6.29 ms | 228,582 | 49.9 ms | 64,800 | 176,168 |
| 3,200 | 12.64 ms | 608,832 | 86.0 ms | 172,800 | 467,168 |
| 10,000 | 36.54 ms | 1,901,682 | 200.7 ms | 540,000 | 1,456,568 |
| 50,000 | 190.10 ms | 9,506,682 | 893.6 ms | 2,700,000 | 7,276,568 |

线性拟合（`N` 为记录数）：

    tblgen_ms(N)           = 0.410  + 3.79 × (N/1000)
    record_dump_bytes(N)   = 432    + 190,125 × (N/1000)     # -print-records 文本，非产品
    compile_ms(N)          = 29.31  + 17.28 × (N/1000)
    generated_inc_bytes(N) = 0      + 54,000 × (N/1000)
    object_bytes(N)        = 1,568  + 145,500 × (N/1000)

**每千条代价**：tblgen **3.79 ms**、record-dump **185.7 KB**、编译 **17.3 ms**、
生成 `.inc` **52.7 KB**、目标文件 **142.1 KB**。

### 2.4 全表外推

| 场景 | 记录数 | tblgen | 编译 | `.inc` | 目标文件 |
|---|---:|---:|---:|---:|---:|
| 中心（观测绑定） | 1,199 | 4.95 ms | **50.0 ms** | **63.2 KB** | 171.9 KB |
| 上界（观测绑定） | 3,183 | 12.47 ms | 84.3 ms | 167.9 KB | 453.8 KB |
| 完整绑定压力点 | 10,000 | 38.3 ms | 202.1 ms | 527.3 KB | 1.39 MB |
| 完整绑定压力点 | 50,000 | 189.8 ms | 893.4 ms | 2.57 MB | 6.94 MB |

> 按真实行宽（196 B/行目标文件）换算，1.2k 条 ≈ 235 KB、10k 条 ≈ 1.96 MB、
> 50k 条 ≈ 9.8 MB；`.inc` 源码按 103 B/行则分别 ≈ 124 KB / 1.03 MB / 5.15 MB。

### 2.5 局限

1. 合成为**单一最小 TU**。真实落点是把表 `#include` 进已 ~296 KB 的
   `VMIRuleEmitter.cpp`（其编译本身远超本基线）；表增大只会在这个大 TU 上叠加边际成本，
   不会触发新的编译阶段，但会放大增量重编时间。
2. `object_bytes` 受字符串指针重定位支配；真实表若用 `StringRef`/枚举，
   布局会不同，故按 2.4 的真实行宽换算给出区间。
3. `-print-records` 的 dump 是**诊断文本**（约 10× 于紧凑表），只作 tblgen 处理量的尺寸代理，
   **不是产品体积**；产品体积看 `generated_inc_bytes`。

---

## 3. 动态分支的处置成本

### 3.1 分支池

`emission-inventory.json` 全库 `rules[].branches[]` 共 **488** 条（`if` 383、`for` 105），
与 G1 的 488 个 `BRANCH:` 条目一一对应；`handlers` 共 85 个
（cast：loop 12、conditional 12、straight-line 4；memory：57 个结构性过程）。

按条件性质分类，并按「(d) 里怎么落地」处置：

| 条件类别 | 条数 | 处置 | 依据 |
|---|---:|---|---|
| `error_guard`（`failed(...)`/`emitFailed`） | 225 | **guard**（非发射步骤，须转 precondition/legality） | 失败返回，不产生指令 |
| `validation_guard`（`badArity`/`!sourceType`/…） | 60 | **guard** | 同上 |
| `count_guard`（`sourceCount`/`resultCount`/…） | 52 | **guard** | 同上 |
| `static_unroll`（`{EVEN,ODD}`、`part<2`） | 12 | **static_expand** | 固定枚举，生成期展开 |
| `shape_dispatch`（`sourceIsPacked`/`denseShape`/…） | 22 | **static_expand** | 由声明字段可判定 |
| `variant_flag`（`fastmathZNoSat`/`satNosat`/宽度关系） | 18 | **variant_split** | 运行期变体轴，须拆记录 |
| `layout_dispatch`（`resultLayout.isContiguous()`） | 6 | **escape** | 运行期布局事实 |
| `dynamic_loop`（`sourceParts`/`sourceCount`/…trip count） | 93 | **escape** | 运行期绑定决定重数 |
| **合计** | **488** | — | — |

**处置汇总**：guard **337（69.1%）**、static_expand **34（7.0%）**、
variant_split **18（3.7%）**、call 逃逸 **99（20.3%）**。

### 3.2 G1 认证交叉（哪些处置有实测支撑）

| 处置 \ G1 | requirement | gap | detail | 小计 |
|---|---:|---:|---:|---:|
| guard | 251 | 51 | 35 | 337 |
| escape | 1 | 92 | 6 | 99 |
| static_expand | 15 | 14 | 5 | 34 |
| variant_split | 18 | 0 | 0 | 18 |
| **合计** | **285** | **157** | **46** | **488** |

- **variant_split 18 条全部是 E4 requirement**（force-true 变红），说明拆变体是**有实测依据**的硬需求。
- **escape 99 条里 92 条是 gap**：`for` 条件无法用 force-true/false 探针，G1 只能记 gap
  ——即 (d) 最难处理的一类恰好是**证据最弱**的一类，这是选型风险而非规模风险。
- **guard 337 条里 251 条是 requirement**：这些 guard 确实门控发射（force-true 变红），
  在 (d) 里必须显式编码，不能当装饰性断言删除。

### 3.3 规则级与清单摘要

规则级（可重叠）：`no_branches` **98**、含 guard **89**、含 escape **60**、
含 static_expand **30**、含 variant_split **18**（196 条规则）。

- **variant_split 全清单（18 条）**：`R_TF_BF16_F32_{CC,D2LS2_D2LS2,D2LS4_D2LS4,D2_D2,D4LS2_D4LS2,D4LS4_D4LS4,D4_D4,LS2_LS2,LS4_LS4}` 的
  `bindings.fastmathZNoSat`（9 条）；`R_{TF_16_8_D4_D2,TF_32_16_D4_D2,TF_32_8_D2_LS2,TF_32_8_D4_C,TF_BF16X2_F4_D2_LS2,TF_BF16X2_F4_D4_C}`
  的 `bindings.resultBits > 0 && resultBits*2 == sourceBits`（6 条）；
  `R_{TI_16_8_GS,TI_32_16_GS,TI_32_8_GS}` 的 `satNosat`（3 条）。
- **escape 覆盖 60 条规则**，最密集的是 `R_TF_16_8_D4_D2`、`R_TF_32_16_D4_D2`、
  `R_TF_32_8_D2_LS2`、`R_TF_32_8_D4_C`（各 4 条 `sourceParts`/`chunk` 循环）；
  完整 per-rule 计数见 JSON `dynamic_branches.list_summary.escape_by_rule`。
- **static_expand 的 34 条**：12 条 `{EVEN,ODD}`/`part<2` 固定循环 +
  22 条声明字段派生的 shape 分派。
- **guard 的 distinct 条件**共 31 种（`failed(mask)` 53 次、`failed(value)` 75 次…），
  可在表示法里收敛成少数 precondition 模板。

---

## 4. 结论

### 4.1 (d) 在什么规模下可行

- **≤ 1 万条 flat 记录**：tblgen ≤ 40 ms、单 TU 编译 ≤ 0.2 s、`.inc` ≈ 0.53 MB、目标文件 ≈ 1.4 MB。
  对构建代价**完全可忽略**——(d) 的规模不是阻碍。
- **5 万条**：tblgen 0.19 s、编译 0.89 s、`.inc` 2.57 MB、目标文件 ≈ 6.9 MB。
  仍在单 TU 可编译范围，但表已不可人工审阅，且落进大 TU 后增量重编会明显变慢。
- **> 10^5 条**：单 TU 进入秒级、目标文件数十 MB；此时 (d) 的生成产物本身成为维护负担。
- **但完整 (d) 表不会停在 1.2k**：93 个运行期循环要按绑定展开（`elementCount` 到 256），
  完整表 plausibly 10^4–10^5 条——落到「可编译但需生成、不可手查」的区间。

### 4.2 (d) vs (b) 的关键取舍

| 维度 | (b) 三层形态（已批准） | (d) 全扁平 |
|---|---|---|
| 规模 | 表不随绑定膨胀；1 个 plan 1 份声明 | 中心 1.2k；完整绑定 10^4–10^5，随绑定膨胀 |
| 生成/编译代价 | 与现状同量级（基线 ~7 ms / 36.5 ms） | 1.2k 时 ≈ 5 ms / 50 ms；10k 时 ≈ 38 ms / 202 ms |
| 可读性 | cell + 具名构件 + trace 实测（G3 §5） | 序列逐条可读，但 60 条 rule 的循环序列被复制多份；生成物不可手查 |
| 可检查性 | 声明==发射靠 plan 求值 + trace 对账 | **声明==发射天然成立**（flat 行即发射），但需额外的 binding 枚举检查 |
| 维护成本 | 循环/变体只写一次；② 有 8 原语上限与 promotion 检查 | 变体复制（BF16 fastmath 9 份）、循环按绑定重复，改动需重生成 |
| 动态分支 | 循环/重数下沉到 ① 的 stepCount 或 ③ 过程 | **93 个运行期循环 + 6 个布局分派 = 99 条（20.3%）无法静态展开**，只能逃逸或按绑定膨胀 |
| 变体轴 | variant/rank 表达，避免复制 | 18 条变体轴（全为 E4 requirement）必须拆记录，直接放大表 |
| 证据状态 | ①/③ 有 trace 对账；③ 边界步 + oracle | 51/122 cast 有 trace；未覆盖 71 条无发射真相 |

**取舍要点**：

1. **(d) 的瓶颈是控制流，不是行数。** 静态部分（34 条 static_expand + 98 条无分支规则）
   扁平化干净利落；但 99 条运行期相关分支（占 20.3%）与 18 条变体轴要么逃逸回 C++，
   要么把绑定空间展开进表——两者都退回 (b) 的 ①/③ 语义。
2. **(d) 可作为 (b) 的生成投影，不宜作为手写真相。** 若 (b) 的 plan 作为唯一权威，
   由生成器按 (rule, variant, binding) 产出 flat 行用于声明==发射核对，
   则 (d) 拿走了可检查性、保留了 (b) 的单一事实源；若 (d) 要当手写源，
   变体复制与循环重复会让规则数从 122 涨到 10^4 量级。
3. **风险不在编译时间，在 trace 覆盖。** escape 99 条里 92 条是 G1 gap，
   即 (d) 最需要的运行期循环恰是无独立检查的一类；先补 trace/测试（B4 的 71 条）
   是任何方案的前置，而非 (d) 独有。
4. **规模结论**：如果接受「(d) 只覆盖静态可展开类（约 34+98 条规则） + memory 69 条边界 call」，
   表在 **~1.2k–3.2k**、代价与现状同级，(d) 可行；如果要求完整覆盖所有绑定，
   表到 **10^4–10^5**，仍能编译但失去可读/可审阅性，(b) 更优。

---

## 5. 复现

脚本只存在于临时目录（sha256 见 JSON `method.scripts`），核心命令：

    # 基线：真实表生成（仓库自带 pto-tblgen，LLVM 19.1.7）
    <pto-tblgen> -gen-vmi-rule-table -I lib/PTO/Transforms/VMI/rules \
        lib/PTO/Transforms/VMI/rules/VMICastConvertRules.td -o /tmp/.../VMIRuleTable.gen.inc
    <pto-tblgen> -gen-vmi-mem-table  -I lib/PTO/Transforms/VMI/rules \
        lib/PTO/Transforms/VMI/rules/VMIMemoryRules.td -o /tmp/.../VMIRuleMemTable.gen.inc

    # 合成 flat .td（N 条）→ TableGen 处理时间与 record dump
    python3 gen_flat.py <N> td
    <llvm-tblgen> -print-records /tmp/.../flat_<N>.td -o /tmp/.../flat_<N>.dump.txt

    # 合成紧凑表 → 编译时间与目标文件
    python3 gen_flat.py <N> inc
    <clang++> -std=c++17 -O2 -DFLAT_INC='"/tmp/.../flat_<N>.inc"' -c flat_TU.cpp -o flat_<N>.o

    # trace/branch 统计
    python3 analyze_trace.py .work/upstream-port/workspaces/port-upgrade-recon
    python3 combine.py

数据来源命令（G1/G0 侧，非本次新增）：
`tools/vmi-rulegen` 的 `--classify-evidence` / `--project-registries` 产出
`data/process/emission-inventory.json` 与 `data/process/evidence-classification.json`。

## 6. 未做 / 下一步

- **未做**：完整绑定的 flat 表未实际生成（需要 emitter 侧绑定枚举，超出只读范围）；
  本记录用 10k/50k 合成点给出该规模的上界代价。
- **未做**：`R²` 与置信区间未列（JSON 有拟合系数与 4 个实测点，量级足够）。
- **下一步（供 G3 选型）**：把 §3.3 的 18 条 variant_split 与 99 条 escape 映射到
  (b) 的 ①/③ 预算，量化 ③ 的 escape budget；若要推进 (d)，先对
  `R_BC_EQWIDTH`/`R_FS_*` 各选 1 条跑「按绑定展开」的实际记录数，替换 §1.5 的
  10^4–10^5 估计。
