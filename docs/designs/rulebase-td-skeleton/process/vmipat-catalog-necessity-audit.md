# VMIPAT catalog 必要性与开销审计

基线：`f3ccddada`。本轮只读审计，不删除候选，不修改产品代码。

## 方法与边界

- 当前构建 catalog：100 roots、574,544 rows、668,278,155 bytes；按 VMIPAT03 实际记录统计。
- 复现：`python3 .scratch/root-necessity-audit/audit.py`；结果 `.scratch/root-necessity-audit/results.json`。scratch 不参与构建。
- 下表体积是该 root 的定长行、两套索引及其引用的去重字符串之和；跨 root 共享字符串重复归属，不能相加当作文件大小。单位 MB=10^6 bytes。
- 耗时来自删除 shuffle **之前**的 phase-profile 完整运行，只归属单 root batch；混合 batch 不归属，因而是下界。是 worker elapsed 秒，含调度等待，既非 CPU 秒也非当前 wall time。
- 生产引用采用 ODS 类名/操作名文本检索；引用可能只是消费者。没有匹配到 typed create 不能证明无 producer（还有模板、跨行、字符串创建）。本表不是全量可达性证明，更不是全域正确性验收。

## 已追通的优先对象

| root | 入口 → 创建点 | 结论 |
|---|---|---|
| group_load | `_vmi_namespace.py:782` vload → `VMILowerUnifiedToLegacy.cpp:443` | 有实际生产路径，保留 |
| group_store | `_vmi_namespace.py:823` vstore → `VMILowerUnifiedToLegacy.cpp:560,648` | 有实际生产路径，保留 |
| group_broadcast_load | vload(group, dist_mode=brc) → `VMILowerUnifiedToLegacy.cpp:431`；combine:96 | 有实际生产路径，保留 |
| group_broadcast | `_vmi_namespace.py:1118` vbrc → `VMILowerUnifiedToLegacy.cpp:1160` | 有实际生产路径，保留 |
| ensure_layout | `VMILayoutAssignment.cpp:514` | 编译器产生的必要转换，保留 |

上述 Python 路径相对 `ptodsl/ptodsl/`，C++ 路径相对 `lib/PTO/Transforms/VMI/`。

## 入口分类结果

按前端优先分类：41 个有 PTODSL 调用，35 个有直接 C++ 创建点，19 个通过 C++ 模板创建，5 个仅证实低层入口。

五个仅证实低层入口的 root：active_prefix_index、compress、compress_store、expand_load、masked_load，共 19,849 行。未在 PTODSL 正式 namespace 或生产 pass 中找到创建路径，但已核对 ODS、直接 IR 测试及生成 Python API，不能据此直接删除。

生成绑定 `<build-recon>/lib/Bindings/Python/dialects/_pto_ops_gen.py` 中五个函数分别位于 26825/27185/27223/27637/28806 行；`python/pto/dialects/pto.py:26` 的 `_export_generated_symbols` 会导出这些 API。低层 API 是否继续保留，需要单独确定边界。测试例：`test/lit/vmi_new/vmi_to_vpto_active_prefix_index.pto`、`vmi_to_vpto_compress.pto`、`vmi_vmipat_memory_residual_default.pto`。

## 全量 root 索引

AST 定位前端 `_call_value/_emit*` 的常量 op 名，配合 `_call_value:669` → `_generated:66` 的 generated binding 调用链核对。C++ 模板创建另行核对 `lowerLegacyReduction:819/826/833` 与 bitwise 的 `1262/1268/1274/1280`。这里只证明存在入口，不证明任意属性组合均可达。未单独计时表示没有单 root batch，不能理解为耗时为零。低层入口行的生产引用只是消费者。

| root | rows | 引用体积 MB | 历史 worker s 下界 | 生产锚点 / 证据等级 |
|---|---:|---:|---:|---|
| group_load | 23924 | 135.01 | 362.55 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:443（C++ 创建） |
| group_store | 34096 | 70.48 | 176.31 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:560（C++ 创建） |
| group_broadcast_load | 18062 | 42.16 | 116.89 | lib/PTO/Transforms/VMI/VMIPreAssignmentCombine.cpp:96（C++ 创建） |
| expand_load | 5760 | 21.47 | 62.08 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:250（仅低层入口已证实） |
| create_mask | 16362 | 31.07 | 48.22 | ptodsl/ptodsl/_vmi_namespace.py:1415（前端调用） |
| group_broadcast | 54450 | 32.63 | 44.77 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1160（C++ 创建） |
| scatter | 6780 | 33.23 | 32.74 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:892（C++ 创建） |
| ensure_layout | 53121 | 33.72 | 22.89 | lib/PTO/Transforms/VMI/VMILayoutAssignment.cpp:514（C++ 创建） |
| iota | 5670 | 2.62 | 7.49 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1119（C++ 创建） |
| broadcast | 28476 | 8.75 | 4.64 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:281（C++ 创建） |
| vdiv | 2034 | 1.35 | 4.27 | ptodsl/ptodsl/_vmi_namespace.py:997（前端调用） |
| bitcast | 28841 | 9.22 | 3.72 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1132（C++ 创建） |
| gather | 3616 | 3.10 | 2.40 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:880（C++ 创建） |
| group_iota | 4374 | 1.96 | 2.08 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1096（C++ 创建） |
| truncf | 8418 | 3.38 | 1.49 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:350（C++ 创建） |
| cmpi | 10170 | 3.77 | 1.22 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:250（C++ 创建） |
| masked_load | 8100 | 6.81 | 1.11 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:250（仅低层入口已证实） |
| create_group_mask | 996 | 4.47 | 0.84 | ptodsl/ptodsl/_vmi_namespace.py:1429（前端调用） |
| vmax | 2712 | 1.52 | 0.66 | ptodsl/ptodsl/_vmi_namespace.py:1004（前端调用） |
| channel_merge | 725 | 1.67 | 0.60 | ptodsl/ptodsl/_vmi_namespace.py:1513（前端调用） |
| vsub | 2712 | 1.52 | 0.52 | ptodsl/ptodsl/_vmi_namespace.py:958（前端调用） |
| vadd | 2712 | 1.52 | 0.51 | ptodsl/ptodsl/_vmi_namespace.py:894（前端调用） |
| vmin | 2712 | 1.52 | 0.50 | ptodsl/ptodsl/_vmi_namespace.py:1009（前端调用） |
| fptosi | 3516 | 1.25 | 0.50 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:365（C++ 创建） |
| vshr | 2034 | 1.12 | 0.42 | ptodsl/ptodsl/_vmi_namespace.py:1023（前端调用） |
| vmula | 2034 | 1.26 | 0.41 | ptodsl/ptodsl/_vmi_namespace.py:1314（前端调用） |
| vneg | 2486 | 1.08 | 0.41 | ptodsl/ptodsl/_vmi_namespace.py:1026（前端调用） |
| xori | 2034 | 1.11 | 0.41 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1274（C++ 模板创建） |
| vshl | 2034 | 1.12 | 0.40 | ptodsl/ptodsl/_vmi_namespace.py:1018（前端调用） |
| group_slot_load | 1728 | 0.78 | 0.38 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:437（C++ 创建） |
| ori | 2034 | 1.10 | 0.37 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1268（C++ 模板创建） |
| cmpf | 4068 | 1.37 | 0.36 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:244（C++ 创建） |
| not | 2034 | 0.89 | 0.35 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1280（C++ 模板创建） |
| andi | 2034 | 1.11 | 0.33 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1262（C++ 模板创建） |
| vmul | 2034 | 1.14 | 0.31 | ptodsl/ptodsl/_vmi_namespace.py:987（前端调用） |
| constant | 4859 | 13.09 | 0.28 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:120（C++ 创建） |
| masked_store | 8730 | 8.00 | 0.27 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:566（C++ 创建） |
| vselr | 3381 | 1.47 | 0.25 | ptodsl/ptodsl/_vmi_namespace.py:1108（前端调用） |
| trunci | 1124 | 0.46 | 0.20 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:390（C++ 创建） |
| vmins | 1356 | 0.81 | 0.16 | ptodsl/ptodsl/_vmi_namespace.py:1009（前端调用） |
| vmaxs | 1356 | 0.81 | 0.14 | ptodsl/ptodsl/_vmi_namespace.py:1004（前端调用） |
| vabs | 1356 | 0.60 | 0.10 | ptodsl/ptodsl/_vmi_namespace.py:1025（前端调用） |
| select | 1356 | 0.87 | 0.07 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1145（C++ 创建） |
| vadds | 1356 | 0.81 | 0.07 | ptodsl/ptodsl/_vmi_namespace.py:894（前端调用） |
| vshls | 1017 | 0.61 | 0.07 | ptodsl/ptodsl/_vmi_namespace.py:1018（前端调用） |
| vmuls | 904 | 0.53 | 0.07 | ptodsl/ptodsl/_vmi_namespace.py:987（前端调用） |
| vshrs | 1017 | 0.61 | 0.07 | ptodsl/ptodsl/_vmi_namespace.py:1023（前端调用） |
| active_prefix_index | 339 | 4.34 | 未单独计时 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:249（仅低层入口已证实） |
| channel_split | 725 | 1.70 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1487（前端调用） |
| compress | 2825 | 13.26 | 未单独计时 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:249（仅低层入口已证实） |
| compress_store | 2825 | 12.92 | 未单独计时 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:337（仅低层入口已证实） |
| constant_mask | 339 | 1.40 | 未单独计时 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:801（C++ 创建） |
| deinterleave_load | 417 | 0.91 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:483（C++ 创建） |
| ensure_mask_granularity | 17667 | 23.82 | 未单独计时 | lib/PTO/Transforms/VMI/VMIMaskGranularityAssignment.cpp:774（C++ 创建） |
| ensure_mask_layout | 5889 | 13.32 | 未单独计时 | lib/PTO/Transforms/VMI/VMILayoutAssignment.cpp:526（C++ 创建） |
| extf | 462 | 0.21 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:347（C++ 创建） |
| extsi | 112 | 0.05 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:383（C++ 创建） |
| extui | 448 | 0.19 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:386（C++ 创建） |
| fptoui | 624 | 0.24 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:370（C++ 创建） |
| group_reduce_addf | 4372 | 8.76 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:819（C++ 模板创建） |
| group_reduce_addi | 13107 | 19.69 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:819（C++ 模板创建） |
| group_reduce_maxf | 4372 | 8.76 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:826（C++ 模板创建） |
| group_reduce_maxi | 13116 | 19.45 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:826（C++ 模板创建） |
| group_reduce_minf | 4372 | 8.76 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:833（C++ 模板创建） |
| group_reduce_mini | 13116 | 19.45 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:833（C++ 模板创建） |
| interleave_store | 417 | 0.66 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:587（C++ 创建） |
| load | 7958 | 3.44 | 未单独计时 | lib/PTO/Transforms/VMI/VMIPreAssignmentCombine.cpp:61（C++ 创建） |
| mask_and | 339 | 0.19 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:260（C++ 创建） |
| mask_not | 339 | 0.14 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1280（C++ 模板创建） |
| mask_or | 339 | 0.18 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1268（C++ 模板创建） |
| mask_xor | 339 | 0.19 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:1274（C++ 模板创建） |
| reduce_addf | 4520 | 1.67 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:819（C++ 模板创建） |
| reduce_addi | 13560 | 4.74 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:819（C++ 模板创建） |
| reduce_maxf | 4520 | 1.67 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:826（C++ 模板创建） |
| reduce_maxi | 13560 | 4.74 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:826（C++ 模板创建） |
| reduce_minf | 4520 | 1.67 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:833（C++ 模板创建） |
| reduce_mini | 13560 | 4.74 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:833（C++ 模板创建） |
| sitofp | 142 | 0.07 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:374（C++ 创建） |
| store | 7666 | 4.35 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:569（C++ 创建） |
| stride_load | 5760 | 9.24 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:458（C++ 创建） |
| stride_store | 6278 | 10.33 | 未单独计时 | lib/PTO/Transforms/VMI/VMILowerUnifiedToLegacy.cpp:541（C++ 创建） |
| vaddc | 339 | 0.25 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:904（前端调用） |
| vaddcs | 339 | 0.28 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:946（前端调用） |
| vaxpy | 226 | 0.15 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1254（前端调用） |
| vchist | 112 | 0.08 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1346（前端调用） |
| vdhist | 112 | 0.08 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1331（前端调用） |
| vdintlv | 354 | 0.37 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1455（前端调用） |
| vexp | 452 | 0.20 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1028（前端调用） |
| vexpdif | 41 | 0.02 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1240（前端调用） |
| vintlv | 354 | 0.35 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1441（前端调用） |
| vln | 452 | 0.20 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1029（前端调用） |
| vlrelu | 226 | 0.13 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1268（前端调用） |
| vmull | 18 | 0.01 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1295（前端调用） |
| vprelu | 226 | 0.15 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1281（前端调用） |
| vrelu | 678 | 0.30 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1027（前端调用） |
| vsqrt | 452 | 0.20 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1030（前端调用） |
| vsubc | 339 | 0.25 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:927（前端调用） |
| vsubcs | 339 | 0.28 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:972（前端调用） |
| vunzip | 9918 | 3.76 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1553（前端调用） |
| vzip | 9918 | 3.74 | 未单独计时 | ptodsl/ptodsl/_vmi_namespace.py:1595（前端调用） |

## 下一轮实施边界

1. 优先测 group_load、group_store、group_broadcast_load；历史下界分别为 362.55、176.31、116.89 worker 秒，引用体积分别 135.01、70.48、42.16 MB。不能仅按候选数排序：group_broadcast 有 54,450 行却只有 44.77 worker 秒。
2. 对这三类作 callback/ODS binding/type expansion/node creation/finish/printing 的细分 profile，再决定复用位置。保留并列的 @pattern 数据流写法，避免为减生成时间增加 op 特例接口。
3. 图共享只允许基于完整依赖的键；不能仅凭相同 callback、位宽或 arity 合并。layout、属性、闭包值及元素语义都可能改变图。签名和 cost 条目仍完整保留。
4. 若实现优化，比较全部 574,544 条记录的逻辑字段（含图、cost、ID），再运行布局分配到 lowering 的 memory 回归；重测生成 wall time 与产物体积。这里没有实测新优化收益，5 分钟冷构建仍未证明。

## 本轮验证

- catalog 解析成功，总数与 shuffle 退役记录一致；生产代码与构建产物未改动，因此未重新构建。
- 100 个 root 均已分类；95 个有正式前端调用或生产创建点，5 个仅证实低层 API/IR 入口；不是全域可达性证明。
- 不涉及外部输入或运行时代码改动；合规范围为审计准确性、引用锚点和 scratch 许可头。
