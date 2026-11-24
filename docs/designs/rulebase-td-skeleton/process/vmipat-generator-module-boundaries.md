# VMIPAT 生成器职责整理（2026-11-18）

本轮只整理生成器内部，不改变 `@pattern` 编写方式、合法域、cost 或 lowering。

- `vmipat_gen.py` 负责注册、ODS root 校验、构图和生成调度，由 1453 行降为 673 行。
- `read_contract.py` 独立负责物理图的精确读安全证明和 read-envelope 校验。
  调用方显式传入物理 source groups；分析模块不导入生成器，不重复展开类型。
  22 个迁移函数的 AST 与原实现一致，唯一调整是上述参数及 envelope 函数的公开命名。
- `BatchResult` 给 worker 返回值命名：rows、fragments、cost_roles、strings、summaries、
  elapsed_seconds。文本和二进制 writer 都按字段读取，不再使用六元组下标。
- CMake 将新模块纳入生成依赖。C++ 公共结构、catalog 格式和两种 writer 保持原样。

## 验证

- `python3 -m unittest discover -s tools/vmipat-gen -p test_read_contract.py`：55 项通过。
- `python3 -m unittest discover -s tools/vmipat-gen -p 'test_catalog*.py'`：5 项通过。
- scoped changed-code checker：5 个代码/构建文件，0 findings；避开既有 scratch 越界符号链接。
- 本次只迁移既有分析算法，未降低该模块既有函数复杂度；不宣称已满足全仓复杂度指标。
- `ninja -C $BUILD pto-test-opt -j16`：成功；`VMIPAT_OK rules=573753 ops=702`。
  generator total 236.17 秒，generation 209.28 秒；不是隔离冷构建性能对比。
- `sha256sum -c .scratch/structure-before.sha256`：全部一致，包括重新生成的
  `VMIPATCatalog.bin`、`VMIPATPatterns.gen.inc`、`VMIPhysicalArity.gen.inc`、
  `VMIPATRepresentationMetadata.gen.inc`。无需因纯模块迁移重复执行全部 lowering lit。
- 第一次构建会话中断于 ODS 生成，未计作成功；以上结果来自重新执行完成的构建。

## C++ consumer 实现边界

`VMIPATPatterns.h` 从 824 行降为 213 行，保留完整、手写且带字段说明的
`VMIPATPattern` 和公共接口；19 个函数实现迁至 `VMI/VMIPATPatterns.cpp`。
解压、mask provenance 和单个 state predicate 的局部 helper 使用内部链接。
公共匹配接口的默认参数仍在声明上，生成 catalog 的 include/格式保持原样。
四个直接使用 `parseType` 的调用方补齐 AsmParser include；读安全测试工具
显式链接 PTOTransforms，避免继续依赖头文件内联实现。

验证：19 个迁移函数体忽略空白后逐一相同，结构体字段原文保留。
`ninja -C $BUILD pto-test-opt pto-read-envelope-test -j16` 成功。
首次构建暴露调用方的间接 include 依赖，补齐后重新构建成功。
Scoped checker 检查 8 个代码/构建文件：9 条 G.FMT.11 多行条件误报，逐处确认
均有大括号；2 条 reinterpret_cast 提示是原有字节视图，长度由 StringRef/
SmallVector 提供，解压输出大小另有校验，返回 string 复制其内容。
这次未改动算法复杂度，也未运行 EChecker/SecK，不宣称完整静态分析通过。
`llvm-lit -sv` 的以下 5 项全部通过（47.77 秒）：
`vmi_vmipat_read_envelope_unsigned`、`vmi_vmipat_all_active_mask`、
`vmi_vmipat_memory_read_envelope_invalid`、`vmi_vmipat_cast_candidate_assignment`、
`vmi_vmipat_catalog_registration`。包含 layout assignment 到默认 lowering 的贯通验证。

## Catalog 后端用途核对与整理

实际消费者核对发现，文本 catalog 不是仅用于旧测试：
`lib/PTO/IR/CMakeLists.txt` 的 `PTOAS_VMIPAT_BINARY_CATALOG` 在 Linux 默认 ON，
其他平台默认 OFF；`lib/PTO/Transforms/CMakeLists.txt` 的二进制路径依赖 ELF
汇编嵌入。故保留文本后端，不能以清理旧路径为由删除跨平台构建入口。

文本序列化、base64 literal、pool 符号合并移至 `catalog_text.py`（94 行），
二进制 fragment 准备与共用压缩函数由 `catalog_binary.py` 提供。
`vmipat_gen.py` 从 673 行降至 572 行，继续负责注册、构图和调度；
两后端共用 `CatalogRecord`，arity、representation metadata、summary 统一发布。
文本 summary 现在也采用原子写入及内容相同不更新时间戳。
`render_entry` 仍是现有测试使用的便捷入口，不额外复制语义提取逻辑。
CMake 显式追踪新增模块；没有更改 pattern API、C++ 结构或 catalog 编码。

适用合规范围是 Python/CMake 的模块依赖、许可头、文件发布及资源生命周期；
无用户输入合同、C++ ABI 或发射语义变动，不涉及 ODS/CLI/Python 前端同步。
scoped checker 检查 5 个代码/构建文件为 0 findings，避开既有 scratch
越界符号链接；未运行 EChecker/SecK，不宣称完整静态分析或全仓复杂度达标。

验证：catalog 单测 5 项、fragment pool 单测 8 项全部通过。
`.scratch/check-catalog-backends.py` 加载 HEAD 旧生成器与当前生成器，使用真实
PTOOps.json，按注册顺序每 1000 条抽取一条（574 条），分别 jobs=2 运行
文本和二进制 CLI 流程；10 个输出文件逐字节一致，包含 summary 和所有元数据。
首次对比脚本未注册动态旧模块，导致多进程 pickle 失败；将其加入 sys.modules
后重跑成功，此失败不属于产品生成器。
迁移的 5 个类/函数 AST 相同（仅共享压缩函数去掉私有命名前缀）。
`ninja -C $BUILD pto-test-opt -j16` 成功，573753 rules / 702 ODS ops；
生成总耗时 245.52 秒，不是性能优化基准。正式 binary/header/arity/metadata
SHA256 与改动前一致。文本后端做了真实 ODS 输出等价验证，未声称完成非 Linux
平台的 native 构建。日志位于 `.scratch/catalog-{compare,backends-build}.log`。
最终共享函数命名整理后再次执行同一 Ninja 构建成功，全部保存的产物 hash
仍一致（`.scratch/catalog-backends-restat.log`）；该次包含源码改动引发的再生成，
不能将其当作无改动增量构建耗时。
