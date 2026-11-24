# VMIPAT 正式注册统一（2026-11-18）

## 首轮核对结果与实现（848164d54）

改前实际注册 574,544 条、100 个 root；逐条计算旧 lowering/relation 门控，
573,753 条同时启用，791 条同时禁用，没有单边启用候选。100 个 root 均已 owned。
唯一禁用家族是 custom/tf32 constant，继续遵守“不扩展存储合同”的决定。

`patterns/constants.py::register` 现在只注册获准的 builtin element；匹配条件、
数据流和 cost 不变。禁用类型的负例只由 producer 测试构造，不写入生产 catalog。
`vmipat_gen.py::catalog_gates` 从正式规则的 root 集合同时派生 layout、lowering、
ownership 接线；删除历史 ID 集合、重复 dry registration 和固定家族数量锁。
保留八个 catalog wire slot，以兼容现有 C++ reader；历史 per-ID slot 为空。
后续可以单独清理 C++ 兼容接口，本次没有修改其结构或匹配语义。

新增正式 pattern 不需要名单审批。非法组合不注册，运行时条件写在 pattern 中；
同一记录提供 layout、cost 和 lowering。注册不等于全合法域覆盖，仍需贯通验证。
`memory_*defaults.py` 等历史分类目前只被测试使用，不在生产生成路径中。

## 验证记录

- 基线与对比产物：`.scratch/gate-unification/`（不提交）。
- `python3 .scratch/gate-unification/compare.py`：
  `MATCHED 573753 REMOVED_BLOCKED 791 ALL_FIELDS_IDENTICAL`；逐条比较解码后的全部字段，
  包括压缩 fragment 字节、所有匹配条件与多维 cost，并检查无额外候选。
- `ninja -C $BUILD pto-test-opt -j 16` 成功；首次尝试 `ptoas` target 失败，
  此 build 没有名为 `ptoas` 的 Ninja target，未将其算作构建成功。
- 生成器输出 `VMIPAT_OK rules=573753 ops=702`；本次 total 195.90 秒，
  registration/validation 26.62 秒，graph generation 166.70 秒。
  非隔离冷构建测量，不宣称加速比例。
- catalog 从 668,278,155 降为 662,666,962 bytes。
- Python 两批针对性测试 62 + 62 项通过，constant splat 7 项通过。
- `llvm-lit -sv $BUILD/test/lit/vmi_new/vmi_vmipat_constant_default.pto` 通过（368.21 秒），
  包含完整 executable constant 域的 assignment/default lowering 与负例排除检查。
- `vmi_vmipat_cast_candidate_assignment.pto` 通过（42.67 秒）。
- 初始六项 lit 中另四项通过：constant_noslots_default、constant_default_dataflow、
  bitcast_authority_default、float_cast_retirement_default。
- 初次 constant lit 失败于测试仍要求生产注册保留禁用候选；修正为显式测试负例后重跑通过。
- `group_store_optimized_roots` 原定两遍各 3,472 条全量检查；因本次已做全 catalog
  字段等价对比，停止长时间全量运行，改以同一检查器 `--limit 16 --default`
  通过：forced 16、natural 16、bridge variants 4、numeric compositions 64，
  chunk/stride/numeric/mask 负控制全部通过。未声称全量 group_store 通过。
- 原始全仓合规脚本被既有 `.scratch/native16-pinned/.../__init__.py` 越界符号链接阻断；
  使用相同 checker API 限定本次变更文件扫描，未发现问题。

适用规则：Python 结构/错误/输入边界、OAT.3 头与质量门槛；未改 ODS、CLI、
Python 用户接口或 C++，没有新增外部输入解析。大型生成文件净减少约千行；
未声称运行 EChecker/SecK。编写手册同步说明正式注册与兼容 wire slot 的区别。

## 后续：删除兼容准入接口

VMIPAT04 删除三张重复 root 表、五张空 ID 表及所有 getter、门控分支和 Python
writer 接线。二进制头从 48 字节变为 40 字节，reader 只接受 VMIPAT04；
构建会重新生成嵌入数据，不承诺旧内部 catalog ABI 兼容。
root ownership 直接二分查询现有 root 索引，不解码候选；C++ 文本输出路径也同步删除表。
layout 与 lowering 都遍历注册候选，保留类型、属性、布局、读安全和选中 ID 检查。
patternID 继续表示 solver 选中的具体实现，不是准入白名单。

本轮验证：
- `ninja -C <build-recon> pto-test-opt -j16` 成功；生成 573,753 条，
  generator 内部总耗时 288.969 秒（非隔离冷构建基准）。
- `python3 .scratch/compare-gate-removal.py .scratch/gate-removal-before.bin <build-recon>/vmipat/VMIPATCatalog.bin`：
  `ALL_FIELDS_AND_INDEXES_IDENTICAL 573753`，包括每条 fragment/cost/条件和两份索引。
- `python3 -m unittest discover -s tools/vmipat-gen -p 'test_catalog*.py'`：5 项通过；
  `test_constant_contract.py`：3 项通过。
- llvm-lit 在 build-recon/test/lit 下筛选 catalog_registration、constant_noslots_default、
  bitcast_authority_default、float_cast_retirement_default、cast_candidate_assignment：
  5 项通过，76.56 秒。
- `check_vmipat_group_store_optimized.py <pto-test-opt> --limit 16 --default --workdir <scratch>`：
  forced=16、natural=16、bridged=8、bridge variants=4、numeric compositions=64，
  chunk/stride/numeric/mask 负例通过。首轮与重新链接重叠导致 PermissionError，链接完成后重跑通过。
  这不是全部 3,472 条的贯通验证。
- `git diff --check` 通过。全工作树 compliance CLI 仍被既有 scratch 越界 symlink 阻断；
  同 checker 的限定范围 API 检查 19 个文件，0 error。唯一 cast warning 是嵌入字节区转
  char 视图：先 require 完整 40-byte header，再读取前 8 字节，无别名写入或越界。
  适用 C++/Python 的边界、生命周期、许可头和改动复杂度规则；未运行 EChecker/SecK，
  未做 release hardening 检查。本轮净删除约 300 行，未改 ODS、CLI 或 Python 用户接口。
