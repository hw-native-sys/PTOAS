# VMIPAT runtime 查询与 fragment 解析核查（2026-11-18）

本轮基线为 `10347206e`，只调查并记录；未加入缓存或修改 lowering。

## 实测

使用既有 build-recon 的 `tools/pto-test-opt/pto-test-opt`，输入均为仓库真实
`test/lit/vmi_new/` 用例。完整运行 layout assignment 和 OneToN lowering：

```sh
$BUILD/tools/pto-test-opt/pto-test-opt test/lit/vmi_new/$CASE.pto \
  -vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment \
  -vmi-layout-assignment -vmi-to-vpto -verify-each -o /dev/null
```

每例独立进程串行运行五次，以 Python `time.monotonic()` 测墙钟；均退出 0。
这些是本机温文件缓存测量，不是冷启动或性能保证。

| CASE | 五次秒数 | 中位数 | fragment 调用 / 不同记录 | 单记录最多重复 |
| --- | --- | --- | --- | --- |
| vmi_layout_equal_cost_memory_cast_compute | 1.081 / 1.099 / 1.147 / 1.152 / 1.123 | 1.123s | 2034 / 18 | 806 |
| vmi_vmipat_cast_candidate_assignment | 8.931 / 9.334 / 9.245 / 9.331 / 8.879 | 9.245s | 1895 / 13 | 882 |
| vmi_vmipat_group_store_cost_preference | 0.617 / 0.644 / 0.607 / 0.646 / 0.646 | 0.644s | 187 / 8 | 76 |

调用次数另用 GDB Python breakpoint 统计，不把断点运行耗时当性能数据：

```sh
gdb -batch -x .scratch/runtime-profile/count.gdb --args \
  $BUILD/tools/pto-test-opt/pto-test-opt <上述输入与参数>
```

断点为 `mlir::pto::getVMIPATFragmentText(mlir::pto::VMIPATPattern const&)`；
按 caller 分类，并以本机 x86-64 ABI 的 `$rdi` 记录 pattern 引用地址。
同一 catalog 记录具有稳定地址；统计不同记录，不声称是不同 fragment 内容数。
原始日志保存在 `.scratch/runtime-profile/{equal,cast,group}-gdb.log`。

| 用例 | 独立 cost 查询 | solver appendVMIPATFragment | 最终 OneToN lowering |
| --- | ---: | ---: | ---: |
| memory/cast/compute | 456 | 1571 | 7 |
| cast | 272 | 1615 | 8 |
| group_store | 26 | 157 | 4 |

三个 caller 在成功解码后立即调用 `parseSourceString<ModuleOp>`，见
`VMILayoutCostModel.cpp::PlanGraphBuilder::{priceFragment,appendVMIPATFragment}`
和 `VMIToVPTO/VMIPATConversionPatterns.cpp::materializeVMIPATFragment`。
三个案例成功完成；这里统计的是调用入口，未单独给每次 parse 计时。
`perf stat -e task-clock true` 失败，系统 `perf_event_paranoid=4`；未修改系统权限。
因此尚未证明解析占总时间的比例，也没有声称缓存能带来某个加速倍数。

## 所有权核查

- `VMIPATCatalog.cpp::rootStorage` 按 root 首次解码记录并长期缓存；互斥锁保护
  查找和插入。记录完成填充后才建立指针，不会因继续增长失效。
- 该缓存仅含行号、公开 `VMIPATPattern` 普通字段及 embedded binary 字符串视图；
  不持有 `MLIRContext`、`Type`、`Attribute` 或 `Operation`。
- `getVMIPATPatternsForRoot` 命中后返回现有指针数组，不重复解码记录。
  但调用方仍会扫描候选，并在 `matchesVMIPATSourceType` 等位置反复 parseType。
  不能把“catalog 有缓存”等同于“整个匹配有缓存”。
- fragment 目前为函数内 `OwningOpRef<ModuleOp>`，随调用释放，没有跨 context IR 缓存。
- lowering 的 `bindVMIPATAttributes` 修改解析出的节点；solver 只读 fragment。
  两者直接共用可变 ModuleOp 会造成不同 root 属性串扰。

## 下一轮实施边界

优先给一次 layout 求解提供显式拥有的 fragment 解析缓存，按 catalog 记录惰性填充；
候选 cost 查询和分支图构造共享该所有者，求解结束时销毁。不能仅在每个
`PlanGraphBuilder` 内缓存：它会随分支反复创建，也不能用全局 context 裸指针表。
`VMILayoutAssignment.cpp::LayoutSolver` / `runOnOperation` 是生命周期入口；
需要将所有者显式传给 cost 查询和 physical-state 分支，避免 thread-local 隐式状态。

缓存只保存未绑定、只读的解析 IR；不缓存依赖 root/dynamic scope/输入值的完整 cost
或物理图，不改变 solver 对共享 mask、memory composition 和 continuation 的计算。
最终 lowering 暂保留当前私有解析：本次它只占 4–8 次，优先收益在 solver。

实施验收：上述三个案例最终 IR/选中 ID/cost 不变，新增重复属性绑定与多 context
生命周期回归，再测五次中位数和实际 parse 次数。解析减少不代表端到端一定同比变快；
如果仍慢，单独测候选扫描及 parseType，按证据决定签名索引或 context 内类型复用。
