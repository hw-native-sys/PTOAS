# VMI vreg 数组与动态索引

状态：已实现（分支 `codex/vmi-array-dynamic-index`）
目标版本：PTOAS 0.74 线
适用范围：PTODSL 前端 → PTO 逻辑 IR → VMI → VPTO 物理 IR → A5 LLVM 后端

## 0. 结论

函数局部 vreg 数组**在 PTOAS 内提升成逐元素 SSA 值**，且**只保留可提升的形态**：

1. 下标必须能折成编译期常量。字面量、循环归纳变量（循环被展开后）、以及它们的
   常量算术组合都可以；折不了的（kernel 参数、运行时 trip count）在提升处报诊断。
2. 提升发生在 `vmi-layout-assignment` **之前**，因此布局求解器看到的永远是普通
   vreg 值，不需要为数组引入新的布局关系。
3. 提升不依赖全局常量折叠：`pto.constant` 不标 `ConstantLike`，代价由两处局部
   补偿承担（见 §2.3）。

放弃的早期方案：新增 `!pto.vmi.array` 类型与三个 op（§2.1）；把数组留给 bisheng
SROA 处理（§2.2）；把 `pto.constant` 标成 `ConstantLike`（§2.3）。

## 1. 需求与边界

PTODSL 侧 `a = pto.alloc_buffer((Q,), pto.vmi.vreg_type(L, dtype))`，允许 `a[i]`、
`a[i] = value` 及等价的 `pto.load/store`，`i` 可以是运行时统一标量；读取产生完整
vreg 的值快照。首版边界：

- 固定正数长度的一维局部数组，不传出所在函数；
- 元素在首次读取前由调用方写入，不做自动初始化；
- 运行时下标由调用方保证落在 `[0, Q)`，越界不做检查（会写到相邻栈槽，不是 trap）；
- 下标检查只在编译期常量可判定时诊断；
- Python 列表的动态下标不属于本需求（保持静态槽位语义，给专门诊断）。

| 下标形态 | 结果 |
| --- | --- |
| 全部访问下标可折成常量（含展开后可折的循环归纳变量） | 提升为逐元素 SSA 值，数组消失 |
| 存在折不了的运行时下标 | **编译期报错**，并指明两种可行写法 |

第二行不是「退化成栈访问」：实测本目标没有动态地址的 2048-bit 访问能力（§2.2），
栈路径在 CCE 上同样失败，所以把它做成诊断而不是降级。

## 2. 关键取舍

### 2.1 复用 `!pto.local_array`，不新增数组类型

早期草案新增 `!pto.vmi.array` 与 `vmi.declare_array` / `vmi.array_get` /
`vmi.array_set`。该方案已废弃：

- `pto.local_array_get/set` 已经是「任意下标的局部数组读写」且是值快照语义，与本
  需求逐条一致；
- 复用之后前端、verifier、诊断、物理元素路径全部沿用既有实现，没有第二套契约要
  同步维护；
- 两条路径（提升 / 物化）本来就是同一个数组的两种降级，用同一个类型表达才不需要
  在 `vmi-to-vpto` 处替换类型，只重写元素类型（`!pto.vmi.vreg` → `!pto.vreg`）
  并做 1→N 拆分。

代价是 `!pto.local_array` 的语义从「栈上标量数组」放宽为「函数局部数组，存储
由元素类型与流水阶段决定」，文档随本变更同步；EmitC 路径显式拒绝 vreg 元素。

### 2.2 为什么把提升放在 PTOAS，而不是留给下游 SROA

早先的判断是「bisheng 的 SROA 会把不逃逸的 alloca 打散成 SSA（活跃元素 ≤ 32）」，因
此 PTOAS 只负责生成「不逃逸的 entry-block alloca + GEP + load/store」。实测推翻了
这个前提：**本目标没有动态地址的 2048-bit 访问**，三种写法在 CCE 上都失败——

| 写法 | CCE 报错 |
| --- | --- |
| 循环内动态下标 | `Unsupported Inst must be hoisted` |
| 运行时 trip count 的循环下标 | 同上 |
| 无循环的数据相关下标（UB 内） | `Cannot select: v64f32 ... addrspace 6` |

也就是说，「运行时下标留在栈上」这条路径不是「慢」，而是**根本编译不过**。于是第一个
方案的两个分支只剩一个可用，决定由 PTOAS 自己在 layout assignment 之前把数组提升成
SSA 值（`vmi-vreg-array-sroa`），并在同一处对折不了的下标报诊断。

- 位置：`vmi-legalize-arith-select` 之后、`vmi-mask-granularity-assignment` 之前。
- **提升之后不能接 canonicalizer**：`scf.if` 会被折回 `arith.select`，而布局关系表里
  没有 `arith.select`（`VMI-UNSUPPORTED: no legal VMI layout relation is registered
  for arith.select`）。
- 物理 vreg 元素（`!pto.vreg`）的数组不走这个 pass，仍由 A5 emitter 落成 alloca +
  GEP + 对齐 load/store，作为「下游确需栈」时的既有路径保留。

### 2.3 为什么不把 `pto.constant` 标成 `ConstantLike`

提升需要两件事：MLIR 的 unroll 工具要能从循环边界算出 trip count，本 pass 要能判断
某个下标是不是编译期常量。PTODSL 的字面量一律发 `pto.constant`，而它不是
`ConstantLike`，上面两条都认不出它。

**方案 A（试过，未采纳）**：给 `pto.constant` 加 `ConstantLike` + `hasFolder` +
`ConstantOp::fold`。语义上是对的，但 `OperationFolder` 会因此**把常量唯一化并提到函数
入口块**，还会交换交换律算子的操作数顺序，于是 49 个 lit 文件的 CHECK（常量挨着使用
点、`-NEXT` 邻接、同名重复捕获）全部失效：`+3040 / −3045` 行。功能本身没有多出任何东
西，代价却是把「改了一个 op 的属性」变成「重写 30 多个不相关用例」。

**方案 B（采纳）**：把补偿限制在需要它的两个地方。

1. `materializeConstantBounds(scf::ForOp, RewriterBase&)`（`LoopUnrollUtils.h`）
   在真的要展开某个循环前，把**这个循环的** `pto.constant` 边界/步长改写成
   `arith.constant`；调用点是 `pto-unroll-loops` 的两条展开路径与
   `vmi-vreg-array-sroa` 调 `loopUnrollByFactor` 之前。作用域只有「即将被删掉的
   循环」，其他 IR 一个字节不动。
2. `getConstantIndex(Value, depth)`（`VMIVRegArraySROA.cpp`）直接读 `pto.constant`，
   并对 `arith`/`pto` 的 `add/sub/mul/div/rem` 做常量表达式求值（PTO 的整数算子没有
   `fold()`，`Q - 1 - q` 展开后仍是那个形状）。深度上限 8，除零返回不可折。

总量约 65 行、3 个文件，**测试改动 0 行**。将来若要全局语义，`ConstantLike` 可以
作为独立变更提，届时那 49 个文件的改写才是它的正题而不是附带损害。

## 3. 分层设计

### 3.1 前端（PTODSL）

DSL 是 tracing 式：函数真的执行并发出 op，所以「数组」不是 Python 值，而是 handle
（`ptodsl/_vreg_array.py`）：

- `pto.alloc_buffer((Q,), pto.vmi.vreg_type(L, dtype))` 走新增分支（在
  `_require_explicit_mode` 之前），发出
  `pto.declare_local_array -> !pto.local_array<Qx!pto.vmi.vreg<Lxdtype>>`，返回
  `_VRegArrayHandle`；标量 `alloc_buffer` 的 `llvm.alloca` 路径不变。
- `a[i]` → `pto.local_array_get`，`a[i] = v` → `pto.local_array_set`；下标经
  `_coerce_index` 统一成 `index` 操作数，常量与运行时标量走同一条路。
- 元素类型两种写法都认：`pto.vmi.vreg_type(L, dtype)`（类型描述符）与
  `pto.vmi.vreg(L, dtype)`（取该 SSA 值的类型）。
- handle 不是列表，因此 `a[i]` 不进 Python 列表槽位分析、也不进循环 `iter_args`
  推断——这正是「按有副作用的存储访问处理」的落地方式。别名 `b = a` 指向同一数组。
- 诊断：rank 必须为 1、长度必须静态正数、不允许切片/元组下标/迭代/多余关键字参数、
  被赋值的必须是向量寄存器值。

### 3.2 逻辑 IR 契约

只改既有类型/操作，不新增 op：

1. `!pto.local_array` 的元素类型放宽：标量、`!pto.vreg`、`!pto.vmi.vreg` 都合法。
2. `pto.local_array_get/set` 的值约束从 `ScalarType` 放宽为「标量或向量寄存器」。
3. `pto.declare_local_array` 增加 verifier，**仅当元素是逻辑 `!pto.vmi.vreg` 时**
   生效：秩为 1、长度为正、所有 user 只能是 `local_array_get/set`（不得逃逸）。
4. `pto.local_array_get/set` 增加编译期常量下标范围检查（三种元素类型统一生效）；
   运行时下标不检查。

读写既不 `Pure` 也没有 `MemoryEffectsOpInterface`，保守副作用保证依赖顺序不被重排，
值快照语义成立。

### 3.3 提升（`vmi-vreg-array-sroa`）

两阶段，作用域都是单个 `func.func`：

**Phase 1：展开喂进下标的循环。** 收集「下标的表达式树里出现的、归纳变量被用于该
下标」的 `scf.for`，逐个尝试展开后重跑 `applyPatternsAndFoldGreedily`，直到下标折叠
成常量或再也展不开。

- `max-auto-unroll`（默认 16）限制本 pass 自动展开的常量 trip count；`0` 关闭自动
  展开，负值不限。超过上限的数组循环要靠前置的 `pto-unroll-loops`（它在 VMI 之前
  运行）用显式 `pto.unroll_factor` 属性先展开——本 pass 不读该属性，只认展开后的
  形态。
- 展开前用 `materializeConstantBounds` 把该循环的边界写成 `arith.constant`，
  MLIR 的 unroll 工具才算得出 trip count（§2.3）。

**Phase 2：提升。** **必须在 Phase 1 之后重新收集声明**：循环内声明的数组只有在该
循环被展开后才落到 entry block，展开前收集的句柄会指向已删除的 op。收集完再逐个
校验：不逃逸、长度正且不超过 `kMaxPromotedElements`（1024，每元素一个 SSA 值，
不设上限的合法巨型数组会耗尽编译器内存）、读前有写；然后沿块把
`local_array_get/set` 换成 SSA 值（`SlotState` 记录每个槽位的当前值与是否已写），
最后删掉 `declare`。

`collectLoopsForAccess` **只收集 vreg 元素数组的访问**：标量数组的栈访问是本目标
支持的形态，为它展开循环只会放大已经能编译的代码。

元素类型不限逻辑 `!pto.vmi.vreg` 与物理 `!pto.vreg`：两者都是 256 字节宽，动态
地址同样不可访问，因此统一提升（`LocalArrayType::hasVRegElement()`）。

残留不可折的访问在**第一次**遇到时诊断；能折成常量但越界的访问单独报告
`index N is out of range [0, Q)`（只有展开后才变成常量的下标会走到这里，verifier
阶段它还是运行时的值）：

```
function-local vreg array index must be a compile-time constant here, but it is %x;
this target has no 2048-bit access at a dynamic address (the C++ toolchain rejects
the same construct). Use a constant index, or unroll the enclosing loop so the
index folds
```

### 3.4 布局契约

因为提升在布局赋值之前完成，数组**从不参与**布局求解：

- 提升后每个元素是普通 `!pto.vmi.vreg` 值，布局关系与任何其他 vreg 一样求解，
  不需要为数组定义新关系，也不需要「数组元素类型钉布局」的中间态。
- surface IR 里数组元素类型不写布局（`!pto.local_array<Qx!pto.vmi.vreg<LxT>>`），
  与「surface vreg 不带布局」的不变式一致。
- 早先草案里的 `vmi-normalize-array-layout`（给数组挑元素布局、插 `ensure_layout`）
  随之删除：提升之后没有数组需要归一化。

### 3.5 VMI → VPTO 与 A5 后端

- 逻辑 vreg 的 1→N part 拆分沿用 `OneToNTypeConverter`，作用于同一组类型/op，只重写
  元素类型：`!pto.local_array<Qx!pto.vmi.vreg<LxT>>` → `arity(L, T)` 个
  `!pto.local_array<Qx!pto.vreg<LpxT>>`；`declare/get/set` 各自拆成 N 个。
- 走完 §3.3 之后**vreg 元素的数组已经不存在**（逻辑与物理都一样），1→N 拆分只在
  `vmi-to-vpto` 遇到**标量元素**的 `local_array` 时保持原样。
- 标量元素数组仍走 A5 emitter 的 entry block `alloca` + GEP + `llvm.load/store`
  （`local_array_vpto_llvm.pto` 覆盖）；vreg 元素不会再到达那里。
- EmitC 路径显式拒绝 vreg 元素（转换失败），避免产出无 carrier 的 C++。

## 4. 不变式

1. **只保留可提升形态**：逻辑 vreg 数组在布局推导之前被提升为 SSA 值，元素访问必须
   携带编译期常量下标；折不了的下标在提升处报错，而不是漏到后端崩溃。
2. **不依赖全局折叠**：`pto.constant` 不是 `ConstantLike`；常量识别只发生在
   `materializeConstantBounds`（即将展开的循环）与 `getConstantIndex`（本 pass）里。
3. **可验证性**：提升条件只依赖局部信息（单块函数、常量下标、数组不逃逸、读前有写）。
4. **语义保真**：`local_array_get` 返回快照；`local_array_set` 只影响同数组后续读。
5. **折叠按 IR 语义**：常量下标用 `APInt(64)` 折叠（回绕、除零与 `INT64_MIN / -1`
   不可折），不在 `int64_t` 上做可能溢出的有符号运算。
6. **声明可以在循环里**：先展开、再收集声明，句柄不会指向被删除的 op。
7. **零新增 op**：逻辑与物理数组共用一套类型/操作，差异只在元素类型。

## 5. 验收（实测）

| 项 | 结果 |
| --- | --- |
| lit（数组特性新增） | 9 个：`pto/local_array_vreg_{roundtrip,invalid}`、`vpto/local_array_{short_vector_llvm,runtime_index_rejected,vmi_vreg_llvm,vreg_llvm,declared_in_loop,index_overflow,unrolled_index_out_of_range}` |
| 全量 lit | **2821 / 2821 通过**（2827 discovered，5 excluded，1 unsupported） |
| PTODSL 单元测试 | `test_vreg_array.py` 14 个 + `test_vreg_array_ast_rewrite.py` 9 个，全过（Q=2/4，lanes 64/128） |
| 提升效果 | lit 的常量下标用例（Q=2，lanes 4/128）提升后 `alloca` = 0、`getelementptr` = 0；运行时下标用例按预期报诊断 |
| 设备侧数值 | `test/vpto/cases/vmi_new/vreg-array-slots`：Q=4，lanes=64/128，逆序写回后与 numpy **逐位相等**，真机 PASS |
| 诊断 | 静态越界常量、类型不匹配、逻辑 vreg 数组逃逸/非 rank-1、读前未写、折不了的运行时下标 |

「最终汇编无栈读写」这一项不再作为判据：数组在 PTOAS 内就已经消失，后端看到的是普通
vreg 值。

## 6. 分阶段（实际落地）

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| P1 | `local_array` 接受 vreg 元素 + 三个 op 的契约放宽 + 常量下标诊断 | 完成 |
| P2 | PTODSL 前端（handle + get/set + 诊断 + `ast_rewrite` 支持） | 完成 |
| P3 | 逻辑→物理 1→N 拆分与物理元素端到端到 LLVM | 完成 |
| P4 | `vmi-vreg-array-sroa`：索引循环展开 + 提升 + 诊断（含 `materializeConstantBounds` / `getConstantIndex`） | 完成 |
| P5 | 验收：9 个 lit + 23 个 DSL 测试 + 1 个真机 ST；全量 lit 2821/2821 | 完成 |

## 7. 后续可做

- 把 `pto.constant` 标成 `ConstantLike` 作为**独立**变更：语义更干净，但要连带重写
  49 个 lit 文件的期望值（现成的实现与测试在分支 `feature/pto-constant-like`）。
- 部分提升（常量下标提升、运行时下标留栈）在本目标上没有意义（§2.2），若将来出现
  支持动态地址 vreg 访问的目标，再讨论。
- 运行时下标越界检查（首版明确不做）。
