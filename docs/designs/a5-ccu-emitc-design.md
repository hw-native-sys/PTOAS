# A5 CCU 显式融合：在一个 C++ 文件中生成通信函数和 AIV 入口

本设计为 PTOAS 的 A5 EmitC 后端增加 PTO-ISA 融合方式 1（显式 `__ccu__` 函数提取）。用户在 PTO IR 中定义通信函数，由 AIV 入口显式调用。`ptoas --pto-arch=a5 input.pto -o kernel.cpp` 只输出一个源文件，里面有两类函数：

- `__ccu__` 函数描述集合通信、点对点传输和信号操作，参数及事件依赖直接写在指令上。
- `__global__ __aicore__ void` 入口构造 GM 视图、调用通信函数，在需要结果时等待完成。

构建时，PTO-ISA 的 `tools/ccu/extract_ccu_fusion.py` 从同一份 `kernel.cpp` 提取通信函数，生成 Host 注册描述并改写 AIV 调用点。PTOAS 的输出边界是提取前的源文件。首版不从普通 AIV 代码中自动划分通信阶段，也不处理 AIV 直接向独立 P2P 队列提交请求的用法。

实现位于 PTOAS 的 A5 EmitC 路径，按 PTO-ISA `029d45960` 的接口设计，并对照 `096c8b7d7` 的提取器、提交头文件和手写示例核对。构建时需使用包含 `tools/ccu/extract_ccu_fusion.py` 的 PTO-ISA 版本。PTOAS 本身不依赖提取器，也不改动项目的 PTO-ISA 版本。

## 1. 两卡归约后广播

两卡分别提供 8192 个 FP16 元素。`AllReduce` 先把对应元素相加，结果放在 Rank 1 的临时组，再从 Rank 1 广播到两卡。若同一位置的输入分别为 2 和 5，成功后两卡都能读到 7。两卡都要调用 `AllReduce`，每次调用只向 AIV 返回一个事件。

### 1.1 PTO IR

`pto.ccu` 标记普通的私有 `func.func`。`%tmp` 是两个阶段共享的临时组，`%reduced` 是两条指令之间的完成依赖。AIV 侧的 `%ev` 则代表整次调用。

```mlir
!view = !pto.tensor_view<8192xf16>
!group = !pto.comm_group<2, !pto.tensor_view<8192xf16>>

module {
  func.func private @AllReduce(%input: !group, %output: !group)
      -> !pto.ccu_event attributes {pto.ccu} {
    %tmp = pto.comm.scratch_like %input : !group
    %reduced = pto.comm.treduce(%input, %tmp : !group, !group)
        {root = 1 : i32, reduceOp = #pto<reduce_op sum>} -> !pto.ccu_event
    %sent = pto.comm.tbroadcast(%tmp, %output : !group, !group)
        after(%reduced : !pto.ccu_event) {root = 1 : i32} -> !pto.ccu_event
    func.return %sent : !pto.ccu_event
  }

  func.func @sum_kernel(%a0: !pto.ptr<f16>, %a1: !pto.ptr<f16>,
                        %b0: !pto.ptr<f16>, %b1: !pto.ptr<f16>,
                        %status: !pto.ptr<i32, gm>)
      attributes {pto.entry, pto.kernel_kind = #pto.kernel_kind<vector>} {
    %n = arith.constant 8192 : index
    %one = arith.constant 1 : index
    %zero = arith.constant 0 : index
    %root = arith.constant 1 : i32
    %v0 = pto.make_tensor_view %a0, shape = [%n], strides = [%one] : !view
    %v1 = pto.make_tensor_view %a1, shape = [%n], strides = [%one] : !view
    %v2 = pto.make_tensor_view %b0, shape = [%n], strides = [%one] : !view
    %v3 = pto.make_tensor_view %b1, shape = [%n], strides = [%one] : !view
    %in = pto.comm.make_group(%v0, %v1 : !view, !view) root(%root : i32) -> !group
    %out = pto.comm.make_group(%v2, %v3 : !view, !view) root(%root : i32) -> !group
    %ev = func.call @AllReduce(%in, %out) : (!group, !group) -> !pto.ccu_event
    %done = pto.comm.wait_async_event(%ev : !pto.ccu_event) -> i1
    %ok = arith.extui %done : i1 to i32
    pto.store %ok, %status[%zero] : !pto.ptr<i32, gm>, index, i32
    func.return
  }
}
```

### 1.2 单文件 `kernel.cpp` 的关键结构

以下示例给类型和局部变量取了便于阅读的名字，省略了自动同步辅助函数。实际输出使用 `arg0`、`arg1` 等形参名，按顺序生成 `ctx0`、`ctx1` 和 `stage0`。以 `test/lit/pto/ccu_single_file.pto` 的检查项为准。

```cpp
#include <pto/pto-inst.hpp>
#include <pto/comm/comm_types.hpp>

using namespace pto;
using namespace pto::comm;
using Gm = GlobalTensor<half, Shape<1, 1, 1, 1, 8192>,
                        pto::Stride<8192, 8192, 8192, 8192, 1>, Layout::ND>;

__ccu__ CcuEvent AllReduce(ParallelGroup<Gm>& input, ParallelGroup<Gm>& output)
{
    auto tmp = ccu::ScratchLike(input[0]);
    auto reduceCtx = ccu::GetContext();
    auto broadcastCtx = ccu::GetContext();
    auto reduced = TREDUCE<CollEngine::CCU>(
        ccu::WithRoot<1>(input), tmp, ReduceOp::Sum, reduceCtx);
    return TBROADCAST<CollEngine::CCU>(
        ccu::WithRoot<1>(output), tmp, broadcastCtx, reduced);
}

extern "C" __global__ __aicore__ void sum_kernel(
    __gm__ half* a0, __gm__ half* a1, __gm__ half* b0, __gm__ half* b1,
    __gm__ int32_t* status)
{
    Gm inputs[] = {Gm(a0), Gm(a1)};
    Gm outputs[] = {Gm(b0), Gm(b1)};
    auto in = ParallelGroup<Gm>::Create(inputs, 2, 1);
    auto out = ParallelGroup<Gm>::Create(outputs, 2, 1);
    auto ev = AllReduce(in, out);
    bool done = ev.Wait();
    status[0] = static_cast<int32_t>(done);
    pipe_barrier(PIPE_ALL);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb((mem_dsb_t)0);
}
```

`ccu::GetContext()` 和 `ccu::ScratchLike()` 是供提取器识别的源码标记。EmitC 根据函数体生成这些局部声明。入口参数只包含原 IR 的业务参数，提取器随后追加运行时上下文。状态槽沿用 `pto.store` 的写回路径；空事件的 `Wait()` 返回 `false`。如果 AIV 还要消费输出，读取必须位于等待成功的路径上。

## 2. 函数、类型和 Op 定义

### 2.1 用函数边界表达一次提交

| PTO IR | EmitC 约定 |
|---|---|
| `func.func private` 带单位属性 `pto.ccu` | 发射为文件作用域的 `__ccu__` 定义，位于调用它的 AIV 入口之前 |
| `func.func` 带 `pto.entry` 和 Vector Kernel 标记 | 发射为返回 `void` 的 AIV 入口；同一文件仅允许一个使用 CCU 的入口 |
| `func.call @F(...)` | 在 AIV 函数体直接生成 `F(...)`，保留实参顺序。一个函数可多次调用，每次只求值一次 |
| `func.return` | 异步函数把最后一条通信指令直接写为 `return 指令(...);`；无结果函数最后一条指令后直接结束函数体 |

`pto.ccu` 本身确定执行引擎，函数内的通信操作使用 `<CollEngine::CCU>`。不在 IR 中传入 `AsyncSession`、运行时上下文或额外的引擎属性。单阶段集合也写成只含一条指令的通信函数。AIV 中已有的 Tile 集合、信号、SDMA 和 URMA 操作沿用原签名与执行语义。

新增两个类型：`!pto.comm_group<R, V>` 表示按 Rank 排列的 R 个同类型 GM 视图，`V` 为 `TensorViewType` 或 `PartitionTensorViewType`；`!pto.ccu_event` 在函数内表示阶段依赖，在 AIV 调用点表示可等待的 `CcuEvent`。组、事件都不允许转成整数或写入用户内存。

### 2.2 组和临时视图

| 新增 Op | 操作数和结果 | 约束与目标表达 |
|---|---|---|
| `pto.comm.make_group` | `members:Variadic<TensorViewOrPartitionView>, root:I32`，返回 `CommGroupType` | 仅在 AIV 侧构造。成员数等于 R，顺序即 Rank 顺序。生成具名 `Gm[]` 和 `ParallelGroup<Gm>::Create` |
| `pto.comm.scratch_like` | `group:CommGroupType`，返回同类型组 | 仅在通信函数内，来源是组形参，生成 `auto tmp = ccu::ScratchLike(group[0]);`。每次声明一个独立临时组，不做公共子表达式消除 |
| `pto.comm.group_at` | `group:CommGroupType, rank:UI32`，返回成员视图类型 V | 仅在通信函数内索引外部组。作为传输实参就地打印 `group[rank]`，不在函数体插入额外赋值语句 |

`make_group` 的 `root` 是 AIV 构造 `ParallelGroup` 时传入的 `rootIdx`。集合指令上的 `root:I32Attr` 则决定要不要打印 `ccu::WithRoot<N>(group)`。两者按 C++ 第一个组匹配：第 1 节中 Reduce 绑定 `input`，Broadcast 绑定 `output`，所以两组都要用 1 构造。固定根为 0 时仍打印 `WithRoot<0>`。省略指令的 `root` 表示每卡本地根，AIV 用本卡 Rank 构组，通信函数直接传裸组。已知根不匹配时在 `func.call` 处报错，动态根和下标在使用前检查范围。

### 2.3 通信操作

下表省略 `pto.comm.` 前缀。`G` 为组，`V` 为 GM 视图，`S` 为 `!pto.ptr<i32, gm>`，`E` 为 `!pto.ccu_event`。`peer` 为 `ui32`，`value` 为 `i32`。除 `tput_async_notify` 外，表中操作扩展现有 Op 定义。通信函数中不需要 UB 中转 Tile。

| Op | CCU 形式的主要操作数 | 属性 | IR 结果 |
|---|---|---|---|
| `treduce` | `input:G, output:G` | `root?`、`reduceOp` | `E` |
| `tbroadcast`、`tgather`、`tscatter` | `input:G, output:G` | `root?` | `E` |
| `tget_async`、`tput_async` | `dst:V, src:V, peer` | 无 | `E` |
| `tput_async_notify` | `dst:V, src:V, signal:S, value, peer` | `notifyOp` | `E` |
| `tget`、`tput` | `dst:V, src:V, peer` | 无 | 无，返回的 C++ `RecordEvent` 不作为 `E` 使用 |
| `tnotify` | `signal:S, value, peer` | `notifyOp` | 无 |
| `twait`、`ttest` | `signal:S, value` | `cmp` | 分别为无、`i1` |
| `wait_async_event` | AIV 侧接收调用返回的 `event:E` | 可选 `on_failure`，默认 `"return"` | `i1`，生成 `event.Wait()` |

通信指令末尾的 `after(%event : !pto.ccu_event)` 引用同一函数的前序事件。它在 C++ 中排在 `ctx` 和可选 `peer` 之后。`treduce`、`tgather` 先传输入组，`tbroadcast`、`tscatter` 先传输出组；固定根修饰 C++ 第一个组。P2P 始终先目的后源，PutNotify 的信号、值和 Set 位于上下文之前。

以有序写为例，首次定义使用已有 GM 视图约束与通知枚举：

```tablegen
def TPutAsyncNotifyOp : PTO_Op<"comm.tput_async_notify", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let arguments = (ins TensorViewOrPartitionView:$dst, TensorViewOrPartitionView:$src,
      PtrType:$signal, I32:$value, UI32:$peer, PTO_NotifyOpAttr:$notifyOp,
      Variadic<CcuEventType>:$deps);
  let results = (outs CcuEventType:$event);
  let assemblyFormat = [{
    `(` $dst `,` $src `,` $signal `,` $value `:` type($dst) `,` type($src)
        `,` type($signal) `,` type($value) `)` `peer` `(` $peer `:` type($peer) `)`
    (`after` `(` $deps^ `:` type($deps) `)`)? attr-dict `->` type($event)
  }];
  let hasVerifier = 1;
}
```

复用 Op 时只扩展局部约束。解析器先记录实际操作数与结果，不依赖解析时能否看到父函数。自定义语法、通用语法和 Python Builder 必须通过相同的 verifier。

- 集合保留原 AIV 操作数段，按形式必填的单值改为 `Optional`，再追加 `inputGroup, outputGroup, deps`。以 Reduce 为例，AIV 分段为 `[1,1,1,p,R,0,0,0]`，CCU 为 `[0,0,0,0,0,1,1,D]`；其余三项分别为 `[1,1,p,R,0,0,0]` 和 `[0,0,0,0,1,1,D]`。`p` 为是否有 pong，`D` 为依赖数。`root` 在 AIV 仍必填，结果仅 CCU 有一个 `E`。
- 异步 GET 保留 `dst,src,session,peer,scratch`，将 Session 改为可选并追加 `deps`。CCU 分段为 `[1,1,0,1,0,D]`。异步 PUT 用 `dst,src,session,peer,deps`。结果为 DMA 或 CCU 事件及可选的 URMA `postOk`。CCU 形式只返回 `E`，不接受空提交、CQE、batch、scratch 或提交模式。原 URMA Gather PUT 仍用 `tput_async_gather`。
- 同步 GET/PUT 的 CCU 形式以 `peer` 代替 AIV 中转 Tile，禁止原子写。信号操作仅在本地约束中加入指针类型，保留 AIV 信号视图。多段可选或变长操作数使用 `AttrSizedOperandSegments`。等待按事件类型分派，DMA 仍需匹配的 Session，`test_async_event` 保持 DMA 专用。

## 3. P2P 和集合混合调用

下面是另一个单文件中的通信函数。每卡先从对端读取数据到本卡输入分片，执行归约，再把本卡结果写到对端，并在同一笔写请求中通知对端。这里使用每卡本地根，`self` 和 `peer` 由 AIV 传入。

```mlir
func.func private @GetReduceNotify(%ingress: !group, %reduced: !group,
    %src: !view, %dst: !view, %ready: !pto.ptr<i32, gm>,
    %seq: i32, %self: ui32, %peer: ui32) -> !pto.ccu_event attributes {pto.ccu} {
  %localIn = pto.comm.group_at %ingress[%self] : !group, ui32 -> !view
  %localOut = pto.comm.group_at %reduced[%self] : !group, ui32 -> !view
  %data = pto.comm.tget_async(%localIn, %src : !view, !view)
      peer(%peer : ui32) -> !pto.ccu_event
  %sum = pto.comm.treduce(%ingress, %reduced : !group, !group)
      after(%data : !pto.ccu_event) {reduceOp = #pto<reduce_op sum>} -> !pto.ccu_event
  %sent = pto.comm.tput_async_notify(%dst, %localOut, %ready, %seq :
      !view, !view, !pto.ptr<i32, gm>, i32) peer(%peer : ui32)
      after(%sum : !pto.ccu_event) {notifyOp = #pto<notify_op set>} -> !pto.ccu_event
  func.return %sent : !pto.ccu_event
}
```

```cpp
__ccu__ CcuEvent GetReduceNotify(
    ParallelGroup<Gm>& ingress, ParallelGroup<Gm>& reduced,
    Gm& src, Gm& dst, Signal& ready, int32_t seq, uint32_t self, uint32_t peer)
{
    auto ctx = ccu::GetContext();
    auto data = TGET_ASYNC<CollEngine::CCU>(ingress[self], src, ctx, peer);
    auto sum = TREDUCE<CollEngine::CCU>(ingress, reduced, ReduceOp::Sum, ctx, data);
    return TPUT_ASYNC_NOTIFY<CollEngine::CCU>(
        dst, reduced[self], ready, seq, NotifyOp::Set, ctx, peer, sum);
}
```

同一文件的 AIV 入口构造具名 `Signal ready(readyPtr);` 和 GM 视图后调用 `GetReduceNotify(ingress, reduced, src, dst, ready, seq, self, peer)`。`Signal&`、`Gm&` 和组引用都需要左值。独立数据视图不要求与集合组同形；兼作集合分片的视图同时满足两类约束。

纯 P2P 或纯信号也可单独定义为 `__ccu__` 函数。例如下面的函数只采样一次。AIV 直接使用 `bool matched = SampleReady(ready, seq);`，不再对布尔值调用 `Wait()`。

```cpp
__ccu__ bool SampleReady(Signal& ready, int32_t seq)
{
    auto ctx = ccu::GetContext();
    return TTEST<CollEngine::CCU>(ready, seq, WaitCmp::EQ, ctx);
}
```

## 4. Verify 与执行契约

### 4.1 函数与指令

`Op::verify()` 检查签名、属性和静态可知的视图条件。模块校验在符号解析后检查调用点、函数体和返回值，在进入 EmitC 前再确认布局、别名和函数边界。诊断定位到出错的指令或调用点，并指出相关形参或前序指令。

| 检查项 | 规则 |
|---|---|
| 执行域 | 首版仅 A5 EmitC 的 AIV 入口直接调用。`pto.ccu` 与 `pto.entry` 互斥。拒绝 Cube、SIMT 内调用、VPTO、递归、间接调用、跨文件声明和多个使用 CCU 的 AIV 入口 |
| 函数体 | 单基本块，1～4 条通信指令。组索引、临时组和返回不计阶段。普通计算、分支、循环、内存分配及对其他函数的调用放在 AIV。每个声明的组和临时组都要使用 |
| 纯集合 | 1～8 个不同名称的组引用形参。首条无依赖，其后每条恰好消费上一事件，返回最后一个事件。每阶段单独生成一个局部 `ccu::GetContext()`，全部在首条通信指令前声明 |
| 包含 P2P 或信号 | 可无集合组。可共用一个局部 `ccu::GetContext()`。依赖只能引用已定义的阶段事件。`twait` 之后不得再有集合指令，`ttest` 只能作为最后一条并直接返回 `i1` |
| 返回 | 最后为异步传输或集合时返回 `E`；最后为同步传输、Notify 或 Wait 时返回 `void`。无结果调用仍有副作用。禁止在通信函数内对阶段事件调用 `valid()`、`Wait()`，或传入需要 Session 的 DMA 事件 |
| 集合组 | `1 ≤ R ≤ 16`。同一调用各组卡数一致，已知根满足 `0 ≤ root < R`。同一阶段的输入输出不能是同一组，也不能由相同的成员按相同顺序分别构组。同组多次作为根绑定组时，固定根或本地根语义一致。Gather 输出和 Scatter 输入的分片位于根卡，同组不能混用不兼容的归属 |
| 临时组 | 仅可由外部组派生，先写后读，不能作为入口参数或返回值。固定根 Reduce 的临时结果只在该根有效，下一次写入前仅允许同根 Broadcast 读取。Reduce 只支持 `sum/max/min`，按 Rank 合并对应元素 |

### 4.2 数据、完成与可见性

- **GM 视图**：检查实际切片和源链上的布局，要求连续 ND、维数 1～5、元素数在 `[1, UINT32_MAX]`。从末维反推 stride，长度为 1 的维度允许继承父步长，防止乘法溢出。集合各槽为 FP16、有效字节数相等、可归一为相同的 `Gm`，地址按 2 B 对齐。各卡对同一轮使用一致的组顺序、有效长度和逐组相对偏移。
- **点对点传输**要求源和目的元素类型相同，目的容量不小于源，传输长度由源决定。两个地址和传输长度均按 8 B 对齐，`peer < R` 且 `peer != self`。`group_at` 下标只选择分片。未指定固定根时，Reduce、Gather 的输入组和 Broadcast、Scatter 的输出组绑定本卡。若该组的根和 `peer` 都是已知常量，编译期即可拒绝同卡传输。窗口、动态容量和实际卡号由调用方与 PTO-ISA 运行时校验。
- **信号**：逻辑类型为 GM i32 指针，实际占独立且 8 B 对齐的 8 B 槽，高 32 位为零。PutNotify 先写数据，再更新同一目标卡上的信号，两个区间不得重叠。多轮复用时传入不同的 `seq`，避免误读上一轮通知。Notify 仅支持 Set，可通知本卡；Wait/Test 仅在本卡比较 EQ/NE。Wait 最多采样 1024 次，Test 只采样一次。Test 正常未匹配返回 `false`；`void` 和 `bool` 函数的提交或执行失败（含 Wait 超时）由提取器生成的同步包装调用 `trap()`。
- **AIV 调用点**：从通信函数实参追踪组成员、数据和信号读写。调用前保证生产者完成且数据可见；从异步调用到成功等待之间，禁止覆盖输入或读写输出，可执行无关计算。同一通信函数再次提交前先完成上一笔。同步返回的 `bool` 或 `void` 在调用点完成。等待失败进入错误处理，不能把失败当成数据已就绪。
- **同步**：Level 1/2 在 AIV 侧处理本核依赖和缓存可见性。当前实现保守地在提交前和完成后生成 `pipe_barrier(PIPE_ALL)`、全数据缓存 `dcci` 和 `dsb(DSB_DDR)`。完成记录的刷新不覆盖所有 GM 数据，等待成功后标量 `pto.load` 读结果前仍需对相关行执行缓存维护和屏障；MTE2 的 `pto.tload` 单独建模。Level 3 由调用方提供显式同步。跨核和跨卡缓冲区复用仍需独立协议，发送完成不代表接收方已消费数据。

### 4.3 实现范围

- 方式 1 只输出单文件 C++。检查 IR 往返用 `pto-test-opt`。对 CCU 输入，`--emit-pto-ir` 会给出诊断，避免导出只有后端能识别的中间状态。
- 一次异步提交对应一个同基本块内的等待。等待前不允许再次提交同一函数，也不允许读写来自同一可追踪基址的缓冲区，包括经过切片、指针偏移和选择得到的别名。不同分片共用基址时该检查偏保守。外部参数之间的别名、动态窗口和实际卡号仍由调用方和运行时保证。
- CCU 等待只调用一次 `event.Wait()`。省略 `on_failure` 或指定 `"return"` 时，直接返回 `i1`，调用方可以写回状态，或在 `scf.if` 成功分支内消费结果。需要在返回 `false` 时终止的调用点应显式写成 `%ok = pto.comm.wait_async_event(%ev : !pto.ccu_event) {on_failure = "trap"} -> i1`。此时 EmitC 追加 `PtoCcuRequire`，成功时仍可使用 `%ok`。
- 等待结果是否被使用、使用者是否被优化掉，都不会改变上述策略。该属性只控制对返回值的检查，不改变 PTO-ISA 在 `Wait()` 内部的超时处理。DMA 等待不接受该属性。
- 程序内各集合阶段的组需要具有相同的归一化五维 GM 形状。独立 P2P 视图可以有不同的容量。

## 5. EmitC 与 PTO-ISA 提取器对接

### 5.1 保留可提取的 C++ 形态

1. 在内联和普通设备函数转换前识别 `pto.ccu`，保留函数边界、参数顺序和直接调用。生成合法且唯一的 C++ 标识符，避开提取器生成的 `ptoCcuContext_` 前缀。一个文件允许多个被同一入口调用的通信函数，按稳定顺序定义。
2. 提取器读取原始源码查找入口。EmitC 检查入口函数体内的通信调用，包括循环内的调用，无需额外的入口属性。调用 CCU 的入口打印 `__global__ __aicore__ void`，同文件的普通入口保留 `__global__ AICORE void`。通信函数用 `__ccu__` 开头，调用点使用不带命名空间限定的函数名，须避开 AIV 生成的内建调用名。不要在 AIV 入口再次声明 `ccu::GetContext()`。
3. 通信函数使用受限的直线表达。保留 `auto 名字 = 指令(...);` 和末条 `return 指令(...);`。不要把前序指令内联进下一条，也不要把终态指令拆成赋值再 `return 变量;`。纯集合内的 `ScratchLike` 仅用 `组形参[0]`。组成员索引和枚举按提取器支持的形式打印。
4. AIV 侧对组数组、视图和信号物化具名对象。异步调用和等待各自保序、只求值一次。同步分析先区分 `pto.ccu` 函数和 AIV 调用点，避免把函数内同名集合展开成旧 AIV 的 UB 中转。普通 AIV、SDMA、URMA 路径保留原入口拼写和同步模型。

### 5.2 同一个源文件作为两个输入

下面的命令由下游构建执行。`--source` 和 `--aiv-source` 指向同一个绝对路径，输出放在单独目录，避免改写 PTOAS 生成的原文件。参数文件每行一个选项，包含 `-xcce`、`--cce-aicore-arch=dav-c310-vec`、实际 include 路径和目标编译宏。

```bash
python3 "$PTO_ISA/tools/ccu/extract_ccu_fusion.py" \
    --explicit-ccu --compiler bisheng --args-file "$PWD/ccu_preprocess_args.txt" \
    --source "$PWD/kernel.cpp" --aiv-source "$PWD/kernel.cpp" \
    --output "$PWD/generated/kernel.hpp" \
    --aiv-output "$PWD/generated/kernel.cpp"
```

提取器生成的头文件供 Host 注册，改写后的 `.cpp` 进入设备编译。若使用 PTO-ISA 的 `PTO_AUTO_CCU`，第 1 节的文件应被识别为 `SINGLE`。自动扫描只处理配置时已存在且未标记为 `GENERATED` 的源码；若在构建期才运行 PTOAS，应显式声明上述提取步骤对 `kernel.cpp` 的依赖。通信函数提取、注册资源、运行时上下文注入和实际提交均由 PTO-ISA 负责。

## 6. 测试

### 6.1 IR 与单文件输出

`test/lit/pto/ccu_single_file.pto` 使用第 1 节的输入。先打印再解析，检查函数属性、组类型、依赖和返回类型。随后检查同一输出中通信函数定义与 AIV 调用点的先后关系。以下片段用捕获的局部名检查归约事件确实传给广播。

```text
// RUN: pto-test-opt %s | pto-test-opt -o /dev/null
// RUN: ptoas --pto-arch=a5 %s -o %t.cpp
// RUN: FileCheck %s --check-prefix=SRC --implicit-check-not=ptoCcuContext_ --implicit-check-not=SubmitCcuProgram --implicit-check-not='AllReduce(' < %t.cpp
// SRC-LABEL: __ccu__ CcuEvent AllReduce(
// SRC-SAME: ParallelGroup<{{.*}}>& arg0, {{.*}}ParallelGroup<{{.*}}>& arg1)
// SRC-NEXT: auto tmp0 = ccu::ScratchLike(arg0[0]);
// SRC-NEXT: auto ctx0 = ccu::GetContext();
// SRC-NEXT: auto ctx1 = ccu::GetContext();
// SRC-NEXT: auto stage0 = TREDUCE<CollEngine::CCU>(ccu::WithRoot<1>(arg0), tmp0, pto::comm::ReduceOp::Sum, ctx0);
// SRC-NEXT: return TBROADCAST<CollEngine::CCU>(ccu::WithRoot<1>(arg1), tmp0, ctx1, stage0);
// SRC-LABEL: __global__ __aicore__ void sum_kernel(
// SRC: [[IN:[a-zA-Z_0-9]+]] = {{.*}}::Create(
// SRC: [[OUT:[a-zA-Z_0-9]+]] = {{.*}}::Create(
// SRC: pipe_barrier(PIPE_ALL)
// SRC: [[EVENT:[a-zA-Z_0-9]+]] = AllReduce([[IN]], [[OUT]]);
// SRC: [[DONE:[a-zA-Z_0-9]+]] = [[EVENT]].Wait();
// SRC: pipe_barrier(PIPE_ALL)
```

| 用例 | 正例 | 相邻反例或检查点 |
|---|---|---|
| `ccu_function_invalid.pto` | 单阶段、四阶段、同一入口调用多个通信函数 | 零阶段、五阶段、递归、分支、两个 CCU 调用入口、把通信函数标为入口。用 `--split-input-file --verify-diagnostics` 定位对应操作 |
| `ccu_collective.pto` | 四个集合的参数顺序、固定根 0/1 和本地根、三种 Reduce 枚举 | 缺上一事件、使用非相邻事件、未初始化临时组、根冲突、越界根、源目标同组、非 FP16、错误布局和非连续切片 |
| `ccu_p2p.pto` | GET 后 PUT、同一请求 PutNotify、末尾 Test、无返回值的通知函数 | 单卡组内的数据传输、已知地址错位、传输 7/8/9 B、目的不足、信号高四字节别名、非法比较、非末尾 Test |
| `ccu_partition.pto` | 单阶段 Broadcast 和独立 GET，连续单行切片分别继承父步长 8 和 16 | 非 ND 父视图、多行间存在间隙的切片 |
| `ccu_mixed.pto` | 第 3 节的混合函数，检查 `ingress[self]`、`reduced[self]` 和两条事件依赖 | Wait 后再做集合、越界取槽、错用 DMA 事件、把 `peer` 放在 `ctx` 前面 |
| `ccu_sync.pto` | 提交前生产、提交后独立计算、成功等待后消费 | 在途覆盖、只在一侧分支等待、标量读缺缓存维护、调用或等待被重复生成。分别覆盖经典和统一同步路径及 Level 3 手工同步 |

保留 `comm_collective_emitc.pto`、`comm_p2p_emitc.pto`、`async_put_get_emitc.pto`、`urma_get_emitc.pto` 和 `urma_gather_emitc.pto` 回归。Python Builder 与通用 IR 应生成相同分段；PTO-BC 保持现有编码载荷，对扩展形式做往返检查。

### 6.2 真实提取器集成

在配置了 PTO-ISA 和 Bisheng 的测试环境中运行第 5.2 节命令。输入直接取 `ptoas` 产生的单个 `.cpp`，不另写 AIV 文件。验证以下结果：

- `--classify-ccu-sources` 返回 `SINGLE`。头文件中有 `sum_kernel` 对应的注册对象，阶段顺序是 Reduce、Broadcast，两阶段固定根均为 1。改为固定根 0 后仍须保留显式根；省略根的用例单独检查。
- 改写后的 AIV 源码不再含 `__ccu__` 定义，入口恰好追加一个 `ptoCcuContext_AllReduce`，原调用被替换一次，等待仍使用该次返回的事件。再测同一函数调用两次，确认只注入一份上下文。
- 混合函数按 Get、Reduce、PutNotify 的顺序提取。纯采样函数保留布尔结果，无额外事件等待。删除纯集合的上一事件、将入口改为 `AICORE` 宏拼写、将末条返回拆成两句，分别验证提取或单文件识别失败。
- 没有 Bisheng 时，可用已预处理的样例和 `--preprocessed` 独立检查脚本解析与源码改写。该检查不覆盖真实 CCE 预处理、设备编译或板端执行。

### 6.3 可复现的检查

在使用当前构建的 `ptoas`、`pto-test-opt` 和 Python 包的环境中执行以下命令。最后一条命令不需要设备编译器，直接把输出源文件交给提取器的 `--preprocessed` 路径。加入 `--compiler bisheng --args-file "$PWD/ccu_preprocess_args.txt"` 可改用真实预处理。

```bash
llvm-lit -sv build/test/lit --filter=ccu_
python3 test/python/ccu_bindings.py
ctest --test-dir build -R 'ptobc_(ccu_fusion_v0_roundtrip|comm_p2p_dynamic_v0_encode)' --output-on-failure
bash test/comm/ccu_fusion.sh --ptoas "$(command -v ptoas)" --pto-isa "$PTO_ISA"
```

可在最后一条命令后追加 `--host-cxx clang++`。此时每份改写后的 AIV 源码还会经 C++20 的 `-fsyntax-only` 检查。测试使用 PTO-ISA 的 CPU 张量类型和 A5 提交头文件，跳过与设备版 TWAIT 冲突的 CPU 指令实现，仅声明设备内建函数 `trap`。这能发现非法的数组赋值、切片类型转换和未展开的写回标记，不覆盖设备指令或链接。

`ccu_gemm_ar.pto` 对照 `kernels/manual/a5/ccu_gemm_ar/aiv_kernel.cpp`，把 `ProgressArgs` 的指针和每组的 `tiles`、`packedTile`、`shardTiles` 展开为入口参数，卡数固定为 2。它按 16 个 i32 的步长轮询进度，按 `(packedTile + root * shardTiles) * 128 * 256` 计算分片偏移，循环内重新构组、提交和等待。测试会将提取出的两条阶段记录与手写内核逐项比较。它不包含 GEMM 生产者、Host 启动代码或多卡执行。
