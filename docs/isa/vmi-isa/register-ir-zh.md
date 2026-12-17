# PTO 寄存器指令的文本 IR

`pto.tadd` 可以给两个逻辑向量寄存器做加法，也可以把两个 tile 的和写入目的 tile。寄存器写法以 SSA 操作数开头，加法返回一个新的 SSA 值。tile 写法使用 `ins(...)` 和 `outs(...)` 指定读写缓冲区。两者可以出现在同一个函数中。

```mlir
!tile = !pto.tile_buf<vec, 16x16xf32>
!reg = !pto.vmi.vreg<64xf32>
!mask = !pto.vmi.mask<64xpred>
!ptr = !pto.ptr<f32, ub>

func.func @add_tile_and_registers(%a: !tile, %b: !tile, %dst: !tile,
                                  %p: !ptr, %q: !ptr, %active: index) {
  pto.tadd ins(%a, %b : !tile, !tile) outs(%dst : !tile)

  %off = arith.constant 0 : index
  %m = pto.tcreate_mask %active : index -> !mask
  %x = pto.tload %p[%off] : !ptr, index -> !reg
  %y = pto.tload %q[%off] : !ptr, index -> !reg
  %sum = pto.tadd %x, %y, %m {pmode = "zero"} : !reg, !reg, !mask -> !reg
  pto.tstore %sum, %q[%off], %m : !reg, !ptr, index, !mask
  return
}
```

这里的 `!pto.vmi.vreg<64xf32>` 有 64 个逻辑 lane，每个 lane 保存一个 `f32`。`!pto.vmi.mask<64xpred>` 为这些 lane 提供谓词。例中用活动 lane 数生成掩码，用掩码控制加法和写回。内存地址中的 `%off` 以元素为单位，类型可以是 `index`、`i32` 或 `i64`。每条指令对元素类型、lane 数、掩码和布局的约束由相应的 VMI 操作校验。[体系结构和类型](00-architecture-overview.md) · [访存指令](01-load-store.md)

## 短名、规范名和 `vreg` 关键字

| 在文本中写 | 解析后得到 |
| --- | --- |
| `%r = pto.tadd %x, %y : …` | `pto.vmi.vadd`，两个寄存器逐 lane 相加 |
| `%r = pto.tadd vreg %x, %y : …` | 同一个 `pto.vmi.vadd` |
| `%r = pto.vmi.vadd %x, %y : …` | 直接使用操作的规范名 |
| `pto.tadd ins(…) outs(…)` | `pto.tadd`，将结果写入目的 tile |

短名保留方言前缀 `pto.`。规范助记符以 `v` 开头时，将开头的 `v` 换成 `t`，例如 `vadd → tadd`。其他助记符在前面加 `t`，例如 `create_mask → tcreate_mask`。`vreg` 是可选的文本关键字，放在短名后、第一个参数前。编译器打印寄存器指令时使用 `pto.vmi.*` 规范名，pass 和 builder 也可据此确定操作身份。

### 五个有两种寄存器含义的短名

下表给出省略 `vreg` 时的选择规则。UB 指统一缓冲区。表中的操作名均位于 `pto.vmi` 下。

| 短名 | 输入写法与对应的规范操作 |
| --- | --- |
| `pto.tload` | 普通 UB `%ptr[%off]` 选择 `load`。非 UB 内存，或带组步长、块步长、`pmode` 的形式选择 `vload`。 |
| `pto.tstore` | 普通 UB `%value, %ptr[%off]` 选择 `store`。非 UB 内存，或带组步长、块步长、掩码的形式选择 `vstore`。 |
| `pto.tnot` | 整数寄存器输入选择 `not`。掩码输入选择 `vnot`。 |
| `pto.tgather` | `%ptr, %indices, %mask` 选择 `vgather`。增加第 4 个参数 `%passthru` 选择 `gather`，未激活的 lane 从该寄存器取值。`%ptr[%indices], %mask, %passthru` 也选择 `gather`。 |
| `pto.tscatter` | `%value, %ptr[%indices], %mask` 选择 `scatter`。`%value, %ptr, %indices, %mask` 选择 `vscatter`。两者的操作数类型和个数相同，由方括号区分。 |

在普通 UB 访存或整数按位取反时，可以用 `pto.tload vreg`、`pto.tstore vreg`、`pto.tnot vreg` 显式选择 `vload`、`vstore`、`vnot`。`tgather` 和 `tscatter` 即使带 `vreg` 仍按表内的操作数个数和方括号选择。要固定到某个操作，直接写它的规范名。例如，`pto.vmi.load` 固定为普通 UB 加载，`pto.vmi.vload` 固定为统一加载。`pto.vmi.store`、`pto.vmi.not`、`pto.vmi.gather`、`pto.vmi.scatter` 也可以直接使用，各自沿用其规范语法。

```mlir
!reg = !pto.vmi.vreg<64xf32>
!idx = !pto.vmi.vreg<64xui32>
!mask = !pto.vmi.mask<64xpred>
!ptr = !pto.ptr<f32, ub>

func.func @indexed(%p: !ptr, %i: !idx, %m: !mask, %old: !reg) {
  %x = pto.tgather %p, %i, %m : !ptr, !idx, !mask -> !reg
  %y = pto.tgather %p[%i], %m, %old : !ptr, !idx, !mask, !reg -> !reg
  pto.tscatter %x, %p, %i, %m : !reg, !ptr, !idx, !mask
  pto.tscatter %y, %p[%i], %m : !reg, !ptr, !idx, !mask
  return
}
```

### 通用格式和立即数

使用 MLIR 通用格式时，把短名写在引号外，紧接 `(%操作数列表)`，再写属性和完整函数类型 `(输入类型) -> 结果类型`。无输入用 `()`，无结果也用 `()`。要使用引号包围操作名的标准 MLIR 通用格式，请填写完整规范名，例如 `"pto.vmi.constant"()`。引号中的名称直接标识注册操作，`"pto.tadd"` 标识原有 tile 操作。

只提供通用格式的八个寄存器操作是 `pto.tconstant`、`pto.tconstant_mask`、`pto.tchannel_split`、`pto.tchannel_merge`、`pto.tpack`、`pto.tunpack`、`pto.taxpy`、`pto.tlrelu`。另有四个操作支持把字符串立即数放在首位。`pto.tpset`、`pto.tpge` 接受掩码模式，`pto.tcmpf`、`pto.tcmpi` 接受比较谓词。可以直接在这些短名后写字符串。

```mlir
!reg = !pto.vmi.vreg<64xf32>
!mask = !pto.vmi.mask<64xpred>

func.func @constant_and_predicate(%x: !reg) -> (!reg, !mask) {
  %one = pto.tconstant () {value = dense<1.0> : tensor<64xf32>} : () -> !reg
  %all = pto.tpset "PAT_ALL" : !mask
  %lt = pto.tcmpf "olt", %x, %one : !reg, !reg -> !mask
  %sum = pto.tadd vreg %x, %one, %all : !reg, !reg, !mask -> !reg
  return %sum, %lt : !reg, !mask
}
```

### 访存的操作数分段属性

编写 `tload` 和 `tstore` 的自定义形式时，省略 `operandSegmentSizes`。普通 UB 访存省略 `vreg` 时会选择固定参数个数的 `load` 或 `store`。选择统一访存 `vload` 或 `vstore` 时，解析器根据实际操作数生成分段大小。

通用格式可通过显式的有效 `operandSegmentSizes` 选择统一访存。数组依次记录每组操作数的个数。对 `vload`，四组为地址、元素偏移、组步长、块步长。对 `vstore`，六组为值、地址、元素偏移、组步长、块步长、掩码。使用通用格式表达统一访存时提供分段大小，包括因非 UB 地址或步长选用统一操作的情况。

```mlir
!reg = !pto.vmi.vreg<64xf32>
!ptr = !pto.ptr<f32, ub>

func.func @memory_forms(%p: !ptr, %off: index) {
  %a = pto.tload (%p, %off) : (!ptr, index) -> !reg
  %b = pto.tload (%p, %off) <{operandSegmentSizes = array<i32: 1, 1, 0, 0>}>
      : (!ptr, index) -> !reg
  pto.tstore %a, %p[%off] : !reg, !ptr, index
  pto.tstore (%b, %p, %off) <{operandSegmentSizes = array<i32: 1, 1, 1, 0, 0, 0>}>
      : (!reg, !ptr, index) -> ()
  return
}
```

上例依次生成 `pto.vmi.load`、`pto.vmi.vload`、`pto.vmi.store`、`pto.vmi.vstore`。每个代码块都可单独保存为 `.pto` 文件，用 `pto-test-opt 文件名.pto` 查看规范输出。

## 寄存器指令索引

下表列出 126 个规范操作。每行的短名与规范名按相同顺序一一对应。五组同名操作的具体写法见上面的选择规则。精确的操作数顺序、类型和属性声明见[操作定义](../../../include/PTO/IR/VMIOps.td)。

### 常量、索引和掩码

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tconstant`、`pto.tconstant_mask` | `pto.vmi.constant`、`pto.vmi.constant_mask` | 构造逻辑向量常量、谓词掩码常量。 |
| `pto.tiota`、`pto.tgroup_iota` | `pto.vmi.iota`、`pto.vmi.group_iota` | 从标量起点生成连续索引，或生成按组重复的索引。 |
| `pto.tci` | `pto.vmi.vci` | 从标量起点生成逻辑索引向量，支持分组。 |
| `pto.tcreate_mask`、`pto.tcreate_group_mask` | `pto.vmi.create_mask`、`pto.vmi.create_group_mask` | 按活动 lane 数生成前缀掩码，或按每组的活动元素数生成分组掩码。 |
| `pto.tpset`、`pto.tpge`、`pto.tplt` | `pto.vmi.pset`、`pto.vmi.pge`、`pto.vmi.plt` | 生成全激活掩码、由固定模式指定的尾部掩码、由运行时剩余量决定的尾部掩码。最后一种还返回下一次处理的剩余量。 |
| `pto.tmask_and`、`pto.tmask_or`、`pto.tmask_xor`、`pto.tmask_not` | `pto.vmi.mask_and`、`pto.vmi.mask_or`、`pto.vmi.mask_xor`、`pto.vmi.mask_not` | 对谓词掩码逐 lane 执行与、或、异或、取反。 |
| `pto.tactive_prefix_index` | `pto.vmi.active_prefix_index` | 按掩码为各 lane 计算活动元素的前缀索引。 |

### 访存与索引访存

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tload`、`pto.tstore` | `pto.vmi.load`、`pto.vmi.store` | 普通 UB 连续读、写。 |
| `pto.tload`、`pto.tstore` | `pto.vmi.vload`、`pto.vmi.vstore` | 统一逻辑向量读、写，支持分组和块步长。写操作还可带掩码。 |
| `pto.tmasked_load`、`pto.tmasked_store` | `pto.vmi.masked_load`、`pto.vmi.masked_store` | 按掩码加载或存储。加载时用 passthrough 填充未激活 lane。 |
| `pto.tgroup_load`、`pto.tgroup_store` | `pto.vmi.group_load`、`pto.vmi.group_store` | 用组间行步长分组读取或写入。 |
| `pto.tgroup_slot_load`、`pto.tgroup_broadcast_load` | `pto.vmi.group_slot_load`、`pto.vmi.group_broadcast_load` | 每组加载一个标量，分别写入组槽位或广播到组内 lane。 |
| `pto.tstride_load`、`pto.tstride_store`、`pto.tsstb` | `pto.vmi.stride_load`、`pto.vmi.stride_store`、`pto.vmi.vsstb` | 按块步长读、写，以及掩码控制的零重复步长块写入。 |
| `pto.tdeinterleave_load`、`pto.tinterleave_store` | `pto.vmi.deinterleave_load`、`pto.vmi.interleave_store` | 解交织加载两路数据，或将两路数据交织存储。 |
| `pto.texpand_load`、`pto.tcompress_store` | `pto.vmi.expand_load`、`pto.vmi.compress_store` | 把紧凑的内存数据读入活动 lane，或把活动 lane 紧凑写入内存并返回写入后的位置。PTODSL 入口为 `pto.vmi.vstore_sqz`。 |
| `pto.tgather`、`pto.tgather`、`pto.tgatherb` | `pto.vmi.gather`、`pto.vmi.vgather`、`pto.vmi.vgatherb` | 按索引掩码读取并保留 passthrough、按索引掩码读取、按字节粒度索引掩码读取。 |
| `pto.tscatter`、`pto.tscatter` | `pto.vmi.scatter`、`pto.vmi.vscatter` | 按掩码和索引分散写入。旧拼法把索引写在方括号内，统一拼法使用平铺操作数。 |

### 逐元素算术与激活

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tadd`、`pto.tsub`、`pto.tmul`、`pto.tdiv` | `pto.vmi.vadd`、`pto.vmi.vsub`、`pto.vmi.vmul`、`pto.vmi.vdiv` | 向量逐 lane 加、减、乘、除。 |
| `pto.tadds`、`pto.tmuls` | `pto.vmi.vadds`、`pto.vmi.vmuls` | 向量与标量相加、相乘。 |
| `pto.tmin`、`pto.tmax`、`pto.tmins`、`pto.tmaxs` | `pto.vmi.vmin`、`pto.vmi.vmax`、`pto.vmi.vmins`、`pto.vmi.vmaxs` | 向量间逐 lane 取最小、最大，以及向量与标量取最小、最大。 |
| `pto.taddc`、`pto.tsubc`、`pto.taddcs`、`pto.tsubcs` | `pto.vmi.vaddc`、`pto.vmi.vsubc`、`pto.vmi.vaddcs`、`pto.vmi.vsubcs` | 逐 lane 执行 32 位整数加减。加法输出进位掩码，减法输出无借位掩码。后两项还接收相应的输入掩码。 |
| `pto.tmull`、`pto.tmula`、`pto.taxpy` | `pto.vmi.vmull`、`pto.vmi.vmula`、`pto.vmi.vaxpy` | 32 位整数宽乘并返回低、高两部分。乘加到累加器。计算标量乘向量再加另一向量。 |
| `pto.tneg`、`pto.tabs`、`pto.tsqrt` | `pto.vmi.vneg`、`pto.vmi.vabs`、`pto.vmi.vsqrt` | 逐 lane 取负、取绝对值、开平方。 |
| `pto.texp`、`pto.tln`、`pto.texpdif` | `pto.vmi.vexp`、`pto.vmi.vln`、`pto.vmi.vexpdif` | 逐 lane 计算指数、自然对数、减去最大值后的指数。 |
| `pto.trelu`、`pto.tlrelu`、`pto.tprelu` | `pto.vmi.vrelu`、`pto.vmi.vlrelu`、`pto.vmi.vprelu` | ReLU、用标量斜率的 Leaky ReLU、用逐 lane 斜率的 PReLU。 |

### 位运算、比较与选择

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tand`、`pto.tor`、`pto.txor`、`pto.tnot` | `pto.vmi.vand`、`pto.vmi.vor`、`pto.vmi.vxor`、`pto.vmi.vnot` | 在向量寄存器或谓词掩码上逐 lane 执行与、或、异或、取反。 |
| `pto.tandi`、`pto.tori`、`pto.txori`、`pto.tnot` | `pto.vmi.andi`、`pto.vmi.ori`、`pto.vmi.xori`、`pto.vmi.not` | 在整数向量寄存器上逐 lane 执行与、或、异或、取反。 |
| `pto.tshl`、`pto.tshr`、`pto.tshls`、`pto.tshrs` | `pto.vmi.vshl`、`pto.vmi.vshr`、`pto.vmi.vshls`、`pto.vmi.vshrs` | 按向量给出的位数左移、右移，或按标量给出的位数左移、右移。右移考虑数据元素的有符号性。 |
| `pto.tcmpf`、`pto.tcmpi` | `pto.vmi.cmpf`、`pto.vmi.cmpi` | 使用字符串谓词逐 lane 比较两个浮点或整数向量，返回掩码。 |
| `pto.tcmp`、`pto.tcmps` | `pto.vmi.vcmp`、`pto.vmi.vcmps` | 逐 lane 比较向量与向量、向量与标量，返回掩码。 |
| `pto.tselect`、`pto.tsel` | `pto.vmi.select`、`pto.vmi.vsel` | 按掩码逐 lane 在两个值之间选择。 |

### 广播、归约和直方图

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tbroadcast`、`pto.tbrc`、`pto.tgroup_broadcast` | `pto.vmi.broadcast`、`pto.vmi.vbrc`、`pto.vmi.group_broadcast` | 将标量或单 lane 向量广播。统一广播还可从组槽位扩展。分组广播把各槽位的值分送到对应组内。 |
| `pto.tcadd`、`pto.tcmax`、`pto.tcmin` | `pto.vmi.vcadd`、`pto.vmi.vcmax`、`pto.vmi.vcmin` | 在活动 lane 上求和、求最大、求最小，返回标量或紧凑的分组结果。 |
| `pto.treduce_addi`、`pto.treduce_addf` | `pto.vmi.reduce_addi`、`pto.vmi.reduce_addf` | 掩码整数和（按模运算）与浮点和（显式允许重新结合）。 |
| `pto.treduce_maxi`、`pto.treduce_mini`、`pto.treduce_maxf`、`pto.treduce_minf` | `pto.vmi.reduce_maxi`、`pto.vmi.reduce_mini`、`pto.vmi.reduce_maxf`、`pto.vmi.reduce_minf` | 掩码整数最大、整数最小、浮点最大、浮点最小归约。 |
| `pto.tgroup_reduce_addi`、`pto.tgroup_reduce_maxi`、`pto.tgroup_reduce_mini` | `pto.vmi.group_reduce_addi`、`pto.vmi.group_reduce_maxi`、`pto.vmi.group_reduce_mini` | 在各固定逻辑组内执行整数求和、求最大、求最小。 |
| `pto.tgroup_reduce_addf`、`pto.tgroup_reduce_maxf`、`pto.tgroup_reduce_minf` | `pto.vmi.group_reduce_addf`、`pto.vmi.group_reduce_maxf`、`pto.vmi.group_reduce_minf` | 在各固定逻辑组内执行浮点求和、求最大、求最小。 |
| `pto.tdhist`、`pto.tchist` | `pto.vmi.vdhist`、`pto.vmi.vchist` | 对按无符号解释的 8 位输入统计分布直方图、半轴累积直方图。 |

### 类型转换与数据重排

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tcvt` | `pto.vmi.vcvt` | 统一的逐 lane 数值类型转换。 |
| `pto.textf`、`pto.ttruncf`、`pto.tfptosi`、`pto.tfptoui`、`pto.tsitofp` | `pto.vmi.extf`、`pto.vmi.truncf`、`pto.vmi.fptosi`、`pto.vmi.fptoui`、`pto.vmi.sitofp` | 浮点扩宽、浮点窄化、浮点转有符号整数、浮点转无符号整数、有符号整数转浮点。 |
| `pto.textsi`、`pto.textui`、`pto.ttrunci` | `pto.vmi.extsi`、`pto.vmi.extui`、`pto.vmi.trunci` | 整数符号扩展、零扩展、饱和窄化。 |
| `pto.tbitcast`、`pto.tinterpret_cast` | `pto.vmi.bitcast`、`pto.vmi.vinterpret_cast` | 保持位模式，按另一向量元素类型重新解释。 |
| `pto.tdeinterleave_extf` | `pto.vmi.deinterleave_extf` | 把打包 BF16 输入的偶数、奇数 lane 分别扩宽为两个 f32 向量。 |
| `pto.tunzip`、`pto.tzip` | `pto.vmi.vunzip`、`pto.vmi.vzip` | 把每个元素拆为低半和高半，或将两半组合成完整元素。 |
| `pto.tintlv`、`pto.tdintlv` | `pto.vmi.vintlv`、`pto.vmi.vdintlv` | 把两个向量逐 lane 交织，或把交织的向量按奇偶 lane 分开。 |
| `pto.tchannel_split`、`pto.tchannel_merge` | `pto.vmi.channel_split`、`pto.vmi.channel_merge` | 拆分交织的逻辑通道，或交织合并逻辑通道。 |
| `pto.tcompress`、`pto.tselr` | `pto.vmi.compress`、`pto.vmi.vselr` | 把掩码选中的 lane 紧凑排列，或按寄存器中的动态索引选择 lane。 |

### 布局与物理表示（编译器内部操作）

| 短名 | 规范名 | 用途 |
| --- | --- | --- |
| `pto.tensure_layout`、`pto.tensure_mask_layout`、`pto.tensure_mask_granularity` | `pto.vmi.ensure_layout`、`pto.vmi.ensure_mask_layout`、`pto.vmi.ensure_mask_granularity` | 分别使数据布局、掩码布局、掩码粒度符合目标结果类型。 |
| `pto.tunpack`、`pto.tpack` | `pto.vmi.unpack`、`pto.vmi.pack` | 将 VMI 逻辑值拆为物理组成部分，或从物理组成部分构造逻辑值。 |
