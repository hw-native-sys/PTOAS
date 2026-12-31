# TCore Tile IR 与 PTO-C 0.60

基础分支包含 GM 分块、Local 访存、序列、重排、重解释和基础矩阵乘。通信与 Shared、索引访存和矩阵变体分别扩展该基础。下文中的索引字节范围、权重和矩阵属性由各扩展分支注册。各分支以其 ODS 注册的接口为准。完整编译链见 [前端设计](../../designs/tcore-independent-ir-design.md)。

## 类型与属性定义

### 元素类型

TCoreIR 支持 **27 种元素类型**。其中 15 种使用 MLIR 内置类型，包括 `i8`、`ui8`、`i16`、`ui16`、`i32`、`ui32`、`i64`、`ui64`、`f16`、`bf16`、`f32`、`f64`、`tf32`、`f8E4M3FN` 和 `f8E5M2`。其余 12 种按下表映射。

| TCoreIR 自定义元素类型 | PTO-C 类型 | 用途与存储 |
| --- | --- | --- |
| `!pto.tcore.hf32`、`!pto.tcore.hif8` | `__hf32`、`__hif8` | HiFloat 数据，分别占 32 位和 8 位 |
| `!pto.tcore.f8E8M0` | `__fp8_e8m0` | MX 分组缩放因子，每个占 1 字节 |
| `!pto.tcore.f8E6M2`、`!pto.tcore.rcpE6M2` | `__fp8_e6m2`、`__fp8_rcpe6m2` | E6M2 数据和倒数编码，每个占 1 字节 |
| `!pto.tcore.f6E3M2`、`!pto.tcore.f6E2M3` | `__fp6_e3m2`、`__fp6_e2m3` | 6 位浮点数，每个占 1 字节 |
| `!pto.tcore.s4x2`、`!pto.tcore.u4x2` | `__int4x2`、`__uint4x2` | 有符号和无符号 4 位整数，每字节 2 个元素 |
| `!pto.tcore.f4E2M1x2`、`!pto.tcore.f4E1M2x2`、`!pto.tcore.hif4x2` | `__fp4_e2m1x2`、`__fp4_e1m2x2`、`__fp4_hif4x2` | 4 位浮点数，每字节 2 个元素 |

4 位打包类型的存储名保留 `x2`，目标指令使用 `S4`、`U4`、`E2M1`、`E1M2`、`HiF4`。`f8E8M0` 对应指令类型 `UE8M0`。

### Tile、视图与范围类型

下表用 `%变量名 : 类型` 表示 IR 中的值，`!Tile` 是 `%src` 的类型别名。

| TCoreIR 变量与类型 | Lowering 后的 PTO-C 表达 | 参数含义与约束 |
| --- | --- | --- |
| `%src : !pto.tcore.tile_reg<local, 128x64xf32, valid=65x64, distribution=split>` | `Tile src` | 物理形状为 `128×64`，有效区域为 `65×64`。`distribution` 指定有效行在 Bank 间的分布 |
| `%b : !pto.tcore.tile_reg<shared, 16x16xf16, blayout=row_major>` | `pto::SharedTile<BTile> b` | 按矩阵 B 的用途推导角色，显式指定槽号时校验寄存器类别 |
| `%gm : !pto.tcore.partition_tensor_view<7x5xf32>` | `pto::GlobalTensor<float, Shape, Stride, pto::Layout::ND> gm(base, shape, stride)` | `base` 指向分块首元素，`shape` 描述 7×5 分块，`stride` 指定各维步长 |
| `%view : !pto.tcore.reinterpret_view<!Tile, ui32>` | `auto view = pto::reinterpret_tile<uint32_t>(src)` | 以等位宽的 `ui32` 只读访问 `%src`，不复制数据。返回 `pto::ReinterpretedTileView<uint32_t, Tile>` |
| `%range : !pto.tcore.indexed_byte_range` | `pto::IndexedByteRange range{min, max}` | `%min`、`%max` 为 `i64`，限定访问起点相对 GM 基址的字节位移闭区间 |

- **Local Tile**　示例中的 `Tile` 是 `pto::Tile<...>` 的类型别名。按布局计算所需的 CELL 数，容量从 128 B 起向上取整至 2 的幂。用于矩阵的 Local 寄存器未显式指定 M 布局时，按声明行数选择能容纳它的最小 M4、M8、M16 或 M32。`valid` 省略时取物理形状，显式指定的有效行列数必须为正且不超出物理形状。
- **行分布**　`distribution` 默认 `continuous`，依次填满各 Bank。`split` 尽量均分有效行。上例中四个 Bank 分别存放 `17、16、16、16` 行，改用连续分布则为 `32、32、1、0` 行。视图继承父 Tile 的分布，新建临时 Tile 时明确其分布。
- **Shared Tile**　`BTile` 为 `row_major` 的矩阵 B 类型。S0 表示无源。S1–S23 可存普通数据、矩阵 A、B 及缩放因子。S24–S31（Right）仅存矩阵 B 主数据，禁止转置和 `tmov`。显式槽号用 `pto::SharedTileSlot<Slot, TileT>`。A 在 Local、B 在 Shared 时，第一路用 S0 占位，B 仍绑定第二路。
- **GM 视图**　分块保留原矩阵行步长。每行 8 个元素的矩阵取 `7×5` 分块时，行步长仍为 8。4 位打包数据每行所占字节数向上取整。

### 标量与属性

- **标量**　使用 MLIR 内置类型。64 位控制字按原始位模式传为 `uint64_t`。
- **访存**　`pad` 默认为 `null`，可显式选 `zero`、`max` 或 `min`。`weight_layout` 支持 `ohwi2nk` 和 `oihw2nk`。
- **矩阵**　按模式指定转置、分组、量化和激活参数。`quant` 和 `activation` 接收标量或 Local 参数 Tile。

## Tile 寄存器与访存视图

| TCoreIR Op | PTO-C 表达 | IR 输入 | IR 输出 | 语义 |
| --- | --- | --- | --- | --- |
| `pto.tcore.alloc_tile` | `pto::Tile<...> dst` 或 `pto::SharedTile<TileT> dst` | — | `%dst`（Local 或 Shared） | 按物理形状和存储位置分配单个 Tile 寄存器，初始数据未定义。Shared 数据发布后才能读取 |
| `pto.tcore.partition_view` | `pto::GlobalTensor<...> gm(base, shape, stride)` | GM 源视图 `%base`、偏移 `%offsets`、尺寸 `%sizes`、步长 `%strides` | `%gm`（GM 视图） | 按逻辑元素计算分块起点，保留形状和步长，不搬运数据 |

`ins` 列出输入，`outs` 指定写入目标。`[...]` 表示可选项，`—` 表示无显式操作数。表中带括号的写法表示 PTO-C 目标调用，省略 `pto::` 前缀。单列指令名时仅说明目标语义。

## GM 分块与 Local 搬运

| 操作 | 输入与输出 | 约束 |
| --- | --- | --- |
| `partition_view` | `%gm offsets(%row, %col) sizes(%h, %w) strides(%pitch)` 返回新 GM 视图 | 坐标为 i64，按元素计数。省略 `strides` 时继承父视图行距。显式行距只能等于父视图行距或为零，零表示所有行共用分块首地址。4 位数据要求列起点字节对齐 |
| `tload` | `ins(%gm : !G) outs(%dst : !T)` | 有效形状与 GM 形状、元素类型匹配。Split 只接受零填充。连续分布的 CUBE 可指定 `{pad = #pto.tcore<zero>}` |
| `tstore` | `ins(%src : !T) outs(%gm : !G)` | 只读 Local 的有效区域，读取前须已初始化 |
| `tmov` | `ins(%src : !S) outs(%dst : !D)` | Local 直接搬运要求相同类型、不同寄存器。无源无目标的 `pto.tcore.tmov` 降为 `TMOV_PAD()` |
| `tprefetch` | `ins(%gm, %cols, %rows : !G, ui32, ui32)` | 每个省略的尺寸默认为 1。将非幂次列宽或超出指令字段的矩形拆成预取请求，保留行距 |

```mlir
!Base = !pto.tcore.partition_tensor_view<8x8xf32>
!G = !pto.tcore.partition_tensor_view<7x5xf32>
!T = !pto.tcore.tile_reg<local, 8x8xf32, valid=7x5>
module attributes {pto.target_arch = "tcore"} {
  func.func @copy_window(%in: !Base, %out: !G, %row: i64) {
    %col = arith.constant 2 : i64
    %h = arith.constant 7 : i64
    %w = arith.constant 5 : i64
    %part = pto.tcore.partition_view %in offsets(%row, %col) sizes(%h, %w) : !Base -> !G
    %t = pto.tcore.alloc_tile : !T
    pto.tcore.tload ins(%part : !G) outs(%t : !T)
    pto.tcore.tstore ins(%t : !T) outs(%out : !G)
    return
  }
}
```

对 `row=1`、父行距 8 的调用，首元素偏移为 10，最后一行从偏移 58 开始。传入 `row=2` 时 7 行超出父视图，动态检查在访问前失败。

显式非零行距按直接父视图校验，包含行尾填充。父视图为 4×4、行距为 4 时，2×4 子视图指定行距 16 会使第二行从父视图以外开始。生成的代码在构造子视图前拒绝该调用。即使行距 12 仍落在缓冲区内，也会改变父视图的行映射，同样会被拒绝。

## 序列、索引与重排（7 个）

| TCoreIR Op | PTO-C 接口或目标指令 | IR 输入（存储位置或类型） | IR 输出 | 语义 |
| --- | --- | --- | --- | --- |
| `pto.tcore.tci` | `TCI` | `[%start]`（目标元素类型），`[%step2d]`（64 位控制字） | `%dst`（Local） | 按 `start + 行号 × 行步长 + 列号 × 列步长` 生成序列 |
| `pto.tcore.tlea` | `TLEA(offsets, idx, bits)` | `%idx`（Local，S32、U32、S64 或 U64），`%bits`（U32） | `%offsets`（Local U64） | 将逻辑元素索引按元素位宽转换成字节位移 |
| `pto.tcore.tpack` | `TPACK(dst, src0, src1, ctrl)` | `%src0`、`%src1`（Local CUBE），`%ctrl`（U64） | `%dst`（Local U32） | 按控制字从两路数据中选取字节并拼接 |
| `pto.tcore.tunpack` | `TUNPACK(dst, src, ctrl)` | `%src`（Local CUBE），`%ctrl`（U64） | `%dst`（Local U32） | 按控制字提取指定字节字段并零扩展 |
| `pto.tcore.tpermute` | `TPERMUTE(dst, src0, src1, idx)` | `%src0`、`%src1`（Local CUBE），`%idx`（Local U8） | `%dst`（Local） | 在 CELL 内按字节索引从两个源中选取数据并重排 |
| `pto.tcore.tshuffle` | `TSHUFFLE` | `%src`（Local CUBE），`%controls`（Local U32），`%ctrl`（U64） | `%dst`（Local） | 根据控制 Tile 在行段内选取源行，将同列数据写入目标 |
| `pto.tcore.reinterpret_tile` | `reinterpret_tile<NewDType>(src)` | `%src`（Local） | `%view`（只读视图） | 用等位宽元素类型访问同一份数据，保持原始位模式 |

- **序列生成**　`tci` 支持 S8、S16、S32、FP16、BF16、FP32。`%start` 默认为 0。`%step2d` 的高、低 32 位分别指定行、列步长，各取 −1、0 或 1。默认步长为 `(0, 1)`，显式传 0 时为 `(0, 0)`。
- **行段重排**　`tshuffle` 的数据源、U32 控制 Tile 和目标使用相同的 M 布局。源与目标类型、有效形状一致，控制 Tile 按物理字选行，`%ctrl` 指定模式、段宽和越界处理。`tshuffle`、`tpack`、`tunpack` 的 64 位输入仅支持 M32。

`tpack` 控制字低两字节是两路前缀的字节数，总和不超过 4。`tunpack` 低字节是起点，下一字节是字节数，选取范围须在源行最后一个有效字内。`tpermute` 可以引用同一输入两次，索引不能别名数据，部分 CELL 须有已定义的填充。控制 Tile 与数据 Tile 的物理 CELL 计数必须相等。

## 基础矩阵乘

`tmatmul ins(%a, %b : !A, !B) outs(%d : !D)` 使用三个不同角色，A 和 B 的 M 布局独立推导，D 沿用 A 的 M 布局。按有效形状检查 `[M,K] × [K,N] → [M,N]`，输出不能别名任一输入。基础实现支持 f16 或 f32 输入、f32 输出。

## 发射边界

0.60 头文件中的普通 TLOAD/TSTORE 仅支持 8 至 64 位的行主序和 M 布局。逻辑 4 位类型和 N8 在 IR 中保留，直接搬运会触发发射诊断。M32 的 64 位元素跨两个 CELL，行洗牌按两个 32 位字分别选行。CPU-SIM 兼容层仅处理这个寄存器的字视图，不切分 Tile。

## 回归入口

| 文件 | 观察点 |
| --- | --- |
| `partition.pto`、`partition-invalid.pto` | 继承、广播、显式行距匹配、嵌套行距冲突、静态越界和不对齐 |
| `tci.pto`、`tci-invalid.pto` | 六种目标类型、默认步长、非法有符号步长 |
| `tlea.pto`、`tlea-invalid.pto` | U64 输出、索引类型、U32 元素位宽 |
| `rearrange.pto`、`rearrange-invalid.pto` | 控制字、尾字节、形状、别名、布局 |
| `matmul.pto`、`matmul-060.pto` | 角色推导、尾块、超出设备单个 Local M 寄存器行数的发射诊断 |
