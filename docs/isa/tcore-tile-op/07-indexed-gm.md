# 7. 索引 GM

> **类别：** GM 字节偏移索引 Gather / Scatter、访问范围声明与掩码填充

本章介绍 5 个非连续全局内存（GM）索引访存算子：`indexed_byte_range`、`mgather`、`mgather.mask`、`mscatter` 和 `mscatter.mask`。若需将元素索引转换为 64 位字节偏移，配合 [第 3 章 `pto.tcore.tlea`](03-address-and-blocks.md#ptotcoretlea) 使用；原子读改写类 GM 索引算子见 [第 8 章 原子](08-atomics.md)。

---

## 7.0 公共索引访存协议

- **基址与字节偏移：** 所有 `mgather*` / `mscatter*` 从 GM 视图 `%base` 指针出发，以索引 Tile `%indices` 中每个 lane 的**有符号/无符号字节位移**寻址 `base + offset[r, c]`（不按元素尺寸缩放；带符号 32 位索引做符号扩展，无符号索引做零扩展）。
- **索引 Tile 约束：**
  - 存储域与布局须为 `local`，布局与载荷 Tile 一致，支持 `row_major`、`m16`、`m32`（**不支持 `n8` 与 `shared`**）；
  - 索引 dtype 须属于 `{i32, ui32, i64, ui64}`；
  - 维度受 16 位 `B.DIM` 限制：`indices.cols <= 65535` 且 `indices.validRows <= 65535`。
- **4-bit 打包载荷（`s4x2` / `u4x2` / `f4E2M1x2` / `f4E1M2x2` / `hif4x2`）：**
  - 每 1 个索引字节对应 1 字节 GM 载荷，即 **2 个连续 4-bit 逻辑元素**；
  - 因此 4-bit 载荷 Tile 的 `validCols` 必须为**偶数**，且 `indices.validCols == payload.validCols / 2`（非打包 ≥ 8-bit 载荷则 `indices.validCols == payload.validCols`）。
- `mgather` 和 `mgather.mask` 按分片实际有效行列检查载荷、索引和掩码的对应关系。相同的动态尺寸可共用一个 SSA 值，4-bit 打包载荷的两倍列数关系需要在编译时可证。
- **访问范围 `!pto.tcore.indexed_byte_range`：**
  - 可选 `range(%r)` 子句传入由 `pto.tcore.indexed_byte_range` 创建的闭区间 `[min, max]`（有符号 64 位字节位移），声明所有活跃访问起点的合法非回绕地址包络；不是元素个数，也不改变行步长。
- **掩码操作数（`mgather.mask` / `mscatter.mask`）：**
  - 支持两种形式：
    1. `local` 的 `ui8` 数值 Tile（或 `read_view` / `reinterpret_view`），只接受 0（禁用）或 1（活跃）；
    2. CUBE 布局（`m16` / `m32`，**不支持 `row_major`**）的 `!pto.tcore.predicate_ref` 或其 `read_view`；
  - 掩码必须与 `%indices` 同布局、同 `validRows`、同 `validCols`。
- **填充属性 `pad = #pto.tcore<...>`（仅 `mgather` / `mgather.mask`）：**
  - 可选值：`#pto.tcore<zero>`、`#pto.tcore<max>`、`#pto.tcore<min>`、`#pto.tcore<null>`（省略时使用 C++ API 默认 `Null`）；
  - 成功的索引加载定义整个目标，包括未启用的 lane 和物理尾区。因此后续 `tpermute` 可以选择 CELL 尾字节。此处 `zero`/`null` 写零，`max`/`min` 写该 dtype 的最大或最小有限值（E8M0 最小值为原始字节 0，E2M1 极值为 ±6）；活跃 lane 的非法越界 offset 仍会报错。

---

## `pto.tcore.indexed_byte_range`

- **语法：**

```mlir
%range = pto.tcore.indexed_byte_range %min, %max
```

- **语义：** 构造一个有符号 64 位闭区间字节位移范围对象 `pto::IndexedByteRange{min, max}`，供 `mgather*` / `mscatter*` 的可选 `range(%r)` 子句使用。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `min` | 操作数 | `i64` | 最小允许字节位移（含，按有符号 64 位解释） |
| `max` | 操作数 | `i64` | 最大允许字节位移（含，按有符号 64 位解释） |
| `range` | 结果 | `!pto.tcore.indexed_byte_range` | 字节位移范围描述符（纯值，无副作用） |

**约束：**

- 两个操作数均为 `i64`（可为函数入口动态 `i64` 或 `arith.constant : i64`，支持负位移）。
- 若 `%min` 与 `%max` 均为编译期常量，必须满足有符号比较 `min <= max`。

**C++ Lowering（PTO-C）：**

- 保留有符号 64 位语义（对按无符号位模式发射的 `i64` 常量插入 `static_cast<int64_t>`），构造 `pto::IndexedByteRange{lo, hi}`。

**示例：**

```mlir
%lo = arith.constant -16 : i64
%hi = arith.constant 64 : i64
%r = pto.tcore.indexed_byte_range %lo, %hi
```

---

## `pto.tcore.mgather`

- **语法：**

```mlir
pto.tcore.mgather ins(%src, %indices : !GMView, !IdxTile)
                 [range(%r)]
                 outs(%dst : !DstTile)
                 [{pad = #pto.tcore<zero|max|min|null>}]
```

- **语义：** 无掩码索引聚集加载。对 `%indices` 有效区域内每个位置 $(r, c)$，从地址 `base + indices[r, c]` 读取同 dtype 载荷写入 `%dst[r, c]`（4-bit 打包类型每索引读取 1 字节写入 `dst[r, 2c..2c+1]`）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view` | GM 基址视图（仅需基址与匹配 dtype） |
| `indices` | 操作数 | `ReadTile` | 字节偏移索引 Tile（`i32`/`ui32`/`i64`/`ui64`） |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选访问字节位移范围 |
| `dst` | 操作数（输出） | `WriteTile` | Local 目标载荷 Tile 或写分片 |
| `pad` | 可选属性 | `TmaPadAttr` | 可选填充模式 `#pto.tcore<zero>`、`#pto.tcore<max>`、`#pto.tcore<min>`、`#pto.tcore<null>`，省略时默认 `Null` |

**约束：**

- **存储域与布局：** `%dst` 与 `%indices` 均为 `local`，同布局且属于 `{row_major, m16, m32}`（不支持 `n8`）。
- **元素类型：** 支持全部 27 种 TCore dtype，且 `%src` 与 `%dst` 的 dtype 严格相同；`%indices` 为 `{i32, ui32, i64, ui64}`。
- **形状：** `indices.validRows == dst.validRows`；非打包类型要求 `indices.validCols == dst.validCols`，4-bit 打包类型要求 `dst.validCols` 为偶数且 `indices.validCols == dst.validCols / 2`；`indices.cols, indices.validRows <= 65535`。
- **禁止 alias：** `%dst` 不得与 `%indices` 重叠。

**C++ Lowering（PTO-C）：**

- 省略 `pad`：`MGATHER(dst, src, indices[, range])`；
- 显式 `pad`：`MGATHER<TileTemplateArg<D>, TileTemplateArg<I>, G, ptoas_tcore::TmaPadValue::<Mode>>(dst, src, indices[, range])`（模板参数中 GM 类型 `G` 在最后，实参中 `src` 紧跟 `dst` 之后）。

**示例：**

```mlir
!GM = !pto.tcore.partition_tensor_view<1x7xf32>
!Idx = !pto.tcore.tile_buf<local, 3x6xi32, valid=2x5>
!Dst = !pto.tcore.tile_buf<local, 4x8xf32, valid=2x5>
pto.tcore.mgather ins(%base, %idx : !GM, !Idx) range(%r) outs(%dst : !Dst) {pad = #pto.tcore<zero>}
```

---

## `pto.tcore.mgather.mask`

- **语法：**

```mlir
pto.tcore.mgather.mask ins(%src, %indices, %mask : !GMView, !IdxTile, !MaskTile)
                      [range(%r)]
                      outs(%dst : !DstTile)
                      [{pad = #pto.tcore<zero|max|min|null>}]
```

- **语义：** 带掩码的 GM 索引聚集加载。仅对 `%mask[r, c]` 为活跃的 lane 从 `base + indices[r, c]` 读取 GM 载荷写入 `%dst`；非活跃 lane 不访问 GM，并按 `pad` 属性写入对应填充值。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view` | GM 基址视图 |
| `indices` | 操作数 | `ReadTile` | 字节偏移索引 Tile（`i32`/`ui32`/`i64`/`ui64`） |
| `mask` | 操作数 | `ReadTile`（`ui8`）或 CUBE `predicate_ref` / 谓词 `read_view` | 逐 lane 活跃掩码 |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `WriteTile` | Local 目标载荷 Tile 或写分片 |
| `pad` | 可选属性 | `TmaPadAttr` | 可选填充模式 `#pto.tcore<zero>`、`#pto.tcore<max>`、`#pto.tcore<min>`、`#pto.tcore<null>`，省略时默认 `Null` |

**约束：**

- 继承 `mgather` 的全部布局、dtype、4-bit 打包与索引维度约束。
- **掩码类型：** 非谓词掩码必须为 `ui8`；谓词掩码必须为 CUBE 布局（`m16` / `m32`，不可为 `row_major`）。掩码须与 `%indices` 同布局、同 `(validRows, validCols)`。
- **禁止 alias：** `%dst` 不得与 `%indices` 或 `%mask` 重叠。

**C++ Lowering（PTO-C）：**

- 省略 `pad`：`MGATHER_MASK(dst, src, indices, mask[, range])`；
- 显式 `pad`：`MGATHER_MASK<TileTemplateArg<D>, TileTemplateArg<I>, TileTemplateArg<M>, G, ptoas_tcore::TmaPadValue::<Mode>>(dst, src, indices, mask[, range])`。

**示例：**

```mlir
!GM = !pto.tcore.partition_tensor_view<1x7xf32>
!Idx = !pto.tcore.tile_buf<local, 3x6xi64, valid=2x5>
!Mask = !pto.tcore.tile_buf<local, 4x10xui8, valid=2x5>
!Dst = !pto.tcore.tile_buf<local, 4x8xf32, valid=2x5>
pto.tcore.mgather.mask ins(%base, %idx, %mask : !GM, !Idx, !Mask) range(%r) outs(%dst : !Dst) {pad = #pto.tcore<max>}
```

---

## `pto.tcore.mscatter`

- **语法：**

```mlir
pto.tcore.mscatter ins(%src, %indices : !SrcTile, !IdxTile)
                  [range(%r)]
                  outs(%dst : !GMView)
```

- **语义：** 无掩码 GM 索引散射存储。对 `%indices` 有效区域内每个位置 $(r, c)$，将 `%src[r, c]`（4-bit 打包类型为 `src[r, 2c..2c+1]` 组成的 1 字节）写入 GM 地址 `base + indices[r, c]`。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | 待写出的 Local 载荷 Tile 或只读视图 |
| `indices` | 操作数 | `ReadTile` | 字节偏移索引 Tile（`i32`/`ui32`/`i64`/`ui64`） |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `!pto.tcore.partition_tensor_view` | 目标 GM 基址视图 |

**约束：**

- **存储域与布局：** `%src` 与 `%indices` 均为 `local`，同布局且属于 `{row_major, m16, m32}`（不支持 `n8`）。
- **元素类型：** 支持全部 27 种 TCore dtype，`%src` 与 `%dst` 的 dtype 必须严格相同；`%indices` 为 `{i32, ui32, i64, ui64}`。
- **形状：** `indices.validRows == src.validRows`；非打包类型 `indices.validCols == src.validCols`，4-bit 打包类型要求 `src.validCols` 为偶数且 `indices.validCols == src.validCols / 2`；`indices.cols, indices.validRows <= 65535`。
- 不支持 `pad` 属性。

**C++ Lowering（PTO-C）：**

- `MSCATTER(dst, src, indices[, range])`。

**示例：**

```mlir
!Src = !pto.tcore.tile_buf<local, 16x8xf32, valid=2x5>
!Idx = !pto.tcore.tile_buf<local, 3x6xi32, valid=2x5>
!GM = !pto.tcore.partition_tensor_view<1x7xf32>
pto.tcore.mscatter ins(%src, %idx : !Src, !Idx) range(%r) outs(%base : !GM)
```

---

## `pto.tcore.mscatter.mask`

- **语法：**

```mlir
pto.tcore.mscatter.mask ins(%src, %indices, %mask : !SrcTile, !IdxTile, !MaskTile)
                       [range(%r)]
                       outs(%dst : !GMView)
```

- **语义：** 带掩码的 GM 索引散射存储。仅对 `%mask[r, c]` 为活跃的 lane 将 `%src` 载荷写入 GM 地址 `base + indices[r, c]`；非活跃 lane 跳过写操作，GM 原值保持不变。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | Local 载荷 Tile 或只读视图 |
| `indices` | 操作数 | `ReadTile` | 字节偏移索引 Tile（`i32`/`ui32`/`i64`/`ui64`） |
| `mask` | 操作数 | `ReadTile`（`ui8`）或 CUBE `predicate_ref` / 谓词 `read_view` | 逐 lane 活跃掩码 |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `!pto.tcore.partition_tensor_view` | 目标 GM 基址视图 |

**约束：**

- 继承 `mscatter` 的全部布局、dtype、4-bit 打包与索引维度约束。
- 掩码要求与 `mgather.mask` 相同（`ui8` 或 CUBE 谓词，与 `%indices` 同布局及有效形状）；不支持 `pad` 属性。

**C++ Lowering（PTO-C）：**

- `MSCATTER_MASK(dst, src, indices, mask[, range])`。

**示例：**

```mlir
!Src = !pto.tcore.tile_buf<local, 4x8xf32, valid=2x5>
!Idx = !pto.tcore.tile_buf<local, 3x6xi64, valid=2x5>
!Mask = !pto.tcore.tile_buf<local, 4x10xui8, valid=2x5>
!GM = !pto.tcore.partition_tensor_view<1x7xf32>
pto.tcore.mscatter.mask ins(%src, %idx, %mask : !Src, !Idx, !Mask) range(%r) outs(%base : !GM)
```
