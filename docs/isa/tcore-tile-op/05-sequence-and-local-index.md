# 5. 序列与 Local 索引

> **类别：** 序列生成、下三角掩码初始化与 Local 按列行索引 Gather/Scatter

本章介绍 4 个面向 Local Tile 的生成与片上索引搬运算子：`tci`、`ttri`、`tgather` 和 `tscatter`。

---

## `pto.tcore.tci`

- **语法：**

```mlir
pto.tcore.tci ins(%start : <T>) outs(%dst : !DstTile)
pto.tcore.tci ins(%start : <T>) outs(%dst : !DstTile) {descending = true}
```

- **语义：** Tile Contiguous Index。生成单行连续递增或递减整数序列写入 `%dst` 的第 0 行有效列（$0 \le c < \text{validCols}$）：
  - `descending = false`（默认）：$\text{dst}[0, c] = \text{start} + c$
  - `descending = true`：$\text{dst}[0, c] = \text{start} - c$

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `start` | 操作数 | `i16` / `i32` / `i64` / `ui16` / `ui32` / `ui64` | 序列起始标量值 |
| `dst` | 操作数（输出） | `WriteTile`（`tile_buf` 或数值 `write_view`） | 目标单行序列 Tile |
| `descending` | 可选属性 | `BoolAttr`（默认 `false`） | `false` 为递增，`true` 为递减 |

**约束：**

- **存储域与布局：** `%dst` 必须为 `local`、`blayout=row_major`，且有效行数 `validRows == 1`（物理行数可大于 1）。
- **列宽上限：** 声明列数 `dst.cols <= 65535`（受 16 位 `B.DIM` 域限制）。
- **元素类型：** `start` 与 `dst` 的 dtype 必须完全一致，且属于 `{i16, i32, i64, ui16, ui32, ui64}`。作为起点的 `i64` 常量按有符号类型传给 `TCI`，作为控制字时保留无符号位模式。
- **Tile 角色：** 角色分析要求 `%dst` 所属分配为 `pto::TileType::Vec`。

**C++ Lowering（PTO-C）：**

- 显式传入模板参数：`TCI<ptoas_tcore::TileTemplateArg<DstCppType>, StartCppType, 0|1>(dst, start)`（CPU-SIM 下 `TileTemplateArg<T>` 为 `T&`，设备头 `#ifdef PTOAS_TCORE_DEVICE` 下为 `T`）。

**示例：**

```mlir
!Seq = !pto.tcore.tile_buf<local, 2x11xi32, valid=1x9>
%d = pto.tcore.alloc_tile : !Seq
pto.tcore.tci ins(%start : i32) outs(%d : !Seq)
pto.tcore.tci ins(%start : i32) outs(%d : !Seq) {descending = true}
```

---

## `pto.tcore.ttri`

- **语法：**

```mlir
pto.tcore.ttri outs(%dst : !DstTile)
```

- **语义：** Tile Triangle。生成单位下三角矩阵（含主对角线为 1，严格上三角为 0）写入 `%dst` 的有效区域：
  $$\text{dst}[r, c] = \begin{cases} 1, & c \le r \\ 0, & c > r \end{cases}$$

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `dst` | 操作数（输出） | `WriteTile`（`tile_buf` 或数值 `write_view`） | 目标下三角 Tile |

**约束：**

- **存储域与布局：** `%dst` 必须为 `local`、`blayout=row_major`。
- **元素类型：** 仅允许 `{f16, f32, f64, i16, i32, i64, ui16, ui32, ui64}`。
- **Tile 角色：** 无硬性 `Vec` 限制，可按后续消费者自动推导角色。

**C++ Lowering（PTO-C）：**

- `TTRI(dst)`。

**示例：**

```mlir
!Tri = !pto.tcore.tile_buf<local, 4x4xf32>
%tri = pto.tcore.alloc_tile : !Tri
pto.tcore.ttri outs(%tri : !Tri)
```

---

## `pto.tcore.tgather`

- **语法：**

```mlir
pto.tcore.tgather ins(%src, %indices : !SrcTile, !IdxTile) outs(%dst : !DstTile)
```

- **语义：** Local 片上按列行索引聚集。对 `%indices` 有效区域内的每个位置 $(r, c)$，从 `%src` 同一列 $c$ 的第 $\text{indices}[r, c]$ 行取出元素写入 `%dst`：
  $$\text{dst}[r, c] = \text{src}[\text{indices}[r, c],\ c]$$
  运行时要求每个索引值满足 $0 \le \text{indices}[r, c] < \text{src.validRows}$（负整数按无符号越界处理）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | Local 源数据 Tile |
| `indices` | 操作数 | `ReadTile` | Local 行索引 Tile |
| `dst` | 操作数（输出） | `WriteTile` | Local 输出数据 Tile |

**约束：**

- 三个操作数均须为 `local`。`%src` 与 `%indices` 使用 `row_major`，`%dst` 可使用 `row_major`、`m16` 或 `m32`。
- **元素类型：**
  - `%src` 与 `%dst` 的 dtype 必须严格一致，且为非打包类型（位宽 ≥ 8 bit，**不支持 4-bit 打包类型**）；
  - `%indices` 的 dtype 必须属于 `{i16, ui16, i32, ui32, i64, ui64}`。
- **形状匹配：**
  - `indices` 与 `dst` 的有效形状 `(validRows, validCols)` 必须完全一致；
  - `indices.validCols <= src.validCols`（`src` 的行数可与 `dst` 不同）。
- **禁止 alias：** `%dst` 不得与 `%src` 或 `%indices` 重叠。

**C++ Lowering（PTO-C）：**

- `TGATHER(dst, src, indices)`。

**示例：**

```mlir
!Src = !pto.tcore.tile_buf<local, 6x7xf32, valid=4x5>
!Idx = !pto.tcore.tile_buf<local, 3x5xi16>
!Dst = !pto.tcore.tile_buf<local, 4x7xf32, valid=3x5>
pto.tcore.tgather ins(%src, %idx : !Src, !Idx) outs(%dst : !Dst)
```

---

## `pto.tcore.tscatter`

- **语法：**

```mlir
pto.tcore.tscatter ins(%src, %indices : !SrcTile, !IdxTile) outs(%dst : !DstTile)
```

- **语义：** Local 片上按列行索引散射。先将 `%dst` 清零，再对 `%indices` 有效区域内每个位置 $(r, c)$，把 `%src[r, c]` 写入 `%dst` 同一列 $c$ 的第 $\text{indices}[r, c]$ 行：
  $$\text{dst}[\text{indices}[r, c],\ c] = \text{src}[r, c]$$
  运行时要求所有索引落在 $[0, \text{dst.validRows})$ 内，且同列不得向同一目标行重复写入。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | Local 待散射数据 Tile |
| `indices` | 操作数 | `ReadTile` | Local 目标行索引 Tile |
| `dst` | 操作数（输出） | `WriteTile` | Local 散射目标 Tile |

**约束：**

- **存储域与布局：** 三个操作数均必须为 `local`、`blayout=row_major`。
- **元素类型：**
  - `%src` 与 `%dst` 的 dtype 必须严格一致，且为非打包类型（位宽 ≥ 8 bit）；
  - `%indices` 的 dtype 必须属于 `{i16, ui16, i32, ui32, i64, ui64}`。
- **形状匹配：**
  - `indices` 与 `src` 的有效形状 `(validRows, validCols)` 必须完全一致；
  - `indices.validCols == dst.validCols` 且 `src.validRows <= dst.validRows`。源行过多时，同一列必有重复目标或越界索引，因此在 IR 校验时拒绝。具体索引值仍由运行时检查。
- **禁止 alias：** `%dst` 不得与 `%src` 或 `%indices` 重叠。

**C++ Lowering（PTO-C）：**

- `TSCATTER(dst, src, indices)`。

**示例：**

```mlir
!Src = !pto.tcore.tile_buf<local, 4x7xf32, valid=3x5>
!Idx = !pto.tcore.tile_buf<local, 6x6xui64, valid=3x5>
!Dst = !pto.tcore.tile_buf<local, 8x6xf32, valid=6x5>
pto.tcore.tscatter ins(%src, %idx : !Src, !Idx) outs(%dst : !Dst)
```
