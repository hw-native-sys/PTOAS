# 6. 重排

> **类别：** CUBE 字节/字级打包、解包、置换、行段混洗与通用寄存器写入 Tile

本章介绍 5 个面向 Local CUBE（`m16` / `m32`）Tile 的底层字节与行重排算子：`tpack`、`tunpack`、`tpermute`、`tshuf` 与 `tgpr2t`。

---

## 6.0 公共 CUBE 字节与 Raw Word 定义

M32 的 64 位数据采用双 CELL。对只涉及整块加载、搬运、重解释、重排和存储的链，设备端可以使用同容量的 U32 描述符，物理列和有效列均加倍。此映射保留原位型、GM 指针 ABI 和字节行距。每次写入独立分析。若这份数据参与有类型的运算（如 `tadd`），或链中包含 Reader/Writer 分片，设备端保留原生 64 位调用，需要支持该重载的 SDK。CPU-SIM 在重排前后按分片的 CELL 偏移和容量复制 U32 数据。

`tpack`、`tunpack` 和 `tshuf` 允许动态 CELL 偏移。显式指定分片的有效行列时，编译器必须能证明它们与 Part 声明的有效尺寸相同。64 位 `tpermute` 的目的分片也有这一要求，避免 U32 临时 Tile 读取窗口外的索引。

本章 5 个算子均运行在 **Local `blayout=m16` 或 `blayout=m32`** 上（不支持 `row_major`、`n8` 与 `shared`），且涉及以下统一计量：

- **每行有效字节数（`rowBytes`）：** $\lceil \text{validCols} \times \text{bitWidth} / 8 \rceil$
- **每行 Raw Word 数（`rawWords`）：** $\lceil \text{rowBytes} / 4 \rceil$（每 4 字节为 1 个 raw word）
- **单 CELL 行数与字节宽：**
  - `m16`：每 CELL 16 行 × 8 字节/行
  - `m32`：每 CELL 32 行 × 4 字节/行
- **通用约束：** 除 `tgpr2t` 无 tile 输入外，其余 4 个算子的所有 tile 操作数必须位于 `local`、具有相同的 `blayout`（`m16` 或 `m32`）与相同的 `validRows`，且输出 `%dst` 不得与任何输入 tile（含控制/索引 tile）alias。

---

## `pto.tcore.tpack`

- **语法：**

```mlir
pto.tcore.tpack ins(%src0, %src1, %control : !Src0Tile, !Src1Tile, ui64|i64) outs(%dst : !DstTile)
```

- **语义：** 按 4 字节 raw word 粒度，将 `%src0` 每个 word 的前 `left` 字节与 `%src1` 对应 word 的前 `right` 字节依次拼接为输出 word 的低位字节，剩余字节补零：
  - 控制字编码：`left = control[7:0]`、`right = control[15:8]`、`control[63:32] == 0`；
  - 对每行每个 raw word $w$ 及字节位置 $p \in \{0,1,2,3\}$：
    $$\text{dstByte}[w, p] = \begin{cases} \text{src0Byte}[w, p], & p < \text{left} \\ \text{src1Byte}[w, p - \text{left}], & \text{left} \le p < \text{left} + \text{right} \\ 0, & p \ge \text{left} + \text{right} \end{cases}$$

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src0` | 操作数 | `ReadTile` | 第一源数据 Tile（Local `m16`/`m32`） |
| `src1` | 操作数 | `ReadTile` | 第二源数据 Tile（与 `src0` 同布局、同 `validRows`、同 `rawWords`） |
| `control` | 操作数 | 动态 `ui64` 或常量 `i64` | 字节选择控制字：`left = [7:0]`，`right = [15:8]` |
| `dst` | 操作数（输出） | `WriteTile` | 无符号整型载体目标 Tile |

**约束：**

- **源元素类型：** `%src0` 与 `%src1` 须为非打包类型（8/16/32-bit；64-bit 仅允许 `m32`），二者 dtype 可不同，但每行 `rawWords` 必须相等。
- **目标类型与列宽：** `%dst` 须为无符号整型载体 `ui8`、`ui16`、`ui32`（`m32` 额外支持 `ui64`，此时 `rawWords` 必须为偶数），且满足：
  $$\text{dst.validCols} \times \text{sizeof}(\text{dst}) = \text{rawWords}(\text{src0}) \times 4$$
- 校验器检查常量，生成的代码在调用前检查动态控制字。两者均须满足 `control[63:32] == 0`、`1 <= left <= 3`、`1 <= right <= 3`、`left + right <= 4`，且末 word 不超出有效源字节：`(rawWords - 1) * 4 + left <= rowBytes(src0)` 且 `(rawWords - 1) * 4 + right <= rowBytes(src1)`。

**C++ Lowering（PTO-C）：**

- `TPACK(dst, src0, src1, control)`。

**示例：**

```mlir
!A = !pto.tcore.tile_buf<local, 3x7xui8, blayout=m16>
!B = !pto.tcore.tile_buf<local, 3x3xui16, blayout=m16>
!D = !pto.tcore.tile_buf<local, 3x4xui16, blayout=m16>
// left=2, right=2 => 0x0202 = 514
%ctrl = arith.constant 514 : i64
pto.tcore.tpack ins(%a, %b, %ctrl : !A, !B, i64) outs(%dst : !D)
```

---

## `pto.tcore.tunpack`

- **语法：**

```mlir
pto.tcore.tunpack ins(%src, %control : !SrcTile, ui64|i64) outs(%dst : !DstTile)
```

- **语义：** 按 4 字节 raw word 粒度，从 `%src` 每个 word 的字节偏移 `offset` 处提取连续 `count` 个字节放置到输出 word 的低位，其余高位字节补零：
  - 控制字编码：`offset = control[7:0]`、`count = control[15:8]`、`control[63:32] == 0`；
  - 对每行每个 raw word $w$ 及字节位置 $p \in \{0,1,2,3\}$：
    $$\text{dstByte}[w, p] = \begin{cases} \text{srcByte}[w, \text{offset} + p], & p < \text{count} \\ 0, & p \ge \text{count} \end{cases}$$

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | 源数据 Tile（Local `m16`/`m32`） |
| `control` | 操作数 | 动态 `ui64` 或常量 `i64` | 字节提取控制字：`offset = [7:0]`，`count = [15:8]` |
| `dst` | 操作数（输出） | `WriteTile` | 无符号整型载体目标 Tile |

**约束：**

- **源/目标类型与列宽：** 与 `tpack` 相同（`src` 非打包 8/16/32-bit 及 `m32` 上 64-bit；`dst` 为 `ui8/ui16/ui32` 及 `m32` 上偶 `rawWords` 的 `ui64`，满足 `dst.validCols * sizeof(dst) == rawWords(src) * 4`）。
- `control[63:32] == 0`、`count >= 1`、`offset + count <= 4`。当末 word 不足 4 字节时，还须满足 `offset + count <= rowBytes(src) % 4`。例如 2 字节尾部允许 `0x0200`，拒绝 `0x0102`。校验器检查常量，生成的代码在调用前检查动态控制字。

**C++ Lowering（PTO-C）：**

- `TUNPACK(dst, src, control)`。

**示例：**

```mlir
!Src = !pto.tcore.tile_buf<local, 3x4xui32, blayout=m32>
!Dst = !pto.tcore.tile_buf<local, 3x8xui16, blayout=m32>
// offset=2, count=2 => (2 << 8) | 2 = 514
%ctrl = arith.constant 514 : i64
pto.tcore.tunpack ins(%src, %ctrl : !Src, i64) outs(%dst : !Dst)
```

---

## `pto.tcore.tpermute`

- **语法：**

```mlir
pto.tcore.tpermute ins(%src0, %src1, %indices : !DataTile, !DataTile, !IdxTile) outs(%dst : !DataTile)
```

- **语义：** 按 CELL 内单行字节粒度从 `%src0` 和 `%src1` 对应行、对应 CELL 的字节中按 `%indices` 选择字节写入 `%dst`。设单 CELL 行字节宽 $B \in \{8\ (\text{m16}),\ 4\ (\text{m32})\}$，对第 $r$ 行第 $i$ 个字节（所在 CELL 起点 $b = \lfloor i / B \rfloor \cdot B$），设 $k = \text{indices}[r, i]$：
  $$\text{dstByte}[r, i] = \begin{cases} \text{src0Byte}[r,\ b + k], & 0 \le k < B \\ \text{src1Byte}[r,\ b + (k - B)], & B \le k < 2B \end{cases}$$
  运行时若 $k \ge 2B$ 则越界报错。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src0` | 操作数 | `ReadTile` | 第一源数据 Tile（Local `m16`/`m32`） |
| `src1` | 操作数 | `ReadTile` | 第二源数据 Tile（与 `src0`、`dst` 类型完全相同） |
| `indices` | 操作数 | `ReadTile` | `ui8` 字节选择索引 Tile |
| `dst` | 操作数（输出） | `WriteTile` | 输出数据 Tile |

**约束：**

- **数据 Tile 一致性：** `%src0`、`%src1`、`%dst` 的 `TileBufType`（location、layout、dtype、物理 shape 与 valid shape）必须完全一致。
- **索引 Tile 要求：** `%indices` 须为 `local`、同 `blayout`、`ui8` 类型、`validRows == dst.validRows`、`validCols == rowBytes(dst)`，且与 `%dst` 具有相同的物理声明行数 `rows` 与总 CELL 容量（保证步长一致）。
- **禁止 alias：** `%dst` 不得与任何输入重叠，且 **`%indices` 也不得与 `%src0` 或 `%src1` 重叠**。
- **CELL 尾字节**也可能被索引选中。CUBE 的 `tload` 默认补零，显式 `max` 和 `min` 也定义尾部，`null` 不定义尾部。同型 Local 整块 `tmov` 只保留有效行末尾的部分 CELL 填充，不定义后续完整 CELL。若有效行只覆盖部分 CELL，校验器会检查两个源的尾字节是否均已定义。 分片写入按各自覆盖的 CELL 校验，不能借用相邻分片的填充。

**C++ Lowering（PTO-C）：**

- `TPERMUTE(dst, src0, src1, indices)`。

**示例：**

```mlir
!Data = !pto.tcore.tile_buf<local, 3x4xui16, blayout=m16>
!Idx = !pto.tcore.tile_buf<local, 3x8xui8, blayout=m16>
pto.tcore.tpermute ins(%a, %b, %idx : !Data, !Data, !Idx) outs(%dst : !Data)
```

---

## `pto.tcore.tshuf`

- **语法：**

```mlir
pto.tcore.tshuf ins(%src, %controls, %control : !DataTile, !CtrlTile, ui64|i64) outs(%dst : !DataTile)
```

- **语义：** 按 CELL 内行段（width = $2 \ll \text{segment}$）对 `%src` 做跨行混洗。每个 raw word 对应 `%controls` 中的一个 `ui32` 控制字，取其低 5 位作为 `shift`；对行 $r$（段内偏移 $\text{local} = (r \bmod R_{\text{cell}}) \bmod \text{width}$，段基址 $\text{base} = r - \text{local}$），按 `mode` 计算源段内行号 `selected`：
  - `mode = 0`（up）：$\text{local} - \text{shift}$
  - `mode = 1`（down）：$\text{local} + \text{shift}$
  - `mode = 2`（xor）：$\text{local} \oplus \text{shift}$
  - `mode = 3`（idx）：$\text{shift} \bmod \text{width}$
  若 $0 \le \text{selected} < \text{width}$ 且 $\text{base} + \text{selected} < \text{src.validRows}$，读取 $\text{src}[\text{base} + \text{selected},\ c]$；否则按 `boundary` 处理（`0` 保留本行原值 $\text{src}[r, c]$，`1` 写零）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | 源数据 Tile（Local `m16`/`m32`） |
| `controls` | 操作数 | `ReadTile` | `ui32` 行段位移/索引控制 Tile |
| `control` | 操作数 | 动态 `ui64` 或常量 `i64` | 模式控制字：`mode=[7:0]`、`segment=[15:8]`、`boundary=[23:16]`、`[63:32]=0` |
| `dst` | 操作数（输出） | `WriteTile` | 目标数据 Tile（与 `src` 类型完全一致） |

**约束：**

- **数据 Tile 一致性：** `%src` 与 `%dst` 的 `TileBufType` 必须完全一致。
- **控制 Tile 要求：** `%controls` 须为 `local`、同 `blayout`、`ui32` 类型、`validRows == dst.validRows`、`validCols == rawWords(dst)`，且与 `%dst` 具有相同的物理声明行数 `rows` 与 CELL 容量。
- **控制字常量校验：**
  - `control[63:32] == 0`，忽略 `[31:24]`；
  - `mode ∈ {0, 1, 2, 3}`、`boundary ∈ {0, 1}`；
  - `segment ∈ {0, 1, 2, 3, 4}` 且段宽 `2 << segment <= cellRows`（因此 `m16` 最大 `segment = 3` 即宽 16，`m32` 最大 `segment = 4` 即宽 32）。
- **禁止 alias：** `%dst` 不得与 `%src` 或 `%controls` 重叠。

**C++ Lowering（PTO-C）：**

- `TSHUF(dst, src, controls, control)`。M32 的 64 位元素占两个 32 位 word，高低半部独立选择源行。

**示例：**

```mlir
!Data = !pto.tcore.tile_buf<local, 5x2xui16, blayout=m32>
!Ctrl = !pto.tcore.tile_buf<local, 5x1xui32, blayout=m32>
// mode=2(xor), segment=2(width=8), boundary=1(zero) => 0x010202
%word = arith.constant 66050 : i64
pto.tcore.tshuf ins(%src, %ctrls, %word : !Data, !Ctrl, i64) outs(%dst : !Data)
```

---

## `pto.tcore.tgpr2t`

- **语法：**

```mlir
pto.tcore.tgpr2t ins(%g0, %g1, %g2, %g3 : <T0>, <T1>, <T2>, <T3>) outs(%dst : !DstTile)
```

- **语义：** 将 4 个 64 位通用寄存器标量（共 256 bit 位平面）按 CUBE 单 CELL 规则解包写入 1 个完整的 `ui8` CUBE CELL（`m16` 有效 `16x8` 或 `m32` 有效 `32x4`）。设单 CELL 行数 $R \in \{16, 32\}$，前 $32 / R$ 列（`m16` 为前 2 列共 16 个 bit 平面，`m32` 为第 0 列共 8 个 bit 平面）由 `%g0..%g3` 的对应位打包成字节，其余有效列补零：
  - 对 $c < 32 / R$、$\text{bit} \in [0, 7]$，令 $\text{plane} = 8c + \text{bit}$、$k = 64 / R$，则第 $\text{bit}$ 位取自 `words[plane / k]` 的第 `(plane % k) * R + r` 位。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `g0`, `g1`, `g2`, `g3` | 操作数 | 各自独立为动态 `ui64` 或常量 `i64` | 4 个 64 位 GPR 位平面标量输入 |
| `dst` | 操作数（输出） | `WriteTile`（`tile_buf` 或数值 `write_view`） | `ui8` 单 CELL 目标 Tile |

**约束：**

- **存储域与布局：** `%dst` 必须为 `local`，布局为 `m16` 或 `m32`。
- **元素类型与有效形状：** `%dst` 的 dtype 必须为 `ui8`，且有效形状必须严格为整 CELL 尺寸：
  - `blayout=m16`：`valid = 16x8`
  - `blayout=m32`：`valid = 32x4`
- **标量操作数：** 4 个标量均须为函数入口 `ui64` 或 `arith.constant : i64`。

**C++ Lowering（PTO-C）：**

- `TGPR2T(dst, g0, g1, g2, g3)`。

**示例：**

```mlir
!CellM32 = !pto.tcore.tile_buf<local, 32x4xui8, blayout=m32>
%ones = arith.constant -1 : i64
%dst = pto.tcore.alloc_tile : !CellM32
pto.tcore.tgpr2t ins(%g0, %ones, %g2, %g3 : ui64, i64, ui64, ui64) outs(%dst : !CellM32)
```
