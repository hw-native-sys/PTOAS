# 4. 传输

> **类别：** Local / Shared / 权重 GM 搬运、Local↔Shared 转换、Core4 PE 间点对点搬运与 GM 预取

本章介绍 TCore 全部 6 个数据传输算子：`tload`（Local、Shared 与连续权重三种形态）、`tload.shared`、`tstore`（Local 与 Shared）、`tmov`（Local↔Local 与 Local↔Shared）、`tprefetch` 和 `gmov`。

整块 `tload` 和 `tstore` 在函数入口检查每个 GM 参数的有符号行距，要求 `row_stride >= GM.cols`。两者均以逻辑元素计数。以 4 位数据为例，5 列和 6 列均占 3 字节，但 6 列视图不能传行距 5。直发和分块 `tprefetch` 都要求行距至少等于本次预取的有效列数，并检查有效矩形落在 GM 视图内。

启用异常的 CPU-SIM 在参数非法时抛出 `std::invalid_argument`，无异常的目标代码调用 `__builtin_trap()`。

---

## 4.0 Shared / Core4 与连续权重公共约定

### `pe_mask` 掩码编码

Core4 包含 4 个 PE（`PE0..PE3`），`pe_mask`（`I32Attr`）按高位优先映射到 4 个比特：

- `PE0 = 8 (0b1000)`、`PE1 = 4 (0b0100)`、`PE2 = 2 (0b0010)`、`PE3 = 1 (0b0001)`；
- 合法的 8 个掩码集合：`{0, 1, 2, 4, 8, 12, 14, 15}`：
  - **零掩码：** `0`（仅允许零掩码的操作可用，整块 Shared `tload` 禁止）；
  - **单 PE 掩码：** `{1, 2, 4, 8}`；
  - **多 PE 协同掩码：** `{12 (PE0..1), 14 (PE0..2), 15 (PE0..3)}`。

### 连续权重视图 `!pto.tcore.weight_view` 与 `#pto.tcore<ohwi2nk|oihw2nk>`

- **类型语法：** `!pto.tcore.weight_view<<elements>, <dtype>>`
  - 表示 GM 上 `<elements>` 个连续权重元素（`elements > 0`，总字节数不超有符号 64 位寻址范围）；
  - 允许元素存储位宽为 8、16 或 32 bit；函数入口展开为裸指针 `T*`。
- **源布局属性 `WeightLayoutAttr`：**
  - `#pto.tcore<ohwi2nk>`（C++ `pto::OHWI2NK`）：按 `(n * KH * KW + spatial) * CI + channel` 索引；
  - `#pto.tcore<oihw2nk>`（C++ `pto::OIHW2NK`）：按 `(n * CI + channel) * KH * KW + spatial` 索引。
- **双 64 位权重参数字（`pto::WeightTLOADParams{shape, start}`）：**
  - `shape`：`[15:0] = CI`、`[31:16] = CO`、`[39:32] = KH`、`[47:40] = KW`，均须为正，且 `[63:48] == 0`；
  - `start`：`[31:0] = n_start`、`[63:32] = k_start`；
  - 通道对齐基数 $C_0 = 256 / \text{bitWidth}$，每个空间位置的 K 段宽度 $\text{paddedCi} = \lceil CI / C_0 \rceil \cdot C_0$；当 $\text{channel} \ge CI$ 时该 lane 补零不读 GM。

---

## `pto.tcore.tload`

- **语法：**

```mlir
// 1. Local 路径
pto.tcore.tload ins(%src : !pto.tcore.partition_tensor_view<RxCxT>)
               outs(%dst : !LocalWriteTile) [{pad = #pto.tcore<max>}]

// 2. Shared 普通 / 分片路径
pto.tcore.tload ins(%src : !pto.tcore.partition_tensor_view<RxCxT>)
               outs(%dst : !SharedWriteTile) {pe_mask = <M> : i32}

// 3. Shared 连续权重路径
pto.tcore.tload ins(%weight : !pto.tcore.weight_view<N, T>)
               weight(%shape, %start : <T0>, <T1>)
               outs(%dst : !SharedTile)
               {weight_layout = #pto.tcore<ohwi2nk|oihw2nk>[, pe_mask = <M> : i32]}
```

- **语义：**
  - **Local 路径：** 从二维 GM 视图加载有效矩形到 Local Tile（或写分片）；CUBE 目标（`m16`/`m32`/`n8`）自动完成 ND→CELL 转换并默认对物理尾区零填充。
  - **Shared 普通/分片路径：** 将二维 GM 视图按 `pe_mask` 发布到整块 Shared Tile 或 Core4 Shared 写分片（`write_view`），完成后标记 Shared Tile 为已发布。
  - **Shared 连续权重路径：** 按 `ohwi2nk` 或 `oihw2nk` 将 4D 卷积权重窗口 `[n_start, n_start + validRows) × [k_start, k_start + validCols)` 解包加载到 Shared `row_major` `[N][K]` Tile，超出 `CI` 的对齐通道补零。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `GMView` 或 `WeightView` | 普通路径须为 `partition_tensor_view`；权重路径须为 `weight_view` |
| `weight_words` | 可选变长操作数 | 2 个控制字（动态 `ui64` 或常量 `i64`） | 仅权重路径使用，依次为 `%shape, %start` |
| `dst` | 操作数（输出） | `WriteTile`（`tile_buf` 或数值 `write_view`） | 目标 Local / Shared Tile 或写分片；权重路径须为完整 Shared `tile_buf` |
| `pad` | 可选属性 | `TmaPadAttr` | 仅 Local CUBE 可指定 `zero`、`max`、`min` 或 `null`，最后一种不定义尾部 |
| `weight_layout` | 可选属性 | `WeightLayoutAttr` | 权重路径必填：`#pto.tcore<ohwi2nk>` 或 `#pto.tcore<oihw2nk>` |
| `pe_mask` | 可选属性 | `I32Attr` | Local 禁止；普通整块 Shared 须为显式单 PE（C++ 代码生成强制显式给出）；Shared 写分片的掩码须满足分片协议；权重路径省略时默认 `1`，显式给出时须为单 PE `{1, 2, 4, 8}` |

**约束：**

- **Local 路径：** CUBE 不支持 HiF4x2，64 位 `n8` 仅允许加载 `ui64` 参数；GM `(rows, cols)` 须等于 `dst` 的 `(validRows, validCols)`，且 dtype 匹配。
- **Shared 整块和分片路径：** 源 GM `(rows, cols)` 须等于目标 **父 Shared Tile** 的 `(validRows, validCols)`，dtype 匹配；整块 Shared 目标只允许单 PE 掩码；C++ 能力检查要求普通 Shared `tload` 必须显式指定 `pe_mask`。
- **Shared 权重路径：**
  - 仅接受完整 `shared` `tile_buf`（`row_major`），物理列宽 `dst.cols` 须为 **2 的幂**，有效列宽 `dst.validCols` 须为 $C_0$ 的倍数；
  - 支持的权重 dtype：`i8/ui8/i16/ui16/i32/ui32`、`f32/tf32/hf32/f16/bf16`、`!pto.tcore.hif8`、`f8E4M3FN/f8E5M2`、`!pto.tcore.f8E8M0`；
  - 常量 `shape` / `start` 校验：`k_start % C0 == 0`、`n_start + validRows <= CO`、`k_start + validCols <= KH * KW * paddedCi`，且二者同为常量时校验实际访问最大元素下标 `< weight_view.elements`。

**C++ Lowering（PTO-C）：**

- Local 默认使用 `TLOAD(dst, src)`，显式填充优先使用 `TLOAD<Pad>(dst, src)`。固定版 CPU-SIM 由适配函数调用底层加载实现，旧设备 SDK 使用 `TLOAD_CUBE<Pad>`。
- Shared 整块或分片：`TLOAD<Mask>(dst, src)`；
- Shared 权重：构造 `pto::WeightTLOADParams{shape, start}` 后调用 `TLOAD<pto::OHWI2NK|pto::OIHW2NK[, Mask]>(dst, weight, params)`。

**示例：**

```mlir
// 1. Local 加载
pto.tcore.tload ins(%gm : !pto.tcore.partition_tensor_view<4x5xf32>)
               outs(%local : !pto.tcore.tile_buf<local, 6x7xf32, valid=4x5>)

// 2. Shared 整块加载
pto.tcore.tload ins(%gm : !pto.tcore.partition_tensor_view<16x32xf16>)
               outs(%shared : !pto.tcore.tile_buf<shared, 16x32xf16>) {pe_mask = 8 : i32}

// 3. Shared 连续权重加载
pto.tcore.tload ins(%w : !pto.tcore.weight_view<256, f16>)
               weight(%shape, %start : ui64, ui64)
               outs(%ws : !pto.tcore.tile_buf<shared, 8x16xf16>)
               {weight_layout = #pto.tcore<oihw2nk>, pe_mask = 8 : i32}
```

---

## `pto.tcore.tload.shared`

- **语法：**

```mlir
%tile = pto.tcore.tload.shared ins(%src : !pto.tcore.partition_tensor_view<RxCxT>)
                              {pe_mask = <M> : i32} -> !pto.tcore.tile_buf<shared, ...>
```

- **语义：** 返回值形式的整块 Shared 加载：由单个指定生产者 PE 从二维 GM 视图 `%src` 加载并直接发布一个新的 `SharedTile` SSA 值（天然支持多代 Shared 流水，不覆盖旧代际）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view<RxCxT>` | 源二维 GM 视图 |
| `pe_mask` | 必填属性 | `I32Attr` | 单生产者 PE 掩码，须属于 `{1, 2, 4, 8}` |
| `tile` | 结果 | `!pto.tcore.tile_buf<shared, ...>` | 新分配并已发布的完整 Shared Tile |

**约束：**

- 结果必须为完整 `shared`（`row_major`）`tile_buf`。
- `pe_mask` 必须严格为单 PE `{1, 2, 4, 8}`（不允许 `0` 或多 PE）。
- `%src` 的 `(rows, cols)` 与 dtype 必须与结果 `tile` 的 `(validRows, validCols)` 及 dtype 匹配（支持全部 27 种 dtype）。
- 产出的 `tile` 立即处于已发布（`Published`）状态。

**C++ Lowering（PTO-C）：**

- `TLOAD<<LocalShapeType>, Mask>(src)`，返回 `pto::SharedTile<<LocalShapeType>>`。

**示例：**

```mlir
!PlaneGM = !pto.tcore.partition_tensor_view<16x32xf32>
!Plane = !pto.tcore.tile_buf<shared, 16x32xf32>
%shared = pto.tcore.tload.shared ins(%in : !PlaneGM) {pe_mask = 4 : i32} -> !Plane
```

---

## `pto.tcore.tstore`

- **语法：**

```mlir
// 1. Local 源
pto.tcore.tstore ins(%src : !LocalReadTile)
                outs(%dst : !pto.tcore.partition_tensor_view<RxCxT>)

// 2. Shared 源（可选 pe_mask，省略时 C++ 默认 15）
pto.tcore.tstore ins(%src : !SharedReadTile)
                outs(%dst : !pto.tcore.partition_tensor_view<RxCxT>)
                [{pe_mask = <M> : i32}]
```

- **语义：** 将已初始化的 Local Tile 或已发布的 Shared Tile（含 `read_view` / `reinterpret_view`）的有效区域写回二维 GM 视图 `%dst`。对 Shared 源，仅 `pe_mask` 中置位的 PE 执行写回。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile`（Local 或 Shared `tile_buf` / 数值 `read_view` / Local `reinterpret_view`） | 源 Tile 或只读视图 |
| `dst` | 操作数（输出） | `!pto.tcore.partition_tensor_view<RxCxT>` | 目标二维 GM 视图 |
| `pe_mask` | 可选属性 | `I32Attr` | Local 源禁止；Shared 源可选，取值 `{0, 1, 2, 4, 8, 12, 14, 15}`，省略时默认 `15` |

**约束：**

- **布局限制：** Local 支持 `row_major`/`m16`/`m32` 与非 64-bit `n8`（**64-bit `n8` 禁止 `tstore`**）；Shared 仅 `row_major`。
- **元素类型与形状：** CUBE 不支持 HiF4x2；`dst` 的 `(rows, cols)` 须等于 `src`（若为分片则为分片自身）的 `(validRows, validCols)`，且 dtype 严格匹配。
- **状态：** Local 源须已初始化；Shared 源须已发布（`pe_mask = 0` 时作为空操作仍校验类型契约）。

**C++ Lowering（PTO-C）：**

- 无 `pe_mask`：`TSTORE(dst, src)`；
- Shared 且带 `pe_mask`：`TSTORE<Mask>(dst, src)`。

**示例：**

```mlir
// Local 写回
pto.tcore.tstore ins(%local : !pto.tcore.tile_buf<local, 4x5xf32>)
                outs(%gm : !pto.tcore.partition_tensor_view<4x5xf32>)

// Shared 指定 PE0 写回
pto.tcore.tstore ins(%shared : !pto.tcore.tile_buf<shared, 16x32xf32>)
                outs(%gm16 : !pto.tcore.partition_tensor_view<16x32xf32>) {pe_mask = 8 : i32}
```

---

## `pto.tcore.tmov`

- **语法：**

```mlir
// 1. Local <-> Local
pto.tcore.tmov ins(%src : !LocalReadTile) outs(%dst : !LocalWriteTile)

// 2. Local -> Shared（必填 pe_mask）
pto.tcore.tmov ins(%src : !LocalReadTile) outs(%dst : !SharedWriteTile) {pe_mask = <M> : i32}

// 3. Shared -> Local（可选 pe_mask，省略时 C++ 默认 15）
pto.tcore.tmov ins(%src : !SharedReadTile) outs(%dst : !LocalWriteTile) [{pe_mask = <M> : i32}]
```

- **语义：** 执行 Local 内部拷贝、Local 发布到 Shared 或 Shared 提取到 Local。当在 Local CUBE（`m16`/`m32`）与 Shared `row_major` 之间搬运时，同步完成 CUBE ↔ ND 布局转换。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile` | Local 或 Shared 源 Tile / 视图 |
| `dst` | 操作数（输出） | `WriteTile` | Local 或 Shared 目标 Tile / 写分片 |
| `pe_mask` | 可选/必填属性 | `I32Attr` | Local↔Local 禁止；Local→Shared **必填**；Shared→Local 可选（默认 `15`） |

**约束：**

- **禁止 Shared↔Shared：** 两端不可同时位于 `shared`。
- **禁止 `n8`：** 任一端不可使用 `blayout=n8`。
- **几何匹配规则：**
  - **Local↔Local：** 两端布局、dtype、物理 shape `(rows, cols)`、valid shape `(validRows, validCols)` 完全一致；
  - **Local `row_major` → Shared 写分片（`write_view`）：** `src.capacity == parent.capacity`、`src.cols == parent.cols`、`dst.cols == parent.cols`、`dst.validRows <= src.validRows`、`dst.validCols == src.validCols`；
  - **同布局 Local↔Shared（`row_major` ↔ `row_major`）：** 两端几何完全一致；
  - **跨布局 Local CUBE（`m16`/`m32`）↔ Shared `row_major`：** 禁止 `!pto.tcore.rcpE6M2`；设 $R_{\text{cube}} \in \{16, 32\}$，须满足 `nd.rows == R_cube`、`nd.cols * R_cube * bits == cube.capacity * 8`、`nd.capacity == cube.capacity`、`nd.valid == cube.valid`；且 **Shared → CUBE 方向要求 `%dst` 必须是完整 Local `tile_buf`（不可为 `write_view`）**。
- **掩码规则：** Local→整块 Shared 目标须显式提供单 PE `{1, 2, 4, 8}` 或 `0`；Local→Shared 写分片及 Shared→Local 接受全部 8 个合法掩码。
- **禁止 alias 与角色传播：** `%dst` 不得与 `%src` 重叠；两端共享同一 C++ `TileType` 角色。

**C++ Lowering（PTO-C）：**

- 无 `pe_mask`：`TMOV(dst, src)`；
- 带 `pe_mask`：`TMOV<Mask>(dst, src)`。

**示例：**

```mlir
// Local CUBE -> Shared ND 发布
!Cube = !pto.tcore.tile_buf<local, 16x8xf32, blayout=m16>
!SharedND = !pto.tcore.tile_buf<shared, 16x8xf32>
pto.tcore.tmov ins(%cube : !Cube) outs(%shared : !SharedND) {pe_mask = 8 : i32}

// Shared ND -> Local CUBE 提取
pto.tcore.tmov ins(%shared : !SharedND) outs(%out_cube : !Cube) {pe_mask = 15 : i32}
```

---

## `pto.tcore.tprefetch`

- **语法：**

```mlir
pto.tcore.tprefetch ins(%src : !pto.tcore.partition_tensor_view<RxCxT>)
pto.tcore.tprefetch ins(%src, %valid_col, %valid_row : !pto.tcore.partition_tensor_view<RxCxT>)
```

- **语义：** 向硬件缓存预取二维 GM 视图 `%src` 的整块声明矩形或前 `%valid_row` 行 × `%valid_col` 列子矩形，不产出 Tile。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view<RxCxT>` | 源二维 GM 视图 |
| `dimensions` | 可选变长操作数 | 0 个或 2 个 `i32` | 显式提供时依次为 `%valid_col, %valid_row` |

**约束：**

- **元素类型：** 必须为非打包类型（位宽 ≥ 8 bit）。
- **维度规则：** 仅允许 0 个或 2 个 `i32`；使用显式 2 维形式时物理列宽 `C` 必须是 **2 的幂**，常量须满足 `1 <= valid_col <= C`、`1 <= valid_row <= R`。

**C++ Lowering（PTO-C）：**

- 窄对齐矩形（`R, C <= 65535` 且 `C` 为 2 的幂）：`ptoas_tcore::PrefetchView<T, R, C>` + `TPREFETCH(view, cols, rows)`；
- 更宽/非 2 的幂缺省矩形：`ptoas_tcore::prefetchRectangle<T, R, C>(ptr, stride, cols, rows)`。

**示例：**

```mlir
pto.tcore.tprefetch ins(%gm : !pto.tcore.partition_tensor_view<4x5xf32>)
pto.tcore.tprefetch ins(%gm8, %cols, %rows : !pto.tcore.partition_tensor_view<4x8xf32>)
```

---

## `pto.tcore.gmov`

- **语法：**

```mlir
pto.tcore.gmov ins(%src, %peer_tid : !LocalReadTile, ui64|i64)
              outs(%dst : !LocalWriteTile)
              [{pe_mask = <M> : i32}]
```

- **语义：** Core4 PE 间点对点 Local Tile 搬运。对 `pe_mask` 中激活的每个 PE，从目标对端 PE `%peer_tid ∈ [0, 3]` 的对应 Local `%src` 拷贝数据到本 PE 的 Local `%dst`。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile`（Local） | 源 Local Tile 或读分片 |
| `peer_tid` | 操作数 | 动态 `ui64` 或常量 `i64` | 源对端 PE 编号（合法值 `0..3`） |
| `dst` | 操作数（输出） | `WriteTile`（Local） | 目标 Local Tile 或写分片 |
| `pe_mask` | 可选属性 | `I32Attr` | 参与传输的 PE 掩码 `{0, 1, 2, 4, 8, 12, 14, 15}`，省略时 C++ 默认 `15` |

**约束：**

- **存储域与布局：** `%src` 与 `%dst` 必须均为 `local`，`TileBufType` 完全一致，且布局属于 `{row_major, m16, m32}`（**不支持 `n8`**）。
- **元素类型：** 支持除 `!pto.tcore.rcpE6M2` 外的其余 26 种 TCore dtype（`rcpE6M2` 仅作特殊转换输入，禁止用于 `gmov`）。
- **对端 PE 编号：** 若 `peer_tid` 为编译期常量，必须位于 `[0, 3]`。
- **禁止 alias 与角色约束：** `%dst` 不得与 `%src` 重叠；角色分析强制 `%src` 与 `%dst` 均为 `pto::TileType::Vec`。

**C++ Lowering（PTO-C）：**

- 无 `pe_mask`：`GMOV(dst, peer_tid, src)`；
- 带 `pe_mask`：`GMOV<Mask>(dst, peer_tid, src)`（注意 MLIR 中 `peer_tid` 在 `src` 之后，C++ 中 `peer_tid` 在 `dst` 与 `src` 之间）。

**示例：**

```mlir
!Cube = !pto.tcore.tile_buf<local, 16x4xf32, blayout=m16>
%dst = pto.tcore.alloc_tile : !Cube
pto.tcore.gmov ins(%src, %peer : !Cube, ui64) outs(%dst : !Cube) {pe_mask = 14 : i32}
```
