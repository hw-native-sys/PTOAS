# 3. 地址与块操作

> **类别：** Tile 分配、128B CELL 分片读写、零拷贝位重解释与有效地址偏移计算

本章介绍 TCore Tile 的生命周期管理、Reader/Writer 分片组装协议、Core4 协同分片描述符、位重解释视图以及索引偏移地址计算（`tlea`）共 12 个算子。

---

## 3.0 公共分片与坐标协议

- **CELL 粒度：** `tile_read` 与 `writer_{first,middle,last,single}` 的第 1 个坐标参数 `%off` 均以 **128 字节 CELL** 为单位。
- **可选动态有效形状：** 坐标列表支持两种形式：
  - 1 个坐标 `[%off]`：使用 `!Part` 声明的静态 `(validRows, validCols)`；
  - 3 个坐标 `[%off, %vr, %vc]`：运行时覆写本次分片的有效行/列，静态常量须满足 `0 <= vr <= Part.rows`、`0 <= vc <= Part.cols`。
- **Local 分片搬运**遵循本次操作的有效范围。
  - `tload` 和 `tstore` 要求 GM 形状匹配分片类型声明的有效形状。显式行列可以缩小传输范围，但不能超过 GM 视图。编译器逐轴检查已知常量，CPU-SIM 在运行时检查动态值。
  - Local `tmov` 要求源和目标的实际有效行列相同。常量按值比较，动态维度必须引用同一个 SSA 值。若只复制 4 列中的前 2 列，目标也应使用宽度为 2 的写分片。
  - `writer_finish` 保留各分片的实际写入范围。`ttri`、`tload` 或 `tmov` 写入动态窗口后，可以用相同的分片类型、偏移和行列坐标读回该窗口。读取更大区域时，编译器仍须证明所读数据均已写入。
- **64-bit `m32` 偶对齐规则：** 当 `!Part` 为非谓词的 64-bit `blayout=m32` 时，每个 64-bit 元素跨高/低两个连续 128B CELL 存储，因此常量偏移 `%off` 与分片 CELL 数均必须为**偶数**（`(off | cells) & 1 == 0`）。
- **Writer 状态机：**
  - 单个 `tile_writer` 要么只发一次 `writer_single`，要么按顺序发 `writer_first` → 0 或多次 `writer_middle` → 一次 `writer_last`；
  - 每个产出的 `!pto.tcore.write_view` 必须恰好被 1 个写算子消费；
  - 所有提交分片的 CELL 区间不得重叠且不得超过父 Tile 容量；
  - 结束时必须调用一次 `writer_finish` 拿回完整父 Tile（Local 写入会记录实际覆盖位图用于后续读覆盖校验；Shared 单线程写入必须精确覆盖父 Tile 的全部 CELL）。

---

## `pto.tcore.alloc_tile`

- **语法：**

```mlir
%tile = pto.tcore.alloc_tile : !pto.tcore.tile_buf<...>
```

- **语义：** 分配一个拥有独立存储（Local 寄存器 Tile 或 Shared 句柄）的 Tile 对象。刚分配的内容处于**未初始化**状态，必须先经写入类算子赋值后才能被读取。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `tile` | 结果 | `!pto.tcore.tile_buf<...>` | 分配出的完整 Tile 句柄 |

**约束：**

- 结果类型必须通过 `TileBufType` 校验（合法 dtype、正静态 shape/valid、Local ≤ 64 KiB、Shared ≤ 256 KiB、`shared` 仅 `row_major`）。
- 不允许携带任何用户属性。
- 刚分配即用于读取（如 `tstore`、`tadd` 输入）将触发读未初始化错误。

**C++ Lowering（PTO-C）：**

- 声明对应类型的局部变量：`pto::Tile<...>`（Local）或 `pto::SharedTile<pto::Tile<...>>`（Shared），其 `TileType` 角色由角色分析确定。

**示例：**

```mlir
%a = pto.tcore.alloc_tile : !pto.tcore.tile_buf<local, 4x32xf32>
%s = pto.tcore.alloc_tile : !pto.tcore.tile_buf<shared, 16x32xf16>
```

---

## `pto.tcore.tile_reader`

- **语法：**

```mlir
%reader = pto.tcore.tile_reader %src : !Parent -> !pto.tcore.reader<!Parent>
```

- **语义：** 基于一个已存在的父 Tile（或借用谓词）构造只读分片读取器 `TileReader`，借用期覆盖后续全部 `tile_read` 视图。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `source` | 操作数 | `!pto.tcore.tile_buf` 或 `!pto.tcore.predicate_ref` | 被借用的父 Tile 或只读谓词 |
| `reader` | 结果 | `!pto.tcore.reader<!Parent>` | 绑定同一 `!Parent` 的读取器句柄 |

**约束：**

- `reader` 的父类型必须与 `source` 的类型完全一致。
- `source` 为 `tile_buf` 时，在后续实际消费 `tile_read` 视图之前必须已完成初始化（Local）或发布（Shared）。

**C++ Lowering（PTO-C）：**

- `pto::TileReader<<ParentType>>(src)`。

**示例：**

```mlir
!Parent = !pto.tcore.tile_buf<local, 4x32xi32>
%reader = pto.tcore.tile_reader %src : !Parent -> !pto.tcore.reader<!Parent>
```

---

## `pto.tcore.tile_read`

- **语法：**

```mlir
%view = pto.tcore.tile_read %reader[%off] : !pto.tcore.reader<!Parent> -> !pto.tcore.read_view<!Parent, !Part>
%view = pto.tcore.tile_read %reader[%off, %vr, %vc] : !pto.tcore.reader<!Parent> -> !pto.tcore.read_view<!Parent, !Part>
```

- **语义：** 从 `%reader` 在 CELL 偏移 `%off` 处切出一个只读分片视图 `!Part`；提供 3 个坐标时以 `(%vr, %vc)` 作为该分片的有效行/列尺寸。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `owner` | 操作数 | `!pto.tcore.reader<!Parent>` | 所属读取器 |
| `coords` | 变长操作数 | 1 个或 3 个 `i64` | `[%off]` 或 `[%off, %vr, %vc]` |
| `view` | 结果 | `!pto.tcore.read_view<!Parent, !Part>` | 只读分片视图 |

**约束：**

- `view` 的 `!Parent` 必须等于 `owner` 的 `!Parent`。
- `!Part` 须为 `local`（或基于 `local` 的 `predicate_ref`），与 `!Parent` 同 `blayout`、同 `dtype`，且容量不超过 `!Parent`。
- 常量坐标必须满足 `0 <= off <= parentCells - partCells`，`0 <= vr <= Part.rows`，`0 <= vc <= Part.cols`；64-bit `m32` 须满足偶 CELL 对齐。
- 若父 Tile 由 `writer_finish` 组装而来，读取的位区间必须完全被父 Tile 已写入区间覆盖；若父 Tile 为 `shared`，读视图只能用于允许 Shared 输入的搬运算子（如 `tmov`、`tstore`）。

**C++ Lowering（PTO-C）：**

- 通过辅助包装调用 `reader.template read<<PartType>>(off[, vr, vc])`。

**示例：**

```mlir
!S = !pto.tcore.tile_buf<local, 4x32xi32>
!P = !pto.tcore.tile_buf<local, 1x32xi32>
%c0 = arith.constant 0 : i64
%c1 = arith.constant 1 : i64
%c32 = arith.constant 32 : i64
%r0 = pto.tcore.tile_read %reader[%c0, %c1, %c32] : !pto.tcore.reader<!S> -> !pto.tcore.read_view<!S, !P>
```

---

## `pto.tcore.tile_writer`

- **语法：**

```mlir
%writer = pto.tcore.tile_writer : !pto.tcore.writer<!Parent>
```

- **语义：** 创建一个用于分片拼装 `!Parent` 的 `TileWriter` 状态对象。它负责追踪分片覆盖与阶段顺序，在 `writer_finish` 时移交完整的 `!Parent` Tile。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `writer` | 结果 | `!pto.tcore.writer<!Parent>` | 分片组装写入器句柄 |

**约束：**

- `!Parent` 必须是 `!pto.tcore.tile_buf`（Local 或 Shared），**不允许 `!pto.tcore.predicate_ref`**。
- 每个 `tile_writer` 在同一函数块结束前必须恰好完成一个 generation 并调用一次 `writer_finish`。
- 角色分析会将 `writer_finish` 结果的 Tile 角色反向传播给 `tile_writer`，各 `write_view` 分片的角色由实际用途独立推导。

**C++ Lowering（PTO-C）：**

- `pto::TileWriter<<ParentType>>()`。

**示例：**

```mlir
!D = !pto.tcore.tile_buf<local, 4x32xi64>
%writer = pto.tcore.tile_writer : !pto.tcore.writer<!D>
```

---

## `pto.tcore.writer_first`

- **语法：**

```mlir
%w = pto.tcore.writer_first %writer[%off] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
%w = pto.tcore.writer_first %writer[%off, %vr, %vc] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
```

- **语义：** 开启一个多片组装 generation，在 CELL 偏移 `%off` 处生成首片只写描述符。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `owner` | 操作数 | `!pto.tcore.writer<!Parent>` | 所属写入器 |
| `coords` | 变长操作数 | 1 个或 3 个 `i64` | `[%off]` 或 `[%off, %vr, %vc]` |
| `view` | 结果 | `!pto.tcore.write_view<!Parent, !Part>` | 首片只写描述符 |

**约束：**

- 必须作为该 `writer` 的首次提交，不可在已开启或已结束的 generation 中再次使用。
- 坐标合法性、64-bit `m32` 偶对齐、分片布局/dtype/容量与 `tile_read` 相同；产出的 `write_view` 必须且仅能被 1 个写算子消费。

**C++ Lowering（PTO-C）：**

- `writer.template first<<PartType>>(off[, vr, vc])`。

**示例：**

```mlir
%c0 = arith.constant 0 : i64
%w0 = pto.tcore.writer_first %writer[%c0] : !pto.tcore.writer<!D> -> !pto.tcore.write_view<!D, !Q>
```

---

## `pto.tcore.writer_middle`

- **语法：**

```mlir
%w = pto.tcore.writer_middle %writer[%off] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
%w = pto.tcore.writer_middle %writer[%off, %vr, %vc] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
```

- **语义：** 向已开启且尚未封口的 generation 追加一片中间写入描述符（可用于 3 片及以上组装，允许重复出现多次）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `owner` | 操作数 | `!pto.tcore.writer<!Parent>` | 所属写入器 |
| `coords` | 变长操作数 | 1 个或 3 个 `i64` | `[%off]` 或 `[%off, %vr, %vc]` |
| `view` | 结果 | `!pto.tcore.write_view<!Parent, !Part>` | 中间只写描述符 |

**约束：**

- 必须位于 `writer_first` 之后、`writer_last` 之前。
- CELL 区间不得与同一 `writer` 之前提交的任何分片重叠；若使用动态偏移，禁止复用同一 SSA 偏移值。
- 产出的 `write_view` 必须且仅能被 1 个写算子消费。

**C++ Lowering（PTO-C）：**

- `writer.template middle<<PartType>>(off[, vr, vc])`。

**示例：**

```mlir
%c2 = arith.constant 2 : i64
%w1 = pto.tcore.writer_middle %writer[%c2] : !pto.tcore.writer<!D> -> !pto.tcore.write_view<!D, !Q>
```

---

## `pto.tcore.writer_last`

- **语法：**

```mlir
%w = pto.tcore.writer_last %writer[%off] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
%w = pto.tcore.writer_last %writer[%off, %vr, %vc] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
```

- **语义：** 提交当前多片 generation 的最后一片并标记组装完成（随后可调用 `writer_finish`）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `owner` | 操作数 | `!pto.tcore.writer<!Parent>` | 所属写入器 |
| `coords` | 变长操作数 | 1 个或 3 个 `i64` | `[%off]` 或 `[%off, %vr, %vc]` |
| `view` | 结果 | `!pto.tcore.write_view<!Parent, !Part>` | 末片只写描述符 |

**约束：**

- 必须位于 `writer_first` 之后，且之后不得再向同一 `writer` 提交新描述符。
- CELL 区间不得与先前分片重叠；产出的 `write_view` 必须且仅能被 1 个写算子消费。

**C++ Lowering（PTO-C）：**

- `writer.template last<<PartType>>(off[, vr, vc])`。

**示例：**

```mlir
%c6 = arith.constant 6 : i64
%w2 = pto.tcore.writer_last %writer[%c6] : !pto.tcore.writer<!D> -> !pto.tcore.write_view<!D, !Q>
```

---

## `pto.tcore.writer_single`

- **语法：**

```mlir
%w = pto.tcore.writer_single %writer[%off] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
%w = pto.tcore.writer_single %writer[%off, %vr, %vc] : !pto.tcore.writer<!Parent> -> !pto.tcore.write_view<!Parent, !Part>
```

- **语义：** 在单次提交中同时开启并完成整个 generation，适合单片写满（或单片局部初始化）父 Tile 的场景。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `owner` | 操作数 | `!pto.tcore.writer<!Parent>` | 所属写入器 |
| `coords` | 变长操作数 | 1 个或 3 个 `i64` | `[%off]` 或 `[%off, %vr, %vc]` |
| `view` | 结果 | `!pto.tcore.write_view<!Parent, !Part>` | 单片完整只写描述符 |

**约束：**

- 必须作为该 `writer` 唯一的提交，前后均不可再有 `first`/`middle`/`last`/`single`。
- 坐标与消费次数规则同 `writer_first`。

**C++ Lowering（PTO-C）：**

- `writer.template single<<PartType>>(off[, vr, vc])`。

**示例：**

```mlir
%c0 = arith.constant 0 : i64
%w = pto.tcore.writer_single %writer[%c0] : !pto.tcore.writer<!S> -> !pto.tcore.write_view<!S, !S>
```

---

## `pto.tcore.writer_finish`

- **语法：**

```mlir
%tile = pto.tcore.writer_finish %writer : !pto.tcore.writer<!Parent> -> !Parent
```

- **语义：** 结束 `%writer` 的分片拼装并返回可被后续算子消费的完整父 Tile 对象。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `writer` | 操作数 | `!pto.tcore.writer<!Parent>` | 已完成 generation 的写入器 |
| `tile` | 结果 | `!Parent`（`!pto.tcore.tile_buf`） | 拼装完成的完整父 Tile |

**约束：**

- 结果类型必须与 `writer` 的 `!Parent` 完全一致。
- 每个 `tile_writer` 仅可调用一次 `writer_finish`，且调用前 generation 必须已由 `writer_last` 或 `writer_single` 封口。
- 当 `!Parent` 为 `shared`（非 Core4 分片）时，所有提交分片必须精确覆盖父 Tile 的全部 CELL。

**C++ Lowering（PTO-C）：**

- 通过辅助包装调用 `writer.finish()`（`ptoas_tcore::finish(writer)`）。

**示例：**

```mlir
%result = pto.tcore.writer_finish %writer : !pto.tcore.writer<!D> -> !D
```

---

## `pto.tcore.reinterpret_tile`

- **语法：**

```mlir
%view = pto.tcore.reinterpret_tile %src : !Backing -> !pto.tcore.reinterpret_view<!Backing, <NewDType>>
```

- **语义：** 以零拷贝、同位宽的方式将 Local 数值 Tile（或只读分片）的原始比特重新解释为 `<NewDType>`，产出只读视图供后续读取类算子使用。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `source` | 操作数 | `!pto.tcore.tile_buf` 或数值 `!pto.tcore.read_view` | 待重解释的底层 Local Tile 或读分片 |
| `view` | 结果 | `!pto.tcore.reinterpret_view<!Backing, <NewDType>>` | 零拷贝只读重解释视图 |

**约束：**

- 结果的 `!Backing` 必须与 `source` 的类型完全相同。
- `source` 必须位于 `local` 存储域且为数值类型（禁止 `shared`、禁止 `predicate_ref`、禁止二次嵌套 `reinterpret_view`）。
- 原 dtype 与 `<NewDType>` 须有相同的逻辑位宽。`i32 ↔ f32`、`ui16 ↔ f16`、`ui8 ↔ f8E4M3FN` 和 `f4E2M1x2 ↔ f4E1M2x2` 均合法。打包类型仍按 4 位元素计数，不能转成 8 位视图。
- 仅可作为读操作数；若底层存储为 `!pto.tcore.rcpE6M2`，重解释结果仍不可用于行归约（`trowmax` / `trowsum`）。

**C++ Lowering（PTO-C）：**

- `pto::reinterpret_tile<<NewCppType>>(src)`。

**示例：**

```mlir
!I32 = !pto.tcore.tile_buf<local, 2x4xi32>
%as_f32 = pto.tcore.reinterpret_tile %tile : !I32 -> !pto.tcore.reinterpret_view<!I32, f32>
```

---

## `pto.tcore.tlea`

- **语法：**

```mlir
pto.tcore.tlea ins(%src, %element_bits : !SrcTile, i32) outs(%dst : !DstTile)
```

- **语义：** Tile Load Effective Address。将元素索引 tile 按目标元素位宽缩放为 64 位字节偏移，供后续索引访存使用：
  $$\text{dst}[r, c] = \text{extend}_{64}(\text{src}[r, c]) \times (\text{element\_bits} / 8)$$
  对有符号输入执行符号扩展，对无符号输入执行零扩展。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `ReadTile`（`tile_buf` / 数值 `read_view` / `reinterpret_view`） | 32 位或 64 位整数元素索引 |
| `element_bits` | 操作数 | `i32` | 目标元素位宽，合法取值 `{8, 16, 32, 64}` |
| `dst` | 操作数（输出） | `WriteTile`（`tile_buf` / 数值 `write_view`） | 64 位整数字节偏移输出 |

**约束：**

- `src` 与 `dst` 必须均为 `local`，且使用相同的 `row_major` 或 `m32` 布局（**不支持 `m16` 与 `n8`**）。
- `src` 与 `dst` 的有效区域（`validRows` × `validCols`）必须相等。
- dtype 组合必须符号性一致，仅允许以下 4 种配对：
  - `i32 → i64`、`i64 → i64`
  - `ui32 → ui64`、`ui64 → ui64`
- 当 `element_bits` 为编译期常量时，必须属于 `{8, 16, 32, 64}`。

**C++ Lowering（PTO-C）：**

- `TLEA(dst, src, element_bits)`。

**示例：**

```mlir
!Idx = !pto.tcore.tile_buf<local, 4x32xi32>
!Off = !pto.tcore.tile_buf<local, 4x32xi64>
%bits = arith.constant 32 : i32
pto.tcore.tlea ins(%idx, %bits : !Idx, i32) outs(%off : !Off)
```

---

## `pto.tcore.writer_core4`

- **语法：**

```mlir
%view = pto.tcore.writer_core4 %writer {
  stages = ["<s0>", "<s1>", "<s2>", "<s3>"],
  cell_offsets = array<i64: <o0>, <o1>, <o2>, <o3>>
} : !pto.tcore.writer<!SharedParent> -> !pto.tcore.write_view<!SharedParent, !Part>
```

- **语义：** Core4 4-PE 协同 Shared 分片描述符构造。根据当前 PE 号 `pe ∈ {0, 1, 2, 3}`（对应 `pe_mask` 位 `8, 4, 2, 1`）静态分派该 PE 本次提交的阶段名 `stages[pe]` 与 CELL 偏移 `cell_offsets[pe]`，每个活跃 PE 从各自的 `TileWriter` 仅物化一个写描述符，共同覆盖并发布同一代 Shared 父 Tile。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `writer` | 操作数 | `!pto.tcore.writer<!SharedParent>` | 绑定 Shared 父 Tile 的写入器 |
| `stages` | 必填属性 | `StrArrayAttr`（长度 4） | 4 个 PE 的阶段名，每项须为 `"first"`、`"middle"`、`"last"` 或 `"single"` |
| `cell_offsets` | 必填属性 | `DenseI64ArrayAttr`（长度 4） | 4 个 PE 的 128B CELL 起始偏移 |
| `view` | 结果 | `!pto.tcore.write_view<!SharedParent, !Part>` | 当前 PE 对应的只写分片视图 |

**约束：**

- **存储域与父匹配：** `!SharedParent` 必须为 `shared`（`row_major`），且与 `writer` 的父类型完全一致；`!Part` 为 `local` `row_major` 且与父同 dtype、容量不超父。
- **4-PE 数组校验：** `stages` 与 `cell_offsets` 长度必须均为 4；每个 `stages[pe]` 须在 `{"first", "middle", "last", "single"}` 内；每个 `cell_offsets[pe]` 须满足 `0 <= offset <= (parentCapacity - partCapacity) / 128`。
- **Core4 协同状态机（`TCoreCore4.cpp`）：**
  - 同一 Core4 Shared generation 的消费算子必须保持**稳定且非零的 `pe_mask`**（默认无 `pe_mask` 时视为 `15`），且不得向已通过 `last`/`single` 封口的 PE 再次提交；
  - 所有活跃 PE 提交的 CELL 区间不得重叠、不得越界；
  - 调用 `writer_finish` 时必须已包含至少一个 `first`/`single`、至少一个 `last`/`single`，所有活跃 PE 均已参与，且提交总 CELL 数恰好覆盖父 Tile 全部 CELL。
- 每个产出的 `write_view` 必须恰好被 1 个写算子（如 `tload`、`tmov`）消费。

**C++ Lowering（PTO-C）：**

- 发射基于 `ptoas_tcore::corePe()`（设备端调用编译器的线程索引内建函数，CPU-SIM 下调用 `pto::get_thread_idx()`）的 `switch` 工厂 lambda，在对应 `case 0..2 / default` 分支返回 `writer.template <stage><<PartType>>(<offset>)`。

**示例：**

```mlir
!Parent = !pto.tcore.tile_buf<shared, 128x4xf32>
!Part = !pto.tcore.tile_buf<local, 32x4xf32>
!W = !pto.tcore.writer<!Parent>
!WV = !pto.tcore.write_view<!Parent, !Part>
%writer = pto.tcore.tile_writer : !W
%frag = pto.tcore.writer_core4 %writer {
  stages = ["single", "single", "single", "single"],
  cell_offsets = array<i64: 0, 4, 8, 12>
} : !W -> !WV
pto.tcore.tload ins(%gm : !pto.tcore.partition_tensor_view<128x4xf32>) outs(%frag : !WV) {pe_mask = 15 : i32}
%published = pto.tcore.writer_finish %writer : !W -> !Parent
```
