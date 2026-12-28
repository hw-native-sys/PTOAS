# 2. 类型与属性

> **类别：** 类型系统、布局与属性词汇表

本章定义 `pto.tcore.*` 各章节共用的 27 种元素类型、Tile 缓冲与外部视图类型、物理布局及 128B CELL 容量计算规则，以及通用属性与控制字约定。扩展特性的专属类型与属性（如 `!pto.tcore.weight_view`、`!pto.tcore.indexed_byte_range`、矩阵 Fixp 属性）分别在对应算子章节中详述。

---

## 2.1 元素类型（Element Types）

TCore 后端支持 27 种元素类型，涵盖标准整数、IEEE/扩展浮点、低比特浮点与 4-bit 打包格式。所有类型按存储位宽分为 4、8、16、32、64 bit 五档：

### 整数类型（8 种）

| MLIR 类型 | 逻辑/存储位宽 | C++ 类型名 | 说明 |
|---|---:|---|---|
| `i8` / `ui8` | 8 bit | `int8_t` / `uint8_t` | 8 位有符号（signless）/ 无符号整数 |
| `i16` / `ui16` | 16 bit | `int16_t` / `uint16_t` | 16 位有符号 / 无符号整数 |
| `i32` / `ui32` | 32 bit | `int32_t` / `uint32_t` | 32 位有符号 / 无符号整数 |
| `i64` / `ui64` | 64 bit | `int64_t` / `uint64_t` | 64 位有符号 / 无符号整数 |

> **注意：** TCore 不接受 MLIR 显式 `si*`（signed integer）类型；有符号整数统一用 signless `i8/i16/i32/i64`，无符号整数用 `ui8/ui16/ui32/ui64`。

### 浮点与缩放类型（14 种）

| MLIR 类型 | 逻辑/存储位宽 | C++ 类型名 | 说明 |
|---|---:|---|---|
| `f64` | 64 bit | `double` | IEEE FP64 |
| `f32` | 32 bit | `float` | IEEE FP32 |
| `tf32` | 32 bit | `__tf32` | TensorFloat-32（32-bit 存储） |
| `!pto.tcore.hf32` | 32 bit | `__hf32` | HiFloat-32（32-bit 存储） |
| `f16` | 16 bit | `__half` | IEEE FP16 |
| `bf16` | 16 bit | `__bf16` | BFloat16 |
| `f8E4M3FN` | 8 bit | `__fp8_e4m3` | FP8 E4M3FN |
| `f8E5M2` | 8 bit | `__fp8_e5m2` | FP8 E5M2 |
| `!pto.tcore.hif8` | 8 bit | `__hif8` | HiFloat8 |
| `!pto.tcore.f8E8M0` | 8 bit | `__fp8_e8m0` | MX 共享指数缩放因子（E8M0） |
| `!pto.tcore.f8E6M2` | 8 bit | `__fp8_e6m2` | FP8 E6M2 |
| `!pto.tcore.rcpE6M2` | 8 bit | `__fp8_rcpe6m2` | 倒数 E6M2（特殊转换输入载体，禁止用于 `gmov` 与归约） |
| `!pto.tcore.f6E3M2` | 8 bit | `__fp6_e3m2` | FP6 E3M2（PTO-C 按每元素 1 字节存储） |
| `!pto.tcore.f6E2M3` | 8 bit | `__fp6_e2m3` | FP6 E2M3（PTO-C 按每元素 1 字节存储） |

### 4-bit 打包类型（5 种，每字节 2 个逻辑元素）

| MLIR 类型 | 逻辑位宽 | C++ 类型名 | 说明 |
|---|---:|---|---|
| `!pto.tcore.s4x2` | 4 bit | `__int4x2` | 打包有符号 4 位整数 |
| `!pto.tcore.u4x2` | 4 bit | `__uint4x2` | 打包无符号 4 位整数 |
| `!pto.tcore.f4E2M1x2` | 4 bit | `__fp4_e2m1x2` | 打包 FP4 E2M1 |
| `!pto.tcore.f4E1M2x2` | 4 bit | `__fp4_e1m2x2` | 打包 FP4 E1M2 |
| `!pto.tcore.hif4x2` | 4 bit | `__fp4_hif4x2` | 打包 HiFloat4（矩阵 MX 主操作数，不支持 GEMV） |

> 4-bit 打包类型在 `tile_buf` 与 `partition_tensor_view` 中的行列维度均按**逻辑元素数**计数；若每行逻辑列数为奇数，行末补 1 个 padding nibble（4 bit）对齐到字节边界。

---

## 2.2 Tile 缓冲类型 `!pto.tcore.tile_buf`

### 语法

```mlir
!pto.tcore.tile_buf<<location>, <rows>x<cols>x<dtype>[, valid=<vrows>x<vcols>][, blayout=<layout>]>
```

- `<location>`：`local` 或 `shared`。
- `<rows>x<cols>`：物理声明形状，正静态二维整数。
- `<dtype>`：第 2.1 节列出的 27 种支持元素类型之一。
- `valid=<vrows>x<vcols>`：可选，静态有效区域，默认等于 `<rows>x<cols>`，必须满足 `1 <= vrows <= rows` 且 `1 <= vcols <= cols`。
- `blayout=<layout>`：可选，物理存储布局，默认 `row_major`；支持：
  - `row_major`（对应 C++ `pto::BLayout::RowMajor`）
  - `m16`（对应 C++ `pto::BLayout::CubeM16`）
  - `m32`（对应 C++ `pto::BLayout::CubeM32`）
  - `n8`（对应 C++ `pto::BLayout::CubeN8`）

### 布局约束与 128B CELL 容量公式

TCore Tile 的物理容量以 **128 字节（1 CELL）** 为最小分配单元，向上取 2 的幂次：

$$\text{capacity} = \text{PowerOf2Ceil}(\max(\text{requiredBytes},\ 128))$$

各布局的 `requiredBytes`（设元素位宽为 $b \in \{4, 8, 16, 32, 64\}$）与合法约束如下：

| `blayout` | `requiredBytes` 公式 | 附加合法性约束 |
|---|---|---|
| `row_major` | $\text{rows} \times \lceil \text{cols} \cdot b / 8 \rceil$ | `local` 与 `shared` 均支持 |
| `m16` | $\lceil \text{cols} \cdot b / 64 \rceil \times 128$ | 仅 `local`；`rows <= 16`；**禁止 64-bit 元素** |
| `m32` | $\lceil \text{cols} \cdot b / 32 \rceil \times 128$ | 仅 `local`；`rows <= 32`；**64-bit 元素要求 `rows == 32`** |
| `n8` | $\lceil \text{rows} \cdot b / 128 \rceil \times \lceil \text{cols} / 8 \rceil \times 128$ | 仅 `local`（矩阵右操作数 / Bias / 量化描述符等） |

**通用存储域与容量上限：**

- `shared` tile 必须使用 `blayout=row_major`，物理容量 `requiredBytes <= 256 KiB`；
- `local` tile 物理容量 `requiredBytes <= 64 KiB`；
- 逻辑元素总数 $\text{rows} \times \text{cols} \le 256\text{ KiB} \times 8 / b$。

### C++ 类型映射

- Local tile 发射为：

  ```cpp
  pto::Tile<pto::TileType::<Role>, <CppElem>, <Rows>, <Cols>, pto::BLayout::<Layout>,
            <ValidRows>, <ValidCols>, pto::SLayout::NoneBox, 512,
            pto::PadValue::Null, pto::CompactMode::Null>
  ```

  其中 `<Role>` 由角色分析自动推导为 `Vec`、`Left` 或 `Right`。当 `blayout=n8` 且 `validRows == 1`（如矩阵 Bias / 向量量化描述符）时，C++ 模板物理行数自动扩展至单个 N8 CELL 高度 $\max(\text{rows},\ 128 / b)$。
- Shared tile 发射为 `pto::SharedTile<<LocalTileType>>`。

---

## 2.3 外部视图与只读谓词类型

### `!pto.tcore.partition_tensor_view`

```mlir
!pto.tcore.partition_tensor_view<<rows>x<cols>x<dtype>>
```

- 表示静态二维全局内存（GM）切片描述符。
- 约束：`dtype` 为 27 种支持类型之一；`1 <= rows, cols <= INT32_MAX`；总字节跨度 `rows * ceil(cols * bits / 8)` 不得超过有符号 64 位范围。
- C++ Lowering：在函数入口展开为 `(T* ptr, int32_t stride)`，并在需要时构造 `pto::GlobalTensor<T, pto::Shape<1, 1, 1, R, C>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>`（传入动态行步长 `stride`）。

### `!pto.tcore.predicate_ref`

```mlir
!pto.tcore.predicate_ref<!pto.tcore.tile_buf<...>>
```

- 表示调用方传入的只读 `pto::PredicateTile<...>` 借用引用（不可直接作为写入目标，可用于 `tile_reader` / `tile_read` 及掩码索引访存）。
- 约束：底层 `basis` 必须是 `local` 且非 `n8`（即 `row_major`、`m16` 或 `m32`）的数值类型 Tile，且元素类型为标准整数或 `f16/bf16/f32/f64/tf32/hf32/f8E4M3FN/f8E5M2`（64-bit 元素不可用 `m16`）。
- 谓词容量计算：
  - `row_major`：$\text{PowerOf2Ceil}(\max(\lceil \text{rows} \cdot \text{cols} / 8 \rceil,\ 128))$；
  - `m16` / `m32`：$\text{PowerOf2Ceil}(\max(\text{alignTo}(R_{\text{phys}} \cdot \text{cols},\ 128),\ 128))$，其中 $R_{\text{phys}} \in \{16, 32\}$。

---

## 2.4 分片借用与重解释视图类型

| MLIR 类型 | 语法 | 语义与核心约束 |
|---|---|---|
| `!pto.tcore.reader` | `!pto.tcore.reader<!Parent>` | 绑定已初始化的 `tile_buf`（Local/Shared）或 `predicate_ref` 父对象，用于只读分片切片 |
| `!pto.tcore.writer` | `!pto.tcore.writer<!Parent>` | 绑定新创建的 `tile_buf`（Local/Shared）父对象（**不接受 `predicate_ref`**），用于按 CELL 组装 |
| `!pto.tcore.read_view` | `!pto.tcore.read_view<!Parent, !Part>` | 只读分片视图；`!Part` 必须为 `local`（或基于 `local` 的 `predicate_ref`），与 `!Parent` 同 `blayout`、同 `dtype`，且分片容量 ≤ 父容量 |
| `!pto.tcore.write_view` | `!pto.tcore.write_view<!Parent, !Part>` | 只写分片描述符；`!Parent` 不可为 `predicate_ref`，其余与 `read_view` 相同；**每个 `write_view` 必须恰好被消费一次** |
| `!pto.tcore.reinterpret_view` | `!pto.tcore.reinterpret_view<!Backing, <NewDType>>` | 零拷贝只读位重解释视图；`!Backing` 须为 `local` 数值 `tile_buf` 或 `read_view`（不可为 `predicate_ref` 或 Shared），新旧 dtype 的逻辑位宽须相等，允许两种 4 位打包类型之间的重解释 |

---

## 2.5 控制字与通用属性约定

### 64 位控制字操作数

`tpack`、`tunpack`、`tshuf`、`tgpr2t`、`gmov`、`tload`（权重参数）、矩阵 `group_m` / 标量 `quant` / `LRelu` 均使用 64 位控制字操作数：

- 合法 SSA 类型仅允许两类：
  1. 函数入口传入的动态 `ui64`；
  2. 局部 `arith.constant ... : i64` 常量（Lowering 时按无符号 64 位位模式发射 `...ULL`）。
- 若为常量，IR verifier 在编译期解析位域并校验合法值、对齐与保留位必须清零；生成的 `tpack` 和 `tunpack` 在调用前检查动态 `ui64` 控制字及末字节范围。其他动态控制字由调用方遵守运行时契约。

### 通用枚举属性预览

TCore 统一使用 `#pto.tcore<keyword>` 简洁属性语法：

| 属性类型 | 合法取值 | 使用章节 |
|---|---|---|
| `TmaPadAttr` | `#pto.tcore<zero>`、`#pto.tcore<max>`、`#pto.tcore<min>`、`#pto.tcore<null>` | 第 4 章 Local CUBE 加载、第 7 章 索引 GM（!568） |
| `WeightLayoutAttr` | `#pto.tcore<ohwi2nk>`、`#pto.tcore<oihw2nk>` | [第 4 章 传输](04-transfer.md) |
| `pe_mask`（`I32Attr`） | `{0, 1, 2, 4, 8, 12, 14, 15}`（位 3..0 分别对应 PE0..PE3） | [第 4 章 传输](04-transfer.md) |
| `descending`（`BoolAttr`） | `false`（默认）/ `true` | [第 5 章 序列与 Local 索引](05-sequence-and-local-index.md) |
