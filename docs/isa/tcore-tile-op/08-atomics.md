# 8. 原子

> **类别：** GM 索引原子读改写（返回旧值的 `mgather.*` 与不返回旧值的 `mscatter.*`）

本章介绍全部 19 个全局内存索引原子算子：10 个返回操作前旧值的 `mgather.*`（`cas`、`exch`、`add`、`min`、`max`、`and`、`or`、`xor`、`inc`、`dec`）与 9 个仅原地更新 GM 的 `mscatter.*`（`add`、`min`、`max`、`and`、`or`、`xor`、`inc`、`dec`、`popc`）。

---

## 8.0 公共原子约束与 dtype 分类表

### 通用规则

- **地址与对齐：** 设有效元素地址 $p = \text{base} + \text{indices}[r, c]$，运行时必须满足自然对齐 $p \bmod \text{sizeof}(T) == 0$（否则报错）；若提供 `range(%r)`，字节位移须落在 `[min, max]` 内。
- **存储域与布局：** 所有 Tile 操作数必须为 `local`，布局一致且属于 `{row_major, m16, m32}`（**不支持 `n8` 与 `shared`**）。
- **索引 Tile：** `%indices` 须为 `{i32, ui32, i64, ui64}`，且满足 `indices.cols <= 65535`、`indices.validRows <= 65535`。
- **有效形状匹配：** 同一原子算子的所有 Tile 操作数（`indices`、`value`/`expected`/`replacement`、`dst`）必须具有完全相同的有效区域 `(validRows, validCols)`。
- **dtype 一致性：** GM 视图、数据操作数与旧值目标 Tile（`mgather.*`）的元素类型必须严格一致。
- **禁止 alias（`mgather.*`）：** 旧值输出 `%dst` 不得与 `%indices` 或任何数据输入（`value` / `expected` / `replacement`）重叠。
- **不发射数值异常标志：** GM 原子浮点运算不更新数值状态寄存器。
- **C++ Lowering 公共形式：**
  - 函数入口的 GM 视图直接按裸指针 `reinterpret_cast<uint64_t>(ptr)` 作为 `base` 传入，不构造 `GlobalTensor`；
  - 有效列宽与有效行高自动由静态 Tile 维度发射为 `uint32_t` 常量实参：
    - `mgather.*`：`MGATHER_<OP>(dst, base, indices, ..., validCol[, range], validRow)`
    - `mscatter.*`：`MSCATTER_<OP>(base, indices[, value], validCol[, range], validRow)`

### 5 类原子 dtype 支持速查表

| 类别 | 所属算子 | 允许元素 dtype |
|---|---|---|
| **Cas** | `mgather.cas` | `ui16`、`ui32`、`ui64` |
| **Add** | `mgather.add`、`mscatter.add` | `f16`、`bf16`、`f32`、`f64`、`i32`、`ui32`、`ui64` |
| **MinMax** | `mgather.min`、`mgather.max`、`mscatter.min`、`mscatter.max` | `i32`、`i64`、`ui32`、`ui64` |
| **Bitwise / Exch** | `mgather.exch`、`mgather.{and,or,xor}`、`mscatter.{and,or,xor}` | `ui32`、`ui64` |
| **U32Only** | `mgather.{inc,dec}`、`mscatter.{inc,dec}`、`mscatter.popc` | `ui32` |

---

## 一、返回旧值的原子算子（`mgather.*`，10 个）

### `pto.tcore.mgather.cas`

- **语法：**

```mlir
pto.tcore.mgather.cas ins(%src, %indices, %expected, %replacement : !GMView, !IdxTile, !ValTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子比较并交换（Compare-And-Swap）。对每个 lane 指向的 GM 位置读取旧值 `old`：若 `old` 与 `%expected[r, c]` 的位模式相等，则将 `%replacement[r, c]` 写入 GM；否则 GM 保持 `old` 不变。无论是否交换，都将 `old` 写入 `%dst[r, c]`。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view` | GM 基址视图（与载荷同 dtype） |
| `indices` | 操作数 | `ReadTile` | 字节位移索引 Tile（`i32/ui32/i64/ui64`） |
| `expected` | 操作数 | `ReadTile` | 期望旧值 Tile |
| `replacement` | 操作数 | `ReadTile` | 匹配时写入的新值 Tile |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `WriteTile` | 观察到的旧值输出 Tile |

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 全部公共约束；元素类型限 `{ui16, ui32, ui64}`；`%dst` 不得与 `%indices`、`%expected` 或 `%replacement` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_CAS(dst, base, indices, expected, replacement, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.cas ins(%base, %idx, %exp, %rep : !GM_ui16, !Idx_m16, !Val_ui16_m16, !Val_ui16_m16)
                     outs(%old : !Val_ui16_m16)
```

---

### `pto.tcore.mgather.exch`

- **语法：**

```mlir
pto.tcore.mgather.exch ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !DstTile)
```

- **语义：** 原子无条件交换。对每个 lane 读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 `%value[r, c]` 写入该 GM 地址。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `src` | 操作数 | `!pto.tcore.partition_tensor_view` | GM 基址视图 |
| `indices` | 操作数 | `ReadTile` | 字节位移索引 Tile |
| `value` | 操作数 | `ReadTile` | 待交换写入的新值 Tile |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `WriteTile` | 返回旧值 Tile |

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_EXCH(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.exch ins(%base, %idx, %val : !GM_ui32, !Idx_m32, !Val_ui32_m32) outs(%old : !Val_ui32_m32)
```

---

### `pto.tcore.mgather.add`

- **语法：**

```mlir
pto.tcore.mgather.add ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子加法并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 `old + value[r, c]`（整型按模加，浮点按目标格式舍入）写回 GM。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（加数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{f16, bf16, f32, f64, i32, ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_ADD(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.add ins(%base, %idx, %val : !GM_f16, !Idx_m16, !Val_f16_m16) range(%r) outs(%old : !Val_f16_m16)
```

---

### `pto.tcore.mgather.min`

- **语法：**

```mlir
pto.tcore.mgather.min ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子取最小值并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 $\min(\text{old}, \text{value}[r, c])$ 写回 GM（有符号/无符号按元素类型比较）。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（比较操作数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{i32, i64, ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_MIN(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.min ins(%base, %idx, %val : !GM_i32, !Idx_rm, !Val_i32_rm) outs(%old : !Val_i32_rm)
```

---

### `pto.tcore.mgather.max`

- **语法：**

```mlir
pto.tcore.mgather.max ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子取最大值并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 $\max(\text{old}, \text{value}[r, c])$ 写回 GM。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（比较操作数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{i32, i64, ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_MAX(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.max ins(%base, %idx, %val : !GM_i32, !Idx_m16, !Val_i32_m16) outs(%old : !Val_i32_m16)
```

---

### `pto.tcore.mgather.and`

- **语法：**

```mlir
pto.tcore.mgather.and ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子按位与并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 `old & value[r, c]` 写回 GM。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_AND(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.and ins(%base, %idx, %val : !GM_ui32, !Idx_m16, !Val_ui32_m16) outs(%old : !Val_ui32_m16)
```

---

### `pto.tcore.mgather.or`

- **语法：**

```mlir
pto.tcore.mgather.or ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                    [range(%r)]
                    outs(%dst : !DstTile)
```

- **语义：** 原子按位或并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 `old | value[r, c]` 写回 GM。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_OR(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.or ins(%base, %idx, %val : !GM_ui32, !Idx_m16, !Val_ui32_m16) outs(%old : !Val_ui32_m16)
```

---

### `pto.tcore.mgather.xor`

- **语法：**

```mlir
pto.tcore.mgather.xor ins(%src, %indices, %value : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子按位异或并返回旧值：读取 GM 旧值 `old` 写入 `%dst[r, c]`，并将 `old ^ value[r, c]` 写回 GM。

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`；`%dst` 不得与 `%indices` 或 `%value` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_XOR(dst, base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.xor ins(%base, %idx, %val : !GM_ui32, !Idx_m16, !Val_ui32_m16) outs(%old : !Val_ui32_m16)
```

---

### `pto.tcore.mgather.inc`

- **语法：**

```mlir
pto.tcore.mgather.inc ins(%src, %indices, %limit : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子回绕递增并返回旧值。读取 GM 旧值 `old` 写入 `%dst[r, c]`，并按上限 `limit = value[r, c]` 将新值写回 GM：
  $$\text{new} = \begin{cases} 0, & \text{old} \ge \text{limit} \\ \text{old} + 1, & \text{old} < \text{limit} \end{cases}$$

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（递增回绕上限 `limit`）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `ui32`；`%dst` 不得与 `%indices` 或 `%limit` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_INC(dst, base, indices, limit, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.inc ins(%base, %idx, %limit : !GM_ui32, !Idx_rm, !Val_ui32_rm) outs(%old : !Val_ui32_rm)
```

---

### `pto.tcore.mgather.dec`

- **语法：**

```mlir
pto.tcore.mgather.dec ins(%src, %indices, %limit : !GMView, !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !DstTile)
```

- **语义：** 原子回绕递减并返回旧值。读取 GM 旧值 `old` 写入 `%dst[r, c]`，并按回绕值 `limit = value[r, c]` 将新值写回 GM：
  $$\text{new} = \begin{cases} \text{limit}, & \text{old} == 0 \lor \text{old} > \text{limit} \\ \text{old} - 1, & 0 < \text{old} \le \text{limit} \end{cases}$$

**参数与属性：** `src`（GM 基址）、`indices`（字节偏移）、`value`（递减回绕上限 `limit`）、可选 `range`、`dst`（旧值输出）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `ui32`；`%dst` 不得与 `%indices` 或 `%limit` 重叠。

**C++ Lowering（PTO-C）：** `MGATHER_DEC(dst, base, indices, limit, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mgather.dec ins(%base, %idx, %limit : !GM_ui32, !Idx_m16, !Val_ui32_m16) outs(%old : !Val_ui32_m16)
```

---

## 二、仅写回 GM 的原子算子（`mscatter.*`，9 个）

### `pto.tcore.mscatter.add`

- **语法：**

```mlir
pto.tcore.mscatter.add ins(%indices, %value : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子加法：将 GM 地址 `base + indices[r, c]` 原地更新为 `old + value[r, c]`。

**参数与属性：** `indices`（字节偏移）、`value`（加数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{f16, bf16, f32, f64, i32, ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_ADD(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.add ins(%idx, %val : !Idx_m16, !Val_f16_m16) range(%r) outs(%base : !GM_f16)
```

---

### `pto.tcore.mscatter.min`

- **语法：**

```mlir
pto.tcore.mscatter.min ins(%indices, %value : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子取最小值：将 GM 地址 `base + indices[r, c]` 原地更新为 $\min(\text{old}, \text{value}[r, c])$。

**参数与属性：** `indices`（字节偏移）、`value`（比较操作数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{i32, i64, ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_MIN(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.min ins(%idx, %val : !Idx_rm, !Val_i32_rm) outs(%base : !GM_i32)
```

---

### `pto.tcore.mscatter.max`

- **语法：**

```mlir
pto.tcore.mscatter.max ins(%indices, %value : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子取最大值：将 GM 地址 `base + indices[r, c]` 原地更新为 $\max(\text{old}, \text{value}[r, c])$。

**参数与属性：** `indices`（字节偏移）、`value`（比较操作数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{i32, i64, ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_MAX(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.max ins(%idx, %val : !Idx_m16, !Val_i32_m16) outs(%base : !GM_i32)
```

---

### `pto.tcore.mscatter.and`

- **语法：**

```mlir
pto.tcore.mscatter.and ins(%indices, %value : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子按位与：将 GM 地址 `base + indices[r, c]` 原地更新为 `old & value[r, c]`。

**参数与属性：** `indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_AND(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.and ins(%idx, %val : !Idx_rm, !Val_ui32_rm) outs(%base : !GM_ui32)
```

---

### `pto.tcore.mscatter.or`

- **语法：**

```mlir
pto.tcore.mscatter.or ins(%indices, %value : !IdxTile, !ValTile)
                     [range(%r)]
                     outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子按位或：将 GM 地址 `base + indices[r, c]` 原地更新为 `old | value[r, c]`。

**参数与属性：** `indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_OR(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.or ins(%idx, %val : !Idx_m32, !Val_ui32_m32) outs(%base : !GM_ui32)
```

---

### `pto.tcore.mscatter.xor`

- **语法：**

```mlir
pto.tcore.mscatter.xor ins(%indices, %value : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子按位异或：将 GM 地址 `base + indices[r, c]` 原地更新为 `old ^ value[r, c]`。

**参数与属性：** `indices`（字节偏移）、`value`（按位操作数）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `{ui32, ui64}`。

**C++ Lowering（PTO-C）：** `MSCATTER_XOR(base, indices, value, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.xor ins(%idx, %val : !Idx_m16, !Val_ui32_m16) outs(%base : !GM_ui32)
```

---

### `pto.tcore.mscatter.inc`

- **语法：**

```mlir
pto.tcore.mscatter.inc ins(%indices, %limit : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子回绕递增：将 GM 地址 `base + indices[r, c]` 原地更新为 `(old >= limit) ? 0 : (old + 1)`。

**参数与属性：** `indices`（字节偏移）、`value`（递增回绕上限 `limit`）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `ui32`。

**C++ Lowering（PTO-C）：** `MSCATTER_INC(base, indices, limit, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.inc ins(%idx, %limit : !Idx_rm, !Val_ui32_rm) outs(%base : !GM_ui32)
```

---

### `pto.tcore.mscatter.dec`

- **语法：**

```mlir
pto.tcore.mscatter.dec ins(%indices, %limit : !IdxTile, !ValTile)
                      [range(%r)]
                      outs(%dst : !GMView)
```

- **语义：** 无旧值返回的原子回绕递减：将 GM 地址 `base + indices[r, c]` 原地更新为 `(old == 0 || old > limit) ? limit : (old - 1)`。

**参数与属性：** `indices`（字节偏移）、`value`（递减回绕上限 `limit`）、可选 `range`、`dst`（GM 基址视图）。

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 公共约束；元素类型限 `ui32`。

**C++ Lowering（PTO-C）：** `MSCATTER_DEC(base, indices, limit, validCol[, range], validRow)`。

**示例：**

```mlir
pto.tcore.mscatter.dec ins(%idx, %limit : !Idx_rm, !Val_ui32_rm) outs(%base : !GM_ui32)
```

---

### `pto.tcore.mscatter.popc`

- **语法：**

```mlir
pto.tcore.mscatter.popc ins(%indices : !IdxTile)
                       [range(%r)]
                       outs(%dst : !GMView)
```

- **语义：** 原子命中计数（直方图统计）。无需数据输入 Tile，对 `%indices` 有效区域内每个 lane，将其指向的 32 位无符号 GM 计数器原子加 1：`*(uint32_t*)(base + indices[r, c]) += 1`（重复指向同一地址的 lane 累计多次加 1）。

**参数与属性：**

| 参数 / 属性 | 种类 | 类型 | 说明 |
|---|---|---|---|
| `indices` | 操作数 | `ReadTile` | 字节位移索引 Tile（`i32/ui32/i64/ui64`） |
| `range` | 可选操作数 | `!pto.tcore.indexed_byte_range` | 可选字节位移范围 |
| `dst` | 操作数（输出） | `!pto.tcore.partition_tensor_view<...xui32>` | 目标 `ui32` GM 计数器基址视图 |

**约束：** 满足 [§8.0](#80-公共原子约束与-dtype-分类表) 布局与索引约束；`dst` 的元素类型必须为 `ui32`，且每个目标地址须 4 字节对齐。

**C++ Lowering（PTO-C）：** `MSCATTER_POPC(base, indices, validCol[, range], validRow)`（由 `%indices` 的静态有效行列发射 `validCol`/`validRow`）。

**示例：**

```mlir
pto.tcore.mscatter.popc ins(%idx : !Idx_rm) range(%r) outs(%counters : !GM_ui32)
```
