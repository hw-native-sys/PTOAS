# 9. 矩阵

> **类别：** CUBE 矩阵乘（`tmatmul*`）、矩阵向量乘（`tgemv*`）、MX 微缩放与 Fixp 融合后处理

本章介绍全部 12 个 TCore 矩阵算子：6 个通用矩阵乘（`tmatmul`、`tmatmul.acc`、`tmatmul.bias`、`tmatmul.mx`、`tmatmul.mx.acc`、`tmatmul.mx.bias`）与 6 个矩阵向量乘（`tgemv`、`tgemv.acc`、`tgemv.bias`、`tgemv.mx`、`tgemv.mx.acc`、`tgemv.mx.bias`），以及它们共享的存储/分片、MX 缩放与 Fixp 融合后处理契约。

---

## 9.0 矩阵通用契约与 Fixp 融合后处理

### 通用语法骨架

全部 12 个矩阵算子共享统一的可选子句与属性语法（所有 Tile 操作数均须为**完整 `!pto.tcore.tile_buf`**，不接受分片视图）：

```mlir
pto.tcore.<matrix_op> ins(<primaries> : <types>)
  outs(%dst : !DstTile)
  [group_m(%gm : ui64|i64)]
  [quant(%q : ui64|i64|!QuantTile)]
  [activation(%act : ui64|i64|!ActTile)]
  [cscale(%cs : !CScaleTile)]
  [row_in(%rin : !RowTile)]
  [row_out(%rout : !RowTile)]
  [group_out(%gout : !GroupTile)]
  [{scale_mask = <0..3> : i32, pre_quant = "...", relu = "...", group_n = <N> : i32,
    transpose_a, transpose_b, raw_acc, acc_hint, max_abs}]
```

### 存储域、布局与几何方向

- **合法存储组合：**
  - `tmatmul*` 支持 3 种主操作数存储配对：`Local A / Local B`、`Local A / Shared B`、`Shared A / Shared B`（**禁止 `Shared A / Local B`**）；
  - `tgemv*` **仅支持 `Local A / Local B`**，且要求 `lhs` 有效形状为 `1×K`、`dst` 有效形状为 `1×N`。
- **布局要求：**
  - `%dst` 必须为 `local`，布局为 `m16` 或 `m32`；
  - `Local A` 须与 `%dst` 同布局（`m16` 或 `m32`），`Local B` 须为 `n8`；
  - `Shared A`、`Shared B` 均为 `row_major`。
- **逻辑维度 $(M, K, N)$ 与 Shared B 转置约定：**
  - `Local A` / `Shared A`（无 `transpose_a`）：$M \times K$；`Shared A` 带 `transpose_a`：$K \times M$；
  - `Local B`：$K \times N$；
  - **`Shared B`（无 `transpose_b`）：存储为 $N \times K$**；**`Shared B` 带 `transpose_b`：存储为 $K \times N$**；
  - 要求 $K_A == K_B$、`dst.validCols == N`；若主操作数为 4-bit 打包且位于 `shared`，要求 $K$ 与该 Tile 的物理列宽 `cols` 均为**偶数**。
- **Core4 协作分片与 `group_m`：**
  - `Shared A / Shared B`：`group_M = M ∈ [1, 128]`；当 `group_M <= 64` 时每 PE 输出 `dst.validRows == 16`，当 `65 <= group_M <= 128` 时 `dst.validRows == 32`；
  - `Local A / Shared B`：A 必须提供 16 或 32 行每 PE 分片，可选 `group_m`（动态 `ui64` 或常量 `i64`）默认 `4 * A.validRows`；常量 `group_m` 须在 `[1, 128]` 且与每 PE 分片行高一致。状态分析按各 PE 计算 `activeRows[p] = clamp(group_m - p * shardRows, 0, shardRows)`，保护尾片未定义行不被误读；
  - `Local A / Local B` 或 `Shared A / Shared B` 均**禁止**指定 `group_m`。

### 数值类与累加器类型

| 形态 | 数值类 | 允许的主操作数 A / B dtype（A、B 须同属一类） | 累加器类型 |
|---|---|---|---|
| **非 MX** | 浮点 | `f16`、`bf16`、`f32`、`tf32`、`!pto.tcore.hf32`、`!pto.tcore.hif8`、`f8E4M3FN`、`f8E5M2`、`!pto.tcore.f6E3M2`、`!pto.tcore.f6E2M3`、`!pto.tcore.f4E2M1x2`、`!pto.tcore.f4E1M2x2` | `f32` |
| **非 MX** | 有符号整数 | `i8`、`i16`、`!pto.tcore.s4x2` | `i32` |
| **非 MX** | 无符号整数 | `ui8`、`ui16`、`!pto.tcore.u4x2` | `ui32` |
| **MX** | 浮点 / 微缩放 | `f16`、`bf16`（无需 scale）；`f8E4M3FN`、`f8E5M2`、`!pto.tcore.f4E2M1x2`、`!pto.tcore.f4E1M2x2`（需 `f8E8M0` scale，组宽 32）；`!pto.tcore.hif4x2`（需 `ui32` scale，组宽 64，**仅 `tmatmul.mx*`，不支持 `tgemv.mx*`**） | `f32` |

### MX 缩放与 `scale_mask`

- 仅 `.mx*` 算子允许 `scale_mask` 属性（整数 `0..3`，省略时默认 `3`）：bit 0 控制左缩放 `sa` 存在，bit 1 控制右缩放 `sb` 存在，且必须与 A/B 的 dtype 是否需要缩放严格匹配。
- 缩放 Tile 须与对应主操作数位于同一存储域（`local` 用 `blayout=m32`，`shared` 用 `blayout=row_major`）；Local B 缩放额外要求 `N <= 32`。
- 有效形状：A 缩放为 $M \times \lceil K / \text{group} \rceil$，B 缩放为 $N \times \lceil K / \text{group} \rceil$（$\text{group} = 64$ 用于 `hif4x2`，其余为 $32$）。

### Fixp 融合后处理参考

#### 1. `pre_quant`（27 种模式）与 `quant` 操作数

- **3 种无参模式**（禁止传入 `quant` 操作数）：
  - `"None"`（默认）：`dst.dtype == accType`；
  - `"F322F16"`：`accType = f32` → `dst.dtype = f16`；
  - `"F322BF16"`：`accType = f32` → `dst.dtype = bf16`。
- **12 组有参模式**（标量模式 `quant` 须为动态 `ui64` 或常量 `i64`；`V*` 向量模式 `quant` 须为 Local `n8` `ui64` `1×N` Tile）：

| 标量模式 | 向量模式（`V*`） | 要求累加器 | 要求输出 dtype | 标量控制字合法位域 |
|---|---|---|---|---|
| `REQS8Pre` | `VREQS8Pre` | `i32` | `i8` | FP19 `[31:13]` + offset `[45:37]`（9 bit） |
| `DEQF16` | `VDEQF16` | `i32` | `f16` | FP19 `[31:13]` |
| `SHIFTS322S16` | `VSHIFTS322S16` | `i32` | `i16` | shift `[35:32]`（4 bit），其余位为 0 |
| `QF322S4Pre` | `VQF322S4Pre` | `i32` | `!pto.tcore.s4x2` | FP19 `[31:13]` + offset `[41:37]`（5 bit） |
| `QF322S16Pre` | `VQF322S16Pre` | `i32` | `i16` | FP19 `[31:13]` + offset `[53:37]`（17 bit） |
| `QS322BF16Pre` | `VQS322BF16Pre` | `i32` | `bf16` | FP19 `[31:13]` |
| `QF322S8Pre` | `VQF322S8Pre` | `f32` | `i8` | FP19 `[31:13]` + offset `[45:37]`（9 bit） |
| `QF322HIF8Pre` | `VQF322HIF8Pre` | `f32` | `!pto.tcore.hif8` | FP19 `[31:13]` |
| `QF322FP8Pre` | `VQF322FP8Pre` | `f32` | `f8E4M3FN` | FP19 `[31:13]` |
| `QF322F32Pre` | `VQF322F32Pre` | `f32` | `f32` | FP19 `[31:13]` |
| `QF322F16Pre` | `VQF322F16Pre` | `f32` | `f16` | FP19 `[31:13]` |
| `QF322BF16Pre` | `VQF322BF16Pre` | `f32` | `bf16` | FP19 `[31:13]` |

*(注：FP19 合法性要求指数域 `[18:10]` 为规格化值 `1..254`，且未定义保留位全为 0。)*

#### 2. `relu` 与 `activation` 操作数

- `"None"`（默认）或 `"Relu"`：禁止传入 `activation` 操作数；
- `"LRelu"`：`activation` 须为动态 `ui64` 或常量 `i64`（常量须为 `0` 或合法 FP19 斜率）；
- `"PRelu"`：`activation` 须为 Local `n8` `ui64` `1×N` Tile。

#### 3. `cscale`、融合归约与控制标志

- **`cscale(%cs)`：** 仅允许用于 FP32 累加的 `tmatmul.acc` / `tmatmul.mx.acc`（**不支持 `tgemv*`**），要求 Local `m32` `ui8` `M×1` Tile。
- **`row_in` / `row_out` / `group_out` / `group_n` / `max_abs`：**
  - `row_in` 必须与 `row_out` 同用；`group_out` 必须与 `group_n` 属性成对出现，且 `group_n ∈ {8, 16, 32, 48, 64, 80, 96, 112, 128}`；`max_abs` 必须至少存在 `row_out` 或 `group_out` 之一；
  - 所有归约 Tile 须为 `local`，与 `%dst` 同 M 布局、同 `validRows`、同 dtype 且须属于 `{f16, bf16, f32}`；`row_in`/`row_out` 有效列宽为 `1`，`group_out` 有效列宽为 $\lceil N / \text{group\_n} \rceil$。
- **控制位：**
  - `transpose_a` / `transpose_b`：仅当对应主操作数位于 `shared` 时合法；
  - `acc_hint`：仅限 `.acc` 形态；
  - `raw_acc`：禁止与非 `"None"` 的 `pre_quant`、非 `"None"` 的 `relu`、`row_out` 或 `group_out` 混用（可与合法 `cscale` 及 `acc_hint` 组合）。
- **禁止 alias 与角色约束：** `%dst`、`%row_out`、`%group_out` 均不得与任何输入或其他输出重复出现；角色分析要求 `lhs → Left`、`rhs → Right`。

#### 4. C++ Lowering 公共规则

- 若使用任何非默认后处理/控制属性，生成 `pto::fixp::keep_acc()` / `convert<...>()` / `scalar<...>(quant)` / `vector<...>(quant)` 并按需链式拼接 `.relu()` / `.lrelu(act)` / `.prelu(act)` / `.cscale(cs)` / `.row_max([in,] out)` / `.template group_max<N>(out)` / `.max_abs()` / `.raw_acc()` / `.acc_hint()` / `.transpose_a()` / `.transpose_b()`；
- 对 `.mx*` 的单侧 scale（`scale_mask ∈ {1, 2}`）或无 scale 且带 `group_m` 形态，显式发射模板实参 `<ScaleMask>` 并用 `pto::fixp::NoOperand` 补齐缺失缩放槽位；
- **重要参数顺序差异：** MLIR 侧 `tmatmul*` 与 `tgemv*` 均按数学顺序写 `(lhs, rhs)`；C++ Lowering 时 **`TMATMUL*` 保持 `(lhs, rhs)`，而 `TGEMV*` 按 PTO-C 接口将矩阵 `rhs` 置于向量 `lhs` 之前**（即 `TGEMV*(d[, c], rhs[, sb], lhs[, sa][, bias][, options])`）。

---

## 一、矩阵乘系列（`tmatmul*`，6 个）

### `pto.tcore.tmatmul`

- **语法：**

```mlir
pto.tcore.tmatmul ins(%a, %b : !A, !B) outs(%d : !D)
  [group_m(...)] [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 计算矩阵乘 $D = \text{Fixp}(A \times B)$。

**参数与属性：** 主操作数 `primaries = (%a, %b)`，输出 `%d`，支持 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) 除 `scale_mask`、`cscale`、`acc_hint` 外的全部子句与属性。

**约束：** 遵循 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) 非 MX 规则（支持 `Local/Local`、`Local/Shared`、`Shared/Shared`；禁止 `scale_mask`、`cscale`、`acc_hint`）。

**C++ Lowering（PTO-C）：** `TMATMUL(d, a, b[, options][, group_m])`。

**示例：**

```mlir
pto.tcore.tmatmul ins(%a, %b : !Local16x4f32m16, !Shared10x4f32row_major)
  outs(%d : !Local16x10f32m16) group_m(%m : ui64) {relu = "Relu"}
```

---

### `pto.tcore.tmatmul.acc`

- **语法：**

```mlir
pto.tcore.tmatmul.acc ins(%c, %a, %b : !C, !A, !B) outs(%d : !D)
  [group_m(...)] [quant(...)] [activation(...)] [cscale(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 带累加器矩阵乘 $D = \text{Fixp}(\text{cscale} \odot C + A \times B)$（无 `cscale` 时为 $C + A \times B$）。

**参数与属性：** 主操作数 `primaries = (%c, %a, %b)`（累加器 `%c` 在最前），输出 `%d`，支持 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) 除 `scale_mask` 外的全部子句与属性（含 `cscale` 与 `acc_hint`）。

**约束：**

- `%c` 须为 `local`，与 `%d` 同 M 布局、同 `(validRows, validCols)`，dtype 等于累加器类型；当 `pre_quant == "None"` 时 `%c` 与 `%d` 物理容量须一致；
- `%d` 不得与 `%c`、`%a`、`%b` 重叠；禁止 `scale_mask`；其余遵循 [§9.0](#90-矩阵通用契约与-fixp-融合后处理)。

**C++ Lowering（PTO-C）：** `TMATMUL_ACC(d, c, a, b[, options][, group_m])`。

**示例：**

```mlir
pto.tcore.tmatmul.acc ins(%c, %a, %b : !Local3x10f32m32, !Local3x4f32m32, !Local4x10f32n8)
  outs(%d : !Local3x10f32m32) cscale(%cs : !Local3x1ui8m32) {raw_acc, acc_hint}
```

---

### `pto.tcore.tmatmul.bias`

- **语法：**

```mlir
pto.tcore.tmatmul.bias ins(%a, %b, %bias : !A, !B, !Bias) outs(%d : !D)
  [group_m(...)] [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 带逐列偏置的矩阵乘 $D[i, j] = \text{Fixp}((A \times B)[i, j] + \text{bias}[0, j])$。

**参数与属性：** 主操作数 `primaries = (%a, %b, %bias)`，输出 `%d`，支持除 `scale_mask`、`cscale`、`acc_hint` 外的全部子句与属性。

**约束：** `%bias` 须为 `local`、`blayout=n8`、有效形状 `1×N`、dtype 等于累加器类型；其余遵循 [§9.0](#90-矩阵通用契约与-fixp-融合后处理)。

**C++ Lowering（PTO-C）：** `TMATMUL_BIAS(d, a, b, bias[, options][, group_m])`。

**示例：**

```mlir
pto.tcore.tmatmul.bias ins(%a, %b, %bias : !Local3x4f32m32, !Local4x10f32n8, !Local1x10f32n8)
  outs(%d : !Local3x10i8m32) quant(%q : !Local1x10ui64n8) activation(%p : !Local1x10ui64n8)
  {pre_quant = "VQF322S8Pre", relu = "PRelu"}
```

---

### `pto.tcore.tmatmul.mx`

- **语法：**

```mlir
// scale_mask = 3（默认，双侧缩放）
pto.tcore.tmatmul.mx ins(%a, %sa, %b, %sb : !A, !SA, !B, !SB) outs(%d : !D) [...]
// scale_mask = 1（仅左缩放） / 2（仅右缩放） / 0（无缩放）
pto.tcore.tmatmul.mx ins(%a, %sa, %b : !A, !SA, !B) outs(%d : !D) {scale_mask = 1 : i32}
```

- **语义：** 微缩放（MX）矩阵乘：按组将缩放因子应用于 A/B 后在 FP32 中累加，并经过可选 Fixp 后处理输出到 `%d`。

**参数与属性：** 主操作数按 `scale_mask` 为 `(%a[, %sa], %b[, %sb])`，支持 `scale_mask ∈ 0..3` 及除 `cscale`、`acc_hint` 外的全部子句与属性。

**约束：** 遵循 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) MX 规则（累加器恒为 `f32`，支持 `hif4x2` 及全部 FP8/FP4/FP16/BF16 组合与 Local/Shared 存储配对）。

**C++ Lowering（PTO-C）：** `TMATMUL_MX[<ScaleMask>](d, a[, sa], b[, sb][, options][, group_m])`（单侧 scale 或无 scale 带 `group_m` 时显式传 `<ScaleMask>` 与 `NoOperand`）。

**示例：**

```mlir
pto.tcore.tmatmul.mx ins(%a, %sa, %b, %sb : !Tile3x35xf8E4M3FN_m32, !Tile3x2x_f8E8M0_m32, !Tile35x7x_f4E2M1x2_n8, !Tile7x2x_f8E8M0_m32)
  outs(%d : !Tile3x7xf32_m32)
```

---

### `pto.tcore.tmatmul.mx.acc`

- **语法：**

```mlir
pto.tcore.tmatmul.mx.acc ins(%c, %a[, %sa], %b[, %sb] : ...) outs(%d : !D)
  [group_m(...)] [quant(...)] [activation(...)] [cscale(...)] [row_in(...)] [row_out(...)] [group_out(...)]
  [{scale_mask = <0..3> : i32, ...}]
```

- **语义：** 带累加器（及可选 `cscale`）的微缩放矩阵乘。

**参数与属性：** 主操作数为 `(%c, %a[, %sa], %b[, %sb])`，支持 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) **全部**子句与属性（含 `scale_mask`、`cscale`、`acc_hint`）。

**约束：** 同时满足 `tmatmul.acc` 的累加器约束与 `tmatmul.mx` 的 MX 缩放约束。

**C++ Lowering（PTO-C）：** `TMATMUL_MX_ACC[<ScaleMask>](d, c, a[, sa], b[, sb][, options][, group_m])`。

**示例：**

```mlir
pto.tcore.tmatmul.mx.acc ins(%c, %a, %sa, %b, %sb : !C, !SharedA, !SharedSA, !SharedB, !SharedSB)
  outs(%d : !C) cscale(%cs : !Local16x1ui8m32) {scale_mask = 3 : i32, transpose_a, transpose_b, raw_acc}
```

---

### `pto.tcore.tmatmul.mx.bias`

- **语法：**

```mlir
pto.tcore.tmatmul.mx.bias ins(%a[, %sa], %b[, %sb], %bias : ...) outs(%d : !D)
  [group_m(...)] [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)]
  [{scale_mask = <0..3> : i32, ...}]
```

- **语义：** 带逐列偏置的微缩放矩阵乘。

**参数与属性：** 主操作数为 `(%a[, %sa], %b[, %sb], %bias)`，支持 `scale_mask ∈ 0..3` 及除 `cscale`、`acc_hint` 外的全部子句与属性。

**约束：** 同时满足 `tmatmul.bias` 的 `bias` 约束（`local n8 1×N f32`）与 `tmatmul.mx` 的 MX 缩放约束。

**C++ Lowering（PTO-C）：** `TMATMUL_MX_BIAS[<ScaleMask>](d, a[, sa], b[, sb], bias[, options][, group_m])`。

**示例：**

```mlir
pto.tcore.tmatmul.mx.bias ins(%a, %b, %bias : !Local3x32f16m16, !Local32x8f16n8, !Local1x8f32n8)
  outs(%d : !Local3x8f32m16) {scale_mask = 0 : i32, relu = "Relu"}
```

---

## 二、矩阵向量乘系列（`tgemv*`，6 个）

> **GEMV 共性差异提醒：** 所有 `tgemv*` 均只接受 **Local 输入**（`lhs` 为 `1×K` 的 `m16`/`m32` 行向量，`rhs` 为 `K×N` 的 `n8` 矩阵，`dst` 为 `1×N` 的 `m16`/`m32` 行向量）；不支持 `Shared`、`group_m`、`transpose_a`、`transpose_b`、`cscale` 及 `hif4x2`；其余数值类、MX 缩放与 Fixp 后处理（`pre_quant`、`relu`、`row_in/row_out`、`group_out/group_n`、`max_abs`、`raw_acc`、`acc_hint`）与 `tmatmul*` 一致。

### `pto.tcore.tgemv`

- **语法：**

```mlir
pto.tcore.tgemv ins(%vec, %mtx : !Vec1xK, !MtxKxN) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 矩阵向量乘 $D_{1 \times N} = \text{Fixp}(\text{vec}_{1 \times K} \times \text{mtx}_{K \times N})$。

**参数与属性：** 主操作数 `primaries = (%vec, %mtx)`，输出 `%d`。

**约束：** 满足 GEMV 共性与 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) 非 MX 规则（禁止 `scale_mask`、`cscale`、`acc_hint`、`group_m`、`transpose_*`）。

**C++ Lowering（PTO-C）：** `TGEMV(d, mtx, vec[, options])`（注意 C++ 中 `mtx` 在 `vec` 之前）。

**示例：**

```mlir
pto.tcore.tgemv ins(%vec, %mtx : !Tile1x5xf16_m32, !Tile5x7xbf16_n8) outs(%d : !Tile1x7xf32_m32)
```

---

### `pto.tcore.tgemv.acc`

- **语法：**

```mlir
pto.tcore.tgemv.acc ins(%c, %vec, %mtx : !C1xN, !Vec1xK, !MtxKxN) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 带累加器矩阵向量乘 $D_{1 \times N} = \text{Fixp}(C_{1 \times N} + \text{vec}_{1 \times K} \times \text{mtx}_{K \times N})$。

**参数与属性：** 主操作数 `primaries = (%c, %vec, %mtx)`，输出 `%d`，支持 `acc_hint`（不支持 `cscale`）。

**约束：** `%c` 须为 `local`、同 M 布局、有效形状 `1×N`、dtype 等于累加器类型（无 `pre_quant` 时与 `%d` 同容量）；禁止 `cscale` 与 `scale_mask`。

**C++ Lowering（PTO-C）：** `TGEMV_ACC(d, c, mtx, vec[, options])`。

**示例：**

```mlir
pto.tcore.tgemv.acc ins(%c, %vec, %mtx : !Tile1x7xf32_m32, !Tile1x5xf16_m32, !Tile5x7xbf16_n8)
  outs(%d : !Tile1x7xf32_m32) {acc_hint}
```

---

### `pto.tcore.tgemv.bias`

- **语法：**

```mlir
pto.tcore.tgemv.bias ins(%vec, %mtx, %bias : !Vec1xK, !MtxKxN, !Bias1xN) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)] [{...}]
```

- **语义：** 带偏置矩阵向量乘 $D[0, j] = \text{Fixp}((\text{vec} \times \text{mtx})[0, j] + \text{bias}[0, j])$。

**参数与属性：** 主操作数 `primaries = (%vec, %mtx, %bias)`，输出 `%d`。

**约束：** `%bias` 须为 `local` `n8` 有效形状 `1×N` 且 dtype 等于累加器类型；满足 GEMV 共性约束。

**C++ Lowering（PTO-C）：** `TGEMV_BIAS(d, mtx, vec, bias[, options])`。

**示例：**

```mlir
pto.tcore.tgemv.bias ins(%vec, %mtx, %bias : !Tile1x5xf16_m32, !Tile5x7xbf16_n8, !Tile1x7xf32_n8)
  outs(%d : !Tile1x7xf32_m32)
```

---

### `pto.tcore.tgemv.mx`

- **语法：**

```mlir
pto.tcore.tgemv.mx ins(%vec[, %svec], %mtx[, %smtx] : ...) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)]
  [{scale_mask = <0..3> : i32, ...}]
```

- **语义：** 微缩放（MX）矩阵向量乘，支持 FP8 / FP4（`f4E2M1x2`、`f4E1M2x2`）与 FP16/BF16 混合组合，FP32 累加后经可选 Fixp 后处理输出。

**参数与属性：** 主操作数按 `scale_mask` 为 `(%vec[, %svec], %mtx[, %smtx])`，支持 `scale_mask ∈ 0..3`。

**约束：** 满足 GEMV 共性与 [§9.0](#90-矩阵通用契约与-fixp-融合后处理) MX 规则；**不支持 `!pto.tcore.hif4x2`**；缩放 Tile 均为 Local `m32` `f8E8M0`（`svec` 为 `1×ceil(K/32)`，`smtx` 为 `N×ceil(K/32)` 且 `N <= 32`）。

**C++ Lowering（PTO-C）：** `TGEMV_MX[<ScaleMask>](d, mtx[, smtx], vec[, svec][, options])`（注意 C++ 中 `mtx/smtx` 在 `vec/svec` 之前）。

**示例：**

```mlir
pto.tcore.tgemv.mx ins(%vec, %svec, %mtx, %smtx : !Tile1x35x_f4E1M2x2_m16, !Tile1x2x_f8E8M0_m32, !Tile35x7xf8E5M2_n8, !Tile7x2x_f8E8M0_m32)
  outs(%d : !Tile1x7xf32_m16)
```

---

### `pto.tcore.tgemv.mx.acc`

- **语法：**

```mlir
pto.tcore.tgemv.mx.acc ins(%c, %vec[, %svec], %mtx[, %smtx] : ...) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)]
  [{scale_mask = <0..3> : i32, ...}]
```

- **语义：** 带 FP32 累加器的微缩放矩阵向量乘。

**参数与属性：** 主操作数为 `(%c, %vec[, %svec], %mtx[, %smtx])`，支持 `scale_mask ∈ 0..3` 与 `acc_hint`（不支持 `cscale`）。

**约束：** 同时满足 `tgemv.acc` 与 `tgemv.mx` 约束（禁止 `hif4x2` 与 `cscale`）。

**C++ Lowering（PTO-C）：** `TGEMV_MX_ACC[<ScaleMask>](d, c, mtx[, smtx], vec[, svec][, options])`。

**示例：**

```mlir
pto.tcore.tgemv.mx.acc ins(%c, %vec, %svec, %mtx, %smtx : !Tile1x7xf32_m16, !Tile1x35x_f4E1M2x2_m16, !Tile1x2x_f8E8M0_m32, !Tile35x7xf8E5M2_n8, !Tile7x2x_f8E8M0_m32)
  outs(%d : !Tile1x7xf32_m16)
```

---

### `pto.tcore.tgemv.mx.bias`

- **语法：**

```mlir
pto.tcore.tgemv.mx.bias ins(%vec[, %svec], %mtx[, %smtx], %bias : ...) outs(%d : !Dst1xN)
  [quant(...)] [activation(...)] [row_in(...)] [row_out(...)] [group_out(...)]
  [{scale_mask = <0..3> : i32, ...}]
```

- **语义：** 带 FP32 偏置的微缩放矩阵向量乘。

**参数与属性：** 主操作数为 `(%vec[, %svec], %mtx[, %smtx], %bias)`，支持 `scale_mask ∈ 0..3`。

**约束：** 同时满足 `tgemv.bias`（`bias` 为 Local `n8` `1×N` `f32`）与 `tgemv.mx` 约束（禁止 `hif4x2`）。

**C++ Lowering（PTO-C）：** `TGEMV_MX_BIAS[<ScaleMask>](d, mtx[, smtx], vec[, svec], bias[, options])`。

**示例：**

```mlir
pto.tcore.tgemv.mx.bias ins(%vec, %svec, %mtx, %smtx, %bias : !Tile1x35x_f4E1M2x2_m16, !Tile1x2x_f8E8M0_m32, !Tile35x7xf8E5M2_n8, !Tile7x2x_f8E8M0_m32, !Tile1x7xf32_n8)
  outs(%d : !Tile1x7xf32_m16)
```
