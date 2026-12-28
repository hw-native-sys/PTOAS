# 1. TCore TileOp 总览

本系列已开放的接口遵循 [PTO-C TileOpReference](https://github.com/LinxISA/PTO-C/tree/c55ccbca8ad8801c10651f18f3aa02a5b65ac4b4/reference/TileOpReference)。下文列出各操作的 IR 约束和固定版 CPU-SIM 所需的兼容处理。

> **类别：** 基础概念与编译流程
> **目标架构：** `--pto-arch=tcore`（`pto.target_arch = "tcore"`）

本章介绍 PTOAS 独立 TCore TileOp IR（`pto.tcore.*`）的整体定位、模块与函数规范、Tile 角色与状态验证机制、章节结构，以及 CPU-SIM 和设备端的编译验证流程。在查阅具体算子章节前建议先阅读本章与 [第 2 章 类型与属性](02-types-and-attributes.md)。

---

## 1.1 什么是 TCore TileOp IR

**TCore TileOp IR** 是 PTOAS 面向 TCore 架构（PTO-C）建立的独立方言表层，所有类型与操作统一位于 `pto.tcore.*` 命名空间，与 Ascend 后端的 `pto.*` / `pto.vmi.*` / `pto.mi.*` 完全解耦：

- **显式缓冲与分片模型：** Tile 对象通过 `pto.tcore.alloc_tile`、`pto.tcore.tload.shared` 或 `pto.tcore.writer_finish` 创建，支持 Local（单 PE，上限 64 KiB）与 Shared（Core4 4-PE 共享，上限 256 KiB）两级存储域，并通过 `tile_reader` / `tile_writer` 实现 128B CELL 粒度的分片借用与代际组装。
- **目标无关 EmitC 下降：** `ptoas --pto-arch=tcore` 校验 IR 契约、状态与 Tile 角色后，直接构造 EmitC 并翻译为 C++20 源码：
  - 主机 CPU 仿真分支（`#else`）：包含 `<pto/pto-inst.hpp>`，对接 `pto-isa !2202`（`071f422b1c3d6f254af181ddf26c38323f5074da`）的 TCore PTO-C CPU 模拟器；
  - 设备编译分支（`#ifdef PTOAS_TCORE_DEVICE`）：包含 `<common/pto_tileop.hpp>`，对接 PTO-C 设备头与设备端 LLVM 工具链。
- **确定性前向校验：** 所有非法类型、布局、容量、越界常量、alias 冲突、读未初始化与角色冲突都在 IR 编译阶段阻断，不留给下游 C++ 模板实例化报错。

---

## 1.2 手册章节地图

本手册按算子功能类别拆分，每个算子提供独立的语法、语义、参数表、合法性约束、C++ Lowering 与示例：

| 章节 | 文件 | 涵盖内容 |
|---|---|---|
| 第 1 章 | [01-overview.md](01-overview.md) | 架构总览、函数规范、角色与状态分析、编译与验证流程 |
| 第 2 章 | [02-types-and-attributes.md](02-types-and-attributes.md) | 27 种元素 dtype、Tile/GM/Predicate/Fragment 类型、布局与 CELL 容量公式、控制字约定 |
| 第 3 章 | [03-address-and-blocks.md](03-address-and-blocks.md) | **地址与块操作**：`alloc_tile`、`tile_reader`、`tile_read`、`tile_writer`、`writer_{first,middle,last,single,finish,core4}`、`reinterpret_tile`、`tlea` |
| 第 4 章 | [04-transfer.md](04-transfer.md) | **传输**：`tload`（Local / Shared / 权重）、`tload.shared`、`tstore`、`tmov`、`tprefetch`、`gmov` |
| 第 5 章 | [05-sequence-and-local-index.md](05-sequence-and-local-index.md) | **序列与 Local 索引**：`tci`、`ttri`、`tgather`、`tscatter` |
| 第 6 章 | [06-rearrangement.md](06-rearrangement.md) | **重排**：`tpack`、`tunpack`、`tpermute`、`tshuf`、`tgpr2t` |
| 第 7 章 | `07-indexed-gm.md`（!568） | **索引 GM**：`indexed_byte_range`、`mgather`、`mgather.mask`、`mscatter`、`mscatter.mask` |
| 第 8 章 | `08-atomics.md`（!568） | **原子**：`mgather.{cas,exch,add,min,max,and,or,xor,inc,dec}`、`mscatter.{add,min,max,and,or,xor,inc,dec,popc}` |
| 第 9 章 | `09-matrix.md`（!569） | **矩阵**：`tmatmul` / `tmatmul.{acc,bias,mx,mx.acc,mx.bias}`、`tgemv` / `tgemv.{acc,bias,mx,mx.acc,mx.bias}` 与 Fixp 融合后处理 |
| 第 10 章（预留） | `10-elementwise.md` | **逐元素**（含基线 `tadd`、`texp` 与后续逐元素算术/位运算/移位） |
| 第 11 章（预留） | `11-scalar.md` | **标量**（tile-scalar 算术/位运算/移位与 `texpands`） |
| 第 12 章（预留） | `12-reduction.md` | **规约**（含基线 `trowmax`、`trowsum` 与行列归约/ArgMax/ArgMin） |
| 第 13 章（预留） | `13-broadcast.md` | **广播**（含基线 `trowexpandsub`、`trowexpanddiv` 与行列广播扩展） |
| 第 14 章（预留） | `14-compare-and-convert.md` | **比较与转换**（谓词分配、比较、选择与类型转换） |

> **关于基线向量/归约/行广播 6 个算子（`tadd`、`texp`、`trowmax`、`trowsum`、`trowexpandsub`、`trowexpanddiv`）：** 这 6 个算子属于第 10 / 12 / 13 章大类（预留归口统一维护）。在当前基础架构中，它们已同步扩展支持 `read_view` / `write_view` / `reinterpret_view` 分片操作数与全套基础算术/浮点 dtype（`i8/i16/i32/i64/ui8/ui16/ui32/ui64` 及 `f16/bf16/f32/f64/tf32/hf32/f8E4M3FN/f8E5M2`，其中 `texp` 仅浮点），且归约/重解释输入禁止以 `rcpE6M2` 作为底层存储。

---

## 1.3 模块、函数规范与 C++ ABI

### 模块属性

- 顶层 `module` 必须携带 `pto.target_arch = "tcore"`；
- 可选属性仅允许 `pto.tcore_profile = "cpu-sim"`；其他未识别模块属性均报错；
- 模块顶层只允许包含有函数体的 `func.func` 定义（不接受外部声明或其他顶层 op）。

### 函数体与入口签名

- 每个函数为**单基本块直线函数**，返回类型必须为空（`void`），以 `return` 结束；当前 profile 不允许控制流与普通 `func.call`；
- C++ 发射保留入口的原始符号名，要求使用 ASCII 标识符，且不能使用 C++20 关键字、`main`、`std`、`pto`、`ptoas_tcore` 或生成代码的头文件保护宏名。仅做 IR 往返时可保留其他 MLIR 符号名。
- 标量常量仅支持 signless `i16`、`i32`、`i64`（`arith.constant`）；
- 入口参数允许的类型与生成的 `extern "C"` C++ 签名映射如下：

| MLIR 入口参数类型 | C++ `extern "C"` 形参展开 | 说明 |
|---|---|---|
| `!pto.tcore.partition_tensor_view<RxCxT>` | `T* base, int32_t row_stride` | 二维 GM 视图；`row_stride` 单位为逻辑元素，内维连续。仅用于 `tprefetch` 或原子索引时保留原指针，其余路径构造 `pto::GlobalTensor` |
| `!pto.tcore.weight_view<N, T>` | `T* base` | 连续权重 GM 视图，由编译器封装为轻量 `GlobalTensor` |
| `!pto.tcore.predicate_ref<!Tile>` | `const pto::PredicateTile<...>&` | 调用方初始化的只读借用谓词对象 |
| `i16` / `i32` / `i64` / `ui16` / `ui32` / `ui64` | `int16_t` / `int32_t` / `int64_t` / `uint16_t` / `uint32_t` / `uint64_t` | 标量参数；`i64` 控制字常量在 C++ 中以 `ULL` 后缀按 64 位无符号位模式传递 |

### 操作数顺序约定

- **MLIR 表层：** 统一采用目标后置（`ins(...) outs(...)`）；
- **C++ Lowering：** 自动反转为 PTO-C 目标前置（如 `OP(dst, src0, ...)`）；带显式模板参数的操作按目标头定义顺序生成模板实参。

---

## 1.4 Tile 角色分析与初始化状态校验

`ptoas` 在 `--emit-pto-ir` 与默认 C++ 代码生成两个入口都会执行完整的五层校验：

1. **类型校验（Type Verifier）：** 检查 27 种支持 dtype、正二维尺寸、正静态 valid 区域、Local ≤ 64 KiB / Shared ≤ 256 KiB 容量上限、CUBE 布局行数与 64 位对齐约束。
2. **算子契约（Op Verifier）：** 检查操作数种类、布局、dtype、valid shape 匹配、控制字保留位与常量取值域、禁止原地 alias（含 `tile_read` / `reinterpret_tile` 追踪到同一底层 tile 的重叠区域检测）。
3. **分片生命周期（Fragment State）：** 校验 `tile_writer` 的 `first → middle* → last` 或 `single` 状态机、每个 `write_view` 仅消费一次、CELL 区间不重叠且不越界、结束前必须调用 `writer_finish`；对 Shared writer 校验所有父 CELL 精确覆盖一次。
4. **读写初始化状态（Tile State）：**
   - `alloc_tile` 产出的 tile 初始为未初始化，读未初始化 tile 直接报错；
   - Local tile 按每 PE（4 PE）分别追踪已初始化有效行前缀；CUBE `tload` 会填充物理尾区，`writer_finish` 产出的 Local tile 按实际写入的位图检查后续 `tile_read` 覆盖范围；
   - Shared tile 必须经单 PE/多 PE `tload`、`tload.shared`、`tmov` 或 `writer_finish` 发布（`Published`）后才允许读取，禁止读未发布或零掩码未覆盖的 Shared tile。
5. **C++ Tile 角色分析（`TCoreTileRoleAnalysis`）：**
   - 矩阵乘/GEMV 的左操作数要求 `pto::TileType::Left`，右操作数要求 `pto::TileType::Right`；
   - `tci` 的输出与 `gmov` 的输入/输出要求 `pto::TileType::Vec`；
   - `tmov` 两端以及 `tile_writer` 与 `writer_finish` 之间传播同一角色；
   - 无显式约束的分配默认赋予 `pto::TileType::Vec`；若同一分配收到矛盾角色要求，报错并附首次要求的位置。

---

## 1.5 编译选项与验证流程

### CLI 用法

```bash
# 1. 仅校验并往返打印 TCore IR
ptoas --pto-arch=tcore --emit-pto-ir input.pto -o -

# 2. 生成目标无关 C++20 源码（默认输出）
ptoas --pto-arch=tcore input.pto -o generated.cpp
```

> TCore 后端仅接受文本 `.pto` 输入，不支持普通 MLIR bytecode、PTOBC 或 VPTO 输出模式。

### CPU-SIM 端到端验证

生成代码在包含 SDK 头文件前将 `PTO_CPU_SIM_TARGET_TCORE` 和 `PTO_NPU_ARCH_TCORE` 映射到对应的 SDK 宏。直接包含 SDK 头文件的程序也要在首次包含前完成映射。

`test/tcore/Runtime/config/cpu-sim.json` 固定了 `pto-isa !2202` 提交、C++20 标准与编译选项。主机侧编译并运行单个 Runtime 套件的命令如下（`PTO_ISA_ROOT` 指向 `pto-isa !2202` 源码根目录）：

```bash
case_dir=$(mktemp -d)
"$PTOAS_BIN" --pto-arch=tcore test/lit/pto/tcore/reader-writer.pto -o "$case_dir/generated.cpp"
g++-15 -std=c++20 -O2 -ffp-contract=off -pthread \
  -D__CPU_SIM -DPTO_CPU_SIM_TARGET_TCORE \
  -I"$PTO_ISA_ROOT/include" -I"$case_dir" \
  test/tcore/Runtime/reader-writer/main.cpp -o "$case_dir/run"
"$case_dir/run"
```

每个 runner 所需的生成文件名见 `test/tcore/Runtime/README.md`。

### 使用设备 LLVM 与 `gfrun` 验证

设备侧使用同一份 `ptoas` 生成的 C++ 文件，配合 PTO-C 设备头（`common/pto_tileop.hpp`）、设备 LLVM 工具链与 SuperScalarModel hosted runtime 编译为 ELF，并通过 `gfrun` 校验 GM dump：

```bash
flags=(-mcpu=janus -mlxbc -O2 -ffreestanding -fno-builtin -fno-stack-protector)
"$TCORE_CC" "${flags[@]}" -include platform-decls.h \
  -c "$SSM_ROOT/runtime/ssm_hosted_v1.c" -o adapter.o
"$TCORE_CC" "${flags[@]}" \
  -c "$TCORE_LLVM_SOURCE/compiler-rt/lib/builtins/linx64v5/group_worker.c" -o worker.o
"$TCORE_CXX" "${flags[@]}" -resource-dir="$TCORE_RESOURCE_DIR" \
  -I"$PTO_TILEOP_INCLUDE" -iquote "$PTO_TILEOP_INCLUDE" \
  -std=c++20 -fenable-matrix -mllvm -enable-all-vector-as-tilereg=true \
  -DPTO_NPU_ARCH_TCORE -fno-exceptions -fno-rtti -c driver.cpp -o driver.o
"$TCORE_CXX" -nostartfiles -nostdlib++ -static -Wl,--no-gc-sections \
  adapter.o worker.o driver.o -o example.elf

arena=$(readelf -sW example.elf | awk '$NF=="arena"{print "0x"$2}')
bytes=$(wc -c < expected.bin)
gfrun -f example.elf -m 200000 -s softcore.multiThreadNum=4 \
  --dump-memory "$arena:$bytes:actual.bin" >gfrun.log 2>&1
rg 'formal_End=1.*formal_Abort=0.*status=0' gfrun.log
cmp expected.bin actual.bin
```

### 问题定位顺序

1. 先用 `--emit-pto-ir` 隔离前端解析、类型、算子契约、分片生命周期、初始化状态和角色冲突诊断；
2. IR 通过后检查生成的 C++ 代码，核对 API 名称、模板参数顺序、`extern "C"` 签名与 GM stride 单位；
3. 分别在 CPU-SIM 和设备端编译执行，对照参考结果并检查保护区，定位精度或越界问题。
