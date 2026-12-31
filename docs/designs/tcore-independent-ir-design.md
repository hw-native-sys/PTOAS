# TCore 独立 Tile IR 前端

`ptoas --pto-arch=tcore` 使用独立的 MLIRContext 注册 TCore、func、arith，模块标记为 `pto.target_arch = "tcore"`。该入口只处理文本 IR，公共驱动的 A2、A3 和 A5 路径保持独立。接口与示例见 [TCore Tile IR](../isa/tcore-tile-op/README.md)。

## 编译过程

1. 在 ODS 中规定操作数种类和访存效果。类型解析校验容量、有效区域、布局及寄存器类别，操作校验器检查各输入之间的契约。
2. 沿直线函数检查寄存器来源与读写次序。分配不初始化寄存器。重解释视图借用原寄存器，别名与初始化检查回到原寄存器。有效区域定义和 CELL 尾字节定义分开跟踪。
3. 角色分析从计算用途推导 Left、Right 和 Vec。同类 Local 搬运传播约束，出现冲突时同时报告前后两个使用点。IR 往返与生成 C++ 共用这一步。
4. `--emit-pto-ir` 输出通过验证的文本。默认入口继续校验后端能力，以 EmitC 的变量、常量和调用构造 C++。函数参数中的 GM 视图展开为指针和以元素计的行距。读写顺序和 64 位控制字位型保持不变。

## 边界

前端接收已经切分的寄存器。当前阶段只对 GM 构造分块视图，不自动切分寄存器或生成子 Tile。PTO-C 0.60 的 Local M 寄存器最大 M32，64×64 的 Local 示例可以在 IR 检查 K 维和形状，直接生成单个矩阵寄存器时诊断。调用方须提供符合目标能力的块。

0.60 的普通 TLOAD/TSTORE 模板明确排除了逻辑 4 位元素和 N8 搬运。IR 保留这些类型，C++ 生成入口会报告不支持的组合。Split 加载仅支持零填充。显式 Shared 槽使用权重加载和矩阵读取接口，普通搬运通过无显式槽号的 Shared 寄存器表达。

设备侧以 `common/pto_tileop.hpp` 作为 PTO-C 入口。CPU-SIM 使用 [固定版本](../../test/tcore/Runtime/config/cpu-sim.json) 的 `pto/pto-inst.hpp`。编译器目标名为 TCore，上游处理器宏仍使用 `__linx` 和 `PTO_CPU_SIM_TARGET_LINX`。CPU-SIM 的既有接口和设备模板需分别验证，主机上的模板语法检查不覆盖设备运行。

## 测试

```bash
ptoas --pto-arch=tcore --emit-pto-ir test/lit/pto/tcore/partition.pto -o /tmp/partition.pto
ptoas --pto-arch=tcore /tmp/partition.pto -o /tmp/partition.cpp
llvm-lit -sv build/test/lit/pto/tcore
```

数值验证见 [CPU-SIM 说明](../../test/tcore/Runtime/README.md)。
