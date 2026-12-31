# TCore CPU-SIM 数值验证

使用 `config/cpu-sim.json` 锁定的 PTO-ISA 版本。验证编译器生成的 C++，并用独立的 C++ 驱动逐元素或逐字节比较。以下示例保留旧产物，防止驱动旁的历史生成文件遮蔽本次编译结果。

```bash
set -eu
out=$(mktemp -d)
ptoas --pto-arch=tcore test/lit/pto/tcore/partition.pto -o "$out/generated.cpp"
cp test/tcore/Runtime/partition/main.cpp "$out/"
g++-15 -std=c++20 -D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX -O2 -ffp-contract=off -pthread -I "$PTO_ISA_ROOT/include" "$out/main.cpp" -o "$out/run"
"$out/run"
```

`vadd` 检查加法和输入保护，`matmul` 检查 M16、M32、有效尾块及角色传播，`softmax` 检查稳定指数与行和，`partition` 检查继承行距、显式零行距、连续和带填充的分块写回，并验证行距不匹配时目标和保护区都保持原值。
编译需要 C++20、`_Float16` 和 `__bf16`。固定的 CPU 头文件缺少部分 0.60 接口，覆盖范围以实际执行的套件为准。
