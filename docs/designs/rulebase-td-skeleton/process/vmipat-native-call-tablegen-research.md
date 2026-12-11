# VMIPAT 自定义 C++ 调用：TableGen 机制调研

日期：2026-12-08。状态：调研与设计建议，未实现新框架，未更改 pattern 或运行时行为。
项目检查基线：31cede7f8768c0cc93877b76d05aa7fe2da7585b。上游证据来自本机 LLVM 19.1.7 工作区
`/home/mouliangyu/projects/github.com/vpto-dev/llvm-project`，下文 `mlir/`、`llvm/` 路径相对于该工作区。

## 已确认的机制

| 机制 | 声明和绑定 | 检查边界 | 对 VMIPAT 的适用性 |
| --- | --- | --- | --- |
| MLIR `CPred` | C++ 表达式，`$_self`/`$_op` 等由上下文替换 | 不解析函数签名；占位符只有基础 MLIR 类型保证 | 现有 ODS 约束继续直接复用 |
| DRR `NativeCodeCall` | 表达式、结果数量，DAG 参数绑定 `$0` 等 | 检查 DAG 结构和结果使用，C++ 类型错误交给编译器 | 可借鉴静态参数绑定，不照搬表达式字符串入口 |
| `InterfaceMethod` | 返回类型、名字、参数、可选实现 | 生成接口声明和转发，C++ 编译器检查实现 | 可借鉴声明统一生成；不是任意自由函数的现成注册器 |
| LLVM `PatFrag`/`SDNodeXForm` | DAG 结构与 C++ 谓词/转换代码 | TD 负责结构，C++ 负责分析实现 | 说明复杂分析保留 C++ 与声明式 pattern 并不冲突 |

源码锚点：`mlir/include/mlir/IR/Constraints.td:40`、`PatternBase.td:125`、`Interfaces.td:56`；
`mlir/tools/mlir-tblgen/RewriterGen.cpp:1398` 解析 DAG 实参并调用 `tgfmt`。
该文件 1428 行附近明确说明：生成 `auto nativeVar = Foo()`，让错误的 void 返回值在 C++ 编译时报错。
`mlir/tools/mlir-tblgen/OpInterfacesGen.cpp:176` 生成接口转发，239 行附近生成函数指针。
`llvm/include/llvm/Target/TargetSelectionDAG.td:877,899,994` 定义转换与 pattern fragment；
实际目标使用见 `llvm/lib/Target/AArch64/AArch64InstrInfo.td:614,969`。

这些机制都不会从普通 C++ 函数签名自动推导“哪个 root operand 是 source/offset”，也不自动发现任意自由函数。
`InterfaceMethod` 的参数类型本身是 C++ 类型名字字符串；它不是 C++ 反射。
PDLL 只作为前一轮的类型化调用参考，当前 VMIPAT 没有引入其注册器、PDL IR 或解释执行。

## 实际运行

在上述 LLVM 工作区执行以下四个管道，均退出 0，FileCheck 无诊断。
这些是上游生成器测试，不能证明尚未实现的 VMIPAT 框架可用。

```sh
set -o pipefail
build-shared/bin/mlir-tblgen -gen-rewriters -I mlir/include mlir/test/mlir-tblgen/rewriter-static-matcher.td | build-shared/bin/FileCheck mlir/test/mlir-tblgen/rewriter-static-matcher.td
build-shared/bin/mlir-tblgen -gen-op-interface-decls -I mlir/include mlir/test/mlir-tblgen/op-interface.td | build-shared/bin/FileCheck mlir/test/mlir-tblgen/op-interface.td --check-prefix=DECL
build-shared/bin/mlir-tblgen -gen-op-interface-defs -I mlir/include mlir/test/mlir-tblgen/op-interface.td | build-shared/bin/FileCheck mlir/test/mlir-tblgen/op-interface.td --check-prefix=DEF
build-shared/bin/mlir-tblgen -gen-op-defs -I mlir/include mlir/test/mlir-tblgen/constraint-unique.td | build-shared/bin/FileCheck mlir/test/mlir-tblgen/constraint-unique.td
```

第一个测试中真实的声明是 `def Foo : NativeCodeCall<"foo($_builder, $0)">;`，真实生成输出包括：

```cpp
auto nativeVar_1 = foo(rewriter, (*x.begin())); (void)nativeVar_1;
```

调研中最初查找 `InterfacesGen.cpp`/`ConstraintGen.cpp` 失败；接口生成器实际为 `OpInterfacesGen.cpp`。
本次没有执行生成结果的 C++ 编译负例，签名错误诊断的描述依据上述生成器源码；VMIPAT 负例仍待验证。

## 当前 VMIPAT 的真实问题

新增一种条件目前涉及多个位置，而不只是一处 C++ 调用：

- `tools/vmipat-gen/framework/model/pattern_registration.py:108` 的类型白名单和 `_operand_conditions` 特殊绑定。
- `tools/vmipat-gen/driver.py:555` 的实参数量，以及 576 行附近的类型分类检查。
- `tools/vmipat-gen/framework/codegen/native_conditions.py:32,51,88` 的条件到 C++ 表达式映射。
- `native_conditions.py:182,219` 的安全证明聚合和 `proveReadEnvelope` 接线。

因此只将最后一个 `isinstance` 分支改成注册表，不构成统一框架。
现有 ODS 路径 `tools/vmipat-gen/ods-constraints-gen.cpp` 已使用 MLIRTableGen 生成约束，应继续复用，不另写相同谓词。

## 建议的最小统一边界

统一的是“函数声明 + 实参绑定 + 静态 C++ 调用生成”，不是把所有条件变成一个解释语言。

1. 自定义函数的对外声明集中一份，包含符号、参数类型、返回类型；由它生成 Python 可调用对象及 C++ adapter 声明。
2. Pattern 调用使用 root operand/attribute 引用和类型化常量。operand/attribute 的存在性由 ODS schema 校验；引用的名字是符号绑定，不是可执行字符串。
3. 生成器只按参数声明检查绑定、生成调用并复用相同条件；不按函数名或 Python 条件类增加分支。
4. C++ 实现包含生成的声明头；直接调用已有分析函数。复杂语义仍写普通 C++，不在 Python 构造 C++ 控制流。
5. 对外声明可以与现有分析 API 使用小 adapter 隔离，避免为 VMIPAT 改写通用分析头。声明仍需人工提供，不能宣称来自 ODS 自动推导。

声明载体建议先采用独立 Python 声明模块，匹配现有生成流程；这是设计选择，并非上游现成能力。
另建 TD schema 同样可行，但仍要实现自由函数绑定的 backend，并引入第二种编写入口。
扫描 C++ 头文件可以获得签名，却不能获得 root 参数绑定和语义约束，还增加 Clang AST 工具依赖；本次不优先推荐。
Python 声明到 C++ 类型的通用支持集合、外部 enum 如何绑定仍需原型验证，不能承诺覆盖任意 C++ 签名。

真实例子的职责划分：

| 当前例子 | 通用调用层负责 | 原有语义层保留 |
| --- | --- | --- |
| `isZeroPassthru(value)` | 一个 Value 实参、bool 返回 | 零值分析实现 |
| `nativeAllActive(value, knownAllActive)` | Value 与显式上下文绑定 | solver 不传假设，lowering 使用允许的事实上下文 |
| `proveReadEnvelope(...)` | 参数及 enum 常量绑定、proof 返回 | Proven/Unknown/Disproven 聚合、诊断、load-safety 策略 |
| `ExactMaskedRead`/`RootMaskedRead` | 不伪装成原生函数 | `read_contract.py` 对实际发射图的生成期验证 |

安全证明结构见 `include/PTO/Analysis/PTOAddressAnalysis.h:75`；Unknown 的准入策略见
`include/PTO/Transforms/VMILoadSafety.h` 的 `isVMIPATReadEligible`。
不能将 proof 简化成 bool，否则策略与诊断会丢失。也不能把本来不带上下文的函数强行接收包含所有分析状态的大对象。

## 原型验收，而非目前已经完成

- 先迁移零值、全活 mask、读取范围三个真实调用，覆盖 bool、显式上下文和三态返回。
- 新增一个普通函数只改声明、C++ 实现和使用它的 pattern，不改核心白名单/分派；新结果消费语义另行设计。
- 参数缺失、未知 operand、错误类型在生成期定位到 pattern；C++ 签名不匹配必须编译失败。
- ODS 校验与语义类型约束保留，不能为了移除白名单反而放宽 mask/vector 的要求。
- 保留条件去重；核对候选、cost、lowering 与安全策略，不引入每条展开规则一份函数的膨胀。
- 完成真实构建和现有 lit 后，才能把这个建议称为可用框架。

## 2026-12-08 实现更新

已新增 `native_calls.py`（类型化调用与校验）、`native_api.py`（既有分析声明），
迁入 ZeroSplat/AllActiveMask 及补集、ReadEnvelope。保持原 pattern 入口，允许直接使用 NativeCall。
删除三类条件在注册白名单/实参数量/类型验证/调用发射中的专用接线；读取 proof 消费者按返回类型处理。
生成期 masked-read 合同也识别直接 proof 调用，避免绕过互斥验证。

相对原建议作一项简化：生成 `decltype(&function)` 的函数指针签名断言，不另生成分析头。
实际 C++ 声明仍由已有头/实现拥有；声明不符在编译时报错，既避免接口复制也无需新 adapter。
当前只提供 operand/上下文/常量绑定；属性绑定、其他条件迁移与任意 C++ 类型支持没有冒充完成。
签名描述是人工维护的，ODS 不提供这些分析函数的签名或语义。

实际新增 lit 的 `test_native_calls.py` 覆盖新函数无分派扩展、参数范围/类型/名称错误、
上下文缺失、三态消费者和 C++17 签名正确/错误编译；现有生成器 lit 共 11 项通过。

最终验证（实际工作树与 `.work/build-recon`）：

```sh
cmake --build .work/build-recon --target pto-test-opt PTOASPythonPackage -j 16
python3 "$LLVM_BUILD_DIR/bin/llvm-lit" -v .work/build-recon/test/lit --filter 'vmipat-gen'
python3 "$LLVM_BUILD_DIR/bin/llvm-lit" -v .work/build-recon/test/lit --filter 'vmi_vmipat|vmi_rope|vmi_gather'
```

以上路径相对仓库外层根目录；`LLVM_BUILD_DIR` 实际为
`/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared`，
Python 实际为 `/home/mouliangyu/miniconda3/bin/python3`。
构建退出 0，生成器报告 `VMIPAT_OK rules=252948 ops=777`；生成器 lit 11/11，
端到端 lit 250/250 通过（6.11 秒）。首次端到端测试误在 Python 扩展链接期间启动，
35 项因动态库尚未写完而失败；最终结果来自构建完成后的重新运行。
对比旧发射器的 12 个 bool 表达式、3 个读取证明主体，15 项逐字一致。
这验证已迁入三类调用的兼容性，不表示属性绑定或全部旧条件已迁入。
直接 NativeCall 只检查签名和绑定；ReadEnvelope 对范围参数的额外语义检查仍由其 wrapper 提供。
