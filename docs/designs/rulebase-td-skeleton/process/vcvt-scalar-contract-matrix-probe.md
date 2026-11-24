<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
-->

# `vcvt` 标量转换合同实测（2026-10-13）

## 范围与复现

本探针只覆盖 12 种基础标量元素类型：`f16/bf16/f32` 和
`si/ui/signless i8/i16/i32`。枚举全部 132 个不同类型的有序对、
`N={1,2,4,8,64,128,256}`，以及 10 个普通布局对：
`c→c`、`c→d2`、`ls2→c`、`d2→c`、`c→ls2`、`c→d4`、`c→ls4`、
`d2→d2`、`ls2→ls2`、`d4→d4`。属性只测试缺省、`SAT`、`NOSAT`；
没有穷举显式 rounding、pmode、group-slot、tail、FP8/HiF8 或 packed carrier。
因此它是**所列标量/布局/属性的实测矩阵**，不是全量 `vcvt` 合法矩阵。
FP8/HiF8 由独立 trial 验证；`si64` 不能构造 VMI vreg
（`lib/PTO/IR/VMI/VMIHelpers.cpp:425-440`），不进入此矩阵。

在指定工作树运行；脚本及 JSON 仅保存在 `/tmp`，不参与构建：

```bash
python3 /tmp/vcvt_scalar_cast_matrix.py /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt /tmp/vcvt_scalar_cast_matrix.json
python3 /tmp/vcvt_scalar_matrix_audit.py /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt /tmp/vcvt_scalar_cast_matrix.json /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/lib/PTO/Transforms/VMIPartsTrialLayouts.json /tmp/vcvt_scalar_matrix_audit.json
```

第一条输出 `pairs=132 verifierLegal=77 n64Layouts=770
executableLayouts=114 rows=2394`；第二条输出
`otherNProbes=3936 exceptions=12 pdllRows=67`。每条候选分别运行
`pto-test-opt -`（verifier）、`-vmi-to-vpto`（direct）和
`-vmi-lower-unified-to-legacy -vmi-to-vpto`（legacy）；audit 另运行
`-vmi-to-vpto=vmi-parts-trial=true`。JSON 保留输入、首个错误、
物理输入/结果 arity、`vcvt/vor/vbitcast/vdintlv/vintlv` 计数和物理
`vcvt` 属性。N64 未执行的布局只在 N64 进入主矩阵；audit 对它们
补测其余 6 个 N。

## 类型与布局交集

统一 verifier 接受 77/132 个类型对，依据是
`VMICvtOp::verify()` 的分类、rounding/saturate 校验
（`lib/PTO/IR/VMI/VMICvt.cpp:344-580`）及浮转整白名单
（`lib/PTO/IR/VMI/VMIHelpers.cpp:22-90`）：

| 类别 | 对数 | verifier 规则 |
| --- | ---: | --- |
| 整→整 | 54 | 三种整数符号形式、8/16/32 位之间任意不同宽度；`si32→si8` 仅 `NOSAT` |
| 整→浮 | 9 | `si8/si16/si32` 分别到 `f16/bf16/f32`；源必须显式 signed |
| 浮→整 | 8 | `f32→si16/si32`；`f16→si8/i8/ui8/si16/si32`；`bf16→si32` |
| 浮→浮 | 6 | `f16/bf16/f32` 之间所有不同类型的有序对；同宽对需白名单 |

这只是统一 op 的类型/属性入口，不证明 VPTO 可编码或 layout
可执行。77 对 × 10 布局的 N64 探针里，114 个类型/布局关系
direct 成功。对这 114 个关系展开 7 个 N，得 798 个实例：
verifier 798/798、direct 706/798、legacy 549/798；
direct-only 157、legacy-only 0、两者都失败 92。上述计数以每个
关系首次被 verifier 接受的属性写法为准；不应推成 SAT 与 NOSAT
都可执行。

N64 的 114 个 direct 成功关系按物理图计数，前七类为：

| `vcvt/vor/bitcast`；物理输入→结果 | 关系数 | 例子 |
| --- | ---: | --- |
| `1/0/0`；`1→1` | 42 | `f32→si32 c→c` |
| `2/1/0`；`2→1` | 17 | `f16→si8 d2→c` |
| `2/0/2`；`1→2` | 10 | `i16→si32 c→d2` |
| `2/0/0`；`1→2` | 9 | `f16→si32 c→d2` |
| `2/0/0`；`2→2` | 8 | `bf16→si32 d2→d2` |
| `4/0/0`；`4→4` | 6 | `bf16→si32 d4→d4` |
| `4/0/0`；`1→4` | 5 | `i8→i32 c→d4` |

余下 17 个关系分布在 bitcast、interleave 和不同物理 arity 的图；
完整逐行数据以 `/tmp/vcvt_scalar_cast_matrix.json` 为准。物理
`vcvt` 合同还要求按类型对设置 `rnd/sat/part`，不能只按图计数合并
（`lib/PTO/IR/VPTO/vcvt/VPTOVcvtInternal.h:188-315`）。例如实测
`si32→f32` 用 `rnd=R`；`f32→si32` 用 `rnd=R,sat=SAT`；
`f16→si32` 用 `part=EVEN/ODD,rnd=R`，不带 sat；整数扩宽
`si8→si16` 只带 `part=EVEN/ODD`。

## 元素数例外与冲突

对 N64 失败的 656 个类型/布局关系，继续做 3936 个其他 N
direct 探针，只有 12 个成功实例：`f16→f32 c→c` 与
`f32→f16 c→c` 分别在 N128/256；`f16→si32 ls2→ls2` 与
`bf16→si32 ls2→ls2` 分别在 N1/2/4/8。其余探针没有发现
N64 失败但其他 N 成功的关系。这证明不能用 N64 结果直接
代替 N 限定的规则；也只对上述类型池和布局集成立。

合同/路径分歧的可复现例子：

- `si16→f16/f32` 通过统一 verifier，但 direct 留下未转换 op；
  legacy `sitofp` verifier 仅支持 `si32→f32` 或 `si8→f16`。
- `si16→ui32` direct 可执行两条 `vcvt` 加 bitcast；legacy
  `extsi` 拒绝源/结果 signedness 不一致。157 个 direct-only 实例
  集中在 15 个类型对，包括混合 signedness 整数扩宽、
  `f16/bf16→si32` 同布局和 `f32→bf16` 同布局。
- `si32→si8 SAT` 在统一 verifier 明确拒绝；`NOSAT c→ls4`
  经 `vbitcast` 完成。`si16→si8 d2→c` 虽通过统一 verifier，
  物理 `pto.vcvt` 拒绝该 signed 类型对；`NOSAT c→ls2` 则走
  `vbitcast`。这些不能归入通用收窄 `vcvt+vor` 图。
- VPTO 合同列有 `ui8→f16`，但统一 VMI verifier 要求整转浮
  的源是显式 signed；`f32→ui32` 由浮转 unsigned 白名单拒绝。

矩阵采样时的 `4e65a1ef9` 基线布局影子表共有 74 行：1 个 `channel_split`、6 个旧
`extf`、67 个统一 `vcvt`。对这 67 行逐一构造输入，trial
67/67 成功且均留 trace；默认 direct 62/67、legacy 65/67。
默认 direct 失败而 trial 成功的五行是 `f16/bf16→f32 N1 c→d2`
及三条 FP8/HiF8→f32 N64 行。后者不属于上文 12 类型标量矩阵，
只是对**当前 PDLL 表**的独立交叉核验。

## 下一批图族

优先复用已有固定端口图并保持类型/属性签名显式：

1. 同宽每 chunk 一条 `vcvt`：先覆盖 `si32→f32`、
   `f32→si32`、`f16→si16`；`rnd/sat` 分别由合同约束。
2. 二倍收窄 `d2→c` 的 EVEN/ODD + `vor`：从
   `f32→si16`、`f16→si8/ui8`、`si32/ui32→si16/ui16` 逐对核对
   SAT/NOSAT 和物理 arity，再复用现有收窄图。
3. 二倍/四倍扩宽 `c→d2/d4`：纯 signed/unsigned 同类先用
   EVEN/ODD 或 P0..P3 图；混合 signedness 可能额外要求
   `vbitcast`，应单列图族，不把它隐含在类型映射里。

其中 `si32→f32`、`f32→si32`、`f16→si16` 的七个 N、`c→c`
已形成 21 行受控 PDLL 影子签名；35 个属性实例的 VPTO 差分通过。
这不代表所列类型的其他布局已有 PDLL pattern。更重要的是统一
`VMICvtOp` 被布局规划器作为 pre-lowering
op 跳过；`isVMILayoutCastOp()` 只包含旧 cast ops，因此这些标量
实例虽可在预指定 layout 下 direct lowering，allocator 尚未从它们
枚举普通 cast 候选
（`VMILayoutOpClasses.cpp:24-27`、`VMILayoutPlanner.cpp:187-197,875-900`）。
每加一行仍需比较完整 VPTO 输出、物理端口顺序与布局影子表；
显式 rounding 和两种 saturation 要另外测试。若按 rounding 分成
多个 pattern，同一类型/layout 签名可能重复，布局投影须按 root
签名聚合并另行核对属性条件，不能直接把重复行给 allocator。

### 显式 rounding 的追加探针

以 `f32→si32`、`f16→si16` 的 `N=64,c→c,saturate="SAT"` 为输入，
分别省略 rounding 或设置 `R/A/F/C/Z`。其中 `f32→si32,A` 的复现命令：

```bash
printf '%s\n' 'module {' \
  '  func.func @probe(%x: !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>>) -> !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>> {' \
  '    %y = pto.vmi.vcvt %x {rounding = "A", saturate = "SAT"} : !pto.vmi.vreg<64xf32, #pto.vmi.layout<contiguous>> -> !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>>' \
  '    return %y : !pto.vmi.vreg<64xsi32, #pto.vmi.layout<contiguous>>' \
  '  }' '}' | /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt - -vmi-to-vpto
```

其余试验只替换源/结果类型和 rounding 属性。
12/12 次均退出 0，每次只有一条 `pto.vcvt`；省略时物理 `rnd="R"`，
显式设置时物理 `rnd` 与输入相同。两对分别使用 `b32`、`b16` mask。
已有 PDLL 图把 `rnd="R"` 写在物理 op 上，签名调用
`DefaultRoundR`，所以这些试验**不证明** PDLL 已覆盖 `A/F/C/Z`。
后续应让相同物理图接受显式 `rnd` 属性，并逐模式比较 direct/trial
的完整 VPTO 输出；只增加同类型/layout 的影子表行会造成属性签名
重复，不能作为 allocator 可用证据。
