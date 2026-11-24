<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. See LICENSE in the root of the software repository.
-->

# PDLL 物理数据流原型

## 目的

验证规则作者能否把 cast 和四路交错的**真实 def-use 图**写得比当前
`VMIStaticPhysicalGraph` 更直接，同时确认 PDLL 是否已经解决 OneToN
物理 chunk 映射。原型只放在 `/tmp`，不参与 PTOAS 构建。

## 实测命令

使用 LLVM/MLIR 构建的 `mlir-pdll`：

```bash
cat >/tmp/ptoas-pdll-ops.td <<'EOF'
include "mlir/IR/OpBase.td"
def Pto_Dialect : Dialect { let name = "pto"; }
def Pto_Source : Op<Pto_Dialect, "source"> { let results = (outs AnyType:$result); }
def Pto_Pset : Op<Pto_Dialect, "pset"> { let results = (outs AnyType:$result); }
def Pto_Cvt : Op<Pto_Dialect, "vcvt"> {
  let arguments = (ins AnyType:$input, AnyType:$mask);
  let results = (outs AnyType:$result);
}
def Pto_Intlv : Op<Pto_Dialect, "vintlv"> {
  let arguments = (ins AnyType:$lhs, AnyType:$rhs);
  let results = (outs AnyType:$low, AnyType:$high);
}
EOF
```

```bash
cat >/tmp/ptoas-pdll-probe.pdll <<'EOF'
#include "ptoas-pdll-ops.td"
Pattern CastPhysical {
  let root = op<pto.source> -> (src: Type);
  rewrite root with {
    let pset = op<pto.pset> -> (mask: Type);
    let vcvt = op<pto.vcvt>(root.result, pset.result) -> (cast: Type);
    replace root with vcvt;
  };
}
Pattern IntlvPhysical {
  let root = op<pto.source> -> (src: Type);
  rewrite root with {
    let even = op<pto.vintlv>(root.result, root.result)
                   -> (evenLow: Type, evenHigh: Type);
    let odd = op<pto.vintlv>(root.result, root.result)
                  -> (oddLow: Type, oddHigh: Type);
    let lowOp = op<pto.vintlv>(even.low, odd.low)
                    -> (lowValue: Type, lowOther: Type);
    let highOp = op<pto.vintlv>(even.high, odd.high)
                     -> (highValue: Type, highOther: Type);
    replace root with (lowOp.low, lowOp.high, highOp.low, highOp.high);
  };
}
EOF
```

```bash
mlir-pdll /tmp/ptoas-pdll-probe.pdll \
  -I /tmp -I $MLIR_SRC/include -I $LLVM_SRC/include -x mlir \
  > /tmp/ptoas-pdll-probe.mlir
```

命令退出码为 `0`。PDL 输出中 cast 的核心是：

```mlir
%4 = operation "pto.pset" -> (%3 : !pdl.type)
%8 = operation "pto.vcvt"(%5, %6 : !pdl.value, !pdl.value)
```

intlv 的输出保留四个节点和明确的结果连接：

```mlir
%7  = operation "pto.vintlv"(%3, %4) -> (%5, %6)
%12 = operation "pto.vintlv"(%8, %9) -> (%10, %11)
%17 = operation "pto.vintlv"(%13, %14) -> (%15, %16)
%22 = operation "pto.vintlv"(%18, %19) -> (%20, %21)
%23,%24,%25,%26 = results 0/1 of %17/%22
```

## 结论

PDLL 的规则正文比当前七张绑定表直观：多结果用 `even.low`、`even.high`
命名访问，连接关系按书写顺序可见；不需要 `$name__N`、`bodyNodes` 或
`resultTypeSymbols`。这正是值得继续研究的作者体验。

但该原型有三个明确边界：

1. `root.result` 仍只是一个 Value；PDLL 没有描述 PTOAS `sourceParts`
   如何从一个 VMI 值映射成 `N` 个物理值。
2. 没有 `foreach`/物理索引公式语义，不能直接表达 `p0[g]`、`p2[2N+g]`
   或输出 `4g+{0,1,2,3}`。
3. `mlir-pdll` 生成 PDL/模式代码；公开接口没有展示它直接接入
   `OneToNPatternRewriter`、`OneToNTypeMapping` 或 PTOAS 的 result assembly。

因此 PDLL 值得作为**规则数据流表面语法**的候选，但不能宣称已经替代
OneToN 物理映射。下一步应设计一个独立、可读的 `physical`/`parts` 映射
层，再把 PDLL/DRR 的 op DAG 作为其中的节点表示；映射层必须在规则中
显式声明，不能在 C++ 里按 op 名猜测。
