<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8 widening PDLL construction scratch

This isolated syntax probe follows the [133-cell graph design](vcvt-fp8-remaining-widen-graph-design.md).
It covers only the proposed `c->c` N1 extraction/conversion graph and
`c->d2` N2 extraction with `P0,P2`, plus a `vpack LOWER` construction and
two-result indexing probe. All scratch input/output is under
`.work/fp8-widen-pdll-probe/`; no TD, product PDLL, shared build target,
or default lowering was changed. This is PDLL compilation evidence, not
proof of a matched trial root, physical op verification, complete VPTO
equality, or numerical correctness. The scratch patterns deliberately omit
the exact root signature and must not be registered as production patterns.

## ODS contract and scratch form

The [physical op ODS](../../../../include/PTO/IR/VPTOOps.td) declares
`pto.vzunpack` with two operands, `src` (vector) and `part` (index), one
vector result; `pto.vpack` has one vector operand, a string `part`
attribute, and one vector result. The scratch file
`.work/fp8-widen-pdll-probe/cases.pdll` uses:

```pdll
let zero = FixedResults(op<arith.constant>
    {value = attr<"0 : index">} -> (type<"index">));
let u16 = FixedResults(op<pto.vzunpack>(u8.0, zero.0)
    -> (u16Type));
let packed = FixedResults(op<pto.vpack>(u16.0)
    {part = attr<"\"LOWER\"">} -> (u8Type));
```

`CarrierType` and `PhysicalPartType` are native rewrite helpers, following
the existing product PDLL type construction pattern. Inline
`type<"!pto.vreg<...>">` literals were unsuitable for this standalone
tool: `mlir-pdll -x=mlir` diagnosed an unregistered `pto` dialect and
crashed with exit 139 while generating a type attribute. Using native
helpers avoided that tool limitation.

## Compiler commands and observations

From the authority worktree root, the exact positive compile commands were:

```sh
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/mlir-pdll \
  -x=mlir -I include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/tools/mlir/include \
  -I /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/include \
  .work/fp8-widen-pdll-probe/cases.pdll \
  -o .work/fp8-widen-pdll-probe/cases.pdl.mlir
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/mlir-pdll \
  -x=cpp -I include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/llvm/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/mlir/include \
  -I /home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/tools/mlir/include \
  -I /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/include \
  .work/fp8-widen-pdll-probe/cases.pdll \
  -o .work/fp8-widen-pdll-probe/cases.inc
/home/mouliangyu/projects/github.com/vpto-dev/llvm-project/build-shared/bin/mlir-opt \
  .work/fp8-widen-pdll-probe/cases.pdl.mlir \
  -o .work/fp8-widen-pdll-probe/cases.verified.mlir
```

All three exited 0 with no diagnostics. The generated PDL IR has two
`pto.vzunpack` operations with two `!pdl.value` operands in `CCOne`, one
in `CD2Two`, and a `pto.vpack` operation with one operand and a `part`
attribute in `PackLower`. The auxiliary `MultiResultIndex` pattern uses
`FixedResults(op<pto.vdintlv>(src.0, src.0) -> (partType, partType))`;
its generated IR contains `result 0 of` and `result 1 of` that operation.
This confirms the indexing syntax used by existing multi-result PDLL
graphs; the auxiliary pattern is not part of either target widening graph.

Two malformed input probes used the same `mlir-pdll -x=mlir` executable
and include flags above, substituting the final input/output paths:

| Input | Exit | Diagnostic or observed PDL |
| --- | ---: | --- |
| `.work/fp8-widen-pdll-probe/bad-vpack.pdll` | 1 | `invalid number of operand groups for pto.vpack; expected 1, but got 2` for `op<pto.vpack>(source, source)` |
| `.work/fp8-widen-pdll-probe/bad-vzunpack.pdll` | 0 | A one-operand `pto.vzunpack` with `part = 0 : index` as an attribute was emitted into PDL IR; `mlir-pdll` did not reject this missing index operand. |

Thus the positive `vzunpack` call must keep the index as its second
operand, matching ODS; a successful PDLL compile alone does not validate
the physical operation. `-x=cpp` generated a C++ include but it was not
compiled into PTOAS. The later integration batch needs exact signatures,
full 133-cell legacy/trial VPTO byte comparisons, and rejected-boundary
checks before making any coverage claim.
