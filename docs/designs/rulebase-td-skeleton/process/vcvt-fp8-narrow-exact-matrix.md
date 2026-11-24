<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# FP8/HiF8 Narrowing Exact-Cell Matrix

This is an old-path VPTO oracle, not evidence that direct unified or PDLL
lowering is registered. It was run on 2026-10-13 with
`/home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt`
(binary timestamp 12:27 local time). The authority source worktree was at
`f6eb6141c` during the run and had concurrent uncommitted TD/PDLL changes;
the binary was not rebuilt for this audit. Thus the results describe that
binary, not the moving source state.

## Exact domain and reproduction

`c` is contiguous, `lsK` is contiguous with lane stride K, and `dK` is
deinterleaved K. Six abstract dense relations were tested: `c->ls4`,
`d2->ls2`, `d4->c` for f32; `c->ls2`, `d2->c` for f16/bf16; and `c->c`
for both widths. Source types are f32/f16/bf16, results are f8E4M3FN,
f8E5M2, or HiF8, and N is 1/2/4/8/64/128/256. The physical contract
excludes bf16->HiF8. Every cell uses required `SAT` or `NOSAT`, and each
legal rounding value plus omission: f32->FP8 accepts R/A/H/Z; f16/bf16->FP8
accepts R/A/Z; f32/f16->HiF8 accepts A/H. Omission defaults to R for FP8
and A for HiF8. This is the unified and physical verifier intersection,
not the larger unified-only set.

From the authority worktree:

```sh
python3 docs/designs/rulebase-td-skeleton/process/probe-vcvt-fp8-narrow-matrix.py \
  /home/mouliangyu/projects/github.com/mouliangyu/PTOAS-5/.work/build-recon/tools/pto-test-opt/pto-test-opt \
  /tmp/ptoas-fp8-narrow-matrix.jsonl --workers 8
```

Observed stdout (the output path may differ between runs):

```text
cells=1526 ok=1064 failed=462 default_pairs=264 identical_pairs=264 output=/tmp/ptoas-fp8-narrow-matrix.jsonl
```

The probe feeds each real `pto.vmi.vcvt` to
`-vmi-lower-unified-to-legacy -vmi-mask-granularity-assignment
-vmi-layout-assignment -vmi-to-vpto -verify-each`. Each JSONL record has
the full-output SHA-256, ordered physical op list, and exact `pto.vcvt`
lines on success; failures include the first diagnostic. The observed count
is **1526 exact cells: 1064 pass, 462 fail**. All accepted attributes pass
or fail together for a given type/layout/N. There are 132 successful
type/layout/N signatures. For all 264 successful pairs comparing omitted
rounding to explicit default rounding at the same type/layout/N/saturation,
the complete VPTO output bytes are identical. The probe compares their
SHA-256 values itself and exits nonzero after reporting any difference.

## Reusable static graphs

The table gives old-path physical op counts per one logical conversion. Each
row is a reusable *topology* with parameterized element type, `rnd`, and
`sat`; byte identity is claimed only for the exact cells noted above.
SHA prefixes are from f8E4M3FN, omitted rounding, SAT, and the first listed
N, except the separate c->c N256 row. Re-running the probe supplies full
hashes and exact physical lines for every cell.

| Source and relation | Passing N | Physical graph | Example SHA-256 prefix |
| --- | --- | --- | --- |
| f32 c->ls4 | 1/2/4/8/64 | b32 mask; 1 vcvt P0 | `2f646486a47d` |
| f32 c->ls4 | 128 | b32 mask; 2 vcvt P0 | `f58f6b85f317` |
| f32 c->ls4 | 256 | b32 mask; 4 vcvt P0 | `7fe6952627eb` |
| f32 d2->ls2 | 2/4/8/64/128 | b32/b8 masks; vcvt P0,P2; 1 vor | `0fdb4eaf302b` |
| f32 d2->ls2 | 256 | b32/b8 masks; 4 vcvt P0/P2; 2 vor | `8f0580a7e70e` |
| f32 d4->c | 4/8/64/128/256 | b32/b8 masks; vcvt P0..P3; 3 vor | `5e5ccdedeb85` |
| f32 c->c | 256 | 4 vdintlv; b32/b8 masks; 4 vcvt; 3 vor | `6de97e66ef0f` |
| f16 c->ls2 | 1/2/4/8/64/128 | b16 mask; 1 vcvt EVEN | `bae082ff6c57` |
| f16 c->ls2 | 256 | b16 mask; 2 vcvt EVEN | `3366d3b09826` |
| f16 d2->c | 2/4/8/64/128/256 | b16/b8 masks; vcvt EVEN,ODD; 1 vor | `2a598c24a55a` |
| f16 c->c | 128 | vdintlv(src0,src0); b16/b8 masks; 2 vcvt; 1 vor | `13cbf6819542` |
| f16 c->c | 256 | vdintlv(src0,src1); b16/b8 masks; 2 vcvt; 1 vor | `8538ae90300b` |

The bf16->FP8 relations have the same topology as f16->FP8, but different
physical types and output bytes. For example, bf16 c->ls2 N1/2/4/8/64/128
has SHA prefix `afb3407469fc`, N256 `da292f05d7b7`; bf16 d2->c
has `656d0143e3a7`; bf16 c->c N128 and N256 have
`487ec2130aa8` and `fa4eafaacb68`. The two 16-bit c->c sizes must
remain separate bindings despite identical op counts: N128 feeds the one
source chunk twice into `vdintlv`, while N256 feeds two source chunks.

## Failure boundary

- f32 d2->ls2 fails at N1; d4->c fails at N1/2. f16/bf16 d2->c fails
  at N1. These cells end with `VMI-RESIDUAL-OP`.
- f32 c->c fails at N1/2/4/8/64/128; f16/bf16 c->c fails at
  N1/2/4/8/64. The first specific error is
  `no legal VMI layout relation is registered for pto.vmi.truncf`.
- Separate N64 boundary probes confirm bf16->HiF8 fails at physical
  `pto.vcvt` with `unsupported vcvt source/result element type pair`;
  f16->FP8 with H and f32->HiF8 with R fail with
  `rnd attr is not valid for this vcvt type pair`. These are deliberately
  outside the 1526 legal-attribute cells.

The old-path topology supports grouping candidate PDLL graphs by relation
and physical source-part count. It does not establish registered PDLL
matching, direct `-vmi-to-vpto` success, LLVM emission, numerical behavior,
or simulator/NPU execution.
