<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# ODS-derived primitive registration: feasibility (measured)

> Question (design
> [extensible-emission-architecture.md](extensible-emission-architecture.md)
> section 3.1, open item): can the primitive registry be auto-derived from
> `VPTOOps.td` ODS instead of hand-written, given that `pto-tblgen` currently
> links only `LLVMTableGen`?
>
> Verdict: **feasible with the stock MLIR 19.1.7 install; the remaining work is
> a backend, not a toolchain gap.**  The measurements below were taken on the
> authority tree against the build in `PTOAS-5/.work/build-recon`.

## 1. What was measured

| check | command | result |
|---|---|---|
| pto-tblgen link set | `tools/pto-tblgen/CMakeLists.txt` | `target_link_libraries(... LLVMTableGen LLVMSupport)`; no MLIR |
| MLIRTableGen availability | present in `mlir/MLIRConfig.cmake` | `MLIRTableGen STATIC IMPORTED`, `INTERFACE_LINK_LIBRARIES "MLIRTableGen;LLVMTableGen"` |
| MLIR headers | `MLIR_INCLUDE_DIRS` | `<llvm>/mlir/include` + `<build>/tools/mlir/include` (both exist; `mlir/TableGen/*.h` present) |
| ODS parse | `mlir-tblgen --gen-op-defs include/PTO/IR/PTOOps.td` with `MLIR_INCLUDE_DIRS` | **exit 0**, 192712 lines of op defs; `pto.vcvt` attrs (`rnd`/`sat`/`part`) and `pto.vmi.vadd` attrs emitted |
| top-level driver | `include/PTO/IR/CMakeLists.txt` | already calls `mlir_tablegen(PTOOps.cpp.inc -gen-op-defs)` |
| ODS source | `include/PTO/IR/PTOOps.td` includes `VPTOOps.td` | the lowered `pto.*` ops live in `VPTOOps.td` |

Reproduction:

~~~bash
LLVM=/home/mouliangyu/projects/github.com/vpto-dev/llvm-project
$LLVM/build-shared/bin/mlir-tblgen --gen-op-defs \
  include/PTO/IR/PTOOps.td \
  -I include \
  -I $LLVM/build-shared/include \
  -I $LLVM/mlir/include \
  -I $LLVM/build-shared/tools/mlir/include
# exit 0, 192712 lines
~~~

## 2. What this establishes

1. The ODS records for the lowered VPTO ops parse with the installed MLIR.
   Operand names and type constraints, result counts, and attribute names and
   types are available to a backend through `mlir::tblgen::Operator`.
2. `MLIRTableGen` is a static library with a CMake target that already links
   `LLVMTableGen`, so adding it to `pto-tblgen` does not fight the existing
   LLVM TableGen driver.  A backend can be hosted in the existing
   `pto-tblgen` main (the driver is already generic: it parses with
   `llvm::TableGenMain` and dispatches to a registered `-gen-*` emitter).
3. Therefore no separate `mlir-tblgen` invocation or custom parser is
   required.  The cost is: add `MLIRTableGen` to the link line, add
   `MLIR_INCLUDE_DIRS` to the include dirs, and write one backend that iterates
   the ODS `Operator` records.

## 3. What it does not establish (honest gaps)

1. **No backend was built.**  The measurement proves the parse and the link
   target exist; it does not prove a `-gen-vmi-primitives` backend compiles and
   emits a correct table.  That spike is the remaining step.
2. **ODS does not carry the construction strategy or the type rule.**  Those
   are EDL concepts (section 7): which closed builder builds the op and how its
   result type is derived.  Auto-derivation can emit the metadata skeleton
   (mnemonic, operand names/roles, result count, attr schema), but the
   strategy/type-rule assignment still needs a mapping keyed by op family, not a
   per-op hand branch.  The mapping is part of the closed strategy set, not a
   second registry.
3. **Standalone build.**  `pto-tblgen` can be configured alone against only
   `LLVM_DIR`.  Once it links `MLIRTableGen`, the standalone path must also
   find MLIR, or the ODS backend must be optional (guarded) so the LLVM-only
   configuration still builds.
4. **Naming.**  The ODS mnemonic is the lowered op (`pto.vcvt`); the EDL
   primitive name is the declaration leaf (`Vcvt`).  The backend needs the
   leaf-name convention (a tablegen-level mapping or a naming rule), which the
   current hand-written registry makes explicit.

## 4. Recommendation

Proceed with the hand-written registry at ISA-op granularity for the migration
batches (it is already in place), and schedule the ODS backend as a separate,
independently verifiable change: add `MLIRTableGen` + `MLIR_INCLUDE_DIRS`,
emit a generated `VMIPrimitiveTable.gen.inc` for the metadata half, and keep
the strategy/type-rule mapping as the small closed table.  The EDL record shape
does not change either way.
