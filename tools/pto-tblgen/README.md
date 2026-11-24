<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# tools/pto-tblgen — PTOAS TableGen driver

`pto-tblgen` exports PTO ODS schemas and validates structured DAG shadow records. The retired
cast, memory, layout, predicate, derivation, and form-A rule generators and TD
records have been removed. Their C++ compatibility data lives in the VMI
transform sources while VMIPAT takes over their behavior incrementally.

## What it is

`pto-tblgen` is a normal LLVM TableGen driver built against LLVM 19.1.7. It
hosts these backends:

| Option | Backend | Reads | Renders |
|---|---|---|---|
| `-gen-ods-op-schema` | `PTOODSOpSchemaEmitter.cpp` | `PTOOps.td` | `PTOODSOpSchema.gen.inc` |
| `-gen-structured-dag-shadow` | `StructuredDAGShadowEmitter.cpp` | PTO ODS and DAG records | validated shadow graph |

Files:

* `pto-tblgen.cpp` — `main()`; parses the command line and calls
  `TableGenMain`. (`TableGenMain` does not parse options itself, so `InitLLVM`
  + `cl::ParseCommandLineOptions` are required — the same pattern
  `llvm/utils/TableGen/TableGen.cpp` uses.)
* `CMakeLists.txt` — the driver target. It can be configured standalone
  (below) or added by the top-level PTOAS build, which is how the products are
  generated today.

## Build

Build the optional ODS schema tool directly:

```sh
cmake --build <ptoas-build> --target pto-tblgen
```

A standalone build against the pinned LLVM 19.1.7 CMake package still works:

```sh
LLVM_DIR=/path/to/llvm-project/build-shared/lib/cmake/llvm
cmake -S tools/pto-tblgen -B /tmp/pto-tblgen-build -G Ninja -DLLVM_DIR=${LLVM_DIR}
cmake --build /tmp/pto-tblgen-build
```

The CMake project pins the package version (`FATAL_ERROR` when
`LLVM_PACKAGE_VERSION` is not `19.1.7`), links `MLIRTableGen`, `LLVMTableGen`,
and `LLVMSupport`, consumes
`LLVM_INCLUDE_DIRS` as `SYSTEM` includes, and disables RTTI/exceptions because
that is how the pinned LLVM was built.

## Current lowering ownership

VMIPAT Python patterns generate the active physical fragments. The obsolete
static graph backend, its TD bindings, `VMIRuleEmitter.cpp`, and the unreachable
C++ data-layout materialization chain have been removed. The remaining legacy
layout-support authorities are tracked in
`docs/designs/rulebase-td-skeleton/process/vmipat-full-migration-plan.md`.

The optional schema and shadow-DAG tools are not a second VMI lowering path.
