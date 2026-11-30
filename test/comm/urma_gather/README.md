<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# A5 URMA Gather and Scatter

This test compiles PTO IR with PTOAS, launches the generated device
functions on rank 0, and verifies both compacted Gather writes and Scatter
reads into non-contiguous destinations. It uses the PTO-ISA URMA workspace
manager and MPI helper.

The standalone build and the A5 nightly both use `test/samples/Urma/a5_urma-pto.pto`.
The nightly discovers this case as `Urma/a5_urma`. To run only this case,
set `run_only_cases` to `Urma/a5_urma` in A5 Nightly Board. The board runner
builds the scalar path, reserves two devices through TaskQueue and runs two MPI
ranks. A passing result requires both Gather and Scatter data checks.

Use CANN Toolkit 9.1.0 or newer with A5 (3510) vector and URMA support, MPICH,
and at least two visible NPU devices on one machine. Source the CANN environment
before building. If multiple MPI libraries are installed, set `MPI_LIB_PATH` to
the MPICH library used by `mpirun`.
Use the default GitCode PTO-ISA revision from CI or a compatible newer revision
with URMA Scatter descriptors. On a shared board, start the MPI ranks through
`task-submit` with one reserved device per rank and set
`ASCEND_RT_VISIBLE_DEVICES` to `TASK_DEVICE` within the reservation.

```sh
cmake -S test/comm/urma_gather -B /tmp/ptoas-urma-scalar \
  -DCMAKE_CXX_COMPILER="$(command -v bisheng)" \
  -DPTOAS_BIN=/path/to/build/tools/ptoas/ptoas \
  -DPTO_ISA_ROOT=/path/to/pto-isa -DPTO_URMA_GATHER_PATH=scalar
cmake --build /tmp/ptoas-urma-scalar --parallel
mpirun -n 2 /tmp/ptoas-urma-scalar/urma_gather
mpirun -n 3 /tmp/ptoas-urma-scalar/urma_gather
```

Use a second build directory with `PTO_URMA_GATHER_PATH=simt` to verify the
same payload with forced SIMT filling. This mode runs the kernel with scratch
and requires `PTO_URMA_GATHER_SIMT_AVAILABLE`. Each rank verifies its local
result and returns a nonzero exit status on failure.

The test covers one and two destinations, discontiguous 4 KiB/8 KiB segments,
12/13/25 segment boundaries, repeated `NoCqe` and empty `Final` completion in
one session, rejection of a dynamic zero-count payload, deferred `OneCqe`
polling and completion, and a subsequent default-policy submission. The
`NoCqe` prefix, deferred `OneCqe`, and default immediate transfer use separate
receive regions. The test checks the payload and canary in each region.

The Scatter case reads a distinct contiguous payload from each peer into two
local segments of different sizes. It checks the bytes and the canaries between
segments and after the final segment.
