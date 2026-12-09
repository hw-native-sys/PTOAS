# Function-local vreg array on the device

The kernel copies a tile from global memory into a function-local array of four
logical vregs, then writes the slots back in reverse order. The slot indices are
loop induction variables, so the array only reaches the backend as SSA values:
`vmi-vreg-array-sroa` unrolls the index loops and promotes every element before
layout assignment. A run-time element address is a pre-lowering construct this
target cannot express — neither on the stack ("Unsupported Inst must be
hoisted") nor in UB ("Cannot select v64f32 ... addrspace 6") — so if the
promotion stops happening the kernel fails to compile rather than producing a
wrong result.

Two shapes run: 64 lanes (one full vreg per slot) and 128 lanes (two). The
comparison is exact (`assert_array_equal`): the kernel moves the same bits it
read, only the slot order changes.

```bash
CASE_NAME=vmi_new/vreg-array-slots \
WORK_SPACE=<scratch> ASCEND_HOME_PATH=<cann> PTOAS_BIN=<ptoas> DEVICE=NPU \
  bash test/vpto/scripts/run_host_vpto_validation.sh
```

A run prints one `PASS vreg-array-slots slots=4 lanes=<n> compile=... launch=...`
line per shape.
