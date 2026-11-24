<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Read-envelope affine stride interpretation

## Contract

A generated read envelope describes the physical byte footprint of one selected
lowering.  The descriptor grammar is:

```text
read_envelope:<read>:<logical>:<block>                  # non-affine
read_envelope:<read>:<logical>:<block>:<multiplier>     # affine, legacy signed
read_envelope:<read>:<logical>:<block>:<multiplier>:signed
read_envelope:<read>:<logical>:<block>:<multiplier>:unsigned
```

The affine address is `offset + stride * multiplier` elements.  The optional
sixth field is an explicit declaration about the **stride operand only**:

* `signed` (the default when the field is absent) preserves the historical
  behaviour: a signless integer constant is read with `getSExtValue()`.  An
  `i16` field `0xffff` is therefore -1, and a high-bit stride can make the row
  offset negative.
* `unsigned` says the physical graph zero-extends the raw field.  A constant is
  read with `getZExtValue()`; `i16` `0xffff` is 65535 and `0x8000` is 32768.
  A dynamic stride is accepted only when its proven range already uses the
  unsigned interpretation or is nonnegative under both readings.  A signed
  range that reaches below zero is conservatively `Unknown`, never silently
  reinterpreted.

The Python `ReadEnvelope` emits the default signed form as the legacy
five-field descriptor.  `stride_interpretation="unsigned"` emits the sixth
field, so a pattern that does not declare it keeps the old descriptor and the
old consumer remains compatible.  The declaration does not change the operand
type, the graph, or the generated address arithmetic; it only selects the proof
reading.

## Proof rules

`proveReadEnvelope` rejects malformed extents before reading the stride.  For
the selected stride reading it then:

1. reads a constant with `getZExtValue()` (unsigned) or `getSExtValue()`
   (signed);
2. for a dynamic value, uses the existing `PTOValueEvolutionAnalysis` range and
   requires a `strideMax >= strideMin` interval;
3. rejects an unsigned constant whose active bits exceed 63, and a dynamic
   unsigned range that does not fit or reaches below zero, as `Unknown`;
4. checks `strideMin * multiplier` and `strideMax * multiplier` with
   `llvm::MulOverflow`, then the offset addition with `llvm::AddOverflow`;
5. preserves the existing negative-offset, block-rounding, allocation-extent,
   and remainder checks.

The value-interval endpoints are covered explicitly:

| i16 bits | signed reading | unsigned reading |
|---|---|---|
| `0x0000` | 0 | 0 |
| `0x7fff` | 32767 | 32767 |
| `0x8000` | -32768 (negative offset) | 32768 |
| `0xffff` | -1 (negative offset) | 65535 |

A dynamic, unbounded stride stays `Unknown` under both readings.

## Pattern declaration

Only a pattern whose physical graph zero-extends the field may declare
`unsigned`.  For example, the `stride_load` graph casts the raw `i16`
`block_stride` with `#pto.signedness<unsigned>` before the cross-part pointer
advance, so its affine envelopes must match that reading:

```python
ReadEnvelope(
    block_bytes, logical, rounded,
    stride_multiplier=part * carrier_lanes + block * block_elems,
    stride_interpretation="unsigned",
)
```

The generator rejects an unsigned declaration without a stride multiplier and
an unknown interpretation token.  `getVMIPATReadSafety` rejects a six-field
descriptor with an unknown token and preserves five-field descriptors as
signed.  This is a generic descriptor/API change; no operation name is
special-cased.

## Tests

* `tools/vmipat-gen/test_address_conditions.py` covers encoding, canonical
  signed compatibility, invalid tokens, missing multipliers, and illegal
  numeric fields.
* `tools/pto-test-opt/pto-read-envelope-test.cpp` is the native proof test.  It
  constructs a static identity memref and calls `proveReadEnvelope` and
  `getVMIPATReadSafety` for the four i16 endpoints, a dynamic stride, an i64
  bit-width case, multiplication overflow, a non-integer stride, and malformed
  descriptors.
* `pto-read-envelope-test` is a CMake target and a dependency of `check-pto`.
  The lit entry runs both the generator tests and this native proof harness.
  Building the new target and replaying its lit entry are required after this
  integration; scratch runs alone do not establish that build wiring works.
