<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# B3 derivation registration: findings

> Companion to EDL spec v1.2 section 12.  This records exactly which derivations
> were registered, which one is an extraction from inline code, and the known
> divergence left open.

## 1. Registered derivations

| operator | kind | helper anchor | behaviour |
|---|---|---|---|
| `getStaticPrefixPattern(activeLanes)` | existing helper | `lib/PTO/Transforms/VMIToVPTO/VMIToVPTOConversionInternals.cpp:1001` (decl :936) | `PAT_ALLF` if `activeLanes <= 0`; `PAT_VL<n>` if `n` is a supported lane count; otherwise failure |
| `getGroupSlotTruncPrefixToken(slots)` | **extracted from inline** | `lib/PTO/Transforms/VMIToVPTO/VMIRuleEmitter.cpp` (new named helper; behaviour was inline at `evalGroupSlotTruncElementwise`) | `PAT_VL1` if `slots == 1`, else `PAT_VL8` |

Closed facts: `slots`, `laneStride` (the bound source layout's
`VMILayoutAttr::getSlots/getLaneStride` accessors).

## 2. Extracted-from-inline detail

The truncf elementwise token selection was inline:

~~~cpp
// VMIRuleEmitter.cpp (evalGroupSlotTruncElementwise, before extraction)
StringRef pattern = sourceLayout.getSlots() == 1 ? StringRef("PAT_VL1")
                                                 : StringRef("PAT_VL8");
~~~

It is now the named helper `getGroupSlotTruncPrefixToken(int64_t slots)`, and
`evalGroupSlotTruncElementwise` calls it, so the legacy behaviour is verbatim.
The helper is registered as a derivation operator; the rule data writes
`pattern=getGroupSlotTruncPrefixToken(slots)`.

The general group-slot path derived its active lanes inline
(`activeLanes = slots * (laneStride > 0 ? laneStride : 1)` at
`VMIRuleEmitter.cpp:2684,3004,3244`), with no independent helper.  The data
expresses that product directly: `pattern=getStaticPrefixPattern(slots*laneStride)`,
and the interpreter evaluates the closed facts generically.

## 3. Known divergence (open, not fixed here)

`getGroupSlotTruncPrefixToken(slots)` and
`getStaticPrefixPattern(slots*laneStride)` agree for `slots in {1, 8}` with
`laneStride == 1`.  They can differ for other slot counts, because the truncf
helper maps every `slots != 1` to `PAT_VL8` while `getStaticPrefixPattern`
maps a supported `n` to `PAT_VLn`.  The migration keeps each family's legacy
token; unifying them needs separate ISA/numeric evidence and must not be folded
into this migration.

## 4. Shape vs semantic class (B4c boundary)

The packed-view shape migration covers element / packing / width / view.  It does
**not** cover the packed *semantic class*:

- `getVMIRulePackedClass` (`VMIRuleEmitter.cpp` `:698/:718`) classifies an
  element **pair** (`F4E2M1x2ToBF16x2`, `BF16x2ToF4`).  That is a semantic class,
  not a shape.  Reconstructing it from `packedOf`/`storageBits`/`elementOf`
  would re-encode the class as a shape combination and lose the class meaning, so
  it stays a semantic function (decision, 2026-10-10).
- The packed class remains the rule's explicit field `rulePackedClass`
  (`VMICommon.td`), which every executable rule declares and the build validates.
- Extensibility口径: a new **shape** (element, packing factor, storage width,
  view) is data; a new **semantic class** is one place in the type x op
  definition (one-time), not a per-rule or per-shape branch.

## 5. No per-family branch

The interpreter's derivation dispatch is over the registered operator names
(`getStaticPrefixPattern`, `getGroupSlotTruncPrefixToken`), not over rule ids
or families.  Grep evidence:

~~~bash
grep -n 'getStaticPrefixPattern\|getGroupSlotTruncPrefixToken' \
  lib/PTO/Transforms/VMIToVPTO/VMIRuleStepInterpreter.cpp
# only the registry dispatch, no rule id / family
~~~
