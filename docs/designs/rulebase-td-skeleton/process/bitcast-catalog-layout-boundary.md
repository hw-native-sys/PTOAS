<!--
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
-->

# Bitcast layout boundary after VMIPAT migration

`VMILayoutSupportBitcast.inc` now derives bitcast layout relations by enumerating
the generated `VMIPATPatterns.gen.inc` catalog.  The query matches source and
result element counts/types while reading the source and result layout carried
by each generated pattern.  It therefore supports the same-width non-contiguous
rows and width-changing rows without a second C++ layout table.

`VMILayoutAssignment` no longer inserts a `WidthChangingBitcast` seed or forces
the source to `contiguous`.  A width-changing bitcast remains a boundary for
layout-class traversal because its element width changes, but its legal layout
pair is selected only through the catalog relation.  The verifier checks the
finite element-count and storage-width contract; it does not interpret layout
fields.  Unsupported `lane_stride`, `slots`, or source/result layout pairs fail
when the relation is queried.

Evidence from the recon build:

```text
ninja -C .work/build-recon pto-test-opt -j 4                         # success
python3 -m unittest tools/vmi-rulegen/tests/test_td_legality.py -v   # 9 tests OK
check_changed_code.py --repo . --base HEAD                          # errors=0 warnings=0
```

`FileCheck` passed for `vmi_layout_assignment_plain_load_bitcast_store.pto`,
`vmi_bitcast_width_changing_boundary.pto`,
`vmi_bitcast_class_edge_spine_crossing.pto`, and
`vmi_bitcast_equal_width_layout_class.pto`, both after assignment and after
full VMI-to-VPTO lowering.  The obsolete legality family
`kWidthChangingBitcastLayoutPatterns` and its generated-rule metadata were
removed so no inactive contiguous-only table remains as a competing source.
