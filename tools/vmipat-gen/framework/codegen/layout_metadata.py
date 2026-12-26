# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Representation-boundary metadata for generated VMIPAT roots.

The semantic decision lives in ODS: an operation declares
``VMI_RepresentationBoundaryTrait`` when its logical result is a pure function
of logical lanes and an assigned layout is therefore only a representation of
that value.  ``pto.vmi.vselr`` is the first such operation: its logical gather
``result[i] = source[index[i]]`` never depends on the physical encoding of the
source, index, or result vectors, while the physical ``pto.vselr`` instruction
still requires the contiguous representation.

This module turns that ODS marker into a sorted table of root names.  The table
is the only generated representation-boundary artifact: it has one entry per
marked root, not one bit per catalog row, so it does not depend on catalog row
order and does not grow with the ~900k-row catalog.  The native lookup is a
generic sorted-name query; a new representation-boundary operation only needs
the ODS trait. Conservative roots additionally require every generated
alternative to contain only memory-effect-free physical operations; this
proof does not change the root optimization traits used by CSE.

All eligible normalized roots declare the ODS trait. C++ applies the generated
classification and the common hard-mask guard; aliases are normalized before
layout assignment and do not acquire fabricated direct patterns.
"""

from dataclasses import dataclass

from framework.ods.ods_api import (OpSchema)
from framework.model.graph_model import MASK_COUNT_OP


REPRESENTATION_BOUNDARY_TRAIT = "VMIRepresentationBoundary"
# ``load_schemas`` resolves the native trait record to its C++ name.  Accept the
# ODS record spelling too so a raw ``llvm-tblgen --dump-json`` consumer cannot
# silently miss the marker.
REPRESENTATION_BOUNDARY_TRAITS = frozenset((REPRESENTATION_BOUNDARY_TRAIT, "VMI_RepresentationBoundaryTrait"))


@dataclass(frozen=True)
class RepresentationBoundaryRoot:
    """One generated root and the ODS trait that classified it."""

    root: str
    marked: bool


def schema_has_representation_boundary(schema, *, graph_is_pure=False):
    """Whether an ODS schema carries the representation-boundary marker."""
    if not isinstance(schema, OpSchema):
        raise TypeError("representation-boundary metadata needs an ODS OpSchema")
    marked = bool(REPRESENTATION_BOUNDARY_TRAITS & schema.traits)
    if marked and not schema.is_pure and not graph_is_pure:
        raise ValueError(
            f"{schema.name} declares {REPRESENTATION_BOUNDARY_TRAIT} but is not "
            "memory-effect-free; a memory access must keep a hard layout pin"
        )
    return marked


def classify_representation_boundary_roots(rules, schemas, *, build_graph=None):
    """Classify every generated root from its ODS declaration.

    A root that has generated rules but no ODS schema is a generator/schema
    mismatch and fails closed.  Roots with no generated rules cannot carry an
    entry because the catalog has no row for them; they are absent.
    """
    roots = {rule.op for rule in rules}
    missing = sorted(root for root in roots if root not in schemas)
    if missing:
        raise ValueError("generated roots have no ODS schema: " + ", ".join(missing))
    # Conservative semantic roots need not opt into CSE to expose a layout
    # boundary. Prove every emitted alternative free of memory effects instead.
    conservative = {
        root
        for root in roots
        if REPRESENTATION_BOUNDARY_TRAITS & schemas[root].traits and not schemas[root].is_pure
    }
    for rule in rules:
        if rule.op not in conservative:
            continue
        if build_graph is None:
            raise ValueError("conservative boundary requires a physical graph proof")
        graph, _, _, _ = build_graph(rule, schemas)
        if not all(node.op == MASK_COUNT_OP or schemas[node.op].is_pure for node in graph.nodes):
            raise ValueError(f"representation boundary has effectful graph: {rule.pattern}")
    return {
        root: RepresentationBoundaryRoot(
            root, schema_has_representation_boundary(schemas[root], graph_is_pure=root in conservative)
        )
        for root in sorted(roots)
    }


def representation_boundary_roots(rules, schemas, *, build_graph=None):
    """Return the sorted root names marked by the ODS trait."""
    classification = classify_representation_boundary_roots(rules, schemas, build_graph=build_graph)
    return sorted(root for root, entry in classification.items() if entry.marked)


def render_representation_metadata(roots):
    """Render the generated sorted root-name table consumed by the native side."""
    if not all(isinstance(root, str) and root for root in roots):
        raise ValueError("representation-boundary roots must be nonempty strings")
    if list(roots) != sorted(set(roots)):
        raise ValueError("representation-boundary roots must be sorted and unique")
    lines = [
        "// Copyright (c) 2026 Huawei Technologies Co., Ltd.\n",
        "// This program is free software, you can redistribute it and/or modify "
        "it under the terms and conditions of\n",
        '// CANN Open Software License Agreement Version 2.0 (the "License").\n',
        "// Please refer to the License for details. You may not use this file "
        "except in compliance with the License.\n",
        '// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES '
        "OF ANY KIND, EITHER EXPRESS OR IMPLIED,\n",
        "// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.\n",
        "// See LICENSE in the root of the software repository for the full text of the License.\n",
        "\n// Generated by tools/vmipat-gen/driver.py. Do not edit.\n",
        "// The ODS VMI_RepresentationBoundaryTrait is the authority.  This is a\n"
        "// sorted root-name table, not a per-catalog-row bit table.\n",
        "inline constexpr llvm::StringLiteral kVMIPATRepresentationBoundaryRoots[] = {\n",
    ]
    lines.extend(f'    "{root}",\n' for root in roots)
    if not roots:
        lines.append('    "__vmipat_no_representation_boundary_root__",\n')
    lines.extend(
        [
            "};\n",
            f"inline constexpr unsigned kVMIPATRepresentationBoundaryRootCount = {len(roots)};\n",
        ]
    )
    return "".join(lines)
