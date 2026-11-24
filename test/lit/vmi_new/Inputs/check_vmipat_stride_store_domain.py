# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check a complete stride-store family through real layout assignment.

Every registered pointer rule is materialized as a real SSA root. Identity
memrefs and non-identity subviews must be rejected, matching native lowering.

VMI inputs have no layout annotations. This checks candidate identity, complete
conversion and physical store count; the companion live-mask oracle checks the
write addresses and predicate semantics. ``--offset-one`` repeats the same family with element offset one; no separate
alignment-dependent fallback is permitted.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import memory_basic  # noqa: E402
from type_expansion import MEMREF_INCOMPATIBLE_ELEMENTS  # noqa: E402
from vmipat_framework import IdentityMemRefSpec  # noqa: E402


def logical_port_type(spec):
    """Materialize the concrete root type for one pattern port.

    ``IdentityMemRefSpec`` names the physical pointer the adapter materializes.
    A lowering fixture must instead carry a ranked memref whose element type and
    PTO memory space match that pointer; the matcher requires an identity
    layout.  A rank-1 contiguous shape is sufficient for these flat streams.
    """
    if not isinstance(spec, IdentityMemRefSpec):
        return spec.type
    inner = spec.type.removeprefix("!pto.ptr<").removesuffix(">")
    element, space = inner.rsplit(", ", 1)
    space = {"ub": "vec"}.get(space, space)
    return f"memref<8192x{element}, #pto.address_space<{space}>>"


def logical_function(rule, scatter=False):
    element = rule.sources[0].element
    bits = g.STORAGE_BITS[element]
    vector = f"!pto.vmi.vreg<{rule.count}x{element}>"
    mask = f"!pto.vmi.mask<{rule.count}xb{bits}>"
    destination = logical_port_type(rule.sources[1])
    offset = 1 if scatter else 0
    offset_type = rule.sources[2].type
    return f"""func.func @{rule.pattern}(%value: {vector}, %mask: {mask}, %dst: {destination}) {{
  %zero = arith.constant {offset} : {offset_type}
  %stride = arith.constant 32768 : i16
  pto.vmi.stride_store %value, %dst[%zero], %stride, %mask : {vector}, {destination}, {offset_type}, i16, {mask}
  return
}}"""


def nonidentity_function(rule, scatter=False):
    """One subview root whose dynamic offset makes the layout non-identity."""
    element = rule.sources[0].element
    bits = g.STORAGE_BITS[element]
    vector = f"!pto.vmi.vreg<{rule.count}x{element}>"
    mask = f"!pto.vmi.mask<{rule.count}xb{bits}>"
    space = "#pto.address_space<vec>"
    base = f"memref<8192x{element}, {space}>"
    view = (f"memref<4096x{element}, strided<[1], offset: ?>, {space}>")
    offset = 1 if scatter else 0
    return f"""func.func @nonidentity_{rule.pattern}(%value: {vector}, %mask: {mask}, %base: {base}, %stride: i16) {{
  %zero = arith.constant {offset} : index
  %view = memref.subview %base[%zero] [4096] [1] : {base} to {view}
  pto.vmi.stride_store %value, %view[%zero], %stride, %mask : {vector}, {view}, index, i16, {mask}
  return
}}"""


def run(tool, module, flags):
    result = subprocess.run([str(tool), "-", *flags, "-verify-each"], input=module,
                            capture_output=True, text=True, timeout=900, check=False)
    if result.returncode:
        raise ValueError(result.stderr[:8000])
    return result.stdout


def functions(module, expected_names):
    # These generated fixtures contain no nested regions; require the printer's
    # function boundary so a malformed extraction cannot silently pass.
    matches = re.findall(r"^  func\.func @([A-Za-z0-9_]+)\((.*?)^  }$",
                         module, re.MULTILINE | re.DOTALL)
    bodies = dict(matches)
    if len(bodies) != len(matches) or set(bodies) != set(expected_names):
        raise ValueError("printed function domain differs from generated fixtures")
    return bodies


def expected_conditions(rule, scatter):
    # The mainline contiguous stride-store contract has no address alignment
    # gate. Both zero and nonzero offsets use the same block-store graph.
    return ()


def build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    flat = tuple(typ for group in groups for typ in group)
    graph = g.Graph(schemas, flat)
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, ())
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph


def check_ports(rules, schemas, scatter):
    """Require the complete pointer domain and no address alignment gate."""
    g.validate_unique_signatures(rules)
    expected = {(element, count, offset_type) for element in g.STORAGE_BITS
                for count in g.LEGAL_ELEMENT_COUNTS
                for offset_type in ("index", "i32", "i64")}
    actual = {(rule.sources[0].element, rule.count, rule.sources[2].type)
              for rule in rules}
    if actual != expected or len(rules) != len(expected):
        raise ValueError("stride-store pointer signature domain differs")
    for rule in rules:
        if isinstance(rule.sources[1], IdentityMemRefSpec):
            raise ValueError("stride-store must not register a memref adapter")
        if rule.operand_conditions != expected_conditions(rule, scatter):
            raise ValueError(f"{rule.pattern}: unexpected address conditions")


def check_identity_memrefs(tool, rules, offset_one):
    """Check every removed identity-memref signature through assignment/lowering."""
    count = 0
    for rule in rules:
        element = rule.sources[0].element
        if element in MEMREF_INCOMPATIBLE_ELEMENTS:
            continue
        source = logical_function(rule, offset_one).replace(
            rule.sources[1].type,
            f"memref<8192x{element}, #pto.address_space<vec>>")
        result = subprocess.run(
            [str(tool), "-", "-vmi-layout-assignment", "-vmi-to-vpto", "-verify-each"],
            input=source, capture_output=True, text=True, timeout=60, check=False)
        if result.returncode == 0 or "VMI-UNSUPPORTED" not in result.stderr:
            raise ValueError(f"{rule.pattern}: memref was not rejected: {result.stderr[:1000]}")
        count += 1
    return count


def check_nonidentity(tool, rule, flags, scatter):
    """A non-identity subview must never select the identity-memref rule."""
    result = subprocess.run([str(tool), "-", *flags, "-vmi-layout-assignment",
                             "-vmi-to-vpto", "-verify-each"],
                            input=nonidentity_function(rule, scatter),
                            capture_output=True, text=True, timeout=900, check=False)
    selected = re.findall(r'pto\.vmipat\.selected = "([^"]+)"', result.stdout)
    if selected:
        raise ValueError(f"{rule.pattern}: non-identity subview selected {selected}")
    rejected = any(token in result.stderr for token in (
        "non-identity", "no generated layout relation",
        "no generated layout support", "VMI-UNSUPPORTED"))
    if result.returncode == 0:
        raise ValueError("non-identity subview unexpectedly lowered successfully")
    if not rejected:
        raise ValueError("non-identity subview failed for an unrelated reason:\n" +
                         result.stderr[:8000])


def check_stores(lowered, rules, mode, scatter=False):
    bodies = functions(lowered, (rule.pattern for rule in rules))
    total = 0
    for rule in rules:
        body = bodies[rule.pattern]
        if "pto.vmi." in body or "unrealized_conversion_cast" in body:
            raise ValueError(f"{mode} {rule.pattern}: conversion residuals")
        expected = len(g.physical_part_types(rule.sources[0], rule.count))
        operation = "vsstb"
        if "pto.vscatter" in body:
            raise ValueError(f"{mode} {rule.pattern}: unexpected scatter fallback")
        actual = len(re.findall(rf"\bpto\.{operation}\b", body))
        if actual != expected:
            raise ValueError(f"{mode} {rule.pattern}: stores {actual} != {expected}")
        total += actual
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", help="pto-test-opt executable")
    parser.add_argument("--offset-one", action="store_true",
                        help="check naturally aligned addresses with element offset one")
    args = parser.parse_args()
    resolved = shutil.which(args.tool)
    tool = Path(resolved or args.tool).resolve(strict=True)
    schemas = g.load_schemas(tool.parents[2] / "vmipat/PTOOps.json")
    registry = g.Registry(g.LEGAL_ELEMENT_COUNTS)
    ops = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_basic.register(registry.pattern, g.VReg, g.Mask, g.Scalar, g.N, ops, g.physical_type)
    # Mainline stride-store relations expose only ordinary contiguous ports.
    # Verify that neither retired scatter nor lane-stride candidates return.
    stores = [rule for rule in registry.rules
              if rule.op == "pto.vmi.stride_store"]
    block_rules = [rule for rule in stores
                   if rule.pattern.startswith("memory_stride_store_")
                   and not rule.pattern.startswith(
                       "memory_stride_store_scatter_")]
    scatter_rules = [rule for rule in stores
                     if rule.pattern.startswith(
                         "memory_stride_store_scatter_")]
    lane_rules = [rule for rule in stores
                  if rule.pattern.startswith("memory_stride_ls_store_")]
    block_ids = {rule.pattern for rule in block_rules}
    scatter_ids = {rule.pattern for rule in scatter_rules}
    lane_ids = {rule.pattern for rule in lane_rules}
    if (len(block_ids), len(scatter_ids), len(lane_ids)) != (525, 0, 0):
        raise ValueError(
            f"unexpected stride ownership {len(block_ids)}+"
            f"{len(scatter_ids)}+{len(lane_ids)}")
    if block_ids & (scatter_ids | lane_ids) or scatter_ids & lane_ids:
        raise ValueError("stride ownership sets overlap")
    if block_ids | scatter_ids | lane_ids != {rule.pattern for rule in stores}:
        raise ValueError("stride ownership does not cover every store rule")
    rules = block_rules
    check_ports(rules, schemas, args.offset_one)
    module = "module {\n" + "\n".join(logical_function(rule, args.offset_one) for rule in rules) + "\n}\n"
    assigned = run(tool, module, ["-vmi-layout-assignment"])
    print(f"STRIDE_STORE_DOMAIN signatures={len(rules)} "
          f"ports={len(rules)}ptr+0memref "
          f"unassigned_selection=PASS", flush=True)
    rejected = check_identity_memrefs(tool, rules, args.offset_one)
    print(f"STRIDE_STORE_DOMAIN identity_memrefs_rejected={rejected}", flush=True)
    representative = next(rule for rule in rules if rule.sources[0].element == "f32")
    check_nonidentity(tool, representative, [], args.offset_one)
    print("STRIDE_STORE_DOMAIN nonidentity_subview=rejected", flush=True)
    lowered = run(tool, module, ["-vmi-layout-assignment", "-vmi-to-vpto"])
    actual = check_stores(lowered, rules, "default", args.offset_one)
    print(f"STRIDE_STORE_DOMAIN default=PASS physical_stores={actual}", flush=True)



if __name__ == "__main__":
    main()
