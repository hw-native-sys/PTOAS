# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify the cast-completion VMIPAT rows and their physical graphs.

The checker is deliberately independent of a rebuilt ``pto-test-opt`` for
registration/default-gate checks: it re-runs the Python generator in-process.
When the tool is available it also parses the generated physical graphs with
``-verify-each``.  The optional consistency probe runs the current
``-vmi-lower-unified-to-legacy`` pipeline and compares its semantic operations
with the Python-rendered graph; both sides come from the same generated catalog,
so it is not independent evidence about a retired legacy lowering.

The checker then runs unassigned and explicit-layout cast roots through layout
assignment and lowers the exact assigned module.  ``producer_assignment``
validates the assigned SSA, and ``_validate_lowered_dataflow`` checks that every
lowered result still depends on an argument through live nodes and that each
result part has the expected source-part footprint for these representative cases.
A separate symbolic lane oracle then reads the actual assigned/lowered pair and
checks the direct f16->f32 widening rows against their assigned logical windows
under checked all-active ``pto.pset_b16`` masks; it is not a generated-pattern
check and does not interpret other masks.  Its scope is deliberately limited to
direct ``pto.vcvt`` graphs, and other cast shapes are reported unsupported rather
than accepted.  Nothing here writes the shared generated catalog.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as gen  # noqa: E402
import producer_assignment as assignment  # noqa: E402
from arity_contract import data_windows, physical_parts_vreg  # noqa: E402
import cast_lane_oracle as lane_oracle  # noqa: E402
from patterns import cast, int_to_fp, integer_extension  # noqa: E402
from type_expansion import STORAGE_BITS  # noqa: E402
from vmipat_framework import Graph, VRegSpec, load_schemas  # noqa: E402
import registration_test_support as registration


# The completion union below is not the full cast domain. It includes
# extf/truncf, fused split/widen, integer extension and int->fp. The
# retained generated-owned roots fptosi/fptoui/trunci are outside that union
# and are exercised by representative unassigned rows instead.
ROOTS = ("pto.vmi.extf", "pto.vmi.truncf", "pto.vmi.extsi",
         "pto.vmi.extui", "pto.vmi.sitofp", "pto.vmi.deinterleave_extf")
RETAINED_CAST_ROOTS = ("pto.vmi.fptosi", "pto.vmi.fptoui", "pto.vmi.trunci")
CAST_ROOTS = ROOTS + RETAINED_CAST_ROOTS
FORBIDDEN = ("pto.vdintlv", "pto.vsunpack", "pto.vzunpack", "pto.vpack")
SEMANTIC = ("pto.vcvt", "pto.vintlv", "pto.vbitcast", "pto.vor")
# Mainline VMILayoutSupportCastTables.inc admits BF16/F32 pairs in these
# regular layouts. Narrowing either extracts raw high halves under fastmath
# or joins two converted EVEN streams. Neither allowance permits arbitrary
# layout conversion inside a cast.
BF16_REGULAR_LAYOUTS = (
    "contiguous", "contiguous, lane_stride = 2", "contiguous, lane_stride = 4",
    "deinterleaved = 2", "deinterleaved = 2, lane_stride = 2",
    "deinterleaved = 2, lane_stride = 4", "deinterleaved = 4",
    "deinterleaved = 4, lane_stride = 2", "deinterleaved = 4, lane_stride = 4",
)
PHYSICAL_SEMANTIC = SEMANTIC + ("pto.vsunpack", "pto.vzunpack", "pto.vpack")
GENERIC = "-mlir-print-op-generic"
VMI_VREG = re.compile(
    r"!pto\.vmi\.vreg<(\d+)x([^,>]+)(?:,\s*#pto\.vmi\.layout<(.+)>)?>")

# Rendering checks every generated graph's construction contract. It does not
# prove that layout assignment can choose a candidate for an unassigned root
# and then lower the assigned IR. These modules cover representative cases, not
# every retained cast rule:
#
# * UNASSIGNED_CASES starts with no layout on either port.  It covers one row
#   for each of the five unary completion-union roots and one representative shape
#   for each retained root fptosi/fptoui/trunci.  Assignment must discover a
#   legal relation and commit concrete layouts to the module.
# * COMPLETION_CASES starts from explicit completion-row layouts (the forms
#   that cannot be selected while both ports are unknown).  Assignment must
#   still select a registered, default-enabled candidate and preserve those
#   explicit boundary types; lowering then consumes exactly that assignment.
UNASSIGNED_CASES = (
    ("cast_unassigned_extf", "pto.vmi.extf",
     "!pto.vmi.vreg<128xf16>", "!pto.vmi.vreg<128xf32>", {}),
    ("cast_unassigned_truncf", "pto.vmi.truncf",
     "!pto.vmi.vreg<128xf32>", "!pto.vmi.vreg<128xbf16>",
     {"rounding": "R", "saturate": "SAT"}),
    ("cast_unassigned_extsi", "pto.vmi.extsi",
     "!pto.vmi.vreg<128xsi8>", "!pto.vmi.vreg<128xsi16>", {}),
    ("cast_unassigned_extui", "pto.vmi.extui",
     "!pto.vmi.vreg<128xui8>", "!pto.vmi.vreg<128xui16>", {}),
    ("cast_unassigned_sitofp", "pto.vmi.sitofp",
     "!pto.vmi.vreg<128xsi32>", "!pto.vmi.vreg<128xf32>", {}),
    ("cast_unassigned_fptosi", "pto.vmi.fptosi",
     "!pto.vmi.vreg<64xf32>", "!pto.vmi.vreg<64xsi32>",
     {"saturate": "SAT"}),
    ("cast_unassigned_fptoui", "pto.vmi.fptoui",
     "!pto.vmi.vreg<64xf16>", "!pto.vmi.vreg<64xui8>",
     {"saturate": "SAT"}),
    ("cast_unassigned_trunci", "pto.vmi.trunci",
     "!pto.vmi.vreg<64xsi32>", "!pto.vmi.vreg<64xsi16>",
     {"saturate": "SAT"}),
)

COMPLETION_CASES = (
    "extf_f16_to_f32_d2_d4_128",
    "truncf_f32_to_bf16_d4_d2_rounding_r_saturate_sat_128",
    "extsi_si8_to_si16_g8s8ls2_8",
    "extui_ui8_to_ui16_g8s8ls2_8",
    "sitofp_si32_to_f32_g8ls2_8",
)


def registered_completion_ids(module, expected_count, schemas):
    """Register the historical completion subset using the current pattern API."""
    registry = gen.Registry(gen.LEGAL_ELEMENT_COUNTS)
    pto = gen.ODSOps(lambda: gen.active_graph.get(), schemas)
    module.register_completion(
        registry.pattern, gen.VReg, gen.N, pto, gen.physical_type)
    ids = {rule.pattern for rule in registry.rules}
    if len(registry.rules) != expected_count or len(ids) != expected_count:
        raise ValueError(
            f"{module.__name__}: expected {expected_count} unique completion rows, "
            f"got {len(registry.rules)} rows and {len(ids)} IDs")
    return ids


def cast_completion_ids(schemas):
    """The cast-only completion domain, including fused split/widen."""
    return registered_completion_ids(cast, 3032, schemas)


def completion_ids(schemas):
    """The completion-root union, not the full cast domain.

    It adds integer extension and int->fp to the float/fused completion rows.
    fptosi/fptoui/trunci are retained roots outside this set and are covered by
    representative unassigned rows instead.
    """
    return (cast_completion_ids(schemas)
            | registered_completion_ids(integer_extension, 48, schemas)
            | registered_completion_ids(int_to_fp, 28, schemas))


def bf16_pair_kind(rule):
    """Identify the same-layout construction from typed ports and state."""
    if rule.op != "pto.vmi.truncf" or len(rule.sources) != 1 or len(rule.results) != 1:
        return None
    source, result = rule.sources[0], rule.results[0]
    if (source.element != "f32" or result.element != "bf16"
            or source.layout != result.layout):
        return None
    # The fastmath bit extraction is shared by regular and group layouts.
    # Its state, attrs, arity and complete wiring are checked by the oracle.
    if rule.state_conditions:
        return "raw"
    if source.layout not in BF16_REGULAR_LAYOUTS:
        return None
    source_parts = len(gen.physical_part_types(source, rule.count))
    result_parts = len(gen.physical_part_types(result, rule.count))
    return "paired" if source_parts == 2 * result_parts else None


def validate_bf16_regular_domain(rules):
    """Check the full mainline regular-layout product, including state gates."""
    expected = set()
    for layout in BF16_REGULAR_LAYOUTS:
        for count in (1, 2, 4, 8, 64, 128, 256):
            expected.add(("pto.vmi.extf", count, layout, (), ()))
            expected.add(("pto.vmi.truncf", count, layout,
                          (("rounding", "Z"), ("saturate", "NOSAT")),
                          ("vmi_fastmath=true",)))
            wide = len(physical_parts_vreg(count, "f32", layout, STORAGE_BITS))
            narrow = len(physical_parts_vreg(count, "bf16", layout, STORAGE_BITS))
            if wide == 2 * narrow or count == 1:
                for rounding in (None, "R", "A", "Z"):
                    for saturate in ("SAT", "NOSAT"):
                        attrs = {"saturate": saturate}
                        if rounding is not None:
                            attrs["rounding"] = rounding
                        expected.add(("pto.vmi.truncf", count, layout,
                                      tuple(sorted(attrs.items())), ()))
    actual = set()
    for rule in rules:
        if rule.op not in ("pto.vmi.extf", "pto.vmi.truncf"):
            continue
        if len(rule.sources) != 1 or len(rule.results) != 1:
            continue
        source, result = rule.sources[0], rule.results[0]
        pair = (rule.op, source.element, result.element)
        if pair not in (("pto.vmi.extf", "bf16", "f32"), ("pto.vmi.truncf", "f32", "bf16")):
            continue
        if source.layout == result.layout and source.layout in BF16_REGULAR_LAYOUTS:
            actual.add((rule.op, rule.count, source.layout,
                        tuple(sorted(rule.attributes)), rule.state_conditions))
    if actual != expected:
        raise SystemExit(f"BF16 regular domain: missing={expected - actual}, extra={actual - expected}")


def validate_split_widen_domain(rules):
    """Keep the fused root at mainline's four typed, two-result relations."""
    expected = set()
    for count in (128, 256):
        result = VRegSpec(count // 2, "f32", "contiguous").type_name(count)
        for layout in ("contiguous", "deinterleaved = 2"):
            source = VRegSpec(count, "bf16", layout).type_name(count)
            expected.add(((source,), (result, result), (), ()))
    actual = {
        (tuple(spec.type_name(rule.count) for spec in rule.sources),
         tuple(spec.type_name(rule.count) for spec in rule.results),
         rule.attributes, rule.state_conditions)
        for rule in rules if rule.op == "pto.vmi.deinterleave_extf"
    }
    if actual != expected:
        raise SystemExit(f"split/widen domain: missing={expected - actual}, extra={actual - expected}")


def render(rule, schemas, rules_by_id):
    del rules_by_id
    source_groups = gen.physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    result_parts = tuple(part for spec in rule.results
                         for part in gen.physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts)
    token = gen.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        gen.active_graph.reset(token)
    graph.finish(outputs, result_parts)
    forbidden = FORBIDDEN
    if bf16_pair_kind(rule):
        forbidden = tuple(op for op in FORBIDDEN if op != "pto.vdintlv")
    for node in graph.nodes:
        if node.op.startswith("pto.vmi.") or node.op == "builtin.unrealized_conversion_cast":
            raise SystemExit(f"{rule.pattern}: residual VMI op {node.op}")
        if node.op in forbidden:
            raise SystemExit(f"{rule.pattern}: layout-conversion op {node.op}")
    if not any(node.op in SEMANTIC for node in graph.nodes):
        raise SystemExit(f"{rule.pattern}: graph has no semantic operation")
    return graph


def semantic_signature(node):
    attrs = tuple((key, value) for key, value in node.attrs
                  if key in ("part", "rnd", "sat"))
    return (node.op, attrs, tuple(value.type for value in node.results))


def legacy_semantic(text):
    """Extract semantic signatures from the current lowering output."""
    result = []
    for line in text.splitlines():
        match = re.search(
            r'=\s*"?(pto\.(?:vcvt|vintlv|vbitcast|vor))"?\s*[\( ]', line)
        if not match:
            continue
        op = match.group(1)
        attrs = tuple(sorted(re.findall(r'(part|rnd|sat) = "([A-Z0-9]+)"', line)))
        arrow = line.rsplit("->", 1)[-1] if "->" in line else ""
        types = tuple(part.strip().strip("()") for part in arrow.split(","))
        result.append((op, attrs, types))
    return result


def _node_definitions(graph):
    return {value: node for node in graph.nodes for value in node.results}


def validate_fp8_contract(name, rule, graph):
    """Check the f32 -> fp8/hif8 carriers against the packed part contract."""
    if not name.startswith("truncf_f32_to_"):
        return
    layouts = (
        ("_c_ls4_", ("P0",), 1),
        ("_d2_ls2_", ("P0", "P1", "P2", "P3"), 2),
        ("_d4_c_", ("P0", "P1", "P2", "P3"), 1),
    )
    selected = next((item for item in layouts if item[0] in name), None)
    if selected is None:
        return
    parts, stride = selected[1], selected[2]
    source_parts = sum(len(group) for group in gen.physical_source_groups(rule))
    result_parts = len(gen.physical_part_types(rule.results[0], rule.count))
    if result_parts == 0 or source_parts % result_parts:
        raise SystemExit(f"{name}: source/result arity does not divide")
    source_factor = source_parts // result_parts
    expected_parts = []
    for _ in range(result_parts):
        for index in range(source_factor):
            expected_parts.append(parts[index * stride])
    vcvts = [node for node in graph.nodes if node.op == "pto.vcvt"]
    vors = [node for node in graph.nodes if node.op == "pto.vor"]
    actual_parts = [dict(node.attrs).get("part") for node in vcvts]
    if actual_parts != expected_parts:
        raise SystemExit(f"{name}: part sequence {actual_parts} != {expected_parts}")
    expected_vors = source_parts - result_parts
    if len(vors) != expected_vors:
        raise SystemExit(f"{name}: {len(vors)} merge ops, expected {expected_vors}")
    for node in vcvts:
        attrs = dict(node.attrs)
        if "rnd" not in attrs or "sat" not in attrs or node.role != "semantic":
            raise SystemExit(f"{name}: vcvt lacks rnd/sat or semantic role")
    for node in vors:
        if node.role != "merge":
            raise SystemExit(f"{name}: vor does not use merge role")
    psets = [node.op for node in graph.nodes if node.op.startswith("pto.pset_")]
    if "pto.pset_b32" not in psets:
        raise SystemExit(f"{name}: fp8 graph has no b32 source predicate")
    if vors and "pto.pset_b8" not in psets:
        raise SystemExit(f"{name}: merged fp8 graph has no b8 result predicate")


def validate_sitofp_contract(name, rule, graph):
    """Check the sitofp vcvt selector contract derived from the VMI verifier."""
    if not name.startswith("sitofp_"):
        return
    source_bits = 32 if rule.sources[0].element == "si32" else 8
    vcvts = [node for node in graph.nodes if node.op == "pto.vcvt"]
    if not vcvts:
        raise SystemExit(f"{name}: sitofp graph has no vcvt")
    for node in vcvts:
        attrs = dict(node.attrs)
        if source_bits == 32:
            if attrs.get("part") is not None:
                raise SystemExit(f"{name}: same-width vcvt has part {attrs['part']}")
            if attrs.get("rnd") != "R":
                raise SystemExit(f"{name}: same-width vcvt must round R")
        else:
            if attrs.get("part") not in ("EVEN", "ODD"):
                raise SystemExit(f"{name}: widening vcvt lacks an EvenOdd part")
            if "rnd" in attrs or "sat" in attrs:
                raise SystemExit(f"{name}: widening vcvt forces rnd/sat")
    predicates = {node.op for node in graph.nodes
                  if node.op.startswith("pto.pset_")}
    expected = f"pto.pset_b{source_bits}"
    if expected not in predicates:
        raise SystemExit(f"{name}: missing {expected} predicate")


def _logical_sequence(windows):
    return [logical for logical, _ in sorted(windows, key=lambda item: item[1])]


def validate_sitofp_lane_placement(name, rule, graph):
    """Independently check the logical lane sequence of every sitofp vcvt.

    ``data_windows`` is the layout support's own logical -> physical mapping.
    A part selector compacts the selected physical lanes in increasing order; a
    part-less vcvt keeps each physical lane in place.  The result part must see
    the same logical sequence, which is the numerical lane contract independent
    of the pattern name.
    """
    if not name.startswith("sitofp_"):
        return
    source_bits = STORAGE_BITS[rule.sources[0].element]
    result_bits = STORAGE_BITS[rule.results[0].element]
    source_windows = data_windows(rule.count, source_bits,
                                  rule.sources[0].layout)
    result_windows = data_windows(rule.count, result_bits,
                                  rule.results[0].layout)
    input_index = {value.name: index
                   for index, value in enumerate(graph.inputs)}
    output_index = {value.name: index
                    for index, value in enumerate(graph.outputs)}
    used_source = set()
    used_result = set()
    for node in graph.nodes:
        if node.op != "pto.vcvt":
            continue
        source_index = input_index.get(node.operands[0].name)
        result_index = output_index.get(node.results[0].name)
        if source_index is None or result_index is None:
            raise SystemExit(f"{name}: vcvt does not map an input to an output")
        selector = dict(node.attrs).get("part")
        source_window = source_windows[source_index]
        if selector is None:
            expected = _logical_sequence(source_window)
        else:
            parity = 0 if selector == "EVEN" else 1
            selected = sorted(
                (item for item in source_window if item[1] % 2 == parity),
                key=lambda item: item[1])
            expected = [logical for logical, _ in selected]
        actual = _logical_sequence(result_windows[result_index])
        if expected != actual:
            raise SystemExit(
                f"{name}: part {selector} source#{source_index} -> "
                f"result#{result_index} maps {expected} != {actual}")
        used_source.add(source_index)
        used_result.add(result_index)
    if used_source != set(range(len(source_windows))):
        raise SystemExit(f"{name}: unused source parts")
    if used_result != set(range(len(result_windows))):
        raise SystemExit(f"{name}: unused result parts")


def _value_definitions(graph):
    return {value: node for node in graph.nodes for value in node.results}


def _consumer(graph, value, op):
    for node in graph.nodes:
        if node.op == op and value in node.operands:
            return node
    return None


def validate_bf16_pair_graph_contract(name, rule, graph):
    """Validate same-layout BF16 candidates' exact physical dataflow.

    The two families share one bit-level construction but have different
    state/rounding contracts:

    * ``raw``: state-qualified Z/NOSAT bit truncation. Equal arities use a
      zero RHS; a 2:1 ratio pairs adjacent source carriers without padding.
    * ``paired``: unconditional two-source vcvt. Each F32 source
      part is converted with ``part="EVEN"`` (so its converted lanes occupy
      the even carrier lanes), then the two I16 carriers feed the low
      ``vdintlv`` stream.  That stream is the concatenation of the two
      converted lane streams in logical order.  The result value does not
      exist before the two source parts are joined, so this is the required
      dense packing rather than a relocation of an already converted value.

    The checker verifies SSA wiring, selectors, roles, state, attributes and
    cost.  It deliberately does not read values; the independent interpreter
    in ``verify/bit_model.py`` replays the emitted fragment over bit patterns.
    """
    kind = bf16_pair_kind(rule)
    if kind is None:
        return
    is_raw = kind == "raw"
    if rule.count not in (1, 2, 4, 8, 64, 128, 256):
        raise SystemExit(f"{name}: unexpected count {rule.count}")
    attributes = dict(rule.attributes)
    if is_raw:
        if rule.state_conditions != ("vmi_fastmath=true",):
            raise SystemExit(f"{name}: missing fastmath state predicate")
        if attributes != {"rounding": "Z", "saturate": "NOSAT"}:
            raise SystemExit(f"{name}: raw candidate attrs are not Z/NOSAT")
    else:
        if rule.state_conditions != ():
            raise SystemExit(f"{name}: paired vcvt candidate must be unconditional")
        rounding = attributes.get("rounding", "R")
        if rounding not in ("R", "A", "Z"):
            raise SystemExit(f"{name}: invalid rounding {rounding}")
        if attributes.get("saturate") not in ("SAT", "NOSAT"):
            raise SystemExit(f"{name}: invalid saturate")

    source_parts = sum(len(group) for group in gen.physical_source_groups(rule))
    result_parts = len(gen.physical_part_types(rule.results[0], rule.count))
    if is_raw:
        sources_per_result = source_parts // result_parts
        if source_parts % result_parts or sources_per_result not in (1, 2):
            raise SystemExit(f"{name}: unsupported raw pairing arity")
    else:
        if source_parts != 2 * result_parts:
            raise SystemExit(f"{name}: paired vcvt requires two sources per result")

    definitions = _value_definitions(graph)
    vdintlvs = [node for node in graph.nodes if node.op == "pto.vdintlv"]
    vcvts = [node for node in graph.nodes if node.op == "pto.vcvt"]
    bitcasts = [node for node in graph.nodes if node.op == "pto.vbitcast"]
    vdups = [node for node in graph.nodes if node.op == "pto.vdup"]
    psets = [node for node in graph.nodes if node.op.startswith("pto.pset_b")]
    if len(vdintlvs) != result_parts:
        raise SystemExit(f"{name}: expected {result_parts} vdintlv, got {len(vdintlvs)}")
    if len(vdups) != (1 if is_raw and source_parts == result_parts else 0):
        raise SystemExit(f"{name}: unexpected vdup count {len(vdups)}")
    if len(vcvts) != (0 if is_raw else source_parts):
        raise SystemExit(f"{name}: unexpected vcvt count {len(vcvts)}")
    if len(bitcasts) != source_parts + result_parts:
        raise SystemExit(f"{name}: unexpected vbitcast count {len(bitcasts)}")
    if is_raw:
        if psets:
            if source_parts == result_parts:
                if len(psets) != 1 or psets[0].op != "pto.pset_b16":
                    raise SystemExit(f"{name}: K=1 raw graph needs one b16 predicate")
            else:
                raise SystemExit(f"{name}: 2:1 raw graph is predicate-free")
    else:
        if len(psets) != 1 or psets[0].op != "pto.pset_b32":
            raise SystemExit(f"{name}: paired graph needs one b32 predicate")

    for result_index, deinterleave in enumerate(vdintlvs):
        if deinterleave.role != "deinterleave":
            raise SystemExit(f"{name}: vdintlv must keep deinterleave accounting")
        if len(deinterleave.operands) != 2:
            raise SystemExit(f"{name}: vdintlv arity changed")
        first, second = deinterleave.operands
        if is_raw:
            first_node = definitions.get(first)
            if first_node is None or first_node.op != "pto.vbitcast":
                raise SystemExit(f"{name}: vdintlv lhs is not an F32 view")
            if first_node.operands[0] not in graph.inputs:
                raise SystemExit(f"{name}: vdintlv lhs view is not a source input")
            expected_first = graph.inputs[result_index * 2 if source_parts > result_parts
                                           else result_index]
            if first_node.operands[0] != expected_first:
                raise SystemExit(f"{name}: vdintlv lhs pairs the wrong source part")
            if source_parts == result_parts:
                zero = definitions.get(second)
                if zero is None or zero.op != "pto.vdup":
                    raise SystemExit(f"{name}: K=1 raw graph lacks the zero RHS")
                zeros = [node for node in graph.nodes if node.op == "pto.constant"]
                zero_value = dict(zeros[0].attrs).get("value") if zeros else None
                zero_text = getattr(zero_value, "text", zero_value)
                if len(zeros) != 1 or zero_text != "0 : i16":
                    raise SystemExit(f"{name}: zero RHS is not an i16 zero")
            else:
                second_node = definitions.get(second)
                if second_node is None or second_node.op != "pto.vbitcast":
                    raise SystemExit(f"{name}: 2:1 raw RHS is not an F32 view")
                expected_second = graph.inputs[result_index * 2 + 1]
                if second_node.operands[0] != expected_second:
                    raise SystemExit(f"{name}: vdintlv rhs pairs the wrong source part")
            high = deinterleave.results[1]
        else:
            first_node = definitions.get(first)
            second_node = definitions.get(second)
            for node, expected_source in (
                    (first_node, graph.inputs[2 * result_index]),
                    (second_node, graph.inputs[2 * result_index + 1])):
                if node is None or node.op != "pto.vbitcast":
                    raise SystemExit(f"{name}: paired vdintlv operand is not an I16 view")
                converted = definitions.get(node.operands[0])
                if converted is None or converted.op != "pto.vcvt":
                    raise SystemExit(f"{name}: paired vdintlv operand is not a vcvt result")
                if converted.operands[0] != expected_source:
                    raise SystemExit(f"{name}: vcvt reads the wrong source part")
                attrs = dict(converted.attrs)
                if attrs.get("part") != "EVEN":
                    raise SystemExit(f"{name}: paired vcvt does not select EVEN")
                if attrs.get("rnd") != attributes.get("rounding", "R"):
                    raise SystemExit(f"{name}: paired vcvt rounding differs from root")
                if attrs.get("sat") != attributes["saturate"]:
                    raise SystemExit(f"{name}: paired vcvt saturate differs from root")
                if converted.role != "semantic":
                    raise SystemExit(f"{name}: paired vcvt is not semantic")
            # The low stream is the concatenation of the two EVEN streams.
            high = deinterleave.results[0]
        view = _consumer(graph, high, "pto.vbitcast")
        if view is None:
            raise SystemExit(f"{name}: merge result is not viewed as bf16")
        if view.results[0] not in graph.outputs:
            raise SystemExit(f"{name}: merge result is not a function output")
        if view.results[0] != graph.outputs[result_index]:
            raise SystemExit(f"{name}: merge result is not in result-part order")
        if view.role != "view":
            raise SystemExit(f"{name}: BF16 view role is not view")

    cost = graph.cost()
    if is_raw:
        deinterleaves = result_parts
        semantic = 1 if source_parts == result_parts else 0
        predicate_setup = 1 if source_parts == result_parts else 0
    else:
        deinterleaves = result_parts
        semantic = 2 * result_parts
        predicate_setup = 1
    expected = {
        "instructionTotal": semantic + predicate_setup + deinterleaves,
        "semantic": semantic,
        "predicateSetup": predicate_setup,
        "deinterleave": deinterleaves,
        "pack": 0,
        "merge": 0,
        "interleave": 0,
        "layoutRearrangement": 0,
    }
    for dimension, value in expected.items():
        if cost[dimension] != value:
            raise SystemExit(
                f"{name}: cost {dimension}={cost[dimension]}, expected {value}")


def validate_bf16_gs8_contract(name, graph):
    """The low result of vintlv(zero, src) must carry the bf16 high half."""
    if not re.fullmatch(r"extf_bf16_to_f32_g[248]s8_g[248]s8_\d+", name):
        return
    vintlv = [node for node in graph.nodes if node.op == "pto.vintlv"]
    if len(vintlv) != 1:
        raise SystemExit(f"{name}: expected one vintlv, found {len(vintlv)}")
    definitions = _node_definitions(graph)
    first, second = vintlv[0].operands
    zero = definitions.get(first)
    if zero is None or zero.op != "pto.vdup":
        raise SystemExit(f"{name}: vintlv lhs is not the zero vector")
    if second not in graph.inputs:
        raise SystemExit(f"{name}: vintlv rhs is not a source part")
    bitcasts = [node for node in graph.nodes if node.op == "pto.vbitcast"]
    if len(bitcasts) != 1 or bitcasts[0].operands[0] != vintlv[0].results[0]:
        raise SystemExit(f"{name}: vbitcast must view the vintlv low result")


def verify_physical_batches(tool, graphs, workdir):
    count = 0
    items = list(graphs.items())
    for start in range(0, len(items), 64):
        batch = items[start:start + 64]
        path = workdir / f"physical_{start:05d}.pto"
        path.write_text("module {\n" + "\n".join(graph for _, graph in batch) + "}\n")
        proc = subprocess.run([tool, str(path), "-verify-each"], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=600, check=False)
        if proc.returncode:
            sys.stderr.write(proc.stdout)
            raise SystemExit(f"physical graph batch failed: {path}")
        count += len(batch)
    return count


def legacy_probe(rule):
    """Build a VMI probe for the current unified lowering path."""
    source = rule.sources[0].type_name(rule.count)
    result = rule.results[0].type_name(rule.count)
    attrs = ""
    if rule.attributes:
        attrs = " {" + ", ".join(f'{key} = "{value}"'
                                 for key, value in rule.attributes) + "}"
    return f"""module {{
  func.func @probe(%arg0: {source}) -> {result} {{
    %0 = {rule.op} %arg0{attrs} : {source} -> {result}
    return %0 : {result}
  }}
}}
"""


def compare_legacy(tool, rules, graphs, workdir, names, schemas):
    """Consistency-check the current lowering against the rendered graph.

    The expected signature comes from ``render`` and the actual signature from
    the current ``-vmi-lower-unified-to-legacy`` path.  Both are driven by the
    same generated catalog, so this catches a divergence between those current
    code paths; it is not an independent oracle for a retired legacy emitter.
    """
    for name in names:
        if name not in rules:
            raise SystemExit(f"consistency-probe name is not registered: {name}")
        rule = rules[name]
        graph = graphs.get(name)
        if graph is None:
            graph = render(rule, schemas, rules)
        path = workdir / f"legacy_{name}.pto"
        path.write_text(legacy_probe(rule))
        proc = subprocess.run(
            [tool, str(path), "-vmi-lower-unified-to-legacy",
             "-vmi-to-vpto", "-verify-each"],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            timeout=300, check=False)
        if proc.returncode:
            raise SystemExit(
                f"{name}: comparison lowering failed (exit {proc.returncode})\n"
                f"{proc.stdout}")
        expected = [semantic_signature(node) for node in graph.nodes
                    if node.op in SEMANTIC]
        actual = legacy_semantic(proc.stdout)
        if expected != actual:
            raise SystemExit(
                f"{name}: rendered graph disagrees with current lowering\n"
                f"generated={expected}\ncurrent={actual}")
    return []


def _attributes_text(attributes):
    if not attributes:
        return ""
    return " {" + ", ".join(f'{key} = "{value}"'
                            for key, value in sorted(attributes.items())) + "}"


def chain_module(cases):
    lines = ["module {"]
    for name, op, source, result, attributes in cases:
        lines.extend((
            f"  func.func @{name}(%x: {source}) -> {result} {{",
            f"    %r = {op} %x{_attributes_text(attributes)} : "
            f"{source} -> {result}",
            f"    return %r : {result}",
            "  }",
        ))
    lines.append("}")
    return "\n".join(lines) + "\n"


def completion_cases(rules):
    cases = []
    for index, pattern in enumerate(COMPLETION_CASES):
        rule = rules.get(pattern)
        if rule is None:
            raise SystemExit(f"completion case is not registered: {pattern}")
        cases.append((
            f"completion_{index}_{rule.op.rsplit('.', 1)[-1]}",
            rule.op,
            rule.sources[0].type_name(rule.count),
            rule.results[0].type_name(rule.count),
            dict(rule.attributes),
        ))
    return cases


def _vreg_spec(type_text):
    match = VMI_VREG.fullmatch(type_text.strip())
    if match is None:
        raise SystemExit(f"not a VMI vreg type: {type_text}")
    lanes, element, layout = match.groups()
    return VRegSpec(int(lanes), element, layout or "contiguous")


def _case_rule(name, op, source, result, attributes):
    """The logical rule of the case before assignment chooses a layout.

    ``logical_signature`` ignores layout, so the unassigned spelling still
    gives the correct identity.  For explicit completion cases the layout is
    retained so assignment must preserve the boundary types exactly.
    """
    return SimpleNamespace(
        name=name, op=op, count=_vreg_spec(source).count,
        sources=(_vreg_spec(source),), results=(_vreg_spec(result),),
        attributes=tuple(sorted(attributes.items())),
        attribute_conditions=(), state_conditions=())


def _physical_parts(type_text):
    match = VMI_VREG.fullmatch(type_text.strip())
    if match is None:
        raise SystemExit(f"assigned type is not a VMI vreg: {type_text}")
    lanes, element, layout = match.groups()
    if layout is None:
        raise SystemExit(f"assigned type has no layout: {type_text}")
    return tuple(physical_parts_vreg(
        int(lanes), element, layout, STORAGE_BITS))


def _layout_windows(type_text):
    """Logical lane windows of one assigned logical VMI value, part by part."""
    match = VMI_VREG.fullmatch(type_text.strip())
    if match is None:
        raise SystemExit(f"assigned type is not a VMI vreg: {type_text}")
    lanes, element, layout = match.groups()
    if layout is None:
        raise SystemExit(f"assigned type has no layout: {type_text}")
    return data_windows(int(lanes), STORAGE_BITS[element], layout)


def _ordered_part_dependencies(source_types, result_types):
    """Expected source-part footprint of each result part, in result order.

    A cast maps logical lane ``i`` to logical lane ``i``.  ``data_windows``
    maps each logical lane to its physical part, so the source parts a result
    part needs are those whose logical windows intersect the result window.
    The representative graphs checked here have this exact dependency set; a
    legal implementation may read additional parts without affecting valid lanes.
    This is not a universal constraint on cast lowering. The tuple is ordered
    by result part, which is what the
    lowered SSA check needs: an argument-set test alone accepts a swap of two
    same-typed result parts.

    All cast rows have one logical source port and one logical result port;
    intersecting bare logical indices across several ports would not identify
    which port a lane belongs to.
    """
    if len(source_types) != 1 or len(result_types) != 1:
        raise SystemExit(
            "ordered cast-part acceptance expects one source and one result port")
    source_windows = _layout_windows(source_types[0])
    source_lanes = [frozenset(logical for logical, _ in window)
                    for window in source_windows]
    expected = []
    for window in _layout_windows(result_types[0]):
        lanes = {logical for logical, _ in window}
        expected.append(frozenset(
            index for index, candidate in enumerate(source_lanes)
            if lanes & candidate))
    return tuple(expected)


def _expected_lane_cases(cases):
    """Assigned f16->f32 rows the lane oracle must verify in this chain."""
    return {name for name, _, source, result, _ in cases
            if _vreg_spec(source).element == "f16"
            and _vreg_spec(result).element == "f32"}


def _validate_lane_placement(label, cases, assigned_text, lowered_text):
    """Check the actual assigned/lowered pair with the symbolic lane oracle.

    The oracle is intentionally narrower than the cast domain: it accepts only
    direct f16->f32 ``pto.vcvt`` widening under checked all-active
    ``pto.pset_b16`` masks.  ``UNSUPPORTED`` rows are not lane acceptance; every
    expected f16->f32 row must be ``PASS``.
    """
    try:
        verdicts = lane_oracle.analyse_pair(assigned_text, lowered_text)
    except ValueError as error:
        raise SystemExit(f"{label}: lane oracle parse error: {error}") from error
    failures = [item for item in verdicts if item.status == "FAIL"]
    if failures:
        detail = "; ".join(f"{item.name}: {item.detail}" for item in failures)
        raise SystemExit(f"{label}: lane oracle rejected {detail}")
    verified = {item.name for item in verdicts if item.status == "PASS"}
    expected = _expected_lane_cases(cases)
    if verified != expected:
        raise SystemExit(
            f"{label}: lane oracle verified {sorted(verified)}, "
            f"expected {sorted(expected)}")


def _check_legal_candidate(pattern, rule):
    if rule.op not in CAST_ROOTS:
        raise SystemExit(f"{pattern}: selected root {rule.op} is not a cast root")
    if pattern not in registration.REGISTERED_IDS:
        raise SystemExit(
            f"{pattern}: selected candidate is not default-enabled")
    if rule.state_conditions:
        raise SystemExit(
            f"{pattern}: state-qualified candidate selected without module state")


def _run_tool(tool, arguments, timeout=600):
    return subprocess.run(
        [tool, *arguments], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=timeout, check=False)


def _validate_lowered_dataflow(name, function, required_op=None,
                               expected_dependencies=None):
    """Check the lowered SSA is a live, ordered argument -> result dataflow.

    ``producer_assignment.parse_module`` already rejects use-before-definition
    and type-mismatched operands.  This adds what that parser cannot know:
    every returned part must depend on a function argument, every lowered node
    must contribute to a returned part, every argument must be consumed, and
    when ``required_op`` is given that operation must be on every returned
    path.  An arbitrary semantic node in dead code therefore cannot satisfy the
    requirement.

    ``expected_dependencies`` is an ordered tuple of argument-part index sets,
    one per result part, derived from the cast's logical lane windows.  When it
    is supplied, result part ``i`` must depend on exactly that source-part set.
    This is the ordered acceptance: an argument-set test alone accepts a swap
    of two same-typed result parts with different footprints. Equal footprints
    cannot distinguish selector-only swaps. This is a dependency check for
    these representative graphs, not a numeric lane oracle.
    """
    definitions = {value.name: node for node in function.nodes
                   for value in node.results}
    argument_names = {value.name for value in function.arguments}
    argument_index = {value.name: index
                      for index, value in enumerate(function.arguments)}
    if (expected_dependencies is not None
            and len(expected_dependencies) != len(function.results)):
        raise SystemExit(
            f"{name}: expected {len(expected_dependencies)} result parts, "
            f"lowered has {len(function.results)}")
    used = set()

    def dependencies(value):
        pending = [value]
        seen = set()
        while pending:
            current = pending.pop()
            if current.name in seen:
                continue
            seen.add(current.name)
            node = definitions.get(current.name)
            if node is None:
                continue
            used.add(node.line)
            pending.extend(node.operands)
        return seen

    for index, result in enumerate(function.results):
        cone = dependencies(result)
        if not cone & argument_names:
            raise SystemExit(
                f"{name}: lowered result does not depend on an argument")
        if required_op is not None and not any(
                definitions.get(value) is not None
                and definitions[value].op == required_op for value in cone):
            raise SystemExit(
                f"{name}: lowered result has no {required_op} on its path")
        if expected_dependencies is not None:
            actual = frozenset(argument_index[value] for value in cone
                               if value in argument_index)
            expected = expected_dependencies[index]
            if actual != expected:
                raise SystemExit(
                    f"{name}: lowered result part {index} depends on argument "
                    f"parts {sorted(actual)}, expected {sorted(expected)}")
    dead = [node.op for node in function.nodes if node.line not in used]
    if dead:
        raise SystemExit(f"{name}: dead lowered nodes {dead[:4]}")
    operands = {value.name for node in function.nodes for value in node.operands}
    unused = [value.name for value in function.arguments
              if value.name not in operands]
    if unused:
        raise SystemExit(f"{name}: unused lowered arguments {unused[:4]}")
    returned = [value.name for value in function.results]
    if len(returned) != len(set(returned)):
        raise SystemExit(f"{name}: lowered result part returned twice")
    return function


def assignment_chain(tool, cases, rules, completion, schemas, workdir, label,
                     preserve_types):
    """Run assignment, then lower the exact assigned module.

    ``producer_assignment`` owns the generic-MLIR parse and the assigned
    dataflow contract: argument -> legal layout bridges -> one selected root ->
    bridges -> return, with no unknown, dead, or swapped nodes.  Bridges are
    legal here: an assigned function boundary need not equal the selected root
    ports, because an ``ensure_layout`` bridge may connect them.

    Lowering is checked separately.  The generic parser proves SSA
    well-formedness, and ``_validate_lowered_dataflow`` proves the returned
    parts still come from arguments through live nodes and, for the cast rows
    here, that result part ``i`` depends on the source parts its logical lane
    window requires.  ``_validate_lane_placement`` then checks the direct
    f16->f32 widening rows with a symbolic lane oracle over this exact
    assigned/lowered pair; it does not widen that requirement to other graphs.
    For the three representative retained-root cases below, every returned path
    must keep a ``vcvt``. This is not a requirement for arbitrary cast graphs.
    """
    module = workdir / f"{label}.pto"
    module.write_text(chain_module(cases))
    assignment_result = _run_tool(tool, [
        str(module), "-vmi-lower-unified-to-legacy",
        "-vmi-mask-granularity-assignment", "-vmi-layout-assignment",
        GENERIC, "-verify-each"])
    if assignment_result.returncode:
        raise SystemExit(
            f"{label}: assignment failed (exit {assignment_result.returncode})\n"
            f"{assignment_result.stderr}")
    assigned_text = assignment_result.stdout
    assigned_path = workdir / f"{label}.assigned.mlir"
    assigned_path.write_text(assigned_text)
    assigned = {function.name: function
                for function in assignment.parse_module(assigned_text)}
    selected = {}
    lowered_types = {}
    lowered_dependencies = {}
    completion_hits = 0
    for name, op, source, result, attributes in cases:
        function = assigned.get(name)
        if function is None:
            raise SystemExit(f"{label}: assignment dropped {name}")
        original = _case_rule(name, op, source, result, attributes)
        selected_rule = assignment.validate_assignment(
            function, original, rules, require_io_types=preserve_types)
        # Every boundary port must be assigned a concrete layout.  It must
        # not be forced to the selected root's layout: a legal bridge may sit
        # between the boundary and the root.
        for value in function.arguments + function.results:
            _physical_parts(value.type)
        _check_legal_candidate(selected_rule.pattern, selected_rule)
        selected[name] = selected_rule.pattern
        lowered_types[name] = (
            tuple(part for value in function.arguments
                  for part in _physical_parts(value.type)),
            tuple(part for value in function.results
                  for part in _physical_parts(value.type)),
        )
        lowered_dependencies[name] = _ordered_part_dependencies(
            tuple(value.type for value in function.arguments),
            tuple(value.type for value in function.results))
        if selected_rule.pattern in completion:
            completion_hits += 1

    lowered_result = _run_tool(tool, [
        str(assigned_path), "-pto-validate-vmi-layout-ir", "-vmi-to-vpto",
        GENERIC, "-verify-each"])
    if lowered_result.returncode:
        raise SystemExit(
            f"{label}: assignment -> lowering failed "
            f"(exit {lowered_result.returncode})\n{lowered_result.stderr}")
    for token in ("pto.vmi.", "!pto.vmi.", "unrealized_conversion_cast"):
        if token in lowered_result.stdout:
            raise SystemExit(f"{label}: lowering left residual {token}")
    lowered = {function.name: function
               for function in assignment.parse_module(lowered_result.stdout)}
    for name, _, _, _, _ in cases:
        function = lowered.get(name)
        if function is None:
            raise SystemExit(f"{label}: lowering dropped {name}")
        assignment.validate_lowered_ops(function, schemas)
        vcvt_cases = {"cast_unassigned_fptosi", "cast_unassigned_fptoui",
                      "cast_unassigned_trunci"}
        required_op = "pto.vcvt" if name in vcvt_cases else None
        _validate_lowered_dataflow(
            name, function, required_op, lowered_dependencies[name])
        expected_source, expected_result = lowered_types[name]
        if tuple(value.type for value in function.arguments) != expected_source:
            raise SystemExit(f"{label}: {name} lowered source parts differ")
        if tuple(value.type for value in function.results) != expected_result:
            raise SystemExit(f"{label}: {name} lowered result parts differ")
        if not any(node.op in PHYSICAL_SEMANTIC for node in function.nodes):
            raise SystemExit(
                f"{label}: {name} lowered graph has no semantic operation")
    _validate_lane_placement(label, cases, assigned_text, lowered_result.stdout)
    return selected, completion_hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", nargs="?", default="pto-test-opt")
    parser.add_argument("--skip-physical", action="store_true")
    parser.add_argument(
        "--skip-legacy", action="store_true",
        help="skip the current-lowering consistency probe (historical flag name)")
    parser.add_argument("--skip-chain", action="store_true")
    args = parser.parse_args()

    tool = args.tool
    if tool and not Path(tool).is_file():
        import shutil
        tool = shutil.which(tool)
    if not tool:
        raise SystemExit("pto-test-opt is missing")

    schemas_path = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
    if not schemas_path.is_file():
        raise SystemExit(f"ODS export is missing: {schemas_path}")
    schemas = load_schemas(schemas_path)
    rules = {rule.pattern: rule for rule in gen.register_rules(schemas)}
    gen.validate_pattern_candidates(rules.values())
    cast_ids = cast_completion_ids(schemas)
    validate_bf16_regular_domain(rules.values())
    validate_split_widen_domain(rules.values())
    ids = completion_ids(schemas)
    missing = sorted(ids - set(rules))
    if missing:
        raise SystemExit(f"completion patterns are not registered: {missing[:8]}")
    not_default = sorted(ids - set(registration.REGISTERED_IDS))
    if not_default:
        raise SystemExit(f"completion patterns are not default enabled: {not_default[:8]}")
    wrong_roots = sorted(name for name in ids if rules[name].op not in ROOTS)
    if wrong_roots:
        raise SystemExit(f"completion patterns outside the five roots: {wrong_roots[:8]}")

    graphs = {name: render(rules[name], schemas, rules) for name in sorted(ids)}
    for name, graph in graphs.items():
        validate_fp8_contract(name, rules[name], graph)
        validate_bf16_pair_graph_contract(name, rules[name], graph)
        validate_bf16_gs8_contract(name, graph)
        validate_sitofp_contract(name, rules[name], graph)
        validate_sitofp_lane_placement(name, rules[name], graph)
    texts = {name: graph.mlir(name) for name, graph in graphs.items()}
    cast_by_root = {root: sum(1 for name in cast_ids if rules[name].op == root)
                    for root in ROOTS}
    by_root = {root: sum(1 for name in ids if rules[name].op == root) for root in ROOTS}
    retained_counts = {root: 0 for root in RETAINED_CAST_ROOTS}
    for rule in rules.values():
        if rule.op in retained_counts:
            retained_counts[rule.op] += 1
    physical = 0 if args.skip_physical else \
        verify_physical_batches(tool, texts, Path(tempfile.mkdtemp(prefix="vmi-cast-")))
    consistency = []
    if not args.skip_legacy:
        consistency = compare_legacy(tool, rules, graphs, Path(tempfile.mkdtemp(prefix="vmi-cast-legacy-")), (
            "extf_f16_to_f32_ls2_c_64",
            "extf_f16_to_f32_g1s1_g1s1_1",
            "extf_f16_to_f32_g8s8ls2_g8s8_8",
            "extf_bf16_to_f32_g8s8_g8s8_8",
            "truncf_bf16_to_f16_c_c_default_saturate_sat_128",
            "truncf_f16_to_bf16_c_c_128",
            "truncf_f32_to_f8E4M3_c_ls4_composite_default_saturate_sat_64",
            "truncf_f32_to_f8E4M3_d2_ls2_composite_default_saturate_sat_64",
            "truncf_f32_to_f8E4M3_d4_c_composite_default_saturate_sat_64",
            "truncf_f32_to_f16_g1s1_default_saturate_sat_1",
            "truncf_f32_to_f16_g8s8_default_saturate_sat_8",
            "extsi_si8_to_si16_g1s1_1",
            "extsi_si8_to_si16_g8s8ls2_8",
            "extsi_si8_to_si32_g8s8ls4_8",
            "extui_ui8_to_ui16_g1s1_1",
            "extui_ui16_to_ui32_g8s8ls2_8",
            "extui_ui8_to_ui32_g8s8ls4_8",
            "sitofp_si32_to_f32_c_64",
            "sitofp_si32_to_f32_d2_64",
            "sitofp_si32_to_f32_g8_8",
            "sitofp_si8_to_f16_c_d2_64",
            "sitofp_si8_to_f16_ls2_c_64",
            "sitofp_si8_to_f16_d2_d4_4",
            "sitofp_si8_to_f16_g8s8ls2_8",
        ), schemas)
    unassigned = {}
    completion = {}
    completion_hits = 0
    if not args.skip_chain:
        with tempfile.TemporaryDirectory(prefix="vmi-cast-chain-") as directory:
            chain_dir = Path(directory)
            unassigned, _ = assignment_chain(
                tool, UNASSIGNED_CASES, rules, ids, schemas, chain_dir,
                "unassigned", preserve_types=False)
            completion, completion_hits = assignment_chain(
                tool, completion_cases(rules), rules, ids, schemas, chain_dir,
                "completion", preserve_types=True)
    cast_counts = ", ".join(f"{root.rsplit('.', 1)[-1]}={count}"
                            for root, count in cast_by_root.items() if count)
    root_counts = ", ".join(f"{root.rsplit('.', 1)[-1]}={count}"
                            for root, count in by_root.items())
    print(f"cast completion patterns: {len(cast_ids)} ({cast_counts})")
    retained_counts_text = ", ".join(
        f"{root.rsplit('.', 1)[-1]}={retained_counts[root]}"
        for root in RETAINED_CAST_ROOTS)
    print(f"completion-root union patterns: {len(ids)} ({root_counts})")
    print(f"retained cast patterns outside union: {retained_counts_text}")
    print(f"physical graphs verified: {physical}")
    consistency_status = "skipped" if args.skip_legacy else (
        "skipped " + ",".join(consistency) if consistency else "ok")
    print(f"current-lowering consistency: {consistency_status}")
    if not args.skip_chain:
        unassigned_status = "; ".join(
            f"{name}={pattern}" for name, pattern in unassigned.items())
        completion_status = "; ".join(
            f"{name}={pattern}" for name, pattern in completion.items())
        print(f"unassigned assignment->lowering: {len(unassigned)} functions ok")
        print(f"unassigned candidates: {unassigned_status}")
        print("completion assignment->lowering: "
              f"{len(completion)} rows ok ({completion_hits} completion rows)")
        print(f"completion candidates: {completion_status}")


if __name__ == "__main__":
    main()
