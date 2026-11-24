# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent block-store domain, lane/address and physical-fragment check.

The checker derives the complete bd2/bd4 store signature domain from the
storage elements, legal lane counts and port rule, independent of the pattern
registration.  It then interprets every generated physical graph with a small
evaluator and compares the exact byte write set with the documented 32-byte
block mapping.  It perturbs the graph (block stride, part base, lane index,
contiguous-assumption, mask prefix) and requires each applicable mutation to be
detected.  Finally it batches every generated fragment through the real
``pto-test-opt`` verifier.

Run: ``%python check_vmipat_block_store.py pto-test-opt``.
"""


import argparse
import copy
import dataclasses
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from patterns import memory_deinterleaved  # noqa: E402
from type_expansion import (  # noqa: E402
    LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS,
    physical_type)
from vmipat_framework import AttrLiteral, N, Registry, Scalar, VReg, VRegSpec  # noqa: E402
from registration_test_support import REGISTERED_IDS

MASK_OPS = {"pto.pset_b8": 8, "pto.pset_b16": 16, "pto.pset_b32": 32}
ZERO_BYTE = 0


def _text(value):
    return value.text if isinstance(value, AttrLiteral) else str(value)


def _const(node):
    for name, value in node.attrs:
        if name == "value":
            return int(_text(value).split(":", 1)[0])
    raise ValueError("constant has no value attribute")


def _constant_type(node):
    for name, value in node.attrs:
        if name == "value":
            return _text(value).split(":", 1)[1].strip()
    raise ValueError("constant has no value attribute")


def _mask(text, lanes):
    if text == "PAT_ALL":
        return [True] * lanes
    if text in ("PAT_NONE", "PAT_ALLF"):
        return [False] * lanes
    if text.startswith("PAT_VL"):
        live = int(text.removeprefix("PAT_VL"))
        if not 0 <= live <= lanes:
            raise ValueError(f"predicate live {live} outside {lanes} lanes")
        return [index < live for index in range(lanes)]
    raise ValueError(f"unknown predicate pattern {text}")


def _wrap(value, bits):
    return value & ((1 << bits) - 1)


def _vreg_shape(type_name):
    """Return ``(lanes, element_bytes)`` for one physical vreg type."""
    match = re.fullmatch(r"!pto\.vreg<(\d+)x(.+)>", type_name)
    if not match:
        raise ValueError(f"not a physical vreg type: {type_name}")
    lanes = int(match.group(1))
    element = match.group(2)
    if element not in STORAGE_BITS:
        raise ValueError(f"unknown vreg element type: {element}")
    width = STORAGE_BITS[element] // 8
    if lanes * width * 8 != 2048:
        raise ValueError(f"vreg is not 2048 bits: {type_name}")
    return lanes, width


def _mask_shape(type_name):
    match = re.fullmatch(r"!pto\.mask<b(\d+)>", type_name)
    if not match:
        raise ValueError(f"not a physical mask type: {type_name}")
    bits = int(match.group(1))
    return bits, 2048 // bits


def _ptr_element_bytes(type_name):
    match = re.fullmatch(r"!pto\.ptr<([^,>]+),\s*[^>]+>", type_name)
    if not match or match.group(1) not in STORAGE_BITS:
        raise ValueError(f"oracle does not model pointer type {type_name}")
    return STORAGE_BITS[match.group(1)] // 8


def _lane_tokens(value, width):
    """Return one lane as a tuple of symbolic byte tokens.

    A token is an int that is unique for its physical carrier byte.  Tokens are
    deliberately wider than 8 bits conceptually: they are symbolic, not finite
    field values.  Only vbitcast/vzunpack move or zero-extend them here, so the
    original lane identity survives every byte re-interpretation.  Numeric
    lanes (addresses and masks) stay plain integers and are never confusable
    with a token tuple.
    """
    if isinstance(value, tuple):
        if len(value) != width:
            raise ValueError(f"lane width {len(value)} != {width}")
        return value
    if not isinstance(value, int):
        raise ValueError(f"unexpected lane value {value!r}")
    raw = _wrap(value, width * 8)
    return tuple((raw >> (8 * index)) & 0xFF for index in range(width))


def _int_lane(value):
    if not isinstance(value, int):
        raise ValueError("numeric operation received a symbolic data lane")
    return value


def _vbitcast(node, result_type, source):
    src_lanes, src_width = _vreg_shape(node.operands[0].type)
    dst_lanes, dst_width = _vreg_shape(result_type)
    if src_lanes == dst_lanes and src_width == dst_width:
        return source
    stream = []
    for lane in source:
        stream.extend(_lane_tokens(lane, src_width))
    if len(stream) != dst_lanes * dst_width:
        raise ValueError("vbitcast total bit width mismatch")
    return tuple(tuple(stream[index * dst_width:(index + 1) * dst_width])
                 for index in range(dst_lanes))


def _vzunpack(node, result_type, source, part):
    src_lanes, src_width = _vreg_shape(node.operands[0].type)
    dst_lanes, dst_width = _vreg_shape(result_type)
    if dst_width < src_width or src_lanes != 2 * dst_lanes:
        raise ValueError("vzunpack does not halve the lane count")
    if part not in (0, 1):
        raise ValueError(f"vzunpack part {part} is not a half selector")
    begin = part * dst_lanes
    widened = []
    for lane in source[begin:begin + dst_lanes]:
        tokens = _lane_tokens(lane, src_width)
        widened.append(tokens + (ZERO_BYTE,) * (dst_width - src_width))
    return tuple(widened)


def _punpack(node, result_type, source):
    src_lanes = len(source)
    dst_lanes = _mask_shape(result_type)[1]
    part = dict(node.attrs)["part"]
    if dst_lanes * 2 != src_lanes:
        raise ValueError("punpack oracle only models widening by one step")
    if part == "LOWER":
        return tuple(source[:dst_lanes])
    if part == "HIGHER":
        return tuple(source[dst_lanes:])
    raise ValueError(f"unknown punpack part {part}")


def _eval_node(node, values):
    args = [values[operand] for operand in node.operands]
    attrs = dict(node.attrs)
    if node.op == "pto.constant":
        return (_const(node),)
    if node.op == "pto.init_align":
        return (None,)
    if node.op == "pto.addi":
        return (_int_lane(args[0]) + _int_lane(args[1]),)
    if node.op == "pto.castptr":
        base, _ = args[0]
        return ((base, _ptr_element_bytes(node.results[0].type)),)
    if node.op == "pto.addptr":
        pointer, offset = args
        base, element_bytes = pointer
        return ((base + _int_lane(offset) * element_bytes, element_bytes),)
    if node.op == "pto.vci":
        _, element_bytes = _vreg_shape(node.results[0].type)
        bits = element_bytes * 8
        lanes = _vreg_shape(node.results[0].type)[0]
        base = _int_lane(args[0])
        if attrs.get("order") == "DESC":
            return (tuple(_wrap(base - index, bits) for index in range(lanes)),)
        return (tuple(_wrap(base + index, bits) for index in range(lanes)),)
    if node.op == "pto.vdup":
        lanes, element_bytes = _vreg_shape(node.results[0].type)
        value = _wrap(_int_lane(args[0]), element_bytes * 8)
        return (tuple(value for _ in range(lanes)),)
    if node.op in ("pto.vshrs", "pto.vshls"):
        lanes, element_bytes = _vreg_shape(node.results[0].type)
        bits = element_bytes * 8
        source, amount, _ = args
        amount = _int_lane(amount)
        if amount < 0 or amount >= bits:
            raise ValueError(f"shift amount {amount} outside 0..{bits - 1}")
        if node.op == "pto.vshrs":
            return (tuple(_wrap(_int_lane(value) >> amount, bits)
                          for value in source),)
        return (tuple(_wrap(_int_lane(value) << amount, bits)
                      for value in source),)
    if node.op == "pto.vand":
        lanes, element_bytes = _vreg_shape(node.results[0].type)
        bits = element_bytes * 8
        return (tuple(_wrap(_int_lane(left) & _int_lane(right), bits)
                      for left, right in zip(args[0], args[1])),)
    if node.op in ("pto.vadd", "pto.vadds", "pto.vsub"):
        lanes, element_bytes = _vreg_shape(node.results[0].type)
        bits = element_bytes * 8
        if node.op == "pto.vadds":
            left = args[0]
            right = tuple(_int_lane(args[1]) for _ in left)
        else:
            left, right = args[0], args[1]
        if node.op == "pto.vsub":
            return (tuple(_wrap(_int_lane(a) - _int_lane(b), bits)
                          for a, b in zip(left, right)),)
        return (tuple(_wrap(_int_lane(a) + _int_lane(b), bits)
                      for a, b in zip(left, right)),)
    if node.op == "pto.vselr":
        source, indices = args
        lanes = _vreg_shape(node.results[0].type)[0]
        if len(indices) != lanes:
            raise ValueError("vselr index lane count mismatch")
        selected = []
        for index in indices:
            index = _int_lane(index)
            if not 0 <= index < len(source):
                raise ValueError(f"vselr index {index} outside carrier")
            selected.append(source[index])
        return (tuple(selected),)
    if node.op == "pto.vsel":
        first, second, predicate = args
        lanes = _vreg_shape(node.results[0].type)[0]
        if len(predicate) != lanes:
            raise ValueError("vsel predicate lane count mismatch")
        return (tuple(a if take else b for a, b, take in
                      zip(first, second, predicate)),)
    if node.op == "pto.vcmps":
        source, scalar, gate = args
        lanes = _mask_shape(node.results[0].type)[1]
        if len(gate) != lanes:
            raise ValueError("vcmps gate lane count mismatch")
        scalar = _int_lane(scalar)
        compare = attrs.get("cmp_mode")
        if compare == "eq":
            result = tuple(_int_lane(value) == scalar for value in source)
        elif compare == "ne":
            result = tuple(_int_lane(value) != scalar for value in source)
        else:
            raise ValueError(f"oracle does not model compare {compare}")
        return (tuple(value and active for value, active in
                      zip(result, gate)),)
    if node.op in MASK_OPS:
        lanes = _mask_shape(node.results[0].type)[1]
        return (_mask(attrs["pattern"], lanes),)
    if node.op == "pto.pand":
        left, right, gate = args
        lanes = _mask_shape(node.results[0].type)[1]
        if not (len(left) == len(right) == len(gate) == lanes):
            raise ValueError("pand mask lane count mismatch")
        return (tuple(a and b and c for a, b, c in
                      zip(left, right, gate)),)
    if node.op == "pto.punpack":
        return (_punpack(node, node.results[0].type, args[0]),)
    if node.op == "pto.vbitcast":
        return (_vbitcast(node, node.results[0].type, args[0]),)
    if node.op == "pto.vzunpack":
        return (_vzunpack(node, node.results[0].type, args[0], _int_lane(args[1])),)
    raise ValueError(f"oracle does not model {node.op}")


def _execute(graph, inputs):
    values = dict(zip(graph.inputs, inputs))
    writes = {}
    for node in graph.nodes:
        if node.op == "pto.vsstb":
            value, destination, block_stride, repeat, mask = (
                values[operand] for operand in node.operands)
            if _int_lane(repeat) != 0:
                raise ValueError("block store uses a nonzero repeat stride")
            base, element_bytes = destination
            block_stride = _int_lane(block_stride)
            block_elems = 32 // element_bytes
            if len(mask) != len(value):
                raise ValueError("vsstb mask/value lane count mismatch")
            for lane, active in enumerate(mask):
                if not active:
                    continue
                block, within = divmod(lane, block_elems)
                address = (base + block_stride * block * 32 +
                           within * element_bytes)
                writes[address] = value[lane]
            continue
        if node.op == "pto.vstus":
            _, count_value, value, destination = (
                values[operand] for operand in node.operands)
            base, element_bytes = destination
            count_value = _int_lane(count_value)
            if not 0 <= count_value <= len(value):
                raise ValueError("vstus count outside source carrier")
            for lane in range(count_value):
                writes[base + lane * element_bytes] = value[lane]
            values[node.results[0]] = None
            values[node.results[1]] = (base + count_value * element_bytes,
                                       element_bytes)
            continue
        if node.op == "pto.vstas":
            continue
        if node.op == "pto.vscatter":
            value, destination, offsets, mask = (
                values[operand] for operand in node.operands)
            base, element_bytes = destination
            value_lanes, value_width = _vreg_shape(node.operands[0].type)
            if value_width != element_bytes:
                raise ValueError(
                    "vscatter value/destination element width mismatch")
            offset_bits = _vreg_shape(node.operands[2].type)[1] * 8
            if len(mask) != len(offsets):
                raise ValueError("vscatter mask/offset lane count mismatch")
            for lane, active in enumerate(mask):
                if not active:
                    continue
                offset = _wrap(_int_lane(offsets[lane]), offset_bits)
                address = base + offset * element_bytes
                if value_width == 1:
                    source_lane = 2 * lane
                    if source_lane >= value_lanes:
                        raise ValueError("b8 vscatter request outside value")
                else:
                    source_lane = lane
                    if source_lane >= value_lanes:
                        raise ValueError("vscatter request outside value")
                writes[address] = value[source_lane]
            continue
        for result, value in zip(node.results, _eval_node(node, values)):
            values[result] = value
    return writes


def layout_chunks(count, bits, factor):
    """Independent physical chunk expansion for a block-deinterleaved value."""
    lanes = 2048 // bits
    block = lanes // 8
    whole, remainder = divmod(count, block * factor)
    chunks = []
    for part in range(factor):
        live = whole * block + min(
            block, max(0, remainder - part * block))
        for chunk in range((live + lanes - 1) // lanes):
            chunks.append((part, chunk, min(lanes, live - chunk * lanes)))
    return chunks


def expected_writes(value_chunks, count, bits, factor, offset, masks):
    block = 2048 // bits // 8
    element_bytes = bits // 8
    writes = {}
    for chunk_index, (part, chunk, live) in enumerate(
            layout_chunks(count, bits, factor)):
        for lane in range(live):
            if masks is not None and not masks[chunk_index][lane]:
                continue
            t = chunk * 8 + lane // block
            r = lane % block
            logical = (t * factor + part) * block + r
            if logical >= count:
                raise AssertionError("oracle mapped a padding lane")
            writes[(offset + logical) * element_bytes] = \
                value_chunks[chunk_index][lane]
    return writes


def build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    graph = g.Graph(schemas, tuple(typ for group in groups for typ in group))
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    graph.finish(outputs, ())
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups


def runtime_inputs(rule, groups, bits, offset, masks):
    lanes = 2048 // bits
    width = bits // 8
    value_chunks = tuple(
        tuple(tuple(1 + (chunk * lanes + lane) * width + byte
                    for byte in range(width))
              for lane in range(lanes))
        for chunk in range(64))
    mask_chunks = tuple(
        tuple(bool(active) for active in mask)
        for mask in masks) if masks is not None else ()
    runtime = []
    value_index = 0
    mask_index = 0
    for spec, group in zip(rule.sources, groups):
        type_name = spec.type_name(rule.count)
        if type_name.startswith("!pto.vmi.vreg"):
            for _ in group:
                runtime.append(value_chunks[value_index])
                value_index += 1
        elif type_name.startswith("!pto.vmi.mask"):
            for _ in group:
                runtime.append(mask_chunks[mask_index])
                mask_index += 1
        elif type_name.startswith(("!pto.ptr", "identity_memref:")):
            runtime.append((0, bits // 8))
        elif type_name == "index":
            runtime.append(offset)
        else:
            raise ValueError(f"unsupported oracle port {spec}")
    return tuple(runtime), value_chunks


def _replace_node(graph, index, **changes):
    result = copy.copy(graph)
    nodes = list(graph.nodes)
    nodes[index] = dataclasses.replace(nodes[index], **changes)
    result.nodes = nodes
    return result


def mutate(graph, mutation, factor, bits):
    """Return one deliberate mapping bug, or None when not applicable."""
    lanes = 2048 // bits
    block = lanes // 8
    if mutation == "block_stride":
        for node in graph.nodes:
            if node.op != "pto.vsstb":
                continue
            stride = node.operands[2]
            constant = next(
                other for other in graph.nodes
                if stride in other.results and other.op == "pto.constant")
            new_value = _const(constant) + 1
            return _replace_node(
                graph, graph.nodes.index(constant),
                attrs=tuple((key, AttrLiteral(f"{new_value} : i16"))
                            if key == "value" else (key, value)
                            for key, value in constant.attrs))
        return None
    if mutation == "scatter_base":
        if not any(node.op == "pto.vscatter" for node in graph.nodes):
            return None
        for node in graph.nodes:
            if node.op != "pto.vadds":
                continue
            scalar = node.operands[1]
            constant = next(
                other for other in graph.nodes
                if scalar in other.results and other.op == "pto.constant")
            new_value = _const(constant) + 1
            type_name = _constant_type(constant)
            return _replace_node(
                graph, graph.nodes.index(constant),
                attrs=tuple((key, AttrLiteral(f"{new_value} : {type_name}"))
                            if key == "value" else (key, value)
                            for key, value in constant.attrs))
        return None
    if mutation == "part_base":
        for index, node in enumerate(graph.nodes):
            if (node.op == "pto.addi" and
                    node.operands[1].name.startswith("%v")):
                constant = next(
                    other for other in graph.nodes
                    if node.operands[1] in other.results and
                    other.op == "pto.constant")
                new_value = _const(constant) + block
                return _replace_node(
                    graph, graph.nodes.index(constant),
                    attrs=tuple((key, AttrLiteral(f"{new_value} : index"))
                                if key == "value" else (key, value)
                                for key, value in constant.attrs))
        return None
    if mutation == "lane_index":
        for index, node in enumerate(graph.nodes):
            if node.op == "pto.vshls":
                constant = next(
                    other for other in graph.nodes
                    if node.operands[1] in other.results and
                    other.op == "pto.constant")
                new_value = _const(constant) + 1
                return _replace_node(
                    graph, graph.nodes.index(constant),
                    attrs=tuple((key, AttrLiteral(f"{new_value} : i16"))
                                if key == "value" else (key, value)
                                for key, value in constant.attrs))
        return None
    if mutation == "contiguous":
        iota = next((node for node in graph.nodes if node.op == "pto.vci"),
                    None)
        if iota is None:
            return None
        result = graph
        changed = False
        for index, node in enumerate(graph.nodes):
            if node.op == "pto.vselr":
                operands = list(node.operands)
                operands[1] = iota.results[0]
                result = _replace_node(result, index,
                                       operands=tuple(operands))
                changed = True
        return result if changed else None
    if mutation == "mask_prefix":
        for index, node in enumerate(graph.nodes):
            if node.op in MASK_OPS and \
                    dict(node.attrs)["pattern"].startswith("PAT_VL"):
                return _replace_node(
                    graph, index,
                    attrs=tuple((key, "PAT_ALL") if key == "pattern"
                                else (key, value)
                                for key, value in node.attrs))
        return None
    raise ValueError(f"unknown mutation {mutation}")


def mutation_applicable(count, bits, factor, mutation, masks):
    """Whether the mutation must change the semantic write set for this shape."""
    lanes = 2048 // bits
    block = lanes // 8
    chunks = layout_chunks(count, bits, factor)
    if mutation == "block_stride":
        return any(chunk * 8 + lane // block > 0
                   for _, chunk, live in chunks for lane in range(live))
    if mutation == "part_base":
        return any(part > 0
                   for part, _, live in chunks for _ in range(live))
    if mutation == "lane_index":
        return count > block * factor
    if mutation == "contiguous":
        output_chunks = (count + lanes - 1) // lanes
        for output in range(output_chunks):
            live = min(lanes, count - output * lanes)
            for lane in range(live):
                t = output * 8 // factor + lane // (block * factor)
                source_lane = (t % 8) * block + lane % block
                if source_lane != lane:
                    return True
        return False
    if mutation == "scatter_base":
        return count > 0
    if mutation == "mask_prefix":
        if masks is None:
            return False
        chunk_index = 0
        for _, _, live in chunks:
            if live < lanes and any(masks[chunk_index][live:]):
                return True
            chunk_index += 1
        return False
    return False


def _check_one(rule, graph, groups, bits, factor, masks, label, failures):
    streaming = "stream" in rule.pattern or "scatter" in rule.pattern
    offset = 3 if streaming else 2048 // bits // 8
    runtime, value_chunks = runtime_inputs(rule, groups, bits, offset, masks)
    actual = _execute(graph, runtime)
    wanted = expected_writes(value_chunks, rule.count, bits, factor, offset,
                             masks)
    if actual != wanted:
        failures.append(f"{rule.pattern}[{label}]: write set mismatch")
        return 0
    mutations = ("block_stride", "part_base", "lane_index", "contiguous")
    if rule.op == "pto.vmi.masked_store":
        mutations += ("mask_prefix",)
    if any(node.op == "pto.vscatter" for node in graph.nodes):
        mutations += ("scatter_base",)
    applied = 0
    for mutation in mutations:
        if not mutation_applicable(rule.count, bits, factor, mutation, masks):
            continue
        mutated = mutate(graph, mutation, factor, bits)
        if mutated is None:
            continue
        applied += 1
        if _execute(mutated, runtime) == wanted:
            failures.append(
                f"{rule.pattern}[{label}]: {mutation} mutation not detected")
    return applied


def _check_graph(rule, graph, bits, factor, failures):
    lanes = 2048 // bits
    groups = g.physical_source_groups(rule)
    applied = 0
    if rule.op == "pto.vmi.masked_store":
        all_masks = tuple(tuple(True for _ in range(lanes))
                          for _ in range(len(groups[-1])))
        sparse_masks = tuple(
            tuple(lane % 2 == 0 for lane in range(lanes))
            for _ in groups[-1])
        applied += _check_one(rule, graph, groups, bits, factor, all_masks,
                              "all", failures)
        applied += _check_one(rule, graph, groups, bits, factor, sparse_masks,
                              "sparse", failures)
    else:
        applied += _check_one(rule, graph, groups, bits, factor, None, "plain",
                              failures)
    return applied


def _signature(rule):
    layout = rule.sources[0].layout
    factor = int(layout.split("=", 1)[1])
    memref = rule.sources[1].type_name(rule.count).startswith(
        "identity_memref:")
    if rule.op == "pto.vmi.masked_store":
        recipe = "masked"
    elif "stream" in rule.pattern:
        recipe = "stream"
    else:
        recipe = "aligned"
    return (rule.op, rule.count, rule.sources[0].element, factor, memref,
            recipe)


def _expected_domain():
    domain = set()
    for element in STORAGE_BITS:
        for factor in (2, 4):
            for count in LEGAL_ELEMENT_COUNTS:
                for memref in (False, True):
                    if memref and element in MEMREF_INCOMPATIBLE_ELEMENTS:
                        continue
                    for recipe in ("aligned", "stream"):
                        domain.add(("pto.vmi.store", count, element, factor,
                                    memref, recipe))
                    domain.add(("pto.vmi.masked_store", count, element, factor,
                                memref, "masked"))
    return domain


def _verify_fragments(tool, fragments):
    with tempfile.TemporaryDirectory(prefix="vmipat-block-store-") as tmp:
        module = Path(tmp) / "fragments.mlir"
        module.write_text("module {\n" + "\n".join(fragments) + "}\n",
                          encoding="utf-8")
        result = subprocess.run([tool, str(module), "-verify-each"],
                                capture_output=True, text=True, timeout=1800,
                                check=False)
    if result.returncode:
        raise ValueError(result.stderr[:8000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool")
    args = parser.parse_args()
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError(f"{args.tool} is missing")
    schemas = g.load_schemas(Path(tool).resolve().parents[2] /
                             "vmipat/PTOOps.json")
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = g.ODSOps(lambda: g.active_graph.get(), schemas)
    memory_deinterleaved.register(registry.pattern, VReg, Scalar, N, pto,
                                  physical_type)
    block = tuple(
        rule for rule in registry.rules
        if rule.op in ("pto.vmi.store", "pto.vmi.masked_store") and
        isinstance(rule.sources[0], VRegSpec) and
        rule.sources[0].layout.startswith("block_deinterleaved"))
    domain = {_signature(rule) for rule in block}
    expected = _expected_domain()
    if domain != expected:
        raise ValueError(
            f"block store domain mismatch: missing={len(expected - domain)} "
            f"extra={len(domain - expected)}")
    ids = frozenset(rule.pattern for rule in block)
    if not ids <= REGISTERED_IDS:
        raise ValueError("block store IDs are outside the default gate")
    if not ids <= REGISTERED_IDS:
        raise ValueError("block store IDs are outside the relation gate")
    failures = []
    fragments = []
    mutations = 0
    for rule in block:
        layout = rule.sources[0].layout
        bits = g.STORAGE_BITS[rule.sources[0].element]
        factor = int(layout.split("=", 1)[1])
        graph, _ = build_graph(rule, schemas)
        if rule.pattern.startswith("memory_block_stream_store_"):
            costs = graph.cost()
            if costs["semantic"] != 0 or costs["interleave"] == 0:
                raise ValueError("block permutation must carry layout conversion cost")
        fragments.append(graph.mlir_function(rule.pattern))
        mutations += _check_graph(rule, graph, bits, factor, failures)
    if failures:
        for failure in failures[:20]:
            print("  FAIL", failure)
        raise ValueError(f"block store oracle failures={len(failures)}")
    _verify_fragments(tool, fragments)
    print(f"BLOCK_STORE rules={len(block)} domain=pass gate=pass "
          f"oracle=pass mutations={mutations} physical=pass")


if __name__ == "__main__":
    main()
