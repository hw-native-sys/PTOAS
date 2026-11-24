# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent block-load domain, lane/address and read-footprint check.

The checker derives the complete bd2/bd4 load and masked-load signature
domain from the storage elements, legal lane counts and port rule, independent
of the pattern registration.  It then interprets every generated physical
graph with a small evaluator and compares

* every valid output lane with the documented 32-byte block mapping,
* the exact byte read set with an independently computed physical footprint,
* the declared ``ReadEnvelope`` with that footprint,
* the cost roles (layout work, predicate setup, memory reads), and
* every masked passthrough lane.

It perturbs the graph (block stride, chunk base, lane select, contiguous
assumption, packet select, mask prefix, passthrough order) and requires each
applicable mutation to be detected.  Finally it batches every generated
fragment through the real ``pto-test-opt`` verifier.

Run: ``%python check_vmipat_block_load.py pto-test-opt``.
"""

import argparse
import copy
import dataclasses
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/vmipat-gen"))

import vmipat_gen as g  # noqa: E402
from vmipat_framework import AttrLiteral
from patterns import memory_deinterleaved  # noqa: E402
from type_expansion import (  # noqa: E402
    LEGAL_ELEMENT_COUNTS, MEMREF_INCOMPATIBLE_ELEMENTS, STORAGE_BITS,
    physical_type)
from vmipat_framework import (  # noqa: E402
    IdentityMemRefSpec, N, Registry, Scalar, VReg, VRegSpec)
from registration_test_support import REGISTERED_IDS

MASK_OPS = {"pto.pset_b8": 8, "pto.pset_b16": 16, "pto.pset_b32": 32}
LEGAL_PREDICATE_LABELS = frozenset(
    ("PAT_ALL", "PAT_ALLF", "PAT_NONE") +
    tuple(f"PAT_VL{live}" for live in (1, 2, 4, 8, 16, 32, 64, 128, 256)))
SENTINEL = -10_000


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
        return [index < live for index in range(lanes)]
    raise ValueError(f"unknown predicate pattern {text}")


def _wrap(value, bits):
    return value & ((1 << bits) - 1)


def _align_down(value, alignment):
    return value // alignment * alignment


def _align_up(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def _value_at(byte_address, offset, element_bytes, count):
    delta = byte_address - offset * element_bytes
    if delta % element_bytes:
        return SENTINEL
    logical = delta // element_bytes
    if logical < 0 or logical >= count:
        return SENTINEL
    return logical + 1


def _eval_node(node, values, lanes, bits, offset, element_bytes, count):
    args = [values[operand] for operand in node.operands]
    attrs = dict(node.attrs)
    if node.op == "pto.constant":
        return (_const(node),)
    if node.op == "pto.init_align":
        return (None,)
    if node.op == "pto.addi":
        return (args[0] + args[1],)
    if node.op == "pto.addptr":
        pointer, index = args
        base, width = pointer
        return ((base + index * width, width),)
    if node.op == "pto.vci":
        base = args[0]
        if attrs.get("order") == "DESC":
            return (tuple(_wrap(base - index, bits) for index in range(lanes)),)
        return (tuple(_wrap(base + index, bits) for index in range(lanes)),)
    if node.op == "pto.vdup":
        return (tuple(args[0] for _ in range(lanes)),)
    if node.op in ("pto.vshrs", "pto.vshls"):
        source, amount, _ = args
        if node.op == "pto.vshrs":
            return (tuple(_wrap(value >> amount, bits) for value in source),)
        return (tuple(_wrap(value << amount, bits) for value in source),)
    if node.op == "pto.vand":
        return (tuple(_wrap(left & right, bits)
                      for left, right in zip(args[0], args[1])),)
    if node.op in ("pto.vadd", "pto.vadds"):
        if node.op == "pto.vadds":
            return (tuple(_wrap(value + args[1], bits) for value in args[0]),)
        return (tuple(_wrap(left + right, bits)
                      for left, right in zip(args[0], args[1])),)
    if node.op == "pto.vselr":
        source, indices = args
        return (tuple(source[index] for index in indices),)
    if node.op == "pto.vsel":
        first, second, predicate = args
        return (tuple(left if take else right
                      for left, right, take in
                      zip(first, second, predicate)),)
    if node.op == "pto.vcmps":
        source, scalar, _ = args
        if attrs["cmp_mode"] != "eq":
            raise ValueError("oracle only models equality compares")
        return (tuple(value == scalar for value in source),)
    if node.op in MASK_OPS:
        return (_mask(attrs["pattern"], lanes),)
    if node.op == "pto.pand":
        return (tuple(left and right
                      for left, right in zip(args[0], args[1])),)
    if node.op == "pto.vbitcast":
        return (args[0],)
    del offset, element_bytes, count
    raise ValueError(f"oracle does not model {node.op}")


def _execute(graph, inputs, bits, offset, count):
    values = dict(zip(graph.inputs, inputs))
    lanes = 2048 // bits
    element_bytes = bits // 8
    reads = set()
    returned = set()
    for node in graph.nodes:
        if node.op == "pto.vsldb":
            source, stride, repeat, mask = (values[operand]
                                           for operand in node.operands)
            if repeat != 0:
                raise ValueError("block load uses a nonzero repeat stride")
            base, width = source
            block_elems = 256 // bits
            loaded = []
            for lane, active in enumerate(mask):
                if not active:
                    loaded.append(SENTINEL)
                    continue
                block, within = divmod(lane, block_elems)
                block_base = base + stride * block * 32
                address = block_base + within * width
                reads.update(range(block_base, block_base + 32))
                returned.update(range(address, address + width))
                loaded.append(_value_at(address, offset, element_bytes, count))
            values[node.results[0]] = tuple(loaded)
            continue
        if node.op == "pto.vldas":
            values[node.results[0]] = values[node.operands[0]]
            continue
        if node.op == "pto.vldus":
            source, _state, increment = (values[operand]
                                         for operand in node.operands)
            base, width = source
            loaded = tuple(_value_at(base + lane * width, offset,
                                     element_bytes, count)
                           for lane in range(lanes))
            # ``vldas`` primes the aligned block containing ``base``; the
            # 256-byte returned vector therefore touches the final partial
            # aligned block as well, not only the first 256 bytes.
            start = _align_down(base, 32)
            end = _align_up(base + lanes * width, 32)
            reads.update(range(start, end))
            for lane in range(lanes):
                returned.update(range(base + lane * width,
                                      base + (lane + 1) * width))
            updated = (base + increment * width, width)
            values[node.results[0]] = loaded
            values[node.results[1]] = updated
            values[node.results[2]] = updated
            continue
        for result, value in zip(
                node.results,
                _eval_node(node, values, lanes, bits, offset, element_bytes,
                           count)):
            values[result] = value
    return tuple(values[output] for output in graph.outputs), reads, returned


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


def logical_of(part, chunk, lane, bits, factor):
    block = 2048 // bits // 8
    return ((chunk * 8 + lane // block) * factor + part) * block + lane % block


def expected_blocks(count, bits, factor, offset, masks):
    """Exact 32-byte blocks a vsldb recurrence may read."""
    lanes = 2048 // bits
    block = lanes // 8
    element_bytes = bits // 8
    blocks = set()
    for chunk_index, (part, chunk, live) in enumerate(
            layout_chunks(count, bits, factor)):
        for lane in range(live):
            if masks is not None and not masks[chunk_index][lane]:
                continue
            base = (offset + part * block + chunk * factor * lanes +
                    (lane // block) * factor * block)
            start = base * element_bytes
            blocks.update(range(start, start + 32))
    return blocks


def expected_stream(count, bits, offset):
    """Exact union of the aligned blocks touched by the vldus stream.

    Each call returns a 256-byte vector starting at an unaligned base.  The
    aligned read must cover the block containing the base and the final
    partial block containing ``base + 256``; consecutive calls advance by
    256 bytes, so the union is one interval from the first aligned block to
    the aligned end of the last returned vector.
    """
    lanes = 2048 // bits
    element_bytes = bits // 8
    packets = (count + lanes - 1) // lanes
    start = _align_down(offset * element_bytes, 32)
    end = _align_up(offset * element_bytes + packets * 256, 32)
    return set(range(start, end))


def declared_stream_envelope(count, bits, offset):
    """Bytes covered by the C++ proveReadEnvelope formula for the stream."""
    lanes = 2048 // bits
    element_bytes = bits // 8
    packets = (count + lanes - 1) // lanes
    offset_bytes = offset * element_bytes
    remainder = offset_bytes % 32
    footprint = _align_up(packets * 256 + remainder, 32)
    begin = offset_bytes - remainder
    return set(range(begin, begin + footprint))


def build_graph(rule, schemas):
    groups = g.physical_source_groups(rule)
    graph = g.Graph(schemas, tuple(typ for group in groups for typ in group))
    token = g.active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        g.active_graph.reset(token)
    results = tuple(part for spec in rule.results
                    for part in g.physical_part_types(spec, rule.count))
    graph.finish(outputs, results)
    g.validate_root(rule, schemas, graph)
    graph.cost()
    return graph, groups


def runtime_inputs(rule, groups, bits, offset, masks):
    lanes = 2048 // bits
    chunk_count = len(layout_chunks(
        rule.count, bits, int(rule.results[0].layout.split("=", 1)[1])))
    passthru = tuple(
        tuple(10_000 + index * lanes + lane for lane in range(lanes))
        for index in range(chunk_count))
    mask_chunks = tuple(tuple(bool(active) for active in mask)
                        for mask in masks) if masks is not None else ()
    runtime = []
    value_index = 0
    mask_index = 0
    for spec, group in zip(rule.sources, groups):
        type_name = spec.type_name(rule.count)
        if type_name.startswith("!pto.vmi.vreg"):
            for _ in group:
                runtime.append(passthru[value_index])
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
    return tuple(runtime), passthru


def _check_predicate_labels(graph):
    for node in graph.nodes:
        if node.op in MASK_OPS:
            label = dict(node.attrs)["pattern"]
            if label not in LEGAL_PREDICATE_LABELS:
                raise ValueError(
                    f"{node.op} uses a predicate label outside the physical "
                    f"PAT_VL domain: {label}")


def _expected_envelope(rule, bits):
    logical = rule.count * bits // 8
    if "stream" in rule.pattern:
        lanes = 2048 // bits
        packets = (rule.count + lanes - 1) // lanes
        return f"read_envelope:{packets * 256}:{logical}:32"
    return f"read_envelope:{(logical + 31) // 32 * 32}:{logical}:0"


def _check_one(rule, graph, groups, bits, factor, masks, label, failures):
    offset = 3 if "stream" in rule.pattern else 2048 // bits // 8
    runtime, passthru = runtime_inputs(rule, groups, bits, offset, masks)
    actual, reads, returned = _execute(graph, runtime, bits, offset,
                                       rule.count)
    chunks = layout_chunks(rule.count, bits, factor)
    if len(actual) != len(chunks):
        failures.append(f"{rule.pattern}[{label}]: output arity mismatch")
        return 0
    for chunk_index, (part, chunk, live) in enumerate(chunks):
        for lane in range(live):
            logical = logical_of(part, chunk, lane, bits, factor)
            if logical >= rule.count:
                failures.append(f"{rule.pattern}[{label}]: padding lane mapped")
                return 0
            if masks is not None and not masks[chunk_index][lane]:
                wanted = passthru[chunk_index][lane]
            else:
                wanted = logical + 1
            if actual[chunk_index][lane] != wanted:
                failures.append(
                    f"{rule.pattern}[{label}]: part={part} chunk={chunk} "
                    f"lane={lane} value {actual[chunk_index][lane]} != {wanted}")
                return 0
    stream = "stream" in rule.pattern
    wanted_reads = (expected_stream(rule.count, bits, offset)
                    if stream else
                    expected_blocks(rule.count, bits, factor, offset, masks))
    if reads != wanted_reads:
        missing = sorted(wanted_reads - reads)[:8]
        extra = sorted(reads - wanted_reads)[:8]
        failures.append(
            f"{rule.pattern}[{label}]: read footprint differs, "
            f"missing={missing} extra={extra}")
        return 0
    if stream:
        if not returned <= reads:
            failures.append(
                f"{rule.pattern}[{label}]: returned bytes outside read set")
            return 0
        if wanted_reads != declared_stream_envelope(
                rule.count, bits, offset):
            failures.append(
                f"{rule.pattern}[{label}]: declared envelope differs from aligned read set")
            return 0
    envelopes = [value for key, value in rule.operand_conditions
                 if key == "source,offset" and
                 value.startswith("read_envelope:")]
    if envelopes != [_expected_envelope(rule, bits)]:
        failures.append(f"{rule.pattern}[{label}]: read envelope changed")
        return 0
    costs = graph.cost()
    lanes = 2048 // bits
    if "stream" in rule.pattern:
        if costs["memoryRead"] != (rule.count + lanes - 1) // lanes:
            failures.append(f"{rule.pattern}: stream read cost mismatch")
        if costs["interleave"] == 0:
            failures.append(f"{rule.pattern}: layout work is not costed")
        if masks is not None and costs["semantic"] != len(chunks):
            failures.append(f"{rule.pattern}: passthrough select is not costed")
        if masks is None and costs["semantic"] != 0:
            failures.append(f"{rule.pattern}: plain load has semantic work")
    else:
        if costs["memoryRead"] != len(chunks):
            failures.append(f"{rule.pattern}: aligned read cost mismatch")
        if costs["interleave"] != 0:
            failures.append(f"{rule.pattern}: aligned load has layout work")
        if masks is not None and costs["semantic"] != len(chunks):
            failures.append(f"{rule.pattern}: passthrough select is not costed")
        if masks is None and costs["semantic"] != 0:
            failures.append(f"{rule.pattern}: plain load has semantic work")
    mutations = ("block_stride", "part_base", "lane_index", "contiguous",
                 "packet_shift")
    if masks is not None:
        mutations += ("mask_prefix", "passthru_swap")
    applied = 0
    if stream:
        # Negative control for the final partial aligned block: dropping the
        # last 32-byte block from the expected set must lose a returned byte.
        applied += 1
        last = max(wanted_reads)
        truncated = wanted_reads - set(range(last - 31, last + 1))
        if returned <= truncated:
            failures.append(
                f"{rule.pattern}[{label}]: tail-block mutation not detected")
    baseline = (actual, reads)
    for mutation in mutations:
        if not mutation_applicable(rule, factor, bits, mutation, masks):
            continue
        mutated = mutate(graph, mutation, factor, bits)
        if mutated is None:
            continue
        applied += 1
        try:
            changed = _execute(mutated, runtime, bits, offset, rule.count)
        except (IndexError, ValueError):
            continue
        if changed == baseline:
            failures.append(
                f"{rule.pattern}[{label}]: {mutation} mutation not detected")
    return applied


def _replace_node(graph, index, **changes):
    result = copy.copy(graph)
    nodes = list(graph.nodes)
    nodes[index] = dataclasses.replace(nodes[index], **changes)
    result.nodes = nodes
    return result


def _constant_node(graph, value):
    for node in graph.nodes:
        if node.op == "pto.constant" and _const(node) == value:
            return node
    return None


def _rewrite_constant(graph, node, value):
    index = graph.nodes.index(node)
    return _replace_node(
        graph, index,
        attrs=tuple((key, AttrLiteral(f"{value} : {_constant_type(node)}"))
                    if key == "value" else (key, item)
                    for key, item in node.attrs))


def mutate(graph, mutation, factor, bits):
    """Return one deliberate mapping bug, or None when not applicable."""
    lanes = 2048 // bits
    block = lanes // 8
    del factor
    if mutation == "block_stride":
        for node in graph.nodes:
            if node.op == "pto.vsldb":
                stride_node = next(
                    other for other in graph.nodes
                    if node.operands[1] in other.results and
                    other.op == "pto.constant")
                return _rewrite_constant(
                    graph, stride_node, _const(stride_node) + 1)
        return None
    if mutation == "part_base":
        for node in graph.nodes:
            if node.op != "pto.vsldb":
                continue
            base = next(other for other in graph.nodes
                        if node.operands[0] in other.results)
            if base.op != "pto.addptr":
                continue
            offset_value = base.operands[1]
            addi = next((other for other in graph.nodes
                         if offset_value in other.results and
                         other.op == "pto.addi"), None)
            if addi is None:
                continue
            constant = next(other for other in graph.nodes
                            if addi.operands[1] in other.results and
                            other.op == "pto.constant")
            return _rewrite_constant(graph, constant,
                                     _const(constant) + block)
        return None
    if mutation == "lane_index":
        iota = next((node for node in graph.nodes
                     if node.op == "pto.vci"), None)
        if iota is None:
            return None
        for node in graph.nodes:
            if node.op != "pto.vshls" or not node.operands:
                continue
            source = next((other for other in graph.nodes
                           if node.operands[0] in other.results), None)
            if source is None or source.op != "pto.vand":
                continue
            constant = next(other for other in graph.nodes
                            if node.operands[1] in other.results and
                            other.op == "pto.constant")
            return _rewrite_constant(graph, constant,
                                     _const(constant) + 1)
        return None
    if mutation == "contiguous":
        iota = next((node for node in graph.nodes
                     if node.op == "pto.vci"), None)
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
    if mutation == "packet_shift":
        for node in graph.nodes:
            if node.op != "pto.vshrs" or len(node.operands) != 3:
                continue
            source = next((other for other in graph.nodes
                           if node.operands[0] in other.results), None)
            if source is None or source.op != "pto.vadds":
                continue
            constant = next(other for other in graph.nodes
                            if node.operands[1] in other.results and
                            other.op == "pto.constant")
            return _rewrite_constant(graph, constant,
                                     _const(constant) + 1)
        return None
    if mutation == "mask_prefix":
        for index, node in enumerate(graph.nodes):
            if node.op in MASK_OPS and dict(node.attrs)["pattern"].startswith(
                    "PAT_VL"):
                return _replace_node(
                    graph, index,
                    attrs=tuple((key, "PAT_ALL") if key == "pattern"
                                else (key, item)
                                for key, item in node.attrs))
        return None
    if mutation == "passthru_swap":
        for index, node in enumerate(graph.nodes):
            if node.op == "pto.vsel" and node.role == "semantic":
                operands = list(node.operands)
                operands[0], operands[1] = operands[1], operands[0]
                return _replace_node(graph, index,
                                     operands=tuple(operands))
        return None
    raise ValueError(f"unknown mutation {mutation}")


def mutation_applicable(rule, factor, bits, mutation, masks):
    lanes = 2048 // bits
    block = lanes // 8
    chunks = layout_chunks(rule.count, bits, factor)
    stream = "stream" in rule.pattern
    masked = masks is not None
    if mutation == "block_stride":
        return (not stream and any(chunk * 8 + lane // block > 0
                                   for _, chunk, live in chunks
                                   for lane in range(live)))
    if mutation == "part_base":
        return (not stream and any(part > 0 or chunk > 0
                                   for part, chunk, _ in chunks))
    if mutation == "lane_index":
        return stream and rule.count > block * factor
    if mutation == "contiguous":
        if not stream:
            return False
        for part, chunk, live in chunks:
            for lane in range(live):
                if logical_of(part, chunk, lane, bits, factor) != \
                        (offset_lane(rule, chunk, lane, lanes)):
                    return True
        return False
    if mutation == "packet_shift":
        return stream and (rule.count + lanes - 1) // lanes > 1
    if mutation == "mask_prefix":
        if not masked:
            return False
        for chunk_index, (_, _, live) in enumerate(chunks):
            if live < lanes and any(masks[chunk_index][live:]):
                return True
        return False
    if mutation == "passthru_swap":
        return masked
    return False


def offset_lane(rule, chunk, lane, lanes):
    del rule
    return chunk * lanes + lane


def _check_graph(rule, graph, bits, factor, failures):
    lanes = 2048 // bits
    groups = g.physical_source_groups(rule)
    applied = 0
    if rule.op == "pto.vmi.masked_load":
        chunk_count = len(layout_chunks(rule.count, bits, factor))
        all_masks = tuple(tuple(True for _ in range(lanes))
                          for _ in range(chunk_count))
        sparse_masks = tuple(
            tuple(lane % 2 == 0 for lane in range(lanes))
            for _ in range(chunk_count))
        no_masks = tuple(tuple(False for _ in range(lanes))
                         for _ in range(chunk_count))
        applied += _check_one(rule, graph, groups, bits, factor, all_masks,
                              "all", failures)
        applied += _check_one(rule, graph, groups, bits, factor, sparse_masks,
                              "sparse", failures)
        applied += _check_one(rule, graph, groups, bits, factor, no_masks,
                              "none", failures)
    else:
        applied += _check_one(rule, graph, groups, bits, factor, None,
                              "plain", failures)
    return applied


def _signature(rule):
    layout = rule.results[0].layout
    factor = int(layout.split("=", 1)[1])
    memref = isinstance(rule.sources[0], IdentityMemRefSpec)
    if rule.op == "pto.vmi.masked_load":
        recipe = ("masked_stream" if "stream" in rule.pattern else "masked")
    else:
        recipe = "stream" if "stream" in rule.pattern else "aligned"
    return (rule.op, rule.count, rule.results[0].element, factor, memref,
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
                        domain.add(("pto.vmi.load", count, element, factor,
                                    memref, recipe))
                    for recipe in ("masked", "masked_stream"):
                        domain.add(("pto.vmi.masked_load", count, element,
                                    factor, memref, recipe))
    return domain


def _verify_fragments(tool, fragments):
    with tempfile.TemporaryDirectory(prefix="vmipat-block-load-") as tmp:
        module = Path(tmp) / "fragments.mlir"
        module.write_text("module {\n" + "\n".join(fragments) + "}\n",
                          encoding="utf-8")
        result = subprocess.run([tool, str(module), "-verify-each"],
                                capture_output=True, text=True, timeout=3600,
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
        if rule.op in ("pto.vmi.load", "pto.vmi.masked_load") and
        isinstance(rule.results[0], VRegSpec) and
        rule.results[0].layout.startswith("block_deinterleaved"))
    domain = {_signature(rule) for rule in block}
    expected = _expected_domain()
    if domain != expected:
        raise ValueError(
            f"block load domain mismatch: missing={len(expected - domain)} "
            f"extra={len(domain - expected)}")
    ids = frozenset(rule.pattern for rule in block)
    if not ids <= REGISTERED_IDS:
        raise ValueError("block load IDs are outside the default gate")
    if not ids <= REGISTERED_IDS:
        raise ValueError("block load IDs are outside the relation gate")
    failures = []
    fragments = []
    mutations = 0
    for rule in block:
        layout = rule.results[0].layout
        bits = STORAGE_BITS[rule.results[0].element]
        factor = int(layout.split("=", 1)[1])
        graph, _ = build_graph(rule, schemas)
        _check_predicate_labels(graph)
        fragments.append(graph.mlir_function(rule.pattern))
        mutations += _check_graph(rule, graph, bits, factor, failures)
    if failures:
        for failure in failures[:20]:
            print("  FAIL", failure)
        raise ValueError(f"block load oracle failures={len(failures)}")
    _verify_fragments(tool, fragments)
    print(f"BLOCK_LOAD rules={len(block)} domain=pass gate=pass "
          f"oracle=pass mutations={mutations} physical=pass")


if __name__ == "__main__":
    main()
