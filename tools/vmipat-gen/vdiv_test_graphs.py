# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Portable graph construction and canonical-tool checks for the division helpers.

The schemas come from the build selected through ``VMIPAT_TEST_ODS_JSON`` or
from ``PTO_TEST_OPT``.  No machine-specific build path is embedded here.  The
tests are skipped when neither source is available, and the lit driver always
provides a real schema and a real ``pto-test-opt`` path.

The normalized dataflow digests are the independent upstream-source comparison
recorded by the review task.  They pin operation order, SSA edges, literal
values, and view targets; they do not encode a handwritten cost table.
"""

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from vmipat_framework import Graph, ODSOps, load_schemas

from patterns.vdiv_common import all_active_mask
from patterns.vdiv_compensated import compensated_divide
from patterns.vdiv_ieee754 import div_vf32_ieee754
from patterns.vdiv_parts import (
    compensated_divide_parts,
    ieee754_divide_parts,
    intrinsic_divide,
)
from vdiv_test_model import float_to_bits, interpret


ODS_ENV = "VMIPAT_TEST_ODS_JSON"
TOOL_ENV = "PTO_TEST_OPT"
UPSTREAM_REVISION = "fa1b37a7b7591aed760443a775f99385ad09ac40"
VECTOR_TYPE = "!pto.vreg<64xf32>"
MASK_TYPE = "!pto.mask<b32>"
LANES = 64

ALGORITHMS = ("compensated", "ieee754_0ulp", "ieee754_1ulp")

# Product SoftOps reference algorithm-instruction totals for one masked
# 64-lane part.  The role split is asserted separately; these totals must not
# change when predicate operations move from the semantic role to
# predicateSetup.
REFERENCE_TOTALS = {
    "compensated": 32,
    "ieee754_0ulp": 142,
    "ieee754_1ulp": 96,
}

# Number of pto.por/pto.pand/pto.pnot nodes in one physical part.
PREDICATE_OPERATIONS = {
    "compensated": 5,
    "ieee754_0ulp": 23,
    "ieee754_1ulp": 12,
}

# sha256(repr(normalize_graph(graph))) for one masked 64-lane part.  The
# compensated digest pins the tie-even graph transcribed from the current
# product ``lib/SoftOps/div_vector.py``; the zero-ULP IEEE-754 graph inherits
# that helper at its final correction step, so its digest is recomputed too.
# The one-ULP IEEE-754 digest remains the pinned upstream trace recorded by the
# review task.  The permanent suite recomputes the graph side independently.
DATAFLOW_DIGESTS = {
    "compensated": "4e4ca50febc47f3e9b0e47716bf59585482216ad66cf5f84a82dfad5bcb9f15d",
    "ieee754_0ulp": "ebc9a68aff3a6c1353870a0da17809ea34ca4027b6d91a2f7fe4dde37e96352d",
    "ieee754_1ulp": "adfbb7c097eccafaf46ccf1bb01a0a1def6bb31abe5dea5b80714d57fcd8649c",
}

_F32_LITERAL = re.compile(r"^(?P<value>[^:]+?)\s*:\s*(?P<type>[a-z][a-z0-9]*)$")


def resolve_tool():
    """Return the selected ``pto-test-opt`` or ``None`` when unavailable."""
    explicit = os.environ.get(TOOL_ENV)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"{TOOL_ENV} does not name a file: {path}")
        return str(path)
    return shutil.which("pto-test-opt")


def _resolve_ods_json():
    explicit = os.environ.get(ODS_ENV)
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f"{ODS_ENV} does not name a file: {path}")
        return path
    tool = resolve_tool()
    if tool is not None:
        candidate = Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"
        if candidate.is_file():
            return candidate
    return None


ODS_JSON = _resolve_ods_json()
SCHEMAS = load_schemas(ODS_JSON) if ODS_JSON is not None else None


def _require_schemas():
    if SCHEMAS is None:
        raise RuntimeError(
            f"set {ODS_ENV} or {TOOL_ENV} to run the ODS-backed division tests")
    return SCHEMAS


def _apply(pto, algorithm, lhs, rhs, mask, ulp0):
    if algorithm == "compensated":
        return compensated_divide(pto, lhs, rhs, mask)
    if algorithm == "ieee754_0ulp":
        return div_vf32_ieee754(pto, lhs, rhs, mask, ulp0=True)
    if algorithm == "ieee754_1ulp":
        return div_vf32_ieee754(pto, lhs, rhs, mask, ulp0=False)
    raise ValueError(f"unknown algorithm {algorithm}")


def _apply_parts(pto, algorithm, lhs, rhs, masks):
    if algorithm == "compensated":
        return compensated_divide_parts(pto, lhs, rhs, masks)
    if algorithm == "ieee754_0ulp":
        return ieee754_divide_parts(pto, lhs, rhs, masks, ulp0=True)
    if algorithm == "ieee754_1ulp":
        return ieee754_divide_parts(pto, lhs, rhs, masks, ulp0=False)
    if algorithm == "intrinsic":
        return tuple(intrinsic_divide(pto, left, right, part_mask)
                     for left, right, part_mask in zip(lhs, rhs, masks))
    raise ValueError(f"unknown algorithm {algorithm}")


def build(algorithm, parts=1, masked=False):
    """Build a physical graph with one, two, or four 64-lane parts."""
    schemas = _require_schemas()
    types = []
    for _ in range(parts):
        types.extend((VECTOR_TYPE, VECTOR_TYPE))
        if masked:
            types.append(MASK_TYPE)
    graph = Graph(schemas, tuple(types))
    pto = ODSOps(graph, schemas)
    lhs, rhs, masks = [], [], []
    index = 0
    for _ in range(parts):
        lhs.append(graph.inputs[index])
        rhs.append(graph.inputs[index + 1])
        index += 2
        if masked:
            masks.append(graph.inputs[index])
            index += 1
        else:
            masks.append(all_active_mask(pto))
    outputs = _apply_parts(pto, algorithm, lhs, rhs, masks)
    graph.finish(tuple(outputs), (VECTOR_TYPE,) * parts)
    return graph, lhs, rhs, masks


def input_values(lhs, rhs, masks, masked):
    """Flatten per-part inputs in graph order."""
    values = []
    for index in range(len(lhs)):
        values.extend((lhs[index], rhs[index]))
        if masked:
            values.append(masks[index])
    return tuple(values)


def evaluate(algorithm, lhs_bits, rhs_bits, mask_bits=None):
    """Evaluate one physical part, optionally with a caller mask."""
    masked = mask_bits is not None
    graph, lhs, rhs, masks = build(algorithm, 1, masked)
    if masked:
        inputs = input_values([lhs_bits], [rhs_bits], [mask_bits], True)
    else:
        inputs = input_values([lhs_bits], [rhs_bits], masks, False)
    return interpret(graph, inputs)[0]


def evaluate_parts(algorithm, lhs_bits, rhs_bits, mask_bits):
    """Evaluate one, two, or four masked physical parts."""
    parts = len(lhs_bits)
    if len(rhs_bits) != parts or len(mask_bits) != parts:
        raise ValueError("multipart operand and predicate arity mismatch")
    graph, lhs, rhs, masks = build(algorithm, parts, True)
    inputs = []
    for index in range(parts):
        inputs.extend((lhs_bits[index], rhs_bits[index], mask_bits[index]))
    return interpret(graph, tuple(inputs))


def _parse_literal(text):
    match = _F32_LITERAL.match(text)
    if match is None:
        raise ValueError(f"unsupported literal {text!r}")
    payload = match.group("value").strip()
    scalar_type = match.group("type")
    if scalar_type == "f32":
        return ("lit", scalar_type, float_to_bits(float(payload)))
    if scalar_type in ("ui32", "si32", "i32"):
        scalar_type = "i32"
    return ("lit", scalar_type, int(payload, 0))


def _normalize_element(element):
    """Dataflow view types differ only by integer signedness."""
    if element in ("ui32", "si32", "i32"):
        return "i32"
    return element


def normalize_graph(graph):
    """Normalize a helper graph to the upstream trace form."""
    references = {value: ("in", index)
                  for index, value in enumerate(graph.inputs)}
    literals = {}
    normalized = []
    for node in graph.nodes:
        op = node.op.removeprefix("pto.")
        if op == "constant":
            text = next(value.text for key, value in node.attrs
                        if key == "value")
            literal = _parse_literal(text)
            for result in node.results:
                literals[result] = literal
            continue
        operands = []
        for value in node.operands:
            if value in literals:
                operands.append(literals[value])
            elif value in references:
                operands.append(references[value])
            else:
                raise ValueError(f"unresolved SSA operand {value.name}")
        attrs = []
        if op == "vbitcast":
            element = node.results[0].type.split("x", 1)[1][:-1]
            attrs.append(("element", _normalize_element(element)))
        if op in ("vcmp", "vcmps"):
            attrs.append(("cmp_mode",
                          next(value for key, value in node.attrs
                               if key == "cmp_mode")))
        index = len(normalized)
        normalized.append((op, tuple(operands), tuple(attrs)))
        for result in node.results:
            references[result] = ("n", index)
    return normalized


def dataflow_digest(graph):
    """Return the normalized dataflow digest for one masked physical part."""
    return hashlib.sha256(repr(normalize_graph(graph)).encode("utf-8")).hexdigest()


def generate_fragments():
    """Return ``(name, mlir)`` for every one/two/four-part graph shape."""
    fragments = []
    for algorithm in ALGORITHMS:
        for parts in (1, 2, 4):
            for masked in (False, True):
                graph, _, _, _ = build(algorithm, parts, masked)
                suffix = "masked" if masked else "unmasked"
                name = f"{algorithm}_p{parts}_{suffix}"
                fragments.append((name, graph.mlir(name)))
    return fragments


def verify_fragments(tool=None, timeout=120):
    """Parse and verify every generated physical fragment with the tool."""
    selected = tool or resolve_tool()
    if selected is None:
        raise RuntimeError(
            f"set {TOOL_ENV} or put pto-test-opt on PATH to verify fragments")
    fragments = generate_fragments()
    with tempfile.TemporaryDirectory(prefix="vdiv-fragments-") as temporary:
        directory = Path(temporary)
        for name, text in fragments:
            path = directory / f"{name}.mlir"
            path.write_text(text, encoding="utf-8")
            result = subprocess.run(
                (selected, str(path)), check=False, capture_output=True,
                text=True, timeout=timeout)
            if result.returncode != 0:
                raise AssertionError(
                    f"{name} failed in {selected} with rc={result.returncode}: "
                    f"{result.stderr.strip()}")
    return len(fragments)
