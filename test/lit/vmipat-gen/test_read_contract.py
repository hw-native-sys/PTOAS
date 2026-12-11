# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s

"""Check the generic exact masked indexed-read contract at generation time.

Run through lit together with the other VMIPAT generator tests.
The positive graph is the shape used by ``patterns/memory/indexed_memory.py``; the
negative cases remove or widen the live-lane guard while keeping the contract
declaration, so every failure is attributed to graph validation and not to the
root/ODS schema.  The physical schemas mark only the test gathers as non-pure,
matching the ODS ``Pure`` traits the real generator consumes.
"""
import unittest
import os
from pathlib import Path
from functools import lru_cache
from contextvars import ContextVar
from dataclasses import replace

from framework.model.spec_types import MaskGranularity

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import NumericAttr, pto, builtin
from framework.model.spec_types import (
    builtin,
    mask_type as physical_mask_type,
    pto,
    vector_type as physical_vector_type,
)
from framework.model.lane_proof import LaneProofKind as Proof
from vmipat_framework import load_schemas

from definitions.representations.arity_contract import mask_carrier, layout_fields
from graph_test_support import build_graph
from framework.validation.read_contract import (
    _position_comparison,
    _position_vector,
    _project_exact_lanes,
    _resolve_exact_mask,
)
from vmipat_framework import (
    RootMaskedRead, ReadEnvelope,
    ContiguousMemRef,
    ExactMaskedRead,
    Field,
    Graph,
    IdentityMemRef,
    Mask,
    N,
    ODSOps,
    OpSchema,
    Registry,
    Scalar,
    VReg,
)
from framework.model.representation import physical_part_types, physical_source_groups
from framework.validation.pattern_validation import validate_root


def _value(name, variadic=False):
    return Field(name, "value", False, variadic)


@lru_cache(maxsize=1)
def _ods_schemas():
    return load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))


def _schema(name, operands, attrs=(), results=("result",), pure=False, exact_read=False):
    return OpSchema(
        name,
        tuple(_value(operand) for operand in operands),
        tuple(Field(attr, "attr", True, False) for attr in attrs),
        tuple(_value(result) for result in results),
        0,
        pure,
        has_exact_masked_element_reads=exact_read,
        lane_proof=_ods_schemas()[name].lane_proof,
    )


def _schemas():
    return {
        "pto.vmi.gather": _schema(
            "pto.vmi.gather",
            ("source", "indices", "mask", "passthru"),
        ),
        "pto.constant": _schema("pto.constant", (), attrs=("value",), pure=True),
        **{
            f"pto.plt_b{bits}": _schema(f"pto.plt_b{bits}", ("scalar",), results=("mask", "scalar_out"), pure=True)
            for bits in (8, 16, 32)
        },
        "pto.pset_b32": _schema("pto.pset_b32", (), attrs=("pattern",), results=("result",), pure=True),
        "pto.pset_b16": _schema("pto.pset_b16", (), attrs=("pattern",), results=("result",), pure=True),
        "pto.pset_b8": _schema("pto.pset_b8", (), attrs=("pattern",), results=("result",), pure=True),
        "pto.vci": _schema("pto.vci", ("start",), attrs=("order",), pure=True),
        "pto.vdup": _schema("pto.vdup", ("scalar", "mask"), attrs=("position",), pure=True),
        "pto.vand": _schema("pto.vand", ("src0", "src1", "mask"), pure=True),
        "pto.vadd": _schema("pto.vadd", ("src0", "src1", "mask"), pure=True),
        "pto.vbitcast": _schema("pto.vbitcast", ("source",), pure=True),
        "pto.vcmps": _schema("pto.vcmps", ("src", "scalar", "mask"), attrs=("cmp_mode",), pure=True),
        "pto.pnot": _schema("pto.pnot", ("src", "mask"), pure=True),
        "pto.pand": _schema("pto.pand", ("src0", "src1", "mask"), pure=True),
        "pto.vgather2_bc": _schema("pto.vgather2_bc", ("source", "offsets", "mask"), exact_read=True),
        "pto.vgather2": _schema("pto.vgather2", ("source", "offsets", "mask"), exact_read=True),
        "pto.vsel": _schema("pto.vsel", ("src0", "src1", "mask"), pure=True),
        "pto.vlds": _schema("pto.vlds", ("source", "mask")),
        "pto.punpack": _schema("pto.punpack", ("input",), attrs=("part",), pure=True),
        "pto.pbitcast": _schema("pto.pbitcast", ("input",), pure=True),
        **{
            f"pto.pdintlv_b{bits}": _schema(
                f"pto.pdintlv_b{bits}", ("src0", "src1"), results=("low", "high"), pure=True
            )
            for bits in (8, 16, 32)
        },
    }


ACTIVE_GRAPH = ContextVar("test_read_contract_graph")


def _mask_type(bits=32):
    return physical_mask_type(bits)


def _prefix(pto, live, overwide=0, bits=32):
    mask_type = _mask_type(bits)
    return getattr(pto, f"plt_b{bits}")(
        pto.constant(value=NumericAttr(live + overwide, builtin.i32), result=builtin.i32, role="scalar"),
        mask=mask_type,
        scalar_out=builtin.i32,
        role="predicateSetup",
    )[0]


def _group_prefix(pto, live, bits=32):
    """Mirror the generator's prefix spelling: PAT_VL for powers of two."""
    if live in (1, 2, 4, 8, 16, 32, 64):
        return getattr(pto, f"pset_b{bits}")(pattern=f"PAT_VL{live}",
            result=_mask_type(bits), role="predicateSetup")
    return _prefix(pto, live, bits=bits)


def _all_true(pto, bits=32, pattern='PAT_ALL'):
    return getattr(pto, f"pset_b{bits}")(pattern=pattern, result=_mask_type(bits), role="predicateSetup")


def _guarded_source(pto, mask, live, overwide=0):
    tail = _prefix(pto, live, overwide=overwide)
    return pto.pand(mask, tail, _all_true(pto), result=_mask_type(), role="predicateSetup")


def _sparse_active_mask(pto, shape, count, part, lanes, user, runtime_index):
    # A sparse lane lattice is the production shape for lane_stride=2:
    # positions are lane % stride == 0 and the occupied span is
    # bounded separately.  The position expression is ordinary pure
    # vector arithmetic, not a named operation special case.
    stride = 2
    occupied = (count - 1) * stride + 1
    span = min(lanes, max(0, occupied - part * lanes))
    all_mask = _all_true(pto)
    zero = pto.constant(value=NumericAttr(0, builtin.i32), result=builtin.i32, role="scalar")
    lane_mod_value = 0 if shape == "sparse_wide_position" else stride - 1
    lane_mod = pto.vdup(
        pto.constant(value=NumericAttr(lane_mod_value, builtin.i32), result=builtin.i32, role="scalar"),
        all_mask,
        result=physical_vector_type(64, builtin.i32),
        role="semantic",
    )
    if shape == "sparse_unknown_position":
        vector = runtime_index
    else:
        vector = pto.vci(zero, result=physical_vector_type(64, builtin.i32), role="semantic")
    positions = pto.vcmps(
        pto.vand(vector, lane_mod, all_mask, result=physical_vector_type(64, builtin.i32), role="semantic"),
        zero,
        all_mask,
        cmp_mode='eq',
        result=_mask_type(),
        role="semantic",
    )
    if shape == "sparse_no_root":
        user = _all_true(pto)
    active = pto.pand(user, positions, all_mask, result=_mask_type(), role="predicateSetup")
    if shape != "sparse_no_prefix" and span < lanes:
        active = pto.pand(active, _group_prefix(pto, span), all_mask, result=_mask_type(), role="predicateSetup")
    return active


def _register(shape, count=1, contract=True, counts=(1, 64), mask_granularity=MaskGranularity.B32,
    mask_layout=layout_types.contiguous()):
    registry = Registry(set(counts))
    pto = ODSOps(lambda: ACTIVE_GRAPH.get(), _schemas())
    pointer = Scalar[pto.ptr(elementType=builtin.i32, memorySpace=pto.attrs.address_space.vec)]
    vector = VReg[N, builtin.i32, layout_types.contiguous()]
    predicate = Mask[N, mask_granularity, mask_layout]
    where = {('source', 'indices', 'mask'): ExactMaskedRead()} if contract else None
    lanes = 2048 // 32  # every test mask is physically b32

    def active_mask(part, user, runtime_index):
        live = min(lanes, count - part * lanes)
        if shape == "bounded":
            return _guarded_source(pto, user, live)
        if shape in (
            "sparse_lane",
            "sparse_no_root",
            "sparse_no_prefix",
            "sparse_wide_position",
            "sparse_unknown_position",
        ):
            return _sparse_active_mask(pto, shape, count, part, lanes, user, runtime_index)
        if shape in ("live_point", "hole_point"):
            lane = 2 if shape == "live_point" else 1
            above = pto.pnot(_prefix(pto, lane), _all_true(pto), result=_mask_type(), role="predicateSetup")
            point = pto.pand(_prefix(pto, lane + 1), above, _all_true(pto), result=_mask_type(), role="predicateSetup")
            return pto.pand(user, point, _all_true(pto), result=_mask_type(), role="predicateSetup")
        if shape == "hidden_vlds":
            return _guarded_source(pto, user, live)
        if shape == "unbounded":
            return user
        if shape == "overwide":
            return _guarded_source(pto, user, live, overwide=1)
        if shape == "wrong_third":
            # The root mask is the execution predicate, not an all-active
            # PAT_ALL seed.  The data intersection is not the whole result.
            return pto.pand(user, _prefix(pto, live), user, result=_mask_type(), role="predicateSetup")
        if shape == "root_pred":
            # The root mask appears only as the execution predicate; the data
            # operands are an unrelated prefix and an all-active seed.
            return pto.pand(_prefix(pto, live), _all_true(pto), user, result=_mask_type(), role="predicateSetup")
        if shape == "unrelated_data":
            # The root mask is one data operand, but the other data operand is
            # a non-root PAT_NONE mask, so the intersection is not rooted.
            return pto.pand(
                user, _all_true(pto, pattern="PAT_NONE"), _all_true(pto), result=_mask_type(), role="predicateSetup"
            )
        raise ValueError(f"unknown test shape {shape}")

    @registry.pattern("pto.vmi.gather", N=(count,), name=shape, where=where)
    def gather(source: pointer, indices: vector, mask: predicate, passthru: vector) -> vector:
        if shape == "no_read":
            return (passthru[0],)
        if shape == "non_gather_read":
            active = _guarded_source(pto, mask[0], min(lanes, count))
            loaded = pto.vlds(
                source[0], active, result=physical_vector_type(64, builtin.i32), role="memoryRead"
            )
            return (
                pto.vsel(
                    loaded,
                    passthru[0],
                    active,
                    result=physical_vector_type(64, builtin.i32),
                    role="semantic",
                ),
            )
        if shape == "hidden_gather":
            active = _guarded_source(pto, mask[0], min(lanes, count))
            loaded = pto.vgather2_bc(
                source[0], indices[0], active, result=physical_vector_type(64, builtin.i32), role="semantic"
            )
            return (
                pto.vsel(
                    loaded,
                    passthru[0],
                    active,
                    result=physical_vector_type(64, builtin.i32),
                    role="semantic",
                ),
            )
        results = []
        for part, (index_part, active, previous) in enumerate(zip(indices, mask, passthru)):
            active = active_mask(part, active, indices[0])
            gathered = pto.vgather2_bc(
                source[0],
                index_part,
                active,
                result=physical_vector_type(64, builtin.i32),
                role="memoryRead",
            )
            results.append(
                pto.vsel(
                    gathered,
                    previous,
                    active,
                    result=physical_vector_type(64, builtin.i32),
                    role="semantic",
                )
            )
        if shape == "hidden_vlds":
            # A real memory read hidden under a non-read role.  Role
            # annotations must not be able to smuggle it past the contract.
            hidden = pto.vlds(source[0], results[0], result=physical_vector_type(64, builtin.i32), role="semantic")
            return (
                pto.vsel(
                    hidden,
                    results[0],
                    _guarded_source(pto, mask[0], min(lanes, count)),
                    result=physical_vector_type(64, builtin.i32),
                    role="semantic",
                ),
            )
        return tuple(results)

    return registry.rules[0]


def _graph(rule, schemas):
    return build_graph(rule, schemas, ACTIVE_GRAPH)


def _projection_rule(count=8):
    registry = Registry({1, 8, 64})
    pto = ODSOps(lambda: ACTIVE_GRAPH.get(), _schemas())
    pointer = Scalar[pto.ptr(elementType=builtin.i32, memorySpace=pto.attrs.address_space.vec)]
    vector = VReg[N, builtin.i32, layout_types.contiguous()]
    predicate = Mask[N, MaskGranularity.B8, layout_types.contiguous()]

    @registry.pattern("pto.vmi.gather", N=(count,), name="projection",
        where={('source', 'indices', 'mask'): ExactMaskedRead()})
    def gather(source: pointer, indices: vector, mask: predicate, passthru: vector) -> vector:
        mask_offset = 2
        root = ACTIVE_GRAPH.get().inputs[mask_offset]
        b16 = physical_mask_type(16)
        b32 = physical_mask_type(32)
        first = pto.punpack(root, part='LOWER', result=b16, role="predicateSetup")
        projected = pto.punpack(first, part='LOWER', result=b32, role="predicateSetup")
        live = pto.constant(value=NumericAttr(8, builtin.i32), result=builtin.i32, role="scalar")
        prefix = pto.plt_b32(live, mask=b32, scalar_out=builtin.i32, role="predicateSetup")[0]
        all_true = _all_true(pto)
        active = pto.pand(projected, prefix, all_true, result=b32, role="predicateSetup")
        gathered = pto.vgather2_bc(
            source[0], indices[0], active, result=physical_vector_type(64, builtin.i32), role="memoryRead"
        )
        return (
            pto.vsel(
                gathered, passthru[0], active, result=physical_vector_type(64, builtin.i32), role="semantic"
            ),
        )

    return registry.rules[0]


class MemRefPortTest(unittest.TestCase):
    def test_pointer_expansion_preserves_distinct_matcher_contracts(self):
        pointer = pto.ptr(elementType=builtin.i32, memorySpace=pto.attrs.address_space.vec)
        for factory, prefix in ((IdentityMemRef, "identity_memref"), (ContiguousMemRef, "contiguous_memref")):
            spec = factory[pointer]
            for count in (1, 2, 4, 8, 64, 128, 256):
                with self.subTest(prefix=prefix, count=count):
                    self.assertEqual(spec.type_name(count), f"{prefix}:{pointer}")
                    self.assertEqual(physical_part_types(spec, count), (pointer,))

    def test_contiguous_port_rejects_non_pointer_declarations(self):
        for invalid in (None, 42, builtin.i32, "memref<8xi32>"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "physical PTO pointer"):
                    ContiguousMemRef[invalid]


class ExactMaskedReadTest(unittest.TestCase):
    def setUp(self):
        self.schemas = _schemas()

    def test_contract_encodes_as_a_condition(self):
        rule = _register("bounded")
        self.assertEqual(rule.operand_conditions, ((('source', 'indices', 'mask'), ExactMaskedRead()),))

    def test_bounded_partial_read_is_accepted(self):
        rule = _register("bounded", count=1)
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_unbounded_full_chunk_is_accepted(self):
        rule = _register("unbounded", count=64)
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_lane_stride_mask_is_accepted_after_granularity_absorption(self):
        # b16 with lane_stride=2 is a b32 physical mask.  A multi-part logical
        # count (128) exercises the per-part lane mapping instead of treating
        # the stride as one lane per logical element.
        rule = _register(
            "bounded", count=128, counts=(1, 64, 128), mask_granularity=MaskGranularity.B16,
                mask_layout=layout_types.contiguous(lane_stride=2)
        )
        graph = _graph(rule, self.schemas)
        self.assertEqual([len(group) for group in physical_source_groups(rule)][2], 2)
        validate_root(rule, self.schemas, graph)

    def test_unbounded_partial_read_is_rejected(self):
        rule = _register("unbounded", count=1)
        with self.assertRaisesRegex(ValueError, "unbounded partial part"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_root_masked_partial_read_preserves_input_mask(self):
        rule = _register("unbounded", count=1)
        rule = replace(rule, operand_conditions=((('source', 'indices', 'mask'), RootMaskedRead()),))
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_root_masked_read_rejects_consumer_mask_changes(self):
        rule = _register("bounded", count=1)
        rule = replace(rule, operand_conditions=((('source', 'indices', 'mask'), RootMaskedRead()),))
        with self.assertRaisesRegex(ValueError, "direct root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_overwide_prefix_is_rejected(self):
        rule = _register("overwide", count=1)
        with self.assertRaisesRegex(ValueError, "prefix .* disagrees"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_missing_read_is_rejected(self):
        rule = _register("no_read", count=1)
        with self.assertRaisesRegex(ValueError, "declares no physical read"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_non_gather_read_is_rejected(self):
        rule = _register("non_gather_read", count=1)
        with self.assertRaisesRegex(ValueError, "every gather read"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_gather_without_memory_read_role_is_rejected(self):
        rule = _register("hidden_gather", count=1)
        with self.assertRaisesRegex(ValueError, "every gather read"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_non_pure_read_hidden_under_semantic_role_is_rejected(self):
        # The graph also contains a valid guarded gather.  The contract must
        # still reject the hidden pto.vlds because ODS marks it non-pure, even
        # though its role says "semantic".
        rule = _register("hidden_vlds", count=1)
        with self.assertRaisesRegex(ValueError, "non-pure physical node"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_root_mask_only_in_pand_execution_predicate_is_rejected(self):
        rule = _register("root_pred", count=1)
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_non_all_active_pand_execution_predicate_is_rejected(self):
        rule = _register("wrong_third", count=1)
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_non_root_data_operand_is_rejected(self):
        rule = _register("unrelated_data", count=1)
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_two_level_projection_is_accepted(self):
        rule = _projection_rule()
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_overwide_two_level_projection_is_rejected(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        defining = {
            v: n
            for n in graph.nodes
            for v in n.results
        }
        prefix_node = next(n for n in graph.nodes if n.op == "pto.plt_b32")
        constant = defining[prefix_node.operands[0]]
        replacement = replace(constant, attrs=(("value", NumericAttr(32, builtin.i32)),))
        graph.nodes[graph.nodes.index(constant)] = replacement
        with self.assertRaisesRegex(ValueError, "prefix .* disagrees"):
            validate_root(rule, self.schemas, graph)

    def test_mismatched_projection_paths_are_rejected(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        # The graph already contains the two-stage projection.  A single-stage
        # b8 -> b32 reinterpretation is another root-bearing operand with a
        # different ordered path, so the conjunction must be rejected instead
        # of silently combining the two paths.
        b32 = physical_mask_type(32)
        all_true = next(n for n in graph.nodes if n.op == "pto.pset_b32").results[0]
        first = next(n for n in graph.nodes if n.op == "pto.punpack").results[0]
        second = next(n for n in graph.nodes if n.op == "pto.punpack" and n.operands[0] == first).results[0]
        mixed = graph.emit(
            "pto.pbitcast", operands={"input": graph.inputs[2]}, attrs={}, result_types=(b32,), role="predicateSetup"
        )[0]
        pand = next(n for n in graph.nodes if n.op == "pto.pand")
        replacement = replace(pand, operands=(second, mixed, all_true))
        graph.nodes[graph.nodes.index(pand)] = replacement
        with self.assertRaisesRegex(ValueError, "not rooted"):
            validate_root(rule, self.schemas, graph)

    def test_prefix_scalar_result_cannot_bound_a_read(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        prefix = next(node for node in graph.nodes if node.op == "pto.plt_b32")
        pand = next(node for node in graph.nodes if node.op == "pto.pand")
        operands = tuple(prefix.results[1] if value == prefix.results[0] else value for value in pand.operands)
        graph.nodes[graph.nodes.index(pand)] = replace(pand, operands=operands)
        with self.assertRaises(ValueError):
            validate_root(rule, self.schemas, graph)

    def test_same_granularity_unpack_is_not_a_half_projection(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        root = graph.inputs[2]
        projected = graph.emit(
            "pto.punpack",
            operands={"input": root},
            attrs={"part": 'LOWER'},
            result_types=(physical_mask_type(8),),
            role="predicateSetup",
        )[0]
        defining = {
            value: node
            for node in graph.nodes
            for value in node.results
        }
        self.assertIsNone(_resolve_exact_mask(projected, {root: 0}, defining, 8, self.schemas))

    def test_changing_bitcast_does_not_preserve_logical_lanes(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        root = graph.inputs[2]
        projected = graph.emit(
            "pto.pbitcast",
            operands={"input": root},
            attrs={},
            result_types=(physical_mask_type(16),),
            role="predicateSetup",
        )[0]
        defining = {
            value: node
            for node in graph.nodes
            for value in node.results
        }
        self.assertIsNone(_resolve_exact_mask(projected, {root: 0}, defining, 16, self.schemas))

    def test_two_distinct_adjacent_projection_paths_are_rejected(self):
        rule = _projection_rule()
        graph = _graph(rule, self.schemas)
        first = next(node for node in graph.nodes if node.op == "pto.punpack").results[0]
        second = next(node for node in graph.nodes if node.op == "pto.punpack" and node.operands[0] == first).results[0]
        other = graph.emit(
            "pto.punpack",
            operands={"input": first},
            attrs={"part": 'HIGHER'},
            result_types=(physical_mask_type(32),),
            role="predicateSetup",
        )[0]
        all_true = next(node for node in graph.nodes if node.op == "pto.pset_b32").results[0]
        pand = next(node for node in graph.nodes if node.op == "pto.pand")
        graph.nodes[graph.nodes.index(pand)] = replace(pand, operands=(second, other, all_true))
        with self.assertRaisesRegex(ValueError, "not rooted"):
            validate_root(rule, self.schemas, graph)

    def test_sparse_prefix_cannot_cover_holes(self):
        rule = _register("bounded", count=8, counts=(8,), mask_layout=layout_types.contiguous(lane_stride=2))
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_sparse_singleton_must_be_a_live_position(self):
        for shape in ("live_point", "hole_point"):
            rule = _register(shape, count=8, counts=(8,), mask_layout=layout_types.contiguous(lane_stride=2))
            graph = _graph(rule, self.schemas)
            if shape == "live_point":
                validate_root(rule, self.schemas, graph)
            else:
                with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
                    validate_root(rule, self.schemas, graph)

    def test_sparse_lane_expression_is_accepted(self):
        rule = _register("sparse_lane", count=8, counts=(8,), mask_layout=layout_types.contiguous(lane_stride=2))
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_sparse_lane_expression_accepts_a_pat_vl_prefix(self):
        # count=1 gives occupied span 1, which the generator spells as
        # pset_b32 PAT_VL1 rather than plt_b32(1).
        rule = _register("sparse_lane", count=1, counts=(1,), mask_layout=layout_types.contiguous(lane_stride=2))
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_unknown_predicate_string_cannot_prove_a_prefix(self):
        rule = _register("sparse_lane", count=1, counts=(1,), mask_layout=layout_types.contiguous(lane_stride=2))
        for spelling in ("PAT_VL999", "PAT_VL01", "PAT_UNKNOWN"):
            with self.subTest(spelling=spelling):
                graph = _graph(rule, self.schemas)
                replaced = 0
                for index, node in enumerate(graph.nodes):
                    if dict(node.attrs).get("pattern") == "PAT_VL1":
                        graph.nodes[index] = replace(node, attrs=(("pattern", spelling),))
                        replaced += 1
                self.assertGreater(replaced, 0)
                with self.assertRaisesRegex(ValueError, "not a bounded live-lane conjunction"):
                    validate_root(rule, self.schemas, graph)

    def test_sparse_lane_expression_without_root_is_rejected(self):
        rule = _register("sparse_no_root", count=8, counts=(8,), mask_layout=layout_types.contiguous(lane_stride=2))
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_sparse_lane_expression_without_required_prefix_is_rejected(self):
        rule = _register("sparse_no_prefix", count=8, counts=(8,), mask_layout=layout_types.contiguous(lane_stride=2))
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_sparse_lane_expression_with_widened_position_is_rejected(self):
        rule = _register("sparse_wide_position", count=8, counts=(8,),
            mask_layout=layout_types.contiguous(lane_stride=2))
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_sparse_lane_expression_with_a_runtime_position_is_rejected(self):
        rule = _register("sparse_unknown_position", count=64, counts=(1, 64),
            mask_layout=layout_types.contiguous(lane_stride=2))
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_single_group_exact_live_prefix_is_accepted(self):
        rule = _register("bounded", count=1, mask_granularity=MaskGranularity.B32,
                         mask_layout=layout_types.group(1, slots=1))
        validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_deinterleaved_mask_layout_is_rejected(self):
        rule = _register("bounded", count=64, counts=(1, 64),
                         mask_granularity=MaskGranularity.B32,
                         mask_layout=layout_types.deinterleaved(2))
        with self.assertRaisesRegex(ValueError, "prefix.*disagrees with 32 read lanes"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_block_deinterleaved_mask_layout_is_rejected(self):
        rule = _register(
            "bounded", count=64, counts=(1, 64),
            mask_granularity=MaskGranularity.B32,
            mask_layout=layout_types.block_deinterleaved(2)
        )
        with self.assertRaisesRegex(ValueError, "prefix.*disagrees with 32 read lanes"):
            validate_root(rule, self.schemas, _graph(rule, self.schemas))

    def test_contract_without_a_mask_operand_is_rejected(self):
        rule = _register("bounded", count=1)
        bad = replace(rule, operand_conditions=(("source", ExactMaskedRead()),))
        with self.assertRaisesRegex(ValueError, "needs a source and mask"):
            validate_root(bad, self.schemas, _graph(rule, self.schemas))

    def test_contract_with_a_byte_envelope_is_rejected(self):
        rule = _register("bounded", count=1)
        bad = replace(
            rule,
            operand_conditions=(
                (('source', 'indices', 'mask'), ExactMaskedRead()),
                (('source', 'indices'), ReadEnvelope(256, 8, 32)),
            ),
        )
        with self.assertRaisesRegex(ValueError, "stale byte envelope"):
            validate_root(bad, self.schemas, _graph(rule, self.schemas))


class PositionProofTest(unittest.TestCase):
    """The position evaluator must prove exact finite-width integer lanes.

    Each unsafe shape below previously reached the generic ``vbitcast``
    identity shortcut or relied on Python's unbounded integers, so accepting
    one of them would let a mask pass without a lane-identity proof.
    """

    @staticmethod
    def _constant(graph, text, type_name):
        return graph.emit(
            "pto.constant", operands={}, attrs={"value": NumericAttr(text,
                type_name)}, result_types=(type_name,), role="scalar"
        )[0]

    @staticmethod
    def _defining(graph):
        return {value: node for node in graph.nodes for value in node.results}

    def test_width_changing_bitcast_is_not_lane_identity(self):
        graph = self._graph()
        source = self._iota(graph, 32)
        viewed = graph.emit(
            "pto.vbitcast",
            operands={"source": source},
            attrs={},
            result_types=(physical_vector_type(128, builtin.i16),),
            role="view",
        )[0]
        defining = self._defining(graph)
        self.assertEqual(len(_position_vector(source, defining, {})), 64)
        self.assertIsNone(_position_vector(viewed, defining, {}))
        self.assertIsNone(self._compare(graph, viewed, 0, builtin.i16, 16, 'eq'))

    def test_signedness_changing_bitcast_is_not_lane_identity(self):
        graph = self._graph()
        source = self._iota(graph, 32)
        viewed = graph.emit(
            "pto.vbitcast",
            operands={"source": source},
            attrs={},
            result_types=(physical_vector_type(64, builtin.ui32),),
            role="view",
        )[0]
        self.assertIsNone(_position_vector(viewed, self._defining(graph), {}))
        self.assertIsNone(self._compare(graph, viewed, 0, builtin.ui32, 32, 'lt'))

    def test_overflowing_arithmetic_wraps_to_the_element_width(self):
        graph = self._graph()
        iota = self._iota(graph, 8)
        values = _position_vector(iota, self._defining(graph), {})
        self.assertEqual((values[127], values[128], values[255]), (127, -128, -1))
        self.assertEqual(self._compare(graph, iota, -1, builtin.i8, 8, 'eq'), frozenset({255}))
        one = self._dup(graph, 1, builtin.i8, physical_vector_type(256, builtin.i8), 8)
        incremented = graph.emit(
            "pto.vadd",
            operands={"src0": iota, "src1": one, "mask": self._all_mask(graph, 8)},
            attrs={},
            result_types=(physical_vector_type(256, builtin.i8),),
            role="semantic",
        )[0]
        self.assertEqual(self._compare(graph, incremented, 0, builtin.i8, 8, 'eq'), frozenset({255}))

    def test_runtime_mask_vdup_is_not_a_constant_splat(self):
        graph = self._graph(inputs=(physical_mask_type(32),))
        runtime = graph.inputs[0]
        dup = graph.emit(
            "pto.vdup",
            operands={"scalar": self._constant(graph, 3, builtin.i32), "mask": runtime},
            attrs={},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(dup, self._defining(graph), {}))

        seeded = self._graph()
        splat = self._dup(seeded, 3, builtin.i32, physical_vector_type(64, builtin.i32), 32)
        self.assertEqual(_position_vector(splat, self._defining(seeded), {}), (3,) * 64)

    def test_vdup_with_mismatched_mask_granularity_is_rejected(self):
        graph = self._graph()
        dup = graph.emit(
            "pto.vdup",
            operands={"scalar": self._constant(graph, 3, builtin.i32), "mask": self._all_mask(graph, 16)},
            attrs={},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(dup, self._defining(graph), {}))

    def test_ordered_iota_is_not_treated_as_ascending(self):
        graph = self._graph()
        start = self._constant(graph, 0, builtin.i32)
        ordered = graph.emit(
            "pto.vci",
            operands={"start": start},
            attrs={"order": "DESC"},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(ordered, self._defining(graph), {}))

    def test_positioned_vdup_is_not_treated_as_a_splat(self):
        graph = self._graph()
        source = self._iota(graph, 32)
        positioned = graph.emit(
            "pto.vdup",
            operands={"scalar": source, "mask": self._all_mask(graph, 32)},
            attrs={"position": "HIGHEST"},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(positioned, self._defining(graph), {}))

    def test_unsupported_position_expression_is_rejected(self):
        graph = self._graph()
        one = self._dup(graph, 1, builtin.i32, physical_vector_type(64, builtin.i32), 32)
        zero = self._dup(graph, 0, builtin.i32, physical_vector_type(64, builtin.i32), 32)
        selected = graph.emit(
            "pto.vsel",
            operands={"src0": one, "src1": zero, "mask": self._all_mask(graph, 32)},
            attrs={},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(selected, self._defining(graph), {}))
        self.assertIsNone(self._compare(graph, selected, 0, builtin.i32, 32, 'eq'))

    def test_binary_operation_does_not_truncate_mismatched_lanes(self):
        graph = self._graph()
        i32 = self._iota(graph, 32)
        i16 = self._iota(graph, 16)
        combined = graph.emit(
            "pto.vand",
            operands={"src0": i32, "src1": i16, "mask": self._all_mask(graph, 32)},
            attrs={},
            result_types=(physical_vector_type(64, builtin.i32),),
            role="semantic",
        )[0]
        self.assertIsNone(_position_vector(combined, self._defining(graph), {}))

    def test_comparison_uses_the_element_signedness(self):
        graph = self._graph()
        maximum = self._dup(graph, 4294967295, builtin.ui32, physical_vector_type(64, builtin.ui32), 32)
        self.assertEqual(self._compare(graph, maximum, 0, builtin.ui32, 32, 'lt'), frozenset())
        self.assertEqual(
            self._compare(graph, maximum, 1, builtin.ui32, 32, 'gt'), frozenset(range(64)))

    def test_invalid_ods_proof_is_rejected(self):
        from framework.model.lane_proof import LaneProof
        for kind, bits in ((Proof.SEED, 0), (Proof.RAMP, 32)):
            with self.assertRaises(ValueError):
                LaneProof(kind, bits)

    def test_lane_proof_survives_operation_rename(self):
        graph = self._graph()
        value = self._iota(graph, 32)
        defining = {
            result: replace(node, op="example.renamed")
            for node in graph.nodes
            for result in node.results
        }
        self.assertEqual(_position_vector(value, defining, {}), tuple(range(64)))

    def test_operation_name_without_proof_is_not_evidence(self):
        from framework.model.lane_proof import LaneProof
        graph = self._graph()
        value = self._iota(graph, 32)
        defining = {
            result: replace(node, lane_proof=LaneProof())
            for node in graph.nodes
            for result in node.results
        }
        self.assertIsNone(_position_vector(value, defining, {}))

    def setUp(self):
        self.schemas = _schemas()

    def _graph(self, inputs=()):
        return Graph(self.schemas, inputs)

    def _all_mask(self, graph, bits):
        return graph.emit(
            f"pto.pset_b{bits}",
            operands={},
            attrs={"pattern": 'PAT_ALL'},
            result_types=(_mask_type(bits),),
            role="predicateSetup",
        )[0]

    def _iota(self, graph, bits):
        lanes = 2048 // bits
        start = self._constant(graph, 0, builtin.signless[bits])
        return graph.emit(
            "pto.vci",
            operands={"start": start},
            attrs={},
            result_types=(physical_vector_type(lanes, builtin.signless[bits]),),
            role="semantic",
        )[0]

    def _dup(self, graph, text, scalar_type, vector_type, bits):
        return graph.emit(
            "pto.vdup",
            operands={"scalar": self._constant(graph, text, scalar_type), "mask": self._all_mask(graph, bits)},
            attrs={},
            result_types=(vector_type,),
            role="semantic",
        )[0]

    def _compare(self, graph, vector, scalar_text, scalar_type, bits, mode):
        scalar = self._constant(graph, scalar_text, scalar_type)
        result = graph.emit(
            "pto.vcmps",
            operands={"src": vector, "scalar": scalar, "mask": self._all_mask(graph, bits)},
            attrs={"cmp_mode": mode},
            result_types=(_mask_type(bits),),
            role="semantic",
        )[0]
        defining = self._defining(graph)
        return _position_comparison(defining[result], defining)



class ExactMaskedReadRefinementTest(unittest.TestCase):
    """Cross-granularity predicate projections with explicit lane identities."""

    def setUp(self):
        self.schemas = _schemas()

    def test_pbitcast_refinement_scales_lane_identity(self):
        self.assertEqual(
            _project_exact_lanes(frozenset({0, 1}), 128, Proof.BITCAST, "", 256), (frozenset({0, 2}), 256)
        )
        self.assertEqual(_project_exact_lanes(frozenset({1}), 64, Proof.BITCAST, "", 256), (frozenset({4}), 256))

    def test_refinement_lattice_is_accepted(self):
        rule = self._rule(8, layout_types.contiguous(lane_stride=2))
        validate_root(rule, self.schemas, self._graph(rule))

    def test_refinement_lattice_and_compact_unpack_is_accepted(self):
        rule = self._rule(8, layout_types.group(4, lane_stride=2))
        validate_root(rule, self.schemas, self._graph(rule))

    def test_two_stage_refinement_and_compact_unpack_is_accepted(self):
        rule = self._rule(8, layout_types.group(4, lane_stride=4))
        validate_root(rule, self.schemas, self._graph(rule))

    def test_refinement_b32_carrier_is_accepted(self):
        rule = self._rule(16, layout_types.contiguous(lane_stride=4))
        validate_root(rule, self.schemas, self._graph(rule))

    def test_overwide_prefix_after_refinement_is_rejected(self):
        rule = self._rule(8, layout_types.contiguous(lane_stride=2), extra=2)
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, self._graph(rule))

    def test_missing_lattice_after_refinement_is_rejected(self):
        rule = self._rule(8, layout_types.contiguous(lane_stride=2), window="no_lattice")
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, self._graph(rule))

    def test_wrong_stride_lattice_after_refinement_is_rejected(self):
        rule = self._rule(8, layout_types.contiguous(lane_stride=2), wrong_stride=3)
        with self.assertRaisesRegex(ValueError, "sparse padding lanes"):
            validate_root(rule, self.schemas, self._graph(rule))

    def test_overwide_compact_prefix_is_rejected(self):
        rule = self._rule(8, layout_types.group(4, lane_stride=2), extra=1)
        with self.assertRaisesRegex(ValueError, "prefix .* disagrees"):
            validate_root(rule, self.schemas, self._graph(rule))

    def test_positional_mask_cannot_be_refined(self):
        rule = self._rule(8, layout_types.contiguous(lane_stride=2), refine_positional=True)
        with self.assertRaisesRegex(ValueError, "not rooted in the root mask"):
            validate_root(rule, self.schemas, self._graph(rule))

    def _rule(self, bits, layout, count=4, window="lattice", extra=0, wrong_stride=0, refine_positional=False):
        registry = Registry({count})
        pto = ODSOps(lambda: ACTIVE_GRAPH.get(), self.schemas)
        pointer = Scalar[pto.ptr(elementType=builtin.i8, memorySpace=pto.attrs.address_space.vec)]
        vector = VReg[N, builtin.signless[bits], layout]
        offsets = VReg[N, builtin.signless[bits], layout]
        predicate = Mask[N, MaskGranularity(bits), layout]
        mask_type = physical_mask_type(bits)
        carrier = mask_carrier(MaskGranularity(bits), layout)
        kind, _, stride, slots = layout_fields(layout)
        compact = kind == "num_groups" and slots == 0 and stride != 1
        stages = stride.bit_length() - 1 if compact else 0
        full = 2048 // bits
        gather_op = "vgather2_bc" if bits == 32 else "vgather2"

        @registry.pattern(
            "pto.vmi.gather", N=(count,), name="refinement", where={('source', 'indices', 'mask'): ExactMaskedRead()}
        )
        def gather(source: pointer, indices: offsets, mask: predicate, passthru: vector) -> vector:
            part = mask[0]
            if carrier.bits != bits:
                part = pto.pbitcast(part, result=mask_type, role="view")
            if stages:
                zero = getattr(pto, f"pset_b{bits}")(pattern='PAT_ALLF',
                    result=mask_type, role="predicateSetup")
                for _ in range(stages):
                    part = getattr(pto, f"pdintlv_b{bits}")(
                        part, zero, low=mask_type, high=mask_type, role="deinterleave"
                    )[0]
            all_mask = getattr(pto, f"pset_b{bits}")(pattern='PAT_ALL',
                result=mask_type, role="predicateSetup")
            active = part
            if refine_positional or window == "positional_refine":
                prefix = getattr(pto, f"plt_b{bits}")(
                    pto.constant(value=NumericAttr(count, builtin.i32), result=builtin.i32, role="scalar"),
                    mask=mask_type,
                    scalar_out=builtin.i32,
                    role="predicateSetup",
                )[0]
                part = pto.pand(part, prefix, all_mask, result=mask_type, role="predicateSetup")
                active = pto.pbitcast(part, result=mask_type, role="view")
            lane_stride = 1 if compact else (wrong_stride or stride)
            if window not in ("prefix_only", "no_lattice") and lane_stride > 1:
                typ = builtin.signless[bits]
                zero_scalar = pto.constant(value=NumericAttr(0, typ), result=typ, role="scalar")
                index = pto.vci(zero_scalar, result=physical_vector_type(full, typ), role="semantic")
                stride_value = pto.vdup(
                    pto.constant(value=NumericAttr(lane_stride - 1, typ), result=typ, role="scalar"),
                    all_mask,
                    result=physical_vector_type(full, typ),
                    role="semantic",
                )
                residue = pto.vand(
                    index, stride_value, all_mask, result=physical_vector_type(full, typ), role="semantic"
                )
                lattice = pto.vcmps(
                    residue, zero_scalar, all_mask, cmp_mode='eq', result=mask_type, role="semantic"
                )
                active = pto.pand(active, lattice, all_mask, result=mask_type, role="predicateSetup")
            occupied = count if compact else (count - 1) * lane_stride + 1
            if window != "no_prefix":
                live = occupied + extra
                if live < full:
                    prefix = getattr(pto, f"plt_b{bits}")(
                        pto.constant(value=NumericAttr(live, builtin.i32), result=builtin.i32, role="scalar"),
                        mask=mask_type,
                        scalar_out=builtin.i32,
                        role="predicateSetup",
                    )[0]
                    active = pto.pand(active, prefix, all_mask, result=mask_type, role="predicateSetup")
            gathered = getattr(pto, gather_op)(
                source[0], indices[0], active,
                result=physical_vector_type(full, builtin.signless[bits]), role="memoryRead"
            )
            return (
                pto.vsel(
                    gathered,
                    passthru[0],
                    active,
                    result=physical_vector_type(full, builtin.signless[bits]),
                    role="semantic",
                ),
            )

        return registry.rules[0]

    def _graph(self, rule):
        return build_graph(rule, self.schemas, ACTIVE_GRAPH)

if __name__ == "__main__":
    unittest.main()
