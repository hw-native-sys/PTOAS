# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent exact-masked-read contract tests.

Run with the vmipat-gen tree under review as the first argument:

    python3 test_read_contract_independent.py <vmipat-gen-dir>

The tests build minimal physical graphs directly, so they do not depend on any
pattern module or on the candidate's own unit test file.  Categories:

* positive: bounded prefix, full part, one/two-level punpack projection,
  ppack inverse projection, interval conjunction, all-active data no-op;
* malformed rejection: prefix result choice, plt/pset op-type mismatch,
  root path merge, pack granularity, provenance, all-active execution.

Expected results are the same for a sound validator; the candidate is run
against both the parent tree and the corrected tree to expose differences.
"""

import sys
import unittest
from contextvars import ContextVar

GEN = sys.argv.pop(1)
sys.path.insert(0, GEN)

from vmipat_framework import (  # noqa: E402
    AttrLiteral, ExactMaskedRead, Field, Graph, Mask, ODSOps, OpSchema,
    Registry, Scalar, VReg,
)
from vmipat_gen import (  # noqa: E402
    physical_part_types, physical_source_groups, validate_root,
)


def _value(name, variadic=False):
    return Field(name, "value", False, variadic)


def _schema(name, operands, attrs=(), results=("result",), pure=False):
    return OpSchema(name, tuple(_value(o) for o in operands),
                    tuple(Field(a, "attr", True, False) for a in attrs),
                    tuple(_value(r) for r in results), 0, pure)


def _schemas():
    return {
        "pto.vmi.gather": _schema(
            "pto.vmi.gather", ("source", "indices", "mask", "passthru")),
        "pto.constant": _schema("pto.constant", (), attrs=("value",), pure=True),
        "pto.plt_b8": _schema("pto.plt_b8", ("scalar",),
                              results=("mask", "scalar_out"), pure=True),
        "pto.plt_b16": _schema("pto.plt_b16", ("scalar",),
                               results=("mask", "scalar_out"), pure=True),
        "pto.plt_b32": _schema("pto.plt_b32", ("scalar",),
                               results=("mask", "scalar_out"), pure=True),
        "pto.pset_b8": _schema("pto.pset_b8", (), attrs=("pattern",), pure=True),
        "pto.pset_b16": _schema("pto.pset_b16", (), attrs=("pattern",), pure=True),
        "pto.pset_b32": _schema("pto.pset_b32", (), attrs=("pattern",), pure=True),
        "pto.pand": _schema("pto.pand", ("src0", "src1", "mask"), pure=True),
        "pto.pnot": _schema("pto.pnot", ("src0", "mask"), pure=True),
        "pto.punpack": _schema("pto.punpack", ("input",), attrs=("part",),
                               pure=True),
        "pto.ppack": _schema("pto.ppack", ("input",), attrs=("part",),
                             pure=True),
        "pto.pbitcast": _schema("pto.pbitcast", ("input",), pure=True),
        "pto.vgather2_bc": _schema("pto.vgather2_bc",
                                   ("source", "offsets", "mask")),
        "pto.vsel": _schema("pto.vsel", ("src0", "src1", "mask"), pure=True),
    }


ACTIVE = ContextVar("independent_read_contract")


# (kind, count, root bits, result lanes, result element, mask source count)
_CASES = {
    "valid_bounded": (1, 32, 64, "i32", None),
    "valid_full": (64, 32, 64, "i32", None),
    "valid_all_active_data": (64, 32, 64, "i32", None),
    "valid_proj1": (8, 8, 128, "i16", None),
    "valid_proj2": (8, 8, 64, "i32", None),
    "valid_interval": (8, 8, 128, "i16", None),
    "valid_ppack": (128, 16, 256, "i8", None),
    "bad_scalar_prefix": (1, 32, 64, "i32", None),
    "bad_plt_op_type": (1, 32, 64, "i32", None),
    "bad_pset_op_type": (1, 32, 64, "i32", None),
    "bad_exec_none": (1, 32, 64, "i32", None),
    "bad_root_as_exec": (1, 32, 64, "i32", None),
    "bad_diff_paths": (8, 8, 128, "i16", None),
    "bad_diff_parts": (256, 16, 64, "i32", 256),
    "bad_unpack_same": (8, 8, 256, "i8", None),
    "bad_unpack_skip": (8, 8, 64, "i32", None),
    "bad_ppack_wrong": (8, 8, 128, "i16", None),
    "bad_bitcast_change": (8, 8, 128, "i16", None),
    "bad_no_root": (1, 32, 64, "i32", None),
    "bad_unrelated_data": (1, 32, 64, "i32", None),
    "bad_pnot_type": (1, 32, 64, "i32", None),
    "bad_pbitcast_all_active_change": (1, 16, 128, "i16", None),
    "bad_punpack_all_active_skip": (1, 32, 64, "i32", None),
}


def _make_case(kind):
    count, bits, lanes, element, mask_count = _CASES[kind]
    schemas = _schemas()
    registry = Registry({count})
    pto = ODSOps(lambda: ACTIVE.get(), schemas)
    pointer = Scalar["!pto.ptr<i32, ub>"]
    vector = VReg[lanes, element, "contiguous"]
    predicate = Mask[count if mask_count is None else mask_count,
                     f"b{bits}", "contiguous"]
    m8, m16, m32 = "!pto.mask<b8>", "!pto.mask<b16>", "!pto.mask<b32>"

    def all_active(mask_bits, pattern="PAT_ALL"):
        return getattr(pto, f"pset_b{mask_bits}")(
            pattern=pattern, result=f"!pto.mask<b{mask_bits}>",
            role="predicateSetup")

    def prefix(mask_bits, live, op_bits=None):
        op_bits = mask_bits if op_bits is None else op_bits
        return getattr(pto, f"plt_b{op_bits}")(
            pto.constant(value=AttrLiteral(f"{live} : i32"), result="i32",
                         role="scalar"),
            mask=f"!pto.mask<b{mask_bits}>", scalar_out="i32",
            role="predicateSetup")

    @registry.pattern("pto.vmi.gather", N=(count,), name=kind,
                      where={"source,indices,mask": ExactMaskedRead()})
    def gather(source: pointer, indices: vector, mask: predicate,
               passthru: vector) -> vector:
        root = mask[0]
        if kind == "valid_bounded":
            active = pto.pand(root, prefix(32, 1)[0], all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "valid_full":
            active = root
        elif kind == "valid_all_active_data":
            active = pto.pand(root, all_active(32), all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "valid_proj1":
            p16 = pto.punpack(root, part="LOWER", result=m16,
                              role="predicateSetup")
            active = pto.pand(p16, prefix(16, 8)[0], all_active(16),
                              result=m16, role="predicateSetup")
        elif kind == "valid_proj2":
            p16 = pto.punpack(root, part="LOWER", result=m16,
                              role="predicateSetup")
            p32 = pto.punpack(p16, part="LOWER", result=m32,
                              role="predicateSetup")
            active = pto.pand(p32, prefix(32, 8)[0], all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "valid_interval":
            a16 = all_active(16)
            p16 = pto.punpack(root, part="LOWER", result=m16,
                              role="predicateSetup")
            bound = pto.pand(p16, prefix(16, 8)[0], a16, result=m16,
                             role="predicateSetup")
            interval = prefix(16, 32)[0]
            active = pto.pand(bound, interval, a16, result=m16,
                              role="predicateSetup")
        elif kind == "valid_ppack":
            packed = pto.ppack(root, part="LOWER", result=m8,
                               role="predicateSetup")
            active = pto.pand(packed, prefix(8, 128)[0], all_active(8),
                              result=m8, role="predicateSetup")
        elif kind == "bad_scalar_prefix":
            active = pto.pand(root, prefix(32, 1)[1], all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "bad_plt_op_type":
            active = pto.pand(root, prefix(32, 1, op_bits=8)[0], all_active(32),
                              result=m32, role="predicateSetup")
        elif kind == "bad_pset_op_type":
            wrong = pto.pset_b8(pattern="PAT_ALL", result=m32,
                                role="predicateSetup")
            active = pto.pand(root, prefix(32, 1)[0], wrong, result=m32,
                              role="predicateSetup")
        elif kind == "bad_exec_none":
            active = pto.pand(root, prefix(32, 1)[0],
                              all_active(32, pattern="PAT_NONE"), result=m32,
                              role="predicateSetup")
        elif kind == "bad_root_as_exec":
            active = pto.pand(prefix(32, 1)[0], all_active(32), root, result=m32,
                              role="predicateSetup")
        elif kind == "bad_diff_paths":
            a16 = all_active(16)
            lower = pto.punpack(root, part="LOWER", result=m16,
                                role="predicateSetup")
            higher = pto.punpack(root, part="HIGHER", result=m16,
                                 role="predicateSetup")
            active = pto.pand(lower, higher, a16, result=m16,
                              role="predicateSetup")
        elif kind == "bad_diff_parts":
            a16 = all_active(16)
            first = pto.punpack(mask[0], part="LOWER", result=m32,
                                role="predicateSetup")
            second = pto.punpack(mask[1], part="LOWER", result=m32,
                                 role="predicateSetup")
            active = pto.pand(first, second, all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "bad_unpack_same":
            active = pto.punpack(root, part="LOWER", result=m8,
                                 role="predicateSetup")
        elif kind == "bad_unpack_skip":
            active = pto.punpack(root, part="LOWER", result=m32,
                                 role="predicateSetup")
        elif kind == "bad_ppack_wrong":
            active = pto.ppack(root, part="LOWER", result=m16,
                               role="predicateSetup")
        elif kind == "bad_bitcast_change":
            active = pto.pbitcast(root, result=m16, role="predicateSetup")
        elif kind == "bad_no_root":
            active = pto.pand(all_active(32), prefix(32, 1)[0], all_active(32), result=m32,
                              role="predicateSetup")
        elif kind == "bad_unrelated_data":
            active = pto.pand(root, all_active(32, pattern="PAT_NONE"), all_active(32),
                              result=m32, role="predicateSetup")
        elif kind == "bad_pbitcast_all_active_change":
            a16 = all_active(16)
            inner = pto.pand(root, prefix(16, 1)[0], a16, result=m16,
                             role="predicateSetup")
            bad = pto.pbitcast(all_active(8), result=m16,
                               role="predicateSetup")
            active = pto.pand(inner, bad, a16, result=m16,
                              role="predicateSetup")
        elif kind == "bad_punpack_all_active_skip":
            a32 = all_active(32)
            inner = pto.pand(root, prefix(32, 1)[0], a32, result=m32,
                             role="predicateSetup")
            bad = pto.punpack(all_active(8), part="LOWER", result=m32,
                              role="predicateSetup")
            active = pto.pand(inner, bad, a32, result=m32,
                              role="predicateSetup")
        elif kind == "bad_pnot_type":
            seed = all_active(32)
            inner = pto.pand(root, prefix(32, 1)[0], seed, result=m32,
                             role="predicateSetup")
            bad_seed = pto.pset_b8(pattern="PAT_ALL", result=m32,
                                   role="predicateSetup")
            wrong = pto.pnot(seed, bad_seed, result=m32,
                             role="predicateSetup")
            active = pto.pand(inner, wrong, all_active(32), result=m32,
                              role="predicateSetup")
        else:
            raise ValueError(kind)
        physical = f"!pto.vreg<{lanes}x{element}>"
        loaded = pto.vgather2_bc(source[0], indices[0], active,
                                 result=physical, role="memoryRead")
        return (pto.vsel(loaded, passthru[0], active, result=physical,
                         role="semantic"),)

    rule = registry.rules[0]
    groups = physical_source_groups(rule)
    parts = tuple(part for group in groups for part in group)
    result_parts = tuple(part for spec in rule.results
                         for part in physical_part_types(spec, rule.count))
    graph = Graph(schemas, parts)
    token = ACTIVE.set(graph)
    try:
        outputs = rule.emit(graph.inputs, groups)
    finally:
        ACTIVE.reset(token)
    graph.finish(outputs, result_parts)
    return rule, schemas, graph


class IndependentExactMaskedReadTest(unittest.TestCase):
    def _validate(self, kind):
        rule, schemas, graph = _make_case(kind)
        validate_root(rule, schemas, graph)

    def test_valid_bounded(self):
        self._validate("valid_bounded")

    def test_valid_full(self):
        self._validate("valid_full")

    def test_valid_all_active_data(self):
        self._validate("valid_all_active_data")

    def test_valid_one_level_projection(self):
        self._validate("valid_proj1")

    def test_valid_two_level_projection(self):
        self._validate("valid_proj2")

    def test_valid_interval_conjunction(self):
        self._validate("valid_interval")

    def test_valid_ppack_inverse_projection(self):
        self._validate("valid_ppack")

    def test_reject_plt_scalar_result_used_as_mask(self):
        with self.assertRaises(ValueError):
            self._validate("bad_scalar_prefix")

    def test_reject_plt_op_granularity_mismatch(self):
        with self.assertRaises(ValueError):
            self._validate("bad_plt_op_type")

    def test_reject_pset_op_granularity_mismatch(self):
        with self.assertRaises(ValueError):
            self._validate("bad_pset_op_type")

    def test_reject_non_pat_all_execution(self):
        with self.assertRaises(ValueError):
            self._validate("bad_exec_none")

    def test_reject_root_as_execution_predicate(self):
        with self.assertRaises(ValueError):
            self._validate("bad_root_as_exec")

    def test_reject_mismatched_projection_paths(self):
        with self.assertRaises(ValueError):
            self._validate("bad_diff_paths")

    def test_reject_projection_merge_across_parts(self):
        with self.assertRaises(ValueError):
            self._validate("bad_diff_parts")

    def test_reject_same_granularity_unpack(self):
        with self.assertRaises(ValueError):
            self._validate("bad_unpack_same")

    def test_reject_skipped_pack_granularity(self):
        with self.assertRaises(ValueError):
            self._validate("bad_unpack_skip")

    def test_reject_wrong_ppack_direction(self):
        with self.assertRaises(ValueError):
            self._validate("bad_ppack_wrong")

    def test_reject_changing_granularity_bitcast(self):
        with self.assertRaises(ValueError):
            self._validate("bad_bitcast_change")

    def test_reject_mask_without_root(self):
        with self.assertRaises(ValueError):
            self._validate("bad_no_root")

    def test_reject_unrelated_pat_none_data_operand(self):
        with self.assertRaises(ValueError):
            self._validate("bad_unrelated_data")

    def test_reject_pnot_operand_type_mismatch(self):
        with self.assertRaises(ValueError):
            self._validate("bad_pnot_type")

    def test_reject_changing_bitcast_of_all_active_seed(self):
        with self.assertRaises(ValueError):
            self._validate("bad_pbitcast_all_active_change")

    def test_reject_skipped_unpack_of_all_active_seed(self):
        with self.assertRaises(ValueError):
            self._validate("bad_punpack_all_active_skip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
