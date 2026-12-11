# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# RUN: %python %s
# RUN: %python %s --tool pto-test-opt

"""Focused tests for ODS-derived VMIPAT representation-boundary metadata.

The marker is the sole semantic authority.  These tests pin the generic
translation from ODS schema to a sorted root-name table, the memory-effect
guard, the empty-table contract, and (when an ODS JSON is supplied) the current
catalog's representation-boundary markers.
"""

import argparse
import shutil
import sys
import unittest
from types import SimpleNamespace
from pathlib import Path

from framework.model.spec_layouts import layouts as layout_types, LayoutKind
from framework.model.spec_types import builtin

from framework.codegen.layout_metadata import (
    REPRESENTATION_BOUNDARY_TRAIT, classify_representation_boundary_roots,
    render_representation_metadata, representation_boundary_roots,
    schema_has_representation_boundary,
)
from vmipat_framework import N, OpSchema, Rule, VRegSpec, load_schemas

ODS_JSON = None


def _resolve_ods_json(args):
    if args.ods_json is not None:
        return args.ods_json
    if not args.tool:
        return None
    tool = shutil.which(args.tool)
    if tool is None:
        raise ValueError("pto-test-opt is missing")
    return Path(tool).resolve().parents[2] / "vmipat/PTOOps.json"


def schema(name, *, marked=False, pure=True):
    traits = frozenset({REPRESENTATION_BOUNDARY_TRAIT} if marked else ())
    return OpSchema(name, (), (), (), 0, pure, traits)


def rule(root, pattern, count=4):
    return Rule(pattern=pattern, op=root, count=count,
                sources=(VRegSpec(N, builtin.f32, layout_types.contiguous()),),
                results=(VRegSpec(N, builtin.f32, layout_types.contiguous()),),
                lowering=None)


class SchemaClassificationTest(unittest.TestCase):
    def test_marker_on_pure_schema_is_true(self):
        self.assertTrue(schema_has_representation_boundary(
            schema("pto.vmi.test", marked=True)))

    def test_marker_absent_is_false(self):
        self.assertFalse(schema_has_representation_boundary(
            schema("pto.vmi.test")))

    def test_marker_on_memory_effect_schema_fails_closed(self):
        with self.assertRaises(ValueError):
            schema_has_representation_boundary(
                schema("pto.vmi.test", marked=True, pure=False))

    def test_conservative_boundary_checks_every_alternative(self):
        root = "pto.vmi.test"
        rules = [rule(root, "pure"), rule(root, "effectful")]
        schemas = {root: schema(root, marked=True, pure=False),
                   "pto.pure": schema("pto.pure"),
                   "pto.read": schema("pto.read", pure=False)}

        def build_graph(candidate, schemas):
            op = "pto.pure" if candidate.pattern == "pure" else "pto.read"
            return SimpleNamespace(nodes=[SimpleNamespace(op=op)]), None, None, None

        self.assertEqual(representation_boundary_roots(
            rules[:1], schemas, build_graph=build_graph), [root])
        with self.assertRaisesRegex(ValueError, "effectful graph"):
            representation_boundary_roots(rules, schemas, build_graph=build_graph)
        with self.assertRaisesRegex(ValueError, "physical graph proof"):
            representation_boundary_roots(rules[:1], schemas)

    def test_classification_is_per_root(self):
        rules = [rule("pto.vmi.test", "a"), rule("pto.vmi.test", "b"),
                 rule("pto.vmi.plain", "c")]
        schemas = {
            "pto.vmi.test": schema("pto.vmi.test", marked=True),
            "pto.vmi.plain": schema("pto.vmi.plain"),
        }
        self.assertEqual(representation_boundary_roots(rules, schemas),
                         ["pto.vmi.test"])

    def test_generated_root_without_schema_fails_closed(self):
        with self.assertRaises(ValueError):
            classify_representation_boundary_roots(
                [rule("pto.vmi.missing", "a")], {})

    def test_multiple_marked_roots_are_sorted(self):
        rules = [rule("pto.vmi.zeta", "a"), rule("pto.vmi.alpha", "b"),
                 rule("pto.vmi.plain", "c")]
        schemas = {
            "pto.vmi.zeta": schema("pto.vmi.zeta", marked=True),
            "pto.vmi.alpha": schema("pto.vmi.alpha", marked=True),
            "pto.vmi.plain": schema("pto.vmi.plain"),
        }
        self.assertEqual(representation_boundary_roots(rules, schemas),
                         ["pto.vmi.alpha", "pto.vmi.zeta"])


class RenderTest(unittest.TestCase):
    def test_empty_table_has_a_sentinel_and_zero_count(self):
        text = render_representation_metadata([])
        self.assertIn("kVMIPATRepresentationBoundaryRootCount = 0;", text)
        self.assertIn("__vmipat_no_representation_boundary_root__", text)

    def test_one_root_table(self):
        text = render_representation_metadata(["pto.vmi.vselr"])
        self.assertIn('"pto.vmi.vselr",', text)
        self.assertIn("kVMIPATRepresentationBoundaryRootCount = 1;", text)

    def test_unsorted_or_duplicate_roots_fail_closed(self):
        with self.assertRaises(ValueError):
            render_representation_metadata(["pto.vmi.zeta", "pto.vmi.alpha"])
        with self.assertRaises(ValueError):
            render_representation_metadata(["pto.vmi.vselr", "pto.vmi.vselr"])

    def test_non_string_root_fails_closed(self):
        with self.assertRaises(ValueError):
            render_representation_metadata([1])


class CurrentOdsCatalogTest(unittest.TestCase):
    """When an ODS JSON is supplied, check representative boundary and hard-layout roots."""

    @classmethod
    def setUpClass(cls):
        cls.schemas = load_schemas(ODS_JSON) if ODS_JSON else None

    def test_implicit_register_effects_do_not_imply_purity(self):
        if self.schemas is None:
            self.skipTest("no --ods-json supplied")
        stateful = self.schemas["pto.vsqz"]
        self.assertTrue(stateful.has_only_implicit_register_effects)
        self.assertFalse(stateful.is_pure)
        self.assertFalse(self.schemas["pto.vsts"].has_only_implicit_register_effects)

    def test_exact_read_footprint_is_declared_in_ods(self):
        if self.schemas is None:
            self.skipTest("no --ods-json supplied")
        for root in ("pto.vgather2", "pto.vgather2_bc"):
            self.assertTrue(self.schemas[root].has_exact_masked_element_reads)
        self.assertFalse(self.schemas["pto.vlds"].has_exact_masked_element_reads)
        self.assertFalse(self.schemas["pto.vsqz"].has_exact_masked_element_reads)

    def test_storage_views_are_declared_in_ods(self):
        if self.schemas is None:
            self.skipTest("no --ods-json supplied")
        for root in ("pto.vbitcast", "pto.pbitcast"):
            self.assertTrue(self.schemas[root].is_register_storage_view)
        self.assertFalse(self.schemas["pto.vcvt"].is_register_storage_view)

    def test_declared_boundaries_and_memory_guard(self):
        if self.schemas is None:
            self.skipTest("no --ods-json supplied")
        for root in ("pto.vmi.vselr", "pto.vmi.extf", "pto.vmi.vadds"):
            with self.subTest(root=root):
                self.assertTrue(schema_has_representation_boundary(
                    self.schemas[root]))
        self.assertFalse(schema_has_representation_boundary(
            self.schemas["pto.vmi.vadd"]))
        self.assertFalse(schema_has_representation_boundary(
            self.schemas["pto.vmi.load"]))


def main():
    global ODS_JSON
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ods-json", type=Path)
    parser.add_argument("--tool")
    args, remaining = parser.parse_known_args()
    ODS_JSON = _resolve_ods_json(args)
    unittest.main(argv=[sys.argv[0], *remaining])


if __name__ == "__main__":
    main()
