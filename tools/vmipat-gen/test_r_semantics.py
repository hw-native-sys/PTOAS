# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""ODS graph and integer bit-level oracle for R producers and prefix indices.

Run with VMIPAT_TEST_ODS_JSON pointing at the generated PTOOps.json.
The optional VMIPAT_R_FAMILY selects one module for focused verification.
"""

import os
import re
import unittest
from contextvars import ContextVar
from pathlib import Path

from arity_contract import parse_layout, physical_parts_mask, physical_parts_vreg
from patterns import active_prefix_index, constants, create_group_mask, group_broadcast
from test_reductions_semantics import _location
from type_expansion import STORAGE_BITS
from vmipat_framework import (AttrElement, Graph, Mask, MaskSpec, N, ODSOps,
                              Registry, Scalar, VReg, VRegSpec, load_schemas)


def _width(typ):
    if typ.startswith("!pto.mask"):
        return int(re.search(r"b([0-9]+)", typ).group(1))
    return STORAGE_BITS[typ.split("x", 1)[1][:-1]]


def _parts(spec):
    if isinstance(spec, MaskSpec):
        return physical_parts_mask(spec.count, spec.granularity, spec.layout)
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(spec.count, spec.element, spec.layout, STORAGE_BITS)
    return (spec.type,)


def _evaluate(graph, inputs, attribute):
    values = dict(zip((v.name for v in graph.inputs), inputs))
    for node in graph.nodes:
        name = node.op.removeprefix("pto.").removeprefix("arith.")
        args = [values[v.name] for v in node.operands]
        attrs = dict(node.attrs)
        typ = node.results[0].type
        if name == "constant":
            attr = attrs["value"]
            out = [attribute[attr.index] if isinstance(attr, AttrElement)
                   else int(attr.text.split()[0])]
        elif name in ("maxi", "mini", "maxsi", "minui", "subi", "muli", "index_cast"):
            operations = {"maxi": max, "mini": min, "subi": lambda a, b: a - b,
                          "muli": lambda a, b: a * b,
                          "maxsi": max, "minui": min,
                          "index_cast": lambda a: ((a + 2**31) % 2**32 - 2**31)
                          if typ == "i32" else a}
            out = [operations[name](*args)]
        else:
            bits = _width(typ)
            lanes = 2048 // bits
            if name.startswith("pset_"):
                token = attrs["pattern"]
                n = lanes if token == "PAT_ALL" else (0 if token == "PAT_ALLF" else int(token[6:]))
                out = [set(range(0, n * bits // 8, bits // 8))]
            elif name.startswith("plt_"):
                n = max(0, min(lanes, args[0]))
                out = [set(range(0, n * bits // 8, bits // 8)), max(0, args[0] - lanes)]
            elif name in ("pand", "por", "pnot"):
                out = [(args[0] & args[1] if name == "pand" else
                        args[0] | args[1] if name == "por" else args[1] - args[0])]
                if len(args) == 3:
                    out[0] &= args[2]
            elif name.startswith("pintlv_"):
                step = bits // 8
                interleaved = [lane * step in source
                               for lane in range(lanes) for source in args]
                out = [{i * step for i, active in enumerate(half) if active}
                       for half in (interleaved[:lanes], interleaved[lanes:])]
            elif name.startswith("pdintlv_"):
                step = bits // 8
                joined = [lane * step in source
                          for source in args for lane in range(lanes)]
                out = [{lane * step for lane, flag in enumerate(joined[parity::2]) if flag}
                       for parity in (0, 1)]
            elif name == "pbitcast":
                out = args
            elif name == "vbitcast":
                source_bits = _width(node.operands[0].type)
                packed = sum((v % (1 << source_bits)) << (i * source_bits)
                             for i, v in enumerate(args[0]))
                out = [[(packed >> (i * bits)) % (1 << bits) for i in range(lanes)]]
            elif name == "vdup":
                value = args[0][0] if isinstance(args[0], list) else args[0]
                out = [[value % (1 << bits) if i * bits // 8 in args[1] else 0
                        for i in range(lanes)]]
            elif name == "vusqz":
                prefix = 0
                counts = []
                for lane in range(lanes):
                    counts.append(prefix)
                    prefix += int(lane * bits // 8 in args[1])
                out = [counts]
            elif name == "vci":
                out = [[(args[0] + i) % (1 << bits) for i in range(lanes)]]
            elif name == "vselr":
                # Unused output lanes can carry out-of-range indices. Keep a
                # poison marker so any such value reaching a live lane fails.
                out = [[args[0][index] if 0 <= index < len(args[0]) else None
                        for index in args[1]]]
            elif name == "vsel":
                out = [[args[0][i] if i * bits // 8 in args[2] else args[1][i] for i in range(lanes)]]
            elif name == "vcmps":
                mode = attrs["cmp_mode"]
                out = [{i * bits // 8 for i in range(lanes) if i * bits // 8 in args[2]
                        and (args[0][i] <= args[1] if mode == "le" else
                             args[0][i] < args[1] if mode == "lt" else
                             args[0][i] == args[1] if mode == "eq" else args[0][i] != args[1])}]
            elif name in ("vshrs", "vshls", "vadds", "vmuls"):
                operation = {"vshrs": lambda a, b: a >> b,
                             "vshls": lambda a, b: a << b,
                             "vadds": lambda a, b: a + b,
                             "vmuls": lambda a, b: a * b}[name]
                out = [[operation(value, args[1]) % (1 << bits)
                        if i * bits // 8 in args[2] else 0
                        for i, value in enumerate(args[0])]]
            elif name in ("vand", "vadd", "vsub"):
                out = [[((args[0][i] & args[1][i]) if name == "vand"
                         else (args[0][i] - args[1][i]) % (1 << bits) if name == "vsub"
                         else (args[0][i] + args[1][i]) % (1 << bits))
                        if i * bits // 8 in args[2] else 0 for i in range(lanes)]]
            else:
                raise ValueError(name)
        values.update((v.name, x) for v, x in zip(node.results, out))
    return [values[v.name] for v in graph.outputs]


def _mask_location(logical, count, bits, layout):
    _, _, stride, _ = parse_layout(layout)
    compact = ", ".join(f for f in layout.split(", ") if not f.startswith("lane_stride"))
    part, lane = _location(logical, count, bits * stride, compact)
    return part, lane * bits * stride // 8


class PredicateInterleaveOracleTest(unittest.TestCase):
    def test_both_halves_and_predicate_widths(self):
        from types import SimpleNamespace

        for bits in (8, 16, 32):
            step, lanes = bits // 8, 2048 // bits
            value_type = f"!pto.mask<b{bits}>"
            left, right, low, high = [SimpleNamespace(name=name, type=value_type)
                                      for name in ("lhs", "rhs", "low", "high")]
            node = SimpleNamespace(op=f"pto.pintlv_b{bits}",
                                   operands=[left, right], results=[low, high], attrs=[])
            graph = SimpleNamespace(inputs=[left, right], nodes=[node], outputs=[low, high])
            inputs = [{0, (lanes - 1) * step}, {step, (lanes // 2) * step}]
            self.assertEqual(_evaluate(graph, inputs, []),
                             [{0, 3 * step}, {step, (lanes - 2) * step}])


@unittest.skipUnless(os.environ.get("VMIPAT_TEST_ODS_JSON"), "real ODS metadata required")
class RSemanticsTest(unittest.TestCase):
    def test_all_graphs(self):
        schemas = load_schemas(Path(os.environ["VMIPAT_TEST_ODS_JSON"]))
        active = ContextVar("r_graph")
        pto = ODSOps(active.get, schemas)
        modules = ((group_broadcast, (VReg, N, pto)),
                   (create_group_mask, (Mask, Scalar, N, pto)),
                   (active_prefix_index, (VReg, Mask, N, pto)),
                   (constants, (VReg, Mask, N, pto)))
        for module, arguments in modules:
            if os.environ.get("VMIPAT_R_FAMILY", module.__name__) != module.__name__:
                continue
            registry = Registry((1, 2, 4, 8, 64, 128, 256))
            module.register(registry.pattern, *arguments)
            for rule in registry.rules:
                sources = tuple(_parts(s) for s in rule.sources)
                graph = Graph(schemas, tuple(t for s in sources for t in s))
                active.set(graph)
                graph.finish(rule.emit(graph.inputs, sources),
                             tuple(t for s in rule.results for t in _parts(s)))
                graph.cost()
                if rule.op == "pto.vmi.group_broadcast":
                    # Preserve mainline's lowering shape, not only live values:
                    # slots8 selects once per output carrier; slots1 splats
                    # source registers directly and never selects by index.
                    selects = sum(node.op == "pto.vselr" for node in graph.nodes)
                    slots1 = "slots = 1" in rule.sources[0].layout
                    self.assertEqual(selects, 0 if slots1 else len(graph.outputs),
                                     rule.pattern)
                self._check(rule, graph)
            print(module.__name__, len(registry.rules), flush=True)

    def _check(self, rule, graph):
        result = rule.results[0]
        bits = int(result.granularity[1:]) if isinstance(result, MaskSpec) else STORAGE_BITS[result.element]
        count = result.count
        attrs = dict(rule.attributes)
        scenarios = (0, 1)
        if rule.op.endswith("create_group_mask"):
            group_size = count // attrs["num_groups"]
            scenarios = sorted({-1, 0, 1, group_size // 2, group_size - 1,
                                group_size, group_size + 1, count, 2**40})
            condition = dict(rule.operand_conditions)["active_elems_per_group"]
            if isinstance(condition, int):
                scenarios = (condition,)
        checked_scenarios = 0
        for scenario in scenarios:
            attribute = [(i * 17 + 9) % (1 << bits) for i in range(count)]
            inputs = []
            if rule.op.endswith("group_broadcast"):
                source = rule.sources[0]
                inputs = [[173] * (2048 // bits) for _ in graph.inputs]
                for i in range(source.count):
                    part, lane = _location(i, source.count, bits, source.layout)
                    inputs[part][lane] = i * 19 + 7
                expected = [(i // (count // source.count)) * 19 + 7 for i in range(count)]
            elif rule.op.endswith("create_group_mask"):
                condition = dict(rule.operand_conditions)["active_elems_per_group"]
                if isinstance(condition, int) and scenario != condition:
                    continue
                if isinstance(condition, str) and condition.startswith("range:"):
                    _, lower, upper, step = condition.split(":")
                    if not int(lower) <= scenario <= int(upper) or scenario % int(step):
                        continue
                inputs = [scenario]
                size = count // attrs["num_groups"]
                # Nonconstant denotes an SSA input; scenarios are its runtime
                # values, including values truncated by native index_cast.
                active = ((scenario + 2**31) % 2**32 - 2**31
                          if condition == "nonconstant" else scenario)
                expected = [i % size < max(0, min(size, active)) for i in range(count)]
            elif rule.op.endswith("active_prefix_index"):
                inputs = [set(range(256)) for _ in graph.inputs]
                flags = [bool(scenario and i % 3 != 1) for i in range(count)]
                for i, flag in enumerate(flags):
                    part, lane = _mask_location(i, count, bits, result.layout)
                    if not flag:
                        inputs[part].discard(lane)
                expected = [sum(flags[:i]) for i in range(count)]
            elif rule.op.endswith("constant_mask"):
                attribute = [int(scenario and i % 3 != 1) for i in range(count)]
                expected = attribute
            else:
                expected = attribute
            # Splat candidates require a uniform dense attribute; arbitrary
            # per-lane data belongs to the generic candidate.
            if ("value", "dense_splat") in rule.attribute_conditions:
                attribute = [attribute[0]] * count
                expected = attribute
            condition = dict(rule.attribute_conditions).get("value", "")
            if condition.startswith("dense_bool_splat:"):
                attribute = [int(condition == "dense_bool_splat:true")] * count
                expected = attribute
            checked_scenarios += 1
            actual = _evaluate(graph, inputs, attribute)
            for i, value in enumerate(expected):
                if isinstance(result, MaskSpec):
                    part, lane = _mask_location(i, count, bits, result.layout)
                    observed = lane in actual[part]
                else:
                    part, lane = _location(i, count, bits, result.layout)
                    observed = actual[part][lane]
                self.assertEqual(observed, value, f"{rule.pattern} lane={i} scenario={scenario}")
        self.assertGreater(checked_scenarios, 0, rule.pattern)


if __name__ == "__main__":
    unittest.main()
