# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Project graph SSA edges and cost roles into shared native callbacks.

The same graph drives lowering and pricing. Recipe sharing does not merge
candidate identity, change action roles, or expand the supported domain.
"""

import json
import re
from itertools import groupby
from typing import NamedTuple

from vmipat_framework import AttrElement


def cost_signature(graph):
    """Return a hashable graph projection; dense bindings specialize at runtime."""
    if graph.dense_run_bindings:
        return None
    ids = {value: index for index, value in enumerate(graph.inputs)}
    nodes, bindings = [], []
    for node in graph.nodes:
        nodes.append((node.role, len(node.results), tuple(ids[value] for value in node.operands)))
        for _, attribute in node.attrs:
            if isinstance(attribute, AttrElement):
                bindings.append((attribute.name, attribute.index, attribute.scalar_type))
        for value in node.results:
            ids[value] = len(ids)
    return (
        len(graph.inputs),
        tuple(nodes),
        tuple(ids[value] for value in graph.outputs),
        tuple(dict.fromkeys(bindings)),
    )


def carrier_type(text):
    """AttrElement admits scalar carriers only; unsupported types fail generation."""
    floats = {"bf16": "getBF16Type", "f16": "getF16Type", "f32": "getF32Type", "f64": "getF64Type"}
    if text in floats:
        return f"b.{floats[text]}()"
    match = re.fullmatch(r"([su]?)i([1-9][0-9]*)", text)
    if match:
        sign = {"": "Signless", "s": "Signed", "u": "Unsigned"}[match[1]]
        return f"IntegerType::get(b.getContext(), {match[2]}, IntegerType::{sign})"
    raise ValueError(f"unsupported attribute carrier: {text}")


def intern(table, key):
    return table.setdefault(key, len(table))


def _array(cpp, name, values, ctype):
    if ctype in ("uint16_t", "uint32_t"):
        limit = 1 << (16 if ctype == "uint16_t" else 32)
        if any(value < 0 or value >= limit for value in values):
            raise ValueError(f"{name} exceeds {ctype} range")
    cpp.append(f"static constexpr {ctype} {name}[] = {{")
    for pos in range(0, len(values), 32):
        cpp.append(",".join(map(str, values[pos:pos + 32])) + ",")
    cpp.append("};")


class CostRecipes(NamedTuple):
    leaves: dict
    sequences: dict
    blocks: dict
    packs: dict
    shapes: dict
    checks: dict
    recipes: list


def _cost_recipes(signatures):
    leaves, sequences, blocks, packs, shapes, checks = {}, {}, {}, {}, {}, {(): 0}
    recipes = []

    for nin, nodes, outputs, bindings in signatures:
        seq, data = [], []
        for role, results, operands in nodes:
            seq.append("action" + str(intern(leaves, (role, results, len(operands)))))
            if role != "scalar":
                data.extend(operands)
        seq.append("action" + str(intern(leaves, ("return", len(outputs), 0))))
        data.extend(outputs)
        while len(seq) > 1:
            seq = [
                "sequence" + str(intern(sequences, tuple(seq[i:i + 6]))) if len(seq[i:i + 6]) > 1 else seq[i]
                for i in range(0, len(seq), 6)
            ]
        ids = tuple(intern(blocks, tuple((data[i:i + 8] + [0] * 8)[:8])) for i in range(0, len(data), 8))
        recipes.append((nin, intern(shapes, seq[0]), intern(packs, ids), intern(checks, bindings)))
    return CostRecipes(leaves, sequences, blocks, packs, shapes, checks, recipes)


def _emit_actions(cpp, leaves, sequences):
    for (role, n, count), i in leaves.items():
        cpp.append(f"static __attribute__((noinline)) void action{i}(NativeCostState& s, CostArgs& a) {{")
        if role == "return":
            cpp.append(
                f"for(unsigned i=0;i<{n};++i) {{ s.outputs.push_back(s.values[a.take()]); }}"
                if n
                else "(void)s; (void)a;"
            )
        elif role == "scalar":
            cpp.append(f"llvm::append_range(s.values,s.graph.createInputs({n}));")
        else:
            args = ",".join("s.values[a.take()]" for _ in range(count))
            kind = role[0].upper() + role[1:]
            cpp.append(
                f"llvm::append_range(s.values,s.graph.addAction(PhysicalActionKind::{kind},"
                f"s.scope,{{{args}}},s.pattern.id,{n}));"
            )
        cpp.append("}")
    for group, index in sequences.items():
        cpp.append(
            f"static __attribute__((noinline)) void sequence{index}(NativeCostState& s,CostArgs& a) {{"
            + "".join(f"{fn}(s,a);" for fn in group)
            + "}"
        )


def _emit_binding_checks(cpp, checks):
    # All bindings for a carrier share the same validator. Generated loops coalesce consecutive indices.
    cpp.append(
        "static LogicalResult checkCostBindings(unsigned id, Operation* root) { "
        "if(id==0) { return success(); } if(!root) {return failure();} Builder b(root->getContext()); switch(id) {"
    )

    for bindings, i in list(checks.items())[1:]:
        cpp.append(f"case {i}:")
        for (name, ty), group in groupby(bindings, lambda x: (x[0], x[2])):
            nums = [v[1] for v in group]
            typ = carrier_type(ty)
            for _, run in groupby(enumerate(nums), lambda pair: pair[1] - pair[0]):
                indices = [v for _, v in run]
                cpp.append(
                    f"for(unsigned j={indices[0]};j<={indices[-1]};++j) {{ "
                    f"if(failed(validateNativeCostBinding(root,{json.dumps(name)},j,{typ}))) {{return failure();}} }}"
                )
        cpp.append("return success();")
    cpp.append("default: return failure(); }}")


def render_cost(row_signatures):
    signatures, rows = {}, []
    for signature in row_signatures:
        rows.append(65535 if signature is None else signatures.setdefault(signature, len(signatures)))
    if len(signatures) >= 65535:
        raise ValueError("cost recipe index overflow")
    cpp = ["// Generated cost callbacks and their operand pools."]
    model = _cost_recipes(signatures)
    leaves, sequences, blocks, packs, shapes, checks, recipes = model
    flat = []
    offsets = []
    for pack in packs:
        offsets.append(len(flat))
        flat.extend(pack)
    _array(cpp, "costWords", [x for block in blocks for x in block] or [0], "uint16_t")
    _array(cpp, "costRefs", flat or [0], "uint32_t")
    cpp.append(
        "struct CostArgs { const uint32_t* refs; unsigned cursor=0; "
        "unsigned take(){ unsigned n=cursor++; return costWords[refs[n/8]*8+n%8]; } };"
    )
    _emit_actions(cpp, leaves, sequences)
    cpp.append("using CostFn=void(*)(NativeCostState&,CostArgs&);")
    _array(cpp, "costShapes", list(shapes), "CostFn")
    _emit_binding_checks(cpp, checks)
    _array(cpp, "nativeCostRows", rows, "uint16_t")
    _array(cpp, "nativeCostInputs", [r[0] for r in recipes], "uint16_t")
    _array(cpp, "recipeShape", [r[1] for r in recipes], "uint16_t")
    _array(cpp, "recipeOffset", [offsets[r[2]] for r in recipes], "uint32_t")
    _array(cpp, "recipeCheck", [r[3] for r in recipes], "uint16_t")
    cpp.append(
        "static LogicalResult emitNativeCost(unsigned r, NativeCostState& s) { "
        "if(r >= std::size(nativeCostInputs) || s.values.size()!=nativeCostInputs[r] || "
        "failed(checkCostBindings(recipeCheck[r],s.root))) {return failure();} "
        "CostArgs a{costRefs+recipeOffset[r]}; costShapes[recipeShape[r]](s,a);return success();}"
    )
    return "\n".join(cpp) + "\n"
