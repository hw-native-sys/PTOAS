#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Scratch vmipat graph compiler; imports neither PTODSL nor MLIR bindings."""

import argparse
import inspect
import json
import keyword
import sys
from dataclasses import dataclass
from pathlib import Path


SOURCE_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(SOURCE_ROOT / "tools/ptodsl-vmi-pattern-gen"))
from ptodsl_vmi_type_expansion import expand_vreg  # noqa: E402


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    optional: bool
    variadic: bool


@dataclass(frozen=True)
class OpSchema:
    name: str
    operands: tuple
    attrs: tuple
    results: tuple
    regions: int


def load_schemas(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    schemas = {}
    for record in records.values():
        if not isinstance(record, dict) or "Op" not in record.get("!superclasses", ()):
            continue
        dialect = records[record["opDialect"]["def"]]["name"]
        name = f"{dialect}.{record['opName']}"

        def fields(dag):
            result = []
            for reference, field_name in record[dag]["args"]:
                bases = records[reference["def"]]["!superclasses"]
                if "TypeConstraint" in bases:
                    kind = "value"
                elif "AttrConstraint" in bases:
                    kind = "attr"
                else:
                    raise ValueError(f"unsupported ODS field {name}.{field_name}: {bases}")
                result.append(Field(field_name, kind, "OptionalAttr" in bases,
                                    "Variadic" in bases or "VariadicOfVariadic" in bases))
            return result

        arguments = fields("arguments")
        results = fields("results")
        if any(field.kind != "value" for field in results):
            raise ValueError(f"non-value ODS result in {name}")
        schemas[name] = OpSchema(name, tuple(f for f in arguments if f.kind == "value"),
                                 tuple(f for f in arguments if f.kind == "attr"), tuple(results),
                                 len(record["regions"]["args"]))
    return schemas


def python_name(op_name):
    return ".".join(part + "_" if keyword.iskeyword(part) else part
                    for part in op_name.split("."))


def ods_signature(schema):
    positional = [inspect.Parameter(field.name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                  for field in schema.operands]
    keywords = [inspect.Parameter(field.name, inspect.Parameter.KEYWORD_ONLY,
                                  default=None if field.optional else inspect.Parameter.empty)
                for field in schema.attrs + schema.results]
    if schema.regions:
        keywords.append(inspect.Parameter("regions", inspect.Parameter.KEYWORD_ONLY))
    keywords.append(inspect.Parameter("role", inspect.Parameter.KEYWORD_ONLY))
    return inspect.Signature(positional + keywords)


@dataclass(frozen=True)
class Value:
    name: str
    type: str


@dataclass(frozen=True)
class Node:
    op: str
    operands: tuple
    attrs: tuple
    results: tuple
    role: str


class ODSOps:
    """Expose every ODS op as a Python call; the graph handles SSA recording."""

    def __init__(self, graph, schemas, prefix="pto"):
        self.graph = graph
        self.schemas = schemas
        self.prefix = prefix
        schema = schemas.get(prefix)
        if schema is not None:
            self.__signature__ = ods_signature(schema)

    def __getattr__(self, member):
        canonical = member[:-1] if member.endswith("_") and keyword.iskeyword(member[:-1]) else member
        name = f"{self.prefix}.{canonical}"
        if name not in self.schemas and not any(op.startswith(name + ".") for op in self.schemas):
            raise AttributeError(f"no ODS operation {name}")
        return ODSOps(self.graph, self.schemas, name)

    def __call__(self, *args, role, **named):
        name = self.prefix
        schema = self.schemas.get(name)
        if schema is None:
            raise TypeError(f"{name} is an ODS namespace, not an op")
        if schema.regions:
            raise NotImplementedError(f"region-bearing op needs nested graph support: {name}")
        if any(field.variadic for field in schema.operands + schema.results):
            raise NotImplementedError(f"variadic op needs segment support: {name}")
        if len(args) > len(schema.operands):
            raise TypeError(f"too many operands for {name}")
        operands = dict(zip((field.name for field in schema.operands), args))
        for field in schema.operands[len(args):]:
            if field.name not in named:
                raise TypeError(f"missing operand {name}.{field.name}")
            operands[field.name] = named.pop(field.name)
        if any(field.name in named for field in schema.operands[:len(args)]):
            raise TypeError(f"duplicate operand for {name}")
        for field in schema.results:
            if field.name not in named:
                raise TypeError(f"missing result type {name}.{field.name}")
        result_types = tuple(named.pop(field.name) for field in schema.results)
        attrs = {field.name: named.pop(field.name)
                 for field in schema.attrs if field.name in named}
        if named:
            raise TypeError(f"unknown ODS fields for {name}: {sorted(named)}")
        values = self.graph.emit(name, operands=operands, attrs=attrs,
                                 result_types=result_types, role=role)
        return values[0] if len(values) == 1 else values


class Graph:
    def __init__(self, schemas, inputs):
        self.schemas = schemas
        self.inputs = tuple(Value(f"%arg{index}", typ) for index, typ in enumerate(inputs))
        self.nodes = []
        self.outputs = ()

    def emit(self, name, *, operands, attrs, result_types, role):
        schema = self.schemas[name]
        expected_operands = {field.name for field in schema.operands}
        required_attrs = {field.name for field in schema.attrs if not field.optional}
        accepted_attrs = {field.name for field in schema.attrs}
        if set(operands) != expected_operands or not required_attrs <= set(attrs) <= accepted_attrs:
            raise ValueError(f"ODS bindings disagree for {name}: {operands.keys()}, {attrs.keys()}")
        if len(result_types) != len(schema.results) or any(field.variadic for field in schema.results):
            raise ValueError(f"unsupported result arity for {name}")
        ordered_operands = tuple(operands[field.name] for field in schema.operands)
        if any(not isinstance(value, Value) for value in ordered_operands):
            raise TypeError(f"non-SSA operand for {name}")
        serial = sum(len(node.results) for node in self.nodes)
        results = tuple(Value(f"%v{serial + index}", typ)
                        for index, typ in enumerate(result_types))
        self.nodes.append(Node(name, ordered_operands, tuple(sorted(attrs.items())), results, role))
        return results

    def finish(self, outputs):
        self.outputs = tuple(outputs)
        defined = set(self.inputs)
        for node in self.nodes:
            if any(value not in defined for value in node.operands):
                raise ValueError(f"undefined SSA operand in {node.op}")
            defined.update(node.results)
        if not self.outputs or any(value not in defined for value in self.outputs):
            raise ValueError("undefined or empty result list")
        live = set(self.outputs)
        for node in reversed(self.nodes):
            if any(value in live for value in node.results):
                live.update(node.operands)
            else:
                raise ValueError(f"dead physical node: {node.op}")

    def cost(self):
        counts = {key: 0 for key in ("instructionTotal", "semantic", "predicateSetup",
                                     "interleave", "deinterleave", "unpack", "pack", "merge")}
        for node in self.nodes:
            if node.role not in counts or node.role == "instructionTotal":
                raise ValueError(f"invalid cost role: {node.role}")
            counts["instructionTotal"] += 1
            counts[node.role] += 1
        return counts

    def mlir(self, pattern):
        arguments = ", ".join(f"{value.name}: {value.type}" for value in self.inputs)
        return_types = ", ".join(value.type for value in self.outputs)
        lines = ["module {", f"  func.func @fragment_{pattern}({arguments}) -> ({return_types}) {{"]
        for node in self.nodes:
            results = ", ".join(value.name for value in node.results)
            operands = ", ".join(value.name for value in node.operands)
            attrs = (" {" + ", ".join(f'{key} = "{value}"' for key, value in node.attrs) + "}"
                     if node.attrs else "")
            input_types = ", ".join(value.type for value in node.operands)
            output_types = ", ".join(value.type for value in node.results)
            lines.append(f'    {results} = "{node.op}"({operands}){attrs} '
                         f": ({input_types}) -> ({output_types})")
        outputs = ", ".join(value.name for value in self.outputs)
        lines.extend((f"    return {outputs} : {return_types}", "  }", "}"))
        return "\n".join(lines) + "\n"


def logical_type(count, element, layout):
    return f"!pto.vmi.vreg<{count}x{element}, #pto.vmi.layout<{layout}>>"


def make_vcvt(schemas):
    source = logical_type(256, "f16", "contiguous")
    result = logical_type(256, "f32", "deinterleaved = 2")
    graph = Graph(schemas, expand_vreg(256, "f16", "contiguous"))
    pto = ODSOps(graph, schemas)
    mask = pto.pset_b16(pattern="PAT_ALL", result="!pto.mask<b16>", role="predicateSetup")
    result_types = expand_vreg(256, "f32", "deinterleaved = 2")
    outputs = tuple(pto.vcvt(part, mask, result=result_types[0], part=selector,
                             role="semantic")
                    for selector in ("EVEN", "ODD") for part in graph.inputs)
    graph.finish(outputs)
    if tuple(value.type for value in graph.outputs) != result_types:
        raise ValueError("vcvt output ports disagree with physical type expansion")
    return "cvt_f16_to_f32_c_d2_256", "pto.vmi.vcvt", source, (result,), graph


def make_split(schemas):
    source = logical_type(256, "f32", "contiguous")
    result = logical_type(64, "f32", "contiguous")
    graph = Graph(schemas, expand_vreg(256, "f32", "contiguous"))
    pto = ODSOps(graph, schemas)

    def dintlv(lhs, rhs):
        return pto.vdintlv(lhs, rhs, low=lhs.type, high=rhs.type, role="semantic")

    a = dintlv(graph.inputs[0], graph.inputs[1])
    b = dintlv(graph.inputs[2], graph.inputs[3])
    c = dintlv(a[0], b[0])
    d = dintlv(a[1], b[1])
    graph.finish((c[0], d[0], c[1], d[1]))
    if tuple(value.type for value in graph.outputs) != expand_vreg(64, "f32", "contiguous") * 4:
        raise ValueError("split output ports disagree with physical type expansion")
    return "split4_f32_c_256", "pto.vmi.channel_split", source, (result,) * 4, graph


def check_root(schemas, name, results):
    schema = schemas[name]
    if len(schema.operands) != 1 or any(not field.optional for field in schema.attrs):
        raise ValueError(f"unsupported root schema: {name}")
    if len(schema.results) != 1 or (len(results) != 1 and not schema.results[0].variadic):
        raise ValueError(f"root result arity disagrees with ODS: {name}")


def catalog_entry(pattern, op, source, results, graph):
    if len(set(results)) != 1:
        raise ValueError("catalog row cannot encode heterogeneous result types")
    cost = graph.cost()
    numbers = (cost[key] for key in ("instructionTotal", "semantic", "predicateSetup",
                                     "interleave", "deinterleave", "unpack", "pack", "merge"))
    fields = [json.dumps(op), json.dumps(pattern), json.dumps(source), json.dumps(results[0]),
              str(len(results)), '""', '""', '""']
    fields.extend(str(number) for number in numbers)
    fields.append(json.dumps(",".join(node.role for node in graph.nodes)))
    fields.append(f'R"VMI_PATTERN({graph.mlir(pattern)})VMI_PATTERN"')
    return "    {\n" + "\n".join(f"        {field}," for field in fields[:-1]) + \
           f"\n        {fields[-1]}\n" + "    },\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ods-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    schemas = load_schemas(args.ods_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    api = ODSOps(Graph(schemas, ()), schemas)
    signatures = {python_name(name): str(ods_signature(schema))
                  for name, schema in sorted(schemas.items())}
    (args.out_dir / "vmipat-ods-api.json").write_text(
        json.dumps(signatures, indent=2) + "\n", encoding="utf-8")
    print(f"ODS_API names={len(signatures)} region_ops={sum(bool(s.regions) for s in schemas.values())} "
          f"variadic_ops={sum(any(f.variadic for f in s.operands + s.results) for s in schemas.values())}")
    for name in ("pset_b16", "vcvt", "vdintlv"):
        print(f"ODS_API_SIG pto.{name}{inspect.signature(getattr(api, name))}")
    rows = []
    entries = []
    for pattern, op, source, results, graph in (make_vcvt(schemas), make_split(schemas)):
        check_root(schemas, op, results)
        (args.out_dir / f"{pattern}.mlir").write_text(graph.mlir(pattern), encoding="utf-8")
        rows.append({"pattern": pattern, "op": op, "source": source, "results": results,
                     "sourceParts": [value.type for value in graph.inputs],
                     "resultParts": [value.type for value in graph.outputs],
                     "nodes": [{"op": node.op, "inputs": [v.name for v in node.operands],
                                "outputs": [v.name for v in node.results], "role": node.role,
                                "attrs": dict(node.attrs)} for node in graph.nodes],
                     "cost": graph.cost()})
        entries.append(catalog_entry(pattern, op, source, results, graph))
        print(f"VMIPAT_OK {pattern}: inputs={len(graph.inputs)} outputs={len(graph.outputs)} "
              f"nodes={len(graph.nodes)} cost={graph.cost()}")
    (args.out_dir / "vmipat-trial.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    header = "// Scratch vmipat catalog projection. Not a product build input.\n"
    (args.out_dir / "vmipat-trial.inc").write_text(
        header + "inline constexpr VMIPTODSLTrialPattern kVMIPTODSLTrialPatterns[] = {\n" +
        "".join(entries) + "};\n", encoding="utf-8")
    for count in (0, 3, 130, 512):
        try:
            expand_vreg(count, "f16", "contiguous")
        except ValueError:
            continue
        raise ValueError(f"illegal count accepted: {count}")
    print("VMIPAT_INVALID_COUNTS_REJECTED 0,3,130,512")


if __name__ == "__main__":
    main()
