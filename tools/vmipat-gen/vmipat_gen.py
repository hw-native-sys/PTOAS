#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Register patterns and orchestrate VMI catalog generation before PTOTransforms.

Read-safety proofs live in read_contract; encoding lives in catalog_binary and
catalog_text. Text is the portable build backend, not a legacy test-only path.
Pattern authors use vmipat_framework, independently of these build-time modules.
"""

import argparse
import json
import multiprocessing
import os
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from read_contract import validate_read_contract, validate_read_envelope
from catalog_binary import BinaryCatalog, binary_record, render_binary_declarations
from catalog_text import cpp_fields, merge_batch, render_catalog_storage
from catalog_schema import CatalogRecord

from arity_contract import (
    physical_parts_mask, physical_parts_vreg, render_cpp, validate_layout_domain,
)
from patterns import (
    active_prefix_index, binary, bitcast, bitwise, broadcast, carry, cast, cast_masked,
    channel_merge, channel_split, compare_select, constants, create_group_mask,
    create_mask, ensure_layout, ensure_masks, ensure_masks_residual, exp_difference,
    expand_load_static,
    fp_to_int, fused_elementwise, group_broadcast, group_broadcast_load, group_broadcast_load_e2b,
    group_iota, group_load, group_slot_load, group_store, histogram, indexed_memory, int_to_fp,
    integer_extension, integer_narrowing, interleave, iota, masks, memory_basic,
    memory_deinterleaved,
    multiply_wide, reductions, shift, unary, vector_scalar_ops,
    vselr, zip_unzip, unspecified,
)
from layout_metadata import (
    render_representation_metadata, representation_boundary_roots,
)
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from vmipat_framework import (
    DENSE_ATTRIBUTE_CONDITIONS, Graph, Mask, MaskSpec, N, ODSOps, Registry, Scalar, ScalarSpec, VReg,
    VRegSpec, encode_attribute_conditions, load_enum_attribute_cases,
    load_schemas, parse_enum_attribute_predicate,
)


active_graph = ContextVar("vmipat_active_graph")


def _is_supported_attribute_condition(condition):
    """Accept the generic predicate encodings implemented by the C++ matcher."""
    if condition in DENSE_ATTRIBUTE_CONDITIONS:
        return True
    try:
        parse_enum_attribute_predicate(condition)
    except ValueError:
        return False
    return True


def validate_enum_attribute_conditions(rules, enum_cases):
    """Resolve every enum predicate against the generated ODS enum cases."""
    for rule in rules:
        for name, condition in rule.attribute_conditions:
            if condition in DENSE_ATTRIBUTE_CONDITIONS:
                continue
            try:
                parsed = parse_enum_attribute_predicate(condition)
            except ValueError:
                raise ValueError(
                    f"malformed enum attribute condition: {rule.pattern}") from None
            cases = enum_cases.get(parsed.mnemonic)
            if cases is None:
                raise ValueError(
                    f"unknown enum attribute mnemonic {parsed.mnemonic!r}: "
                    f"{rule.pattern}")
            unknown = [case for case in parsed.cases if case not in cases]
            if unknown or parsed.default_case not in cases:
                raise ValueError(
                    f"unknown enum attribute case for {name}: {rule.pattern}; "
                    f"accepted={list(parsed.cases)}, "
                    f"default={parsed.default_case}, known={sorted(cases)}")


@lru_cache(maxsize=None)
def physical_part_types(spec, count):
    """Expand one logical port into its concrete physical part types."""
    if isinstance(spec, ScalarSpec):
        return (spec.type,)
    lanes = count if spec.count is N else spec.count
    if isinstance(spec, VRegSpec):
        return physical_parts_vreg(lanes, spec.element, spec.layout, STORAGE_BITS)
    if isinstance(spec, MaskSpec):
        return physical_parts_mask(lanes, spec.granularity, spec.layout)
    raise TypeError(f"unsupported pattern port specification: {spec}")


def physical_source_groups(rule):
    return tuple(physical_part_types(spec, rule.count) for spec in rule.sources)


def register_rules(schemas):
    registry = Registry(LEGAL_ELEMENT_COUNTS)
    pto = ODSOps(lambda: active_graph.get(), schemas)
    iota.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    group_iota.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    create_mask.register(registry.pattern, Mask, Scalar, N, pto)
    broadcast.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    bitcast.register(registry.pattern, VReg, N, pto, physical_type)
    cast.register(registry.pattern, VReg, N, pto, physical_type)
    cast_masked.register(registry.pattern, VReg, N, pto)
    fp_to_int.register(registry.pattern, VReg, N, pto, physical_type)
    int_to_fp.register(registry.pattern, VReg, N, pto, physical_type)
    integer_extension.register(registry.pattern, VReg, N, pto, physical_type)
    integer_narrowing.register(registry.pattern, VReg, N, pto, physical_type)
    channel_split.register(registry.pattern, VReg, N, pto)
    channel_merge.register(registry.pattern, VReg, N, pto)
    unary.register(registry.pattern, VReg, Mask, N, pto)
    fused_elementwise.register(registry.pattern, VReg, Mask, Scalar, N, pto)
    binary.register(registry.pattern, VReg, Mask, N, pto)
    bitwise.register(registry.pattern, VReg, Mask, N, pto)
    shift.register(registry.pattern, VReg, Mask, N, pto)
    masks.register(registry.pattern, Mask, N, pto)
    ensure_masks.register(registry.pattern, Mask, N, pto)
    ensure_masks_residual.register(registry.pattern, Mask, N, pto)
    ensure_layout.register(registry.pattern, VReg, N, pto)
    carry.register(registry.pattern, VReg, Mask, N, pto)
    vector_scalar_ops.register(registry.pattern, VReg, Mask, Scalar, N, pto)
    vselr.register(registry.pattern, VReg, N, pto)
    compare_select.register(registry.pattern, VReg, Mask, N, pto)
    group_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    group_slot_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    group_broadcast_load.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    group_broadcast_load_e2b.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    group_store.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    zip_unzip.register(registry.pattern, VReg, N, pto)
    multiply_wide.register(registry.pattern, VReg, Mask, N, pto)
    exp_difference.register(registry.pattern, VReg, Mask, N, pto)
    histogram.register(registry.pattern, VReg, Mask, N, pto)
    interleave.register(registry.pattern, VReg, Mask, N, pto)
    reductions.register(registry.pattern, VReg, Mask, N, pto)
    group_broadcast.register(registry.pattern, VReg, N, pto)
    create_group_mask.register(registry.pattern, Mask, Scalar, N, pto)
    active_prefix_index.register(registry.pattern, VReg, Mask, N, pto)
    constants.register(registry.pattern, VReg, Mask, N, pto)
    unspecified.register(registry.pattern, VReg, Mask, pto)
    memory_basic.register(registry.pattern, VReg, Mask, Scalar, N, pto, physical_type)
    memory_deinterleaved.register(registry.pattern, VReg, Scalar, N, pto, physical_type)
    indexed_memory.register(registry.pattern, VReg, Mask, Scalar, N, pto, physical_type)
    expand_load_static.register(registry.pattern, VReg, Mask, Scalar, N, pto, physical_type)
    return registry.rules


def validate_root(rule, schemas, graph=None, source_groups=None):
    schema = schemas[rule.op]
    # ODS optional operands may be absent. Positional binding is unambiguous
    # only when omitted optional groups form a suffix of the operand list.
    required_operands = tuple(field for field in schema.operands
                              if not field.variadic and not field.optional)
    variadic_operands = tuple(field for field in schema.operands if field.variadic)
    valid_source_count = len(rule.sources) >= len(required_operands)
    if not variadic_operands:
        valid_source_count = valid_source_count and len(rule.sources) <= len(schema.operands)
        omitted = schema.operands[len(rule.sources):]
        valid_source_count = valid_source_count and all(field.optional for field in omitted)
    elif len(variadic_operands) != 1 or not schema.operands[-1].variadic:
        raise ValueError(f"unsupported variadic operand position: {rule.op}")
    if not valid_source_count or any(field.kind != "value" for field in schema.operands):
        raise ValueError(f"root operand groups disagree with ODS: {rule.op}")
    declared_attrs = {name for name, _ in rule.attributes}
    bound_attrs = set()
    if graph is not None:
        from vmipat_framework import AttrElement
        bound_attrs = {value.name for node in graph.nodes for _, value in node.attrs
                       if isinstance(value, AttrElement)}
        bound_attrs.update(graph.consumed_root_attributes)
        bound_attrs.update(binding[0] for binding in graph.dense_run_bindings.values())
        if not bound_attrs <= {field.name for field in schema.attrs}:
            raise ValueError(f"unknown root attribute binding: {rule.pattern}")
    required_attrs = {field.name for field in schema.attrs if not field.optional}
    # An exact boolean splat fixes the entire payload without a scalar binding.
    # Shape-only predicates (DenseSplat/NonSplat) do not determine its value.
    fixed_attrs = {name for name, condition in rule.attribute_conditions
                   if condition in ("dense_bool_splat:true", "dense_bool_splat:false")}
    if not required_attrs <= declared_attrs | bound_attrs | fixed_attrs:
        raise ValueError(f"unsupported root attributes: {rule.op}")
    if any(field.variadic for field in schema.results):
        if len(schema.results) != 1 or not rule.results:
            raise ValueError(f"root result arity disagrees with ODS: {rule.op}")
    elif len(rule.results) < sum(not field.optional for field in schema.results) or \
            len(rule.results) > len(schema.results):
        raise ValueError(f"root result arity disagrees with ODS: {rule.op}")
    if not {name for name, _ in rule.attributes} <= {field.name for field in schema.attrs}:
        raise ValueError(f"unknown root attribute: {rule.pattern}")
    attribute_names = {field.name for field in schema.attrs}
    for name, condition in rule.attribute_conditions:
        if name not in attribute_names or not _is_supported_attribute_condition(condition):
            raise ValueError(f"unknown root attribute condition: {rule.pattern}")
    operand_names = {field.name for field in schema.operands}
    address_conditions = {"aligned2", "not_aligned2", "aligned4", "not_aligned4",
                          "aligned16", "not_aligned16", "aligned32", "not_aligned32", "aligned64",
                          "not_aligned64", "aligned128", "not_aligned128"}
    for name, value in rule.operand_conditions:
        operands = name.split(",")
        if value in ("exact_masked_read", "root_masked_read"):
            if len(operands) < 2:
                raise ValueError(f"exact masked read condition needs a source and mask: "
                                 f"{rule.pattern}")
            if not set(operands) <= operand_names:
                raise ValueError(f"unknown root operand condition: {rule.pattern}")
            continue
        expected_count = 2 if value in address_conditions else 1
        if value in ("load_policy:error", "load_policy:non_error"):
            expected_count = 2
        if isinstance(value, str) and value.startswith("static_read_extent:"):
            extent = value.removeprefix("static_read_extent:")
            if not extent.isdecimal() or not 0 < int(extent) < 2**63:
                raise ValueError(f"invalid static read extent: {rule.pattern}")
            expected_count = 2
        if isinstance(value, str) and value.startswith("read_envelope:"):
            expected_count = validate_read_envelope(value, rule.pattern)
        if not set(operands) <= operand_names or len(operands) != expected_count:
            raise ValueError(f"unknown root operand condition: {rule.pattern}")
        if value in ("zero_splat", "not_proven_zero_splat"):
            index = next(index for index, field in enumerate(schema.operands)
                         if field.name == name)
            if schema.operands[index].variadic or not isinstance(rule.sources[index], VRegSpec):
                raise ValueError(f"zero-splat condition requires one logical vector operand: "
                                 f"{rule.pattern}")
        if value in ("all_active_mask", "not_proven_all_active_mask"):
            index = next(index for index, field in enumerate(schema.operands)
                         if field.name == name)
            if schema.operands[index].variadic or not isinstance(rule.sources[index], MaskSpec):
                raise ValueError(f"all-active condition requires one logical mask operand: "
                                 f"{rule.pattern}")
    if graph is not None:
        if source_groups is None:
            source_groups = physical_source_groups(rule)
        validate_read_contract(rule, schema, graph, source_groups)



def build_record(rule, graph, *, fragment_name="shared"):
    """Extract candidate semantics, independent of serialization and pooling."""
    cost = graph.cost()
    attributes = dict(rule.attributes)
    fragment = graph.mlir(fragment_name)
    operand_indices = {field.name: index
                       for index, field in enumerate(graph.schemas[rule.op].operands)}
    conditions = []
    for name, value in rule.operand_conditions:
        indices = ",".join(str(operand_indices[part]) for part in name.split(","))
        conditions.append(f"{indices}={value}")
    dedicated = {"rounding", "saturate", "pmode", "predicate", "num_groups", "order", "group"}
    extra_attributes = sorted((name, value) for name, value in attributes.items()
                              if name not in dedicated)
    return CatalogRecord(
        opName=rule.op, id=rule.pattern,
        sourceTypes=";".join(spec.type_name(rule.count) for spec in rule.sources),
        resultTypes=";".join(spec.type_name(rule.count) for spec in rule.results),
        resultCount=len(rule.results), rounding=attributes.get("rounding", ""),
        saturate=attributes.get("saturate", ""), pmode=attributes.get("pmode", ""),
        instructionTotal=cost["instructionTotal"], semantic=cost["semantic"] + cost["compute"] + cost["rearrange"],
        predicateSetup=cost["predicateSetup"], interleave=cost["interleave"],
        deinterleave=cost["deinterleave"], unpack=cost["unpack"], pack=cost["pack"], merge=cost["merge"],
        costRoles=",".join(node.role for node in graph.nodes),
        fragment=fragment, compressedFragment="", fragmentSize=0,
        predicate=attributes.get("predicate", ""), operandConditions=";".join(conditions),
        memoryReads=cost["memoryRead"], memoryWrites=cost["memoryWrite"],
        numGroups=attributes.get("num_groups", -1), memorySetups=cost["memorySetup"],
        order=attributes.get("order", ""), group=attributes.get("group", -1),
        attributeConstraints=";".join(f"{name}={value}" for name, value in extra_attributes),
        attributeConditions=encode_attribute_conditions(rule.attribute_conditions),
        stateConditions=";".join(getattr(rule, "state_conditions", ())),
        assignmentEligible=int(rule.assignment))


def render_entry(rule, graph, fragments=None, cost_roles=None, strings=None):
    """Convenience entrypoint for a complete C++ initializer, always text."""
    record = build_record(rule, graph, fragment_name=rule.pattern if fragments is None else "shared")
    fields = cpp_fields(record, fragments, cost_roles, strings)
    if strings is not None:
        return "{" + ",".join(fields) + "},\n"
    return "    {\n" + "\n".join(f"        {field}," for field in fields[:-1]) + \
           "\n        " + fields[-1] + "\n    },\n"


def validate_pattern_candidates(rules):
    """Allow competing implementations, but require an unambiguous selected ID.

    Layout assignment records the selected implementation ID, and lowering
    checks that ID against the final ports. Matching signatures may therefore
    have different graphs and costs; neither registration order nor signature
    deduplication may discard those alternatives.
    """
    identifiers = set()
    for rule in rules:
        if rule.pattern in identifiers:
            raise ValueError(f"duplicate VMI pattern identifier: {rule.pattern}")
        identifiers.add(rule.pattern)
        for direction, ports in (("source", rule.sources), ("result", rule.results)):
            for index, spec in enumerate(ports):
                if not isinstance(spec, (VRegSpec, MaskSpec)):
                    continue
                count = rule.count if spec.count is N else spec.count
                try:
                    validate_layout_domain(count, spec.layout)
                except ValueError as error:
                    raise ValueError(f"{rule.pattern}: invalid {direction}[{index}] layout "
                                     f"(count={count}, {spec.layout}): {error}") from error


def validate_unique_signatures(rules):
    """Optional family-test invariant for domains with one graph per signature.

    The complete catalog uses validate_pattern_candidates instead: distinct
    implementation IDs can intentionally share the same matching signature.
    """
    seen = {}
    for rule in rules:
        attrs = dict(rule.attributes)
        # The C++ matcher treats absent pmode and pmode="zero" alike.
        if attrs.get("pmode") == "zero":
            attrs.pop("pmode")
        matched_attrs = tuple(attrs.get(name, "")
                              for name in ("rounding", "saturate", "pmode", "predicate",
                                           "num_groups", "order", "group"))
        extra_attrs = tuple(sorted((name, value) for name, value in attrs.items()
                                   if name not in {"rounding", "saturate", "pmode", "predicate",
                                                   "num_groups", "order", "group"}))
        signature = (rule.op,
                     tuple(spec.type_name(rule.count) for spec in rule.sources),
                     tuple(spec.type_name(rule.count) for spec in rule.results),
                     matched_attrs, extra_attrs, rule.operand_conditions,
                     rule.attribute_conditions,
                     getattr(rule, "state_conditions", ()))
        previous = seen.setdefault(signature, rule.pattern)
        if previous != rule.pattern:
            raise ValueError(f"duplicate concrete VMI signature: {previous} and {rule.pattern}")


def write_if_changed(path, text):
    """Publish atomically; preserve timestamps for Ninja restat on equal output."""
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_rule_graph(rule, schemas, *, root_attributes=None):
    source_groups = physical_source_groups(rule)
    source_parts = tuple(part for group in source_groups for part in group)
    result_parts = tuple(part for spec in rule.results
                         for part in physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts, root_attributes=root_attributes)
    token = active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        active_graph.reset(token)
    try:
        graph.finish(outputs, result_parts)
    except ValueError as error:
        raise ValueError(f"{rule.pattern}: {error}; got={tuple(value.type for value in outputs)} "
                         f"expected={result_parts}") from error
    validate_root(rule, schemas, graph)
    return graph, source_groups, source_parts, result_parts


def summarize_rule(rule, graph, source_groups, source_parts, result_parts):
    return {"id": rule.pattern, "op": rule.op,
            "sources": [spec.type_name(rule.count) for spec in rule.sources],
            "sourceGroups": [[part for part in group] for group in source_groups],
            "results": [spec.type_name(rule.count) for spec in rule.results],
            "attrs": dict(rule.attributes), "sourceParts": source_parts,
            "resultParts": result_parts, "cost": graph.cost(),
            "roles": [node.role for node in graph.nodes],
            "operandConditions": list(rule.operand_conditions),
            "attributeConditions": list(rule.attribute_conditions),
            "stateConditions": list(getattr(rule, "state_conditions", ())),
            "assignmentEligible": rule.assignment}


# Workers inherit registered Python closures; only finite index batches cross IPC.
_WORKER_RULES = ()
_WORKER_SCHEMAS = {}
_WORKER_SUMMARY = False
_WORKER_BINARY = False


class BatchResult(NamedTuple):
    """Worker output, with local symbols resolved by the catalog writer."""

    rows: list
    fragments: dict
    cost_roles: dict
    strings: dict
    summaries: list
    elapsed_seconds: float


def generate_batch(bounds):
    fragments, roles, strings = {}, {}, {}
    rows, summaries = [], []
    started = time.perf_counter()
    for index in range(*bounds):
        rule = _WORKER_RULES[index]
        graph, groups, sources, results = build_rule_graph(rule, _WORKER_SCHEMAS)
        record = build_record(rule, graph)
        if _WORKER_BINARY:
            rows.append(binary_record(record, fragments))
        else:
            rows.append(cpp_fields(record, fragments, roles, strings))
        if _WORKER_SUMMARY:
            summaries.append(summarize_rule(rule, graph, groups, sources, results))
    if _WORKER_BINARY:
        fragments, roles, strings = {}, {}, {}
    return BatchResult(rows, fragments, roles, strings, summaries, time.perf_counter() - started)


def generate_batches(rules, schemas, jobs, summary, batch_size=500, *, binary=False):
    """Bound in-flight results and merge in registration order for stable symbols."""
    global _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY, _WORKER_BINARY
    _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY = rules, schemas, summary
    _WORKER_BINARY = binary
    bounds = iter((start, min(start + batch_size, len(rules)))
                  for start in range(0, len(rules), batch_size))
    try:
        if jobs == 1:
            for bound in bounds:
                yield generate_batch(bound)
            return
        if "fork" not in multiprocessing.get_all_start_methods():
            raise ValueError("parallel VMIPAT generation requires fork; use --jobs 1")
        with ProcessPoolExecutor(max_workers=jobs,
                                 mp_context=multiprocessing.get_context("fork")) as pool:
            pending = deque(pool.submit(generate_batch, bound)
                            for _, bound in zip(range(jobs * 2), bounds))
            while pending:
                yield pending.popleft().result()
                bound = next(bounds, None)
                if bound is not None:
                    pending.append(pool.submit(generate_batch, bound))
    finally:
        _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY = (), {}, False


def write_binary_catalog(args, rules, schemas, header):
    args.binary_output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary = []
    merge_seconds = 0.0
    worker_seconds = 0.0
    with BinaryCatalog(len(rules), args.binary_output.parent) as catalog:
        for batch in generate_batches(rules, schemas, args.jobs, bool(args.summary), binary=True):
            merge_start = time.perf_counter()
            catalog.add_rows(batch.rows)
            summary.extend(batch.summaries)
            worker_seconds += batch.elapsed_seconds
            merge_seconds += time.perf_counter() - merge_start
        generation_seconds = time.perf_counter() - started
        output_start = time.perf_counter()
        catalog.write(args.binary_output)
    write_if_changed(args.output, "".join(header) + render_binary_declarations())
    return ({"generation_wall_seconds": generation_seconds, "merge_seconds": merge_seconds,
             "worker_seconds_sum": worker_seconds, "output_seconds": time.perf_counter() - output_start},
            summary)


def write_text_catalog(args, rules, schemas, header):
    timings = {}
    summary = []
    fragments = {}
    cost_roles = {}
    strings = {}
    entries = []
    generation_start = time.perf_counter()
    merge_seconds = 0.0
    worker_seconds = 0.0
    for batch in generate_batches(rules, schemas, args.jobs, bool(args.summary)):
        merge_start = time.perf_counter()
        worker_seconds += batch.elapsed_seconds
        batch_entries, batch_summary = merge_batch(batch, fragments, cost_roles, strings)
        entries.extend(batch_entries)
        summary.extend(batch_summary)
        merge_seconds += time.perf_counter() - merge_start
    timings.update(generation_wall_seconds=time.perf_counter() - generation_start,
                   merge_seconds=merge_seconds, worker_seconds_sum=worker_seconds)
    output_start = time.perf_counter()
    storage = render_catalog_storage(entries, strings, cost_roles, fragments)
    public = list(header)
    catalog_declaration = "extern const llvm::ArrayRef<VMIPATPattern> kVMIPATPatterns;\n"
    if args.catalog_output:
        write_if_changed(args.catalog_output,
                         "".join(header + storage))
        public.append(catalog_declaration)
    else:
        data_path = args.output.with_name(args.output.stem + ".data.inc")
        write_if_changed(data_path, "".join(header + storage))
        public.extend([catalog_declaration, "#ifdef PTO_VMIPAT_DEFINE_CATALOG\n",
                       f'#include "{data_path.name}"\n', "#endif\n"])
    write_if_changed(args.output, "".join(public))
    timings.update(output_seconds=time.perf_counter() - output_start, fragments=len(fragments))
    return timings, summary


def publish_metadata(args, rules, schemas, summary):
    """Publish backend-independent artifacts with identical restat semantics."""
    write_if_changed(args.arity_output, render_cpp())
    if args.representation_metadata_output:
        roots = representation_boundary_roots(rules, schemas, build_graph=build_rule_graph)
        write_if_changed(args.representation_metadata_output, render_representation_metadata(roots))
    if args.summary:
        write_if_changed(args.summary, json.dumps(summary, indent=2) + "\n")


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ods-json", type=Path, required=True)
    parser.add_argument("--arity-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--binary-output", type=Path, help="Embed catalog data instead of C++ initializers")
    parser.add_argument("--timing-output", type=Path, help="Write generation phase timings as JSON")
    parser.add_argument("--catalog-output", type=Path,
                        help="Separate catalog definitions from the public declarations")
    parser.add_argument("--representation-metadata-output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel graph workers (fork required)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    schemas = load_schemas(args.ods_json)
    rules = register_rules(schemas)
    validate_enum_attribute_conditions(rules, load_enum_attribute_cases(args.ods_json))
    validate_pattern_candidates(rules)

    header = [
        "// Copyright (c) 2026 Huawei Technologies Co., Ltd.\n",
        "// This program is free software, you can redistribute it and/or modify it "
        "under the terms and conditions of\n",
        "// CANN Open Software License Agreement Version 2.0 (the \"License\").\n",
        "// Please refer to the License for details. You may not use this file "
        "except in compliance with the License.\n",
        "// THIS SOFTWARE IS PROVIDED ON AN \"AS IS\" BASIS, WITHOUT WARRANTIES "
        "OF ANY KIND, EITHER EXPRESS OR IMPLIED,\n",
        "// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.\n",
        "// See LICENSE in the root of the software repository for the full text of the License.\n",
        "\n// Generated by tools/vmipat-gen/vmipat_gen.py. Do not edit.\n",
    ]
    timings = {"registration_validation_seconds": time.perf_counter() - started}
    writer = write_binary_catalog if args.binary_output else write_text_catalog
    writer_timings, summary = writer(args, rules, schemas, header)
    publish_metadata(args, rules, schemas, summary)
    timings.update(writer_timings)
    timings.update(total_seconds=time.perf_counter() - started, rules=len(rules), jobs=args.jobs)
    if args.timing_output:
        write_if_changed(args.timing_output, json.dumps(timings, indent=2) + "\n")
    print(f"VMIPAT_TIMING {json.dumps(timings, sort_keys=True)}", flush=True)
    print(f"VMIPAT_OK rules={len(rules)} ops={len(schemas)}", flush=True)


if __name__ == "__main__":
    main()
