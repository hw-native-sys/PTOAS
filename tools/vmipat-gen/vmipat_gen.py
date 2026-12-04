#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Register patterns and orchestrate VMI catalog generation before PTOTransforms.

Native writers consume the same validated graph in registration order.
Pattern authors use vmipat_framework, independently of these build-time modules.
"""

import argparse
import json
import logging
import multiprocessing
import os
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

from read_contract import validate_read_contract, validate_read_envelope
from patterns import binary as binary_patterns
from port_metadata import candidate_key, port_descriptors, render_ports, render_query_ports
from catalog_schema import CatalogRecord

from arity_contract import (
    physical_parts_mask,
    physical_parts_vreg,
    render_cpp,
    validate_layout_domain,
)
from patterns import (
    active_prefix_index,
    bitcast,
    bitwise,
    broadcast,
    carry,
    cast,
    cast_masked,
    channel_merge,
    channel_split,
    compare_select,
    constants,
    create_group_mask,
    create_mask,
    ensure_layout,
    ensure_masks,
    ensure_masks_residual,
    exp_difference,
    fp_to_int,
    fused_elementwise,
    group_broadcast,
    group_iota,
    histogram,
    indexed_memory,
    int_to_fp,
    integer_extension,
    integer_narrowing,
    integer_vcvt,
    interleave,
    iota,
    masks,
    memory_basic,
    multiply_wide,
    reductions,
    shift,
    unary,
    vector_scalar_ops,
    vselr,
    zip_unzip,
    unspecified,
)
from patterns.memory import (
    expand_load_static,
    group_broadcast_load,
    group_broadcast_load_e2b,
    group_load,
    group_slot_load,
    group_store,
    memory_deinterleaved,
)
from layout_metadata import (
    render_representation_metadata,
    representation_boundary_roots,
)
from type_expansion import LEGAL_ELEMENT_COUNTS, STORAGE_BITS, physical_type
from pattern_registration import ADDRESS_CONDITIONS
from vmipat_framework import (
    DENSE_ATTRIBUTE_CONDITIONS,
    Graph,
    Mask,
    MaskSpec,
    N,
    ODSOps,
    Registry,
    Scalar,
    ScalarSpec,
    VReg,
    VRegSpec,
    encode_attribute_conditions,
    load_enum_attribute_cases,
    load_schemas,
    parse_enum_attribute_predicate,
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
                raise ValueError(f"malformed enum attribute condition: {rule.pattern}") from None
            cases = enum_cases.get(parsed.mnemonic)
            if cases is None:
                raise ValueError(f"unknown enum attribute mnemonic {parsed.mnemonic!r}: {rule.pattern}")
            unknown = [case for case in parsed.cases if case not in cases]
            if unknown or parsed.default_case not in cases:
                raise ValueError(
                    f"unknown enum attribute case for {name}: {rule.pattern}; "
                    f"accepted={list(parsed.cases)}, "
                    f"default={parsed.default_case}, known={sorted(cases)}"
                )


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
    integer_vcvt.register(registry.pattern, VReg, N, pto)
    integer_extension.register(registry.pattern, VReg, N, pto, physical_type)
    integer_narrowing.register(registry.pattern, VReg, N, pto, physical_type)
    channel_split.register(registry.pattern, VReg, N, pto)
    channel_merge.register(registry.pattern, VReg, N, pto)
    unary.register(registry.pattern, VReg, Mask, N, pto)
    fused_elementwise.register(registry.pattern, VReg, Mask, Scalar, N, pto)
    binary_patterns.register(registry.pattern, VReg, Mask, N, pto)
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


def _validate_root_operands(rule, schema):
    # ODS optional operands may be absent. Positional binding is unambiguous
    # only when omitted optional groups form a suffix of the operand list.
    required_operands = tuple(field for field in schema.operands if not field.variadic and not field.optional)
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


def _root_bound_attributes(rule, schema, graph):
    if graph is None:
        return set()
    from vmipat_framework import AttrElement

    bound_attrs = set()
    for node in graph.nodes:
        for _, value in node.attrs:
            if isinstance(value, AttrElement):
                bound_attrs.add(value.name)
    bound_attrs.update(graph.consumed_root_attributes)
    bound_attrs.update(binding[0] for binding in graph.dense_run_bindings.values())
    if not bound_attrs <= {field.name for field in schema.attrs}:
        raise ValueError(f"unknown root attribute binding: {rule.pattern}")
    return bound_attrs


def _validate_root_results(rule, schema):
    if any(field.variadic for field in schema.results):
        if len(schema.results) != 1 or not rule.results:
            raise ValueError(f"root result arity disagrees with ODS: {rule.op}")
    elif len(rule.results) < sum(not field.optional for field in schema.results) or len(rule.results) > len(
        schema.results
    ):
        raise ValueError(f"root result arity disagrees with ODS: {rule.op}")


def validate_root(rule, schemas, graph=None, source_groups=None):
    schema = schemas[rule.op]
    _validate_root_operands(rule, schema)
    declared_attrs = {name for name, _ in rule.attributes}
    bound_attrs = _root_bound_attributes(rule, schema, graph)
    required_attrs = {field.name for field in schema.attrs if not field.optional}
    # An exact boolean splat fixes the entire payload without a scalar binding.
    # Shape-only predicates (DenseSplat/NonSplat) do not determine its value.
    fixed_attrs = {
        name
        for name, condition in rule.attribute_conditions
        if condition in ("dense_bool_splat:true", "dense_bool_splat:false")
    }
    if not required_attrs <= declared_attrs | bound_attrs | fixed_attrs:
        raise ValueError(f"unsupported root attributes: {rule.op}")
    _validate_root_results(rule, schema)
    if not {name for name, _ in rule.attributes} <= {field.name for field in schema.attrs}:
        raise ValueError(f"unknown root attribute: {rule.pattern}")
    attribute_names = {field.name for field in schema.attrs}
    for name, condition in rule.attribute_conditions:
        if name not in attribute_names or not _is_supported_attribute_condition(condition):
            raise ValueError(f"unknown root attribute condition: {rule.pattern}")
    _validate_root_operand_conditions(rule, schema)
    if graph is not None:
        if source_groups is None:
            source_groups = physical_source_groups(rule)
        validate_read_contract(rule, schema, graph, source_groups)


def build_record(rule, graph):
    """Extract candidate semantics, independent of serialization and pooling."""
    cost = graph.cost()
    attributes = dict(rule.attributes)
    operand_indices = {field.name: index for index, field in enumerate(graph.schemas[rule.op].operands)}
    conditions = []
    for name, value in rule.operand_conditions:
        indices = ",".join(str(operand_indices[part]) for part in name.split(","))
        conditions.append(f"{indices}={value}")
    dedicated = {"rounding", "saturate", "pmode", "predicate", "num_groups", "order", "group"}
    extra_attributes = sorted((name, value) for name, value in attributes.items() if name not in dedicated)
    return CatalogRecord(
        opName=rule.op,
        id=rule.pattern,
        sourceTypes=";".join(spec.type_name(rule.count) for spec in rule.sources),
        resultTypes=";".join(spec.type_name(rule.count) for spec in rule.results),
        resultCount=len(rule.results),
        rounding=attributes.get("rounding", ""),
        saturate=attributes.get("saturate", ""),
        pmode=attributes.get("pmode", ""),
        instructionTotal=cost["instructionTotal"],
        semantic=cost["semantic"] + cost["compute"] + cost["rearrange"],
        predicateSetup=cost["predicateSetup"],
        interleave=cost["interleave"],
        deinterleave=cost["deinterleave"],
        unpack=cost["unpack"],
        pack=cost["pack"],
        merge=cost["merge"],
        predicate=attributes.get("predicate", ""),
        operandConditions=";".join(conditions),
        memoryReads=cost["memoryRead"],
        memoryWrites=cost["memoryWrite"],
        numGroups=attributes.get("num_groups", -1),
        memorySetups=cost["memorySetup"],
        order=attributes.get("order", ""),
        group=attributes.get("group", -1),
        attributeConstraints=";".join(f"{name}={value}" for name, value in extra_attributes),
        attributeConditions=encode_attribute_conditions(rule.attribute_conditions),
        stateConditions=";".join(getattr(rule, "state_conditions", ())),
        assignmentEligible=int(rule.assignment),
        candidateKey=candidate_key(rule),
    )


def _validate_candidate_layouts(rule):
    for direction, ports in (("source", rule.sources), ("result", rule.results)):
        for index, spec in enumerate(ports):
            if not isinstance(spec, (VRegSpec, MaskSpec)):
                continue
            count = rule.count if spec.count is N else spec.count
            try:
                validate_layout_domain(count, spec.layout)
            except ValueError as error:
                raise ValueError(
                    f"{rule.pattern}: invalid {direction}[{index}] layout (count={count}, {spec.layout}): {error}"
                ) from error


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
        _validate_candidate_layouts(rule)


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
        matched_attrs = tuple(
            attrs.get(name, "")
            for name in ("rounding", "saturate", "pmode", "predicate", "num_groups", "order", "group")
        )
        extra_attrs = tuple(
            sorted(
                (name, value)
                for name, value in attrs.items()
                if name not in {"rounding", "saturate", "pmode", "predicate", "num_groups", "order", "group"}
            )
        )
        signature = (
            rule.op,
            tuple(spec.type_name(rule.count) for spec in rule.sources),
            tuple(spec.type_name(rule.count) for spec in rule.results),
            matched_attrs,
            extra_attrs,
            rule.operand_conditions,
            rule.attribute_conditions,
            getattr(rule, "state_conditions", ()),
        )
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
    result_parts = tuple(part for spec in rule.results for part in physical_part_types(spec, rule.count))
    graph = Graph(schemas, source_parts, root_attributes=root_attributes)
    token = active_graph.set(graph)
    try:
        outputs = rule.emit(graph.inputs, source_groups)
    finally:
        active_graph.reset(token)
    try:
        graph.finish(outputs, result_parts)
    except ValueError as error:
        raise ValueError(
            f"{rule.pattern}: {error}; got={tuple(value.type for value in outputs)} expected={result_parts}"
        ) from error
    validate_root(rule, schemas, graph)
    return graph, source_groups, source_parts, result_parts


def summarize_rule(rule, graph, source_groups, source_parts, result_parts):
    return {
        "id": rule.pattern,
        "op": rule.op,
        "sources": [spec.type_name(rule.count) for spec in rule.sources],
        "sourceGroups": [[part for part in group] for group in source_groups],
        "results": [spec.type_name(rule.count) for spec in rule.results],
        "attrs": dict(rule.attributes),
        "sourceParts": source_parts,
        "resultParts": result_parts,
        "cost": graph.cost(),
        "roles": [node.role for node in graph.nodes],
        "operandConditions": list(rule.operand_conditions),
        "attributeConditions": list(rule.attribute_conditions),
        "stateConditions": list(getattr(rule, "state_conditions", ())),
        "assignmentEligible": rule.assignment,
    }


# Workers inherit registered Python closures; only finite index batches cross IPC.
_WORKER_RULES = ()
_WORKER_SCHEMAS = {}
_WORKER_SUMMARY = False


def generate_batch(bounds):
    batch = []
    for index in range(*bounds):
        rule = _WORKER_RULES[index]
        graph, groups, sources, results = build_rule_graph(rule, _WORKER_SCHEMAS)
        row = build_record(rule, graph)
        summary = summarize_rule(rule, graph, groups, sources, results) if _WORKER_SUMMARY else None
        # Writers share the parent's immutable ODS schema. Send only the concrete graph.
        graph.schemas = {}
        batch.append((row, graph, summary))
    return batch


def generate_batches(rules, schemas, jobs, summary, batch_size=128):
    """Bound in-flight results and merge in registration order for stable symbols."""
    global _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY
    _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY = rules, schemas, summary
    bounds = iter((start, min(start + batch_size, len(rules))) for start in range(0, len(rules), batch_size))
    try:
        if jobs == 1:
            for bound in bounds:
                yield generate_batch(bound)
            return
        yield from _generate_parallel(bounds, jobs)
    finally:
        _WORKER_RULES, _WORKER_SCHEMAS, _WORKER_SUMMARY = (), {}, False


def _generate_parallel(bounds, jobs):
    if "fork" not in multiprocessing.get_all_start_methods():
        raise ValueError("parallel VMIPAT generation requires fork; use --jobs 1")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = deque(pool.submit(generate_batch, bound) for _, bound in zip(range(jobs * 2), bounds))
        while pending:
            yield pending.popleft().result()
            bound = next(bounds, None)
            if bound is not None:
                pending.append(pool.submit(generate_batch, bound))


def write_native_artifacts(args, rules, schemas):
    from native_catalog import write_catalog
    from native_cost import cost_signature, render_cost
    from native_lowering import NativeLowering
    from native_lowering_metadata import NativeLoweringMetadata

    builders = NativeLowering(schemas)
    metadata = NativeLoweringMetadata(schemas)
    rows, summaries, costs = [], [], []
    shared_costs = {}
    for batch in generate_batches(rules, schemas, args.jobs, bool(args.summary)):
        for row, graph, summary in batch:
            graph.schemas = schemas
            signature = cost_signature(graph)
            costs.append(shared_costs.setdefault(signature, signature))
            builders.add(graph)
            metadata.add(graph)
            rows.append(row)
            if summary is not None:
                summaries.append(summary)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    # Publish the set only after all writers have accepted every row.
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        staged = Path(temporary)
        builders.write(staged)
        metadata.write(staged)
        write_if_changed(staged / "VMIPATNativeCost.gen.inc", render_cost(costs))
        port_ids = {name: index for index, name in enumerate(port_descriptors(rules))}
        write_catalog(staged, rows, rules, args.ods_json, port_ids)
        write_if_changed(staged / "VMIPATPorts.gen.inc", render_ports(rules))
        write_if_changed(staged / "VMIPATQueryPorts.gen.inc", render_query_ports(rules))
        for source in sorted(staged.iterdir()):
            destination = directory / source.name
            if not destination.exists() or source.read_bytes() != destination.read_bytes():
                source.replace(destination)
    return summaries


def publish_metadata(args, rules, schemas, summary):
    """Publish backend-independent artifacts with identical restat semantics."""
    write_if_changed(args.arity_output, render_cpp())
    if args.representation_metadata_output:
        roots = representation_boundary_roots(rules, schemas, build_graph=build_rule_graph)
        write_if_changed(args.representation_metadata_output, render_representation_metadata(roots))
    if args.summary:
        write_if_changed(args.summary, json.dumps(summary, indent=2) + "\n")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ods-json", type=Path, required=True)
    parser.add_argument("--arity-output", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--timing-output", type=Path, help="Write generation phase timings as JSON")
    parser.add_argument("--representation-metadata-output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel graph workers (fork required)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    schemas = load_schemas(args.ods_json)
    rules = register_rules(schemas)
    validate_enum_attribute_conditions(rules, load_enum_attribute_cases(args.ods_json))
    validate_pattern_candidates(rules)

    timings = {"registration_validation_seconds": time.perf_counter() - started}
    summary = write_native_artifacts(args, rules, schemas)
    publish_metadata(args, rules, schemas, summary)
    timings.update(total_seconds=time.perf_counter() - started, rules=len(rules), jobs=args.jobs)
    if args.timing_output:
        write_if_changed(args.timing_output, json.dumps(timings, indent=2) + "\n")
    logging.info("VMIPAT_TIMING %s", json.dumps(timings, sort_keys=True))
    logging.info("VMIPAT_OK rules=%s ops=%s", len(rules), len(schemas))


def _validate_root_operand_conditions(rule, schema):
    operand_names = {field.name for field in schema.operands}
    for name, value in rule.operand_conditions:
        operands = name.split(",")
        if value in ("exact_masked_read", "root_masked_read"):
            if len(operands) < 2:
                raise ValueError(f"exact masked read condition needs a source and mask: {rule.pattern}")
            if not set(operands) <= operand_names:
                raise ValueError(f"unknown root operand condition: {rule.pattern}")
            continue
        expected_count = 2 if value in ADDRESS_CONDITIONS else 1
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
        _validate_root_condition_type(rule, schema, name, value)


def _validate_root_condition_type(rule, schema, name, value):
    conditions = {
        "zero_splat": (VRegSpec, "zero-splat", "vector"),
        "not_proven_zero_splat": (VRegSpec, "zero-splat", "vector"),
        "all_active_mask": (MaskSpec, "all-active", "mask"),
        "not_proven_all_active_mask": (MaskSpec, "all-active", "mask"),
    }
    constraint = conditions.get(value)
    if constraint is None:
        return
    expected_type, condition, kind = constraint
    index = next(index for index, field in enumerate(schema.operands) if field.name == name)
    if schema.operands[index].variadic or not isinstance(rule.sources[index], expected_type):
        raise ValueError(f"{condition} condition requires one logical {kind} operand: {rule.pattern}")


if __name__ == "__main__":
    main()
