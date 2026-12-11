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
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from framework.codegen.artifact_output import write_if_changed
from framework.validation.ods_type_constraints import validate_rules
from framework.codegen.port_metadata import port_descriptors, render_ports, render_query_ports
from framework.codegen.catalog_projection import build_record
from framework.codegen.layout_metadata import render_representation_metadata, representation_boundary_roots
from framework.ods.ods_api import load_schemas
from definitions.patterns import register_rules
from framework.validation.pattern_validation import validate_condition_definitions, validate_pattern_candidates
from framework.validation.graph_building import build_rule_graph


def summarize_rule(rule, graph, source_groups, source_parts, result_parts):
    return {
        "id": rule.pattern,
        "op": rule.op,
        "sources": [spec.type_name(rule.count) for spec in rule.sources],
        "sourceGroups": [[str(part) for part in group] for group in source_groups],
        "results": [spec.type_name(rule.count) for spec in rule.results],
        "attrs": {name: value if isinstance(value, (str, int, float, bool)) else repr(value)
                  for name, value in rule.attributes},
        "sourceParts": [str(part) for part in source_parts],
        "resultParts": [str(part) for part in result_parts],
        "cost": graph.cost(),
        "roles": [node.role for node in graph.nodes],
        "operandConditions": [(name, repr(value)) for name, value in rule.operand_conditions],
        "attributeConditions": [(name, repr(value)) for name, value in rule.attribute_conditions],
        "stateConditions": [dict(name=value.name, value=value.value) for value in rule.state_conditions],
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
    from framework.codegen.native_catalog import write_catalog
    from framework.codegen.native_cost import cost_signature, render_cost
    from framework.codegen.native_lowering import NativeLowering
    from framework.codegen.native_lowering_metadata import NativeLoweringMetadata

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
        write_catalog(staged, rows, rules, args.ods_json, port_ids, args.op_identities)
        write_if_changed(staged / "VMIPATPorts.gen.inc", render_ports(rules))
        write_if_changed(staged / "VMIPATQueryPorts.gen.inc", render_query_ports(rules))
        for source in sorted(staged.iterdir()):
            destination = directory / source.name
            if not destination.exists() or source.read_bytes() != destination.read_bytes():
                source.replace(destination)
    return summaries


def publish_metadata(args, rules, schemas, summary):
    """Publish backend-independent artifacts with identical restat semantics."""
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
    parser.add_argument("--op-identities", type=Path, required=True)
    parser.add_argument("--type-checker", type=Path, required=True)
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
    validate_condition_definitions(rules)
    validate_pattern_candidates(rules)
    validate_rules(rules, schemas, args.type_checker)

    timings = {"registration_validation_seconds": time.perf_counter() - started}
    summary = write_native_artifacts(args, rules, schemas)
    publish_metadata(args, rules, schemas, summary)
    timings.update(total_seconds=time.perf_counter() - started, rules=len(rules), jobs=args.jobs)
    if args.timing_output:
        write_if_changed(args.timing_output, json.dumps(timings, indent=2) + "\n")
    logging.info("VMIPAT_TIMING %s", json.dumps(timings, sort_keys=True))
    logging.info("VMIPAT_OK rules=%s ops=%s", len(rules), len(schemas))




if __name__ == "__main__":
    main()
