# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the order emitted for #1857 independently of G1's alias analysis."""

import argparse
from collections import defaultdict, deque
from pathlib import Path


def read_profile(path):
    (line,) = (
        s
        for s in path.read_text().splitlines()
        if s.startswith("[sync-cov] func=consumer ")
    )
    fields = dict(item.split("=", 1) for item in line.split()[1:])
    # Each test transaction has three anchors: TPOP, TADD, TFREE.
    count, remainder = divmod(int(fields["anchors"]), 3)
    if not count or remainder:
        raise ValueError(f"unexpected anchor layout: {line}")
    graph = defaultdict(list)
    for key in ("edges", "bedges"):
        for edge in filter(None, fields[key].split(",")):
            pair, _, distance = edge.partition("@")
            src, dst = map(int, pair.split("-"))
            graph[src].append((dst, int(distance or 0)))
    return count, graph


def reachable(graph, start, max_distance):
    # A dependency may be satisfied transitively, including across back edges.
    seen = {(start, 0)}
    todo = [(start, 0)]
    while todo:
        src, elapsed = todo.pop()
        for dst, distance in graph[src]:
            node = dst, elapsed + distance
            if node[1] <= max_distance and node not in seen:
                seen.add(node)
                todo.append(node)
    return seen


def check(path, slots, optional_prefix):
    count, graph = read_profile(path)
    failures = []
    # Simulate a FIFO of free slots. Every static site consumes once per
    # loop trip, so pushing the first count + slots tiles revisits every site.
    ring = deque([None] * slots)
    for step in range(count if optional_prefix else count + slots):
        trip, site = divmod(step, count)
        old = ring.popleft()
        if old is not None:
            old_trip, reader = old
            distance = trip - old_trip
            if (3 * site, distance) not in reachable(graph, 3 * reader + 1, distance):
                failures.append(
                    f"missing WAR: read {reader} -> pop {site} at distance {distance}"
                )
        ring.append((trip, site))

    for site in range(count):
        pop = 3 * site
        if (pop + 1, 0) not in reachable(graph, pop, 0):
            failures.append(f"missing RAW for pop {site}")
        # In the optional-prefix fixture the last two pops are consecutive
        # on both paths. Their absolute slots differ across paths.
        ordered = reachable(graph, pop + 1, 0)
        for later in range(site + 1, min(count, site + slots)):
            if (3 * later, 0) in ordered:
                failures.append(
                    f"unnecessary order: read {site} -> pop {later} in same trip"
                )
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--optional-prefix", action="store_true")
    options = parser.parse_args()
    check(options.profile, options.slots, options.optional_prefix)
