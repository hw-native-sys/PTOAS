# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Construct native candidates from typed records; preserve row and lexical tie order."""

import array
import json
import sys
from framework.model.catalog_schema import FIELD_NAMES, INTEGER_FIELDS
import framework.codegen.native_conditions as conditions
from framework.codegen.native_query import render_query


def array_code(name, values, target):
    maximum = max(values, default=0)
    width = next(width for width in (1, 2, 4, 8) if maximum < 1 << (8 * width))
    packed = array.array({1: "B", 2: "H", 4: "I", 8: "Q"}[width], values)
    if sys.byteorder != "little":
        packed.byteswap()
    data = packed.tobytes()
    target.append(f"static const char {name}[] =")
    for start in range(0, len(data), 4096):
        target.append('"' + "".join(f"\\{byte:03o}" for byte in data[start:start + 4096]) + '"')
    if not data:
        target.append('""')
    target[-1] += ";"
    return f"readWord<uint{8 * width}_t>({name}, {{}})", len(data)


READ_WORD = """template<class T> T readWord(const char* data, uint64_t index) {
    return llvm::support::endian::read<T, llvm::endianness::little, llvm::support::unaligned>(
        data + index * sizeof(T));
}"""


def column(name, values, target):
    """Generate direct constant/range branches or shared parameter blocks."""
    runs = [(0, values[0])]
    for position, value in enumerate(values[1:], 1):
        if value != runs[-1][1]:
            runs.append((position, value))
    target.append(
        f"static uint64_t {name}(uint64_t index) {{" if len(runs) > 1 else f"static uint64_t {name}(uint64_t) {{"
    )
    if len(runs) <= 16:
        for (start, value), (end, _) in zip(runs, runs[1:]):
            target.append(f"if (index < {end}) {{ return {value}ULL; }}")
        target.append(f"return {runs[-1][1]}ULL; }}")
        return
    target.pop()
    blocks = {}
    refs = []
    for start in range(0, len(values), 16):
        block = tuple(values[start:start + 16])
        block += (0,) * (16 - len(block))
        refs.append(blocks.setdefault(block, len(blocks)))
    direct_width = max(values).bit_length()
    direct_width = next(w for w in (8, 16, 32, 64) if direct_width <= w) // 8
    if len(blocks) * 16 * direct_width + len(refs) * 4 >= len(values) * direct_width:
        expr, size = array_code(name + "Data", values, target)
        body = expr.format("index")
    else:
        ref, size = array_code(name + "Blocks", refs, target)
        expr, data_size = array_code(name + "Data", [v for block in blocks for v in block], target)
        size += data_size
        body = expr.format("16 * " + ref.format("index / 16") + " + index % 16")
    target.append(f"static uint64_t {name}(uint64_t index) {{ return {body}; }}")


def _emit_signatures(rows, port_ids, lines):
    signatures = {}
    for field in (2, 3):
        values = []
        for row in rows:
            signature = tuple(port_ids[descriptor] for descriptor in row[field])
            values.append(signatures.setdefault(signature, len(signatures)))
        column("field" + str(field), values, lines)
    flat_ports = []
    starts = [0]
    for signature in signatures:
        flat_ports.extend(signature)
        starts.append(len(flat_ports))
    lines.append("static const uint32_t signaturePorts[] = {" + ",".join(map(str, flat_ports)) + "};")
    lines.append("static const uint32_t signatureStarts[] = {" + ",".join(map(str, starts)) + "};")
    lines.append("""static llvm::ArrayRef<uint32_t> portSignature(uint32_t index) {
        return {signaturePorts + signatureStarts[index], signatureStarts[index + 1] - signatureStarts[index]};
    }""")


def _emit_reader(lines, count, condition_fields, active):
    lines.append("class VMIPATCatalog { public:")
    lines.append("VMIPATPattern pattern(uint64_t index) const {")
    lines.append(f'if (index >= {count}) {{ llvm::report_fatal_error("invalid query row"); }}')
    lines.append("VMIPATPattern row{};")
    lines.append("row.id = static_cast<uint32_t>(index);")
    for index, expression in condition_fields.items():
        lines.append(f"row.{FIELD_NAMES[index]} = {expression};")
    lines.append("row.sourceTypes = portSignature(field2(index));")
    lines.append("row.resultTypes = portSignature(field3(index));")
    for index, name in active:
        value = f"field{index}(index)"
        if index in INTEGER_FIELDS:
            value = f"static_cast<int64_t>({value})"
        else:
            value = f"literals[{value}]"
        lines.append(f"row.{name} = {value};")
    lines.extend(
        [
            "return row; }",
            f"uint64_t rowCount() const {{ return {count}; }}",
            """
    uint64_t indexedRow(uint64_t position, unsigned index) const {
        if (position >= rowCount()) { llvm::report_fatal_error("invalid query index"); }
        return index == 2 ? candidateIndex(position) : rootIndex(position);
    }
    StringRef key(uint64_t row, unsigned) const {
        if (row >= rowCount()) { llvm::report_fatal_error("invalid query key"); }
        return literals[field0(row)];
    }
    uint64_t lowerBound(StringRef value, unsigned index, bool upper = false) const {
        uint64_t first = 0, last = rowCount();
        while (first < last) {
            auto middle = first + (last - first) / 2;
            auto candidate = key(indexedRow(middle, index), index);
            if (candidate < value || (upper && candidate == value)) { first = middle + 1; }
            else { last = middle; }
        }
        return first;
    }
    };""",
        ]
    )


def render_catalog(rows, port_names, ods, op_identities):
    if not rows:
        raise ValueError("empty VMIPAT catalog")
    count = len(rows)
    port_ids = {name: index for index, name in enumerate(port_names)}
    lines = [READ_WORD]
    _emit_signatures(rows, port_ids, lines)
    texts = {}
    active = []
    omitted = {"sourceTypes", "resultTypes"}
    condition_fields, condition_code = conditions.generate(rows, column, lines)
    omitted.update({"id", "candidateKey"})
    omitted.update(FIELD_NAMES[index] for index in condition_fields)
    for index, name in enumerate(FIELD_NAMES):
        if name in omitted:
            continue
        active.append((index, name))
        values = [
            (row[index] & ((1 << 64) - 1)) if index in INTEGER_FIELDS else texts.setdefault(row[index], len(texts))
            for row in rows
        ]
        column("field" + str(index), values, lines)

    lines.append(
        "static constexpr llvm::StringLiteral literals[] = {" + ",".join(json.dumps(text) for text in texts) + "};"
    )

    for name, key in (("rootIndex", lambda i: rows[i].opName), ("candidateIndex", lambda i: rows[i].candidateKey)):
        column(name, sorted(range(count), key=key), lines)
    ranks = [0] * count
    for rank, row in enumerate(sorted(range(count), key=lambda i: rows[i].id)):
        ranks[row] = rank
    column("legacyTieRank", ranks, lines)
    _emit_reader(lines, count, condition_fields, active)
    return "\n".join(lines) + "\n", condition_code, render_query(rows, op_identities)


def write_catalog(output_dir, rows, rules, ods_json, port_ids, op_identities):
    if len(rows) != len(rules):
        raise ValueError("candidate count differs from registered rules")
    with ods_json.open() as stream:
        ods = json.load(stream)
    identities = json.loads(op_identities.read_text(encoding="utf-8"))
    catalog, condition_code, query = render_catalog(rows, port_ids, ods, identities)
    for name, code in (
        ("VMIPATCatalog.gen.inc", catalog),
        ("VMIPATConditions.gen.inc", condition_code),
        ("VMIPATQuery.gen.inc", query),
    ):
        (output_dir / name).write_text(code)
