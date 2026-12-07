# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Native ODS identity and logical signature indexes."""


from port_metadata import query_tokens


def _query_index(rows):
    keys = sorted({row.candidateKey for row in rows})
    tokens = query_tokens(keys)
    token_ids = {token: i + 1 for i, token in enumerate(tokens)}
    root_groups = {}
    ordered = sorted(range(len(rows)), key=lambda index: rows[index].candidateKey)
    positions = {}
    for position, row in enumerate(ordered):
        key = rows[row].candidateKey
        if key not in positions:
            positions[key] = [position, position + 1]
        else:
            positions[key][1] = position + 1
    for key in keys:
        root, src, dst = key.split("|")
        sources = [token_ids[x] for x in src.split(";") if x]
        results = [token_ids[x] for x in dst.split(";") if x]
        signature = (len(sources), *sources, len(results), *results)
        root_groups.setdefault(root, []).append((signature, positions[key]))
    flat, groups, roots = [], [], []
    for root, entries in sorted(root_groups.items()):
        begin = len(groups)
        for signature, (first, last) in sorted(entries):
            groups.append((len(flat), len(signature), first, last))
            flat.extend(signature)
        roots.append((root, begin, len(groups)))
    return flat, groups, roots


def render_query(rows, ods):
    flat, groups, roots = _query_index(rows)
    classes = {}
    for name, record in ods.items():
        if not isinstance(record, dict) or "Op" not in record.get("!superclasses", ()):
            continue
        dialect = ods[record["opDialect"]["def"]]["name"]
        classes[dialect + "." + record["opName"]] = record["cppNamespace"] + "::" + name.split("_")[-1]
    out = [
        "struct NativeQueryGroup { uint32_t offset, size, first, last; };",
        "static const uint32_t querySignatures[] = {" + ",".join(map(str, flat)) + "};",
        "static const NativeQueryGroup queryGroups[] = {",
    ]
    out.extend("{" + ",".join(map(str, group)) + "}," for group in groups)
    out.extend(
        [
            "};",
            """
SmallVector<const VMIPATPattern*> getVMIPATPatternsForSignature(
    OperationName root, ArrayRef<uint32_t> signature)
{
    // ODS TypeIDs outlive MLIRContexts. Never cache context-owned OperationNames.
    // This identity comes from MLIR, not a second root opcode registry.
    using Range = std::pair<uint32_t, uint32_t>;
    static const auto roots = [] {
        llvm::DenseMap<TypeID, Range> result;
""",
        ]
    )
    for root, first, last in roots:
        cls = classes.get(root)
        if cls is None:
            raise ValueError(f"unknown ODS root: {root}")
        out.append(f"result.try_emplace(TypeID::get<{cls}>(), Range{{{first}, {last}}});")
    out.extend(
        [
            "return result; }();",
            """
    SmallVector<const VMIPATPattern*> result;
    auto foundRoot = roots.find(root.getTypeID());
    if (foundRoot == roots.end()) { return result; }
    auto [first, last] = foundRoot->second;
    auto end = last;
    auto key = [](uint32_t index) {
        const auto& group = queryGroups[index];
        return ArrayRef<uint32_t>(querySignatures + group.offset, group.size);
    };
    while (first < last) {
        uint32_t middle = first + (last - first) / 2;
        if (std::lexicographical_compare(key(middle).begin(), key(middle).end(),
                                        signature.begin(), signature.end())) {
            first = middle + 1;
        } else { last = middle; }
    }
    if (first == end || key(first) != signature) { return result; }
    const auto& group = queryGroups[first];
    const auto& storage = rootStorage(root.getStringRef());
    const auto& catalog = reader();
    for (uint32_t position = group.first; position < group.last; ++position) {
        uint64_t row = catalog.indexedRow(position, 2);
        auto found = std::lower_bound(storage.rows.begin(), storage.rows.end(), row);
        if (found == storage.rows.end() || *found != row) {
            llvm::report_fatal_error("invalid native candidate group");
        }
        result.push_back(storage.pointers[found - storage.rows.begin()]);
    }
    return result;
}
""",
        ]
    )
    return "\n".join(out)
