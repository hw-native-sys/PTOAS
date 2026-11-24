# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Portable C++ catalog serialization (the non-ELF build backend).

Consumes the same CatalogRecord as the binary writer. Owns text-only symbols,
base64 literals and batch symbol relocation; does not register or build patterns.
"""

import base64
import json
from typing import NamedTuple

from catalog_binary import compress_fragment
from catalog_schema import FIELD_NAMES, INTEGER_FIELDS


class FragmentStorage(NamedTuple):
    """Compressed payload and metadata for one shared physical graph."""

    symbol: str
    encoded: str | bytes
    size: int


def cpp_fields(record, fragments=None, cost_roles=None, strings=None):
    """Serialize a candidate into C++ expressions in catalog field order."""
    fragment_symbol = None
    if fragments is not None:
        storage = fragments.get(record.fragment)
        if storage is None:
            compressed, size = compress_fragment(record.fragment)
            storage = FragmentStorage(f"kVMIPATFragment{len(fragments)}",
                                      base64.b64encode(compressed).decode("ascii"), size)
            fragments[record.fragment] = storage
        fragment_symbol = storage.symbol
        record = record._replace(fragment="", compressedFragment=storage.encoded,
                                 fragmentSize=storage.size)
    fields = {name: str(value) if index in INTEGER_FIELDS else json.dumps(value)
              for index, (name, value) in enumerate(zip(FIELD_NAMES, record))}
    if cost_roles is not None:
        fields["costRoles"] = cost_roles.setdefault(record.costRoles, f"kVMIPATCostRoles{len(cost_roles)}")
    if fragment_symbol is None:
        if ')VMI_PATTERN"' in record.fragment:
            raise ValueError("fragment conflicts with raw-string delimiter")
        fields["fragment"] = f'R"VMI_PATTERN({record.fragment})VMI_PATTERN"'
    else:
        fields["compressedFragment"] = fragment_symbol
    # StringLiteral supplies the extent; StringRef's pointer constructor scans.
    for name, field in fields.items():
        if field.startswith('"'):
            if strings is not None and name != "id":
                fields[name] = strings.setdefault(field, f"s{len(strings)}")
            else:
                fields[name] = f"llvm::StringLiteral({field})"
    return [fields[name] for name in FIELD_NAMES]


def render_catalog_storage(entries, strings, cost_roles, fragments):
    lines = [f'constexpr llvm::StringLiteral {symbol}({literal});\n'
             for literal, symbol in strings.items()]
    lines.extend(f'inline constexpr llvm::StringLiteral {symbol} = '
                 f'{json.dumps(role_text)};\n'
                 for role_text, symbol in cost_roles.items())
    lines.extend(f'inline constexpr llvm::StringLiteral {storage.symbol} = '
                 f'{json.dumps(storage.encoded)};\n'
                 for storage in fragments.values())
    lines.append("static constexpr VMIPATPattern kVMIPATPatternStorage[] = {\n")
    lines.extend(entries)
    lines.append("};\n")
    lines.append("const llvm::ArrayRef<VMIPATPattern> kVMIPATPatterns(kVMIPATPatternStorage);\n")
    return lines


def merge_batch(batch, fragments, roles, strings):
    symbols = {}
    for literal, symbol in batch.strings.items():
        symbols[symbol] = strings.setdefault(literal, f"s{len(strings)}")
    for text, symbol in batch.cost_roles.items():
        symbols[symbol] = roles.setdefault(text, f"kVMIPATCostRoles{len(roles)}")
    for text, storage in batch.fragments.items():
        if text not in fragments:
            fragments[text] = FragmentStorage(
                f"kVMIPATFragment{len(fragments)}", storage.encoded, storage.size)
        symbols[storage.symbol] = fragments[text].symbol
    mapped = [[symbols.get(field, field) for field in row] for row in batch.rows]
    entries = ["{" + ",".join(row) + "},\n" for row in mapped]
    return entries, batch.summaries
