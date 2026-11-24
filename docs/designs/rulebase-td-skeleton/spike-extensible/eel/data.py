# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""A generic loader and parser for the Emission Data Language (EDL).

One parser understands the whole language.  It never branches on a leaf name:
a leaf call is parsed into a name plus a positional/named argument list, and
the primitive registry is consulted later by the interpreter.  That property
is what lets a new rule be pure data -- the parser already accepts it.

Grammar (line oriented; a # starts a comment):

    type   <name> kind=vreg elem=<e> elem_bits=<n> lanes=<n> [packed=<p> of=<e>]
    type   <name> kind=mask gran=<g> bits=<n>
    prim   <name> builder=<b> results=<n> [op=<s>] [op_template=<s>] [typerule=<t>]
    operand <argname> <role>            # role: value | mask
    attr    <name> <kind> [required] [default=<v>]
    rule   <name>
    key    k=v k=v ...
    let    %a, %b = Leaf(arg, name=value, ...)
    let    %out[<slot-expr>] = Leaf(...)
    foreach <Domain> %idx [%card]
    endfor

Slot and source index expressions are additive terms: an integer, %var, or
Size(<Domain>).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from eel.errors import EelError
from eel.model import TypeDef

_COMMENT = re.compile(r"#.*$")
_TERM = re.compile(r"\s*(?:(\d+)|(%[A-Za-z_]\w*)|Size\(([A-Za-z_]\w*)\))\s*")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Term:
    """One additive term of a slot or source index expression."""

    kind: str  # "int" | "var" | "size"
    text: str


@dataclass
class Ref:
    """A value/type reference in a leaf argument."""

    name: str
    index: list[Term] = field(default_factory=list)
    dollar: bool = False


@dataclass
class Arg:
    """One leaf argument; name is empty for a positional argument."""

    name: str
    value: object  # Ref | int | str


@dataclass
class Leaf:
    """A parsed primitive call."""

    name: str
    args: list[Arg] = field(default_factory=list)


@dataclass
class Bind:
    """One binding on the left of a let."""

    name: str
    slot_terms: list[Term] = field(default_factory=list)
    is_result: bool = False


@dataclass
class LetStmt:
    """let <binds> = <leaf>."""

    binds: list[Bind]
    leaf: Leaf


@dataclass
class ForeachStmt:
    """foreach <Domain> %index [%cardinality] ... endfor."""

    domain: str
    index: str
    cardinality: str
    body: list


@dataclass
class Rule:
    """One rule declaration: match key plus the emit body."""

    name: str
    key: dict
    body: list


@dataclass
class AttrSpec:
    """One declared attribute of a primitive."""

    name: str
    kind: str  # "int" | "str"
    required: bool
    default: object


@dataclass
class Primitive:
    """One primitive-registry record."""

    name: str
    builder: str
    results: int
    op: str
    op_template: str
    typerule: str
    operands: list
    attrs: list


def _read_lines(path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    return [_COMMENT.sub("", line).rstrip() for line in text.splitlines()]


def _decode_scalar(token: str):
    if token.startswith('"') and token.endswith('"'):
        return token[1:-1]
    try:
        return int(token)
    except ValueError:
        return token


def parse_terms(text: str, where: str) -> list:
    """Parse an additive index expression such as %c+Size(ResultChunks)."""
    terms = []
    position = 0
    while position < len(text):
        match = _TERM.match(text, position)
        if match is None:
            raise EelError(f"{where}: cannot parse index expression '{text}'")
        if match.group(1) is not None:
            terms.append(Term("int", match.group(1)))
        elif match.group(2) is not None:
            terms.append(Term("var", match.group(2)[1:]))
        else:
            terms.append(Term("size", match.group(3)))
        position = match.end()
        if position < len(text):
            if text[position] != "+":
                raise EelError(f"{where}: expected '+' in '{text}'")
            position += 1
    if not terms:
        raise EelError(f"{where}: empty index expression")
    return terms


def _parse_ref(token: str, where: str):
    dollar = token.startswith("$")
    body = token[1:]  # callers only pass a %name or $name token
    match = _IDENT.match(body)
    if match is None or match.start() != 0:
        raise EelError(f"{where}: expected a reference, found '{token}'")
    name = match.group(0)
    rest = body[match.end():]
    if not rest:
        return Ref(name, [], dollar)
    if not rest.startswith("[") or not rest.endswith("]"):
        raise EelError(f"{where}: malformed reference '{token}'")
    return Ref(name, parse_terms(rest[1:-1], where), dollar)


def _split_args(text: str, where: str) -> list:
    """Split a comma-separated argument list at top level."""
    parts = []
    depth = 0
    current = ""
    for char in text:
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
            if depth < 0:
                raise EelError(f"{where}: unbalanced parentheses in '{text}'")
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    if current.strip() or parts:
        parts.append(current)
    return [part.strip() for part in parts if part.strip()]


def parse_leaf(text: str, where: str) -> Leaf:
    """Parse Leaf(arg, name=value, ...)."""
    text = text.strip()
    match = _IDENT.match(text)
    if match is None:
        raise EelError(f"{where}: expected a leaf call, found '{text}'")
    name = match.group(0)
    rest = text[match.end():].strip()
    if not rest:
        return Leaf(name, [])
    if not rest.startswith("(") or not rest.endswith(")"):
        raise EelError(f"{where}: malformed leaf call '{text}'")
    args = []
    for raw in _split_args(rest[1:-1], where):
        if "=" in raw:
            key, _, value = raw.partition("=")
            args.append(Arg(key.strip(), _parse_value(value.strip(), where)))
        else:
            args.append(Arg("", _parse_value(raw, where)))
    return Leaf(name, args)


def _parse_value(token: str, where: str):
    if token.startswith("%") or token.startswith("$"):
        return _parse_ref(token, where)
    if token.startswith("["):
        return parse_terms(token[1:-1], where)
    return _decode_scalar(token)


def _parse_bind(token: str, where: str) -> Bind:
    token = token.strip()
    if not token.startswith("%"):
        raise EelError(f"{where}: expected a binding, found '{token}'")
    body = token[1:]
    if "[" in body:
        if not body.endswith("]"):
            raise EelError(f"{where}: malformed result binding '{token}'")
        name, _, index = body.partition("[")
        return Bind(name, parse_terms(index[:-1], where), True)
    return Bind(body, [], False)


def parse_statement(text: str, where: str):
    """Parse one let/foreach/endfor line."""
    if text.startswith("let "):
        rest = text[4:].strip()
        if "=" not in rest:
            raise EelError(f"{where}: let without '='")
        lhs, _, rhs = rest.partition("=")
        binds = [_parse_bind(part, where) for part in lhs.split(",") if part.strip()]
        return LetStmt(binds, parse_leaf(rhs, where))
    if text.startswith("foreach "):
        rest = text[len("foreach "):].split()
        if len(rest) not in (2, 3):
            raise EelError(f"{where}: malformed foreach '{text}'")
        domain = rest[0]
        index = rest[1][1:] if rest[1].startswith("%") else rest[1]
        card = rest[2][1:] if len(rest) == 3 and rest[2].startswith("%") else ""
        return ForeachStmt(domain, index, card, [])
    raise EelError(f"{where}: unknown statement '{text}'")


def load_types(path) -> dict:
    """Load the type table."""
    table = {}
    for line_no, line in enumerate(_read_lines(path), start=1):
        text = line.strip()
        if not text:
            continue
        where = f"{path}:{line_no}"
        if not text.startswith("type "):
            raise EelError(f"{where}: expected a type declaration")
        parts = text.split()
        name = parts[1]
        fields = dict(part.split("=", 1) for part in parts[2:] if "=" in part)
        kind = fields.get("kind")
        if kind not in ("vreg", "mask"):
            raise EelError(f"{where}: type kind must be vreg or mask")
        table[name] = TypeDef(
            name=name,
            kind=kind,
            elem=fields.get("elem", ""),
            elem_bits=int(fields.get("elem_bits", fields.get("bits", 0))),
            lanes=int(fields.get("lanes", 0)),
            gran=fields.get("gran", ""),
            packed=int(fields.get("packed", 1)),
            of=fields.get("of", ""),
        )
    return table


def load_primitives(path) -> dict:
    """Load the primitive registry."""
    registry = {}
    current = None
    for line_no, line in enumerate(_read_lines(path), start=1):
        text = line.strip()
        if not text:
            continue
        where = f"{path}:{line_no}"
        if text.startswith("prim "):
            parts = text.split()
            fields = dict(part.split("=", 1) for part in parts[2:] if "=" in part)
            current = Primitive(
                name=parts[1],
                builder=fields.get("builder", "value"),
                results=int(fields.get("results", 1)),
                op=fields.get("op", ""),
                op_template=fields.get("op_template", ""),
                typerule=fields.get("typerule", ""),
                operands=[],
                attrs=[],
            )
            if current.name in registry:
                raise EelError(f"{where}: duplicate primitive {current.name}")
            registry[current.name] = current
            continue
        if current is None:
            raise EelError(f"{where}: clause outside a prim block")
        if text.startswith("operand "):
            parts = text.split()
            if len(parts) != 3:
                raise EelError(f"{where}: operand needs <argname> <role>")
            if parts[2] not in ("value", "mask"):
                raise EelError(f"{where}: operand role must be value or mask")
            current.operands.append((parts[1], parts[2]))
            continue
        if text.startswith("attr "):
            parts = text.split()
            if len(parts) < 3 or parts[2] not in ("int", "str"):
                raise EelError(f"{where}: attr needs <name> <int|str>")
            fields = dict(part.split("=", 1) for part in parts[3:] if "=" in part)
            default = _decode_scalar(fields["default"]) if "default" in fields else ""
            if parts[2] == "int" and not isinstance(default, int):
                default = 0
            current.attrs.append(
                AttrSpec(parts[1], parts[2], "required" in parts, default)
            )
            continue
        raise EelError(f"{where}: unknown prim clause '{text}'")
    return registry


def load_rules(path) -> dict:
    """Load the rule table."""
    rules = {}
    current = None
    stack = []
    for line_no, line in enumerate(_read_lines(path), start=1):
        text = line.strip()
        if not text:
            continue
        where = f"{path}:{line_no}"
        if text.startswith("rule "):
            if stack:
                raise EelError(f"{where}: unterminated foreach in {current.name}")
            current = Rule(text.split()[1], {}, [])
            rules[current.name] = current
            continue
        if current is None:
            raise EelError(f"{where}: statement outside a rule block")
        target = stack[-1].body if stack else current.body
        if text.startswith("key "):
            for token in text[4:].split():
                if "=" in token:
                    key, _, value = token.partition("=")
                    current.key[key] = value
            continue
        if text == "endfor":
            if not stack:
                raise EelError(f"{where}: endfor without foreach")
            stack.pop()
            continue
        statement = parse_statement(text, where)
        if isinstance(statement, ForeachStmt):
            stack.append(statement)
        target.append(statement)
    if stack:
        raise EelError(f"{path}: unterminated foreach")
    return rules
