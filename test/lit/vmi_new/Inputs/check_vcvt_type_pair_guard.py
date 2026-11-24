# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check every historical unified vcvt type pair against the guard.

The 185-pair inventory below is the pre-guard domain.  The retained set has
grown only by the documented radix-2 float8/hif8 -> f16/bf16 widening pair:
A5 has no single conversion for it, so the unified vcvt expands it through f32
before layout assignment.  f8E8M0 and tf32 remain outside that contract, and
signless i8/i16 widening remains rejected.
"""

import subprocess
import sys


I8 = ("si8", "ui8", "i8")
I16 = ("si16", "ui16", "i16")
I32 = ("si32", "ui32", "i32")
FP8 = ("f8E4M3", "f8E4M3FN", "f8E4M3FNUZ", "f8E4M3B11FNUZ",
       "f8E5M2", "f8E5M2FNUZ")
F = ("f16", "bf16", "f32", "tf32")
Q = FP8 + ("!pto.hif8", "!pto.f8E8M0", "!pto.hif8x2",
           "!pto.f4E1M2x2", "!pto.f4E2M1x2")
q = FP8 + ("!pto.hif8", "!pto.f8E8M0")
PACKED_FP4 = ("!pto.f4E1M2x2", "!pto.f4E2M1x2")
BITS = {**{name: 8 for name in I8 + FP8 + q + PACKED_FP4},
        **{name: 16 for name in I16 + ("f16", "bf16")},
        **{name: 32 for name in I32 + ("f32", "tf32", "!pto.bf16x2")}}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def old_pairs():
    table = {
        "si8": I16 + I32 + F + Q,
        "ui8": I16 + I32,
        "i8": I16 + I32,
        "si16": I32 + F + Q + I8,
        "ui16": I32 + I8,
        "i16": I32 + I8,
        "si32": F + Q + I16 + I8,
        "ui32": I16 + I8,
        "i32": I16 + I8,
        "f16": ("si32", "bf16", "f32", "tf32") + I8 + ("si16",) + q,
        "bf16": ("f32", "tf32", "si32", "f16") + q,
        "f32": ("si16", "si32", "f16", "bf16") + q,
        "tf32": ("f16", "bf16") + q,
        "!pto.bf16x2": PACKED_FP4,
    }
    table.update({source: F for source in FP8 +
                  ("!pto.hif8", "!pto.f8E8M0")})
    table.update({source: ("!pto.bf16x2",) for source in PACKED_FP4})
    pairs = {(source, destination) for source, destinations in table.items()
             for destination in destinations}
    require(len(pairs) == 185, f"historical pair count: {len(pairs)}")
    return pairs


def radix2_float8_widen_pairs():
    """float8/hif8 -> f16/bf16, expanded through f32 before layout assignment.

    ``VMIExtFOp::verify`` rejects a direct 8-bit -> 16-bit extf because A5 has
    no one-instruction form.  The authored unified vcvt accepts the pair and
    ``lowerVCvt`` emits ``extf`` to f32 followed by ``truncf`` to f16/bf16.
    f8E8M0 is not a float8 type and tf32 is not a result of this contract, so
    neither is added here.
    """
    pairs = {(source, destination) for source in FP8 + ("!pto.hif8",)
             for destination in ("f16", "bf16")}
    require(len(pairs) == 14, f"radix-2 pair count: {len(pairs)}")
    return pairs


def retained_pairs():
    integers = I8 + I16 + I32
    pairs = {(source, destination) for source in integers
             for destination in integers if BITS[source] != BITS[destination]
             and not (source in ("i8", "i16") and
                      BITS[source] < BITS[destination])}
    pairs.update((("si8", "f16"), ("si32", "f32")))
    pairs.update((("f32", "si16"), ("f32", "si32"), ("f16", "si8"),
                  ("f16", "ui8"), ("f16", "i8"), ("f16", "si16"),
                  ("f16", "si32"), ("bf16", "si32")))
    core = ("f16", "bf16", "f32")
    pairs.update((source, destination) for source in core
                 for destination in core if source != destination)
    pairs.update((source, destination) for source in core
                 for destination in FP8)
    pairs.update((("f16", "!pto.hif8"), ("f32", "!pto.hif8")))
    pairs.update((source, "f32") for source in FP8 + ("!pto.hif8",))
    pairs.update(radix2_float8_widen_pairs())
    pairs.update((source, destination) for source in PACKED_FP4
                 for destination in ("!pto.bf16x2",))
    pairs.update(("!pto.bf16x2", destination) for destination in PACKED_FP4)
    require(len(pairs) == 106, f"retained pair count: {len(pairs)}")
    return pairs


def attributes(source, destination):
    source_int = source in I8 + I16 + I32
    destination_int = destination in I8 + I16 + I32
    if source_int and destination_int and BITS[source] > BITS[destination]:
        # Signed narrowing to si8 has no saturating physical form.
        return ' {saturate = "NOSAT"}' if (
            source in ("si16", "si32") and destination == "si8"
        ) else ' {saturate = "SAT"}'
    if not source_int and destination_int:
        return "" if (source, destination) == ("f16", "si32") else (
            ' {saturate = "SAT"}')
    if not source_int and not destination_int and BITS[source] > BITS[destination]:
        return "" if source == "!pto.bf16x2" else ' {saturate = "SAT"}'
    if (source, destination) == ("bf16", "f16"):
        return ' {saturate = "SAT"}'
    return ""


def module_for(source, destination, accepted):
    src = f"!pto.vmi.vreg<64x{source}>"
    dst = f"!pto.vmi.vreg<64x{destination}>"
    signless_widen = (source in ("i8", "i16") and
                      destination in I16 + I32 and
                      BITS[source] < BITS[destination])
    error = "" if accepted else (
        "    // expected-error@+1 {{integer widening from a signless source "
        "is ambiguous}}\n" if signless_widen else
        "    // expected-error@+1 {{unsupported vcvt source/result "
        "element type pair}}\n")
    return ("module {\n"
            f"  func.func @probe(%x: {src}) {{\n"
            f"{error}"
            f"    %y = pto.vmi.vcvt %x{attributes(source, destination)} "
            f": {src} -> {dst}\n"
            "    return\n"
            "  }\n"
            "}\n")


def main():
    historical = old_pairs()
    retained = retained_pairs()
    require(retained <= historical, "retained pair missing from inventory")
    rejected = historical - retained
    require(len(rejected) == 79, f"rejected pair count: {len(rejected)}")
    source = "// -----\n".join(module_for(src, dst, (src, dst) in retained)
                             for src, dst in sorted(historical))
    run = subprocess.run((sys.argv[1], "-", "-split-input-file",
                          "-verify-diagnostics"), input=source, text=True,
                         capture_output=True, timeout=120, check=False)
    require(run.returncode == 0, run.stderr[:6000])
    print("checked 185 vcvt type pairs: 106 retained, 79 rejected")


if __name__ == "__main__":
    main()
