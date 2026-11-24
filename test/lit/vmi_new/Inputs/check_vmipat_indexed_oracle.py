# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Negative controls for ordered indexed-memory graph comparison."""

from types import SimpleNamespace

from check_vmipat_indexed_memory import (
    ContiguousMemRefSpec, IdentityMemRefSpec, ScalarSpec, adapt_identity_memref_ports,
    canonical_block, compare_with_native,
)


def check_memref_adapter(spec_type=IdentityMemRefSpec):
    rule = SimpleNamespace(pattern="adapter_probe", count=1,
                           sources=(spec_type("!pto.ptr<i32, ub>"), ScalarSpec("index")))
    graph = [
        '^bb0(%arg0: !pto.ptr<i32, ub>, %arg1: index):',
        '%0 = "pto.addptr"(%arg0, %arg1) : (!pto.ptr<i32, ub>, index) -> !pto.ptr<i32, ub>',
        '"func.return"(%0) : (!pto.ptr<i32, ub>) -> ()',
    ]
    native = [
        '^bb0(%arg7: memref<8192xi32, #pto.address_space<vec>>, %arg8: index):',
        '%0 = "pto.castptr"(%arg7) : (memref<8192xi32, #pto.address_space<vec>>) -> !pto.ptr<i32, ub>',
        '%1 = "pto.addptr"(%0, %arg8) : (!pto.ptr<i32, ub>, index) -> !pto.ptr<i32, ub>',
        '"func.return"(%1) : (!pto.ptr<i32, ub>) -> ()',
    ]
    graphs = {"fragment_adapter_probe": graph}
    compare_with_native(graphs, {"f0": native}, [rule])
    if canonical_block(adapt_identity_memref_ports(graph, rule)) != canonical_block(native):
        raise ValueError("identity adapter did not preserve the expected typed address DAG")
    mutations = {
        "offset": native[:2] + [native[2].replace("%arg8", "%arg7"), native[3]],
        "missing_offset": native[:2] + [native[3].replace("%1", "%0")],
        "element": [line.replace("i32", "i16") for line in native],
        "space": [line.replace("<vec>", "<global>") for line in native],
        "layout": [line.replace("8192xi32,", "8192xi32, strided<[1], offset: 1>,") for line in native],
        "cast_result_type": [native[0], native[1].replace("ptr<i32", "ptr<i16"), *native[2:]],
        "missing_cast": [native[0], native[2].replace("%0", "%arg7"), native[3]],
    }
    for label, mutant in mutations.items():
        try:
            compare_with_native(graphs, {"f0": mutant}, [rule])
        except ValueError:
            continue
        raise ValueError(f"comparison accepted memref adapter mutation: {label}")
    print(f"INDEXED_ORACLE_MEMREF identity=pass negative_controls={len(mutations)} types=pass offset=pass")


def check_memory_effects():
    block = [
        '^bb0(%arg0: !pto.ptr<i32, ub>, %arg1: !pto.vreg<64xi32>, %arg2: !pto.mask<b32>):',
        '%0 = "pto.vgather2_bc"(%arg0, %arg1, %arg2)'
        ' : (!pto.ptr<i32, ub>, !pto.vreg<64xi32>, !pto.mask<b32>) -> !pto.vreg<64xi32>',
        '"pto.vsts"(%arg1, %arg0, %arg2) : (!pto.vreg<64xi32>, !pto.ptr<i32, ub>, !pto.mask<b32>) -> ()',
        '%1 = "pto.vgather2_bc"(%arg0, %arg1, %arg2)'
        ' : (!pto.ptr<i32, ub>, !pto.vreg<64xi32>, !pto.mask<b32>) -> !pto.vreg<64xi32>',
        '"func.return"(%1) : (!pto.vreg<64xi32>) -> ()',
    ]
    mutations = {
        "unused_read": block[:-1] + [block[1].replace("%0 =", "%2 ="), block[-1]],
        "read_before_store_result": block[:-1] + [block[-1].replace("%1", "%0")],
        "missing_unused_read": block[:1] + block[2:],
        "reads_before_store": block[:2] + [block[3], block[2], block[4]],
    }
    for intern in (False, True):
        for label, mutant in mutations.items():
            shared = {} if intern else None
            if canonical_block(block, interner=shared) == canonical_block(mutant, interner=shared):
                raise ValueError(f"comparison accepted memory effect mutation: {label} intern={intern}")
        renamed = [line.replace("%0", "%8").replace("%1", "%9") for line in block]
        shared = {} if intern else None
        if canonical_block(block, interner=shared) != canonical_block(renamed, interner=shared):
            raise ValueError("effect identities depend on textual SSA names")
    print(f"INDEXED_ORACLE_READS unused=pass identity=pass order=pass negative_controls={len(mutations)} modes=2")


def main():
    block = [
        '^bb0(%arg0: i32, %arg1: i32):',
        '%0 = "pto.constant"() <{value = 1 : i32}> : () -> i32',
        '%1 = "pto.constant"() <{value = 2 : i32}> : () -> i32',
        '"pto.sprclr"() <{reg = "AR"}> : () -> ()',
        '"pto.sprclr"() <{reg = "SQZN"}> : () -> ()',
        '"func.return"(%0, %1) : (i32, i32) -> ()',
    ]
    expected = canonical_block(block)
    renamed = [line.replace("%arg0", "%arg7").replace("%arg1", "%arg8")
               for line in block]
    if canonical_block(renamed) != expected:
        raise ValueError("argument renaming changed the comparison")
    reordered = block[:1] + [block[2], block[1]] + block[3:]
    if canonical_block(reordered) != expected:
        raise ValueError("independent constant scheduling changed the comparison")
    swapped = block[:-1] + ['"func.return"(%1, %0) : (i32, i32) -> ()']
    if canonical_block(swapped) == expected:
        raise ValueError("comparison accepted swapped result positions")
    swapped = block[:3] + [block[4], block[3]] + block[5:]
    if canonical_block(swapped) == expected:
        raise ValueError("comparison accepted reordered side effects")
    print("INDEXED_ORACLE_ORDER results=pass effects=pass ssa=pass")
    check_memref_adapter()
    check_memref_adapter(ContiguousMemRefSpec)
    check_memory_effects()


if __name__ == "__main__":
    main()
