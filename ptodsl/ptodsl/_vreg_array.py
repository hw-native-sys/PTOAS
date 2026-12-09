# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Function-local arrays of VMI vector registers.

``pto.alloc_buffer((Q,), pto.vmi.vreg(L, dtype))`` declares one array of complete
logical vector registers. The result is a handle, not a Python value: reading and
writing it emits ``pto.local_array_get`` / ``pto.local_array_set``, which is
addressable storage rather than a traced value. The index is written as an
ordinary ``index`` operand, so nothing about the array goes through Python list
slot analysis or loop ``iter_args`` inference.

The index must fold to a compile-time constant before layout assignment: a
constant, or an induction variable of a loop that ``vmi-vreg-array-sroa`` can
unroll. This target has no 2048-bit access at a dynamic address, so an index that
survives as a runtime value (a kernel argument, an unfoldable loop bound) is
reported by the compiler instead of being lowered to a stack access.

The array never escapes the kernel body: the handle only lives on the Python side
and every access is an op on the same declared array.
"""

from ptoas.mlir.dialects import pto as _pto
from ptoas.mlir.ir import Type

from ._surface_values import unwrap_surface_value

_ONLY_RANK_ONE = (
    "pto.alloc_buffer(...) with a pto.vmi.vreg element supports a rank-1 array: "
    "the per-part split and the local-array lowering are single-index"
)


class _VRegArrayHandle:
    """Addressable handle of a declared ``!pto.local_array<Qx!pto.vmi.vreg<...>>``."""

    # ``length`` and ``element_type`` are plain attributes rather than
    # properties: callers read them to size loops, and keeping the descriptor
    # protocol out of the class leaves it with one ordering rule (dunder access
    # methods only).
    __slots__ = ("_array", "length", "element_type")

    def __init__(self, array, length, element_type):
        self._array = array
        self.length = length
        self.element_type = element_type

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        return _pto.LocalArrayGetOp(
            self.element_type, self._array, [_coerce_index(index, "read")]
        ).result

    def __setitem__(self, index, value):
        _pto.LocalArraySetOp(
            self._array, [_coerce_index(index, "write")], _coerce_value(value)
        )

    def __iter__(self):
        raise TypeError(
            f"a pto.vmi.vreg array of {self.length} elements cannot be iterated: "
            "only a[i] reads and a[i] = value writes are supported, and each of "
            "them is a real array access rather than a value snapshot of the "
            "whole array"
        )

    def __bool__(self):
        raise TypeError(
            f"a pto.vmi.vreg array of {self.length} elements has no truth value; "
            "read an element with a[i]"
        )


def _coerce_index(index, what):
    if isinstance(index, tuple):
        raise TypeError(f"{_ONLY_RANK_ONE}, got {len(index)} indices for {what}")
    if isinstance(index, slice):
        raise TypeError(
            f"a pto.vmi.vreg array cannot be sliced for {what}; index a single element"
        )
    from ._ops_common import _coerce_index as coerce

    return coerce(index, context=f"pto.vmi.vreg array {what}")


def _coerce_value(value):
    value = unwrap_surface_value(value)
    if not hasattr(value, "type"):
        raise TypeError(
            "a pto.vmi.vreg array element can only be assigned a vector-register "
            f"value; got {type(value).__name__}"
        )
    return value


def _element_type_from(dtype):
    """The logical vreg element type @p dtype names, or None.

    Two spellings name the same element type:

    * ``pto.vmi.vreg_type(L, dtype)`` is the lazy type descriptor, which is the
      canonical form;
    * ``pto.vmi.vreg(L, dtype)`` builds an unspecified vector SSA value, so a
      caller who already writes it inside a kernel body can hand that value over
      and the array takes its type.
    """
    from ._types import _VMIVRegDescriptor

    if isinstance(dtype, _VMIVRegDescriptor):
        return dtype.resolve()

    value = unwrap_surface_value(dtype)
    value_type = getattr(value, "type", None)
    if value_type is not None and _pto.VMIVRegType.isinstance(value_type):
        return value_type
    return None


def is_vreg_array_element(dtype) -> bool:
    """Whether @p dtype asks ``alloc_buffer`` for an array of logical vregs."""
    return _element_type_from(dtype) is not None


def _static_length(shape) -> int:
    if isinstance(shape, int) and not isinstance(shape, bool):
        dims = (shape,)
    elif isinstance(shape, (list, tuple)):
        dims = tuple(shape)
    else:
        raise TypeError(
            "pto.alloc_buffer(shape, pto.vmi.vreg(...)) expects an int or a "
            "tuple/list of static dimensions"
        )
    if len(dims) != 1:
        raise ValueError(f"{_ONLY_RANK_ONE}, got {len(dims)} dimensions")
    raw = unwrap_surface_value(dims[0])
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise TypeError(
            "pto.alloc_buffer(shape, pto.vmi.vreg(...)) requires a static "
            f"integer length; got {type(raw).__name__}"
        )
    if raw <= 0:
        raise ValueError(
            f"pto.alloc_buffer(shape, pto.vmi.vreg(...)) requires a positive "
            f"length, got {raw}"
        )
    return raw


def alloc_vreg_array(shape, dtype, kwargs):
    """Declare a function-local array of logical vector registers."""
    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(
            "pto.alloc_buffer(...) with a pto.vmi.vreg element does not accept "
            f"keyword argument(s): {unexpected}. The array is opaque storage: "
            "its length is static, its elements are written by the caller in "
            "order, and its access index may be a runtime scalar."
        )
    length = _static_length(shape)
    element_type = _element_type_from(dtype)
    array_type = Type.parse(f"!pto.local_array<{length}x{element_type}>")
    op = _pto.DeclareLocalArrayOp(array_type)
    return _VRegArrayHandle(op.array, length, element_type)
