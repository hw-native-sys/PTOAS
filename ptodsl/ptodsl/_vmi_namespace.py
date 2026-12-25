# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public PTODSL namespace for formal VMI APIs."""

from __future__ import annotations

from collections.abc import Sequence

from ptoas.mlir.dialects import pto as _pto
from ptoas.mlir.ir import (
    BF16Type,
    F16Type,
    F32Type,
    Float8E4M3FNType,
    Float8E5M2Type,
    IndexType,
    IntegerType,
    MemRefType,
    UnitAttr,
)

from ._ops_common import _validate_reduction_element_type
from ._ops_common import _normalize_enum_attr
from ._ops_core import unspecified_value as _unspecified_value
from ._scalar_coercion import coerce_scalar_to_type
from ._diagnostics import deprecated
from ._surface_values import _coerce_index_value, _try_get_constant_index, unwrap_surface_value, wrap_surface_value
from ._types import (
    VMI_LANE_COUNTS,
    _ensure_tensor_storage_dtype,
    _resolve,
    _vmi_bf16x2,
    vmi_mask_type,
    vmi_vreg_type,
)


class _UnspecifiedArgument:
    def __repr__(self) -> str:
        return "UNSPECIFIED"


_UNSPECIFIED = _UnspecifiedArgument()


def _missing_vmi_support_error(op_name: str) -> NotImplementedError:
    return NotImplementedError(
        f"{op_name} is not available in the current PTO Python bindings or "
        "backend support. Rebuild PTO Python bindings and update VMI support "
        "for this operation before using the PTODSL pto.vmi surface."
    )


def _generated(op_name: str):
    fn = getattr(_pto, f"vmi_{op_name}", None)
    if fn is None:
        raise _missing_vmi_support_error(f"pto.vmi.{op_name}")
    return fn


def _raw(value):
    return unwrap_surface_value(value)


def _raw_sequence(values):
    if _is_sequence(values):
        return [_raw(value) for value in values]
    return [_raw(values)]


def _is_sequence(value) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _wrap_result(result):
    if hasattr(result, "type"):
        return wrap_surface_value(result)
    try:
        count = len(result)
    except TypeError:
        count = None
    if count is not None:
        return tuple(wrap_surface_value(result[index]) for index in range(count))
    if _is_sequence(result) or hasattr(result, "__iter__"):
        return tuple(wrap_surface_value(value) for value in result)
    return wrap_surface_value(result)


def _type_of(value):
    return _raw(value).type


def _require_result_type(result_type, *, context: str):
    if result_type is None:
        raise TypeError(f"{context} requires explicit result_type")
    return _resolve(result_type)


def _as_vmi_vreg_type(type_obj, *, context: str):
    vreg_type_cls = getattr(_pto, "VMIVRegType", None)
    if vreg_type_cls is None:
        raise _missing_vmi_support_error("!pto.vmi.vreg")
    try:
        return vreg_type_cls(type_obj)
    except Exception as exc:
        raise TypeError(f"{context} expects a !pto.vmi.vreg value, got {type_obj}") from exc


def _vmi_element_type(type_obj, *, context: str):
    return _as_vmi_vreg_type(type_obj, context=context).element_type


def _as_vmi_mask_type(type_obj, *, context: str):
    mask_type_cls = getattr(_pto, "VMIMaskType", None)
    if mask_type_cls is None:
        raise _missing_vmi_support_error("!pto.vmi.mask")
    try:
        return mask_type_cls(type_obj)
    except Exception as exc:
        raise TypeError(f"{context} expects a !pto.vmi.mask value, got {type_obj}") from exc


def _vmi_mask_element_count(mask_type, *, context: str):
    for attr in ("element_count", "elementCount"):
        value = getattr(mask_type, attr, None)
        if value is not None:
            return int(value)
    getter = getattr(mask_type, "getElementCount", None)
    if callable(getter):
        return int(getter())
    raise TypeError(f"{context} could not determine VMI mask lane count from {mask_type}")


def _vmi_layout_attr(type_obj):
    for attr in ("layout", "layout_attr"):
        value = getattr(type_obj, attr, None)
        if value is not None:
            return value
    for getter_name in ("getLayout", "getLayoutAttr"):
        getter = getattr(type_obj, getter_name, None)
        if callable(getter):
            value = getter()
            if value is not None:
                return value
    return None


def _pointer_element_type(type_obj, *, context: str):
    ptr_type_cls = getattr(_pto, "PtrType", None)
    if ptr_type_cls is not None:
        try:
            return ptr_type_cls(type_obj).element_type
        except Exception:
            pass
    try:
        return MemRefType(type_obj).element_type
    except Exception as exc:
        raise TypeError(f"{context} expects a pointer or memref source, got {type_obj}") from exc


def _type_bit_width(type_obj, *, context: str):
    if IntegerType.isinstance(type_obj):
        return IntegerType(type_obj).width
    if _isinstance_pto_type(type_obj, "BF16x2Type"):
        return 32
    if any(
        _isinstance_pto_type(type_obj, type_name)
        for type_name in ("F4E1M2x2Type", "F4E2M1x2Type")
    ):
        return 8
    if Float8E4M3FNType.isinstance(type_obj) or Float8E5M2Type.isinstance(type_obj):
        return 8
    if F16Type.isinstance(type_obj) or BF16Type.isinstance(type_obj):
        return 16
    if F32Type.isinstance(type_obj):
        return 32
    raise TypeError(f"{context} does not support element type {type_obj}")


def _is_vmi_float_element_type(type_obj) -> bool:
    return any(
        cls.isinstance(type_obj)
        for cls in (BF16Type, F16Type, F32Type, Float8E4M3FNType, Float8E5M2Type)
    ) or any(
        _isinstance_pto_type(type_obj, type_name)
        for type_name in ("BF16x2Type", "F4E1M2x2Type", "F4E2M1x2Type")
    )


def _is_vmi_vmula_element_type(type_obj) -> bool:
    if IntegerType.isinstance(type_obj):
        return IntegerType(type_obj).width in (16, 32)
    return (
        F16Type.isinstance(type_obj)
        or BF16Type.isinstance(type_obj)
        or F32Type.isinstance(type_obj)
    )


def _isinstance_pto_type(type_obj, type_name: str) -> bool:
    type_cls = getattr(_pto, type_name, None)
    if type_cls is None:
        return False
    try:
        return type_cls.isinstance(type_obj)
    except Exception:
        return False


def _is_bf16x2_type(type_obj) -> bool:
    return _isinstance_pto_type(type_obj, "BF16x2Type")


def _is_f4x2_type(type_obj) -> bool:
    return any(
        _isinstance_pto_type(type_obj, type_name)
        for type_name in ("F4E1M2x2Type", "F4E2M1x2Type")
    )


def _validate_vmi_vcvt_bf16x2_pair(source_type, result_type, *, context: str) -> bool:
    is_supported_pair = (
        _is_bf16x2_type(source_type) and _is_f4x2_type(result_type)
    ) or (
        _is_f4x2_type(source_type) and _is_bf16x2_type(result_type)
    )
    if is_supported_pair:
        return True
    if _is_bf16x2_type(source_type) or _is_bf16x2_type(result_type):
        raise TypeError(
            f"{context} supports bf16x2 only for bf16x2 <-> "
            f"f4E1M2x2/f4E2M1x2 conversion; got {source_type} -> {result_type}"
        )
    return False


# `rounding` tokens accepted per conversion direction. Mirrors the VMI
# conversion contract (docs/isa/vmi-isa/06-convert.md) and the ptoas verifier
# (lib/PTO/IR/VMI/VMICvt.cpp): FpToSi/FpToUi accept R/A/F/C/Z (F = floor,
# C = ceil; H is not part of that contract), fp narrowing accepts R/A/H/Z, and
# the packed bf16x2 -> f4x2 narrow accepts the full R/A/F/C/Z set.
_VMI_FP_TO_INT_ROUNDING = ("R", "A", "F", "C", "Z")
_VMI_FP_NARROW_ROUNDING = ("R", "A", "H", "Z")
_VMI_PACKED_FP4_ROUNDING = ("R", "A", "F", "C", "Z")


def _vmi_vcvt_rounding_modes(source_elem, result_elem, *, is_bf16x2_to_f4x2):
    if is_bf16x2_to_f4x2:
        return _VMI_PACKED_FP4_ROUNDING
    if _is_vmi_float_element_type(source_elem) and not _is_vmi_float_element_type(
        result_elem
    ):
        return _VMI_FP_TO_INT_ROUNDING
    # FpNarrow (including the same-width bf16<->f16 forms) is the only other
    # direction that accepts `rounding`. Other directions keep the historical
    # set so the ptoas verifier still reports the misuse.
    return _VMI_FP_NARROW_ROUNDING


def _vmi_vcvt_requires_saturate(source_elem, result_elem):
    """``requiresSat`` of the vcvt contract row for this element-type pair."""
    src_bits = _type_bit_width(source_elem, context="pto.vmi.vcvt(..., saturate=...)")
    dst_bits = _type_bit_width(result_elem, context="pto.vmi.vcvt(..., saturate=...)")
    src_is_fp = _is_vmi_float_element_type(source_elem)
    dst_is_fp = _is_vmi_float_element_type(result_elem)
    if src_is_fp and not dst_is_fp:
        # Of the FpToSi/FpToUi rows only f16 -> si32 widens into a 32-bit
        # destination, and there the contract forbids `saturate` because no
        # overflow is possible.
        return not (F16Type.isinstance(source_elem) and dst_bits == 32)
    if src_is_fp and dst_is_fp:
        if src_bits > dst_bits:
            return True
        # Same-width fp-to-fp: only bf16 -> f16 saturates (f16 -> bf16 forbids it).
        return BF16Type.isinstance(source_elem) and F16Type.isinstance(result_elem)
    return src_bits > dst_bits


def _normalize_vmi_vcvt_rounding(mode, *, context: str, allowed=None):
    token = mode
    if not isinstance(token, str):
        token = str(token)
        if "." in token:
            token = token.rsplit(".", 1)[-1]
    normalized = token.strip().upper()
    allowed_modes = set(allowed or _VMI_FP_NARROW_ROUNDING)
    if normalized not in allowed_modes:
        expected = ", ".join(sorted(allowed_modes))
        raise ValueError(
            f"{context} does not support rounding {mode!r}; expected one of {expected}"
        )
    return normalized


def _derive_vcvt_result_type(source, to_dtype, *, context: str):
    if to_dtype is None:
        raise TypeError(f"{context} requires to_dtype")
    source_type = _as_vmi_vreg_type(_type_of(source), context=context)
    elem_type = _ensure_tensor_storage_dtype(to_dtype, context=context)
    return _pto.VMIVRegType.get(
        source_type.element_count,
        elem_type,
        layout=source_type.layout,
    )


def _normalize_vcvt_options(
    source_type,
    result_type,
    *,
    is_bf16x2_pair,
    is_bf16x2_to_f4x2,
    is_f4x2_to_bf16x2,
    rounding,
    saturate,
    context,
    rounding_context,
):
    if rounding is not None:
        if is_f4x2_to_bf16x2:
            raise ValueError(
                f"{context} does not support rounding for "
                "f4E1M2x2/f4E2M1x2 -> bf16x2 conversion"
            )
        rounding = _normalize_vmi_vcvt_rounding(
            rounding,
            context=rounding_context,
            allowed=_vmi_vcvt_rounding_modes(
                source_type.element_type,
                result_type.element_type,
                is_bf16x2_to_f4x2=is_bf16x2_to_f4x2,
            ),
        )
    elif is_bf16x2_to_f4x2:
        rounding = "R"

    if is_bf16x2_to_f4x2 and saturate is not None:
        raise ValueError(
            f"{context} does not support saturate for bf16x2 -> "
            "f4E1M2x2/f4E2M1x2 conversion"
        )
    if is_f4x2_to_bf16x2 and saturate is not None:
        raise ValueError(
            f"{context} does not support saturate for "
            "f4E1M2x2/f4E2M1x2 -> bf16x2 conversion"
        )
    if saturate is None and not is_bf16x2_pair:
        # Default only for contract rows that actually require saturation.
        # f16 -> si32 widens into a 32-bit destination and the contract forbids
        # `saturate` there, so it must stay absent.
        if _vmi_vcvt_requires_saturate(
            source_type.element_type, result_type.element_type
        ):
            saturate = "SAT"
    return rounding, saturate


def _check_vmi_lane_count(lanes: int, *, context: str) -> None:
    if lanes not in VMI_LANE_COUNTS:
        raise ValueError(
            f"{context} requires lanes to be one of 1, 2, 4, 8, 64, 128, 256; "
            f"got {lanes}"
        )


def _check_vmi_operand_lanes(vectors, mask, *, context: str) -> None:
    """Validate public logical lengths before emitting an operation."""
    expected_lanes = None
    for name, value in vectors:
        lanes = _vmi_vreg_element_count(_type_of(value), context=context)
        _check_vmi_lane_count(lanes, context=f"{context} {name}")
        if expected_lanes is not None and lanes != expected_lanes:
            raise ValueError(
                f"{context} requires matching logical lane counts; "
                f"{name} has {lanes}, expected {expected_lanes}"
            )
        expected_lanes = lanes
    mask_type = _as_vmi_mask_type(
        _type_of(_required_mask(mask, context=context)), context=context
    )
    mask_lanes = _vmi_mask_element_count(mask_type, context=context)
    _check_vmi_lane_count(mask_lanes, context=f"{context} mask")
    if mask_lanes != expected_lanes:
        raise ValueError(
            f"{context} requires matching logical lane counts; "
            f"mask has {mask_lanes}, expected {expected_lanes}"
        )


def _derive_vinterpret_cast_result_type(source, to_dtype, *, context: str):
    if to_dtype is None:
        raise TypeError(f"{context} requires to_dtype")
    source_type = _as_vmi_vreg_type(_type_of(source), context=context)
    source_lanes = source_type.element_count
    source_elem_type = source_type.element_type
    target_elem_type = _ensure_tensor_storage_dtype(to_dtype, context=context)
    source_bits = _type_bit_width(source_elem_type, context=context)
    target_bits = _type_bit_width(target_elem_type, context=context)
    total_bits = source_type.element_count * source_bits
    if total_bits % target_bits != 0:
        raise TypeError(
            f"{context} requires the source bit count to be divisible by the "
            f"target element width; got {source_type.element_count}x"
            f"{source_elem_type} -> {target_elem_type}"
        )
    target_lanes = total_bits // target_bits
    _check_vmi_lane_count(target_lanes, context=context)
    if target_lanes != source_lanes and source_type.layout is not None:
        raise TypeError(
            f"{context} cannot preserve the source layout across a lane-count "
            f"change ({source_type} -> {target_lanes}x{target_elem_type}); "
            "layouts are tied to the source lane count"
        )
    layout = source_type.layout if target_lanes == source_lanes else None
    return _pto.VMIVRegType.get(
        target_lanes,
        target_elem_type,
        layout=layout,
    )


def _derive_vbrc_result_type(value, size, *, context: str):
    if size is None:
        raise TypeError(f"{context} requires size")
    _check_vmi_lane_count(size, context=context)
    raw_value = _raw(value)
    if not hasattr(raw_value, "type"):
        raise TypeError(
            f"{context} requires a typed scalar such as pto.f32(0.0) or "
            "a VMI vector input; plain Python scalars are ambiguous"
        )
    value_type = raw_value.type
    if _is_vmi_vreg_type(value_type):
        elem_type = _vmi_element_type(value_type, context=context)
    else:
        elem_type = value_type
    return _pto.VMIVRegType.get(size, elem_type)


def _derive_vci_result_type(base, size, *, context: str):
    if size is None:
        raise TypeError(f"{context} requires size")
    _check_vmi_lane_count(size, context=context)
    raw_base = _raw(base)
    if not hasattr(raw_base, "type"):
        raise TypeError(
            f"{context} requires a typed scalar such as pto.i32(0) or "
            "pto.f32(0.0); plain Python scalars are ambiguous"
        )
    elem_type = raw_base.type
    # Dynamic loop indices (TileLang T.serial / scf.for IVs) are MLIR index.
    # VCI requires an integer/float sreg element type; Ascend uses i32.
    # Coerce index → signless i32 so pto.vmi.vci(dynamic_base) lowers to
    # ``VCI Vd, Sn`` instead of failing ODS (index) or verify (i64).
    if IndexType.isinstance(elem_type):
        elem_type = IntegerType.get_signless(32)
    return _pto.VMIVRegType.get(size, elem_type)


def _physical_lanes_per_part(elem_type, *, context: str) -> int | None:
    """A5 256B physical VL lane count for VCI element types, else None."""
    if IntegerType.isinstance(elem_type):
        width = IntegerType(elem_type).width
        if width == 8:
            return 256
        if width == 16:
            return 128
        if width == 32:
            return 64
        return None
    # Float: f16→128, f32→64 (match getDataLanesPerPart).
    name = str(elem_type)
    if "f16" in name or "bf16" in name:
        return 128
    if "f32" in name:
        return 64
    return None


def _check_vci_group_tiles_phys_vl(elem_type, size, group, *, context: str) -> None:
    # One group is exactly the ordinary continuous iota, including tails that
    # do not tile physical VL (for example i32 size=100).
    if group == 1:
        return
    group_size = size // group
    phys = _physical_lanes_per_part(elem_type, context=context)
    if phys is None:
        return
    if group_size % phys != 0 and phys % group_size != 0:
        raise ValueError(
            f"{context} requires group_size ({group_size}) to divide or be a "
            f"multiple of physical lanes per part ({phys}) for element type "
            f"{elem_type}"
        )


def _derive_vmull_result_types(a, b, *, context: str):
    lhs_type = _as_vmi_vreg_type(_type_of(a), context=context)
    rhs_type = _as_vmi_vreg_type(_type_of(b), context=context)
    if lhs_type != rhs_type:
        raise TypeError(f"{context} requires a and b to have identical VMI vreg types")
    element_type = lhs_type.element_type
    if not IntegerType.isinstance(element_type):
        raise TypeError(f"{context} requires 32-bit integer vectors")
    integer_type = IntegerType(element_type)
    if integer_type.width != 32:
        raise TypeError(f"{context} requires 32-bit integer vectors")
    return lhs_type, rhs_type


def _derive_carry_result_types(lhs, rhs, mask, *, carry_in=None, context: str):
    lhs_type = _as_vmi_vreg_type(_type_of(lhs), context=context)
    rhs_type = _as_vmi_vreg_type(_type_of(rhs), context=context)
    if lhs_type != rhs_type:
        raise TypeError(f"{context} requires lhs and rhs to have identical VMI vreg types")
    element_type = lhs_type.element_type
    if not IntegerType.isinstance(element_type) or IntegerType(element_type).width != 32:
        raise TypeError(f"{context} requires 32-bit integer vectors")

    mask_type = _as_vmi_mask_type(_type_of(mask), context=context)
    if _vmi_mask_element_count(mask_type, context=context) != lhs_type.element_count:
        raise TypeError(f"{context} requires the mask lane count to match the data vectors")
    if carry_in is not None:
        carry_in_type = _as_vmi_mask_type(_type_of(carry_in), context=context)
        if carry_in_type != mask_type:
            raise TypeError(f"{context} requires carry_in and mask to have identical VMI mask types")
    return lhs_type, mask_type


def _derive_hist_result_type(acc, *, context: str):
    """acc must be 16-bit unsigned or signless integer; result is always ui16."""
    acc_type = _as_vmi_vreg_type(_type_of(acc), context=context)
    element_type = acc_type.element_type
    if not IntegerType.isinstance(element_type):
        raise TypeError(
            f"{context} requires acc element type to be ui16 or i16, "
            f"got {element_type}"
        )
    int_type = IntegerType(element_type)
    if int_type.width != 16 or int_type.is_signed:
        raise TypeError(
            f"{context} requires acc element type to be ui16 or i16, "
            f"got {element_type}"
        )
    return _pto.VMIVRegType.get(
        acc_type.element_count,
        IntegerType.get_unsigned(16),
        layout=acc_type.layout,
    )


def _normalize_indexed_offsets(offsets, *, context: str, loc=None, ip=None):
    """Interpret integer offsets as same-width unsigned element positions.

    This is a bit-preserving DSL adaptation, not a bounds check or an integer
    width conversion. The memory op's verifier still owns payload/index-width
    compatibility, including its 16-bit/32-bit offset requirements.
    """
    offsets_type = _as_vmi_vreg_type(_type_of(offsets), context=context)
    element_type = offsets_type.element_type
    if not IntegerType.isinstance(element_type):
        raise TypeError(f"{context} requires integer offset vector elements")
    integer_type = IntegerType(element_type)
    if integer_type.width not in (8, 16, 32):
        raise TypeError(f"{context} requires 8-bit, 16-bit or 32-bit integer offsets")
    _check_vmi_lane_count(offsets_type.element_count, context=f"{context} offsets")
    if integer_type.is_unsigned:
        return offsets
    return _VMINamespace.vinterpret_cast(
        offsets, IntegerType.get_unsigned(integer_type.width), loc=loc, ip=ip
    )


def _indexed_memory_element_bit_width(type_obj, *, context: str):
    """Return payload storage width without changing arithmetic type support."""
    if _isinstance_pto_type(type_obj, "HiF8x2Type"):
        return 16
    if any(
        _isinstance_pto_type(type_obj, type_name)
        for type_name in ("HiF8Type", "F8E8M0Type")
    ):
        return 8
    return _type_bit_width(type_obj, context=context)


def _prepare_indexed_offsets(
    offsets, payload_element_type, *, context: str, loc=None, ip=None
):
    """Normalize bits, then zero-extend carriers to the hardware index width.

    B32 memory accepts 8/16-bit carriers by widening them to ui32; B8/B16
    memory widens only byte carriers to ui16. Wider offsets are never narrowed.
    """
    offsets = _normalize_indexed_offsets(offsets, context=context, loc=loc, ip=ip)
    element_type = _vmi_element_type(_type_of(offsets), context=context)
    payload_bits = _indexed_memory_element_bit_width(payload_element_type, context=context)
    target_bits = 32 if payload_bits == 32 else 16
    if IntegerType(element_type).width < target_bits:
        offsets = _VMINamespace.vcvt(
            offsets, IntegerType.get_unsigned(target_bits), loc=loc, ip=ip
        )
    return offsets


def _derive_vgather_result_type(result_elem_type, offsets, *, context: str):
    offsets_type = _as_vmi_vreg_type(_type_of(offsets), context=context)
    # 8-bit integer sources use the B16 gather promotion path (i8 -> i16,
    # ui8 -> ui16, si8 -> si16).
    if IntegerType.isinstance(result_elem_type):
        source_int_type = IntegerType(result_elem_type)
        if source_int_type.width == 8:
            if source_int_type.is_unsigned:
                result_elem_type = IntegerType.get_unsigned(16)
            elif source_int_type.is_signed:
                result_elem_type = IntegerType.get_signed(16)
            else:
                result_elem_type = IntegerType.get_signless(16)
    return _pto.VMIVRegType.get(
        offsets_type.element_count,
        result_elem_type,
        layout=offsets_type.layout,
    )


def _derive_vgatherb_result_type(source, mask, *, context: str):
    mask_type = _as_vmi_mask_type(_type_of(mask), context=context)
    result_element_type = _pointer_element_type(_type_of(source), context=context)
    result_layout = _vmi_layout_attr(mask_type)
    return _pto.VMIVRegType.get(
        _vmi_mask_element_count(mask_type, context=context),
        result_element_type,
        layout=result_layout,
    )


def _derive_vmi_reduce_result_type(source, group, *, context: str):
    source_type = _as_vmi_vreg_type(_type_of(source), context=context)
    element_type = source_type.element_type
    if IntegerType.isinstance(element_type) and IntegerType(element_type).width == 8:
        raise ValueError(
            f"{context}: 8-bit integer reductions are not supported; "
            "explicitly convert the source to a supported 16-bit or 32-bit type"
        )
    result_lanes = 1
    if group is not None:
        try:
            result_lanes = int(group)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{context} requires group to be an integer when provided") from exc
        if result_lanes not in (1, 2, 4, 8):
            raise ValueError(
                f"{context} requires group to be one of 1, 2, 4, 8; "
                f"got {group!r}"
            )
        if source_type.element_count % result_lanes != 0:
            raise ValueError(
                f"{context} requires group to evenly divide the source lane "
                f"count; got group={result_lanes}, lanes={source_type.element_count}"
            )
    return _pto.VMIVRegType.get(result_lanes, source_type.element_type)


def _coerce_scalar_like_vmi_element(vector_value, scalar_value, *, context: str):
    elem_type = _vmi_element_type(_type_of(vector_value), context=context)
    return coerce_scalar_to_type(scalar_value, elem_type, context=context)


def _variadic_mask(mask):
    if mask is None:
        return []
    return _raw_sequence(mask)


def _required_mask(mask, *, context: str):
    if mask is None:
        raise TypeError(f"{context} requires a mask operand")
    return _raw(mask)


def _required_variadic_mask(mask, *, context: str):
    if mask is None:
        raise TypeError(f"{context} requires a mask operand")
    return _raw_sequence(mask)


def _i16_value(value, *, context: str):
    if value is None:
        return None
    return coerce_scalar_to_type(value, IntegerType.get_signless(16), context=context)


def _resolve_vmi_mask_type(size, *, context: str):
    if size is None:
        raise TypeError(f"{context} requires size")
    return _resolve(vmi_mask_type(size))


def _vmi_vreg_element_count(type_obj, *, context: str):
    vreg_type = _as_vmi_vreg_type(type_obj, context=context)
    for attr in ("element_count", "elementCount"):
        value = getattr(vreg_type, attr, None)
        if value is not None:
            return int(value)
    getter = getattr(vreg_type, "getElementCount", None)
    if callable(getter):
        return int(getter())
    raise TypeError(f"{context} could not determine VMI vector lane count from {type_obj}")


def _resolve_vmi_vload_result_type(source, size, *, context: str):
    if size is None:
        raise TypeError(f"{context} requires size")
    _check_vmi_lane_count(size, context=context)
    element_type = _pointer_element_type(_type_of(source), context=context)
    return _pto.VMIVRegType.get(size, element_type)


def _validate_vmi_memory_modes(
    context: str,
    *,
    group,
    stride,
    block_stride,
):
    if group is not None:
        if block_stride is not None:
            raise TypeError(f"{context} does not allow block_stride together with group")
        if stride is None:
            raise TypeError(f"{context} with group=... requires stride")
        return

    if block_stride is not None:
        if stride is not None:
            raise TypeError(f"{context} does not allow stride together with block_stride")
        return

    if stride is not None:
        raise TypeError(f"{context} accepts stride only when group is provided")


def _call_value(op_name: str, *args, **kwargs):
    return _wrap_result(_generated(op_name)(*args, **kwargs))


def _emit_binary(op_name: str, lhs, rhs, mask=None, *, pmode=None, loc=None, ip=None):
    return _call_value(
        op_name,
        _type_of(lhs),
        _raw(lhs),
        _raw(rhs),
        _variadic_mask(mask),
        pmode=pmode,
        loc=loc,
        ip=ip,
    )


def _emit_unary(op_name: str, source, mask=None, *, pmode=None, loc=None, ip=None):
    return _call_value(
        op_name,
        _type_of(source),
        _raw(source),
        _variadic_mask(mask),
        pmode=pmode,
        loc=loc,
        ip=ip,
    )


def _emit_vec_scalar(op_name: str, source, scalar, mask, *, pmode=None, loc=None, ip=None):
    context = f"pto.vmi.{op_name}(...)"
    scalar_value = (
        coerce_scalar_to_type(scalar, IntegerType.get_signless(16), context=context)
        if op_name in {"vshls", "vshrs"}
        else _coerce_scalar_like_vmi_element(source, scalar, context=context)
    )
    return _call_value(
        op_name,
        _type_of(source),
        _raw(source),
        scalar_value,
        _required_mask(mask, context=context),
        pmode=pmode,
        loc=loc,
        ip=ip,
    )


def _emit_binary_or_vec_scalar(
    binary_op_name: str,
    vec_scalar_op_name: str,
    lhs,
    rhs,
    mask=None,
    *,
    commutative=False,
    **kw,
):
    """Dispatch a VMI binary family from the operand kinds."""
    lhs_type = getattr(_raw(lhs), "type", None)
    rhs_type = getattr(_raw(rhs), "type", None)
    if rhs_type is not None and _is_vmi_vreg_type(rhs_type):
        if commutative and (lhs_type is None or not _is_vmi_vreg_type(lhs_type)):
            return _emit_vec_scalar(vec_scalar_op_name, rhs, lhs, mask, **kw)
        return _emit_binary(binary_op_name, lhs, rhs, mask, **kw)
    return _emit_vec_scalar(vec_scalar_op_name, lhs, rhs, mask, **kw)


def _emit_reduce(
    op_name: str,
    source,
    mask,
    *,
    group=None,
    pmode=None,
    loc=None,
    ip=None,
    reassoc=_UNSPECIFIED,
):
    context = f"pto.vmi.{op_name}(...)"
    result_type = _derive_vmi_reduce_result_type(source, group, context=context)
    source_elem_type = _vmi_element_type(_type_of(source), context=context)
    _validate_reduction_element_type(source_elem_type, context=context)
    if op_name == "vcadd":
        if reassoc is _UNSPECIFIED:
            if _is_vmi_float_element_type(source_elem_type):
                raise TypeError(
                    f"{context} on floating-point vectors requires an explicit reassoc "
                    "argument; spell out reassoc=True"
                )
        elif reassoc is not True:
            raise TypeError(
                f"{context} currently supports only reassoc=True; "
                f"received {reassoc!r}"
            )
    kwargs = {"group": group, "pmode": pmode, "loc": loc, "ip": ip}
    if reassoc is not _UNSPECIFIED:
        kwargs["reassoc"] = UnitAttr.get()
    return _call_value(
        op_name,
        result_type,
        _raw(source),
        _required_mask(mask, context=context),
        **kwargs,
    )


class _VMINamespace:
    vreg_type = staticmethod(vmi_vreg_type)
    mask_type = staticmethod(vmi_mask_type)
    bf16x2 = _vmi_bf16x2

    @staticmethod
    def vreg(lanes, dtype, *, loc=None, ip=None):
        """Create an unspecified VMI vector SSA value with the given type."""
        result_type = _resolve(vmi_vreg_type(lanes, dtype))
        return _unspecified_value(result_type, loc=loc, ip=ip)

    @staticmethod
    def mask(lanes, *, loc=None, ip=None):
        """Create an unspecified VMI mask SSA value with the given type."""
        result_type = _resolve(vmi_mask_type(lanes))
        return _unspecified_value(result_type, loc=loc, ip=ip)

    @staticmethod
    def vload(
        source,
        offset,
        *,
        size,
        stride=None,
        block_stride=None,
        group=None,
        loc=None,
        ip=None,
    ):
        _validate_vmi_memory_modes(
            "pto.vmi.vload(...)",
            group=group,
            stride=stride,
            block_stride=block_stride,
        )
        result_type = _resolve_vmi_vload_result_type(
            source,
            size,
            context="pto.vmi.vload(...)",
        )
        return _call_value(
            "vload",
            result_type,
            _raw(source),
            _coerce_index_value(offset),
            stride=None if stride is None else _coerce_index_value(stride),
            block_stride=_i16_value(block_stride, context="pto.vmi.vload(block_stride)"),
            group=group,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vstore(
        values,
        destination,
        offset,
        mask=None,
        *,
        stride=None,
        block_stride=None,
        group=None,
        loc=None,
        ip=None,
    ):
        _validate_vmi_memory_modes(
            "pto.vmi.vstore(...)",
            group=group,
            stride=stride,
            block_stride=block_stride,
        )
        if group is not None and mask is not None:
            raise TypeError("pto.vmi.vstore(...) group mode does not take a mask operand")
        if _is_sequence(values):
            raise TypeError(
                "pto.vmi.vstore(...) expects one VMI vector; interleave vectors "
                "with pto.vmi.vintlv(...) and store each result separately"
            )
        return _generated("vstore")(
            _raw(values),
            _raw(destination),
            _coerce_index_value(offset),
            _variadic_mask(mask),
            stride=None if stride is None else _coerce_index_value(stride),
            block_stride=_i16_value(block_stride, context="pto.vmi.vstore(block_stride)"),
            group=group,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vstore_sqz(value, destination, offset, mask, *, loc=None, ip=None):
        """``pto.vmi.compress_store`` – compress the mask-selected lanes and store them contiguously.

        Logical fused compress+store: lowers to one pto.vsqz + pto.vstur(POST_UPDATE) pair
        per physical part. Returns the destination advanced by ``offset`` and by the mask
        active lanes; feed the result to the next vstore_sqz with offset 0 to keep one
        unaligned store sequence open across iterations. A dynamic mask is supported while
        the result stays inside the store stream (dead, chained, or loop-carried); a
        non-store consumer needs a statically known active-lane count and otherwise reports
        VMI-UNSUPPORTED. A loop-carried result must be dead after the loop, and its offset
        must be loop invariant.
        """
        context = "pto.vmi.vstore_sqz(...)"
        raw_value = _raw(value)
        value_type = _as_vmi_vreg_type(raw_value.type, context=context)
        raw_mask = _raw(mask)
        mask_type = _as_vmi_mask_type(raw_mask.type, context=context)
        value_lanes = _vmi_vreg_element_count(value_type, context=context)
        mask_lanes = _vmi_mask_element_count(mask_type, context=context)
        if mask_lanes != value_lanes:
            raise ValueError(
                f"{context} requires the mask lane count to match the value lane "
                f"count; got mask={mask_lanes}, value={value_lanes}"
            )
        raw_destination = _raw(destination)
        try:
            destination_type = _pto.PtrType(raw_destination.type)
        except Exception as exc:
            raise TypeError(
                f"{context} requires a UB pointer destination, got "
                f"{raw_destination.type}"
            ) from exc
        ub_space = _pto.AddressSpaceAttr.get(_pto.AddressSpace.VEC)
        if destination_type.memory_space != ub_space:
            raise TypeError(
                f"{context} requires a UB pointer destination, got "
                f"{raw_destination.type}"
            )
        if destination_type.element_type != value_type.element_type:
            raise TypeError(
                f"{context} requires the destination element type to match the "
                f"value element type; got destination="
                f"{destination_type.element_type}, value={value_type.element_type}"
            )
        return _call_value(
            "compress_store",
            destination_type,
            raw_value,
            raw_destination,
            _coerce_index_value(offset),
            raw_mask,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vci(base, *, size, order=None, group=None, loc=None, ip=None):
        context = "pto.vmi.vci(...)"
        if group is not None:
            if isinstance(group, bool) or not isinstance(group, int):
                raise TypeError(f"{context} requires group to be a positive Python integer")
            if group <= 0:
                raise ValueError(f"{context} requires group to be positive, got {group!r}")
            if size % group != 0:
                raise ValueError(
                    f"{context} requires size divisible by group; got size={size!r}, group={group!r}"
                )
        result_type = _derive_vci_result_type(base, size, context=context)
        if group is not None:
            _check_vci_group_tiles_phys_vl(
                result_type.element_type, size, group, context=context
            )
        base = coerce_scalar_to_type(
            base,
            _vmi_element_type(result_type, context=context),
            context="pto.vmi.vci(base)",
        )
        return _call_value(
            "vci", result_type, base, order=order, group=group, loc=loc, ip=ip
        )

    @staticmethod
    def vadd(lhs, rhs, mask=None, **kw):
        """Emit VMI vector addition, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vadd", "vadds", lhs, rhs, mask, commutative=True, **kw)

    @staticmethod
    def vaddc(lhs, rhs, mask, *, loc=None, ip=None):
        """Emit a 32-bit integer add with per-lane carry output."""
        context = "pto.vmi.vaddc(...)"
        mask_value = _required_mask(mask, context=context)
        result_type, carry_type = _derive_carry_result_types(
            lhs, rhs, mask_value, context=context
        )
        return _call_value(
            "vaddc",
            result_type,
            carry_type,
            _raw(lhs),
            _raw(rhs),
            mask_value,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vsubc(lhs, rhs, mask, *, loc=None, ip=None):
        """Emit 32-bit subtraction with a per-lane not-borrow output.

        A carry value of 1 means the lane completed without borrow; 0 means
        that the lane borrowed.
        """
        context = "pto.vmi.vsubc(...)"
        mask_value = _required_mask(mask, context=context)
        result_type, carry_type = _derive_carry_result_types(
            lhs, rhs, mask_value, context=context
        )
        return _call_value(
            "vsubc",
            result_type,
            carry_type,
            _raw(lhs),
            _raw(rhs),
            mask_value,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vaddcs(lhs, rhs, carry_in, mask, *, loc=None, ip=None):
        """Emit a 32-bit integer add with carry input and carry output."""
        context = "pto.vmi.vaddcs(...)"
        mask_value = _required_mask(mask, context=context)
        result_type, carry_type = _derive_carry_result_types(
            lhs, rhs, mask_value, carry_in=carry_in, context=context
        )
        return _call_value(
            "vaddcs",
            result_type,
            carry_type,
            _raw(lhs),
            _raw(rhs),
            _raw(carry_in),
            mask_value,
            loc=loc,
            ip=ip,
        )

    vsub = staticmethod(lambda lhs, rhs, mask=None, **kw: _emit_binary("vsub", lhs, rhs, mask, **kw))

    @staticmethod
    def vsubcs(lhs, rhs, carry_in, mask, *, loc=None, ip=None):
        """Emit 32-bit subtraction with per-lane not-borrow carry chaining.

        Each lane computes ``lhs - rhs - (1 - carry_in)``. A carry-in or
        carry-out value of 1 means no borrow; 0 means borrow.
        """
        context = "pto.vmi.vsubcs(...)"
        mask_value = _required_mask(mask, context=context)
        result_type, carry_type = _derive_carry_result_types(
            lhs, rhs, mask_value, carry_in=carry_in, context=context
        )
        return _call_value(
            "vsubcs",
            result_type,
            carry_type,
            _raw(lhs),
            _raw(rhs),
            _raw(carry_in),
            mask_value,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vmul(lhs, rhs, mask=None, **kw):
        """Emit VMI vector multiplication, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vmul", "vmuls", lhs, rhs, mask, commutative=True, **kw)

    @staticmethod
    def vdiv(lhs, rhs, mask=None, *, precision=None, pmode=None, loc=None, ip=None):
        """Emit VMI division, optionally requesting the A5 correctly-rounded path.

        ``precision`` names the AscendC division algorithm, e.g.
        ``precision="0ulp_ftz_true"`` (or ``pto.DivPrecision.Precision0UlpFtzTrue``):
        it annotates the op with ``precisionType`` and the VPTO SoftLib expansion
        materialises the matching sequence.
        """
        result = _emit_binary("vdiv", lhs, rhs, mask, pmode=pmode, loc=loc, ip=ip)
        if precision is not None:
            attr = _normalize_enum_attr(
                precision,
                enum_cls=_pto.DivPrecision,
                attr_cls=_pto.DivPrecisionAttr,
                context="pto.vmi.vdiv precision",
            )
            unwrap_surface_value(result).owner.attributes["precisionType"] = attr
        return result


    @staticmethod
    def vmax(lhs, rhs, mask=None, **kw):
        """Emit VMI maximum, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vmax", "vmaxs", lhs, rhs, mask, commutative=True, **kw)

    @staticmethod
    def vmin(lhs, rhs, mask=None, **kw):
        """Emit VMI minimum, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vmin", "vmins", lhs, rhs, mask, commutative=True, **kw)

    vand = staticmethod(lambda lhs, rhs, mask=None, **kw: _emit_binary("vand", lhs, rhs, mask, **kw))
    vor = staticmethod(lambda lhs, rhs, mask=None, **kw: _emit_binary("vor", lhs, rhs, mask, **kw))
    vxor = staticmethod(lambda lhs, rhs, mask=None, **kw: _emit_binary("vxor", lhs, rhs, mask, **kw))

    @staticmethod
    def vshl(lhs, rhs, mask=None, **kw):
        """Emit VMI shift-left, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vshl", "vshls", lhs, rhs, mask, **kw)

    @staticmethod
    def vshr(lhs, rhs, mask=None, **kw):
        """Emit VMI shift-right, selecting vector or scalar form by type."""
        return _emit_binary_or_vec_scalar("vshr", "vshrs", lhs, rhs, mask, **kw)

    vabs = staticmethod(lambda source, mask=None, **kw: _emit_unary("vabs", source, mask, **kw))
    vneg = staticmethod(lambda source, mask=None, **kw: _emit_unary("vneg", source, mask, **kw))
    vrelu = staticmethod(lambda source, mask=None, **kw: _emit_unary("vrelu", source, mask, **kw))
    vexp = staticmethod(lambda source, mask=None, **kw: _emit_unary("vexp", source, mask, **kw))
    vln = staticmethod(lambda source, mask=None, **kw: _emit_unary("vln", source, mask, **kw))
    vsqrt = staticmethod(lambda source, mask=None, **kw: _emit_unary("vsqrt", source, mask, **kw))
    vnot = staticmethod(lambda source, mask=None, **kw: _emit_unary("vnot", source, mask, **kw))

    @staticmethod
    @deprecated("use pto.vmi.vadd(vector, scalar, mask) instead")
    def vadds(source, scalar, mask, **kw):
        """Deprecated VMI vector-scalar add compatibility entry point."""
        return _emit_vec_scalar("vadds", source, scalar, mask, **kw)

    @staticmethod
    @deprecated("use pto.vmi.vmul(vector, scalar, mask) instead")
    def vmuls(source, scalar, mask, **kw):
        return _emit_vec_scalar("vmuls", source, scalar, mask, **kw)

    @staticmethod
    @deprecated("use pto.vmi.vmax(vector, scalar, mask) instead")
    def vmaxs(source, scalar, mask, **kw):
        return _emit_vec_scalar("vmaxs", source, scalar, mask, **kw)

    @staticmethod
    @deprecated("use pto.vmi.vmin(vector, scalar, mask) instead")
    def vmins(source, scalar, mask, **kw):
        return _emit_vec_scalar("vmins", source, scalar, mask, **kw)

    @staticmethod
    @deprecated("use pto.vmi.vshl(vector, scalar, mask) instead")
    def vshls(source, scalar, mask, **kw):
        return _emit_vec_scalar("vshls", source, scalar, mask, **kw)

    @staticmethod
    @deprecated("use pto.vmi.vshr(vector, scalar, mask) instead")
    def vshrs(source, scalar, mask, **kw):
        return _emit_vec_scalar("vshrs", source, scalar, mask, **kw)

    @staticmethod
    def vcmp(lhs, rhs, seed, cmp, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vcmp",
            _type_of(seed),
            _raw(lhs),
            _raw(rhs),
            _raw(seed),
            cmp,
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vcmps(source, scalar, seed, cmp, *, pmode=None, loc=None, ip=None):
        context = "pto.vmi.vcmps(...)"
        return _call_value(
            "vcmps",
            _type_of(seed),
            _raw(source),
            _coerce_scalar_like_vmi_element(source, scalar, context=context),
            _raw(seed),
            cmp,
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vsel(mask, true_value, false_value, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vsel",
            _type_of(true_value),
            _raw(mask),
            _raw(true_value),
            _raw(false_value),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vselr(source, index, *, loc=None, ip=None):
        return _call_value(
            "vselr",
            _type_of(source),
            _raw(source),
            _raw(index),
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vbrc(value, *, size, group=None, loc=None, ip=None):
        context = "pto.vmi.vbrc(...)"
        result_type = _derive_vbrc_result_type(value, size, context=context)
        raw_value = _raw(value)
        if group is not None and (not hasattr(raw_value, "type") or not _is_vmi_vreg_type(raw_value.type)):
            raise TypeError(f"{context} with group=... requires a VMI vector input")
        if group is not None:
            if isinstance(group, bool) or not isinstance(group, int):
                raise TypeError(f"{context} requires group to be a positive Python integer")
            if group <= 0:
                raise ValueError(f"{context} requires group to be positive, got {group!r}")
            if not hasattr(raw_value, "type") or not _is_vmi_vreg_type(raw_value.type):
                raise TypeError(f"{context} with group=... requires a VMI vector input")
            value_lanes = _vmi_vreg_element_count(raw_value.type, context=context)
            if value_lanes != group:
                raise ValueError(
                    f"{context} with group=... requires the input lane count to match group; "
                    f"got {value_lanes} lanes for group={group}"
                )
        if not hasattr(raw_value, "type") or not _is_vmi_vreg_type(raw_value.type):
            raw_value = coerce_scalar_to_type(
                value,
                _vmi_element_type(result_type, context=context),
                context="pto.vmi.vbrc(value)",
            )
        return _call_value("vbrc", result_type, raw_value, group=group, loc=loc, ip=ip)

    vcadd = staticmethod(lambda source, mask, *, group=1, pmode=None, reassoc=_UNSPECIFIED, loc=None, ip=None: _emit_reduce("vcadd", source, mask, group=1 if group is None else group, pmode=pmode, reassoc=reassoc, loc=loc, ip=ip))
    vcmax = staticmethod(lambda source, mask, *, group=1, pmode=None, loc=None, ip=None: _emit_reduce("vcmax", source, mask, group=1 if group is None else group, pmode=pmode, loc=loc, ip=ip))
    vcmin = staticmethod(lambda source, mask, *, group=1, pmode=None, loc=None, ip=None: _emit_reduce("vcmin", source, mask, group=1 if group is None else group, pmode=pmode, loc=loc, ip=ip))

    @staticmethod
    def vcvt(
        source,
        to_dtype=None,
        mask=None,
        *,
        rounding=None,
        saturate=None,
        pmode=None,
        loc=None,
        ip=None,
    ):
        result_type = _derive_vcvt_result_type(source, to_dtype, context="pto.vmi.vcvt(...)")
        source_type = _as_vmi_vreg_type(
            _type_of(source),
            context="pto.vmi.vcvt(...)",
        )
        is_bf16x2_pair = _validate_vmi_vcvt_bf16x2_pair(
            source_type.element_type,
            result_type.element_type,
            context="pto.vmi.vcvt(...)",
        )
        is_bf16x2_to_f4x2 = is_bf16x2_pair and _is_bf16x2_type(
            source_type.element_type
        )
        is_f4x2_to_bf16x2 = is_bf16x2_pair and _is_f4x2_type(
            source_type.element_type
        )
        rounding, saturate = _normalize_vcvt_options(
            source_type,
            result_type,
            is_bf16x2_pair=is_bf16x2_pair,
            is_bf16x2_to_f4x2=is_bf16x2_to_f4x2,
            is_f4x2_to_bf16x2=is_f4x2_to_bf16x2,
            rounding=rounding,
            saturate=saturate,
            context="pto.vmi.vcvt(...)",
            rounding_context="pto.vmi.vcvt(..., rounding=...)",
        )
        return _call_value(
            "vcvt",
            result_type,
            _raw(source),
            mask=None if mask is None else _raw(mask),
            rounding=rounding,
            saturate=saturate,
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vinterpret_cast(source, to_dtype=None, *, loc=None, ip=None):
        return _call_value(
            "vinterpret_cast",
            _derive_vinterpret_cast_result_type(
                source,
                to_dtype,
                context="pto.vmi.vinterpret_cast(...)",
            ),
            _raw(source),
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vexpdif(x, max_value, mask, *, pmode=None, loc=None, ip=None):
        context = "pto.vmi.vexpdif(...)"
        x_type = _as_vmi_vreg_type(_type_of(x), context=context)
        max_type = _as_vmi_vreg_type(_type_of(max_value), context=context)
        if x_type != max_type:
            raise TypeError(
                f"{context} requires x and max_value to have identical VMI vreg types"
            )
        if not (
            F16Type.isinstance(x_type.element_type)
            or F32Type.isinstance(x_type.element_type)
        ):
            raise TypeError(f"{context} requires f16 or f32 input vectors")
        mask_type = _as_vmi_mask_type(_type_of(mask), context=context)
        if (
            _vmi_mask_element_count(mask_type, context=context)
            != x_type.element_count
        ):
            raise TypeError(f"{context} requires mask and input lane counts to match")
        result_type = _pto.VMIVRegType.get(
            x_type.element_count,
            F32Type.get(),
            layout=x_type.layout if F32Type.isinstance(x_type.element_type) else None,
        )
        return _call_value(
            "vexpdif",
            result_type,
            _raw(x),
            _raw(max_value),
            _required_mask(mask, context="pto.vmi.vexpdif(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vaxpy(x, acc, alpha, mask, *, pmode=None, loc=None, ip=None):
        context = "pto.vmi.vaxpy(...)"
        return _call_value(
            "vaxpy",
            _type_of(acc),
            _raw(x),
            _raw(acc),
            _coerce_scalar_like_vmi_element(x, alpha, context=context),
            _required_mask(mask, context=context),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vlrelu(x, slope, mask, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vlrelu",
            _type_of(x),
            _raw(x),
            _coerce_scalar_like_vmi_element(x, slope, context="pto.vmi.vlrelu(...)"),
            _required_mask(mask, context="pto.vmi.vlrelu(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vprelu(x, alpha, mask, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vprelu",
            _type_of(x),
            _raw(x),
            _raw(alpha),
            _required_mask(mask, context="pto.vmi.vprelu(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vmull(a, b, mask, *, pmode=None, loc=None, ip=None):
        result_type = _type_of(a)
        return _call_value(
            "vmull",
            *_derive_vmull_result_types(a, b, context="pto.vmi.vmull(...)"),
            _raw(a),
            _raw(b),
            _required_mask(mask, context="pto.vmi.vmull(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vmula(acc, lhs, rhs, mask, *, pmode=None, loc=None, ip=None):
        element_type = _vmi_element_type(_type_of(acc), context="pto.vmi.vmula(...)")
        if not _is_vmi_vmula_element_type(element_type):
            raise TypeError(
                "pto.vmi.vmula(...) requires f16, bf16, f32, i16, or i32 "
                f"vector elements; got {element_type}"
            )
        return _call_value(
            "vmula",
            _type_of(acc),
            _raw(acc),
            _raw(lhs),
            _raw(rhs),
            _required_variadic_mask(mask, context="pto.vmi.vmula(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vdhist(acc, source, mask, *, loc=None, ip=None):
        _check_vmi_operand_lanes(
            (("source", source),), mask, context="pto.vmi.vdhist(...)"
        )
        return _call_value(
            "vdhist",
            _derive_hist_result_type(acc, context="pto.vmi.vdhist(...)"),
            _raw(acc),
            _raw(source),
            _required_mask(mask, context="pto.vmi.vdhist(...)"),
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vchist(acc, source, mask, *, loc=None, ip=None):
        _check_vmi_operand_lanes(
            (("source", source),), mask, context="pto.vmi.vchist(...)"
        )
        return _call_value(
            "vchist",
            _derive_hist_result_type(acc, context="pto.vmi.vchist(...)"),
            _raw(acc),
            _raw(source),
            _required_mask(mask, context="pto.vmi.vchist(...)"),
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vgather(source, offsets, mask, *, pmode=None, loc=None, ip=None):
        source_element_type = _pointer_element_type(_type_of(source), context="pto.vmi.vgather(...)")
        offsets = _prepare_indexed_offsets(
            offsets,
            source_element_type,
            context="pto.vmi.vgather(...)",
            loc=loc,
            ip=ip,
        )
        return _call_value(
            "vgather",
            _derive_vgather_result_type(source_element_type, offsets, context="pto.vmi.vgather(...)"),
            _raw(source),
            _raw(offsets),
            _required_mask(mask, context="pto.vmi.vgather(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    @deprecated(
        "pto.vmi.vgatherb is deprecated; prefer pto.vmi.vgather on aligned "
        "B16/B32 offsets"
    )
    def vgatherb(source, offsets, mask, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vgatherb",
            _derive_vgatherb_result_type(source, mask, context="pto.vmi.vgatherb(...)"),
            _raw(source),
            _raw(offsets),
            _required_mask(mask, context="pto.vmi.vgatherb(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vscatter(value, destination, offsets, mask, *, pmode=None, loc=None, ip=None):
        offsets = _prepare_indexed_offsets(
            offsets,
            _vmi_element_type(_type_of(value), context="pto.vmi.vscatter(...)"),
            context="pto.vmi.vscatter(...)",
            loc=loc,
            ip=ip,
        )
        _check_vmi_operand_lanes(
            (("value", value), ("offsets", offsets)),
            mask,
            context="pto.vmi.vscatter(...)",
        )
        return _generated("vscatter")(
            _raw(value),
            _raw(destination),
            _raw(offsets),
            _required_mask(mask, context="pto.vmi.vscatter(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def create_mask(
        active_lanes,
        *,
        size,
        group=None,
        loc=None,
        ip=None,
    ):
        """Create a prefix or grouped-prefix VMI mask.

        ``group`` may be any positive divisor of ``size``.  It is the logical
        mask group count, independent of layout ``num_groups`` and of the
        1/2/4/8 group limit of grouped data operations.
        """
        context = "pto.vmi.create_mask(...)"
        result_type = _resolve_vmi_mask_type(size, context=context)
        if group is None:
            return _call_value("create_mask", result_type, _coerce_index_value(active_lanes), loc=loc, ip=ip)
        if isinstance(group, bool) or not isinstance(group, int):
            raise TypeError(f"{context} requires group to be a positive Python integer")
        if group <= 0:
            raise ValueError(f"{context} requires group to be positive, got {group!r}")
        if size % group != 0:
            raise ValueError(f"{context} requires size to be divisible by group; got size={size!r}, group={group!r}")
        group_size = size // group
        active_lanes_const = _try_get_constant_index(active_lanes)
        if active_lanes_const is not None and active_lanes_const > group_size:
            raise ValueError(
                f"{context} requires active_lanes to be <= the inferred group_size; "
                f"got active_lanes={active_lanes_const!r}, group_size={group_size!r}"
            )
        return _call_value(
            "create_group_mask",
            result_type,
            _coerce_index_value(active_lanes),
            group,
            group_size,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vintlv(lhs, rhs, mask, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vintlv",
            _type_of(lhs),
            _type_of(rhs),
            _raw(lhs),
            _raw(rhs),
            _required_mask(mask, context="pto.vmi.vintlv(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def vdintlv(lhs, rhs, mask, *, pmode=None, loc=None, ip=None):
        return _call_value(
            "vdintlv",
            _type_of(lhs),
            _type_of(rhs),
            _raw(lhs),
            _raw(rhs),
            _required_mask(mask, context="pto.vmi.vdintlv(...)"),
            pmode=pmode,
            loc=loc,
            ip=ip,
        )

    @staticmethod
    def channel_split(source, channels=2, *, loc=None, ip=None):
        """Split one vector into N interleaved logical channels.

        One-in / N-out halving deinterleave: channel 0 takes the even elements
        and channel 1 the odd ones (see the VMIToVPTO lowering).
        """
        context = "pto.vmi.channel_split(...)"
        if channels not in (2, 4):
            raise ValueError(f"{context} supports 2 or 4 channels; got {channels!r}")
        source_type = _as_vmi_vreg_type(_type_of(source), context=context)
        source_lanes = _vmi_vreg_element_count(source_type, context=context)
        if source_lanes % channels != 0:
            raise ValueError(
                f"{context} requires the source lane count to be divisible by "
                f"channels; got {source_lanes} with {channels} channels"
            )
        elem = _vmi_element_type(source_type, context=context)
        result_type = _pto.VMIVRegType.get(source_lanes // channels, elem)
        result_types = [result_type for _ in range(channels)]
        return _call_value("channel_split", result_types, _raw(source), loc=loc, ip=ip)

    @staticmethod
    def channel_merge(*channels, loc=None, ip=None):
        """Merge logical channels by interleaving (inverse of channel_split)."""
        context = "pto.vmi.channel_merge(...)"
        if len(channels) not in (2, 4):
            raise ValueError(f"{context} supports 2 or 4 channels; got {len(channels)}")
        first_type = _as_vmi_vreg_type(_type_of(channels[0]), context=context)
        lanes = _vmi_vreg_element_count(first_type, context=context)
        elem = _vmi_element_type(first_type, context=context)
        for channel in channels[1:]:
            channel_type = _as_vmi_vreg_type(_type_of(channel), context=context)
            if (
                _vmi_vreg_element_count(channel_type, context=context) != lanes
                or _vmi_element_type(channel_type, context=context) != elem
            ):
                raise TypeError(
                    f"{context} requires every channel to share element type and lane count"
                )
        result_lanes = lanes * len(channels)
        if result_lanes not in VMI_LANE_COUNTS:
            raise ValueError(
                f"{context} result lane count must be one of {VMI_LANE_COUNTS}; got {result_lanes}"
            )
        result_type = _pto.VMIVRegType.get(result_lanes, elem)
        return _call_value(
            "channel_merge",
            result_type,
            [_raw(channel) for channel in channels],
            loc=loc,
            ip=ip,
        )



    @staticmethod
    def vunzip(source, to_dtype=None, *, loc=None, ip=None):
        """Unzip every element into its low and high half-width halves.

        to_dtype selects the half element type and defaults to the unsigned
        half-width integer of the source element.
        """
        context = "pto.vmi.vunzip(...)"
        source_type = _as_vmi_vreg_type(_type_of(source), context=context)
        lanes = _vmi_vreg_element_count(source_type, context=context)
        src_bits = _type_bit_width(
            _vmi_element_type(source_type, context=context), context=context
        )
        if src_bits not in (16, 32):
            raise ValueError(
                f"{context} requires a 16- or 32-bit source element so the half "
                f"is 8 or 16 bits; got {src_bits}"
            )
        if to_dtype is None:
            half_type = IntegerType.get_unsigned(src_bits // 2)
        else:
            half_type = _ensure_tensor_storage_dtype(to_dtype, context=context)
            half_bits = _type_bit_width(half_type, context=context)
            if half_bits * 2 != src_bits:
                raise ValueError(
                    f"{context} requires the target element storage width to be "
                    f"exactly half the source width; got {half_bits} for a "
                    f"{src_bits}-bit source"
                )
        result_type = _pto.VMIVRegType.get(lanes, half_type)
        return _call_value(
            "vunzip", result_type, result_type, _raw(source), loc=loc, ip=ip
        )

    @staticmethod
    def vzip(low, high, to_dtype=None, *, loc=None, ip=None):
        """Zip low/high half-width halves back into one wide vector.

        to_dtype selects the wide element type and defaults to the unsigned
        double-width integer of the half element.
        """
        context = "pto.vmi.vzip(...)"
        low_type = _as_vmi_vreg_type(_type_of(low), context=context)
        high_type = _as_vmi_vreg_type(_type_of(high), context=context)
        lanes = _vmi_vreg_element_count(low_type, context=context)
        high_lanes = _vmi_vreg_element_count(high_type, context=context)
        half_elem = _vmi_element_type(low_type, context=context)
        high_elem = _vmi_element_type(high_type, context=context)
        if high_lanes != lanes or high_elem != half_elem:
            raise ValueError(
                f"{context} requires low and high to share one lane count and "
                f"element type; got {lanes}x{half_elem} and "
                f"{high_lanes}x{high_elem}"
            )
        half_bits = _type_bit_width(half_elem, context=context)
        if half_bits not in (8, 16):
            raise ValueError(
                f"{context} requires an 8- or 16-bit half element so the wide "
                f"element is 16 or 32 bits; got {half_bits}"
            )
        if to_dtype is None:
            wide_type = IntegerType.get_unsigned(half_bits * 2)
        else:
            wide_type = _ensure_tensor_storage_dtype(to_dtype, context=context)
            wide_bits = _type_bit_width(wide_type, context=context)
            if wide_bits != half_bits * 2:
                raise ValueError(
                    f"{context} requires the wide element storage width to be "
                    f"exactly twice the half width; got {wide_bits} for a "
                    f"{half_bits}-bit half"
                )
        result_type = _pto.VMIVRegType.get(lanes, wide_type)
        return _call_value(
            "vzip", result_type, _raw(low), _raw(high), loc=loc, ip=ip
        )


def _is_vmi_vreg_type(type_obj) -> bool:
    vreg_type_cls = getattr(_pto, "VMIVRegType", None)
    if vreg_type_cls is None:
        return False
    try:
        return vreg_type_cls.isinstance(type_obj)
    except Exception:
        return False


vmi = _VMINamespace()

__all__ = ["vmi"]
