# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host-tensor boundary helpers for ``@pto.jit``."""

from __future__ import annotations

import ctypes
import inspect
import numbers
from dataclasses import dataclass

from ._diagnostics import host_tensor_metadata_error
from ._types import _ensure_non_storage_only_authored_dtype, _resolve, index, ptr


def _normalize_tensor_shape(shape):
    try:
        return tuple(int(dim) for dim in shape)
    except TypeError as exc:
        raise host_tensor_metadata_error("missing iterable .shape") from exc
    except ValueError as exc:
        raise host_tensor_metadata_error(".shape must contain integer-like dimensions") from exc


def _normalize_tensor_strides(tensor):
    stride_method = getattr(tensor, "stride", None)
    if callable(stride_method):
        try:
            return tuple(int(dim) for dim in stride_method())
        except TypeError as exc:
            raise host_tensor_metadata_error(".stride() must return an iterable of integer-like dimensions") from exc
        except ValueError as exc:
            raise host_tensor_metadata_error(".stride() must return integer-like dimensions") from exc
    strides = getattr(tensor, "strides", None)
    if strides is None:
        raise host_tensor_metadata_error("missing .strides or .stride()")
    try:
        return tuple(int(dim) for dim in strides)
    except TypeError as exc:
        raise host_tensor_metadata_error(".strides must be iterable") from exc
    except ValueError as exc:
        raise host_tensor_metadata_error(".strides must contain integer-like dimensions") from exc


def _extract_tensor_data_handle(tensor):
    for attr_name in ("data_ptr", "ptr"):
        attr = getattr(tensor, attr_name, None)
        if callable(attr):
            value = attr()
        else:
            value = attr
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError) as exc:
                raise host_tensor_metadata_error(
                    f"{attr_name} must return an integer-like data handle"
                ) from exc
    array_interface = getattr(tensor, "__array_interface__", None)
    if array_interface is not None:
        data = array_interface.get("data")
        if isinstance(data, tuple) and data:
            try:
                return int(data[0])
            except (TypeError, ValueError) as exc:
                raise host_tensor_metadata_error(
                    "__array_interface__['data'][0] must be an integer-like data handle"
                ) from exc
    raise host_tensor_metadata_error(
        "missing data handle; expected .data_ptr(), .ptr, or __array_interface__"
    )


# ── Launch-time address observation ─────────────────────────────────────────
#
# Launch-time alignment specialization (docs/designs/
# ptodsl-align-fact-specialization.md) turns "the buffer this caller passed
# happens to be aligned" into a pto.assume_divisible fact on the entry argument
# that carries it.  The platform guarantees nothing about kernel arguments, so
# the fact is only sound when it is read from the address the caller actually
# passes at launch time -- never from a declaration.

#: The one alignment modulus M of launch-time alignment specialization.
#:
#: 32 is the byte boundary the VPTO lowering demands before it will select a
#: direct memory form: the generated VMIPAT address-alignment predicate
#: "aligned32" (the masked-store pattern in
#: tools/vmipat-gen/definitions/patterns/memory_basic.py asks for a 32-byte aligned
#: destination; the generated condition renders as "0,1=aligned32" in
#: build/vmipat/VMIPATConditions.gen.inc) gates the pto.vmi.masked_store ->
#: pto.vsts selection.  The design deliberately uses a single fixed modulus
#: instead of deriving it per access or scanning a ladder of classes: an access
#: that needs more than 32 bytes of alignment simply stays conservative, so
#: moving the boundary later is a one-line change here.
ALIGNMENT_FACT_MODULUS = 32


def _known_device_address(handle):
    """Normalize one raw pointer handle to a device byte address, or None.

    Address 0 is the sentinel for "no device address", not an address.  PyTorch
    returns it for empty and meta tensors, FakeTensor returns it with a
    deprecation warning, and a lazy wrapper may raise instead.  Because
    ``0 % 32 == 0``, treating it as observed would classify such an argument as
    *maximally aligned* and select the aligned variant for a buffer that has no
    device address at all.  A real allocation is never at address 0, so 0 --
    and any non-integer handle -- is "unknown", which keeps the launch on the
    conservative path.
    """
    if isinstance(handle, numbers.Integral) and not isinstance(handle, bool):
        address = int(handle)
        if address > 0:
            return address
    return None


def observed_address(value):
    """Return the byte address of one launch value, or None if it has none.

    Reads exactly the handles the launcher marshals
    (``_runtime/launch.py:_as_void_ptr``): a ctypes.c_void_p, an object with a
    callable .data_ptr(), or a Python int address.  data_ptr() wins over a
    ctypes .value when a handle exposes both, because that is the number the
    launch actually passes.  Anything else -- a length, a float scalar, a
    wrapper the launch cannot marshal -- reports None, so a warm-up can never
    build a variant the launch cannot run.

    A ``data_ptr()`` that raises is observed as unknown rather than propagated:
    lazy/wrapper tensors are allowed to have no readable pointer (functorch
    raises; FakeTensor warns today and is slated to raise), and the sound
    decision is "state no fact", not "fail the front end".
    """
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, ctypes.c_void_p):
        return _known_device_address(value.value)
    data_ptr = getattr(value, "data_ptr", None)
    if callable(data_ptr):
        try:
            address = data_ptr()
        except Exception:  # noqa: BLE001 - only the address observation is guarded
            return None
        return _known_device_address(address)
    return _known_device_address(value)


def address_satisfies_alignment(
    address, modulus: int = ALIGNMENT_FACT_MODULUS
) -> bool:
    """Whether an already-observed byte address is a multiple of *modulus*.

    The launcher snapshots each address exactly once and then asks this
    question, so the modulo that selects a variant and the modulo that re-checks
    a bound handle can never disagree.  A missing or non-positive address is
    never turned into an assertion: :func:`observed_address` already reports 0
    as unknown, and this guard keeps a directly supplied 0 from becoming a fact.
    """
    if address is None or address <= 0:
        return False
    return address % modulus == 0


def satisfies_alignment(value, modulus: int = ALIGNMENT_FACT_MODULUS) -> bool:
    """Whether the address this launch value carries is a multiple of *modulus*.

    True is the only case in which stating pto.assume_divisible is sound, so
    everything else reports False: a value with no readable device address, a
    non-positive address (0 is not a real device buffer, so it must not be
    turned into an assertion), and an address that does not divide by the
    modulus.  Prefer :func:`address_satisfies_alignment` when the caller has
    already read the address once.
    """
    return address_satisfies_alignment(observed_address(value), modulus)


@dataclass(frozen=True)
class HostTensorMetadata:
    """Concrete runtime metadata extracted from a Python host tensor."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: object
    data_handle: int


def inspect_host_tensor_metadata(tensor) -> HostTensorMetadata:
    """Extract shape / strides / dtype / data-handle from a Python tensor-like object."""
    shape = _normalize_tensor_shape(getattr(tensor, "shape", None))
    strides = _normalize_tensor_strides(tensor)
    dtype = getattr(tensor, "dtype", None)
    if dtype is None:
        raise host_tensor_metadata_error("missing .dtype")
    return HostTensorMetadata(
        shape=shape,
        strides=strides,
        dtype=dtype,
        data_handle=_extract_tensor_data_handle(tensor),
    )


@dataclass(frozen=True)
class TensorSpec:
    """Static ABI hint for one Python-native ``@pto.jit`` tensor parameter."""

    rank: int
    dtype: object
    address_space: str = "gm"

    def __post_init__(self):
        if self.rank <= 0:
            raise ValueError("tensor_spec(rank=...) expects a positive rank")
        _ensure_non_storage_only_authored_dtype(
            self.dtype,
            context="pto.tensor_spec(...)",
        )

    def entry_arg_types(self):
        data_type = _resolve(ptr(self.dtype, self.address_space))
        index_type = _resolve(index)
        return (
            data_type,
            *([index_type] * self.rank),
            *([index_type] * self.rank),
        )

    def abi_signature(self):
        return (
            "tensor_spec",
            self.rank,
            self.dtype,
            self.address_space,
        )

    def __repr__(self):
        return (
            f"pto.tensor_spec(rank={self.rank}, dtype={self.dtype!r}, "
            f"address_space={self.address_space!r})"
        )


def tensor_spec(*, rank: int, dtype, address_space: str = "gm") -> TensorSpec:
    """Declare the ABI contract of one Python-native ``@pto.jit`` tensor parameter."""
    return TensorSpec(rank=rank, dtype=dtype, address_space=address_space)


class HostTensorValue:
    """Tracing-time proxy for one Python-native tensor at the ``@pto.jit`` boundary."""

    def __init__(self, name: str, spec: TensorSpec, data_handle, shape, strides):
        from ._surface_values import wrap_surface_value
        self.name = name
        self.spec = spec
        self.data_handle = wrap_surface_value(data_handle)
        self.shape = tuple(wrap_surface_value(dim) for dim in shape)
        self.strides = tuple(wrap_surface_value(dim) for dim in strides)
        self.dtype = spec.dtype

    @property
    def rank(self):
        return self.spec.rank

    def __repr__(self):
        return (
            f"<ptodsl.tensor {self.name}: rank={self.rank}, "
            f"dtype={self.dtype!r}, address_space={self.spec.address_space!r}>"
        )


def bind_host_tensor_argument(name: str, spec: TensorSpec, entry_arguments):
    """Bind one flattened entry-ABI slice into a ``HostTensorValue``."""
    expected = 1 + spec.rank + spec.rank
    if len(entry_arguments) < expected:
        raise RuntimeError(
            f"entry ABI for host tensor '{name}' is incomplete: expected {expected} "
            f"arguments, got {len(entry_arguments)}"
        )
    data_handle = entry_arguments[0]
    shape = entry_arguments[1:1 + spec.rank]
    strides = entry_arguments[1 + spec.rank:1 + spec.rank + spec.rank]
    return (
        HostTensorValue(name, spec, data_handle, shape, strides),
        entry_arguments[expected:],
    )


def infer_jit_host_tensor_spec(param: inspect.Parameter):
    """
    Resolve one ``@pto.jit`` positional parameter to a host-tensor contract.

    V1 cannot infer rank/dtype from an unannotated formal parameter while still
    tracing at compile time, so host tensors currently require an explicit
    ``pto.tensor_spec(...)`` ABI hint.
    """
    if isinstance(param.annotation, TensorSpec):
        return param.annotation
    if param.annotation is inspect.Parameter.empty:
        raise TypeError(
            f"@pto.jit positional parameter '{param.name}' uses the host-tensor "
            "boundary but does not declare an ABI hint. Add an annotation such "
            "as `Q: pto.tensor_spec(rank=4, dtype=pto.f32)`."
        )
    return None


def resolve_tensor_data_entry(value):
    """Return the pointer-like data entry behind a host tensor proxy or raw value."""
    if isinstance(value, HostTensorValue):
        return value.data_handle
    return value


def looks_like_host_tensor(value) -> bool:
    """Best-effort predicate for Python-native tensor-like objects at the JIT boundary."""
    if isinstance(value, HostTensorValue):
        return True
    return (
        getattr(value, "shape", None) is not None
        and getattr(value, "dtype", None) is not None
        and (
            callable(getattr(value, "stride", None))
            or getattr(value, "strides", None) is not None
        )
        and (
            callable(getattr(value, "data_ptr", None))
            or getattr(value, "ptr", None) is not None
            or getattr(value, "__array_interface__", None) is not None
        )
    )


__all__ = [
    "ALIGNMENT_FACT_MODULUS",
    "HostTensorMetadata",
    "TensorSpec",
    "HostTensorValue",
    "address_satisfies_alignment",
    "bind_host_tensor_argument",
    "observed_address",
    "satisfies_alignment",
    "tensor_spec",
    "infer_jit_host_tensor_spec",
    "inspect_host_tensor_metadata",
    "looks_like_host_tensor",
    "resolve_tensor_data_entry",
]
