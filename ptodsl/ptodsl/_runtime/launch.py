# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Launch handles and ctypes dispatch for compiled PTODSL kernels."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._diagnostics import (
    launch_alignment_metadata_missing_error,
    launch_alignment_specialization_mismatch_error,
)
from .._host_tensors import (
    ALIGNMENT_FACT_MODULUS,
    address_satisfies_alignment,
    observed_address,
)
from .._kernel_signature import DeviceParameterSpec, RuntimeScalarParameterSpec
from .._types import _resolve

from ptoas.mlir.ir import BF16Type, Context, F16Type, F32Type, IndexType, IntegerType

if TYPE_CHECKING:
    from .._kernel_compilation import CompiledKernelHandle

def _normalize_stream_ptr(stream):
    if stream is None:
        try:
            import torch
        except ImportError as exc:
            raise ImportError(
                "stream=None requires torch; install torch and torch_npu for default-stream launch"
            ) from exc
        return torch.npu.current_stream()._as_parameter_  # noqa: SLF001

    if isinstance(stream, ctypes.c_void_p):
        return stream
    if isinstance(stream, int):
        return ctypes.c_void_p(stream)
    if hasattr(stream, "value"):
        return ctypes.c_void_p(int(stream.value))
    return stream


def _as_void_ptr(value):
    if isinstance(value, ctypes.c_void_p):
        return value
    if hasattr(value, "data_ptr"):
        return ctypes.c_void_p(value.data_ptr())
    if isinstance(value, int):
        return ctypes.c_void_p(value)
    raise TypeError(f"expected a pointer-like launch argument, got {type(value)!r}")


def _ctype_for_runtime_scalar(annotation):
    try:
        type_obj = _resolve(annotation)
    except RuntimeError as exc:
        if "requires a Context" not in str(exc):
            raise
        with Context():
            type_obj = _resolve(annotation)
    if IndexType.isinstance(type_obj):
        return ctypes.c_int64
    if IntegerType.isinstance(type_obj):
        width = IntegerType(type_obj).width
        if width == 1:
            return ctypes.c_bool
        if width == 8:
            return ctypes.c_int8
        if width == 16:
            return ctypes.c_int16
        if width == 32:
            return ctypes.c_int32
        if width == 64:
            return ctypes.c_int64
    if F32Type.isinstance(type_obj):
        return ctypes.c_float
    if F16Type.isinstance(type_obj) or BF16Type.isinstance(type_obj):
        raise TypeError(
            f"runtime launch does not yet support host scalar marshaling for {type_obj}; "
            "use pto.f32 / integer scalar parameters or tensorize this value for now"
        )
    raise TypeError(f"unsupported @pto.jit runtime scalar launch type {type_obj}")


def _marshal_runtime_scalar(annotation, value):
    ctype = _ctype_for_runtime_scalar(annotation)
    if ctype is ctypes.c_bool:
        return ctype(bool(value))
    return ctype(value)


@dataclass(frozen=True)
class LaunchArgumentSnapshot:
    """One launch's arguments, read and marshaled exactly once.

    A wrapper's ``data_ptr()`` is allowed to move between calls, and three
    separate reads used to select a variant, re-check a bound handle, and pass
    the ABI argument.  A wrapper that reported 0x1000 to the selector and
    0x1008 to the native call would run an aligned variant on unaligned data.
    This snapshot is the launch's single observation of every argument:
    ``satisfaction`` (one bool per positional parameter) selects the variant and
    answers the re-check, and ``marshaled`` is the exact tuple handed to the
    native launch symbol.  Both are derived from the same read.
    """

    satisfaction: tuple
    marshaled: tuple


def _snapshot_device_parameter(value):
    """Read one device launch value's address once and marshal it from that read.

    Mirrors :func:`_as_void_ptr` (a ctypes pointer, an object with a callable
    ``data_ptr()``, or a Python int) while keeping the observed byte address and
    the marshaled ``c_void_p`` derived from one and the same read.
    """
    if isinstance(value, ctypes.c_void_p):
        # Marshal a fresh c_void_p from the observed integer: the native call
        # then cannot follow a later mutation of the caller's ctypes object.
        address = observed_address(value)
        return address, ctypes.c_void_p(address)
    data_ptr = getattr(value, "data_ptr", None)
    if callable(data_ptr):
        raw = data_ptr()
        # observed_address maps 0 (the empty/meta tensor sentinel) and a
        # non-integer handle to "unknown", so neither can state a fact.  The
        # pointer itself still comes from this one read; a data_ptr() that
        # raises cannot be launched at all, because there is no address to pass.
        return observed_address(raw), ctypes.c_void_p(raw)
    if isinstance(value, int) and not isinstance(value, bool):
        return observed_address(value), ctypes.c_void_p(value)
    # A bool or an unsupported handle keeps the historical marshal behavior
    # (_as_void_ptr's TypeError) but states no address.
    return observed_address(value), _as_void_ptr(value)


def snapshot_launch_arguments(
    kernel_signature, args, *, modulus: int = ALIGNMENT_FACT_MODULUS
) -> LaunchArgumentSnapshot:
    """Observe and marshal one launch's arguments in a single pass.

    This is the authoritative read of the launch values.  Variant selection
    (:meth:`KernelCompiler.compile_for_snapshot`), the bound-handle fact
    re-check, and the native call all consume the returned snapshot, so a
    ``data_ptr()`` that changes between calls can never make one of them
    disagree with another.
    """
    args = tuple(args)
    parameters = kernel_signature.positional_parameters
    if len(args) != len(parameters):
        raise TypeError(
            f"expected {len(parameters)} launch argument(s), got {len(args)}"
        )

    satisfaction = []
    marshaled = []
    for param, value in zip(parameters, args):
        if isinstance(param, DeviceParameterSpec):
            address, marshaled_value = _snapshot_device_parameter(value)
        elif isinstance(param, RuntimeScalarParameterSpec):
            address = observed_address(value)
            marshaled_value = _marshal_runtime_scalar(param.annotation, value)
        else:
            raise TypeError(f"unsupported launch parameter spec: {param!r}")
        satisfaction.append(address_satisfies_alignment(address, modulus))
        marshaled.append(marshaled_value)
    return LaunchArgumentSnapshot(tuple(satisfaction), tuple(marshaled))


def _marshal_launch_args(kernel_signature, args):
    """Marshal launch arguments (kept for callers that do not need the addresses)."""
    return list(snapshot_launch_arguments(kernel_signature, args).marshaled)


def build_and_load_native_library(compiled: CompiledKernelHandle):
    """Build this specialization if needed and return ``(library, path, symbol)``.

    Delegates to ``CompiledKernelHandle.native_library()`` so launch handles and
    host-symbol callers share one loaded library for the specialization.
    """
    library, launch_symbol = compiled.native_library()
    return library, compiled.native_library_path(), launch_symbol


class LaunchHandle:
    """Callable launch binding returned by ``compiled[grid, stream]``."""

    def __init__(self, compiled: CompiledKernelHandle, grid: int, stream):
        if not isinstance(grid, int) or grid <= 0:
            raise ValueError("launch grid must be a positive integer")
        self._compiled = compiled
        self._grid = grid
        self._stream = stream
        self._launch_fn = None
        self._launch_symbol = None

    def __call__(self, *args):
        return self.launch(
            snapshot_launch_arguments(self._compiled.kernel_signature, args)
        )

    def launch(self, snapshot: LaunchArgumentSnapshot):
        """Run the bound variant on one already-snapshotted launch.

        The snapshot is the launch's only observation: this call verifies the
        facts against it and passes exactly the pointers it marshaled, so a
        handle can never verify one address and pass another.
        """
        self._check_alignment_specialization(snapshot)
        self._ensure_launch_fn()
        self._launch_fn(
            ctypes.c_uint32(self._grid),
            _normalize_stream_ptr(self._stream),
            *snapshot.marshaled,
        )

    def bind(self):
        """Build/load this specialization and resolve its launch symbol.

        A launch calls this before marshaling any argument, so a build failure
        is distinguishable from a failure of the native call itself.  The
        result is cached: a retry after a failed build simply attempts the
        build again.
        """
        self._ensure_launch_fn()
        return self

    def _ensure_launch_fn(self):
        if self._launch_fn is not None:
            return

        # The compiled handle owns the loaded library: every launch handle for
        # one specialization shares a single build, even with the optional
        # persistent cache disabled (CompiledKernelHandle.native_library).
        lib, launch_symbol = self._compiled.native_library()
        fn = getattr(lib, launch_symbol)
        fn.argtypes = _launch_argtypes(self._compiled.kernel_signature)
        fn.restype = None
        self._launch_fn = fn
        self._launch_symbol = launch_symbol

    def _check_alignment_specialization(self, snapshot):
        """Re-check a launch snapshot against the facts this handle is bound to.

        The handle executes one compiled variant, whose ``pto.assume_divisible``
        facts are true only for the buffers it was compiled for.  One modulo per
        address parameter confirms they still hold, using the same single
        observation the native call receives.  Only a *lost* fact is an error --
        running such a variant would violate its own IR assumption, which is
        undefined behaviour.  A buffer that is more aligned than required only
        means the variant does not use the extra alignment, so it stays valid;
        that is also why a handle compiled with ``compile()`` (no facts) keeps
        accepting any buffers.
        """
        compiled = self._compiled
        expected = compiled.alignment_facts
        if not expected:
            return
        address_parameters = compiled.alignment_parameter_indices()
        if not address_parameters:
            # The handle states facts but the build metadata that says which
            # arguments they constrain is missing.  Skipping the re-check would
            # run IR whose assumption may be false, so refuse the launch.
            raise launch_alignment_metadata_missing_error(
                compiled.ir_function_name, facts=expected
            )
        observed = compiled.kernel_signature.alignment_facts_from_satisfaction(
            snapshot.satisfaction, address_parameters
        )
        observed_set = set(observed)
        if any(name not in observed_set for name in expected):
            raise launch_alignment_specialization_mismatch_error(
                compiled.ir_function_name,
                modulus=ALIGNMENT_FACT_MODULUS,
                expected=expected,
                observed=observed,
            )


def _launch_argtypes(kernel_signature):
    argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    for param in kernel_signature.positional_parameters:
        if isinstance(param, DeviceParameterSpec):
            argtypes.append(ctypes.c_void_p)
            continue
        if isinstance(param, RuntimeScalarParameterSpec):
            argtypes.append(_ctype_for_runtime_scalar(param.annotation))
            continue
        raise TypeError(f"unsupported launch parameter spec: {param!r}")
    return argtypes


def parse_launch_spec(launch_spec) -> tuple[int, object]:
    if not isinstance(launch_spec, tuple) or len(launch_spec) != 2:
        raise TypeError(
            "compiled launch syntax expects compiled[grid, stream]; "
            f"got {type(launch_spec)!r} with length "
            f"{len(launch_spec) if isinstance(launch_spec, tuple) else 'n/a'}"
        )
    grid, stream = launch_spec
    return grid, stream


__all__ = [
    "LaunchArgumentSnapshot",
    "LaunchHandle",
    "build_and_load_native_library",
    "parse_launch_spec",
    "snapshot_launch_arguments",
]
