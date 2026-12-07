#!/usr/bin/env python3
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Launch-time alignment facts (docs/designs/ptodsl-align-fact-specialization.md).

The kernel author writes nothing about alignment.  At launch, PTODSL observes
the byte address of every device parameter, checks it against the one fixed
modulus M = 32 (the generated VMIPAT "aligned32" address predicate), and
states a constant pto.assume_divisible on exactly the parameters that satisfy
it.  The specialization cache is keyed on that satisfaction tuple.

The checks below follow the design's test plan.  The last group runs the real
PTOAS VPTO pipeline: a masked store lowers to pto.vsts only when the observed
address proves the 32-byte store boundary, and a launch whose buffers cannot
provide the proof fails loudly instead of producing a wrong lowering.

The launch path is exercised without a device: the native build is replaced by
a recorder, so the normal ``kernel[grid, stream](*args)`` path runs end to end
(observation, variant selection, argument marshaling) and only the actual NPU
call is skipped.
"""

import ctypes
import inspect
import logging
import os
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

from ptodsl import pto
from ptodsl._host_tensors import (
    ALIGNMENT_FACT_MODULUS,
    observed_address,
    satisfies_alignment,
)
from ptodsl._kernel_compilation import (
    DEFAULT_MAX_VARIANTS,
    DISABLE_ALIGNMENT_SPECIALIZATION_ENV,
    MAX_VARIANTS_ENV,
    SPEC_LIMIT_STRICT_ENV,
    SPEC_LOG_ENV,
    CompiledKernelHandle,
)
from ptodsl._runtime.launch import LaunchHandle, snapshot_launch_arguments
from ptodsl._tracing.runtime import _value_is_address

MODULUS = ALIGNMENT_FACT_MODULUS
STREAM = object()


class FakeBuffer:
    """A launch buffer whose device address the host knows, like data_ptr()."""

    def __init__(self, address):
        self._address = address

    def data_ptr(self):
        return self._address


class VaryingBuffer:
    """A buffer whose data_ptr() changes on every call.

    The review case: a wrapper that reports different addresses on successive
    reads must not be able to have the selector verify one and the native call
    receive another.
    """

    def __init__(self, addresses):
        self._addresses = tuple(addresses)
        self.calls = 0

    def data_ptr(self):
        index = min(self.calls, len(self._addresses) - 1)
        self.calls += 1
        return self._addresses[index]


class ZeroAddressBuffer:
    """A buffer whose data_ptr() is 0, like an empty or meta tensor.

    ``0`` means "no device address", not a maximally aligned buffer, even
    though ``0 % 32 == 0``.
    """

    def __init__(self):
        self.calls = 0

    def data_ptr(self):
        self.calls += 1
        return 0


class RaisingBuffer:
    """A lazy wrapper whose backend cannot produce a readable device address."""

    @staticmethod
    def data_ptr():
        raise RuntimeError("lazy backend has no device address")


class NonIntegerBuffer:
    """A wrapper whose data_ptr() is not an integer address."""

    @staticmethod
    def data_ptr():
        return None


class _NullLaunch:
    """Stands in for one ctypes launch symbol; records the ABI arguments only."""

    def __init__(self, recorder):
        self.argtypes = None
        self.restype = None
        self._recorder = recorder

    def __call__(self, *args):
        self._recorder.append(args)
        return None


class _NullLibrary:
    def __init__(self):
        self.calls = []

    def __getattr__(self, symbol):
        if symbol.startswith("__"):
            raise AttributeError(symbol)
        return _NullLaunch(self.calls)


class _FakeNativeBuild:
    """Records which compiled specialization a launch would build on the device."""

    def __init__(self):
        self.handles = []
        self.library = _NullLibrary()

    def record(self, compiled):
        self.handles.append(compiled)
        return (self.library, "launch")


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def _without_device():
    """Replace the native build so the launch path runs without an NPU."""
    fake = _FakeNativeBuild()
    original = CompiledKernelHandle.native_library

    def _record(compiled):
        return fake.record(compiled)

    CompiledKernelHandle.native_library = _record
    return fake, original


def _restore_native_build(original):
    CompiledKernelHandle.native_library = original


@contextmanager
def _no_device():
    """Run launch-path code with the device build recorded instead of executed."""
    fake, original = _without_device()
    try:
        yield fake
    finally:
        _restore_native_build(original)


class _RecordingHandler(logging.Handler):
    """Collect log records so the spec log can be asserted on."""

    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


@contextmanager
def _env(**values):
    """Temporarily set environment knobs; None removes a variable."""
    previous = {}
    for name, value in values.items():
        previous[name] = os.environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = str(value)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _expect_raises(exc_type, needle, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        text = str(exc)
        expect(
            needle in text,
            f"expected the diagnostic to mention {needle!r}; got:\n{text}",
        )
        return exc
    raise AssertionError(f"expected {exc_type.__name__} mentioning {needle!r}")


# ── Kernels ──────────────────────────────────────────────────────────────────
#
# One kernel per check keeps the compiled-specialization counts local and
# unambiguous.  None of them mentions alignment: the issue #1750 shape is an
# i64 address cast to a typed pointer, the pointer probes take gm pointers.


def _issue_1750_body(dst_addr, src_addr, offset_index):
    src = pto.castptr(src_addr, pto.ptr(pto.f32, "ub"))
    dst = pto.castptr(dst_addr, pto.ptr(pto.f32, "ub"))
    mask = pto.vmi.create_mask(64, size=64)
    value = pto.vmi.vload(src, 0, size=64)
    # 64 f32 lanes (256 bytes) per row keeps the byte offset a multiple of 256.
    pto.vmi.vstore(value, dst, offset_index * 64, mask)


@pto.jit(name="align_fact_all_probe", target="a5", backend="vpto", mode="explicit")
def all_aligned_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(name="align_fact_mixed_probe", target="a5", backend="vpto", mode="explicit")
def mixed_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(name="align_fact_weak_probe", target="a5", backend="vpto", mode="explicit")
def weak_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(name="align_fact_length_probe", target="a5", backend="vpto", mode="explicit")
def length_probe(dst_addr: pto.i64, n: pto.i64):
    """n is an integer launch value used only as a length, never as an address."""
    tile = pto.alloc_tile(shape=[1, 64], dtype=pto.f32)
    mask = pto.vmi.create_mask(n, size=64)
    value = pto.vmi.vload(tile.as_ptr(), 0, size=64)
    dst = pto.castptr(dst_addr, pto.ptr(pto.f32, "ub"))
    pto.vmi.vstore(value, dst, 0, mask)


@pto.jit(name="align_fact_addptr_offset_probe", target="a5", backend="vpto", mode="explicit")
def addptr_offset_probe(dst_addr: pto.i64, offset: pto.i64):
    """offset is an i64 that only reaches pto.addptr operand 1 (the offset)."""
    dst = pto.castptr(dst_addr, pto.ptr(pto.f32, "ub"))
    pto.addptr(dst, offset)


@pto.jit(name="align_fact_addptr_base_probe", target="a5", backend="vpto", mode="explicit")
def addptr_base_probe(base: pto.ptr(pto.f32, "gm"), offset: pto.i64):
    """base is the pointer pto.addptr advances; offset must stay a length."""
    pto.addptr(base, offset)


@pto.jit(name="align_fact_pair_pointer_probe", target="a5", backend="vpto", mode="explicit")
def pair_pointer_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    # Use both as addresses: a pointer parameter is an address only when the
    # trace uses it as one, so an untouched parameter would not key a variant.
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


@pto.jit(name="align_fact_wide_pointer_probe", target="a5", backend="vpto", mode="explicit")
def wide_pointer_probe(
    a: pto.ptr(pto.f32, "gm"),
    b: pto.ptr(pto.f32, "gm"),
    c: pto.ptr(pto.f32, "gm"),
    d: pto.ptr(pto.f32, "gm"),
    e: pto.ptr(pto.f32, "gm"),
    f: pto.ptr(pto.f32, "gm"),
):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))
    pto.addptr(c, pto.const(0))
    pto.addptr(d, pto.const(0))
    pto.addptr(e, pto.const(0))
    pto.addptr(f, pto.const(0))


@pto.jit(name="align_fact_warmup_probe", target="a5", backend="vpto", mode="explicit")
def warmup_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(name="align_fact_weak_launch_probe", target="a5", backend="vpto", mode="explicit")
def weak_launch_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(
    name="align_fact_opt_out_probe",
    target="a5",
    backend="vpto",
    mode="explicit",
    do_not_specialize_on_alignment="src_addr",
)
def opt_out_probe(dst_addr: pto.i64, src_addr: pto.i64, offset_index: pto.index):
    _issue_1750_body(dst_addr, src_addr, offset_index)


@pto.jit(name="align_fact_snapshot_probe", target="a5", backend="vpto", mode="explicit")
def snapshot_probe(dst_ptr: pto.ptr(pto.f32, "gm"), src_ptr: pto.ptr(pto.f32, "gm")):
    pto.addptr(dst_ptr, pto.const(0))
    pto.addptr(src_ptr, pto.const(0))


@pto.jit(name="align_fact_zero_address_probe", target="a5", backend="vpto", mode="explicit")
def zero_address_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


@pto.jit(name="align_fact_unused_pointer_probe", target="a5", backend="vpto", mode="explicit")
def unused_pointer_probe(dst_addr: pto.i64, unused_ptr: pto.ptr(pto.f32, "gm")):
    """unused_ptr is a pointer parameter the body never uses as an address."""
    dst = pto.castptr(dst_addr, pto.ptr(pto.f32, "ub"))
    mask = pto.vmi.create_mask(64, size=64)
    value = pto.vmi.vload(dst, 0, size=64)
    pto.vmi.vstore(value, dst, 64, mask)


@pto.jit(name="align_fact_cap_probe", target="a5", backend="vpto", mode="explicit")
def cap_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


@pto.jit(name="align_fact_strict_cap_probe", target="a5", backend="vpto", mode="explicit")
def strict_cap_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


@pto.jit(name="align_fact_disabled_probe", target="a5", backend="vpto", mode="explicit")
def disabled_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


@pto.jit(name="align_fact_spec_log_probe", target="a5", backend="vpto", mode="explicit")
def spec_log_probe(a: pto.ptr(pto.f32, "gm"), b: pto.ptr(pto.f32, "gm")):
    pto.addptr(a, pto.const(0))
    pto.addptr(b, pto.const(0))


# ── Observations ────────────────────────────────────────────────────────────


def check_modulus_and_observation():
    expect(
        MODULUS == 32,
        f"launch-time alignment specialization uses one fixed modulus; got {MODULUS}",
    )
    cases = [
        (0x1000, True),
        (0x1020, True),
        (0x1010, False),   # 16-byte aligned is not enough
        (0x1008, False),
        (0x1011, False),
        (0, False),        # not a real device buffer
        (None, False),
        (True, False),
        (4.0, False),
        (FakeBuffer(0x2000), True),
        (FakeBuffer(0x2010), False),
        (ctypes.c_void_p(0x3000), True),
        (ctypes.c_void_p(0x3001), False),
        (FakeBuffer(0), False),
        (ctypes.c_void_p(0), False),
        (ZeroAddressBuffer(), False),
        (RaisingBuffer(), False),
        (NonIntegerBuffer(), False),
    ]
    for value, expected in cases:
        actual = satisfies_alignment(value)
        expect(
            actual == expected,
            f"satisfies_alignment({value!r}) reported {actual}, expected {expected}",
        )
    logging.info("PASS one fixed modulus and the alignment predicate")


def check_observed_address():
    expect(observed_address(FakeBuffer(0x2010)) == 0x2010, "data_ptr() is the address")
    expect(observed_address(4.0) is None, "a float carries no address")
    expect(observed_address(1000) == 1000, "an integer launch value is its own address")
    expect(
        observed_address(FakeBuffer(0)) is None,
        "data_ptr() == 0 is the 'no device address' sentinel, not an address",
    )
    expect(observed_address(0) is None, "a zero integer is not a device address")
    expect(
        observed_address(ctypes.c_void_p(0)) is None,
        "a NULL ctypes pointer is not a device address",
    )
    expect(
        observed_address(RaisingBuffer()) is None,
        "a data_ptr() that raises states no address instead of a traceback",
    )
    expect(
        observed_address(NonIntegerBuffer()) is None,
        "a non-integer data_ptr() states no address",
    )
    logging.info("PASS observed_address reports only real device addresses")


def check_no_hand_written_annotation():
    expect(
        "assume_divisible" not in inspect.getsource(_issue_1750_body),
        "the kernel must not hand-write an alignment annotation",
    )
    logging.info("PASS the kernel source states nothing about alignment")


# ── Spec case 1: all parameters aligned ─────────────────────────────────────


def check_all_aligned():
    fake, original = _without_device()
    try:
        all_aligned_probe[1, STREAM](0x1000_0000, 0x2000_0000, 0)
    finally:
        _restore_native_build(original)

    entries = all_aligned_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == ("dst_addr", "src_addr"),
        f"every device parameter observed aligned must carry a fact; "
        f"got {compiled.alignment_facts}",
    )
    expect(
        compiled.alignment_parameter_indices() == (0, 1),
        "both entry arguments are addresses",
    )
    ir = compiled.mlir_text()
    expect(
        f"pto.assume_divisible %arg0, {MODULUS} : i64" in ir,
        "the aligned destination must state the observed fact; got:\n" + ir,
    )
    expect(
        f"pto.assume_divisible %arg1, {MODULUS} : i64" in ir,
        "the aligned source must state the observed fact; got:\n" + ir,
    )
    expect(fake.handles[-1] is compiled, "the launch must run the selected variant")
    logging.info("PASS all parameters aligned: both carry a fact, one variant")
    return compiled


# ── Spec case 2: mixed ──────────────────────────────────────────────────────


def check_mixed():
    fake, original = _without_device()
    try:
        # dst is stronger than 32 bytes; src is only 8-byte aligned.
        mixed_probe[1, STREAM](0x1000_0000, 0x2000_0008, 0)
    finally:
        _restore_native_build(original)

    entries = mixed_probe.cached_specializations()
    expect(len(entries) == 1, f"one mixed combination compiles once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == ("dst_addr",),
        f"only the aligned parameter may carry a fact; got {compiled.alignment_facts}",
    )
    ir = compiled.mlir_text()
    expect(f"pto.assume_divisible %arg0, {MODULUS} : i64" in ir, "dst keeps its fact")
    expect(
        "pto.assume_divisible %arg1" not in ir,
        "src must stay conservative; got:\n" + ir,
    )
    logging.info("PASS mixed launch: only the aligned parameter carries a fact")
    return compiled


# ── Spec case 3: none aligned ───────────────────────────────────────────────


def check_none_aligned():
    fake, original = _without_device()
    try:
        weak_probe[1, STREAM](0x1000_0010, 0x2000_0008, 0)
    finally:
        _restore_native_build(original)

    entries = weak_probe.cached_specializations()
    expect(len(entries) == 1, f"one weak combination compiles once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == (),
        f"no parameter observed aligned, so no fact; got {compiled.alignment_facts}",
    )
    expect(compiled is weak_probe.compile(), "the weak launch must be the plain variant")
    expect(
        "pto.assume_divisible" not in compiled.mlir_text(),
        "the plain variant states no fact; got:\n" + compiled.mlir_text(),
    )
    logging.info("PASS none aligned: the plain variant runs, no fact, no vsts")
    return compiled


# ── A zero address is unknown, not maximally aligned ────────────────────────


def check_zero_address_is_unknown():
    """data_ptr() == 0 must state no fact and keep the plain variant.

    Empty and meta tensors report 0, and a lazy wrapper may report 0 too.  A
    real device allocation is never at 0, so the launch must read 0 as
    "unknown" even though 0 % 32 == 0 would look like perfect alignment.
    """
    first = ZeroAddressBuffer()
    second = ZeroAddressBuffer()
    with _no_device() as fake:
        zero_address_probe[1, STREAM](first, second)
    expect(
        first.calls == 1 and second.calls == 1,
        f"a zero-address launch must read each data_ptr() once; got "
        f"{first.calls} and {second.calls}",
    )
    entries = zero_address_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == (),
        f"0 must contribute no alignment fact; got {compiled.alignment_facts}",
    )
    expect(
        compiled is zero_address_probe.compile(),
        "an all-zero launch must run the conservative plain variant",
    )
    expect(
        "pto.assume_divisible" not in compiled.mlir_text(),
        "the plain variant states no fact; got:\n" + compiled.mlir_text(),
    )
    recorded = fake.library.calls[-1]
    expect(
        recorded[2].value is None and recorded[3].value is None,
        "the native call must receive the marshaled zero snapshot; got "
        f"{recorded[2].value!r} and {recorded[3].value!r}",
    )
    logging.info("PASS a zero address states no fact and keeps the plain variant")


def check_zero_address_does_not_hide_other_facts():
    """A zero address must not suppress the other parameter's real fact.

    The conservative decision is per argument, not per launch.
    """
    zero = ZeroAddressBuffer()
    with _no_device() as mixed_fake:
        zero_address_probe[1, STREAM](zero, FakeBuffer(0x2000_0000))
    expect(zero.calls == 1, f"the zero buffer must be read once; got {zero.calls}")
    mixed = mixed_fake.handles[-1]
    expect(
        mixed.alignment_facts == ("b",),
        f"only the genuinely aligned parameter may carry a fact; got "
        f"{mixed.alignment_facts}",
    )
    ir = mixed.mlir_text()
    expect(
        f"pto.assume_divisible %arg1, {MODULUS} : !pto.ptr<f32, gm>" in ir,
        "the aligned parameter keeps its fact; got:\n" + ir,
    )
    expect(
        "pto.assume_divisible %arg0" not in ir,
        "the zero-address parameter must never carry a fact; got:\n" + ir,
    )
    logging.info("PASS a zero address leaves the other parameter's fact intact")


def check_zero_first_read_decides():
    """A wrapper that reports 0 first cannot select the aligned variant.

    It is read once: the first value decides.
    """
    flip = VaryingBuffer([0, 0x3000_0000])
    with _no_device() as flip_fake:
        zero_address_probe[1, STREAM](flip, FakeBuffer(0x4000_0000))
    expect(
        flip.calls == 1,
        f"a moving data_ptr() must still be read exactly once; got {flip.calls}",
    )
    expect(
        flip_fake.handles[-1].alignment_facts == ("b",),
        "the first (zero) observation must decide, not a later aligned read; got "
        f"{flip_fake.handles[-1].alignment_facts}",
    )
    logging.info("PASS the first (zero) observation decides the variant")


# ── Spec case 4: cache behaviour ────────────────────────────────────────────


def check_cache_combinations():
    with _no_device():
        pair_pointer_probe[1, STREAM](0x1000, 0x2000)
        first = pair_pointer_probe.cached_specializations()
        expect(
            len(first) == 1,
            f"one combination must compile once; got {len(first)}",
        )

        # Same combination again: reuse, no growth.
        pair_pointer_probe[1, STREAM](0x3000, 0x4000)
        expect(
            len(pair_pointer_probe.cached_specializations()) == 1,
            "the same combination must hit the cache",
        )

        # New combination: exactly one more artifact.
        pair_pointer_probe[1, STREAM](0x1000, 0x2010)
        second = pair_pointer_probe.cached_specializations()
        expect(
            len(second) == 2,
            f"a new combination compiles exactly once; got {len(second)}",
        )

        # One artifact per distinct combination: this is a per-combination
        # measurement (two requested combinations -> two artifacts), not a bound
        # on the total.  Six address parameters can in principle occur as up to
        # 2**6 combinations; only the ones actually launched are cached.
        wide_pointer_probe[1, STREAM](0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000)
        wide_pointer_probe[1, STREAM](0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 0x6010)
    expect(
        len(wide_pointer_probe.cached_specializations()) == 2,
        "the two launched combinations must cost exactly one artifact each; "
        f"got {len(wide_pointer_probe.cached_specializations())}",
    )
    logging.info("PASS cache: reuse and one artifact per distinct combination")


# ── One address snapshot per launch ─────────────────────────────────────────


def check_one_address_snapshot_per_launch():
    """A moving data_ptr() is read once, and that read keys and is passed."""
    varying = VaryingBuffer([0x1000_0000, 0x1000_0000, 0x1000_0010])
    with _no_device() as fake:
        snapshot_probe[1, STREAM](varying, 0x2000_0000)
    expect(
        varying.calls == 1,
        f"one launch must read data_ptr() exactly once; got {varying.calls} calls",
    )
    entries = snapshot_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == ("dst_ptr", "src_ptr"),
        f"the first snapshot was aligned, so both facts hold; got "
        f"{compiled.alignment_facts}",
    )
    recorded = fake.library.calls[-1]
    expect(
        recorded[2].value == 0x1000_0000,
        "the native call must receive the address the selector verified; got "
        f"{recorded[2].value:#x}",
    )
    expect(
        recorded[3].value == 0x2000_0000,
        f"the second pointer must be the marshaled snapshot; got {recorded[3].value:#x}",
    )
    logging.info("PASS one address snapshot keys, re-checks and marshals a launch")


def _snapshot_specialization():
    """The fact-carrying snapshot_probe artifact, built by one aligned launch."""
    with _no_device():
        snapshot_probe[1, STREAM](0x1000_0000, 0x2000_0000)
    entries = snapshot_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    return entries[0]


def check_bound_handle_uses_the_same_snapshot():
    """A directly bound handle takes the same one-read path.

    The fact re-check and the ABI pointer come from the same snapshot.
    """
    compiled = _snapshot_specialization()
    varying_bound = VaryingBuffer([0x3000_0000, 0x3000_0010, 0x3000_0018])
    with _no_device() as bound_fake:
        compiled[1, STREAM](varying_bound, 0x4000_0000)
    expect(
        varying_bound.calls == 1,
        "a bound handle must also read data_ptr() exactly once; got "
        f"{varying_bound.calls}",
    )
    expect(
        bound_fake.library.calls[-1][2].value == 0x3000_0000,
        "the bound handle must verify and pass the same (first) address",
    )
    logging.info("PASS a bound handle verifies and passes one snapshot")


def check_snapshot_copies_caller_pointer():
    """The snapshot keeps the observed integer, not the caller's c_void_p.

    A caller mutating its own ctypes object after the snapshot cannot change the
    address the native call receives.
    """
    compiled = _snapshot_specialization()
    pointer = ctypes.c_void_p(0x5000_0000)
    snapshot = snapshot_launch_arguments(
        compiled.kernel_signature, (pointer, 0x6000_0000)
    )
    pointer.value = 0x5000_0010
    expect(
        snapshot.marshaled[0].value == 0x5000_0000,
        "the snapshot must keep the observed integer, not alias the caller's "
        f"c_void_p; got {snapshot.marshaled[0].value:#x}",
    )
    expect(
        snapshot.satisfaction == (True, True),
        f"the snapshot's facts must also come from the first read; got "
        f"{snapshot.satisfaction}",
    )
    logging.info("PASS the snapshot does not alias the caller's c_void_p")


# ── Spec case 5: an i64 used only as a length gets no fact ──────────────────


def check_length_only_integer():
    with _no_device():
        length_probe[1, STREAM](0x1000_0000, 64)
    entries = length_probe.cached_specializations()
    expect(len(entries) == 1, f"the length must not add a combination; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == ("dst_addr",),
        f"the i64 length must never carry a fact; got {compiled.alignment_facts}",
    )
    ir = compiled.mlir_text()
    expect(f"pto.assume_divisible %arg0, {MODULUS} : i64" in ir, "the address keeps its fact")
    expect(
        "pto.assume_divisible %arg1" not in ir,
        "an integer used only as a length must not get an alignment fact; got:\n" + ir,
    )
    # A different length value -- divisible by the modulus or not -- must not
    # compile another variant of the same code.
    with _no_device():
        length_probe[1, STREAM](0x1000_0000, 32)
        length_probe[1, STREAM](0x1000_0000, 33)
    expect(
        len(length_probe.cached_specializations()) == 1,
        "the length's divisibility must not key a combination; got "
        f"{len(length_probe.cached_specializations())}",
    )
    logging.info("PASS an i64 used only as a length gets no fact and no combination")


# ── Operand position decides what is an address ────────────────────────────


class _Use:
    """Minimal stand-in for an MLIR OpOperand, matching the fields we read."""

    def __init__(self, owner_name, operand_number):
        self.owner = type("_Owner", (), {"name": owner_name})()
        self.operand_number = operand_number


def check_address_operand_position():
    """Only the base positions of castptr/addptr make an integer an address."""

    def is_address(*uses):
        return _value_is_address(type("_Value", (), {"uses": uses})())

    expect(is_address(_Use("pto.castptr", 0)), "a castptr input is an address")
    expect(is_address(_Use("pto.addptr", 0)), "an addptr base is an address")
    expect(
        not is_address(_Use("pto.addptr", 1)),
        "an addptr element offset is a length, not an address",
    )
    expect(
        not is_address(_Use("arith.addi", 0)),
        "an unrelated integer consumer is not an address",
    )
    logging.info("PASS operand position distinguishes an address from a length")


def check_addptr_offset_is_not_an_address():
    """An i64 used only as an addptr offset gets no fact and keys no variant."""
    with _no_device():
        addptr_offset_probe[1, STREAM](0x1000_0000, 32)
    entries = addptr_offset_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_parameter_indices() == (0,),
        "only the destination is an address; the addptr offset is not; got "
        f"{compiled.alignment_parameter_indices()}",
    )
    expect(
        compiled.alignment_facts == ("dst_addr",),
        f"the offset must carry no fact; got {compiled.alignment_facts}",
    )
    ir = compiled.mlir_text()
    expect(f"pto.assume_divisible %arg0, {MODULUS} : i64" in ir, "dst keeps its fact")
    expect(
        "pto.assume_divisible %arg1" not in ir,
        "the addptr offset must not carry a fact; got:\n" + ir,
    )
    # Changing the offset value -- aligned or not -- must not select another
    # variant: it is a length, not an address.
    with _no_device():
        addptr_offset_probe[1, STREAM](0x1000_0000, 33)
    expect(
        len(addptr_offset_probe.cached_specializations()) == 1,
        "the addptr offset value must not change the cache key; got "
        f"{len(addptr_offset_probe.cached_specializations())} artifacts",
    )
    logging.info("PASS an i64 used only as an addptr offset gets no fact and no variant")


def check_addptr_base_is_an_address():
    """The pointer an addptr advances is an address; its offset is not."""
    with _no_device():
        addptr_base_probe[1, STREAM](0x1000_0000, 32)
    entries = addptr_base_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_parameter_indices() == (0,),
        "the addptr base is an address and the offset is not; got "
        f"{compiled.alignment_parameter_indices()}",
    )
    expect(
        compiled.alignment_facts == ("base",),
        f"the base must carry the fact and the offset must not; got "
        f"{compiled.alignment_facts}",
    )
    ir = compiled.mlir_text()
    expect(
        f"pto.assume_divisible %arg0, {MODULUS} : !pto.ptr<f32, gm>" in ir,
        "the addptr base keeps its fact; got:\n" + ir,
    )
    expect(
        "pto.assume_divisible %arg1" not in ir,
        "the addptr offset must not carry a fact; got:\n" + ir,
    )
    logging.info("PASS the addptr base is an address and its offset is not")


# ── An unused pointer parameter is not an address ──────────────────────────


def check_unused_pointer_parameter():
    """An unused pointer must not key a variant when its alignment changes."""
    with _no_device():
        unused_pointer_probe[1, STREAM](0x1000_0000, 0x2000_0000)
    entries = unused_pointer_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination must compile once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_parameter_indices() == (0,),
        "only the parameter the trace uses as an address is an address parameter; "
        f"got {compiled.alignment_parameter_indices()}",
    )
    expect(
        compiled.alignment_facts == ("dst_addr",),
        f"the unused pointer must carry no fact; got {compiled.alignment_facts}",
    )
    ir = compiled.mlir_text()
    expect(f"pto.assume_divisible %arg0, {MODULUS} : i64" in ir, "dst keeps its fact")
    expect(
        "pto.assume_divisible %arg1" not in ir,
        "an unused pointer parameter must not get an alignment fact; got:\n" + ir,
    )
    # Changing the unused buffer's alignment -- even one byte off -- must not
    # compile or select another variant: the parameter is not in the key.
    with _no_device():
        unused_pointer_probe[1, STREAM](0x1000_0000, 0x2000_0010)
        unused_pointer_probe[1, STREAM](0x1000_0000, 0x2000_0008)
    expect(
        len(unused_pointer_probe.cached_specializations()) == 1,
        "an unused pointer's alignment must not key a variant; got "
        f"{len(unused_pointer_probe.cached_specializations())} artifacts",
    )
    logging.info("PASS an unused pointer parameter carries no fact and no variant")


# ── Spec case 6: warm-up feeds the launch ───────────────────────────────────


def check_warmup_hits_cache():
    expect(
        type(warmup_probe).warmup is type(warmup_probe).compile,
        "warmup must be the compile entry under its intent-revealing name",
    )
    warm = warmup_probe.warmup(launch_args=(0x1000_0000, 0x2000_0000, 0))
    expect(
        warm.alignment_facts == ("dst_addr", "src_addr"),
        f"the warm-up must observe both addresses; got {warm.alignment_facts}",
    )
    fake, original = _without_device()
    try:
        warmup_probe[1, STREAM](0x1000_0000, 0x2000_0000, 0)
    finally:
        _restore_native_build(original)
    expect(
        len(warmup_probe.cached_specializations()) == 1,
        "the launch must hit the warmed variant instead of compiling",
    )
    expect(
        fake.handles[-1] is warm,
        "the launch must run exactly the warmed specialization",
    )
    logging.info("PASS compile(launch_args=...) warms the variant the launch selects")


# ── Bound handles re-check their arguments ──────────────────────────────────


def check_bound_handle_rechecks():
    aligned = all_aligned_probe.compile(launch_args=(0x1000_0000, 0x2000_0000, 0))
    # A handle that observed only the destination also accepts a launch whose
    # source happens to be aligned: an extra fact is never a problem.
    destination_only = mixed_probe.compile(launch_args=(0x1000_0000, 0x2000_0008, 0))
    # A plain handle carries no fact at all, so it accepts any buffers -- the
    # long-standing compile() + compiled[grid, stream](...) usage.
    plain = weak_probe.compile()
    fake, original = _without_device()
    try:
        # Matching arguments run.
        aligned[1, STREAM](0x3000_0000, 0x4000_0000, 0)
        expect(fake.handles[-1] is aligned, "matching arguments must run the bound variant")
        # Stronger arguments still run the bound variant.
        destination_only[1, STREAM](0x3000_0000, 0x4000_0000, 0)
        plain[1, STREAM](0x3000_0000, 0x4000_0000, 0)
        # A weaker buffer must not run IR whose assumption it violates.
        _expect_raises(
            RuntimeError,
            "does not match the alignment specialization",
            aligned[1, STREAM],
            0x1000_0010,
            0x2000_0000,
            0,
        )
    finally:
        _restore_native_build(original)
    logging.info("PASS a bound handle re-checks its arguments with one modulo")


def check_missing_alignment_metadata_is_loud():
    """A fact-carrying handle without build metadata refuses to launch."""
    signature = all_aligned_probe.cached_specializations()[0].kernel_signature

    class _FactOnlyHandle:
        alignment_facts = ("dst_addr",)
        ir_function_name = "align_fact_all_probe"
        kernel_signature = signature

        @staticmethod
        def alignment_parameter_indices():
            return ()

    handle = LaunchHandle(_FactOnlyHandle(), 1, STREAM)
    _expect_raises(
        RuntimeError,
        "build metadata states no address-parameter list",
        handle,
        0x1000_0000, 0x2000_0000, 0,
    )
    logging.info("PASS facts without build metadata raise instead of skipping")


# ── Opt-out ─────────────────────────────────────────────────────────────────


# -- A failed weak launch explains the cause -------------------------------


def check_weak_launch_diagnostic():
    """A launch whose buffers cannot prove an access says which one was weak."""
    original = CompiledKernelHandle.native_library

    def _fail_native_build(compiled):
        raise RuntimeError(
            'loc("kernel.mlir":12:7): error: VMI-UNSUPPORTED: pto.vmi.masked_store '
            "requires a destination address with a proven store alignment: a masked "
            "store needs per-lane write predicates, ..."
        )

    CompiledKernelHandle.native_library = _fail_native_build
    try:
        # The build fails again on a retry: the note must not be lost just
        # because the binding was attempted once.
        for attempt in (1, 2):
            exc = _expect_raises(
                RuntimeError,
                f"{MODULUS}-byte aligned",
                weak_launch_probe[1, STREAM],
                0x1000_0010,
                0x2000_0008,
                0,
            )
            text = str(exc)
            expect(
                "proven store alignment" in text,
                f"attempt {attempt}: the compiler diagnostic must be preserved; got:\n" + text,
            )
            expect(
                "dst_addr" in text,
                f"attempt {attempt}: the note must name the parameter that could not "
                "prove alignment; got:\n" + text,
            )
    finally:
        CompiledKernelHandle.native_library = original
    logging.info("PASS a failed weak launch explains which buffer was too weak")


def check_opt_out():
    with _no_device():
        opt_out_probe[1, STREAM](0x1000_0000, 0x2000_0000, 0)
    entries = opt_out_probe.cached_specializations()
    expect(len(entries) == 1, f"one combination compiles once; got {len(entries)}")
    compiled = entries[0]
    expect(
        compiled.alignment_facts == ("dst_addr",),
        "do_not_specialize_on_alignment must keep the parameter out of the facts; "
        f"got {compiled.alignment_facts}",
    )
    expect(
        "pto.assume_divisible %arg1" not in compiled.mlir_text(),
        "an opted-out parameter must never carry a fact",
    )
    # The opted-out pointer does not multiply the variants even though it moves.
    with _no_device():
        opt_out_probe[1, STREAM](0x1000_0000, 0x3000_0010, 0)
    expect(
        len(opt_out_probe.cached_specializations()) == 1,
        "an opted-out parameter must not key a combination",
    )
    logging.info("PASS do_not_specialize_on_alignment keeps a parameter out of the key")


# ── Bounded growth: cap, strict knob, kill switch, observability ────────────


def check_variant_cap_warns_once_and_falls_back():
    """Overflow warns once, keeps running, and serves the plain variant."""
    expect(
        DEFAULT_MAX_VARIANTS == 32,
        f"the default per-kernel variant cap must be 32; got {DEFAULT_MAX_VARIANTS}",
    )
    with _env(**{MAX_VARIANTS_ENV: 1}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _no_device() as fake:
                cap_probe[1, STREAM](0x1000, 0x2000)   # first fact variant
                cap_probe[1, STREAM](0x1000, 0x2000)   # hit
                cap_probe[1, STREAM](0x1000, 0x2010)   # new fact combination
                overflowed = fake.handles[-1]
                cap_probe[1, STREAM](0x1008, 0x2000)   # another new combination
                cap_probe[1, STREAM](0x1008, 0x2010)   # the plain combination
        expect(
            overflowed.alignment_facts == (),
            "a capped launch must run the plain (no-fact) variant; got "
            f"{overflowed.alignment_facts}",
        )
        expect(
            fake.handles[-1].alignment_facts == (),
            "the plain variant stays the fallback; got "
            f"{fake.handles[-1].alignment_facts}",
        )
        stats = cap_probe.specialization_stats()
        expect(stats["max_variants"] == 1, f"unexpected cap: {stats}")
        expect(stats["fact_variants"] == 1, f"the cap must bound fact variants: {stats}")
        expect(stats["variants"] == 2, f"one fact variant plus the pinned plain: {stats}")
        expect(stats["cap_hits"] == 2, f"both overflowing combinations count: {stats}")
        expect(stats["evictions"] == 0, f"count-cap has no eviction: {stats}")
        expect(stats["misses"] >= 2, f"builds must count as misses: {stats}")
        cap_warnings = [
            warning
            for warning in caught
            if "alignment-variant cap" in str(warning.message)
        ]
        expect(
            len(cap_warnings) == 1,
            f"the overflow warning must be emitted once per kernel; got "
            f"{len(cap_warnings)}",
        )
    logging.info("PASS the variant cap warns once and falls back to the plain variant")


def check_strict_variant_cap_raises():
    """PTODSL_SPEC_LIMIT_STRICT=1 turns overflow into an error."""
    with _env(**{MAX_VARIANTS_ENV: 1, SPEC_LIMIT_STRICT_ENV: 1}):
        with _no_device():
            strict_cap_probe[1, STREAM](0x1000, 0x2000)
            _expect_raises(
                RuntimeError,
                "alignment-variant cap",
                strict_cap_probe[1, STREAM],
                0x1000,
                0x2010,
            )
    logging.info("PASS PTODSL_SPEC_LIMIT_STRICT=1 turns an overflow into an error")


def check_alignment_disable_switch():
    """PTODSL_DISABLE_ALIGNMENT_SPECIALIZATION=1 keeps every launch plain."""
    with _env(**{DISABLE_ALIGNMENT_SPECIALIZATION_ENV: 1}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _no_device():
                disabled_probe[1, STREAM](0x1000, 0x2000)
                disabled_probe[1, STREAM](0x1008, 0x2010)
        entries = disabled_probe.cached_specializations()
        expect(len(entries) == 1, f"the kill switch keeps one plain artifact: {len(entries)}")
        expect(
            entries[0].alignment_facts == (),
            f"the kill switch must state no fact; got {entries[0].alignment_facts}",
        )
        stats = disabled_probe.specialization_stats()
        expect(stats["enabled"] is False, f"stats must report the switch: {stats}")
        disable_warnings = [warning for warning in caught if "disabled by" in str(warning.message)]
        expect(
            len(disable_warnings) == 1,
            f"the kill-switch warning must be emitted once; got {len(disable_warnings)}",
        )
    logging.info("PASS the alignment kill switch runs plain and warns once")


def check_spec_log_reports_new_variants():
    """PTODSL_SPEC_LOG=1 logs one line per newly built variant."""
    handler = _RecordingHandler()
    logger = logging.getLogger("ptodsl.specialization")
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with _env(**{SPEC_LOG_ENV: 1}):
            with _no_device():
                spec_log_probe[1, STREAM](0x1000, 0x2000)
                spec_log_probe[1, STREAM](0x1000, 0x2010)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    lines = [record.getMessage() for record in handler.records]
    expect(
        any(
            "trigger=first-launch" in line
            and "facts=" in line
            and "build_ms=" in line
            and "fact_variants=" in line
            for line in lines
        ),
        f"the first launch must log facts, trigger, count and build time: {lines}",
    )
    expect(
        any("trigger=new-combination" in line for line in lines),
        f"a new combination must log its trigger: {lines}",
    )
    logging.info("PASS PTODSL_SPEC_LOG=1 logs new variants with facts and build time")


# ── VPTO lowering through the real pipeline ─────────────────────────────────


def _resolve_ptoas_binary():
    try:
        from ptodsl._runtime.toolchain import resolve_ptoas_binary

        return resolve_ptoas_binary()
    except Exception:  # noqa: BLE001 - fall back to the in-tree build
        pass
    candidate = Path(__file__).resolve().parents[2] / "build" / "tools" / "ptoas" / "ptoas"
    return candidate if candidate.is_file() else None


def _run_ptoas(ptoas_bin, ir_text, tag):
    with tempfile.TemporaryDirectory() as tmp_dir:
        source = Path(tmp_dir) / f"{tag}.mlir"
        output = Path(tmp_dir) / f"{tag}.vpto.mlir"
        source.write_text(ir_text, encoding="utf-8")
        command = [str(ptoas_bin)]
        header = ptoas_bin.read_bytes()[:2] if ptoas_bin.is_file() else b""
        if header == b"#!":
            command = [sys.executable, str(ptoas_bin)]
        command.extend(
            [str(source), "--pto-backend=vpto", "--emit-vpto", "-o", str(output)]
        )
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=600, check=False
        )
        emitted = output.read_text(encoding="utf-8") if output.is_file() else ""
        return result, emitted


#: Explicit opt-out for the real-pipeline check.  A missing ptoas binary must
#: otherwise fail the test: this check is the only proof that the fact reaches
#: the lowering, so silently skipping it would hide a regression.
VPTO_LOWERING_OPT_OUT_ENV = "PTODSL_SKIP_VPTO_LOWERING"


def check_vpto_lowering(aligned, mixed, weak):
    ptoas_bin = _resolve_ptoas_binary()
    if ptoas_bin is None:
        if os.environ.get(VPTO_LOWERING_OPT_OUT_ENV) == "1":
            logging.info(
                "SKIP VPTO lowering check: %s=1", VPTO_LOWERING_OPT_OUT_ENV
            )
            return
        raise AssertionError(
            "the VPTO lowering check needs a ptoas binary; set PTOAS_BIN or "
            "build tools/ptoas/ptoas, or set "
            f"{VPTO_LOWERING_OPT_OUT_ENV}=1 to opt out explicitly",
        )

    for label, variant in (("all-aligned", aligned), ("mixed", mixed)):
        result, emitted = _run_ptoas(ptoas_bin, variant.mlir_text(), label)
        expect(
            result.returncode == 0,
            f"the {label} variant must compile; ptoas said:\n" + result.stderr,
        )
        expect(
            "pto.vsts" in emitted,
            f"the {label} masked store must lower to pto.vsts; got:\n" + emitted,
        )
        expect(
            "pto.assume_divisible" not in emitted,
            "the fact must be erased before emission",
        )

    # The weak launch keeps the conservative variant.  This kernel's masked store
    # needs the proof, so the compiler rejects it loudly instead of emitting a
    # wrong store -- the design's "failure is loud" case.
    result, emitted = _run_ptoas(ptoas_bin, weak.mlir_text(), "no-fact")
    expect(
        result.returncode != 0,
        "a launch that cannot prove the store boundary must fail, not lower; got:\n"
        + emitted,
    )
    # The generated VMIPAT patterns own the masked-store alignment constraint
    # after the VMI migration; keep the legacy VMI-to-VPTO spelling accepted so
    # the check is about the missing proof, not one diagnostic string.
    missing_alignment_markers = (
        "generated operand constraint is not satisfied",
        "proven store alignment",
    )
    expect(
        any(marker in result.stderr for marker in missing_alignment_markers),
        "the failure must name the missing alignment proof; ptoas said:\n"
        + result.stderr,
    )
    expect("pto.vsts" not in emitted, "the weak variant must never lower to pto.vsts")
    logging.info("PASS VPTO lowering: aligned/mixed -> pto.vsts, unproven -> rejected")


def main():
    check_modulus_and_observation()
    check_observed_address()
    check_no_hand_written_annotation()
    aligned = check_all_aligned()
    mixed = check_mixed()
    weak = check_none_aligned()
    check_zero_address_is_unknown()
    check_zero_address_does_not_hide_other_facts()
    check_zero_first_read_decides()
    check_cache_combinations()
    check_one_address_snapshot_per_launch()
    check_bound_handle_uses_the_same_snapshot()
    check_snapshot_copies_caller_pointer()
    check_length_only_integer()
    check_address_operand_position()
    check_addptr_offset_is_not_an_address()
    check_addptr_base_is_an_address()
    check_unused_pointer_parameter()
    check_warmup_hits_cache()
    check_bound_handle_rechecks()
    check_missing_alignment_metadata_is_loud()
    check_weak_launch_diagnostic()
    check_opt_out()
    check_variant_cap_warns_once_and_falls_back()
    check_strict_variant_cap_raises()
    check_alignment_disable_switch()
    check_spec_log_reports_new_variants()
    check_vpto_lowering(aligned, mixed, weak)
    logging.info("launch-time alignment specialization: PASS")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
