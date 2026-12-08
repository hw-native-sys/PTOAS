# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Base tracing runtimes shared by PTODSL frontends."""

from __future__ import annotations

from ptoas import _core
from ptoas.mlir.dialects import func
from ptoas.mlir.dialects import pto as _pto
from ptoas.mlir.ir import IndexType, InsertionPoint, IntegerType, Location, MemRefType

from .active import activate_runtime, activate_session, require_active_session
from .module_builder import create_kernel_module
from .session import TraceSession
from .._diagnostics import kernel_module_return_value_error
from .._context import make_context
from .._host_tensors import ALIGNMENT_FACT_MODULUS
from .._types import _resolve


#: Ops that consume a value as a device address, mapped to the operand positions
#: that are addresses.  An integer launch argument that reaches one of these
#: positions is an address, so the observed divisibility of the integer is a fact
#: about an address and may be stated.  Only the base operand of pto.addptr
#: counts: its operand 1 is an element offset/length, so an integer used only
#: there keeps no fact (docs/designs/ptodsl-align-fact-specialization.md).
_ADDRESS_OPERAND_POSITIONS = {
    "pto.castptr": frozenset({0}),
    "pto.addptr": frozenset({0}),
}


def _value_is_address(argument) -> bool:
    """Whether the trace used this entry value as a device address.

    Operand position is part of the question: a value is an address only when it
    is the input of pto.castptr or the base of pto.addptr.  The element offset
    of pto.addptr is a length, not an address, so a value that only reaches that
    position must not key a specialization or carry a fact.  A pointer or memref
    parameter obeys the same rule: an unused pointer, or one the body only
    forwards to something that is not an address use, is not an address
    parameter, so a buffer whose alignment churns cannot multiply the variants.
    """
    for use in argument.uses:
        owner_name = getattr(use.owner, "name", None)
        positions = _ADDRESS_OPERAND_POSITIONS.get(owner_name)
        if positions is not None and use.operand_number in positions:
            return True
    return False


def _value_is_pointer(argument) -> bool:
    """Whether this entry value is already a pointer or memref."""
    value_type = argument.type
    return _pto.PtrType.isinstance(value_type) or MemRefType.isinstance(value_type)


def _argument_supports_alignment_fact(argument) -> bool:
    """Whether the value type is a legal operand of pto.assume_divisible."""
    value_type = argument.type
    return (
        _value_is_pointer(argument)
        or IntegerType.isinstance(value_type)
        or IndexType.isinstance(value_type)
    )


def _address_parameters(entry_block, kernel_signature):
    """Yield ``(parameter index, entry argument)`` for every address parameter.

    An entry kernel gives each positional parameter exactly one entry-ABI slot
    (a gm pointer or a runtime scalar), so one slot maps to one entry argument.
    Every argument kind -- pointer, memref, integer, index -- is an address only
    when the trace used it directly as one (pto.castptr operand 0 or the base of
    pto.addptr).  That keeps an unused pointer parameter, an i64 length, and an
    addptr element offset out of the factor set, so the worst case is 2**U for
    the parameters actually used as addresses, not 2**P for every pointer.
    """
    offset = 0
    for index, param in enumerate(kernel_signature.positional_parameters):
        slot_count = len(param.entry_arg_types())
        # The walk below assumes one entry-ABI slot per positional parameter,
        # exactly like KernelSignature.bind_entry_arguments.  Refuse to guess if
        # a future parameter kind publishes more than one slot: a silent skip
        # could attach a fact to the wrong entry argument.
        if slot_count != 1:
            raise RuntimeError(
                "launch-time alignment facts require one entry-ABI slot per "
                f"positional parameter, but parameter {param.name!r} has "
                f"{slot_count}; update _address_parameters to consume slots the "
                "same way KernelSignature.bind_entry_arguments does"
            )
        if offset >= len(entry_block.arguments):
            raise RuntimeError(
                "entry ABI for parameter "
                f"{param.name!r} is incomplete while discovering address parameters"
            )
        argument = entry_block.arguments[offset]
        offset += slot_count
        if not _argument_supports_alignment_fact(argument):
            continue
        if _value_is_address(argument):
            yield index, argument
    if offset != len(entry_block.arguments):
        raise RuntimeError(
            "unexpected trailing entry arguments while discovering address "
            f"parameters: consumed {offset} of {len(entry_block.arguments)}"
        )


def _emit_alignment_fact(entry_block, argument, divisor):
    """Insert an assume-divisible fact for the argument and make it the value.

    The op is Pure and returns its operand, so every use can be rewired to the
    result without changing the program: the value-typed fact then reaches
    casts, addptr and selects exactly as the analysis expects.  It is inserted
    at the top of the entry block so it dominates every use, including uses
    inside nested regions.
    """
    with InsertionPoint.at_block_begin(entry_block):
        fact = _pto.AssumeDivisibleOp(value=argument, divisor=divisor)
    result = fact.result
    argument.replace_all_uses_with(result)
    # replace_all_uses_with also rewired the fact's own operand; restore it so
    # the op states a fact about the argument instead of about itself.
    fact.operation.operands[0] = argument
    return fact


def _validate_emitc_operations(operation, backend=None, supported=None):
    """Reject register-level operations before native EmitC compilation."""
    if operation.name == "builtin.module" and "pto.backend" in operation.attributes:
        backend = str(operation.attributes["pto.backend"]).strip('"')
    name = operation.name
    if backend != "emitc" and name != "builtin.module":
        return
    if backend == "emitc" and supported is None:
        supported = frozenset(_core.get_emitc_supported_operations(operation.context))
    if backend == "emitc" and name.startswith("pto.") and name not in supported:
        raise RuntimeError(
            f"backend='emitc' does not support operation '{name}'; "
            "use backend='vpto' for register-level operations, "
            "or use supported Tile operations with EmitC"
        )
    for region in operation.regions:
        for block in region.blocks:
            for child in block.operations:
                _validate_emitc_operations(child.operation, backend, supported)


class TracingRuntime:
    """Shared module-building runtime for tracing-based PTODSL frontends."""

    def __init__(self, module_spec):
        self.module_spec = module_spec
        # Indices of the positional parameters whose entry argument is a device
        # address.  Learned while tracing and published in the build metadata so
        # the launcher can key its cache on exactly the parameters that can carry
        # a fact.  Empty until the runtime has emitted alignment facts.
        self._alignment_parameter_indices = ()

    def compute_argument_types(self):
        """Return the MLIR entry argument types for this runtime."""
        raise NotImplementedError

    def bind_entry_arguments(self, entry_arguments):
        """Wrap raw entry-block arguments into surface values."""
        return tuple(entry_arguments)

    def trace_entry(self, *args):
        """Emit the traced function body using wrapped entry arguments."""
        raise NotImplementedError

    def validate_trace_state(self):
        """Validate runtime-local tracing state before the function returns."""

    def emit_return(self):
        """Emit the function return terminator."""
        func.ReturnOp([])

    def alignment_parameter_indices(self):
        """Indices of the positional parameters whose entry argument is an address."""
        return tuple(self._alignment_parameter_indices)

    def emit_alignment_facts(self, entry_block):
        """State launcher-observed alignment facts on the entry arguments.

        The base runtime traces without a launch, so it has no observed address
        to state and no positional parameter can carry a fact.  Publishing the
        empty set is the conservative contract the launcher reads back; the
        signature-aware runtime overrides this with the observed facts, which is
        the only implementation that needs the entry block.
        """
        del entry_block
        self._alignment_parameter_indices = ()

    def verify_module(self, module):
        """Verify the completed module."""
        _validate_emitc_operations(module.operation, self.module_spec.backend)
        module.operation.verify()

    def create_session(self, module, entry_function):
        """Create the shared trace session for this build."""
        return TraceSession(self.module_spec, module, entry_function)

    def initialize_session(self, session, entry_block):
        """Populate runtime-specific session state before tracing."""
        session.bind_entry_block(entry_block)

    def finalize_session(self, session):
        """Finalize runtime-specific session state after tracing."""

    def dispatch_subkernel_call(self, subkernel, *args, **kwargs):
        """Dispatch a decorated PTODSL subkernel call in the active trace."""
        session = require_active_session(f"@pto.{subkernel.spec.role.value}")
        if subkernel.spec.role.value in {"cube", "simd", "simt", "tileop"}:
            return session.lower_helper_subkernel(subkernel, *args, **kwargs)
        return subkernel.emit_body(*args, **kwargs)

    def dispatch_ptodsl_func_call(self, func_template, *args, **kwargs):
        """Dispatch one ``@pto.func`` helper call in the active trace."""
        session = require_active_session("@pto.func")
        return session.lower_ptodsl_func_call(func_template, *args, **kwargs)

    def dispatch_kernel_module_call(self, kernel_handle, *args, **kwargs):
        """Dispatch one ``@pto.jit(entry=False)`` kernel-module call in the active trace."""
        session = require_active_session("@pto.jit(entry=False)")
        return session.lower_kernel_module_call(kernel_handle, *args, **kwargs)

    def build_module(self):
        """Materialize the full MLIR module for this runtime."""
        ctx = make_context()
        with ctx, Location.unknown():
            arg_types = list(self.compute_argument_types())
            module, ir_fn = create_kernel_module(self.module_spec, arg_types)
            session = self.create_session(module, ir_fn)
            entry = ir_fn.add_entry_block()
            with InsertionPoint(entry), activate_runtime(self), activate_session(session):
                self.initialize_session(session, entry)
                args = self.bind_entry_arguments(entry.arguments)
                self.trace_entry(*args)
                self.validate_trace_state()
                self.emit_return()
                self.finalize_session(session)
                session.validate_final_state()
            self.emit_alignment_facts(entry)
            self.verify_module(module)
            metadata = {"kernel_module_graph": session.snapshot_kernel_module_graph()}
            metadata["alignment_parameters"] = list(self.alignment_parameter_indices())
            return module, metadata


class CallbackTracingRuntime(TracingRuntime):
    """Small tracing runtime for eager callback-style module materialization."""

    def __init__(self, module_spec, arg_types, callback):
        super().__init__(module_spec)
        self._arg_types = tuple(arg_types)
        self._callback = callback

    def compute_argument_types(self):
        return tuple(_resolve(arg_type) for arg_type in self._arg_types)

    def trace_entry(self, *args):
        self._callback(*args)


class SignatureTracingRuntime(TracingRuntime):
    """Tracing runtime that binds a parsed PTODSL kernel signature."""

    def __init__(
        self,
        module_spec,
        kernel_signature,
        callback,
        *,
        constexpr_bindings=None,
        alignment_facts=(),
        alignment_opt_out=(),
    ):
        super().__init__(module_spec)
        self._kernel_signature = kernel_signature
        self._callback = callback
        self._constexpr_bindings = dict(constexpr_bindings or {})
        self._alignment_facts = tuple(alignment_facts)
        # Parameters the author excluded from launch-time alignment
        # specialization: they are not address parameters, so they neither carry
        # a fact nor key a combination.
        self._alignment_opt_out = frozenset(alignment_opt_out)

    def compute_argument_types(self):
        return self._kernel_signature.compute_entry_arg_types()

    def bind_entry_arguments(self, entry_arguments):
        return self._kernel_signature.bind_entry_arguments(entry_arguments)

    def emit_alignment_facts(self, entry_block):
        """Emit one pto.assume_divisible per launch-observed aligned address.

        ``alignment_facts`` names the positional parameters whose launch value
        observed a multiple of ALIGNMENT_FACT_MODULUS, so each such parameter
        states the fact on its own entry argument: a mixed launch keeps the fast
        path for the parameters that qualify and leaves the rest conservative.
        The parameters that *can* carry a fact are discovered here, from the
        traced body, and published through the build metadata so the launcher
        never keys a combination on a value that states no address.
        """
        if self.module_spec.entry is False:
            # A kernel module is not launchable, so it has no launch-time facts.
            return
        names = self._kernel_signature.positional_parameter_names()
        satisfied = set(self._alignment_facts)
        kept_parameters = []
        for index, argument in _address_parameters(entry_block, self._kernel_signature):
            if names[index] not in self._alignment_opt_out:
                kept_parameters.append((index, argument))
        address_parameters = tuple(kept_parameters)
        self._alignment_parameter_indices = tuple(
            sorted(index for index, _ in address_parameters)
        )
        for index, argument in address_parameters:
            if names[index] in satisfied:
                _emit_alignment_fact(entry_block, argument, ALIGNMENT_FACT_MODULUS)

    def trace_entry(self, *args):
        kwargs = self._kernel_signature.default_constexpr_bindings()
        kwargs.update(self._constexpr_bindings)
        result = self._callback(*args, **kwargs)
        if self.module_spec.entry is False and result is not None:
            raise kernel_module_return_value_error(result)


__all__ = [
    "CallbackTracingRuntime",
    "SignatureTracingRuntime",
    "TracingRuntime",
]
