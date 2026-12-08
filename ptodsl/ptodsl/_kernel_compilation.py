# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Kernel specialization and compilation helpers for ``@pto.jit``."""

from __future__ import annotations

import logging
import os
import time
import warnings

from ._ast_rewrite import rewrite_jit_function
from ._cache_signature import closure_cache_signature
from ._diagnostics import (
    jit_source_compile_constexpr_error,
    kernel_module_compile_error,
    kernel_module_launch_error,
)
from ._runtime.launch import (
    LaunchHandle,
    parse_launch_spec,
    snapshot_launch_arguments,
)
from ._source_loader import SourceModuleLoader
from ._tracing import ModuleArtifact, SignatureTracingRuntime

#: Emit one log line per newly built alignment variant.
SPEC_LOG_ENV = "PTODSL_SPEC_LOG"
#: Turn the per-kernel variant-cap overflow into an error (CI only).
SPEC_LIMIT_STRICT_ENV = "PTODSL_SPEC_LIMIT_STRICT"
#: Global kill switch: every launch uses the plain (no-fact) variant.
DISABLE_ALIGNMENT_SPECIALIZATION_ENV = (
    "PTODSL_DISABLE_ALIGNMENT_SPECIALIZATION"
)
#: Per-kernel cap on fact-carrying variants; the plain artifact never counts.
MAX_VARIANTS_ENV = "PTODSL_MAX_ALIGNMENT_VARIANTS"
DEFAULT_MAX_VARIANTS = 32

_SPEC_LOGGER = logging.getLogger("ptodsl.specialization")


def _env_flag(name):
    """Whether an environment knob is switched on (1/true/yes/on)."""
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def _max_variants_per_kernel():
    """The per-kernel fact-variant cap, from the environment or the default."""
    raw = os.environ.get(MAX_VARIANTS_ENV)
    if raw is None:
        return DEFAULT_MAX_VARIANTS
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{MAX_VARIANTS_ENV} must be a positive integer; got {raw!r}"
        ) from exc
    if value <= 0:
        raise ValueError(
            f"{MAX_VARIANTS_ENV} must be a positive integer; got {raw!r}"
        )
    return value


class CompiledKernelHandle(ModuleArtifact):
    """One compiled ``@pto.jit`` specialization."""

    def __init__(
        self,
        py_name: str,
        *,
        specialization_key,
        constexpr_bindings,
        module_factory,
        module_spec,
        kernel_signature,
        alignment_facts=(),
    ):
        super().__init__(py_name, module_factory=module_factory)
        self._specialization_key = specialization_key
        self._constexpr_bindings = dict(constexpr_bindings)
        self._module_spec = module_spec
        self._kernel_signature = kernel_signature
        self._alignment_facts = tuple(alignment_facts)
        # Discovered while tracing; memoized because a launch re-checks it.
        self._alignment_parameter_indices = None
        # Set on the first native build; shared by every launch handle over this
        # specialization and by native_library().
        self._native_library = None
        self._native_library_path = None

    def __getitem__(self, launch_spec):
        if self._module_spec.entry is False:
            raise kernel_module_launch_error(self._py_name)
        grid, stream = parse_launch_spec(launch_spec)
        return LaunchHandle(self, grid, stream)

    @property
    def specialization_key(self):
        return self._specialization_key

    @property
    def constexpr_bindings(self):
        return dict(self._constexpr_bindings)

    @property
    def alignment_facts(self):
        """Parameters carrying a launch-time ``pto.assume_divisible`` fact.

        Names are in signature order.  Empty is the plain specialization: the one
        a launch that observed no aligned buffer selects, and the one
        ``compile()`` without ``launch_args`` builds.
        """
        return tuple(self._alignment_facts)

    @property
    def ir_function_name(self):
        return self._module_spec.function_name

    @property
    def kernel_module_graph(self):
        """Return traced kernel-module import/dependency metadata for this build."""
        return self.build_metadata().get("kernel_module_graph")

    @property
    def mode(self):
        """Return the kernel's allocation mode."""
        return self._module_spec.mode

    @property
    def kernel_signature(self):
        """Return the parsed launch/ABI signature for this specialization."""
        return self._kernel_signature

    def alignment_parameter_indices(self):
        """Indices of positional parameters whose entry argument is a device address.

        Discovered while tracing this specialization and read back from the build
        metadata: any parameter -- pointer, memref, integer or index -- is one
        only when the traced body used it directly as an address (``pto.castptr``
        operand 0 or the base of ``pto.addptr``).  An unused pointer, an i64
        length and an addptr element offset are excluded.  The launcher keys its
        cache on exactly these parameters.
        """
        if self._alignment_parameter_indices is None:
            self._alignment_parameter_indices = tuple(
                self.build_metadata().get("alignment_parameters", ())
            )
        return self._alignment_parameter_indices

    def native_library(self):
        """Build this specialization once and reuse the loaded library.

        Returns ``(CDLL, launch_symbol)``. Launching shares this cache across
        every ``compiled[grid, stream]`` handle. Callers that only need host
        symbols from ``native_options['host_sources']`` use the CDLL; the path
        is available from ``native_library_path()``.
        """
        if self._module_spec.entry is False:
            raise kernel_module_launch_error(self._py_name)
        if self._native_library is None:
            from ._runtime.native_build import build_native_library

            library, library_path, launch_symbol = build_native_library(
                py_name=self._py_name,
                module_spec=self._module_spec,
                kernel_signature=self._kernel_signature,
                mlir_text=self.mlir_text(),
                specialization_key=self._specialization_key,
            )
            self._native_library = (library, launch_symbol)
            self._native_library_path = library_path
        return self._native_library

    def native_library_path(self):
        """Build this specialization if needed and return its shared library path."""
        self.native_library()
        return self._native_library_path

    def rebind_specialization(self, specialization_key, alignment_facts):
        """Adopt the canonical combination learned from the first trace.

        A launch of a kernel whose address parameters are not known yet compiles
        under a provisional combination, because the trace has to run before the
        kernel body can say which parameters can carry a fact.  Re-filing happens
        before any native build, so the same artifact is never cached twice and
        never claims a fact its IR does not carry.
        """
        self._specialization_key = specialization_key
        self._alignment_facts = tuple(alignment_facts)


class KernelCompiler:
    """Per-kernel specialization cache and module builder."""

    def __init__(
        self,
        py_name: str,
        module_spec,
        kernel_signature,
        callback,
        *,
        ast_rewrite=True,
        do_not_specialize_on_alignment=(),
    ):
        self._py_name = py_name
        self._module_spec = module_spec
        self._kernel_signature = kernel_signature
        self._callback = callback
        self._kernel_identity = id(callback)
        self._ast_rewrite = ast_rewrite
        self._trace_callback_cache = {}
        self._compiled_cache = {}
        # Per constexpr configuration, the positional parameters whose entry
        # argument is a device address.  It depends on the kernel body (an i64 can
        # be an address or a length), so it is learned from the first trace.
        self._alignment_parameter_indices = {}
        # Parameters the author excluded from launch-time alignment
        # specialization; they never carry a fact and never key a combination.
        self._do_not_specialize_on_alignment = frozenset(
            do_not_specialize_on_alignment
        )
        # Bounded growth (docs/designs/ptodsl-align-fact-specialization.md):
        # the cap counts fact-carrying variants only, because the plain artifact
        # is the always-correct fallback and is never refused.
        self._stats = {"hits": 0, "misses": 0, "evictions": 0, "cap_hits": 0}
        self._variant_cap_warned = False
        self._disable_warning_emitted = False

    def tracing_callback(self, constexpr_bindings=None):
        cache_key = tuple(
            (name, constexpr_bindings[name])
            for name in sorted(constexpr_bindings or {})
        )
        cache_key = (self._ast_rewrite, cache_key)
        cached = self._trace_callback_cache.get(cache_key)
        if cached is None:
            cached = rewrite_jit_function(
                self._callback,
                static_bindings=constexpr_bindings,
                rewrite_control_flow=self._ast_rewrite,
            )
            self._trace_callback_cache[cache_key] = cached
        return cached

    def compile(self, *, launch_args=None, **constexpr_bindings):
        """Compile one specialization of this kernel.

        ``launch_args`` turns the call into a warm-up: the launcher observes the
        addresses the caller will pass, and the variant that a launch with those
        values selects is compiled and cached.  Warm-up is optional and cannot
        affect correctness -- a launch always re-derives the combination from the
        values it is given, so a wrong or missing warm-up only costs the first
        launch a compilation.  Omit ``launch_args`` to build the plain,
        alignment-agnostic specialization.

        A new alignment combination beyond the per-kernel variant cap is not an
        error: it warns once and uses the plain specialization, which is always
        correct.  ``PTODSL_SPEC_LIMIT_STRICT=1`` turns that warning into an
        error for CI.
        """
        if launch_args is None:
            return self._compile_specialization(constexpr_bindings, ())
        return self.compile_for_launch(*launch_args, **constexpr_bindings)

    def snapshot_launch_arguments(self, arguments):
        """Observe and marshal one launch's values exactly once."""
        return snapshot_launch_arguments(self._kernel_signature, arguments)

    def compile_for_launch(self, *arguments, **constexpr_bindings):
        """Compile (or reuse) the specialization for these concrete launch values.

        This is the authoritative path for a caller that holds raw launch values:
        it snapshots them once and hands that snapshot to
        :meth:`compile_for_snapshot`.  ``kernel[grid, stream](*args)`` takes the
        snapshot itself and calls :meth:`compile_for_snapshot` directly, so the
        same read also marshals the native call and a ``data_ptr()`` that moves
        between calls cannot select one variant and run another.
        """
        snapshot = self.snapshot_launch_arguments(arguments)
        return self.compile_for_snapshot(snapshot, **constexpr_bindings)

    def compile_for_snapshot(self, snapshot, **constexpr_bindings):
        """Compile (or reuse) the specialization for one launch snapshot.

        ``snapshot`` carries both the per-parameter alignment observations and
        the final marshaled ABI values, so the variant selected here is exactly
        the one the native call runs.
        """
        if self._module_spec.entry is False:
            raise kernel_module_compile_error(self._py_name)
        signature = self._kernel_signature
        # A source-backed body is not traced and a non-VPTO backend does not
        # consume pto.assume_divisible, so both keep the plain specialization.
        # Dropping an observation is conservative; inventing one would not be.
        if self._module_spec.jit_source is not None or self._module_spec.backend != "vpto":
            return self._compile_specialization(constexpr_bindings, ())

        if _env_flag(DISABLE_ALIGNMENT_SPECIALIZATION_ENV):
            if not self._disable_warning_emitted:
                warnings.warn(
                    "PTODSL launch-time alignment specialization is disabled by "
                    f"{DISABLE_ALIGNMENT_SPECIALIZATION_ENV}=1; every launch uses "
                    "the plain (no-fact) specialization.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._disable_warning_emitted = True
            return self._compile_specialization(
                constexpr_bindings, (), trigger="disabled"
            )

        normalized = signature.bind_constexpr_bindings(constexpr_bindings)
        satisfaction = tuple(snapshot.satisfaction)
        opted_out = self._do_not_specialize_on_alignment
        constexpr_key = self._constexpr_signature(normalized)
        address_parameters = self._alignment_parameter_indices.get(constexpr_key)
        if address_parameters is not None:
            facts = signature.alignment_facts_from_satisfaction(
                satisfaction, address_parameters, opted_out
            )
            return self._compile_specialization(constexpr_bindings, facts)

        # The first launch of this constexpr configuration: which parameters can
        # carry a fact is only known once the body has been traced, so the
        # provisional key takes every satisfied parameter.  A launch that
        # observed no aligned address cannot state any fact, so it is exactly the
        # plain specialization and needs no guess.
        provisional = signature.alignment_facts_from_satisfaction(
            satisfaction, range(len(satisfaction)), opted_out
        )
        if not provisional:
            return self._compile_specialization(constexpr_bindings, ())
        # Check before tracing: an overflow must not trace or file a variant, and
        # the plain artifact must not be re-filed as a fact-carrying one below.
        if self._fact_variant_count() >= _max_variants_per_kernel():
            return self._handle_variant_overflow(constexpr_bindings, provisional)
        compiled = self._compile_specialization(
            constexpr_bindings, provisional, trigger="first-launch"
        )
        learned = self._alignment_parameter_indices.get(constexpr_key, ())
        canonical = signature.alignment_facts_from_satisfaction(
            satisfaction, learned, opted_out
        )
        if canonical == provisional:
            return compiled
        return self._rekey_specialization(compiled, normalized, canonical)

    def cached_specializations(self):
        return tuple(self._compiled_cache.values())

    def specialization_stats(self):
        """Return this kernel's specialization counters.

        ``variants`` counts every cached artifact (the plain one included);
        ``fact_variants`` counts the alignment-specialized ones, which are what
        ``max_variants`` bounds; ``hits``/``misses`` count cache lookups;
        ``evictions`` stays 0 until the byte-budget artifact store exists (see
        docs/designs/ptodsl-align-fact-specialization.md); ``cap_hits`` counts
        overflow fallbacks.
        """
        return {
            "kernel": self._py_name,
            "variants": len(self._compiled_cache),
            "fact_variants": self._fact_variant_count(),
            "max_variants": _max_variants_per_kernel(),
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "evictions": self._stats["evictions"],
            "cap_hits": self._stats["cap_hits"],
            "enabled": not _env_flag(DISABLE_ALIGNMENT_SPECIALIZATION_ENV),
        }

    def _fact_variant_count(self):
        """Number of cached variants that carry at least one alignment fact.

        The plain specialization is the pinned, always-correct fallback, so it
        does not consume the cap.
        """
        return sum(
            1
            for key in self._compiled_cache
            if getattr(key, "alignment_facts", ())
        )

    def _rekey_specialization(self, compiled, normalized_bindings, alignment_facts):
        """Re-file a first-launch artifact under its canonical combination key.

        The provisional key included every satisfied parameter, because the trace
        had not yet said which of them state an address.  Filing the artifact
        under the combination it actually implements keeps the artifact count at
        one per distinct variant: a value that carries no address (a length that
        happens to divide the modulus) never keeps a combination of its own.
        """
        old_key = compiled.specialization_key
        new_key = self._kernel_signature.specialization_key(
            self._kernel_identity_with_closure(), normalized_bindings, alignment_facts
        )
        if self._compiled_cache.get(old_key) is compiled:
            del self._compiled_cache[old_key]
        existing = self._compiled_cache.get(new_key)
        if existing is not None:
            self._stats["hits"] += 1
            return existing
        compiled.rebind_specialization(new_key, alignment_facts)
        self._compiled_cache[new_key] = compiled
        return compiled

    def _constexpr_signature(self, normalized_bindings):
        return tuple(
            (param.name, normalized_bindings[param.name])
            for param in self._kernel_signature.constexpr_parameters
        )

    def _kernel_identity_with_closure(self):
        kernel_identity = self._kernel_identity
        if self._ast_rewrite:
            kernel_identity = (
                kernel_identity,
                closure_cache_signature(self._callback),
            )
        return kernel_identity

    def _compile_specialization(
        self, constexpr_bindings, alignment_facts, *, trigger="new-combination"
    ):
        if self._module_spec.entry is False:
            raise kernel_module_compile_error(self._py_name)
        if self._module_spec.jit_source is not None:
            if alignment_facts:
                raise ValueError(
                    "launch-time alignment specialization cannot specialize a "
                    "source-backed @pto.jit kernel (source=...): its body is not "
                    "traced. State pto.assume_divisible explicitly in the source."
                )
            return self._compile_source_backed(**constexpr_bindings)
        normalized_bindings = self._kernel_signature.bind_constexpr_bindings(
            constexpr_bindings
        )
        specialization_key = self._kernel_signature.specialization_key(
            self._kernel_identity_with_closure(),
            normalized_bindings,
            alignment_facts,
        )

        cached = self._compiled_cache.get(specialization_key)
        if cached is not None:
            self._stats["hits"] += 1
            return cached

        # The plain artifact is pinned: it is always correct and is exactly the
        # fallback a cap overflow serves, so it is never refused.
        if (
            alignment_facts
            and self._fact_variant_count() >= _max_variants_per_kernel()
        ):
            return self._handle_variant_overflow(constexpr_bindings, alignment_facts)
        return self._build_specialization(
            normalized_bindings, specialization_key, alignment_facts, trigger
        )

    def _build_specialization(
        self, normalized_bindings, specialization_key, alignment_facts, trigger
    ):
        """Trace one new combination, build it, and file the artifact."""
        callback = self.tracing_callback(normalized_bindings)
        runtime = SignatureTracingRuntime(
            self._module_spec,
            self._kernel_signature,
            callback,
            constexpr_bindings=normalized_bindings,
            alignment_facts=alignment_facts,
            alignment_opt_out=self._do_not_specialize_on_alignment,
        )
        compiled = CompiledKernelHandle(
            self._py_name,
            specialization_key=specialization_key,
            constexpr_bindings=normalized_bindings,
            module_factory=runtime.build_module,
            module_spec=self._module_spec,
            kernel_signature=self._kernel_signature,
            alignment_facts=alignment_facts,
        )
        build_started = time.perf_counter()
        compiled.build()
        build_seconds = time.perf_counter() - build_started
        self._stats["misses"] += 1
        # The trace just revealed which parameters state an address for this
        # constexpr configuration; remember it so a later launch can key its
        # combination directly instead of paying for a provisional one.
        self._alignment_parameter_indices.setdefault(
            self._constexpr_signature(normalized_bindings),
            compiled.alignment_parameter_indices(),
        )
        self._compiled_cache[specialization_key] = compiled
        self._log_new_variant(compiled, trigger=trigger, build_seconds=build_seconds)
        return compiled

    def _handle_variant_overflow(self, constexpr_bindings, alignment_facts):
        """Refuse one new fact variant and serve the plain specialization.

        Warns once per kernel by default; ``PTODSL_SPEC_LIMIT_STRICT=1`` turns
        the same event into an error for CI.  The plain artifact is compiled on
        demand and pinned, so a kernel at the cap keeps making progress at the
        conservative lowering rather than failing a launch.
        """
        self._stats["cap_hits"] += 1
        max_variants = _max_variants_per_kernel()
        count = self._fact_variant_count()
        if _env_flag(SPEC_LIMIT_STRICT_ENV):
            raise RuntimeError(
                f"PTODSL kernel {self._py_name!r} exceeded the per-kernel "
                f"alignment-variant cap of {max_variants} (refused facts "
                f"{alignment_facts!r} at {count} specialized variants). "
                f"{SPEC_LIMIT_STRICT_ENV}=1 makes this an error; raise "
                f"{MAX_VARIANTS_ENV} or use do_not_specialize_on_alignment."
            )
        if not self._variant_cap_warned:
            self._variant_cap_warned = True
            warnings.warn(
                f"PTODSL kernel {self._py_name!r} reached its alignment-variant "
                f"cap ({max_variants}); further new alignment combinations run "
                "the plain (no-fact) specialization. Raise "
                f"{MAX_VARIANTS_ENV} to allow more variants, or use "
                "do_not_specialize_on_alignment on parameters that churn.",
                RuntimeWarning,
                stacklevel=3,
            )
        return self._compile_specialization(
            constexpr_bindings, (), trigger="cap-overflow"
        )

    def _log_new_variant(self, compiled, *, trigger, build_seconds):
        if not _env_flag(SPEC_LOG_ENV):
            return
        _SPEC_LOGGER.info(
            "kernel=%s trigger=%s facts=%s variants=%d fact_variants=%d "
            "build_ms=%.1f",
            self._py_name,
            trigger,
            ",".join(compiled.alignment_facts) or "-",
            len(self._compiled_cache),
            self._fact_variant_count(),
            build_seconds * 1000.0,
        )

    def _compile_source_backed(self, **constexpr_bindings):
        if constexpr_bindings:
            raise jit_source_compile_constexpr_error(
                tuple(sorted(constexpr_bindings)),
                self._module_spec.jit_source,
                function_name=self._module_spec.function_name,
            )

        loader = SourceModuleLoader(self._module_spec, self._kernel_signature)
        specialization_key = self._kernel_signature.specialization_key(
            loader.cache_identity(),
            {},
        )

        cached = self._compiled_cache.get(specialization_key)
        if cached is not None:
            self._stats["hits"] += 1
            return cached

        compiled = CompiledKernelHandle(
            self._py_name,
            specialization_key=specialization_key,
            constexpr_bindings={},
            module_factory=loader.build_module,
            module_spec=self._module_spec,
            kernel_signature=self._kernel_signature,
        )
        compiled.build()
        self._stats["misses"] += 1
        self._compiled_cache[specialization_key] = compiled
        return compiled


__all__ = [
    "CompiledKernelHandle",
    "KernelCompiler",
]
