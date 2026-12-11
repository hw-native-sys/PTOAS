# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Structured layout declarations. MLIR text is output, never an input protocol."""

from dataclasses import dataclass, replace
from enum import Enum


class LayoutKind(str, Enum):
    CONTIGUOUS = "contiguous"
    DEINTERLEAVED = "deinterleaved"
    BLOCK_DEINTERLEAVED = "block_deinterleaved"
    GROUP = "num_groups"


@dataclass(frozen=True)
class Layout:
    """Preserve omitted fields separately from explicitly authored defaults."""

    kind: LayoutKind
    factor: int = 1
    lane_stride: int | None = None
    slots: int | None = None

    def __post_init__(self):
        if not isinstance(self.kind, LayoutKind):
            raise TypeError("layout kind must be a LayoutKind")
        for name in ("factor", "lane_stride", "slots"):
            value = getattr(self, name)
            if value is not None and type(value) is not int:
                raise TypeError(f"layout {name} must be an integer")
        if self.kind != LayoutKind.GROUP and self.slots is not None:
            raise ValueError("slots require a group layout")
        if self.kind == LayoutKind.BLOCK_DEINTERLEAVED and self.lane_stride is not None:
            raise ValueError("block layout does not admit lane_stride")
        if self.kind == LayoutKind.CONTIGUOUS and self.factor != 1:
            raise ValueError("contiguous layout has no split factor")

    def __str__(self):
        head = self.kind.value
        if self.kind != LayoutKind.CONTIGUOUS:
            head += f" = {self.factor}"
        fields = [head]
        if self.slots is not None:
            fields.append(f"slots = {self.slots}")
        if self.lane_stride is not None:
            fields.append(f"lane_stride = {self.lane_stride}")
        return ", ".join(fields)

    @property
    def stride(self):
        return 1 if self.lane_stride is None else self.lane_stride

    @property
    def fields(self):
        return self.kind, self.factor, self.stride, self.slots or 0

    def with_stride(self, stride):
        return replace(self, lane_stride=stride)

    def with_slots(self, slots):
        return replace(self, slots=slots)


class Layouts:
    """Authoring constructors; validation against N remains at registration."""

    @staticmethod
    def contiguous(*, lane_stride=None):
        return Layout(LayoutKind.CONTIGUOUS, lane_stride=lane_stride)

    @staticmethod
    def deinterleaved(factor, *, lane_stride=None):
        return Layout(LayoutKind.DEINTERLEAVED, factor, lane_stride)

    @staticmethod
    def block_deinterleaved(factor):
        return Layout(LayoutKind.BLOCK_DEINTERLEAVED, factor)

    @staticmethod
    def group(count, *, slots=None, lane_stride=None):
        return Layout(LayoutKind.GROUP, count, lane_stride, slots)


layouts = Layouts()
