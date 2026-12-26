# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Memory-effect metadata; dense lowering owns its templates and graph sharing."""

from framework.codegen.artifact_output import write_if_changed
from framework.model.graph_model import MASK_COUNT_OP
from framework.codegen.native_dense_lowering import NativeDenseLowering


class NativeLoweringMetadata:
    def __init__(self, schemas):
        self.schemas = schemas
        self.flags = []
        self.dense = NativeDenseLowering(self._effect_free)

    def add(self, graph):
        self.flags.append(self.dense.add(len(self.flags), graph))

    def write(self, output_dir):
        # Keep the existing artifact boundary while separating writer ownership.
        lines = self.dense.render()
        flags = [sum(int(flag) << bit for bit, flag in enumerate(self.flags[i:i + 8]))
                 for i in range(0, len(self.flags), 8)]
        lines.append('bool isVMIPATMemoryEffectFree(uint32_t row) { static constexpr uint8_t flags[] = {')
        for i in range(0, len(flags), 96):
            lines.append(', '.join(map(str, flags[i:i + 96])) + ',')
        lines.append(f'0}}; return row < {len(self.flags)} && ((flags[row / 8] >> (row % 8)) & 1); }}')
        write_if_changed(output_dir / 'VMIPATBuilderMetadata.gen.inc', '\n'.join(lines) + '\n')

    def _effect_free(self, graph):
        # Stateful register effects are declared by ODS, separately from Pure.
        return all(node.op == MASK_COUNT_OP or (self.schemas[node.op].regions == 0 and
                   (self.schemas[node.op].is_pure or self.schemas[node.op].has_only_implicit_register_effects))
                   for node in graph.nodes)
