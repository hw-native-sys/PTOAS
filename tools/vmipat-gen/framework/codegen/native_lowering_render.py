# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Render shared lowering functions and their typed, immutable parameter arrays."""

import json
from pathlib import Path

from framework.codegen.native_lowering import BLOCK_WIDTH, MEMREF_OPERAND, intern
from framework.model.graph_model import MASK_COUNT_OP


def _array(lines, name, values):
    values = list(values) or [0]
    maximum = max(values)
    width = next((bits for bits in (8, 16, 32) if maximum < 1 << bits), None)
    if width is None:
        raise ValueError(f'VMIPAT builder table {name} exceeds uint32_t')
    lines.append(f'static constexpr uint{width}_t {name}[] = {{')
    for i in range(0, len(values), 128):
        lines.append('    ' + ', '.join(map(str, values[i:i + 128])) + ',')
    lines.append('};')


def _tables(model):
    tables = []
    blocks = []
    offsets = []
    for parameters in model.parameters:
        offsets.append(len(blocks))
        blocks.extend(parameters)
    _array(tables, 'builderWords', (v for block in model.blocks for v in block))
    _array(tables, 'builderBlocks', blocks)
    shapes = {}
    _array(tables, 'builderShape', (intern(shapes, shape) for shape, _, _, _ in model.recipes))
    _array(tables, 'builderOffset', (offsets[params] for _, params, _, _ in model.recipes))
    _array(tables, 'builderInputSet', (inputs for _, _, inputs, _ in model.recipes))
    input_ids = []
    input_ends = [0]
    for ids in model.input_types:
        input_ids.extend(ids)
        input_ends.append(len(input_ids))
    _array(tables, 'builderInputTypes', input_ids)
    _array(tables, 'builderInputStarts', input_ends)
    _array(tables, 'builderBindingSet', (check for _, _, _, check in model.recipes))
    _array(tables, 'builderRows', (len(model.recipes) if row is None else row for row in model.rows))
    checks = []
    ends = [0]
    for ids in model.checks:
        checks.extend(ids)
        ends.append(len(checks))
    _array(tables, 'builderBindingIds', checks)
    _array(tables, 'builderBindingStarts', ends)
    return tables, shapes


def _constructors(lines, name, table, kind):
    lines.extend([f'static {kind} {name}([[maybe_unused]] PatternRewriter& b,',
                  '    [[maybe_unused]] Operation* root, unsigned index)', '{', '    switch (index) {'])
    for expression, index in table.items():
        lines.append(f'    case {index}: return {expression};')
    lines.extend(['    default: llvm_unreachable("invalid generated builder parameter");', '    }', '}'])


def _node(lines, shape, index):
    op, operands, attrs, results = shape
    if op == MASK_COUNT_OP:
        lines.extend([f'static LLVM_ATTRIBUTE_NOINLINE void builderNode{index}(BuilderState& s)', '{',
                      '    s.values.push_back(s.maskCount(s.operand()));', '}'])
        return

    op, operands, attrs, results = shape
    lines.extend([f'static LLVM_ATTRIBUTE_NOINLINE void builderNode{index}(BuilderState& s)', '{',
                  f'    OperationState op(s.root->getLoc(), {json.dumps(op)});'])
    lines.extend(['    op.addOperands(s.operand());'] * operands)
    for name in attrs:
        lines.append(f'    op.addAttribute({json.dumps(name)}, builderAttribute(s.b, s.root, s.take()));')
    lines.extend(['    op.addTypes(builderType(s.b, s.root, s.take()));'] * results)
    lines.extend(['    Operation* result = s.b.create(op);',
                  '    llvm::append_range(s.values, result->getResults());', '}'])


def _functions(lines, model):
    _constructors(lines, 'builderType', model.types, 'Type')
    _constructors(lines, 'builderAttribute', model.attributes, 'Attribute')
    for node, index in model.nodes.items():
        _node(lines, node, index)
    for arity, index in model.returns.items():
        lines.extend([f'static LLVM_ATTRIBUTE_NOINLINE void builderReturn{index}([[maybe_unused]] BuilderState& s)',
                      '{'])
        if arity:
            lines.extend([f'    for (unsigned i = 0; i < {arity}; ++i) {{',
                          '        s.outputs.push_back(s.values[s.take()]);', '    }'])
        lines.append('}')
    for group, index in model.sequences.items():
        lines.extend([f'static LLVM_ATTRIBUTE_NOINLINE void builderSeq{index}(BuilderState& s)', '{'])
        lines.extend(f'    {function}(s);' for function in group)
        lines.append('}')


_STATE = '''
struct BuilderState {
    Operation* root;
    ArrayRef<Value> memrefs;
    PatternRewriter& b;
    SmallVectorImpl<Value>& outputs;
    unsigned blockOffset;
    unsigned cursor;
    SmallVector<Value> values;

    unsigned take()
    {
        unsigned index = cursor++;
        unsigned block = builderBlocks[blockOffset + index / BLOCK_WIDTH];
        return builderWords[block * BLOCK_WIDTH + index % BLOCK_WIDTH];
    }

    Value maskCount(Value mask)
    {
        // Same producer walk the predicate uses, so a match and the builder can
        // never disagree about which create_mask supplied the length. A split
        // operand may hand us a part value instead of the root mask, so fall back
        // to the root's own mask operand before giving up.
        auto create = getVMIPATStaticPrefixProducer(mask);
        if (!create && root) {
            for (Value operand : root->getOperands()) {
                if (isa<pto::VMIMaskType>(operand.getType())) {
                    create = getVMIPATStaticPrefixProducer(operand);
                    if (create) {
                        break;
                    }
                }
            }
        }
        Type i32 = b.getI32Type();
        if (!create) {
            assert(false && "static_prefix_mask matched a mask without a create_mask producer");
            return b.create<arith::ConstantOp>(mask.getLoc(), b.getI32IntegerAttr(0));
        }
        Value count = create.getActiveLanes();
        if (count.getType() == i32) {
            return count;
        }
        return b.create<arith::IndexCastOp>(mask.getLoc(), i32, count);
    }

    Value operand()
    {
        unsigned value = take();
        if ((value & MEMREF_OPERAND) != 0) {
            value &= MEMREF_OPERAND - 1;
            if (memrefs[value]) {
                return memrefs[value];
            }
        }
        return values[value];
    }
};
'''


_ENTRY = '''
bool buildVMIPATFragment(uint32_t row, Operation* root, ValueRange inputs, ArrayRef<Value> memrefs,
                         PatternRewriter& b, SmallVectorImpl<Value>& outputs)
{
    if (!root || row >= ROW_COUNT || inputs.size() != memrefs.size()) {
        return false;
    }
    unsigned recipe = builderRows[row];
    if (recipe == RECIPE_COUNT) {
        return buildVMIPATDenseFragment(row, root, inputs, memrefs, b, outputs);
    }
    unsigned inputSet = builderInputSet[recipe];
    unsigned start = builderInputStarts[inputSet];
    if (inputs.size() != builderInputStarts[inputSet + 1] - start) {
        return false;
    }
    for (auto [index, input] : llvm::enumerate(inputs)) {
        if (input.getType() != builderType(b, root, builderInputTypes[start + index])) {
            return false;
        }
    }
    // Validate all root-dependent bindings before inserting the first operation.
    unsigned check = builderBindingSet[recipe];
    for (unsigned i = builderBindingStarts[check]; i < builderBindingStarts[check + 1]; ++i) {
        if (!builderAttribute(b, root, builderBindingIds[i])) {
            return false;
        }
    }
    BuilderState state{root, memrefs, b, outputs, builderOffset[recipe], 0, {}};
    llvm::append_range(state.values, inputs);
    builderFunctions[builderShape[recipe]](state);
    return true;
}
'''


def write_builders(model, output_dir):
    """Write includes for the lowering translation unit without changing equal files."""
    from framework.codegen.artifact_output import write_if_changed
    header = '\n'.join(Path(__file__).read_text().splitlines()[:7]).replace('# ', '// ')
    tables, shapes = _tables(model)
    lines = ['namespace {', '#include "VMIPATBuilderParams.gen.inc"',
             _STATE.replace('BLOCK_WIDTH', str(BLOCK_WIDTH)).replace('MEMREF_OPERAND', hex(MEMREF_OPERAND))]
    _functions(lines, model)
    lines.extend(['using BuilderFunction = void (*)(BuilderState&);',
                  'static const BuilderFunction builderFunctions[] = {'])
    lines.extend(f'    {function},' for function in (shapes or ['nullptr']))
    lines.append('};\n} // namespace')
    lines.append(_ENTRY.replace('ROW_COUNT', str(len(model.rows))).replace('RECIPE_COUNT', str(len(model.recipes))))
    write_if_changed(output_dir / 'VMIPATBuilders.gen.inc', header + '\n' + '\n'.join(lines) + '\n')
    write_if_changed(output_dir / 'VMIPATBuilderParams.gen.inc', header + '\n' + '\n'.join(tables) + '\n')
