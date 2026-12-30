// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#ifndef PTO_TRANSFORMS_PTOTOEMITC_CTRLPIPECODEGEN_H
#define PTO_TRANSFORMS_PTOTOEMITC_CTRLPIPECODEGEN_H

#include "PTO/IR/PTO.h"
#include "llvm/Support/raw_ostream.h"
#include <string>

namespace mlir::pto {

// Match the A5 control FIFO specialization on both endpoints.
inline std::string ctrlPipeType(CtrlPipeAttr ctrl, unsigned direction, unsigned depth, unsigned flag)
{
    auto ratio = ctrl.getAivs() == CtrlAivs::Both ? "V2C1_VECS" :
                 ctrl.getAivs() == CtrlAivs::Aiv0 ? "V1C1_VEC0" :
                                                    "V1C1_VEC1";
    auto merge = ctrl.getMerge() == CtrlMerge::Or ? "OR" : ctrl.getMerge() == CtrlMerge::And ? "AND" : "NONE";
    std::string type;
    llvm::raw_string_ostream os(type);
    os << "pto::TPipe<" << flag << ", pto::Direction::" << (direction == 1 ? "DIR_C2V_CTRL" : "DIR_V2C_CTRL") << ", 4, "
       << depth << ", 2, false, false, pto::CtrlPipeConfig<pto::CtrlMergeMode::" << merge
       << ", pto::VecCubeRatio::" << ratio << ", " << (ctrl.forwardEnabled() ? "true" : "false") << ", "
       << (ctrl.backwardEnabled() ? "true" : "false") << ">>";
    return type;
}

inline constexpr const char* kCtrlPipeHelpers = R"cpp(
    template <typename Pipe>
    static AICORE inline void PTOAS_CtrlPush(Pipe& pipe, int32_t message)
    {
        using Ctrl = pto::Tile<pto::TileType::Ctrl, uint32_t, 1, 1>;
        Ctrl tile;
        tile.data() = static_cast<uint32_t>(message);
        pto::TPUSH<Pipe, Ctrl, pto::TileSplitAxis::TILE_NO_SPLIT>(pipe, tile);
    }

    template <typename Pipe>
    static AICORE inline int32_t PTOAS_CtrlPop(Pipe& pipe)
    {
        using Ctrl = pto::Tile<pto::TileType::Ctrl, uint32_t, 1, 1>;
        Ctrl tile;
        tile.data() = 0;
        pto::TPOP<Pipe, Ctrl, pto::TileSplitAxis::TILE_NO_SPLIT>(pipe, tile);
        return static_cast<int32_t>(tile.data());
    }
)cpp";

} // namespace mlir::pto
#endif
