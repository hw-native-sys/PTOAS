// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "PTO/IR/PTO.h"
#include "PTO/IR/VMIUtils.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

static mlir::FailureOr<mlir::Type>
parseAssignedVMIType(llvm::StringRef text, mlir::MLIRContext &context) {
  mlir::Type logical = mlir::parseType(text, &context);
  auto vreg = mlir::dyn_cast_or_null<mlir::pto::VMIVRegType>(logical);
  auto mask = mlir::dyn_cast_or_null<mlir::pto::VMIMaskType>(logical);
  bool invalidType = (!vreg && !mask) || (vreg && !vreg.getLayoutAttr()) ||
                     (mask && !mask.getLayoutAttr());
  if (invalidType) {
    return mlir::failure();
  }
  return logical;
}

static mlir::FailureOr<int64_t>
getLogicalLanesPerPart(mlir::Type logical) {
  if (auto vreg = mlir::dyn_cast<mlir::pto::VMIVRegType>(logical)) {
    return mlir::pto::getDataLanesPerPart(
        mlir::pto::getVMIPhysicalDataElementType(vreg));
  }
  auto mask = mlir::cast<mlir::pto::VMIMaskType>(logical);
  auto physicalBits = mlir::pto::getVMIMaskPhysicalBitWidth(mask);
  if (mlir::failed(physicalBits)) {
    return mlir::failure();
  }
  switch (*physicalBits) {
  case 8:
    return mlir::pto::getMaskLanesPerPart("b8");
  case 16:
    return mlir::pto::getMaskLanesPerPart("b16");
  case 32:
    return mlir::pto::getMaskLanesPerPart("b32");
  default:
    return mlir::failure();
  }
}

static int64_t getLogicalElementCount(mlir::Type logical) {
  if (auto vreg = mlir::dyn_cast<mlir::pto::VMIVRegType>(logical)) {
    return vreg.getElementCount();
  }
  return mlir::cast<mlir::pto::VMIMaskType>(logical).getElementCount();
}

static mlir::pto::VMILayoutAttr getAssignedLayout(mlir::Type logical) {
  if (auto vreg = mlir::dyn_cast<mlir::pto::VMIVRegType>(logical)) {
    return vreg.getLayoutAttr();
  }
  return mlir::cast<mlir::pto::VMIMaskType>(logical).getLayoutAttr();
}

// Print the logical -> physical and physical -> logical lane mapping of one
// concrete VMI type.  This observes the real PTOIR helpers; it does not
// reimplement them.  Only physical part 0 / chunk 0 is printed, which is the
// whole single-carrier group-slot domain the regression exercises.
static int runLaneMap(llvm::StringRef typeText) {
  mlir::MLIRContext context;
  context.loadDialect<mlir::pto::PTODialect>();
  mlir::FailureOr<mlir::Type> logical =
      parseAssignedVMIType(typeText, context);
  if (mlir::failed(logical)) {
    llvm::errs() << "expected a VMI vreg or concrete mask with assigned layout\n";
    return 1;
  }
  mlir::FailureOr<int64_t> lanesPerPart = getLogicalLanesPerPart(*logical);
  bool invalidLanes = mlir::failed(lanesPerPart) || *lanesPerPart <= 0;
  if (invalidLanes) {
    llvm::errs() << "cannot compute physical lanes per part\n";
    return 1;
  }

  int64_t logicalCount = getLogicalElementCount(*logical);
  mlir::pto::VMILayoutAttr layout = getAssignedLayout(*logical);
  int64_t stride = layout.hasLaneStride() ? layout.getLaneStride() : 1;
  int64_t physicalLaneLimit = *lanesPerPart;
  if (logicalCount > 0 && stride > 0 &&
      logicalCount <= *lanesPerPart / stride) {
    physicalLaneLimit = logicalCount * stride;
  }

  llvm::outs() << "LANE_MAP logical_count=" << logicalCount
               << " lanes_per_part=" << *lanesPerPart
               << " physical_scope=0:0"
               << " physical_lane_limit=" << physicalLaneLimit << '\n';

  llvm::outs() << "LOGICAL_TO_PHYSICAL";
  for (int64_t logicalLane = 0; logicalLane < logicalCount; ++logicalLane) {
    mlir::FailureOr<mlir::pto::VMIPhysicalLane> physical =
        mlir::pto::mapLogicalLaneToPhysical(*logical, logicalLane);
    if (mlir::failed(physical)) {
      llvm::outs() << " invalid";
      continue;
    }
    llvm::outs() << ' ' << physical->part << ':' << physical->chunk << ':'
                 << physical->lane;
  }
  llvm::outs() << '\n';

  llvm::outs() << "PHYSICAL_TO_LOGICAL";
  for (int64_t lane = 0; lane < physicalLaneLimit; ++lane) {
    mlir::FailureOr<int64_t> logicalLane = mlir::pto::mapPhysicalLaneToLogical(
        *logical, /*part=*/0, /*chunk=*/0, lane);
    if (mlir::failed(logicalLane)) {
      llvm::outs() << " -";
      continue;
    }
    llvm::outs() << ' ' << *logicalLane;
  }
  llvm::outs() << '\n';

  llvm::outs() << "PADDING";
  for (int64_t lane = 0; lane < physicalLaneLimit; ++lane) {
    mlir::FailureOr<bool> padding = mlir::pto::isPaddingLane(
        *logical, /*part=*/0, /*chunk=*/0, lane);
    if (mlir::failed(padding)) {
      llvm::outs() << " ?";
      continue;
    }
    llvm::outs() << ' ' << (*padding ? 1 : 0);
  }
  llvm::outs() << '\n';
  return 0;
}

int main(int argc, char **argv) {
  const bool laneMap = argc == 3 && llvm::StringRef(argv[1]) == "--lane-map";
  if (laneMap) {
    return runLaneMap(argv[2]);
  }
  if (argc != 2) {
    llvm::errs()
        << "usage: pto-vmi-pattern-probe <VMI vreg/mask type>|--verify-module\n"
        << "       pto-vmi-pattern-probe --lane-map <VMI vreg/mask type>\n";
    return 2;
  }

  mlir::MLIRContext context;
  context.loadDialect<mlir::pto::PTODialect>();
  const bool verifyModule = llvm::StringRef(argv[1]) == "--verify-module";
  if (verifyModule) {
    context.loadDialect<mlir::func::FuncDialect>();
    auto input = llvm::MemoryBuffer::getSTDIN();
    if (!input) {
      llvm::errs() << "cannot read VMI pattern module from stdin\n";
      return 1;
    }
    auto module = mlir::parseSourceString<mlir::ModuleOp>((*input)->getBuffer(), &context);
    if (!module || mlir::failed(module->verify())) {
      llvm::errs() << "VMI pattern module failed parse or verification\n";
      return 1;
    }
    llvm::outs() << "VMI_PATTERN_MODULE_OK\n";
    return 0;
  }
  mlir::FailureOr<mlir::Type> logical =
      parseAssignedVMIType(argv[1], context);
  if (mlir::failed(logical)) {
    llvm::errs() << "expected a VMI vreg or concrete mask with assigned layout\n";
    return 1;
  }
  auto vreg = mlir::dyn_cast<mlir::pto::VMIVRegType>(*logical);
  auto mask = mlir::dyn_cast<mlir::pto::VMIMaskType>(*logical);

  mlir::FailureOr<int64_t> arity = mlir::pto::getVMIPhysicalArity(*logical);
  mlir::Type physical;
  if (vreg) {
    mlir::Type element = mlir::pto::getVMIPhysicalDataElementType(vreg);
    mlir::FailureOr<int64_t> lanes = mlir::pto::getDataLanesPerPart(element);
    if (mlir::succeeded(lanes)) {
      physical = mlir::pto::VRegType::get(&context, *lanes, element);
    }
  } else {
    auto bits = mlir::pto::getVMIMaskPhysicalBitWidth(mask);
    if (mlir::failed(bits)) {
      llvm::errs() << "cannot compute generated mask carrier width\n";
      return 1;
    }
    switch (*bits) {
    case 8:
      physical = mlir::pto::MaskType::get(&context, "b8");
      break;
    case 16:
      physical = mlir::pto::MaskType::get(&context, "b16");
      break;
    case 32:
      physical = mlir::pto::MaskType::get(&context, "b32");
      break;
    default:
      break;
    }
  }
  switch (mlir::failed(arity) || !physical || *arity <= 0) {
  case true:
    llvm::errs() << "cannot convert VMI vreg to physical ports\n";
    return 1;
  default:
    break;
  }

  llvm::json::Array result;
  for (int64_t i = 0; i < *arity; ++i) {
    std::string typeText;
    llvm::raw_string_ostream stream(typeText);
    physical.print(stream);
    result.emplace_back(stream.str());
  }
  llvm::outs() << llvm::json::Value(std::move(result)) << '\n';
  return 0;
}
