//===- EnzymeOps.h - Enzyme dialect ops -------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEOPS_H
#define ENZYMEOPS_H

#include <type_traits>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/MemorySlotInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"

#include "TypeAnalysis/BaseType.h"

#include "Dialect/EnzymeAttributeInterfaces.h.inc"
#include "Dialect/EnzymeEnums.h.inc"

namespace mlir {
namespace enzyme {
class TypeTreeAttr;
namespace detail {
/// Sort the subtrees of a type tree node by offset, as TypeTreeAttr keeps them.
void sortTypeTreeSubtrees(llvm::SmallVectorImpl<int64_t> &offsets,
                          llvm::SmallVectorImpl<TypeTreeAttr> &subtrees);
} // namespace detail
} // namespace enzyme
} // namespace mlir

#define GET_ATTRDEF_CLASSES
#include "Dialect/EnzymeAttributes.h.inc"

#define GET_TYPEDEF_CLASSES
#include "Dialect/EnzymeOpsTypes.h.inc"

// forward declare Enzyme op definitions
#include "Dialect/EnzymeOps.h.inc"

namespace mlir {
namespace enzyme {
namespace detail {

// For any differentiation op, collect OpOperands corresponding to either primal
// inputs (`filterGrad == false`) or derivative inputs (`filterGrad == true`).
// When `filterGrad` is true, `includeShadows` controls whether input shadow
// arguments (`enzyme_dup` / `enzyme_dupnoneed`) are collected, while
// `includeDifferentialReturns` controls whether reverse-mode output cotangents
// (`enzyme_active` / `enzyme_activenoneed`) are collected.
template <typename SourceOp, bool filterGrad, bool includeShadows = true,
          bool includeDifferentialReturns = true>
llvm::SmallVector<mlir::OpOperand *, 2> filterGradInputOperands(SourceOp uop) {
  llvm::SmallVector<mlir::OpOperand *, 2> outs;
  auto inputs = uop.getInputsMutable();
  size_t in_idx = 0;

  for (auto act : uop.getActivity()) {
    if (in_idx >= inputs.size())
      break;
    auto act_val = cast<ActivityAttr>(act).getValue();

    if constexpr (!filterGrad) {
      outs.push_back(&inputs[in_idx]);
    }

    ++in_idx;

    if (act_val == Activity::enzyme_dup ||
        act_val == Activity::enzyme_dupnoneed) {
      if (in_idx >= inputs.size())
        break;
      if constexpr (filterGrad && includeShadows) {
        outs.push_back(&inputs[in_idx]);
      }

      ++in_idx;
    }
  }

  // For reverse mode AD, add derivative values corresponding to active outputs
  // clang-format off
  if constexpr ((std::is_same_v<SourceOp, AutoDiffOp> ||
                 std::is_same_v<SourceOp, AutoDiffRegionOp>) &&
                filterGrad && includeDifferentialReturns) {
    // clang-format on
    if (in_idx != inputs.size()) {
      for (auto act : uop.getRetActivity()) {
        if (in_idx >= inputs.size())
          break;
        auto act_val = cast<ActivityAttr>(act).getValue();

        if (act_val == Activity::enzyme_active ||
            act_val == Activity::enzyme_activenoneed) {
          outs.push_back(&inputs[in_idx]);
          ++in_idx;
        }
      }
    }
  }

  return outs;
}

template <typename SourceOp, bool filterGrad, bool includeShadows = true,
          bool includeDifferentialReturns = true>
llvm::SmallVector<mlir::Value, 2> filterGradInputs(SourceOp uop) {
  llvm::SmallVector<mlir::Value, 2> outs;
  for (mlir::OpOperand *opnd :
       filterGradInputOperands<SourceOp, filterGrad, includeShadows,
                               includeDifferentialReturns>(uop))
    outs.push_back(opnd->get());
  return outs;
}

// Collect OpResults corresponding to either primal results (`filterGrad ==
// false`) or shadow/gradient results (`filterGrad == true`).
template <typename SourceOp, bool filterGrad>
llvm::SmallVector<mlir::OpResult, 2> filterGradResults(SourceOp uop) {
  constexpr bool isReverse = std::is_same_v<SourceOp, AutoDiffOp> ||
                             std::is_same_v<SourceOp, AutoDiffRegionOp>;
  llvm::SmallVector<mlir::OpResult, 2> outs;
  size_t out_idx = 0;

  for (auto act : uop.getRetActivity()) {
    auto act_val = cast<ActivityAttr>(act).getValue();
    if (act_val == Activity::enzyme_active || act_val == Activity::enzyme_dup ||
        act_val == Activity::enzyme_const) {
      if (out_idx >= uop->getNumResults())
        break;
      if constexpr (!filterGrad)
        outs.push_back(uop->getResult(out_idx));
      ++out_idx;
    }
    if constexpr (!isReverse) {
      if (act_val != Activity::enzyme_const &&
          act_val != Activity::enzyme_constnoneed) {
        if (out_idx >= uop->getNumResults())
          break;
        if constexpr (filterGrad)
          outs.push_back(uop->getResult(out_idx));
        ++out_idx;
      }
    }
  }

  if constexpr (isReverse) {
    for (auto act : uop.getActivity()) {
      auto act_val = cast<ActivityAttr>(act).getValue();
      if (act_val == Activity::enzyme_active ||
          act_val == Activity::enzyme_activenoneed) {
        if (out_idx >= uop->getNumResults())
          break;
        if constexpr (filterGrad)
          outs.push_back(uop->getResult(out_idx));
        ++out_idx;
      }
    }
  }

  return outs;
}

} // namespace detail
} // namespace enzyme
} // namespace mlir

#define GET_OP_CLASSES
#include "Dialect/EnzymeOps.h.inc"

// #include "Dialect/EnzymeTypes.h.inc"

#endif // ENZYMEOPS_H
