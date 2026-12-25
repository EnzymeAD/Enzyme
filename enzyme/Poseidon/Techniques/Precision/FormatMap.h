//===- FormatMap.h - formats of the values between changed operations -----===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_FORMAT_MAP_H
#define POSEIDON_TECHNIQUES_PRECISION_FORMAT_MAP_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/FloatingPointMode.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instructions.h"

#include <optional>

namespace llvm {
class DominatorTree;
class Function;
class PassBuilder;
} // namespace llvm

namespace poseidon {

/// The local arrays of a function, joined where a pointer can be into either,
/// that hold only FP64 values in slots of eight bytes.
struct LocalArrays {
  struct Accessed {
    llvm::SmallVector<llvm::LoadInst *, 4> Loads;
    llvm::SmallVector<llvm::StoreInst *, 4> Stores;
  };
  /// By the first alloca of each array.
  llvm::MapVector<llvm::Instruction *, Accessed> Accesses;
  /// The array each load and store of `Accesses` accesses.
  llvm::DenseMap<const llvm::Value *, llvm::Instruction *> ArrayOf;

  explicit LocalArrays(llvm::Function &F);
};

/// Gives the FP64 PHIs, selects and comparisons of `F` the format of the
/// operations around them, once precision changes have converted those:
///   - a PHI or select is FP32 where every value it takes is an FP32 value, or
///     where every reader converts it to FP32; neither changes a result;
///   - a comparison is FP32 where every operand is an FP32 value; a constant
///     rounds to the side that keeps the result;
///   - so is a comparison, for the branches and selects that decide whether an
///     operation the changes converted reads an operand of it, where every
///     operand is an FP32 value or one that the changes round to FP32 and
///     nothing reads in FP64: the operation then runs for the values it is
///     guarded for. For a comparison with zero one reader the changes convert
///     is enough, since a value FP64 tells from zero can round to zero in FP32,
///     and a division it guards would then divide by zero. The result can
///     differ from FP64's where the operands nearly tie, so whatever else reads
///     it keeps the FP64 comparison.
/// Then converts a value to FP32 once for the arms of a branch that each
/// convert it. True when `F` changed.
bool settleFormats(llvm::Function &F, llvm::PassBuilder &PB);

/// Whether `U`, a use of the result of a comparison or of logic on it, does
/// nothing but decide if one of `Readers` takes its value: as the condition of
/// a branch that has one on one side only, or of an FP select with one among
/// what an arm is computed from.
bool onlyGuards(const llvm::Use &U,
                const llvm::SmallPtrSetImpl<const llvm::Use *> &Readers,
                const llvm::DominatorTree &DT);

/// The FP32 value `V` extends; null if it extends none.
llvm::Value *extendedFP32(llvm::Value *V);
/// FP64 constant `V` in FP32, exactly or, given `Rounding`, rounded so within
/// the normal range; null if it has no such value.
llvm::Constant *
constantInFP32(llvm::Value *V,
               std::optional<llvm::RoundingMode> Rounding = std::nullopt);

/// Marks `V`, if an instruction, as the conversion of an operand to the format
/// a precision change computes in; settleFormats tells it by that from a
/// conversion of the program's own.
void markOperandConversion(llvm::Value *V);

} // namespace poseidon
#endif // POSEIDON_TECHNIQUES_PRECISION_FORMAT_MAP_H
