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
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Instructions.h"

#include <optional>

namespace llvm {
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
///   - a comparison is FP32 where every operand is an FP32 value or one that
///     the changes round to FP32 and nothing reads in FP64, so that it compares
///     the values the operations it guards compute with. For a comparison with
///     zero one reader the changes convert is enough: a value FP64 tells from
///     zero can round to zero in FP32, and a division it guards would then
///     divide by zero. A constant an FP32 value is compared with rounds to the
///     side that keeps the result, and one a rounded value is compared with
///     rounds as that value does.
/// Then converts a value to FP32 once for the arms of a branch that each
/// convert it. True when `F` changed.
bool settleFormats(llvm::Function &F, llvm::PassBuilder &PB);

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
