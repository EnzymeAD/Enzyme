//===- ConversionLowering.h - conversions off the FP64 unit -----*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_CONVERSION_LOWERING_H
#define POSEIDON_TECHNIQUES_PRECISION_CONVERSION_LOWERING_H

namespace llvm {
class Function;
class Instruction;
} // namespace llvm

namespace poseidon {

struct CostModelState;

/// Computes the conversions of F between FP64 and FP32, and the splits and
/// joins of its two-component expansions, in integer and FP32 arithmetic where
/// the cost model has a row for that and it is the cheaper one. F is simplified
/// already: a conversion replaced here no longer folds with another.
void lowerConversions(llvm::Function &F, CostModelState &CM);

/// Whether `I` only converts between FP64 and FP32, on whichever unit.
bool isConversion(const llvm::Instruction &I);

} // namespace poseidon

#endif // POSEIDON_TECHNIQUES_PRECISION_CONVERSION_LOWERING_H
