//===- FlangDescriptorTypes.h - TBAA types of descriptor fields -----------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_FLANG_DESCRIPTOR_TYPES_H
#define ENZYME_FLANG_DESCRIPTOR_TYPES_H

#include "PassUtils.h"
#include "llvm/IR/PassManager.h"

/// Refines the one TBAA type flang gives to all fields of a Fortran descriptor
/// ("descriptor member") to the pointer and integer types that type analysis
/// reads. A copy of a descriptor gets the type of each field at its offset.
///
/// Only valid on flang's unoptimized output: optimizations may load a pointer
/// as an integer, but keep its TBAA type.
class FlangDescriptorTypesPass final
    : public PassParent<FlangDescriptorTypesPass> {
  friend PassParent<FlangDescriptorTypesPass>;

private:
  static llvm::AnalysisKey Key;

public:
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

#endif // ENZYME_FLANG_DESCRIPTOR_TYPES_H
