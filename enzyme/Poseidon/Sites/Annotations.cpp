//===- Annotations.cpp - Functions marked for Poseidon --------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Sites/Annotations.h"

#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Module.h"

using namespace llvm;

SetVector<Function *> poseidon::getMarkedFunctions(Module &M) {
  SetVector<Function *> Marked;
  GlobalVariable *GA = M.getGlobalVariable("llvm.global.annotations");
  if (!GA || !GA->hasInitializer())
    return Marked;
  auto *Entries = dyn_cast<ConstantArray>(GA->getInitializer());
  if (!Entries)
    return Marked;
  for (Value *Op : Entries->operands()) {
    // The first field is the annotated value, the second its annotation.
    auto *Entry = dyn_cast<ConstantStruct>(Op);
    if (!Entry || Entry->getNumOperands() < 2)
      continue;
    // Clang also annotates functions that are only declared here.
    auto *F = dyn_cast<Function>(Entry->getOperand(0)->stripPointerCasts());
    if (!F || F->isDeclaration())
      continue;
    StringRef Annotation;
    if (getConstantStringInfo(Entry->getOperand(1), Annotation) &&
        Annotation == "poseidon_optimize")
      Marked.insert(F);
  }
  return Marked;
}
