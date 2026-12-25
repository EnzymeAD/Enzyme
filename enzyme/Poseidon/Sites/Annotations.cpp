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

using namespace llvm;

SmallSetVector<Function *, 4> poseidon::getMarkedFunctions(Module &M) {
  SmallSetVector<Function *, 4> marked;
  GlobalVariable *GA = M.getGlobalVariable("llvm.global.annotations");
  if (!GA || !GA->hasInitializer())
    return marked;
  auto *entries = dyn_cast<ConstantArray>(GA->getInitializer());
  if (!entries)
    return marked;
  for (Value *op : entries->operands()) {
    // The first field is the annotated value, the second its annotation.
    auto *entry = dyn_cast<ConstantStruct>(op);
    if (!entry || entry->getNumOperands() < 2)
      continue;
    auto *F = dyn_cast<Function>(entry->getOperand(0)->stripPointerCasts());
    StringRef annotation;
    if (F && !F->isDeclaration() &&
        getConstantStringInfo(entry->getOperand(1), annotation) &&
        annotation == "poseidon_optimize")
      marked.insert(F);
  }
  return marked;
}
