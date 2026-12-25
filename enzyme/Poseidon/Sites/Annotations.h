//===- Annotations.h - Functions marked for Poseidon ------------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SITES_ANNOTATIONS_H
#define POSEIDON_SITES_ANNOTATIONS_H

#include "llvm/ADT/SetVector.h"
#include "llvm/IR/Module.h"

namespace poseidon {

/// The functions defined in \p M that carry the poseidon_optimize attribute,
/// which clang lowers to an annotation.
llvm::SmallSetVector<llvm::Function *, 4> getMarkedFunctions(llvm::Module &M);

} // namespace poseidon

#endif // POSEIDON_SITES_ANNOTATIONS_H
