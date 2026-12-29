//===- CallSites.h - Calls marked for Poseidon ------------------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SITES_CALLSITES_H
#define POSEIDON_SITES_CALLSITES_H

#include "llvm/ADT/SmallVector.h"

namespace llvm {
class CallBase;
class Module;
} // namespace llvm

namespace poseidon {

/// Turns every call `__poseidon_optimize(f, args...)` in `M` into the call
/// `f(args...)` and returns the new calls. A call whose arguments do not fit
/// `f` is an error and stays as it is.
llvm::SmallVector<llvm::CallBase *> lowerMarkedCalls(llvm::Module &M);

} // namespace poseidon

#endif // POSEIDON_SITES_CALLSITES_H
