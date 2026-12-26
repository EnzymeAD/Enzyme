//===- InvariantGlobals.h - Globals no differentiated code writes ---------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A global variable that no code run during differentiation writes (e.g. a
// Fortran COMMON block of grid or parameter data, set up before the
// differentiated time loop) holds the same value in the reverse pass as in
// the forward pass. Loads from it, directly or through a pointer argument
// that points into it, therefore need no cache: the reverse pass can load
// again.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_INVARIANT_GLOBALS_H
#define ENZYME_INVARIANT_GLOBALS_H

namespace llvm {
class GlobalVariable;
class LoadInst;
class Module;
} // namespace llvm

/// Whether no function that may run while a derivative of this module runs
/// writes G. False when that cannot be shown, e.g. if such a function calls
/// code without a definition that may write any global, or makes an
/// indirect call.
bool isADInvariantGlobal(const llvm::GlobalVariable *G);

/// Whether no such function writes the bytes of G that Load, a load through
/// a pointer into G, may read.
bool isADInvariantLoad(const llvm::GlobalVariable *G,
                       const llvm::LoadInst &Load);

/// Forget what was computed (the modules are about to change).
void clearADInvariantGlobals();

#endif
