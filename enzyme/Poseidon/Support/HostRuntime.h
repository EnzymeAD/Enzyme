//===- HostRuntime.h - the runtime a compiled host module carries ---------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The plugin carries the host runtime (runtime/CMakeLists.txt) as bitcode and
// links into each host module the parts it calls, so that a program compiled
// with Poseidon links as it does without. Every module's copy of a part is one
// COMDAT group, of which the linker keeps one per program or shared library.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SUPPORT_HOST_RUNTIME_H
#define POSEIDON_SUPPORT_HOST_RUNTIME_H

#include "llvm/Support/Error.h"

namespace llvm {
class Module;
} // namespace llvm

namespace poseidon {

/// Links into the host module `M` the parts of the runtime it calls, the
/// profiler only when the build generates a profile. An error when `M` is
/// compiled for another target than the runtime was.
llvm::Error linkHostRuntime(llvm::Module &M, bool profileGenerate);

} // namespace poseidon

#endif // POSEIDON_SUPPORT_HOST_RUNTIME_H
