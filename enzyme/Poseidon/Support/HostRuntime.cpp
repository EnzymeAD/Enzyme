//===- HostRuntime.cpp - the runtime a compiled host module carries -------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "HostRuntime.h"

#include "Diagnostics.h"
#include "Targets/OffloadRuntime.h"
#include "Targets/Target.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/TargetParser/Triple.h"

#include <memory>

using namespace llvm;

namespace poseidon {

namespace {

#include "HostProfiler.inc"
#include "HostShadows.inc"
#ifdef POSEIDON_DEVICE_PROFILER_HOST_CUDA
#include "DeviceProfilerHostCUDA.inc"
#endif
#ifdef POSEIDON_DEVICE_PROFILER_HOST_HIP
#include "DeviceProfilerHostHIP.inc"
#endif

struct Part {
  ArrayRef<unsigned char> Bitcode;
  /// The GPU runtime it calls, whose host modules alone it is for.
  OffloadRuntime Calls = OffloadRuntime::None;
};

/// A part comes before those it calls.
constexpr Part kParts[] = {
#ifdef POSEIDON_DEVICE_PROFILER_HOST_CUDA
    {kDeviceProfilerHostCUDA, OffloadRuntime::CUDA},
#endif
#ifdef POSEIDON_DEVICE_PROFILER_HOST_HIP
    {kDeviceProfilerHostHIP, OffloadRuntime::HIP},
#endif
    {kHostShadows},
    {kHostProfiler},
};

} // namespace

/// What `L` defines for the pass to call.
static auto entryPoints(Module &L) {
  return make_filter_range(L.functions(), [](const Function &F) {
    return !F.isDeclaration() && F.getName().starts_with("__poseidon_");
  });
}

static bool runsOn(const Triple &Runtime, const Triple &T) {
  return T.str().empty() ||
         (Runtime.getArch() == T.getArch() && Runtime.getOS() == T.getOS() &&
          Runtime.getEnvironment() == T.getEnvironment());
}

/// Makes `L` one COMDAT group, constructors and all, named as the group of a
/// constructor must be: after a symbol it holds. Its entry points and the
/// allocation functions it replaces are weak, so that nothing is concluded from
/// their bodies and a definition of the program's own wins. A private constant
/// stays outside the group: LLVM merges equal ones, and code outside the group
/// cannot refer to one inside.
static void makeGroup(Module &L) {
  GlobalValue *Key = &*entryPoints(L).begin();
  Comdat *Group = L.getOrInsertComdat(Key->getName());
  for (GlobalObject &G : L.global_objects()) {
    if (G.isDeclaration() || G.hasPrivateLinkage() || G.hasAppendingLinkage())
      continue;
    if (G.hasLinkOnceLinkage())
      G.setLinkage(GlobalValue::InternalLinkage);
    else if (G.hasExternalLinkage())
      G.setLinkage(GlobalValue::WeakAnyLinkage);
    G.setComdat(Group);
  }
  if (GlobalVariable *Ctors = L.getNamedGlobal("llvm.global_ctors")) {
    SmallVector<Constant *, 2> Entries;
    for (const Use &U :
         cast<ConstantArray>(Ctors->getInitializer())->operands()) {
      auto *Entry = cast<ConstantStruct>(U);
      Entries.push_back(ConstantStruct::get(
          Entry->getType(), Entry->getOperand(0), Entry->getOperand(1), Key));
    }
    Ctors->setInitializer(
        ConstantArray::get(cast<ArrayType>(Ctors->getValueType()), Entries));
  }
}

Error linkHostRuntime(Module &M) {
  if (Target::of(M).isDevice())
    return Error::success();
  const OffloadRuntime Runtime = offloadRuntimeOf(M);
  for (const Part &P : kParts) {
    if (P.Calls != OffloadRuntime::None && P.Calls != Runtime)
      continue;
    if (none_of(M, [](const Function &F) {
          return F.isDeclaration() && F.getName().starts_with("__poseidon_");
        }))
      return Error::success();
    std::unique_ptr<Module> L = cantFail(parseBitcodeFile(
        MemoryBufferRef(toStringRef(P.Bitcode), "poseidon-runtime"),
        M.getContext()));
    if (none_of(entryPoints(*L), [&](const Function &F) {
          const Function *Called = M.getFunction(F.getName());
          return Called && Called->isDeclaration();
        }))
      continue;
    if (!runsOn(L->getTargetTriple(), M.getTargetTriple()))
      return userError(
          "the profiling runtime of this build of Poseidon is for " +
          L->getTargetTriple().str() + ", and the program is compiled for " +
          M.getTargetTriple().str() + "; build Poseidon for that target");
    makeGroup(*L);
    // `M` keeps its own flags.
    L->setTargetTriple(M.getTargetTriple());
    L->setDataLayout(M.getDataLayout());
    for (NamedMDNode &N : make_early_inc_range(L->named_metadata()))
      L->eraseNamedMetadata(&N);
    if (Linker::linkModules(M, std::move(L)))
      report_fatal_error("Poseidon: linking the host runtime failed");
  }
  return Error::success();
}

} // namespace poseidon
