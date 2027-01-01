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
#include "Sites/Markers.h"
#include "Targets/OffloadRuntime.h"
#include "Targets/Target.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBufferRef.h"
#include "llvm/Support/Path.h"
#include "llvm/TargetParser/Triple.h"

#include <dlfcn.h>
#include <initializer_list>
#include <memory>

using namespace llvm;

namespace poseidon {

namespace {

#ifdef POSEIDON_HOST_RUNTIME
#include "HostProfiler.inc"
#include "HostShadows.inc"
#include "LibraryCalls.inc"
#endif
#ifdef POSEIDON_DEVICE_PROFILER_HOST_CUDA
#include "DeviceProfilerHostCUDA.inc"
#endif
#ifdef POSEIDON_DEVICE_PROFILER_HOST_HIP
#include "DeviceProfilerHostHIP.inc"
#endif

struct Part {
  ArrayRef<unsigned char> Bitcode;
  /// Whether it is for a build that generates a profile, and no other.
  bool Profiles;
  /// The GPU runtime whose host modules alone it is for.
  OffloadRuntime For = OffloadRuntime::None;
  /// The library it opens (runtime/gemm/LibraryCalls.cpp).
  StringLiteral Opens = "";
};

/// A part comes before those it calls.
constexpr std::initializer_list<Part> kParts = {
#ifdef POSEIDON_DEVICE_PROFILER_HOST_CUDA
    {kDeviceProfilerHostCUDA, true, OffloadRuntime::CUDA},
#endif
#ifdef POSEIDON_DEVICE_PROFILER_HOST_HIP
    {kDeviceProfilerHostHIP, true, OffloadRuntime::HIP},
#endif
#ifdef POSEIDON_HOST_RUNTIME
    {kHostShadows, true},
    {kHostProfiler, true},
    {kLibraryCalls, false, OffloadRuntime::CUDA, "libposeidon_gemm_cuda.so"},
    {kLibraryCalls, false, OffloadRuntime::HIP, "libposeidon_gemm_hip.so"},
#endif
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

/// Tells `L` that the library `Name` is installed beside this plugin.
static void recordLibrary(Module &L, StringRef Name) {
  Dl_info Plugin;
  SmallString<256> Path;
  if (!dladdr(reinterpret_cast<void *>(&recordLibrary), &Plugin) ||
      sys::fs::real_path(Plugin.dli_fname, Path))
    report_fatal_error("Poseidon: cannot find the plugin's own file");
  sys::path::remove_filename(Path);
  sys::path::append(Path, Name);
  GlobalVariable *Declared = L.getNamedGlobal("__poseidon_gemm_library");
  Constant *Value = ConstantDataArray::getString(L.getContext(), Path);
  Declared->replaceAllUsesWith(
      new GlobalVariable(L, Value->getType(), /*isConstant=*/true,
                         GlobalValue::PrivateLinkage, Value));
  Declared->eraseFromParent();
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

Error linkHostRuntime(Module &M, bool profileGenerate) {
  if (Target::of(M).isDevice())
    return Error::success();
  // A plain compile leaves __poseidon_metric declared, as a weak symbol. A
  // marker's declaration outlives its calls.
  if (kParts.size() == 0 && any_of(M, [](const Function &F) {
        return F.isDeclaration() && !F.hasExternalWeakLinkage() &&
               F.getName().starts_with("__poseidon_") &&
               !isMarkerCall(F.getName());
      }))
    return userError(
        "this build of Poseidon has no host runtime, so it cannot profile host "
        "code or replace a launch by a library call; configure it with an LLVM "
        "that has clang");
  const OffloadRuntime Runtime = offloadRuntimeOf(M);
  for (const Part &P : kParts) {
    if ((P.Profiles && !profileGenerate) ||
        (P.For != OffloadRuntime::None && P.For != Runtime))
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
          "the runtime this build of Poseidon carries is for " +
          L->getTargetTriple().str() + ", and the program is compiled for " +
          M.getTargetTriple().str() + "; build Poseidon for that target");
    if (!P.Opens.empty())
      recordLibrary(*L, P.Opens);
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
