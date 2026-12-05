//===- Actions.cpp - the site actions of the Poseidon passes --------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/FPNode.h"
#include "Core/Technique.h"
#include "PassInternal.h"

#include "Core/Session.h"
#include "Profile/Instrument.h"
#include "Sites/Annotations.h"
#include "Sites/Canonicalize.h"
#include "Sites/Markers.h"
#include "Sites/Site.h"
#include "Sites/SiteIdentity.h"
#include "Support/Diagnostics.h"
#include "Support/Utils.h"
#include "runtime/profile/ProfileFormat.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <string>
#include <system_error>

using namespace llvm;

namespace poseidon {

static void noteRewritten(Session &S, Function &F) {
  SmallVector<Function *, 4> work{&F};
  SmallPtrSet<Function *, 4> seen;
  while (!work.empty()) {
    Function *G = work.pop_back_val();
    if (!seen.insert(G).second)
      continue;
    S.RewrittenFunctions.push_back(G);
    for (User *U : G->users())
      if (auto *CB = dyn_cast<CallBase>(U))
        work.push_back(CB->getFunction());
  }
}

/// Redirect the site's call to `F`: the rewritten clone, or the original body
/// when nothing was applied and the site has to stay bit-transparent.
static void emitSiteCall(CallBase *CI, Function *F,
                         SmallVectorImpl<Value *> &primalArgs,
                         SmallVectorImpl<CallBase *> &calls) {
  IRBuilder<> Builder(CI);
  auto *II = dyn_cast<InvokeInst>(CI);
  CallBase *optCall =
      II ? (CallBase *)Builder.CreateInvoke(F->getFunctionType(), F,
                                            II->getNormalDest(),
                                            II->getUnwindDest(), primalArgs)
         : Builder.CreateCall(F->getFunctionType(), F, primalArgs);
  optCall->setCallingConv(F->getCallingConv());
  optCall->setDebugLoc(CI->getDebugLoc());

  CI->replaceAllUsesWith(optCall);
  CI->eraseFromParent();

  calls.push_back(optCall);
}

/// A site that profile generation does not instrument, shared by both
/// annotation forms: `CI` is the call the site's body is reached through (the
/// marker call, or the wrapper kernel's call of its own outlined body), `F`
/// the body and `primalArgs` the caller values its parameters take. The site
/// calls its body as written.
static Error optimizeSiteBody(Session &S, CallBase *CI, Function *F,
                              SmallVectorImpl<Value *> &primalArgs, double tau,
                              SmallVectorImpl<CallBase *> &calls) {
  if (!S.Opts.Profiling.usesProfile())
    diagnose(*CI, kNoProfileAction, DS_Warning);
  emitSiteCall(CI, F, primalArgs, calls);
  return Error::success();
}

static Expected<bool> optimizeMarker(Session &S, CallInst *CI,
                                     SmallVectorImpl<CallBase *> &calls) {
  Expected<Function *> F = markerTarget(CI);
  if (!F)
    return F.takeError();
  Expected<MarkerArgs> marker = parseMarker(CI, *F);
  if (!marker)
    return marker.takeError();
  if (Error E =
          optimizeSiteBody(S, CI, *F, marker->primalArgs, marker->tau, calls))
    return std::move(E);
  return true;
}

/// A host site that profile generation does not instrument: every call of the
/// body, the wrapper's and the ones the inliner placed in F's callers, is
/// redirected to what the site calls.
static Expected<bool> optimizeHostBody(Session &S, const Site &site) {
  Function &B = *site.fn;
  releaseHostBody(B);
  markOutlineTransparent(&B);
  SmallVector<CallBase *, 4> calls = callsOf(B);
  CallBase *rep = calls.empty() ? nullptr : calls.front();
  for (CallBase *CB : calls)
    if (isa<CallInst>(CB) && (!isa<CallInst>(rep) ||
                              CB->getFunction()->hasFnAttribute(kSiteWrapper)))
      rep = CB;
  if (!rep)
    return false;
  llvm::erase(calls, rep);
  SmallVector<Value *, 8> primalArgs(rep->args());
  SmallVector<CallBase *, 1> lowered;
  if (Error E = optimizeSiteBody(S, rep, &B, primalArgs,
                                 site.target.value_or(0.0), lowered))
    return std::move(E);
  Function *target = lowered.back()->getCalledFunction();
  for (CallBase *CB : calls) {
    CB->setCalledFunction(target);
    if (target != &B)
      noteRewritten(S, *CB->getFunction());
  }
  return true;
}

/// The kernel sites that profile generation does not instrument: without a
/// profile nothing can be applied, so the kernels are left exactly as written.
static Expected<bool> optimizeKernels(Session &Sess,
                                      ArrayRef<const Site *> kernels,
                                      SmallVectorImpl<CallBase *> &calls) {
  if (kernels.empty())
    return false;
  warnSitesWithoutProfile(Sess.Opts, Sess.get<SiteRecords>(),
                          *kernels.front()->fn->getParent());
  return false;
}

Expected<bool> optimizeSites(Session &S, ArrayRef<Site> sites,
                             SmallVectorImpl<CallBase *> &calls) {
  bool changed = false;
  SmallVector<const Site *, 4> kernels;
  for (const Site &site : sites)
    if (site.form == Site::Form::Kernel)
      kernels.push_back(&site);
  for (const Site &site : sites) {
    Expected<bool> optimized = false;
    switch (site.form) {
    case Site::Form::Marker:
      optimized = optimizeMarker(S, site.marker, calls);
      break;
    case Site::Form::HostBody:
      optimized = optimizeHostBody(S, site);
      break;
    case Site::Form::Kernel:
      // The kernels are solved together, where the first of them stands.
      if (&site == kernels.front())
        optimized = optimizeKernels(S, kernels, calls);
      break;
    }
    if (!optimized)
      return optimized.takeError();
    changed |= *optimized;
  }
  return changed;
}

Expected<bool> prepareModule(Session &S, Module &M) {
  if (!S.Opts.Profiling.generatesProfile())
    return false;
  bool changed = injectHostProfilerInit(M, S.Opts.Diagnostics.Print);
  predeclareInactiveProfilerProbes(M);

  SmallVector<Site, 4> sites = collectSites(
      S.Opts, M,
      {Site::Form::Marker, Site::Form::Kernel, Site::Form::HostBody});
  // A site whose body is still a derivative request is the late run's; its
  // marker stays where it is.
  erase_if(sites, [&](const Site &site) {
    return site.form == Site::Form::Marker && deferSite(S.Opts, site.marker);
  });
  const bool anyHostBody = any_of(sites, [](const Site &site) {
    return site.form == Site::Form::HostBody;
  });
  Expected<bool> profiled = profileSites(S, M, sites);
  if (!profiled)
    return profiled.takeError();
  if (anyHostBody) {
    registerStackArrays(S, M);
    registerGlobals(M);
    // The profiling runtime records allocations only in a program that links
    // a host site; this definition is what it looks for.
    auto *present = new GlobalVariable(
        M, Type::getInt8Ty(M.getContext()), true, GlobalValue::WeakAnyLinkage,
        ConstantInt::get(Type::getInt8Ty(M.getContext()), 1),
        "__poseidon_host_sites_present");
    present->setVisibility(GlobalValue::HiddenVisibility);
  }
  return changed || anyHostBody || *profiled;
}

/// Gives each host wrapper without a subprogram the one most of its inlined
/// code is in, when no other function holds it, and moves the wrapper's own
/// locations into that subprogram.
static void restoreHostWrapperDebugInfo(Module &M, bool profileGenerate) {
  for (Function &F : M) {
    if (!F.hasFnAttribute(kSiteWrapper))
      continue;
    F.removeFnAttr(kSiteWrapper);
    if (F.getSubprogram() || profileGenerate)
      continue;
    MapVector<DISubprogram *, unsigned> uses;
    for (Instruction &I : instructions(F))
      if (const DebugLoc &DL = I.getDebugLoc())
        ++uses[DL->getInlinedAtScope()->getSubprogram()];
    DISubprogram *SP = nullptr;
    for (auto &[sp, n] : uses)
      if (!SP || n > uses[SP])
        SP = sp;
    if (!SP ||
        llvm::any_of(M, [&](Function &G) { return G.getSubprogram() == SP; }))
      continue;
    F.setSubprogram(SP);
    for (Instruction &I : instructions(F))
      if (const DebugLoc &DL = I.getDebugLoc())
        if (!DL->getInlinedAt() && DL->getScope()->getSubprogram() != SP)
          I.setDebugLoc(
              DILocation::get(F.getContext(), DL.getLine(), DL.getCol(), SP));
  }
}

Error finalizeModule(Session &S, Module &M) {
  for (const Technique *T : techniques())
    T->report(S);
  // A site whose solve applied nothing calls the original body again, and an
  // applied site's wrapper call may have been inlined away, in both cases
  // leaving a canonicalized clone nothing calls.
  for (WeakVH &handle : S.SiteClones) {
    auto *clone = dyn_cast_or_null<Function>(handle);
    if (clone && clone->getParent() == &M && clone->use_empty())
      clone->eraseFromParent();
  }
  S.SiteClones.clear();
  S.SolvedSites.clear();
  restoreHostWrapperDebugInfo(M, S.Opts.Profiling.generatesProfile());
  // The site counter is a note the early run leaves for the late one; nothing
  // downstream reads it.
  eraseNextSiteId(M);
  return Error::success();
}

} // namespace poseidon
