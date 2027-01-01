//===- Site.h - the sites of a module -------------------------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// By OptimizerEarly every way of writing a site has been lowered into one of
// three forms the IR carries: a marker call, an annotated kernel (or one
// -poseidon-kernels names), and the outlined body of a host function. The IR
// is what carries them from pass to pass and from an LTO pre-link compile to
// its post-link one; collectSites is the one place that reads them. A kernel
// site and a host function site are outlined into a body of their own that
// the kernel or the function calls.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SITES_SITE_H
#define POSEIDON_SITES_SITE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/Error.h"

#include <optional>
#include <string>

namespace llvm {
class CallBase;
class CallInst;
class Function;
class Module;
class Value;
} // namespace llvm

namespace poseidon {

struct Options;
struct SiteRecords;

/// One place the compile optimizes: a marker call, an annotated kernel, or a
/// host function outlined into a body. The functions are the module's.
struct Site {
  /// How the site was written: a marker call, a kernel carrying the annotation
  /// or named by -poseidon-kernels, or an annotated host function.
  enum class Form { Marker, Kernel, HostBody };
  /// How this site was written.
  Form form;
  /// The marker's target (null when the marker names none), the kernel, or
  /// the host function's outlined body.
  llvm::Function *fn;
  /// The marker call of a Form::Marker site.
  llvm::CallBase *marker = nullptr;
  /// The site's own accuracy target, of a kernel's annotation or a host
  /// function's. A marker's is part of its argument list, read with it.
  std::optional<double> target;
  /// A kernel only -poseidon-kernels names.
  bool byRegex = false;

  /// Whether the site is a marker whose body is left to the late run.
  bool deferred() const;
};

/// The sites of M of the given forms: the forms in the order given, the sites
/// of one form in module order.
llvm::SmallVector<Site, 4> collectSites(const Options &O, llvm::Module &M,
                                        llvm::ArrayRef<Site::Form> forms);

/// The sites of M left to the late run: markers whose body deferSite deferred.
llvm::SmallVector<Site, 4> collectDeferredSites(llvm::Module &M);

/// Why the profiling run cannot differentiate `F` with one activity per
/// parameter, which the parameter's type gives, and for a scalar value; none if
/// it can.
std::optional<std::string> hostSignatureRefusal(llvm::Function &F);
/// Why `F` cannot be a host site; none if it can.
std::optional<std::string> hostSiteRefusal(llvm::Function &F);
/// Moves the code of host function `F` into a new body that carries the
/// accuracy target `tau`, recorded in `T` with F's identity, and makes F a
/// wrapper that calls it.
void outlineHostFunction(SiteRecords &T, llvm::Function &F,
                         std::optional<double> tau);
/// The calls whose callee is `F` itself.
llvm::SmallVector<llvm::CallBase *, 4> callsOf(llvm::Value &F);
/// Replaces `CB` by a call of `F` with `args`, an invoke if CB is one.
llvm::CallBase *replaceCall(llvm::CallBase *CB, llvm::Function &F,
                            llvm::ArrayRef<llvm::Value *> args);
/// The host body `B` handed back to the optimizer: out of llvm.compiler.used
/// and without the mark its clones would inherit.
void releaseHostBody(llvm::Function &B);

/// Lets the inliner fold `body` back into its caller.
void markOutlineTransparent(llvm::Function *body);
/// Moves the code of kernel `K` into a new body, recorded in `T` with K's
/// identity, that K calls; that call, or an error, before any change, if K
/// cannot be a site.
llvm::Expected<llvm::CallInst *>
outlineKernelBody(SiteRecords &T, llvm::Function &K, llvm::Function *&bodyOut);
/// Inlines `body` back at `call`, undoing outlineKernelBody.
void inlineKernelBody(llvm::CallInst *call, llvm::Function *body);

/// Makes each annotated host function a wrapper around an outlined body that
/// carries the site's accuracy target, recording the site's identity in `T`.
llvm::Expected<bool> outlineHostSites(const Options &O, SiteRecords &T,
                                      llvm::Module &M);
/// Inlines into `F`, a device site's kernel or the copy made for a device
/// call, what it calls besides the math library, warning under the site's
/// `name` about a call that cannot be folded; whether it inlined any.
bool foldDeviceSiteCallees(llvm::Function &F, const llvm::Twine &name);
/// foldDeviceSiteCallees for the target of each marker call in device code,
/// before lowerDeviceCallSites makes the markers of calls whose copies it has
/// folded.
bool foldDeviceMarkerCallees(const Options &O, llvm::Module &M);
/// foldDeviceSiteCallees for each device site kernel.
bool foldDeviceSiteCallees(const Options &O, llvm::Module &M);
/// Warns once per module about every annotated kernel of a compile without a
/// profile action.
void warnSitesWithoutProfile(const Options &O, SiteRecords &T, llvm::Module &M);
/// For a compile without a profile action: warns about the sites once and
/// removes their annotations and marks, so the module compiles as written.
bool leaveSitesAsWritten(const Options &O, SiteRecords &T, llvm::Module &M);

} // namespace poseidon

#endif // POSEIDON_SITES_SITE_H
