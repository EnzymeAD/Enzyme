//===- Markers.h - marker calls and the sites they defer ------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A marker call names a site's body and the activity of its arguments; a body
// that still holds an Enzyme request is deferred to the late run.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SITES_MARKERS_H
#define POSEIDON_SITES_MARKERS_H

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <optional>

namespace llvm {
class CallBase;
class Function;
class LLVMContext;
class Module;
class Value;
} // namespace llvm

namespace poseidon {

struct Options;

/// The function a program declares to make one call of a function a site.
constexpr llvm::StringLiteral kMarkerName = "__poseidon_optimize";

/// Whether a called function is the marker, under its name or one of its older
/// ones, __poseidon_fp_optimize and __enzyme_fp_optimize.
bool isMarkerCall(llvm::StringRef calleeName);

/// The reverse-mode request profile generation makes of a site, which Enzyme
/// lowers; LLVM uniques a second declaration's name with a suffix.
constexpr llvm::StringLiteral kAutodiffRequest = "__enzyme_autodiff_poseidon";

/// The function the marker call `CI` names, or null, without a diagnostic.
llvm::Function *markerTargetOrNull(llvm::CallBase *CI);
/// The function the marker call `CI` names; an error if it names none or one
/// without a body.
llvm::Expected<llvm::Function *> markerTarget(llvm::CallBase *CI);
/// The argument of a marker call or an Enzyme request that says what the
/// argument after it is, as enzyme_dup does.
llvm::Value *activityArg(llvm::LLVMContext &C, llvm::StringRef name);

/// Whether `V`, an argument of a marker call, is the activity marker `name`.
bool isActivityMarker(llvm::Value *V, llvm::StringRef name);
/// Whether `V`, an argument of a marker call, is an activity marker.
bool isActivityMarker(llvm::Value *V);

/// Whether `tau` is an accuracy target: positive and finite.
bool isAccuracyTarget(double tau);

/// Inlines into the deferred `body` the functions Enzyme generated for it;
/// how many calls were inlined.
unsigned foldEnzymeGenerated(llvm::Function &body);
/// A copy of the deferred `body` as the pipeline left it, with copies of the
/// functions Enzyme generated for it and its always-inline callees kept out of
/// line, so that a site the solve leaves alone is not optimized further than
/// the code as written. One copy per body, kept in `copies`; the copies belong
/// to the module.
llvm::Function *
asWrittenCopy(llvm::Function &body,
              llvm::DenseMap<llvm::Function *, llvm::Function *> &copies);
/// Whether `F`, or a function it calls, is still an __enzyme_* request.
bool callsEnzymeRequest(llvm::Function &F);
/// Whether the marker call `CI` is the late run's, its body still being a
/// derivative request; marks the body so that both runs agree.
bool deferSite(const Options &O, llvm::CallBase *CI);
/// The marker calls of the module, in module order.
void collectMarkerCalls(llvm::Module &M,
                        llvm::SmallVectorImpl<llvm::CallBase *> &out);
/// Keeps the loads of a static poseidon_tau or poseidon_shadow, by which a
/// marker call is read, from folding to its initializer, as Enzyme does for its
/// own markers.
void keepMarkerGlobals(llvm::Module &M);
/// Whether deferSite left the marked body `F` to the late run.
bool isDeferredBody(const llvm::Function &F);

/// What the marker call says about one site: the caller value behind each of
/// the site's parameters, the accuracy target, and which marker arguments are
/// Poseidon's own and must not be forwarded to the derivative request.
struct MarkerArgs {
  /// The marker argument that names the function: the first, or the second of
  /// a call that takes a struct back through memory (sret).
  unsigned function = 0;
  /// Whether the call takes back the function's own value, or none. A value of
  /// another type is the site's gradient, which only profile generation gives.
  bool returnsPrimal = true;
  /// Whether the arguments are the site's own (an automatic list): none is an
  /// activity marker, an enzyme_* name or a poseidon_* name other than
  /// poseidon_tau. A list with one (an explicit list) says the activity of each
  /// pointer and gives the shadows.
  bool automatic = true;
  /// The caller value of each of the site's parameters, in parameter order,
  /// the one of a struct return included.
  llvm::SmallVector<llvm::Value *, 8> primalArgs;
  /// Per marker argument, whether it is forwarded to the derivative request.
  llvm::SmallVector<bool, 16> forward;
  /// The pointers marked poseidon_shadow, whose shadows profileSite makes: the
  /// marker argument naming the activity, the pointer's, and its parameter.
  struct MadeShadow {
    unsigned activity, arg, param;
  };
  /// The pointers marked poseidon_shadow, in argument order.
  llvm::SmallVector<MadeShadow, 4> madeShadows;
  /// The accuracy target the marker gives after a poseidon_tau, which may stand
  /// anywhere after the function; none leaves the site to -poseidon-tau.
  std::optional<double> tau;
};

/// What the marker call `CI` of body `F` says, with the default argument
/// promotions of a C call undone in `CI`; an error at `CI` if the marker cannot
/// be read, passes an argument of another type than its parameter's, or does
/// not take the struct F returns through memory.
llvm::Expected<MarkerArgs> parseMarker(llvm::CallBase *CI, llvm::Function *F);

/// The error at the marker call `CI`, which takes a value of another type than
/// `F` returns.
llvm::Error otherValueError(llvm::CallBase &CI, const llvm::Function &F);

} // namespace poseidon

#endif // POSEIDON_SITES_MARKERS_H
