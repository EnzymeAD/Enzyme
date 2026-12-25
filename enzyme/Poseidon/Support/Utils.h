//===- Utils.h - IR helpers of the Poseidon pass --------------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Shims over the LLVM versions the pass builds against, the simplification
// pipeline it runs, and small IR helpers.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_SUPPORT_UTILS_H
#define POSEIDON_SUPPORT_UTILS_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/CGSCCPassManager.h"
#include "llvm/Analysis/LoopAnalysisManager.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Passes/OptimizationLevel.h"
#include "llvm/Support/JSON.h"

#include <string>

namespace llvm {
class DebugLoc;
class PassBuilder;
class SCEVExpander;
class ScalarEvolution;
} // namespace llvm

namespace poseidon {

/// A SCEVExpander that names the values it emits `name`; LLVM 22 dropped the
/// DataLayout argument of its constructor.
llvm::SCEVExpander makeSCEVExpander(llvm::ScalarEvolution &SE,
                                    const char *name);

/// A builder inserting at `IP` in `BB`; `IP` may be `BB->end()`. LLVM 24 takes
/// the position alone and deprecates the form that also names the block.
inline llvm::IRBuilder<> builderAt(llvm::BasicBlock *BB,
                                   llvm::BasicBlock::iterator IP) {
#if LLVM_VERSION_MAJOR >= 24
  return llvm::IRBuilder<>(IP);
#else
  return llvm::IRBuilder<>(BB, IP);
#endif
}

inline void setInsertPoint(llvm::IRBuilderBase &B, llvm::BasicBlock *BB,
                           llvm::BasicBlock::iterator IP) {
#if LLVM_VERSION_MAJOR >= 24
  B.SetInsertPoint(IP);
#else
  B.SetInsertPoint(BB, IP);
#endif
}

/// The operands an FP instruction computes from: a call's arguments, without
/// its callee.
template <typename InstT> inline auto fpOperands(InstT &I) {
  if (auto *CI = llvm::dyn_cast<llvm::CallInst>(&I))
    return CI->args();
  return I.operands();
}

/// A double as %g prints it.
std::string shortDouble(double v);
/// A double as text that reads back to the same bits, infinity included.
std::string exactDouble(double v);
/// The demangled name of `F`.
std::string displayName(const llvm::Function &F);
/// Whether `F` calls the function named `name` directly.
bool callsFunctionNamed(const llvm::Function &F, llvm::StringRef name);
/// Appends `insts` to `instsSorted` with each after those of `insts` it uses,
/// in `insts`' order where that leaves a choice.
void topoSort(const llvm::SetVector<llvm::Instruction *> &insts,
              llvm::SmallVectorImpl<llvm::Instruction *> &instsSorted);

/// Appends the globals `G` refers to: a function's operands, a variable's
/// initializer, through constant expressions.
void collectReferences(llvm::GlobalValue &G,
                       llvm::SmallVectorImpl<llvm::WeakVH> &out);
/// Erases each global of `maybeDead` that nothing uses any more and that may go
/// (discardable, or a declaration when `declarations`), then what only it
/// referred to, and the comdats left without a member.
void eraseDeadGlobals(llvm::SmallVectorImpl<llvm::WeakVH> &maybeDead,
                      bool declarations);

/// Inlines the calls of `F` that `pick` selects, in instruction order, and
/// again in what that inlined, for a bounded number of rounds so that a
/// recursive callee cannot keep it going; returns how many calls it inlined.
unsigned inlineCallsWhile(llvm::Function &F,
                          llvm::function_ref<bool(llvm::CallBase &)> pick);

/// The analysis managers of a pipeline that runs inside a pass. They are
/// registered through the surrounding pipeline's PassBuilder, so that another
/// plugin's pipeline names resolve, and kept local, so that nothing the outer
/// pipeline cached reaches a pass that runs out of order.
struct NestedAnalysisManagers {
  /// The loop, function, CGSCC and module managers, cross-registered.
  llvm::LoopAnalysisManager LAM;
  llvm::FunctionAnalysisManager FAM;
  llvm::CGSCCAnalysisManager CGAM;
  llvm::ModuleAnalysisManager MAM;
  /// Registers `PB`'s analyses, after those `registerFirst` registers, which
  /// take the place of `PB`'s.
  NestedAnalysisManagers(
      llvm::PassBuilder &PB,
      llvm::function_ref<void(NestedAnalysisManagers &)> registerFirst);
};

/// Runs the function simplification pipeline of `Level` that `PB` builds on F:
/// the compile's own pipeline, whose passes ask the compile's target, for
/// instance whether a branch on a loop-invariant condition may diverge.
void simplifyFunction(llvm::Function &F, llvm::PassBuilder &PB,
                      llvm::OptimizationLevel Level,
                      llvm::FunctionAnalysisManager &FAM);

/// Runs it with analysis managers of its own, calling `afterPass`, when given,
/// after each pass.
void simplifyFunction(llvm::Function &F, llvm::PassBuilder &PB,
                      llvm::OptimizationLevel Level,
                      llvm::function_ref<void()> afterPass = nullptr);

/// Runs the target-independent function simplification pipeline of `Level` on
/// F. Without a target no branch diverges, so a loop may be versioned on a
/// loop-invariant condition.
void simplifyFunction(llvm::Function &F, llvm::OptimizationLevel Level);

/// A source position; line 0 when there is none.
struct SourceLoc {
  /// The file as the debug location names it.
  std::string file;
  /// 1-based; line 0 is no position, column 0 an unknown column.
  unsigned line = 0, col = 0;
  /// Whether the location names a position.
  bool valid() const { return line != 0; }
};
/// The position of a debug location; none for an empty one.
SourceLoc locOf(const llvm::DebugLoc &DL);
/// The position of `V`'s debug location; none for a value that is no
/// instruction or has none.
SourceLoc locOf(const llvm::Value *V);
/// A position as the reports write it: "file", "line" and "col".
llvm::json::Object locJSON(const SourceLoc &L);
/// Sets o[key] to the position L, unless L is no position.
void putLoc(llvm::json::Object &o, llvm::StringRef key, const SourceLoc &L);
/// An instruction's source location as file:line:col; empty without one.
std::string getSourceLocationStr(llvm::Value *V);
/// A value as the IR prints it.
std::string getValueStr(llvm::Value *V);

} // namespace poseidon
#endif // POSEIDON_SUPPORT_UTILS_H
