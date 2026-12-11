//===- ActivityAnalysis.h - Declaration of Activity Analysis  -----------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file contains the declaration of Activity Analysis -- an AD-specific
// analysis that deduces if a given instruction or value can impact the
// calculation of a derivative. This file consists of two mutually recursive
// functions that compute this for values and instructions, respectively.
//
//===----------------------------------------------------------------------===//
#ifndef ENZYME_ACTIVE_VAR_H
#define ENZYME_ACTIVE_VAR_H 1

#include <cassert>
#include <cstdint>
#include <deque>

#include <llvm/Config/llvm-config.h>
#define private public
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#undef private

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/Support/CommandLine.h"

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/IR/InstVisitor.h"

#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

extern "C" {
extern llvm::cl::opt<bool> EnzymePrintActivity;
extern llvm::cl::opt<bool> EnzymeNonmarkedGlobalsInactive;
extern llvm::cl::opt<bool> EnzymeGlobalActivity;
extern llvm::cl::opt<bool> EnzymeEmptyFnInactive;
extern llvm::cl::opt<bool> EnzymeEnableRecursiveHypotheses;
}

class PreProcessCache;

// A map of MPI comm allocators (otherwise inactive) to the
// argument of the Comm* they allocate into.
extern const llvm::StringMap<size_t> MPIInactiveCommAllocators;

/// A scoped pointer set supporting O(1) child snapshots and O(delta) merges
/// back into a parent or sibling set without copying the underlying sets.
template <typename T, unsigned SmallSize> class ScopedPtrSet {
  ScopedPtrSet *Parent = nullptr;
  llvm::SmallVector<ScopedPtrSet *, 2> Children;
  llvm::SmallPtrSet<T, SmallSize> Local;
  llvm::SmallPtrSet<T, 2> Erased;

public:
  ScopedPtrSet() = default;

  template <typename Iter>
  ScopedPtrSet(Iter Begin, Iter End) : Local(Begin, End) {}

  explicit ScopedPtrSet(ScopedPtrSet &P) : Parent(&P) {
    P.Children.push_back(this);
  }

  ScopedPtrSet(const ScopedPtrSet &) = delete;
  ScopedPtrSet &operator=(const ScopedPtrSet &) = delete;

  ~ScopedPtrSet() {
    assert(Children.empty() && "Child ScopedPtrSet outlived parent");
    if (Parent) {
      auto &Siblings = Parent->Children;
      for (size_t i = 0; i < Siblings.size(); ++i) {
        if (Siblings[i] == this) {
          Siblings[i] = Siblings.back();
          Siblings.pop_back();
          break;
        }
      }
    }
  }

  bool count(T Val) const {
    for (const ScopedPtrSet *Cur = this; Cur; Cur = Cur->Parent) {
      if (Cur->Local.count(Val))
        return true;
      if (Cur->Erased.count(Val))
        return false;
    }
    return false;
  }

  bool insert(T Val) {
    if (count(Val))
      return false;
    for (ScopedPtrSet *C : Children) {
      if (!C->Local.count(Val))
        C->Erased.insert(Val);
    }
    Erased.erase(Val);
    if (!Parent || !Parent->count(Val))
      Local.insert(Val);
    return true;
  }

  bool erase(T Val) {
    if (!count(Val))
      return false;
    for (ScopedPtrSet *C : Children) {
      if (!C->Erased.count(Val) && !C->Local.count(Val))
        C->Local.insert(Val);
    }
    Local.erase(Val);
    if (Parent && Parent->count(Val))
      Erased.insert(Val);
    return true;
  }

  void collectDiffFrom(const ScopedPtrSet &Src,
                       llvm::SmallPtrSetImpl<T> &Out) const {
    if (&Src == this)
      return;
    if (Src.Parent == this) {
      for (T Val : Src.Local)
        if (!count(Val))
          Out.insert(Val);
      return;
    }
    if (Src.Parent && Src.Parent == Parent) {
      for (T Val : Src.Local)
        if (!count(Val))
          Out.insert(Val);
      for (T Val : Erased)
        if (Src.count(Val))
          Out.insert(Val);
      return;
    }
    for (const ScopedPtrSet *Cur = &Src; Cur && Cur != this;
         Cur = Cur->Parent) {
      for (T Val : Cur->Local) {
        if (Src.count(Val) && !count(Val))
          Out.insert(Val);
      }
    }
  }
};

/// Helper class to analyze the differential activity
class ActivityAnalyzer {
  PreProcessCache &PPC;

  /// Aliasing Information
  llvm::AAResults &AA;

  // Blocks not to be analyzed
  const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis;

  /// Library Information
  llvm::TargetLibraryInfo &TLI;

public:
  /// Whether the returns of the function being analyzed are active
  const DIFFE_TYPE ActiveReturns;

private:
  /// Direction of current analysis
  const uint8_t directions;
  /// Analyze up based off of operands
  static constexpr uint8_t UP = 1;
  /// Analyze down based off uses
  static constexpr uint8_t DOWN = 2;

  /// Instructions that don't propagate adjoints
  /// These instructions could return an active pointer, but
  /// do not propagate adjoints themselves
  ScopedPtrSet<llvm::Instruction *, 4> ConstantInstructions;

  /// Instructions that could propagate adjoints
  ScopedPtrSet<llvm::Instruction *, 20> ActiveInstructions;

  /// Values that do not contain derivative information, either
  /// directly or as a pointer to
  ScopedPtrSet<llvm::Value *, 4> ConstantValues;

  /// Values that may contain derivative information
  ScopedPtrSet<llvm::Value *, 2> ActiveValues;

  /// Intermediate pointers which are created by inactive instructions
  /// but are marked as active values to inductively determine their
  /// activity.
  llvm::SmallPtrSet<llvm::Value *, 1> DeducingPointers;

public:
  /// Construct the analyzer from the a previous set of constant and active
  /// values and whether returns are active. The all arguments of the functions
  /// being analyzed must be in the set of constant and active values, lest an
  /// error occur during analysis
  ActivityAnalyzer(
      PreProcessCache &PPC, llvm::AAResults &AA_,
      const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &notForAnalysis_,
      llvm::TargetLibraryInfo &TLI_,
      const llvm::SmallPtrSetImpl<llvm::Value *> &ConstantValues,
      const llvm::SmallPtrSetImpl<llvm::Value *> &ActiveValues,
      DIFFE_TYPE ActiveReturns)
      : PPC(PPC), AA(AA_), notForAnalysis(notForAnalysis_), TLI(TLI_),
        ActiveReturns(ActiveReturns), directions(UP | DOWN),
        ConstantValues(ConstantValues.begin(), ConstantValues.end()),
        ActiveValues(ActiveValues.begin(), ActiveValues.end()) {
    InsertConstValueRecursionHandler = nullptr;
  }

  /// Return whether this instruction is known not to propagate adjoints
  /// Note that instructions could return an active pointer, but
  /// do not propagate adjoints themselves
  bool isConstantInstruction(TypeResults const &TR, llvm::Instruction *inst);

  /// Return whether this values is known not to contain derivative
  // information, either directly or as a pointer to
  bool isConstantValue(TypeResults const &TR, llvm::Value *val);

private:
  llvm::DenseMap<llvm::Instruction *, llvm::SmallPtrSet<llvm::Value *, 4>>
      ReEvaluateValueIfInactiveInst;
  llvm::DenseMap<llvm::Value *, llvm::SmallPtrSet<llvm::Value *, 4>>
      ReEvaluateValueIfInactiveValue;

  llvm::DenseMap<llvm::Value *, llvm::SmallPtrSet<llvm::Instruction *, 4>>
      ReEvaluateInstIfInactiveValue;

  void InsertConstantInstruction(TypeResults const &TR, llvm::Instruction *I);
  llvm::SmallVector<llvm::Value *, 1> *InsertConstValueRecursionHandler;
  void InsertConstantValue(TypeResults const &TR, llvm::Value *V);

  /// Create a new analyzer starting from an existing Analyzer
  /// This is used to perform inductive assumptions
  ActivityAnalyzer(ActivityAnalyzer &Other, uint8_t directions)
      : PPC(Other.PPC), AA(Other.AA), notForAnalysis(Other.notForAnalysis),
        TLI(Other.TLI), ActiveReturns(Other.ActiveReturns),
        directions(directions),
        ConstantInstructions(Other.ConstantInstructions),
        ActiveInstructions(Other.ActiveInstructions),
        ConstantValues(Other.ConstantValues), ActiveValues(Other.ActiveValues),
        DeducingPointers(Other.DeducingPointers) {
    assert(directions != 0);
    assert((directions & Other.directions) == directions);
    assert((directions & Other.directions) != 0);
    InsertConstValueRecursionHandler = nullptr;
  }

  /// Import known constants from an existing analyzer
  void insertConstantsFrom(TypeResults const &TR,
                           ActivityAnalyzer &Hypothesis) {
    llvm::SmallPtrSet<llvm::Instruction *, 8> NewConstInsts;
    ConstantInstructions.collectDiffFrom(Hypothesis.ConstantInstructions,
                                         NewConstInsts);
    for (auto *I : NewConstInsts) {
      InsertConstantInstruction(TR, I);
    }
    llvm::SmallPtrSet<llvm::Value *, 8> NewConstVals;
    ConstantValues.collectDiffFrom(Hypothesis.ConstantValues, NewConstVals);
    for (auto *V : NewConstVals) {
      InsertConstantValue(TR, V);
    }
  }

  /// Import known data from an existing analyzer
  void insertAllFrom(TypeResults const &TR, ActivityAnalyzer &Hypothesis,
                     llvm::Value *Orig, llvm::Value *Orig2 = nullptr) {
    insertConstantsFrom(TR, Hypothesis);
    llvm::SmallPtrSet<llvm::Instruction *, 8> NewActiveInsts;
    ActiveInstructions.collectDiffFrom(Hypothesis.ActiveInstructions,
                                       NewActiveInsts);
    for (auto *I : NewActiveInsts) {
      bool inserted = ActiveInstructions.insert(I);
      if (inserted && directions == 3 && EnzymeEnableRecursiveHypotheses) {
        ReEvaluateInstIfInactiveValue[Orig].insert(I);
        if (Orig2 && Orig2 != Orig)
          ReEvaluateInstIfInactiveValue[Orig2].insert(I);
      }
    }
    llvm::SmallPtrSet<llvm::Value *, 8> NewActiveVals;
    ActiveValues.collectDiffFrom(Hypothesis.ActiveValues, NewActiveVals);
    for (auto *V : NewActiveVals) {
      bool inserted = ActiveValues.insert(V);
      if (inserted && directions == 3 && EnzymeEnableRecursiveHypotheses) {
        ReEvaluateValueIfInactiveValue[Orig].insert(V);
        if (Orig2 && Orig2 != Orig)
          ReEvaluateValueIfInactiveValue[Orig2].insert(V);
      }
    }

    for (auto &pair : Hypothesis.ReEvaluateValueIfInactiveInst) {
      ReEvaluateValueIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                        pair.second.end());
      if (ConstantInstructions.count(pair.first)) {
        InsertConstantInstruction(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.ReEvaluateInstIfInactiveValue) {
      ReEvaluateInstIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                       pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.ReEvaluateValueIfInactiveValue) {
      ReEvaluateValueIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                        pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
  }

  /// Is the use of value val as an argument of call CI known to be inactive
  bool isFunctionArgumentConstant(llvm::CallInst *CI, llvm::Value *val);

  /// Is the instruction guaranteed to be inactive because of its operands.
  /// \p considerValue specifies that we ask whether the returned value, rather
  /// than the instruction itself is active.
  bool isInstructionInactiveFromOrigin(TypeResults const &TR, llvm::Value *val,
                                       bool considerValue);

public:
  enum class UseActivity {
    // No Additional use activity info
    None = 0,

    // Recursively consider loads to identify a potential active load.
    // Intermediate stores into local allocations will be looked through.
    OnlyLoads = 1,

    // Only consider active stores into
    OnlyStores = 2,

    // Only consider active stores and pointer-style loads
    OnlyNonPointerStores = 3,

    // Only consider any (active or not) stores into
    AllStores = 4
  };
  /// Is the value free of any active uses
  bool isValueInactiveFromUsers(TypeResults const &TR, llvm::Value *val,
                                UseActivity UA,
                                llvm::Instruction **FoundInst = nullptr,
                                llvm::Value **FoundValue = nullptr);

  /// Is the value potentially actively returned or stored
  bool isValueActivelyStoredOrReturned(TypeResults const &TR, llvm::Value *val,
                                       bool outside = false);

private:
  /// StoredOrReturnedCache acts as an inductive cache of results for
  /// isValueActivelyStoredOrReturned
  std::map<std::pair<bool, llvm::Value *>, bool> StoredOrReturnedCache;
};

constexpr inline const char *to_string(ActivityAnalyzer::UseActivity UA) {
  switch (UA) {
  case ActivityAnalyzer::UseActivity::None:
    return "None";
  case ActivityAnalyzer::UseActivity::OnlyLoads:
    return "OnlyLoads";
  case ActivityAnalyzer::UseActivity::OnlyStores:
    return "OnlyStores";
  case ActivityAnalyzer::UseActivity::OnlyNonPointerStores:
    return "OnlyNonPointerStores";
  case ActivityAnalyzer::UseActivity::AllStores:
    return "AllStores";
  }
  return "<IllegaluseActivity>";
}
#endif
