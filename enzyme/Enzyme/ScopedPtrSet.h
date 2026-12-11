//===- ScopedPtrSet.h - Scoped pointer set with O(1) snapshots --*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines ScopedPtrSet, a scoped set over pointer and pointer-like
// types (such as LLVM Value*/Instruction* and MLIR Value/Operation*) that
// supports O(1) child snapshots and O(delta) merges back into a parent or
// sibling set without copying the underlying sets.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_SCOPED_PTR_SET_H
#define ENZYME_SCOPED_PTR_SET_H 1

#include <cassert>
#include <cstddef>

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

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

  bool contains(T Val) const { return count(Val); }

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

  /// Return true if any element locally present in this scope or an
  /// intermediate ancestor (excluding the root scope) and currently in this set
  /// satisfies Pred. Runs in O(depth * |Local|) and returns false immediately
  /// on the root scope.
  template <typename Pred> bool anyAddedSinceRoot(Pred &&P) const {
    for (const ScopedPtrSet *Cur = this; Cur && Cur->Parent;
         Cur = Cur->Parent) {
      for (T Val : Cur->Local) {
        if (count(Val) && P(Val))
          return true;
      }
    }
    return false;
  }
};

#endif // ENZYME_SCOPED_PTR_SET_H
