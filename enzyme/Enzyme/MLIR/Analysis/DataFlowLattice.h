//===- DataFlowLattice.h - Declaration of common dataflow lattices --------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @inproceedings{NEURIPS2020_9332c513,
// author = {Moses, William and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems},
// editor = {H. Larochelle and M. Ranzato and R. Hadsell and M. F. Balcan and H.
// Lin}, pages = {12472--12485}, publisher = {Curran Associates, Inc.}, title =
// {Instead of Rewriting Foreign Code for Machine Learning, Automatically
// Synthesize Fast Gradients}, url =
// {https://proceedings.neurips.cc/paper/2020/file/9332c513ef44b682e9347822c2e457ac-Paper.pdf},
// volume = {33},
// year = {2020}
// }
//
//===----------------------------------------------------------------------===//
//
// This file contains the declaration of reusable lattices in dataflow analyses.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_MLIR_ANALYSIS_DATAFLOW_LATTICE_H
#define ENZYME_MLIR_ANALYSIS_DATAFLOW_LATTICE_H

#include "mlir/Analysis/DataFlow/DenseAnalysis.h"
#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {
namespace enzyme {

constexpr llvm::StringLiteral undefinedSetString = "<undefined>";
constexpr llvm::StringLiteral unknownSetString = "<unknown>";

//===----------------------------------------------------------------------===//
// SetLattice
//
// A data structure representing a set of elements. It may be undefined, meaning
// the analysis has no information about it, or unknown, meaning the analysis
// has conservatively assumed it could contain anything.
//===----------------------------------------------------------------------===//

template <typename ValueT> class SetLattice {
public:
  using SetType = llvm::SetVector<ValueT>;

  enum class State {
    Undefined, ///< Has not been analyzed yet (lattice bottom).
    Defined,   ///< Has specific elements.
    Unknown    ///< Analyzed and may contain anything (lattice top).
  };

  SetLattice() : state(State::Undefined) {}

  SetLattice(ValueT single) : state(State::Defined) { elements.insert(single); }

  // TODO(zinenko): deprecate this and use a visitor instead.
  SetType &getElements() {
    assert(state == State::Defined);
    return elements;
  }

  const SetType &getElements() const {
    return const_cast<SetLattice<ValueT> *>(this)->getElements();
  }

  bool isUnknown() const { return state == State::Unknown; }
  bool isUndefined() const { return state == State::Undefined; }

  ChangeResult join(const SetLattice<ValueT> &other) {
    if (isUnknown())
      return ChangeResult::NoChange;
    if (isUndefined() && other.isUndefined())
      return ChangeResult::NoChange;
    if (other.isUnknown()) {
      state = State::Unknown;
      return ChangeResult::Change;
    }

    ChangeResult result = updateStateToDefined();
    return insert(other.elements) | result;
  }

  ChangeResult insert(const SetType &newElements) {
    if (isUnknown())
      return ChangeResult::NoChange;

    size_t oldSize = elements.size();
    elements.insert(newElements.begin(), newElements.end());
    ChangeResult result = elements.size() == oldSize ? ChangeResult::NoChange
                                                     : ChangeResult::Change;
    return updateStateToDefined() | result;
  }

  ChangeResult insert(ArrayRef<ValueT> newElements) {
    if (isUnknown())
      return ChangeResult::NoChange;

    size_t oldSize = elements.size();
    elements.insert(newElements.begin(), newElements.end());
    ChangeResult result = elements.size() == oldSize ? ChangeResult::NoChange
                                                     : ChangeResult::Change;
    return updateStateToDefined() | result;
  }

  template <typename RangeT>
  ChangeResult insertRange(const RangeT &newElements) {
    if (isUnknown())
      return ChangeResult::NoChange;

    size_t oldSize = elements.size();
    for (ValueT elem : newElements)
      elements.insert(elem);
    ChangeResult result = elements.size() == oldSize ? ChangeResult::NoChange
                                                     : ChangeResult::Change;
    return updateStateToDefined() | result;
  }

  ChangeResult markUnknown() {
    if (isUnknown())
      return ChangeResult::NoChange;

    state = State::Unknown;
    elements.clear();
    return ChangeResult::Change;
  }

  /// Returns true if this set is in the canonical form, i.e. either the state
  /// is `State::Defined` or the explicit list of classes is empty, but not
  /// both.
  bool isCanonical() const {
    return state == State::Defined || elements.empty();
  }

  /// Returns an instance of SetLattice known not to have any elements.
  /// This is different from "undefined" and "unknown". The instance is *not* a
  /// classical singleton.
  static const SetLattice<ValueT> &getEmpty() {
    static const SetLattice<ValueT> empty(State::Defined);
    return empty;
  }

  /// Returns an instance of SetLattice in "undefined" state, i.e. without a set
  /// of elements. This is different from empty set, which indicates that the
  /// set is known not to contain any elements. The instance is *not* a
  /// classical singleton, there are other ways of obtaining it.
  static const SetLattice<ValueT> &getUndefined() { return undefinedSet; }

  /// Returns an instance of SetLattice for the "unknown" class. The instance
  /// is *not* a classical singleton, there are other ways of obtaining an
  /// "unknown" alias set.
  static const SetLattice<ValueT> &getUnknown() { return unknownSet; }

  bool operator==(const SetLattice<ValueT> &other) const {
    assert(isCanonical() && other.isCanonical());
    if (state != other.state || elements.size() != other.elements.size())
      return false;
    for (const ValueT &elem : elements)
      if (!other.elements.contains(elem))
        return false;
    return true;
  }

  LLVM_DUMP_METHOD void print(llvm::raw_ostream &os) const {
    if (isUnknown()) {
      os << unknownSetString;
    } else if (isUndefined()) {
      os << undefinedSetString;
    } else {
      llvm::interleaveComma(elements, os << "{");
      os << "}";
    }
  }

  ChangeResult
  foreachElement(function_ref<ChangeResult(ValueT, State)> callback) const {
    if (state != State::Defined)
      return callback(nullptr, state);

    ChangeResult result = ChangeResult::NoChange;
    for (ValueT element : elements)
      result |= callback(element, state);
    return result;
  }

private:
  explicit SetLattice(State state) : state(state) {}

  ChangeResult updateStateToDefined() {
    assert(state != State::Unknown && "cannot go back from unknown state");
    ChangeResult result = state == State::Undefined ? ChangeResult::Change
                                                    : ChangeResult::NoChange;
    state = State::Defined;
    return result;
  }

  const static SetLattice<ValueT> unknownSet;
  const static SetLattice<ValueT> undefinedSet;

  SetType elements;
  State state;
};

template <typename ValueT>
const SetLattice<ValueT> SetLattice<ValueT>::unknownSet =
    SetLattice<ValueT>(SetLattice<ValueT>::State::Unknown);

template <typename ValueT>
const SetLattice<ValueT> SetLattice<ValueT>::undefinedSet =
    SetLattice<ValueT>(SetLattice<ValueT>::State::Undefined);

/// Used when serializing to ensure a consistent order.
bool sortAttributes(Attribute a, Attribute b);
bool sortArraysLexicographic(ArrayAttr a, ArrayAttr b);

//===----------------------------------------------------------------------===//
// SparseSetLattice
//
// An abstract lattice for sparse analyses that wraps a set lattice.
//===----------------------------------------------------------------------===//

template <typename ValueT>
class SparseSetLattice : public dataflow::AbstractSparseLattice {
public:
  using AbstractSparseLattice::AbstractSparseLattice;
  SparseSetLattice(Value value, SetLattice<ValueT> &&elements)
      : dataflow::AbstractSparseLattice(value), elements(std::move(elements)) {}

  Attribute serialize(MLIRContext *ctx) const { return serializeSetNaive(ctx); }

  ChangeResult merge(const SetLattice<ValueT> &other) {
    return elements.join(other);
  }

  ChangeResult insert(const typename SetLattice<ValueT>::SetType &newElements) {
    return elements.insert(newElements);
  }

  ChangeResult insert(ArrayRef<ValueT> newElements) {
    return elements.insert(newElements);
  }

  ChangeResult markUnknown() { return elements.markUnknown(); }

  bool isUnknown() const { return elements.isUnknown(); }

  bool isUndefined() const { return elements.isUndefined(); }

  const typename SetLattice<ValueT>::SetType &getElements() const {
    return elements.getElements();
  }

protected:
  SetLattice<ValueT> elements;

private:
  Attribute serializeSetNaive(MLIRContext *ctx) const {
    if (elements.isUndefined())
      return StringAttr::get(ctx, undefinedSetString);
    if (elements.isUnknown())
      return StringAttr::get(ctx, unknownSetString);
    SmallVector<Attribute> elementsVec;
    for (Attribute element : elements.getElements()) {
      elementsVec.push_back(element);
    }
    llvm::stable_sort(elementsVec, sortAttributes);
    return ArrayAttr::get(ctx, elementsVec);
  }
};

//===----------------------------------------------------------------------===//
// MapOfSetsLattice
//===----------------------------------------------------------------------===//

template <typename KeyT, typename ElementT>
class MapOfSetsLattice : public dataflow::AbstractDenseLattice {
public:
  using AbstractDenseLattice::AbstractDenseLattice;

  Attribute serialize(MLIRContext *ctx) const {
    return serializeMapOfSetsNaive(ctx);
  }

  ChangeResult join(const AbstractDenseLattice &other) {
    const auto &rhs =
        static_cast<const MapOfSetsLattice<KeyT, ElementT> &>(other);

    // Joining with itself says nothing new, and the loop below walks the other
    // side's map while inserting into this one, which the rehash would not
    // survive. Say the first, which settles the second.
    if (this == &rhs)
      return ChangeResult::NoChange;

    // A key only this side has is left as it is, so only the other side's keys
    // are worth walking. Taking the union of both first meant every join cost
    // the size of what had been accumulated, which in a fixpoint is joined into
    // over and over by something small.
    ChangeResult result = ChangeResult::NoChange;
    for (const auto &it : rhs.map) {
      auto [lhsIt, inserted] = map.insert({it.first, it.second});
      if (inserted)
        result = ChangeResult::Change;
      else
        result |= lhsIt->second.join(it.second);
    }
    return result;
  }

  /// Map all keys to all values.
  ChangeResult insert(const SetLattice<KeyT> &keysToUpdate,
                      const SetLattice<ElementT> &values) {
    if (keysToUpdate.isUnknown())
      return markAllUnknown();

    if (keysToUpdate.isUndefined())
      return ChangeResult::NoChange;

    return keysToUpdate.foreachElement(
        [&](DistinctAttr key, typename SetLattice<KeyT>::State state) {
          assert(state == SetLattice<KeyT>::State::Defined &&
                 "unknown must have been handled above");
          return joinPotentiallyMissing(key, values);
        });
  }

  ChangeResult markAllUnknown() {
    ChangeResult result = ChangeResult::NoChange;
    for (auto &it : map)
      result |= it.second.join(SetLattice<ElementT>::getUnknown());
    return result;
  }

  const SetLattice<ElementT> &lookup(KeyT key) const {
    auto it = map.find(key);
    if (it == map.end())
      return SetLattice<ElementT>::getUndefined();
    return it->second;
  }

protected:
  ChangeResult joinPotentiallyMissing(KeyT key,
                                      const SetLattice<ElementT> &value) {
    // Don't store explicitly undefined values in the mapping, keys absent from
    // the mapping are treated as implicitly undefined.
    if (value.isUndefined())
      return ChangeResult::NoChange;

    auto [iterator, inserted] = map.insert({key, value});
    if (!inserted)
      return iterator->second.join(value);
    return ChangeResult::Change;
  }

  /// Maps a key to a set of values. When a key is not present in this map, it
  /// is considered to map to an uninitialized set.
  llvm::MapVector<KeyT, SetLattice<ElementT>> map;

private:
  Attribute serializeMapOfSetsNaive(MLIRContext *ctx) const {
    SmallVector<Attribute> pointsToArray;

    for (const auto &[srcClass, destClasses] : map) {
      SmallVector<Attribute> pair = {srcClass};
      // Unknown and undefined are said as the bare marker string, the way
      // serializeSetNaive says them and the way the readers of these summaries
      // look for them. Wrapped in the list they read as one more element of a
      // known set, and get cast to whatever the elements are supposed to be.
      if (destClasses.isUnknown()) {
        pair.push_back(StringAttr::get(ctx, unknownSetString));
      } else if (destClasses.isUndefined()) {
        pair.push_back(StringAttr::get(ctx, undefinedSetString));
      } else {
        SmallVector<Attribute> aliasClasses;
        for (const Attribute &destClass : destClasses.getElements()) {
          aliasClasses.push_back(destClass);
        }
        llvm::stable_sort(aliasClasses, sortAttributes);
        pair.push_back(ArrayAttr::get(ctx, aliasClasses));
      }
      pointsToArray.push_back(ArrayAttr::get(ctx, pair));
    }
    llvm::stable_sort(pointsToArray, [&](Attribute a, Attribute b) {
      return sortArraysLexicographic(cast<ArrayAttr>(a), cast<ArrayAttr>(b));
    });
    return ArrayAttr::get(ctx, pointsToArray);
  }
};

} // namespace enzyme
} // namespace mlir

#endif // ENZYME_MLIR_ANALYSIS_DATAFLOW_LATTICE_H
