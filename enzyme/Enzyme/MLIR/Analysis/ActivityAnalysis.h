#ifndef ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H
#define ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H

#include "../../ScopedPtrSet.h"
#include "../../Utils.h"
#include "Analysis/ActivityAnnotations.h"
#include "mlir/IR/Block.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"

namespace mlir {

class CallOpInterface;
class FunctionOpInterface;

namespace enzyme {

// class TypeResults {};

class MTypeResults;

class DataFlowActivityAnalyzer {
public:
  DataFlowActivityAnalyzer(DataFlowSolver &solver, FunctionOpInterface funcOp,
                           ArrayRef<DIFFE_TYPE> argActivity,
                           ArrayRef<DIFFE_TYPE> returnActivity);

  bool isInactiveOperation(Operation *op);
  bool isInactiveValue(Value value);

private:
  // The answers are fixed once the analysis is constructed, and the queries
  // walk points-to closures: differentiation asks about every value, often
  // repeatedly, so cache.
  DenseMap<Value, bool> inactiveValueCache;
  DenseMap<Operation *, bool> inactiveOpCache;

  FunctionOpInterface funcOp;
  DataFlowSolver &solver;
  enzyme::PointsToSets p2sets;
  enzyme::ForwardOriginsMap forwardOriginsMap;
  enzyme::BackwardOriginsMap backwardOriginsMap;

  const ArrayRef<DIFFE_TYPE> argActivity;
  const ArrayRef<DIFFE_TYPE> returnActivity;

  bool isOriginActive(OriginAttr origin);
  void joinActiveDataState(Value v, ForwardOriginsLattice &sources,
                           BackwardOriginsLattice &sinks);
  void joinActivePointerState(const AliasClassSet &aliasClasses,
                              ForwardOriginsLattice &sources,
                              BackwardOriginsLattice &sinks);
  void joinActiveValueState(Value v, ForwardOriginsLattice &sources,
                            BackwardOriginsLattice &sinks);
};

/// Helper class to analyze the differential activity
class ActivityAnalyzer {
  // PreProcessCache &PPC;

  // TODO: MLIR aliasing Information
  // llvm::AAResults &AA;

  // Blocks not to be analyzed
  const llvm::SmallPtrSetImpl<Block *> &notForAnalysis;

  // Blocks not to be analyzed
  llvm::DenseMap<Operation *, bool> &readOnlyCache;

  /// Library Information
  // llvm::TargetLibraryInfo &TLI;

public:
  /// Whether the returns of the function being analyzed are active
  const llvm::ArrayRef<DIFFE_TYPE> ActiveReturns;

private:
  /// Direction of current analysis
  const uint8_t directions;
  /// Analyze up based off of operands
  static constexpr uint8_t UP = 1;
  /// Analyze down based off uses
  static constexpr uint8_t DOWN = 2;

  /// Operations that don't propagate adjoints
  /// These operations could return an active pointer, but
  /// do not propagate adjoints themselves
  ScopedPtrSet<Operation *, 4> ConstantOperations;

  /// Operations that could propagate adjoints
  ScopedPtrSet<Operation *, 20> ActiveOperations;

  /// Values that do not contain derivative information, either
  /// directly or as a pointer to
  ScopedPtrSet<Value, 4> ConstantValues;

  /// Values that may contain derivative information
  ScopedPtrSet<Value, 2> ActiveValues;

  /// Values currently assumed active by this or an enclosing hypothesis.
  /// They must not be erased from ActiveValues and re-evaluated until the
  /// hypothesis finishes and merges back into its parent.
  ScopedPtrSet<Value, 2> AssumedActiveValues;

  /// Intermediate pointers which are created by inactive instructions
  /// but are marked as active values to inductively determine their
  /// activity.
  llvm::SmallSetVector<Value, 1> deducingPointers;

public:
  /// Construct the analyzer from the a previous set of constant and active
  /// values and whether returns are active. The all arguments of the functions
  /// being analyzed must be in the set of constant and active values, lest an
  /// error occur during analysis
  ActivityAnalyzer(
      // PreProcessCache &PPC, llvm::AAResults &AA_,
      const llvm::SmallPtrSetImpl<Block *> &notForAnalysis_,
      llvm::DenseMap<Operation *, bool> &readOnlyCache_,
      // llvm::TargetLibraryInfo &TLI_,
      const llvm::SmallPtrSetImpl<Value> &ConstantValues,
      const llvm::SmallPtrSetImpl<Value> &ActiveValues,
      llvm::ArrayRef<DIFFE_TYPE> ActiveReturns)
      : notForAnalysis(notForAnalysis_), readOnlyCache(readOnlyCache_),
        ActiveReturns(ActiveReturns), directions(UP | DOWN),
        ConstantValues(ConstantValues.begin(), ConstantValues.end()),
        ActiveValues(ActiveValues.begin(), ActiveValues.end()) {}

  /// Return whether this operation is known not to propagate adjoints
  /// Note that operations could return an active pointer, but
  /// do not propagate adjoints themselves
  bool isConstantOperation(MTypeResults const &TR, Operation *op);

  /// Return whether this values is known not to contain derivative
  /// information, either directly or as a pointer to
  bool isConstantValue(MTypeResults const &TR, Value val);

  bool isReadOnly(Operation *val);

private:
  llvm::MapVector<Operation *, llvm::SmallSetVector<Value, 4>>
      reEvaluateValueIfInactiveOp;
  llvm::MapVector<Value, llvm::SmallSetVector<Value, 4>>
      reEvaluateValueIfInactiveValue;
  llvm::MapVector<Value, llvm::SmallSetVector<Operation *, 4>>
      reEvaluateOpIfInactiveValue;

  void InsertConstantOperation(MTypeResults const &TR, Operation *op);
  void InsertConstantValue(MTypeResults const &TR, Value V);

  /// Create a new analyzer starting from an existing Analyzer
  /// This is used to perform inductive assumptions
  ActivityAnalyzer(ActivityAnalyzer &Other, uint8_t directions)
      : notForAnalysis(Other.notForAnalysis),
        readOnlyCache(Other.readOnlyCache), ActiveReturns(Other.ActiveReturns),
        directions(directions), ConstantOperations(Other.ConstantOperations),
        ActiveOperations(Other.ActiveOperations),
        ConstantValues(Other.ConstantValues), ActiveValues(Other.ActiveValues),
        AssumedActiveValues(Other.AssumedActiveValues) {
    // DeducingPointers(Other.DeducingPointers) {
    assert(directions != 0);
    assert((directions & Other.directions) == directions);
    assert((directions & Other.directions) != 0);
  }

  /// Import known constants from an existing analyzer
  void insertConstantsFrom(MTypeResults const &TR,
                           ActivityAnalyzer &Hypothesis) {
    llvm::SmallSetVector<Operation *, 8> newConstOps;
    ConstantOperations.collectDiffFrom(Hypothesis.ConstantOperations,
                                       newConstOps);
    llvm::SmallSetVector<Value, 8> newConstVals;
    ConstantValues.collectDiffFrom(Hypothesis.ConstantValues, newConstVals);

    // Record every imported constant before re-evaluating dependents so peer
    // constants are visible regardless of re-evaluation order.
    for (Operation *op : newConstOps)
      ConstantOperations.insert(op);
    for (Value val : newConstVals)
      ConstantValues.insert(val);

    for (Operation *op : newConstOps)
      InsertConstantOperation(TR, op);
    for (Value val : newConstVals)
      InsertConstantValue(TR, val);
  }

  /// Import known data from an existing analyzer
  void insertAllFrom(MTypeResults const &TR, ActivityAnalyzer &Hypothesis,
                     Value Orig) {
    // Record what the hypothesis found active before importing its constants.
    // Importing a constant re-evaluates whatever was waiting on it, but only
    // if that is already recorded as active. In the other order, a value the
    // hypothesis found active is recorded as active after the constant it was
    // waiting on has been imported, and is never re-evaluated.
    llvm::SmallSetVector<Operation *, 8> newActiveOps;
    ActiveOperations.collectDiffFrom(Hypothesis.ActiveOperations, newActiveOps);
    for (Operation *op : newActiveOps) {
      bool inserted = ActiveOperations.insert(op);
      if (inserted && directions == 3) {
        reEvaluateOpIfInactiveValue[Orig].insert(op);
      }
    }
    llvm::SmallSetVector<Value, 8> newActiveVals;
    ActiveValues.collectDiffFrom(Hypothesis.ActiveValues, newActiveVals);
    for (Value val : newActiveVals) {
      bool inserted = ActiveValues.insert(val);
      if (inserted && directions == 3) {
        reEvaluateValueIfInactiveValue[Orig].insert(val);
      }
    }
    insertConstantsFrom(TR, Hypothesis);

    for (auto &pair : Hypothesis.reEvaluateValueIfInactiveOp) {
      if (pair.second.empty())
        continue;
      reEvaluateValueIfInactiveOp[pair.first].insert(pair.second.begin(),
                                                     pair.second.end());
      if (ConstantOperations.count(pair.first)) {
        InsertConstantOperation(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.reEvaluateOpIfInactiveValue) {
      if (pair.second.empty())
        continue;
      reEvaluateOpIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                     pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.reEvaluateValueIfInactiveValue) {
      if (pair.second.empty())
        continue;
      reEvaluateValueIfInactiveValue[pair.first].insert(pair.second.begin(),
                                                        pair.second.end());
      if (ConstantValues.count(pair.first)) {
        InsertConstantValue(TR, pair.first);
      }
    }
  }

  /// Is the use of value val as an argument of call CI known to be inactive
  bool isFunctionArgumentConstant(mlir::CallOpInterface CI, Value val);

  /// Is the value guaranteed to be inactive because of how it's produced.
  /// If active and inactArg is non-null, store any values which may allow this
  /// to succeed in the future
  bool isValueInactiveFromOrigin(
      MTypeResults const &TR, Value val,
      llvm::SmallPtrSetImpl<mlir::Value> *inactArg = nullptr);

  /// Is the operation guaranteed to be inactive because of how its operands are
  /// produced.
  bool isOperationInactiveFromOrigin(
      MTypeResults const &TR, Operation *op,
      std::optional<unsigned> resultNo = std::nullopt,
      llvm::SmallPtrSetImpl<mlir::Value> *inactArg = nullptr);

public:
  enum class UseActivity {
    // No Additional use activity info
    None = 0,

    // Only consider loads of memory
    OnlyLoads = 1,

    // Only consider active stores into
    OnlyStores = 2,

    // Only consider active stores and pointer-style loads
    OnlyNonPointerStores = 3,

    // Only consider any (active or not) stores into
    AllStores = 4
  };
  /// Is the value free of any active uses
  bool isValueInactiveFromUsers(MTypeResults const &TR, Value val,
                                UseActivity UA,
                                Operation **FoundInst = nullptr);

  /// Is the value potentially actively returned or stored
  bool isValueActivelyStoredOrReturned(MTypeResults const &TR, Value val,
                                       bool outside = false);

private:
  /// storedOrReturnedCache acts as an inductive cache of results for
  /// isValueActivelyStoredOrReturned
  llvm::DenseMap<std::pair<char, Value>, bool> storedOrReturnedCache;
};

} // namespace enzyme
} // namespace mlir

#endif // ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H
