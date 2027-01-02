#ifndef ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H
#define ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H

#include "../../ScopedPtrSet.h"
#include "../../Utils.h"
#include "Analysis/ActivityAnnotations.h"
#include "mlir/IR/Block.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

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
  llvm::SmallPtrSet<Value, 1> DeducingPointers;

  /// Shared use-activity memoization state owned by an UP|DOWN analyzer and
  /// shared with its direct DOWN-only hypothesis analyzers.
  struct UseActivityCache {
    /// `(Value, UseActivity)` pairs unconditionally proven to have no active
    /// uses under the owning analyzer (monotone as constants grow).
    llvm::DenseSet<std::pair<Value, uint8_t>> knownInactiveFromUsers;

    /// Values with a witnessed `UseActivity::None` pure/terminator chain to an
    /// active function return under the current constant sets. Cleared when
    /// new constant operations or values are inserted.
    llvm::DenseSet<Value> knownActiveToReturn;
  };

  UseActivityCache ownUseCache;
  UseActivityCache *useCache = &ownUseCache;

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
  DenseMap<Operation *, llvm::SmallPtrSet<Value, 4>>
      ReEvaluateValueIfInactiveOp;
  DenseMap<Value, llvm::SmallPtrSet<Value, 4>> ReEvaluateValueIfInactiveValue;
  DenseMap<Value, llvm::SmallPtrSet<Operation *, 4>>
      ReEvaluateOpIfInactiveValue;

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
        AssumedActiveValues(Other.AssumedActiveValues),
        useCache((directions == DOWN && Other.directions == (UP | DOWN))
                     ? Other.useCache
                     : &ownUseCache) {
    // DeducingPointers(Other.DeducingPointers) {
    assert(directions != 0);
    assert((directions & Other.directions) == directions);
    assert((directions & Other.directions) != 0);
  }

  /// Import known constants from an existing analyzer
  void insertConstantsFrom(MTypeResults const &TR,
                           ActivityAnalyzer &Hypothesis) {
    llvm::SmallPtrSet<Operation *, 8> NewConstOps;
    ConstantOperations.collectDiffFrom(Hypothesis.ConstantOperations,
                                       NewConstOps);
    for (Operation *I : NewConstOps) {
      InsertConstantOperation(TR, I);
    }
    llvm::SmallPtrSet<Value, 8> NewConstVals;
    ConstantValues.collectDiffFrom(Hypothesis.ConstantValues, NewConstVals);
    for (Value V : NewConstVals) {
      InsertConstantValue(TR, V);
    }
  }

  /// Import known data from an existing analyzer
  void insertAllFrom(MTypeResults const &TR, ActivityAnalyzer &Hypothesis,
                     Value Orig) {
    // Record what the hypothesis found active before importing its constants.
    // Importing a constant re-evaluates whatever was waiting on it, but only
    // if that is already recorded as active. In the other order, a value the
    // hypothesis found active is recorded as active after the constant it was
    // waiting on has been imported, and is never re-evaluated.
    llvm::SmallPtrSet<Operation *, 8> NewActiveOps;
    ActiveOperations.collectDiffFrom(Hypothesis.ActiveOperations, NewActiveOps);
    for (Operation *I : NewActiveOps) {
      bool inserted = ActiveOperations.insert(I);
      if (inserted && directions == 3) {
        ReEvaluateOpIfInactiveValue[Orig].insert(I);
      }
    }
    llvm::SmallPtrSet<Value, 8> NewActiveVals;
    ActiveValues.collectDiffFrom(Hypothesis.ActiveValues, NewActiveVals);
    for (Value V : NewActiveVals) {
      bool inserted = ActiveValues.insert(V);
      if (inserted && directions == 3) {
        ReEvaluateValueIfInactiveValue[Orig].insert(V);
      }
    }
    insertConstantsFrom(TR, Hypothesis);

    for (auto &pair : Hypothesis.ReEvaluateValueIfInactiveOp) {
      ReEvaluateValueIfInactiveOp[pair.first].insert(pair.second.begin(),
                                                     pair.second.end());
      if (ConstantOperations.count(pair.first)) {
        InsertConstantOperation(TR, pair.first);
      }
    }
    for (auto &pair : Hypothesis.ReEvaluateOpIfInactiveValue) {
      ReEvaluateOpIfInactiveValue[pair.first].insert(pair.second.begin(),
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
  /// StoredOrReturnedCache acts as an inductive cache of results for
  /// isValueActivelyStoredOrReturned
  std::map<std::pair<bool, Value>, bool> StoredOrReturnedCache;
};

} // namespace enzyme

inline bool operator<(const Value &lhs, const Value &rhs) {
  return lhs.getAsOpaquePointer() < rhs.getAsOpaquePointer();
}
} // namespace mlir

#endif // ENZYME_MLIR_ANALYSIS_ACTIVITYANALYSIS_H
