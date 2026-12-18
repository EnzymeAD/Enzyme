//===- Precision.h - Chains computed in a narrower float type ---*- C++ -*-===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Precision units: the chains of f64 ops of a function's entry block, each of
// which may be computed in f32. The formats the function's values then take,
// carried through the ops that move data without rounding it, and the
// conversions between them.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_PRECISION_H
#define POSEIDON_MLIR_PRECISION_H

#include "Chains.h"
#include "Limbs.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"

#include <cstdint>
#include <string>

namespace mlir::poseidon {

// The chains of f64 ops in the entry block of `func`, single ops included, in
// findChains' order.
SmallVector<Chain> findPrecisionChains(func::FuncOp func,
                                       const ChainOpTable &table);

// The precision units of a function and their names.
struct PrecisionUnits {
  SmallVector<Chain> chains;
  SmallVector<std::string> names;
};

// Which ops of a unit to split it at, by unit name: indices into its ops.
using PrecisionSplit = llvm::StringMap<SmallVector<unsigned>>;

// The chains of findPrecisionChains, the ith named <function>/c<i>, except
// that one `split` names becomes two: the ops it lists with every op of the
// unit computed from them, <function>/c<i>.s, and the others, which none of
// them feeds, <function>/c<i>.r. A unit stays whole where the listed ops and
// their users are all of it.
FailureOr<PrecisionUnits> findPrecisionUnits(func::FuncOp func,
                                             const ChainOpTable &table,
                                             const PrecisionSplit &split);

// Reads `path`, a JSON object from unit names to lists of op indices, into
// `split`; nothing for an empty path.
LogicalResult readPrecisionSplit(func::FuncOp func, StringRef path,
                                 PrecisionSplit &split);

// Whether a function result is an output of `chain`, or is computed from one
// by ops that carry values without rounding them only.
bool feedsResult(const Chain &chain, const ChainOpTable &table);

// The name of the `index`th precision unit of `func`: <function>/c<index>.
std::string precisionUnitName(func::FuncOp func, unsigned index);

// `loc` as MLIR prints it.
std::string locationText(Location loc);

// The f64 constant `dense` with each element rounded to f32.
DenseElementsAttr roundedToF32(DenseFPElementsAttr dense);

// Whether each op of `chain` has a counterpart on pairs of f32, which pairOp
// builds.
bool pairable(const Chain &chain, const ChainOpTable &table);

// `op`, an op of a chain pairable accepts, on `operands` in pairs of f32.
Limbs pairOp(LimbBuilder &limbs, const FPCoreOp &op, ArrayRef<Limbs> operands);

// Computes the units `paired` marks in pairs of f32, each op where it was:
// an input is split into two f32, an output is the sum of its pair in f64.
void computeInPairs(ArrayRef<Chain> units, const ChainOpTable &table,
                    const llvm::BitVector &paired);

// Elements converted from f64 to f32 (narrowed) and from f32 to f64 (widened).
struct Conversions {
  int64_t narrowed = 0;
  int64_t widened = 0;
};

// Which of a function's values are f32 when some of its precision units are:
// a unit's values are in its format; an op that carries its operands without
// rounding them (data movement, select, compare) is f32 when every operand it
// carries that is not a constant is f32 and each constant it carries is exact
// in f32; every other value keeps its type. A use that wants the other type
// than its value's reads a conversion, made once per value and type.
class FormatGraph {
public:
  FormatGraph(func::FuncOp func, const ChainOpTable &table,
              ArrayRef<Chain> units);

  // Whether unit `unit`, as narrowed, is to be in f32.
  using Narrowed = llvm::function_ref<bool(unsigned unit)>;

  // The units whose narrowing changes the conversions narrowing `unit` adds.
  ArrayRef<unsigned> neighbors(unsigned unit) const { return near[unit]; }

  // The conversions narrowing `unit` adds (negative: removes) when the units
  // `narrowed` says, other than `unit`, are narrowed.
  Conversions conversionChange(unsigned unit, Narrowed narrowed) const;

  // The conversions of the function when the units `narrowed` says are.
  Conversions conversions(Narrowed narrowed) const;

  // Computes the units `narrowed` marks in f32, with the ops that carry their
  // values, and converts where a use wants the other type.
  void materialize(const llvm::BitVector &narrowed);

private:
  enum class Kind { Fixed, Unit, Carrier };
  struct Use {
    OpOperand *operand;
    Kind kind;
    unsigned index;
  };
  struct Node {
    Value value;
    int64_t elements;
    Kind producer;
    unsigned index;
    SmallVector<Use, 2> uses;
  };
  struct Carrier {
    Operation *op;
    const FPCoreDialectInterface *vocabulary;
    SmallVector<unsigned> carried;
    SmallVector<unsigned> data;
    bool narrowable;
    SmallVector<unsigned> upstream;
  };

  bool narrow(unsigned node, Narrowed narrowed,
              llvm::DenseMap<unsigned, bool> &memo) const;
  bool carrierNarrow(unsigned carrier, Narrowed narrowed,
                     llvm::DenseMap<unsigned, bool> &memo) const;
  Conversions nodeConversions(unsigned node, Narrowed narrowed,
                              llvm::DenseMap<unsigned, bool> &memo) const;

  ArrayRef<Chain> units;
  SmallVector<const FPCoreDialectInterface *> unitVocabulary;
  SmallVector<Node> nodes;
  SmallVector<Carrier> carriers;
  llvm::DenseMap<Value, unsigned> nodeOf;
  llvm::DenseMap<Operation *, unsigned> unitOf;
  SmallVector<SmallVector<unsigned>> affected, near;
};

} // namespace mlir::poseidon

#endif // POSEIDON_MLIR_PRECISION_H
