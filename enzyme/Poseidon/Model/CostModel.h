//===- CostModel.h - the measured cost model and cost walks ---------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Prices from the cost-model CSV measured on the target device, and the cost
// walks over IR built on them.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MODEL_COST_MODEL_H
#define POSEIDON_MODEL_COST_MODEL_H

#include "Core/Session.h"
#include "Model/CostTable.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Value.h"
#include "llvm/Support/Error.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

namespace poseidon {

struct ProfileInfo;
struct TrafficRecord;

/// An error at `F` unless the cost model of `S` is present and its native_arch
/// header names this function's target-cpu. The first call resolves the model
/// from S's -poseidon-cost-model, POSEIDON_COST_MODEL or F's target-cpu.
llvm::Error requireCostModel(Session &S, const llvm::Function &F);

/// The row family that prices the math function `Name`.
llvm::StringRef mathRowName(llvm::StringRef Name);

/// The row `Opcode,Type`, in the cost model's units per execution; a model
/// without it is an error at `Loc` in `F`.
llvm::Expected<double> rowCost(CostModelState &CM, const llvm::Function &F,
                               const llvm::DiagnosticLocation &Loc,
                               llvm::StringRef Opcode, llvm::StringRef Type);

/// The row that prices `I`, in the cost model's units per execution; a model
/// without that row is an error at `At`, by default `I`, as is an instruction
/// no row family prices.
llvm::Expected<double> instructionCost(CostModelState &CM,
                                       const llvm::Instruction *I,
                                       const llvm::Instruction *At = nullptr);
/// The same for the operation `I` computed in the scalar format `Type`.
llvm::Expected<double> instructionCostIn(CostModelState &CM,
                                         const llvm::Instruction *I,
                                         llvm::StringRef Type);

/// A conversion between FP64 and FP32, or a two-component expansion of FP32,
/// computed in integer and FP32 arithmetic.
enum class ConversionRow { Narrow, Widen, Split, Join };

/// The price of `Row`; none if the model has no row for it, as one measured
/// where the FP64 unit is no bottleneck need not.
std::optional<double> conversionCost(CostModelState &CM, ConversionRow Row);
/// The name of the function that computes `Row`, which a call of it is priced
/// by.
std::string conversionFunctionName(ConversionRow Row);
/// The conversion `Call` computes, if it calls one of these functions.
std::optional<ConversionRow> conversionRowOf(const llvm::CallInst &Call);
/// The prices of rounding an FP64 value to FP32 and of widening it back, each
/// the cheaper of the two ways; a model without the row of the FP64
/// instruction is an error at `F`.
struct CastPrices {
  double Trunc, Ext;
};
llvm::Expected<CastPrices> castPrices(CostModelState &CM,
                                      const llvm::Function &F);

/// The scalar formats the device of `F` has hardware for, from the CSV header;
/// a model without the "# scalar_types=" header is an error at `F`. The set
/// is owned by `CM`.
llvm::Expected<const std::unordered_set<std::string> *>
scalarTypes(CostModelState &CM, const llvm::Function &F);

/// What the profiled run spent in `F`, in the cost model's units: every
/// operation `profile` (a ProfileMap) records, its execution count times its
/// price. `slotOf` gives an instruction's profile slot, or none for an
/// instruction without one.
llvm::Expected<double> profiledCost(
    CostModelState &CM, const llvm::Function &F,
    const std::map<size_t, ProfileInfo> &profile,
    llvm::function_ref<std::optional<size_t>(const llvm::Instruction *)>
        slotOf);

/// The price of an element a kernel streams from or to an array no cache holds,
/// per scalar type, and the exponent p of the combination of a kernel's
/// arithmetic time A and memory time M as (A^p + M^p)^(1/p), with the largest
/// relative deviation of the measured times it was fitted to.
struct StreamPrices {
  double LoadDouble, StoreDouble, LoadFloat, StoreFloat;
  double PNorm, Band;

  /// The price of one byte of an array accessed `Width` bytes at a time: the
  /// float rows up to 4 bytes, the double rows for wider or mixed (0) widths.
  double perByte(bool Store, uint64_t Width) const;
  /// A kernel's time from its arithmetic and its memory time.
  double combine(double Arith, double Memory) const;
  /// Whether the modelled speedup `Speedup` is a gain no larger than the band.
  bool withinBand(double Speedup) const {
    return Speedup > 1.0 && Speedup <= 1.0 + Band;
  }
};

/// The stream rows as (opcode, type), which a model carries all or none of.
inline constexpr std::pair<llvm::StringLiteral, llvm::StringLiteral>
    kStreamRows[] = {{"stream_load", "double"},   {"stream_store", "double"},
                     {"stream_load", "float"},    {"stream_store", "float"},
                     {"stream_combine", "pnorm"}, {"stream_combine", "band"}};

/// The model's stream rows; none when it has no stream row, an error at `F`
/// naming the first missing one when it has some but not all.
llvm::Expected<std::optional<StreamPrices>>
streamPrices(CostModelState &CM, const llvm::Function &F);

/// What moving the profiled run's traffic `Records` costs, in the cost model's
/// units.
double trafficCost(const StreamPrices &Prices,
                   llvm::ArrayRef<TrafficRecord> Records);

/// `Weight`, when given, is how often an instruction executes per execution of
/// the function it is priced in.
using InstWeight = llvm::function_ref<double(const llvm::Instruction &)>;

/// The cost of the most expensive path through `F`, in the cost model's units
/// per execution of `F`; `F` is a scratch function priced for the instruction
/// `At`, where a missing row is reported.
llvm::Expected<double> compCost(CostModelState &CM, llvm::Function *F,
                                InstWeight Weight, const llvm::Instruction *At);

/// The instructions that compute `roots` from the values `isInput` accepts,
/// depth first from the last root.
llvm::SmallVector<llvm::Instruction *, 32>
backwardCone(llvm::ArrayRef<llvm::Value *> roots,
             llvm::function_ref<bool(llvm::Value *)> isInput);

/// The summed prices of the instructions that compute `outputs` from
/// `inputs`, in the cost model's units per execution. With `opExec`, each
/// priced instruction is weighted by its measured execution count over
/// `normalizer`; an instruction with no count, or no map, weighs 1. A missing
/// row is an error at the instruction.
llvm::Expected<double> compCost(
    CostModelState &CM, llvm::ArrayRef<llvm::Value *> outputs,
    const llvm::SetVector<llvm::Value *> &inputs,
    const llvm::DenseMap<const llvm::Instruction *, uint64_t> *opExec = nullptr,
    uint64_t normalizer = 0);

} // namespace poseidon
#endif // POSEIDON_MODEL_COST_MODEL_H
