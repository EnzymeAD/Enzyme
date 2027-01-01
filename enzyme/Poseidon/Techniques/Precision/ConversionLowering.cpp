//===- ConversionLowering.cpp - conversions off the FP64 unit -------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConversionLowering.h"
#include "Expansion.h"
#include "IntegerConversions.h"
#include "Model/CostModel.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/ValueHandle.h"
#include "llvm/Transforms/Utils/Local.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace poseidon {

namespace {

// A value of the emitted arithmetic, with the operators of the type it has:
// a 32-bit unsigned integer, a float or an i1.
struct IRNumber {
  IRBuilder<> *B = nullptr;
  Value *V = nullptr;

  IRNumber with(Value *Result) const { return {B, Result}; }
  IRNumber constant(uint32_t C) const { return with(B->getInt32(C)); }
  IRNumber constant(float C) const {
    return with(ConstantFP::get(B->getFloatTy(), C));
  }
  bool isFloat() const { return V->getType()->isFloatTy(); }
};

IRNumber operator+(IRNumber L, IRNumber R) {
  return L.with(L.isFloat() ? L.B->CreateFAdd(L.V, R.V)
                            : L.B->CreateAdd(L.V, R.V));
}
IRNumber operator-(IRNumber L, IRNumber R) {
  return L.with(L.B->CreateSub(L.V, R.V));
}
IRNumber operator*(IRNumber L, IRNumber R) {
  return L.with(L.B->CreateFMul(L.V, R.V));
}
IRNumber operator&(IRNumber L, IRNumber R) {
  return L.with(L.B->CreateAnd(L.V, R.V));
}
IRNumber operator|(IRNumber L, IRNumber R) {
  return L.with(L.B->CreateOr(L.V, R.V));
}
IRNumber operator^(IRNumber L, IRNumber R) {
  return L.with(L.B->CreateXor(L.V, R.V));
}
IRNumber operator-(IRNumber L, uint32_t R) { return L - L.constant(R); }
IRNumber operator-(uint32_t L, IRNumber R) { return R.constant(L) - R; }
IRNumber operator&(IRNumber L, uint32_t R) { return L & L.constant(R); }
IRNumber operator|(IRNumber L, uint32_t R) { return L | L.constant(R); }
IRNumber operator+(IRNumber L, float R) { return L + L.constant(R); }
IRNumber operator*(IRNumber L, float R) { return L * L.constant(R); }
IRNumber operator<<(IRNumber L, unsigned N) {
  return L.with(L.B->CreateShl(L.V, N));
}
IRNumber operator>>(IRNumber L, unsigned N) {
  return L.with(L.B->CreateLShr(L.V, N));
}
IRNumber operator==(IRNumber L, uint32_t R) {
  return L.with(L.B->CreateICmpEQ(L.V, L.constant(R).V));
}
IRNumber operator<(IRNumber L, uint32_t R) {
  return L.with(L.B->CreateICmpULT(L.V, L.constant(R).V));
}
IRNumber operator>(IRNumber L, uint32_t R) {
  return L.with(L.B->CreateICmpUGT(L.V, L.constant(R).V));
}
IRNumber operator>=(IRNumber L, uint32_t R) {
  return L.with(L.B->CreateICmpUGE(L.V, L.constant(R).V));
}

// The arithmetic the conversions of IntegerConversions.h are emitted with.
struct IRConversionArith {
  using Word = IRNumber;
  using Float = IRNumber;
  using Bool = IRNumber;

  IRBuilder<> *B;

  IRNumber word(uint32_t V) const { return {B, B->getInt32(V)}; }
  IRNumber asFloat(IRNumber V) const {
    return V.with(B->CreateBitCast(V.V, B->getFloatTy()));
  }
  IRNumber asWord(IRNumber V) const {
    return V.with(B->CreateBitCast(V.V, B->getInt32Ty()));
  }
  IRNumber wordOf(IRNumber V) const {
    return V.with(B->CreateZExt(V.V, B->getInt32Ty()));
  }
  IRNumber select(IRNumber C, IRNumber T, IRNumber F) const {
    return C.with(B->CreateSelect(C.V, T.V, F.V));
  }
  IRNumber fromSigned(IRNumber V) const {
    return V.with(B->CreateSIToFP(V.V, B->getFloatTy()));
  }
  IRNumber nearestSigned(IRNumber V) const {
    Value *Nearest = B->CreateUnaryIntrinsic(Intrinsic::rint, V.V);
    return V.with(B->CreateFPToSI(Nearest, B->getInt32Ty()));
  }
  IRNumber max(IRNumber L, IRNumber R) const {
    return L.with(B->CreateBinaryIntrinsic(Intrinsic::umax, L.V, R.V));
  }
  IRNumber fma(IRNumber X, IRNumber Y, IRNumber Z) const {
    return X.with(
        B->CreateIntrinsic(Intrinsic::fma, {X.V->getType()}, {X.V, Y.V, Z.V}));
  }
  template <typename Double> Double addSigned(Double L, IRNumber R) const {
    Value *Low = B->CreateZExt(L.Low.V, B->getInt64Ty());
    Value *High = B->CreateShl(B->CreateZExt(L.High.V, B->getInt64Ty()), 32);
    Value *Wide = B->CreateOr(High, Low);
    Value *Sum = B->CreateAdd(Wide, B->CreateSExt(R.V, B->getInt64Ty()));
    Value *SumHigh = B->CreateTrunc(B->CreateLShr(Sum, 32), B->getInt32Ty());
    Value *SumLow = B->CreateTrunc(Sum, B->getInt32Ty());
    return {R.with(SumHigh), R.with(SumLow)};
  }
};

using Conversions = IntegerConversions<IRConversionArith>;

} // namespace

static Conversions::Double wordsOf(IRBuilder<> &B, Value *V) {
  Value *Bits = B.CreateBitCast(V, B.getInt64Ty());
  Value *High = B.CreateTrunc(B.CreateLShr(Bits, 32), B.getInt32Ty());
  Value *Low = B.CreateTrunc(Bits, B.getInt32Ty());
  return {{&B, High}, {&B, Low}};
}

static Value *fromWords(IRBuilder<> &B, Conversions::Double V) {
  Value *High = B.CreateShl(B.CreateZExt(V.High.V, B.getInt64Ty()), 32);
  Value *Bits = B.CreateOr(High, B.CreateZExt(V.Low.V, B.getInt64Ty()));
  return B.CreateBitCast(Bits, B.getDoubleTy());
}

// The function computing the conversion of `Row`, for a caller compiled as `F`
// is.
static Function *conversionFunction(Function &F, ConversionRow Row) {
  Module &M = *F.getParent();
  const std::string Name = conversionFunctionName(Row);
  if (Function *Known = M.getFunction(Name))
    return Known;
  LLVMContext &Ctx = M.getContext();
  Type *Float = Type::getFloatTy(Ctx), *Double = Type::getDoubleTy(Ctx);
  Type *Pair = StructType::get(Float, Float);
  FunctionType *Ty = nullptr;
  switch (Row) {
  case ConversionRow::Narrow:
    Ty = FunctionType::get(Float, {Double}, false);
    break;
  case ConversionRow::Widen:
    Ty = FunctionType::get(Double, {Float}, false);
    break;
  case ConversionRow::Split:
    Ty = FunctionType::get(Pair, {Double}, false);
    break;
  case ConversionRow::Join:
    Ty = FunctionType::get(Double, {Float, Float}, false);
    break;
  }
  Function *Fn = Function::Create(Ty, GlobalValue::InternalLinkage, Name, M);
  for (Attribute::AttrKind Kind :
       {Attribute::AlwaysInline, Attribute::NoUnwind, Attribute::WillReturn,
        Attribute::NoSync, Attribute::NoFree, Attribute::NoRecurse,
        Attribute::Speculatable})
    Fn->addFnAttr(Kind);
  Fn->setDoesNotAccessMemory();
  for (StringRef Kind : {"target-cpu", "target-features"})
    if (F.hasFnAttribute(Kind))
      Fn->addFnAttr(F.getFnAttribute(Kind));

  IRBuilder<> B(BasicBlock::Create(Ctx, "entry", Fn));
  const Conversions C(IRConversionArith{&B});
  Value *V = Fn->getArg(0);
  switch (Row) {
  case ConversionRow::Narrow:
    B.CreateRet(C.narrow(wordsOf(B, V)).V);
    break;
  case ConversionRow::Widen:
    B.CreateRet(fromWords(B, C.widen({&B, V})));
    break;
  case ConversionRow::Split: {
    Conversions::Pair P = C.split(wordsOf(B, V));
    Value *High = B.CreateInsertValue(PoisonValue::get(Pair), P.High.V, 0);
    B.CreateRet(B.CreateInsertValue(High, P.Low.V, 1));
    break;
  }
  case ConversionRow::Join:
    B.CreateRet(fromWords(B, C.join({{&B, V}, {&B, Fn->getArg(1)}})));
    break;
  }
  return Fn;
}

// Replaces the uses of the split whose lower component `Lo` computes, if it is
// one, and adds what computed them to `Replaced`.
static void lowerSplit(Function &F, Instruction &Lo,
                       SmallVectorImpl<WeakTrackingVH> &Replaced) {
  Value *V = nullptr;
  Instruction *Rest = nullptr, *Back = nullptr, *Hi = nullptr;
  if (!match(&Lo, m_FPTrunc(m_OneUse(m_Instruction(Rest)))) ||
      !match(Rest, m_FSub(m_Value(V), m_OneUse(m_Instruction(Back)))) ||
      !match(Back, m_FPExt(m_Instruction(Hi))) ||
      !match(Hi, m_FPTrunc(m_Specific(V))) || !Lo.getType()->isFloatTy() ||
      !Hi->getType()->isFloatTy() || !V->getType()->isDoubleTy())
    return;
  IRBuilder<> B(Hi);
  Value *Pair = B.CreateCall(conversionFunction(F, ConversionRow::Split), {V});
  Hi->replaceAllUsesWith(B.CreateExtractValue(Pair, 0));
  Lo.replaceAllUsesWith(B.CreateExtractValue(Pair, 1));
  Replaced.append({&Lo, Hi});
}

void lowerConversions(Function &F, CostModelState &CM) {
  auto price = [&](StringRef Opcode, StringRef Type) {
    return lookupCost(CM, Opcode, Type)
        .value_or(std::numeric_limits<double>::infinity());
  };
  const double Trunc = price("fptrunc_double_to_float", "double");
  const double Ext = price("fpext_float_to_double", "float");
  auto cheaper = [&](ConversionRow Row, double Than) {
    std::optional<double> Cost = conversionCost(CM, Row);
    return Cost && *Cost < Than;
  };
  // Those that take several instructions first, before their parts go.
  SmallVector<WeakTrackingVH, 16> Replaced;
  if (cheaper(ConversionRow::Split, 2 * Trunc + Ext + price("fsub", "double")))
    for (Instruction &I : make_early_inc_range(instructions(F)))
      lowerSplit(F, I, Replaced);
  if (cheaper(ConversionRow::Join, 2 * Ext + price("fadd", "double")))
    for (Instruction &I : make_early_inc_range(instructions(F))) {
      Value *Hi = nullptr, *Lo = nullptr;
      if (!isExpansionJoin(I, Hi, Lo))
        continue;
      IRBuilder<> B(&I);
      I.replaceAllUsesWith(
          B.CreateCall(conversionFunction(F, ConversionRow::Join), {Hi, Lo}));
      Replaced.push_back(&I);
    }
  RecursivelyDeleteTriviallyDeadInstructionsPermissive(Replaced);

  const bool Narrow = cheaper(ConversionRow::Narrow, Trunc);
  const bool Widen = cheaper(ConversionRow::Widen, Ext);
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    const bool Narrows = isa<FPTruncInst>(I) && I.getType()->isFloatTy() &&
                         I.getOperand(0)->getType()->isDoubleTy();
    const bool Widens = isa<FPExtInst>(I) && I.getType()->isDoubleTy() &&
                        I.getOperand(0)->getType()->isFloatTy();
    if (!(Narrow && Narrows) && !(Widen && Widens))
      continue;
    IRBuilder<> B(&I);
    Function *Fn = conversionFunction(F, Narrows ? ConversionRow::Narrow
                                                 : ConversionRow::Widen);
    I.replaceAllUsesWith(B.CreateCall(Fn, {I.getOperand(0)}));
    I.eraseFromParent();
  }
}

bool isConversion(const Instruction &I) {
  if (isa<FPExtInst, FPTruncInst>(I))
    return true;
  auto *Call = dyn_cast<CallInst>(&I);
  return Call && conversionRowOf(*Call);
}

} // namespace poseidon
