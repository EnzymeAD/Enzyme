//===- FormatMap.cpp - formats of the values between changed operations ---===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FormatMap.h"
#include "Core/Unexecuted.h"
#include "Support/Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/BlockFrequencyInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/MathExtras.h"

#include <map>
#include <optional>
#include <utility>

using namespace llvm;

namespace poseidon {

Value *extendedFP32(Value *V) {
  auto *E = dyn_cast<FPExtInst>(V);
  return E && E->getOperand(0)->getType()->isFloatTy() ? E->getOperand(0)
                                                       : nullptr;
}

Constant *constantInFP32(Value *V, std::optional<RoundingMode> Rounding) {
  Type *Float = Type::getFloatTy(V->getContext());
  if (isa<PoisonValue>(V))
    return PoisonValue::get(Float);
  if (isa<UndefValue>(V))
    return UndefValue::get(Float);
  auto *C = dyn_cast<ConstantFP>(V);
  if (!C || !C->getType()->isDoubleTy())
    return nullptr;
  APFloat X = C->getValueAPF();
  bool Loses = false;
  X.convert(APFloat::IEEEsingle(),
            Rounding.value_or(APFloat::rmNearestTiesToEven), &Loses);
  if (Loses && !(Rounding && X.isNormal()))
    return nullptr;
  return ConstantFP::get(V->getContext(), X);
}

namespace {

static bool isDemotion(const User *U) {
  auto *T = dyn_cast<FPTruncInst>(U);
  return T && T->getType()->isFloatTy();
}

static constexpr StringLiteral kOperandConversion = "poseidon.rounds";

// The block a use runs in: for a PHI's, the one the value comes from.
static BasicBlock *blockOf(const Use &U) {
  if (auto *P = dyn_cast<PHINode>(U.getUser()))
    return P->getIncomingBlock(U);
  return cast<Instruction>(U.getUser())->getParent();
}

class FormatMap {
public:
  explicit FormatMap(Function &F)
      : F(F), Never(unexecutedBlocks(F)), Memory(F), DT(F) {}
  bool settle();

private:
  void collect();
  void rewrite();

  // Removes from `Sets` what no conversion to or from FP32 is connected to
  // through their members and, across a comparison, its operands.
  void keepLinked(ArrayRef<SetVector<Instruction *> *> Sets);

  // The PHI or select `V` is, or the memory it is loaded from.
  Instruction *nodeOf(const Value *V) const {
    if (isa<LoadInst>(V))
      return Memory.ArrayOf.lookup(V);
    if (isa<PHINode, SelectInst>(V))
      return const_cast<Instruction *>(cast<Instruction>(V));
    return nullptr;
  }
  // The node or comparison that takes the value of `U`.
  Instruction *takerOf(const Use &U) const {
    auto *I = cast<Instruction>(U.getUser());
    if (isa<StoreInst>(I))
      return U.getOperandNo() == 0 ? Memory.ArrayOf.lookup(I) : nullptr;
    return isa<PHINode, SelectInst, FCmpInst>(I) ? I : nullptr;
  }
  // The values node `N` takes, those from code that never ran apart.
  SmallVector<Value *, 4> taken(Instruction *N, bool Ran = true) const;
  // The values node `N` gives, unless `Ran` also to code that never ran.
  SmallVector<Instruction *, 4> given(Instruction *N, bool Ran = true) const;

  // Constant operand `i` of `C` for the comparison in FP32, null if there is
  // none that keeps the result.
  Constant *comparedConstant(const FCmpInst &C, unsigned i) const;
  // Whether `V` holds an FP32 value.
  bool holdsFP32(Value *V) const {
    return extendedFP32(V) || Exact.contains(nodeOf(V));
  }
  // Whether every reader of `V` in code that ran reads it in FP32, and every
  // other one unless `Aside`.
  bool readInFP32(const Value *V, bool Aside) const {
    return all_of(V->uses(), [&](const Use &U) {
      if (!isa<Instruction>(U.getUser()))
        return false;
      if (isDemotion(U.getUser()) || (Aside && Never.contains(blockOf(U))))
        return true;
      Instruction *Taker = takerOf(U);
      return Taker && (Read.contains(Taker) ||
                       (Compared.contains(Taker) && !InFP64.contains(Taker)));
    });
  }

  // The values and the nodes of `Read` that an operation the changes converted
  // reads in FP32 in code that ran, through nodes of `Read` or itself.
  SmallPtrSet<const Value *, 16> roundedByChanges() const;

  // The uses that read an operand of comparison `C` in FP32 for operations the
  // changes converted or for nodes among `Rounded`, the values they round.
  SmallPtrSet<const Use *, 8>
  readersInFP32(const FCmpInst &C,
                const SmallPtrSetImpl<const Value *> &Rounded) const;
  // Whether comparison `C` can become FP32. Records the uses that cannot.
  bool comparesInFP32(FCmpInst &C,
                      const SmallPtrSetImpl<const Value *> &Rounded);

  // `V` in FP32 for a reader `B` is at.
  Value *inFP32(Value *V, IRBuilder<> &B);

  Function &F;
  // Code the profiling run never executed stays FP64. Where every reader that
  // ran reads a node in FP32, it takes part in FP32.
  const BlockSet Never;
  const LocalArrays Memory;
  const DominatorTree DT;
  // The nodes of FP32 values, those only read in FP32, and the comparisons
  // that become FP32. A set is given up where it is connected to no
  // conversion: code that is FP64 throughout meets the conditions as well.
  SetVector<Instruction *> Exact, Read, Compared;
  // The uses of a comparison of `Compared` that need the FP64 result.
  DenseMap<Instruction *, SmallPtrSet<const Use *, 2>> InFP64;
  DenseMap<Value *, Value *> Changed;
};

} // namespace

void markOperandConversion(Value *V) {
  if (auto *I = dyn_cast<Instruction>(V))
    I->setMetadata(kOperandConversion, MDNode::get(I->getContext(), {}));
}

static bool onlyGuards(const Use &U,
                       const SmallPtrSetImpl<const Use *> &Readers,
                       const DominatorTree &DT,
                       SmallPtrSetImpl<const Use *> &Seen) {
  if (!Seen.insert(&U).second)
    return true;
  auto *I = cast<Instruction>(U.getUser());
  if (I->getType()->isIntegerTy(1) &&
      (isa<PHINode, SelectInst, FreezeInst>(I) || I->isBitwiseLogicOp()))
    return !I->use_empty() && all_of(I->uses(), [&](const Use &Next) {
      return onlyGuards(Next, Readers, DT, Seen);
    });

  if (auto *S = dyn_cast<SelectInst>(I)) {
    if (U.getOperandNo() != 0 || !S->getType()->isFloatingPointTy())
      return false;
    // What the arms are computed from, up to values of other iterations.
    SmallPtrSet<const Use *, 16> Visited;
    SmallVector<const Use *, 8> Work{&S->getOperandUse(1),
                                     &S->getOperandUse(2)};
    while (!Work.empty()) {
      const Use *From = Work.pop_back_val();
      if (!Visited.insert(From).second)
        continue;
      if (Readers.contains(From))
        return true;
      auto *Arm = dyn_cast<Instruction>(From->get());
      if (Arm && !isa<PHINode>(Arm) && !Arm->mayReadOrWriteMemory())
        for (const Use &Operand : Arm->operands())
          Work.push_back(&Operand);
    }
    return false;
  }

  if (!I->isTerminator())
    return false;
  return any_of(successors(I), [&](const BasicBlock *Side) {
    if (count(successors(I), Side) != 1)
      return false;
    const BasicBlockEdge Edge(I->getParent(), Side);
    return any_of(Readers, [&](const Use *Reader) {
      auto *P = dyn_cast<PHINode>(Reader->getUser());
      return (P && P->getParent() == Side &&
              P->getIncomingBlock(*Reader) == I->getParent()) ||
             DT.dominates(Edge, blockOf(*Reader));
    });
  });
}

bool onlyGuards(const Use &U, const SmallPtrSetImpl<const Use *> &Readers,
                const DominatorTree &DT) {
  SmallPtrSet<const Use *, 8> Seen;
  return onlyGuards(U, Readers, DT, Seen);
}

// Whether `GEP` moves by whole slots of eight bytes.
static bool movesBySlots(const GetElementPtrInst &GEP) {
  const DataLayout &DL = GEP.getDataLayout();
  for (auto It = gep_type_begin(GEP), End = gep_type_end(GEP); It != End;
       ++It) {
    auto *Index = dyn_cast<ConstantInt>(It.getOperand());
    if (StructType *T = It.getStructTypeOrNull()) {
      if (!Index ||
          DL.getStructLayout(T)->getElementOffset(Index->getZExtValue()) % 8)
        return false;
      continue;
    }
    const TypeSize Stride = It.getSequentialElementStride(DL);
    if (Stride.isScalable() ||
        (Stride.getFixedValue() % 8 &&
         !(Index &&
           Index->getSExtValue() * (int64_t)Stride.getFixedValue() % 8 == 0)))
      return false;
  }
  return true;
}

LocalArrays::LocalArrays(Function &F) {
  EquivalenceClasses<AllocaInst *> Joined;
  DenseMap<Value *, AllocaInst *> Into;
  SmallPtrSet<AllocaInst *, 4> Other;
  SmallVector<std::pair<Instruction *, AllocaInst *>, 16> Found;
  SmallVector<Instruction *, 4> Choices;
  for (Instruction &I : F.getEntryBlock()) {
    auto *A = dyn_cast<AllocaInst>(&I);
    if (!A)
      continue;
    Joined.insert(A);
    Into[A] = A;
    SmallVector<Value *, 8> Work{A};
    while (!Work.empty()) {
      Value *P = Work.pop_back_val();
      for (User *U : P->users()) {
        auto *GEP = dyn_cast<GetElementPtrInst>(U);
        if (isa<PHINode, SelectInst, AddrSpaceCastInst>(U) ||
            (GEP && movesBySlots(*GEP))) {
          auto [It, New] = Into.try_emplace(U, A);
          Joined.unionSets(It->second, A);
          if (New) {
            Work.push_back(U);
            if (isa<PHINode, SelectInst>(U))
              Choices.push_back(cast<Instruction>(U));
          }
          continue;
        }
        if (auto *L = dyn_cast<LoadInst>(U);
            L && L->isSimple() && L->getType()->isDoubleTy()) {
          Found.push_back({L, A});
          continue;
        }
        if (auto *S = dyn_cast<StoreInst>(U);
            S && S->isSimple() &&
            S->getValueOperand()->getType()->isDoubleTy()) {
          Found.push_back({S, A});
          continue;
        }
        auto *Set = dyn_cast<MemSetInst>(U);
        if (isa<LifetimeIntrinsic>(U) ||
            (Set && !Set->isVolatile() &&
             PatternMatch::match(Set->getValue(), PatternMatch::m_Zero())))
          continue;
        Other.insert(A);
      }
    }
  }
  for (Instruction *C : Choices)
    for (Value *P :
         isa<SelectInst>(C) ? drop_begin(C->operands()) : C->operands())
      if (!Into.contains(P) && !isa<UndefValue>(P))
        Other.insert(Into[C]);
  SmallPtrSet<AllocaInst *, 4> Given;
  for (AllocaInst *A : Other)
    Given.insert(Joined.getLeaderValue(A));
  for (auto [I, A] : Found) {
    AllocaInst *Leader = Joined.getLeaderValue(A);
    if (Given.contains(Leader))
      continue;
    ArrayOf[I] = Leader;
    if (auto *L = dyn_cast<LoadInst>(I))
      Accesses[Leader].Loads.push_back(L);
    else
      Accesses[Leader].Stores.push_back(cast<StoreInst>(I));
  }
}

SmallVector<Value *, 4> FormatMap::taken(Instruction *N, bool Ran) const {
  SmallVector<Value *, 4> Values;
  if (auto *P = dyn_cast<PHINode>(N)) {
    for (const Use &U : P->incoming_values())
      if (Never.contains(P->getIncomingBlock(U)) != Ran)
        Values.push_back(U);
  } else if (auto *S = dyn_cast<SelectInst>(N)) {
    if (Ran)
      Values = {S->getTrueValue(), S->getFalseValue()};
  } else {
    for (StoreInst *S : Memory.Accesses.find(N)->second.Stores)
      if (Never.contains(S->getParent()) != Ran)
        Values.push_back(S->getValueOperand());
  }
  return Values;
}

SmallVector<Instruction *, 4> FormatMap::given(Instruction *N, bool Ran) const {
  if (isa<PHINode, SelectInst>(N))
    return {N};
  SmallVector<Instruction *, 4> Loads;
  for (LoadInst *L : Memory.Accesses.find(N)->second.Loads)
    if (!Ran || !Never.contains(L->getParent()))
      Loads.push_back(L);
  return Loads;
}

Constant *FormatMap::comparedConstant(const FCmpInst &C, unsigned i) const {
  Value *V = C.getOperand(i);
  if (Constant *Same = constantInFP32(V))
    return Same;
  if (!holdsFP32(C.getOperand(1 - i)))
    return constantInFP32(V, APFloat::rmNearestTiesToEven);
  // No FP32 value lies between a constant and either of its neighbors.
  switch (CmpInst::getUnorderedPredicate(i == 1 ? C.getPredicate()
                                                : C.getSwappedPredicate())) {
  case CmpInst::FCMP_UGT:
  case CmpInst::FCMP_ULE:
    return constantInFP32(V, APFloat::rmTowardNegative);
  case CmpInst::FCMP_UGE:
  case CmpInst::FCMP_ULT:
    return constantInFP32(V, APFloat::rmTowardPositive);
  default:
    return nullptr;
  }
}

SmallPtrSet<const Value *, 16> FormatMap::roundedByChanges() const {
  SmallPtrSet<const Value *, 16> Rounded;
  SmallVector<const Value *, 16> Work;
  auto add = [&](const Value *V) {
    if (Instruction *N = nodeOf(V))
      V = N;
    if (Rounded.insert(V).second)
      Work.push_back(V);
  };
  for (const Instruction &I : instructions(F))
    if (isDemotion(&I) && I.hasMetadata(kOperandConversion) &&
        !Never.contains(I.getParent()))
      add(I.getOperand(0));
  while (!Work.empty()) {
    auto *N = dyn_cast<Instruction>(const_cast<Value *>(Work.pop_back_val()));
    if (N && Read.contains(N))
      for (const Value *V : taken(N))
        add(V);
  }
  return Rounded;
}

SmallPtrSet<const Use *, 8>
FormatMap::readersInFP32(const FCmpInst &C,
                         const SmallPtrSetImpl<const Value *> &Rounded) const {
  SmallPtrSet<const Use *, 8> Readers;
  for (const Value *Op : C.operands()) {
    if (isa<Constant>(Op))
      continue;
    SmallVector<const Value *, 4> Carriers{Op};
    if (Instruction *N = nodeOf(Op))
      append_range(Carriers, given(N));
    for (const Value *V : Carriers)
      for (const Use &U : V->uses()) {
        auto *I = cast<Instruction>(U.getUser());
        if (isDemotion(I) && I->hasMetadata(kOperandConversion))
          for (const Use &Converted : I->uses())
            Readers.insert(&Converted);
        else if (Instruction *N = takerOf(U);
                 N && Read.contains(N) && Rounded.contains(N))
          Readers.insert(&U);
      }
  }
  return Readers;
}

bool FormatMap::comparesInFP32(FCmpInst &C,
                               const SmallPtrSetImpl<const Value *> &Rounded) {
  if (!all_of(C.operands(), [&](const Use &U) {
        return !isa<Constant>(U) ||
               comparedConstant(C, U.getOperandNo()) != nullptr;
      }))
    return false;
  if (all_of(C.operands(),
             [&](Value *V) { return isa<Constant>(V) || holdsFP32(V); }))
    return true;

  const SmallPtrSet<const Use *, 8> Readers = readersInFP32(C, Rounded);
  SmallPtrSet<const Use *, 2> Others;
  for (const Use &U : C.uses())
    if (!onlyGuards(U, Readers, DT))
      Others.insert(&U);
  if (Others.size() == C.getNumUses())
    return false;
  if (!Others.empty())
    InFP64[&C] = std::move(Others);
  const bool WithZero = any_of(C.operands(), [](Value *V) {
    return PatternMatch::match(V, PatternMatch::m_AnyZeroFP());
  });
  return all_of(C.operands(), [&](Value *V) {
    if (isa<Constant>(V) || holdsFP32(V))
      return true;
    const Value *Node = nodeOf(V);
    return Rounded.contains(Node ? Node : V) &&
           (WithZero || readInFP32(V, /*Aside=*/true));
  });
}

void FormatMap::collect() {
  for (Instruction &I : instructions(F)) {
    if (Never.contains(I.getParent()))
      continue;
    if (isa<PHINode, SelectInst>(I) && I.getType()->isDoubleTy())
      Exact.insert(&I);
    if (isa<FCmpInst>(I) && I.getOperand(0)->getType()->isDoubleTy())
      Compared.insert(&I);
  }
  for (auto &[Array, _] : Memory.Accesses)
    Exact.insert(Array);
  // A constant from code that never ran must still be one of FP32's, and a
  // value its block ends by computing leaves no place to convert it.
  Exact.remove_if([&](Instruction *N) {
    auto *P = dyn_cast<PHINode>(N);
    return any_of(taken(N, /*Ran=*/false),
                  [](Value *V) {
                    return isa<ConstantFP>(V) &&
                           !constantInFP32(V, APFloat::rmNearestTiesToEven);
                  }) ||
           (P && any_of(zip(P->incoming_values(), P->blocks()), [](auto In) {
              return std::get<0>(In).get() == std::get<1>(In)->getTerminator();
            }));
  });
  const SetVector<Instruction *> Nodes = Exact;
  // The conditions refer to the sets themselves: the largest sets that meet
  // them, by removing what does not.
  auto shrink = [](SetVector<Instruction *> &Set, auto Keeps) {
    return Set.remove_if([&](Instruction *I) { return !Keeps(I); });
  };
  auto isExact = [&](Value *V) { return constantInFP32(V) || holdsFP32(V); };
  while (
      shrink(Exact, [&](Instruction *N) { return all_of(taken(N), isExact); }))
    ;
  // The nodes of FP32 values as far as code that ran gives them.
  const SetVector<Instruction *> Usual = Exact;
  while (shrink(Exact, [&](Instruction *N) {
    return all_of(taken(N, /*Ran=*/false), isExact) &&
           all_of(taken(N), isExact);
  }))
    ;
  keepLinked({&Exact});
  Read = Nodes;
  Read.remove_if([&](Instruction *N) { return Exact.contains(N); });
  bool Shrunk = true;
  while (Shrunk) {
    Shrunk = shrink(Read, [&](Instruction *N) {
      const bool Aside = Usual.contains(N);
      return all_of(given(N, Aside),
                    [&](Instruction *V) { return readInFP32(V, Aside); });
    });
    const SmallPtrSet<const Value *, 16> Rounded = roundedByChanges();
    const unsigned Kept = InFP64.size();
    Shrunk |= shrink(Compared, [&](Instruction *C) {
      return comparesInFP32(*cast<FCmpInst>(C), Rounded);
    });
    Shrunk |= InFP64.size() != Kept;
  }
  keepLinked({&Read, &Compared});
}

void FormatMap::keepLinked(ArrayRef<SetVector<Instruction *> *> Sets) {
  auto member = [&](Instruction *I) {
    return I && any_of(Sets, [&](auto *Set) { return Set->contains(I); });
  };
  auto operands = [&](Instruction *I) {
    return isa<FCmpInst>(I) ? SmallVector<Value *, 4>(I->operands()) : taken(I);
  };
  SmallPtrSet<Value *, 16> Linked;
  SmallVector<Value *, 16> Work;
  auto link = [&](Value *V) {
    if (Linked.insert(V).second)
      Work.push_back(V);
  };
  // The values that carry a node or a compared value to its readers.
  auto carriers = [&](Value *V) -> SmallVector<Instruction *, 4> {
    auto *I = dyn_cast<Instruction>(V);
    if (!I || isa<FCmpInst>(I))
      return {};
    return member(I) ? given(I) : SmallVector<Instruction *, 4>{I};
  };
  for (SetVector<Instruction *> *Set : Sets)
    for (Instruction *I : *Set)
      if (any_of(
              carriers(I),
              [](Instruction *V) { return any_of(V->users(), isDemotion); }) ||
          any_of(operands(I), [&](Value *V) {
            return extendedFP32(V) || (isa<FCmpInst>(I) && !isa<Constant>(V) &&
                                       any_of(V->users(), isDemotion));
          }))
        link(I);
  while (!Work.empty()) {
    Value *V = Work.pop_back_val();
    auto linkTakers = [&](Value *Carrier) {
      for (const Use &U : Carrier->uses())
        if (Instruction *Taker = takerOf(U); member(Taker))
          link(Taker);
    };
    if (isa<Argument>(V))
      linkTakers(V);
    for (Instruction *Carrier : carriers(V))
      linkTakers(Carrier);
    if (auto *I = dyn_cast<Instruction>(V); member(I))
      for (Value *Op : operands(I)) {
        if (Instruction *N = nodeOf(Op); member(N))
          link(N);
        else if (isa<FCmpInst>(I) && !isa<Constant>(Op))
          link(Op);
        else if (!isa<Constant>(Op))
          for (User *U : Op->users())
            if (auto *C = dyn_cast<FCmpInst>(U); member(C))
              link(C);
      }
  }
  for (SetVector<Instruction *> *Set : Sets)
    Set->remove_if([&](Instruction *I) { return !Linked.contains(I); });
}

Value *FormatMap::inFP32(Value *V, IRBuilder<> &B) {
  if (Value *New = Changed.lookup(V))
    return New;
  if (Constant *C = constantInFP32(V, APFloat::rmNearestTiesToEven))
    return C;
  if (Value *Source = extendedFP32(V))
    return Source;
  return B.CreateFPTrunc(V, B.getFloatTy(), "poseidon.fpcast");
}

void FormatMap::rewrite() {
  auto changes = [&](Instruction *N) {
    return N && (Exact.contains(N) || Read.contains(N));
  };
  // The values in FP64 that nodes give, and the stores into memory.
  SmallVector<Instruction *, 16> Values;
  SmallVector<StoreInst *, 8> Stores;
  for (BasicBlock *BB : ReversePostOrderTraversal<Function *>(&F))
    for (Instruction &I : *BB) {
      if (changes(nodeOf(&I)))
        Values.push_back(&I);
      if (auto *S = dyn_cast<StoreInst>(&I);
          S && changes(Memory.ArrayOf.lookup(S)))
        Stores.push_back(S);
    }
  Type *Float = Type::getFloatTy(F.getContext());
  for (Instruction *V : Values) {
    if (auto *P = dyn_cast<PHINode>(V))
      Changed[P] = PHINode::Create(Float, P->getNumIncomingValues(),
                                   P->getName() + ".f32", P->getIterator());
    // A slot keeps its eight bytes and holds the FP32 value in the first four.
    if (auto *L = dyn_cast<LoadInst>(V)) {
      LoadInst *New = IRBuilder<>(L).CreateAlignedLoad(
          Float, L->getPointerOperand(), L->getAlign(), L->getName() + ".f32");
      New->setAAMetadata(L->getAAMetadata());
      Changed[L] = New;
    }
  }
  // A select reads PHIs, loads and what precedes it.
  for (Instruction *V : Values)
    if (auto *S = dyn_cast<SelectInst>(V)) {
      IRBuilder<> B(S);
      B.setFastMathFlags(S->getFastMathFlags());
      Value *T = inFP32(S->getTrueValue(), B);
      Value *E = inFP32(S->getFalseValue(), B);
      Changed[S] =
          B.CreateSelect(S->getCondition(), T, E, S->getName() + ".f32", S);
    }
  for (Instruction *V : Values)
    if (auto *P = dyn_cast<PHINode>(V)) {
      auto *New = cast<PHINode>(Changed[P]);
      // A predecessor with several edges gives one value on all of them.
      SmallDenseMap<BasicBlock *, Value *, 4> From;
      for (auto [In, BB] : zip(P->incoming_values(), P->blocks())) {
        Value *&NewIn = From[BB];
        if (!NewIn) {
          IRBuilder<> B(BB->getTerminator());
          NewIn = inFP32(In, B);
        }
        New->addIncoming(NewIn, BB);
      }
    }
  for (StoreInst *S : Stores) {
    IRBuilder<> B(S);
    B.CreateAlignedStore(inFP32(S->getValueOperand(), B),
                         S->getPointerOperand(), S->getAlign())
        ->setAAMetadata(S->getAAMetadata());
    S->eraseFromParent();
  }
  for (Instruction *C : Compared) {
    IRBuilder<> B(C);
    B.setFastMathFlags(C->getFastMathFlags());
    auto *Cmp = cast<FCmpInst>(C);
    auto operand = [&](unsigned i) -> Value * {
      Value *V = Cmp->getOperand(i);
      return isa<Constant>(V) ? comparedConstant(*Cmp, i) : inFP32(V, B);
    };
    Value *L = operand(0), *R = operand(1);
    Value *New = B.CreateFCmp(Cmp->getPredicate(), L, R);
    auto Kept = InFP64.find(C);
    if (Kept != InFP64.end()) {
      C->replaceUsesWithIf(
          New, [&](const Use &U) { return !Kept->second.contains(&U); });
      continue;
    }
    New->takeName(C);
    C->replaceAllUsesWith(New);
    C->eraseFromParent();
  }
  for (Instruction *V : Values) {
    Value *New = Changed[V];
    SmallDenseMap<BasicBlock *, Value *, 4> AtEnd;
    for (Use &U : make_early_inc_range(V->uses())) {
      if (isDemotion(U.getUser())) {
        U.getUser()->replaceAllUsesWith(New);
        cast<Instruction>(U.getUser())->eraseFromParent();
        continue;
      }
      if (changes(nodeOf(U.getUser())))
        continue;
      // Code that never ran extends the value itself.
      BasicBlock *BB = blockOf(U);
      if (!Never.contains(BB))
        continue;
      if (!isa<PHINode>(U.getUser())) {
        IRBuilder<> B(cast<Instruction>(U.getUser()));
        U.set(B.CreateFPExt(New, V->getType()));
        continue;
      }
      Value *&Wide = AtEnd[BB];
      if (!Wide)
        Wide = IRBuilder<>(BB->getTerminator()).CreateFPExt(New, V->getType());
      U.set(Wide);
    }
    if (Exact.contains(nodeOf(V)) && !V->use_empty()) {
      IRBuilder<> B =
          builderAt(V->getParent(), isa<PHINode>(V)
                                        ? V->getParent()->getFirstInsertionPt()
                                        : std::next(V->getIterator()));
      V->replaceAllUsesWith(B.CreateFPExt(New, V->getType()));
    }
  }
  for (Instruction *V : Values)
    V->replaceAllUsesWith(PoisonValue::get(V->getType()));
  for (Instruction *V : Values)
    V->eraseFromParent();
}

bool FormatMap::settle() {
  collect();
  if (Exact.empty() && Read.empty() && Compared.empty())
    return false;
  rewrite();
  return true;
}

// Converts a value that several arms of a branch convert to FP32 once, where
// the arms part, if the arms together run no less often: threads that take
// different arms would each wait for the conversions of all of them.
static bool shareConversions(Function &F, PassBuilder &PB) {
  MapVector<Value *, SmallVector<FPTruncInst *, 4>> Of;
  for (Instruction &I : instructions(F))
    if (auto *T = dyn_cast<FPTruncInst>(&I);
        T && T->getType()->isFloatTy() && T->getSrcTy()->isDoubleTy() &&
        isa<Instruction, Argument>(T->getOperand(0)))
      Of[T->getOperand(0)].push_back(T);
  Of.remove_if([](const auto &KV) { return KV.second.size() < 2; });
  if (Of.empty())
    return false;

  FunctionAnalysisManager FAM;
  PB.registerFunctionAnalyses(FAM);
  const DominatorTree &DT = FAM.getResult<DominatorTreeAnalysis>(F);
  const BlockFrequencyInfo &BFI = FAM.getResult<BlockFrequencyAnalysis>(F);
  bool Changed = false;
  for (auto &[V, All] : Of) {
    SmallSetVector<BasicBlock *, 4> At;
    for (FPTruncInst *T : All)
      if (none_of(All, [&](FPTruncInst *Other) {
            return Other->getParent() != T->getParent() &&
                   DT.dominates(Other->getParent(), T->getParent());
          }))
        At.insert(T->getParent());
    if (At.size() < 2)
      continue;
    BasicBlock *Meet = At.front();
    uint64_t Runs = 0;
    for (BasicBlock *BB : At) {
      Meet = DT.findNearestCommonDominator(Meet, BB);
      Runs = SaturatingAdd(Runs, BFI.getBlockFreq(BB).getFrequency());
    }
    // Rounding makes the arms' frequencies sum to slightly less.
    const uint64_t Once = BFI.getBlockFreq(Meet).getFrequency();
    if (Once > Runs && Once - Runs > At.size())
      continue;
    FastMathFlags Flags = All.front()->getFastMathFlags();
    for (FPTruncInst *T : All)
      Flags &= T->getFastMathFlags();
    IRBuilder<> B(Meet->getTerminator());
    B.setFastMathFlags(Flags);
    Value *Shared = B.CreateFPTrunc(V, B.getFloatTy(), "poseidon.fpcast");
    for (FPTruncInst *T : All) {
      T->replaceAllUsesWith(Shared);
      T->eraseFromParent();
    }
    Changed = true;
  }
  return Changed;
}

bool settleFormats(Function &F, PassBuilder &PB) {
  const bool Settled = FormatMap(F).settle();
  for (Instruction &I : instructions(F))
    I.setMetadata(kOperandConversion, nullptr);
  return shareConversions(F, PB) || Settled;
}

} // namespace poseidon
