//===- SiteFormats.cpp - the cheapest formats of a whole site -------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SiteFormats.h"
#include "Core/Session.h"
#include "Core/Technique.h"
#include "FormatMap.h"
#include "Model/CostModel.h"
#include "RelativeError.h"
#include "Support/Utils.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>

using namespace llvm;

namespace poseidon {

namespace {

// A minimum cut by Dinic's algorithm.
class MinCut {
public:
  static constexpr int64_t kNever = int64_t(1) << 50;

  int node() {
    Out.emplace_back();
    return Out.size() - 1;
  }
  // `Capacity` is paid when `A` is on the source's side and `B` is not.
  void edge(int A, int B, int64_t Capacity) {
    if (Capacity <= 0)
      return;
    Out[A].push_back(Edges.size());
    Edges.push_back({B, Capacity});
    Out[B].push_back(Edges.size());
    Edges.push_back({A, 0});
  }
  // The nodes on the source's side of the minimum cut nearest to it.
  std::vector<bool> sourceSide(int Source, int Sink) {
    while (levels(Source)[Sink] >= 0) {
      Next.assign(Out.size(), 0);
      while (push(Source, Sink, std::numeric_limits<int64_t>::max()))
        ;
    }
    std::vector<bool> Side(Out.size());
    for (auto [N, L] : enumerate(Level))
      Side[N] = L >= 0;
    return Side;
  }

private:
  struct Edge {
    int To;
    int64_t Left;
  };

  const std::vector<int> &levels(int Source) {
    Level.assign(Out.size(), -1);
    Level[Source] = 0;
    std::queue<int> Work;
    Work.push(Source);
    for (; !Work.empty(); Work.pop())
      for (int E : Out[Work.front()])
        if (Edges[E].Left > 0 && Level[Edges[E].To] < 0) {
          Level[Edges[E].To] = Level[Work.front()] + 1;
          Work.push(Edges[E].To);
        }
    return Level;
  }

  int64_t push(int From, int Sink, int64_t Most) {
    if (From == Sink)
      return Most;
    for (size_t &I = Next[From]; I < Out[From].size(); ++I) {
      Edge &E = Edges[Out[From][I]];
      if (E.Left <= 0 || Level[E.To] != Level[From] + 1)
        continue;
      if (int64_t Pushed = push(E.To, Sink, std::min(Most, E.Left))) {
        E.Left -= Pushed;
        Edges[Out[From][I] ^ 1].Left += Pushed;
        return Pushed;
      }
    }
    return 0;
  }

  std::vector<SmallVector<int, 6>> Out;
  std::vector<Edge> Edges;
  std::vector<int> Level;
  std::vector<size_t> Next;
};

} // namespace

Expected<SiteFormats>
SiteFormats::of(Session &S, SiteState &Site,
                function_ref<double(const BasicBlock *)> RunsOf) {
  constexpr double Inf = std::numeric_limits<double>::infinity();
  CostModelState &CM = S.get<CostModelState>();
  Function &F = *Site.F;
  Expected<double> Trunc =
      rowCost(CM, F, F.getSubprogram(), "fptrunc_double_to_float", "double");
  if (!Trunc)
    return Trunc.takeError();
  Expected<double> Ext =
      rowCost(CM, F, F.getSubprogram(), "fpext_float_to_double", "float");
  if (!Ext)
    return Ext.takeError();

  RelativeCostParts Parts;
  ReadErrors Reads(Site, Parts);
  // The error of rounding the result of `N` to FP32.
  auto resultError = [&](FPLLValue *N) {
    auto *I = cast<Instruction>(N->value);
    return Reads.repeats(I, N, I, NumberFormat::FP32) *
           roundingCost(NumberFormat::FP32, *N);
  };

  SiteFormats G;
  DenseMap<const Value *, int> ItemOf;
  auto add = [&](const Value *V, Item I) {
    ItemOf[V] = G.Items.size();
    G.Items.push_back(I);
  };
  for (const Subgraph &SG : Site.subgraphs)
    for (Instruction *I : SG.operations) {
      auto *N = cast<FPLLValue>(Site.valueToNodeMap.lookup(I));
      if (!I->getType()->isDoubleTy() || std::isnan(N->sqSens))
        continue;
      Expected<double> Wide = instructionCost(CM, I);
      if (!Wide)
        return Wide.takeError();
      const double Runs = N->executions;
      Item Op{N, *Wide * Runs, 0.0, resultError(N)};
      Op.Fixed = overflowsIn(NumberFormat::FP32, *N);
      if (Expected<double> Narrow = instructionCostIn(CM, I, "float"))
        Op.Narrow = *Narrow * Runs;
      else {
        consumeError(Narrow.takeError());
        Op.Fixed = true;
      }
      add(I, Op);
    }
  const LocalArrays Arrays(F);
  for (const auto &[Array, _] : Arrays.Accesses)
    add(Array, {});
  for (Instruction &I : instructions(F)) {
    const double Runs = RunsOf(I.getParent());
    if (Runs == 0.0)
      continue;
    if (isa<PHINode, SelectInst>(I) && I.getType()->isDoubleTy())
      add(&I, {});
    if (isa<FCmpInst>(I) && I.getOperand(0)->getType()->isDoubleTy()) {
      Expected<double> Wide = instructionCost(CM, &I);
      if (!Wide)
        return Wide.takeError();
      Expected<double> Narrow = instructionCostIn(CM, &I, "float");
      if (!Narrow)
        return Narrow.takeError();
      add(&I, {nullptr, *Wide * Runs, *Narrow * Runs});
    }
  }

  // The item a use puts its value in, kFP64 for one that needs it in FP64.
  auto takerOf = [&](const Use &U) {
    const auto *I = cast<Instruction>(U.getUser());
    if (isa<StoreInst>(I)) {
      const Instruction *Array =
          U.getOperandNo() == 0 ? Arrays.ArrayOf.lookup(I) : nullptr;
      return Array ? ItemOf.lookup_or(Array, kFP64) : kFP64;
    }
    return ItemOf.lookup_or(I, kFP64);
  };
  auto blockOf = [](const Use &U) {
    if (auto *P = dyn_cast<PHINode>(U.getUser()))
      return P->getIncomingBlock(U);
    return cast<Instruction>(U.getUser())->getParent();
  };

  auto momentOf = [&](const Use &U) {
    auto *I = cast<Instruction>(U.getUser());
    return Reads.of(I, Site.valueToNodeMap.lookup(I), U.getOperandNo());
  };
  // The error of reading operand `U` of an operation in FP32 when its value,
  // of the profiled node `Src` if any, is in FP64.
  auto readError = [&](const Use &U, const FPNode *Src) {
    auto *I = cast<Instruction>(U.getUser());
    auto *N = cast<FPLLValue>(Site.valueToNodeMap.lookup(I));
    const OperandMoment Read = momentOf(U);
    if (!Read.moment)
      return Inf;
    return Reads.repeats(I, N, U, NumberFormat::FP32) *
           (Src ? roundingCost(NumberFormat::FP32, *Src, *Read.moment,
                               Read.sqGrad, Read.subnormal)
                : relativeRoundingMoment(NumberFormat::FP32, *N) *
                      *Read.moment);
  };

  // The PHIs, selects and local arrays that give a divisor which can vanish.
  SetVector<const Value *> Divisors;
  auto nodeOf = [&](const Value *V) -> const Value * {
    if (!V->getType()->isDoubleTy())
      return nullptr;
    if (const Instruction *Array = Arrays.ArrayOf.lookup(V))
      V = Array;
    const int Node = ItemOf.lookup_or(V, kFP64);
    return Node != kFP64 && !G.Items[Node].Op ? V : nullptr;
  };
  auto gives = [&](const Value *V) {
    if (const Value *Node = nodeOf(V))
      Divisors.insert(Node);
  };
  for (const Item &Op : G.Items)
    if (Op.Op)
      if (auto *D = dyn_cast<BinaryOperator>(Op.Op->value);
          D && canVanish(*D, 1, NumberFormat::FP32,
                         Site.valueToNodeMap.lookup(D->getOperand(1))))
        gives(D->getOperand(1));
  for (size_t K = 0; K < Divisors.size(); ++K) {
    if (auto *A = dyn_cast<AllocaInst>(Divisors[K]))
      for (const StoreInst *Store :
           Arrays.Accesses.find(const_cast<AllocaInst *>(A))->second.Stores)
        gives(Store->getValueOperand());
    else
      for (const Value *V : cast<User>(Divisors[K])->operands())
        gives(V);
  }
  // Whether the item of `U`, `To`, cannot take the value of node `Src` in FP32
  // from FP64.
  auto keepsFormat = [&](const Use &U, int To, const FPNode *Src) {
    if (Src && overflowsIn(NumberFormat::FP32, *Src))
      return true;
    const auto *I = cast<Instruction>(U.getUser());
    if (G.Items[To].Op)
      return canVanish(*I, U.getOperandNo(), NumberFormat::FP32, Src);
    const Instruction *Array = Arrays.ArrayOf.lookup(I);
    return Divisors.contains(Array ? Array : I);
  };

  auto addFlow = [&](Value *V, double Runs) {
    Flow L;
    const Instruction *Array = Arrays.ArrayOf.lookup(V);
    L.From = ItemOf.lookup_or(Array ? Array : V, kFP64);
    FPNode *Src = Site.valueToNodeMap.lookup(V);
    const bool Profiled =
        Src && isa<Instruction>(V) && !std::isnan(Src->sqSens);
    // The value's own record bounds its rounding if operations read it in every
    // use, and all in FP32.
    const bool OnlyRead = all_of(V->uses(), [&](const Use &U) {
      const int To = takerOf(U);
      return To != kFP64 && G.Items[To].Op;
    });
    double Most = 0.0;
    for (const Use &U : V->uses()) {
      if (!isa<Instruction>(U.getUser()))
        continue;
      const double At = RunsOf(blockOf(U));
      if (At == 0.0)
        continue;
      Most = std::max(Most, At);
      const int To = takerOf(U);
      double Error = 0.0;
      if (To != kFP64 && keepsFormat(U, To, Src))
        Error = Inf;
      else if (To != kFP64 && G.Items[To].Op)
        Error = !Profiled                        ? readError(U, Src)
                : OnlyRead || momentOf(U).moment ? 0.0
                                                 : Inf;
      auto *It = find(L.To, To);
      if (It == L.To.end()) {
        L.To.push_back(To);
        L.ReadErrors.push_back(Error);
      } else {
        L.ReadErrors[It - L.To.begin()] += Error;
      }
    }
    if (L.To.empty() ||
        (L.From == kFP64 && all_equal(L.To) && L.To.front() == kFP64))
      return;
    L.Trunc = *Trunc * std::min(Runs, Most);
    L.Ext = *Ext * std::min(Runs, Most);
    if (Profiled)
      L.Error = resultError(cast<FPLLValue>(Src));
    G.Flows.push_back(std::move(L));
  };
  for (Argument &A : F.args())
    if (A.getType()->isDoubleTy())
      addFlow(&A, RunsOf(&F.getEntryBlock()));
  for (Instruction &I : instructions(F)) {
    // A value extended from FP32 is there in both formats.
    auto *E = dyn_cast<FPExtInst>(&I);
    if (I.getType()->isDoubleTy() &&
        !(E && E->getOperand(0)->getType()->isFloatTy()))
      if (const double Runs = RunsOf(I.getParent()))
        addFlow(&I, Runs);
  }

  // A literal FP32 does not hold rounds at the operation that reads it.
  for (Item &Op : G.Items)
    if (Op.Op)
      for (const Use &U : cast<Instruction>(Op.Op->value)->operands())
        if (auto *C = dyn_cast<ConstantFP>(U);
            C && !holdsLiteral(NumberFormat::FP32, *C))
          Op.Error += readError(U, nullptr);
  for (Item &Op : G.Items)
    Op.Fixed |= !std::isfinite(Op.Error);
  return G;
}

SiteFormats::Assignment SiteFormats::cheapest(double ErrorPrice) const {
  double Total = 0.0;
  for (const Item &I : Items)
    Total += I.Wide + I.Narrow;
  for (const Flow &L : Flows)
    Total += L.Trunc + L.Ext;
  const double Unit = Total > 0.0 ? Total / double(int64_t(1) << 40) : 1.0;
  auto priced = [&](double Cost, double Error) {
    const double C = Cost + (Error > 0.0 ? ErrorPrice * Error : 0.0);
    return C / Unit < double(MinCut::kNever) ? std::llround(C / Unit)
                                             : MinCut::kNever;
  };

  // FP64 is the source's side.
  MinCut Cut;
  const int Wide = Cut.node(), Narrow = Cut.node();
  std::vector<int> At;
  for (const Item &I : Items) {
    At.push_back(Cut.node());
    Cut.edge(At.back(), Narrow, priced(I.Wide, 0.0));
    Cut.edge(Wide, At.back(),
             I.Fixed ? MinCut::kNever : priced(I.Narrow, I.Error));
  }
  auto nodeOf = [&](int Item) { return Item == kFP64 ? Wide : At[Item]; };
  for (const Flow &L : Flows) {
    // One conversion serves every reader of the other format.
    const int Truncated = Cut.node(), Extended = Cut.node();
    Cut.edge(nodeOf(L.From), Truncated, priced(L.Trunc, L.Error));
    Cut.edge(Extended, nodeOf(L.From), priced(L.Ext, 0.0));
    for (auto [To, Error] : zip(L.To, L.ReadErrors)) {
      Cut.edge(nodeOf(To), Extended, MinCut::kNever);
      if (To == kFP64)
        continue;
      Cut.edge(Truncated, At[To], MinCut::kNever);
      Cut.edge(nodeOf(L.From), At[To], priced(0.0, Error));
    }
  }
  const std::vector<bool> InFP64 = Cut.sourceSide(Wide, Narrow);

  Assignment A;
  auto narrow = [&](int Item) { return Item != kFP64 && !InFP64[At[Item]]; };
  for (auto [K, I] : enumerate(Items)) {
    A.Cost += narrow(K) ? I.Narrow : I.Wide;
    if (!narrow(K))
      continue;
    A.Error += I.Error;
    if (I.Op)
      A.Narrow.insert(I.Op);
  }
  for (const Flow &L : Flows) {
    const bool From = narrow(L.From);
    if (all_of(L.To, [&](int To) { return narrow(To) == From; }))
      continue;
    A.Cost += From ? L.Ext : L.Trunc;
    if (From)
      continue;
    A.Error += L.Error;
    for (auto [To, Error] : zip(L.To, L.ReadErrors))
      if (narrow(To))
        A.Error += Error;
  }
  return A;
}

} // namespace poseidon
