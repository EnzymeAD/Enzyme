//===- InvariantGlobals.cpp - Globals no differentiated code writes -------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The functions that may run while a derivative runs are those reachable
// from the functions handed to __enzyme_* calls (and their custom
// derivatives). For each of them this computes which arguments it may write
// through (the memory reachable from the argument, any depth) and which
// globals it writes directly; a global passed to a callee that writes that
// argument is written too.
//
// A write through a pointer whose origin is not an argument, a global or a
// local object (e.g. one made by inttoptr, or returned by a call) can only
// reach a global whose address escaped: stored to memory that is not local,
// returned, converted to an integer, or in the initializer of a global. Such
// globals count as written. Code without a definition that may write
// anything (an indirect call, an unknown external function) makes every
// global count as written.
//
//===----------------------------------------------------------------------===//

#include "InvariantGlobals.h"
#include "LibraryFuncs.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GlobalAlias.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#if LLVM_VERSION_MAJOR >= 16
#include "llvm/TargetParser/Triple.h"
#else
#include "llvm/ADT/Triple.h"
#endif

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace llvm;

static cl::opt<bool>
    EnzymeInvariantGlobalsAnalysis("enzyme-ad-invariant-globals",
                                   cl::init(true), cl::Hidden,
                                   cl::desc("Do not cache loads of globals "
                                            "that no differentiated code "
                                            "writes"));
static cl::opt<bool> EnzymePrintInvariantGlobals(
    "enzyme-print-ad-invariant-globals", cl::init(false), cl::Hidden,
    cl::desc("Print the globals no differentiated code writes, or why "
             "none are"));
static cl::opt<bool> EnzymeAssumeDeclaredRules(
    "enzyme-ad-invariant-assume-declared-rules", cl::init(false), cl::Hidden,
    cl::desc("(Unsound, for measurement) assume a custom derivative without "
             "a definition in this module writes only through its "
             "arguments"));

static cl::list<std::string> EnzymeWrittenGlobalsRoots(
    "enzyme-ad-written-roots", cl::CommaSeparated, cl::Hidden,
    cl::desc("For print-ad-written-globals: the functions whose calls to "
             "analyse, in place of those handed to __enzyme_* calls"));

namespace {

/// Memory a pointer may point into, through any number of dereferences:
/// arguments, globals, or something else (Unknown). Local objects
/// (allocas and fresh allocations) themselves are not recorded; the pointers
/// stored into them are (see LocalContents).
constexpr int64_t UnknownOffset = INT64_MIN;

struct Roots {
  SmallSet<unsigned, 2> Args;
  // Arguments whose memory holds the pointer (at any depth), as opposed to
  // the pointer pointing into the argument's memory.
  SmallSet<unsigned, 2> HeldByArgs;
  // The pointer may be one stored in a local object.
  bool FromLocal = false;
  // global -> the constant byte offset into it the pointer has, or
  // UnknownOffset
  std::map<const GlobalVariable *, int64_t> Globals;
  bool Unknown = false;
  void addGlobal(const GlobalVariable *G, int64_t Off) {
    auto [it, inserted] = Globals.emplace(G, Off);
    if (!inserted && it->second != Off)
      it->second = UnknownOffset;
  }
  void merge(const Roots &R) {
    for (auto i : R.Args)
      Args.insert(i);
    for (auto i : R.HeldByArgs)
      HeldByArgs.insert(i);
    for (auto &[G, Off] : R.Globals)
      addGlobal(G, Off);
    Unknown |= R.Unknown;
    FromLocal |= R.FromLocal;
  }
  /// The pointers held in the memory these pointers point to, when none of
  /// them comes from a local object (whose pointers these already are).
  Roots contents() const {
    assert(!FromLocal &&
           "the contents of a local object are tracked separately");
    Roots R;
    for (auto i : Args)
      R.HeldByArgs.insert(i);
    for (auto i : HeldByArgs)
      R.HeldByArgs.insert(i);
    R.Globals = Globals;
    R.forgetOffsets();
    R.Unknown = Unknown;
    return R;
  }
  void forgetOffsets() {
    for (auto &[G, Off] : Globals)
      Off = UnknownOffset;
  }
  size_t size() const {
    return Args.size() + HeldByArgs.size() + Globals.size() + Unknown;
  }
};

/// Bytes of a global that are written: all of it, or byte ranges.
struct WriteSet {
  bool Whole = false;
  std::vector<std::pair<int64_t, int64_t>> Ranges; // [begin, end)
  // Ranges are kept once Whole is set, for the printout.
  bool add(int64_t Off, uint64_t Size) {
    if (Off == UnknownOffset || Size == 0) {
      bool Changed = !Whole;
      Whole = true;
      return Changed;
    }
    for (auto &[B, E] : Ranges)
      if (B <= Off && Off + (int64_t)Size <= E)
        return false;
    Ranges.push_back({Off, Off + (int64_t)Size});
    return !Whole;
  }
  bool overlaps(int64_t Off, uint64_t Size) const {
    if (Whole)
      return true;
    for (auto &[B, E] : Ranges)
      if (B < Off + (int64_t)Size && Off < E)
        return true;
    return false;
  }
  bool any() const { return Whole || !Ranges.empty(); }
  void merge(const WriteSet &W) {
    Whole |= W.Whole;
    for (auto &[B, E] : W.Ranges)
      add(B, E - B);
  }
};

} // namespace

/// Whether the memory of G may hold pointers. A global's "enzyme_type" (e.g.
/// a flang COMMON block's) describes its address: a Pointer whose contents
/// hold no Pointer holds no pointers.
static bool mayHoldPointers(const GlobalVariable *G) {
  auto *MD = G->getMetadata("enzyme_type");
  if (!MD)
    return true;
  const MDNode *Outer = nullptr;
  SmallVector<const MDNode *, 4> todo = {MD};
  while (!todo.empty()) {
    auto *N = todo.pop_back_val();
    for (auto &Op : N->operands()) {
      if (auto *S = dyn_cast_or_null<MDString>(Op.get()))
        if (S->getString() == "Pointer") {
          if (Outer)
            return true;
          Outer = N;
          todo.clear();
          for (auto &Op2 : N->operands())
            if (auto *Sub = dyn_cast_or_null<MDNode>(Op2.get()))
              todo.push_back(Sub);
          break;
        }
      if (!Outer)
        if (auto *Sub = dyn_cast_or_null<MDNode>(Op.get()))
          todo.push_back(Sub);
    }
  }
  return !Outer;
}

/// The bytes [first, second) of G that the access I stays within according to
/// its TBAA tag, if flang made the tag. Flang gives the accesses to a
/// variable in a COMMON block or an EQUIVALENCE set the scalar type
/// "global data/<symbol>/bytes_<first>_to_<last>", naming the bytes of the
/// symbol that the variable (with the variables overlapping it) occupies.
static std::optional<std::pair<int64_t, int64_t>>
flangStorageRange(const Instruction &I, const GlobalVariable *G) {
  auto *Tag = I.getMetadata(LLVMContext::MD_tbaa);
  if (!Tag || Tag->getNumOperands() < 3 ||
      Tag->getOperand(0) != Tag->getOperand(1))
    return std::nullopt;
  auto *Type = dyn_cast_or_null<MDNode>(Tag->getOperand(1));
  if (!Type || Type->getNumOperands() < 2)
    return std::nullopt;
  auto *TypeName = dyn_cast_or_null<MDString>(Type->getOperand(0));
  if (!TypeName)
    return std::nullopt;

  const MDNode *Root = Type;
  for (unsigned Depth = 0; Root->getNumOperands() >= 2; ++Depth) {
    Root = dyn_cast_or_null<MDNode>(Root->getOperand(1));
    if (!Root || Depth > 16)
      return std::nullopt;
  }
  auto *RootName = Root->getNumOperands() == 1
                       ? dyn_cast_or_null<MDString>(Root->getOperand(0))
                       : nullptr;
  if (!RootName || !startsWith(RootName->getString(), "Flang function root"))
    return std::nullopt;

  StringRef Name = TypeName->getString();
  if (!Name.consume_front("global data/"))
    return std::nullopt;
  auto [Symbol, Bytes] = Name.rsplit('/');
  // ThinLTO renames a promoted local symbol to <name>.llvm.<hash>.
  if (Symbol != G->getName() && Symbol != G->getName().split(".llvm.").first)
    return std::nullopt;
  if (!Bytes.consume_front("bytes_"))
    return std::nullopt;
  auto [First, Last] = Bytes.split("_to_");
  int64_t Begin, End;
  if (First.getAsInteger(10, Begin) || Last.getAsInteger(10, End) ||
      Begin < 0 || End < Begin)
    return std::nullopt;
  return std::make_pair(Begin, End + 1);
}

namespace {

struct CallEdge {
  const Function *Callee;
  unsigned ArgNo;
  Roots R;
  // The argument is a local object: R is what the pointers in it point to.
  bool ViaLocal;
};

struct FunctionFacts {
  // ArgWrite: memory reachable from the argument may be written.
  // ArgWriteHeld: only memory that the pointers held in the argument's
  //   memory point to may be written (not the argument's memory itself).
  // ArgEscape: the argument (a pointer into the caller's memory) is stored to
  //   memory that is not local, or returned.
  // ArgCopyEscape: the pointers the argument's memory holds are copied (e.g.
  //   by memcpy) to memory that is not local.
  BitVector ArgWrite, ArgWriteHeld, ArgEscape, ArgCopyEscape;
  std::map<const GlobalVariable *, WriteSet> GlobalWrite;
  std::vector<CallEdge> Edges;
};

class Analysis {
public:
  Analysis(const Module &M, ArrayRef<const Function *> ExplicitRoots = {})
      : M(M), TLII(Triple(M.getTargetTriple())), TLI(TLII),
        ExplicitRoots(ExplicitRoots.begin(), ExplicitRoots.end()) {
    run();
  }

  bool invariant(const GlobalVariable *G) const {
    if (GiveUp || Escaped.count(G))
      return false;
    auto found = Written.find(G);
    return found == Written.end() || !found->second.any();
  }
  bool invariant(const GlobalVariable *G, int64_t Off, uint64_t Size) const {
    if (GiveUp || Escaped.count(G))
      return false;
    auto found = Written.find(G);
    return found == Written.end() || !found->second.overlaps(Off, Size);
  }
  bool invariant(const GlobalVariable *G, const LoadInst &Load) const {
    auto &DL = M.getDataLayout();
    APInt Offset(DL.getIndexTypeSizeInBits(Load.getPointerOperandType()), 0);
    if (Load.getPointerOperand()->stripAndAccumulateConstantOffsets(
            DL, Offset, /*AllowNonInbounds*/ true) == G)
      return invariant(G, Offset.getSExtValue(),
                       DL.getTypeStoreSize(Load.getType()).getFixedValue());
    if (auto Range = flangStorageRange(Load, G))
      return invariant(G, Range->first, Range->second - Range->first);
    return invariant(G);
  }

private:
  const Module &M;
  TargetLibraryInfoImpl TLII;
  TargetLibraryInfo TLI;
  // Roots given by the caller, in place of the __enzyme_* call arguments.
  SmallVector<const Function *, 4> ExplicitRoots;
  bool GiveUp = false;
  std::string GiveUpReason;
  std::set<std::string> AllReasons;
  std::map<const GlobalVariable *, WriteSet> Written;
  std::set<const GlobalVariable *> Escaped;
  std::map<const GlobalVariable *, std::string> EscapeWhy;
  std::map<const GlobalVariable *, std::vector<std::string>> WriteWhy;
  // The first thing found to write through an argument of a function: an
  // instruction, or the callee and argument it is passed on to.
  std::map<std::pair<const Function *, unsigned>, std::string> ArgWriteWhy;
  std::map<std::pair<const Function *, unsigned>,
           std::pair<const Function *, unsigned>>
      ArgWriteVia;
  std::string argWriteChain(const Function *F, unsigned ArgNo) const {
    std::string Chain;
    for (unsigned Depth = 0; Depth < 12; ++Depth) {
      auto via = ArgWriteVia.find({F, ArgNo});
      if (via == ArgWriteVia.end())
        break;
      std::tie(F, ArgNo) = via->second;
      Chain += " -> " + F->getName().str() + " arg " + std::to_string(ArgNo);
    }
    auto why = ArgWriteWhy.find({F, ArgNo});
    if (why != ArgWriteWhy.end())
      Chain += " -> " + why->second;
    return Chain;
  }
  // What makes all of a global count as written (not only byte ranges).
  std::map<const GlobalVariable *, std::set<std::string>> WholeWhy;
  void noteWrite(const GlobalVariable *G, const Twine &Why,
                 bool Whole = false) {
    if (!EnzymePrintInvariantGlobals)
      return;
    if (Whole) {
      auto &W = WholeWhy[G];
      if (W.size() < 200)
        W.insert(Why.str().substr(0, 300));
      return;
    }
    auto &W = WriteWhy[G];
    if (W.size() < 6)
      W.push_back(Why.str().substr(0, 300));
  }
  const Instruction *CurI = nullptr;
  void noteEscape(const GlobalVariable *G, const Twine &Why) {
    if (EnzymePrintInvariantGlobals && !EscapeWhy.count(G))
      EscapeWhy[G] = Why.str().substr(0, 400);
  }
  SetVector<const Function *> Reach;
  SmallPtrSet<const Function *, 8> RuleImpls;
  std::map<const Function *, FunctionFacts> Facts;

  void giveUp(const Twine &Why) {
    if (!GiveUp)
      GiveUpReason = Why.str();
    GiveUp = true;
    if (EnzymePrintInvariantGlobals && AllReasons.size() < 200)
      AllReasons.insert(Why.str().substr(0, 300));
  }

  const Value *localBase(const Value *V) const {
    V = V->stripPointerCasts();
    while (auto *GEP = dyn_cast<GEPOperator>(V))
      V = GEP->getPointerOperand()->stripPointerCasts();
    if (isa<AllocaInst>(V))
      return V;
    if (auto *CB = dyn_cast<CallBase>(V))
      if (auto *F = CB->getCalledFunction())
        if (isAllocationFunction(F->getName(), TLI))
          return V;
    return nullptr;
  }

  void addFunction(const Function *F) {
    if (F && !F->isIntrinsic() && !Outside)
      Reach.insert(F);
  }

  /// The function being visited cannot run while a derivative runs. It may
  /// still have run before and stored the address of a global where the
  /// functions that do run load it from, so only what it lets escape counts.
  bool Outside = false;

  /// CB may do anything with the pointers it is given.
  void unknownCall(FunctionFacts &FF, const CallBase &CB, const Twine &Why) {
    if (!Outside) {
      giveUp(Why);
      return;
    }
    for (auto &A : CB.args())
      if (A->getType()->isPtrOrPtrVectorTy() || A->getType()->isAggregateType())
        escape(FF, roots(A));
  }

  /// Functions handed to __enzyme_* calls, and for split modes (where the
  /// caller runs code between the forward and the reverse pass) the
  /// functions that make those calls and all their callers.
  void collectRoots() {
    if (!ExplicitRoots.empty()) {
      for (auto *F : ExplicitRoots)
        addFunction(F);
      // Custom derivatives run in place of their primal inside a derivative
      // of a root. Before Enzyme has attached them as metadata they are only
      // in the registration globals: add every function registered there.
      for (auto &GV : M.globals()) {
        if (!GV.getName().starts_with("__enzyme_register") ||
            !GV.hasInitializer())
          continue;
        SmallVector<const Constant *, 8> Todo{GV.getInitializer()};
        while (!Todo.empty()) {
          auto *C = Todo.pop_back_val();
          if (auto *Fn = dyn_cast<Function>(C->stripPointerCasts())) {
            addFunction(Fn);
            continue;
          }
          for (auto &Op : C->operands())
            if (auto *OC = dyn_cast<Constant>(Op))
              Todo.push_back(OC);
        }
      }
      return;
    }
    SmallVector<const Function *, 4> SplitCallers;
    for (auto &F : M) {
      // also wrappers such as flang's f__enzyme_autodiff_
      if (!F.getName().contains("__enzyme_"))
        continue;
      bool Split = F.getName().contains("augmentfwd") ||
                   F.getName().contains("reverse") ||
                   F.getName().contains("fwdsplit");
      for (auto *U : F.users()) {
        auto *CB = dyn_cast<CallBase>(U);
        if (!CB) {
          if (!isa<Constant>(U))
            giveUp("__enzyme_ function used other than in a call");
          continue;
        }
        for (auto &A : CB->args())
          if (auto *Fn = dyn_cast<Function>(A->stripPointerCasts()))
            addFunction(Fn);
        if (Split)
          SplitCallers.push_back(CB->getFunction());
      }
    }
    SmallPtrSet<const Function *, 8> Seen;
    while (!SplitCallers.empty()) {
      auto *F = SplitCallers.pop_back_val();
      if (!Seen.insert(F).second)
        continue;
      // Code outside this module may call it, and so run between the forward
      // and the reverse pass (e.g. one function makes the forward pass and
      // another the reverse) and write any global.
      if (!F->hasLocalLinkage())
        giveUp("caller of a split-mode derivative is visible outside the "
               "module: " +
               F->getName());
      addFunction(F);
      for (auto *U : F->users()) {
        auto *CB = dyn_cast<CallBase>(U);
        if (CB && CB->getCalledOperand() == F)
          SplitCallers.push_back(CB->getFunction());
        else if (!isa<Constant>(U) || !U->use_empty())
          giveUp("caller of a split-mode derivative is address-taken: " +
                 F->getName());
      }
    }
  }

  /// Globals whose address is in the initializer of a global.
  void collectInitializerEscapes() {
    for (auto &GV : M.globals()) {
      // llvm.used and the like only keep their elements alive
      if (!GV.hasInitializer() || startsWith(GV.getName(), "llvm."))
        continue;
      SmallVector<const Constant *, 8> todo = {GV.getInitializer()};
      SmallPtrSet<const Constant *, 8> seen;
      while (!todo.empty()) {
        auto *C = todo.pop_back_val();
        if (!seen.insert(C).second)
          continue;
        if (auto *G = dyn_cast<GlobalVariable>(C)) {
          Escaped.insert(G);
          noteEscape(G, "initializer of " + GV.getName());
          continue;
        }
        if (auto *GA = dyn_cast<GlobalAlias>(C)) {
          if (auto *G = dyn_cast<GlobalVariable>(GA->getAliaseeObject()))
            Escaped.insert(G);
          continue;
        }
        if (isa<GlobalValue>(C))
          continue;
        for (auto &Op : C->operands())
          if (auto *OC = dyn_cast<Constant>(Op))
            todo.push_back(OC);
      }
    }
  }

  // Per-function state.
  std::map<const Value *, Roots> LocalContents;
  std::map<const Value *, Roots> Memo;

  Roots roots(const Value *V) {
    auto found = Memo.find(V);
    if (found != Memo.end())
      return found->second;
    Memo[V] = Roots(); // cycles (phis) contribute nothing new
    Roots R;
    V = V->stripPointerCasts();
    if (auto *GA = dyn_cast<GlobalAlias>(V))
      V = GA->getAliaseeObject();
    if (auto *GEP = dyn_cast<GEPOperator>(V)) {
      R = roots(GEP->getPointerOperand());
      APInt C(M.getDataLayout().getIndexTypeSizeInBits(GEP->getType()), 0);
      if (GEP->accumulateConstantOffset(M.getDataLayout(), C)) {
        for (auto &[G, Off] : R.Globals)
          if (Off != UnknownOffset)
            Off += C.getSExtValue();
      } else
        R.forgetOffsets();
    } else if (auto *A = dyn_cast<Argument>(V))
      R.Args.insert(A->getArgNo());
    else if (auto *G = dyn_cast<GlobalVariable>(V)) {
      if (!G->isConstant())
        R.addGlobal(G, 0);
    } else if (localBase(V)) {
      auto found = LocalContents.find(localBase(V));
      if (found != LocalContents.end())
        R = found->second;
      R.FromLocal = true;
    } else if (isa<Function>(V) || isa<ConstantData>(V))
      ;
    else if (auto *L = dyn_cast<LoadInst>(V)) {
      R = roots(L->getPointerOperand()); // dereferences collapsed
      R.forgetOffsets();
    } else if (auto *P = dyn_cast<PHINode>(V)) {
      for (auto &In : P->incoming_values())
        R.merge(roots(In));
    } else if (auto *S = dyn_cast<SelectInst>(V)) {
      R = roots(S->getTrueValue());
      R.merge(roots(S->getFalseValue()));
    } else if (isa<ExtractValueInst>(V) || isa<ExtractElementInst>(V) ||
               isa<FreezeInst>(V)) {
      R = roots(cast<User>(V)->getOperand(0));
    } else if (isa<InsertValueInst>(V) || isa<InsertElementInst>(V) ||
               isa<ShuffleVectorInst>(V)) {
      R = roots(cast<User>(V)->getOperand(0));
      R.merge(roots(cast<User>(V)->getOperand(1)));
    } else if (auto *CB = dyn_cast<CallBase>(V)) {
      // A defined callee that returns a pointer it was given lets that
      // argument escape. A declaration (e.g. memcpy) may return a pointer
      // into what it was given.
      auto *Callee =
          dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
      if (!Callee || Callee->isDeclaration())
        for (auto &A : CB->args())
          if (A->getType()->isPointerTy())
            R.merge(roots(A));
      R.Unknown = true;
    } else
      R.Unknown = true;
    Memo[V] = R;
    return R;
  }

  /// Pointers stored or copied into a local object, and for calls that take
  /// a local object, the other pointer arguments (which the callee may store
  /// into it, e.g. _FortranAPointerAssociate on a local descriptor).
  void computeLocalContents(const Function &F) {
    bool Changed = true;
    auto add = [&](const Value *Base, const Roots &R) {
      auto &C = LocalContents[Base];
      size_t Before = C.size();
      C.merge(R);
      if (C.size() != Before)
        Changed = true;
    };
    while (Changed) {
      Changed = false;
      Memo.clear();
      for (auto &I : instructions(F)) {
        if (auto *S = dyn_cast<StoreInst>(&I)) {
          if (!S->getValueOperand()->getType()->isPtrOrPtrVectorTy() &&
              !S->getValueOperand()->getType()->isAggregateType())
            continue;
          if (auto *B = localBase(S->getPointerOperand()))
            add(B, roots(S->getValueOperand()));
        } else if (auto *MT = dyn_cast<MemTransferInst>(&I)) {
          if (auto *B = localBase(MT->getDest())) {
            // A copy from a local object copies the pointers stored in it.
            // Any other copy copies the pointers the source memory holds:
            // none for e.g. the floating-point data of a global.
            Roots Src = roots(MT->getSource());
            if (!Src.FromLocal) {
              Src = Src.contents();
              for (auto it = Src.Globals.begin(); it != Src.Globals.end();)
                it = mayHoldPointers(it->first) ? std::next(it)
                                                : Src.Globals.erase(it);
            }
            add(B, Src);
          }
        } else if (auto *CB = dyn_cast<CallBase>(&I)) {
          // A defined callee that stores one argument into another lets the
          // stored argument escape (see escape); only code without a
          // definition is assumed to fill local objects it is given.
          auto *Callee =
              dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
          if (isa<IntrinsicInst>(CB) || (Callee && !Callee->isDeclaration()))
            continue;
          Roots Others;
          SmallVector<const Value *, 2> Locals;
          for (auto &A : CB->args()) {
            if (!A->getType()->isPointerTy())
              continue;
            if (auto *B = localBase(A))
              Locals.push_back(B);
            Others.merge(roots(A));
          }
          for (auto *B : Locals)
            add(B, Others);
        }
      }
    }
    Memo.clear();
  }

  /// Record that Size bytes (0 if not known) at the pointers R stand for may
  /// be written, by Access if the write is a store or a memory intrinsic.
  void write(FunctionFacts &FF, const Roots &R, uint64_t Size = 0,
             const Instruction *Access = nullptr) {
    for (auto i : R.Args) {
      if (EnzymePrintInvariantGlobals && !FF.ArgWrite[i] && CurI) {
        std::string S;
        raw_string_ostream OS(S);
        OS << *CurI;
        ArgWriteWhy[{CurI->getFunction(), i}] = OS.str().substr(0, 300);
      }
      FF.ArgWrite[i] = true;
    }
    for (auto i : R.HeldByArgs) {
      if (EnzymePrintInvariantGlobals && !FF.ArgWrite[i] &&
          !FF.ArgWriteHeld[i] && CurI) {
        std::string S;
        raw_string_ostream OS(S);
        OS << *CurI;
        ArgWriteWhy[{CurI->getFunction(), i}] = OS.str().substr(0, 300);
      }
      FF.ArgWriteHeld[i] = true;
    }
    for (auto [G, Off] : R.Globals) {
      if (Access && (Off == UnknownOffset || Size == 0))
        if (auto Range = flangStorageRange(*Access, G)) {
          Off = Range->first;
          Size = Range->second - Range->first;
        }
      bool Whole = Off == UnknownOffset || Size == 0;
      if ((FF.GlobalWrite[G].add(Off, Size) || Whole) && CurI && !Outside) {
        std::string S;
        raw_string_ostream OS(S);
        OS << CurI->getFunction()->getName() << ": " << *CurI;
        noteWrite(G, OS.str(), Whole);
      }
    }
    // Unknown: only escaped globals, which count as written anyway
  }

  /// The pointers R stand for are stored where other code may load them.
  void escape(FunctionFacts &FF, const Roots &R) {
    for (auto i : R.Args)
      FF.ArgEscape[i] = true;
    for (auto i : R.HeldByArgs)
      FF.ArgCopyEscape[i] = true;
    for (auto &[G, Off] : R.Globals) {
      Escaped.insert(G);
      if (CurI) {
        std::string S;
        raw_string_ostream OS(S);
        OS << CurI->getFunction()->getName() << ": " << *CurI;
        noteEscape(G, OS.str());
      }
    }
  }

  /// The pointers held in the memory at Ptr are copied where other code may
  /// load them.
  void copyEscape(FunctionFacts &FF, const Value *Ptr) {
    if (localBase(Ptr)) {
      escape(FF, roots(Ptr)); // the local's contents
      return;
    }
    // A global holds only escaped pointers (any pointer stored to memory
    // that is not local escapes); an argument's memory may hold pointers to
    // the caller's locals.
    Roots R = roots(Ptr);
    for (auto i : R.Args)
      FF.ArgCopyEscape[i] = true;
    for (auto i : R.HeldByArgs)
      FF.ArgCopyEscape[i] = true;
  }

  bool isKnownLibFunc(const Function &F) const {
#if LLVM_VERSION_MAJOR >= 24
    return (bool)TLI.getLibFunc(F);
#else
    LibFunc LF;
    return TLI.getLibFunc(F, LF);
#endif
  }

  /// A declaration that writes at most the memory its pointer arguments
  /// reach (true), or may write anything (false).
  bool writesOnlyThroughArgs(const Function &Callee) {
    StringRef N = Callee.getName();
    if (startsWith(N, "_Fortran") || startsWith(N, "MPI_") ||
        startsWith(N, "mpi_") || N.contains("__enzyme_") ||
        isAllocationFunction(N, TLI) || isDeallocationFunction(N, TLI))
      return true;
    // C library functions (they keep no pointers to program globals)
    if (isKnownLibFunc(Callee) || N == "gettimeofday" || N == "clock_gettime" ||
        N == "getrusage")
      return true;
    if (RuleImpls.count(&Callee) && EnzymeAssumeDeclaredRules)
      return true;
    return Callee.onlyAccessesArgMemory() || Callee.onlyReadsMemory() ||
           Callee.onlyAccessesInaccessibleMemOrArgMem();
  }

  /// Whether an integer made from a pointer may be turned back into one, or
  /// leave the function (e.g. not when it is only compared, as in the
  /// overlap checks of vectorized loops).
  static bool intMayBecomePointer(const Instruction *P2I) {
    SmallVector<const Value *, 8> todo = {P2I};
    SmallPtrSet<const Value *, 8> seen;
    while (!todo.empty()) {
      auto *V = todo.pop_back_val();
      if (!seen.insert(V).second)
        continue;
      for (auto *U : V->users()) {
        if (isa<ICmpInst>(U))
          continue;
        if (isa<BinaryOperator>(U) || isa<CastInst>(U) || isa<PHINode>(U) ||
            isa<SelectInst>(U) || isa<FreezeInst>(U)) {
          if (isa<IntToPtrInst>(U))
            return true;
          todo.push_back(U);
          continue;
        }
        if (auto *II = dyn_cast<IntrinsicInst>(U))
          if (!II->mayWriteToMemory() && II->getType()->isIntOrIntVectorTy()) {
            todo.push_back(U);
            continue;
          }
        return true; // stored, passed, returned, ...
      }
    }
    return false;
  }

  void visit(const Function &F, FunctionFacts &FF) {
    LocalContents.clear();
    Memo.clear();
    computeLocalContents(F);
    for (auto &I : instructions(F)) {
      CurI = &I;
      if (auto *S = dyn_cast<StoreInst>(&I)) {
        if (!localBase(S->getPointerOperand())) {
          write(FF, roots(S->getPointerOperand()),
                M.getDataLayout()
                    .getTypeStoreSize(S->getValueOperand()->getType())
                    .getFixedValue(),
                S);
          auto *VT = S->getValueOperand()->getType();
          if (VT->isPtrOrPtrVectorTy() || VT->isAggregateType())
            escape(FF, roots(S->getValueOperand()));
        }
        continue;
      }
      if (auto *MI = dyn_cast<MemIntrinsic>(&I)) {
        if (!localBase(MI->getDest())) {
          uint64_t Len = 0;
          if (auto *CI = dyn_cast<ConstantInt>(MI->getLength()))
            Len = CI->getZExtValue();
          write(FF, roots(MI->getDest()), Len, MI);
          if (auto *MT = dyn_cast<MemTransferInst>(MI))
            copyEscape(FF, MT->getSource());
        }
        continue;
      }
      if (isa<AtomicRMWInst>(&I) || isa<AtomicCmpXchgInst>(&I)) {
        write(FF, roots(I.getOperand(0)));
        continue;
      }
      if (auto *P2I = dyn_cast<PtrToIntInst>(&I)) {
        if (intMayBecomePointer(P2I))
          escape(FF, roots(P2I->getPointerOperand()));
        continue;
      }
      if (auto *Ret = dyn_cast<ReturnInst>(&I)) {
        if (auto *V = Ret->getReturnValue())
          if (V->getType()->isPtrOrPtrVectorTy() ||
              V->getType()->isAggregateType())
            escape(FF, roots(V));
        continue;
      }
      auto *CB = dyn_cast<CallBase>(&I);
      if (!CB)
        continue;
      if (auto *II = dyn_cast<IntrinsicInst>(CB)) {
        auto ID = II->getIntrinsicID();
        if (!II->mayWriteToMemory() || isa<DbgInfoIntrinsic>(II) ||
            II->isAssumeLikeIntrinsic() || II->isLifetimeStartOrEnd() ||
            ID == Intrinsic::stacksave || ID == Intrinsic::stackrestore)
          continue;
        for (unsigned k = 0, e = CB->arg_size(); k < e; ++k) {
          auto *A = CB->getArgOperand(k);
          if (A->getType()->isPointerTy() && !CB->onlyReadsMemory(k))
            write(FF, roots(A));
        }
        continue;
      }
      if (CB->isInlineAsm()) {
        if (CB->mayWriteToMemory())
          unknownCall(FF, *CB, "inline asm in " + F.getName());
        continue;
      }
      auto *Callee =
          dyn_cast<Function>(CB->getCalledOperand()->stripPointerCasts());
      if (!Callee) {
        unknownCall(FF, *CB, "indirect call in " + F.getName());
        continue;
      }
      // callbacks handed to a callee may run too
      bool HasCallback = false;
      for (auto &A : CB->args())
        if (auto *Fn = dyn_cast<Function>(A->stripPointerCasts())) {
          addFunction(Fn);
          HasCallback = true;
        }
      StringRef N = Callee->getName();
      if (!Callee->isDeclaration()) {
        addFunction(Callee);
        for (unsigned k = 0, e = CB->arg_size(); k < e; ++k) {
          auto *A = CB->getArgOperand(k);
          if (A->getType()->isPointerTy())
            FF.Edges.push_back({Callee, k, roots(A), localBase(A) != nullptr});
        }
        continue;
      }
      // Fortran ALLOCATE and DEALLOCATE are not skipped: they write the
      // descriptor they are passed.
      if (isAllocationFunction(N, TLI) || isDeallocationFunction(N, TLI))
        continue;
      if (HasCallback && !startsWith(N, "__kmpc_fork_call") &&
          !N.contains("__enzyme_"))
        unknownCall(FF, *CB, "callback passed to " + N + " in " + F.getName());
      if (!writesOnlyThroughArgs(*Callee)) {
        unknownCall(FF, *CB, "call to " + N);
        continue;
      }
      if (Callee->onlyReadsMemory())
        continue;
      // flang runtime output reads its arguments
      if (startsWith(N, "_FortranAio") && N.contains("Output"))
        continue;
      for (unsigned k = 0, e = CB->arg_size(); k < e; ++k) {
        auto *A = CB->getArgOperand(k);
        if (A->getType()->isPointerTy() && !CB->onlyReadsMemory(k))
          write(FF, roots(A));
      }
    }
  }

  void run() {
    collectRoots();
    if (Reach.empty())
      giveUp("no function handed to __enzyme_* found");
    collectInitializerEscapes();
    for (size_t i = 0; i < Reach.size(); ++i) {
      const Function *F = Reach[i];
      // custom derivatives registered for F run in its place
      SmallVector<std::pair<unsigned, MDNode *>, 4> MDs;
      F->getAllMetadata(MDs);
      for (auto &[Kind, MD] : MDs)
        for (auto &Op : MD->operands())
          if (auto *VM = dyn_cast_or_null<ValueAsMetadata>(Op.get()))
            if (auto *Fn =
                    dyn_cast<Function>(VM->getValue()->stripPointerCasts())) {
              RuleImpls.insert(Fn);
              addFunction(Fn);
            }
      if (F->isDeclaration()) {
        // e.g. a custom derivative defined in another module
        if (!writesOnlyThroughArgs(*F))
          giveUp("no definition of " + F->getName());
        continue;
      }
      auto &FF = Facts[F];
      FF.ArgWrite = BitVector(F->arg_size());
      FF.ArgEscape = BitVector(F->arg_size());
      FF.ArgCopyEscape = BitVector(F->arg_size());
      FF.ArgWriteHeld = BitVector(F->arg_size());
      visit(*F, FF);
    }
    if (GiveUp && !EnzymePrintInvariantGlobals)
      return;
    Outside = true;
    for (auto &F : M) {
      if (F.isDeclaration() || Reach.count(&F))
        continue;
      auto &FF = Facts[&F];
      FF.ArgWrite = BitVector(F.arg_size());
      FF.ArgEscape = BitVector(F.arg_size());
      FF.ArgCopyEscape = BitVector(F.arg_size());
      FF.ArgWriteHeld = BitVector(F.arg_size());
      visit(F, FF);
    }
    Outside = false;
    // compose callee argument writes and escapes to a fixpoint
    bool Changed = true;
    auto set = [&](BitVector &V, unsigned i) {
      if (i < V.size() && !V[i])
        V[i] = Changed = true;
    };
    while (Changed) {
      Changed = false;
      for (auto &[F, FF] : Facts) {
        for (auto &E : FF.Edges) {
          // a callee without facts (no definition) was checked above to
          // write only through its arguments; assume it does all three
          bool W = true, Held = false, X = true, C = true;
          auto found = Facts.find(E.Callee);
          if (found != Facts.end() && E.ArgNo < found->second.ArgWrite.size()) {
            W = found->second.ArgWrite[E.ArgNo];
            Held = !W && found->second.ArgWriteHeld[E.ArgNo];
            X = found->second.ArgEscape[E.ArgNo];
            C = found->second.ArgCopyEscape[E.ArgNo];
          }
          // The callee writes only what the pointers held in the argument's
          // memory point to. If the argument is a local object, those are
          // the pointers E.R stands for. Otherwise it is memory one level
          // further, of which a global without pointers has none.
          if (Held && E.ViaLocal)
            W = true;
          if (Held && !E.ViaLocal) {
            for (auto i : E.R.Args) {
              if (EnzymePrintInvariantGlobals && i < FF.ArgWrite.size() &&
                  !FF.ArgWrite[i] && !FF.ArgWriteHeld[i])
                ArgWriteVia[{F, i}] = {E.Callee, E.ArgNo};
              set(FF.ArgWriteHeld, i);
            }
          }
          if (W || Held)
            for (auto i : E.R.HeldByArgs)
              set(FF.ArgWriteHeld, i);
          if (W || Held) {
            if (W)
              for (auto i : E.R.Args) {
                if (EnzymePrintInvariantGlobals && i < FF.ArgWrite.size() &&
                    !FF.ArgWrite[i])
                  ArgWriteVia[{F, i}] = {E.Callee, E.ArgNo};
                set(FF.ArgWrite, i);
              }
            for (auto &[G, Off] : E.R.Globals) {
              if (!W && !mayHoldPointers(G))
                continue;
              if (!Reach.count(F))
                break;
              noteWrite(G,
                        "passed by " + F->getName() + " to " +
                            E.Callee->getName() + " arg " + Twine(E.ArgNo) +
                            (E.ViaLocal ? " via local" : "") +
                            (Off == UnknownOffset
                                 ? Twine(" at an unknown offset")
                                 : " at offset " + Twine(Off)) +
                            argWriteChain(E.Callee, E.ArgNo),
                        /*Whole*/ true);
              if (FF.GlobalWrite[G].add(UnknownOffset, 0))
                Changed = true;
            }
          }
          if (X || (C && E.ViaLocal)) {
            for (auto i : E.R.Args)
              set(FF.ArgEscape, i);
            for (auto i : E.R.HeldByArgs)
              set(FF.ArgCopyEscape, i);
            for (auto &[G, Off] : E.R.Globals)
              if (Escaped.insert(G).second) {
                Changed = true;
                noteEscape(G, "passed by " + F->getName() + " to " +
                                  E.Callee->getName() + " arg " +
                                  Twine(E.ArgNo) +
                                  (X ? " (escape)" : " (copy)") +
                                  (E.ViaLocal ? " via local" : ""));
              }
          }
          if (C && !E.ViaLocal) {
            for (auto i : E.R.Args)
              set(FF.ArgCopyEscape, i);
            for (auto i : E.R.HeldByArgs)
              set(FF.ArgCopyEscape, i);
          }
        }
      }
    }
    for (auto &[F, FF] : Facts)
      if (Reach.count(F))
        for (auto &[G, W] : FF.GlobalWrite)
          Written[G].merge(W);
  }

public:
  /// One line per global that code reachable from the roots may write:
  /// "written NAME SIZE all", "written NAME SIZE B E [B E ...]" (byte
  /// ranges [B, E)), or "escaped NAME SIZE"; or a single "giveup REASON".
  void printWritten(raw_ostream &OS) const {
    if (GiveUp) {
      OS << "giveup " << GiveUpReason << "\n";
      return;
    }
    auto &DL = M.getDataLayout();
    for (auto &G : M.globals()) {
      if (G.isConstant() || G.isDeclaration())
        continue;
      uint64_t Size = DL.getTypeAllocSize(G.getValueType()).getFixedValue();
      if (Escaped.count(&G)) {
        OS << "escaped " << G.getName() << " " << Size << "\n";
        continue;
      }
      auto found = Written.find(&G);
      if (found == Written.end() || !found->second.any())
        continue;
      OS << "written " << G.getName() << " " << Size;
      if (found->second.Whole) {
        OS << " all";
      } else {
        auto Ranges = found->second.Ranges;
        llvm::sort(Ranges);
        for (auto &[B, E] : Ranges)
          OS << " " << B << " " << E;
      }
      OS << "\n";
    }
  }

  void print(raw_ostream &OS) const {
    OS << "AD-invariant globals of " << M.getModuleIdentifier() << " ("
       << Reach.size() << " reachable functions):";
    if (GiveUp)
      OS << " none: " << GiveUpReason;
    OS << '\n';
    for (auto &R : AllReasons)
      OS << "  reason: " << R << '\n';
    for (auto &G : M.globals()) {
      if (G.isConstant())
        continue;
      if (Escaped.count(&G)) {
        OS << "  escaped " << G.getName();
        auto found = EscapeWhy.find(&G);
        if (found != EscapeWhy.end())
          OS << " : " << found->second;
        OS << '\n';
      } else if (Written.count(&G) && Written.at(&G).any()) {
        auto &W = Written.at(&G);
        OS << "  written " << G.getName();
        if (W.Whole)
          OS << " (all)";
        for (auto &[B, E] : W.Ranges)
          OS << " [" << B << ',' << E << ')';
        OS << '\n';
        auto whole = WholeWhy.find(&G);
        if (whole != WholeWhy.end())
          for (auto &Why : whole->second)
            OS << "    all by " << Why << '\n';
        auto found = WriteWhy.find(&G);
        if (found != WriteWhy.end())
          for (auto &W : found->second)
            OS << "    by " << W << '\n';
      } else
        OS << "  invariant " << G.getName() << '\n';
    }
  }
};

} // namespace

static std::map<const Module *, std::unique_ptr<Analysis>> &cache() {
  static std::map<const Module *, std::unique_ptr<Analysis>> C;
  return C;
}

bool isADInvariantGlobal(const GlobalVariable *G) {
  if (!EnzymeInvariantGlobalsAnalysis)
    return false;
  if (G->isConstant())
    return true;
  const Module *M = G->getParent();
  auto &C = cache();
  auto found = C.find(M);
  if (found == C.end()) {
    found = C.emplace(M, std::make_unique<Analysis>(*M)).first;
    if (EnzymePrintInvariantGlobals)
      found->second->print(errs());
  }
  return found->second->invariant(G);
}

bool isADInvariantLoad(const GlobalVariable *G, const LoadInst &Load) {
  if (isADInvariantGlobal(G))
    return true;
  if (!EnzymeInvariantGlobalsAnalysis)
    return false;
  return cache().find(G->getParent())->second->invariant(G, Load);
}

void clearADInvariantGlobals() { cache().clear(); }

void printADWrittenGlobals(const Module &M, raw_ostream &OS) {
  SmallVector<const Function *, 4> Roots;
  for (auto &Name : EnzymeWrittenGlobalsRoots) {
    auto *F = M.getFunction(Name);
    if (!F) {
      OS << "giveup no function " << Name << "\n";
      return;
    }
    Roots.push_back(F);
  }
  Analysis A(M, Roots);
  A.printWritten(OS);
  if (EnzymePrintInvariantGlobals)
    A.print(errs());
}
