//===- PrivateGraph.cpp - Memory graphs private to a pointer -------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @incollection{enzymeNeurips,
// title = {Instead of Rewriting Foreign Code for Machine Learning,
//          Automatically Synthesize Fast Gradients},
// author = {Moses, William S. and Churavy, Valentin},
// booktitle = {Advances in Neural Information Processing Systems 33},
// year = {2020},
// note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file implements the analysis of memory graphs private to a pointer
// declared in PrivateGraph.h.
//
//===----------------------------------------------------------------------===//
#include "PrivateGraph.h"

#include "FunctionUtils.h"
#include "LibraryFuncs.h"
#include "TypeAnalysis/TypeAnalysis.h"
#include "Utils.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"

using namespace llvm;

namespace {

/// Whether a value of type T may be or hold a pointer: a pointer, or an
/// aggregate or vector with one. Integers do not count, even pointer-sized
/// ones: the analysis never follows a pointer through an integer, and checks
/// separately that no integer stored into a graph came from a pointer.
bool typeHasPointer(Type *T) {
  if (T->isPointerTy())
    return true;
  if (auto ST = dyn_cast<StructType>(T)) {
    for (auto ET : ST->elements())
      if (typeHasPointer(ET))
        return true;
    return false;
  }
  if (auto AT = dyn_cast<ArrayType>(T))
    return typeHasPointer(AT->getElementType());
  if (auto VT = dyn_cast<VectorType>(T))
    return typeHasPointer(VT->getElementType());
  return false;
}

/// Whether every byte of the first size bytes of type info TT is an integer
/// or a float. A null size means all of it.
bool typeTreeHasNoPointer(const TypeTree &TT, size_t size) {
  auto all = TT[{-1}];
  if (all == BaseType::Integer || all.isFloat())
    return true;
  if (size == 0 || size > 4096)
    return false;
  for (size_t i = 0; i < size; ++i) {
    auto CT = TT[{(int)i}];
    if (CT != BaseType::Integer && !CT.isFloat())
      return false;
  }
  return true;
}

/// Whether value V cannot be or hold a pointer, by its type or by the type
/// information given for it (type analysis TR, or an enzyme_type attribute
/// or metadata).
bool cannotHoldPointer(Value *V, TypeResults *TR) {
  Type *T = V->getType();
  if (T->isVoidTy() || T->isTokenTy())
    return true;
  if (T->isFPOrFPVectorTy())
    return true;
  const DataLayout *DL = nullptr;
  if (auto I = dyn_cast<Instruction>(V))
    DL = &I->getModule()->getDataLayout();
  else if (auto A = dyn_cast<Argument>(V))
    DL = &A->getParent()->getParent()->getDataLayout();
  if (auto IT = dyn_cast<IntegerType>(T)) {
    if (DL && IT->getBitWidth() < DL->getPointerSizeInBits())
      return true;
  } else if (!typeHasPointer(T) && !T->isIntOrIntVectorTy()) {
    return true;
  }
  if (!DL)
    return false;
  size_t size = DL->getTypeStoreSize(T);
  if (TR && (isa<Instruction>(V) || isa<Argument>(V)) &&
      typeTreeHasNoPointer(TR->query(V), size))
    return true;
  if (auto A = dyn_cast<Argument>(V)) {
    auto attr = A->getParent()->getAttributes().getAttributeAtIndex(
        A->getArgNo() + AttributeList::FirstArgIndex, "enzyme_type");
    if (attr.isValid() &&
        typeTreeHasNoPointer(
            TypeTree::parse(attr.getValueAsString(), V->getContext()), size))
      return true;
    return false;
  }
  auto I = cast<Instruction>(V);
  if (auto MD = I->getMetadata("enzyme_type"))
    if (typeTreeHasNoPointer(TypeTree::fromMD(MD), size))
      return true;
  if (auto CB = dyn_cast<CallBase>(I)) {
    auto attr = CB->getAttributes().getAttributeAtIndex(
        AttributeList::ReturnIndex, "enzyme_type");
    if (attr.isValid() &&
        typeTreeHasNoPointer(
            TypeTree::parse(attr.getValueAsString(), V->getContext()), size))
      return true;
    if (auto Fn = getFunctionFromCall(CB)) {
      auto fattr = Fn->getAttributes().getAttributeAtIndex(
          AttributeList::ReturnIndex, "enzyme_type");
      if (fattr.isValid() &&
          typeTreeHasNoPointer(
              TypeTree::parse(fattr.getValueAsString(), V->getContext()), size))
        return true;
    }
  }
  return false;
}

/// Whether GV is the empty Julia Memory singleton, which Enzyme.jl marks. No
/// in-bounds access writes its data, so a graph may hold it in place of a
/// Memory it allocated: pointers to its data point to nothing writable.
bool isEmptyMemorySingleton(Value *V) {
  auto GV = dyn_cast<GlobalVariable>(V);
  return GV && GV->getMetadata("enzymejl_empty_memory");
}

/// Calls that neither write through, keep, nor publish the pointers they are
/// passed, beyond what their attributes say.
bool isBenignCall(StringRef name) {
  return name == "julia.write_barrier" ||
         name == "julia.write_barrier_binding" ||
         name == "llvm.julia.gc_preserve_begin" ||
         name == "llvm.julia.gc_preserve_end" || name == "julia.safepoint" ||
         name == "jl_gc_queue_root" || name == "ijl_gc_queue_root" ||
         name == "jl_gc_queue_multiroot" || name == "ijl_gc_queue_multiroot";
}

/// Calls returning a pointer derived from one of their arguments, like
/// pointer arithmetic.
bool isPointerPassThrough(CallBase *CB) {
  auto name = getFuncNameFromCall(CB);
  if (name == "julia.gc_loaded" || name == "julia.pointer_from_objref")
    return true;
  if (CB->getAttributes()
          .getAttributes(AttributeList::FunctionIndex)
          .hasAttribute("enzyme_pointermath"))
    return true;
  if (auto Fn = getFunctionFromCall(CB))
    if (Fn->hasFnAttribute("enzyme_pointermath"))
      return true;
  return false;
}

/// Calls that only get the thread's or task's state.
bool isStateCall(Value *V) {
  auto CB = dyn_cast<CallBase>(V);
  if (!CB)
    return false;
  auto name = getFuncNameFromCall(CB);
  return name == "julia.get_pgcstack" || name == "julia.ptls_states" ||
         name == "jl_get_ptls_states";
}

/// Fresh data relative to a function: data owned by an allocation it makes.
struct FreshDataInFunction : FreshDataAnalysis {
  Function &Fn;
  FreshDataInFunction(TargetLibraryInfo &TLI, Function &Fn)
      : FreshDataAnalysis(TLI), Fn(Fn) {}
  bool isFreshAllocation(CallBase *CB) const override {
    return CB->getFunction() == &Fn;
  }
};

/// Whether every object ptr may point into is an argument marked local by
/// the caller (see Summary::writesOnlyGraph).
bool isLocalArgument(Value *ptr, const std::vector<bool> *localArgs) {
  if (!localArgs)
    return false;
  for (auto base : getBaseObjects(ptr)) {
    auto A = dyn_cast<Argument>(base);
    if (!A || A->getArgNo() >= localArgs->size() ||
        !(*localArgs)[A->getArgNo()])
      return false;
  }
  return true;
}

} // namespace

bool PrivateGraphAnalysis::isLocalMemory(Value *ptr, Function *Fn,
                                         bool uncaptured, bool freshData) {
  FreshDataInFunction fresh(TLI, *Fn);
  for (auto base : getBaseObjects(ptr)) {
    if (isa<AllocaInst>(base) || isAllocationCall(base, TLI) ||
        isJuliaMemoryAllocation(base) || isJuliaArrayAllocation(base)) {
      if (cast<Instruction>(base)->getFunction() != Fn)
        return false;
      if (uncaptured && !notCaptured(base, &TLI))
        return false;
      continue;
    }
    if (!freshData)
      return false;
    if (auto LI = dyn_cast<LoadInst>(base)) {
      // The data a local Julia Memory or array owns.
      FreshDataAnalysis::FreshFieldSet seen;
      SmallVector<std::pair<Value *, int64_t>, 2> owners;
      if (!fresh.isFreshData(LI, seen, &owners))
        return false;
      if (uncaptured)
        for (auto &owner : owners)
          if (!isa<GlobalVariable>(owner.first) &&
              !notCaptured(owner.first, &TLI))
            return false;
      continue;
    }
    return false;
  }
  return true;
}

bool PrivateGraphAnalysis::allocatorLeavesFieldsUninitialized(
    CallBase *CB, TargetLibraryInfo &TLI) {
  auto name = getFuncNameFromCall(CB);
  if (name == "julia.gc_alloc_obj" || name == "jl_gc_alloc_typed" ||
      name == "ijl_gc_alloc_typed")
    return true;
  if (name == "swift_allocObject" || name == "enzyme_allocator" ||
      name == "__size_returning_new_experiment" ||
      name == "_mlir_memref_to_llvm_alloc")
    return false;
  if (shadowHandlers.find(name) != shadowHandlers.end())
    return false;
  return isAllocationFunction(name, TLI);
}

PrivateGraphAnalysis::PrivateGraphAnalysis(
    Function &F, TargetLibraryInfo &TLI, const std::vector<bool> &private_args,
    TypeResults *TR)
    : F(F), TLI(TLI), private_args(private_args), TR(TR) {}

const SmallPtrSet<BasicBlock *, 4> &
PrivateGraphAnalysis::unreachableBlocks(Function *Fn) {
  auto found = unreachable.find(Fn);
  if (found == unreachable.end())
    found = unreachable.emplace(Fn, getGuaranteedUnreachable(Fn)).first;
  return found->second;
}

bool PrivateGraphAnalysis::isAbsorbable(Value *obj, Function *Fn) {
  if (auto AI = dyn_cast<AllocaInst>(obj))
    return AI->getFunction() == Fn;
  auto CB = dyn_cast<CallBase>(obj);
  if (!CB || CB->getFunction() != Fn)
    return false;
  // Julia's runtime allocators initialize the other fields of the objects
  // they allocate, but only with the data those objects own.
  if (isJuliaMemoryAllocation(CB) || isJuliaArrayAllocation(CB))
    return true;
  return isAllocationCall(CB, TLI) &&
         allocatorLeavesFieldsUninitialized(CB, TLI);
}

bool PrivateGraphAnalysis::copyCannotHoldPointer(Value *ptr, Value *len,
                                                 TypeResults *TR) {
  size_t size = 0;
  if (auto CI = dyn_cast_or_null<ConstantInt>(len))
    size = CI->getZExtValue();
  if (TR) {
    auto TT = TR->query(ptr);
    if (TT[{-1}] == BaseType::Pointer && typeTreeHasNoPointer(TT.Data0(), size))
      return true;
  }
  if (auto A = dyn_cast<Argument>(ptr)) {
    auto attr = A->getParent()->getAttributes().getAttributeAtIndex(
        A->getArgNo() + AttributeList::FirstArgIndex, "enzyme_type");
    if (attr.isValid()) {
      auto TT = TypeTree::parse(attr.getValueAsString(), ptr->getContext());
      if (TT[{-1}] == BaseType::Pointer &&
          typeTreeHasNoPointer(TT.Data0(), size))
        return true;
    }
  }
  if (auto I = dyn_cast<Instruction>(ptr))
    if (auto MD = I->getMetadata("enzyme_type")) {
      auto TT = TypeTree::fromMD(MD);
      if (TT[{-1}] == BaseType::Pointer &&
          typeTreeHasNoPointer(TT.Data0(), size))
        return true;
    }
  return false;
}

/// The computation of one graph in one function: the closure of the pointers
/// into it, with the checks of the privacy invariants.
struct PrivateGraphAnalysis::Work {
  PrivateGraphAnalysis &PGA;
  Function &Fn;
  /// Type information for Fn, if it is the function being analyzed.
  TypeResults *TR;
  const SmallPtrSet<BasicBlock *, 4> &unreachable;
  /// The arguments of Fn that are local objects of its caller, whose own
  /// memory the caller lets Fn write.
  const std::vector<bool> *localArgs;
  /// Whether pointers into the graph may flow into other arguments, to be
  /// reported, rather than making the graph not private.
  bool allowFlows;

  Graph &G;
  bool ok = true;
  bool returned = false;
  SmallVector<unsigned, 2> flowsToArgs;
  SmallVector<Value *, 16> todo;
  // Pending checks, decided once the closure is known.
  SmallVector<StoreInst *, 8> pointerStores;
  SmallVector<StoreInst *, 8> escapingStores;
  SmallVector<MemTransferInst *, 4> copiesIn;
  SmallVector<MemTransferInst *, 4> copiesOut;
  SmallPtrSet<CallBase *, 8> calls;
  SmallPtrSet<Value *, 8> acceptedValues;
  /// The summaries of the calls that received pointers into the graph.
  DenseMap<CallBase *, Summary> callSummaries;
  /// The pending checks the last round rejected. They are only failures once
  /// a round adds nothing to the graph: a store of a pointer may be accepted
  /// once the object it was loaded from is absorbed.
  SmallVector<std::pair<const char *, Value *>, 4> rejections;

  void reject(const char *reason, Value *V) {
    rejections.emplace_back(reason, V);
  }

  Work(PrivateGraphAnalysis &PGA, Function &Fn, TypeResults *TR,
       const std::vector<bool> *localArgs, bool allowFlows, Graph &G)
      : PGA(PGA), Fn(Fn), TR(TR), unreachable(PGA.unreachableBlocks(&Fn)),
        localArgs(localArgs), allowFlows(allowFlows), G(G) {}

  void fail(const Twine &reason, Value *V) {
    if (ok && EnzymePrintPerf) {
      if (auto I = dyn_cast<Instruction>(V))
        EmitWarning("PrivateGraph", *I, "Graph of ", *G.root, " in ",
                    Fn.getName(), " is not private: ", reason, " ", *V);
      else
        EmitWarning("PrivateGraph", Fn, "Graph of ", *G.root, " in ",
                    Fn.getName(), " is not private: ", reason, " ", *V);
    }
    ok = false;
  }

  void push(Value *V) {
    if (!G.values.count(V))
      todo.push_back(V);
  }

  void absorb(Value *obj) {
    if (G.objects.insert(obj).second)
      push(obj);
  }

  /// Whether the memory of a non-graph argument may legitimately receive
  /// pointers into the graph: reported to the caller as a flow.
  bool flowTo(Argument *A) {
    if (!allowFlows)
      return false;
    unsigned no = A->getArgNo();
    if (!llvm::is_contained(flowsToArgs, no))
      flowsToArgs.push_back(no);
    return true;
  }

  /// Whether the memory at ptr may belong to the graph, so that pointers into
  /// the graph may be stored or copied there and its contents copied into the
  /// graph: ptr points into the graph; into a local object, which then joins
  /// the graph; into memory a pointer loaded from such an object points to
  /// (the data a fresh Julia Memory owns); or into another argument we may
  /// report.
  bool claimMemory(Value *ptr, unsigned depth = 0) {
    if (G.values.count(ptr))
      return true;
    if (depth > 8)
      return false;
    for (auto base : getBaseObjects(ptr)) {
      if (G.values.count(base) || G.objects.count(base))
        continue;
      if (PGA.isAbsorbable(base, &Fn)) {
        absorb(base);
        continue;
      }
      if (auto LI = dyn_cast<LoadInst>(base)) {
        if (claimMemory(LI->getPointerOperand(), depth + 1))
          continue;
        return false;
      }
      if (depth == 0)
        if (auto A = dyn_cast<Argument>(base))
          if (flowTo(A))
            continue;
      return false;
    }
    return true;
  }

  /// Whether an integer (or vector of integers) V stored into the graph may
  /// be a pointer in disguise: cast from one, or loaded from memory outside
  /// the graph.
  bool integerMayBePointer(Value *V, SmallPtrSetImpl<Value *> &seen,
                           unsigned depth) {
    if (isa<Constant>(V))
      return false;
    if (!seen.insert(V).second)
      return false;
    if (depth > 16)
      return true;
    if (cannotHoldPointer(V, TR))
      return false;
    if (isa<Argument>(V))
      return true;
    auto I = dyn_cast<Instruction>(V);
    if (!I)
      return true;
    if (isa<PtrToIntInst>(I))
      return true;
    if (auto LI = dyn_cast<LoadInst>(I))
      return !G.values.count(LI->getPointerOperand());
    if (isa<CmpInst>(I) || isa<FPToSIInst>(I) || isa<FPToUIInst>(I))
      return false;
    if (isa<BinaryOperator>(I) || isa<UnaryOperator>(I) || isa<CastInst>(I) ||
        isa<PHINode>(I) || isa<SelectInst>(I) || isa<ExtractValueInst>(I) ||
        isa<InsertValueInst>(I) || isa<ExtractElementInst>(I) ||
        isa<InsertElementInst>(I) || isa<ShuffleVectorInst>(I)) {
      for (auto &op : I->operands()) {
        if (op->getType()->isPointerTy())
          return true;
        if (isa<BasicBlock>(op.get()))
          continue;
        if (integerMayBePointer(op, seen, depth + 1))
          return true;
      }
      return false;
    }
    if (auto CB = dyn_cast<CallBase>(I)) {
      // A pure function of non-pointer inputs cannot produce a pointer.
      if (isa<IntrinsicInst>(CB)) {
        for (auto &arg : CB->args())
          if (arg->getType()->isPointerTy())
            return true;
        return false;
      }
      return true;
    }
    return true;
  }

  /// Whether a value stored into the graph may be kept there: it points into
  /// the graph, is null, cannot hold a pointer, or is a local object (or a
  /// choice among such values), which then joins the graph.
  bool acceptStoredValue(Value *V, unsigned depth = 0) {
    if (G.values.count(V) || acceptedValues.count(V))
      return true;
    if (isa<ConstantPointerNull>(V) || isa<UndefValue>(V) ||
        isa<ConstantAggregateZero>(V))
      return true;
    if (isEmptyMemorySingleton(V))
      return true;
    if (!typeHasPointer(V->getType())) {
      SmallPtrSet<Value *, 8> seen;
      return !integerMayBePointer(V, seen, 0);
    }
    if (cannotHoldPointer(V, TR))
      return true;
    if (depth > 8)
      return false;
    if (PGA.isAbsorbable(V, &Fn)) {
      absorb(V);
      return true;
    }
    acceptedValues.insert(V);
    bool res = false;
    if (auto PN = dyn_cast<PHINode>(V)) {
      res = true;
      for (auto &in : PN->incoming_values())
        if (!acceptStoredValue(in, depth + 1)) {
          res = false;
          break;
        }
    } else if (auto SI = dyn_cast<SelectInst>(V)) {
      res = acceptStoredValue(SI->getTrueValue(), depth + 1) &&
            acceptStoredValue(SI->getFalseValue(), depth + 1);
    } else if (auto EV = dyn_cast<ExtractValueInst>(V)) {
      res = acceptStoredValue(EV->getAggregateOperand(), depth + 1);
    } else if (auto IV = dyn_cast<InsertValueInst>(V)) {
      res = acceptStoredValue(IV->getAggregateOperand(), depth + 1) &&
            acceptStoredValue(IV->getInsertedValueOperand(), depth + 1);
    } else if (auto CI = dyn_cast<CastInst>(V)) {
      res = CI->getSrcTy()->isPointerTy() &&
            acceptStoredValue(CI->getOperand(0), depth + 1);
    }
    if (res) {
      // The value points into the graph: its uses must be checked too.
      push(V);
    } else {
      acceptedValues.erase(V);
    }
    return res;
  }

  /// Follows the users of V, a pointer into the graph (or a value holding
  /// one), recording what must be checked once the closure is known.
  void visit(Value *V) {
    for (auto U : V->users()) {
      auto I = dyn_cast<Instruction>(U);
      if (!I) {
        fail("used by a non-instruction", U);
        continue;
      }
      if (I->getFunction() != &Fn || unreachable.count(I->getParent()))
        continue;
      if (isa<ICmpInst>(I))
        continue;
      if (isa<PtrToIntInst>(I)) {
        fail("cast to an integer by", I);
        continue;
      }
      if (isa<GetElementPtrInst>(I) || isa<BitCastInst>(I) ||
          isa<AddrSpaceCastInst>(I) || isa<PHINode>(I) ||
          isa<ExtractValueInst>(I) || isa<InsertValueInst>(I)) {
        push(I);
        continue;
      }
      if (auto SI = dyn_cast<SelectInst>(I)) {
        if (SI->getTrueValue() == V || SI->getFalseValue() == V)
          push(I);
        continue;
      }
      if (auto LI = dyn_cast<LoadInst>(I)) {
        if (typeHasPointer(LI->getType()))
          push(LI);
        continue;
      }
      if (auto SI = dyn_cast<StoreInst>(I)) {
        if (SI->getPointerOperand() == V)
          pointerStores.push_back(SI);
        if (SI->getValueOperand() == V)
          escapingStores.push_back(SI);
        continue;
      }
      if (auto RMW = dyn_cast<AtomicRMWInst>(I)) {
        if (RMW->getValOperand() == V) {
          fail("exchanged into memory by", I);
          continue;
        }
        if (typeHasPointer(RMW->getValOperand()->getType()))
          fail("written with a pointer by", I);
        continue;
      }
      if (auto CX = dyn_cast<AtomicCmpXchgInst>(I)) {
        if (CX->getNewValOperand() == V || CX->getCompareOperand() == V) {
          fail("exchanged into memory by", I);
          continue;
        }
        if (typeHasPointer(CX->getNewValOperand()->getType()))
          fail("written with a pointer by", I);
        continue;
      }
      if (auto MTI = dyn_cast<MemTransferInst>(I)) {
        if (MTI->getRawDest() == V)
          copiesIn.push_back(MTI);
        if (MTI->getRawSource() == V)
          copiesOut.push_back(MTI);
        continue;
      }
      if (isa<MemSetInst>(I))
        continue;
      if (isa<ReturnInst>(I)) {
        returned = true;
        continue;
      }
      if (auto CB = dyn_cast<CallBase>(I)) {
        if (CB->getCalledOperand() == V) {
          fail("called by", I);
          continue;
        }
        if (CB->isLifetimeStartOrEnd() || isDeallocationCall(CB, PGA.TLI) ||
            isBenignCall(getFuncNameFromCall(CB)) || CB->doesNotReturn())
          continue;
        if (isPointerPassThrough(CB)) {
          push(CB);
          continue;
        }
        if (isa<IntrinsicInst>(CB)) {
          if (CB->getType()->isPointerTy())
            push(CB);
          else if (CB->mayWriteToMemory())
            fail("passed to the intrinsic", I);
          continue;
        }
        calls.insert(CB);
        continue;
      }
      fail("used by", I);
    }
  }

  /// Checks a call that received pointers into the graph, with the closure
  /// known so far. Returns whether anything was added to the graph.
  bool checkCall(CallBase *CB) {
    bool changed = false;
    std::vector<bool> graphArgs(CB->arg_size(), false);
    std::vector<bool> localArgsOfCall(CB->arg_size(), false);
    bool any = false;
    for (unsigned i = 0; i < CB->arg_size(); ++i) {
      auto arg = CB->getArgOperand(i);
      if (G.values.count(arg)) {
        graphArgs[i] = any = true;
        continue;
      }
      if (!arg->getType()->isPointerTy())
        continue;
      localArgsOfCall[i] = PGA.isLocalMemory(arg, &Fn, /*uncaptured*/ true) ||
                           isLocalArgument(arg, localArgs);
    }
    if (!any)
      return false;
    auto name = getFuncNameFromCall(CB);
    if (extractBLAS(name)) {
      // BLAS routines write only floating point data through their output
      // arguments and keep no pointer.
      callSummaries[CB] = Summary{true, false, true, {}};
      return false;
    }
    auto Callee = getFunctionFromCall(CB);
    if (Callee && !Callee->empty() &&
        Callee->getCallingConv() == CB->getCallingConv() &&
        Callee->arg_size() == CB->arg_size()) {
      auto S = PGA.summarize(Callee, graphArgs, localArgsOfCall);
      callSummaries[CB] = S;
      if (!S.ok) {
        reject("passed to", CB);
        return false;
      }
      for (auto k : S.flowsToArgs) {
        auto arg = CB->getArgOperand(k);
        if (G.values.count(arg))
          continue;
        for (auto base : getBaseObjects(arg)) {
          if (G.values.count(base) || G.objects.count(base))
            continue;
          if (PGA.isAbsorbable(base, &Fn)) {
            absorb(base);
            changed = true;
            continue;
          }
          if (auto A = dyn_cast<Argument>(base))
            if (flowTo(A))
              continue;
          reject("passed to a call storing pointers into it elsewhere", CB);
        }
      }
      if (S.returned && !cannotHoldPointer(CB, TR)) {
        if (!G.values.count(CB)) {
          push(CB);
          changed = true;
        }
      }
      return changed;
    }
    // A callee without a body: only its attributes tell what it does.
    // Reading-only callees may hand back a pointer they were passed.
    if (CB->onlyReadsMemory() || isReadOnlyOrThrow(CB)) {
      callSummaries[CB] = Summary{true, true, true, {}};
      if (!cannotHoldPointer(CB, TR) && !G.values.count(CB)) {
        push(CB);
        return true;
      }
      return false;
    }
    // A callee accessing only argument memory writes nothing a pointer
    // loaded from the graph points to; the pointers it is passed must be
    // neither written through nor kept.
    if (CB->onlyAccessesArgMemory() ||
        CB->onlyAccessesInaccessibleMemOrArgMem()) {
      bool fine = true;
      for (unsigned i = 0; i < CB->arg_size(); ++i)
        if (graphArgs[i] && (!isNoCapture(CB, i) || !isReadOnly(CB, i)))
          fine = false;
      if (fine) {
        callSummaries[CB] = Summary{true, false, false, {}};
        return false;
      }
    }
    reject("passed to the unknown call", CB);
    return false;
  }

  /// Decides the pending checks. Returns whether anything was added to the
  /// graph, in which case they must be decided again.
  bool decide() {
    bool changed = false;
    rejections.clear();
    for (auto SI : pointerStores) {
      auto V = SI->getValueOperand();
      size_t before = todo.size();
      if (!acceptStoredValue(V))
        reject("stores a pointer from outside the graph", SI);
      changed |= todo.size() != before;
    }
    for (auto SI : escapingStores) {
      size_t before = todo.size();
      if (!claimMemory(SI->getPointerOperand()))
        reject("stores a pointer into the graph outside it", SI);
      changed |= todo.size() != before;
    }
    for (auto MTI : copiesIn) {
      auto src = MTI->getRawSource();
      size_t before = todo.size();
      if (!PGA.copyCannotHoldPointer(src, MTI->getLength(), TR) &&
          !claimMemory(src))
        reject("copies memory from outside the graph into it", MTI);
      changed |= todo.size() != before;
    }
    for (auto MTI : copiesOut) {
      size_t before = todo.size();
      if (!PGA.copyCannotHoldPointer(MTI->getRawSource(), MTI->getLength(),
                                     TR) &&
          !claimMemory(MTI->getRawDest()))
        reject("copies memory of the graph outside it", MTI);
      changed |= todo.size() != before;
    }
    for (auto CB : calls)
      changed |= checkCall(CB);
    return changed;
  }

  /// Whether Fn writes only memory of the graph, local objects of its own,
  /// and the memory of the arguments marked local by the caller.
  bool writesOnlyGraph() {
    for (auto &BB : Fn) {
      if (unreachable.count(&BB))
        continue;
      for (auto &I : BB) {
        if (!I.mayWriteToMemory() || isa<FenceInst>(I))
          continue;
        SmallVector<Value *, 2> ptrs;
        if (!PGA.writtenPointers(&I, ptrs, &G.values, &Fn, localArgs)) {
          if (EnzymePrintPerf)
            EmitWarning("PrivateGraph", I, "Graph of ", *G.root, " in ",
                        Fn.getName(), " may be written around by ", I);
          return false;
        }
        for (auto ptr : ptrs) {
          if (G.values.count(ptr) ||
              PGA.isLocalMemory(ptr, &Fn, /*uncaptured*/ false) ||
              isLocalArgument(ptr, localArgs))
            continue;
          bool inGraph = true;
          for (auto base : getBaseObjects(ptr))
            if (!G.values.count(base) && !G.objects.count(base))
              inGraph = false;
          if (inGraph)
            continue;
          if (EnzymePrintPerf)
            EmitWarning("PrivateGraph", I, "Graph of ", *G.root, " in ",
                        Fn.getName(), " may be written around through ", *ptr,
                        " by ", I);
          return false;
        }
      }
    }
    return true;
  }

  void run() {
    while (ok) {
      while (!todo.empty()) {
        auto V = todo.pop_back_val();
        if (!G.values.insert(V).second)
          continue;
        visit(V);
      }
      // The pending checks are decided against the closure so far; what they
      // absorb into the graph may let a later round accept what this one
      // rejected, so only the rejections of a round that adds nothing count.
      if (decide())
        continue;
      for (auto &r : rejections)
        fail(r.first, r.second);
      break;
    }
  }
};

bool PrivateGraphAnalysis::writtenPointers(Instruction *I,
                                           SmallVectorImpl<Value *> &ptrs,
                                           const DenseSet<Value *> *graphValues,
                                           Function *Fn,
                                           const std::vector<bool> *localArgs) {
  // An atomic load is said to write memory, but it writes nothing.
  if (isa<LoadInst>(I) || isa<FenceInst>(I))
    return true;
  if (auto SI = dyn_cast<StoreInst>(I)) {
    ptrs.push_back(SI->getPointerOperand());
    return true;
  }
  if (auto RMW = dyn_cast<AtomicRMWInst>(I)) {
    ptrs.push_back(RMW->getPointerOperand());
    return true;
  }
  if (auto CX = dyn_cast<AtomicCmpXchgInst>(I)) {
    ptrs.push_back(CX->getPointerOperand());
    return true;
  }
  if (auto MI = dyn_cast<MemIntrinsic>(I)) {
    ptrs.push_back(MI->getRawDest());
    return true;
  }
  auto CB = dyn_cast<CallBase>(I);
  if (!CB)
    return false;
  if (CB->isLifetimeStartOrEnd() || CB->doesNotReturn() ||
      isDeallocationCall(CB, TLI) || isAllocationCall(CB, TLI) ||
      isDebugFunction(CB->getCalledFunction()))
    return true;
  auto name = getFuncNameFromCall(CB);
  if (isBenignCall(name) || isCertainPrint(name) || isMemFreeLibMFunction(name))
    return true;
  // Unless it throws, a read-only-or-throw call writes only memory it
  // allocated; a local one also its sret-like arguments.
  if (CB->onlyReadsMemory() || isReadOnlyOrThrow(CB))
    return true;
  if (isLocalReadOnlyOrThrow(CB)) {
    for (unsigned i = 0; i < CB->arg_size(); ++i) {
      auto arg = CB->getArgOperand(i);
      if (!arg->getType()->isPointerTy() || isReadOnly(CB, i))
        continue;
      ptrs.push_back(arg);
    }
    return true;
  }
  // BLAS routines write only through their non-readonly pointer arguments.
  if (extractBLAS(name)) {
    for (unsigned i = 0; i < CB->arg_size(); ++i) {
      auto arg = CB->getArgOperand(i);
      if (!arg->getType()->isPointerTy() || isReadOnly(CB, i))
        continue;
      ptrs.push_back(arg);
    }
    return true;
  }
  if (CB->onlyAccessesArgMemory() ||
      CB->onlyAccessesInaccessibleMemOrArgMem()) {
    for (unsigned i = 0; i < CB->arg_size(); ++i) {
      auto arg = CB->getArgOperand(i);
      if (!arg->getType()->isPointerTy() || isReadOnly(CB, i))
        continue;
      ptrs.push_back(arg);
    }
    return true;
  }
  if (!graphValues)
    return false;
  // A callee with a body: its summary says whether it writes only the graph
  // memory, its own locals and the caller's local objects it was passed.
  auto Callee = getFunctionFromCall(CB);
  if (!Callee || Callee->empty() ||
      Callee->getCallingConv() != CB->getCallingConv() ||
      Callee->arg_size() != CB->arg_size())
    return false;
  std::vector<bool> graphArgs(CB->arg_size(), false);
  std::vector<bool> localArgsOfCall(CB->arg_size(), false);
  for (unsigned i = 0; i < CB->arg_size(); ++i) {
    auto arg = CB->getArgOperand(i);
    if (graphValues->count(arg)) {
      graphArgs[i] = true;
      ptrs.push_back(arg);
      continue;
    }
    if (!arg->getType()->isPointerTy())
      continue;
    bool local = isLocalMemory(arg, Fn, /*uncaptured*/ true) ||
                 isLocalArgument(arg, localArgs);
    localArgsOfCall[i] = local;
    if (local)
      ptrs.push_back(arg);
  }
  auto S = summarize(Callee, graphArgs, localArgsOfCall);
  return S.writesOnlyGraph;
}

PrivateGraphAnalysis::Summary
PrivateGraphAnalysis::summarize(Function *Callee,
                                const std::vector<bool> &graphArgs,
                                const std::vector<bool> &localArgs) {
  auto key = std::make_tuple(Callee, graphArgs, localArgs);
  auto found = summaries.find(key);
  if (found != summaries.end())
    return found->second;
  // Recursion: assume the worst for the inner call.
  summaries[key] = Summary();
  Graph G;
  G.root = Callee;
  Work W(*this, *Callee, nullptr, &localArgs, /*allowFlows*/ true, G);
  for (auto &arg : Callee->args())
    if (arg.getArgNo() < graphArgs.size() && graphArgs[arg.getArgNo()]) {
      if (G.root == Callee)
        G.root = &arg;
      G.objects.insert(&arg);
      W.push(&arg);
    }
  W.run();
  Summary S;
  S.ok = W.ok;
  S.returned = W.returned;
  S.flowsToArgs = W.flowsToArgs;
  S.writesOnlyGraph = W.writesOnlyGraph();
  summaries[key] = S;
  return S;
}

PrivateGraphAnalysis::Graph *PrivateGraphAnalysis::graphOfRoot(Value *root) {
  auto found = objectGraphs.find(root);
  if (found != objectGraphs.end())
    return found->second;
  if (auto A = dyn_cast<Argument>(root)) {
    if (A->getParent() != &F || A->getArgNo() >= private_args.size() ||
        !private_args[A->getArgNo()])
      return objectGraphs[root] = nullptr;
  } else if (!isAbsorbable(root, &F)) {
    return objectGraphs[root] = nullptr;
  }
  objectGraphs[root] = nullptr;
  auto G = std::make_unique<Graph>();
  G->root = root;
  G->objects.insert(root);
  Work W(*this, F, TR, nullptr, /*allowFlows*/ false, *G);
  W.push(root);
  W.run();
  G->isPrivate = W.ok;
  G->returned = W.returned;
  Graph *res = G->isPrivate ? G.get() : nullptr;
  for (auto obj : G->objects)
    objectGraphs[obj] = res;
  graphs.push_back(std::move(G));
  return res;
}

PrivateGraphAnalysis::Graph *PrivateGraphAnalysis::graphOf(Value *V) {
  if (!EnzymeJuliaAddrLoad)
    return nullptr;
  SmallVector<Value *, 4> todo = {V};
  SmallPtrSet<Value *, 8> seen;
  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    for (auto base : getBaseObjects(cur)) {
      auto found = objectGraphs.find(base);
      if (found != objectGraphs.end()) {
        if (found->second && found->second->values.count(V))
          return found->second;
        continue;
      }
      if (isa<Argument>(base) || isa<AllocaInst>(base) || isa<CallBase>(base)) {
        auto G = graphOfRoot(base);
        if (G && G->values.count(V))
          return G;
        continue;
      }
      if (auto LI = dyn_cast<LoadInst>(base))
        todo.push_back(LI->getPointerOperand());
    }
  }
  return nullptr;
}

bool PrivateGraphAnalysis::isForeignTo(Value *V, Graph &G) {
  SmallVector<Value *, 4> todo = {V};
  SmallPtrSet<Value *, 8> seen;
  while (!todo.empty()) {
    auto cur = todo.pop_back_val();
    if (!seen.insert(cur).second)
      continue;
    if (G.values.count(cur) || G.objects.count(cur))
      return false;
    for (auto base : getBaseObjects(cur)) {
      if (G.values.count(base) || G.objects.count(base))
        return false;
      if (isa<Argument>(base) || isa<GlobalValue>(base) ||
          isa<ConstantPointerNull>(base) || isa<UndefValue>(base))
        continue;
      if (isa<AllocaInst>(base) || isAllocationCall(base, TLI))
        continue;
      if (auto LI = dyn_cast<LoadInst>(base)) {
        todo.push_back(LI->getPointerOperand());
        continue;
      }
      return false;
    }
  }
  return true;
}

PrivateGraphAnalysis::Graph *
PrivateGraphAnalysis::writesOnlyGraph(Instruction *I,
                                      SmallVectorImpl<Value *> *localWrites) {
  if (!EnzymeJuliaAddrLoad)
    return nullptr;
  // Whether every pointer written through points into G or an uncaptured
  // local object, collecting the latter.
  auto confined = [&](Graph *G, ArrayRef<Value *> ptrs) {
    if (localWrites)
      localWrites->clear();
    for (auto ptr : ptrs) {
      if (G->values.count(ptr))
        continue;
      if (isLocalMemory(ptr, &F, /*uncaptured*/ true, /*freshData*/ false)) {
        if (localWrites)
          localWrites->push_back(ptr);
        continue;
      }
      auto PG = graphOf(ptr);
      if (PG != G)
        return false;
    }
    return true;
  };
  SmallVector<Value *, 2> ptrs;
  if (auto CB = dyn_cast<CallBase>(I)) {
    // The arguments of a call with a body are judged by its summary, which
    // needs the graph they point into first. The arguments may point into
    // several private graphs (a view's indices on the stack, say, besides the
    // array it views): the call is confined to the one it writes into.
    SmallVector<Graph *, 2> candidates;
    for (auto &arg : CB->args())
      if (arg->getType()->isPointerTy())
        if (auto AG = graphOf(arg))
          if (!llvm::is_contained(candidates, AG))
            candidates.push_back(AG);
    for (auto G : candidates) {
      ptrs.clear();
      if (writtenPointers(I, ptrs, &G->values, &F, nullptr) &&
          confined(G, ptrs))
        return G;
      if (EnzymePrintPerf)
        EmitWarning("PrivateGraph", *I, "Call not confined to graph of ",
                    *G->root, ": ", *I);
    }
    return nullptr;
  }
  if (!writtenPointers(I, ptrs, nullptr, &F, nullptr))
    return nullptr;
  Graph *G = nullptr;
  if (localWrites)
    localWrites->clear();
  for (auto ptr : ptrs) {
    if (auto PG = graphOf(ptr)) {
      if (G && G != PG)
        return nullptr;
      G = PG;
      continue;
    }
    if (!isLocalMemory(ptr, &F, /*uncaptured*/ true, /*freshData*/ false))
      return nullptr;
    if (localWrites)
      localWrites->push_back(ptr);
  }
  return G;
}

bool PrivateGraphAnalysis::cannotReach(Instruction *I, Value *ptr) {
  if (!EnzymeJuliaAddrLoad)
    return false;
  SmallVector<Value *, 2> localWrites;
  if (auto G = writesOnlyGraph(I, &localWrites))
    if (isForeignTo(ptr, *G)) {
      // The uncaptured local objects I also writes are reached only from
      // pointers derived from them: ptr must not be one.
      bool toLocal = false;
      for (auto base : getBaseObjects(ptr))
        for (auto local : localWrites)
          if (getBaseObjects(local).count(base))
            toLocal = true;
      if (!toLocal)
        return true;
    }
  if (auto G = graphOf(ptr)) {
    SmallVector<Value *, 2> ptrs;
    if (!writtenPointers(I, ptrs, nullptr, &F, nullptr))
      return false;
    for (auto p : ptrs)
      if (!isForeignTo(p, *G))
        return false;
    return true;
  }
  return false;
}

bool PrivateGraphAnalysis::isPrivateCallArgument(CallInst *call, unsigned i) {
  if (!EnzymeJuliaAddrLoad)
    return false;
  auto arg = call->getArgOperand(i);
  if (!arg->getType()->isPointerTy())
    return false;
  auto G = graphOf(arg);
  if (!G)
    return false;
  for (unsigned j = 0; j < call->arg_size(); ++j) {
    if (j == i)
      continue;
    auto other = call->getArgOperand(j);
    if (!other->getType()->isPointerTy())
      continue;
    if (!isForeignTo(other, *G))
      return false;
  }
  return true;
}

PrivateGraphAnalysis::Origin PrivateGraphAnalysis::deepOrigin(Value *V) {
  auto found = origins.find(V);
  if (found != origins.end())
    return found->second;
  Origin O;
  if (!originsInProgress.insert(V).second)
    return O;
  auto merge = [&](const Origin &other) {
    for (auto A : other.args)
      if (!llvm::is_contained(O.args, A))
        O.args.push_back(A);
    for (auto G : other.graphs)
      if (!llvm::is_contained(O.graphs, G))
        O.graphs.push_back(G);
    O.unknown |= other.unknown;
  };
  if (auto G = graphOf(V)) {
    if (auto A = dyn_cast<Argument>(G->root))
      O.args.push_back(A);
    else
      O.graphs.push_back(G);
  } else {
    for (auto base : getBaseObjects(V)) {
      if (O.unknown)
        break;
      if (auto A = dyn_cast<Argument>(base)) {
        if (!llvm::is_contained(O.args, A))
          O.args.push_back(A);
        continue;
      }
      if (auto LI = dyn_cast<LoadInst>(base)) {
        merge(deepOrigin(LI->getPointerOperand()));
        continue;
      }
      if (auto EV = dyn_cast<ExtractValueInst>(base)) {
        merge(deepOrigin(EV->getAggregateOperand()));
        continue;
      }
      if (auto IV = dyn_cast<InsertValueInst>(base)) {
        merge(deepOrigin(IV->getAggregateOperand()));
        merge(deepOrigin(IV->getInsertedValueOperand()));
        continue;
      }
      if (isa<ConstantPointerNull>(base) || isa<UndefValue>(base) ||
          isStateCall(base))
        continue;
      if (auto GV = dyn_cast<GlobalVariable>(base)) {
        if (!GV->isConstant())
          O.unknown = true;
        continue;
      }
      if (isa<AllocaInst>(base) ||
          (isAllocationCall(base, TLI) && notCaptured(base, &TLI))) {
        // The memory a pointer loaded from the object points to is reached
        // from wherever the pointers stored into the object came from.
        SmallVector<Value *, 4> todo = {base};
        SmallPtrSet<Value *, 8> seen;
        while (!todo.empty() && !O.unknown) {
          auto cur = todo.pop_back_val();
          if (!seen.insert(cur).second)
            continue;
          for (auto U : cur->users()) {
            auto I = dyn_cast<Instruction>(U);
            if (!I) {
              O.unknown = true;
              break;
            }
            if (unreachableBlocks(I->getFunction()).count(I->getParent()))
              continue;
            if (isa<GetElementPtrInst>(I) || isa<CastInst>(I) ||
                isa<PHINode>(I) || isa<SelectInst>(I)) {
              if (I->getType()->isPointerTy())
                todo.push_back(I);
              continue;
            }
            if (auto SI = dyn_cast<StoreInst>(I)) {
              if (SI->getPointerOperand() == cur) {
                auto val = SI->getValueOperand();
                if (val == cur)
                  continue;
                if (!cannotHoldPointer(val, TR) &&
                    !isa<ConstantPointerNull>(val) && !isa<UndefValue>(val)) {
                  if (val->getType()->isPointerTy())
                    merge(deepOrigin(val));
                  else
                    O.unknown = true;
                }
              }
              continue;
            }
            if (auto MTI = dyn_cast<MemTransferInst>(I)) {
              if (MTI->getRawDest() == cur &&
                  !copyCannotHoldPointer(MTI->getRawSource(), MTI->getLength(),
                                         TR))
                merge(deepOrigin(MTI->getRawSource()));
              continue;
            }
            if (isa<MemSetInst>(I) || isa<LoadInst>(I) || isa<ICmpInst>(I))
              continue;
            if (auto CB = dyn_cast<CallBase>(I)) {
              if (CB->isLifetimeStartOrEnd() || isDeallocationCall(CB, TLI) ||
                  isBenignCall(getFuncNameFromCall(CB)) || CB->doesNotReturn())
                continue;
              bool writes = false;
              for (unsigned i = 0; i < CB->arg_size(); ++i)
                if (CB->getArgOperand(i) == cur && !isReadOnly(CB, i))
                  writes = true;
              if (writes)
                O.unknown = true;
              continue;
            }
            O.unknown = true;
            break;
          }
        }
        continue;
      }
      O.unknown = true;
    }
  }
  originsInProgress.erase(V);
  origins[V] = O;
  return O;
}
