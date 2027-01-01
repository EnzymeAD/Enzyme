//===- SiteImage.cpp - what a strategy is materialized in -----------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Core/SiteImage.h"
#include "Core/Technique.h"

#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instruction.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/ValueMapper.h"

#include <cassert>

using namespace llvm;

namespace poseidon {

SiteImage SiteImage::copyOf(SiteState &Site) {
  SiteImage Image(Site);
  Image.Copy = std::make_unique<CopyState>();
  CopyState &C = *Image.Copy;
  ValueToValueMapTy VMap;
  C.F = CloneFunction(Site.F, VMap);
  C.F->setName(Site.F->getName() + "_priced");
  for (Argument &A : Site.F->args())
    C.Values[&A] = VMap.lookup(&A);
  for (BasicBlock &BB : *Site.F)
    C.Values[&BB] = VMap.lookup(&BB);
  for (Instruction &I : instructions(*Site.F))
    C.Values[&I] = VMap.lookup(&I);

  C.Graph.F = C.F;
  for (const auto &[V, N] : Site.valueToNodeMap) {
    FPNode *Mine;
    if (auto *LL = dyn_cast<FPLLValue>(N)) {
      auto *Own = C.Graph.create<FPLLValue>(*LL);
      Own->value = LL->value ? Image.of(LL->value) : nullptr;
      Mine = Own;
    } else {
      Mine = C.Graph.create<FPConst>(*cast<FPConst>(N));
    }
    C.Nodes[N] = Mine;
    C.Graph.valueToNodeMap[Image.of(V)] = Mine;
  }
  for (auto [Theirs, Mine] : C.Nodes)
    for (FPNode *&Operand : Mine->operands) {
      assert(C.Nodes.count(Operand) && "an operand is a value with a node");
      Operand = C.Nodes.lookup(Operand);
    }
  for (const auto &[Symbol, V] : Site.symbolToValueMap)
    C.Graph.symbolToValueMap[Symbol] = Image.of(V);

  for (const Subgraph &SG : Site.subgraphs) {
    Subgraph &Mine = C.Subgraphs.emplace_back();
    for (Value *V : SG.inputs)
      Mine.inputs.insert(Image.of(V));
    for (Instruction *I : SG.outputs)
      Mine.outputs.insert(cast<Instruction>(Image.of(I)));
    for (Instruction *I : SG.operations)
      Mine.operations.insert(cast<Instruction>(Image.of(I)));
    Mine.outputsRewritten = SG.outputsRewritten;
    Mine.errorSum = SG.errorSum;
  }
  return Image;
}

SiteImage::~SiteImage() {
  if (Copy)
    Copy->F->eraseFromParent();
}

Function &SiteImage::function() const { return Copy ? *Copy->F : *Site.F; }

Function &SiteImage::siteFunction() const { return *Site.F; }

FPGraph &SiteImage::graph() {
  if (Copy)
    return Copy->Graph;
  return Site;
}

MutableArrayRef<Subgraph> SiteImage::subgraphs() {
  if (Copy)
    return Copy->Subgraphs;
  return Site.subgraphs;
}

Subgraph &SiteImage::of(const Subgraph &SG) {
  const size_t Index = &SG - Site.subgraphs.data();
  assert(Index < Site.subgraphs.size() && "a subgraph of the site");
  return subgraphs()[Index];
}

Value *SiteImage::of(Value *V) const {
  if (!Copy || isa<Constant>(V))
    return V;
  assert(Copy->Values.count(V) && "a value of the site's function");
  return Copy->Values.lookup(V);
}

FPLLValue *SiteImage::of(FPLLValue *N) const {
  if (!Copy || !N)
    return N;
  assert(Copy->Nodes.count(N) && "the node of a value of the site");
  return cast<FPLLValue>(Copy->Nodes.lookup(N));
}

} // namespace poseidon
