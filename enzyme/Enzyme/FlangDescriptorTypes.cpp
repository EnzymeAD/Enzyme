//===- FlangDescriptorTypes.cpp - TBAA types of descriptor fields ---------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "FlangDescriptorTypes.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Module.h"

using namespace llvm;

AnalysisKey FlangDescriptorTypesPass::Key;

/// Returns the TBAA type of an access tagged as a descriptor field by flang,
/// or nullptr for any other access.
static MDNode *getDescriptorMemberType(const Instruction &I) {
  MDNode *Tag = I.getMetadata(LLVMContext::MD_tbaa);
  if (!Tag || Tag->getNumOperands() < 3)
    return nullptr;
  auto *AccessType = dyn_cast_or_null<MDNode>(Tag->getOperand(1));
  if (!AccessType || AccessType->getNumOperands() == 0)
    return nullptr;
  auto *Name = dyn_cast_or_null<MDString>(AccessType->getOperand(0));
  if (!Name || Name->getString() != "descriptor member")
    return nullptr;
  return AccessType;
}

/// Returns the TBAA tag of a descriptor field of type \p FieldTy, or nullptr if
/// it is neither a pointer nor an integer. The tag's type is a child of
/// \p Member, so it still aliases accesses that keep the type \p Member.
static MDNode *getFieldTag(Type *FieldTy, MDNode *Member) {
  if (!FieldTy->isPointerTy() && !FieldTy->isIntegerTy())
    return nullptr;
  MDBuilder Builder(FieldTy->getContext());
  MDNode *FieldType = Builder.createTBAAScalarTypeNode(
      FieldTy->isPointerTy() ? "any pointer" : "long", Member);
  return Builder.createTBAAStructTagNode(FieldType, FieldType, /*Offset=*/0);
}

/// Appends the fields of \p Ty, which starts at \p Offset, to \p Fields.
/// Returns false if one of them is not a descriptor field.
static bool collectFields(Type *Ty, uint64_t Offset, MDNode *Member,
                          const DataLayout &DL,
                          SmallVectorImpl<MDBuilder::TBAAStructField> &Fields) {
  if (auto *ST = dyn_cast<StructType>(Ty)) {
    const StructLayout *Layout = DL.getStructLayout(ST);
    for (unsigned I = 0, E = ST->getNumElements(); I != E; ++I)
      if (!collectFields(ST->getElementType(I),
                         Offset + Layout->getElementOffset(I).getFixedValue(),
                         Member, DL, Fields))
        return false;
    return true;
  }
  if (auto *AT = dyn_cast<ArrayType>(Ty)) {
    uint64_t Size = DL.getTypeAllocSize(AT->getElementType()).getFixedValue();
    for (uint64_t I = 0, E = AT->getNumElements(); I != E; ++I)
      if (!collectFields(AT->getElementType(), Offset + I * Size, Member, DL,
                         Fields))
        return false;
    return true;
  }
  MDNode *Tag = getFieldTag(Ty, Member);
  if (!Tag)
    return false;
  Fields.emplace_back(Offset, DL.getTypeStoreSize(Ty).getFixedValue(), Tag);
  return true;
}

/// Returns the type of the descriptor that \p Copy copies as a whole from or to
/// a local variable, or nullptr if there is none.
static Type *getCopiedDescriptorType(const MemTransferInst &Copy,
                                     const DataLayout &DL) {
  auto *Length = dyn_cast<ConstantInt>(Copy.getLength());
  if (!Length)
    return nullptr;
  for (Value *Ptr : {Copy.getRawDest(), Copy.getRawSource()}) {
    auto *Local = dyn_cast<AllocaInst>(Ptr->stripPointerCasts());
    if (!Local)
      continue;
    Type *Ty = Local->getAllocatedType();
    if (isa<StructType>(Ty) &&
        DL.getTypeAllocSize(Ty).getFixedValue() == Length->getZExtValue())
      return Ty;
  }
  return nullptr;
}

PreservedAnalyses FlangDescriptorTypesPass::run(Module &M,
                                                ModuleAnalysisManager &) {
  const DataLayout &DL = M.getDataLayout();
  bool Changed = false;
  for (Function &F : M) {
    for (Instruction &I : instructions(F)) {
      MDNode *Member = getDescriptorMemberType(I);
      if (!Member)
        continue;
      if (isa<LoadInst>(I) || isa<StoreInst>(I)) {
        if (MDNode *Tag = getFieldTag(getLoadStoreType(&I), Member)) {
          I.setMetadata(LLVMContext::MD_tbaa, Tag);
          Changed = true;
        }
        continue;
      }
      auto *Copy = dyn_cast<MemTransferInst>(&I);
      if (!Copy)
        continue;
      Type *Ty = getCopiedDescriptorType(*Copy, DL);
      SmallVector<MDBuilder::TBAAStructField, 16> Fields;
      if (!Ty || !collectFields(Ty, /*Offset=*/0, Member, DL, Fields))
        continue;
      // When SROA splits a copy, it uses `tbaa.struct` only without a `tbaa`.
      I.setMetadata(LLVMContext::MD_tbaa, nullptr);
      I.setMetadata(LLVMContext::MD_tbaa_struct,
                    MDBuilder(M.getContext()).createTBAAStructNode(Fields));
      Changed = true;
    }
  }
  if (!Changed)
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
