//===- FlangRuntime.cpp - LLVM flang runtime functions known to Enzyme ----===//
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
// Helper functions, emitted into the module being differentiated, for the
// reverse-mode derivatives of LLVM flang runtime functions. They walk the
// elements of arrays described by Fortran descriptors (CFI_cdesc_t, see
// flang/ISO_Fortran_binding.h).
//
//===----------------------------------------------------------------------===//

#include "FlangRuntime.h"
#include "Utils.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

// The CFI type codes come from flang's ISO_Fortran_binding.h when flang is
// installed next to LLVM. Otherwise these are the values of LLVM flang.
#if __has_include("flang/ISO_Fortran_binding.h")
#include "flang/ISO_Fortran_binding.h"
#else
#define CFI_type_signed_char 1
#define CFI_type_ptrdiff_t 24
#define CFI_type_float 27
#define CFI_type_double 28
#define CFI_type_float_Complex 34
#define CFI_type_double_Complex 35
#define CFI_type_Bool 39
#define CFI_type_cptr 41
#define CFI_type_char16_t 43
#define CFI_TYPE_LAST 49
#endif

using namespace llvm;

namespace {

/// The layout of a CFI_cdesc_t: base_addr, elem_len, version (int), rank,
/// type, attribute and extra (one byte each), then a lower bound, an extent
/// and a byte stride (sm) per dimension.
struct DescriptorLayout {
  LLVMContext &C;
  PointerType *I8PtrTy;
  IntegerType *IndexTy;
  uint64_t PointerBytes;
  uint64_t IndexBytes;

  explicit DescriptorLayout(Module &M)
      : C(M.getContext()), I8PtrTy(getInt8PtrTy(M.getContext())),
        IndexTy(M.getDataLayout().getIntPtrType(M.getContext())),
        PointerBytes(M.getDataLayout().getPointerSize()),
        IndexBytes(M.getDataLayout().getTypeStoreSize(
            M.getDataLayout().getIntPtrType(M.getContext()))) {}

  uint64_t rankOffset() const { return 2 * PointerBytes + 4; }
  uint64_t typeOffset() const { return 2 * PointerBytes + 5; }
  uint64_t dimOffset() const { return 2 * PointerBytes + 8; }

  Value *address(IRBuilder<> &B, Value *Descriptor, Value *Offset) const {
    return B.CreateInBoundsGEP(
        B.getInt8Ty(), B.CreatePointerCast(Descriptor, I8PtrTy), Offset);
  }
  Value *load(IRBuilder<> &B, Type *T, Value *Descriptor, Value *Offset) const {
    return B.CreateLoad(
        T, B.CreatePointerCast(address(B, Descriptor, Offset), getUnqual(T)));
  }
  Value *load(IRBuilder<> &B, Type *T, Value *Descriptor,
              uint64_t Offset) const {
    return load(B, T, Descriptor, ConstantInt::get(IndexTy, Offset));
  }

  Value *base(IRBuilder<> &B, Value *Descriptor) const {
    return load(B, I8PtrTy, Descriptor, uint64_t(0));
  }
  Value *elemLen(IRBuilder<> &B, Value *Descriptor) const {
    return load(B, IndexTy, Descriptor, PointerBytes);
  }
  Value *rank(IRBuilder<> &B, Value *Descriptor) const {
    return B.CreateZExt(load(B, B.getInt8Ty(), Descriptor, rankOffset()),
                        IndexTy);
  }
  /// The CFI type code, which is signed (CFI_type_other is -1).
  Value *type(IRBuilder<> &B, Value *Descriptor) const {
    return B.CreateSExt(load(B, B.getInt8Ty(), Descriptor, typeOffset()),
                        B.getInt32Ty());
  }
  /// Field \p Field (0: lower bound, 1: extent, 2: sm) of dimension \p Dim.
  Value *dim(IRBuilder<> &B, Value *Descriptor, Value *Dim,
             unsigned Field) const {
    Value *ByteOffset = B.CreateAdd(
        ConstantInt::get(IndexTy, dimOffset() + Field * IndexBytes),
        B.CreateMul(Dim, ConstantInt::get(IndexTy, 3 * IndexBytes)));
    return load(B, IndexTy, Descriptor, ByteOffset);
  }
  /// The size of a descriptor of rank \p Rank, without addendum.
  Value *size(IRBuilder<> &B, Value *Rank) const {
    return B.CreateAdd(
        ConstantInt::get(IndexTy, dimOffset()),
        B.CreateMul(Rank, ConstantInt::get(IndexTy, 3 * IndexBytes)));
  }
};

/// Element type classes of the reverse-mode helpers.
enum FlangTypeClass : int {
  /// No derivative: integers, logicals, characters, unsigned.
  Inactive = 0,
  /// REAL(4) and COMPLEX(4).
  Float = 1,
  /// REAL(8) and COMPLEX(8).
  Double = 2,
  /// Derived types and the other real and complex kinds.
  Unsupported = 3,
};

} // namespace

/// The name of a float or double type in helper names.
static StringRef fpName(Type *T) { return T->isDoubleTy() ? "f64" : "f32"; }

/// Returns the internal helper \p Name of type \p FT, and whether it still
/// needs a body.
static Function *getOrInsertHelper(Module &M, StringRef Name, FunctionType *FT,
                                   bool &NeedsBody) {
  auto *F = cast<Function>(M.getOrInsertFunction(Name, FT).getCallee());
  NeedsBody = F->empty();
  if (NeedsBody) {
    F->setLinkage(Function::LinkageTypes::InternalLinkage);
    F->addFnAttr(Attribute::NoUnwind);
  }
  return F;
}

/// Emits `for (i = 0; i < N; ++i) Body(B, i)` at the insertion point of
/// \p B and leaves \p B after the loop. \p Body may add blocks.
static void emitLoop(IRBuilder<> &B, Value *N, const Twine &Name,
                     function_ref<void(IRBuilder<> &, Value *)> Body) {
  Function *F = B.GetInsertBlock()->getParent();
  LLVMContext &C = F->getContext();
  BasicBlock *Pre = B.GetInsertBlock();
  BasicBlock *Loop = BasicBlock::Create(C, Name, F);
  BasicBlock *Exit = BasicBlock::Create(C, Name + ".end", F);
  Value *Zero = ConstantInt::get(N->getType(), 0);
  B.CreateCondBr(B.CreateICmpSGT(N, Zero), Loop, Exit);

  B.SetInsertPoint(Loop);
  PHINode *I = B.CreatePHI(N->getType(), 2, Name + ".i");
  I->addIncoming(Zero, Pre);
  Body(B, I);
  Value *Next = B.CreateAdd(I, ConstantInt::get(N->getType(), 1), "",
                            /*HasNUW*/ true, /*HasNSW*/ true);
  I->addIncoming(Next, B.GetInsertBlock());
  B.CreateCondBr(B.CreateICmpSLT(Next, N), Loop, Exit);
  B.SetInsertPoint(Exit);
}

/// An alloca in the entry block of the function of \p B, set to \p Init.
static AllocaInst *createSlot(IRBuilder<> &B, Value *Init) {
  Function *F = B.GetInsertBlock()->getParent();
  IRBuilder<> EB(&F->getEntryBlock(), F->getEntryBlock().begin());
  AllocaInst *A = EB.CreateAlloca(Init->getType());
  B.CreateStore(Init, A);
  return A;
}

static FunctionCallee getMalloc(Module &M) {
  DescriptorLayout L(M);
  return M.getOrInsertFunction("malloc", L.I8PtrTy, L.IndexTy);
}

static FunctionCallee getFree(Module &M) {
  DescriptorLayout L(M);
  return M.getOrInsertFunction("free", Type::getVoidTy(M.getContext()),
                               L.I8PtrTy);
}

/// i64 __enzyme_flang_element_count(i8 *desc): the number of elements.
static Function *getOrInsertElementCount(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_element_count",
      FunctionType::get(L.IndexTy, {L.I8PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  F->addFnAttr(Attribute::AlwaysInline);
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Descriptor = F->getArg(0);
  AllocaInst *Count = createSlot(B, ConstantInt::get(L.IndexTy, 1));
  emitLoop(B, L.rank(B, Descriptor), "dim", [&](IRBuilder<> &B, Value *K) {
    B.CreateStore(
        B.CreateMul(B.CreateLoad(L.IndexTy, Count), L.dim(B, Descriptor, K, 1)),
        Count);
  });
  B.CreateRet(B.CreateLoad(L.IndexTy, Count));
  return F;
}

/// i64 __enzyme_flang_element_offset(i8 *desc, i64 i): the byte offset from
/// base_addr of element \p i, counting in array element order. A scalar
/// (rank 0) has every element at offset 0.
static Function *getOrInsertElementOffset(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_element_offset",
      FunctionType::get(L.IndexTy, {L.I8PtrTy, L.IndexTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  F->addFnAttr(Attribute::AlwaysInline);
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Descriptor = F->getArg(0);
  AllocaInst *Rest = createSlot(B, F->getArg(1));
  AllocaInst *Offset = createSlot(B, ConstantInt::get(L.IndexTy, 0));
  emitLoop(B, L.rank(B, Descriptor), "dim", [&](IRBuilder<> &B, Value *K) {
    Value *Extent = L.dim(B, Descriptor, K, 1);
    Value *Remaining = B.CreateLoad(L.IndexTy, Rest);
    B.CreateStore(B.CreateUDiv(Remaining, Extent), Rest);
    Value *Index = B.CreateURem(Remaining, Extent);
    Value *Stride = L.dim(B, Descriptor, K, 2);
    Value *Step = B.CreateMul(Index, Stride);
    Value *Sum = B.CreateAdd(B.CreateLoad(L.IndexTy, Offset), Step);
    B.CreateStore(Sum, Offset);
  });
  B.CreateRet(B.CreateLoad(L.IndexTy, Offset));
  return F;
}

/// The address of element \p I of the array described by \p Descriptor.
static Value *elementAddress(IRBuilder<> &B, const DescriptorLayout &L,
                             Value *Descriptor, Value *I) {
  Module &M = *B.GetInsertBlock()->getModule();
  Value *ByteOffset =
      B.CreateCall(getOrInsertElementOffset(M), {Descriptor, I});
  return B.CreateGEP(B.getInt8Ty(), L.base(B, Descriptor), ByteOffset);
}

/// i32 __enzyme_flang_type_class(i32 type): the FlangTypeClass of a CFI type
/// code.
static Function *getOrInsertTypeClass(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Type *I32 = Type::getInt32Ty(L.C);
  Function *F =
      getOrInsertHelper(M, "__enzyme_flang_type_class",
                        FunctionType::get(I32, {I32}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  F->addFnAttr(Attribute::AlwaysInline);
  BasicBlock *Entry = BasicBlock::Create(L.C, "entry", F);
  auto Ret = [&](FlangTypeClass Class) {
    BasicBlock *BB = BasicBlock::Create(L.C, "class", F);
    ReturnInst::Create(L.C, ConstantInt::get(I32, Class), BB);
    return BB;
  };
  BasicBlock *Unsupported = Ret(FlangTypeClass::Unsupported);
  BasicBlock *Inactive = Ret(FlangTypeClass::Inactive);
  BasicBlock *Float = Ret(FlangTypeClass::Float);
  BasicBlock *Double = Ret(FlangTypeClass::Double);
  IRBuilder<> B(Entry);
  SwitchInst *S = B.CreateSwitch(F->getArg(0), Unsupported);
  auto Add = [&](int Code, BasicBlock *BB) {
    S->addCase(ConstantInt::get(cast<IntegerType>(I32), Code), BB);
  };
  // Integers.
  for (int Code = CFI_type_signed_char; Code <= CFI_type_ptrdiff_t; ++Code)
    Add(Code, Inactive);
  // LOGICAL, CHARACTER and C pointers.
  for (int Code = CFI_type_Bool; Code <= CFI_type_cptr; ++Code)
    Add(Code, Inactive);
  // Wide characters and, in newer flang, unsigned integers.
  for (int Code = CFI_type_char16_t; Code <= CFI_TYPE_LAST; ++Code)
    Add(Code, Inactive);
  Add(CFI_type_float, Float);
  Add(CFI_type_float_Complex, Float);
  Add(CFI_type_double, Double);
  Add(CFI_type_double_Complex, Double);
  return F;
}

/// Calls _FortranAReportFatalUserError(\p Message, \p File, \p Line), which
/// does not return.
static void emitFatalError(IRBuilder<> &B, const DescriptorLayout &L,
                           StringRef Message, Value *File, Value *Line) {
  Module &M = *B.GetInsertBlock()->getModule();
  FunctionCallee Fatal = M.getOrInsertFunction(
      "_FortranAReportFatalUserError", Type::getVoidTy(L.C), L.I8PtrTy,
      L.I8PtrTy, Type::getInt32Ty(L.C));
  Value *MessageString =
      B.CreatePointerCast(B.CreateGlobalString(Message), L.I8PtrTy);
  B.CreateCall(Fatal, {MessageString, File, Line});
  B.CreateUnreachable();
}

Function *getOrInsertFlangDescriptorSave(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_descriptor_save",
      FunctionType::get(L.I8PtrTy, {L.I8PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Descriptor = F->getArg(0);
  Value *Size = L.size(B, L.rank(B, Descriptor));
  Value *Copy = B.CreateCall(getMalloc(M), {Size});
  B.CreateMemCpy(Copy, MaybeAlign(), Descriptor, MaybeAlign(), Size);
  B.CreateRet(Copy);
  return F;
}

Function *getOrInsertFlangShadowAssignRealloc(Module &M, Function *Assign) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, ("__enzyme_flang_shadow_realloc_" + Assign->getName()).str(),
      FunctionType::get(L.I8PtrTy,
                        {L.I8PtrTy, L.I8PtrTy, L.I8PtrTy, L.I8PtrTy, L.I8PtrTy,
                         Type::getInt32Ty(L.C)},
                        false),
      NeedsBody);
  if (!NeedsBody)
    return F;
  Value *Shadow = F->getArg(0);
  Value *From = F->getArg(1);
  Value *Primal = F->getArg(2);
  Value *Before = F->getArg(3);
  Value *File = F->getArg(4);
  Value *Line = F->getArg(5);

  // Only REAL and COMPLEX of kinds 4 and 8 have supported derivatives.
  // Reject the other active types here, before code after the assignment
  // can read a shadow that does not mirror the primal (e.g. the allocatable
  // components of a derived type).
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Type = L.type(B, Primal);
  Value *Class = B.CreateCall(getOrInsertTypeClass(M), {Type});
  BasicBlock *Error = BasicBlock::Create(L.C, "error", F);
  BasicBlock *Supported = BasicBlock::Create(L.C, "supported", F);
  B.CreateCondBr(B.CreateICmpEQ(Class, B.getInt32(FlangTypeClass::Unsupported)),
                 Error, Supported);
  B.SetInsertPoint(Error);
  emitFatalError(B, L,
                 "Enzyme: the derivative of a Fortran assignment supports "
                 "REAL and COMPLEX of kinds 4 and 8 only",
                 File, Line);

  // The assignment (re)allocated `to` if its data moved or its shape
  // changed.
  B.SetInsertPoint(Supported);
  Value *PrimalBase = L.base(B, Primal);
  Value *BeforeBase = L.base(B, Before);
  AllocaInst *Changed = createSlot(B, B.CreateICmpNE(PrimalBase, BeforeBase));
  emitLoop(B, L.rank(B, Primal), "dim", [&](IRBuilder<> &B, Value *K) {
    Value *PrimalExtent = L.dim(B, Primal, K, 1);
    Value *BeforeExtent = L.dim(B, Before, K, 1);
    Value *ExtentDiffers = B.CreateICmpNE(PrimalExtent, BeforeExtent);
    Value *SoFar = B.CreateLoad(B.getInt1Ty(), Changed);
    B.CreateStore(B.CreateOr(SoFar, ExtentDiffers), Changed);
  });
  Value *AnyChange = B.CreateLoad(B.getInt1Ty(), Changed);
  Value *ShadowUnallocated = B.CreateIsNull(L.base(B, Shadow));
  Value *Needed = B.CreateOr(AnyChange, ShadowUnallocated);
  BasicBlock *Realloc = BasicBlock::Create(L.C, "realloc", F);
  BasicBlock *Keep = BasicBlock::Create(L.C, "keep", F);
  B.CreateCondBr(Needed, Realloc, Keep);

  B.SetInsertPoint(Keep);
  B.CreateRet(ConstantPointerNull::get(L.I8PtrTy));

  // Run the same assignment on the shadow, as the forward mode does, with
  // the old shadow data detached first: the runtime then allocates new
  // memory of the shape of `from` and does not free the old data, which the
  // reverse pass of earlier code may still need. Then zero the new memory.
  B.SetInsertPoint(Realloc);
  Value *Old = B.CreateCall(getOrInsertFlangDescriptorSave(M), {Shadow});
  B.CreateStore(ConstantPointerNull::get(L.I8PtrTy),
                B.CreatePointerCast(Shadow, getUnqual(L.I8PtrTy)));
  B.CreateCall(
      M.getOrInsertFunction(Assign->getName(), Assign->getFunctionType()),
      {Shadow, From, File, Line});
  Value *Count = B.CreateCall(getOrInsertElementCount(M), {Shadow});
  Value *Bytes = B.CreateMul(Count, L.elemLen(B, Shadow));
  B.CreateMemSet(L.base(B, Shadow), B.getInt8(0), Bytes, MaybeAlign());
  B.CreateRet(Old);
  return F;
}

/// void __enzyme_flang_assign_reverse_<FPTy>(i8 *dto, i8 *dfrom, i64 n,
///                                            i64 components)
/// moves the adjoint of the \p n elements of \p components \p FPTy values
/// each in dto to those of dfrom (if not null). dfrom has the element type of
/// dto, and a rank-0 dfrom receives the adjoint of every element.
static Function *getOrInsertAssignReverseKernel(Module &M, Type *FPTy) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, ("__enzyme_flang_assign_reverse_" + fpName(FPTy)).str(),
      FunctionType::get(Type::getVoidTy(L.C),
                        {L.I8PtrTy, L.I8PtrTy, L.IndexTy, L.IndexTy}, false),
      NeedsBody);
  if (!NeedsBody)
    return F;
  Value *ShadowTo = F->getArg(0);
  Value *ShadowFrom = F->getArg(1);
  Value *N = F->getArg(2);
  Value *Components = F->getArg(3);

  // dto and dfrom may overlap, so the adjoint of dto goes through a
  // temporary.
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Total = B.CreateMul(N, Components);
  uint64_t FPTyBytes = M.getDataLayout().getTypeStoreSize(FPTy);
  Value *TotalBytes =
      B.CreateMul(Total, ConstantInt::get(L.IndexTy, FPTyBytes));
  Value *Allocation = B.CreateCall(getMalloc(M), {TotalBytes});
  Value *Temporary = B.CreatePointerCast(Allocation, getUnqual(FPTy));

  emitLoop(B, N, "zero", [&](IRBuilder<> &B, Value *I) {
    Value *Element =
        B.CreatePointerCast(elementAddress(B, L, ShadowTo, I), getUnqual(FPTy));
    Value *First = B.CreateMul(I, Components);
    emitLoop(B, Components, "zero.comp", [&](IRBuilder<> &B, Value *J) {
      Value *Address = B.CreateInBoundsGEP(FPTy, Element, J);
      Value *Index = B.CreateAdd(First, J);
      Value *Saved = B.CreateInBoundsGEP(FPTy, Temporary, Index);
      B.CreateStore(B.CreateLoad(FPTy, Address), Saved);
      B.CreateStore(Constant::getNullValue(FPTy), Address);
    });
  });

  BasicBlock *Accumulate = BasicBlock::Create(L.C, "accumulate", F);
  BasicBlock *Done = BasicBlock::Create(L.C, "done", F);
  B.CreateCondBr(B.CreateIsNull(ShadowFrom), Done, Accumulate);
  B.SetInsertPoint(Accumulate);
  emitLoop(B, N, "acc", [&](IRBuilder<> &B, Value *I) {
    Value *Element = B.CreatePointerCast(elementAddress(B, L, ShadowFrom, I),
                                         getUnqual(FPTy));
    Value *First = B.CreateMul(I, Components);
    emitLoop(B, Components, "acc.comp", [&](IRBuilder<> &B, Value *J) {
      Value *Address = B.CreateInBoundsGEP(FPTy, Element, J);
      Value *Index = B.CreateAdd(First, J);
      Value *Saved = B.CreateInBoundsGEP(FPTy, Temporary, Index);
      Value *Adjoint = B.CreateLoad(FPTy, Saved);
      Value *Previous = B.CreateLoad(FPTy, Address);
      B.CreateStore(B.CreateFAdd(Previous, Adjoint), Address);
    });
  });
  B.CreateBr(Done);

  B.SetInsertPoint(Done);
  B.CreateCall(getFree(M), {Allocation});
  B.CreateRetVoid();
  return F;
}

Function *getOrInsertFlangAssignReverse(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_assign_reverse",
      FunctionType::get(Type::getVoidTy(L.C),
                        {L.I8PtrTy, L.I8PtrTy, L.I8PtrTy, L.I8PtrTy}, false),
      NeedsBody);
  if (!NeedsBody)
    return F;
  Value *Shadow = F->getArg(0);
  Value *ShadowTo = F->getArg(1);
  Value *ShadowFrom = F->getArg(2);
  Value *Old = F->getArg(3);

  // The flang runtime requires `to` and `from` to have the same type, and
  // the augmented forward pass rejected unsupported types. An inactive type
  // has no adjoint to move.
  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *Type = L.type(B, ShadowTo);
  Value *Class = B.CreateCall(getOrInsertTypeClass(M), {Type});
  BasicBlock *Restore = BasicBlock::Create(L.C, "restore", F);
  SwitchInst *S = B.CreateSwitch(Class, Restore);
  std::pair<FlangTypeClass, llvm::Type *> Kernels[] = {
      {FlangTypeClass::Float, llvm::Type::getFloatTy(L.C)},
      {FlangTypeClass::Double, llvm::Type::getDoubleTy(L.C)}};
  for (auto [KernelClass, FPTy] : Kernels) {
    BasicBlock *BB = BasicBlock::Create(L.C, "kernel", F);
    S->addCase(B.getInt32(KernelClass), BB);
    IRBuilder<> KB(BB);
    Value *N = KB.CreateCall(getOrInsertElementCount(M), {ShadowTo});
    // COMPLEX elements have two components.
    Value *ElementBytes = L.elemLen(KB, ShadowTo);
    uint64_t FPTyBytes = M.getDataLayout().getTypeStoreSize(FPTy);
    Value *Components =
        KB.CreateUDiv(ElementBytes, ConstantInt::get(L.IndexTy, FPTyBytes));
    KB.CreateCall(getOrInsertAssignReverseKernel(M, FPTy),
                  {ShadowTo, ShadowFrom, N, Components});
    KB.CreateBr(Restore);
  }

  // If the augmented forward pass gave the shadow of `to` new memory, free
  // it and restore the shadow descriptor from before the assignment.
  B.SetInsertPoint(Restore);
  BasicBlock *HasOld = BasicBlock::Create(L.C, "old", F);
  BasicBlock *Done = BasicBlock::Create(L.C, "done", F);
  B.CreateCondBr(B.CreateIsNull(Old), Done, HasOld);
  B.SetInsertPoint(HasOld);
  B.CreateCall(getFree(M), {L.base(B, ShadowTo)});
  Value *OldSize = L.size(B, L.rank(B, Old));
  B.CreateMemCpy(Shadow, MaybeAlign(), Old, MaybeAlign(), OldSize);
  B.CreateCall(getFree(M), {Old});
  B.CreateBr(Done);

  B.SetInsertPoint(Done);
  B.CreateCall(getFree(M), {ShadowTo});
  B.CreateCall(getFree(M), {ShadowFrom});
  B.CreateRetVoid();
  return F;
}

Function *getOrInsertFlangMaskSave(Module &M) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_mask_save",
      FunctionType::get(L.I8PtrTy, {L.I8PtrTy, L.I8PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  Value *Mask = F->getArg(0);
  Value *Array = F->getArg(1);

  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  BasicBlock *Save = BasicBlock::Create(L.C, "save", F);
  BasicBlock *None = BasicBlock::Create(L.C, "none", F);
  B.CreateCondBr(B.CreateIsNull(Mask), None, Save);
  B.SetInsertPoint(None);
  B.CreateRet(ConstantPointerNull::get(L.I8PtrTy));

  B.SetInsertPoint(Save);
  Value *N = B.CreateCall(getOrInsertElementCount(M), {Array});
  Value *Bits = B.CreateCall(getMalloc(M),
                             {B.CreateAdd(N, ConstantInt::get(L.IndexTy, 1))});
  Value *ElementBytes = L.elemLen(B, Mask);
  AllocaInst *AnyByte = createSlot(B, B.getInt8(0));
  emitLoop(B, N, "elem", [&](IRBuilder<> &B, Value *I) {
    // A LOGICAL is true if any of its bytes is not zero.
    Value *Element = elementAddress(B, L, Mask, I);
    B.CreateStore(B.getInt8(0), AnyByte);
    emitLoop(B, ElementBytes, "byte", [&](IRBuilder<> &B, Value *J) {
      Value *Byte = B.CreateLoad(
          B.getInt8Ty(), B.CreateInBoundsGEP(B.getInt8Ty(), Element, J));
      B.CreateStore(B.CreateOr(B.CreateLoad(B.getInt8Ty(), AnyByte), Byte),
                    AnyByte);
    });
    Value *True =
        B.CreateICmpNE(B.CreateLoad(B.getInt8Ty(), AnyByte), B.getInt8(0));
    Value *Bit = B.CreateZExt(True, B.getInt8Ty());
    B.CreateStore(Bit, B.CreateInBoundsGEP(B.getInt8Ty(), Bits, I));
  });
  B.CreateRet(Bits);
  return F;
}

Function *getOrInsertFlangSumReverse(Module &M, Type *FPTy) {
  DescriptorLayout L(M);
  bool NeedsBody;
  Function *F =
      getOrInsertHelper(M, ("__enzyme_flang_sum_reverse_" + fpName(FPTy)).str(),
                        FunctionType::get(Type::getVoidTy(L.C),
                                          {L.I8PtrTy, L.I8PtrTy, FPTy}, false),
                        NeedsBody);
  if (!NeedsBody)
    return F;
  Value *ShadowArray = F->getArg(0);
  Value *Bits = F->getArg(1);
  Value *ReturnAdjoint = F->getArg(2);

  IRBuilder<> B(BasicBlock::Create(L.C, "entry", F));
  Value *N = B.CreateCall(getOrInsertElementCount(M), {ShadowArray});
  Value *NoMask = B.CreateIsNull(Bits);
  emitLoop(B, N, "elem", [&](IRBuilder<> &B, Value *I) {
    BasicBlock *Test = BasicBlock::Create(L.C, "mask", F);
    BasicBlock *Add = BasicBlock::Create(L.C, "add", F);
    BasicBlock *Next = BasicBlock::Create(L.C, "next", F);
    B.CreateCondBr(NoMask, Add, Test);
    B.SetInsertPoint(Test);
    Value *Bit = B.CreateLoad(B.getInt8Ty(),
                              B.CreateInBoundsGEP(B.getInt8Ty(), Bits, I));
    B.CreateCondBr(B.CreateICmpNE(Bit, B.getInt8(0)), Add, Next);
    B.SetInsertPoint(Add);
    Value *Address = B.CreatePointerCast(elementAddress(B, L, ShadowArray, I),
                                         getUnqual(FPTy));
    B.CreateStore(B.CreateFAdd(B.CreateLoad(FPTy, Address), ReturnAdjoint),
                  Address);
    B.CreateBr(Next);
    B.SetInsertPoint(Next);
  });
  B.CreateCall(getFree(M), {ShadowArray});
  B.CreateRetVoid();
  return F;
}
