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
// reverse-mode derivatives of LLVM flang runtime functions. They state the
// derivatives as calls to the flang runtime itself, which does all the work
// on the arrays that the Fortran descriptors (CFI_cdesc_t, see
// flang/ISO_Fortran_binding.h) describe.
//
//===----------------------------------------------------------------------===//

#include "FlangRuntime.h"
#include "Utils.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

// The CFI constants come from flang's ISO_Fortran_binding.h when flang is
// installed next to LLVM. Otherwise these are the values of LLVM flang.
#if __has_include("flang/ISO_Fortran_binding.h")
#include "flang/ISO_Fortran_binding.h"
#else
#define CFI_MAX_RANK 15
#define CFI_type_half_float 25
#define CFI_type_float128_Complex 38
#define CFI_type_struct 42
#endif

using namespace llvm;

namespace {

/// Emits calls to the flang runtime and reads the leading members of a
/// CFI_cdesc_t: base_addr, elem_len, version (int), rank and type (one byte
/// each). Descriptors are passed as i8 pointers.
struct FlangRuntime {
  Module &M;
  LLVMContext &C;
  PointerType *PtrTy;
  IntegerType *I32;
  IntegerType *I64;
  IntegerType *IndexTy;
  uint64_t PointerBytes;
  Constant *Null;
  Constant *NoLine;

  explicit FlangRuntime(Module &M)
      : M(M), C(M.getContext()), PtrTy(getInt8PtrTy(C)),
        I32(Type::getInt32Ty(C)), I64(Type::getInt64Ty(C)),
        IndexTy(M.getDataLayout().getIntPtrType(C)),
        PointerBytes(M.getDataLayout().getPointerSize()),
        Null(ConstantPointerNull::get(PtrTy)),
        NoLine(ConstantInt::get(I32, 0)) {}

  /// The size of a descriptor of the maximal rank, without addendum.
  uint64_t descriptorBytes() const {
    uint64_t IndexBytes = M.getDataLayout().getTypeStoreSize(IndexTy);
    return 2 * PointerBytes + 8 + CFI_MAX_RANK * 3 * IndexBytes;
  }

  Value *load(IRBuilder<> &B, Type *T, Value *Descriptor,
              uint64_t Offset) const {
    Value *Address =
        B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Descriptor, Offset);
    return B.CreateLoad(T, B.CreatePointerCast(Address, getUnqual(T)));
  }
  Value *base(IRBuilder<> &B, Value *Descriptor) const {
    return load(B, PtrTy, Descriptor, 0);
  }
  Value *elemLen(IRBuilder<> &B, Value *Descriptor) const {
    return B.CreateZExtOrTrunc(load(B, IndexTy, Descriptor, PointerBytes), I64);
  }
  Value *rank(IRBuilder<> &B, Value *Descriptor) const {
    return B.CreateZExt(
        load(B, B.getInt8Ty(), Descriptor, 2 * PointerBytes + 4), I32);
  }
  /// The CFI type code, which is signed (CFI_type_other is -1).
  Value *type(IRBuilder<> &B, Value *Descriptor) const {
    return B.CreateSExt(
        load(B, B.getInt8Ty(), Descriptor, 2 * PointerBytes + 5), I32);
  }

  CallInst *call(IRBuilder<> &B, StringRef Name, Type *Ret,
                 ArrayRef<Value *> Args) const {
    SmallVector<Type *, 8> Types;
    for (Value *Arg : Args)
      Types.push_back(Arg->getType());
    return B.CreateCall(
        M.getOrInsertFunction(Name, FunctionType::get(Ret, Types, false)),
        Args);
  }
  CallInst *callVoid(IRBuilder<> &B, StringRef Name,
                     ArrayRef<Value *> Args) const {
    return call(B, Name, Type::getVoidTy(C), Args);
  }

  Value *malloc(IRBuilder<> &B, Value *Bytes) const {
    return call(B, "malloc", PtrTy, {B.CreateZExtOrTrunc(Bytes, IndexTy)});
  }
  void free(IRBuilder<> &B, Value *Pointer) const {
    callVoid(B, "free", {Pointer});
  }

  /// \p Bytes of zeroed stack storage.
  Value *createZeroed(IRBuilder<> &B, uint64_t Bytes) const {
    Function *F = B.GetInsertBlock()->getParent();
    IRBuilder<> EB(&F->getEntryBlock(), F->getEntryBlock().begin());
    Type *StorageTy = ArrayType::get(I64, (Bytes + 7) / 8);
    Value *Storage = EB.CreatePointerCast(EB.CreateAlloca(StorageTy), PtrTy);
    B.CreateMemSet(Storage, B.getInt8(0), Bytes, MaybeAlign());
    return Storage;
  }
  /// Stack storage for a descriptor that the runtime establishes.
  Value *createTemporary(IRBuilder<> &B) const {
    return createZeroed(B, descriptorBytes());
  }

  /// SIZE(array).
  Value *size(IRBuilder<> &B, Value *Descriptor) const {
    return call(B, "_FortranASize", I64, {Descriptor, Null, NoLine});
  }
  /// The number of bytes of the elements of a contiguous array.
  Value *dataBytes(IRBuilder<> &B, Value *Descriptor) const {
    Value *Elements = size(B, Descriptor);
    return B.CreateMul(Elements, elemLen(B, Descriptor));
  }
  /// Establishes \p Temporary as a contiguous copy of \p Var.
  void copyIn(IRBuilder<> &B, Value *Temporary, Value *Var) const {
    callVoid(B, "_FortranACopyInAssign", {Temporary, Var, Null, NoLine});
  }
  /// Copies \p Temporary to \p Var (if not null) and deallocates it.
  void copyOut(IRBuilder<> &B, Value *Var, Value *Temporary) const {
    callVoid(B, "_FortranACopyOutAssign", {Var, Temporary, Null, NoLine});
  }
  /// DEALLOCATE(allocatable).
  void deallocate(IRBuilder<> &B, Value *Allocatable) const {
    CallInst *CI = call(B, "_FortranAAllocatableDeallocate", I32,
                        {Allocatable, B.getFalse(), Null, Null, NoLine});
    CI->addParamAttr(1, Attribute::ZExt);
  }
  /// MOVE_ALLOC(from, to).
  void moveAlloc(IRBuilder<> &B, Value *To, Value *From) const {
    CallInst *CI = call(B, "_FortranAMoveAlloc", I32,
                        {To, From, Null, B.getFalse(), Null, Null, NoLine});
    CI->addParamAttr(3, Attribute::ZExt);
  }
};

} // namespace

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

Function *getOrInsertFlangDescriptorSave(Module &M) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_descriptor_save",
      FunctionType::get(RT.PtrTy, {RT.PtrTy, RT.PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  IRBuilder<> B(BasicBlock::Create(RT.C, "entry", F));
  Value *Copy = RT.malloc(B, B.getInt64(RT.descriptorBytes()));
  RT.callVoid(B, "_FortranAPointerAssociate", {Copy, F->getArg(0)});
  Value *Base = RT.base(B, F->getArg(1));
  B.CreateStore(Base, B.CreatePointerCast(Copy, getUnqual(RT.PtrTy)));
  B.CreateRet(Copy);
  return F;
}

Function *getOrInsertFlangShadowRealloc(Module &M) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_shadow_realloc",
      FunctionType::get(
          RT.PtrTy, {RT.PtrTy, RT.PtrTy, RT.PtrTy, RT.PtrTy, RT.I32}, false),
      NeedsBody);
  if (!NeedsBody)
    return F;
  Value *Shadow = F->getArg(0);
  Value *Primal = F->getArg(1);
  Value *Before = F->getArg(2);
  Value *File = F->getArg(3);
  Value *Line = F->getArg(4);

  // Reject derived types here, before code after the assignment can read a
  // shadow that does not mirror the primal (e.g. allocatable components).
  IRBuilder<> B(BasicBlock::Create(RT.C, "entry", F));
  Value *Type = RT.type(B, Primal);
  Value *Struct = B.CreateICmpEQ(Type, B.getInt32(CFI_type_struct));
  Value *Derived = B.CreateOr(Struct, B.CreateICmpSLT(Type, B.getInt32(0)));
  BasicBlock *Error = BasicBlock::Create(RT.C, "error", F);
  BasicBlock *Supported = BasicBlock::Create(RT.C, "supported", F);
  B.CreateCondBr(Derived, Error, Supported);
  B.SetInsertPoint(Error);
  Value *Message = B.CreatePointerCast(
      B.CreateGlobalString("Enzyme: the derivative of a Fortran assignment "
                           "does not support derived types"),
      RT.PtrTy);
  RT.callVoid(B, "_FortranAReportFatalUserError", {Message, File, Line});
  B.CreateUnreachable();

  // The assignment (re)allocated `to` if its data moved or its shape
  // changed.
  B.SetInsertPoint(Supported);
  uint64_t ShapeBytes = 8 * CFI_MAX_RANK;
  Value *Shapes[2];
  Value *Descriptors[2] = {Primal, Before};
  for (unsigned I = 0; I < 2; ++I) {
    Shapes[I] = RT.createZeroed(B, ShapeBytes);
    RT.callVoid(B, "_FortranAShape",
                {Shapes[I], Descriptors[I], B.getInt32(8), File, Line});
  }
  Value *Compared =
      RT.call(B, "memcmp", RT.I32,
              {Shapes[0], Shapes[1], ConstantInt::get(RT.IndexTy, ShapeBytes)});
  Value *Needed = B.CreateICmpNE(Compared, B.getInt32(0));
  Value *BaseBefore = RT.base(B, Before);
  Needed = B.CreateOr(Needed, B.CreateICmpNE(RT.base(B, Primal), BaseBefore));
  Needed = B.CreateOr(Needed, B.CreateIsNull(RT.base(B, Shadow)));
  BasicBlock *Realloc = BasicBlock::Create(RT.C, "realloc", F);
  BasicBlock *Keep = BasicBlock::Create(RT.C, "keep", F);
  B.CreateCondBr(Needed, Realloc, Keep);

  B.SetInsertPoint(Keep);
  B.CreateRet(RT.Null);

  // Move the old shadow allocation aside, as the reverse pass of earlier
  // code still needs it. The new shadow is a zeroed copy of `to`.
  B.SetInsertPoint(Realloc);
  Value *Old = RT.malloc(B, B.getInt64(RT.descriptorBytes()));
  B.CreateMemSet(Old, B.getInt8(0), RT.descriptorBytes(), MaybeAlign());
  RT.moveAlloc(B, Old, Shadow);
  RT.copyIn(B, Shadow, Primal);
  Value *Bytes = RT.dataBytes(B, Shadow);
  B.CreateMemSet(RT.base(B, Shadow), B.getInt8(0), Bytes, MaybeAlign());
  B.CreateRet(Old);
  return F;
}

Function *getOrInsertFlangAssignReverse(Module &M) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_assign_reverse",
      FunctionType::get(Type::getVoidTy(RT.C),
                        {RT.PtrTy, RT.PtrTy, RT.PtrTy, RT.PtrTy}, false),
      NeedsBody);
  if (!NeedsBody)
    return F;
  Value *Shadow = F->getArg(0);
  Value *ShadowTo = F->getArg(1);
  Value *ShadowFrom = F->getArg(2);
  Value *Old = F->getArg(3);

  // Only REAL and COMPLEX elements have an adjoint to move.
  IRBuilder<> B(BasicBlock::Create(RT.C, "entry", F));
  Value *Type = RT.type(B, ShadowTo);
  Value *Active = B.CreateICmpSGE(Type, B.getInt32(CFI_type_half_float));
  Active = B.CreateAnd(
      Active, B.CreateICmpSLE(Type, B.getInt32(CFI_type_float128_Complex)));
  BasicBlock *Adjoint = BasicBlock::Create(RT.C, "adjoint", F);
  BasicBlock *Accumulate = BasicBlock::Create(RT.C, "accumulate", F);
  BasicBlock *Taken = BasicBlock::Create(RT.C, "taken", F);
  BasicBlock *Restore = BasicBlock::Create(RT.C, "restore", F);
  B.CreateCondBr(Active, Adjoint, Restore);

  // Take the adjoint of `to` and zero it, before reading the adjoint of
  // `from`: the two may overlap.
  B.SetInsertPoint(Adjoint);
  Value *Taking = RT.createTemporary(B);
  RT.copyIn(B, Taking, ShadowTo);
  Value *Zero = RT.createTemporary(B);
  RT.copyIn(B, Zero, ShadowTo);
  Value *Bytes = RT.dataBytes(B, Taking);
  B.CreateMemSet(RT.base(B, Zero), B.getInt8(0), Bytes, MaybeAlign());
  RT.copyOut(B, ShadowTo, Zero);
  B.CreateCondBr(B.CreateIsNull(ShadowFrom), Taken, Accumulate);

  // dfrom = SUM(SPREAD(dfrom, rank + 1, copies), rank + 1), where the taken
  // adjoint replaces all copies but the first. There are two copies, or one
  // more than `to` has elements if `from` is a scalar.
  B.SetInsertPoint(Accumulate);
  Value *FromSize = RT.size(B, ShadowFrom);
  Value *Divisor = B.CreateSelect(B.CreateICmpEQ(FromSize, B.getInt64(0)),
                                  B.getInt64(1), FromSize);
  Value *Copies =
      B.CreateAdd(B.CreateUDiv(RT.size(B, Taking), Divisor), B.getInt64(1));
  Value *Dim = B.CreateAdd(RT.rank(B, ShadowFrom), B.getInt32(1));
  Value *Stacked = RT.createTemporary(B);
  RT.callVoid(B, "_FortranASpread",
              {Stacked, ShadowFrom, Dim, Copies, RT.Null, RT.NoLine});
  Value *FirstBytes = B.CreateMul(FromSize, RT.elemLen(B, Stacked));
  Value *Rest =
      B.CreateInBoundsGEP(B.getInt8Ty(), RT.base(B, Stacked), FirstBytes);
  B.CreateMemCpy(Rest, MaybeAlign(), RT.base(B, Taking), MaybeAlign(), Bytes);
  Value *Sum = RT.createTemporary(B);
  RT.callVoid(B, "_FortranASumDim",
              {Sum, Stacked, Dim, RT.Null, RT.NoLine, RT.Null});
  RT.copyOut(B, ShadowFrom, Sum);
  RT.deallocate(B, Stacked);
  B.CreateBr(Taken);

  B.SetInsertPoint(Taken);
  RT.deallocate(B, Taking);
  B.CreateBr(Restore);

  // If the augmented forward pass gave the shadow of `to` new memory, free
  // it and move the old allocation back.
  B.SetInsertPoint(Restore);
  BasicBlock *HasOld = BasicBlock::Create(RT.C, "old", F);
  BasicBlock *Done = BasicBlock::Create(RT.C, "done", F);
  B.CreateCondBr(B.CreateIsNull(Old), Done, HasOld);
  B.SetInsertPoint(HasOld);
  RT.free(B, RT.base(B, ShadowTo));
  B.CreateStore(RT.Null, B.CreatePointerCast(Shadow, getUnqual(RT.PtrTy)));
  RT.moveAlloc(B, Shadow, Old);
  RT.free(B, Old);
  B.CreateBr(Done);

  B.SetInsertPoint(Done);
  RT.free(B, ShadowTo);
  RT.free(B, ShadowFrom);
  B.CreateRetVoid();
  return F;
}

Function *getOrInsertFlangMaskSave(Module &M) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_mask_save",
      FunctionType::get(RT.PtrTy, {RT.PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  // A LOGICAL mask has no derivative.
  F->addFnAttr("enzyme_inactive");
  Value *Mask = F->getArg(0);

  IRBuilder<> B(BasicBlock::Create(RT.C, "entry", F));
  BasicBlock *Save = BasicBlock::Create(RT.C, "save", F);
  BasicBlock *None = BasicBlock::Create(RT.C, "none", F);
  B.CreateCondBr(B.CreateIsNull(Mask), None, Save);
  B.SetInsertPoint(None);
  B.CreateRet(RT.Null);

  B.SetInsertPoint(Save);
  Value *Copy = RT.malloc(B, B.getInt64(RT.descriptorBytes()));
  RT.copyIn(B, Copy, Mask);
  B.CreateRet(Copy);
  return F;
}

Function *getOrInsertFlangMaskFree(Module &M) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F = getOrInsertHelper(
      M, "__enzyme_flang_mask_free",
      FunctionType::get(Type::getVoidTy(RT.C), {RT.PtrTy}, false), NeedsBody);
  if (!NeedsBody)
    return F;
  F->addFnAttr("enzyme_inactive");
  Value *Mask = F->getArg(0);

  IRBuilder<> B(BasicBlock::Create(RT.C, "entry", F));
  BasicBlock *Free = BasicBlock::Create(RT.C, "free", F);
  BasicBlock *Done = BasicBlock::Create(RT.C, "done", F);
  B.CreateCondBr(B.CreateIsNull(Mask), Done, Free);
  B.SetInsertPoint(Free);
  RT.deallocate(B, Mask);
  RT.free(B, Mask);
  B.CreateBr(Done);
  B.SetInsertPoint(Done);
  B.CreateRetVoid();
  return F;
}

Function *getOrInsertFlangSumReverse(Module &M, Type *FPTy) {
  FlangRuntime RT(M);
  bool NeedsBody;
  Function *F =
      getOrInsertHelper(M,
                        ("__enzyme_flang_sum_reverse_" +
                         Twine(FPTy->isDoubleTy() ? "f64" : "f32"))
                            .str(),
                        FunctionType::get(Type::getVoidTy(RT.C),
                                          {RT.PtrTy, RT.PtrTy, FPTy}, false),
                        NeedsBody);
  if (!NeedsBody)
    return F;
  Value *ShadowArray = F->getArg(0);
  Value *Mask = F->getArg(1);
  Value *ReturnAdjoint = F->getArg(2);

  BasicBlock *Entry = BasicBlock::Create(RT.C, "entry", F);
  BasicBlock *HasMask = BasicBlock::Create(RT.C, "mask", F);
  BasicBlock *Scalar = BasicBlock::Create(RT.C, "scalar", F);
  BasicBlock *All = BasicBlock::Create(RT.C, "all", F);
  BasicBlock *Masked = BasicBlock::Create(RT.C, "masked", F);
  BasicBlock *Done = BasicBlock::Create(RT.C, "done", F);

  // Adds the adjoint of the result to the elements of a contiguous array,
  // then continues at \p Next.
  auto Add = [&](IRBuilder<> &B, Value *Selected, BasicBlock *Next) {
    Value *N = RT.size(B, Selected);
    Value *Data = B.CreatePointerCast(RT.base(B, Selected), getUnqual(FPTy));
    BasicBlock *Pre = B.GetInsertBlock();
    BasicBlock *Loop = BasicBlock::Create(RT.C, "add", F);
    B.CreateCondBr(B.CreateICmpSGT(N, B.getInt64(0)), Loop, Next);
    B.SetInsertPoint(Loop);
    PHINode *I = B.CreatePHI(RT.I64, 2);
    I->addIncoming(B.getInt64(0), Pre);
    Value *Address = B.CreateInBoundsGEP(FPTy, Data, I);
    B.CreateStore(B.CreateFAdd(B.CreateLoad(FPTy, Address), ReturnAdjoint),
                  Address);
    Value *Inc = B.CreateAdd(I, B.getInt64(1), "", /*HasNUW*/ true,
                             /*HasNSW*/ true);
    I->addIncoming(Inc, Loop);
    B.CreateCondBr(B.CreateICmpSLT(Inc, N), Loop, Next);
    B.SetInsertPoint(Next);
  };

  IRBuilder<> B(Entry);
  B.CreateCondBr(B.CreateIsNull(Mask), All, HasMask);
  B.SetInsertPoint(HasMask);
  B.CreateCondBr(B.CreateICmpEQ(RT.rank(B, Mask), B.getInt32(0)), Scalar,
                 Masked);

  // A scalar mask selects all elements or none.
  B.SetInsertPoint(Scalar);
  Value *Any = RT.call(B, "_FortranAAny", B.getInt1Ty(),
                       {Mask, RT.Null, RT.NoLine, B.getInt32(0)});
  B.CreateCondBr(Any, All, Done);

  B.SetInsertPoint(All);
  Value *Copy = RT.createTemporary(B);
  RT.copyIn(B, Copy, ShadowArray);
  BasicBlock *AllOut = BasicBlock::Create(RT.C, "all.out", F);
  Add(B, Copy, AllOut);
  RT.copyOut(B, ShadowArray, Copy);
  B.CreateBr(Done);

  // darray = UNPACK(PACK(darray, mask) + dret, mask, darray)
  B.SetInsertPoint(Masked);
  Value *Packed = RT.createTemporary(B);
  RT.callVoid(B, "_FortranAPack",
              {Packed, ShadowArray, Mask, RT.Null, RT.Null, RT.NoLine});
  BasicBlock *MaskedOut = BasicBlock::Create(RT.C, "masked.out", F);
  Add(B, Packed, MaskedOut);
  Value *Unpacked = RT.createTemporary(B);
  RT.callVoid(B, "_FortranAUnpack",
              {Unpacked, Packed, Mask, ShadowArray, RT.Null, RT.NoLine});
  RT.copyOut(B, ShadowArray, Unpacked);
  RT.deallocate(B, Packed);
  B.CreateBr(Done);

  B.SetInsertPoint(Done);
  RT.free(B, ShadowArray);
  B.CreateRetVoid();
  return F;
}
