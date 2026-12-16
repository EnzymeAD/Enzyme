//===- FlangRuntime.cpp - Reverse passes of LLVM flang runtime calls ------===//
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
// Always-inline helper functions that the reverse-mode rules of LLVM flang's
// assignment and SUM call for each vector lane.
//
//===----------------------------------------------------------------------===//

#include "FlangRuntime.h"

using namespace llvm;

Function *getOrInsertFlangAssignAdjoint(Module &M) {
  LLVMContext &C = M.getContext();
  Type *PtrTy = getInt8PtrTy(C);
  Type *I32 = Type::getInt32Ty(C);
  FunctionType *FT = FunctionType::get(Type::getVoidTy(C),
                                       {PtrTy, PtrTy, PtrTy, PtrTy, PtrTy, I32},
                                       /*isVarArg*/ false);
  Function *F = cast<Function>(
      M.getOrInsertFunction("__enzyme_flang_assign_adjoint", FT).getCallee());
  if (!F->empty())
    return F;
  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::AlwaysInline);

  Value *sTo = F->getArg(0);
  Value *dTo = F->getArg(1);
  Value *dFrom = F->getArg(2);
  Value *old = F->getArg(3);
  Value *file = F->getArg(4);
  Value *line = F->getArg(5);
  sTo->setName("sto");
  dTo->setName("dto");
  dFrom->setName("dfrom");
  old->setName("old");
  file->setName("file");
  line->setName("line");

  BasicBlock *Entry = BasicBlock::Create(C, "entry", F);
  BasicBlock *Adjoint = BasicBlock::Create(C, "adjoint", F);
  BasicBlock *Spread = BasicBlock::Create(C, "spread", F);
  BasicBlock *Join = BasicBlock::Create(C, "join", F);
  BasicBlock *Other = BasicBlock::Create(C, "other", F);
  BasicBlock *Error = BasicBlock::Create(C, "error", F);
  BasicBlock *Restore = BasicBlock::Create(C, "restore", F);
  FlangRuntimeCalls RT(M, Entry);
  IRBuilder<> B(Entry);

  // Only REAL and COMPLEX elements have an adjoint to move, and a derived
  // type is not supported.
  B.CreateCondBr(RT.isDifferentiable(B, dTo), Adjoint, Other);

  B.SetInsertPoint(Other);
  Value *TypeCode = RT.type(B, dTo);
  Value *Derived = B.CreateICmpEQ(TypeCode, B.getInt32(FlangTypeStruct));
  Derived = B.CreateOr(Derived, B.CreateICmpSLT(TypeCode, B.getInt32(0)));
  B.CreateCondBr(Derived, Error, Restore);

  B.SetInsertPoint(Error);
  Value *Message = B.CreatePointerCast(
      B.CreateGlobalString("Enzyme: the derivative of a Fortran assignment "
                           "does not support derived types"),
      PtrTy);
  RT.callVoid(B, "_FortranAReportFatalUserError", {Message, file, line});
  B.CreateUnreachable();

  // Take the adjoint of `to` and zero it, before reading the adjoint of
  // `from`: the two may overlap.
  B.SetInsertPoint(Adjoint);
  Value *Taken = RT.createTemporary(B);
  RT.copyIn(B, Taken, dTo);
  Value *Zero = RT.createTemporary(B);
  RT.copyIn(B, Zero, dTo);
  Value *Bytes = RT.dataBytes(B, Taken);
  B.CreateMemSet(RT.base(B, Zero), B.getInt8(0), Bytes, MaybeAlign());
  RT.copyOut(B, dTo, Zero);
  B.CreateCondBr(B.CreateIsNull(dFrom), Join, Spread);

  // dfrom = SUM(SPREAD(dfrom, rank + 1, copies), rank + 1), where the taken
  // adjoint replaces all copies but the first. There are two copies, or one
  // more than `to` has elements if `from` is a scalar.
  B.SetInsertPoint(Spread);
  Value *FromSize = RT.size(B, dFrom);
  Value *Empty = B.CreateICmpEQ(FromSize, B.getInt64(0));
  Value *Divisor = B.CreateSelect(Empty, B.getInt64(1), FromSize);
  Value *Copies = B.CreateUDiv(RT.size(B, Taken), Divisor);
  Copies = B.CreateAdd(Copies, B.getInt64(1));
  Value *Dim = B.CreateAdd(RT.rank(B, dFrom), B.getInt32(1));
  Value *Stacked = RT.createTemporary(B);
  RT.callVoid(B, "_FortranASpread",
              {Stacked, dFrom, Dim, Copies, RT.Null, RT.NoLine});
  Value *First = B.CreateMul(FromSize, RT.elemLen(B, Stacked));
  Value *Rest = B.CreateInBoundsGEP(B.getInt8Ty(), RT.base(B, Stacked), First);
  B.CreateMemCpy(Rest, MaybeAlign(), RT.base(B, Taken), MaybeAlign(), Bytes);
  Value *Sum = RT.createTemporary(B);
  RT.callVoid(B, "_FortranASumDim",
              {Sum, Stacked, Dim, RT.Null, RT.NoLine, RT.Null});
  RT.copyOut(B, dFrom, Sum);
  RT.deallocate(B, Stacked);
  B.CreateBr(Join);

  B.SetInsertPoint(Join);
  RT.deallocate(B, Taken);
  B.CreateBr(Restore);

  // If the augmented forward pass allocated the shadow of `to` anew, free it
  // and move the old allocation back. MOVE_ALLOC between unallocated
  // descriptors does nothing.
  B.SetInsertPoint(Restore);
  Value *Unused = RT.createTemporary(B);
  Value *Reallocated = B.CreateIsNotNull(old);
  RT.free(B, B.CreateSelect(Reallocated, RT.base(B, dTo), RT.Null));
  Value *Target = B.CreateSelect(Reallocated, sTo, Unused);
  RT.setBase(B, Target, RT.Null);
  RT.moveAlloc(B, Target, B.CreateSelect(Reallocated, old, Unused));
  RT.free(B, dTo);
  RT.free(B, dFrom);
  B.CreateRetVoid();
  return F;
}

Function *getOrInsertFlangSumAdjoint(Module &M, Type *FT) {
  LLVMContext &C = M.getContext();
  Type *PtrTy = getInt8PtrTy(C);
  FunctionType *FnTy = FunctionType::get(Type::getVoidTy(C), {PtrTy, PtrTy, FT},
                                         /*isVarArg*/ false);
  Function *F = cast<Function>(
      M.getOrInsertFunction(FT->isFloatTy() ? "__enzyme_flang_sum_adjoint_f32"
                                            : "__enzyme_flang_sum_adjoint_f64",
                            FnTy)
          .getCallee());
  if (!F->empty())
    return F;
  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::AlwaysInline);

  Value *dX = F->getArg(0);
  Value *Mask = F->getArg(1);
  Value *dRet = F->getArg(2);
  dX->setName("dx");
  Mask->setName("mask");
  dRet->setName("dret");

  BasicBlock *Entry = BasicBlock::Create(C, "entry", F);
  BasicBlock *Present = BasicBlock::Create(C, "mask", F);
  BasicBlock *Scalar = BasicBlock::Create(C, "scalar", F);
  BasicBlock *All = BasicBlock::Create(C, "all", F);
  BasicBlock *AllLoop = BasicBlock::Create(C, "all.add", F);
  BasicBlock *AllNext = BasicBlock::Create(C, "all.added", F);
  BasicBlock *Masked = BasicBlock::Create(C, "masked", F);
  BasicBlock *MaskedLoop = BasicBlock::Create(C, "masked.add", F);
  BasicBlock *MaskedNext = BasicBlock::Create(C, "masked.added", F);
  BasicBlock *Done = BasicBlock::Create(C, "done", F);
  FlangRuntimeCalls RT(M, Entry);
  IRBuilder<> B(Entry);

  // Adds dret to the elements of the contiguous array \p Selected.
  auto Add = [&](Value *Selected, BasicBlock *Loop, BasicBlock *Next) {
    Value *N = RT.size(B, Selected);
    Value *Elements = B.CreatePointerCast(RT.base(B, Selected), getUnqual(FT));
    BasicBlock *Pre = B.GetInsertBlock();
    B.CreateCondBr(B.CreateICmpSGT(N, B.getInt64(0)), Loop, Next);
    B.SetInsertPoint(Loop);
    PHINode *I = B.CreatePHI(RT.I64, 2);
    I->addIncoming(B.getInt64(0), Pre);
    Value *Element = B.CreateInBoundsGEP(FT, Elements, I);
    B.CreateStore(B.CreateFAdd(B.CreateLoad(FT, Element), dRet), Element);
    Value *Inc = B.CreateAdd(I, B.getInt64(1), "", /*HasNUW*/ true,
                             /*HasNSW*/ true);
    I->addIncoming(Inc, Loop);
    B.CreateCondBr(B.CreateICmpSLT(Inc, N), Loop, Next);
    B.SetInsertPoint(Next);
  };

  B.CreateCondBr(B.CreateIsNull(Mask), All, Present);

  B.SetInsertPoint(Present);
  Value *Rank = RT.rank(B, Mask);
  B.CreateCondBr(B.CreateICmpEQ(Rank, B.getInt32(0)), Scalar, Masked);

  // A scalar mask selects all elements or none.
  B.SetInsertPoint(Scalar);
  Value *Any = RT.call(B, "_FortranAAny", B.getInt1Ty(),
                       {Mask, RT.Null, RT.NoLine, B.getInt32(0)});
  B.CreateCondBr(Any, All, Done);

  // dx = dx + dret
  B.SetInsertPoint(All);
  Value *Copy = RT.createTemporary(B);
  RT.copyIn(B, Copy, dX);
  Add(Copy, AllLoop, AllNext);
  RT.copyOut(B, dX, Copy);
  B.CreateBr(Done);

  // dx = UNPACK(PACK(dx, mask) + dret, mask, dx)
  B.SetInsertPoint(Masked);
  Value *Packed = RT.createTemporary(B);
  RT.callVoid(B, "_FortranAPack",
              {Packed, dX, Mask, RT.Null, RT.Null, RT.NoLine});
  Add(Packed, MaskedLoop, MaskedNext);
  Value *Unpacked = RT.createTemporary(B);
  RT.callVoid(B, "_FortranAUnpack",
              {Unpacked, Packed, Mask, dX, RT.Null, RT.NoLine});
  RT.copyOut(B, dX, Unpacked);
  RT.deallocate(B, Packed);
  B.CreateBr(Done);

  B.SetInsertPoint(Done);
  RT.free(B, dX);
  B.CreateRetVoid();
  return F;
}
