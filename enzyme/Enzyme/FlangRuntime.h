//===- FlangRuntime.h - LLVM flang runtime functions known to Enzyme  -----===//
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
// Functions of the LLVM flang runtime (flang-rt) that act on Fortran
// descriptors: allocation, pointer association, initialization and copies.
// Their forward-mode derivative is the same call on the shadow descriptors.
// Also the IR builders for calls to the runtime and the reverse passes of
// flang's assignment and SUM.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_FLANG_RUNTIME_H
#define ENZYME_FLANG_RUNTIME_H

#include "llvm/ADT/StringRef.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"

#include "Utils.h"

#include <array>

// Constants of LLVM flang's ISO_Fortran_binding.h.
enum : int {
  FlangMaxRank = 15,
  FlangTypeHalfFloat = 25,
  FlangTypeFloat128Complex = 38,
  FlangTypeStruct = 42,
};

/// A flang runtime function whose derivative replays it on shadows.
struct FlangShadowReplay {
  const char *name;
  /// Arguments that are replaced by their shadows (descriptors, or the data
  /// address of PointerAssociateScalar); -1 marks an unused slot, and a null
  /// argument is absent. All other arguments (bounds, type info, stat, errmsg,
  /// source location, molds) are passed unchanged.
  std::array<int, 3> shadowArgs;
  /// Whether the call allocates the data of argument 0: the new shadow memory
  /// is then zeroed, as the tangent of freshly allocated memory is zero.
  bool allocates;
};

static const FlangShadowReplay FlangShadowReplays[] = {
    // allocatable.h
    {"_FortranAAllocatableInitIntrinsic", {0, -1, -1}, false},
    {"_FortranAAllocatableInitCharacter", {0, -1, -1}, false},
    {"_FortranAAllocatableInitDerived", {0, -1, -1}, false},
    {"_FortranAAllocatableInitIntrinsicForAllocate", {0, -1, -1}, false},
    {"_FortranAAllocatableInitCharacterForAllocate", {0, -1, -1}, false},
    {"_FortranAAllocatableInitDerivedForAllocate", {0, -1, -1}, false},
    {"_FortranAAllocatableApplyMold", {0, -1, -1}, false},
    {"_FortranAAllocatableSetBounds", {0, -1, -1}, false},
    {"_FortranAAllocatableSetDerivedLength", {0, -1, -1}, false},
    {"_FortranAAllocatableAllocate", {0, -1, -1}, true},
    {"_FortranAAllocatableAllocateSource", {0, 1, -1}, false},
    {"_FortranAMoveAlloc", {0, 1, -1}, false},
    {"_FortranAAllocatableDeallocate", {0, -1, -1}, false},
    {"_FortranAAllocatableDeallocatePolymorphic", {0, -1, -1}, false},
    {"_FortranAAllocatableDeallocateNoFinal", {0, -1, -1}, false},
    // pointer.h
    {"_FortranAPointerNullifyIntrinsic", {0, -1, -1}, false},
    {"_FortranAPointerNullifyCharacter", {0, -1, -1}, false},
    {"_FortranAPointerNullifyDerived", {0, -1, -1}, false},
    {"_FortranAPointerSetBounds", {0, -1, -1}, false},
    {"_FortranAPointerSetDerivedLength", {0, -1, -1}, false},
    {"_FortranAPointerApplyMold", {0, -1, -1}, false},
    {"_FortranAPointerAssociateScalar", {0, 1, -1}, false},
    {"_FortranAPointerAssociate", {0, 1, -1}, false},
    {"_FortranAPointerAssociateLowerBounds", {0, 1, -1}, false},
    {"_FortranAPointerAssociateRemapping", {0, 1, -1}, false},
    {"_FortranAPointerAssociateRemappingMonomorphic", {0, 1, -1}, false},
    {"_FortranAPointerAllocate", {0, -1, -1}, true},
    {"_FortranAPointerAllocateSource", {0, 1, -1}, false},
    {"_FortranAPointerDeallocate", {0, -1, -1}, false},
    {"_FortranAPointerDeallocatePolymorphic", {0, -1, -1}, false},
    // derived-api.h
    {"_FortranAInitialize", {0, -1, -1}, false},
    {"_FortranAInitializeClone", {0, 1, -1}, false},
    {"_FortranADestroy", {0, -1, -1}, false},
    {"_FortranADestroyWithoutFinalization", {0, -1, -1}, false},
    // assign.h (_FortranAAssign itself is handled on its own)
    {"_FortranAAssignTemporary", {0, 1, -1}, false},
    {"_FortranACopyInAssign", {0, 1, -1}, false},
    {"_FortranACopyOutAssignDirect", {0, 1, -1}, false},
    {"_FortranACopyOutAssign", {0, 1, -1}, false},
    // transformational.h
    {"_FortranAShallowCopyDirect", {0, 1, -1}, false},
    {"_FortranAPack", {0, 1, 3}, false},
    {"_FortranASpread", {0, 1, -1}, false},
    {"_FortranAUnpack", {0, 1, 3}, false},
    // reduction.h
    {"_FortranASumDim", {0, 1, -1}, false},
};

/// The replay rule of a flang runtime function, or null.
static inline const FlangShadowReplay *
getFlangShadowReplay(llvm::StringRef name) {
  if (name.substr(0, 9) != "_FortranA")
    return nullptr;
  for (auto &R : FlangShadowReplays)
    if (name == R.name)
      return &R;
  return nullptr;
}

/// Emits calls to the LLVM flang runtime and reads the leading members of a
/// CFI_cdesc_t: base_addr, elem_len, version (int), rank and type (one byte
/// each). Descriptors are passed as i8 pointers.
struct FlangRuntimeCalls {
  llvm::Module &M;
  /// The block for allocas.
  llvm::BasicBlock *Allocas;
  llvm::LLVMContext &C;
  llvm::PointerType *PtrTy;
  llvm::IntegerType *I32;
  llvm::IntegerType *I64;
  llvm::IntegerType *IndexTy;
  uint64_t PointerBytes;
  llvm::Constant *Null;
  llvm::Constant *NoLine;

  FlangRuntimeCalls(llvm::Module &M, llvm::BasicBlock *Allocas)
      : M(M), Allocas(Allocas), C(M.getContext()), PtrTy(getInt8PtrTy(C)),
        I32(llvm::Type::getInt32Ty(C)), I64(llvm::Type::getInt64Ty(C)),
        IndexTy(M.getDataLayout().getIntPtrType(C)),
        PointerBytes(M.getDataLayout().getPointerSize()),
        Null(llvm::ConstantPointerNull::get(PtrTy)),
        NoLine(llvm::ConstantInt::get(I32, 0)) {}

  /// The size of a descriptor of the maximal rank, without addendum.
  uint64_t descriptorBytes() const {
    uint64_t IndexBytes = M.getDataLayout().getTypeStoreSize(IndexTy);
    return 2 * PointerBytes + 8 + FlangMaxRank * 3 * IndexBytes;
  }

  llvm::Value *load(llvm::IRBuilder<> &B, llvm::Type *T,
                    llvm::Value *Descriptor, uint64_t Offset) const {
    llvm::Value *Address =
        B.CreateConstInBoundsGEP1_64(B.getInt8Ty(), Descriptor, Offset);
    return B.CreateLoad(T, B.CreatePointerCast(Address, getUnqual(T)));
  }
  llvm::Value *base(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    return load(B, PtrTy, Descriptor, 0);
  }
  void setBase(llvm::IRBuilder<> &B, llvm::Value *Descriptor,
               llvm::Value *Base) const {
    B.CreateStore(Base, B.CreatePointerCast(Descriptor, getUnqual(PtrTy)));
  }
  llvm::Value *elemLen(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    return B.CreateZExtOrTrunc(load(B, IndexTy, Descriptor, PointerBytes), I64);
  }
  llvm::Value *rank(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    return B.CreateZExt(
        load(B, B.getInt8Ty(), Descriptor, 2 * PointerBytes + 4), I32);
  }
  /// The CFI type code, which is signed (CFI_type_other is -1).
  llvm::Value *type(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    return B.CreateSExt(
        load(B, B.getInt8Ty(), Descriptor, 2 * PointerBytes + 5), I32);
  }

  /// Whether the elements are REAL or COMPLEX.
  llvm::Value *isDifferentiable(llvm::IRBuilder<> &B,
                                llvm::Value *Descriptor) const {
    llvm::Value *TypeCode = type(B, Descriptor);
    llvm::Value *AtLeast =
        B.CreateICmpSGE(TypeCode, B.getInt32(FlangTypeHalfFloat));
    llvm::Value *AtMost =
        B.CreateICmpSLE(TypeCode, B.getInt32(FlangTypeFloat128Complex));
    return B.CreateAnd(AtLeast, AtMost);
  }

  llvm::CallInst *call(llvm::IRBuilder<> &B, llvm::StringRef Name,
                       llvm::Type *Ret,
                       llvm::ArrayRef<llvm::Value *> Args) const {
    llvm::SmallVector<llvm::Type *, 8> Types;
    for (llvm::Value *Arg : Args)
      Types.push_back(Arg->getType());
    return B.CreateCall(
        M.getOrInsertFunction(Name, llvm::FunctionType::get(Ret, Types, false)),
        Args);
  }
  llvm::CallInst *callVoid(llvm::IRBuilder<> &B, llvm::StringRef Name,
                           llvm::ArrayRef<llvm::Value *> Args) const {
    return call(B, Name, llvm::Type::getVoidTy(C), Args);
  }

  llvm::Value *malloc(llvm::IRBuilder<> &B, uint64_t Bytes) const {
    return call(B, "malloc", PtrTy, {llvm::ConstantInt::get(IndexTy, Bytes)});
  }
  void free(llvm::IRBuilder<> &B, llvm::Value *Pointer) const {
    callVoid(B, "free", {Pointer});
  }

  /// \p Bytes of stack storage, zeroed at \p B.
  llvm::Value *createZeroed(llvm::IRBuilder<> &B, uint64_t Bytes) const {
    llvm::IRBuilder<> AB(Allocas, Allocas->begin());
    llvm::Type *StorageTy = llvm::ArrayType::get(I64, (Bytes + 7) / 8);
    llvm::Value *Storage =
        AB.CreatePointerCast(AB.CreateAlloca(StorageTy), PtrTy);
    B.CreateMemSet(Storage, B.getInt8(0), Bytes, llvm::MaybeAlign());
    return Storage;
  }
  /// Stack storage for a descriptor that the runtime establishes.
  llvm::Value *createTemporary(llvm::IRBuilder<> &B) const {
    return createZeroed(B, descriptorBytes());
  }

  /// SIZE(array).
  llvm::Value *size(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    return call(B, "_FortranASize", I64, {Descriptor, Null, NoLine});
  }
  /// SHAPE(array), in a zeroed buffer of the maximal rank.
  llvm::Value *shape(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    llvm::Value *Shape = createZeroed(B, shapeBytes());
    callVoid(B, "_FortranAShape",
             {Shape, Descriptor, B.getInt32(8), Null, NoLine});
    return Shape;
  }
  uint64_t shapeBytes() const { return 8 * FlangMaxRank; }
  /// The number of bytes of the elements of a contiguous array.
  llvm::Value *dataBytes(llvm::IRBuilder<> &B, llvm::Value *Descriptor) const {
    llvm::Value *Elements = size(B, Descriptor);
    return B.CreateMul(Elements, elemLen(B, Descriptor));
  }
  /// A malloc'ed descriptor of the shadow of the array of \p Descriptor: it
  /// is pointer associated with \p Descriptor, and has the base address of
  /// \p Shadow. The integer members of a shadow descriptor need not mirror
  /// the primal.
  llvm::Value *saveShadow(llvm::IRBuilder<> &B, llvm::Value *Descriptor,
                          llvm::Value *Shadow, uint64_t ExtraBytes = 0) const {
    llvm::Value *Saved = malloc(B, descriptorBytes() + ExtraBytes);
    callVoid(B, "_FortranAPointerAssociate", {Saved, Descriptor});
    setBase(B, Saved, base(B, Shadow));
    return Saved;
  }
  /// Establishes \p Temporary as a contiguous copy of \p Var.
  void copyIn(llvm::IRBuilder<> &B, llvm::Value *Temporary,
              llvm::Value *Var) const {
    callVoid(B, "_FortranACopyInAssign", {Temporary, Var, Null, NoLine});
  }
  /// Copies \p Temporary to \p Var and deallocates it.
  void copyOut(llvm::IRBuilder<> &B, llvm::Value *Var,
               llvm::Value *Temporary) const {
    callVoid(B, "_FortranACopyOutAssign", {Var, Temporary, Null, NoLine});
  }
  /// DEALLOCATE(allocatable).
  void deallocate(llvm::IRBuilder<> &B, llvm::Value *Allocatable) const {
    llvm::CallInst *CI = call(B, "_FortranAAllocatableDeallocate", I32,
                              {Allocatable, B.getFalse(), Null, Null, NoLine});
    CI->addParamAttr(1, llvm::Attribute::ZExt);
  }
  /// ALLOCATE(allocatable, MOLD=mold), if it is not allocated.
  void allocateIfUnallocated(llvm::IRBuilder<> &B, llvm::Value *Allocatable,
                             llvm::Value *Mold) const {
    llvm::Value *Rank = rank(B, Mold);
    callVoid(B, "_FortranAAllocatableApplyMold", {Allocatable, Mold, Rank});
#if LLVM_VERSION_MAJOR >= 22
    llvm::CallInst *CI =
        call(B, "_FortranAAllocatableAllocate", I32,
             {Allocatable, Null, B.getTrue(), Null, Null, NoLine, Null});
    CI->addParamAttr(2, llvm::Attribute::ZExt);
#elif LLVM_VERSION_MAJOR >= 21
    llvm::CallInst *CI =
        call(B, "_FortranAAllocatableAllocate", I32,
             {Allocatable, Null, B.getTrue(), Null, Null, NoLine});
    CI->addParamAttr(2, llvm::Attribute::ZExt);
#else
    llvm::CallInst *CI = call(B, "_FortranAAllocatableAllocate", I32,
                              {Allocatable, B.getTrue(), Null, Null, NoLine});
    CI->addParamAttr(1, llvm::Attribute::ZExt);
#endif
  }
  /// MOVE_ALLOC(from, to).
  void moveAlloc(llvm::IRBuilder<> &B, llvm::Value *To,
                 llvm::Value *From) const {
    llvm::CallInst *CI =
        call(B, "_FortranAMoveAlloc", I32,
             {To, From, Null, B.getFalse(), Null, Null, NoLine});
    CI->addParamAttr(3, llvm::Attribute::ZExt);
  }
};

/// Returns an internal always-inline function
///   void (ptr sTo, ptr dTo, ptr dFrom, ptr old, ptr file, i32 line)
/// that is the reverse pass of one lane of a flang assignment: it adds the
/// adjoint of `to` to that of `from` (if `dFrom` is not null) and zeroes it,
/// then restores the shadow allocation of `to` from before a reallocation (if
/// `old` is not null). `dTo` and `dFrom` are the malloc'ed descriptors saved
/// by the augmented forward pass, and are freed.
llvm::Function *getOrInsertFlangAssignAdjoint(llvm::Module &M);

/// Returns an internal always-inline function
///   void (ptr dx, ptr mask, FT dret)
/// that is the reverse pass of one lane of flang's SUM of the REAL array of
/// \p FT elements described by `dx`, a malloc'ed descriptor of its shadow
/// that is freed. It adds `dret` to the elements of the shadow that the
/// contiguous copy `mask` of the mask selects, or to all elements if `mask`
/// is null.
llvm::Function *getOrInsertFlangSumAdjoint(llvm::Module &M, llvm::Type *FT);

#endif // ENZYME_FLANG_RUNTIME_H
