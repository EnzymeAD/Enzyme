//===- LibraryFuncs.h - Utilities for handling library functions ---------===//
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
// Automatically Synthesize Fast Gradients}, author = {Moses, William S. and
// Churavy, Valentin}, booktitle = {Advances in Neural Information Processing
// Systems 33}, year = {2020}, note = {To appear in},
// }
//
//===----------------------------------------------------------------------===//
//
// This file defines miscelaious utilities for handling library functions.
//
//===----------------------------------------------------------------------===//

#ifndef LIBRARYFUNCS_H_
#define LIBRARYFUNCS_H_

#include <llvm/ADT/StringMap.h>
#include <llvm/Analysis/AliasAnalysis.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include "Utils.h"

/// Return whether Name refers to the Rust runtime symbol UnmangledName,
/// either directly or under Rust v0 or legacy symbol mangling.
static inline bool isRustRuntimeFunction(llvm::StringRef Name,
                                         llvm::StringRef UnmangledName) {
  if (!Name.contains(UnmangledName))
    return false;
  if (Name == UnmangledName)
    return true;
  std::string Demangled = llvm::demangle(Name.str());
  llvm::StringRef DemangledRef(Demangled);
  if (!DemangledRef.consume_front("__rustc::"))
    return false;
  if (!DemangledRef.consume_front(UnmangledName))
    return false;
  return DemangledRef.empty() || startsWith(DemangledRef, "::h");
}

/// Return whether Name allocates memory managed by a garbage collector, which
/// is never explicitly deallocated (see freeKnownAllocation).
static inline bool isGCAllocationFunction(llvm::StringRef Name) {
  return Name == "julia.gc_alloc_obj" || Name == "jl_gc_alloc_typed" ||
         Name == "ijl_gc_alloc_typed" || Name == "jl_alloc_array_1d" ||
         Name == "ijl_alloc_array_1d" || Name == "jl_alloc_array_2d" ||
         Name == "ijl_alloc_array_2d" || Name == "jl_alloc_array_3d" ||
         Name == "ijl_alloc_array_3d" || Name == "jl_new_array" ||
         Name == "ijl_new_array" || Name == "jl_alloc_genericmemory" ||
         Name == "ijl_alloc_genericmemory" ||
         Name == "jl_alloc_genericmemory_unchecked" ||
         Name == "ijl_alloc_genericmemory_unchecked" ||
         Name == "julia.gc_alloc_memory";
}

/// Return whether Name is a Rust zero-initializing heap allocation shim.
static inline bool isRustZeroedAllocationFunction(llvm::StringRef Name) {
  return isRustRuntimeFunction(Name, "__rust_alloc_zeroed");
}

/// Return whether Name is a Rust heap allocation shim.
static inline bool isRustAllocationFunction(llvm::StringRef Name) {
  return isRustRuntimeFunction(Name, "__rust_alloc") ||
         isRustZeroedAllocationFunction(Name);
}

/// Return whether Name is a Rust heap deallocation shim.
static inline bool isRustDeallocationFunction(llvm::StringRef Name) {
  return isRustRuntimeFunction(Name, "__rust_dealloc");
}

/// Return whether Name is the Rust heap reallocation shim, which is called as
/// (ptr, old_size, align, new_size), where old_size is the size of the
/// allocation ptr currently refers to.
static inline bool isRustReallocationFunction(llvm::StringRef Name) {
  return isRustRuntimeFunction(Name, "__rust_realloc");
}

/// Return whether Name is a Rust allocator linkage marker shim.
static inline bool isRustNoAllocShimFunction(llvm::StringRef Name) {
  return isRustRuntimeFunction(Name, "__rust_no_alloc_shim_is_unstable") ||
         isRustRuntimeFunction(Name, "__rust_no_alloc_shim_is_unstable_v2");
}

/// Return whether Name is an inactive, non-freeing Rust runtime support shim.
static inline bool isRustInactiveRuntimeFunction(llvm::StringRef Name) {
  return isRustNoAllocShimFunction(Name) ||
         isRustRuntimeFunction(Name, "__rust_alloc_error_handler") ||
         isRustRuntimeFunction(Name, "rust_panic") ||
         isRustRuntimeFunction(Name, "__rust_start_panic") ||
         isRustRuntimeFunction(Name, "rust_begin_unwind") ||
         isRustRuntimeFunction(Name, "__rust_abort");
}

/// Return whether Name refers to Rust's `std::io::stdio::_print` or
/// `std::io::stdio::_eprint` under legacy or Rust v0 symbol mangling.
static inline bool isRustPrintFunction(llvm::StringRef Name) {
  if (startsWith(Name, "_ZN3std2io5stdio6_print") ||
      startsWith(Name, "_ZN3std2io5stdio7_eprint"))
    return true;
  if (!Name.contains("_print") && !Name.contains("_eprint"))
    return false;
  std::string Demangled = llvm::demangle(Name.str());
  llvm::StringRef DemangledRef(Demangled);
  for (llvm::StringRef Target :
       {"std::io::stdio::_print", "std::io::stdio::_eprint"}) {
    llvm::StringRef Rest = DemangledRef;
    if (Rest.consume_front(Target) &&
        (Rest.empty() || startsWith(Rest, "::h") || startsWith(Rest, " (")))
      return true;
  }
  return false;
}

/// Return whether Name refers to a Rust `core::fmt` helper under legacy or
/// Rust v0 symbol mangling.
static inline bool isRustFmtFunction(llvm::StringRef Name) {
  if (startsWith(Name, "_ZN4core3fmt"))
    return true;
  if (!Name.contains("core") || !Name.contains("fmt"))
    return false;
  std::string Demangled = llvm::demangle(Name.str());
  return startsWith(Demangled, "core::fmt::") ||
         startsWith(Demangled, "<core::fmt::");
}

static inline bool isCertainPrint(const llvm::StringRef name) {
  if (name == "printf" || name == "puts" || name == "fprintf" ||
      name == "putchar" || name == "fputc" ||
      startsWith(name,
                 "_ZStlsISt11char_traitsIcEERSt13basic_ostreamIcT_ES5_") ||
      startsWith(name, "_ZNSolsE") || startsWith(name, "_ZNSo9_M_insert") ||
      startsWith(name, "_ZSt16__ostream_insert") ||
      startsWith(name, "_ZNSo3put") || startsWith(name, "_ZSt4endl") ||
      startsWith(name, "_ZNSo5flushEv") || isRustPrintFunction(name) ||
      isRustFmtFunction(name) || name == "vprintf")
    return true;
  return false;
}

/// Return the Rust deallocation symbol corresponding to AllocationName in
/// ModuleRef.
static inline std::string
getRustDeallocationFunctionName(llvm::StringRef AllocationName,
                                llvm::Module &ModuleRef) {
  if (startsWith(AllocationName, "_R")) {
    std::string Mangled = AllocationName.str();
    llvm::StringRef ZeroedToken = "19___rust_alloc_zeroed";
    size_t ZeroedPos = Mangled.find(ZeroedToken.data());
    if (ZeroedPos != std::string::npos) {
      Mangled.replace(ZeroedPos, ZeroedToken.size(), "14___rust_dealloc");
      return Mangled;
    }
    llvm::StringRef AllocToken = "12___rust_alloc";
    size_t AllocPos = Mangled.find(AllocToken.data());
    if (AllocPos != std::string::npos) {
      Mangled.replace(AllocPos, AllocToken.size(), "14___rust_dealloc");
      return Mangled;
    }
  }
  for (llvm::Function &Candidate : ModuleRef) {
    if (isRustDeallocationFunction(Candidate.getName()))
      return Candidate.getName().str();
  }
  return "__rust_dealloc";
}

/// Return the name in ModuleRef of the Rust allocator shim UnmangledName
/// (__rust_alloc or __rust_dealloc) which belongs with the reallocation shim
/// ReallocationName.
static inline std::string
getRustReallocationCounterpartName(llvm::StringRef ReallocationName,
                                   llvm::StringRef UnmangledName,
                                   llvm::Module &ModuleRef) {
  if (ReallocationName == "__rust_realloc")
    return UnmangledName.str();
  if (startsWith(ReallocationName, "_R")) {
    // Rust v0 mangling writes an identifier as its length, an underscore if it
    // starts with one or with a digit, and the identifier itself.
    std::string Mangled = ReallocationName.str();
    llvm::StringRef ReallocToken = "14___rust_realloc";
    size_t ReallocPos = Mangled.find(ReallocToken.data());
    if (ReallocPos != std::string::npos) {
      Mangled.replace(ReallocPos, ReallocToken.size(),
                      std::to_string(UnmangledName.size()) + "_" +
                          UnmangledName.str());
      return Mangled;
    }
  }
  for (llvm::Function &Candidate : ModuleRef) {
    if (isRustRuntimeFunction(Candidate.getName(), UnmangledName))
      return Candidate.getName().str();
  }
  return UnmangledName.str();
}

class GradientUtils;
extern llvm::StringMap<std::function<llvm::Value *(
    llvm::IRBuilder<> &, llvm::CallInst *, llvm::ArrayRef<llvm::Value *>,
    GradientUtils *)>>
    shadowHandlers;
extern llvm::StringMap<
    std::function<llvm::CallInst *(llvm::IRBuilder<> &, llvm::Value *)>>
    shadowErasers;

/// Return whether a given function is a known C/C++ memory allocation function
/// For updating below one should read MemoryBuiltins.cpp, TargetLibraryInfo.cpp
static inline bool isAllocationFunction(const llvm::StringRef name,
                                        const llvm::TargetLibraryInfo &TLI) {
  if (name == "enzyme_allocator")
    return true;
  if (name == "calloc" || name == "malloc")
    return true;
  if (name == "_mlir_memref_to_llvm_alloc")
    return true;
  if (name == "swift_allocObject")
    return true;
  if (name == "__size_returning_new_experiment")
    return true;
  if (isRustAllocationFunction(name))
    return true;
  if (name == "julia.gc_alloc_obj" || name == "jl_gc_alloc_typed" ||
      name == "ijl_gc_alloc_typed")
    return true;
  if (shadowHandlers.find(name) != shadowHandlers.end())
    return true;

  using namespace llvm;
  llvm::LibFunc libfunc;
#if LLVM_VERSION_MAJOR >= 24
  libfunc = TLI.getLibFunc(name);
  if (libfunc == NotLibFunc)
    return false;
#else
  if (!TLI.getLibFunc(name, libfunc))
    return false;
#endif

  switch (libfunc) {
  case LibFunc_malloc:        // malloc(unsigned int);
  case LibFunc_valloc:        // valloc(unsigned int);
  case LibFunc_aligned_alloc: // aligned_alloc(size_t align, size_t size);

  case LibFunc_Znwj:                // new(unsigned int);
  case LibFunc_ZnwjRKSt9nothrow_t:  // new(unsigned int, nothrow);
  case LibFunc_ZnwjSt11align_val_t: // new(unsigned int, align_val_t)
  case LibFunc_ZnwjSt11align_val_tRKSt9nothrow_t: // new(unsigned int,
                                                  // align_val_t, nothrow)

  case LibFunc_Znwm:                // new(unsigned long);
  case LibFunc_ZnwmRKSt9nothrow_t:  // new(unsigned long, nothrow);
  case LibFunc_ZnwmSt11align_val_t: // new(unsigned long, align_val_t)
  case LibFunc_ZnwmSt11align_val_tRKSt9nothrow_t: // new(unsigned long,
                                                  // align_val_t, nothrow)

  case LibFunc_Znaj:                // new[](unsigned int);
  case LibFunc_ZnajRKSt9nothrow_t:  // new[](unsigned int, nothrow);
  case LibFunc_ZnajSt11align_val_t: // new[](unsigned int, align_val_t)
  case LibFunc_ZnajSt11align_val_tRKSt9nothrow_t: // new[](unsigned int,
                                                  // align_val_t, nothrow)

  case LibFunc_Znam:                // new[](unsigned long);
  case LibFunc_ZnamRKSt9nothrow_t:  // new[](unsigned long, nothrow);
  case LibFunc_ZnamSt11align_val_t: // new[](unsigned long, align_val_t)
  case LibFunc_ZnamSt11align_val_tRKSt9nothrow_t: // new[](unsigned long,
                                                  // align_val_t, nothrow)

  case LibFunc_msvc_new_int:               // new(unsigned int);
  case LibFunc_msvc_new_int_nothrow:       // new(unsigned int, nothrow);
  case LibFunc_msvc_new_longlong:          // new(unsigned long long);
  case LibFunc_msvc_new_longlong_nothrow:  // new(unsigned long long, nothrow);
  case LibFunc_msvc_new_array_int:         // new[](unsigned int);
  case LibFunc_msvc_new_array_int_nothrow: // new[](unsigned int, nothrow);
  case LibFunc_msvc_new_array_longlong:    // new[](unsigned long long);
  case LibFunc_msvc_new_array_longlong_nothrow: // new[](unsigned long long,
                                                // nothrow);

    // TODO strdup, strndup

    // TODO call, realloc, reallocf

    // TODO (perhaps) posix_memalign
    return true;
  default:
    return false;
  }
}

/// Return whether a given function frees a CUDA allocation. Their first
/// argument is the allocation being freed, which for the driver API is a
/// CUdeviceptr -- an integer at the LLVM level rather than a pointer.
static inline bool isCudaDeallocationFunction(const llvm::StringRef name) {
  return name == "cuMemFree" || name == "cuMemFree_v2" ||
         name == "cuMemFreeAsync" || name == "cudaFree" ||
         name == "cudaFreeAsync" || name == "cudaFreeHost";
}

/// Return whether a given function is a known C/C++ memory deallocation
/// function For updating below one should read MemoryBuiltins.cpp,
/// TargetLibraryInfo.cpp
static inline bool isDeallocationFunction(const llvm::StringRef name,
                                          const llvm::TargetLibraryInfo &TLI) {
  using namespace llvm;
  llvm::LibFunc libfunc;
  if (name == "_ZdlPvmSt11align_val_t")
    return true;
#if LLVM_VERSION_MAJOR >= 24
  libfunc = TLI.getLibFunc(name);
  if (libfunc == NotLibFunc) {
#else
  if (!TLI.getLibFunc(name, libfunc)) {
#endif
    if (name == "free")
      return true;
    if (name == "_mlir_memref_to_llvm_free")
      return true;
    if (isRustDeallocationFunction(name))
      return true;
    if (name == "swift_release")
      return true;
    // Counterparts of the CUDA allocations recognized in
    // AdjointGenerator::handleKnownCallDerivatives.
    if (isCudaDeallocationFunction(name))
      return true;
    return false;
  }

  switch (libfunc) {
  // void free(void*);
  case LibFunc_free:

  // void operator delete[](void*);
  case LibFunc_ZdaPv:
  // void operator delete(void*);
  case LibFunc_ZdlPv:
  // void operator delete[](void*);
  case LibFunc_msvc_delete_array_ptr32:
  // void operator delete[](void*);
  case LibFunc_msvc_delete_array_ptr64:
  // void operator delete(void*);
  case LibFunc_msvc_delete_ptr32:
  // void operator delete(void*);
  case LibFunc_msvc_delete_ptr64:

  // void operator delete[](void*, nothrow);
  case LibFunc_ZdaPvRKSt9nothrow_t:
  // void operator delete[](void*, unsigned int);
  case LibFunc_ZdaPvj:
  // void operator delete[](void*, unsigned long);
  case LibFunc_ZdaPvm:
  // void operator delete(void*, nothrow);
  case LibFunc_ZdlPvRKSt9nothrow_t:
  // void operator delete(void*, unsigned int);
  case LibFunc_ZdlPvj:
  // void operator delete(void*, unsigned long);
  case LibFunc_ZdlPvm:
  // void operator delete(void*, align_val_t)
  case LibFunc_ZdlPvSt11align_val_t:
  // void operator delete[](void*, align_val_t)
  case LibFunc_ZdaPvSt11align_val_t:
  // void operator delete[](void*, unsigned int);
  case LibFunc_msvc_delete_array_ptr32_int:
  // void operator delete[](void*, nothrow);
  case LibFunc_msvc_delete_array_ptr32_nothrow:
  // void operator delete[](void*, unsigned long long);
  case LibFunc_msvc_delete_array_ptr64_longlong:
  // void operator delete[](void*, nothrow);
  case LibFunc_msvc_delete_array_ptr64_nothrow:
  // void operator delete(void*, unsigned int);
  case LibFunc_msvc_delete_ptr32_int:
  // void operator delete(void*, nothrow);
  case LibFunc_msvc_delete_ptr32_nothrow:
  // void operator delete(void*, unsigned long long);
  case LibFunc_msvc_delete_ptr64_longlong:
  // void operator delete(void*, nothrow);
  case LibFunc_msvc_delete_ptr64_nothrow:
  // void operator delete(void*, align_val_t, nothrow)
  case LibFunc_ZdlPvSt11align_val_tRKSt9nothrow_t:
  // void operator delete[](void*, align_val_t, nothrow)
  case LibFunc_ZdaPvSt11align_val_tRKSt9nothrow_t:
    return true;
  default:
    return false;
  }
}

/// Given a call `orig` to the known allocation function `funcName`, return the
/// indices of the arguments of the call whose product is the number of bytes
/// being allocated.
static inline llvm::SmallVector<unsigned, 2>
getAllocationSizeArgIndices(const llvm::StringRef funcName,
                            const llvm::TargetLibraryInfo &TLI,
                            const llvm::CallBase *orig) {
  assert(isAllocationFunction(funcName, TLI) &&
         "can only compute the size of a known allocation function");
  if (funcName == "calloc")
    return {0, 1};
  if (funcName == "julia.gc_alloc_obj" || funcName == "jl_gc_alloc_typed" ||
      funcName == "ijl_gc_alloc_typed" || funcName == "aligned_alloc")
    return {1};
  if (funcName == "enzyme_allocator") {
    auto index = getAllocationIndexFromCall(orig);
    return {(unsigned)*index};
  }
  return {0};
}

/// Given a call `orig` to the known allocation function `funcName`, whose
/// arguments are `argValues`, return the number of bytes being allocated as an
/// i64, creating any instructions required to compute it with `bb`.
static inline llvm::Value *getKnownAllocationSize(
    llvm::IRBuilder<> &bb, llvm::ArrayRef<llvm::Value *> argValues,
    const llvm::StringRef funcName, const llvm::TargetLibraryInfo &TLI,
    const llvm::CallBase *orig) {
  using namespace llvm;
  auto i64 = Type::getInt64Ty(bb.getContext());
  Value *allocSize = nullptr;
  for (auto idx : getAllocationSizeArgIndices(funcName, TLI, orig)) {
    Value *arg = bb.CreateZExtOrTrunc(argValues[idx], i64);
    allocSize = allocSize ? bb.CreateMul(allocSize, arg, "", /*NUW*/ true,
                                         /*NSW*/ true)
                          : arg;
  }
  return allocSize;
}

/// A shadow allocation copies the attributes of its primal, but not the stores
/// that initialize the primal, so drop allockind("uninitialized") from it (as
/// Julia's codegen sets on fully initialized objects). Otherwise LLVM and
/// Julia's AllocOpt may take bytes of the shadow that are only zeroed later,
/// by Enzyme's memset or Julia's late-gc-lowering, to be undef. It must not be
/// marked "zeroed" either: neither the allocation nor late-gc-lowering zeroes
/// all of it, and LLVM would then drop Enzyme's memset as redundant.
static inline void dropUninitializedAllocKind(llvm::CallBase *alloc) {
  using namespace llvm;
  Attribute kind = alloc->getFnAttr(Attribute::AllocKind);
  if (!kind.isValid() || (kind.getAllocKind() & AllocFnKind::Uninitialized) ==
                             AllocFnKind::Unknown)
    return;
  alloc->removeFnAttr(Attribute::AllocKind);
  alloc->addFnAttr(Attribute::get(
      alloc->getContext(), Attribute::AllocKind,
      uint64_t(kind.getAllocKind() & ~AllocFnKind::Uninitialized)));
}

/// Julia (julia#60924) attaches julia.gc_alloc_ptr_offsets(i64 off, ...) to a
/// julia.gc_alloc_obj call to have late-gc-lowering null the GC pointer fields
/// at those byte offsets right after the allocation. For an allocation `orig`
/// of constant size that carries this bundle with constant offsets, append to
/// `ranges` the [begin, end) byte ranges that are not GC pointer fields, which
/// Julia does not zero, and return true. Otherwise return false.
static inline bool getJuliaNonGCPointerRanges(
    const llvm::CallBase *orig,
    llvm::SmallVectorImpl<std::pair<uint64_t, uint64_t>> &ranges) {
  using namespace llvm;
  if (!orig || getFuncNameFromCall(orig) != "julia.gc_alloc_obj")
    return false;
  auto bundle = orig->getOperandBundle("julia.gc_alloc_ptr_offsets");
  if (!bundle)
    return false;
  auto sizeC = dyn_cast<ConstantInt>(orig->getArgOperand(1));
  if (!sizeC)
    return false;
  uint64_t size = sizeC->getZExtValue();
  // Julia's GC pointer fields are sizeof(void*), the address space 0 size.
  uint64_t ptrSize = orig->getModule()->getDataLayout().getPointerSize();
  SmallVector<uint64_t, 4> offsets;
  for (auto &off : bundle->Inputs) {
    auto C = dyn_cast<ConstantInt>(off);
    if (!C || C->getZExtValue() + ptrSize > size)
      return false;
    offsets.push_back(C->getZExtValue());
  }
  llvm::sort(offsets);
  uint64_t start = 0;
  for (auto off : offsets) {
    if (off > start)
      ranges.emplace_back(start, off);
    start = std::max(start, off + ptrSize);
  }
  if (size > start)
    ranges.emplace_back(start, size);
  return true;
}

/// Zero the newly allocated `toZero`, made by the allocation function
/// `funcName` with arguments `argValues`, mirroring the original allocation
/// `orig`. If `skipJuliaGCPointers`, `toZero` is a fresh shadow that carries
/// the julia.gc_alloc_ptr_offsets bundle of `orig`, so Julia nulls its GC
/// pointer fields and only the bytes between them are zeroed here.
static inline void zeroKnownAllocation(llvm::IRBuilder<> &bb,
                                       llvm::Value *toZero,
                                       llvm::ArrayRef<llvm::Value *> argValues,
                                       const llvm::StringRef funcName,
                                       const llvm::TargetLibraryInfo &TLI,
                                       llvm::CallInst *orig,
                                       bool skipJuliaGCPointers = false) {
  using namespace llvm;
  assert(isAllocationFunction(funcName, TLI));

  // Don't re-zero an already-zero buffer
  if (funcName == "calloc" || isRustZeroedAllocationFunction(funcName))
    return;

  SmallVector<std::pair<uint64_t, uint64_t>, 4> ranges;
  if (skipJuliaGCPointers && getJuliaNonGCPointerRanges(orig, ranges)) {
    auto i8 = Type::getInt8Ty(toZero->getContext());
    for (auto &range : ranges) {
      Value *dst = toZero;
      if (range.first != 0)
        dst = bb.CreateInBoundsGEP(i8, dst, bb.getInt64(range.first));
      auto memset = bb.CreateMemSet(dst, ConstantInt::get(i8, 0),
                                    range.second - range.first, MaybeAlign());
      memset->addParamAttr(0, Attribute::NonNull);
    }
    return;
  }

  Value *allocSize = getKnownAllocationSize(bb, argValues, funcName, TLI, orig);
  Value *dst_arg = toZero;

  if (funcName == "__size_returning_new_experiment")
    dst_arg = bb.CreateExtractValue(dst_arg, 0);

  if (dst_arg->getType()->isIntegerTy())
    dst_arg = bb.CreateIntToPtr(dst_arg, getInt8PtrTy(toZero->getContext()));
  else
    dst_arg = bb.CreateBitCast(
        dst_arg, getInt8PtrTy(toZero->getContext(),
                              toZero->getType()->getPointerAddressSpace()));

  auto val_arg = ConstantInt::get(Type::getInt8Ty(toZero->getContext()), 0);
  auto memset = bb.CreateMemSet(dst_arg, val_arg, allocSize, MaybeAlign());
  memset->addParamAttr(0, Attribute::NonNull);
  if (auto CI = dyn_cast<ConstantInt>(allocSize)) {
    auto derefBytes = CI->getLimitedValue();
#if LLVM_VERSION_MAJOR >= 14
    memset->addDereferenceableParamAttr(0, derefBytes);
    memset->setAttributes(
        memset->getAttributes().addDereferenceableOrNullParamAttr(
            memset->getContext(), 0, derefBytes));
#else
    memset->addDereferenceableAttr(llvm::AttributeList::FirstArgIndex,
                                   derefBytes);
    memset->addDereferenceableOrNullAttr(llvm::AttributeList::FirstArgIndex,
                                         derefBytes);
#endif
  }
}

/// Perform the corresponding deallocation of tofree, given it was allocated by
/// allocationfn
// For updating below one should read MemoryBuiltins.cpp, TargetLibraryInfo.cpp
llvm::CallInst *freeKnownAllocation(llvm::IRBuilder<> &builder,
                                    llvm::Value *tofree,
                                    llvm::StringRef allocationfn,
                                    const llvm::DebugLoc &debuglocation,
                                    const llvm::TargetLibraryInfo &TLI,
                                    llvm::CallInst *orig,
                                    GradientUtils *gutils);

static inline bool isAllocationCall(const llvm::Value *TmpOrig,
                                    llvm::TargetLibraryInfo &TLI) {
  if (auto *CI = llvm::dyn_cast<llvm::CallBase>(TmpOrig)) {
    auto AttrList =
        CI->getAttributes().getAttributes(llvm::AttributeList::FunctionIndex);
    if (AttrList.hasAttribute("enzyme_allocation"))
      return true;
    if (auto Fn = getFunctionFromCall(CI))
      if (Fn->hasFnAttribute("enzyme_allocation"))
        return true;
    return isAllocationFunction(getFuncNameFromCall(CI), TLI);
  }
  return false;
}

static inline bool isDeallocationCall(const llvm::Value *TmpOrig,
                                      llvm::TargetLibraryInfo &TLI) {
  if (auto *CI = llvm::dyn_cast<llvm::CallBase>(TmpOrig)) {
    return isDeallocationFunction(getFuncNameFromCall(CI), TLI);
  }
  return false;
}

#endif
