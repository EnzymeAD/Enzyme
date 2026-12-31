//===- Utils.cpp - Definition of miscellaneous utilities ------------------===//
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
// This file defines miscellaneous utilities that are used as part of the
// AD process.
//
//===----------------------------------------------------------------------===//
#include "Utils.h"
#include "CApi.h"
#include "GradientUtils.h"
#include "TypeAnalysis/TypeAnalysis.h"

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Transforms/Utils/ScalarEvolutionExpander.h"
#else
#include "SCEV/ScalarEvolution.h"
#include "SCEV/ScalarEvolutionExpander.h"
#endif

#include "TypeAnalysis/TBAA.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/GetElementPtrTypeIterator.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Verifier.h"

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/TargetParser/Triple.h"
#else
#include "llvm/ADT/Triple.h"
#endif

#include "llvm-c/Core.h"
#include "llvm/IR/DiagnosticPrinter.h"

#include "BlasAttributor.inc"
#include "LibraryFuncs.h"

using namespace llvm;

extern "C" {
LLVMValueRef (*CustomErrorHandler)(const char *, LLVMValueRef, ErrorType,
                                   const void *, LLVMValueRef,
                                   LLVMBuilderRef) = nullptr;
LLVMValueRef (*CustomAllocator)(LLVMBuilderRef, LLVMTypeRef,
                                /*Count*/ LLVMValueRef,
                                /*Align*/ LLVMValueRef, uint8_t,
                                LLVMValueRef *) = nullptr;
void (*CustomZero)(LLVMBuilderRef, LLVMTypeRef,
                   /*Ptr*/ LLVMValueRef, uint8_t) = nullptr;
LLVMValueRef (*CustomDeallocator)(LLVMBuilderRef, LLVMValueRef) = nullptr;
void (*CustomRuntimeInactiveError)(LLVMBuilderRef, LLVMValueRef,
                                   LLVMValueRef) = nullptr;
LLVMValueRef *(*EnzymePostCacheStore)(LLVMValueRef, LLVMBuilderRef,
                                      uint64_t *size) = nullptr;
LLVMTypeRef (*EnzymeDefaultTapeType)(LLVMContextRef) = nullptr;
LLVMValueRef (*EnzymeUndefinedValueForType)(LLVMModuleRef, LLVMTypeRef,
                                            uint8_t) = nullptr;

LLVMValueRef (*EnzymeSanitizeDerivatives)(LLVMValueRef, LLVMValueRef toset,
                                          LLVMBuilderRef,
                                          LLVMValueRef) = nullptr;

extern llvm::cl::opt<bool> EnzymeZeroCache;

// default to false because lacpy is slow
llvm::cl::opt<bool>
    EnzymeLapackCopy("enzyme-lapack-copy", cl::init(false), cl::Hidden,
                     cl::desc("Use blas copy calls to cache matrices"));
llvm::cl::opt<bool>
    EnzymeBlasCopy("enzyme-blas-copy", cl::init(true), cl::Hidden,
                   cl::desc("Use blas copy calls to cache vectors"));
llvm::cl::opt<bool>
    EnzymeFastMath("enzyme-fast-math", cl::init(true), cl::Hidden,
                   cl::desc("Use fast math on derivative compuation"));
llvm::cl::opt<bool> EnzymeMemmoveWarning(
    "enzyme-memmove-warning", cl::init(true), cl::Hidden,
    cl::desc("Warn if using memmove implementation as a fallback for memmove"));
llvm::cl::opt<bool> EnzymeRuntimeError(
    "enzyme-runtime-error", cl::init(false), cl::Hidden,
    cl::desc("Emit Runtime errors instead of compile time ones"));

llvm::cl::opt<bool> EnzymeCheckDerivativeNaN(
    "enzyme-check-nan", cl::init(false), cl::Hidden,
    cl::desc("Add NaN checks to all derivative intermediate values"));

llvm::cl::opt<bool> EnzymeNonPower2Cache(
    "enzyme-non-power2-cache", cl::init(false), cl::Hidden,
    cl::desc("Disable caching of integers which are not a power of 2"));

llvm::cl::opt<int> EnzymeMaxTapeFields(
    "enzyme-max-tape-fields", cl::init(-1), cl::Hidden,
    cl::desc("Keep a subcall tape with more scalar fields than this in heap "
             "memory and pass it by pointer, instead of returning it by value "
             "(-1: never)"));

llvm::cl::opt<bool> EnzymeArgMemTypeDisambig(
    "enzyme-argmem-type-disambig", cl::init(true), cl::Hidden,
    cl::desc("Use type analysis to disambiguate argmem-only call writes from "
             "loads of disjoint scalar or pointer types"));
}

#define addAttribute addAttributeAtIndex
#define getAttribute getAttributeAtIndex

bool isFlangRuntimeNoFree(llvm::StringRef name) {
  for (auto prefix : {"_FortranAio", "_FortranAModInteger", "_FortranAModReal",
                      "_FortranAModuloInteger", "_FortranAModuloReal"})
    if (startsWith(name, prefix))
      return true;
  static const char *Names[] = {
      "_FortranAFlush",
      "_FortranAIndex1",
      "_FortranAIndex2",
      "_FortranAIndex4",
      "_FortranAScan1",
      "_FortranAScan2",
      "_FortranAScan4",
      "_FortranAVerify1",
      "_FortranAVerify2",
      "_FortranAVerify4",
      "_FortranACharacterCompareScalar",
      "_FortranACharacterCompareScalar1",
      "_FortranACharacterCompareScalar2",
      "_FortranACharacterCompareScalar4",
  };
  return llvm::is_contained(Names, name);
}

bool attributeKnownFunctions(llvm::Function &F) {
  bool changed = false;
  auto name = getFuncName(&F);
  if (name == "fprintf") {
    for (auto &arg : F.args()) {
      if (arg.getType()->isPointerTy()) {
        addFunctionNoCapture(&F, arg.getArgNo());
        changed = true;
      }
    }
  }
  if (F.getName().contains("__enzyme_float") ||
      F.getName().contains("__enzyme_double") ||
      F.getName().contains("__enzyme_integer") ||
      F.getName().contains("__enzyme_pointer") ||
      F.getName().contains("__enzyme_todense") ||
      F.getName().contains("__enzyme_ignore_derivatives") ||
      F.getName().contains("__enzyme_iter") ||
      F.getName().contains("__enzyme_virtualreverse")) {
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyReadsMemory();
    F.setOnlyWritesMemory();
#else
    F.addFnAttr(Attribute::ReadNone);
#endif
    if (!(F.getName().contains("__enzyme_todense") ||
          F.getName().contains("__enzyme_ignore_derivatives"))) {
      for (auto &arg : F.args()) {
        if (arg.getType()->isPointerTy()) {
          arg.addAttr(Attribute::ReadNone);
          addFunctionNoCapture(&F, arg.getArgNo());
        }
      }
    }
  }
  if (name == "memcmp" || name == "bcmp" || name == "strcmp" ||
      name == "strncmp" || name == "strspn" || name == "strcspn") {
    auto *FT = F.getFunctionType();
    bool allPtrArgs = FT->getNumParams() >= 2 &&
                      FT->getParamType(0)->isPointerTy() &&
                      FT->getParamType(1)->isPointerTy();
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    if (allPtrArgs)
      F.setOnlyAccessesArgMemory();
    F.setOnlyReadsMemory();
#else
    if (allPtrArgs)
      F.addFnAttr(Attribute::ArgMemOnly);
    F.addFnAttr(Attribute::ReadOnly);
#endif
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
    for (unsigned i = 0; i < 2 && i < FT->getNumParams(); i++)
      if (FT->getParamType(i)->isPointerTy()) {
        addFunctionNoCapture(&F, i);
        F.addParamAttr(i, Attribute::ReadOnly);
      }
  }
  if (name == "strlen" || name == "strnlen" || name == "wcslen") {
    auto *FT = F.getFunctionType();
    bool ptrArg = FT->getNumParams() >= 1 && FT->getParamType(0)->isPointerTy();
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    if (ptrArg)
      F.setOnlyAccessesArgMemory();
    F.setOnlyReadsMemory();
#else
    if (ptrArg)
      F.addFnAttr(Attribute::ArgMemOnly);
    F.addFnAttr(Attribute::ReadOnly);
#endif
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
    if (ptrArg) {
      addFunctionNoCapture(&F, 0);
      F.addParamAttr(0, Attribute::ReadOnly);
    }
  }
  if (name == "memchr" || name == "memrchr" || name == "strchr" ||
      name == "strrchr" || name == "strstr" || name == "strpbrk") {
    auto *FT = F.getFunctionType();
    bool twoPtrs = name == "strstr" || name == "strpbrk";
    bool allPtrArgs =
        FT->getNumParams() >= 1 && FT->getParamType(0)->isPointerTy() &&
        (!twoPtrs ||
         (FT->getNumParams() >= 2 && FT->getParamType(1)->isPointerTy()));
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    if (allPtrArgs)
      F.setOnlyAccessesArgMemory();
    F.setOnlyReadsMemory();
#else
    if (allPtrArgs)
      F.addFnAttr(Attribute::ArgMemOnly);
    F.addFnAttr(Attribute::ReadOnly);
#endif
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
    if (FT->getNumParams() >= 1 && FT->getParamType(0)->isPointerTy())
      F.addParamAttr(0, Attribute::ReadOnly);
    if (twoPtrs && FT->getNumParams() >= 2 &&
        FT->getParamType(1)->isPointerTy()) {
      addFunctionNoCapture(&F, 1);
      F.addParamAttr(1, Attribute::ReadOnly);
    }
  }
  if (name == "strcoll" || name == "strcasecmp" || name == "strncasecmp") {
    auto *FT = F.getFunctionType();
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyReadsMemory();
#else
    F.addFnAttr(Attribute::ReadOnly);
#endif
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
    for (unsigned i = 0; i < 2 && i < FT->getNumParams(); i++)
      if (FT->getParamType(i)->isPointerTy()) {
        addFunctionNoCapture(&F, i);
        F.addParamAttr(i, Attribute::ReadOnly);
      }
  }

  if (F.getName() ==
      "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_createERmm") {
    changed = true;
    F.addFnAttr(Attribute::NoFree);
  }
  // Canonical MPI name across calling conventions (C "MPI_Recv", "PMPI_Recv"
  // and Fortran "mpi_recv_" etc.). Parameter indices are shared between the
  // ABIs; the Fortran ABI only appends a trailing `ierr` argument.
  StringRef canonMPIName = canonicalizeMPIName(F.getName());
  if (canonMPIName == "MPI_Irecv") {
    auto FT = F.getFunctionType();
    bool PointerABI = true;
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    if (FT->getParamType(0)->isPointerTy()) {
      F.addParamAttr(0, Attribute::WriteOnly);
    } else {
      PointerABI = false;
    }
    // OpenMPI vs MPICH
    if (FT->getParamType(2)->isPointerTy()) {
      addFunctionNoCapture(&F, 2);
      F.addParamAttr(2, Attribute::ReadOnly);
    }
    if (FT->getParamType(6)->isPointerTy()) {
      F.addParamAttr(6, Attribute::WriteOnly);
    } else {
      PointerABI = false;
    }
    if (PointerABI) {
#if LLVM_VERSION_MAJOR >= 16
      F.setOnlyAccessesInaccessibleMemOrArgMem();
#else
      F.addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
    }
  }
  if (canonMPIName == "MPI_Isend") {
    auto FT = F.getFunctionType();
    bool PointerABI = true;
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    if (FT->getParamType(0)->isPointerTy()) {
      F.addParamAttr(0, Attribute::ReadOnly);
    } else {
      PointerABI = false;
    }
    // OpenMPI vs MPICH
    if (FT->getParamType(2)->isPointerTy()) {
      addFunctionNoCapture(&F, 2);
      F.addParamAttr(2, Attribute::ReadOnly);
    }
    if (FT->getParamType(6)->isPointerTy()) {
      F.addParamAttr(6, Attribute::WriteOnly);
    } else {
      PointerABI = false;
    }
    if (PointerABI) {
#if LLVM_VERSION_MAJOR >= 16
      F.setOnlyAccessesInaccessibleMemOrArgMem();
#else
      F.addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
    }
  }
  if (canonMPIName == "MPI_Comm_rank" || canonMPIName == "MPI_Comm_size") {
    auto FT = F.getFunctionType();
    bool PointerABI = true;
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);

    // OpenMPI vs MPICH
    if (FT->getParamType(0)->isPointerTy()) {
      addFunctionNoCapture(&F, 0);
      F.addParamAttr(0, Attribute::ReadOnly);
    }
    if (FT->getParamType(1)->isPointerTy()) {
      F.addParamAttr(1, Attribute::WriteOnly);
      addFunctionNoCapture(&F, 1);
    } else {
      PointerABI = false;
    }
    if (PointerABI) {
#if LLVM_VERSION_MAJOR >= 16
      F.setOnlyAccessesInaccessibleMemOrArgMem();
#else
      F.addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
    }
  }
  if (canonMPIName == "MPI_Wait") {
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    if (F.getFunctionType()->getParamType(0)->isPointerTy()) {
      addFunctionNoCapture(&F, 0);
    }
    if (F.getFunctionType()->getParamType(1)->isPointerTy()) {
      F.addParamAttr(1, Attribute::WriteOnly);
      addFunctionNoCapture(&F, 1);
    }
  }
  if (canonMPIName == "MPI_Waitall") {
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addFnAttr(Attribute::NoSync);
    if (F.getFunctionType()->getParamType(1)->isPointerTy()) {
      addFunctionNoCapture(&F, 1);
    }
    if (F.getFunctionType()->getParamType(2)->isPointerTy()) {
      F.addParamAttr(2, Attribute::WriteOnly);
      addFunctionNoCapture(&F, 2);
    }
  }
  // Map of MPI function name to the arg index of its type argument
  std::map<std::string, int> MPI_TYPE_ARGS = {
      {"MPI_Send", 2},      {"MPI_Ssend", 2},     {"MPI_Bsend", 2},
      {"MPI_Recv", 2},      {"MPI_Brecv", 2},     {"PMPI_Send", 2},
      {"PMPI_Ssend", 2},    {"PMPI_Bsend", 2},    {"PMPI_Recv", 2},
      {"PMPI_Brecv", 2},

      {"MPI_Isend", 2},     {"MPI_Irecv", 2},     {"PMPI_Isend", 2},
      {"PMPI_Irecv", 2},

      {"MPI_Reduce", 3},    {"PMPI_Reduce", 3},

      {"MPI_Allreduce", 3}, {"PMPI_Allreduce", 3}};
  {
    auto found = MPI_TYPE_ARGS.find(canonMPIName.str());
    if (found != MPI_TYPE_ARGS.end()) {
      for (auto user : F.users()) {
        if (auto CI = dyn_cast<CallBase>(user))
          if (CI->getCalledFunction() == &F) {
            if (Constant *C =
                    dyn_cast<Constant>(CI->getArgOperand(found->second))) {
              while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
                C = CE->getOperand(0);
              }
              if (auto GV = dyn_cast<GlobalVariable>(C)) {
                if (GV->getName() == "ompi_mpi_cxx_bool") {
                  changed = true;
                  CI->addAttribute(
                      AttributeList::FunctionIndex,
                      Attribute::get(CI->getContext(), "enzyme_inactive"));
                }
              }
            }
          }
      }
    }
  }

  if (F.getName() == "omp_get_max_threads" ||
      F.getName() == "omp_get_thread_num") {
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyAccessesInaccessibleMemory();
    F.setOnlyReadsMemory();
#else
    F.addFnAttr(Attribute::InaccessibleMemOnly);
    F.addFnAttr(Attribute::ReadOnly);
#endif
  }
  if (F.getName() == "frexp" || F.getName() == "frexpf" ||
      F.getName() == "frexpl") {
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyAccessesArgMemory();
#else
    F.addFnAttr(Attribute::ArgMemOnly);
#endif
    F.addParamAttr(1, Attribute::WriteOnly);
  }
  if (F.getName() == "__fd_sincos_1" || F.getName() == "__fd_cos_1" ||
      F.getName() == "__mth_i_ipowi") {
    changed = true;
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyReadsMemory();
    F.setOnlyWritesMemory();
#else
    F.addFnAttr(Attribute::ReadNone);
#endif
  }

  const char *NonEscapingFns[] = {
      "julia.ptls_states",
      "julia.get_pgcstack",
      "lgamma_r",
      "memcmp",
      "_ZNSt6chrono3_V212steady_clock3nowEv",
      "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEE9_M_"
      "createERmm",
      "_ZNKSt8__detail20_Prime_rehash_policy14_M_need_rehashEmmm",
      "fprintf",
      "fwrite",
      "fputc",
      "strtol",
      "getenv",
      "memchr",
      "cublasSetMathMode",
      "cublasSetStream_v2",
      "cuMemPoolTrimTo",
      "cuDeviceGetMemPool",
      "cuStreamSynchronize",
      "cuStreamDestroy",
      "cuStreamQuery",
      "cuCtxGetCurrent",
      "cuDeviceGet",
      "cuDeviceGetName",
      "cuDriverGetVersion",
      "cudaRuntimeGetVersion",
      "cuDeviceGetCount",
      "cuMemPoolGetAttribute",
      "cuMemGetInfo_v2",
      "cuDeviceGetAttribute",
      "cuDevicePrimaryCtxRetain",
  };
  for (auto fname : NonEscapingFns)
    if (name == fname) {
      changed = true;
      F.addAttribute(
          AttributeList::FunctionIndex,
          Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
    }
  // With -enzyme-global-activity a call to a function without body may free
  // memory or return an allocation needed in the reverse pass, and Enzyme
  // then differentiates even an inactive call to it.
  // These LLVM flang runtime queries are also in KnownInactiveFunctions.
  const char *FlangRuntimeQueries[] = {
      // LLVM flang runtime: time
      "_FortranACpuTime",
      "_FortranADateAndTime",
      "_FortranAEtime",
      "_FortranASystemClockCount",
      "_FortranASystemClockCountRate",
      "_FortranASystemClockCountMax",
      "_FortranATimef",
      // LLVM flang runtime: command line and environment
      "_FortranAArgumentCount",
      "_FortranAGetCommand",
      "_FortranAGetCommandArgument",
      "_FortranAGetEnvVariable",
      "_FortranAGetCwd",
      "_FortranAHostnm",
      "_FortranAGetPID",
      "_FortranAGetUID",
      "_FortranAGetGID",
  };
  if (llvm::is_contained(FlangRuntimeQueries, name)) {
    changed = true;
    F.addFnAttr(Attribute::NoFree);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
  }
  // These LLVM flang runtime functions do not free memory of the program
  // (see isFlangRuntimeNoFree, used by CreateNoFree) and, like the
  // termination calls, do not return or store an allocation into it.
  if (isFlangRuntimeNoFree(name) || name == "_FortranAStopStatement" ||
      name == "_FortranAStopStatementText" ||
      name == "_FortranAReportFatalUserError" || name == "_FortranAExit" ||
      name == "_FortranAAbort") {
    changed = true;
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
  }
  // The OpenMP runtime calls of worksharing loops and synchronization neither
  // free memory of the program nor hand an allocation to it.
  const char *OpenMPRuntimeCalls[] = {
      "__kmpc_global_thread_num",
      "__kmpc_for_static_init_4",
      "__kmpc_for_static_init_4u",
      "__kmpc_for_static_init_8",
      "__kmpc_for_static_init_8u",
      "__kmpc_for_static_fini",
      "__kmpc_barrier",
      "__kmpc_critical",
      "__kmpc_end_critical",
      "omp_get_thread_num",
      "omp_get_num_threads",
      "omp_get_max_threads",
  };
  if (llvm::is_contained(OpenMPRuntimeCalls, name)) {
    changed = true;
    F.addFnAttr(Attribute::NoFree);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
  }
  const char *SystemAndStringCalls[] = {
      "strtol",
      "strtoul",
      "strtoll",
      "strtoull",
      "__isoc23_strtol",
      "__isoc23_strtoul",
      "__isoc23_strtoll",
      "__isoc23_strtoull",
      "open",
      "open64",
      "close",
      "sched_getaffinity",
      "gettimeofday",
      "clock_gettime",
      "time",
  };
  if (llvm::is_contained(SystemAndStringCalls, name)) {
    changed = true;
    F.addFnAttr(Attribute::NoFree);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
  }
  if (startsWith(name, "__atomic_load") || startsWith(name, "__atomic_store") ||
      startsWith(name, "__atomic_exchange") ||
      startsWith(name, "__atomic_compare_exchange")) {
    changed = true;
    F.addFnAttr(Attribute::NoUnwind);
    F.addFnAttr(Attribute::NoRecurse);
    F.addFnAttr(Attribute::WillReturn);
    F.addFnAttr(Attribute::NoFree);
    F.addAttribute(
        AttributeList::FunctionIndex,
        Attribute::get(F.getContext(), "enzyme_no_escaping_allocation"));
#if LLVM_VERSION_MAJOR >= 16
    F.setOnlyAccessesInaccessibleMemOrArgMem();
#else
    F.addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
    auto *FT = F.getFunctionType();
    for (unsigned i = 0; i < FT->getNumParams(); ++i) {
      if (FT->getParamType(i)->isPointerTy())
        addFunctionNoCapture(&F, i);
    }
    if (startsWith(name, "__atomic_load_") && FT->getNumParams() == 2 &&
        FT->getParamType(0)->isPointerTy()) {
#if LLVM_VERSION_MAJOR >= 16
      F.setOnlyReadsMemory();
#else
      F.addFnAttr(Attribute::ReadOnly);
#endif
      F.addParamAttr(0, Attribute::ReadOnly);
    } else if (startsWith(name, "__atomic_store_") && FT->getNumParams() == 3 &&
               FT->getParamType(0)->isPointerTy()) {
#if LLVM_VERSION_MAJOR >= 16
      F.setOnlyWritesMemory();
#else
      F.addFnAttr(Attribute::WriteOnly);
#endif
      F.addParamAttr(0, Attribute::WriteOnly);
    } else if (name == "__atomic_load" && FT->getNumParams() == 4 &&
               FT->getParamType(1)->isPointerTy() &&
               FT->getParamType(2)->isPointerTy()) {
      F.addParamAttr(1, Attribute::ReadOnly);
      F.addParamAttr(2, Attribute::WriteOnly);
    } else if (name == "__atomic_store" && FT->getNumParams() == 4 &&
               FT->getParamType(1)->isPointerTy() &&
               FT->getParamType(2)->isPointerTy()) {
      F.addParamAttr(1, Attribute::WriteOnly);
      F.addParamAttr(2, Attribute::ReadOnly);
    }
  }
  changed |= attributeTablegen(F);
  return changed;
}

LLVMBuilderRef startCallbackBuilder(IRBuilder<> &B) {
#if LLVM_VERSION_MAJOR >= 24
  BasicBlock *BB = B.GetInsertBlock();
  assert(BB && BB->getParent() &&
         "a builder handed to a C callback needs an insertion point in a "
         "function");
  LLVMBuilderRef Ref = LLVMCreateBuilderForModule(wrap(BB->getModule()));
  IRBuilder<> &C = *unwrap(Ref);
  C.restoreIP(B.saveIP());
  C.SetCurrentDebugLocation(B.getCurrentDebugLocation());
  C.setFastMathFlags(B.getFastMathFlags());
  return Ref;
#else
  return wrap(&B);
#endif
}

void finishCallbackBuilder(LLVMBuilderRef Ref, IRBuilder<> &B) {
#if LLVM_VERSION_MAJOR >= 24
  B.restoreIP(unwrap(Ref)->saveIP());
  LLVMDisposeBuilder(Ref);
#endif
}

void ZeroMemory(llvm::IRBuilder<> &Builder, llvm::Type *T, llvm::Value *obj,
                bool isTape) {
  if (CustomZero) {
    LLVMBuilderRef BR = startCallbackBuilder(Builder);
    CustomZero(BR, wrap(T), wrap(obj), isTape);
    finishCallbackBuilder(BR, Builder);
  } else {
    Builder.CreateStore(Constant::getNullValue(T), obj);
  }
}

llvm::SmallVector<llvm::Instruction *, 2> PostCacheStore(llvm::StoreInst *SI,
                                                         llvm::IRBuilder<> &B) {
  SmallVector<llvm::Instruction *, 2> res;
  if (EnzymePostCacheStore) {
    uint64_t size = 0;
    LLVMBuilderRef BR = startCallbackBuilder(B);
    auto ptr = EnzymePostCacheStore(wrap(SI), BR, &size);
    finishCallbackBuilder(BR, B);
    for (size_t i = 0; i < size; i++) {
      res.push_back(cast<Instruction>(unwrap(ptr[i])));
    }
    free(ptr);
  }
  return res;
}

llvm::PointerType *getDefaultAnonymousTapeType(llvm::LLVMContext &C) {
  if (EnzymeDefaultTapeType)
    return cast<PointerType>(unwrap(EnzymeDefaultTapeType(wrap(&C))));
  return getInt8PtrTy(C);
}

/// Number of scalar fields in \p T, saturating at \p Limit.
static uint64_t countScalarFields(Type *T, uint64_t Limit) {
  if (auto ST = dyn_cast<StructType>(T)) {
    uint64_t N = 0;
    for (auto E : ST->elements()) {
      N += countScalarFields(E, Limit);
      if (N >= Limit)
        return Limit;
    }
    return N;
  }
  uint64_t Count = 0;
  Type *Elem = nullptr;
  if (auto AT = dyn_cast<ArrayType>(T)) {
    Count = AT->getNumElements();
    Elem = AT->getElementType();
  } else if (auto VT = dyn_cast<FixedVectorType>(T)) {
    Count = VT->getNumElements();
    Elem = VT->getElementType();
  } else {
    return 1;
  }
  uint64_t PerElem = countScalarFields(Elem, Limit);
  if (PerElem == 0)
    return 0;
  // Both factors are at most Limit here, so the product cannot overflow.
  return std::min(std::min(Count, Limit) * PerElem, Limit);
}

bool isLargeTapeType(Type *T) {
  if (EnzymeMaxTapeFields < 0)
    return false;
  uint64_t Max = EnzymeMaxTapeFields;
  return countScalarFields(T, Max + 1) > Max;
}

Function *getOrInsertExponentialAllocator(Module &M, Function *newFunc,
                                          bool ZeroInit, llvm::Type *RT) {
  bool custom = true;
  llvm::PointerType *allocType;
  {
    auto i64 = Type::getInt64Ty(newFunc->getContext());
    BasicBlock *BB = BasicBlock::Create(M.getContext(), "entry", newFunc);
    IRBuilder<> B(BB);
    auto P = B.CreatePHI(i64, 1);
    CallInst *malloccall;
    Instruction *SubZero = nullptr;
    CreateAllocation(B, RT, P, "tapemem", &malloccall, &SubZero)->getType();
    if (auto F = getFunctionFromCall(malloccall)) {
      custom = F->getName() != "malloc";
    }
    allocType = cast<PointerType>(malloccall->getType());
    if (ZeroInit && !SubZero)
      ZeroInit = false;
    BB->eraseFromParent();
  }

  Type *types[] = {allocType, Type::getInt64Ty(M.getContext()),
                   Type::getInt64Ty(M.getContext())};
  std::string name = "__enzyme_exponentialallocation";
  if (ZeroInit)
    name += "zero";
  if (custom)
    name += ".custom@" + std::to_string((size_t)RT);

  FunctionType *FT = FunctionType::get(allocType, types, false);
  AttributeList AL;
  if (newFunc->hasFnAttribute("enzymejl_world")) {
    AL = AL.addFnAttribute(newFunc->getContext(),
                           newFunc->getFnAttribute("enzymejl_world"));
  }
  Function *F = cast<Function>(M.getOrInsertFunction(name, FT, AL).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::AlwaysInline);
  F->addFnAttr(Attribute::NoUnwind);
  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *grow = BasicBlock::Create(M.getContext(), "grow", F);
  BasicBlock *ok = BasicBlock::Create(M.getContext(), "ok", F);

  IRBuilder<> B(entry);

  Argument *ptr = F->arg_begin();
  ptr->setName("ptr");
  Argument *size = ptr + 1;
  size->setName("size");
  Argument *tsize = size + 1;
  tsize->setName("tsize");

  Value *hasOne = B.CreateICmpNE(
      B.CreateAnd(size, ConstantInt::get(size->getType(), 1, false)),
      ConstantInt::get(size->getType(), 0, false));
  auto popCnt = getIntrinsicDeclaration(&M, Intrinsic::ctpop, {types[1]});

  B.CreateCondBr(
      B.CreateAnd(B.CreateICmpULT(B.CreateCall(popCnt, {size}),
                                  ConstantInt::get(types[1], 3, false)),
                  hasOne),
      grow, ok);

  B.SetInsertPoint(grow);

  auto lz =
      B.CreateCall(getIntrinsicDeclaration(&M, Intrinsic::ctlz, {types[1]}),
                   {size, ConstantInt::getTrue(M.getContext())});
  Value *next =
      B.CreateShl(tsize, B.CreateSub(ConstantInt::get(types[1], 64, false), lz,
                                     "", true, true));

  Value *gVal;

  Value *halfNext = B.CreateLShr(next, ConstantInt::get(next->getType(), 1));
  Value *isFirstSize =
      B.CreateICmpEQ(size, ConstantInt::get(size->getType(), 1));
  Value *prevSize = B.CreateSelect(
      isFirstSize, ConstantInt::get(next->getType(), 0), halfNext);

  // NVPTX and AMDGPU device code have malloc and free but no realloc.
  auto Arch = llvm::Triple(M.getTargetTriple()).getArch();
  bool forceMalloc = Arch == Triple::nvptx || Arch == Triple::nvptx64 ||
                     Arch == Triple::amd_target;

  if (!custom && !forceMalloc) {
    auto reallocF = M.getOrInsertFunction("realloc", allocType, allocType,
                                          Type::getInt64Ty(M.getContext()));

    Value *args[] = {B.CreatePointerCast(ptr, allocType), next};
    gVal = B.CreateCall(reallocF, args);
  } else {
    Value *tsize = ConstantInt::get(
        next->getType(),
        newFunc->getParent()->getDataLayout().getTypeAllocSizeInBits(RT) / 8);
    auto elSize = B.CreateUDiv(next, tsize, "", /*isExact*/ true);
    Instruction *SubZero = nullptr;
    gVal = CreateAllocation(B, RT, elSize, "", nullptr, &SubZero);

    Type *bTy =
        getPointerType(Type::getInt8Ty(gVal->getContext()),
                       cast<PointerType>(gVal->getType())->getAddressSpace());
    gVal = B.CreatePointerCast(gVal, bTy);
    auto pVal = B.CreatePointerCast(ptr, gVal->getType());

    Value *margs[] = {gVal, pVal, prevSize,
                      ConstantInt::getFalse(M.getContext())};
    Type *tys[] = {margs[0]->getType(), margs[1]->getType(),
                   margs[2]->getType()};
    auto memsetF = getIntrinsicDeclaration(&M, Intrinsic::memcpy, tys);
    B.CreateCall(memsetF, margs);
    if (SubZero) {
      ZeroInit = false;
      IRBuilder<> BB(SubZero);
      Value *zeroSize = BB.CreateSub(next, prevSize);
      Value *tmp = SubZero->getOperand(0);
      Type *tmpT = tmp->getType();
      tmp = BB.CreatePointerCast(tmp, bTy);
      tmp = BB.CreateInBoundsGEP(Type::getInt8Ty(tmp->getContext()), tmp,
                                 prevSize);
      tmp = BB.CreatePointerCast(tmp, tmpT);
      SubZero->setOperand(0, tmp);
      SubZero->setOperand(2, zeroSize);
    }
    // Unlike realloc, allocating a replacement buffer and copying into it does
    // not release the superseded buffer; skip the initial growth where ptr has
    // no prior allocation.
    if (!custom || CustomDeallocator) {
      BasicBlock *freePrevious =
          BasicBlock::Create(M.getContext(), "freeprev", F);
      BasicBlock *afterFree =
          BasicBlock::Create(M.getContext(), "afterfree", F);
      B.CreateCondBr(isFirstSize, afterFree, freePrevious);
      B.SetInsertPoint(freePrevious);
      CreateDealloc(B, ptr);
      B.CreateBr(afterFree);
      B.SetInsertPoint(afterFree);
    }
  }

  if (ZeroInit) {
    Value *zeroSize = B.CreateSub(next, prevSize);

    Value *margs[] = {B.CreateInBoundsGEP(B.getInt8Ty(), gVal, prevSize),
                      B.getInt8(0), zeroSize, B.getFalse()};
    Type *tys[] = {margs[0]->getType(), margs[2]->getType()};
    auto memsetF = getIntrinsicDeclaration(&M, Intrinsic::memset, tys);
    B.CreateCall(memsetF, margs);
  }
  gVal = B.CreatePointerCast(gVal, ptr->getType());

  BasicBlock *growthEnd = B.GetInsertBlock();
  B.CreateBr(ok);
  B.SetInsertPoint(ok);
  auto phi = B.CreatePHI(ptr->getType(), 2);
  phi->addIncoming(gVal, growthEnd);
  phi->addIncoming(ptr, entry);
  B.CreateRet(phi);
  return F;
}

llvm::Value *CreateReAllocation(llvm::IRBuilder<> &B, llvm::Value *prev,
                                llvm::Type *T, llvm::Value *OuterCount,
                                llvm::Value *InnerCount,
                                const llvm::Twine &Name,
                                llvm::CallInst **caller, bool ZeroMem) {
  auto newFunc = B.GetInsertBlock()->getParent();

  Value *tsize = ConstantInt::get(
      InnerCount->getType(),
      newFunc->getParent()->getDataLayout().getTypeAllocSizeInBits(T) / 8);

  Value *idxs[] = {
      /*ptr*/
      prev,
      /*incrementing value to increase when it goes past a power of two*/
      OuterCount,
      /*buffer size (element x subloops)*/
      B.CreateMul(tsize, InnerCount, "", /*NUW*/ true,
                  /*NSW*/ true)};

  auto realloccall =
      B.CreateCall(getOrInsertExponentialAllocator(*newFunc->getParent(),
                                                   newFunc, ZeroMem, T),
                   idxs, Name);
  if (caller)
    *caller = realloccall;
  return realloccall;
}

Value *CreateAllocation(IRBuilder<> &Builder, llvm::Type *T, Value *Count,
                        const Twine &Name, CallInst **caller,
                        Instruction **ZeroMem, bool isDefault) {
  Value *res;
  auto &M = *Builder.GetInsertBlock()->getParent()->getParent();
  auto AlignI = M.getDataLayout().getTypeAllocSizeInBits(T) / 8;

  // On 32-bit targets (wasm32-wasi, 32-bit ARM/x86, etc.) the C ABI's
  // malloc takes size_t = i32; if upstream tape-cache math widened
  // Count to i64, feeding it straight into CreateMalloc emits
  // `call i8* @malloc(i64 ...)` against wasi-libc's `malloc(i32)` and
  // traps at load with signature_mismatch:malloc. Truncate Count to the
  // target IntPtrType only when Count is WIDER than IntPtrTy -- narrower
  // Counts are already handled correctly by LLVM's usual i64-widening
  // before the malloc call on 64-bit hosts, and altering that path would
  // rearrange the golden IR that existing FileCheck tests record.
  //
  // CustomAllocator is a user-supplied callback whose type contract we
  // preserve unchanged.
  Type *IntPtrTy = M.getDataLayout().getIntPtrType(M.getContext(), 0);
  Value *AllocCount = Count;
  Type *AllocSizeTy = Count->getType();
  if (!CustomAllocator && AllocSizeTy->isIntegerTy() &&
      IntPtrTy->isIntegerTy() &&
      AllocSizeTy->getIntegerBitWidth() > IntPtrTy->getIntegerBitWidth()) {
    AllocCount = Builder.CreateTrunc(Count, IntPtrTy, Name + ".size");
    AllocSizeTy = IntPtrTy;
  }
  auto Align = ConstantInt::get(AllocSizeTy, AlignI);

  CallInst *malloccall = nullptr;
  if (CustomAllocator) {
    LLVMValueRef wzeromem = nullptr;
    LLVMBuilderRef BR = startCallbackBuilder(Builder);
    res = unwrap(CustomAllocator(BR, wrap(T), wrap(Count), wrap(Align),
                                 isDefault, ZeroMem ? &wzeromem : nullptr));
    finishCallbackBuilder(BR, Builder);
    if (isa<UndefValue>(res))
      return res;
    if (isa<Constant>(res))
      return res;
    if (auto I = dyn_cast<Instruction>(res))
      I->setName(Name);

    malloccall = dyn_cast<CallInst>(res);
    if (malloccall == nullptr) {
      malloccall = cast<CallInst>(cast<Instruction>(res)->getOperand(0));
    }
    if (ZeroMem) {
      *ZeroMem = cast_or_null<Instruction>(unwrap(wzeromem));
      ZeroMem = nullptr;
    }
  } else {
#if LLVM_VERSION_MAJOR >= 24
    res = Builder.CreateMalloc(AllocSizeTy, Align, AllocCount, nullptr, Name);
#elif LLVM_VERSION_MAJOR > 17
    res =
        Builder.CreateMalloc(AllocSizeTy, T, Align, AllocCount, nullptr, Name);
#else
    if (Builder.GetInsertPoint() == Builder.GetInsertBlock()->end()) {
      res = CallInst::CreateMalloc(Builder.GetInsertBlock(), AllocSizeTy, T,
                                   Align, AllocCount, nullptr, Name);
      Builder.SetInsertPoint(Builder.GetInsertBlock());
    } else {
      res = CallInst::CreateMalloc(&*Builder.GetInsertPoint(), AllocSizeTy, T,
                                   Align, AllocCount, nullptr, Name);
    }
    if (!cast<Instruction>(res)->getParent())
      Builder.Insert(cast<Instruction>(res));
#endif

    malloccall = dyn_cast<CallInst>(res);
    if (malloccall == nullptr) {
      malloccall = cast<CallInst>(cast<Instruction>(res)->getOperand(0));
    }

    // Assert computation of size of array doesn't wrap.  Match against the
    // (possibly-cast) size operand `AllocCount` that CreateMalloc actually
    // consumed -- on 64-bit hosts where no cast was needed this is still
    // pointer-equal to `Count`, so the identity check still fires.
    if (auto BI = dyn_cast<BinaryOperator>(malloccall->getArgOperand(0))) {
      if (BI->getOpcode() == BinaryOperator::Mul) {
        if ((BI->getOperand(0) == Align && BI->getOperand(1) == AllocCount) ||
            (BI->getOperand(1) == Align && BI->getOperand(0) == AllocCount))
          BI->setHasNoSignedWrap(true);
        BI->setHasNoUnsignedWrap(true);
      }
    }

    if (auto ci = dyn_cast<ConstantInt>(Count)) {
#if LLVM_VERSION_MAJOR >= 14
      malloccall->addDereferenceableRetAttr(ci->getLimitedValue() * AlignI);
#if !defined(FLANG)
      AttrBuilder B(ci->getContext());
#else
      AttrBuilder B;
#endif
      B.addDereferenceableOrNullAttr(ci->getLimitedValue() * AlignI);
      malloccall->setAttributes(malloccall->getAttributes().addRetAttributes(
          malloccall->getContext(), B));
#else
      malloccall->addDereferenceableAttr(llvm::AttributeList::ReturnIndex,
                                         ci->getLimitedValue() * AlignI);
      malloccall->addDereferenceableOrNullAttr(llvm::AttributeList::ReturnIndex,
                                               ci->getLimitedValue() * AlignI);
#endif
      // malloccall->removeAttribute(llvm::AttributeList::ReturnIndex,
      // Attribute::DereferenceableOrNull);
    }
#if LLVM_VERSION_MAJOR >= 14
    malloccall->addAttributeAtIndex(AttributeList::ReturnIndex,
                                    Attribute::NoAlias);
    malloccall->addAttributeAtIndex(AttributeList::ReturnIndex,
                                    Attribute::NonNull);
#else
    malloccall->addAttribute(AttributeList::ReturnIndex, Attribute::NoAlias);
    malloccall->addAttribute(AttributeList::ReturnIndex, Attribute::NonNull);
#endif
  }
  if (caller) {
    *caller = malloccall;
  }
  if (ZeroMem) {
    auto PT = cast<PointerType>(malloccall->getType());
    Value *tozero = malloccall;

    bool needsCast = false;
#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
    if (PT->getContext().supportsTypedPointers()) {
#endif
      needsCast = !PT->getPointerElementType()->isIntegerTy(8);
#if LLVM_VERSION_MAJOR >= 15
    }
#endif
#endif
    if (needsCast)
      tozero = Builder.CreatePointerCast(
          tozero, getPointerType(Type::getInt8Ty(PT->getContext()),
                                 PT->getAddressSpace()));
    // Use AllocCount (the possibly-cast size operand feeding CreateMalloc),
    // not the pre-cast Count. When we did cast (wasm32 case), Count is
    // wider than IntPtrTy and mixing it with Align (IntPtrTy) here would
    // emit invalid IR like `mul i32 8, i64 %n`. On 64-bit hosts where no
    // cast was needed, AllocCount is pointer-equal to Count so behavior
    // matches the pre-patch code.
    Value *args[] = {
        tozero, ConstantInt::get(Type::getInt8Ty(malloccall->getContext()), 0),
        Builder.CreateMul(Align, AllocCount, "", true, true),
        ConstantInt::getFalse(malloccall->getContext())};
    Type *tys[] = {args[0]->getType(), args[2]->getType()};

    *ZeroMem = Builder.CreateCall(
        getIntrinsicDeclaration(&M, Intrinsic::memset, tys), args);
  }
  return res;
}

CallInst *CreateDealloc(llvm::IRBuilder<> &Builder, llvm::Value *ToFree) {
  CallInst *res = nullptr;

  if (CustomDeallocator) {
    LLVMBuilderRef BR = startCallbackBuilder(Builder);
    res =
        dyn_cast_or_null<CallInst>(unwrap(CustomDeallocator(BR, wrap(ToFree))));
    finishCallbackBuilder(BR, Builder);
  } else {

    ToFree =
        Builder.CreatePointerCast(ToFree, getInt8PtrTy(ToFree->getContext()));
#if LLVM_VERSION_MAJOR > 17
    res = cast<CallInst>(Builder.CreateFree(ToFree));
#else
    if (Builder.GetInsertPoint() == Builder.GetInsertBlock()->end()) {
      res = cast<CallInst>(
          CallInst::CreateFree(ToFree, Builder.GetInsertBlock()));
      Builder.SetInsertPoint(Builder.GetInsertBlock());
    } else {
      res = cast<CallInst>(
          CallInst::CreateFree(ToFree, &*Builder.GetInsertPoint()));
    }
    if (!cast<Instruction>(res)->getParent())
      Builder.Insert(cast<Instruction>(res));
#endif
#if LLVM_VERSION_MAJOR >= 14
    res->addAttributeAtIndex(AttributeList::FirstArgIndex, Attribute::NonNull);
#else
    res->addAttribute(AttributeList::FirstArgIndex, Attribute::NonNull);
#endif
  }
  return res;
}

EnzymeWarning::EnzymeWarning(const llvm::Twine &RemarkName,
                             const llvm::DiagnosticLocation &Loc,
                             const llvm::Instruction *CodeRegion)
    : EnzymeWarning(RemarkName, Loc, CodeRegion->getParent()->getParent()) {}

EnzymeWarning::EnzymeWarning(const llvm::Twine &RemarkName,
                             const llvm::DiagnosticLocation &Loc,
                             const llvm::Function *CodeRegion)
    : DiagnosticInfoUnsupported(*CodeRegion, RemarkName, Loc, DS_Warning) {}

EnzymeFailure::EnzymeFailure(const llvm::Twine &RemarkName,
                             const llvm::DiagnosticLocation &Loc,
                             const llvm::Instruction *CodeRegion)
    : EnzymeFailure(RemarkName, Loc, CodeRegion->getParent()->getParent()) {}

EnzymeFailure::EnzymeFailure(const llvm::Twine &RemarkName,
                             const llvm::DiagnosticLocation &Loc,
                             const llvm::Function *CodeRegion)
    : DiagnosticInfoUnsupported(*CodeRegion, RemarkName, Loc) {}

#if defined(ENZYME_FLANG_PLUGIN) && LLVM_VERSION_MAJOR < 22
static constexpr bool DefaultUnsupportedDiagnosticFallback = true;
#else
static constexpr bool DefaultUnsupportedDiagnosticFallback = false;
#endif

static cl::opt<bool> EnzymeUnsupportedDiagnosticFallback(
    "enzyme-unsupported-diag-fallback",
    cl::init(DefaultUnsupportedDiagnosticFallback), cl::Hidden,
    cl::desc("Print unsupported diagnostics directly when the host diagnostic "
             "handler drops non-remark diagnostics"));

/// Report an unsupported diagnostic, printing directly to stderr and exiting
/// on errors when the host diagnostic handler drops non-remark diagnostics.
void diagnoseEnzymeUnsupported(LLVMContext &Context,
                               const DiagnosticInfoUnsupported &Diagnostic) {
  if (!EnzymeUnsupportedDiagnosticFallback) {
    Context.diagnose(Diagnostic);
    return;
  }
  DiagnosticPrinterRawOStream Printer(errs());
  errs() << LLVMContext::getDiagnosticMessagePrefix(Diagnostic.getSeverity())
         << ": ";
  Diagnostic.print(Printer);
  errs() << '\n';
  errs().flush();
  if (Diagnostic.getSeverity() == DS_Error)
    exit(1);
}

/// Convert a floating type to a string
static inline std::string tofltstr(Type *T) {
  if (auto VT = dyn_cast<VectorType>(T)) {
#if LLVM_VERSION_MAJOR >= 12
    auto len = VT->getElementCount().getFixedValue();
#else
    auto len = VT->getNumElements();
#endif
    return "vec" + std::to_string(len) + tofltstr(VT->getElementType());
  }
  switch (T->getTypeID()) {
  case Type::HalfTyID:
    return "half";
  case Type::FloatTyID:
    return "float";
  case Type::DoubleTyID:
    return "double";
  case Type::X86_FP80TyID:
    return "x87d";
  case Type::BFloatTyID:
    return "bf16";
  case Type::FP128TyID:
    return "quad";
  case Type::PPC_FP128TyID:
    return "ppcddouble";
  default:
    llvm_unreachable("Invalid floating type");
  }
}

Constant *getString(Module &M, StringRef Str) {
  llvm::Constant *s = llvm::ConstantDataArray::getString(M.getContext(), Str);
  auto *gv = new llvm::GlobalVariable(
      M, s->getType(), true, llvm::GlobalValue::PrivateLinkage, s, ".str");
  gv->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
  Value *Idxs[2] = {ConstantInt::get(Type::getInt32Ty(M.getContext()), 0),
                    ConstantInt::get(Type::getInt32Ty(M.getContext()), 0)};
  return ConstantExpr::getInBoundsGetElementPtr(s->getType(), gv, Idxs);
}

void emit_backtrace(llvm::Instruction *inst, llvm::raw_ostream &ss) {
  SmallPtrSet<llvm::Instruction *, 8> visited;
  while (true) {
    if (visited.contains(inst))
      break;
    visited.insert(inst);

    // Print debug info for this instruction
    if (auto dbgLoc = inst->getDebugLoc()) {
      auto *loc = dbgLoc.get();
      while (loc) {
        if (auto *scope = loc->getScope()) {
          StringRef name = scope->getName();
          // Remove trailing semicolons (Julia-style function name decoration)
          while (!name.empty() && name.back() == ';')
            name = name.drop_back();
          if (auto *file = scope->getFile()) {
            StringRef dir = file->getDirectory();
            StringRef fn = file->getFilename();
            ss << " in '" << name << "' at ";
            if (!dir.empty())
              ss << dir << "/";
            ss << fn << ":" << loc->getLine() << "\n";
          } else {
            ss << " in '" << name << "' at unknown:" << loc->getLine() << "\n";
          }
        }
        loc = loc->getInlinedAt();
      }
    }

    // Move up the call chain
    Function *f = inst->getParent()->getParent();

    // Collect callers with debug info
    SmallVector<CallInst *, 4> callersWithDbg;
    for (auto *U : f->users()) {
      auto *CI = dyn_cast<CallInst>(U);
      if (!CI)
        continue;
      if (!CI->getDebugLoc())
        continue;
      callersWithDbg.push_back(CI);
    }

    if (callersWithDbg.empty())
      break;

    // Deduplicate by debug location MDNode
    SmallVector<CallInst *, 4> uniqueCallSites;
    SmallPtrSet<const MDNode *, 4> seenMD;
    for (auto *CI : callersWithDbg) {
      if (seenMD.insert(CI->getDebugLoc().getAsMDNode()).second)
        uniqueCallSites.push_back(CI);
    }

    if (uniqueCallSites.size() > 1) {
      ss << " (multiple call sites)\n";
      break;
    } else if (uniqueCallSites.size() == 1) {
      inst = uniqueCallSites[0];
      continue;
    }
    break;
  }
}

void ErrorIfRuntimeInactive(llvm::IRBuilder<> &B, llvm::Value *primal,
                            llvm::Value *shadow, const char *Message,
                            llvm::DebugLoc &&loc, llvm::Instruction *orig) {
  Module &M = *B.GetInsertBlock()->getParent()->getParent();
  std::string name = "__enzyme_runtimeinactiveerr";
  if (CustomRuntimeInactiveError) {
    static int count = 0;
    name += std::to_string(count);
    count++;
  }
  FunctionType *FT = FunctionType::get(Type::getVoidTy(M.getContext()),
                                       {getInt8PtrTy(M.getContext()),
                                        getInt8PtrTy(M.getContext()),
                                        getInt8PtrTy(M.getContext())},
                                       false);

  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (F->empty()) {
    F->setLinkage(Function::LinkageTypes::InternalLinkage);
    F->addFnAttr(Attribute::AlwaysInline);
    addFunctionNoCapture(F, 0);
    addFunctionNoCapture(F, 1);

    BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
    BasicBlock *error = BasicBlock::Create(M.getContext(), "error", F);
    BasicBlock *end = BasicBlock::Create(M.getContext(), "end", F);

    auto prim = F->arg_begin();
    prim->setName("primal");
    auto shadow = prim + 1;
    shadow->setName("shadow");
    auto msg = prim + 2;
    msg->setName("msg");

    IRBuilder<> EB(entry);
    EB.CreateCondBr(EB.CreateICmpEQ(prim, shadow), error, end);

    EB.SetInsertPoint(error);

    if (CustomRuntimeInactiveError) {
      LLVMBuilderRef BR = startCallbackBuilder(EB);
      CustomRuntimeInactiveError(BR, wrap(msg), wrap(orig));
      finishCallbackBuilder(BR, EB);
    } else {
      FunctionType *FT =
          FunctionType::get(Type::getInt32Ty(M.getContext()),
                            {getInt8PtrTy(M.getContext())}, false);

      auto PutsF = M.getOrInsertFunction("puts", FT);
      EB.CreateCall(PutsF, msg);

      FunctionType *FT2 =
          FunctionType::get(Type::getVoidTy(M.getContext()),
                            {Type::getInt32Ty(M.getContext())}, false);

      auto ExitF = M.getOrInsertFunction("exit", FT2);
      EB.CreateCall(ExitF,
                    ConstantInt::get(Type::getInt32Ty(M.getContext()), 1));
    }
    EB.CreateUnreachable();

    EB.SetInsertPoint(end);
    EB.CreateRetVoid();
  }

  std::string Message2 = Message;
  if (!CustomRuntimeInactiveError) {
    std::string str;
    raw_string_ostream ss(str);
    ss << Message << "\n";
    emit_backtrace(orig, ss);
    Message2 = ss.str();
  }
  Value *args[] = {B.CreatePointerCast(primal, getInt8PtrTy(M.getContext())),
                   B.CreatePointerCast(shadow, getInt8PtrTy(M.getContext())),
                   getString(M, Message2)};
  auto call = B.CreateCall(F, args);
  call->setDebugLoc(loc);
}

std::string BlasInfo::funcName(llvm::StringRef func) const {
  std::string ty = floatType;
  StringRef stem = func;
  for (const BlasSymbol &sym : blasSymbols()) {
    if (func != sym.function)
      continue;
    stem = sym.stem;
    if (isComplex()) {
      ty = (floatType == "c" || floatType == "C") ? sym.c : sym.z;
      // cuBLAS capitalizes the first letter of the symbol.
      if (floatType == "C" || floatType == "Z")
        ty[0] = toupper(ty[0]);
    }
    break;
  }

  StringRef suf = suffix;
  // cublas<t>geam only exists without the _v2 suffix.
  if (func == "geam" && startsWith(suf, "_v2"))
    suf = suf.substr(3);
  return (Twine(prefix) + ty + stem + suf).str();
}

Type *BlasInfo::fpType(LLVMContext &ctx, bool to_scalar) const {
  if (floatType == "d" || floatType == "D") {
    return Type::getDoubleTy(ctx);
  } else if (floatType == "s" || floatType == "S") {
    return Type::getFloatTy(ctx);
  } else if (floatType == "c" || floatType == "C") {
    if (to_scalar)
      return Type::getFloatTy(ctx);
    return VectorType::get(Type::getFloatTy(ctx), 2, false);
  } else if (floatType == "z" || floatType == "Z") {
    if (to_scalar)
      return Type::getDoubleTy(ctx);
    return VectorType::get(Type::getDoubleTy(ctx), 2, false);
  } else {
    assert(false && "Unreachable");
    return nullptr;
  }
}

IntegerType *BlasInfo::intType(LLVMContext &ctx) const {
  if (is64)
    return IntegerType::get(ctx, 64);
  else
    return IntegerType::get(ctx, 32);
}

bool isAtomic(Value *origptr, bool AtomicAdd, Function *newFunc) {
  if (!AtomicAdd)
    return false;
  if (!origptr || !newFunc)
    return AtomicAdd;

  auto TmpOrig = getBaseObject(origptr);

  // atomics
  bool Atomic = AtomicAdd;
  auto Arch = llvm::Triple(newFunc->getParent()->getTargetTriple()).getArch();

  // No need to do atomic on local memory for CUDA since it can't be raced
  // upon
  if (isa<AllocaInst>(TmpOrig) &&
      (Arch == Triple::nvptx || Arch == Triple::nvptx64 ||
       Arch == Triple::amd_target)) {
    Atomic = false;
  }
  return Atomic;
}

Function *getOrInsertAtomicFloatMinMax(Module &M, Type *T,
                                       AtomicRMWInst::BinOp Op,
                                       unsigned AddrSpace, MaybeAlign Alignment,
                                       AtomicOrdering Order, SyncScope::ID SSID,
                                       bool IsVolatile) {
  assert(T->isFloatingPointTy() && "expected scalar floating-point type");
  assert((Op == AtomicRMWInst::FMin || Op == AtomicRMWInst::FMax) &&
         "expected FMin or FMax atomic operation");

  LLVMContext &Ctx = M.getContext();
  const DataLayout &DL = M.getDataLayout();
  Align ResolvedAlign = Alignment ? *Alignment : DL.getABITypeAlign(T);
  AtomicOrdering SuccessOrder =
      Order == AtomicOrdering::Unordered ? AtomicOrdering::Monotonic : Order;
  AtomicOrdering LoadOrder = SuccessOrder;
  if (LoadOrder == AtomicOrdering::Release)
    LoadOrder = AtomicOrdering::Monotonic;
  else if (LoadOrder == AtomicOrdering::AcquireRelease)
    LoadOrder = AtomicOrdering::Acquire;

  std::string Name = std::string("__enzyme_atomic_") +
                     (Op == AtomicRMWInst::FMax ? "fmax_" : "fmin_") +
                     tofltstr(T) + "_a" +
                     std::to_string(ResolvedAlign.value()) + "_o" +
                     std::to_string(static_cast<unsigned>(SuccessOrder));
  if (AddrSpace != 0)
    Name += "_as" + std::to_string(AddrSpace);
  if (SSID != SyncScope::System)
    Name += "_ss" + std::to_string(static_cast<unsigned>(SSID));
  if (IsVolatile)
    Name += "_vol";

  StructType *RetTy = StructType::get(Ctx, {T, Type::getInt1Ty(Ctx)});
  Type *PtrTy = getPointerType(T, AddrSpace);
  FunctionType *FT = FunctionType::get(RetTy, {PtrTy, T}, false);
  Function *F = cast<Function>(M.getOrInsertFunction(Name, FT).getCallee());
  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::NoFree);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);

  Argument *Ptr = F->getArg(0);
  Ptr->setName("ptr");
  Argument *Val = F->getArg(1);
  Val->setName("val");

  unsigned Bits = T->getPrimitiveSizeInBits();
  IntegerType *IntTy = IntegerType::get(Ctx, Bits);

  BasicBlock *EntryBB = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *LoopBB = BasicBlock::Create(Ctx, "loop", F);
  BasicBlock *CasBB = BasicBlock::Create(Ctx, "cas", F);
  BasicBlock *ExitBB = BasicBlock::Create(Ctx, "exit", F);

  IRBuilder<> EB(EntryBB);
  Value *IntPtr = EB.CreatePointerCast(Ptr, getPointerType(IntTy, AddrSpace));
  Value *ValInt = EB.CreateBitCast(Val, IntTy);
  LoadInst *InitLoad =
      EB.CreateAlignedLoad(IntTy, IntPtr, ResolvedAlign, IsVolatile);
  InitLoad->setAtomic(LoadOrder, SSID);
  EB.CreateBr(LoopBB);

  IRBuilder<> LB(LoopBB);
  PHINode *CurInt = LB.CreatePHI(IntTy, 2, "cur.int");
  CurInt->addIncoming(InitLoad, EntryBB);
  Value *Cur = LB.CreateBitCast(CurInt, T, "cur");
  // Check whether `val` strictly improves on `cur` (or replaces a NaN `cur`
  // with an ordered `val`, matching `atomicrmw fmin`/`fmax` / IEEE minNum &
  // maxNum). Equal values return `{ cur, false }` without storing.
  Value *StrictCmp = (Op == AtomicRMWInst::FMax) ? LB.CreateFCmpOGT(Val, Cur)
                                                 : LB.CreateFCmpOLT(Val, Cur);
  Value *CurIsNaN = LB.CreateFCmpUNO(Cur, Cur);
  Value *ValIsOrd = LB.CreateFCmpORD(Val, Val);
  Value *IsNew = LB.CreateOr(StrictCmp, LB.CreateAnd(CurIsNaN, ValIsOrd));
  LB.CreateCondBr(IsNew, CasBB, ExitBB);

  IRBuilder<> CB(CasBB);
  AtomicCmpXchgInst *Cas = CB.CreateAtomicCmpXchg(
      IntPtr, CurInt, ValInt, ResolvedAlign, SuccessOrder,
      AtomicCmpXchgInst::getStrongestFailureOrdering(SuccessOrder), SSID);
  Cas->setVolatile(IsVolatile);
  Value *NextInt = CB.CreateExtractValue(Cas, {0}, "next.int");
  Value *Ok = CB.CreateExtractValue(Cas, {1}, "ok");
  CurInt->addIncoming(NextInt, CasBB);
  CB.CreateCondBr(Ok, ExitBB, LoopBB);

  IRBuilder<> XB(ExitBB);
  PHINode *Changed = XB.CreatePHI(Type::getInt1Ty(Ctx), 2, "changed");
  Changed->addIncoming(ConstantInt::getFalse(Ctx), LoopBB);
  Changed->addIncoming(ConstantInt::getTrue(Ctx), CasBB);
  Value *Res = UndefValue::get(RetTy);
  Res = XB.CreateInsertValue(Res, Cur, {0});
  Res = XB.CreateInsertValue(Res, Changed, {1});
  XB.CreateRet(Res);

  return F;
}

/// Create function for type that is equivalent to memcpy but adds to
/// destination rather than a direct copy; dst, src, numelems
Function *getOrInsertDifferentialFloatMemcpy(
    Module &M, Type *elementType, unsigned dstalign, unsigned srcalign,
    unsigned dstaddr, unsigned srcaddr, unsigned bitwidth, bool runtimeActivity,
    bool atomic) {
  assert(elementType->isFloatingPointTy());
  std::string name = "__enzyme_memcpy";
  if (bitwidth != 64)
    name += std::to_string(bitwidth);
  name += "add_" + tofltstr(elementType) + "da" + std::to_string(dstalign) +
          "sa" + std::to_string(srcalign);
  if (dstaddr)
    name += "dadd" + std::to_string(dstaddr);
  if (srcaddr)
    name += "sadd" + std::to_string(srcaddr);
  if (runtimeActivity)
    name += "_runtime_activity";
  if (atomic)
    name += "_atomic";
  std::vector<Type *> argTys = {getPointerType(elementType, dstaddr),
                                getPointerType(elementType, srcaddr),
                                IntegerType::get(M.getContext(), bitwidth)};
  if (runtimeActivity) {
    argTys.push_back(Type::getInt1Ty(M.getContext())); // dst_inactive
    argTys.push_back(Type::getInt1Ty(M.getContext())); // src_inactive
  }
  FunctionType *FT =
      FunctionType::get(Type::getVoidTy(M.getContext()), argTys, false);

  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);
  addFunctionNoCapture(F, 1);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *body = BasicBlock::Create(M.getContext(), "for.body", F);
  BasicBlock *end = BasicBlock::Create(M.getContext(), "for.end", F);

  Argument *dst = &*F->arg_begin();
  dst->setName("dst");
  Argument *src = dst + 1;
  src->setName("src");
  Argument *num = src + 1;
  num->setName("num");

  Argument *dst_inactive = nullptr;
  Argument *src_inactive = nullptr;
  if (runtimeActivity) {
    dst_inactive = num + 1;
    dst_inactive->setName("dst_inactive");
    src_inactive = dst_inactive + 1;
    src_inactive->setName("src_inactive");
  }

  BasicBlock *checkSrc = nullptr;
  BasicBlock *memsetDst = nullptr;
  if (runtimeActivity) {
    checkSrc = BasicBlock::Create(M.getContext(), "check_src", F, body);
    memsetDst = BasicBlock::Create(M.getContext(), "memset_dst", F, body);
  }

  {
    IRBuilder<> B(entry);
    Value *cond = B.CreateICmpEQ(num, ConstantInt::get(num->getType(), 0));
    if (runtimeActivity) {
      cond = B.CreateOr(cond, dst_inactive);
      B.CreateCondBr(cond, end, checkSrc);

      B.SetInsertPoint(checkSrc);
      B.CreateCondBr(src_inactive, memsetDst, body);

      B.SetInsertPoint(memsetDst);
      auto elSize = (M.getDataLayout().getTypeSizeInBits(elementType) + 7) / 8;
      Value *dst_i8 = B.CreatePointerCast(
          dst, getPointerType(Type::getInt8Ty(M.getContext()), dstaddr));
      B.CreateMemSet(dst_i8, B.getInt8(0),
                     B.CreateMul(num, ConstantInt::get(num->getType(), elSize),
                                 "", /*HasNUW*/ true, /*HasNSW*/ true),
                     MaybeAlign(dstalign));
      B.CreateBr(end);
    } else {
      B.CreateCondBr(cond, end, body);
    }
  }

  auto elSize = (M.getDataLayout().getTypeSizeInBits(elementType) + 7) / 8;
  {
    IRBuilder<> B(body);
    B.setFastMathFlags(getFast());
    PHINode *idx = B.CreatePHI(num->getType(), 2, "idx");
    idx->addIncoming(ConstantInt::get(num->getType(), 0),
                     runtimeActivity ? checkSrc : entry);

    Value *dsti = B.CreateInBoundsGEP(elementType, dst, idx, "dst.i");
    LoadInst *dstl = B.CreateLoad(elementType, dsti, "dst.i.l");
    StoreInst *dsts = B.CreateStore(Constant::getNullValue(elementType), dsti);

    if (dstalign) {
      // If the element size is already aligned to current alignment, do nothing
      // e.g. elsize = double = 8, dstalign = 2
      if (elSize % dstalign == 0) {

      } else if (dstalign % elSize == 0) {
        // Otherwise if the dst alignment is a multiple of the element size,
        // use the element size as the new alignment. e.g. elsize = double = 8
        // and alignment = 16
        dstalign = elSize;
      } else {
        // else alignment only applies for first element, and we lose after all
        // other iterattions, assume nothing
        dstalign = 1;
      }
    }

    if (srcalign) {
      // If the element size is already aligned to current alignment, do nothing
      // e.g. elsize = double = 8, dstalign = 2
      if (elSize % srcalign == 0) {

      } else if (srcalign % elSize == 0) {
        // Otherwise if the dst alignment is a multiple of the element size,
        // use the element size as the new alignment. e.g. elsize = double = 8
        // and alignment = 16
        srcalign = elSize;
      } else {
        // else alignment only applies for first element, and we lose after all
        // other iterattions, assume nothing
        srcalign = 1;
      }
    }

    if (dstalign) {
      dstl->setAlignment(Align(dstalign));
      dsts->setAlignment(Align(dstalign));
    }

    Value *srci = B.CreateInBoundsGEP(elementType, src, idx, "src.i");
    if (atomic) {
      B.CreateAtomicRMW(AtomicRMWInst::BinOp::FAdd, srci, dstl,
                        MaybeAlign(srcalign), AtomicOrdering::Monotonic,
                        getAtomicSyncScope(M));
    } else {
      LoadInst *srcl = B.CreateLoad(elementType, srci, "src.i.l");
      StoreInst *srcs = B.CreateStore(B.CreateFAdd(srcl, dstl), srci);
      if (srcalign) {
        srcl->setAlignment(Align(srcalign));
        srcs->setAlignment(Align(srcalign));
      }
    }

    Value *next =
        B.CreateNUWAdd(idx, ConstantInt::get(num->getType(), 1), "idx.next");
    idx->addIncoming(next, body);
    B.CreateCondBr(B.CreateICmpEQ(num, next), end, body);
  }

  {
    IRBuilder<> B(end);
    B.CreateRetVoid();
  }
  return F;
}

Value *lookup_with_layout(IRBuilder<> &B, Type *fpType, Value *layout,
                          Value *const base, Value *lda, Value *row,
                          Value *col) {
  // Widen index arithmetic to the pointer index width so LP64 (i32) leading
  // dimensions do not overflow on matrices with > 2^31 elements.
  Type *idxTy = B.GetInsertBlock()->getModule()->getDataLayout().getIntPtrType(
      B.getContext());
  if (idxTy->getIntegerBitWidth() < row->getType()->getIntegerBitWidth())
    idxTy = row->getType();
  Value *ldaW = B.CreateSExtOrTrunc(lda, idxTy);
  Value *rowW = B.CreateSExtOrTrunc(row, idxTy);
  Value *is_row_maj =
      layout ? B.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : B.getFalse();
  Value *offset = nullptr;
  if (col) {
    Value *colW = B.CreateSExtOrTrunc(col, idxTy);
    Value *one = ConstantInt::get(idxTy, 1);
    Value *rowStride = CreateSelect(B, is_row_maj, ldaW, one);
    Value *rowOff = B.CreateMul(rowW, rowStride);
    Value *colStride = CreateSelect(B, is_row_maj, one, ldaW);
    Value *colOff = B.CreateMul(colW, colStride);
    offset = B.CreateAdd(rowOff, colOff);
  } else {
    offset = B.CreateMul(rowW, ldaW);
  }
  if (!base)
    return offset;

  Value *ptr = base;
  if (base->getType()->isIntegerTy())
    ptr = B.CreateIntToPtr(ptr, getUnqual(fpType));

#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
  if (ptr->getContext().supportsTypedPointers()) {
#endif
    if (fpType != ptr->getType()->getPointerElementType()) {
      ptr = B.CreatePointerCast(
          ptr,
          getPointerType(fpType,
                         cast<PointerType>(ptr->getType())->getAddressSpace()));
    }
#if LLVM_VERSION_MAJOR >= 15
  }
#endif
#endif
  ptr = B.CreateGEP(fpType, ptr, offset);

  if (base->getType()->isIntegerTy()) {
    ptr = B.CreatePtrToInt(ptr, base->getType());
  } else if (ptr->getType() != base->getType()) {
    ptr = B.CreatePointerCast(ptr, base->getType());
  }
  return ptr;
}

static Value *castToBlasType(IRBuilder<> &B, Value *V, Type *TargetTy) {
  if (V->getType() == TargetTy)
    return V;
  if (V->getType()->isPointerTy() && TargetTy->isPointerTy()) {
    if (cast<PointerType>(V->getType())->getAddressSpace() !=
        cast<PointerType>(TargetTy)->getAddressSpace())
      return B.CreateAddrSpaceCast(V, TargetTy);
    return B.CreatePointerCast(V, TargetTy);
  }
  if (V->getType()->isPointerTy() && TargetTy->isIntegerTy())
    return B.CreatePtrToInt(V, TargetTy);
  if (V->getType()->isIntegerTy() && TargetTy->isPointerTy())
    return B.CreateIntToPtr(V, TargetTy);
  if (V->getType()->isIntegerTy() && TargetTy->isIntegerTy())
    return B.CreateZExtOrTrunc(V, TargetTy);
  llvm_unreachable("unsupported BLAS helper type cast");
}

static void appendTypeKey(std::string &out, Type *T) {
  if (auto *PT = dyn_cast<PointerType>(T)) {
    out += "_p" + std::to_string(PT->getAddressSpace());
  } else if (auto *IT = dyn_cast<IntegerType>(T)) {
    out += "_i" + std::to_string(IT->getBitWidth());
  } else if (T->isFloatTy()) {
    out += "_f32";
  } else if (T->isDoubleTy()) {
    out += "_f64";
  } else if (auto *VT = dyn_cast<FixedVectorType>(T)) {
    out += "_v" + std::to_string(VT->getNumElements());
    appendTypeKey(out, VT->getElementType());
  } else {
    out += "_o";
  }
}

namespace {
/// A temporary buffer created by BlasHelperABI::allocTmp.
struct BlasTmp {
  /// The allocation, as needed to free it.
  Value *raw;
  /// The buffer as it is passed to the BLAS library.
  Value *arg;
  MDNode *ident;
};

/// The calling convention and types of the BLAS library called by the
/// function being differentiated, as needed to emit further calls into the
/// same library.
struct BlasHelperABI {
  BlasInfo blas;
  /// Name of the differentiated function, which determines how the names of
  /// the BLAS functions to call are decorated.
  StringRef calledName;
  /// Types of scalar, integer, and vector or matrix arguments as they are
  /// passed to the BLAS library.
  Type *blasFPType;
  Type *blasIntType;
  Type *vecType;
  /// Element type of vectors and matrices.
  Type *fpType;
  IntegerType *intType;

  BlasHelperABI(LLVMContext &Ctx, BlasInfo blas, StringRef calledName,
                Type *blasFPType, Type *blasIntType, Type *vecType)
      : blas(blas), calledName(calledName), blasFPType(blasFPType),
        blasIntType(blasIntType), vecType(vecType), fpType(blas.fpType(Ctx)),
        intType(blas.intType(Ctx)) {}

  bool byRef() const { return blas.prefix == "" || blas.prefix == "cublas_"; }
  bool byRefFloat() const { return blasFPType != fpType; }
  bool cblas() const { return blas.prefix == "cblas_"; }
  bool cublas() const {
    return blas.prefix == "cublas_" || blas.prefix == "cublas";
  }
  bool cublasv2() const { return blas.cublasv2(); }

  /// The ABI of the real routines of the same library, which can address the
  /// real or the imaginary parts of complex data with twice the increment.
  BlasHelperABI realABI(LLVMContext &Ctx) const {
    BlasInfo real = blas;
    if (blas.floatType == "z")
      real.floatType = "d";
    else if (blas.floatType == "c")
      real.floatType = "s";
    else if (blas.floatType == "Z")
      real.floatType = "D";
    else if (blas.floatType == "C")
      real.floatType = "S";
    Type *eltTy = fpType->getScalarType();
    Type *realFP =
        cblas() ? eltTy
                : (blasFPType->isPointerTy()
                       ? static_cast<Type *>(getPointerType(
                             eltTy, blasFPType->getPointerAddressSpace()))
                       : blasFPType);
    Type *realVec = vecType->isPointerTy()
                        ? static_cast<Type *>(getPointerType(
                              eltTy, vecType->getPointerAddressSpace()))
                        : vecType;
    return BlasHelperABI(Ctx, real, calledName, realFP, blasIntType, realVec);
  }
  /// Whether pointers are passed as integers, as done by Julia.
  bool juliaDecl() const { return !vecType->isPointerTy(); }
  /// Whether functions take a CBLAS layout or cuBLAS handle first.
  bool hasLeadArg() const { return cblas() || cublas(); }
  /// Whether vectors and matrices live in GPU memory (cuBLAS C or Fortran API).
  bool onDevice() const { return cublas(); }
  /// Whether trmm stores its output to a separate matrix C (cuBLAS C API).
  bool outOfPlaceTrmm() const { return blas.prefix == "cublas"; }

  /// Passes the integer \p V the way the BLAS library expects it.
  Value *intArg(IRBuilder<> &B, Value *V, const Twine &name) const {
    Function *F = B.GetInsertBlock()->getParent();
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    Value *arg =
        to_blas_callconv(B, V, byRef(), cublas(),
                         juliaDecl() ? intType : nullptr, AllocaB, name);
    return castToBlasType(B, arg, blasIntType);
  }

  /// Passes the scalar constant \p val the way the BLAS library expects it:
  /// by value if it takes scalars of the element type, and by reference
  /// otherwise.
  Value *fpArg(IRBuilder<> &B, double val, const Twine &name) const {
    Function *F = B.GetInsertBlock()->getParent();
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    return to_blas_fp_callconv(B, getBlasFPConstant(fpType, val),
                               /*byRef=*/blasFPType != fpType, blasFPType,
                               AllocaB, name);
  }

  /// Passes a real scalar constant \p val (e.g. beta of her2k, which is real
  /// even for complex BLAS types).
  Value *realFpArg(IRBuilder<> &B, double val, const Twine &name) const {
    Type *realTy = fpType->getScalarType();
    Value *c = ConstantFP::get(realTy, val);
    if (!byRef() && !cublas())
      return c;
    Function *F = B.GetInsertBlock()->getParent();
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    AllocaInst *slot = AllocaB.CreateAlloca(realTy, nullptr, "byref." + name);
    B.CreateStore(c, slot);
    return castToBlasType(B, slot, blasFPType);
  }

  /// Passes the flag \p c of a character argument, given the type \p ty of
  /// such an argument of the differentiated call: by reference in Fortran, and
  /// otherwise as the value it has in the CBLAS or cuBLAS enum.
  Value *flagArg(IRBuilder<> &B, Type *ty, char c, unsigned cblasVal,
                 unsigned cublasVal, const Twine &name) const {
    if (byRef()) {
      Function *F = B.GetInsertBlock()->getParent();
      IRBuilder<> AllocaB(&F->getEntryBlock().front());
      Value *C = ConstantInt::get(Type::getInt8Ty(B.getContext()), c);
      Value *arg = to_blas_callconv(B, C, /*byRef=*/true, cublas(), nullptr,
                                    AllocaB, name);
      return castToBlasType(B, arg, ty);
    }
    if (cublas())
      return ConstantInt::get(ty, cublasVal);
    if (ty->isIntegerTy(32))
      return ConstantInt::get(ty, cblasVal);
    return ConstantInt::get(ty, c);
  }

  /// Passes a non-unit diagonal flag.
  Value *nonUnitDiagArg(IRBuilder<> &B, Type *diagTy) const {
    return flagArg(B, diagTy, 'N', 131, 0, "diag.N");
  }

  /// Passes a side flag ('L' or 'R').
  Value *sideArg(IRBuilder<> &B, Type *flagTy, bool isLeft) const {
    return isLeft ? flagArg(B, flagTy, 'L', 141, 0, "side.L")
                  : flagArg(B, flagTy, 'R', 142, 1, "side.R");
  }

  /// Passes a transpose flag ('N', 'T', or 'C').
  Value *transCharArg(IRBuilder<> &B, Type *transTy, char op) const {
    const unsigned idx = op == 'N' ? 0 : (op == 'T' ? 1 : 2);
    return flagArg(B, transTy, op, 111 + idx, idx, Twine("trans.") + Twine(op));
  }

  Value *transArg(IRBuilder<> &B, Type *transTy, bool isTrans) const {
    return transCharArg(B, transTy, isTrans ? 'T' : 'N');
  }

  /// Calls the routine \p func of the BLAS library. \p lead is the CBLAS
  /// layout or cuBLAS handle, if any. \p numCharArgs is the number of
  /// character arguments (uplo, trans, ...) of the routine. It is nonzero
  /// exactly for the level 2 and 3 routines, which take a layout under CBLAS
  /// and trailing string lengths in Fortran.
  CallInst *call(IRBuilder<> &B, StringRef func, unsigned numCharArgs,
                 Value *lead, ArrayRef<Value *> args,
                 Type *defaultRetTy = nullptr, bool passLayout = false) const {
    Module &M = *B.GetInsertBlock()->getModule();
    SmallVector<Value *, 16> callArgs;
    if (cublas() || (cblas() && (numCharArgs || passLayout)))
      callArgs.push_back(lead);
    callArgs.append(args.begin(), args.end());

    std::string name = blas.funcName(func);
    std::string renamed = getRenamedPerCallingConv(calledName, name);

    // As for the calls emitted from the derivative rules, a function that is
    // not yet declared takes string lengths of the BLAS integer type and
    // returns nothing (unless defaultRetTy is specified).
    Function *existing = M.getFunction(renamed);
    if (byRef()) {
      for (unsigned i = 0; i < numCharArgs; i++) {
        Type *lenTy = intType;
        if (existing &&
            existing->getFunctionType()->getNumParams() > callArgs.size())
          lenTy = existing->getFunctionType()->getParamType(callArgs.size());
        callArgs.push_back(ConstantInt::get(lenTy, 1));
      }
    }

    SmallVector<Type *, 16> tys;
    for (Value *arg : callArgs)
      tys.push_back(arg->getType());
    Type *retTy = existing ? existing->getReturnType()
                           : (defaultRetTy ? defaultRetTy : B.getVoidTy());
    FunctionType *FT = FunctionType::get(retTy, tys, false);
    FunctionCallee callee = M.getOrInsertFunction(renamed, FT);
    if (auto *F = dyn_cast<Function>(callee.getCallee())) {
      if (F->empty()) {
        F->addFnAttr("enzyme_math", name);
        // attributeKnownFunctions may replace F when updating integer pointer
        // arguments (e.g. Julia declarations), so refresh callee afterwards.
        attributeKnownFunctions(*F);
        callee = M.getOrInsertFunction(renamed, FT);
      }
    }
    return B.CreateCall(callee, callArgs);
  }

  /// Calls cuBLAS geam (Z = alpha * X + beta * Y). A matrix whose scalar is
  /// zero is not read.
  CallInst *geam(IRBuilder<> &B, Value *lead, Value *m, Value *n, Value *alpha,
                 Value *X, Value *ldx, Value *beta, Value *Y, Value *ldy,
                 Value *Z, Value *ldz) const {
    LLVMContext &Ctx = B.getContext();
    Type *flagTy = byRef() ? static_cast<Type *>(getInt8PtrTy(Ctx))
                           : static_cast<Type *>(Type::getInt32Ty(Ctx));
    Value *opN = transArg(B, flagTy, /*isTrans=*/false);
    return call(B, "geam", byRef() ? 2 : 0, lead,
                {opN, opN, m, n, alpha, X, ldx, beta, Y, ldy, Z, ldz});
  }

  /// Allocates a temporary buffer of \p count elements.
  BlasTmp allocTmp(IRBuilder<> &B, Value *count, const Twine &name) const {
    LLVMContext &Ctx = B.getContext();
    BlasTmp tmp = {nullptr, nullptr, nullptr};
    if (onDevice()) {
      Module &M = *B.GetInsertBlock()->getModule();
      Function *F = B.GetInsertBlock()->getParent();
      IRBuilder<> AllocaB(&F->getEntryBlock().front());
      Type *ptrTy = getInt8PtrTy(Ctx);
      Type *sizeTy = count->getType();
      AllocaInst *slot = AllocaB.CreateAlloca(ptrTy, nullptr, name + ".slot");
      uint64_t elemSize = M.getDataLayout().getTypeAllocSize(fpType);
      Value *bytes = B.CreateMul(count, ConstantInt::get(sizeTy, elemSize));
      FunctionType *FT = FunctionType::get(Type::getInt32Ty(Ctx),
                                           {slot->getType(), sizeTy}, false);
      B.CreateCall(M.getOrInsertFunction("cudaMalloc", FT), {slot, bytes});
      tmp.raw = B.CreateLoad(ptrTy, slot, name);
      tmp.arg = castToBlasType(B, tmp.raw, vecType);
      return tmp;
    }
    CallInst *malloccall = nullptr;
    tmp.raw = CreateAllocation(B, fpType, count, name, &malloccall);
    if (malloccall) {
      tmp.ident = MDNode::getDistinct(
          Ctx, {ConstantAsMetadata::get(ConstantInt::getTrue(Ctx))});
      malloccall->setMetadata("enzyme_cache_alloc",
                              MDNode::get(Ctx, {tmp.ident}));
    }
    tmp.arg = castToBlasType(B, tmp.raw, vecType);
    return tmp;
  }

  void freeTmp(IRBuilder<> &B, const BlasTmp &tmp) const {
    LLVMContext &Ctx = B.getContext();
    if (onDevice()) {
      Module &M = *B.GetInsertBlock()->getModule();
      FunctionType *FT =
          FunctionType::get(Type::getInt32Ty(Ctx), {tmp.raw->getType()}, false);
      B.CreateCall(M.getOrInsertFunction("cudaFree", FT), {tmp.raw});
      return;
    }
    CallInst *freecall = CreateDealloc(B, tmp.raw);
    if (freecall && tmp.ident)
      freecall->setMetadata("enzyme_cache_free", MDNode::get(Ctx, {tmp.ident}));
  }
};
} // namespace

enum class BlasArgAccess : uint8_t {
  /// Non-pointer scalar or opaque cuBLAS handle.
  Value,
  /// Pointer read by the helper (byRef scalar or read-only matrix/vector).
  ReadOnly,
  /// Disjoint pointer read and written by the helper (noalias nocapture).
  ReadWrite,
  /// Disjoint pointer only written by the helper (writeonly noalias nocapture).
  WriteOnly,
  /// Modified pointer that may alias another pointer argument (nocapture only).
  ReadWriteMayAlias,
};

static void setBlasHelperAttrs(Function *F, const BlasHelperABI &abi,
                               ArrayRef<BlasArgAccess> accesses,
                               bool mayAllocTmp, bool isRecursive = false) {
  assert(accesses.size() == F->arg_size() &&
         "BlasArgAccess count must match helper argument count");
  F->addFnAttr(Attribute::NoUnwind);
  if (!isRecursive)
    F->addFnAttr(Attribute::NoRecurse);
#if LLVM_VERSION_MAJOR >= 14
  F->addFnAttr(Attribute::WillReturn);
  F->addFnAttr(Attribute::MustProgress);
#else
  F->addAttribute(AttributeList::FunctionIndex, Attribute::WillReturn);
  F->addAttribute(AttributeList::FunctionIndex, Attribute::MustProgress);
#endif
  if (!mayAllocTmp)
    F->addFnAttr(Attribute::NoFree);
  if (!abi.onDevice())
    F->addFnAttr(Attribute::NoSync);

  bool allPtrMemArgs = !(abi.cublas() && abi.hasLeadArg() &&
                         !F->getFunctionType()->getParamType(0)->isPointerTy());
  for (unsigned i = 0; i < accesses.size(); ++i) {
    BlasArgAccess acc = accesses[i];
    if (acc == BlasArgAccess::Value)
      continue;
    if (!F->getFunctionType()->getParamType(i)->isPointerTy()) {
      // Julia can pass BLAS pointers as integers reached via inttoptr, in
      // which case pointer parameter attributes and ArgMemOnly do not apply.
      allPtrMemArgs = false;
      continue;
    }
    addFunctionNoCapture(F, i);
    switch (acc) {
    case BlasArgAccess::ReadOnly:
      F->addParamAttr(i, Attribute::ReadOnly);
      break;
    case BlasArgAccess::WriteOnly:
      F->addParamAttr(i, Attribute::WriteOnly);
      F->addParamAttr(i, Attribute::NoAlias);
      break;
    case BlasArgAccess::ReadWrite:
      F->addParamAttr(i, Attribute::NoAlias);
      break;
    case BlasArgAccess::ReadWriteMayAlias:
      break;
    case BlasArgAccess::Value:
      llvm_unreachable("handled above");
    }
  }

  if (allPtrMemArgs) {
    if (!mayAllocTmp && !abi.onDevice()) {
#if LLVM_VERSION_MAJOR >= 16
      F->setOnlyAccessesArgMemory();
#else
      F->addFnAttr(Attribute::ArgMemOnly);
#endif
    } else {
#if LLVM_VERSION_MAJOR >= 16
      F->setOnlyAccessesInaccessibleMemOrArgMem();
#else
      F->addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
    }
  }
}

/// Emits a call to the internal helper \p base, specialized for the BLAS
/// library described by \p abi and for the types of \p args. The call only
/// runs if \p cond, when given, holds. Returns the helper if its body has yet
/// to be emitted, and null otherwise.
static Function *getOrInsertBlasHelper(IRBuilder<> &B, const BlasHelperABI &abi,
                                       StringRef base, ArrayRef<Value *> args,
                                       ArrayRef<OperandBundleDef> bundles,
                                       Value *cond,
                                       ArrayRef<BlasArgAccess> accesses,
                                       bool mayAllocTmp) {
  if (isKnownFalse(cond))
    return nullptr;
  Module &M = *B.GetInsertBlock()->getModule();
  std::string name =
      base.str() + "_" + abi.blas.prefix + abi.blas.floatType + abi.blas.suffix;
  if (startsWith(abi.calledName, "ejl")) {
    auto &&[ejlPrefix, ejlName, ejlPostfix] = tripleSplitDollar(abi.calledName);
    (void)ejlName;
    name += "_" + ejlPrefix.str() + "_" + ejlPostfix.str();
  }
  SmallVector<Type *, 16> tys;
  for (Value *arg : args) {
    tys.push_back(arg->getType());
    appendTypeKey(name, arg->getType());
  }

  FunctionType *FT = FunctionType::get(B.getVoidTy(), tys, false);
  FunctionCallee callee = M.getOrInsertFunction(name, FT);
  Function *F = cast<Function>(callee.getCallee());
  const bool isNew = F->empty();
  if (isNew) {
    F->setLinkage(Function::LinkageTypes::InternalLinkage);
    F->addFnAttr(Attribute::AlwaysInline);
    setBlasHelperAttrs(F, abi, accesses, mayAllocTmp);
  }
  // Emit the conditional call after attributing F so callIfBlasCond can
  // propagate F's attributes to its wrapper.
  callIfBlasCond(B, cond, callee, name, args, bundles);
  return isNew ? F : nullptr;
}

/// Like getOrInsertBlasHelper, for internal BLAS helpers that return a value
/// (such as complex dot products). Returns `{F, callVal}`, where `F` is
/// non-null only when its body still needs to be emitted.
static std::pair<Function *, Value *> getOrInsertBlasValueHelper(
    IRBuilder<> &B, const BlasHelperABI &abi, StringRef base, Type *retTy,
    ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles, Value *cond,
    ArrayRef<BlasArgAccess> accesses, bool readOnly, bool mayAllocTmp) {
  if (isKnownFalse(cond))
    return {nullptr, Constant::getNullValue(retTy)};
  Module &M = *B.GetInsertBlock()->getModule();
  std::string name =
      base.str() + "_" + abi.blas.prefix + abi.blas.floatType + abi.blas.suffix;
  if (startsWith(abi.calledName, "ejl")) {
    auto &&[ejlPrefix, ejlName, ejlPostfix] = tripleSplitDollar(abi.calledName);
    (void)ejlName;
    name += "_" + ejlPrefix.str() + "_" + ejlPostfix.str();
  }
  SmallVector<Type *, 16> tys;
  for (Value *arg : args) {
    tys.push_back(arg->getType());
    appendTypeKey(name, arg->getType());
  }
  appendTypeKey(name, retTy);

  FunctionType *FT = FunctionType::get(retTy, tys, false);
  FunctionCallee callee = M.getOrInsertFunction(name, FT);
  Function *F = cast<Function>(callee.getCallee());
  const bool isNew = F->empty();
  if (isNew) {
    F->setLinkage(Function::LinkageTypes::InternalLinkage);
    F->addFnAttr(Attribute::AlwaysInline);
    setBlasHelperAttrs(F, abi, accesses, mayAllocTmp);
    if (readOnly && !abi.onDevice()) {
#if LLVM_VERSION_MAJOR >= 16
      F->setOnlyReadsMemory();
#else
      F->addFnAttr(Attribute::ReadOnly);
#endif
    }
  }
  Value *res = callIfBlasCond(B, cond, callee, name, args, bundles);
  return {isNew ? F : nullptr, res};
}

struct BlasForLoop {
  BasicBlock *header;
  BasicBlock *body;
  BasicBlock *done;
  PHINode *iv;
  int64_t step;
  std::string name;
};

static BlasForLoop beginBlasFor(IRBuilder<> &B, Value *start, Value *end,
                                int64_t step, const Twine &name) {
  Type *intTy = start->getType();
  BasicBlock *preheader = B.GetInsertBlock();
  Function *F = preheader->getParent();
  LLVMContext &Ctx = B.getContext();
  std::string nameStr = name.str();
  BasicBlock *header = BasicBlock::Create(Ctx, nameStr + ".hdr", F);
  BasicBlock *bodyBB = BasicBlock::Create(Ctx, nameStr + ".body", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, nameStr + ".end", F);
  B.CreateBr(header);

  B.SetInsertPoint(header);
  PHINode *iv = B.CreatePHI(intTy, 2, nameStr + ".i");
  iv->addIncoming(start, preheader);
  Value *cond = step > 0 ? B.CreateICmpSLT(iv, end) : B.CreateICmpSGE(iv, end);
  B.CreateCondBr(cond, bodyBB, doneBB);

  B.SetInsertPoint(bodyBB);
  return {header, bodyBB, doneBB, iv, step, std::move(nameStr)};
}

static void endBlasFor(IRBuilder<> &B, const BlasForLoop &L) {
  BasicBlock *latch = B.GetInsertBlock();
  Value *next = B.CreateAdd(
      L.iv, ConstantInt::getSigned(L.iv->getType(), L.step), L.name + ".next");
  L.iv->addIncoming(next, latch);
  B.CreateBr(L.header);
  B.SetInsertPoint(L.done);
}

static void verifyBlasHelper(Function *F) {
  if (llvm::verifyFunction(*F, &llvm::errs())) {
    llvm::errs() << *F << '\n';
    report_fatal_error("BLAS helper function failed verification");
  }
}

/// Emits `for (j = 0; j != count; ++j) body(j)` at \p B, which is left
/// positioned after the loop. \p count must be positive and \p body must not
/// create blocks.
static void emitBlasLoop(IRBuilder<> &B, Value *count, const Twine &name,
                         function_ref<void(Value *)> body) {
  BasicBlock *preheader = B.GetInsertBlock();
  Function *F = preheader->getParent();
  BasicBlock *loop = BasicBlock::Create(B.getContext(), name, F);
  BasicBlock *end = BasicBlock::Create(B.getContext(), name + ".end", F);
  B.CreateBr(loop);

  B.SetInsertPoint(loop);
  PHINode *j = B.CreatePHI(count->getType(), 2, name + ".j");
  j->addIncoming(ConstantInt::get(count->getType(), 0), preheader);
  body(j);
  Value *next = B.CreateAdd(j, ConstantInt::get(count->getType(), 1),
                            name + ".next", /*HasNUW=*/true, /*HasNSW=*/true);
  j->addIncoming(next, loop);
  Value *done = B.CreateICmpEQ(next, count);
  B.CreateCondBr(done, end, loop);

  B.SetInsertPoint(end);
}

static Value *asBlasElemPtr(IRBuilder<> &B, Value *V, Type *elemTy) {
  Value *ptr = V;
  if (ptr->getType()->isIntegerTy())
    ptr = B.CreateIntToPtr(ptr, getUnqual(elemTy));
#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
  if (ptr->getContext().supportsTypedPointers())
#endif
    ptr = B.CreatePointerCast(
        ptr, getPointerType(
                 elemTy, cast<PointerType>(ptr->getType())->getAddressSpace()));
#endif
  return ptr;
}

/// Emits a zero memset of \p bytes bytes starting at \p ptr.
static void emitBlasZeroBytes(IRBuilder<> &B, Value *ptr, Value *bytes) {
  LLVMContext &Ctx = B.getContext();
  Module *M = B.GetInsertBlock()->getModule();
  Value *dst = asBlasElemPtr(B, ptr, Type::getInt8Ty(Ctx));
  Type *tys[] = {dst->getType(), bytes->getType()};
  B.CreateCall(
      getIntrinsicDeclaration(M, Intrinsic::memset, tys),
      {dst, ConstantInt::get(Type::getInt8Ty(Ctx), 0), bytes, B.getFalse()});
}

/// Emits a zero memset of \p count elements of \p fpType starting at \p ptr.
static void emitBlasZero(IRBuilder<> &B, Type *fpType, Value *ptr,
                         Value *count) {
  const DataLayout &DL = B.GetInsertBlock()->getModule()->getDataLayout();
  Type *sizeTy = DL.getIntPtrType(B.getContext());
  Value *bytes =
      B.CreateMul(B.CreateZExtOrTrunc(count, sizeTy),
                  ConstantInt::get(sizeTy, DL.getTypeAllocSize(fpType)));
  emitBlasZeroBytes(B, ptr, bytes);
}

/// Emits `for (i = start; i < end; i += step)` (when step > 0) or
/// `for (i = start; i >= end; i += step)` (when step < 0) at \p B,
/// handling empty ranges and nested control flow inside \p body.
static void emitBlasFor(IRBuilder<> &B, Value *start, Value *end, int64_t step,
                        const Twine &name, function_ref<void(Value *)> body) {
  Type *intTy = start->getType();
  BasicBlock *preheader = B.GetInsertBlock();
  Function *F = preheader->getParent();
  LLVMContext &Ctx = B.getContext();
  BasicBlock *header = BasicBlock::Create(Ctx, name + ".hdr", F);
  BasicBlock *bodyBB = BasicBlock::Create(Ctx, name + ".body", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, name + ".end", F);
  B.CreateBr(header);

  B.SetInsertPoint(header);
  PHINode *iv = B.CreatePHI(intTy, 2, name + ".i");
  iv->addIncoming(start, preheader);
  Value *cond = step > 0 ? B.CreateICmpSLT(iv, end) : B.CreateICmpSGE(iv, end);
  B.CreateCondBr(cond, bodyBB, doneBB);

  B.SetInsertPoint(bodyBB);
  body(iv);
  BasicBlock *latch = B.GetInsertBlock();
  Value *next =
      B.CreateAdd(iv, ConstantInt::getSigned(intTy, step), name + ".next");
  iv->addIncoming(next, latch);
  B.CreateBr(header);

  B.SetInsertPoint(doneBB);
}

llvm::Value *isBlasFPConst(llvm::IRBuilder<> &B, llvm::Type *fpType,
                           llvm::Value *val, double c) {
  if (auto *VT = dyn_cast<FixedVectorType>(fpType)) {
    Type *eltTy = VT->getElementType();
    Value *re = B.CreateExtractElement(val, uint64_t(0));
    Value *im = B.CreateExtractElement(val, uint64_t(1));
    Value *reEq = B.CreateFCmpOEQ(re, ConstantFP::get(eltTy, c));
    Value *imEq = B.CreateFCmpOEQ(im, ConstantFP::get(eltTy, 0.0));
    return B.CreateAnd(reEq, imEq);
  }
  return B.CreateFCmpOEQ(val, ConstantFP::get(fpType, c));
}

llvm::Value *convertComplexReturn(llvm::IRBuilder<> &B, llvm::Value *val,
                                  llvm::Type *targetTy) {
  if (val->getType() == targetTy)
    return val;
  if (auto *ST = dyn_cast<StructType>(val->getType())) {
    if (auto *VT = dyn_cast<FixedVectorType>(targetTy)) {
      if (ST->getNumElements() == 2 && VT->getNumElements() == 2 &&
          ST->getElementType(0) == VT->getElementType() &&
          ST->getElementType(1) == VT->getElementType()) {
        Value *re = B.CreateExtractValue(val, 0);
        Value *im = B.CreateExtractValue(val, 1);
        Value *v0 = B.CreateInsertElement(UndefValue::get(VT), re, uint64_t(0));
        return B.CreateInsertElement(v0, im, uint64_t(1));
      }
    }
  }
  if (auto *VT = dyn_cast<FixedVectorType>(val->getType())) {
    if (auto *ST = dyn_cast<StructType>(targetTy)) {
      if (ST->getNumElements() == 2 && VT->getNumElements() == 2 &&
          ST->getElementType(0) == VT->getElementType() &&
          ST->getElementType(1) == VT->getElementType()) {
        Value *re = B.CreateExtractElement(val, uint64_t(0));
        Value *im = B.CreateExtractElement(val, uint64_t(1));
        Value *s0 = B.CreateInsertValue(UndefValue::get(ST), re, 0);
        return B.CreateInsertValue(s0, im, 1);
      }
    }
  }
  if (auto *AT = dyn_cast<ArrayType>(val->getType())) {
    if (auto *VT = dyn_cast<FixedVectorType>(targetTy)) {
      if (AT->getNumElements() == 2 && VT->getNumElements() == 2 &&
          AT->getElementType() == VT->getElementType()) {
        Value *re = B.CreateExtractValue(val, 0);
        Value *im = B.CreateExtractValue(val, 1);
        Value *v0 = B.CreateInsertElement(UndefValue::get(VT), re, uint64_t(0));
        return B.CreateInsertElement(v0, im, uint64_t(1));
      }
    }
  }
  if (auto *VT = dyn_cast<FixedVectorType>(val->getType())) {
    if (auto *AT = dyn_cast<ArrayType>(targetTy)) {
      if (AT->getNumElements() == 2 && VT->getNumElements() == 2 &&
          AT->getElementType() == VT->getElementType()) {
        Value *re = B.CreateExtractElement(val, uint64_t(0));
        Value *im = B.CreateExtractElement(val, uint64_t(1));
        Value *a0 = B.CreateInsertValue(UndefValue::get(AT), re, 0);
        return B.CreateInsertValue(a0, im, 1);
      }
    }
  }
  if (CastInst::castIsValid(Instruction::BitCast, val, targetTy))
    return B.CreateBitCast(val, targetTy);
  Function *F = B.GetInsertBlock()->getParent();
  const DataLayout &DL = F->getParent()->getDataLayout();
  const Align srcAlign = DL.getABITypeAlign(val->getType());
  const Align dstAlign = DL.getABITypeAlign(targetTy->getScalarType());
  Type *allocTy =
      DL.getTypeStoreSize(val->getType()) >= DL.getTypeStoreSize(targetTy)
          ? val->getType()
          : targetTy;
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  AllocaInst *slot = AllocaB.CreateAlloca(allocTy, nullptr, "cplx.conv");
  slot->setAlignment(std::max(srcAlign, dstAlign));
  if (allocTy != val->getType())
    B.CreateAlignedStore(Constant::getNullValue(allocTy), slot, dstAlign);
  B.CreateAlignedStore(val, asBlasElemPtr(B, slot, val->getType()), srcAlign);
  return B.CreateAlignedLoad(targetTy, asBlasElemPtr(B, slot, targetTy),
                             dstAlign);
}

llvm::Value *emitBlasConj(llvm::IRBuilder<> &B, llvm::Value *val) {
  if (!isa<FixedVectorType>(val->getType()))
    return val;
  Value *im = B.CreateExtractElement(val, uint64_t(1), "conj.im");
  Value *negIm = B.CreateFNeg(im, "conj.negim");
  return B.CreateInsertElement(val, negIm, uint64_t(1), "conj");
}

llvm::Value *emitBlasConjArg(llvm::IRBuilder<> &B, llvm::Type *fpType,
                             llvm::Value *arg, llvm::IRBuilder<> &entryBuilder,
                             const llvm::Twine &name) {
  if (!fpType->isVectorTy())
    return arg;
  const bool argIsPtr =
      arg->getType()->isPointerTy() || arg->getType()->isIntegerTy();
  Value *val = load_if_ref(B, fpType, arg, argIsPtr);
  Value *conjVal = emitBlasConj(B, val);
  return to_blas_fp_callconv(B, conjVal, argIsPtr, arg->getType(), entryBuilder,
                             name);
}

llvm::Value *emitBlasRealToComplexArg(llvm::IRBuilder<> &B, llvm::Type *fpType,
                                      llvm::Type *realFpType, llvm::Value *arg,
                                      bool byRefFloat, llvm::Type *blasFPType,
                                      llvm::IRBuilder<> &entryBuilder,
                                      const llvm::Twine &name) {
  if (!fpType->isVectorTy())
    return arg;
  const bool argIsPtr =
      arg->getType()->isPointerTy() || arg->getType()->isIntegerTy();
  Value *rval = load_if_ref(B, realFpType, arg, argIsPtr);
  Value *cval = B.CreateInsertElement(Constant::getNullValue(fpType), rval,
                                      uint64_t(0), "to.complex");
  return to_blas_fp_callconv(B, cval, byRefFloat, blasFPType, entryBuilder,
                             name);
}

static Value *emitBlasComplexMul(IRBuilder<> &B, Value *a, Value *b,
                                 bool conjA = false, bool conjB = false) {
  Value *ar = B.CreateExtractElement(a, uint64_t(0));
  Value *ai = B.CreateExtractElement(a, uint64_t(1));
  Value *br = B.CreateExtractElement(b, uint64_t(0));
  Value *bi = B.CreateExtractElement(b, uint64_t(1));
  if (conjA)
    ai = B.CreateFNeg(ai);
  if (conjB)
    bi = B.CreateFNeg(bi);
  Value *arbr = B.CreateFMul(ar, br);
  Value *aibi = B.CreateFMul(ai, bi);
  Value *re = B.CreateFSub(arbr, aibi);
  Value *arbi = B.CreateFMul(ar, bi);
  Value *aibr = B.CreateFMul(ai, br);
  Value *im = B.CreateFAdd(arbi, aibr);
  Value *v0 =
      B.CreateInsertElement(UndefValue::get(a->getType()), re, uint64_t(0));
  return B.CreateInsertElement(v0, im, uint64_t(1));
}

static Value *emitBlasStartIdx(IRBuilder<> &B, Value *nExt, Value *incExt,
                               const Twine &name) {
  Type *idxTy = nExt->getType();
  Value *zero = ConstantInt::get(idxTy, 0);
  Value *one = ConstantInt::get(idxTy, 1);
  Value *oneMinusN = B.CreateSub(one, nExt);
  Value *negStart = B.CreateMul(oneMinusN, incExt);
  Value *isNeg = B.CreateICmpSLT(incExt, zero);
  return B.CreateSelect(isNeg, negStart, zero, name);
}

/// Conjugates the \p nVal complex elements of the vector \p x with increment
/// \p incVal in place by negating their imaginary parts with the real `scal`
/// of the same BLAS library (which visits the same elements for `inc` and
/// `-inc`). Works on CPU and cuBLAS GPU.
static void emitBlasConjInPlace(IRBuilder<> &B, const BlasHelperABI &abi,
                                Value *lead, Value *nVal, Value *x,
                                Value *incVal, const Twine &tag) {
  const BlasHelperABI real = abi.realABI(B.getContext());
  IntegerType *intType = abi.intType;
  Type *eltTy = abi.fpType->getScalarType();
  Value *isNeg = B.CreateICmpSLT(incVal, ConstantInt::get(intType, 0));
  Value *negInc = B.CreateNeg(incVal);
  Value *absInc = B.CreateSelect(isNeg, negInc, incVal);
  Value *inc2 =
      B.CreateShl(absInc, ConstantInt::get(intType, 1), tag + ".inc2");
  Value *im =
      B.CreateConstGEP1_64(eltTy, asBlasElemPtr(B, x, eltTy), 1, tag + ".im");
  Value *nArg = abi.intArg(B, nVal, tag + ".n");
  Value *neg1 = real.fpArg(B, -1.0, tag + ".neg1");
  Value *imArg = castToBlasType(B, im, real.vecType);
  Value *inc2Arg = abi.intArg(B, inc2, tag + ".inc2");
  real.call(B, "scal", 0, lead, {nArg, neg1, imArg, inc2Arg});
}

/// Copies `conj(src[0..n-1])` (strided by `inc`, handling `inc < 0`) into a
/// contiguous buffer `dst` (stride 1). Works on CPU and cuBLAS GPU.
static void emitBlasConjVecCopy(IRBuilder<> &B, const BlasHelperABI &abi,
                                Value *lead, Value *nArg, Value *nVal,
                                Value *src, Value *inc, Value *incVal,
                                Value *dst, const Twine &tag) {
  Value *one = ConstantInt::get(abi.intType, 1);
  Value *blasOne = abi.intArg(B, one, tag + ".one");
  abi.call(B, "copy", 0, lead, {nArg, src, inc, dst, blasOne});
  emitBlasConjInPlace(B, abi, lead, nVal, dst, one, tag);
}

/// Calls the real `dot` routine of \p real (`ddot`/`sdot`) on CPU or cuBLAS.
static Value *emitRealDotCall(IRBuilder<> &B, const BlasHelperABI &real,
                              Value *lead, Value *nArg, Value *x,
                              Value *incxArg, Value *y, Value *incyArg,
                              const Twine &tag) {
  Type *realTy = real.fpType;
  Value *xArg = castToBlasType(B, x, real.vecType);
  Value *yArg = castToBlasType(B, y, real.vecType);
  if (real.cublasv2()) {
    Function *F = B.GetInsertBlock()->getParent();
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    AllocaInst *slot = AllocaB.CreateAlloca(realTy, nullptr, tag + ".res");
    Value *slotArg = castToBlasType(B, slot, real.blasFPType);
    real.call(B, "dot", 0, lead, {nArg, xArg, incxArg, yArg, incyArg, slotArg});
    return B.CreateLoad(realTy, slot, tag + ".val");
  }
  return real.call(B, "dot", 0, lead, {nArg, xArg, incxArg, yArg, incyArg},
                   realTy);
}

llvm::Value *callDotC(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                      Type *blasFPType, Type *blasIntType, Type *vecType,
                      ArrayRef<Value *> args,
                      ArrayRef<OperandBundleDef> bundles, bool isConj,
                      Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 5 &&
         "DotC expects [handle,] n, x, incx, y, incy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 6> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S});
  auto [F, res] = getOrInsertBlasValueHelper(
      B, abi, isConj ? "__enzyme_dotc" : "__enzyme_dotu", abi.fpType, args,
      bundles, cond, acc, /*readOnly=*/true, /*mayAllocTmp=*/false);
  if (!F)
    return res;

  Type *fpType = abi.fpType;
  Type *eltTy = fpType->getScalarType();
  IntegerType *intType = abi.intType;
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *n = F->getArg(off);
  Value *x = F->getArg(off + 1);
  Value *incx = F->getArg(off + 2);
  Value *y = F->getArg(off + 3);
  Value *incy = F->getArg(off + 4);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> EB(entry);
  if (abi.cblas()) {
    // CBLAS _sub returns via pointer (no Fortran complex-return ABI hazard) and
    // preserves full multi-threaded / SIMD BLAS performance.
    StringRef fn = isConj ? "dotc_sub" : "dotu_sub";
    AllocaInst *resSlot = EB.CreateAlloca(fpType, nullptr, "dot.res");
    EB.CreateStore(Constant::getNullValue(fpType), resSlot);
    Value *resArg = castToBlasType(EB, resSlot, abi.vecType);
    abi.call(EB, fn, 0, nullptr, {n, x, incx, y, incy, resArg});
    Value *val = EB.CreateLoad(fpType, resSlot, "dot.val");
    EB.CreateRet(val);
    verifyBlasHelper(F);
    return res;
  }
  if (abi.onDevice()) {
    if (abi.cublasv2()) {
      StringRef fn = isConj ? "dotc" : "dotu";
      AllocaInst *resSlot = EB.CreateAlloca(fpType, nullptr, "dot.res");
      Value *resArg = castToBlasType(EB, resSlot, abi.blasFPType);
      abi.call(EB, fn, 0, lead, {n, x, incx, y, incy, resArg});
      Value *val = EB.CreateLoad(fpType, resSlot, "dot.val");
      EB.CreateRet(val);
    } else {
      // Legacy cuBLAS complex dot return ABI varies across toolchains; compute
      // via 4 real dot calls (plain scalar FP return, works on device).
      EB.setFastMathFlags(getFast());
      const BlasHelperABI real = abi.realABI(Ctx);
      Value *incxVal = load_if_ref(EB, intType, incx, byRef);
      Value *incyVal = load_if_ref(EB, intType, incy, byRef);
      Value *one = ConstantInt::get(intType, 1);
      Value *incx2 = abi.intArg(EB, EB.CreateShl(incxVal, one), "incx2");
      Value *incy2 = abi.intArg(EB, EB.CreateShl(incyVal, one), "incy2");
      Value *xRe = asBlasElemPtr(EB, x, eltTy);
      Value *yRe = asBlasElemPtr(EB, y, eltTy);
      Value *xIm = EB.CreateConstGEP1_64(eltTy, xRe, 1, "x.im");
      Value *yIm = EB.CreateConstGEP1_64(eltTy, yRe, 1, "y.im");
      Value *rr =
          emitRealDotCall(EB, real, lead, n, xRe, incx2, yRe, incy2, "dot.rr");
      Value *ii =
          emitRealDotCall(EB, real, lead, n, xIm, incx2, yIm, incy2, "dot.ii");
      Value *ri =
          emitRealDotCall(EB, real, lead, n, xRe, incx2, yIm, incy2, "dot.ri");
      Value *ir =
          emitRealDotCall(EB, real, lead, n, xIm, incx2, yRe, incy2, "dot.ir");
      Value *rePart = isConj ? EB.CreateFAdd(rr, ii) : EB.CreateFSub(rr, ii);
      Value *imPart = isConj ? EB.CreateFSub(ri, ir) : EB.CreateFAdd(ri, ir);
      Value *v0 =
          EB.CreateInsertElement(UndefValue::get(fpType), rePart, uint64_t(0));
      Value *val = EB.CreateInsertElement(v0, imPart, uint64_t(1));
      EB.CreateRet(val);
    }
    verifyBlasHelper(F);
    return res;
  }

  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  WB.setFastMathFlags(getFast());
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  Value *nExt = idxTy != intType ? WB.CreateSExt(nVal, idxTy) : nVal;
  Value *incxExt = idxTy != intType ? WB.CreateSExt(incxVal, idxTy) : incxVal;
  Value *incyExt = idxTy != intType ? WB.CreateSExt(incyVal, idxTy) : incyVal;
  Value *xPtr = asBlasElemPtr(WB, x, fpType);
  Value *yPtr = asBlasElemPtr(WB, y, fpType);
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(eltTy);
  Value *fpZero = ConstantFP::get(eltTy, 0.0);

  Value *xOne = WB.CreateICmpEQ(incxVal, one);
  Value *yOne = WB.CreateICmpEQ(incyVal, one);
  Value *contig = WB.CreateAnd(xOne, yOne);
  BasicBlock *fastBB = BasicBlock::Create(Ctx, "contig", F);
  BasicBlock *stridedBB = BasicBlock::Create(Ctx, "strided", F);
  WB.CreateCondBr(contig, fastBB, stridedBB);

  // Fast stride-1 loop (vectorizable).
  WB.SetInsertPoint(fastBB);
  BasicBlock *fastLoop = BasicBlock::Create(Ctx, "contig.loop", F);
  BasicBlock *fastDone = BasicBlock::Create(Ctx, "contig.done", F);
  WB.CreateBr(fastLoop);
  WB.SetInsertPoint(fastLoop);
  PHINode *fi = WB.CreatePHI(idxTy, 2, "i");
  PHINode *fRe = WB.CreatePHI(eltTy, 2, "sum.re");
  PHINode *fIm = WB.CreatePHI(eltTy, 2, "sum.im");
  fi->addIncoming(ConstantInt::get(idxTy, 0), fastBB);
  fRe->addIncoming(fpZero, fastBB);
  fIm->addIncoming(fpZero, fastBB);
  Value *fxp = WB.CreateInBoundsGEP(fpType, xPtr, fi);
  Value *fyp = WB.CreateInBoundsGEP(fpType, yPtr, fi);
  Value *fxv = WB.CreateAlignedLoad(fpType, fxp, elemAlign);
  Value *fyv = WB.CreateAlignedLoad(fpType, fyp, elemAlign);
  Value *fprod = emitBlasComplexMul(WB, fxv, fyv, /*conjA=*/isConj);
  Value *fprodRe = WB.CreateExtractElement(fprod, uint64_t(0));
  Value *fprodIm = WB.CreateExtractElement(fprod, uint64_t(1));
  Value *fReNext = WB.CreateFAdd(fRe, fprodRe);
  Value *fImNext = WB.CreateFAdd(fIm, fprodIm);
  Value *fiNext = WB.CreateAdd(fi, ConstantInt::get(idxTy, 1), "i.next",
                               /*HasNUW=*/true, /*HasNSW=*/true);
  fi->addIncoming(fiNext, fastLoop);
  fRe->addIncoming(fReNext, fastLoop);
  fIm->addIncoming(fImNext, fastLoop);
  WB.CreateCondBr(WB.CreateICmpEQ(fiNext, nExt), fastDone, fastLoop);
  WB.SetInsertPoint(fastDone);
  Value *fastVec0 =
      WB.CreateInsertElement(UndefValue::get(fpType), fReNext, uint64_t(0));
  Value *fastVec = WB.CreateInsertElement(fastVec0, fImNext, uint64_t(1));
  WB.CreateBr(exit);

  // General strided / negative-increment loop.
  WB.SetInsertPoint(stridedBB);
  Value *startX = emitBlasStartIdx(WB, nExt, incxExt, "start.x");
  Value *startY = emitBlasStartIdx(WB, nExt, incyExt, "start.y");
  BasicBlock *stridedLoop = BasicBlock::Create(Ctx, "strided.loop", F);
  BasicBlock *stridedDone = BasicBlock::Create(Ctx, "strided.done", F);
  WB.CreateBr(stridedLoop);
  WB.SetInsertPoint(stridedLoop);
  PHINode *si = WB.CreatePHI(idxTy, 2, "si");
  PHINode *sIx = WB.CreatePHI(idxTy, 2, "ix");
  PHINode *sIy = WB.CreatePHI(idxTy, 2, "iy");
  PHINode *sRe = WB.CreatePHI(eltTy, 2, "ssum.re");
  PHINode *sIm = WB.CreatePHI(eltTy, 2, "ssum.im");
  si->addIncoming(ConstantInt::get(idxTy, 0), stridedBB);
  sIx->addIncoming(startX, stridedBB);
  sIy->addIncoming(startY, stridedBB);
  sRe->addIncoming(fpZero, stridedBB);
  sIm->addIncoming(fpZero, stridedBB);
  Value *sxp = WB.CreateInBoundsGEP(fpType, xPtr, sIx);
  Value *syp = WB.CreateInBoundsGEP(fpType, yPtr, sIy);
  Value *sxv = WB.CreateAlignedLoad(fpType, sxp, elemAlign);
  Value *syv = WB.CreateAlignedLoad(fpType, syp, elemAlign);
  Value *sprod = emitBlasComplexMul(WB, sxv, syv, /*conjA=*/isConj);
  Value *sprodRe = WB.CreateExtractElement(sprod, uint64_t(0));
  Value *sprodIm = WB.CreateExtractElement(sprod, uint64_t(1));
  Value *sReNext = WB.CreateFAdd(sRe, sprodRe);
  Value *sImNext = WB.CreateFAdd(sIm, sprodIm);
  Value *siNext = WB.CreateAdd(si, ConstantInt::get(idxTy, 1), "si.next",
                               /*HasNUW=*/true, /*HasNSW=*/true);
  Value *sIxNext = WB.CreateAdd(sIx, incxExt);
  Value *sIyNext = WB.CreateAdd(sIy, incyExt);
  si->addIncoming(siNext, stridedLoop);
  sIx->addIncoming(sIxNext, stridedLoop);
  sIy->addIncoming(sIyNext, stridedLoop);
  sRe->addIncoming(sReNext, stridedLoop);
  sIm->addIncoming(sImNext, stridedLoop);
  WB.CreateCondBr(WB.CreateICmpEQ(siNext, nExt), stridedDone, stridedLoop);
  WB.SetInsertPoint(stridedDone);
  Value *stridedVec0 =
      WB.CreateInsertElement(UndefValue::get(fpType), sReNext, uint64_t(0));
  Value *stridedVec = WB.CreateInsertElement(stridedVec0, sImNext, uint64_t(1));
  WB.CreateBr(exit);

  IRBuilder<> XB(exit);
  PHINode *retPhi = XB.CreatePHI(fpType, 3, "res");
  retPhi->addIncoming(Constant::getNullValue(fpType), entry);
  retPhi->addIncoming(fastVec, fastDone);
  retPhi->addIncoming(stridedVec, stridedDone);
  XB.CreateRet(retPhi);
  verifyBlasHelper(F);
  return res;
}

llvm::Value *callRealDotC(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                          Type *blasFPType, Type *blasIntType, Type *vecType,
                          ArrayRef<Value *> args,
                          ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 5 &&
         "RealDotC expects [handle,] n, x, incx, y, incy");
  Type *fpType = abi.fpType;
  Type *eltTy = fpType->getScalarType();
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 6> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S});
  auto [F, res] = getOrInsertBlasValueHelper(
      B, abi, "__enzyme_real_dotc", eltTy, args, bundles, cond, acc,
      /*readOnly=*/true, /*mayAllocTmp=*/false);
  if (!F)
    return res;

  IntegerType *intType = abi.intType;
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *n = F->getArg(off);
  Value *x = F->getArg(off + 1);
  Value *incx = F->getArg(off + 2);
  Value *y = F->getArg(off + 3);
  Value *incy = F->getArg(off + 4);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *fastBB = BasicBlock::Create(Ctx, "contig", F);
  BasicBlock *stridedBB = BasicBlock::Create(Ctx, "strided", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);

  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *fpZero = ConstantFP::get(eltTy, 0.0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  // Re(x^H y) = sum(x_r*y_r + x_i*y_i): one real dot of 2*n scalars when both
  // vectors are unit-strided (and 2*n fits), or two real dots with 2*inc
  // otherwise (exact for positive, negative, and zero increments, CPU & GPU).
  IRBuilder<> WB(work);
  WB.setFastMathFlags(getFast());
  const BlasHelperABI real = abi.realABI(Ctx);
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  Value *xOne = WB.CreateICmpEQ(incxVal, one);
  Value *yOne = WB.CreateICmpEQ(incyVal, one);
  Value *twoNRes =
      WB.CreateBinaryIntrinsic(Intrinsic::sadd_with_overflow, nVal, nVal);
  Value *twoN = WB.CreateExtractValue(twoNRes, 0);
  Value *noOv = WB.CreateNot(WB.CreateExtractValue(twoNRes, 1));
  Value *contig = WB.CreateAnd(WB.CreateAnd(xOne, yOne), noOv);
  WB.CreateCondBr(contig, fastBB, stridedBB);

  WB.SetInsertPoint(fastBB);
  Value *blasTwoN = abi.intArg(WB, twoN, "n2");
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *fastSum =
      emitRealDotCall(WB, real, lead, blasTwoN, x, blasOne, y, blasOne, "rdot");
  WB.CreateBr(exit);

  WB.SetInsertPoint(stridedBB);
  Value *incx2 = abi.intArg(WB, WB.CreateShl(incxVal, one), "incx2");
  Value *incy2 = abi.intArg(WB, WB.CreateShl(incyVal, one), "incy2");
  Value *xRe = asBlasElemPtr(WB, x, eltTy);
  Value *yRe = asBlasElemPtr(WB, y, eltTy);
  Value *xIm = WB.CreateConstGEP1_64(eltTy, xRe, 1, "x.im");
  Value *yIm = WB.CreateConstGEP1_64(eltTy, yRe, 1, "y.im");
  Value *rePart =
      emitRealDotCall(WB, real, lead, n, xRe, incx2, yRe, incy2, "rdot.re");
  Value *imPart =
      emitRealDotCall(WB, real, lead, n, xIm, incx2, yIm, incy2, "rdot.im");
  Value *stridedSum = WB.CreateFAdd(rePart, imPart);
  WB.CreateBr(exit);

  IRBuilder<> XB(exit);
  PHINode *retPhi = XB.CreatePHI(eltTy, 3, "res");
  retPhi->addIncoming(fpZero, entry);
  retPhi->addIncoming(fastSum, fastBB);
  retPhi->addIncoming(stridedSum, stridedBB);
  XB.CreateRet(retPhi);
  verifyBlasHelper(F);
  return res;
}

void callConjAxpy(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 6 &&
         "ConjAxpy expects [handle,] n, alpha, x, incx, y, incy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF = args[off + 1]->getType()->isPointerTy()
                               ? BlasArgAccess::ReadOnly
                               : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 7> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWriteMayAlias, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_conj_axpy", args,
                                      bundles, cond, acc,
                                      /*mayAllocTmp=*/abi.onDevice());
  if (!F)
    return;

  Type *fpType = abi.fpType;
  Type *eltTy = fpType->getScalarType();
  IntegerType *intType = abi.intType;
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *n = F->getArg(off);
  Value *alpha = F->getArg(off + 1);
  Value *x = F->getArg(off + 2);
  Value *incx = F->getArg(off + 3);
  Value *y = F->getArg(off + 4);
  Value *incy = F->getArg(off + 5);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  if (abi.onDevice()) {
    Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
    Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
    BlasTmp tmp = abi.allocTmp(WB, nSz, "conj.x");
    Value *blasOne = abi.intArg(WB, one, "one");
    emitBlasConjVecCopy(WB, abi, lead, n, nVal, x, incx, incxVal, tmp.arg,
                        "caxpy");
    abi.call(WB, "axpy", 0, lead, {n, alpha, tmp.arg, blasOne, y, incy});
    abi.freeTmp(WB, tmp);
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }

  const bool alphaIsPtr =
      alpha->getType()->isPointerTy() || alpha->getType()->isIntegerTy();
  Value *alphaVal = load_if_ref(WB, fpType, alpha, alphaIsPtr);
  Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
  BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
  WB.CreateCondBr(alphaZero, exit, nzBB);

  WB.SetInsertPoint(nzBB);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  Value *nExt = idxTy != intType ? WB.CreateSExt(nVal, idxTy) : nVal;
  Value *incxExt = idxTy != intType ? WB.CreateSExt(incxVal, idxTy) : incxVal;
  Value *incyExt = idxTy != intType ? WB.CreateSExt(incyVal, idxTy) : incyVal;
  Value *xPtr = asBlasElemPtr(WB, x, fpType);
  Value *yPtr = asBlasElemPtr(WB, y, fpType);
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(eltTy);

  Value *xOne = WB.CreateICmpEQ(incxVal, one);
  Value *yOne = WB.CreateICmpEQ(incyVal, one);
  Value *contig = WB.CreateAnd(xOne, yOne);
  BasicBlock *fastBB = BasicBlock::Create(Ctx, "contig", F);
  BasicBlock *stridedBB = BasicBlock::Create(Ctx, "strided", F);
  WB.CreateCondBr(contig, fastBB, stridedBB);

  WB.SetInsertPoint(fastBB);
  WB.setFastMathFlags(getFast());
  BlasForLoop FL = beginBlasFor(WB, ConstantInt::get(idxTy, 0), nExt, 1, "ca");
  Value *fxp = WB.CreateInBoundsGEP(fpType, xPtr, FL.iv);
  Value *fyp = WB.CreateInBoundsGEP(fpType, yPtr, FL.iv);
  Value *fxv = WB.CreateAlignedLoad(fpType, fxp, elemAlign);
  Value *fyv = WB.CreateAlignedLoad(fpType, fyp, elemAlign);
  Value *fprod = emitBlasComplexMul(WB, alphaVal, fxv, /*conjA=*/false,
                                    /*conjB=*/true);
  Value *fsum = WB.CreateFAdd(fyv, fprod);
  WB.CreateAlignedStore(fsum, fyp, elemAlign);
  endBlasFor(WB, FL);
  WB.CreateBr(exit);

  WB.SetInsertPoint(stridedBB);
  Value *startX = emitBlasStartIdx(WB, nExt, incxExt, "start.x");
  Value *startY = emitBlasStartIdx(WB, nExt, incyExt, "start.y");
  BlasForLoop SL = beginBlasFor(WB, ConstantInt::get(idxTy, 0), nExt, 1, "sca");
  Value *ix = WB.CreateAdd(startX, WB.CreateMul(SL.iv, incxExt));
  Value *iy = WB.CreateAdd(startY, WB.CreateMul(SL.iv, incyExt));
  Value *sxp = WB.CreateInBoundsGEP(fpType, xPtr, ix);
  Value *syp = WB.CreateInBoundsGEP(fpType, yPtr, iy);
  Value *sxv = WB.CreateAlignedLoad(fpType, sxp, elemAlign);
  Value *syv = WB.CreateAlignedLoad(fpType, syp, elemAlign);
  Value *sprod = emitBlasComplexMul(WB, alphaVal, sxv, /*conjA=*/false,
                                    /*conjB=*/true);
  Value *ssum = WB.CreateFAdd(syv, sprod);
  WB.CreateAlignedStore(ssum, syp, elemAlign);
  endBlasFor(WB, SL);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callDotSubAddImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                       Type *blasFPType, Type *blasIntType, Type *vecType,
                       ArrayRef<Value *> args,
                       ArrayRef<OperandBundleDef> bundles, bool isConj,
                       Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 7 &&
         "DotSubAdd expects [handle,] n, x, incx, y, incy, accum, res");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 8> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S, S,
              BlasArgAccess::ReadWrite});
  Function *F = getOrInsertBlasHelper(
      B, abi, isConj ? "__enzyme_dotc_sub_add" : "__enzyme_dotu_sub_add", args,
      bundles, cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  LLVMContext &Ctx = F->getContext();
  SmallVector<Value *, 6> dotArgs;
  for (unsigned i = 0; i < off + 5; ++i)
    dotArgs.push_back(F->getArg(i));
  Value *accum = F->getArg(off + 5);
  Value *resPtrArg = F->getArg(off + 6);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *addBB = BasicBlock::Create(Ctx, "accum", F);
  BasicBlock *setBB = BasicBlock::Create(Ctx, "store", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  IRBuilder<> EB(entry);
  EB.setFastMathFlags(getFast());
  Value *dotVal = callDotC(EB, blas, calledName, blasFPType, blasIntType,
                           vecType, dotArgs, {}, isConj);
  Value *resPtr = asBlasElemPtr(EB, resPtrArg, fpType);
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(fpType->getScalarType());
  Value *accumVal = load_if_ref(EB, intType, accum, byRef);
  Value *doAccum = EB.CreateICmpNE(accumVal, ConstantInt::get(intType, 0));
  EB.CreateCondBr(doAccum, addBB, setBB);

  IRBuilder<> AB(addBB);
  AB.setFastMathFlags(getFast());
  Value *prev = AB.CreateAlignedLoad(fpType, resPtr, elemAlign);
  Value *sum = AB.CreateFAdd(prev, dotVal);
  AB.CreateAlignedStore(sum, resPtr, elemAlign);
  AB.CreateBr(exit);

  IRBuilder<> SB(setBB);
  SB.CreateAlignedStore(dotVal, resPtr, elemAlign);
  SB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callScalarZero(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                    Type *blasFPType, Type *blasIntType, Type *vecType,
                    ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                    Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 1 && "ScalarZero expects [handle,] res");
  SmallVector<BlasArgAccess, 2> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.push_back(BlasArgAccess::WriteOnly);
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_scalar_zero", args,
                                      bundles, cond, acc,
                                      /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> EB(entry);
  Value *resArg = F->getArg(off);
  if (abi.onDevice()) {
    Module *M = F->getParent();
    Value *dst = asBlasElemPtr(EB, resArg, Type::getInt8Ty(Ctx));
    Value *zeroI32 = ConstantInt::get(Type::getInt32Ty(Ctx), 0);
    Value *bytes = ConstantInt::get(
        Type::getInt64Ty(Ctx), M->getDataLayout().getTypeAllocSize(fpType));
    Type *tys[] = {dst->getType(), zeroI32->getType(), bytes->getType()};
    EB.CreateCall(
        M->getOrInsertFunction(
            "cudaMemset", FunctionType::get(Type::getVoidTy(Ctx), tys, false)),
        {dst, zeroI32, bytes});
  } else {
    Value *resPtr = asBlasElemPtr(EB, resArg, fpType);
    const Align elemAlign = F->getParent()->getDataLayout().getABITypeAlign(
        fpType->getScalarType());
    EB.CreateAlignedStore(Constant::getNullValue(fpType), resPtr, elemAlign);
  }
  EB.CreateRetVoid();
  verifyBlasHelper(F);
}

/// Conjugates an m x n complex matrix in place (negating only the imaginary
/// scalar lane via real `scal` of the same BLAS library). Works on CPU and GPU.
static void emitBlasConjMatInPlace(IRBuilder<> &B, const BlasHelperABI &abi,
                                   Value *lead, Value *layout, Value *mVal,
                                   Value *nVal, Value *mat, Value *ldVal,
                                   const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Function *F = B.GetInsertBlock()->getParent();
  LLVMContext &Ctx = F->getContext();
  Value *one = ConstantInt::get(intType, 1);
  Value *rowMajor =
      layout ? B.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : B.getFalse();
  Value *inner = B.CreateSelect(rowMajor, nVal, mVal, tag + ".inner");
  Value *outer = B.CreateSelect(rowMajor, mVal, nVal, tag + ".outer");
  Value *smul =
      B.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = B.CreateExtractValue(smul, 0);
  Value *fits = B.CreateNot(B.CreateExtractValue(smul, 1));
  Value *sameLd = B.CreateICmpEQ(ldVal, inner);
  Value *contig = B.CreateAnd(fits, sameLd);
  Value *effInner = B.CreateSelect(contig, total, inner, tag + ".eff.in");
  Value *effOuter = B.CreateSelect(contig, one, outer, tag + ".eff.out");

  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  Value *effOutExt =
      idxTy != intType ? B.CreateSExt(effOuter, idxTy) : effOuter;
  Value *ldExt = idxTy != intType ? B.CreateSExt(ldVal, idxTy) : ldVal;
  Value *matPtr = asBlasElemPtr(B, mat, fpType);
  Value *idxZero = ConstantInt::get(idxTy, 0);

  BlasForLoop OJ = beginBlasFor(B, idxZero, effOutExt, 1, tag + ".j");
  Value *colOff = B.CreateMul(OJ.iv, ldExt);
  Value *colPtr = B.CreateGEP(fpType, matPtr, colOff);
  emitBlasConjInPlace(B, abi, lead, effInner, colPtr, one, tag);
  endBlasFor(B, OJ);
}

/// Copies `conj(src)` (m x n with leading dimension `ldSrcVal`) into contiguous
/// `dst` (leading dimension `inner = rowMajor ? n : m`). Works on CPU and GPU.
static Value *emitBlasConjMatCopy(IRBuilder<> &B, const BlasHelperABI &abi,
                                  Value *lead, Value *layout, Value *mVal,
                                  Value *nVal, Value *src, Value *ldSrcVal,
                                  Value *dst, const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Function *F = B.GetInsertBlock()->getParent();
  LLVMContext &Ctx = F->getContext();
  Value *one = ConstantInt::get(intType, 1);
  Value *rowMajor =
      layout ? B.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : B.getFalse();
  Value *inner = B.CreateSelect(rowMajor, nVal, mVal, tag + ".inner");
  Value *outer = B.CreateSelect(rowMajor, mVal, nVal, tag + ".outer");
  Value *smul =
      B.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = B.CreateExtractValue(smul, 0);
  Value *fits = B.CreateNot(B.CreateExtractValue(smul, 1));
  Value *sameLd = B.CreateICmpEQ(ldSrcVal, inner);
  Value *contig = B.CreateAnd(fits, sameLd);
  Value *effInner = B.CreateSelect(contig, total, inner, tag + ".eff.in");
  Value *effOuter = B.CreateSelect(contig, one, outer, tag + ".eff.out");

  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  Value *effOutExt =
      idxTy != intType ? B.CreateSExt(effOuter, idxTy) : effOuter;
  Value *inExt = idxTy != intType ? B.CreateSExt(inner, idxTy) : inner;
  Value *ldExt = idxTy != intType ? B.CreateSExt(ldSrcVal, idxTy) : ldSrcVal;
  Value *srcPtr = asBlasElemPtr(B, src, fpType);
  Value *dstPtr = asBlasElemPtr(B, dst, fpType);
  Value *idxZero = ConstantInt::get(idxTy, 0);
  Value *blasEffInner = abi.intArg(B, effInner, tag + ".ein");
  Value *blasOne = abi.intArg(B, one, tag + ".one");

  BlasForLoop OJ = beginBlasFor(B, idxZero, effOutExt, 1, tag + ".j");
  Value *srcCol = B.CreateMul(OJ.iv, ldExt);
  Value *dstCol = B.CreateMul(OJ.iv, inExt);
  Value *sp =
      castToBlasType(B, B.CreateGEP(fpType, srcPtr, srcCol), abi.vecType);
  Value *dp =
      castToBlasType(B, B.CreateGEP(fpType, dstPtr, dstCol), abi.vecType);
  abi.call(B, "copy", 0, lead, {blasEffInner, sp, blasOne, dp, blasOne});
  emitBlasConjInPlace(B, abi, lead, effInner, dp, one, tag);
  endBlasFor(B, OJ);
  return inner;
}

/// Conjugates the referenced triangle of a k x k complex matrix in place
/// (skipping the diagonal when diagShift == 1), one contiguous slice at a time
/// via real `scal` of the same BLAS library. Works on CPU and GPU.
static void emitBlasConjTriInPlace(IRBuilder<> &B, const BlasHelperABI &abi,
                                   Value *lead, Value *layout, Value *lower,
                                   Value *diagShift, Value *kVal, Value *mat,
                                   Value *ldVal, const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *effK = B.CreateSub(kVal, diagShift, tag + ".keff");
  Value *rowMajor =
      layout ? B.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : B.getFalse();
  Value *startsAtDiag = B.CreateXor(lower, rowMajor, tag + ".sad");
  Value *rowShift = B.CreateSelect(lower, diagShift, zero);
  Value *colShift = B.CreateSelect(lower, zero, diagShift);
  Value *sub =
      lookup_with_layout(B, fpType, layout, mat, ldVal, rowShift, colShift);

  BlasForLoop OT = beginBlasFor(B, zero, effK, 1, tag + ".t");
  Value *shift = B.CreateSelect(startsAtDiag, OT.iv, zero);
  Value *lenFromDiag = B.CreateSub(effK, OT.iv);
  Value *lenToDiag = B.CreateAdd(OT.iv, one);
  Value *len = B.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag);
  Value *slice =
      lookup_with_layout(B, fpType, nullptr, sub, ldVal, shift, OT.iv);
  emitBlasConjInPlace(B, abi, lead, len, slice, one, tag + ".c");
  endBlasFor(B, OT);
}

/// Scales only the real part of the diagonal of an n x n matrix by `scale`
/// (leaving imaginary lanes untouched on complex types) via the real `scal` of
/// the same BLAS library. Works on CPU and GPU for both real and complex types.
static void emitBlasScaleRealDiag(IRBuilder<> &B, const BlasHelperABI &abi,
                                  Value *lead, Value *nArg, Value *mat,
                                  Value *ldVal, double scale,
                                  const Twine &tag) {
  IntegerType *intType = abi.intType;
  Value *one = ConstantInt::get(intType, 1);
  Value *diagInc = B.CreateAdd(ldVal, one, tag + ".dinc");
  if (!abi.fpType->isVectorTy()) {
    Value *blasDiagInc = abi.intArg(B, diagInc, tag + ".dinc");
    Value *fpScale = abi.fpArg(B, scale, tag + ".sc");
    abi.call(B, "scal", 0, lead, {nArg, fpScale, mat, blasDiagInc});
    return;
  }
  const BlasHelperABI real = abi.realABI(B.getContext());
  Value *diagInc2 = B.CreateShl(diagInc, one, tag + ".dinc2");
  Value *blasDiagInc2 = abi.intArg(B, diagInc2, tag + ".dinc2");
  Value *rScale = real.fpArg(B, scale, tag + ".sc");
  Value *matArg = castToBlasType(B, mat, real.vecType);
  real.call(B, "scal", 0, lead, {nArg, rScale, matArg, blasDiagInc2});
}

/// Saves the n complex diagonal entries of `mat` (stride `ld + 1`) into `buf`.
static void emitBlasSaveDiag(IRBuilder<> &B, const BlasHelperABI &abi,
                             Value *lead, Value *nArg, Value *mat, Value *ldVal,
                             Value *buf, const Twine &tag) {
  Value *one = ConstantInt::get(abi.intType, 1);
  Value *diagInc = B.CreateAdd(ldVal, one, tag + ".dinc");
  Value *blasDiagInc = abi.intArg(B, diagInc, tag + ".dinc");
  Value *blasOne = abi.intArg(B, one, tag + ".one");
  abi.call(B, "copy", 0, lead, {nArg, mat, blasDiagInc, buf, blasOne});
}

/// Restores a symmetric diagonal after a rank-2 / rank-2k update that doubled
/// the diagonal contribution: `mat[i,i] = 0.5 * (old[i] + mat[i,i])`.
static void emitBlasRestoreSymDiag(IRBuilder<> &B, const BlasHelperABI &abi,
                                   Value *lead, Value *nArg, Value *mat,
                                   Value *ldVal, Value *oldBuf,
                                   const Twine &tag) {
  Value *one = ConstantInt::get(abi.intType, 1);
  Value *diagInc = B.CreateAdd(ldVal, one, tag + ".dinc");
  Value *blasDiagInc = abi.intArg(B, diagInc, tag + ".dinc");
  Value *blasOne = abi.intArg(B, one, tag + ".one");
  Value *fpNegOne = abi.fpArg(B, -1.0, tag + ".neg1");
  Value *fpHalf = abi.fpArg(B, 0.5, tag + ".half");
  abi.call(B, "axpy", 0, lead,
           {nArg, fpNegOne, mat, blasDiagInc, oldBuf, blasOne});
  abi.call(B, "axpy", 0, lead,
           {nArg, fpHalf, oldBuf, blasOne, mat, blasDiagInc});
}

/// Restores a Hermitian diagonal after `her2`/`her2k` (which doubled the real
/// update and may or may not have zeroed the imaginary part, e.g. on alpha==0):
/// `mat[i,i] = Complex(0.5 * (old[i].re + mat[i,i].re), old[i].im)`.
static void emitBlasRestoreHermDiag(IRBuilder<> &B, const BlasHelperABI &abi,
                                    Value *lead, Value *nArg, Value *mat,
                                    Value *ldVal, Value *oldBuf,
                                    const Twine &tag) {
  const BlasHelperABI real = abi.realABI(B.getContext());
  IntegerType *intType = abi.intType;
  Type *eltTy = abi.fpType->getScalarType();
  Value *one = ConstantInt::get(intType, 1);
  Value *diagInc = B.CreateAdd(ldVal, one);
  Value *diagInc2 = B.CreateShl(diagInc, one, tag + ".dinc2");
  Value *blasDiagInc2 = abi.intArg(B, diagInc2, tag + ".dinc2");
  Value *blasTwo = abi.intArg(B, ConstantInt::get(intType, 2), tag + ".two");
  Value *matReal = castToBlasType(B, mat, real.vecType);
  Value *oldReal = castToBlasType(B, oldBuf, real.vecType);
  Value *matImGep =
      B.CreateConstGEP1_64(eltTy, asBlasElemPtr(B, mat, eltTy), 1);
  Value *oldImGep =
      B.CreateConstGEP1_64(eltTy, asBlasElemPtr(B, oldBuf, eltTy), 1);
  Value *matIm = castToBlasType(B, matImGep, real.vecType);
  Value *oldIm = castToBlasType(B, oldImGep, real.vecType);
  Value *rOne = real.fpArg(B, 1.0, tag + ".r1");
  Value *rHalf = real.fpArg(B, 0.5, tag + ".rhalf");
  // Real parts: mat.re = 0.5 * (mat.re + old.re); imaginary parts: old.im.
  real.call(B, "axpy", 0, lead,
            {nArg, rOne, oldReal, blasTwo, matReal, blasDiagInc2});
  real.call(B, "scal", 0, lead, {nArg, rHalf, matReal, blasDiagInc2});
  real.call(B, "copy", 0, lead, {nArg, oldIm, blasTwo, matIm, blasDiagInc2});
}

void callHermZeroDiagImag(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                          Type *blasFPType, Type *blasIntType, Type *vecType,
                          ArrayRef<Value *> args,
                          ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 3 &&
         "HermZeroDiagImag expects [layout/handle,] n, mat, ld");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 4> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_herm_zero_diag_imag", args,
                            bundles, cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *n = F->getArg(off);
  Value *mat = F->getArg(off + 1);
  Value *ld = F->getArg(off + 2);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *ldVal = load_if_ref(WB, intType, ld, byRef);
  if (abi.onDevice()) {
    const BlasHelperABI real = abi.realABI(Ctx);
    Type *eltTy = fpType->getScalarType();
    Value *one = ConstantInt::get(intType, 1);
    Value *diagInc = WB.CreateAdd(ldVal, one);
    Value *diagInc2 = WB.CreateShl(diagInc, one, "diag.inc2");
    Value *blasDiagInc2 = abi.intArg(WB, diagInc2, "diag.inc2");
    Value *matImGep =
        WB.CreateConstGEP1_64(eltTy, asBlasElemPtr(WB, mat, eltTy), 1);
    Value *matIm = castToBlasType(WB, matImGep, real.vecType);
    Value *rZero = real.fpArg(WB, 0.0, "rzero");
    real.call(WB, "scal", 0, lead, {n, rZero, matIm, blasDiagInc2});
  } else {
    Type *eltTy = fpType->getScalarType();
    IntegerType *idxTy =
        intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
    Value *nExt = idxTy != intType ? WB.CreateSExt(nVal, idxTy) : nVal;
    Value *ldExt = idxTy != intType ? WB.CreateSExt(ldVal, idxTy) : ldVal;
    Value *idxZero = ConstantInt::get(idxTy, 0);
    Value *idxOne = ConstantInt::get(idxTy, 1);
    Value *diagStep = WB.CreateAdd(ldExt, idxOne);
    Value *eltPtr = asBlasElemPtr(WB, mat, eltTy);
    const Align elemAlign =
        F->getParent()->getDataLayout().getABITypeAlign(eltTy);
    Value *fpZero = ConstantFP::get(eltTy, 0.0);
    BlasForLoop FL = beginBlasFor(WB, idxZero, nExt, 1, "hzd");
    Value *cIdx = WB.CreateMul(FL.iv, diagStep);
    Value *twoIdx = WB.CreateShl(cIdx, idxOne);
    Value *imOff = WB.CreateOr(twoIdx, idxOne);
    Value *imPtr = WB.CreateInBoundsGEP(eltTy, eltPtr, imOff);
    WB.CreateAlignedStore(fpZero, imPtr, elemAlign);
    endBlasFor(WB, FL);
  }
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

/// Emits one slice of the CPU complex symmetric rank-2 update for `symv` or
/// `spmv`: `dSlice[0..len-1] += conj(alpha)*(conj(x[j])*dy[shift..] +
/// dy[j]*conj(x[offShift..]))`, skipping the diagonal on the second term so
/// diagonal entries are counted exactly once.
static void emitSymRank2SliceCPU(
    IRBuilder<> &WB, const BlasHelperABI &abi, Value *lead, Value *nVal,
    Value *startsAtDiag, Value *conjAlpha, Value *x, Value *blasIncx,
    Value *incxVal, Value *xNeg, Value *xAbsInc, Value *xBase, Value *dy,
    Value *blasIncy, Value *incyVal, Value *yNeg, Value *yAbsInc, Value *yBase,
    Value *slicePtr, Value *j, Value *shift, Value *len, Value *blasOne,
    Value *scSlot, Value *scStorePtr, Align elemAlign, const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *one = ConstantInt::get(intType, 1);

  Value *jStepX = WB.CreateMul(j, incxVal);
  Value *xjOff = WB.CreateAdd(xBase, jStepX);
  Value *xjPtr =
      lookup_with_layout(WB, fpType, nullptr, x, one, xjOff, nullptr);
  Value *xjVal =
      WB.CreateAlignedLoad(fpType, asBlasElemPtr(WB, xjPtr, fpType), elemAlign);
  Value *sc1 = emitBlasComplexMul(WB, conjAlpha, xjVal, /*conjA=*/false,
                                  /*conjB=*/true);
  Value *sc1Arg = sc1;
  if (scSlot) {
    WB.CreateAlignedStore(sc1, scStorePtr, elemAlign);
    sc1Arg = scSlot;
  }
  Value *yOffPos = WB.CreateMul(shift, incyVal);
  Value *nMinusShift = WB.CreateSub(nVal, shift);
  Value *yNegCount = WB.CreateSub(nMinusShift, len);
  Value *yOffNeg = WB.CreateMul(yNegCount, yAbsInc);
  Value *yOff = WB.CreateSelect(yNeg, yOffNeg, yOffPos);
  Value *ySub = lookup_with_layout(WB, fpType, nullptr, dy, one, yOff, nullptr);
  Value *blasLen = abi.intArg(WB, len, tag + ".len");
  abi.call(WB, "axpy", 0, lead,
           {blasLen, sc1Arg, ySub, blasIncy, slicePtr, blasOne});

  // Off-diagonal second term: length len - 1, shifted past diagonal if
  // startsAtDiag.
  Value *offLen = WB.CreateSub(len, one, tag + ".olen");
  Value *zero = ConstantInt::get(intType, 0);
  Function *F = WB.GetInsertBlock()->getParent();
  LLVMContext &Ctx = F->getContext();
  BasicBlock *offBB = BasicBlock::Create(Ctx, tag + ".off", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, tag + ".done", F);
  WB.CreateCondBr(WB.CreateICmpSGT(offLen, zero), offBB, doneBB);

  WB.SetInsertPoint(offBB);
  Value *jStepY = WB.CreateMul(j, incyVal);
  Value *yjOff = WB.CreateAdd(yBase, jStepY);
  Value *yjPtr =
      lookup_with_layout(WB, fpType, nullptr, dy, one, yjOff, nullptr);
  Value *yjVal =
      WB.CreateAlignedLoad(fpType, asBlasElemPtr(WB, yjPtr, fpType), elemAlign);
  Value *sc2 = emitBlasComplexMul(WB, conjAlpha, yjVal, /*conjA=*/false,
                                  /*conjB=*/false);
  Value *sc2Arg = sc2;
  if (scSlot) {
    WB.CreateAlignedStore(sc2, scStorePtr, elemAlign);
    sc2Arg = scSlot;
  }
  Value *diagSkip = WB.CreateSelect(startsAtDiag, one, zero);
  Value *offShift = WB.CreateAdd(shift, diagSkip);
  Value *xOffPos = WB.CreateMul(offShift, incxVal);
  Value *nMinusOffShift = WB.CreateSub(nVal, offShift);
  Value *xNegCount = WB.CreateSub(nMinusOffShift, offLen);
  Value *xOffNeg = WB.CreateMul(xNegCount, xAbsInc);
  Value *xOff = WB.CreateSelect(xNeg, xOffNeg, xOffPos);
  Value *xSub = lookup_with_layout(WB, fpType, nullptr, x, one, xOff, nullptr);
  Value *dstOff =
      lookup_with_layout(WB, fpType, nullptr, slicePtr, one, diagSkip, nullptr);
  Value *blasOffLen = abi.intArg(WB, offLen, tag + ".olen");
  SmallVector<Value *, 7> caArgs;
  if (abi.cublas())
    caArgs.push_back(lead);
  caArgs.append({blasOffLen, sc2Arg, xSub, blasIncx, dstOff, blasOne});
  callConjAxpy(WB, abi.blas, abi.calledName, abi.blasFPType, abi.blasIntType,
               abi.vecType, caArgs, {});
  WB.CreateBr(doneBB);

  WB.SetInsertPoint(doneBB);
}

void callSymvRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 9 &&
         "SymvRevA expects [layout/handle,] uplo, n, alpha, x, incx, dy, "
         "incy, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_symv_rev_a", args, bundles, cond,
                            acc, /*mayAllocTmp=*/abi.onDevice());
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  if (abi.onDevice()) {
    Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
    Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
    BlasTmp oldDiag = abi.allocTmp(WB, nSz, "symv.old");
    BlasTmp xConj = abi.allocTmp(WB, nSz, "symv.xc");
    emitBlasSaveDiag(WB, abi, lead, n, dA, lddaVal, oldDiag.arg, "save");
    emitBlasConjVecCopy(WB, abi, lead, n, nVal, x, incx, incxVal, xConj.arg,
                        "xc");
    Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.a");
    Value *blasOne = abi.intArg(WB, one, "one");
    abi.call(WB, "syr2", 1, lead,
             {uplo, n, conjAlpha, xConj.arg, blasOne, dy, incy, dA, ldda});
    emitBlasRestoreSymDiag(WB, abi, lead, n, dA, lddaVal, oldDiag.arg, "rest");
    abi.freeTmp(WB, xConj);
    abi.freeTmp(WB, oldDiag);
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }

  Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
  Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
  BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
  WB.CreateCondBr(alphaZero, exit, nzBB);
  WB.SetInsertPoint(nzBB);

  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *conjAlpha = emitBlasConj(WB, alphaVal);
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *oneMinusN = WB.CreateSub(one, nVal);
  Value *xNeg = WB.CreateICmpSLT(incxVal, zero);
  Value *xAbsInc = WB.CreateSelect(xNeg, WB.CreateNeg(incxVal), incxVal);
  Value *xBack = WB.CreateMul(oneMinusN, incxVal);
  Value *xBase = WB.CreateSelect(xNeg, xBack, zero);
  Value *yNeg = WB.CreateICmpSLT(incyVal, zero);
  Value *yAbsInc = WB.CreateSelect(yNeg, WB.CreateNeg(incyVal), incyVal);
  Value *yBack = WB.CreateMul(oneMinusN, incyVal);
  Value *yBase = WB.CreateSelect(yNeg, yBack, zero);

  Value *scSlot = nullptr;
  Value *scStorePtr = nullptr;
  if (abi.blasFPType != fpType) {
    AllocaInst *AI = AllocaB.CreateAlloca(fpType, nullptr, "symv.sc");
    scSlot = castToBlasType(WB, AI, abi.blasFPType);
    scStorePtr = castToBlasType(WB, AI, getUnqual(fpType));
  }
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(fpType->getScalarType());

  BlasForLoop FL = beginBlasFor(WB, zero, nVal, 1, "symv.j");
  Value *j = FL.iv;
  Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
  Value *lenFrom = WB.CreateSub(nVal, j);
  Value *lenTo = WB.CreateAdd(j, one);
  Value *len = WB.CreateSelect(startsAtDiag, lenFrom, lenTo, "len");
  Value *slicePtr =
      lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, j);
  emitSymRank2SliceCPU(WB, abi, lead, nVal, startsAtDiag, conjAlpha, x, incx,
                       incxVal, xNeg, xAbsInc, xBase, dy, incy, incyVal, yNeg,
                       yAbsInc, yBase, slicePtr, j, shift, len, blasOne, scSlot,
                       scStorePtr, elemAlign, "s");
  endBlasFor(WB, FL);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callSpmvRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  if (abi.onDevice())
    llvm_unreachable("complex spmv is not supported on cuBLAS");
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 8 &&
         "SpmvRevA expects [layout,] uplo, n, alpha, x, incx, dy, incy, dap");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 9> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_spmv_rev_a", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dap = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
  Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
  BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
  WB.CreateCondBr(alphaZero, exit, nzBB);
  WB.SetInsertPoint(nzBB);

  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, /*cublas*/ false);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *conjAlpha = emitBlasConj(WB, alphaVal);
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *oneMinusN = WB.CreateSub(one, nVal);
  Value *xNeg = WB.CreateICmpSLT(incxVal, zero);
  Value *xAbsInc = WB.CreateSelect(xNeg, WB.CreateNeg(incxVal), incxVal);
  Value *xBack = WB.CreateMul(oneMinusN, incxVal);
  Value *xBase = WB.CreateSelect(xNeg, xBack, zero);
  Value *yNeg = WB.CreateICmpSLT(incyVal, zero);
  Value *yAbsInc = WB.CreateSelect(yNeg, WB.CreateNeg(incyVal), incyVal);
  Value *yBack = WB.CreateMul(oneMinusN, incyVal);
  Value *yBase = WB.CreateSelect(yNeg, yBack, zero);

  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *scSlot = nullptr;
  Value *scStorePtr = nullptr;
  if (abi.blasFPType != fpType) {
    AllocaInst *AI = AllocaB.CreateAlloca(fpType, nullptr, "spmv.sc");
    scSlot = castToBlasType(WB, AI, abi.blasFPType);
    scStorePtr = castToBlasType(WB, AI, getUnqual(fpType));
  }
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(fpType->getScalarType());

  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  BasicBlock *loopHdr = BasicBlock::Create(Ctx, "spmv.hdr", F);
  BasicBlock *loopBody = BasicBlock::Create(Ctx, "spmv.body", F);
  WB.CreateBr(loopHdr);

  WB.SetInsertPoint(loopHdr);
  PHINode *j = WB.CreatePHI(intType, 2, "j");
  PHINode *kOff = WB.CreatePHI(idxTy, 2, "k");
  j->addIncoming(zero, nzBB);
  kOff->addIncoming(ConstantInt::get(idxTy, 0), nzBB);
  WB.CreateCondBr(WB.CreateICmpSLT(j, nVal), loopBody, exit);

  WB.SetInsertPoint(loopBody);
  Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
  Value *lenFrom = WB.CreateSub(nVal, j);
  Value *lenTo = WB.CreateAdd(j, one);
  Value *len = WB.CreateSelect(startsAtDiag, lenFrom, lenTo, "len");
  Value *dapPtr = asBlasElemPtr(WB, dap, fpType);
  Value *sliceRaw = WB.CreateInBoundsGEP(fpType, dapPtr, kOff);
  Value *slicePtr = castToBlasType(WB, sliceRaw, abi.vecType);
  emitSymRank2SliceCPU(WB, abi, lead, nVal, startsAtDiag, conjAlpha, x, incx,
                       incxVal, xNeg, xAbsInc, xBase, dy, incy, incyVal, yNeg,
                       yAbsInc, yBase, slicePtr, j, shift, len, blasOne, scSlot,
                       scStorePtr, elemAlign, "p");
  Value *jNext = WB.CreateAdd(j, one);
  Value *lenExt = idxTy != intType ? WB.CreateSExt(len, idxTy) : len;
  Value *kNext = WB.CreateAdd(kOff, lenExt);
  BasicBlock *latchBB = WB.GetInsertBlock();
  j->addIncoming(jNext, latchBB);
  kOff->addIncoming(kNext, latchBB);
  WB.CreateBr(loopHdr);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callSymVecRevXImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                        Type *blasFPType, Type *blasIntType, Type *vecType,
                        ArrayRef<Value *> args,
                        ArrayRef<OperandBundleDef> bundles, bool isPacked,
                        Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  const unsigned expectedArgs = off + (isPacked ? 8 : 9);
  assert(args.size() == expectedArgs &&
         "SymVecRevX expects [layout/handle,] uplo, n, alpha, A[, lda], dy, "
         "incy, dx, incdx");
  (void)expectedArgs;
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly});
  if (!isPacked)
    acc.push_back(S);
  acc.append({BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(
      B, abi, isPacked ? "__enzyme_spmv_rev_x" : "__enzyme_symv_rev_x", args,
      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *mat = F->getArg(idx++);
  Value *lda = isPacked ? nullptr : F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dx = F->getArg(idx++);
  Value *incdx = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  BlasTmp tmp1 = abi.allocTmp(WB, nSz, "symx.t1");
  BlasTmp tmp2 = abi.allocTmp(WB, nSz, "symx.t2");
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");

  // tmp1 = conj(dy), tmp2 = alpha * A * tmp1, dx += conj(tmp2).
  emitBlasConjVecCopy(WB, abi, lead, n, nVal, dy, incy, incyVal, tmp1.arg,
                      "cdy");
  if (isPacked)
    abi.call(
        WB, "spmv", 1, lead,
        {uplo, n, alpha, mat, tmp1.arg, blasOne, fpZero, tmp2.arg, blasOne});
  else
    abi.call(WB, "symv", 1, lead,
             {uplo, n, alpha, mat, lda, tmp1.arg, blasOne, fpZero, tmp2.arg,
              blasOne});

  SmallVector<Value *, 7> caArgs;
  if (abi.cublas())
    caArgs.push_back(lead);
  caArgs.append({n, fpOne, tmp2.arg, blasOne, dx, incdx});
  callConjAxpy(WB, abi.blas, abi.calledName, abi.blasFPType, abi.blasIntType,
               abi.vecType, caArgs, {});
  abi.freeTmp(WB, tmp2);
  abi.freeTmp(WB, tmp1);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callHemvRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 9 &&
         "HemvRevA expects [layout/handle,] uplo, n, alpha, x, incx, dy, "
         "incy, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_hemv_rev_a", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  BlasTmp oldDiag = abi.allocTmp(WB, nSz, "hemv.old");
  emitBlasSaveDiag(WB, abi, lead, n, dA, lddaVal, oldDiag.arg, "save");
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
  abi.call(WB, "her2", 1, lead,
           {uplo, n, conjAlpha, dy, incy, x, incx, dA, ldda});
  emitBlasRestoreHermDiag(WB, abi, lead, n, dA, lddaVal, oldDiag.arg, "rest");
  abi.freeTmp(WB, oldDiag);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callHpmvRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 8 &&
         "HpmvRevA expects [layout/handle,] uplo, n, alpha, x, incx, dy, incy, "
         "dap");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 9> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_hpmv_rev_a", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  Type *eltTy = fpType->getScalarType();
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dap = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }
  BasicBlock *preLoopBB = WB.GetInsertBlock();

  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  BlasTmp oldDiag = abi.allocTmp(WB, nSz, "hpmv.old");

  IntegerType *idxTy =
      intType->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : intType;
  Value *nExt = idxTy != intType ? WB.CreateSExt(nVal, idxTy) : nVal;
  Value *idxZero = ConstantInt::get(idxTy, 0);
  Value *idxOne = ConstantInt::get(idxTy, 1);
  Value *idxTwo = ConstantInt::get(idxTy, 2);
  Value *dapPtr = asBlasElemPtr(WB, dap, fpType);
  Value *oldPtr = asBlasElemPtr(WB, oldDiag.arg, fpType);
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(eltTy);
  Value *blasOne = abi.onDevice()
                       ? abi.intArg(WB, ConstantInt::get(intType, 1), "one")
                       : nullptr;

  // Save packed diagonal entries.
  BasicBlock *svHdr = BasicBlock::Create(Ctx, "sv.hdr", F);
  BasicBlock *svBody = BasicBlock::Create(Ctx, "sv.body", F);
  BasicBlock *svDone = BasicBlock::Create(Ctx, "sv.done", F);
  WB.CreateBr(svHdr);
  WB.SetInsertPoint(svHdr);
  PHINode *si = WB.CreatePHI(idxTy, 2, "si");
  PHINode *sk = WB.CreatePHI(idxTy, 2, "sk");
  si->addIncoming(idxZero, preLoopBB);
  sk->addIncoming(idxZero, preLoopBB);
  WB.CreateCondBr(WB.CreateICmpSLT(si, nExt), svBody, svDone);
  WB.SetInsertPoint(svBody);
  Value *svSrc = WB.CreateInBoundsGEP(fpType, dapPtr, sk);
  Value *svDst = WB.CreateInBoundsGEP(fpType, oldPtr, si);
  if (abi.onDevice()) {
    Value *srcArg = castToBlasType(WB, svSrc, abi.vecType);
    Value *dstArg = castToBlasType(WB, svDst, abi.vecType);
    abi.call(WB, "copy", 0, lead, {blasOne, srcArg, blasOne, dstArg, blasOne});
  } else {
    Value *svVal = WB.CreateAlignedLoad(fpType, svSrc, elemAlign);
    WB.CreateAlignedStore(svVal, svDst, elemAlign);
  }
  Value *svStepSub = WB.CreateSub(nExt, si);
  Value *svStepAdd = WB.CreateAdd(si, idxTwo);
  Value *svStep = WB.CreateSelect(startsAtDiag, svStepSub, svStepAdd);
  si->addIncoming(WB.CreateAdd(si, idxOne), svBody);
  sk->addIncoming(WB.CreateAdd(sk, svStep), svBody);
  WB.CreateBr(svHdr);

  WB.SetInsertPoint(svDone);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
  abi.call(WB, "hpr2", 1, lead, {uplo, n, conjAlpha, dy, incy, x, incx, dap});

  // Restore packed diagonal: Complex(0.5*(old.re + new.re), old.im).
  const BlasHelperABI real = abi.realABI(Ctx);
  Value *rOne = abi.onDevice() ? real.fpArg(WB, 1.0, "r1") : nullptr;
  Value *rHalf = abi.onDevice() ? real.fpArg(WB, 0.5, "rhalf") : nullptr;
  Value *halfS = ConstantFP::get(eltTy, 0.5);
  BasicBlock *rsHdr = BasicBlock::Create(Ctx, "rs.hdr", F);
  BasicBlock *rsBody = BasicBlock::Create(Ctx, "rs.body", F);
  BasicBlock *rsDone = BasicBlock::Create(Ctx, "rs.done", F);
  WB.CreateBr(rsHdr);
  WB.SetInsertPoint(rsHdr);
  PHINode *ri = WB.CreatePHI(idxTy, 2, "ri");
  PHINode *rk = WB.CreatePHI(idxTy, 2, "rk");
  ri->addIncoming(idxZero, svDone);
  rk->addIncoming(idxZero, svDone);
  WB.CreateCondBr(WB.CreateICmpSLT(ri, nExt), rsBody, rsDone);
  WB.SetInsertPoint(rsBody);
  Value *dst = WB.CreateInBoundsGEP(fpType, dapPtr, rk);
  Value *oldElem = WB.CreateInBoundsGEP(fpType, oldPtr, ri);
  if (abi.onDevice()) {
    Value *dstReal = castToBlasType(WB, dst, real.vecType);
    Value *oldReal = castToBlasType(WB, oldElem, real.vecType);
    Value *dstImGep =
        WB.CreateConstGEP1_64(eltTy, asBlasElemPtr(WB, dst, eltTy), 1);
    Value *oldImGep =
        WB.CreateConstGEP1_64(eltTy, asBlasElemPtr(WB, oldElem, eltTy), 1);
    Value *dstIm = castToBlasType(WB, dstImGep, real.vecType);
    Value *oldIm = castToBlasType(WB, oldImGep, real.vecType);
    real.call(WB, "axpy", 0, lead,
              {blasOne, rOne, oldReal, blasOne, dstReal, blasOne});
    real.call(WB, "scal", 0, lead, {blasOne, rHalf, dstReal, blasOne});
    real.call(WB, "copy", 0, lead, {blasOne, oldIm, blasOne, dstIm, blasOne});
  } else {
    Value *oldV = WB.CreateAlignedLoad(fpType, oldElem, elemAlign);
    Value *newV = WB.CreateAlignedLoad(fpType, dst, elemAlign);
    Value *oldRe = WB.CreateExtractElement(oldV, uint64_t(0));
    Value *oldIm = WB.CreateExtractElement(oldV, uint64_t(1));
    Value *newRe = WB.CreateExtractElement(newV, uint64_t(0));
    Value *resRe = WB.CreateFMul(WB.CreateFAdd(oldRe, newRe), halfS);
    Value *res =
        WB.CreateInsertElement(UndefValue::get(fpType), resRe, uint64_t(0));
    res = WB.CreateInsertElement(res, oldIm, uint64_t(1));
    WB.CreateAlignedStore(res, dst, elemAlign);
  }
  Value *rsStepSub = WB.CreateSub(nExt, ri);
  Value *rsStepAdd = WB.CreateAdd(ri, idxTwo);
  Value *rsStep = WB.CreateSelect(startsAtDiag, rsStepSub, rsStepAdd);
  ri->addIncoming(WB.CreateAdd(ri, idxOne), rsBody);
  rk->addIncoming(WB.CreateAdd(rk, rsStep), rsBody);
  WB.CreateBr(rsHdr);

  WB.SetInsertPoint(rsDone);
  abi.freeTmp(WB, oldDiag);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callHerRevX(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                 Type *blasFPType, Type *blasIntType, Type *vecType,
                 ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                 Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 9 &&
         "HerRevX expects [layout/handle,] uplo, n, alpha, dA, ldda, v, incv, "
         "dx, incdx");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadWrite, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_her_rev_x", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);
  Value *v = F->getArg(idx++);
  Value *incv = F->getArg(idx++);
  Value *dx = F->getArg(idx++);
  Value *incdx = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  emitBlasScaleRealDiag(WB, abi, lead, n, dA, lddaVal, 2.0, "d2");
  abi.call(WB, "hemv", 1, lead,
           {uplo, n, alpha, dA, ldda, v, incv, fpOne, dx, incdx});
  emitBlasScaleRealDiag(WB, abi, lead, n, dA, lddaVal, 0.5, "d05");
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

Value *callHerRevAlphaImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                           Type *blasFPType, Type *blasIntType, Type *vecType,
                           ArrayRef<Value *> args,
                           ArrayRef<OperandBundleDef> bundles, bool isHer2,
                           Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  const unsigned expectedArgs = off + (isHer2 ? 8 : 6);
  assert(args.size() == expectedArgs &&
         "HerRevAlpha expects [layout/handle,] uplo, n, dA, ldda, x, incx[, y, "
         "incy]");
  (void)expectedArgs;
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 9> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, BlasArgAccess::ReadWrite, S, BlasArgAccess::ReadOnly, S});
  if (isHer2)
    acc.append({BlasArgAccess::ReadOnly, S});
  Type *retTy = isHer2 ? abi.fpType : abi.fpType->getScalarType();
  auto [F, res] = getOrInsertBlasValueHelper(
      B, abi, isHer2 ? "__enzyme_her2_rev_alpha" : "__enzyme_her_rev_alpha",
      retTy, args, bundles, cond, acc, /*readOnly=*/false,
      /*mayAllocTmp=*/true);
  if (!F)
    return res;

  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *y = isHer2 ? F->getArg(idx++) : nullptr;
  Value *incy = isHer2 ? F->getArg(idx++) : nullptr;

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *zeroBB = BasicBlock::Create(Ctx, "zero", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), zeroBB, work);

  IRBuilder<> ZB(zeroBB);
  ZB.CreateRet(Constant::getNullValue(retTy));

  IRBuilder<> WB(work);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  BlasTmp tmp = abi.allocTmp(WB, nSz, "hera.tmp");
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *hemvAlpha = abi.fpArg(WB, isHer2 ? 1.0 : 0.5, "fp.a");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");

  emitBlasScaleRealDiag(WB, abi, lead, n, dA, lddaVal, 2.0, "d2");
  abi.call(WB, "hemv", 1, lead,
           {uplo, n, hemvAlpha, dA, ldda, x, incx, fpZero, tmp.arg, blasOne});
  emitBlasScaleRealDiag(WB, abi, lead, n, dA, lddaVal, 0.5, "d05");

  SmallVector<Value *, 6> dotArgs;
  if (abi.cublas())
    dotArgs.push_back(lead);
  Value *dotVal = nullptr;
  if (isHer2) {
    dotArgs.append({n, tmp.arg, blasOne, y, incy});
    dotVal = callDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                      abi.blasIntType, abi.vecType, dotArgs, {},
                      /*isConj=*/true);
  } else {
    dotArgs.append({n, x, incx, tmp.arg, blasOne});
    dotVal = callRealDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                          abi.blasIntType, abi.vecType, dotArgs, {});
  }
  abi.freeTmp(WB, tmp);
  WB.CreateRet(dotVal);
  verifyBlasHelper(F);
  return res;
}

void callSymHermMatRevAImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                            Type *blasFPType, Type *blasIntType, Type *vecType,
                            ArrayRef<Value *> args,
                            ArrayRef<OperandBundleDef> bundles, bool isHerm,
                            Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "SymHermMatRevA expects [layout/handle,] side, uplo, m, n, alpha, B, "
         "ldb, dC, lddc, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(
      B, abi, isHerm ? "__enzyme_hemm_rev_a" : "__enzyme_symm_rev_a", args,
      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *side = F->getArg(idx++);
  Value *uplo = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *Bmat = F->getArg(idx++);
  Value *ldb = F->getArg(idx++);
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *left = is_left(WB, side, byRef, cublas);
  Value *kArg = WB.CreateSelect(left, m, n, "k");
  Value *pArg = WB.CreateSelect(left, n, m, "p");
  Value *kVal = WB.CreateSelect(left, mVal, nVal, "k.val");
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);

  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *kSz = WB.CreateZExtOrTrunc(kVal, sizeTy);
  BlasTmp oldDiag = abi.allocTmp(WB, kSz, isHerm ? "hemm.old" : "symm.old");
  emitBlasSaveDiag(WB, abi, lead, kArg, dA, lddaVal, oldDiag.arg, "save");

  Type *flagTy = uplo->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opAlt = abi.transCharArg(WB, flagTy, isHerm ? 'C' : 'T');
  Value *trans = WB.CreateSelect(left, opN, opAlt, "trans");
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");

  if (isHerm) {
    // Left:  conj(alpha)*dC*B^H + alpha*B*dC^H -> her2k('N', conj(alpha), dC,
    // B) Right: alpha*dC^H*B + conj(alpha)*B^H*dC -> her2k('C', alpha, dC, B)
    Value *effAlpha = WB.CreateSelect(left, conjAlpha, alpha, "eff.alpha");
    Value *rOne = abi.realFpArg(WB, 1.0, "r.one");
    abi.call(WB, "her2k", 2, lead,
             {uplo, trans, kArg, pArg, effAlpha, dC, lddc, Bmat, ldb, rOne, dA,
              ldda});
    emitBlasRestoreHermDiag(WB, abi, lead, kArg, dA, lddaVal, oldDiag.arg,
                            "rest");
  } else {
    Value *ldbVal = load_if_ref(WB, intType, ldb, byRef);
    Value *mSz = WB.CreateZExtOrTrunc(mVal, sizeTy);
    Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
    BlasTmp conjB = abi.allocTmp(WB, WB.CreateMul(mSz, nSz), "symm.cb");
    Value *ldConjBVal = emitBlasConjMatCopy(WB, abi, lead, layout, mVal, nVal,
                                            Bmat, ldbVal, conjB.arg, "cb");
    Value *ldConjB = abi.intArg(WB, ldConjBVal, "cb.ld");
    Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
    abi.call(WB, "syr2k", 2, lead,
             {uplo, trans, kArg, pArg, conjAlpha, dC, lddc, conjB.arg, ldConjB,
              fpOne, dA, ldda});
    emitBlasRestoreSymDiag(WB, abi, lead, kArg, dA, lddaVal, oldDiag.arg,
                           "rest");
    abi.freeTmp(WB, conjB);
  }
  abi.freeTmp(WB, oldDiag);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callSymmRevB(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "SymmRevB expects [layout/handle,] side, uplo, m, n, alpha, A, lda, "
         "dC, lddc, dB, lddb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_symm_rev_b", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *side = F->getArg(idx++);
  Value *uplo = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Value *lddcVal = load_if_ref(WB, intType, lddc, byRef);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *mSz = WB.CreateZExtOrTrunc(mVal, sizeTy);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  BlasTmp conjDC = abi.allocTmp(WB, WB.CreateMul(mSz, nSz), "symmb.cdc");
  Value *ldConjDCVal = emitBlasConjMatCopy(WB, abi, lead, layout, mVal, nVal,
                                           dC, lddcVal, conjDC.arg, "cdc");
  Value *ldConjDC = abi.intArg(WB, ldConjDCVal, "cdc.ld");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal, "pre");
  abi.call(
      WB, "symm", 2, lead,
      {side, uplo, m, n, alpha, A, lda, conjDC.arg, ldConjDC, fpOne, dB, lddb});
  emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal,
                         "post");
  abi.freeTmp(WB, conjDC);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callHermRankKRevImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                          Type *blasFPType, Type *blasIntType, Type *vecType,
                          ArrayRef<Value *> args,
                          ArrayRef<OperandBundleDef> bundles,
                          StringRef helperName, unsigned alphaConjMode,
                          Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "HermRankKRev expects [layout/handle,] uplo, trans, n, k, alpha, X, "
         "ldx, dC, lddc, dY, lddy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, helperName, args, bundles, cond,
                                      acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *k = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *X = F->getArg(idx++);
  Value *ldx = F->getArg(idx++);
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);
  Value *dY = F->getArg(idx++);
  Value *lddy = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *kVal = load_if_ref(EB, intType, k, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *kEmpty = EB.CreateICmpSLE(kVal, zero);
  Value *empty = EB.CreateOr(nEmpty, kEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Value *normal = is_normal(WB, trans, byRef, cublas);
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *side = WB.CreateSelect(normal, sideL, sideR, "side");
  Value *hemmM = WB.CreateSelect(normal, n, k, "hemm.m");
  Value *hemmN = WB.CreateSelect(normal, k, n, "hemm.n");
  Value *effAlpha = alpha;
  if (alphaConjMode != 0) {
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    Value *conjAlpha =
        emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
    effAlpha = alphaConjMode == 1
                   ? WB.CreateSelect(normal, conjAlpha, alpha, "eff.alpha")
                   : WB.CreateSelect(normal, alpha, conjAlpha, "eff.alpha");
  }
  Value *lddcVal = load_if_ref(WB, intType, lddc, byRef);
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");

  emitBlasScaleRealDiag(WB, abi, lead, n, dC, lddcVal, 2.0, "d2");
  abi.call(
      WB, "hemm", 2, lead,
      {side, uplo, hemmM, hemmN, effAlpha, dC, lddc, X, ldx, fpOne, dY, lddy});
  emitBlasScaleRealDiag(WB, abi, lead, n, dC, lddcVal, 0.5, "d05");

  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

Value *callTriInnerProdImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                            Type *blasFPType, Type *blasIntType, Type *vecType,
                            ArrayRef<Value *> args,
                            ArrayRef<OperandBundleDef> bundles, bool hermDiag,
                            Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 5 &&
         "TriInnerProd expects [layout/handle,] uplo, n, A, lda, B");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 6> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly});
  Type *retTy = hermDiag ? abi.fpType->getScalarType() : abi.fpType;
  auto [F, res] = getOrInsertBlasValueHelper(
      B, abi,
      hermDiag ? "__enzyme_herm_tri_inner_prod" : "__enzyme_tri_inner_prod",
      retTy, args, bundles, cond, acc, /*readOnly=*/true,
      /*mayAllocTmp=*/false);
  if (!F)
    return res;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool isComplex = isa<FixedVectorType>(fpType);
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *matA = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *matB = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *zeroBB = BasicBlock::Create(Ctx, "zero", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), zeroBB, work);

  IRBuilder<> ZB(zeroBB);
  ZB.CreateRet(Constant::getNullValue(retTy));

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
  Value *blasOne = abi.intArg(WB, one, "one");
  AllocaInst *accSlot = WB.CreateAlloca(retTy, nullptr, "tip.acc");
  if (hermDiag) {
    // Diagonal contribution: sum Re(A_ii) * Re(B_ii) via real dot with
    // doubled diagonal strides (leaves Im(diag) untouched on CPU and GPU).
    const BlasHelperABI real = abi.realABI(Ctx);
    Value *incA = WB.CreateAdd(ldaVal, one);
    Value *incB = WB.CreateAdd(nVal, one);
    Value *incA2 = WB.CreateShl(incA, one, "dinca2");
    Value *incB2 = WB.CreateShl(incB, one, "dincb2");
    Value *blasIncA2 = abi.intArg(WB, incA2, "dinca2");
    Value *blasIncB2 = abi.intArg(WB, incB2, "dincb2");
    Value *diagSum = emitRealDotCall(WB, real, lead, n, matB, blasIncB2, matA,
                                     blasIncA2, "tip.diag");
    WB.CreateStore(diagSum, accSlot);
  } else {
    WB.CreateStore(Constant::getNullValue(retTy), accSlot);
  }

  BlasForLoop FL = beginBlasFor(WB, zero, nVal, 1, "tip.t");
  Value *t = FL.iv;
  Value *shift = WB.CreateSelect(startsAtDiag, t, zero);
  Value *lenFrom = WB.CreateSub(nVal, t);
  Value *lenTo = WB.CreateAdd(t, one);
  Value *len = WB.CreateSelect(startsAtDiag, lenFrom, lenTo);
  Value *useShift = shift;
  Value *useLen = len;
  if (hermDiag) {
    Value *skip = WB.CreateSelect(startsAtDiag, one, zero);
    useShift = WB.CreateAdd(shift, skip);
    useLen = WB.CreateSub(len, one);
  }
  BasicBlock *doDotBB = BasicBlock::Create(Ctx, "tip.dot", F);
  BasicBlock *nextBB = BasicBlock::Create(Ctx, "tip.next", F);
  WB.CreateCondBr(WB.CreateICmpSGT(useLen, zero), doDotBB, nextBB);

  WB.SetInsertPoint(doDotBB);
  Value *blasLen = abi.intArg(WB, useLen, "len");
  Value *aSub =
      lookup_with_layout(WB, fpType, nullptr, matA, ldaVal, useShift, t);
  Value *bSub =
      lookup_with_layout(WB, fpType, nullptr, matB, nVal, useShift, t);
  Value *part = nullptr;
  if (isComplex) {
    SmallVector<Value *, 6> dotArgs;
    if (abi.cublas())
      dotArgs.push_back(lead);
    dotArgs.append({blasLen, bSub, blasOne, aSub, blasOne});
    if (hermDiag)
      part = callRealDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                          abi.blasIntType, abi.vecType, dotArgs, {});
    else
      part = callDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                      abi.blasIntType, abi.vecType, dotArgs, {},
                      /*isConj=*/true);
  } else {
    part = emitRealDotCall(WB, abi, lead, blasLen, bSub, blasOne, aSub, blasOne,
                           "tip");
  }
  Value *cur = WB.CreateLoad(retTy, accSlot);
  WB.CreateStore(WB.CreateFAdd(cur, part), accSlot);
  WB.CreateBr(nextBB);

  WB.SetInsertPoint(nextBB);
  endBlasFor(WB, FL);
  WB.CreateRet(WB.CreateLoad(retTy, accSlot));
  verifyBlasHelper(F);
  return res;
}

Value *callRankKRevAlphaImpl(IRBuilder<> &B, BlasInfo blas,
                             StringRef calledName, Type *blasFPType,
                             Type *blasIntType, Type *vecType,
                             ArrayRef<Value *> args,
                             ArrayRef<OperandBundleDef> bundles,
                             StringRef helperName, bool isHerm, bool isRank2K,
                             Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  const unsigned expectedArgs = off + (isRank2K ? 10 : 8);
  assert(args.size() == expectedArgs &&
         "RankKRevAlpha expects [layout/handle,] uplo, trans, n, k, A, lda[, "
         "B, ldb], dC, lddc");
  (void)expectedArgs;
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 11> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, BlasArgAccess::ReadOnly, S});
  if (isRank2K)
    acc.append({BlasArgAccess::ReadOnly, S});
  acc.append({BlasArgAccess::ReadWrite, S});
  const bool realRet = isHerm && !isRank2K;
  Type *retTy = realRet ? abi.fpType->getScalarType() : abi.fpType;
  auto [F, res] = getOrInsertBlasValueHelper(B, abi, helperName, retTy, args,
                                             bundles, cond, acc,
                                             /*readOnly=*/false,
                                             /*mayAllocTmp=*/true);
  if (!F)
    return res;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool isComplex = isa<FixedVectorType>(fpType);
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *k = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *Bmat = isRank2K ? F->getArg(idx++) : A;
  Value *ldb = isRank2K ? F->getArg(idx++) : lda;
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *zeroBB = BasicBlock::Create(Ctx, "zero", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *kVal = load_if_ref(EB, intType, k, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *kEmpty = EB.CreateICmpSLE(kVal, zero);
  Value *empty = EB.CreateOr(nEmpty, kEmpty);
  EB.CreateCondBr(empty, zeroBB, work);

  IRBuilder<> ZB(zeroBB);
  ZB.CreateRet(Constant::getNullValue(retTy));

  IRBuilder<> WB(work);
  Value *normal = is_normal(WB, trans, byRef, cublas);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *side = WB.CreateSelect(normal, sideL, sideR, "side");
  Value *matMArg = WB.CreateSelect(normal, n, k, "mat.m");
  Value *matNArg = WB.CreateSelect(normal, k, n, "mat.n");
  Value *matMVal = WB.CreateSelect(normal, nVal, kVal, "mat.m.val");
  Value *matNVal = WB.CreateSelect(normal, kVal, nVal, "mat.n.val");
  Value *innerVal = WB.CreateSelect(rowMajor, matNVal, matMVal, "inner");
  Value *outerVal = WB.CreateSelect(rowMajor, matMVal, matNVal, "outer");
  Value *ldW = abi.intArg(WB, innerVal, "ldw");
  Value *lddcVal = load_if_ref(WB, intType, lddc, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  Value *kSz = WB.CreateZExtOrTrunc(kVal, sizeTy);
  Value *nkSz = WB.CreateMul(nSz, kSz);
  BlasTmp W = abi.allocTmp(WB, nkSz, "rka.w");
  Value *scaleArg = abi.fpArg(WB, isRank2K ? 1.0 : 0.5, "fp.sc");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");

  // Compute W = scale * D * rhs (left) or scale * rhs * D (right) where D has
  // doubled diagonal:
  //   - syrk/syr2k: rhs = conj(B) (or B if real), inner prod <A, W>
  //   - herk:       rhs = A, inner prod Re(<A, W>)
  //   - her2k:      rhs = A, inner prod <W, B> ('N') or conj(<W, B>) ('C')
  Value *rhsMat = isHerm ? A : Bmat;
  Value *rhsLd = isHerm ? lda : ldb;
  BlasTmp conjRhs;
  const bool needConjRhs = !isHerm && isComplex;
  if (needConjRhs) {
    conjRhs = abi.allocTmp(WB, nkSz, "rka.crhs");
    Value *rhsLdVal = load_if_ref(WB, intType, rhsLd, byRef);
    Value *crLdVal =
        emitBlasConjMatCopy(WB, abi, lead, layout, matMVal, matNVal, rhsMat,
                            rhsLdVal, conjRhs.arg, "cr");
    rhsLd = abi.intArg(WB, crLdVal, "cr.ld");
    rhsMat = conjRhs.arg;
  }

  if (isHerm) {
    emitBlasScaleRealDiag(WB, abi, lead, n, dC, lddcVal, 2.0, "d2");
    abi.call(WB, "hemm", 2, lead,
             {side, uplo, matMArg, matNArg, scaleArg, dC, lddc, rhsMat, rhsLd,
              fpZero, W.arg, ldW});
    emitBlasScaleRealDiag(WB, abi, lead, n, dC, lddcVal, 0.5, "d05");
  } else {
    Value *diagInc = WB.CreateAdd(lddcVal, one, "diag.inc");
    Value *blasDiagInc = abi.intArg(WB, diagInc, "diag.inc");
    Value *fpTwo = abi.fpArg(WB, 2.0, "fp.two");
    Value *fpHalf = abi.fpArg(WB, 0.5, "fp.half");
    abi.call(WB, "scal", 0, lead, {n, fpTwo, dC, blasDiagInc});
    abi.call(WB, "symm", 2, lead,
             {side, uplo, matMArg, matNArg, scaleArg, dC, lddc, rhsMat, rhsLd,
              fpZero, W.arg, ldW});
    abi.call(WB, "scal", 0, lead, {n, fpHalf, dC, blasDiagInc});
  }
  if (needConjRhs)
    abi.freeTmp(WB, conjRhs);

  // Pair W (contiguous, ld = innerVal) with partner matrix (A for syrk/syr2k/
  // herk; B for her2k).
  Value *partnerMat = (isHerm && isRank2K) ? Bmat : A;
  Value *partnerLd = (isHerm && isRank2K) ? ldb : lda;
  Value *partnerLdVal = load_if_ref(WB, intType, partnerLd, byRef);

  // Compute Frobenius inner product over outerVal slices of length innerVal:
  //   - syrk/syr2k/herk: sum conj(partner) * W   (first=partner, second=W)
  //   - her2k:           sum conj(W) * partner   (first=W, second=partner),
  //                      conjugated when trans == 'C'.
  const bool wFirst = isHerm && isRank2K;
  Value *blasInner = abi.intArg(WB, innerVal, "inner");
  Value *blasOne = abi.intArg(WB, one, "one");
  AllocaInst *accSlot = WB.CreateAlloca(retTy, nullptr, "rka.acc");
  WB.CreateStore(Constant::getNullValue(retTy), accSlot);

  BlasForLoop FL = beginBlasFor(WB, zero, outerVal, 1, "rka.j");
  Value *j = FL.iv;
  Value *pSlice = lookup_with_layout(WB, fpType, nullptr, partnerMat,
                                     partnerLdVal, zero, j);
  Value *wSlice =
      lookup_with_layout(WB, fpType, nullptr, W.arg, innerVal, zero, j);
  Value *first = wFirst ? wSlice : pSlice;
  Value *second = wFirst ? pSlice : wSlice;
  Value *part = nullptr;
  if (isComplex) {
    SmallVector<Value *, 6> dotArgs;
    if (abi.cublas())
      dotArgs.push_back(lead);
    dotArgs.append({blasInner, first, blasOne, second, blasOne});
    if (realRet)
      part = callRealDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                          abi.blasIntType, abi.vecType, dotArgs, {});
    else
      part = callDotC(WB, abi.blas, abi.calledName, abi.blasFPType,
                      abi.blasIntType, abi.vecType, dotArgs, {},
                      /*isConj=*/true);
  } else {
    part = emitRealDotCall(WB, abi, lead, blasInner, first, blasOne, second,
                           blasOne, "rka");
  }
  Value *cur = WB.CreateLoad(retTy, accSlot);
  WB.CreateStore(WB.CreateFAdd(cur, part), accSlot);
  endBlasFor(WB, FL);

  Value *total = WB.CreateLoad(retTy, accSlot);
  if (isHerm && isRank2K) {
    Value *conjTotal = emitBlasConj(WB, total);
    total = WB.CreateSelect(normal, total, conjTotal, "rka.res");
  }
  abi.freeTmp(WB, W);
  WB.CreateRet(total);
  verifyBlasHelper(F);
  return res;
}

void callConjGemv(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 10 &&
         "ConjGemv expects [layout/handle,] trans, m, n, alpha, A, lda, x, "
         "incx, y, incy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly,
              S, BlasArgAccess::ReadWriteMayAlias, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_conj_gemv", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *trans = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *y = F->getArg(idx++);
  Value *incy = F->getArg(idx++);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.byRefFloat());
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, alphaVal, 0.0), exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }
  Value *normal = is_normal(WB, trans, byRef, cublas);
  Value *conjT = is_conj_trans(WB, trans, byRef, cublas);
  Value *lenX = WB.CreateSelect(normal, nVal, mVal, "len.x");
  Value *blasLenX = abi.intArg(WB, lenX, "len.x");
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  BlasTmp tmp = abi.allocTmp(WB, WB.CreateZExtOrTrunc(lenX, sizeTy), "conj.x");
  emitBlasConjVecCopy(WB, abi, lead, blasLenX, lenX, x, incx, incxVal, tmp.arg,
                      "cx");
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Type *flagTy = byRef ? static_cast<Type *>(getInt8PtrTy(Ctx))
                       : static_cast<Type *>(Type::getInt32Ty(Ctx));
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opT = abi.transCharArg(WB, flagTy, 'T');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *gemvTrans =
      WB.CreateSelect(normal, opN, WB.CreateSelect(conjT, opC, opT));
  abi.call(WB, "gemv", 1, lead,
           {gemvTrans, m, n, alpha, A, lda, tmp.arg, blasOne, fpOne, y, incy});
  abi.freeTmp(WB, tmp);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callGemvRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 10 &&
         "GemvRevA expects [layout/handle,] transa, m, n, alpha, x, incx, dy, "
         "incy, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly,
              S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_gemv_rev_a", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *transa = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *x = F->getArg(idx++);
  Value *incx = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.byRefFloat());
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, alphaVal, 0.0), exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }
  Value *normal = is_normal(WB, transa, byRef, cublas);
  Value *conjT = is_conj_trans(WB, transa, byRef, cublas);
  BasicBlock *normBB = BasicBlock::Create(Ctx, "trans.n", F);
  BasicBlock *notNormBB = BasicBlock::Create(Ctx, "trans.notn", F);
  BasicBlock *conjBB = BasicBlock::Create(Ctx, "trans.c", F);
  BasicBlock *transBB = BasicBlock::Create(Ctx, "trans.t", F);
  WB.CreateCondBr(normal, normBB, notNormBB);

  // 'N': dA += conj(alpha) * dy * x^H -> gerc(m, n, conj(alpha), dy, x, dA)
  WB.SetInsertPoint(normBB);
  Value *conjAlphaN =
      emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha.n");
  abi.call(WB, "gerc", 0, lead, {m, n, conjAlphaN, dy, incy, x, incx, dA, ldda},
           /*defaultRetTy=*/nullptr, /*passLayout=*/true);
  WB.CreateBr(exit);

  WB.SetInsertPoint(notNormBB);
  WB.CreateCondBr(conjT, conjBB, transBB);

  // 'C': dA += alpha * x * dy^H -> gerc(m, n, alpha, x, dy, dA)
  WB.SetInsertPoint(conjBB);
  abi.call(WB, "gerc", 0, lead, {m, n, alpha, x, incx, dy, incy, dA, ldda},
           /*defaultRetTy=*/nullptr, /*passLayout=*/true);
  WB.CreateBr(exit);

  // 'T': dA += conj(alpha) * conj(x) * dy^T -> geru(m, n, conj(alpha), conj(x),
  // dy, dA), touching dA only once with O(m) temp.
  WB.SetInsertPoint(transBB);
  Value *conjAlphaT =
      emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha.t");
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  BlasTmp xConj =
      abi.allocTmp(WB, WB.CreateZExtOrTrunc(mVal, sizeTy), "conj.x");
  emitBlasConjVecCopy(WB, abi, lead, m, mVal, x, incx, incxVal, xConj.arg,
                      "cx");
  Value *blasOne = abi.intArg(WB, one, "one");
  abi.call(WB, "geru", 0, lead,
           {m, n, conjAlphaT, xConj.arg, blasOne, dy, incy, dA, ldda},
           /*defaultRetTy=*/nullptr, /*passLayout=*/true);
  abi.freeTmp(WB, xConj);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callGemvRevX(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 10 &&
         "GemvRevX expects [layout/handle,] transa, m, n, alpha, A, lda, dy, "
         "incy, dx, incx");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly,
              S, BlasArgAccess::ReadWriteMayAlias, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_gemv_rev_x", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *transa = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dy = F->getArg(idx++);
  Value *incy = F->getArg(idx++);
  Value *dx = F->getArg(idx++);
  Value *incx = F->getArg(idx++);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.byRefFloat());
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, alphaVal, 0.0), exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }
  Type *flagTy = transa->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
  Value *normal = is_normal(WB, transa, byRef, cublas);
  Value *conjT = is_conj_trans(WB, transa, byRef, cublas);
  Value *isDirect = WB.CreateOr(normal, conjT);
  BasicBlock *directBB = BasicBlock::Create(Ctx, "trans.nc", F);
  BasicBlock *transBB = BasicBlock::Create(Ctx, "trans.t", F);
  WB.CreateCondBr(isDirect, directBB, transBB);

  // 'N': dx += conj(alpha) * A^H * dy; 'C': dx += conj(alpha) * A * dy.
  WB.SetInsertPoint(directBB);
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
  Value *gemvOp = WB.CreateSelect(normal, opC, opN, "gemv.op");
  abi.call(WB, "gemv", 1, lead,
           {gemvOp, m, n, conjAlpha, A, lda, dy, incy, fpOne, dx, incx});
  WB.CreateBr(exit);

  // 'T': dx += conj(alpha) * conj(A) * dy = conj(alpha * A * conj(dy)).
  // Uses O(m + n) vector temps instead of allocating O(m * n) conj(A).
  WB.SetInsertPoint(transBB);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  BlasTmp dyConj =
      abi.allocTmp(WB, WB.CreateZExtOrTrunc(nVal, sizeTy), "conj.dy");
  BlasTmp tmpX = abi.allocTmp(WB, WB.CreateZExtOrTrunc(mVal, sizeTy), "tmp.x");
  emitBlasConjVecCopy(WB, abi, lead, n, nVal, dy, incy, incyVal, dyConj.arg,
                      "cdy");
  Value *blasOne = abi.intArg(WB, one, "one");
  abi.call(WB, "gemv", 1, lead,
           {opN, m, n, alpha, A, lda, dyConj.arg, blasOne, fpZero, tmpX.arg,
            blasOne});
  SmallVector<Value *, 7> caArgs;
  if (cublas)
    caArgs.push_back(lead);
  caArgs.append({m, fpOne, tmpX.arg, blasOne, dx, incx});
  callConjAxpy(WB, blas, calledName, blasFPType, blasIntType, vecType, caArgs,
               {});
  abi.freeTmp(WB, tmpX);
  abi.freeTmp(WB, dyConj);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callGemmRevImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                     Type *blasFPType, Type *blasIntType, Type *vecType,
                     ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                     bool isArgA, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 12 &&
         "GemmRev expects [layout/handle,] transa, transb, m, n, k, alpha, "
         "other, ldOther, dC, lddc, dOut, ldOut");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 14> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(
      B, abi, isArgA ? "__enzyme_gemm_rev_a" : "__enzyme_gemm_rev_b", args,
      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  LLVMContext &Ctx = F->getContext();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *transa = F->getArg(idx++);
  Value *transb = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *k = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *other = F->getArg(idx++);
  Value *ldOther = F->getArg(idx++);
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);
  Value *dOut = F->getArg(idx++);
  Value *ldOut = F->getArg(idx++);

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *kVal = load_if_ref(EB, intType, k, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *kEmpty = EB.CreateICmpSLE(kVal, zero);
  Value *mnEmpty = EB.CreateOr(mEmpty, nEmpty);
  Value *empty = EB.CreateOr(mnEmpty, kEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.byRefFloat());
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, alphaVal, 0.0), exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Type *flagTy = transa->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opT = abi.transCharArg(WB, flagTy, 'T');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");

  Value *selfTrans = isArgA ? transa : transb;
  Value *otherTrans = isArgA ? transb : transa;
  Value *selfN = is_normal(WB, selfTrans, byRef, cublas);
  Value *selfC = is_conj_trans(WB, selfTrans, byRef, cublas);
  Value *otherN = is_normal(WB, otherTrans, byRef, cublas);
  Value *otherC = is_conj_trans(WB, otherTrans, byRef, cublas);
  Value *otherT = WB.CreateNot(WB.CreateOr(otherN, otherC));

  BasicBlock *selfNBB = BasicBlock::Create(Ctx, "self.n", F);
  BasicBlock *selfNotNBB = BasicBlock::Create(Ctx, "self.notn", F);
  BasicBlock *selfNDirectBB = BasicBlock::Create(Ctx, "self.n.direct", F);
  BasicBlock *selfNConjOtherBB = BasicBlock::Create(Ctx, "self.n.other.t", F);
  BasicBlock *selfCBB = BasicBlock::Create(Ctx, "self.c", F);
  BasicBlock *selfTBB = BasicBlock::Create(Ctx, "self.t", F);
  BasicBlock *selfTOtherNBB = BasicBlock::Create(Ctx, "self.t.other.n", F);
  BasicBlock *selfTOtherCTBB = BasicBlock::Create(Ctx, "self.t.other.ct", F);

  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *mSz = WB.CreateZExtOrTrunc(mVal, sizeTy);
  Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
  Value *kSz = WB.CreateZExtOrTrunc(kVal, sizeTy);
  Value *otherElems = isArgA ? WB.CreateMul(kSz, nSz) : WB.CreateMul(mSz, kSz);

  WB.CreateCondBr(selfN, selfNBB, selfNotNBB);

  // self == 'N':
  WB.SetInsertPoint(selfNBB);
  WB.CreateCondBr(otherT, selfNConjOtherBB, selfNDirectBB);

  // self == 'N', other in {'N', 'C'}:
  //   dA += conj(alpha) * dC * (other=='N' ? B^H : B)
  //   dB += conj(alpha) * (other=='N' ? A^H : A) * dC
  WB.SetInsertPoint(selfNDirectBB);
  Value *opOtherNC = WB.CreateSelect(otherN, opC, opN);
  if (isArgA)
    abi.call(WB, "gemm", 2, lead,
             {opN, opOtherNC, m, k, n, conjAlpha, dC, lddc, other, ldOther,
              fpOne, dOut, ldOut});
  else
    abi.call(WB, "gemm", 2, lead,
             {opOtherNC, opN, k, n, m, conjAlpha, other, ldOther, dC, lddc,
              fpOne, dOut, ldOut});
  WB.CreateBr(exit);

  // self == 'N', other == 'T':
  //   dA += conj(alpha) * dC * conj(B)  (B is n x k)
  //   dB += conj(alpha) * conj(A) * dC  (A is k x m)
  WB.SetInsertPoint(selfNConjOtherBB);
  BlasTmp otherTmp = abi.allocTmp(WB, otherElems, "conj.other");
  Value *ldOtherVal = load_if_ref(WB, intType, ldOther, byRef);
  Value *tmpRows = isArgA ? nVal : kVal;
  Value *tmpCols = isArgA ? kVal : mVal;
  Value *tmpLdVal =
      emitBlasConjMatCopy(WB, abi, lead, layout, tmpRows, tmpCols, other,
                          ldOtherVal, otherTmp.arg, "cother");
  Value *blasTmpLd = abi.intArg(WB, tmpLdVal, "tmp.ld");
  if (isArgA)
    abi.call(WB, "gemm", 2, lead,
             {opN, opN, m, k, n, conjAlpha, dC, lddc, otherTmp.arg, blasTmpLd,
              fpOne, dOut, ldOut});
  else
    abi.call(WB, "gemm", 2, lead,
             {opN, opN, k, n, m, conjAlpha, otherTmp.arg, blasTmpLd, dC, lddc,
              fpOne, dOut, ldOut});
  abi.freeTmp(WB, otherTmp);
  WB.CreateBr(exit);

  // self != 'N':
  WB.SetInsertPoint(selfNotNBB);
  WB.CreateCondBr(selfC, selfCBB, selfTBB);

  // self == 'C':
  //   dA += alpha * op(B) * dC^H
  //   dB += alpha * dC^H * op(A)
  WB.SetInsertPoint(selfCBB);
  if (isArgA)
    abi.call(WB, "gemm", 2, lead,
             {otherTrans, opC, k, m, n, alpha, other, ldOther, dC, lddc, fpOne,
              dOut, ldOut});
  else
    abi.call(WB, "gemm", 2, lead,
             {opC, otherTrans, n, k, m, alpha, dC, lddc, other, ldOther, fpOne,
              dOut, ldOut});
  WB.CreateBr(exit);

  // self == 'T':
  WB.SetInsertPoint(selfTBB);
  WB.CreateCondBr(otherN, selfTOtherNBB, selfTOtherCTBB);

  // self == 'T', other == 'N':
  //   dA += conj(alpha) * conj(B) * dC^T = conj(alpha * B * dC^H)
  //   dB += conj(alpha) * dC^T * conj(A) = conj(alpha * dC^H * A)
  WB.SetInsertPoint(selfTOtherNBB);
  Value *ldOutVal = load_if_ref(WB, intType, ldOut, byRef);
  Value *outRows = isArgA ? kVal : nVal;
  Value *outCols = isArgA ? mVal : kVal;
  emitBlasConjMatInPlace(WB, abi, lead, layout, outRows, outCols, dOut,
                         ldOutVal, "cpre");
  if (isArgA)
    abi.call(WB, "gemm", 2, lead,
             {opN, opC, k, m, n, alpha, other, ldOther, dC, lddc, fpOne, dOut,
              ldOut});
  else
    abi.call(WB, "gemm", 2, lead,
             {opC, opN, n, k, m, alpha, dC, lddc, other, ldOther, fpOne, dOut,
              ldOut});
  emitBlasConjMatInPlace(WB, abi, lead, layout, outRows, outCols, dOut,
                         ldOutVal, "cpost");
  WB.CreateBr(exit);

  // self == 'T', other in {'C', 'T'}:
  //   dA += conj(alpha) * (other=='C' ? B^T : B^H) * dC^T
  //   dB += conj(alpha) * dC^T * (other=='C' ? A^T : A^H)
  WB.SetInsertPoint(selfTOtherCTBB);
  Value *opOtherCT = WB.CreateSelect(otherC, opT, opC);
  if (isArgA)
    abi.call(WB, "gemm", 2, lead,
             {opOtherCT, opT, k, m, n, conjAlpha, other, ldOther, dC, lddc,
              fpOne, dOut, ldOut});
  else
    abi.call(WB, "gemm", 2, lead,
             {opT, opOtherCT, n, k, m, conjAlpha, dC, lddc, other, ldOther,
              fpOne, dOut, ldOut});
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

llvm::Value *callIfBlasCond(IRBuilder<> &B, Value *cond, FunctionCallee callee,
                            StringRef tag, ArrayRef<Value *> args,
                            ArrayRef<OperandBundleDef> bundles) {
  Type *retTy = callee.getFunctionType()->getReturnType();
  if (!cond)
    return B.CreateCall(callee, args, bundles);
  if (auto *CI = dyn_cast<ConstantInt>(cond)) {
    if (CI->isOne())
      return B.CreateCall(callee, args, bundles);
    return retTy->isVoidTy() ? nullptr : Constant::getNullValue(retTy);
  }

  Module &M = *B.GetInsertBlock()->getModule();
  std::string name = ("__enzyme_if_cond_" + tag).str();
  SmallVector<Value *, 20> wArgs;
  wArgs.push_back(cond);
  wArgs.append(args.begin(), args.end());
  SmallVector<Type *, 20> wTys;
  for (Value *v : wArgs) {
    wTys.push_back(v->getType());
    appendTypeKey(name, v->getType());
  }
  if (!retTy->isVoidTy())
    appendTypeKey(name, retTy);

  LLVMContext &Ctx = B.getContext();
  FunctionType *wFT = FunctionType::get(retTy, wTys, false);
  FunctionCallee wrap = M.getOrInsertFunction(name, wFT);
  CallInst *res = B.CreateCall(wrap, wArgs, bundles);
  Function *F = cast<Function>(wrap.getCallee());
  if (!F->empty())
    return res;
  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  if (auto *CF = dyn_cast<Function>(callee.getCallee()->stripPointerCasts())) {
    for (Attribute::AttrKind AK :
         {Attribute::NoRecurse, Attribute::NoFree, Attribute::NoSync}) {
      if (CF->hasFnAttribute(AK))
        F->addFnAttr(AK);
    }
#if LLVM_VERSION_MAJOR >= 14
    for (Attribute::AttrKind AK :
         {Attribute::WillReturn, Attribute::MustProgress}) {
      if (CF->hasFnAttribute(AK))
        F->addFnAttr(AK);
    }
#else
    for (Attribute::AttrKind AK :
         {Attribute::WillReturn, Attribute::MustProgress}) {
      if (CF->hasFnAttribute(AK))
        F->addAttribute(AttributeList::FunctionIndex, AK);
    }
#endif
    if (CF->hasFnAttribute("enzyme_no_escaping_allocation"))
      F->addFnAttr("enzyme_no_escaping_allocation");

    if (CF->arg_size() == args.size()) {
      bool ptrTypesMatch = true;
      for (unsigned i = 0; i < args.size(); ++i) {
        bool cfPtr = CF->getFunctionType()->getParamType(i)->isPointerTy();
        bool wPtr = F->getFunctionType()->getParamType(i + 1)->isPointerTy();
        if (cfPtr != wPtr)
          ptrTypesMatch = false;
        if (!wPtr)
          continue;
        if (CF->getArg(i)->hasNoCaptureAttr())
          addFunctionNoCapture(F, i + 1);
        if (CF->hasParamAttribute(i, Attribute::ReadOnly))
          F->addParamAttr(i + 1, Attribute::ReadOnly);
        if (CF->hasParamAttribute(i, Attribute::WriteOnly))
          F->addParamAttr(i + 1, Attribute::WriteOnly);
        if (CF->hasParamAttribute(i, Attribute::NoAlias))
          F->addParamAttr(i + 1, Attribute::NoAlias);
      }
      if (ptrTypesMatch) {
#if LLVM_VERSION_MAJOR >= 16
        MemoryEffects ME = CF->getMemoryEffects();
        if (ME != MemoryEffects::unknown())
          F->setMemoryEffects(ME);
#else
        for (Attribute::AttrKind AK :
             {Attribute::ArgMemOnly, Attribute::InaccessibleMemOnly,
              Attribute::InaccessibleMemOrArgMemOnly, Attribute::ReadOnly,
              Attribute::ReadNone, Attribute::WriteOnly}) {
          if (CF->hasFnAttribute(AK))
            F->addFnAttr(AK);
        }
#endif
      }
    }
  }

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "run", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  IRBuilder<> EB(entry);
  EB.CreateCondBr(F->getArg(0), work, exit);

  IRBuilder<> WB(work);
  WB.setFastMathFlags(getFast());
  SmallVector<Value *, 16> cArgs;
  for (unsigned idx = 1; idx < F->arg_size(); idx++)
    cArgs.push_back(F->getArg(idx));
  CallInst *inner = WB.CreateCall(callee, cArgs);
  WB.CreateBr(exit);

  IRBuilder<> XB(exit);
  if (retTy->isVoidTy()) {
    XB.CreateRetVoid();
  } else {
    PHINode *phi = XB.CreatePHI(retTy, 2, "res");
    phi->addIncoming(inner, work);
    phi->addIncoming(Constant::getNullValue(retTy), entry);
    XB.CreateRet(phi);
  }
  verifyBlasHelper(F);
  return res;
}

void storeIfBlasCond(IRBuilder<> &B, Value *cond, Value *val, Value *ptr,
                     Align align) {
  if (!cond) {
    B.CreateAlignedStore(val, ptr, align);
    return;
  }
  if (auto *CI = dyn_cast<ConstantInt>(cond)) {
    if (CI->isOne())
      B.CreateAlignedStore(val, ptr, align);
    return;
  }
  Module &M = *B.GetInsertBlock()->getModule();
  LLVMContext &Ctx = B.getContext();
  std::string name = "__enzyme_if_store";
  appendTypeKey(name, val->getType());
  appendTypeKey(name, ptr->getType());
  name += "_a" + std::to_string(align.value());
  FunctionType *FT = FunctionType::get(
      Type::getVoidTy(Ctx), {cond->getType(), val->getType(), ptr->getType()},
      false);
  FunctionCallee wrap = M.getOrInsertFunction(name, FT);
  B.CreateCall(wrap, {cond, val, ptr});
  Function *F = cast<Function>(wrap.getCallee());
  if (!F->empty())
    return;
  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::NoRecurse);
  F->addFnAttr(Attribute::NoFree);
  F->addFnAttr(Attribute::NoSync);
#if LLVM_VERSION_MAJOR >= 14
  F->addFnAttr(Attribute::WillReturn);
  F->addFnAttr(Attribute::MustProgress);
#else
  F->addAttribute(AttributeList::FunctionIndex, Attribute::WillReturn);
  F->addAttribute(AttributeList::FunctionIndex, Attribute::MustProgress);
#endif
  F->addFnAttr(Attribute::AlwaysInline);
  if (ptr->getType()->isPointerTy()) {
    addFunctionNoCapture(F, 2);
    F->addParamAttr(2, Attribute::WriteOnly);
#if LLVM_VERSION_MAJOR >= 16
    F->setOnlyAccessesArgMemory();
    F->setOnlyWritesMemory();
#else
    F->addFnAttr(Attribute::ArgMemOnly);
    F->addFnAttr(Attribute::WriteOnly);
#endif
  }

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "store", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  IRBuilder<> EB(entry);
  EB.CreateCondBr(F->getArg(0), work, exit);
  IRBuilder<> WB(work);
  WB.CreateAlignedStore(F->getArg(1), F->getArg(2), align);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

llvm::Value *isBlasFPNonZero(IRBuilder<> &B, Type *fpType, Type *blasFPType,
                             Value *alpha, Value *dalpha) {
  IRBuilder<>::FastMathFlagGuard FMFG(B);
  B.clearFastMathFlags();
  const bool byRef = blasFPType != fpType;
  Value *zero =
      isBlasFPConst(B, fpType, load_if_ref(B, fpType, alpha, byRef), 0.0);
  if (dalpha)
    zero = B.CreateAnd(
        zero,
        isBlasFPConst(B, fpType, load_if_ref(B, fpType, dalpha, byRef), 0.0));
  return notCond(B, zero);
}

void callMatAxpby(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  // Without alpha, X, and ldx this scales Y; without beta it accumulates
  // alpha * X into Y without scaling Y. With Z and ldz the result is stored
  // to Z rather than to Y.
  const size_t nArgs = args.size() - off;
  const bool hasX = nArgs != 5;
  const bool hasBeta = nArgs != 7;
  const bool hasZ = nArgs == 10;
  assert((nArgs == 5 || nArgs == 7 || nArgs == 8 || nArgs == 10) &&
         "MatAxpby expects [layout/handle,] m, n, [alpha, X, ldx,] [beta,] "
         "Y, ldy[, Z, ldz]");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S});
  if (hasX)
    acc.append({SF, BlasArgAccess::ReadOnly, S});
  if (hasBeta)
    acc.push_back(SF);
  // Out-of-place cuBLAS trmm allows Z == Y, so only mark Z noalias when
  // in-place.
  acc.append({hasZ ? BlasArgAccess::ReadOnly : BlasArgAccess::ReadWrite, S});
  if (hasZ)
    acc.append({BlasArgAccess::ReadWriteMayAlias, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_mat_axpby", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = hasX ? F->getArg(idx++) : nullptr;
  Value *X = hasX ? F->getArg(idx++) : nullptr;
  Value *ldx = hasX ? F->getArg(idx++) : nullptr;
  Value *beta = hasBeta ? F->getArg(idx++) : nullptr;
  Value *Y = F->getArg(idx++);
  Value *ldy = F->getArg(idx++);
  Value *Z = hasZ ? F->getArg(idx++) : Y;
  Value *ldz = hasZ ? F->getArg(idx++) : ldy;

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (abi.onDevice()) {
    // A single geam handles arbitrary leading dimensions. It does not read
    // a matrix whose scalar is zero, so scaling by zero clears Y.
    Value *geamAlpha = hasX ? alpha : abi.fpArg(WB, 0.0, "fp.zero");
    Value *geamBeta = hasBeta ? beta : abi.fpArg(WB, 1.0, "fp.one");
    abi.geam(WB, lead, m, n, geamAlpha, hasX ? X : Y, hasX ? ldx : ldy,
             geamBeta, Y, ldy, Z, ldz);
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }
  assert(!hasZ && "out-of-place MatAxpby is only implemented for cuBLAS");
  // The matrices may have padding between columns (or rows, if row major),
  // so scale and add one column at a time.
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *inner = WB.CreateSelect(rowMajor, nVal, mVal, "inner");
  Value *outer = WB.CreateSelect(rowMajor, mVal, nVal, "outer");
  Value *ldxVal = hasX ? load_if_ref(WB, intType, ldx, byRef) : nullptr;
  Value *ldyVal = load_if_ref(WB, intType, ldy, byRef);
  Value *one = ConstantInt::get(intType, 1);
  Value *smul =
      WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = WB.CreateExtractValue(smul, 0);
  Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
  Value *contigY = WB.CreateAnd(fits, WB.CreateICmpEQ(ldyVal, inner));
  Value *contig =
      hasX ? WB.CreateAnd(contigY, WB.CreateICmpEQ(ldxVal, inner)) : contigY;
  Value *effInner = WB.CreateSelect(contig, total, inner, "eff.inner");
  Value *effOuter = WB.CreateSelect(contig, one, outer, "eff.outer");
  Value *effInnerY = WB.CreateSelect(contigY, total, inner, "eff.inner.y");
  Value *effOuterY = WB.CreateSelect(contigY, one, outer, "eff.outer.y");
  Value *blasEffInner = abi.intArg(WB, effInner, "eff.inner");
  Value *blasOne = abi.intArg(WB, one, "one");
  auto emitAxpyLoop = [&](StringRef name) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *doAxpy = BasicBlock::Create(Ctx, name + ".axpy", F);
    WB.CreateCondBr(alphaZero, exit, doAxpy);
    WB.SetInsertPoint(doAxpy);
    emitBlasLoop(WB, effOuter, name, [&](Value *j) {
      Value *Yj =
          lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, j, nullptr);
      Value *Xj =
          lookup_with_layout(WB, fpType, nullptr, X, ldxVal, j, nullptr);
      abi.call(WB, "axpy", 0, lead,
               {blasEffInner, alpha, Xj, blasOne, Yj, blasOne});
    });
  };
  if (!hasBeta) {
    emitAxpyLoop("loop");
  } else {
    // When beta == 0, zero Y with memset so NaNs in Y are not propagated by
    // scal(0, Y). When beta == 1, skip scaling altogether. Otherwise keep scal
    // and axpy interleaved per column/row.
    Value *betaVal = load_if_ref(WB, fpType, beta, abi.blasFPType != fpType);
    Value *isZero = isBlasFPConst(WB, fpType, betaVal, 0.0);
    BasicBlock *zeroBB = BasicBlock::Create(Ctx, "beta.zero", F);
    BasicBlock *nonZeroBB = BasicBlock::Create(Ctx, "beta.nonzero", F);
    BasicBlock *oneBB = hasX ? BasicBlock::Create(Ctx, "beta.one", F) : exit;
    BasicBlock *genBB = BasicBlock::Create(Ctx, "beta.gen", F);
    WB.CreateCondBr(isZero, zeroBB, nonZeroBB);

    WB.SetInsertPoint(zeroBB);
    Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
    uint64_t elemSize =
        F->getParent()->getDataLayout().getTypeAllocSize(fpType);
    Value *rowBytes = WB.CreateMul(WB.CreateZExtOrTrunc(effInnerY, sizeTy),
                                   ConstantInt::get(sizeTy, elemSize));
    emitBlasLoop(WB, effOuterY, "zero", [&](Value *j) {
      Value *Yj =
          lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, j, nullptr);
      emitBlasZeroBytes(WB, Yj, rowBytes);
    });
    if (hasX)
      emitAxpyLoop("zero.add");
    WB.CreateBr(exit);

    WB.SetInsertPoint(nonZeroBB);
    Value *isOne = isBlasFPConst(WB, fpType, betaVal, 1.0);
    WB.CreateCondBr(isOne, oneBB, genBB);

    if (hasX) {
      WB.SetInsertPoint(oneBB);
      emitAxpyLoop("one.loop");
      WB.CreateBr(exit);
    }

    WB.SetInsertPoint(genBB);
    if (!hasX) {
      emitBlasLoop(WB, effOuter, "loop", [&](Value *j) {
        Value *Yj =
            lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, j, nullptr);
        abi.call(WB, "scal", 0, lead, {blasEffInner, beta, Yj, blasOne});
      });
    } else {
      // When alpha == 0, skip axpy and scale Y using Y's own contiguity.
      Value *alphaVal =
          load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
      Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
      BasicBlock *scalOnlyBB = BasicBlock::Create(Ctx, "gen.scal", F);
      BasicBlock *bothBB = BasicBlock::Create(Ctx, "gen.both", F);
      WB.CreateCondBr(alphaZero, scalOnlyBB, bothBB);

      WB.SetInsertPoint(scalOnlyBB);
      Value *blasEffInnerY = abi.intArg(WB, effInnerY, "eff.inner.y");
      emitBlasLoop(WB, effOuterY, "gen.scal", [&](Value *j) {
        Value *Yj =
            lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, j, nullptr);
        abi.call(WB, "scal", 0, lead, {blasEffInnerY, beta, Yj, blasOne});
      });
      WB.CreateBr(exit);

      WB.SetInsertPoint(bothBB);
      emitBlasLoop(WB, effOuter, "loop", [&](Value *j) {
        Value *Yj =
            lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, j, nullptr);
        abi.call(WB, "scal", 0, lead, {blasEffInner, beta, Yj, blasOne});
        Value *Xj =
            lookup_with_layout(WB, fpType, nullptr, X, ldxVal, j, nullptr);
        abi.call(WB, "axpy", 0, lead,
                 {blasEffInner, alpha, Xj, blasOne, Yj, blasOne});
      });
    }
  }
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callVecScal(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                 Type *blasFPType, Type *blasIntType, Type *vecType,
                 ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                 Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  // The level 1 routines take no layout under CBLAS.
  const unsigned off = abi.cublas() ? 1 : 0;
  assert(args.size() == off + 4 &&
         "VecScal expects [handle,] n, beta, y, incy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 5> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, SF, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_vec_scal", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *n = F->getArg(off);
  Value *beta = F->getArg(off + 1);
  Value *y = F->getArg(off + 2);
  Value *incy = F->getArg(off + 3);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  // scal does nothing if the increment is negative, for which the vector
  // holds the same elements as for its absolute value.
  Value *incVal = load_if_ref(WB, intType, incy, byRef);
  Value *negInc = WB.CreateNeg(incVal);
  Value *incNeg = WB.CreateICmpSLT(incVal, zero);
  Value *absInc = WB.CreateSelect(incNeg, negInc, incVal, "abs.inc");
  if (!abi.onDevice()) {
    // When beta == 0, clear y without reading it, so that a NaN in y, which
    // may be uninitialized, is not kept by scal(0, y). When beta == 1, skip
    // the scaling altogether.
    Value *betaVal = load_if_ref(WB, fpType, beta, abi.blasFPType != fpType);
    BasicBlock *zeroBB = BasicBlock::Create(Ctx, "beta.zero", F);
    BasicBlock *nonZeroBB = BasicBlock::Create(Ctx, "beta.nonzero", F);
    BasicBlock *genBB = BasicBlock::Create(Ctx, "beta.gen", F);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, betaVal, 0.0), zeroBB, nonZeroBB);

    WB.SetInsertPoint(zeroBB);
    BasicBlock *memsetBB = BasicBlock::Create(Ctx, "zero.memset", F);
    BasicBlock *loopBB = BasicBlock::Create(Ctx, "zero.strided", F);
    WB.CreateCondBr(WB.CreateICmpEQ(absInc, ConstantInt::get(intType, 1)),
                    memsetBB, loopBB);

    WB.SetInsertPoint(memsetBB);
    emitBlasZero(WB, fpType, y, nVal);
    WB.CreateBr(exit);

    WB.SetInsertPoint(loopBB);
    Value *yPtr = asBlasElemPtr(WB, y, fpType);
    const Align elemAlign = F->getParent()->getDataLayout().getABITypeAlign(
        fpType->getScalarType());
    emitBlasLoop(WB, nVal, "zero", [&](Value *j) {
      Value *elem = WB.CreateInBoundsGEP(fpType, yPtr, WB.CreateMul(j, absInc));
      WB.CreateAlignedStore(Constant::getNullValue(fpType), elem, elemAlign);
    });
    WB.CreateBr(exit);

    WB.SetInsertPoint(nonZeroBB);
    WB.CreateCondBr(isBlasFPConst(WB, fpType, betaVal, 1.0), exit, genBB);

    WB.SetInsertPoint(genBB);
  }
  abi.call(WB, "scal", 0, lead,
           {n, beta, y, abi.intArg(WB, absInc, "abs.inc")});
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callSpmvDiagUpdate(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                        Type *blasFPType, Type *blasIntType, Type *vecType,
                        ArrayRef<Value *> args,
                        ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  assert(!abi.onDevice() && "SpmvDiagUpdate is not implemented for cuBLAS");
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 8 &&
         "SpmvDiagUpdate expects [layout,] uplo, n, alpha, x, incx, dy, incy, "
         "dAP");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 9> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, SF, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_spmv_diag", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *uplo = F->getArg(off);
  Value *n = F->getArg(off + 1);
  Value *alpha = F->getArg(off + 2);
  Value *x = F->getArg(off + 3);
  Value *incx = F->getArg(off + 4);
  Value *dy = F->getArg(off + 5);
  Value *incy = F->getArg(off + 6);
  Value *dAP = F->getArg(off + 7);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *loopBB = BasicBlock::Create(Ctx, "loop", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *two = ConstantInt::get(intType, 2);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, /*cublas*/ false);
  // In column-major lower (or row-major upper), slice i starts at the diagonal
  // and has length n - i, so the diagonal advances by n - i. Otherwise slice i
  // ends at the diagonal with length i + 1, so the diagonal advances by i + 2.
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
  Value *incxVal = load_if_ref(WB, intType, incx, byRef);
  Value *incyVal = load_if_ref(WB, intType, incy, byRef);
  Value *oneMinusN = WB.CreateSub(one, nVal);
  Value *incxNeg = WB.CreateICmpSLT(incxVal, zero);
  Value *xBackStart = WB.CreateMul(oneMinusN, incxVal);
  Value *xStart = WB.CreateSelect(incxNeg, xBackStart, zero, "x.start");
  Value *incyNeg = WB.CreateICmpSLT(incyVal, zero);
  Value *yBackStart = WB.CreateMul(oneMinusN, incyVal);
  Value *yStart = WB.CreateSelect(incyNeg, yBackStart, zero, "y.start");
  Value *xPtr = asBlasElemPtr(WB, x, fpType);
  Value *dyPtr = asBlasElemPtr(WB, dy, fpType);
  Value *dAPPtr = asBlasElemPtr(WB, dAP, fpType);
  const Align elemAlign =
      F->getParent()->getDataLayout().getABITypeAlign(fpType->getScalarType());
  WB.CreateBr(loopBB);

  IRBuilder<> LB(loopBB);
  LB.setFastMathFlags(getFast());
  PHINode *i = LB.CreatePHI(intType, 2, "i");
  PHINode *k = LB.CreatePHI(intType, 2, "k");
  i->addIncoming(zero, work);
  k->addIncoming(zero, work);

  Value *xIdx = LB.CreateAdd(xStart, LB.CreateMul(i, incxVal), "x.idx");
  Value *yIdx = LB.CreateAdd(yStart, LB.CreateMul(i, incyVal), "y.idx");
  Value *xVal = LB.CreateAlignedLoad(
      fpType, LB.CreateInBoundsGEP(fpType, xPtr, xIdx), elemAlign, "x.val");
  Value *yVal = LB.CreateAlignedLoad(
      fpType, LB.CreateInBoundsGEP(fpType, dyPtr, yIdx), elemAlign, "y.val");
  Value *prod = LB.CreateFMul(LB.CreateFMul(xVal, yVal), alphaVal);
  Value *kPtr = LB.CreateInBoundsGEP(fpType, dAPPtr, k, "k.ptr");
  Value *kVal = LB.CreateAlignedLoad(fpType, kPtr, elemAlign, "k.val");
  LB.CreateAlignedStore(LB.CreateFSub(kVal, prod), kPtr, elemAlign);

  Value *subStep = LB.CreateSub(nVal, i);
  Value *addStep = LB.CreateAdd(i, two);
  Value *step = LB.CreateSelect(startsAtDiag, subStep, addStep, "k.step");
  Value *iNext = LB.CreateAdd(i, one, "i.next");
  Value *kNext = LB.CreateAdd(k, step, "k.next");
  i->addIncoming(iNext, loopBB);
  k->addIncoming(kNext, loopBB);
  LB.CreateCondBr(LB.CreateICmpEQ(iNext, nVal), exit, loopBB);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriMatMulAdd(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                      Type *blasFPType, Type *blasIntType, Type *vecType,
                      ArrayRef<Value *> args,
                      ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  const bool hasGuard = args.size() == off + 14;
  assert((args.size() == off + 13 || hasGuard) &&
         "TriMatMulAdd expects [layout/handle,] side, uplo, trans, diag, m, n, "
         "alpha, dA, lda, B, ldb, dB, lddb[, guardAlpha]");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 16> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  if (hasGuard)
    acc.push_back(SF);
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_tri_matmul_add", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *side = F->getArg(off);
  Value *uplo = F->getArg(off + 1);
  Value *trans = F->getArg(off + 2);
  Value *diag = F->getArg(off + 3);
  Value *m = F->getArg(off + 4);
  Value *n = F->getArg(off + 5);
  Value *alpha = F->getArg(off + 6);
  Value *dA = F->getArg(off + 7);
  Value *lda = F->getArg(off + 8);
  Value *Bmat = F->getArg(off + 9);
  Value *ldb = F->getArg(off + 10);
  Value *dB = F->getArg(off + 11);
  Value *lddb = F->getArg(off + 12);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  // With a unit diagonal only the strict triangle of dA contributes. It is
  // the non-unit triangle of order k - 1 found one row (lower) or column
  // (upper) into dA, which maps all but one row or column of B to all but one
  // row or column of dB. This never reads the diagonal of dA.
  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *left = is_left(EB, side, byRef, cublas);
  Value *lower = is_lower(EB, uplo, byRef, cublas);
  Value *normal = is_normal(EB, trans, byRef, cublas);
  Value *nonunit = is_nonunit(EB, diag, byRef, cublas);
  Value *d = EB.CreateSelect(nonunit, zero, one, "diag.shift");
  Value *mSub = EB.CreateSub(mVal, d);
  Value *nSub = EB.CreateSub(nVal, d);
  Value *mEff = EB.CreateSelect(left, mSub, mVal, "m.eff");
  Value *nEff = EB.CreateSelect(left, nVal, nSub, "n.eff");
  Value *mEmpty = EB.CreateICmpSLE(mEff, zero);
  Value *nEmpty = EB.CreateICmpSLE(nEff, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *checkAlpha = hasGuard ? F->getArg(off + 13) : alpha;
    Value *alphaVal =
        load_if_ref(WB, fpType, checkAlpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }
  Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
  Value *ldbVal = load_if_ref(WB, intType, ldb, byRef);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  Value *dARow = WB.CreateSelect(lower, d, zero);
  Value *dACol = WB.CreateSelect(lower, zero, d);
  Value *dASub =
      lookup_with_layout(WB, fpType, layout, dA, ldaVal, dARow, dACol);
  // The strict triangle reads B from its second row or column on and writes
  // dB up to its last but one if op(dA) is upper triangular on the left or
  // lower triangular on the right, and the other way around otherwise.
  Value *opUpper = WB.CreateXor(lower, normal);
  Value *shiftB = WB.CreateICmpEQ(opUpper, left);
  Value *BOff = WB.CreateSelect(shiftB, d, zero);
  Value *dBOff = WB.CreateSelect(shiftB, zero, d);
  Value *BRow = WB.CreateSelect(left, BOff, zero);
  Value *BCol = WB.CreateSelect(left, zero, BOff);
  Value *dBRow = WB.CreateSelect(left, dBOff, zero);
  Value *dBCol = WB.CreateSelect(left, zero, dBOff);
  Value *BSub =
      lookup_with_layout(WB, fpType, layout, Bmat, ldbVal, BRow, BCol);
  Value *dBSub =
      lookup_with_layout(WB, fpType, layout, dB, lddbVal, dBRow, dBCol);

  Value *blasM = abi.intArg(WB, mEff, "m.eff");
  Value *blasN = abi.intArg(WB, nEff, "n.eff");
  Value *diagN = abi.nonUnitDiagArg(WB, diag->getType());
  // The side may be a constant of the rule (as for trtrs) rather than an
  // argument of the differentiated call, so pass it like the other flags.
  Type *flagTy = diag->getType();
  Value *sideArg = side;
  if (side->getType() != flagTy) {
    if (byRef || !flagTy->isIntegerTy(32)) {
      sideArg = castToBlasType(WB, side, flagTy);
    } else {
      // CUBLAS_SIDE_LEFT and RIGHT, or CblasLeft and CblasRight.
      Value *L = ConstantInt::get(flagTy, cublas ? 0 : 141);
      Value *R = ConstantInt::get(flagTy, cublas ? 1 : 142);
      sideArg = WB.CreateSelect(left, L, R);
    }
  }

  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *mSize = WB.CreateZExtOrTrunc(mEff, sizeTy);
  Value *nSize = WB.CreateZExtOrTrunc(nEff, sizeTy);
  Value *count = WB.CreateMul(mSize, nSize, "tmp.count");
  BlasTmp tmp = abi.allocTmp(WB, count, "tmp_trmm");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  if (abi.outOfPlaceTrmm()) {
    // tmp = alpha * op(tri(dA)) * B with the out-of-place cuBLAS trmm, then
    // dB += tmp with a single geam.
    abi.call(WB, "trmm", 4, lead,
             {sideArg, uplo, trans, diagN, blasM, blasN, alpha, dASub, lda,
              BSub, ldb, tmp.arg, blasM});
    abi.geam(WB, lead, blasM, blasN, fpOne, tmp.arg, blasM, fpOne, dBSub, lddb,
             dBSub, lddb);
    abi.freeTmp(WB, tmp);
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }
  // tmp = B, tmp = alpha * op(tri(dA)) * tmp, dB += tmp. Dispatch single-RHS
  // vectors to trmv (avoiding level-3 trmm packing/threading overhead), and
  // handle general matrices by copying/adding contiguous slices.
  Value *rowMajor =
      layout ? WB.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : WB.getFalse();
  Value *blasOne = abi.intArg(WB, one, "one");
  const bool isComplex = isa<FixedVectorType>(fpType);
  Value *isVec = nullptr;
  if (isComplex) {
    // For complex matrices with side == 'R' and trans == 'C', (dA^H)^T is
    // conj(dA), which trmv cannot express; keep the left-only vector fast path.
    Value *nOne = WB.CreateICmpEQ(nEff, one);
    isVec = WB.CreateAnd(left, nOne, "is.vec");
  } else {
    Value *rhsDim = WB.CreateSelect(left, nEff, mEff);
    isVec = WB.CreateICmpEQ(rhsDim, one, "is.vec");
  }
  BasicBlock *vecBB = BasicBlock::Create(Ctx, "vec", F);
  BasicBlock *matBB = BasicBlock::Create(Ctx, "mat", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, "done", F);
  WB.CreateCondBr(isVec, vecBB, matBB);

  WB.SetInsertPoint(vecBB);
  Value *vecLen =
      isComplex ? mEff : WB.CreateSelect(left, mEff, nEff, "vec.len");
  Value *blasVecLen = abi.intArg(WB, vecLen, "vec.len");
  Value *colStride = WB.CreateICmpEQ(left, rowMajor);
  Value *incB = WB.CreateSelect(colStride, ldbVal, one, "incb");
  Value *incDB = WB.CreateSelect(colStride, lddbVal, one, "incdb");
  Value *blasIncB = abi.intArg(WB, incB, "incb");
  Value *blasIncDB = abi.intArg(WB, incDB, "incdb");
  Value *trmvTrans = trans;
  if (!isComplex) {
    Value *transN = abi.transArg(WB, flagTy, /*isTrans=*/false);
    Value *transT = abi.transArg(WB, flagTy, /*isTrans=*/true);
    Value *transFlip = WB.CreateSelect(normal, transT, transN);
    trmvTrans = WB.CreateSelect(left, trans, transFlip, "trmv.trans");
  }
  abi.call(WB, "copy", 0, lead, {blasVecLen, BSub, blasIncB, tmp.arg, blasOne});
  abi.call(WB, "trmv", 3, lead,
           {uplo, trmvTrans, diagN, blasVecLen, dASub, lda, tmp.arg, blasOne});
  abi.call(WB, "axpy", 0, lead,
           {blasVecLen, alpha, tmp.arg, blasOne, dBSub, blasIncDB});
  WB.CreateBr(doneBB);

  WB.SetInsertPoint(matBB);
  Value *inner = WB.CreateSelect(rowMajor, nEff, mEff, "inner");
  Value *outer = WB.CreateSelect(rowMajor, mEff, nEff, "outer");
  Value *blasInner = abi.intArg(WB, inner, "inner");
  Value *smul =
      WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = WB.CreateExtractValue(smul, 0);
  Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
  Value *sameLdB = WB.CreateICmpEQ(ldbVal, inner);
  Value *contigB = WB.CreateAnd(fits, sameLdB);
  Value *effInnerB = WB.CreateSelect(contigB, total, inner, "eff.inner.b");
  Value *effOuterB = WB.CreateSelect(contigB, one, outer, "eff.outer.b");
  Value *blasEffInnerB = abi.intArg(WB, effInnerB, "eff.inner.b");
  emitBlasLoop(WB, effOuterB, "copy", [&](Value *j) {
    Value *Bj =
        lookup_with_layout(WB, fpType, nullptr, BSub, ldbVal, j, nullptr);
    Value *Tj =
        lookup_with_layout(WB, fpType, nullptr, tmp.arg, inner, j, nullptr);
    abi.call(WB, "copy", 0, lead, {blasEffInnerB, Bj, blasOne, Tj, blasOne});
  });
  abi.call(WB, "trmm", 4, lead,
           {sideArg, uplo, trans, diagN, blasM, blasN, alpha, dASub, lda,
            tmp.arg, blasInner});
  Value *sameLdDB = WB.CreateICmpEQ(lddbVal, inner);
  Value *contigDB = WB.CreateAnd(fits, sameLdDB);
  Value *effInnerDB = WB.CreateSelect(contigDB, total, inner, "eff.inner.db");
  Value *effOuterDB = WB.CreateSelect(contigDB, one, outer, "eff.outer.db");
  Value *blasEffInnerDB = abi.intArg(WB, effInnerDB, "eff.inner.db");
  emitBlasLoop(WB, effOuterDB, "add", [&](Value *j) {
    Value *Tj =
        lookup_with_layout(WB, fpType, nullptr, tmp.arg, inner, j, nullptr);
    Value *dBj =
        lookup_with_layout(WB, fpType, nullptr, dBSub, lddbVal, j, nullptr);
    abi.call(WB, "axpy", 0, lead,
             {blasEffInnerDB, fpOne, Tj, blasOne, dBj, blasOne});
  });
  WB.CreateBr(doneBB);

  WB.SetInsertPoint(doneBB);
  abi.freeTmp(WB, tmp);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriVecMulAdd(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                      Type *blasFPType, Type *blasIntType, Type *vecType,
                      ArrayRef<Value *> args,
                      ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "TriVecMulAdd expects [layout/handle,] uplo, trans, diag, n, alpha, "
         "dA, lda, x, incx, dx, incdx");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_tri_vecmul_add", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *uplo = F->getArg(off);
  Value *trans = F->getArg(off + 1);
  Value *diag = F->getArg(off + 2);
  Value *n = F->getArg(off + 3);
  Value *alpha = F->getArg(off + 4);
  Value *dA = F->getArg(off + 5);
  Value *lda = F->getArg(off + 6);
  Value *x = F->getArg(off + 7);
  Value *incx = F->getArg(off + 8);
  Value *dx = F->getArg(off + 9);
  Value *incdx = F->getArg(off + 10);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  // With a unit diagonal only the strict triangle of dA contributes. It is
  // the non-unit triangle of order n - 1 found one row (lower) or column
  // (upper) into dA, which maps all but one element of x to all but one
  // element of dx. This never reads the diagonal of dA.
  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *lower = is_lower(EB, uplo, byRef, cublas);
  Value *normal = is_normal(EB, trans, byRef, cublas);
  Value *nonunit = is_nonunit(EB, diag, byRef, cublas);
  Value *d = EB.CreateSelect(nonunit, zero, one, "diag.shift");
  Value *nEff = EB.CreateSub(nVal, d, "n.eff");
  Value *empty = EB.CreateICmpSLE(nEff, zero);
  EB.CreateCondBr(empty, exit, work);

  // tmp = x
  IRBuilder<> WB(work);
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *count = WB.CreateZExtOrTrunc(nVal, sizeTy, "tmp.count");
  BlasTmp tmp = abi.allocTmp(WB, count, "tmp_trmv");
  Value *blasOne = abi.intArg(WB, one, "one");
  abi.call(WB, "copy", 0, lead, {n, x, incx, tmp.arg, blasOne});

  // tmp = op(tri(dA)) * tmp, where the strict triangle reads x from its
  // second element on if op(dA) is upper triangular.
  Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
  Value *dARow = WB.CreateSelect(lower, d, zero);
  Value *dACol = WB.CreateSelect(lower, zero, d);
  Value *dASub =
      lookup_with_layout(WB, fpType, layout, dA, ldaVal, dARow, dACol);
  Value *opUpper = WB.CreateXor(lower, normal);
  Value *tmpOff = WB.CreateSelect(opUpper, d, zero);
  Value *tmpSub =
      lookup_with_layout(WB, fpType, nullptr, tmp.arg, one, tmpOff, nullptr);
  Value *blasN = abi.intArg(WB, nEff, "n.eff");
  Value *diagN = abi.nonUnitDiagArg(WB, diag->getType());
  abi.call(WB, "trmv", 3, lead,
           {uplo, trans, diagN, blasN, dASub, lda, tmpSub, blasOne});

  // dx += tmp, where the strict triangle writes dx from its second element
  // on if op(dA) is lower triangular. A vector with a negative increment is
  // stored back to front.
  Value *incVal = load_if_ref(WB, intType, incdx, byRef);
  Value *backward = WB.CreateICmpSLT(incVal, zero);
  Value *negInc = WB.CreateNeg(incVal);
  Value *absInc = WB.CreateSelect(backward, negInc, incVal);
  Value *step = WB.CreateMul(d, absInc);
  Value *skipFirst = WB.CreateICmpEQ(backward, opUpper);
  Value *dxOff = WB.CreateSelect(skipFirst, step, zero);
  Value *dxSub =
      lookup_with_layout(WB, fpType, nullptr, dx, one, dxOff, nullptr);
  abi.call(WB, "axpy", 0, lead, {blasN, alpha, tmpSub, blasOne, dxSub, incdx});
  abi.freeTmp(WB, tmp);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

/// Emits the CPU loop for complex `callTriRank1Update`: accumulates
/// `effAlpha * conj?(q[col]) * conj?(p[shift..])` into each contiguous slice
/// of the referenced triangle of `dA`.
static void emitTriRank1ComplexLoopCPU(
    IRBuilder<> &WB, const BlasHelperABI &abi, Value *lead, Value *nVal,
    Value *effN, Value *diagShift, Value *startsAtDiag, Value *effAlpha,
    Value *p, Value *blasIncp, Value *incpVal, Value *pNeg, Value *pAbsInc,
    Value *q, Value *incqVal, Value *qBase, Value *dA, Value *lddaVal,
    Value *blasOne, Value *scSlot, Value *scStorePtr, Align elemAlign,
    bool conjP, const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  BlasForLoop FL = beginBlasFor(WB, zero, effN, 1, tag);
  Value *t = FL.iv;
  Value *tPlusDiag = WB.CreateAdd(t, diagShift);
  Value *col = WB.CreateSelect(startsAtDiag, t, tPlusDiag, "col");
  Value *shift = WB.CreateSelect(startsAtDiag, tPlusDiag, zero, "shift");
  Value *lenFromDiag = WB.CreateSub(effN, t);
  Value *lenToDiag = WB.CreateAdd(t, one);
  Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
  Value *colStep = WB.CreateMul(col, incqVal);
  Value *qOff = WB.CreateAdd(qBase, colStep);
  Value *qPtr = lookup_with_layout(WB, fpType, nullptr, q, one, qOff, nullptr);
  Value *qElem =
      WB.CreateAlignedLoad(fpType, asBlasElemPtr(WB, qPtr, fpType), elemAlign);
  Value *sc = emitBlasComplexMul(WB, effAlpha, qElem, /*conjA=*/false,
                                 /*conjB=*/!conjP);
  Value *scArg = sc;
  if (scSlot) {
    WB.CreateAlignedStore(sc, scStorePtr, elemAlign);
    scArg = scSlot;
  }
  Value *pOffPos = WB.CreateMul(shift, incpVal);
  Value *nMinusShift = WB.CreateSub(nVal, shift);
  Value *pNegCount = WB.CreateSub(nMinusShift, len);
  Value *pOffNeg = WB.CreateMul(pNegCount, pAbsInc);
  Value *pOff = WB.CreateSelect(pNeg, pOffNeg, pOffPos);
  Value *pSub = lookup_with_layout(WB, fpType, nullptr, p, one, pOff, nullptr);
  Value *dASub =
      lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, col);
  Value *blasLen = abi.intArg(WB, len, "len");
  if (conjP) {
    SmallVector<Value *, 7> caArgs;
    if (abi.cublas())
      caArgs.push_back(lead);
    caArgs.append({blasLen, scArg, pSub, blasIncp, dASub, blasOne});
    callConjAxpy(WB, abi.blas, abi.calledName, abi.blasFPType, abi.blasIntType,
                 abi.vecType, caArgs, {});
  } else {
    abi.call(WB, "axpy", 0, lead,
             {blasLen, scArg, pSub, blasIncp, dASub, blasOne});
  }
  endBlasFor(WB, FL);
}

void callTriRank1Update(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                        Type *blasFPType, Type *blasIntType, Type *vecType,
                        ArrayRef<Value *> args,
                        ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "TriRank1Update expects [layout/handle,] uplo, trans, diag, n, alpha, "
         "u, incu, v, incv, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_rank1_update", args, bundles,
                            cond, acc, /*mayAllocTmp=*/abi.onDevice());
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  const bool isComplex = isa<FixedVectorType>(fpType);
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *u = F->getArg(idx++);
  Value *incu = F->getArg(idx++);
  Value *v = F->getArg(idx++);
  Value *incv = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *nonunit = is_nonunit(EB, diag, byRef, cublas);
  Value *diagShift = EB.CreateSelect(nonunit, zero, one, "diag.shift");
  Value *effN = EB.CreateSub(nVal, diagShift, "n.eff");
  EB.CreateCondBr(EB.CreateICmpSLE(effN, zero), exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *normal = is_normal(WB, trans, byRef, cublas);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *uCast = castToBlasType(WB, u, abi.vecType);
  Value *vCast = castToBlasType(WB, v, abi.vecType);
  Value *incuCast = castToBlasType(WB, incu, abi.blasIntType);
  Value *incvCast = castToBlasType(WB, incv, abi.blasIntType);

  if (abi.onDevice()) {
    // Accumulate into a zeroed device temporary via ger/gerc/geru, then add the
    // uplo triangle into dA so no device scalar is dereferenced on the host.
    Module &M = *F->getParent();
    Type *sizeTy = M.getDataLayout().getIntPtrType(Ctx);
    Value *nSize = WB.CreateZExtOrTrunc(nVal, sizeTy);
    Value *count = WB.CreateMul(nSize, nSize);
    BlasTmp tmp = abi.allocTmp(WB, count, "tmp_trsv_tri");
    uint64_t elemSize = M.getDataLayout().getTypeAllocSize(fpType);
    Value *bytes = WB.CreateMul(count, ConstantInt::get(sizeTy, elemSize));
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    Type *streamTy = getInt8PtrTy(Ctx);
    AllocaInst *streamSlot =
        AllocaB.CreateAlloca(streamTy, nullptr, "cublas.stream");
    WB.CreateStore(ConstantPointerNull::get(cast<PointerType>(streamTy)),
                   streamSlot);
    StringRef getStreamName = StringRef(abi.blas.suffix).contains("v2")
                                  ? "cublasGetStream_v2"
                                  : "cublasGetStream";
    FunctionType *gsFT = FunctionType::get(
        Type::getInt32Ty(Ctx), {lead->getType(), streamSlot->getType()}, false);
    WB.CreateCall(M.getOrInsertFunction(getStreamName, gsFT),
                  {lead, streamSlot});
    Value *stream = WB.CreateLoad(streamTy, streamSlot, "stream");
    FunctionType *msFT = FunctionType::get(
        Type::getInt32Ty(Ctx),
        {tmp.raw->getType(), Type::getInt32Ty(Ctx), sizeTy, streamTy}, false);
    WB.CreateCall(
        M.getOrInsertFunction("cudaMemsetAsync", msFT),
        {tmp.raw, ConstantInt::get(Type::getInt32Ty(Ctx), 0), bytes, stream});
    if (isComplex) {
      Value *conjT = is_conj_trans(WB, trans, byRef, cublas);
      Value *conjAlpha =
          emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
      BasicBlock *normBB = BasicBlock::Create(Ctx, "ger.n", F);
      BasicBlock *notNBB = BasicBlock::Create(Ctx, "ger.notn", F);
      BasicBlock *conjBB = BasicBlock::Create(Ctx, "ger.c", F);
      BasicBlock *transBB = BasicBlock::Create(Ctx, "ger.t", F);
      BasicBlock *afterGerBB = BasicBlock::Create(Ctx, "ger.done", F);
      WB.CreateCondBr(normal, normBB, notNBB);

      WB.SetInsertPoint(normBB);
      abi.call(WB, "gerc", 0, lead,
               {n, n, conjAlpha, uCast, incuCast, vCast, incvCast, tmp.arg, n});
      WB.CreateBr(afterGerBB);

      WB.SetInsertPoint(notNBB);
      WB.CreateCondBr(conjT, conjBB, transBB);

      WB.SetInsertPoint(conjBB);
      abi.call(WB, "gerc", 0, lead,
               {n, n, alpha, vCast, incvCast, uCast, incuCast, tmp.arg, n});
      WB.CreateBr(afterGerBB);

      WB.SetInsertPoint(transBB);
      Value *incvVal = load_if_ref(WB, intType, incvCast, byRef);
      BlasTmp vConj = abi.allocTmp(WB, nSize, "conj.v");
      emitBlasConjVecCopy(WB, abi, lead, n, nVal, vCast, incvCast, incvVal,
                          vConj.arg, "cv");
      abi.call(
          WB, "geru", 0, lead,
          {n, n, conjAlpha, vConj.arg, blasOne, uCast, incuCast, tmp.arg, n});
      abi.freeTmp(WB, vConj);
      WB.CreateBr(afterGerBB);

      WB.SetInsertPoint(afterGerBB);
    } else {
      Value *p = WB.CreateSelect(normal, uCast, vCast);
      Value *q = WB.CreateSelect(normal, vCast, uCast);
      Value *blasIncp = WB.CreateSelect(normal, incuCast, incvCast);
      Value *blasIncq = WB.CreateSelect(normal, incvCast, incuCast);
      abi.call(WB, "ger", 0, lead,
               {n, n, alpha, p, blasIncp, q, blasIncq, tmp.arg, n});
    }
    Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
    BlasForLoop AL = beginBlasFor(WB, zero, effN, 1, "add");
    Value *t = AL.iv;
    Value *tPlusDiag = WB.CreateAdd(t, diagShift);
    Value *col = WB.CreateSelect(lower, t, tPlusDiag, "col");
    Value *shift = WB.CreateSelect(lower, tPlusDiag, zero, "shift");
    Value *lenLower = WB.CreateSub(effN, t);
    Value *lenUpper = WB.CreateAdd(t, one);
    Value *len = WB.CreateSelect(lower, lenLower, lenUpper, "len");
    Value *blasLen = abi.intArg(WB, len, "len");
    Value *src =
        lookup_with_layout(WB, fpType, nullptr, tmp.arg, nVal, shift, col);
    Value *dst =
        lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, col);
    abi.call(WB, "axpy", 0, lead, {blasLen, fpOne, src, blasOne, dst, blasOne});
    endBlasFor(WB, AL);
    abi.freeTmp(WB, tmp);
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }

  // Update each contiguous slice of dA (columns if col-major, rows if
  // row-major) with a single axpy (or conj_axpy), avoiding any temporary
  // allocation. Viewing a row-major matrix as transposed col-major swaps u/v
  // and flips lower.
  Value *vecIsU = WB.CreateXor(normal, rowMajor);
  Value *p = WB.CreateSelect(vecIsU, uCast, vCast);
  Value *q = WB.CreateSelect(vecIsU, vCast, uCast);
  Value *blasIncp = WB.CreateSelect(vecIsU, incuCast, incvCast);
  Value *blasIncq = WB.CreateSelect(vecIsU, incvCast, incuCast);
  Value *incpVal = load_if_ref(WB, intType, blasIncp, byRef);
  Value *incqVal = load_if_ref(WB, intType, blasIncq, byRef);
  Value *pNeg = WB.CreateICmpSLT(incpVal, zero);
  Value *pAbsInc = WB.CreateSelect(pNeg, WB.CreateNeg(incpVal), incpVal);
  Value *qNeg = WB.CreateICmpSLT(incqVal, zero);
  Value *oneMinusN = WB.CreateSub(one, nVal);
  Value *qNegBase = WB.CreateMul(oneMinusN, incqVal);
  Value *qBase = WB.CreateSelect(qNeg, qNegBase, zero);
  Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *scSlot =
      (abi.blasFPType != fpType)
          ? castToBlasType(
                WB, AllocaB.CreateAlloca(fpType, nullptr, "tri.rank1.alpha"),
                abi.blasFPType)
          : nullptr;
  Value *scStorePtr =
      scSlot ? castToBlasType(WB, scSlot, getUnqual(fpType)) : nullptr;

  if (isComplex) {
    // 'N': conj(alpha)*u*v^H, 'C': alpha*v*u^H, 'T': conj(alpha)*conj(v)*u^T.
    // Hence v is conjugated iff !conjT, and p is conjugated iff vecIsU==conjT.
    Value *conjT = is_conj_trans(WB, trans, byRef, cublas);
    Value *conjAlpha = emitBlasConj(WB, alphaVal);
    Value *effAlpha = WB.CreateSelect(conjT, alphaVal, conjAlpha, "eff.alpha");
    Value *conjP = WB.CreateICmpEQ(vecIsU, conjT, "conj.p");
    const Align elemAlign = F->getParent()->getDataLayout().getABITypeAlign(
        fpType->getScalarType());
    BasicBlock *conjPBB = BasicBlock::Create(Ctx, "conjp", F);
    BasicBlock *conjQBB = BasicBlock::Create(Ctx, "conjq", F);
    WB.CreateCondBr(conjP, conjPBB, conjQBB);

    WB.SetInsertPoint(conjPBB);
    emitTriRank1ComplexLoopCPU(WB, abi, lead, nVal, effN, diagShift,
                               startsAtDiag, effAlpha, p, blasIncp, incpVal,
                               pNeg, pAbsInc, q, incqVal, qBase, dA, lddaVal,
                               blasOne, scSlot, scStorePtr, elemAlign,
                               /*conjP=*/true, "add.cp");
    WB.CreateBr(exit);

    WB.SetInsertPoint(conjQBB);
    emitTriRank1ComplexLoopCPU(WB, abi, lead, nVal, effN, diagShift,
                               startsAtDiag, effAlpha, p, blasIncp, incpVal,
                               pNeg, pAbsInc, q, incqVal, qBase, dA, lddaVal,
                               blasOne, scSlot, scStorePtr, elemAlign,
                               /*conjP=*/false, "add.cq");
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }

  emitBlasLoop(WB, effN, "add", [&](Value *t) {
    Value *col =
        WB.CreateSelect(startsAtDiag, t, WB.CreateAdd(t, diagShift), "col");
    Value *shift = WB.CreateSelect(startsAtDiag, WB.CreateAdd(t, diagShift),
                                   zero, "shift");
    Value *lenFromDiag = WB.CreateSub(effN, t);
    Value *lenToDiag = WB.CreateAdd(t, one);
    Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
    Value *qOff = WB.CreateAdd(qBase, WB.CreateMul(col, incqVal));
    Value *qPtr =
        lookup_with_layout(WB, fpType, nullptr, q, one, qOff, nullptr);
    Value *qElem = load_if_ref(WB, fpType, qPtr, /*byRef=*/true);
    Value *sc = WB.CreateFMul(alphaVal, qElem);
    Value *scArg = sc;
    if (scSlot) {
      WB.CreateStore(sc, scStorePtr);
      scArg = scSlot;
    }
    Value *pOffPos = WB.CreateMul(shift, incpVal);
    Value *pOffNeg =
        WB.CreateMul(WB.CreateSub(WB.CreateSub(nVal, shift), len), pAbsInc);
    Value *pOff = WB.CreateSelect(pNeg, pOffNeg, pOffPos);
    Value *pSub =
        lookup_with_layout(WB, fpType, nullptr, p, one, pOff, nullptr);
    Value *dASub =
        lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, col);
    Value *blasLen = abi.intArg(WB, len, "len");
    abi.call(WB, "axpy", 0, lead,
             {blasLen, scArg, pSub, blasIncp, dASub, blasOne});
  });

  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callMatZero(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                 Type *blasFPType, Type *blasIntType, Type *vecType,
                 ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                 Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 5 &&
         "MatZero expects [layout/handle,] uplo, m, n, Y, ldy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 6> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, BlasArgAccess::WriteOnly, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_mat_zero", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *Y = F->getArg(idx++);
  Value *ldy = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  EB.CreateCondBr(EB.CreateOr(mEmpty, nEmpty), exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = nullptr;
  Value *upper = nullptr;
  if (abi.cublas() && !byRef) {
    // CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1; any other value
    // (such as CUBLAS_FILL_MODE_FULL = 2) selects all of Y.
    Type *uploTy = uplo->getType();
    lower = WB.CreateICmpEQ(uplo, ConstantInt::get(uploTy, 0));
    upper = WB.CreateICmpEQ(uplo, ConstantInt::get(uploTy, 1));
  } else {
    Value *uploVal = load_if_ref(WB, Type::getInt8Ty(Ctx), uplo, byRef);
    Type *uploTy = uploVal->getType();
    auto isUplo = [&](char upperChar, unsigned cblasEnum) {
      Value *isLo =
          WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, upperChar + 32));
      Value *isUp =
          WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, upperChar));
      Value *res = WB.CreateOr(isUp, isLo);
      // Only match CBLAS_UPLO enum values (121='y', 122='z') when passed as a
      // wider integer; an i8 'y' or 'z' is an ordinary LAPACK general uplo.
      if (!byRef && !uploTy->isIntegerTy(8)) {
        Value *isEnum =
            WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, cblasEnum));
        res = WB.CreateOr(res, isEnum);
      }
      return res;
    };
    lower = isUplo('L', 122);
    upper = isUplo('U', 121);
  }
  Value *inner = WB.CreateSelect(rowMajor, nVal, mVal, "inner");
  Value *outer = WB.CreateSelect(rowMajor, mVal, nVal, "outer");
  // In column-major, lower column j starts at row j and upper column j ends
  // at row j. Row-major swaps the two. Any other uplo selects all of Y.
  Value *startsAtDiag =
      WB.CreateSelect(rowMajor, upper, lower, "starts.at.diag");
  Value *endsAtDiag = WB.CreateSelect(rowMajor, lower, upper, "ends.at.diag");
  Value *ldyVal = load_if_ref(WB, intType, ldy, byRef);
  if (abi.onDevice()) {
    // geam does not read a matrix whose scalar is zero.
    Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
    Value *full = WB.CreateNot(WB.CreateOr(startsAtDiag, endsAtDiag));
    BasicBlock *fullBB = BasicBlock::Create(Ctx, "zero.full", F);
    BasicBlock *triBB = BasicBlock::Create(Ctx, "zero.tri", F);
    WB.CreateCondBr(full, fullBB, triBB);

    WB.SetInsertPoint(fullBB);
    abi.geam(WB, lead, m, n, fpZero, Y, ldy, fpZero, Y, ldy, Y, ldy);
    WB.CreateBr(exit);

    WB.SetInsertPoint(triBB);
    Value *blasOne = abi.intArg(WB, one, "one");
    Value *minDim =
        WB.CreateSelect(WB.CreateICmpSLT(outer, inner), outer, inner);
    Value *loopOuter =
        WB.CreateSelect(startsAtDiag, minDim, outer, "loop.outer");
    emitBlasLoop(WB, loopOuter, "zero", [&](Value *j) {
      Value *next = WB.CreateAdd(j, one);
      Value *end = WB.CreateSelect(WB.CreateICmpSLT(next, inner), next, inner);
      Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
      Value *len =
          WB.CreateSelect(startsAtDiag, WB.CreateSub(inner, j), end, "len");
      Value *Yj = lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, shift, j);
      Value *blasLen = abi.intArg(WB, len, "len");
      abi.geam(WB, lead, blasLen, blasOne, fpZero, Yj, blasLen, fpZero, Yj,
               blasLen, Yj, blasLen);
    });
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }
  // Collapse a contiguous full matrix into a single memset.
  Value *smul =
      WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = WB.CreateExtractValue(smul, 0);
  Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
  Value *full = WB.CreateNot(WB.CreateOr(startsAtDiag, endsAtDiag));
  Value *fullContig =
      WB.CreateAnd(full, WB.CreateAnd(fits, WB.CreateICmpEQ(ldyVal, inner)));
  Value *effInner = WB.CreateSelect(fullContig, total, inner, "eff.inner");
  Value *effOuter = WB.CreateSelect(fullContig, one, outer, "eff.outer");
  // When slices start on the diagonal, columns/rows with j >= inner are empty.
  Value *minDim = WB.CreateSelect(WB.CreateICmpSLT(outer, inner), outer, inner);
  Value *loopOuter =
      WB.CreateSelect(startsAtDiag, minDim, effOuter, "loop.outer");
  emitBlasLoop(WB, loopOuter, "zero", [&](Value *j) {
    // The matrix need not be square, so clamp end to the inner dimension.
    Value *next = WB.CreateAdd(j, one);
    Value *end = WB.CreateSelect(WB.CreateICmpSLT(next, inner), next, inner);
    Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
    Value *endOrFull = WB.CreateSelect(endsAtDiag, end, effInner);
    Value *rem = WB.CreateSub(inner, j);
    Value *len = WB.CreateSelect(startsAtDiag, rem, endOrFull, "len");
    Value *Yj = lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, shift, j);
    emitBlasZero(WB, fpType, Yj, len);
  });
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callLacpyRev(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 7 &&
         "LacpyRev expects [layout/handle,] uplo, m, n, dA, ldda, dB, lddb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 8> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, S, S, BlasArgAccess::ReadWrite, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_lacpy_rev", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  const DataLayout &DL = F->getParent()->getDataLayout();
  const Align elemAlign = DL.getABITypeAlign(fpType->getScalarType());
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  EB.CreateCondBr(EB.CreateOr(mEmpty, nEmpty), exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = nullptr;
  Value *upper = nullptr;
  if (abi.cublas() && !byRef) {
    // CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1; any other value
    // (such as CUBLAS_FILL_MODE_FULL = 2) selects the full matrix.
    Type *uploTy = uplo->getType();
    lower = WB.CreateICmpEQ(uplo, ConstantInt::get(uploTy, 0));
    upper = WB.CreateICmpEQ(uplo, ConstantInt::get(uploTy, 1));
  } else {
    Value *uploVal = load_if_ref(WB, Type::getInt8Ty(Ctx), uplo, byRef);
    Type *uploTy = uploVal->getType();
    auto isUplo = [&](char upperChar, unsigned cblasEnum) {
      Value *isUp =
          WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, upperChar));
      Value *isLo =
          WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, upperChar + 32));
      Value *res = WB.CreateOr(isUp, isLo);
      if (!byRef && !uploTy->isIntegerTy(8)) {
        Value *isEnum =
            WB.CreateICmpEQ(uploVal, ConstantInt::get(uploTy, cblasEnum));
        res = WB.CreateOr(res, isEnum);
      }
      return res;
    };
    lower = isUplo('L', 122);
    upper = isUplo('U', 121);
  }
  Value *inner = WB.CreateSelect(rowMajor, nVal, mVal, "inner");
  Value *outer = WB.CreateSelect(rowMajor, mVal, nVal, "outer");
  Value *startsAtDiag =
      WB.CreateSelect(rowMajor, upper, lower, "starts.at.diag");
  Value *endsAtDiag = WB.CreateSelect(rowMajor, lower, upper, "ends.at.diag");
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);

  if (abi.onDevice()) {
    Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
    Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
    Value *isTri = WB.CreateOr(startsAtDiag, endsAtDiag);
    Value *full = WB.CreateNot(isTri);
    BasicBlock *fullBB = BasicBlock::Create(Ctx, "lacpy.full", F);
    BasicBlock *triBB = BasicBlock::Create(Ctx, "lacpy.tri", F);
    WB.CreateCondBr(full, fullBB, triBB);

    WB.SetInsertPoint(fullBB);
    abi.geam(WB, lead, m, n, fpOne, dA, ldda, fpOne, dB, lddb, dA, ldda);
    abi.geam(WB, lead, m, n, fpZero, dB, lddb, fpZero, dB, lddb, dB, lddb);
    WB.CreateBr(exit);

    WB.SetInsertPoint(triBB);
    Value *blasOne = abi.intArg(WB, one, "one");
    Value *lt = WB.CreateICmpSLT(outer, inner);
    Value *minDim = WB.CreateSelect(lt, outer, inner);
    Value *loopOuter =
        WB.CreateSelect(startsAtDiag, minDim, outer, "loop.outer");
    emitBlasLoop(WB, loopOuter, "lacpy.rev", [&](Value *j) {
      Value *next = WB.CreateAdd(j, one);
      Value *endCmp = WB.CreateICmpSLT(next, inner);
      Value *end = WB.CreateSelect(endCmp, next, inner);
      Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
      Value *rem = WB.CreateSub(inner, j);
      Value *len = WB.CreateSelect(startsAtDiag, rem, end, "len");
      Value *dAj =
          lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, j);
      Value *dBj =
          lookup_with_layout(WB, fpType, nullptr, dB, lddbVal, shift, j);
      Value *blasLen = abi.intArg(WB, len, "len");
      abi.call(WB, "axpy", 0, lead,
               {blasLen, fpOne, dBj, blasOne, dAj, blasOne});
      abi.geam(WB, lead, blasLen, blasOne, fpZero, dBj, blasLen, fpZero, dBj,
               blasLen, dBj, blasLen);
    });
    WB.CreateBr(exit);
    ReturnInst::Create(Ctx, exit);
    verifyBlasHelper(F);
    return;
  }

  // Collapse a contiguous full matrix into a single stride-1 pass.
  Value *smul =
      WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *total = WB.CreateExtractValue(smul, 0);
  Value *ovf = WB.CreateExtractValue(smul, 1);
  Value *fits = WB.CreateNot(ovf);
  Value *isTri = WB.CreateOr(startsAtDiag, endsAtDiag);
  Value *full = WB.CreateNot(isTri);
  Value *contigA = WB.CreateICmpEQ(lddaVal, inner);
  Value *contigB = WB.CreateICmpEQ(lddbVal, inner);
  Value *contigAB = WB.CreateAnd(contigA, contigB);
  Value *fitsContig = WB.CreateAnd(fits, contigAB);
  Value *fullContig = WB.CreateAnd(full, fitsContig);
  Value *effInner = WB.CreateSelect(fullContig, total, inner, "eff.inner");
  Value *effOuter = WB.CreateSelect(fullContig, one, outer, "eff.outer");
  // When slices start on the diagonal, columns/rows with j >= inner are empty.
  Value *lt = WB.CreateICmpSLT(outer, inner);
  Value *minDim = WB.CreateSelect(lt, outer, inner);
  Value *loopOuter =
      WB.CreateSelect(startsAtDiag, minDim, effOuter, "loop.outer");
  Value *dAPtr = asBlasElemPtr(WB, dA, fpType);
  Value *dBPtr = asBlasElemPtr(WB, dB, fpType);
  Value *fpZero = Constant::getNullValue(fpType);
  emitBlasFor(WB, zero, loopOuter, 1, "lacpy.rev.j", [&](Value *j) {
    Value *next = WB.CreateAdd(j, one);
    Value *endCmp = WB.CreateICmpSLT(next, inner);
    Value *end = WB.CreateSelect(endCmp, next, inner);
    Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
    Value *rem = WB.CreateSub(inner, j);
    Value *endOrFull = WB.CreateSelect(endsAtDiag, end, effInner);
    Value *len = WB.CreateSelect(startsAtDiag, rem, endOrFull, "len");
    Value *aColOff = WB.CreateMul(j, lddaVal);
    Value *aOff = WB.CreateAdd(shift, aColOff);
    Value *bColOff = WB.CreateMul(j, lddbVal);
    Value *bOff = WB.CreateAdd(shift, bColOff);
    Value *dAj = WB.CreateInBoundsGEP(fpType, dAPtr, aOff);
    Value *dBj = WB.CreateInBoundsGEP(fpType, dBPtr, bOff);
    emitBlasLoop(WB, len, "lacpy.rev.i", [&](Value *i) {
      Value *dstElem = WB.CreateInBoundsGEP(fpType, dAj, i);
      Value *srcElem = WB.CreateInBoundsGEP(fpType, dBj, i);
      Value *srcVal = WB.CreateAlignedLoad(fpType, srcElem, elemAlign);
      Value *dstVal = WB.CreateAlignedLoad(fpType, dstElem, elemAlign);
      Value *sum = WB.CreateFAdd(dstVal, srcVal);
      WB.CreateAlignedStore(sum, dstElem, elemAlign);
      WB.CreateAlignedStore(fpZero, srcElem, elemAlign);
    });
  });
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriMatAxpby(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                     Type *blasFPType, Type *blasIntType, Type *vecType,
                     ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                     Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  // Without alpha, X, and ldx this scales tri(Y); without beta it accumulates
  // alpha * tri(X) into tri(Y) without scaling Y.
  const size_t nArgs = args.size() - off;
  const bool hasX = nArgs != 5;
  const bool hasBeta = nArgs != 7;
  assert((nArgs == 5 || nArgs == 7 || nArgs == 8) &&
         "TriMatAxpby expects [layout/handle,] uplo, n, [alpha, X, ldx,] "
         "[beta,] Y, ldy");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S});
  if (hasX)
    acc.append({SF, BlasArgAccess::ReadOnly, S});
  if (hasBeta)
    acc.push_back(SF);
  acc.append({BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_mat_axpby", args, bundles,
                            cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = hasX ? F->getArg(idx++) : nullptr;
  Value *X = hasX ? F->getArg(idx++) : nullptr;
  Value *ldx = hasX ? F->getArg(idx++) : nullptr;
  Value *beta = hasBeta ? F->getArg(idx++) : nullptr;
  Value *Y = F->getArg(idx++);
  Value *ldy = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *empty = EB.CreateICmpSLE(nVal, zero);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  // In column-major, lower column j starts at row j (length n - j) and upper
  // column j starts at row 0 (length j + 1). Row-major swaps the two.
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *ldxVal = hasX ? load_if_ref(WB, intType, ldx, byRef) : nullptr;
  Value *ldyVal = load_if_ref(WB, intType, ldy, byRef);
  Value *blasOne = abi.intArg(WB, one, "one");
  enum class Scale { None, Zero, Scal };
  auto emitLoop = [&](StringRef name, Scale scale, bool doAxpy) {
    emitBlasLoop(WB, nVal, name, [&](Value *j) {
      Value *rem = WB.CreateSub(nVal, j);
      Value *inc = WB.CreateAdd(j, one);
      Value *len = WB.CreateSelect(startsAtDiag, rem, inc, "len");
      Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
      Value *Yj = lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, shift, j);
      Value *blasLen = (scale == Scale::Scal || doAxpy)
                           ? abi.intArg(WB, len, "len")
                           : nullptr;
      if (scale == Scale::Scal)
        abi.call(WB, "scal", 0, lead, {blasLen, beta, Yj, blasOne});
      else if (scale == Scale::Zero)
        emitBlasZero(WB, fpType, Yj, len);
      if (!doAxpy)
        return;
      Value *Xj = lookup_with_layout(WB, fpType, nullptr, X, ldxVal, shift, j);
      abi.call(WB, "axpy", 0, lead, {blasLen, alpha, Xj, blasOne, Yj, blasOne});
    });
  };
  auto emitAxpyLoop = [&](StringRef name) {
    if (!abi.onDevice()) {
      Value *alphaVal =
          load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
      Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
      BasicBlock *doAxpyBB = BasicBlock::Create(Ctx, name + ".axpy", F);
      WB.CreateCondBr(alphaZero, exit, doAxpyBB);
      WB.SetInsertPoint(doAxpyBB);
    }
    emitLoop(name, Scale::None, /*doAxpy=*/true);
  };
  if (!hasBeta) {
    emitAxpyLoop("loop");
  } else if (abi.onDevice()) {
    // geam does not read a matrix whose scalar is zero, so beta == 0 clears
    // tri(Y) without propagating NaNs and fuses alpha * tri(X) when present.
    Value *geamAlpha = hasX ? alpha : abi.fpArg(WB, 0.0, "fp.zero");
    emitBlasLoop(WB, nVal, "loop", [&](Value *j) {
      Value *rem = WB.CreateSub(nVal, j);
      Value *inc = WB.CreateAdd(j, one);
      Value *len = WB.CreateSelect(startsAtDiag, rem, inc, "len");
      Value *shift = WB.CreateSelect(startsAtDiag, j, zero, "shift");
      Value *Yj = lookup_with_layout(WB, fpType, nullptr, Y, ldyVal, shift, j);
      Value *Xj =
          hasX ? lookup_with_layout(WB, fpType, nullptr, X, ldxVal, shift, j)
               : Yj;
      Value *blasLen = abi.intArg(WB, len, "len");
      abi.geam(WB, lead, blasLen, blasOne, geamAlpha, Xj, blasLen, beta, Yj,
               blasLen, Yj, blasLen);
    });
  } else {
    // When beta == 0, zero tri(Y) with memset so that NaNs in Y, which may be
    // uninitialized, are not propagated by scal(0, Y). When beta == 1, skip
    // scaling altogether.
    Value *betaVal = load_if_ref(WB, fpType, beta, abi.blasFPType != fpType);
    Value *isZero = isBlasFPConst(WB, fpType, betaVal, 0.0);
    BasicBlock *zeroBB = BasicBlock::Create(Ctx, "beta.zero", F);
    BasicBlock *nonZeroBB = BasicBlock::Create(Ctx, "beta.nonzero", F);
    BasicBlock *oneBB = hasX ? BasicBlock::Create(Ctx, "beta.one", F) : exit;
    BasicBlock *genBB = BasicBlock::Create(Ctx, "beta.gen", F);
    WB.CreateCondBr(isZero, zeroBB, nonZeroBB);

    WB.SetInsertPoint(zeroBB);
    emitLoop("zero", Scale::Zero, /*doAxpy=*/false);
    if (hasX)
      emitAxpyLoop("zero.add");
    WB.CreateBr(exit);

    WB.SetInsertPoint(nonZeroBB);
    Value *isOne = isBlasFPConst(WB, fpType, betaVal, 1.0);
    WB.CreateCondBr(isOne, oneBB, genBB);

    if (hasX) {
      WB.SetInsertPoint(oneBB);
      emitAxpyLoop("one.loop");
      WB.CreateBr(exit);
    }

    WB.SetInsertPoint(genBB);
    if (!hasX) {
      emitLoop("loop", Scale::Scal, /*doAxpy=*/false);
    } else {
      // When alpha == 0, skip axpy and only scale tri(Y).
      Value *alphaVal =
          load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
      Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
      BasicBlock *scalOnlyBB = BasicBlock::Create(Ctx, "gen.scal", F);
      BasicBlock *bothBB = BasicBlock::Create(Ctx, "gen.both", F);
      WB.CreateCondBr(alphaZero, scalOnlyBB, bothBB);

      WB.SetInsertPoint(scalOnlyBB);
      emitLoop("gen.scal", Scale::Scal, /*doAxpy=*/false);
      WB.CreateBr(exit);

      WB.SetInsertPoint(bothBB);
      emitLoop("loop", Scale::Scal, /*doAxpy=*/true);
    }
  }
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callSyrkRevA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "SyrkRevA expects [layout/handle,] uplo, trans, n, k, alpha, A, lda, "
         "dC, lddc, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S, BlasArgAccess::ReadWrite, S});
  const bool isComplex = isa<FixedVectorType>(abi.fpType);
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_syrk_rev_a", args, bundles, cond,
                            acc, /*mayAllocTmp=*/isComplex);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *k = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dC = F->getArg(idx++);
  Value *lddc = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *kVal = load_if_ref(EB, intType, k, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *kEmpty = EB.CreateICmpSLE(kVal, zero);
  Value *empty = EB.CreateOr(nEmpty, kEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  if (!abi.onDevice()) {
    Value *alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "alpha.nz", F);
    WB.CreateCondBr(alphaZero, exit, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Value *normal = is_normal(WB, trans, byRef, cublas);
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *side = WB.CreateSelect(normal, sideL, sideR, "side");
  Value *symmM = WB.CreateSelect(normal, n, k, "symm.m");
  Value *symmN = WB.CreateSelect(normal, k, n, "symm.n");
  Value *lddcVal = load_if_ref(WB, intType, lddc, byRef);
  Value *diagInc = WB.CreateAdd(lddcVal, one, "diag.inc");
  Value *blasDiagInc = abi.intArg(WB, diagInc, "diag.inc");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpTwo = abi.fpArg(WB, 2.0, "fp.two");
  Value *fpHalf = abi.fpArg(WB, 0.5, "fp.half");

  Value *effAlpha = alpha;
  Value *rhsMat = A;
  Value *rhsLd = lda;
  BlasTmp conjA;
  if (isComplex) {
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    effAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
    Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
    Value *nSz = WB.CreateZExtOrTrunc(nVal, sizeTy);
    Value *kSz = WB.CreateZExtOrTrunc(kVal, sizeTy);
    conjA = abi.allocTmp(WB, WB.CreateMul(nSz, kSz), "syrk.ca");
    Value *mVal = WB.CreateSelect(normal, nVal, kVal);
    Value *nMatVal = WB.CreateSelect(normal, kVal, nVal);
    Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
    Value *caLdVal = emitBlasConjMatCopy(WB, abi, lead, layout, mVal, nMatVal,
                                         A, ldaVal, conjA.arg, "ca");
    rhsLd = abi.intArg(WB, caLdVal, "ca.ld");
    rhsMat = conjA.arg;
  }

  // dC + dC^T equals the symmetric matrix stored in tri(dC) with its diagonal
  // doubled. Scale the diagonal by 2 around symm and restore it by 0.5 so that
  // the entire update stays in multi-threaded BLAS on both CPU and cuBLAS.
  abi.call(WB, "scal", 0, lead, {n, fpTwo, dC, blasDiagInc});
  abi.call(WB, "symm", 2, lead,
           {side, uplo, symmM, symmN, effAlpha, dC, lddc, rhsMat, rhsLd, fpOne,
            dA, ldda});
  abi.call(WB, "scal", 0, lead, {n, fpHalf, dC, blasDiagInc});
  if (isComplex)
    abi.freeTmp(WB, conjA);

  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

static constexpr int64_t kTriRankKNB = 128;

/// Returns (creating if needed) an internal non-inlined wrapper that allocates
/// a single stack-resident diagonal tile of size kTriRankKNB x kTriRankKNB and
/// invokes a recursive divide-and-conquer helper accumulating
/// alpha * op1 * op2^T (left) or alpha * op1^T * op2 (!left) into the uplo
/// triangle of dA.
static Function *getOrInsertTriRankKBlk(Module &M, const BlasHelperABI &abi,
                                        ArrayRef<Value *> args) {
  LLVMContext &Ctx = M.getContext();
  std::string suffix =
      "_" + abi.blas.prefix + abi.blas.floatType + abi.blas.suffix;
  if (startsWith(abi.calledName, "ejl")) {
    auto &&[ejlPrefix, ejlName, ejlPostfix] = tripleSplitDollar(abi.calledName);
    (void)ejlName;
    suffix += "_" + ejlPrefix.str() + "_" + ejlPostfix.str();
  }
  SmallVector<Type *, 20> blkTys;
  for (Value *v : args) {
    blkTys.push_back(v->getType());
    appendTypeKey(suffix, v->getType());
  }
  std::string blkName = "__enzyme_tri_rank_k_blk" + suffix;
  FunctionType *blkFT = FunctionType::get(Type::getVoidTy(Ctx), blkTys, false);
  Function *FBlk =
      cast<Function>(M.getOrInsertFunction(blkName, blkFT).getCallee());
  if (!FBlk->empty())
    return FBlk;

  const BlasArgAccess S =
      abi.byRef() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 20> blkAcc;
  if (abi.cblas())
    blkAcc.push_back(BlasArgAccess::Value);
  blkAcc.append({BlasArgAccess::Value, BlasArgAccess::Value,
                 BlasArgAccess::Value, BlasArgAccess::Value, S, SF,
                 BlasArgAccess::ReadOnly, S, BlasArgAccess::Value,
                 BlasArgAccess::ReadOnly, S, BlasArgAccess::Value,
                 BlasArgAccess::ReadWrite, S, BlasArgAccess::Value, S, S});
  FBlk->setLinkage(Function::LinkageTypes::InternalLinkage);
  FBlk->addFnAttr(Attribute::NoInline);
  setBlasHelperAttrs(FBlk, abi, blkAcc, /*mayAllocTmp=*/false,
                     /*isRecursive=*/false);

  // Recursive helper takes the same arguments plus the caller's diagTmp buffer.
  SmallVector<Type *, 21> recTys(blkTys.begin(), blkTys.end());
  recTys.push_back(abi.vecType);
  std::string recName = "__enzyme_tri_rank_k_rec" + suffix;
  FunctionType *recFT = FunctionType::get(Type::getVoidTy(Ctx), recTys, false);
  Function *FRec =
      cast<Function>(M.getOrInsertFunction(recName, recFT).getCallee());
  if (FRec->empty()) {
    FRec->setLinkage(Function::LinkageTypes::InternalLinkage);
    SmallVector<BlasArgAccess, 21> recAcc(blkAcc.begin(), blkAcc.end());
    recAcc.push_back(BlasArgAccess::ReadWrite);
    setBlasHelperAttrs(FRec, abi, recAcc, /*mayAllocTmp=*/false,
                       /*isRecursive=*/true);

    Type *fpType = abi.fpType;
    IntegerType *intType = abi.intType;
    const DataLayout &DL = M.getDataLayout();
    const Align elemAlign = DL.getABITypeAlign(fpType->getScalarType());
    Value *zero = ConstantInt::get(intType, 0);
    Value *one = ConstantInt::get(intType, 1);
    Value *nbConst = ConstantInt::get(intType, kTriRankKNB);

    unsigned idx = 0;
    Value *lead = abi.cblas() ? FRec->getArg(idx++) : nullptr;
    Value *layout = abi.cblas() ? lead : nullptr;
    Value *left = FRec->getArg(idx++);
    Value *lower = FRec->getArg(idx++);
    Value *startsAtDiag = FRec->getArg(idx++);
    Value *sz = FRec->getArg(idx++);
    Value *blasP = FRec->getArg(idx++);
    Value *alpha = FRec->getArg(idx++);
    Value *op1 = FRec->getArg(idx++);
    Value *ld1 = FRec->getArg(idx++);
    Value *ld1Val = FRec->getArg(idx++);
    Value *op2 = FRec->getArg(idx++);
    Value *ld2 = FRec->getArg(idx++);
    Value *ld2Val = FRec->getArg(idx++);
    Value *dA = FRec->getArg(idx++);
    Value *ldda = FRec->getArg(idx++);
    Value *lddaVal = FRec->getArg(idx++);
    Value *trans1 = FRec->getArg(idx++);
    Value *trans2 = FRec->getArg(idx++);
    Value *diagTmp = FRec->getArg(idx++);

    BasicBlock *entry = BasicBlock::Create(Ctx, "entry", FRec);
    BasicBlock *baseBB = BasicBlock::Create(Ctx, "base", FRec);
    BasicBlock *recBB = BasicBlock::Create(Ctx, "recurse", FRec);
    IRBuilder<> EB(entry);
    EB.CreateCondBr(EB.CreateICmpSLE(sz, nbConst), baseBB, recBB);

    // Base case (sz <= kTriRankKNB): single gemm into diagTmp + inline
    // stride-1 triangular accumulation into dA.
    IRBuilder<> BB(baseBB);
    Value *blasSz = abi.intArg(BB, sz, "sz");
    Value *fpZero = abi.fpArg(BB, 0.0, "fp.zero");
    abi.call(BB, "gemm", 2, lead,
             {trans1, trans2, blasSz, blasSz, blasP, alpha, op1, ld1, op2, ld2,
              fpZero, diagTmp, blasSz});
    Value *srcPtr = asBlasElemPtr(BB, diagTmp, fpType);
    Value *dstPtr = asBlasElemPtr(BB, dA, fpType);
    emitBlasFor(BB, zero, sz, 1, "trk.add.t", [&](Value *t) {
      Value *lenFromDiag = BB.CreateSub(sz, t);
      Value *lenToDiag = BB.CreateAdd(t, one);
      Value *len = BB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
      Value *shift = BB.CreateSelect(startsAtDiag, t, zero, "shift");
      Value *tSz = BB.CreateMul(t, sz);
      Value *srcOff = BB.CreateAdd(shift, tSz);
      Value *tLd = BB.CreateMul(t, lddaVal);
      Value *dstOff = BB.CreateAdd(shift, tLd);
      Value *srcBase = BB.CreateInBoundsGEP(fpType, srcPtr, srcOff);
      Value *dstBase = BB.CreateInBoundsGEP(fpType, dstPtr, dstOff);
      IRBuilder<>::FastMathFlagGuard FMFG(BB);
      BB.setFastMathFlags(getFast());
      emitBlasLoop(BB, len, "trk.add.i", [&](Value *i) {
        Value *sElemPtr = BB.CreateInBoundsGEP(fpType, srcBase, i);
        Value *sElem = BB.CreateAlignedLoad(fpType, sElemPtr, elemAlign);
        Value *dElemPtr = BB.CreateInBoundsGEP(fpType, dstBase, i);
        Value *dElem = BB.CreateAlignedLoad(fpType, dElemPtr, elemAlign);
        Value *sum = BB.CreateFAdd(dElem, sElem);
        BB.CreateAlignedStore(sum, dElemPtr, elemAlign);
      });
    });
    BB.CreateRetVoid();

    // Recursive case (sz > kTriRankKNB): split sz = m1 + m2, perform one
    // large off-diagonal gemm, and recurse on both diagonal sub-triangles.
    IRBuilder<> RB(recBB);
    auto lookupOp = [&](Value *base, Value *ld, Value *pos) {
      Value *r = RB.CreateSelect(left, pos, zero);
      Value *c = RB.CreateSelect(left, zero, pos);
      return lookup_with_layout(RB, fpType, layout, base, ld, r, c);
    };
    Value *m1 = RB.CreateLShr(sz, one, "m1");
    Value *m2 = RB.CreateSub(sz, m1, "m2");
    Value *op1R = lookupOp(op1, ld1Val, m1);
    Value *op2R = lookupOp(op2, ld2Val, m1);
    Value *blasM1 = abi.intArg(RB, m1, "m1");
    Value *blasM2 = abi.intArg(RB, m2, "m2");
    Value *fpOne = abi.fpArg(RB, 1.0, "fp.one");
    Value *gmM = RB.CreateSelect(lower, blasM2, blasM1);
    Value *gmN = RB.CreateSelect(lower, blasM1, blasM2);
    Value *gmA = RB.CreateSelect(lower, op1R, op1);
    Value *gmB = RB.CreateSelect(lower, op2, op2R);
    Value *offR = RB.CreateSelect(lower, m1, zero);
    Value *offC = RB.CreateSelect(lower, zero, m1);
    Value *dAOff =
        lookup_with_layout(RB, fpType, layout, dA, lddaVal, offR, offC);
    abi.call(RB, "gemm", 2, lead,
             {trans1, trans2, gmM, gmN, blasP, alpha, gmA, ld1, gmB, ld2, fpOne,
              dAOff, ldda});

    auto emitRecCall = [&](Value *subSz, Value *subOp1, Value *subOp2,
                           Value *subDA) {
      SmallVector<Value *, 21> recArgs;
      if (abi.cblas())
        recArgs.push_back(lead);
      recArgs.append({left, lower, startsAtDiag, subSz, blasP, alpha, subOp1,
                      ld1, ld1Val, subOp2, ld2, ld2Val, subDA, ldda, lddaVal,
                      trans1, trans2, diagTmp});
      RB.CreateCall(FRec, recArgs);
    };
    emitRecCall(m1, op1, op2, dA);
    Value *dA11 = lookup_with_layout(RB, fpType, layout, dA, lddaVal, m1, m1);
    emitRecCall(m2, op1R, op2R, dA11);
    RB.CreateRetVoid();
    verifyBlasHelper(FRec);
  }

  BasicBlock *blkEntry = BasicBlock::Create(Ctx, "entry", FBlk);
  IRBuilder<> BB(blkEntry);
  AllocaInst *diagTmp =
      BB.CreateAlloca(ArrayType::get(abi.fpType, kTriRankKNB * kTriRankKNB),
                      nullptr, "trk.diag.tmp");
  diagTmp->setAlignment(Align(16));
  Value *diagTmpArg = castToBlasType(BB, diagTmp, abi.vecType);
  SmallVector<Value *, 21> recArgs;
  for (Argument &arg : FBlk->args())
    recArgs.push_back(&arg);
  recArgs.push_back(diagTmpArg);
  BB.CreateCall(FRec, recArgs);
  BB.CreateRetVoid();
  verifyBlasHelper(FBlk);
  return FBlk;
}

/// Emits the CPU `p == 1` loop for complex `emitTriRankKUpdate`: accumulates
/// `alphaVal * conj?(scalar[t]) * conj?(vec[shift..])` along each slice of
/// `dASub`.
static void emitTriRankKRank1ComplexCPU(
    IRBuilder<> &WB, const BlasHelperABI &abi, Value *lead, Value *layout,
    Value *left, Value *startsAtDiag, Value *effK, Value *alphaVal,
    Value *scalarBase, Value *scalarLd, Value *vecBase, Value *vecLd,
    Value *blasIncx, Value *dASub, Value *lddaVal, Value *blasOne,
    IRBuilder<> &AllocaB, Align elemAlign, bool vecIsConj, const Twine &tag) {
  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  BlasForLoop FL = beginBlasFor(WB, zero, effK, 1, tag);
  Value *t = FL.iv;
  Value *shift = WB.CreateSelect(startsAtDiag, t, zero, "shift");
  Value *lenFromDiag = WB.CreateSub(effK, t);
  Value *lenToDiag = WB.CreateAdd(t, one);
  Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
  Value *sr = WB.CreateSelect(left, t, zero);
  Value *scIdx = WB.CreateSelect(left, zero, t);
  Value *sPtr =
      lookup_with_layout(WB, fpType, layout, scalarBase, scalarLd, sr, scIdx);
  Value *sVal =
      WB.CreateAlignedLoad(fpType, asBlasElemPtr(WB, sPtr, fpType), elemAlign);
  Value *scaled = emitBlasComplexMul(WB, alphaVal, sVal, /*conjA=*/false,
                                     /*conjB=*/!vecIsConj);
  Value *blasScaled =
      to_blas_fp_callconv(WB, scaled, /*byRef=*/abi.blasFPType != fpType,
                          abi.blasFPType, AllocaB, "r1.scale");
  Value *xr = WB.CreateSelect(left, shift, zero);
  Value *xc = WB.CreateSelect(left, zero, shift);
  Value *xPtr = lookup_with_layout(WB, fpType, layout, vecBase, vecLd, xr, xc);
  Value *yPtr =
      lookup_with_layout(WB, fpType, nullptr, dASub, lddaVal, shift, t);
  Value *blasLen = abi.intArg(WB, len, "len");
  if (vecIsConj) {
    SmallVector<Value *, 7> caArgs;
    if (abi.cublas())
      caArgs.push_back(lead);
    caArgs.append({blasLen, blasScaled, xPtr, blasIncx, yPtr, blasOne});
    callConjAxpy(WB, abi.blas, abi.calledName, abi.blasFPType, abi.blasIntType,
                 abi.vecType, caArgs, {});
  } else {
    abi.call(WB, "axpy", 0, lead,
             {blasLen, blasScaled, xPtr, blasIncx, yPtr, blasOne});
  }
  endBlasFor(WB, FL);
}

/// Accumulates alpha * op1 * op2^H (left) or alpha * op1^H * op2 (!left) into
/// the uplo triangle of k x k matrix dA, shifted by diagShift (0 or 1) to skip
/// a unit diagonal. On complex types, if \p conjOut is non-null and holds at
/// runtime, conjugates the accumulated update (yielding conj(alpha * ...)).
/// Leaves \p WB positioned in a continuation block.
static void emitTriRankKUpdate(IRBuilder<> &WB, const BlasHelperABI &abi,
                               Value *lead, Value *left, Value *lower,
                               Value *diagShift, Value *kVal, Value *pVal,
                               Value *alpha, Value *op1, Value *ld1,
                               Value *ld1Val, Value *op2, Value *ld2,
                               Value *ld2Val, Value *dA, Value *ldda,
                               Value *lddaVal, Type *flagTy,
                               Value *conjOut = nullptr) {
  LLVMContext &Ctx = WB.getContext();
  Function *F = WB.GetInsertBlock()->getParent();
  Type *fpType = abi.fpType;
  const bool isComplex = isa<FixedVectorType>(fpType);
  IntegerType *intType = abi.intType;
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *effK = WB.CreateSub(kVal, diagShift, "k.eff");
  Value *kEmpty = WB.CreateICmpSLE(effK, zero);
  Value *pEmpty = WB.CreateICmpSLE(pVal, zero);
  Value *empty = WB.CreateOr(kEmpty, pEmpty);
  BasicBlock *workBB = BasicBlock::Create(Ctx, "trk.work", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, "trk.done", F);
  WB.CreateCondBr(empty, doneBB, workBB);

  WB.SetInsertPoint(workBB);
  Value *alphaVal = nullptr;
  if (!abi.onDevice()) {
    alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *nzBB = BasicBlock::Create(Ctx, "trk.nz", F);
    WB.CreateCondBr(alphaZero, doneBB, nzBB);
    WB.SetInsertPoint(nzBB);
  }

  Value *rowMajor =
      layout ? WB.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : WB.getFalse();
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *rowShift = WB.CreateSelect(lower, diagShift, zero);
  Value *colShift = WB.CreateSelect(lower, zero, diagShift);
  auto lookupOp = [&](Value *base, Value *ld, Value *idx) {
    Value *r = WB.CreateSelect(left, idx, zero);
    Value *c = WB.CreateSelect(left, zero, idx);
    return lookup_with_layout(WB, fpType, layout, base, ld, r, c);
  };
  Value *dASub =
      lookup_with_layout(WB, fpType, layout, dA, lddaVal, rowShift, colShift);
  Value *op1Sub = lookupOp(op1, ld1Val, rowShift);
  Value *op2Sub = lookupOp(op2, ld2Val, colShift);
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
  Value *transN = isComplex ? abi.transCharArg(WB, flagTy, 'N')
                            : abi.transArg(WB, flagTy, /*isTrans=*/false);
  Value *transH = isComplex ? abi.transCharArg(WB, flagTy, 'C')
                            : abi.transArg(WB, flagTy, /*isTrans=*/true);
  Value *trans1 = WB.CreateSelect(left, transN, transH, "trans1");
  Value *trans2 = WB.CreateSelect(left, transH, transN, "trans2");
  Value *blasP = abi.intArg(WB, pVal, "p");

  if (abi.onDevice()) {
    Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
    Value *kSz = WB.CreateZExtOrTrunc(effK, sizeTy);
    Value *kSq = WB.CreateMul(kSz, kSz);
    BlasTmp tri = abi.allocTmp(WB, kSq, "tmp_trk");
    Value *blasK = abi.intArg(WB, effK, "k.eff");
    abi.call(WB, "gemm", 2, lead,
             {trans1, trans2, blasK, blasK, blasP, alpha, op1Sub, ld1, op2Sub,
              ld2, fpZero, tri.arg, blasK});
    if (isComplex && conjOut && !isKnownFalse(conjOut)) {
      BasicBlock *conjBB = BasicBlock::Create(Ctx, "trk.gpu.conj", F);
      BasicBlock *gpuAddBB = BasicBlock::Create(Ctx, "trk.gpu.add", F);
      WB.CreateCondBr(conjOut, conjBB, gpuAddBB);
      WB.SetInsertPoint(conjBB);
      emitBlasConjTriInPlace(WB, abi, lead, /*layout=*/nullptr, lower,
                             /*diagShift=*/zero, effK, tri.arg, effK,
                             "trk.gconj");
      WB.CreateBr(gpuAddBB);
      WB.SetInsertPoint(gpuAddBB);
    }
    BlasForLoop AL = beginBlasFor(WB, zero, effK, 1, "trk.add");
    Value *t = AL.iv;
    Value *shift = WB.CreateSelect(startsAtDiag, t, zero, "shift");
    Value *lenFromDiag = WB.CreateSub(effK, t);
    Value *lenToDiag = WB.CreateAdd(t, one);
    Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
    Value *blasLen = abi.intArg(WB, len, "len");
    Value *src =
        lookup_with_layout(WB, fpType, nullptr, tri.arg, effK, shift, t);
    Value *dst =
        lookup_with_layout(WB, fpType, nullptr, dASub, lddaVal, shift, t);
    abi.call(WB, "axpy", 0, lead, {blasLen, fpOne, src, blasOne, dst, blasOne});
    endBlasFor(WB, AL);
    abi.freeTmp(WB, tri);
    WB.CreateBr(doneBB);
    WB.SetInsertPoint(doneBB);
    return;
  }

  const bool hasConjOut = isComplex && conjOut && !isKnownFalse(conjOut);
  BasicBlock *rank1BB = BasicBlock::Create(Ctx, "trk.r1", F);
  BasicBlock *blkBB = BasicBlock::Create(Ctx, "trk.blk", F);
  WB.CreateCondBr(WB.CreateICmpEQ(pVal, one), rank1BB, blkBB);

  // p == 1 fast path: contiguous stride-1 axpy (or conj_axpy) updates along
  // dASub. When conjOut holds, conjugating alpha and flipping vecIsConj avoids
  // two full passes over dA.
  WB.SetInsertPoint(rank1BB);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *scalarBase = WB.CreateSelect(rowMajor, op1Sub, op2Sub);
  Value *scalarLd = WB.CreateSelect(rowMajor, ld1Val, ld2Val);
  Value *vecBase = WB.CreateSelect(rowMajor, op2Sub, op1Sub);
  Value *vecLd = WB.CreateSelect(rowMajor, ld2Val, ld1Val);
  Value *incx = WB.CreateSelect(WB.CreateICmpNE(left, rowMajor), one, vecLd);
  Value *blasIncx = abi.intArg(WB, incx, "incx");
  if (isComplex) {
    const Align elemAlign = F->getParent()->getDataLayout().getABITypeAlign(
        fpType->getScalarType());
    Value *r1Alpha = hasConjOut
                         ? WB.CreateSelect(conjOut, emitBlasConj(WB, alphaVal),
                                           alphaVal, "r1.alpha")
                         : alphaVal;
    Value *baseVecConj = WB.CreateICmpEQ(left, rowMajor, "vec.is.conj");
    Value *vecIsConj =
        hasConjOut ? WB.CreateXor(baseVecConj, conjOut, "vec.is.conj.eff")
                   : baseVecConj;
    BasicBlock *vConjBB = BasicBlock::Create(Ctx, "trk.r1.vc", F);
    BasicBlock *sConjBB = BasicBlock::Create(Ctx, "trk.r1.sc", F);
    WB.CreateCondBr(vecIsConj, vConjBB, sConjBB);

    WB.SetInsertPoint(vConjBB);
    emitTriRankKRank1ComplexCPU(WB, abi, lead, layout, left, startsAtDiag, effK,
                                r1Alpha, scalarBase, scalarLd, vecBase, vecLd,
                                blasIncx, dASub, lddaVal, blasOne, AllocaB,
                                elemAlign, /*vecIsConj=*/true, "trk.r1.vc");
    WB.CreateBr(doneBB);

    WB.SetInsertPoint(sConjBB);
    emitTriRankKRank1ComplexCPU(WB, abi, lead, layout, left, startsAtDiag, effK,
                                r1Alpha, scalarBase, scalarLd, vecBase, vecLd,
                                blasIncx, dASub, lddaVal, blasOne, AllocaB,
                                elemAlign, /*vecIsConj=*/false, "trk.r1.sc");
    WB.CreateBr(doneBB);
  } else {
    BlasForLoop RL = beginBlasFor(WB, zero, effK, 1, "trk.r1.loop");
    Value *t = RL.iv;
    Value *shift = WB.CreateSelect(startsAtDiag, t, zero, "shift");
    Value *lenFromDiag = WB.CreateSub(effK, t);
    Value *lenToDiag = WB.CreateAdd(t, one);
    Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag, "len");
    Value *sPtr = lookupOp(scalarBase, scalarLd, t);
    Value *sVal = WB.CreateLoad(fpType, asBlasElemPtr(WB, sPtr, fpType));
    Value *scaled = WB.CreateFMul(alphaVal, sVal);
    Value *blasScaled =
        to_blas_fp_callconv(WB, scaled, /*byRef=*/abi.blasFPType != fpType,
                            abi.blasFPType, AllocaB, "r1.scale");
    Value *xPtr = lookupOp(vecBase, vecLd, shift);
    Value *yPtr =
        lookup_with_layout(WB, fpType, nullptr, dASub, lddaVal, shift, t);
    Value *blasLen = abi.intArg(WB, len, "len");
    abi.call(WB, "axpy", 0, lead,
             {blasLen, blasScaled, xPtr, blasIncx, yPtr, blasOne});
    endBlasFor(WB, RL);
    WB.CreateBr(doneBB);
  }

  // p > 1: recursive divide-and-conquer gemm with a single stack-allocated
  // kTriRankKNB x kTriRankKNB diagonal tile.
  WB.SetInsertPoint(blkBB);
  if (hasConjOut) {
    BasicBlock *preConjBB = BasicBlock::Create(Ctx, "trk.pre.conj", F);
    BasicBlock *afterPreBB = BasicBlock::Create(Ctx, "trk.pre.done", F);
    WB.CreateCondBr(conjOut, preConjBB, afterPreBB);
    WB.SetInsertPoint(preConjBB);
    emitBlasConjTriInPlace(WB, abi, lead, layout, lower, diagShift, kVal, dA,
                           lddaVal, "trk.cpre");
    WB.CreateBr(afterPreBB);
    WB.SetInsertPoint(afterPreBB);
  }
  SmallVector<Value *, 20> blkArgs;
  if (abi.cblas())
    blkArgs.push_back(lead);
  blkArgs.append({left, lower, startsAtDiag, effK, blasP, alpha, op1Sub, ld1,
                  ld1Val, op2Sub, ld2, ld2Val, dASub, ldda, lddaVal, trans1,
                  trans2});
  Function *FBlk = getOrInsertTriRankKBlk(*F->getParent(), abi, blkArgs);
  WB.CreateCall(FBlk, blkArgs);
  if (hasConjOut) {
    BasicBlock *postConjBB = BasicBlock::Create(Ctx, "trk.post.conj", F);
    WB.CreateCondBr(conjOut, postConjBB, doneBB);
    WB.SetInsertPoint(postConjBB);
    emitBlasConjTriInPlace(WB, abi, lead, layout, lower, diagShift, kVal, dA,
                           lddaVal, "trk.cpost");
    WB.CreateBr(doneBB);
  } else {
    WB.CreateBr(doneBB);
  }
  WB.SetInsertPoint(doneBB);
}

void callTriRankKUpdate(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                        Type *blasFPType, Type *blasIntType, Type *vecType,
                        ArrayRef<Value *> args,
                        ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 13 &&
         "TriRankKUpdate expects [layout/handle,] side, uplo, transa, diag, "
         "m, n, alpha, dB, lddb, B, ldb, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 15> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_rank_k", args, bundles, cond,
                            acc, /*mayAllocTmp=*/abi.onDevice());
  if (!F)
    return;

  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  const bool isComplex = isa<FixedVectorType>(abi.fpType);
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *side = F->getArg(idx++);
  Value *uplo = F->getArg(idx++);
  Value *transa = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);
  Value *Bmat = F->getArg(idx++);
  Value *ldb = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  IRBuilder<> WB(entry);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *mVal = load_if_ref(WB, intType, m, byRef);
  Value *nVal = load_if_ref(WB, intType, n, byRef);
  Value *left = is_left(WB, side, byRef, cublas);
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *normal = is_normal(WB, transa, byRef, cublas);
  Value *diagShift =
      WB.CreateSelect(is_nonunit(WB, diag, byRef, cublas), zero, one);
  Value *kVal = WB.CreateSelect(left, mVal, nVal, "k");
  Value *pVal = WB.CreateSelect(left, nVal, mVal, "p");
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  Value *ldbVal = load_if_ref(WB, intType, ldb, byRef);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *wFirst = WB.CreateICmpEQ(left, normal, "w.first");
  Value *op1 = WB.CreateSelect(wFirst, dB, Bmat, "op1");
  Value *ld1 = WB.CreateSelect(wFirst, lddb, ldb, "ld1");
  Value *ld1Val = WB.CreateSelect(wFirst, lddbVal, ldbVal, "ld1.val");
  Value *op2 = WB.CreateSelect(wFirst, Bmat, dB, "op2");
  Value *ld2 = WB.CreateSelect(wFirst, ldb, lddb, "ld2");
  Value *ld2Val = WB.CreateSelect(wFirst, ldbVal, lddbVal, "ld2.val");

  Value *effAlpha = alpha;
  Value *conjOut = nullptr;
  if (isComplex) {
    // 'N': conj(alpha)*tri(...); 'C': alpha*tri(...); 'T': conj(alpha*tri(...))
    // so the inner scale is alpha for both 'C' and 'T', and conj(alpha) for
    // 'N'.
    Value *conjT = is_conj_trans(WB, transa, byRef, cublas);
    Value *isNC = WB.CreateOr(normal, conjT);
    conjOut = WB.CreateNot(isNC, "conj.out");
    IRBuilder<> AllocaB(&F->getEntryBlock().front());
    Value *conjAlpha =
        emitBlasConjArg(WB, abi.fpType, alpha, AllocaB, "conj.alpha");
    effAlpha = WB.CreateSelect(normal, conjAlpha, alpha, "eff.alpha");
  }

  emitTriRankKUpdate(WB, abi, lead, left, lower, diagShift, kVal, pVal,
                     effAlpha, op1, ld1, ld1Val, op2, ld2, ld2Val, dA, ldda,
                     lddaVal, uplo->getType(), conjOut);
  WB.CreateRetVoid();
  verifyBlasHelper(F);
}

static void emitTriSolveCall(IRBuilder<> &WB, const BlasHelperABI &abi,
                             Value *lead, Value *uplo, Value *trans,
                             Value *diag, Value *n, Value *nrhs, Value *nrhsVal,
                             Value *A, Value *lda, Value *Bmat, Value *ldb) {
  Function *F = WB.GetInsertBlock()->getParent();
  LLVMContext &Ctx = F->getContext();
  IntegerType *intType = abi.intType;
  const bool byRef = abi.byRef();
  Value *one = ConstantInt::get(intType, 1);
  BasicBlock *vecBB = BasicBlock::Create(Ctx, "solve.trsv", F);
  BasicBlock *matBB = BasicBlock::Create(Ctx, "solve.trsm", F);
  BasicBlock *doneBB = BasicBlock::Create(Ctx, "solve.done", F);
  Value *isOne = WB.CreateICmpEQ(nrhsVal, one);
  WB.CreateCondBr(isOne, vecBB, matBB);

  WB.SetInsertPoint(vecBB);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *ldbVal = load_if_ref(WB, intType, ldb, byRef);
  Value *incB = WB.CreateSelect(rowMajor, ldbVal, one, "incb");
  Value *blasIncB = abi.intArg(WB, incB, "incb");
  abi.call(WB, "trsv", 3, lead, {uplo, trans, diag, n, A, lda, Bmat, blasIncB});
  WB.CreateBr(doneBB);

  WB.SetInsertPoint(matBB);
  Value *sideL = abi.sideArg(WB, uplo->getType(), /*isLeft=*/true);
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  abi.call(WB, "trsm", 4, lead,
           {sideL, uplo, trans, diag, n, nrhs, fpOne, A, lda, Bmat, ldb});
  WB.CreateBr(doneBB);

  WB.SetInsertPoint(doneBB);
}

void callTriSolve(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 9 &&
         "TriSolve expects [layout/handle,] uplo, trans, diag, n, nrhs, A, "
         "lda, B, ldb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, S, S, S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_solve", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  IntegerType *intType = abi.intType;
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *nrhs = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *Bmat = F->getArg(idx++);
  Value *ldb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *nrhsVal = load_if_ref(EB, intType, nrhs, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *nrhsEmpty = EB.CreateICmpSLE(nrhsVal, zero);
  Value *empty = EB.CreateOr(nEmpty, nrhsEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  emitTriSolveCall(WB, abi, lead, uplo, trans, diag, n, nrhs, nrhsVal, A, lda,
                   Bmat, ldb);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriSolveRevB(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                      Type *blasFPType, Type *blasIntType, Type *vecType,
                      ArrayRef<Value *> args,
                      ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 9 &&
         "TriSolveRevB expects [layout/handle,] uplo, trans, diag, n, nrhs, A, "
         "lda, dB, lddb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 10> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, S, S, S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_solve_rev_b", args, bundles,
                            cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *nrhs = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *nrhsVal = load_if_ref(EB, intType, nrhs, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *nrhsEmpty = EB.CreateICmpSLE(nrhsVal, zero);
  Value *empty = EB.CreateOr(nEmpty, nrhsEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  Type *flagTy = trans->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *normal = is_normal(WB, trans, byRef, cublas);
  Value *conjT = is_conj_trans(WB, trans, byRef, cublas);
  Value *isDirect = WB.CreateOr(normal, conjT);
  BasicBlock *directBB = BasicBlock::Create(Ctx, "trans.nc", F);
  BasicBlock *transBB = BasicBlock::Create(Ctx, "trans.t", F);
  WB.CreateCondBr(isDirect, directBB, transBB);

  // 'N': A^{-H} dB; 'C': A^{-1} dB.
  WB.SetInsertPoint(directBB);
  Value *dirTrans = WB.CreateSelect(normal, opC, opN, "dir.trans");
  emitTriSolveCall(WB, abi, lead, uplo, dirTrans, diag, n, nrhs, nrhsVal, A,
                   lda, dB, lddb);
  WB.CreateBr(exit);

  // 'T': conj(A)^{-1} dB = conj(A^{-1} conj(dB)).
  WB.SetInsertPoint(transBB);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  emitBlasConjMatInPlace(WB, abi, lead, layout, nVal, nrhsVal, dB, lddbVal,
                         "pre");
  emitTriSolveCall(WB, abi, lead, uplo, opN, diag, n, nrhs, nrhsVal, A, lda, dB,
                   lddb);
  emitBlasConjMatInPlace(WB, abi, lead, layout, nVal, nrhsVal, dB, lddbVal,
                         "post");
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriVecRevXImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                        Type *blasFPType, Type *blasIntType, Type *vecType,
                        ArrayRef<Value *> args,
                        ArrayRef<OperandBundleDef> bundles, bool isSolve,
                        Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 8 &&
         "TriVecRevX expects [layout/handle,] uplo, trans, diag, n, A, lda, "
         "dx, incdx");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 9> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, S, S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(
      B, abi, isSolve ? "__enzyme_trsv_rev_x" : "__enzyme_trmv_rev_x", args,
      bundles, cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *trans = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dx = F->getArg(idx++);
  Value *incdx = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Type *flagTy = trans->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *normal = is_normal(WB, trans, byRef, cublas);
  Value *conjT = is_conj_trans(WB, trans, byRef, cublas);
  Value *isDirect = WB.CreateOr(normal, conjT);
  BasicBlock *directBB = BasicBlock::Create(Ctx, "trans.nc", F);
  BasicBlock *transBB = BasicBlock::Create(Ctx, "trans.t", F);
  WB.CreateCondBr(isDirect, directBB, transBB);
  StringRef opName = isSolve ? "trsv" : "trmv";

  WB.SetInsertPoint(directBB);
  Value *dirTrans = WB.CreateSelect(normal, opC, opN, "dir.trans");
  abi.call(WB, opName, 3, lead, {uplo, dirTrans, diag, n, A, lda, dx, incdx});
  WB.CreateBr(exit);

  WB.SetInsertPoint(transBB);
  Value *incdxVal = load_if_ref(WB, intType, incdx, byRef);
  emitBlasConjInPlace(WB, abi, lead, nVal, dx, incdxVal, "pre");
  abi.call(WB, opName, 3, lead, {uplo, opN, diag, n, A, lda, dx, incdx});
  emitBlasConjInPlace(WB, abi, lead, nVal, dx, incdxVal, "post");
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriMatOpRevBImpl(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                          Type *blasFPType, Type *blasIntType, Type *vecType,
                          ArrayRef<Value *> args,
                          ArrayRef<OperandBundleDef> bundles, bool isSolve,
                          Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "TriMatOpRevB expects [layout/handle,] side, uplo, transa, diag, m, "
         "n, alpha, A, lda, dB, lddb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(
      B, abi, isSolve ? "__enzyme_trsm_rev_b" : "__enzyme_trmm_rev_b", args,
      bundles, cond, acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *side = F->getArg(idx++);
  Value *uplo = F->getArg(idx++);
  Value *transa = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Type *flagTy = transa->getType();
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opC = abi.transCharArg(WB, flagTy, 'C');
  Value *normal = is_normal(WB, transa, byRef, cublas);
  Value *conjT = is_conj_trans(WB, transa, byRef, cublas);
  Value *isDirect = WB.CreateOr(normal, conjT);
  BasicBlock *directBB = BasicBlock::Create(Ctx, "trans.nc", F);
  BasicBlock *transBB = BasicBlock::Create(Ctx, "trans.t", F);
  WB.CreateCondBr(isDirect, directBB, transBB);
  StringRef opName = isSolve ? "trsm" : "trmm";

  // 'N': conj(alpha) * op_C(A) * dB; 'C': conj(alpha) * op_N(A) * dB.
  WB.SetInsertPoint(directBB);
  Value *conjAlpha = emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha");
  Value *dirTrans = WB.CreateSelect(normal, opC, opN, "dir.trans");
  abi.call(WB, opName, 4, lead,
           {side, uplo, dirTrans, diag, m, n, conjAlpha, A, lda, dB, lddb});
  WB.CreateBr(exit);

  // 'T': conj(alpha) * op_conj(A) * dB = conj(alpha * op_N(A) * conj(dB)).
  WB.SetInsertPoint(transBB);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal, "pre");
  abi.call(WB, opName, 4, lead,
           {side, uplo, opN, diag, m, n, alpha, A, lda, dB, lddb});
  emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal,
                         "post");
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callTriSolveAdjA(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                      Type *blasFPType, Type *blasIntType, Type *vecType,
                      ArrayRef<Value *> args,
                      ArrayRef<OperandBundleDef> bundles, Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 16 &&
         "TriSolveAdjA expects [layout/handle,] side, uplo, transa, transaT, "
         "diag, m, n, alpha, A, lda, X, ldx, dB, lddb, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess SF =
      abi.byRefFloat() ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 18> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, S, S, S, S, SF, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S,
              BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_tri_solve_adj_a", args, bundles,
                            cond, acc, /*mayAllocTmp=*/abi.onDevice());
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *side = F->getArg(idx++);
  Value *uplo = F->getArg(idx++);
  Value *transa = F->getArg(idx++);
  Value *transaT = F->getArg(idx++);
  Value *diag = F->getArg(idx++);
  Value *m = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *alpha = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *X = F->getArg(idx++);
  Value *ldx = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *mVal = load_if_ref(EB, intType, m, byRef);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *left = is_left(EB, side, byRef, cublas);
  Value *nonunit = is_nonunit(EB, diag, byRef, cublas);
  Value *diagShift = EB.CreateSelect(nonunit, zero, one, "diag.shift");
  Value *kVal = EB.CreateSelect(left, mVal, nVal, "k");
  Value *pVal = EB.CreateSelect(left, nVal, mVal, "p");
  Value *effK = EB.CreateSub(kVal, diagShift, "k.eff");
  Value *mEmpty = EB.CreateICmpSLE(mVal, zero);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *empty = EB.CreateOr(mEmpty, nEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *normal = is_normal(WB, transa, byRef, cublas);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *inner = WB.CreateSelect(rowMajor, nVal, mVal, "inner");
  Value *outer = WB.CreateSelect(rowMajor, mVal, nVal, "outer");
  Value *blasInner = abi.intArg(WB, inner, "inner");
  Value *blasOne = abi.intArg(WB, one, "one");
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);

  Value *alphaVal = nullptr;
  Value *effOuterB = outer;
  Value *blasEffInnerB = blasInner;
  if (!abi.onDevice()) {
    Value *smul =
        WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
    Value *total = WB.CreateExtractValue(smul, 0);
    Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
    Value *contigB = WB.CreateAnd(fits, WB.CreateICmpEQ(lddbVal, inner));
    Value *effInnerB = WB.CreateSelect(contigB, total, inner, "eff.inner");
    effOuterB = WB.CreateSelect(contigB, one, outer, "eff.outer");
    blasEffInnerB = abi.intArg(WB, effInnerB, "eff.inner");
    alphaVal = load_if_ref(WB, fpType, alpha, abi.blasFPType != fpType);
    Value *alphaZero = isBlasFPConst(WB, fpType, alphaVal, 0.0);
    BasicBlock *zeroBB = BasicBlock::Create(Ctx, "alpha.zero", F);
    BasicBlock *solveBB = BasicBlock::Create(Ctx, "solve", F);
    WB.CreateCondBr(alphaZero, zeroBB, solveBB);

    WB.SetInsertPoint(zeroBB);
    uint64_t elemSize =
        F->getParent()->getDataLayout().getTypeAllocSize(fpType);
    Value *rowBytes = WB.CreateMul(WB.CreateZExtOrTrunc(effInnerB, sizeTy),
                                   ConstantInt::get(sizeTy, elemSize));
    emitBlasLoop(WB, effOuterB, "zero", [&](Value *j) {
      Value *dBj =
          lookup_with_layout(WB, fpType, nullptr, dB, lddbVal, j, nullptr);
      emitBlasZeroBytes(WB, dBj, rowBytes);
    });
    WB.CreateBr(exit);
    WB.SetInsertPoint(solveBB);
  }

  // Solve op(A)^H W = dB (left) or W op(A)^H = dB (right) in place with
  // alpha = 1.0, reusing the result for both dA and (after scaling) dB.
  // Dispatch single-RHS solves to trsv.
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
  const bool isComplex = isa<FixedVectorType>(fpType);
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *isTransT = nullptr;
  Value *solveTrans = transaT;
  if (isComplex) {
    Type *flagTy = transa->getType();
    Value *opN = abi.transCharArg(WB, flagTy, 'N');
    Value *opC = abi.transCharArg(WB, flagTy, 'C');
    Value *conjT = is_conj_trans(WB, transa, byRef, cublas);
    Value *isNC = WB.CreateOr(normal, conjT);
    isTransT = WB.CreateNot(isNC, "is.trans.t");
    // 'N' -> 'C', 'C' -> 'N', 'T' -> conj(dB); 'N'; conj(dB).
    solveTrans = WB.CreateSelect(normal, opC, opN, "solve.trans");
    BasicBlock *preConjBB = BasicBlock::Create(Ctx, "solve.pre.conj", F);
    BasicBlock *preDoneBB = BasicBlock::Create(Ctx, "solve.pre.done", F);
    WB.CreateCondBr(isTransT, preConjBB, preDoneBB);
    WB.SetInsertPoint(preConjBB);
    emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal,
                           "s.pre");
    WB.CreateBr(preDoneBB);
    WB.SetInsertPoint(preDoneBB);
  }
  Value *pOne = WB.CreateICmpEQ(pVal, one);
  Value *isVec = isComplex ? WB.CreateAnd(left, pOne, "is.vec") : pOne;
  BasicBlock *solveVecBB = BasicBlock::Create(Ctx, "solve.trsv", F);
  BasicBlock *solveMatBB = BasicBlock::Create(Ctx, "solve.trsm", F);
  BasicBlock *solveDoneBB = BasicBlock::Create(Ctx, "solve.done", F);
  WB.CreateCondBr(isVec, solveVecBB, solveMatBB);

  WB.SetInsertPoint(solveVecBB);
  Value *colStride = WB.CreateICmpEQ(left, rowMajor);
  Value *incB = WB.CreateSelect(colStride, lddbVal, one, "incb");
  Value *blasIncB = abi.intArg(WB, incB, "incb");
  Value *solveK = WB.CreateSelect(left, m, n, "solve.k");
  Value *trsvTrans = isComplex
                         ? solveTrans
                         : WB.CreateSelect(left, transaT, transa, "trsv.trans");
  abi.call(WB, "trsv", 3, lead,
           {uplo, trsvTrans, diag, solveK, A, lda, dB, blasIncB});
  WB.CreateBr(solveDoneBB);

  WB.SetInsertPoint(solveMatBB);
  abi.call(WB, "trsm", 4, lead,
           {side, uplo, solveTrans, diag, m, n, fpOne, A, lda, dB, lddb});
  WB.CreateBr(solveDoneBB);

  WB.SetInsertPoint(solveDoneBB);
  if (isComplex) {
    BasicBlock *postConjBB = BasicBlock::Create(Ctx, "solve.post.conj", F);
    BasicBlock *postDoneBB = BasicBlock::Create(Ctx, "solve.post.done", F);
    WB.CreateCondBr(isTransT, postConjBB, postDoneBB);
    WB.SetInsertPoint(postConjBB);
    emitBlasConjMatInPlace(WB, abi, lead, layout, mVal, nVal, dB, lddbVal,
                           "s.post");
    WB.CreateBr(postDoneBB);
    WB.SetInsertPoint(postDoneBB);
  }

  BasicBlock *updA = BasicBlock::Create(Ctx, "update.a", F);
  BasicBlock *scaleB = BasicBlock::Create(Ctx, "scale.b", F);
  WB.CreateCondBr(WB.CreateICmpSGT(effK, zero), updA, scaleB);

  // Accumulate dA -= tri(op1 * op2):
  //   (L, N): -W * X^H    (L, C): -X * W^H    (L, T): -conj(X * W^H)
  //   (R, N): -X^H * W    (R, C): -W^H * X    (R, T): -conj(W^H * X)
  WB.SetInsertPoint(updA);
  Value *fpNegOne = abi.fpArg(WB, -1.0, "fp.negone");
  Value *ldxVal = load_if_ref(WB, intType, ldx, byRef);
  Value *wFirst = WB.CreateICmpEQ(left, normal, "w.first");
  Value *op1 = WB.CreateSelect(wFirst, dB, X, "op1");
  Value *ld1 = WB.CreateSelect(wFirst, lddb, ldx, "ld1");
  Value *ld1Val = WB.CreateSelect(wFirst, lddbVal, ldxVal, "ld1.val");
  Value *op2 = WB.CreateSelect(wFirst, X, dB, "op2");
  Value *ld2 = WB.CreateSelect(wFirst, ldx, lddb, "ld2");
  Value *ld2Val = WB.CreateSelect(wFirst, ldxVal, lddbVal, "ld2.val");
  emitTriRankKUpdate(WB, abi, lead, left, lower, diagShift, kVal, pVal,
                     fpNegOne, op1, ld1, ld1Val, op2, ld2, ld2Val, dA, ldda,
                     lddaVal, transa->getType(), isTransT);
  WB.CreateBr(scaleB);

  WB.SetInsertPoint(scaleB);
  IRBuilder<> AllocaB(&F->getEntryBlock().front());
  Value *scaleAlpha =
      isComplex ? emitBlasConjArg(WB, fpType, alpha, AllocaB, "conj.alpha")
                : alpha;
  if (abi.onDevice()) {
    abi.geam(WB, lead, m, n, fpZero, dB, lddb, scaleAlpha, dB, lddb, dB, lddb);
  } else {
    Value *alphaOne = isBlasFPConst(WB, fpType, alphaVal, 1.0);
    BasicBlock *doScale = BasicBlock::Create(Ctx, "scale.loop", F);
    WB.CreateCondBr(alphaOne, exit, doScale);
    WB.SetInsertPoint(doScale);
    emitBlasLoop(WB, effOuterB, "scal", [&](Value *j) {
      Value *dBj =
          lookup_with_layout(WB, fpType, nullptr, dB, lddbVal, j, nullptr);
      abi.call(WB, "scal", 0, lead, {blasEffInnerB, scaleAlpha, dBj, blasOne});
    });
  }
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callPotrsRev(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "PotrsRev expects [layout/handle,] uplo, n, nrhs, A, lda, X, ldx, "
         "dB, lddb, dA, ldda");
  const BlasArgAccess scalarAcc =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({scalarAcc, scalarAcc, scalarAcc, BlasArgAccess::ReadOnly,
              scalarAcc, BlasArgAccess::ReadOnly, scalarAcc,
              BlasArgAccess::ReadWrite, scalarAcc, BlasArgAccess::ReadWrite,
              scalarAcc});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_potrs_rev", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  const bool isComplex = isa<FixedVectorType>(fpType);
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *nrhs = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *X = F->getArg(idx++);
  Value *ldx = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *nrhsVal = load_if_ref(EB, intType, nrhs, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *nrhsEmpty = EB.CreateICmpSLE(nrhsVal, zero);
  Value *empty = EB.CreateOr(nEmpty, nrhsEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  Value *rowMajor =
      layout ? WB.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : WB.getFalse();
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *ldxVal = load_if_ref(WB, intType, ldx, byRef);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *transN = isComplex ? abi.transCharArg(WB, flagTy, 'N')
                            : abi.transArg(WB, flagTy, /*isTrans=*/false);
  Value *transT = isComplex ? abi.transCharArg(WB, flagTy, 'C')
                            : abi.transArg(WB, flagTy, /*isTrans=*/true);
  Value *transF = WB.CreateSelect(lower, transN, transT, "trans.f");
  Value *transFT = WB.CreateSelect(lower, transT, transN, "trans.ft");
  Value *diagN = abi.nonUnitDiagArg(WB, flagTy);
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpNegOne = abi.fpArg(WB, -1.0, "fp.negone");
  Value *blasOne = abi.intArg(WB, one, "one");
  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSize = WB.CreateZExtOrTrunc(nVal, sizeTy);
  Value *nrhsSize = WB.CreateZExtOrTrunc(nrhsVal, sizeTy);

  BasicBlock *smallBB = BasicBlock::Create(Ctx, "nrhs.le.n", F);
  BasicBlock *largeBB = BasicBlock::Create(Ctx, "nrhs.gt.n", F);
  WB.CreateCondBr(WB.CreateICmpSLE(nrhsVal, nVal), smallBB, largeBB);

  // nrhs <= n (5 n^2 r FLOPs, n x nrhs workspace):
  //   Y = F^{-1} dB
  //   dA -= tri(lower ? X Y^T : Y X^T)
  //   Z = F^{-T} Y   (final dB)
  //   T = F^T X
  //   dA -= tri(lower ? Z T^T : T Z^T)
  WB.SetInsertPoint(smallBB);
  Value *isOne = WB.CreateICmpEQ(nrhsVal, one);
  Value *incB = WB.CreateSelect(rowMajor, lddbVal, one);
  Value *blasIncB = abi.intArg(WB, incB, "incb");
  auto emitSolveInPlace = [&](Value *trans, StringRef tag) {
    BasicBlock *vBB = BasicBlock::Create(Ctx, tag + ".trsv", F);
    BasicBlock *mBB = BasicBlock::Create(Ctx, tag + ".trsm", F);
    BasicBlock *cBB = BasicBlock::Create(Ctx, tag + ".cont", F);
    WB.CreateCondBr(isOne, vBB, mBB);
    WB.SetInsertPoint(vBB);
    abi.call(WB, "trsv", 3, lead,
             {uplo, trans, diagN, n, A, lda, dB, blasIncB});
    WB.CreateBr(cBB);
    WB.SetInsertPoint(mBB);
    abi.call(WB, "trsm", 4, lead,
             {sideL, uplo, trans, diagN, n, nrhs, fpOne, A, lda, dB, lddb});
    WB.CreateBr(cBB);
    WB.SetInsertPoint(cBB);
  };
  auto emitOuter = [&](Value *a, Value *ldaArg, Value *ldaV, Value *b,
                       Value *ldbArg, Value *ldbV) {
    Value *op1 = WB.CreateSelect(lower, a, b);
    Value *ld1 = WB.CreateSelect(lower, ldaArg, ldbArg);
    Value *ld1V = WB.CreateSelect(lower, ldaV, ldbV);
    Value *op2 = WB.CreateSelect(lower, b, a);
    Value *ld2 = WB.CreateSelect(lower, ldbArg, ldaArg);
    Value *ld2V = WB.CreateSelect(lower, ldbV, ldaV);
    emitTriRankKUpdate(WB, abi, lead, WB.getTrue(), lower, zero, nVal, nrhsVal,
                       fpNegOne, op1, ld1, ld1V, op2, ld2, ld2V, dA, ldda,
                       lddaVal, flagTy);
  };
  emitSolveInPlace(transF, "s1");
  emitOuter(X, ldx, ldxVal, dB, lddb, lddbVal);
  emitSolveInPlace(transFT, "s2");

  BlasTmp tmp = abi.allocTmp(WB, WB.CreateMul(nSize, nrhsSize), "tmp_potrs_x");
  Value *inner = WB.CreateSelect(rowMajor, nrhsVal, nVal, "inner");
  Value *outer = WB.CreateSelect(rowMajor, nVal, nrhsVal, "outer");
  Value *blasInner = abi.intArg(WB, inner, "inner");
  Value *smul =
      WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
  Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
  Value *sameLd = WB.CreateICmpEQ(ldxVal, inner);
  Value *contigX = WB.CreateAnd(fits, sameLd);
  Value *effInner =
      WB.CreateSelect(contigX, WB.CreateExtractValue(smul, 0), inner);
  Value *effOuter = WB.CreateSelect(contigX, one, outer);
  Value *blasEffInner = abi.intArg(WB, effInner, "eff.inner");
  emitBlasLoop(WB, effOuter, "copy.x", [&](Value *j) {
    Value *src = lookup_with_layout(WB, fpType, nullptr, X, ldxVal, j, nullptr);
    Value *dst =
        lookup_with_layout(WB, fpType, nullptr, tmp.arg, inner, j, nullptr);
    abi.call(WB, "copy", 0, lead, {blasEffInner, src, blasOne, dst, blasOne});
  });
  BasicBlock *mvBB = BasicBlock::Create(Ctx, "mul.trmv", F);
  BasicBlock *mmBB = BasicBlock::Create(Ctx, "mul.trmm", F);
  BasicBlock *mcBB = BasicBlock::Create(Ctx, "mul.cont", F);
  WB.CreateCondBr(isOne, mvBB, mmBB);
  WB.SetInsertPoint(mvBB);
  abi.call(WB, "trmv", 3, lead,
           {uplo, transFT, diagN, n, A, lda, tmp.arg, blasOne});
  WB.CreateBr(mcBB);
  WB.SetInsertPoint(mmBB);
  abi.call(WB, "trmm", 4, lead,
           {sideL, uplo, transFT, diagN, n, nrhs, fpOne, A, lda, tmp.arg,
            blasInner});
  WB.CreateBr(mcBB);
  WB.SetInsertPoint(mcBB);
  emitOuter(dB, lddb, lddbVal, tmp.arg, blasInner, inner);
  abi.freeTmp(WB, tmp);
  WB.CreateBr(exit);

  // nrhs > n (4 n^2 r + n^3 FLOPs, n x n workspace):
  //   dB = F^{-T} F^{-1} dB
  //   S = -(X dB^T + dB X^T)  (syr2k + symmetrize)
  //   S = lower ? S L : U S
  //   dA += tri(S)
  WB.SetInsertPoint(largeBB);
  abi.call(WB, "trsm", 4, lead,
           {sideL, uplo, transF, diagN, n, nrhs, fpOne, A, lda, dB, lddb});
  abi.call(WB, "trsm", 4, lead,
           {sideL, uplo, transFT, diagN, n, nrhs, fpOne, A, lda, dB, lddb});
  BlasTmp S = abi.allocTmp(WB, WB.CreateMul(nSize, nSize), "tmp_potrs_s");
  // her2k takes a real beta.
  Value *betaZero = isComplex ? abi.realFpArg(WB, 0.0, "real.zero") : fpZero;
  abi.call(
      WB, isComplex ? "her2k" : "syr2k", 2, lead,
      {uplo, transN, n, nrhs, fpNegOne, X, ldx, dB, lddb, betaZero, S.arg, n});
  Value *nMinus1 = WB.CreateSub(nVal, one);
  BlasForLoop SymL = beginBlasFor(WB, zero, nMinus1, 1, "sym");
  Value *i = SymL.iv;
  Value *i1 = WB.CreateAdd(i, one);
  Value *len = WB.CreateSub(nMinus1, i);
  Value *blasLen = abi.intArg(WB, len, "len");
  Value *pContig = lookup_with_layout(WB, fpType, nullptr, S.arg, nVal, i1, i);
  Value *pStrided = lookup_with_layout(WB, fpType, nullptr, S.arg, nVal, i, i1);
  Value *src = WB.CreateSelect(startsAtDiag, pContig, pStrided);
  Value *dst = WB.CreateSelect(startsAtDiag, pStrided, pContig);
  Value *incSrc = WB.CreateSelect(startsAtDiag, blasOne, n);
  Value *incDst = WB.CreateSelect(startsAtDiag, n, blasOne);
  abi.call(WB, "copy", 0, lead, {blasLen, src, incSrc, dst, incDst});
  endBlasFor(WB, SymL);
  // The mirrored strict triangle of a Hermitian matrix is the conjugate.
  if (isComplex)
    emitBlasConjTriInPlace(WB, abi, lead, layout, WB.CreateNot(lower), one,
                           nVal, S.arg, nVal, "herm");
  Value *trmmSide = WB.CreateSelect(lower, sideR, sideL);
  abi.call(WB, "trmm", 4, lead,
           {trmmSide, uplo, transN, diagN, n, n, fpOne, A, lda, S.arg, n});
  emitBlasLoop(WB, nVal, "add.s", [&](Value *t) {
    Value *shift = WB.CreateSelect(startsAtDiag, t, zero);
    Value *lenFromDiag = WB.CreateSub(nVal, t);
    Value *lenToDiag = WB.CreateAdd(t, one);
    Value *len = WB.CreateSelect(startsAtDiag, lenFromDiag, lenToDiag);
    Value *blasLen = abi.intArg(WB, len, "len");
    Value *src = lookup_with_layout(WB, fpType, nullptr, S.arg, nVal, shift, t);
    Value *dst = lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, shift, t);
    abi.call(WB, "axpy", 0, lead, {blasLen, fpOne, src, blasOne, dst, blasOne});
  });
  abi.freeTmp(WB, S);
  WB.CreateBr(exit);

  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callPotrsFwd(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 11 &&
         "PotrsFwd expects [layout/handle,] uplo, n, nrhs, A, lda, dA, ldda, "
         "X, ldx, dB, lddb");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 12> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadOnly, S,
              BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F = getOrInsertBlasHelper(B, abi, "__enzyme_potrs_fwd", args,
                                      bundles, cond, acc, /*mayAllocTmp=*/true);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  unsigned idx = off;
  Value *uplo = F->getArg(idx++);
  Value *n = F->getArg(idx++);
  Value *nrhs = F->getArg(idx++);
  Value *A = F->getArg(idx++);
  Value *lda = F->getArg(idx++);
  Value *dA = F->getArg(idx++);
  Value *ldda = F->getArg(idx++);
  Value *X = F->getArg(idx++);
  Value *ldx = F->getArg(idx++);
  Value *dB = F->getArg(idx++);
  Value *lddb = F->getArg(idx++);

  LLVMContext &Ctx = F->getContext();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);

  IRBuilder<> EB(entry);
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *nrhsVal = load_if_ref(EB, intType, nrhs, byRef);
  Value *nEmpty = EB.CreateICmpSLE(nVal, zero);
  Value *nrhsEmpty = EB.CreateICmpSLE(nrhsVal, zero);
  Value *empty = EB.CreateOr(nEmpty, nrhsEmpty);
  EB.CreateCondBr(empty, exit, work);

  IRBuilder<> WB(work);
  Type *flagTy = uplo->getType();
  const bool isComplex = isa<FixedVectorType>(fpType);
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *diagN = abi.nonUnitDiagArg(WB, flagTy);
  Value *opN = abi.transCharArg(WB, flagTy, 'N');
  Value *opH = abi.transCharArg(WB, flagTy, isComplex ? 'C' : 'T');
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  // A = F F^H with F = L ('L') or F = U^H ('U').
  Value *transF = WB.CreateSelect(lower, opN, opH, "trans.F");
  Value *transFH = WB.CreateSelect(lower, opH, opN, "trans.FH");

  Value *rowMajor =
      abi.cblas()
          ? WB.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101))
          : WB.getFalse();
  Value *blasOne = abi.intArg(WB, one, "one");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpNegOne = abi.fpArg(WB, -1.0, "fp.negone");

  Type *sizeTy = F->getParent()->getDataLayout().getIntPtrType(Ctx);
  Value *nSize = WB.CreateZExtOrTrunc(nVal, sizeTy);
  Value *nrhsSize = WB.CreateZExtOrTrunc(nrhsVal, sizeTy);
  Value *count = WB.CreateMul(nSize, nrhsSize);
  BlasTmp tmp = abi.allocTmp(WB, count, "tmp_potrs");

  Value *ldxVal = load_if_ref(WB, intType, ldx, byRef);
  Value *lddbVal = load_if_ref(WB, intType, lddb, byRef);

  auto emitMatPath = [&]() {
    Value *inner = WB.CreateSelect(rowMajor, nrhsVal, nVal, "inner");
    Value *outer = WB.CreateSelect(rowMajor, nVal, nrhsVal, "outer");
    Value *blasInner = abi.intArg(WB, inner, "inner");
    Value *smul =
        WB.CreateBinaryIntrinsic(Intrinsic::smul_with_overflow, inner, outer);
    Value *total = WB.CreateExtractValue(smul, 0);
    Value *fits = WB.CreateNot(WB.CreateExtractValue(smul, 1));
    Value *sameLdB = WB.CreateICmpEQ(lddbVal, inner);
    Value *contigB = WB.CreateAnd(fits, sameLdB);
    Value *effOuterB = WB.CreateSelect(contigB, one, outer);
    Value *effInnerB = WB.CreateSelect(contigB, total, inner);
    Value *blasEffInnerB = abi.intArg(WB, effInnerB, "inner.b");
    Value *sameLdX = WB.CreateICmpEQ(ldxVal, inner);
    Value *contigX = WB.CreateAnd(fits, sameLdX);
    Value *effOuterX = WB.CreateSelect(contigX, one, outer);
    Value *effInnerX = WB.CreateSelect(contigX, total, inner);
    Value *blasEffInnerX = abi.intArg(WB, effInnerX, "inner.x");
    auto subTmp = [&](StringRef tag) {
      if (abi.onDevice()) {
        abi.geam(WB, lead, n, nrhs, fpNegOne, tmp.arg, n, fpOne, dB, lddb, dB,
                 lddb);
        return;
      }
      emitBlasLoop(WB, effOuterB, tag, [&](Value *j) {
        Value *Tj =
            lookup_with_layout(WB, fpType, nullptr, tmp.arg, inner, j, nullptr);
        Value *dBj =
            lookup_with_layout(WB, fpType, nullptr, dB, lddbVal, j, nullptr);
        abi.call(WB, "axpy", 0, lead,
                 {blasEffInnerB, fpNegOne, Tj, blasOne, dBj, blasOne});
      });
    };
    auto copyX = [&](StringRef tag) {
      emitBlasLoop(WB, effOuterX, tag, [&](Value *j) {
        Value *Xj =
            lookup_with_layout(WB, fpType, nullptr, X, ldxVal, j, nullptr);
        Value *Tj =
            lookup_with_layout(WB, fpType, nullptr, tmp.arg, inner, j, nullptr);
        abi.call(WB, "copy", 0, lead,
                 {blasEffInnerX, Xj, blasOne, Tj, blasOne});
      });
    };

    // Step 1: dB = F^{-1} (dB - dF (F^H X)).
    if (abi.outOfPlaceTrmm()) {
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transFH, diagN, n, nrhs, fpOne, A, lda, X, ldx,
                tmp.arg, n});
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transF, diagN, n, nrhs, fpOne, dA, ldda, tmp.arg,
                n, tmp.arg, n});
    } else {
      copyX("copy1");
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transFH, diagN, n, nrhs, fpOne, A, lda, tmp.arg,
                blasInner});
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transF, diagN, n, nrhs, fpOne, dA, ldda, tmp.arg,
                blasInner});
    }
    subTmp("sub1");
    abi.call(WB, "trsm", 4, lead,
             {sideL, uplo, transF, diagN, n, nrhs, fpOne, A, lda, dB, lddb});

    // Step 2: dB = F^{-H} (dB - dF^H X).
    if (abi.outOfPlaceTrmm()) {
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transFH, diagN, n, nrhs, fpOne, dA, ldda, X, ldx,
                tmp.arg, n});
    } else {
      copyX("copy2");
      abi.call(WB, "trmm", 4, lead,
               {sideL, uplo, transFH, diagN, n, nrhs, fpOne, dA, ldda, tmp.arg,
                blasInner});
    }
    subTmp("sub2");
    abi.call(WB, "trsm", 4, lead,
             {sideL, uplo, transFH, diagN, n, nrhs, fpOne, A, lda, dB, lddb});
  };

  if (abi.outOfPlaceTrmm()) {
    emitMatPath();
  } else {
    BasicBlock *vecBB = BasicBlock::Create(Ctx, "nrhs.one", F);
    BasicBlock *matBB = BasicBlock::Create(Ctx, "nrhs.many", F);
    BasicBlock *doneBB = BasicBlock::Create(Ctx, "done", F);
    WB.CreateCondBr(WB.CreateICmpEQ(nrhsVal, one), vecBB, matBB);

    WB.SetInsertPoint(vecBB);
    Value *incX = WB.CreateSelect(rowMajor, ldxVal, one, "incx");
    Value *incB = WB.CreateSelect(rowMajor, lddbVal, one, "incb");
    Value *blasIncX = abi.intArg(WB, incX, "incx");
    Value *blasIncB = abi.intArg(WB, incB, "incb");
    // Step 1: dB = F^{-1} (dB - dF (F^H X)).
    abi.call(WB, "copy", 0, lead, {n, X, blasIncX, tmp.arg, blasOne});
    abi.call(WB, "trmv", 3, lead,
             {uplo, transFH, diagN, n, A, lda, tmp.arg, blasOne});
    abi.call(WB, "trmv", 3, lead,
             {uplo, transF, diagN, n, dA, ldda, tmp.arg, blasOne});
    abi.call(WB, "axpy", 0, lead,
             {n, fpNegOne, tmp.arg, blasOne, dB, blasIncB});
    abi.call(WB, "trsv", 3, lead,
             {uplo, transF, diagN, n, A, lda, dB, blasIncB});
    // Step 2: dB = F^{-H} (dB - dF^H X).
    abi.call(WB, "copy", 0, lead, {n, X, blasIncX, tmp.arg, blasOne});
    abi.call(WB, "trmv", 3, lead,
             {uplo, transFH, diagN, n, dA, ldda, tmp.arg, blasOne});
    abi.call(WB, "axpy", 0, lead,
             {n, fpNegOne, tmp.arg, blasOne, dB, blasIncB});
    abi.call(WB, "trsv", 3, lead,
             {uplo, transFH, diagN, n, A, lda, dB, blasIncB});
    WB.CreateBr(doneBB);

    WB.SetInsertPoint(matBB);
    emitMatPath();
    WB.CreateBr(doneBB);

    WB.SetInsertPoint(doneBB);
  }

  abi.freeTmp(WB, tmp);
  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callPotrfFwd(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 7 &&
         "PotrfFwd expects [layout/handle,] uplo, n, A, lda, dA, ldda, info");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  const BlasArgAccess infoAcc =
      (args[off + 6]->getType()->isPointerTy() || byRef)
          ? BlasArgAccess::ReadOnly
          : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 8> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append(
      {S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S, infoAcc});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_potrf_fwd", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  Type *realTy = fpType->getScalarType();
  const bool isComplex = isa<FixedVectorType>(fpType);
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *uplo = F->getArg(off);
  Value *n = F->getArg(off + 1);
  Value *A = F->getArg(off + 2);
  Value *lda = F->getArg(off + 3);
  Value *dA = F->getArg(off + 4);
  Value *ldda = F->getArg(off + 5);
  Value *info = F->getArg(off + 6);

  constexpr int64_t kNB = 64;
  LLVMContext &Ctx = F->getContext();
  const DataLayout &DL = F->getParent()->getDataLayout();
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *checkInfo = BasicBlock::Create(Ctx, "check.info", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *nbConst = ConstantInt::get(intType, kNB);
  Value *oneReal = ConstantFP::get(realTy, 1.0);
  Value *negOneReal = ConstantFP::get(realTy, -1.0);
  Value *halfReal = ConstantFP::get(realTy, 0.5);
  Value *zeroReal = ConstantFP::get(realTy, 0.0);

  IRBuilder<> EB(entry);
  AllocaInst *panel = EB.CreateAlloca(ArrayType::get(fpType, kNB * kNB),
                                      nullptr, "potrf.panel");
  panel->setAlignment(Align(16));
  AllocaInst *vBuf =
      EB.CreateAlloca(ArrayType::get(fpType, kNB), nullptr, "potrf.v");
  vBuf->setAlignment(Align(16));
  AllocaInst *dvBuf =
      EB.CreateAlloca(ArrayType::get(fpType, kNB), nullptr, "potrf.dv");
  dvBuf->setAlignment(Align(16));
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  Value *empty = EB.CreateICmpSLE(nVal, zero);
  BasicBlock *nonEmpty = BasicBlock::Create(Ctx, "nonempty", F);
  EB.CreateCondBr(empty, exit, nonEmpty);

  EB.SetInsertPoint(nonEmpty);
  Value *infoNonNull =
      info->getType()->isPointerTy()
          ? EB.CreateICmpNE(info, ConstantPointerNull::get(
                                      cast<PointerType>(info->getType())))
          : EB.CreateICmpNE(info, ConstantInt::get(info->getType(), 0));
  EB.CreateCondBr(infoNonNull, checkInfo, work);

  IRBuilder<> CB(checkInfo);
  Value *infoVal =
      load_if_ref(CB, intType, info, info->getType()->isPointerTy() || byRef);
  CB.CreateCondBr(CB.CreateICmpNE(infoVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *rowMajor =
      layout ? WB.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : WB.getFalse();
  // In col-major lower or row-major upper, stored triangle slice j spans
  // [j, nb); in col-major upper or row-major lower, it spans [p + 1, j + 1).
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *imSign =
      isComplex ? WB.CreateSelect(startsAtDiag, oneReal, negOneReal) : nullptr;
  Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *panelArg = castToBlasType(WB, panel, vecType);
  Value *vBufPtr = asBlasElemPtr(WB, vBuf, fpType);
  Value *dvBufPtr = asBlasElemPtr(WB, dvBuf, fpType);
  Value *blasNB = abi.intArg(WB, nbConst, "nb");
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *transN = abi.transCharArg(WB, flagTy, 'N');
  Value *transH = abi.transCharArg(WB, flagTy, isComplex ? 'C' : 'T');
  Value *diagN = abi.nonUnitDiagArg(WB, flagTy);
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpNegOne = abi.fpArg(WB, -1.0, "fp.negone");
  Value *realOne = isComplex ? abi.realFpArg(WB, 1.0, "real.one") : fpOne;

  auto elemPtr = [&](IRBuilder<> &B, Value *base, Value *ld, Value *r,
                     Value *c) {
    return asBlasElemPtr(
        B, lookup_with_layout(B, fpType, layout, base, ld, r, c), fpType);
  };
  // A complex element is represented as a vector, but is only aligned as its
  // real type.
  const Align elemAlign = DL.getABITypeAlign(realTy);
  auto loadElem = [&](IRBuilder<> &B, Value *ptr) {
    return B.CreateAlignedLoad(fpType, ptr, elemAlign);
  };
  auto storeElem = [&](IRBuilder<> &B, Value *val, Value *ptr) {
    B.CreateAlignedStore(val, ptr, elemAlign);
  };
  auto creal = [&](IRBuilder<> &B, Value *z) {
    return isComplex ? B.CreateExtractElement(z, uint64_t(0)) : z;
  };
  auto cimag = [&](IRBuilder<> &B, Value *z) {
    return isComplex ? B.CreateExtractElement(z, uint64_t(1)) : zeroReal;
  };
  auto cmake = [&](IRBuilder<> &B, Value *r, Value *im) {
    Value *v = B.CreateInsertElement(UndefValue::get(fpType), r, uint64_t(0));
    return B.CreateInsertElement(v, im, uint64_t(1));
  };
  auto cfromReal = [&](IRBuilder<> &B, Value *r) {
    return isComplex ? cmake(B, r, zeroReal) : r;
  };
  auto cscaleReal = [&](IRBuilder<> &B, Value *z, Value *s) {
    if (!isComplex)
      return B.CreateFMul(z, s);
    Value *re = B.CreateFMul(creal(B, z), s);
    Value *im = B.CreateFMul(cimag(B, z), s);
    return cmake(B, re, im);
  };
  auto cmulConj = [&](IRBuilder<> &B, Value *a, Value *b) {
    if (!isComplex)
      return B.CreateFMul(a, b);
    Value *ar = creal(B, a), *ai = cimag(B, a);
    Value *br = creal(B, b), *bi = cimag(B, b);
    Value *arbr = B.CreateFMul(ar, br);
    Value *aibi = B.CreateFMul(ai, bi);
    Value *re = B.CreateFAdd(arbr, aibi);
    Value *aibr = B.CreateFMul(ai, br);
    Value *arbi = B.CreateFMul(ar, bi);
    Value *im = B.CreateFSub(aibr, arbi);
    return cmake(B, re, im);
  };

  uint64_t elemSize = DL.getTypeAllocSize(fpType);
  Type *sizeTy = DL.getIntPtrType(Ctx);
  Value *panelBytes = ConstantInt::get(sizeTy, kNB * kNB * elemSize);

  // Blocked forward-mode Cholesky (Murray 2016) with panel width kNB.
  emitBlasFor(WB, zero, nVal, kNB, "blk", [&](Value *k) {
    Value *avail = WB.CreateSub(nVal, k);
    Value *nb =
        WB.CreateSelect(WB.CreateICmpSLT(avail, nbConst), avail, nbConst, "nb");
    Value *k1 = WB.CreateAdd(k, nb);
    Value *rem = WB.CreateSub(nVal, k1, "rem");

    // Unblocked diagonal panel: A[k:k1, k:k1], caching v and dv on the stack
    // and updating the trailing triangle with a single stride-1 inner loop.
    emitBlasFor(WB, zero, nb, 1, "diag", [&](Value *p) {
      Value *gp = WB.CreateAdd(k, p);
      Value *app = loadElem(WB, elemPtr(WB, A, ldaVal, gp, gp));
      Value *lpp = creal(WB, app);
      Value *invLpp = WB.CreateFDiv(oneReal, lpp, "inv.lpp");
      Value *dAppPtr = elemPtr(WB, dA, lddaVal, gp, gp);
      Value *dApp = loadElem(WB, dAppPtr);
      Value *dAppRe = creal(WB, dApp);
      Value *halfInv = WB.CreateFMul(halfReal, invLpp);
      Value *dpp = WB.CreateFMul(dAppRe, halfInv);
      storeElem(WB, cfromReal(WB, dpp), dAppPtr);

      Value *p1 = WB.CreateAdd(p, one);
      emitBlasFor(WB, p1, nb, 1, "col", [&](Value *i) {
        Value *gi = WB.CreateAdd(k, i);
        Value *r = WB.CreateSelect(lower, gi, gp);
        Value *c = WB.CreateSelect(lower, gp, gi);
        Value *vi = loadElem(WB, elemPtr(WB, A, ldaVal, r, c));
        Value *dviPtr = elemPtr(WB, dA, lddaVal, r, c);
        Value *dvi = loadElem(WB, dviPtr);
        Value *scaledVi = cscaleReal(WB, vi, dpp);
        Value *diff = WB.CreateFSub(dvi, scaledVi);
        Value *upd = cscaleReal(WB, diff, invLpp);
        storeElem(WB, upd, dviPtr);
        Value *vSlot = WB.CreateInBoundsGEP(fpType, vBufPtr, i);
        Value *dvSlot = WB.CreateInBoundsGEP(fpType, dvBufPtr, i);
        WB.CreateAlignedStore(vi, vSlot, elemAlign);
        WB.CreateAlignedStore(upd, dvSlot, elemAlign);
      });
      emitBlasFor(WB, p1, nb, 1, "rj", [&](Value *j) {
        Value *gj = WB.CreateAdd(k, j);
        Value *vjSlot = WB.CreateInBoundsGEP(fpType, vBufPtr, j);
        Value *dvjSlot = WB.CreateInBoundsGEP(fpType, dvBufPtr, j);
        Value *vj = WB.CreateAlignedLoad(fpType, vjSlot, elemAlign);
        Value *dvj = WB.CreateAlignedLoad(fpType, dvjSlot, elemAlign);
        Value *iStart = WB.CreateSelect(startsAtDiag, j, p1);
        Value *j1 = WB.CreateAdd(j, one);
        Value *iEnd = WB.CreateSelect(startsAtDiag, nb, j1);
        // Contiguous slice dA[k + i, gj] (col-major) or dA[gj, k + i]
        // (row-major); both have base offset gj * ldda + k and stride 1 in i.
        Value *colBase = asBlasElemPtr(
            WB, lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, k, gj),
            fpType);
        IRBuilder<>::FastMathFlagGuard FMFG(WB);
        WB.setFastMathFlags(getFast());
        emitBlasFor(WB, iStart, iEnd, 1, "ri", [&](Value *i) {
          Value *viSlot = WB.CreateInBoundsGEP(fpType, vBufPtr, i);
          Value *dviSlot = WB.CreateInBoundsGEP(fpType, dvBufPtr, i);
          Value *vi = WB.CreateAlignedLoad(fpType, viSlot, elemAlign);
          Value *dvi = WB.CreateAlignedLoad(fpType, dviSlot, elemAlign);
          Value *dstPtr = WB.CreateInBoundsGEP(fpType, colBase, i);
          Value *cur = loadElem(WB, dstPtr);
          Value *t1 = cmulConj(WB, dvi, vj);
          Value *t2 = cmulConj(WB, vi, dvj);
          Value *delta = WB.CreateFAdd(t1, t2);
          if (isComplex) {
            Value *dre = creal(WB, delta);
            Value *dim = WB.CreateFMul(cimag(WB, delta), imSign);
            delta = cmake(WB, dre, dim);
          }
          Value *res = WB.CreateFSub(cur, delta);
          storeElem(WB, res, dstPtr);
        });
      });
    });

    BasicBlock *trailBB = BasicBlock::Create(Ctx, "trail", F);
    BasicBlock *nextBlk = BasicBlock::Create(Ctx, "blk.cont", F);
    WB.CreateCondBr(WB.CreateICmpSGT(rem, zero), trailBB, nextBlk);

    WB.SetInsertPoint(trailBB);
    // rem > 0 guarantees nb == kNB. Copy uplo triangle of dA[k:k1, k:k1] into
    // zeroed stack panel so gemm never reads the opposite triangle.
    emitBlasZeroBytes(WB, panel, panelBytes);
    emitBlasFor(WB, zero, nb, 1, "pi", [&](Value *i) {
      Value *i1 = WB.CreateAdd(i, one);
      emitBlasFor(WB, zero, i1, 1, "pj", [&](Value *j) {
        Value *r = WB.CreateSelect(lower, i, j);
        Value *c = WB.CreateSelect(lower, j, i);
        Value *gr = WB.CreateAdd(k, r);
        Value *gc = WB.CreateAdd(k, c);
        Value *val = loadElem(WB, elemPtr(WB, dA, lddaVal, gr, gc));
        storeElem(WB, val, elemPtr(WB, panelArg, nbConst, r, c));
      });
    });

    Value *blasRem = abi.intArg(WB, rem, "rem");
    Value *A00 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k, k);
    Value *dA11 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k1, k1);
    StringRef r2k = isComplex ? "her2k" : "syr2k";
    BasicBlock *loBB = BasicBlock::Create(Ctx, "trail.lo", F);
    BasicBlock *upBB = BasicBlock::Create(Ctx, "trail.up", F);
    WB.CreateCondBr(lower, loBB, upBB);

    WB.SetInsertPoint(loBB);
    Value *A10 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k1, k);
    Value *dA10 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k1, k);
    abi.call(WB, "gemm", 2, lead,
             {transN, transH, blasRem, blasNB, blasNB, fpNegOne, A10, lda,
              panelArg, blasNB, fpOne, dA10, ldda});
    abi.call(WB, "trsm", 4, lead,
             {sideR, uplo, transH, diagN, blasRem, blasNB, fpOne, A00, lda,
              dA10, ldda});
    abi.call(WB, r2k, 2, lead,
             {uplo, transN, blasRem, blasNB, fpNegOne, A10, lda, dA10, ldda,
              realOne, dA11, ldda});
    WB.CreateBr(nextBlk);

    WB.SetInsertPoint(upBB);
    Value *A01 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k, k1);
    Value *dA01 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k, k1);
    abi.call(WB, "gemm", 2, lead,
             {transH, transN, blasNB, blasRem, blasNB, fpNegOne, panelArg,
              blasNB, A01, lda, fpOne, dA01, ldda});
    abi.call(WB, "trsm", 4, lead,
             {sideL, uplo, transH, diagN, blasNB, blasRem, fpOne, A00, lda,
              dA01, ldda});
    abi.call(WB, r2k, 2, lead,
             {uplo, transH, blasRem, blasNB, fpNegOne, A01, lda, dA01, ldda,
              realOne, dA11, ldda});
    WB.CreateBr(nextBlk);

    WB.SetInsertPoint(nextBlk);
  });

  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

static Value *potrfElemPtr(IRBuilder<> &B, Type *fpType, Value *layout,
                           Value *base, Value *ld, Value *r, Value *c) {
  return asBlasElemPtr(B, lookup_with_layout(B, fpType, layout, base, ld, r, c),
                       fpType);
}

/// Real part of \p z (\p z itself for a real type).
static Value *emitBlasReal(IRBuilder<> &B, Value *z) {
  return z->getType()->isVectorTy() ? B.CreateExtractElement(z, uint64_t(0))
                                    : z;
}

/// \p z times the real scalar \p s.
static Value *emitBlasScaleByReal(IRBuilder<> &B, Value *z, Value *s) {
  if (!z->getType()->isVectorTy())
    return B.CreateFMul(z, s);
  Value *zr = B.CreateExtractElement(z, uint64_t(0));
  Value *zi = B.CreateExtractElement(z, uint64_t(1));
  Value *re = B.CreateFMul(zr, s);
  Value *im = B.CreateFMul(zi, s);
  Value *v =
      B.CreateInsertElement(UndefValue::get(z->getType()), re, uint64_t(0));
  return B.CreateInsertElement(v, im, uint64_t(1));
}

/// (conjA ? conj(a) : a) * b.
static Value *emitBlasMul(IRBuilder<> &B, Value *a, Value *b, bool conjA) {
  if (!a->getType()->isVectorTy())
    return B.CreateFMul(a, b);
  return emitBlasComplexMul(B, a, b, conjA);
}

/// Re(conj(a) * b).
static Value *emitBlasRealConjMul(IRBuilder<> &B, Value *a, Value *b) {
  if (!a->getType()->isVectorTy())
    return B.CreateFMul(a, b);
  Value *ar = B.CreateExtractElement(a, uint64_t(0));
  Value *br = B.CreateExtractElement(b, uint64_t(0));
  Value *re = B.CreateFMul(ar, br);
  Value *ai = B.CreateExtractElement(a, uint64_t(1));
  Value *bi = B.CreateExtractElement(b, uint64_t(1));
  Value *im = B.CreateFMul(ai, bi);
  return B.CreateFAdd(re, im);
}

void callPotrfRev(IRBuilder<> &B, BlasInfo blas, StringRef calledName,
                  Type *blasFPType, Type *blasIntType, Type *vecType,
                  ArrayRef<Value *> args, ArrayRef<OperandBundleDef> bundles,
                  Value *cond) {
  const BlasHelperABI abi(B.getContext(), blas, calledName, blasFPType,
                          blasIntType, vecType);
  const bool byRef = abi.byRef();
  const unsigned off = abi.hasLeadArg() ? 1 : 0;
  assert(args.size() == off + 6 &&
         "PotrfRev expects [layout/handle,] uplo, n, A, lda, dA, ldda");
  const BlasArgAccess S =
      byRef ? BlasArgAccess::ReadOnly : BlasArgAccess::Value;
  SmallVector<BlasArgAccess, 7> acc;
  if (off)
    acc.push_back(BlasArgAccess::Value);
  acc.append({S, S, BlasArgAccess::ReadOnly, S, BlasArgAccess::ReadWrite, S});
  Function *F =
      getOrInsertBlasHelper(B, abi, "__enzyme_potrf_rev", args, bundles, cond,
                            acc, /*mayAllocTmp=*/false);
  if (!F)
    return;

  Type *fpType = abi.fpType;
  Type *eltTy = fpType->getScalarType();
  const bool isComplex = isa<FixedVectorType>(fpType);
  IntegerType *intType = abi.intType;
  const bool cublas = abi.cublas();
  Value *lead = off ? F->getArg(0) : nullptr;
  Value *layout = abi.cblas() ? lead : nullptr;
  Value *uplo = F->getArg(off);
  Value *n = F->getArg(off + 1);
  Value *A = F->getArg(off + 2);
  Value *lda = F->getArg(off + 3);
  Value *dA = F->getArg(off + 4);
  Value *ldda = F->getArg(off + 5);

  constexpr int64_t kNB = 64;
  LLVMContext &Ctx = F->getContext();
  const DataLayout &DL = F->getParent()->getDataLayout();
  // A complex element is a vector, but is only aligned as its real type.
  const Align elemAlign = DL.getABITypeAlign(eltTy);
  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *work = BasicBlock::Create(Ctx, "work", F);
  BasicBlock *exit = BasicBlock::Create(Ctx, "exit", F);
  Value *zero = ConstantInt::get(intType, 0);
  Value *one = ConstantInt::get(intType, 1);
  Value *nbConst = ConstantInt::get(intType, kNB);
  Value *oneReal = ConstantFP::get(eltTy, 1.0);
  Value *halfReal = ConstantFP::get(eltTy, 0.5);
  Value *twoReal = ConstantFP::get(eltTy, 2.0);
  Value *zeroFP = Constant::getNullValue(fpType);

  IRBuilder<> EB(entry);
  AllocaInst *panel = EB.CreateAlloca(ArrayType::get(fpType, kNB * kNB),
                                      nullptr, "potrf.panel");
  panel->setAlignment(Align(16));
  AllocaInst *vBuf =
      EB.CreateAlloca(ArrayType::get(fpType, kNB), nullptr, "potrf.v");
  vBuf->setAlignment(Align(16));
  AllocaInst *accBuf =
      EB.CreateAlloca(ArrayType::get(fpType, kNB), nullptr, "potrf.acc.buf");
  accBuf->setAlignment(Align(16));
  AllocaInst *accSlot = EB.CreateAlloca(fpType, nullptr, "potrf.acc");
  AllocaInst *dppSlot = EB.CreateAlloca(eltTy, nullptr, "potrf.dpp");
  Value *nVal = load_if_ref(EB, intType, n, byRef);
  EB.CreateCondBr(EB.CreateICmpSLE(nVal, zero), exit, work);

  IRBuilder<> WB(work);
  Value *lower = is_lower(WB, uplo, byRef, cublas);
  Value *rowMajor =
      layout ? WB.CreateICmpEQ(layout, ConstantInt::get(layout->getType(), 101))
             : WB.getFalse();
  // In col-major lower or row-major upper, stored triangle slice j spans
  // [j + 1, nb); in col-major upper or row-major lower, it spans [p + 1, j).
  Value *startsAtDiag = WB.CreateXor(lower, rowMajor, "starts.at.diag");
  Value *ldaVal = load_if_ref(WB, intType, lda, byRef);
  Value *lddaVal = load_if_ref(WB, intType, ldda, byRef);
  Value *panelArg = castToBlasType(WB, panel, vecType);
  Value *vBufPtr = asBlasElemPtr(WB, vBuf, fpType);
  Value *accBufPtr = asBlasElemPtr(WB, accBuf, fpType);
  Value *blasNB = abi.intArg(WB, nbConst, "nb");
  Type *flagTy = uplo->getType();
  Value *sideL = abi.sideArg(WB, flagTy, /*isLeft=*/true);
  Value *sideR = abi.sideArg(WB, flagTy, /*isLeft=*/false);
  Value *transN = abi.transCharArg(WB, flagTy, 'N');
  Value *transH = abi.transCharArg(WB, flagTy, isComplex ? 'C' : 'T');
  Value *diagN = abi.nonUnitDiagArg(WB, flagTy);
  Value *fpZero = abi.fpArg(WB, 0.0, "fp.zero");
  Value *fpOne = abi.fpArg(WB, 1.0, "fp.one");
  Value *fpNegOne = abi.fpArg(WB, -1.0, "fp.negone");
  StringRef symm = isComplex ? "hemm" : "symm";

  // Blocked reverse-mode Cholesky (Murray 2016) under triangle-only storage,
  // stepping k = ((n - 1) / kNB) * kNB down to 0. A = F F^H with F = L (lower)
  // or F = U^H (upper); ^H is ^T for real types.
  Value *nMinus1 = WB.CreateSub(nVal, one);
  Value *kStart = WB.CreateMul(WB.CreateSDiv(nMinus1, nbConst), nbConst);
  BlasForLoop BlkL = beginBlasFor(WB, kStart, zero, -kNB, "blk");
  Value *k = BlkL.iv;
  Value *avail = WB.CreateSub(nVal, k);
  Value *nb =
      WB.CreateSelect(WB.CreateICmpSLT(avail, nbConst), avail, nbConst, "nb");
  Value *k1 = WB.CreateAdd(k, nb);
  Value *rem = WB.CreateSub(nVal, k1, "rem");

  BasicBlock *trailBB = BasicBlock::Create(Ctx, "trail", F);
  BasicBlock *diagBB = BasicBlock::Create(Ctx, "diag.panel", F);
  WB.CreateCondBr(WB.CreateICmpSGT(rem, zero), trailBB, diagBB);

  WB.SetInsertPoint(trailBB);
  // rem > 0 guarantees nb == kNB.
  Value *blasRem = abi.intArg(WB, rem, "rem");
  Value *A00 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k, k);
  Value *dA11 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k1, k1);
  // The stored triangle of dA11 weights its diagonal by 2: H11 below is dA11
  // with a doubled (real) diagonal.
  emitBlasScaleRealDiag(WB, abi, lead, blasRem, dA11, lddaVal, 2.0, "sc2");
  BasicBlock *loBB = BasicBlock::Create(Ctx, "trail.lo", F);
  BasicBlock *upBB = BasicBlock::Create(Ctx, "trail.up", F);
  BasicBlock *trailEndBB = BasicBlock::Create(Ctx, "trail.end", F);
  WB.CreateCondBr(lower, loBB, upBB);

  // Lower: dL10 -= H11 * L10; dA10 = dL10 * L00^{-1};
  //        dL00 -= tril(dA10^H * L10).
  WB.SetInsertPoint(loBB);
  Value *A10 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k1, k);
  Value *dA10 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k1, k);
  abi.call(WB, symm, 2, lead,
           {sideL, uplo, blasRem, blasNB, fpNegOne, dA11, ldda, A10, lda, fpOne,
            dA10, ldda});
  abi.call(WB, "trsm", 4, lead,
           {sideR, uplo, transN, diagN, blasRem, blasNB, fpOne, A00, lda, dA10,
            ldda});
  abi.call(WB, "gemm", 2, lead,
           {transH, transN, blasNB, blasNB, blasRem, fpNegOne, dA10, ldda, A10,
            lda, fpZero, panelArg, blasNB});
  WB.CreateBr(trailEndBB);

  // Upper: dU01 -= U01 * H11; dA01 = U00^{-1} * dU01;
  //        dU00 -= triu(U01 * dA01^H).
  WB.SetInsertPoint(upBB);
  Value *A01 = lookup_with_layout(WB, fpType, layout, A, ldaVal, k, k1);
  Value *dA01 = lookup_with_layout(WB, fpType, layout, dA, lddaVal, k, k1);
  abi.call(WB, symm, 2, lead,
           {sideR, uplo, blasNB, blasRem, fpNegOne, dA11, ldda, A01, lda, fpOne,
            dA01, ldda});
  abi.call(WB, "trsm", 4, lead,
           {sideL, uplo, transN, diagN, blasNB, blasRem, fpOne, A00, lda, dA01,
            ldda});
  abi.call(WB, "gemm", 2, lead,
           {transN, transH, blasNB, blasNB, blasRem, fpNegOne, A01, lda, dA01,
            ldda, fpZero, panelArg, blasNB});
  WB.CreateBr(trailEndBB);

  WB.SetInsertPoint(trailEndBB);
  emitBlasScaleRealDiag(WB, abi, lead, blasRem, dA11, lddaVal, 0.5, "sc05");
  // dA[k:k1, k:k1] += the uplo triangle of the panel.
  BlasForLoop AddJ = beginBlasFor(WB, zero, nb, 1, "add.j");
  Value *addJ1 = WB.CreateAdd(AddJ.iv, one);
  Value *addStart = WB.CreateSelect(lower, AddJ.iv, zero);
  Value *addEnd = WB.CreateSelect(lower, nb, addJ1);
  BlasForLoop AddI = beginBlasFor(WB, addStart, addEnd, 1, "add.i");
  Value *addPvPtr =
      potrfElemPtr(WB, fpType, layout, panelArg, nbConst, AddI.iv, AddJ.iv);
  Value *addPv = WB.CreateAlignedLoad(fpType, addPvPtr, elemAlign);
  Value *addGi = WB.CreateAdd(k, AddI.iv);
  Value *addGj = WB.CreateAdd(k, AddJ.iv);
  Value *addDp = potrfElemPtr(WB, fpType, layout, dA, lddaVal, addGi, addGj);
  Value *addCur = WB.CreateAlignedLoad(fpType, addDp, elemAlign);
  Value *addSum = WB.CreateFAdd(addCur, addPv);
  WB.CreateAlignedStore(addSum, addDp, elemAlign);
  endBlasFor(WB, AddI);
  endBlasFor(WB, AddJ);
  WB.CreateBr(diagBB);

  // Unblocked diagonal panel, p = nb - 1 down to 0, with v = F[p+1:nb, p]:
  //   acc[i] = dF[i, p] - 2 Re(S[i, i]) v[i] - sum_{j != i} H[i, j] v[j],
  // visiting the stored strict triangle S once with stride-1 inner access.
  WB.SetInsertPoint(diagBB);
  Value *nbMinus1 = WB.CreateSub(nb, one);
  BlasForLoop DiagL = beginBlasFor(WB, nbMinus1, zero, -1, "diag");
  Value *p = DiagL.iv;
  Value *gp = WB.CreateAdd(k, p);
  Value *appPtr = potrfElemPtr(WB, fpType, layout, A, ldaVal, gp, gp);
  Value *appVal = WB.CreateAlignedLoad(fpType, appPtr, elemAlign);
  Value *lpp = emitBlasReal(WB, appVal);
  Value *invLpp = WB.CreateFDiv(oneReal, lpp, "inv.lpp");
  Value *dppPtr = potrfElemPtr(WB, fpType, layout, dA, lddaVal, gp, gp);
  // The diagonal of F is real: an imaginary adjoint on it is discarded.
  Value *dppInit = WB.CreateAlignedLoad(fpType, dppPtr, elemAlign);
  WB.CreateStore(emitBlasReal(WB, dppInit), dppSlot);
  Value *p1 = WB.CreateAdd(p, one);

  BlasForLoop InitL = beginBlasFor(WB, p1, nb, 1, "di.init");
  Value *gi = WB.CreateAdd(k, InitL.iv);
  Value *ri = WB.CreateSelect(lower, gi, gp);
  Value *ci = WB.CreateSelect(lower, gp, gi);
  Value *viPtr = potrfElemPtr(WB, fpType, layout, A, ldaVal, ri, ci);
  Value *vi = WB.CreateAlignedLoad(fpType, viPtr, elemAlign);
  Value *vSlotPtr = WB.CreateInBoundsGEP(fpType, vBufPtr, InitL.iv);
  WB.CreateAlignedStore(vi, vSlotPtr, elemAlign);
  Value *dviInitPtr = potrfElemPtr(WB, fpType, layout, dA, lddaVal, ri, ci);
  Value *curDvi = WB.CreateAlignedLoad(fpType, dviInitPtr, elemAlign);
  Value *siiPtr = potrfElemPtr(WB, fpType, layout, dA, lddaVal, gi, gi);
  Value *siiRaw = WB.CreateAlignedLoad(fpType, siiPtr, elemAlign);
  Value *sii = emitBlasReal(WB, siiRaw);
  Value *twoSii = WB.CreateFMul(twoReal, sii);
  Value *diagTerm = emitBlasScaleByReal(WB, vi, twoSii);
  Value *initAcc = WB.CreateFSub(curDvi, diagTerm);
  Value *initAccPtr = WB.CreateInBoundsGEP(fpType, accBufPtr, InitL.iv);
  WB.CreateAlignedStore(initAcc, initAccPtr, elemAlign);
  endBlasFor(WB, InitL);

  BlasForLoop DjL = beginBlasFor(WB, p1, nb, 1, "dj");
  Value *j = DjL.iv;
  Value *gj = WB.CreateAdd(k, j);
  Value *vjPtr = WB.CreateInBoundsGEP(fpType, vBufPtr, j);
  Value *vj = WB.CreateAlignedLoad(fpType, vjPtr, elemAlign);
  WB.CreateAlignedStore(zeroFP, accSlot, elemAlign);
  // Contiguous slice dA[k + i, k + j] (col-major) or dA[k + j, k + i]
  // (row-major); both have base offset (k + j) * ldda + k and stride 1 in i.
  // startsAtDiag (i in [j + 1, nb)): acc[i] -= s * vj, dot += conj(s) * vi.
  // otherwise    (i in [p + 1, j)):  acc[i] -= conj(s) * vj, dot += s * vi.
  Value *colBase = asBlasElemPtr(
      WB, lookup_with_layout(WB, fpType, nullptr, dA, lddaVal, k, gj), fpType);
  BasicBlock *sdTrueBB = BasicBlock::Create(Ctx, "di.sd1", F);
  BasicBlock *sdFalseBB = BasicBlock::Create(Ctx, "di.sd0", F);
  BasicBlock *sdDoneBB = BasicBlock::Create(Ctx, "di.done", F);
  WB.CreateCondBr(startsAtDiag, sdTrueBB, sdFalseBB);
  for (int sd = 1; sd >= 0; --sd) {
    WB.SetInsertPoint(sd ? sdTrueBB : sdFalseBB);
    IRBuilder<>::FastMathFlagGuard FMFG(WB);
    WB.setFastMathFlags(getFast());
    Value *iStart = sd ? WB.CreateAdd(j, one) : p1;
    Value *iEnd = sd ? nb : j;
    BlasForLoop DiL = beginBlasFor(WB, iStart, iEnd, 1, sd ? "di.s1" : "di.s0");
    Value *sijPtr = WB.CreateInBoundsGEP(fpType, colBase, DiL.iv);
    Value *sij = WB.CreateAlignedLoad(fpType, sijPtr, elemAlign);
    Value *accIPtr = WB.CreateInBoundsGEP(fpType, accBufPtr, DiL.iv);
    Value *accI = WB.CreateAlignedLoad(fpType, accIPtr, elemAlign);
    Value *prodJ = emitBlasMul(WB, sij, vj, /*conjA=*/!sd);
    Value *newAccI = WB.CreateFSub(accI, prodJ);
    WB.CreateAlignedStore(newAccI, accIPtr, elemAlign);
    Value *viCurPtr = WB.CreateInBoundsGEP(fpType, vBufPtr, DiL.iv);
    Value *viCur = WB.CreateAlignedLoad(fpType, viCurPtr, elemAlign);
    Value *dot = WB.CreateAlignedLoad(fpType, accSlot, elemAlign);
    Value *prodI = emitBlasMul(WB, sij, viCur, /*conjA=*/sd != 0);
    Value *newDot = WB.CreateFAdd(dot, prodI);
    WB.CreateAlignedStore(newDot, accSlot, elemAlign);
    endBlasFor(WB, DiL);
    WB.CreateBr(sdDoneBB);
  }
  WB.SetInsertPoint(sdDoneBB);
  Value *accJPtr = WB.CreateInBoundsGEP(fpType, accBufPtr, j);
  Value *accJ = WB.CreateAlignedLoad(fpType, accJPtr, elemAlign);
  Value *dotVal = WB.CreateAlignedLoad(fpType, accSlot, elemAlign);
  Value *newAccJ = WB.CreateFSub(accJ, dotVal);
  WB.CreateAlignedStore(newAccJ, accJPtr, elemAlign);
  endBlasFor(WB, DjL);

  BlasForLoop FinL = beginBlasFor(WB, p1, nb, 1, "di.fin");
  Value *fGi = WB.CreateAdd(k, FinL.iv);
  Value *fRi = WB.CreateSelect(lower, fGi, gp);
  Value *fCi = WB.CreateSelect(lower, gp, fGi);
  Value *fViPtr = WB.CreateInBoundsGEP(fpType, vBufPtr, FinL.iv);
  Value *fVi = WB.CreateAlignedLoad(fpType, fViPtr, elemAlign);
  Value *fAccIPtr = WB.CreateInBoundsGEP(fpType, accBufPtr, FinL.iv);
  Value *fAccI = WB.CreateAlignedLoad(fpType, fAccIPtr, elemAlign);
  Value *dvi = emitBlasScaleByReal(WB, fAccI, invLpp);
  Value *dviPtr = potrfElemPtr(WB, fpType, layout, dA, lddaVal, fRi, fCi);
  WB.CreateAlignedStore(dvi, dviPtr, elemAlign);
  Value *curDpp = WB.CreateLoad(eltTy, dppSlot);
  Value *dotReal = emitBlasRealConjMul(WB, fVi, dvi);
  Value *newDpp = WB.CreateFSub(curDpp, dotReal);
  WB.CreateStore(newDpp, dppSlot);
  endBlasFor(WB, FinL);

  Value *dppVal = WB.CreateLoad(eltTy, dppSlot);
  Value *halfInv = WB.CreateFMul(halfReal, invLpp);
  Value *finalRe = WB.CreateFMul(dppVal, halfInv);
  Value *finalDpp = isComplex
                        ? WB.CreateInsertElement(zeroFP, finalRe, uint64_t(0))
                        : finalRe;
  WB.CreateAlignedStore(finalDpp, dppPtr, elemAlign);
  endBlasFor(WB, DiagL);
  endBlasFor(WB, BlkL);

  WB.CreateBr(exit);
  ReturnInst::Create(Ctx, exit);
  verifyBlasHelper(F);
}

void callMemcpyStridedBlas(llvm::IRBuilder<> &B, llvm::Module &M, BlasInfo blas,
                           llvm::ArrayRef<llvm::Value *> args,
                           llvm::Type *copy_retty,
                           llvm::ArrayRef<llvm::OperandBundleDef> bundles) {
  const bool cublasv2 = blas.cublasv2();
  auto copy_name = std::string(blas.prefix) + blas.floatType + "copy" +
                   (cublasv2 ? "" : blas.suffix);

  SmallVector<Type *, 1> tys;
  for (auto arg : args)
    tys.push_back(arg->getType());

  FunctionType *FT = FunctionType::get(copy_retty, tys, false);
  auto fn = M.getOrInsertFunction(copy_name, FT);
  B.CreateCall(fn, args, bundles);
  if (auto F = GetFunctionFromValue(fn.getCallee()))
    attributeKnownFunctions(*F);
}

void callMemcpyStridedLapack(llvm::IRBuilder<> &B, llvm::Module &M,
                             BlasInfo blas, llvm::ArrayRef<llvm::Value *> args,
                             llvm::ArrayRef<llvm::OperandBundleDef> bundles) {
  auto copy_name =
      std::string(blas.prefix) + blas.floatType + "lacpy" + blas.suffix;

  SmallVector<Type *, 1> tys;
  for (auto arg : args)
    tys.push_back(arg->getType());

  auto FT = FunctionType::get(Type::getVoidTy(M.getContext()), tys, false);
  auto fn = M.getOrInsertFunction(copy_name, FT);
  B.CreateCall(fn, args, bundles);

  if (auto F = GetFunctionFromValue(fn.getCallee()))
    attributeKnownFunctions(*F);
}

static Value *emitInnerProdDot(IRBuilder<> &DB, const BlasInfo &blas,
                               StringRef calledName, Type *fpTy, Type *BlasIT,
                               Type *BlasPT, Type *blasFPType,
                               FunctionCallee FDot, Value *lead, Value *blasOne,
                               AllocaInst *dotRes, Type *dotResArgTy,
                               bool cublas, bool cublasv2, Value *lenArg,
                               Value *xArg, Value *yArg) {
  const bool isComplex = blas.isComplex();
  // For complex Frobenius inner product <B, A> = sum(conj(B_ij) * A_ij), pass
  // B (yArg) first so dotc conjugates B and leaves A (dC) unconjugated.
  if (isComplex && !cublas)
    return callDotC(DB, blas, calledName, blasFPType, BlasIT, BlasPT,
                    {lenArg, yArg, blasOne, xArg, blasOne}, {},
                    /*isConj=*/true);
  Value *firstVec = isComplex ? yArg : xArg;
  Value *secondVec = isComplex ? xArg : yArg;
  SmallVector<Value *, 7> dotArgs;
  if (cublas)
    dotArgs.push_back(lead);
  dotArgs.append({lenArg, firstVec, blasOne, secondVec, blasOne});
  if (cublasv2)
    dotArgs.push_back(castToBlasType(DB, dotRes, dotResArgTy));
  CallInst *dotCall = DB.CreateCall(FDot, dotArgs);
  if (cublasv2)
    return DB.CreateLoad(fpTy, dotRes, "dot.val");
  if (isComplex)
    return convertComplexReturn(DB, dotCall, fpTy);
  return dotCall;
}

llvm::CallInst *
getorInsertInnerProd(llvm::IRBuilder<> &B, llvm::Module &M, BlasInfo blas,
                     llvm::StringRef calledName, IntegerType *IT, Type *BlasPT,
                     Type *BlasIT, Type *fpTy,
                     llvm::ArrayRef<llvm::Value *> args,
                     const llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                     bool byRef, bool cublas, bool julia_decl) {
  assert(fpTy->isFPOrFPVectorTy() &&
         "getorInsertInnerProd expects floating-point or complex vector type");
  LLVMContext &Ctx = M.getContext();
  const bool cblas = blas.prefix == "cblas_";
  const bool isComplex = blas.isComplex();
  const bool hasLead = cblas || cublas;
  const bool cublasv2 = blas.cublasv2();
  const unsigned off = hasLead ? 1 : 0;
  assert(args.size() == off + 5 &&
         "getorInsertInnerProd expects [lead,] m, n, A, lda, B");

  SmallVector<Type *, 6> paramTys;
  for (Value *arg : args)
    paramTys.push_back(arg->getType());
  auto FInnerProdT = FunctionType::get(fpTy, paramTys, false);

  // Add inner_prod call if not already present. Include blas.prefix and any
  // Julia ejl decoration so Fortran, CBLAS, cuBLAS, and ejl wrappers do not
  // collide in a module, while keeping the canonical __enzyme_inner_prodd_64_
  // name for plain Fortran calls.
  std::string prod_name =
      "__enzyme_inner_prod" + blas.prefix + blas.floatType + blas.suffix;
  if (startsWith(calledName, "ejl")) {
    auto &&[ejlPrefix, ejlName, ejlPostfix] = tripleSplitDollar(calledName);
    (void)ejlName;
    prod_name += "_" + ejlPrefix.str() + "_" + ejlPostfix.str();
  }
  if (Function *existing = M.getFunction(prod_name)) {
    if (existing->getFunctionType() != FInnerProdT) {
      for (Type *ty : paramTys)
        appendTypeKey(prod_name, ty);
    }
  }
  Function *F =
      cast<Function>(M.getOrInsertFunction(prod_name, FInnerProdT).getCallee());

  if (!F->empty())
    return B.CreateCall(F, args, bundles);

  // Add dot/dotc call if not already present (on CPU, complex uses callDotC
  // directly to avoid the Fortran zdotc_/cdotc_ ABI hazard).
  const bool useDotDecl = !isComplex || cublas;
  std::string rawDotName =
      useDotDecl ? blas.funcName(isComplex ? "dotc" : "dot") : std::string();
  Type *dotResArgTy = nullptr;
  FunctionCallee FDot;
  if (useDotDecl) {
    std::string dot_name = getRenamedPerCallingConv(calledName, rawDotName);
    Function *existingDot = M.getFunction(dot_name);
    SmallVector<Type *, 7> dotArgTys;
    if (cublas)
      dotArgTys.push_back(paramTys[0]);
    dotArgTys.append({BlasIT, BlasPT, BlasIT, BlasPT, BlasIT});
    if (cublasv2) {
      dotResArgTy =
          (existingDot && existingDot->getFunctionType()->getNumParams() == 7)
              ? existingDot->getFunctionType()->getParamType(6)
              : getUnqual(fpTy);
      dotArgTys.push_back(dotResArgTy);
    }
    Type *dotRetTy =
        cublasv2 ? (existingDot ? existingDot->getReturnType() : B.getVoidTy())
                 : (existingDot ? existingDot->getReturnType() : fpTy);
    auto FDotT = FunctionType::get(dotRetTy, dotArgTys, false);
    FDot = M.getOrInsertFunction(dot_name, FDotT);
  }
  Type *blasFPType =
      (byRef || cublas || (cblas && isComplex)) ? getUnqual(fpTy) : fpTy;

  // Now add the implementation for the inner_prod call.
  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::NoRecurse);
#if LLVM_VERSION_MAJOR >= 14
  F->addFnAttr(Attribute::WillReturn);
  F->addFnAttr(Attribute::MustProgress);
#else
  F->addAttribute(AttributeList::FunctionIndex, Attribute::WillReturn);
  F->addAttribute(AttributeList::FunctionIndex, Attribute::MustProgress);
#endif
  F->addFnAttr(Attribute::NoFree);
  if (!cublas)
    F->addFnAttr(Attribute::NoSync);
  F->addFnAttr(Attribute::AlwaysInline);

  bool allPtrMemArgs = !(cublas && !paramTys[0]->isPointerTy());
  if (byRef) {
    for (unsigned idx : {off + 0, off + 1, off + 3}) {
      if (paramTys[idx]->isPointerTy()) {
        addFunctionNoCapture(F, idx);
        F->addParamAttr(idx, Attribute::ReadOnly);
      } else {
        allPtrMemArgs = false;
      }
    }
  }
  for (unsigned idx : {off + 2, off + 4}) {
    if (paramTys[idx]->isPointerTy()) {
      addFunctionNoCapture(F, idx);
      F->addParamAttr(idx, Attribute::ReadOnly);
      if (!cublas)
        F->addParamAttr(idx, Attribute::NoAlias);
    } else {
      allPtrMemArgs = false;
    }
  }
  if (!cublas) {
#if LLVM_VERSION_MAJOR >= 16
    if (allPtrMemArgs)
      F->setOnlyAccessesArgMemory();
    F->setOnlyReadsMemory();
#else
    if (allPtrMemArgs)
      F->addFnAttr(Attribute::ArgMemOnly);
    F->addFnAttr(Attribute::ReadOnly);
#endif
  } else if (allPtrMemArgs) {
#if LLVM_VERSION_MAJOR >= 16
    F->setOnlyAccessesInaccessibleMemOrArgMem();
#else
    F->addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
  }

  BasicBlock *entry = BasicBlock::Create(Ctx, "entry", F);
  BasicBlock *init = BasicBlock::Create(Ctx, "init.idx", F);
  BasicBlock *fastPath = BasicBlock::Create(Ctx, "fast.path", F);
  BasicBlock *body = BasicBlock::Create(Ctx, "for.body", F);
  BasicBlock *end = BasicBlock::Create(Ctx, "for.end", F);

  // Match (FrobInnerProd<""> $layout, $m, $n, (Shadow $C), use<"AB"> /
  // input<"C">), where $B is always contiguous in the same layout as $A.
  Value *lead = nullptr;
  if (hasLead) {
    lead = F->getArg(0);
    lead->setName(cublas ? "handle" : "layout");
  }
  Value *blasm = F->getArg(off + 0);
  blasm->setName("blasm");
  Value *blasn = F->getArg(off + 1);
  blasn->setName("blasn");
  Value *matA = F->getArg(off + 2);
  matA->setName("A");
  Value *blaslda = F->getArg(off + 3);
  blaslda->setName("lda");
  Value *matB = F->getArg(off + 4);
  matB->setName("B");

  {
    IRBuilder<> B1(entry);
    AllocaInst *dotRes =
        cublasv2 ? B1.CreateAlloca(fpTy, nullptr, "dot.res") : nullptr;
    Value *blasOne = to_blas_callconv(B1, ConstantInt::get(IT, 1), byRef,
                                      cublas, nullptr, B1, "constant.one");

    if (blasOne->getType() != BlasIT) {
      if (blasOne->getType()->isPointerTy() && BlasIT->isPointerTy())
        blasOne = B1.CreatePointerCast(blasOne, BlasIT, "intcast.constant.one");
      else
        blasOne = castToBlasType(B1, blasOne, BlasIT);
    }

    Value *m = load_if_ref(B1, IT, blasm, byRef);
    Value *n = load_if_ref(B1, IT, blasn, byRef);
    Value *size = B1.CreateNUWMul(m, n, "mat.size");
    Value *blasSize = to_blas_callconv(
        B1, size, byRef, cublas, julia_decl ? IT : nullptr, B1, "mat.size");

    if (blasSize->getType() != BlasIT) {
      if (blasSize->getType()->isPointerTy() && BlasIT->isPointerTy())
        blasSize = B1.CreatePointerCast(blasSize, BlasIT, "intcast.mat.size");
      else
        blasSize = castToBlasType(B1, blasSize, BlasIT);
    }
    Value *sizeZero = B1.CreateICmpEQ(size, ConstantInt::get(IT, 0));
    B1.CreateCondBr(sizeZero, end, init);

    IRBuilder<> B2(init);
    B2.setFastMathFlags(getFast());
    Value *lda = load_if_ref(B2, IT, blaslda, byRef);
    Value *inner = m;
    Value *outer = n;
    Value *blasInner = blasm;
    if (cblas) {
      Value *rowMajor =
          B2.CreateICmpEQ(lead, ConstantInt::get(lead->getType(), 101));
      inner = B2.CreateSelect(rowMajor, n, m, "inner");
      outer = B2.CreateSelect(rowMajor, m, n, "outer");
      blasInner = castToBlasType(B2, inner, BlasIT);
    }
    Value *Afloat = asBlasElemPtr(B2, matA, fpTy);
    Value *Bfloat = asBlasElemPtr(B2, matB, fpTy);
    IntegerType *idxTy = IT->getBitWidth() < 64 ? Type::getInt64Ty(Ctx) : IT;
    Value *ldaIdx = idxTy != IT ? B2.CreateZExt(lda, idxTy, "lda.ext") : lda;
    Value *innerIdx =
        idxTy != IT ? B2.CreateZExt(inner, idxTy, "inner.ext") : inner;
    Value *isContig = B2.CreateICmpEQ(inner, lda);
    B2.CreateCondBr(isContig, fastPath, body);

    // Our second matrix is always contiguous by construction. If our first
    // matrix is contiguous too (lda == inner), use a single dot call.
    IRBuilder<> B3(fastPath);
    B3.setFastMathFlags(getFast());
    Value *blasA = castToBlasType(B3, matA, BlasPT);
    Value *blasB = castToBlasType(B3, matB, BlasPT);
    Value *fastSum = emitInnerProdDot(
        B3, blas, calledName, fpTy, BlasIT, BlasPT, blasFPType, FDot, lead,
        blasOne, dotRes, dotResArgTy, cublas, cublasv2, blasSize, blasA, blasB);
    B3.CreateBr(end);

    IRBuilder<> B4(body);
    B4.setFastMathFlags(getFast());
    PHINode *Aidx = B4.CreatePHI(idxTy, 2, "Aidx");
    PHINode *Bidx = B4.CreatePHI(idxTy, 2, "Bidx");
    PHINode *iter = B4.CreatePHI(IT, 2, "iteration");
    PHINode *sum = B4.CreatePHI(fpTy, 2, "sum");
    Aidx->addIncoming(ConstantInt::get(idxTy, 0), init);
    Bidx->addIncoming(ConstantInt::get(idxTy, 0), init);
    iter->addIncoming(ConstantInt::get(IT, 0), init);
    sum->addIncoming(Constant::getNullValue(fpTy), init);

    Value *Ai = B4.CreateInBoundsGEP(fpTy, Afloat, Aidx, "A.i");
    Value *Bi = B4.CreateInBoundsGEP(fpTy, Bfloat, Bidx, "B.i");
    Value *AiDot = castToBlasType(B4, Ai, BlasPT);
    Value *BiDot = castToBlasType(B4, Bi, BlasPT);
    Value *newDot =
        emitInnerProdDot(B4, blas, calledName, fpTy, BlasIT, BlasPT, blasFPType,
                         FDot, lead, blasOne, dotRes, dotResArgTy, cublas,
                         cublasv2, blasInner, AiDot, BiDot);

    Value *Anext = B4.CreateNUWAdd(Aidx, ldaIdx, "Aidx.next");
    Value *Bnext = B4.CreateNUWAdd(Bidx, innerIdx, "Bidx.next");
    Value *iternext = B4.CreateAdd(iter, ConstantInt::get(IT, 1), "iter.next");
    Value *sumnext = B4.CreateFAdd(sum, newDot);

    iter->addIncoming(iternext, body);
    Aidx->addIncoming(Anext, body);
    Bidx->addIncoming(Bnext, body);
    sum->addIncoming(sumnext, body);

    Value *done = B4.CreateICmpEQ(iternext, outer);
    B4.CreateCondBr(done, end, body);

    IRBuilder<> B5(end);
    PHINode *res = B5.CreatePHI(fpTy, 3, "res");
    res->addIncoming(Constant::getNullValue(fpTy), entry);
    res->addIncoming(sumnext, body);
    res->addIncoming(fastSum, fastPath);
    B5.CreateRet(res);
  }

  auto res = B.CreateCall(F, args, bundles);
  if (useDotDecl) {
    if (auto *dotF = GetFunctionFromValue(FDot.getCallee())) {
      if (dotF->empty()) {
        dotF->addFnAttr("enzyme_math", rawDotName);
        attributeKnownFunctions(*dotF);
      }
    }
  }
  verifyBlasHelper(F);
  return res;
}

Function *getOrInsertMemcpyStrided(Module &M, Type *elementType, PointerType *T,
                                   Type *IT, unsigned dstalign,
                                   unsigned srcalign) {
  assert(elementType->isFPOrFPVectorTy() &&
         "expected floating-point or FP vector element type");
  std::string name = "__enzyme_memcpy_" + tofltstr(elementType) + "_" +
                     std::to_string(cast<IntegerType>(IT)->getBitWidth()) +
                     "_da" + std::to_string(dstalign) + "sa" +
                     std::to_string(srcalign) + "stride";
  FunctionType *FT =
      FunctionType::get(Type::getVoidTy(M.getContext()), {T, T, IT, IT}, false);

  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);
  F->addParamAttr(0, Attribute::NoAlias);
  addFunctionNoCapture(F, 1);
  F->addParamAttr(1, Attribute::NoAlias);
  F->addParamAttr(0, Attribute::WriteOnly);
  F->addParamAttr(1, Attribute::ReadOnly);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *init = BasicBlock::Create(M.getContext(), "init.idx", F);
  BasicBlock *body = BasicBlock::Create(M.getContext(), "for.body", F);
  BasicBlock *end = BasicBlock::Create(M.getContext(), "for.end", F);

  auto dst = F->arg_begin();
  dst->setName("dst");
  auto src = dst + 1;
  src->setName("src");
  auto num = src + 1;
  num->setName("num");
  auto stride = num + 1;
  stride->setName("stride");

  {
    IRBuilder<> B(entry);
    B.CreateCondBr(B.CreateICmpEQ(num, ConstantInt::get(num->getType(), 0)),
                   end, init);
  }

  {
    IRBuilder<> B2(init);
    B2.setFastMathFlags(getFast());
    Value *a = B2.CreateNSWSub(ConstantInt::get(num->getType(), 1), num, "a");
    Value *negidx = B2.CreateNSWMul(a, stride, "negidx");
    // Value *negidx =
    //     B2.CreateNSWAdd(b, ConstantInt::get(num->getType(), 1),
    //     "negidx");
    Value *isneg =
        B2.CreateICmpSLT(stride, ConstantInt::get(num->getType(), 0), "is.neg");
    Value *startidx = B2.CreateSelect(
        isneg, negidx, ConstantInt::get(num->getType(), 0), "startidx");
    B2.CreateBr(body);
    //}

    //{
    IRBuilder<> B(body);
    B.setFastMathFlags(getFast());
    PHINode *idx = B.CreatePHI(num->getType(), 2, "idx");
    PHINode *sidx = B.CreatePHI(num->getType(), 2, "sidx");
    idx->addIncoming(ConstantInt::get(num->getType(), 0), init);
    sidx->addIncoming(startidx, init);

    Value *dsti = B.CreateInBoundsGEP(elementType, dst, idx, "dst.i");
    Value *srci = B.CreateInBoundsGEP(elementType, src, sidx, "src.i");
    LoadInst *srcl = B.CreateLoad(elementType, srci, "src.i.l");
    StoreInst *dsts = B.CreateStore(srcl, dsti);

    // A complex number is a <2 x fp> that is only aligned as its real type.
    const Align elemAlign =
        M.getDataLayout().getABITypeAlign(elementType->getScalarType());
    dsts->setAlignment(dstalign ? Align(dstalign) : elemAlign);
    srcl->setAlignment(srcalign ? Align(srcalign) : elemAlign);

    Value *next =
        B.CreateNSWAdd(idx, ConstantInt::get(num->getType(), 1), "idx.next");
    Value *snext = B.CreateNSWAdd(sidx, stride, "sidx.next");
    idx->addIncoming(next, body);
    sidx->addIncoming(snext, body);
    B.CreateCondBr(B.CreateICmpEQ(num, next), end, body);
  }

  {
    IRBuilder<> B(end);
    B.CreateRetVoid();
  }

  return F;
}

Function *getOrInsertMemcpyByteStrided(Module &M, Type *elementType,
                                       PointerType *DstT, PointerType *SrcT,
                                       IntegerType *IT, unsigned dstalign,
                                       unsigned srcalign) {
  std::string name = "__enzyme_memcpy_";
  {
    raw_string_ostream ss(name);
    ss << *elementType;
  }
  name += "_" + std::to_string(IT->getBitWidth()) + "_da" +
          std::to_string(dstalign) + "sa" + std::to_string(srcalign);
  if (DstT->getAddressSpace())
    name += "dadd" + std::to_string(DstT->getAddressSpace());
  if (SrcT->getAddressSpace())
    name += "sadd" + std::to_string(SrcT->getAddressSpace());
  name += "bytestride";
  FunctionType *FT = FunctionType::get(Type::getVoidTy(M.getContext()),
                                       {DstT, SrcT, IT, IT}, false);

  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);
  F->addParamAttr(0, Attribute::NoAlias);
  addFunctionNoCapture(F, 1);
  F->addParamAttr(1, Attribute::NoAlias);
  F->addParamAttr(0, Attribute::WriteOnly);
  F->addParamAttr(1, Attribute::ReadOnly);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *body = BasicBlock::Create(M.getContext(), "for.body", F);
  BasicBlock *end = BasicBlock::Create(M.getContext(), "for.end", F);

  auto dst = F->arg_begin();
  dst->setName("dst");
  auto src = dst + 1;
  src->setName("src");
  auto num = src + 1;
  num->setName("num");
  auto stride = num + 1;
  stride->setName("stride");

  IRBuilder<> B(entry);
  Value *srcb = B.CreatePointerCast(
      src, getInt8PtrTy(M.getContext(), SrcT->getAddressSpace()));
  B.CreateCondBr(B.CreateICmpEQ(num, ConstantInt::get(IT, 0)), end, body);

  B.SetInsertPoint(body);
  PHINode *idx = B.CreatePHI(IT, 2, "idx");
  idx->addIncoming(ConstantInt::get(IT, 0), entry);

  Value *off = B.CreateNSWMul(idx, stride, "off");
  Value *srci = B.CreatePointerCast(
      B.CreateGEP(Type::getInt8Ty(M.getContext()), srcb, off), SrcT, "src.i");
  LoadInst *srcl = B.CreateLoad(elementType, srci, "src.i.l");
  Value *dsti = B.CreateInBoundsGEP(elementType, dst, idx, "dst.i");
  StoreInst *dsts = B.CreateStore(srcl, dsti);

  if (dstalign)
    dsts->setAlignment(Align(dstalign));
  if (srcalign)
    srcl->setAlignment(Align(srcalign));

  Value *next = B.CreateNUWAdd(idx, ConstantInt::get(IT, 1), "idx.next");
  idx->addIncoming(next, body);
  B.CreateCondBr(B.CreateICmpEQ(num, next), end, body);

  B.SetInsertPoint(end);
  B.CreateRetVoid();

  return F;
}

Function *getOrInsertMemcpyMat(Module &Mod, Type *elementType, PointerType *PT,
                               IntegerType *IT, unsigned dstalign,
                               unsigned srcalign) {
  assert(elementType->isFPOrFPVectorTy());
#if LLVM_VERSION_MAJOR < 17
#if LLVM_VERSION_MAJOR >= 15
  if (Mod.getContext().supportsTypedPointers()) {
#endif
#if LLVM_VERSION_MAJOR >= 13
    if (!PT->isOpaquePointerTy())
#endif
      assert(PT->getPointerElementType() == elementType);
#if LLVM_VERSION_MAJOR >= 15
  }
#endif
#endif
  std::string name = "__enzyme_memcpy_" + tofltstr(elementType) + "_mat_" +
                     std::to_string(cast<IntegerType>(IT)->getBitWidth());
  FunctionType *FT = FunctionType::get(Type::getVoidTy(Mod.getContext()),
                                       {PT, PT, IT, IT, IT}, false);

  Function *F = cast<Function>(Mod.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);
  F->addParamAttr(0, Attribute::NoAlias);
  addFunctionNoCapture(F, 1);
  F->addParamAttr(1, Attribute::NoAlias);
  F->addParamAttr(0, Attribute::WriteOnly);
  F->addParamAttr(1, Attribute::ReadOnly);

  BasicBlock *entry = BasicBlock::Create(F->getContext(), "entry", F);
  BasicBlock *init = BasicBlock::Create(F->getContext(), "init.idx", F);
  BasicBlock *body = BasicBlock::Create(F->getContext(), "for.body", F);
  BasicBlock *initend = BasicBlock::Create(F->getContext(), "init.end", F);
  BasicBlock *end = BasicBlock::Create(F->getContext(), "for.end", F);

  auto dst = F->arg_begin();
  dst->setName("dst");
  auto src = dst + 1;
  src->setName("src");
  auto M = src + 1;
  M->setName("M");
  auto N = M + 1;
  N->setName("N");
  auto LDA = N + 1;
  LDA->setName("LDA");

  {
    IRBuilder<> B(entry);
    Value *l0 = B.CreateICmpEQ(M, ConstantInt::get(IT, 0));
    Value *l1 = B.CreateICmpEQ(N, ConstantInt::get(IT, 0));
    // Don't copy a 0*0 matrix
    B.CreateCondBr(B.CreateOr(l0, l1), end, init);
  }

  PHINode *j;
  {
    IRBuilder<> B(init);
    j = B.CreatePHI(IT, 2, "j");
    j->addIncoming(ConstantInt::get(IT, 0), entry);
    B.CreateBr(body);
  }

  {
    IRBuilder<> B(body);
    PHINode *i = B.CreatePHI(IT, 2, "i");
    i->addIncoming(ConstantInt::get(IT, 0), init);

    Value *dsti = B.CreateInBoundsGEP(
        elementType, dst,
        B.CreateAdd(i, B.CreateMul(j, M, "", true, true), "", true, true),
        "dst.i");
    Value *srci = B.CreateInBoundsGEP(
        elementType, src,
        B.CreateAdd(i, B.CreateMul(j, LDA, "", true, true), "", true, true),
        "dst.i");
    LoadInst *srcl = B.CreateLoad(elementType, srci, "src.i.l");

    StoreInst *dsts = B.CreateStore(srcl, dsti);

    // A complex number is a <2 x fp> that is only aligned as its real type.
    const Align elemAlign =
        Mod.getDataLayout().getABITypeAlign(elementType->getScalarType());
    dsts->setAlignment(dstalign ? Align(dstalign) : elemAlign);
    srcl->setAlignment(srcalign ? Align(srcalign) : elemAlign);

    Value *nexti =
        B.CreateAdd(i, ConstantInt::get(IT, 1), "i.next", true, true);
    i->addIncoming(nexti, body);
    B.CreateCondBr(B.CreateICmpEQ(nexti, M), initend, body);
  }

  {
    IRBuilder<> B(initend);
    Value *nextj =
        B.CreateAdd(j, ConstantInt::get(IT, 1), "j.next", true, true);
    j->addIncoming(nextj, initend);
    B.CreateCondBr(B.CreateICmpEQ(nextj, N), end, init);
  }

  {
    IRBuilder<> B(end);
    B.CreateRetVoid();
  }

  return F;
}

// TODO implement differential memmove
Function *getOrInsertDifferentialFloatMemmove(
    Module &M, Type *T, unsigned dstalign, unsigned srcalign, unsigned dstaddr,
    unsigned srcaddr, unsigned bitwidth, bool runtimeActivity, bool atomic) {
  if (EnzymeMemmoveWarning)
    llvm::errs()
        << "warning: didn't implement memmove, using memcpy as fallback "
           "which can result in errors\n";
  return getOrInsertDifferentialFloatMemcpy(M, T, dstalign, srcalign, dstaddr,
                                            srcaddr, bitwidth, runtimeActivity,
                                            atomic);
}

FunctionCallee getOrInsertPerCallingConv(Module &M, Function *templateFn,
                                         StringRef callee, FunctionType *FT) {
  auto res = M.getOrInsertFunction(
      getRenamedPerCallingConv(templateFn->getName(), callee), FT);
  if (auto F = dyn_cast<Function>(res.getCallee()))
    if (!F->hasFnAttribute("enzyme_math"))
      F->addFnAttr("enzyme_math", callee);
  return res;
}

Function *getOrInsertCheckedFree(Module &M, CallInst *call, Type *Ty,
                                 unsigned width) {
  FunctionType *FreeTy = call->getFunctionType();
  Value *Free = call->getCalledOperand();
  AttributeList FreeAttributes = call->getAttributes();
  CallingConv::ID CallingConvention = call->getCallingConv();

  std::string name = "__enzyme_checked_free_" + std::to_string(width);

  auto callname = getFuncNameFromCall(call);
  if (callname != "free")
    name += "_" + callname.str();

  SmallVector<Type *, 3> types;
  types.push_back(Ty);
  for (unsigned i = 0; i < width; i++) {
    types.push_back(Ty);
  }
#if LLVM_VERSION_MAJOR >= 14
  for (size_t i = 1; i < call->arg_size(); i++)
#else
  for (size_t i = 1; i < call->getNumArgOperands(); i++)
#endif
  {
    types.push_back(call->getArgOperand(i)->getType());
  }

  FunctionType *FT =
      FunctionType::get(Type::getVoidTy(M.getContext()), types, false);

  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *free0 = BasicBlock::Create(M.getContext(), "free0", F);
  BasicBlock *end = BasicBlock::Create(M.getContext(), "end", F);

  IRBuilder<> EntryBuilder(entry);
  IRBuilder<> Free0Builder(free0);
  IRBuilder<> EndBuilder(end);

  auto primal = F->arg_begin();
  Argument *first_shadow = F->arg_begin() + 1;
  // A CUdeviceptr is passed as an integer, which cannot carry nocapture.
  if (Ty->isPointerTy()) {
    addFunctionNoCapture(F, 0);
    addFunctionNoCapture(F, 1);
  }

  Value *isNotEqual = EntryBuilder.CreateICmpNE(primal, first_shadow);
  EntryBuilder.CreateCondBr(isNotEqual, free0, end);

  SmallVector<Value *, 1> args = {first_shadow};
#if LLVM_VERSION_MAJOR >= 14
  for (size_t i = 1; i < call->arg_size(); i++)
#else
  for (size_t i = 1; i < call->getNumArgOperands(); i++)
#endif
  {
    args.push_back(F->arg_begin() + width + i);
  }

  CallInst *CI = Free0Builder.CreateCall(FreeTy, Free, args);
  CI->setAttributes(FreeAttributes);
  CI->setCallingConv(CallingConvention);

  if (width > 1) {
    Value *checkResult = nullptr;
    BasicBlock *free1 = BasicBlock::Create(M.getContext(), "free1", F);
    IRBuilder<> Free1Builder(free1);

    for (unsigned i = 0; i < width; i++) {
      addFunctionNoCapture(F, i + 1);
      Argument *shadow = F->arg_begin() + i + 1;

      if (i < width - 1) {
        Argument *nextShadow = F->arg_begin() + i + 2;
        Value *isNotEqual = Free0Builder.CreateICmpNE(shadow, nextShadow);
        checkResult = checkResult
                          ? Free0Builder.CreateAnd(isNotEqual, checkResult)
                          : isNotEqual;

        args[0] = nextShadow;
        CallInst *CI = Free1Builder.CreateCall(FreeTy, Free, args);
        CI->setAttributes(FreeAttributes);
        CI->setCallingConv(CallingConvention);
      }
    }
    Free0Builder.CreateCondBr(checkResult, free1, end);
    Free1Builder.CreateBr(end);
  } else {
    Free0Builder.CreateBr(end);
  }

  EndBuilder.CreateRetVoid();

  return F;
}

/// Create function to computer nearest power of two
llvm::Value *nextPowerOfTwo(llvm::IRBuilder<> &B, llvm::Value *V) {
  assert(V->getType()->isIntegerTy());
  IntegerType *T = cast<IntegerType>(V->getType());
  V = B.CreateAdd(V, ConstantInt::get(T, -1, /*IsSigned*/ true));
  for (size_t i = 1; i < T->getBitWidth(); i *= 2) {
    V = B.CreateOr(V, B.CreateLShr(V, ConstantInt::get(T, i)));
  }
  V = B.CreateAdd(V, ConstantInt::get(T, 1));
  return V;
}

llvm::Function *getOrInsertDifferentialWaitallSave(llvm::Module &M,
                                                   ArrayRef<llvm::Type *> T,
                                                   PointerType *reqType) {
  std::string name = "__enzyme_differential_waitall_save";
  FunctionType *FT = FunctionType::get(getUnqual(reqType), T, false);
  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);

  auto buff = F->arg_begin();
  buff->setName("count");
  Value *count = buff;
  Value *req = buff + 1;
  req->setName("req");
  Value *dreq = buff + 2;
  dreq->setName("dreq");

  IRBuilder<> B(entry);
  count = B.CreateZExtOrTrunc(count, Type::getInt64Ty(entry->getContext()));

  auto ret = CreateAllocation(B, reqType, count);

  BasicBlock *loopBlock = BasicBlock::Create(M.getContext(), "loop", F);
  BasicBlock *endBlock = BasicBlock::Create(M.getContext(), "end", F);

  B.CreateCondBr(B.CreateICmpEQ(count, ConstantInt::get(count->getType(), 0)),
                 endBlock, loopBlock);

  B.SetInsertPoint(loopBlock);
  auto idx = B.CreatePHI(count->getType(), 2);
  idx->addIncoming(ConstantInt::get(count->getType(), 0), entry);
  auto inc = B.CreateAdd(idx, ConstantInt::get(count->getType(), 1));
  idx->addIncoming(inc, loopBlock);

  Type *reqT = reqType; // req->getType()->getPointerElementType();
  Value *idxs[] = {idx};
  Value *ireq = B.CreateInBoundsGEP(reqT, req, idxs);
  Value *idreq = B.CreateInBoundsGEP(reqT, dreq, idxs);
  Value *iout = B.CreateInBoundsGEP(reqType, ret, idxs);
  Value *isNull = nullptr;
  if (auto GV = M.getNamedValue("ompi_request_null")) {
    Value *reql = B.CreatePointerCast(ireq, getUnqual(GV->getType()));
    reql = B.CreateLoad(GV->getType(), reql);
    isNull = B.CreateICmpEQ(reql, GV);
  }

  idreq = B.CreatePointerCast(idreq, getUnqual(reqType));
  Value *d_reqp = B.CreateLoad(reqType, idreq);
  if (isNull)
    d_reqp = B.CreateSelect(isNull, Constant::getNullValue(d_reqp->getType()),
                            d_reqp);

  B.CreateStore(d_reqp, iout);

  B.CreateCondBr(B.CreateICmpEQ(inc, count), endBlock, loopBlock);

  B.SetInsertPoint(endBlock);
  B.CreateRet(ret);
  return F;
}

llvm::Function *getOrInsertDifferentialMPI_Wait(llvm::Module &M,
                                                ArrayRef<llvm::Type *> T,
                                                Type *reqType,
                                                StringRef caller) {
  llvm::SmallVector<llvm::Type *, 4> types(T.begin(), T.end());
  types.push_back(reqType);

  auto &&[prefix, _, postfix] = tripleSplitDollar(caller);

  std::string name = "__enzyme_differential_mpi_wait";
  if (prefix.size() != 0 || postfix.size() != 0) {
    name = (Twine(name) + "$" + prefix + "$" + postfix).str();
  }
  FunctionType *FT =
      FunctionType::get(Type::getVoidTy(M.getContext()), types, false);
  Function *F = cast<Function>(M.getOrInsertFunction(name, FT).getCallee());

  if (!F->empty())
    return F;

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *isend = BasicBlock::Create(M.getContext(), "invertISend", F);
  BasicBlock *irecv = BasicBlock::Create(M.getContext(), "invertIRecv", F);

#if 0
    /*0 */getInt8PtrTy(call.getContext())
    /*1 */i64
    /*2 */getInt8PtrTy(call.getContext())
    /*3 */i64
    /*4 */i64
    /*5 */getInt8PtrTy(call.getContext())
    /*6 */Type::getInt8Ty(call.getContext())
#endif

  auto buff = F->arg_begin();
  buff->setName("buf");
  Value *buf = buff;
  Value *count = buff + 1;
  count->setName("count");
  Value *datatype = buff + 2;
  datatype->setName("datatype");
  Value *source = buff + 3;
  source->setName("source");
  Value *tag = buff + 4;
  tag->setName("tag");
  Value *comm = buff + 5;
  comm->setName("comm");
  Value *fn = buff + 6;
  fn->setName("fn");
  Value *d_req = buff + 7;
  d_req->setName("d_req");

  auto isendfn = M.getFunction(getRenamedPerCallingConv(caller, "MPI_Isend"));
  assert(isendfn);
  // TODO: what if Isend not defined, but Irecv is?
  FunctionType *FuT = isendfn->getFunctionType();

  auto irecvfn = cast<Function>(
      M.getOrInsertFunction(getRenamedPerCallingConv(caller, "MPI_Irecv"), FuT)
          .getCallee());
  assert(irecvfn);

  IRBuilder<> B(entry);
  auto arg = isendfn->arg_begin();
  if (arg->getType()->isIntegerTy())
    buf = B.CreatePtrToInt(buf, arg->getType());
  arg++;
  count = B.CreateZExtOrTrunc(count, arg->getType());
  arg++;
  datatype = B.CreatePointerCast(datatype, arg->getType());
  arg++;
  source = B.CreateZExtOrTrunc(source, arg->getType());
  arg++;
  tag = B.CreateZExtOrTrunc(tag, arg->getType());
  arg++;
  comm = B.CreatePointerCast(comm, arg->getType());
  arg++;
  if (arg->getType()->isIntegerTy())
    d_req = B.CreatePtrToInt(d_req, arg->getType());
  Value *args[] = {
      buf, count, datatype, source, tag, comm, d_req,
  };

  B.CreateCondBr(B.CreateICmpEQ(fn, ConstantInt::get(fn->getType(),
                                                     (int)MPI_CallType::ISEND)),
                 isend, irecv);

  {
    B.SetInsertPoint(isend);
    auto fcall = B.CreateCall(irecvfn, args);
    fcall->setCallingConv(isendfn->getCallingConv());
    B.CreateRetVoid();
  }

  {
    B.SetInsertPoint(irecv);
    auto fcall = B.CreateCall(isendfn, args);
    fcall->setCallingConv(isendfn->getCallingConv());
    B.CreateRetVoid();
  }
  return F;
}

llvm::Value *getOrInsertOpFloatSum(llvm::Module &M, llvm::Function *templateFn,
                                   llvm::Type *OpPtr, llvm::Type *OpType,
                                   ConcreteType CT, llvm::Type *intType,
                                   IRBuilder<> &B2) {
  std::string name = "__enzyme_mpi_sum" + CT.str();
  assert(CT.isFloat());
  auto FlT = CT.isFloat();

  if (auto Glob = M.getGlobalVariable(name)) {
    return B2.CreateLoad(Glob->getValueType(), Glob);
  }

  llvm::Type *types[] = {getUnqual(FlT), getUnqual(FlT), getUnqual(intType),
                         OpPtr};
  FunctionType *FuT =
      FunctionType::get(Type::getVoidTy(M.getContext()), types, false);
  Function *F =
      cast<Function>(M.getOrInsertFunction(name + "_run", FuT).getCallee());

  F->setLinkage(Function::LinkageTypes::InternalLinkage);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesArgMemory();
#else
  F->addFnAttr(Attribute::ArgMemOnly);
#endif
  F->addFnAttr(Attribute::NoUnwind);
  F->addFnAttr(Attribute::AlwaysInline);
  addFunctionNoCapture(F, 0);
  F->addParamAttr(0, Attribute::ReadOnly);
  addFunctionNoCapture(F, 1);
  addFunctionNoCapture(F, 2);
  F->addParamAttr(2, Attribute::ReadOnly);
  addFunctionNoCapture(F, 3);
  F->addParamAttr(3, Attribute::ReadNone);

  BasicBlock *entry = BasicBlock::Create(M.getContext(), "entry", F);
  BasicBlock *body = BasicBlock::Create(M.getContext(), "for.body", F);
  BasicBlock *end = BasicBlock::Create(M.getContext(), "for.end", F);

  auto src = F->arg_begin();
  src->setName("src");
  auto dst = src + 1;
  dst->setName("dst");
  auto lenp = dst + 1;
  lenp->setName("lenp");
  Value *len;
  // TODO consider using datatype arg and asserting same size as assumed
  // by type analysis

  {
    IRBuilder<> B(entry);
    len = B.CreateLoad(intType, lenp);
    B.CreateCondBr(B.CreateICmpEQ(len, ConstantInt::get(len->getType(), 0)),
                   end, body);
  }

  {
    IRBuilder<> B(body);
    B.setFastMathFlags(getFast());
    PHINode *idx = B.CreatePHI(len->getType(), 2, "idx");
    idx->addIncoming(ConstantInt::get(len->getType(), 0), entry);

    Value *dsti = B.CreateInBoundsGEP(FlT, dst, idx, "dst.i");
    LoadInst *dstl = B.CreateLoad(FlT, dsti, "dst.i.l");

    Value *srci = B.CreateInBoundsGEP(FlT, src, idx, "src.i");
    LoadInst *srcl = B.CreateLoad(FlT, srci, "src.i.l");
    B.CreateStore(B.CreateFAdd(srcl, dstl), dsti);

    Value *next =
        B.CreateNUWAdd(idx, ConstantInt::get(len->getType(), 1), "idx.next");
    idx->addIncoming(next, body);
    B.CreateCondBr(B.CreateICmpEQ(len, next), end, body);
  }

  {
    IRBuilder<> B(end);
    B.CreateRetVoid();
  }

  llvm::Type *rtypes[] = {getInt8PtrTy(M.getContext()), intType, OpPtr};
  FunctionType *RFT = FunctionType::get(intType, rtypes, false);

  std::string opCreate =
      getRenamedPerCallingConv(templateFn->getName(), "MPI_Op_create");
  Constant *RF = M.getNamedValue(opCreate);
  if (!RF) {
    RF = cast<Function>(
        getOrInsertPerCallingConv(M, templateFn, "MPI_Op_create", RFT)
            .getCallee());
  } else {
    RF = ConstantExpr::getBitCast(RF, getUnqual(RFT));
  }

  GlobalVariable *GV =
      new GlobalVariable(M, OpType, false, GlobalVariable::InternalLinkage,
                         UndefValue::get(OpType), name);

  Type *i1Ty = Type::getInt1Ty(M.getContext());
  GlobalVariable *initD = new GlobalVariable(
      M, i1Ty, false, GlobalVariable::InternalLinkage,
      ConstantInt::getFalse(M.getContext()), name + "_initd");

  // Finish initializing mpi sum
  // https://www.mpich.org/static/docs/v3.2/www3/MPI_Op_create.html
  FunctionType *IFT = FunctionType::get(Type::getVoidTy(M.getContext()),
                                        ArrayRef<Type *>(), false);
  Function *initializerFunction = cast<Function>(
      M.getOrInsertFunction(name + "initializer", IFT).getCallee());

  initializerFunction->setLinkage(Function::LinkageTypes::InternalLinkage);
  initializerFunction->addFnAttr(Attribute::NoUnwind);

  {
    BasicBlock *entry =
        BasicBlock::Create(M.getContext(), "entry", initializerFunction);
    BasicBlock *run =
        BasicBlock::Create(M.getContext(), "run", initializerFunction);
    BasicBlock *end =
        BasicBlock::Create(M.getContext(), "end", initializerFunction);
    IRBuilder<> B(entry);

    B.CreateCondBr(B.CreateLoad(initD->getValueType(), initD), end, run);

    B.SetInsertPoint(run);
    Value *args[] = {ConstantExpr::getPointerCast(F, rtypes[0]),
                     ConstantInt::get(rtypes[1], 1, false),
                     ConstantExpr::getPointerCast(GV, rtypes[2])};
    B.CreateCall(RFT, RF, args);
    B.CreateStore(ConstantInt::getTrue(M.getContext()), initD);
    B.CreateBr(end);
    B.SetInsertPoint(end);
    B.CreateRetVoid();
  }

  B2.CreateCall(M.getFunction(name + "initializer"));
  return B2.CreateLoad(GV->getValueType(), GV);
}

void mayExecuteAfter(llvm::SmallVectorImpl<llvm::Instruction *> &results,
                     llvm::Instruction *inst,
                     const llvm::SetVector<Instruction *> &stores,
                     const llvm::Loop *region) {
  using namespace llvm;
  std::map<BasicBlock *, SmallVector<Instruction *, 1>> maybeBlocks;
  BasicBlock *instBlk = inst->getParent();
  for (auto store : stores) {
    BasicBlock *storeBlk = store->getParent();
    if (instBlk == storeBlk) {
      // if store doesn't come before, exit.

      if (store != inst) {
        // if inst comes first (e.g. before store) in the
        // block, return true
        if (inst->comesBefore(store)) {
          results.push_back(store);
        }
      }
      maybeBlocks[storeBlk].push_back(store);
    } else {
      maybeBlocks[storeBlk].push_back(store);
    }
  }

  if (maybeBlocks.size() == 0)
    return;

  llvm::SmallVector<BasicBlock *, 2> todo;
  for (auto B : successors(instBlk)) {
    if (region && region->getHeader() == B) {
      continue;
    }
    todo.push_back(B);
  }

  SmallPtrSet<BasicBlock *, 2> seen;
  while (todo.size()) {
    auto cur = todo.back();
    todo.pop_back();
    if (seen.count(cur))
      continue;
    seen.insert(cur);
    auto found = maybeBlocks.find(cur);
    if (found != maybeBlocks.end()) {
      for (auto store : found->second)
        results.push_back(store);
      maybeBlocks.erase(found);
    }
    for (auto B : successors(cur)) {
      if (region && region->getHeader() == B) {
        continue;
      }
      todo.push_back(B);
    }
  }
}

const SCEV *evaluateAtIterationWithoutExt(const SCEVAddRecExpr *AR,
                                          const SCEV *It, ScalarEvolution &SE) {
  Type *Ty = AR->getType();
  unsigned N = AR->getNumOperands();
  if (!Ty->isIntegerTy() || !It->getType()->isIntegerTy() || N > 4)
    return AR->evaluateAtIteration(It, SE);

  // The binomial coefficients are formed in the wider of the two types, so
  // that no bit of the iteration number is dropped before the halving (the
  // value of I*(I-1)/2 modulo 2^W depends on bit W of I).
  Type *CalcTy = SE.getTypeSizeInBits(It->getType()) > SE.getTypeSizeInBits(Ty)
                     ? It->getType()
                     : Ty;
  const SCEV *I = SE.getTruncateOrZeroExtend(It, CalcTy);
  const SCEV *Res = AR->getOperand(0);
  if (N > 1)
    Res = SE.getAddExpr(
        Res, SE.getMulExpr(AR->getOperand(1), SE.getTruncateOrNoop(I, Ty)));
  if (N > 2) {
    // I*(I-1)/2 as (I/2)*(I-1) + (I%2)*((I-1)/2): whichever of I and I-1 is
    // even is halved exactly, the other term is then zero.
    const SCEV *One = SE.getOne(CalcTy);
    const SCEV *Two = SE.getConstant(CalcTy, 2);
    const SCEV *Half = SE.getUDivExpr(I, Two);
    const SCEV *IM1 = SE.getMinusSCEV(I, One);
    const SCEV *Parity = SE.getMinusSCEV(I, SE.getMulExpr(Two, Half));
    const SCEV *Tri =
        SE.getAddExpr(SE.getMulExpr(Half, IM1),
                      SE.getMulExpr(Parity, SE.getUDivExpr(IM1, Two)));
    Res = SE.getAddExpr(
        Res, SE.getMulExpr(AR->getOperand(2), SE.getTruncateOrNoop(Tri, Ty)));
    if (N > 3) {
      // I*(I-1)*(I-2)/6 = (I*(I-1)/2) * (I-2) / 3, and exact division by the
      // odd number 3 is multiplication by its inverse modulo 2^W (found by
      // Newton iteration, which doubles the number of correct bits each step).
      unsigned Bits = SE.getTypeSizeInBits(CalcTy);
      APInt Three(Bits, 3), Inv(Bits, 3);
      for (unsigned Correct = 3; Correct < Bits; Correct *= 2)
        Inv *= APInt(Bits, 2) - Three * Inv;
      const SCEV *Tet = SE.getMulExpr(
          SE.getMulExpr(Tri, SE.getMinusSCEV(I, Two)), SE.getConstant(Inv));
      Res = SE.getAddExpr(
          Res, SE.getMulExpr(AR->getOperand(3), SE.getTruncateOrNoop(Tet, Ty)));
    }
  }
  return Res;
}

bool overwritesToMemoryReadByLoop(
    llvm::ScalarEvolution &SE, llvm::LoopInfo &LI, llvm::DominatorTree &DT,
    llvm::Instruction *maybeReader, const llvm::SCEV *LoadStart,
    const llvm::SCEV *LoadEnd, llvm::Instruction *maybeWriter,
    const llvm::SCEV *StoreStart, const llvm::SCEV *StoreEnd,
    llvm::Loop *scope) {
  // The store may either occur directly after the load in the current loop
  // nest, or prior to the load in a subsequent iteration of the loop nest
  // Generally:
  // L0 -> scope -> L1 -> L2 -> L3 -> load_L4 -> load_L5 ...  Load
  //                               \-> store_L4 -> store_L5 ... Store
  // We begin by finding the common ancestor of the two loops, which may
  // be none.
  Loop *anc = getAncestor(LI.getLoopFor(maybeReader->getParent()),
                          LI.getLoopFor(maybeWriter->getParent()));

  // The surrounding scope must contain the ancestor
  if (scope) {
    assert(anc);
    assert(scope == anc || scope->contains(anc));
  }

  // Consider the case where the load and store don't share any common loops.
  // That is to say, there's no loops in [scope, ancestor) we need to consider
  // having a store in a  later iteration overwrite the load of a previous
  // iteration.
  //
  // An example of this overwriting would be a "left shift"
  //   for (int j = 1; j<N; j++) {
  //      load A[j]
  //      store A[j-1]
  //    }
  //
  // Ignoring such ancestors, if we compare the two regions to have no direct
  // overlap we can return that it doesn't overwrite memory if the regions
  // don't overlap at any level of region expansion. That is to say, we can
  // expand the start or end, for any loop to be the worst case scenario
  // given the loop bounds.
  //
  // However, now let us consider the case where there are surrounding loops.
  // If the storing boundary is represented by an induction variable of one
  // of these common loops, we must conseratively expand it all the way to the
  // end. We will also mark the loops we may expand. If we encounter all
  // intervening loops in this fashion, and it is proven safe in these cases,
  // the region does not overlap. However, if we don't encounter all surrounding
  // loops in our induction expansion, we may simply be repeating the write
  // which we should also ensure we say the region may overlap (due to the
  // repetition).
  //
  // Since we also have a Loop scope, we can ignore any common loops at the
  // scope level or above

  /// We force all ranges for all loops in range ... [scope, anc], .... cur
  /// to expand the number of iterations

  SmallPtrSet<const Loop *, 1> visitedAncestors;
  auto skipLoop = [&](const Loop *L) {
    assert(L);
    if (scope && L->contains(scope))
      return false;

    if (anc && (anc == L || anc->contains(L))) {
      visitedAncestors.insert(L);
      return true;
    }
    return false;
  };

  // Check the boounds  of an [... endprev][startnext ...] for potential
  // overlaps. The boolean EndIsStore is true of the EndPev represents
  // the store and should have its loops expanded, or if that should
  // apply to StartNed.
  auto hasOverlap = [&](const SCEV *EndPrev, const SCEV *StartNext,
                        bool EndIsStore) {
    for (auto slim = StartNext; slim != SE.getCouldNotCompute();) {
      bool sskip = false;
      if (!EndIsStore)
        if (auto startL = dyn_cast<SCEVAddRecExpr>(slim))
          if (skipLoop(startL->getLoop()) &&
              SE.isKnownNonPositive(startL->getStepRecurrence(SE))) {
            sskip = true;
          }

      if (!sskip)
        for (auto elim = EndPrev; elim != SE.getCouldNotCompute();) {
          {

            bool eskip = false;
            if (EndIsStore)
              if (auto endL = dyn_cast<SCEVAddRecExpr>(elim)) {
                if (skipLoop(endL->getLoop()) &&
                    SE.isKnownNonNegative(endL->getStepRecurrence(SE))) {
                  eskip = true;
                }
              }

            // Moreover because otherwise SE cannot "groupScevByComplexity"
            // we need to ensure that if both slim/elim are AddRecv
            // they must be in the same loop, or one loop must dominate
            // the other.
            if (!eskip) {
              eskip = SCEVExprContains(elim, [&](const SCEV *endExpr) {
                const auto *endRec = dyn_cast<SCEVAddRecExpr>(endExpr);
                if (!endRec)
                  return false;
                const BasicBlock *endHeader = endRec->getLoop()->getHeader();
                return SCEVExprContains(slim, [&](const SCEV *startExpr) {
                  const auto *startRec = dyn_cast<SCEVAddRecExpr>(startExpr);
                  if (!startRec)
                    return false;
                  const BasicBlock *startHeader =
                      startRec->getLoop()->getHeader();
                  return endHeader != startHeader &&
                         !DT.dominates(endHeader, startHeader) &&
                         !DT.dominates(startHeader, endHeader);
                });
              });
            }
            if (!eskip) {
              auto sub = SE.getMinusSCEV(slim, elim);
              if (sub != SE.getCouldNotCompute() && SE.isKnownNonNegative(sub))
                return false;
            }
          }

          if (auto endL = dyn_cast<SCEVAddRecExpr>(elim)) {
            if (SE.isKnownNonPositive(endL->getStepRecurrence(SE))) {
              elim = endL->getStart();
              continue;
            } else if (SE.isKnownNonNegative(endL->getStepRecurrence(SE))) {
#if LLVM_VERSION_MAJOR >= 12
              auto ebd = SE.getSymbolicMaxBackedgeTakenCount(endL->getLoop());
#else
              auto ebd = SE.getBackedgeTakenCount(endL->getLoop());
#endif
              if (ebd == SE.getCouldNotCompute())
                break;
              elim = evaluateAtIterationWithoutExt(endL, ebd, SE);
              continue;
            }
          }
          break;
        }

      if (auto startL = dyn_cast<SCEVAddRecExpr>(slim)) {
        if (SE.isKnownNonNegative(startL->getStepRecurrence(SE))) {
          slim = startL->getStart();
          continue;
        } else if (SE.isKnownNonPositive(startL->getStepRecurrence(SE))) {
#if LLVM_VERSION_MAJOR >= 12
          auto sbd = SE.getSymbolicMaxBackedgeTakenCount(startL->getLoop());
#else
          auto sbd = SE.getBackedgeTakenCount(startL->getLoop());
#endif
          if (sbd == SE.getCouldNotCompute())
            break;
          slim = evaluateAtIterationWithoutExt(startL, sbd, SE);
          continue;
        }
      }
      break;
    }
    return true;
  };

  // There is no overwrite if either the stores all occur before the loads
  // [S, S+Size][start load, L+Size]
  visitedAncestors.clear();
  if (!hasOverlap(StoreEnd, LoadStart, /*EndIsStore*/ true)) {
    // We must have seen all common loops as induction variables
    // to be legal, lest we have a repetition of the store.
    bool legal = true;
    for (const Loop *L = anc; L != scope; L = L->getParentLoop()) {
      if (!visitedAncestors.count(L))
        legal = false;
    }
    if (legal)
      return false;
  }

  // There is no overwrite if either the loads all occur before the stores
  // [start load, L+Size] [S, S+Size]
  visitedAncestors.clear();
  if (!hasOverlap(LoadEnd, StoreStart, /*EndIsStore*/ false)) {
    // We must have seen all common loops as induction variables
    // to be legal, lest we have a repetition of the store.
    bool legal = true;
    for (const Loop *L = anc; L != scope; L = L->getParentLoop()) {
      if (!visitedAncestors.count(L))
        legal = false;
    }
    if (legal)
      return false;
  }
  return true;
}

bool overwritesToMemoryReadBy(const TypeResults *TR, llvm::AAResults &AA,
                              llvm::TargetLibraryInfo &TLI, ScalarEvolution &SE,
                              llvm::LoopInfo &LI, llvm::DominatorTree &DT,
                              llvm::Instruction *maybeReader,
                              llvm::Instruction *maybeWriter,
                              llvm::Loop *scope) {
  using namespace llvm;
  if (!writesToMemoryReadBy(TR, AA, TLI, maybeReader, maybeWriter))
    return false;
  const SCEV *LoadBegin = SE.getCouldNotCompute();
  const SCEV *LoadEnd = SE.getCouldNotCompute();

  const SCEV *StoreBegin = SE.getCouldNotCompute();
  const SCEV *StoreEnd = SE.getCouldNotCompute();

  Value *loadPtr = nullptr;
  Value *storePtr = nullptr;
  if (auto LI = dyn_cast<LoadInst>(maybeReader)) {
    loadPtr = LI->getPointerOperand();
    LoadBegin = SE.getSCEV(LI->getPointerOperand());
    if (LoadBegin != SE.getCouldNotCompute() &&
        !LoadBegin->getType()->isIntegerTy()) {
      auto &DL = maybeWriter->getModule()->getDataLayout();
      auto width = cast<IntegerType>(DL.getIndexType(LoadBegin->getType()))
                       ->getBitWidth();
#if LLVM_VERSION_MAJOR >= 18
      auto TS = SE.getConstant(
          APInt(width, (int64_t)DL.getTypeStoreSize(LI->getType())));
#else
      auto TS = SE.getConstant(
          APInt(width, DL.getTypeStoreSize(LI->getType()).getFixedSize()));
#endif
      LoadEnd = SE.getAddExpr(LoadBegin, TS);
    }
  }
  if (auto SI = dyn_cast<StoreInst>(maybeWriter)) {
    storePtr = SI->getPointerOperand();
    StoreBegin = SE.getSCEV(SI->getPointerOperand());
    if (StoreBegin != SE.getCouldNotCompute() &&
        !StoreBegin->getType()->isIntegerTy()) {
      auto &DL = maybeWriter->getModule()->getDataLayout();
      auto width = cast<IntegerType>(DL.getIndexType(StoreBegin->getType()))
                       ->getBitWidth();
#if LLVM_VERSION_MAJOR >= 18
      auto TS =
          SE.getConstant(APInt(width, (int64_t)DL.getTypeStoreSize(
                                          SI->getValueOperand()->getType())));
#else
      auto TS = SE.getConstant(
          APInt(width, DL.getTypeStoreSize(SI->getValueOperand()->getType())
                           .getFixedSize()));
#endif
      StoreEnd = SE.getAddExpr(StoreBegin, TS);
    }
  }
  if (auto MS = dyn_cast<MemSetInst>(maybeWriter)) {
    storePtr = MS->getArgOperand(0);
    StoreBegin = SE.getSCEV(MS->getArgOperand(0));
    if (StoreBegin != SE.getCouldNotCompute() &&
        !StoreBegin->getType()->isIntegerTy()) {
      if (auto Len = dyn_cast<ConstantInt>(MS->getArgOperand(2))) {
        auto &DL = MS->getModule()->getDataLayout();
        auto width = cast<IntegerType>(DL.getIndexType(StoreBegin->getType()))
                         ->getBitWidth();
        auto TS =
            SE.getConstant(APInt(width, Len->getValue().getLimitedValue()));
        StoreEnd = SE.getAddExpr(StoreBegin, TS);
      }
    }
  }
  if (auto MS = dyn_cast<MemTransferInst>(maybeWriter)) {
    storePtr = MS->getArgOperand(0);
    StoreBegin = SE.getSCEV(MS->getArgOperand(0));
    if (StoreBegin != SE.getCouldNotCompute() &&
        !StoreBegin->getType()->isIntegerTy()) {
      if (auto Len = dyn_cast<ConstantInt>(MS->getArgOperand(2))) {
        auto &DL = MS->getModule()->getDataLayout();
        auto width = cast<IntegerType>(DL.getIndexType(StoreBegin->getType()))
                         ->getBitWidth();
        auto TS =
            SE.getConstant(APInt(width, Len->getValue().getLimitedValue()));
        StoreEnd = SE.getAddExpr(StoreBegin, TS);
      }
    }
  }
  if (auto MS = dyn_cast<MemTransferInst>(maybeReader)) {
    loadPtr = MS->getArgOperand(1);
    LoadBegin = SE.getSCEV(MS->getArgOperand(1));
    if (LoadBegin != SE.getCouldNotCompute() &&
        !LoadBegin->getType()->isIntegerTy()) {
      if (auto Len = dyn_cast<ConstantInt>(MS->getArgOperand(2))) {
        auto &DL = MS->getModule()->getDataLayout();
        auto width = cast<IntegerType>(DL.getIndexType(LoadBegin->getType()))
                         ->getBitWidth();
        auto TS =
            SE.getConstant(APInt(width, Len->getValue().getLimitedValue()));
        LoadEnd = SE.getAddExpr(LoadBegin, TS);
      }
    }
  }

  if (loadPtr && storePtr)
    if (auto alias = arePointersGuaranteedNoAlias(TLI, AA, DT, LI, loadPtr,
                                                  storePtr, true))
      if (*alias)
        return false;

  if (!overwritesToMemoryReadByLoop(SE, LI, DT, maybeReader, LoadBegin, LoadEnd,
                                    maybeWriter, StoreBegin, StoreEnd, scope))
    return false;

  return true;
}

static bool hasOnlyNonWritingOperandBundles(const llvm::CallBase *call) {
  unsigned numBundles = call->getNumOperandBundles();
  for (unsigned i = 0; i < numBundles; ++i) {
    llvm::StringRef tag = call->getOperandBundleAt(i).getTagName();
    if (tag != "jl_roots" && tag != "gc-transition")
      return false;
  }
  return true;
}

static bool pointerTargetDisjointFromType(const TypeTree &argTT,
                                          ConcreteType readCT) {
  ConcreteType allOff = argTT[{-1, -1}];
  if (allOff == BaseType::Unknown || allOff == BaseType::Anything ||
      allOff == BaseType::Pointer || allOff == readCT)
    return false;
  for (const auto &pair : argTT.getMapping()) {
    if (pair.first.size() < 2)
      continue;
    if (pair.first.size() > 2)
      return false;
    if (pair.second == BaseType::Unknown || pair.second == BaseType::Anything ||
        pair.second == BaseType::Pointer || pair.second == readCT)
      return false;
  }
  return true;
}

static bool writesToMemoryReadBy(const TypeResults *TR, llvm::AAResults &AA,
                                 llvm::TargetLibraryInfo &TLI,
                                 const llvm::MemoryLocation *maybeReaderLoc,
                                 llvm::Instruction *maybeReader,
                                 llvm::Instruction *maybeWriter) {
  assert(!maybeReader || maybeReader->getParent()->getParent() ==
                             maybeWriter->getParent()->getParent());
  using namespace llvm;
  if (isa_and_nonnull<StoreInst>(maybeReader))
    return false;
  if (isa_and_nonnull<FenceInst>(maybeReader)) {
    return false;
  }
  if (auto call = dyn_cast<CallInst>(maybeWriter)) {
    StringRef funcName = getFuncNameFromCall(call);

    if (isDebugFunction(call->getCalledFunction()))
      return false;

    if (isCertainPrint(funcName) || isAllocationFunction(funcName, TLI) ||
        isDeallocationFunction(funcName, TLI)) {
      return false;
    }

    if (isReadOnlyOrThrow(call))
      return false;

    bool onlyArgOrLocalWrites = isLocalReadOnlyOrThrow(call);
    bool writesArgMem = onlyArgOrLocalWrites;
    bool writesInaccessibleMem = false;
    if (!onlyArgOrLocalWrites && hasOnlyNonWritingOperandBundles(call)) {
      auto F2 = getFunctionFromCall(call);
      if (!F2 || F2->getCallingConv() == call->getCallingConv()) {
#if LLVM_VERSION_MAJOR >= 16
        auto allowed = MemoryEffects::readOnly() |
                       MemoryEffects::argMemOnly(ModRefInfo::ModRef) |
                       MemoryEffects::inaccessibleMemOnly(ModRefInfo::ModRef);
        MemoryEffects eff = call->getAttributes().getMemoryEffects();
        if (F2)
          eff &= F2->getMemoryEffects();
        onlyArgOrLocalWrites = (eff & allowed) == eff;
        writesArgMem = isModSet(eff.getModRef(MemoryEffects::Location::ArgMem));
        writesInaccessibleMem =
            isModSet(eff.getModRef(MemoryEffects::Location::InaccessibleMem));
#else
        auto attrs = call->getAttributes();
        bool readOnly = attrs.hasFnAttr(Attribute::ReadOnly) ||
                        attrs.hasFnAttr(Attribute::ReadNone) ||
                        (F2 && F2->onlyReadsMemory());
        bool argMemOnly = attrs.hasFnAttr(Attribute::ArgMemOnly) ||
                          (F2 && F2->onlyAccessesArgMemory());
        bool inaccMemOnly = attrs.hasFnAttr(Attribute::InaccessibleMemOnly) ||
                            (F2 && F2->onlyAccessesInaccessibleMemory());
        bool inaccOrArg =
            attrs.hasFnAttr(Attribute::InaccessibleMemOrArgMemOnly) ||
            (F2 && F2->onlyAccessesInaccessibleMemOrArgMem());
        onlyArgOrLocalWrites =
            readOnly || argMemOnly || inaccMemOnly || inaccOrArg;
        writesArgMem = !readOnly && !inaccMemOnly;
        writesInaccessibleMem = !readOnly && !argMemOnly;
#endif
      }
    }
    if (onlyArgOrLocalWrites) {
      if (!writesArgMem &&
          (!isa_and_nonnull<CallBase>(maybeReader) || !writesInaccessibleMem))
        return false;
      ConcreteType readCT(BaseType::Unknown);
      if (EnzymeArgMemTypeDisambig && TR) {
        if (auto li = dyn_cast_or_null<LoadInst>(maybeReader))
          readCT = TR->query(li)[{-1}];
      }
      bool hasReadCT =
          readCT != BaseType::Unknown && readCT != BaseType::Anything;
      bool mayWrite = false;
      for (unsigned i = 0; i < call->arg_size(); ++i) {
        auto arg = call->getArgOperand(i);
        if (!arg->getType()->isPointerTy() || isReadOnly(call, i))
          continue;
        if (hasReadCT && pointerTargetDisjointFromType(TR->query(arg), readCT))
          continue;
        auto loc = MemoryLocation::getForArgument(call, i, TLI);
        if (isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc, loc.Ptr,
                                   loc.Size))) {
          mayWrite = true;
          break;
        }
      }
      if (!mayWrite)
        return false;
    }

    if (isMemFreeLibMFunction(funcName)) {
      return false;
    }
    if (funcName == "jl_array_copy" || funcName == "ijl_array_copy")
      return false;

    if (funcName == "jl_genericmemory_copy_slice" ||
        funcName == "ijl_genericmemory_copy_slice")
      return false;

    if (funcName == "jl_new_array" || funcName == "ijl_new_array")
      return false;

    if (funcName == "julia.safepoint" || isRustNoAllocShimFunction(funcName))
      return false;

    if (funcName == "jl_idtable_rehash" || funcName == "ijl_idtable_rehash")
      return false;

    // Isend only writes to inaccessible mem only
    if (funcName == "MPI_Send" || funcName == "PMPI_Send") {
      return false;
    }
    // Wait only overwrites memory in the status and request.
    if (funcName == "MPI_Wait" || funcName == "PMPI_Wait" ||
        funcName == "MPI_Waitall" || funcName == "PMPI_Waitall") {
#if LLVM_VERSION_MAJOR > 11
      auto loc = LocationSize::afterPointer();
#else
      auto loc = MemoryLocation::UnknownSize;
#endif
      size_t off = (funcName == "MPI_Wait" || funcName == "PMPI_Wait") ? 0 : 1;
      // No alias with status
      if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                  call->getArgOperand(off + 1), loc))) {
        // No alias with request
        if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                    call->getArgOperand(off + 0), loc)))
          return false;
        auto R = parseTBAA(
            maybeReader ? maybeReader->getAAMetadata() : maybeReaderLoc->AATags,
            *call, call->getModule()->getDataLayout(), nullptr)[{-1}];
        // Could still conflict with the mpi_request unless a non pointer
        // type.
        if (R != BaseType::Unknown && R != BaseType::Anything &&
            R != BaseType::Pointer)
          return false;
      }
    }
    // Isend only writes to inaccessible mem and request.
    if (funcName == "MPI_Isend" || funcName == "PMPI_Isend") {
      auto R = parseTBAA(
          maybeReader ? maybeReader->getAAMetadata() : maybeReaderLoc->AATags,
          *call, call->getModule()->getDataLayout(), nullptr)[{-1}];
      // Could still conflict with the mpi_request, unless either
      // synchronous, or a non pointer type.
      if (R != BaseType::Unknown && R != BaseType::Anything &&
          R != BaseType::Pointer)
        return false;
#if LLVM_VERSION_MAJOR > 11
      if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                  call->getArgOperand(6),
                                  LocationSize::afterPointer())))
        return false;
#else
      if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                  call->getArgOperand(6),
                                  MemoryLocation::UnknownSize)))
        return false;
#endif
      return false;
    }
    if (funcName == "MPI_Irecv" || funcName == "PMPI_Irecv" ||
        funcName == "MPI_Recv" || funcName == "PMPI_Recv") {
      ConcreteType type(BaseType::Unknown);
      if (Constant *C = dyn_cast<Constant>(call->getArgOperand(2))) {
        while (ConstantExpr *CE = dyn_cast<ConstantExpr>(C)) {
          C = CE->getOperand(0);
        }
        if (auto GV = dyn_cast<GlobalVariable>(C)) {
          if (GV->getName() == "ompi_mpi_double") {
            type = ConcreteType(Type::getDoubleTy(C->getContext()));
          } else if (GV->getName() == "ompi_mpi_float") {
            type = ConcreteType(Type::getFloatTy(C->getContext()));
          }
        }
      }
      if (type.isKnown()) {
        auto R = parseTBAA(
            maybeReader ? maybeReader->getAAMetadata() : maybeReaderLoc->AATags,
            *call, call->getModule()->getDataLayout(), nullptr)[{-1}];
        if (R.isKnown() && type != R) {
          // Could still conflict with the mpi_request, unless either
          // synchronous, or a non pointer type.
          if (funcName == "MPI_Recv" || funcName == "PMPI_Recv" ||
              (R != BaseType::Anything && R != BaseType::Pointer))
            return false;
#if LLVM_VERSION_MAJOR > 11
          if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                      call->getArgOperand(6),
                                      LocationSize::afterPointer())))
            return false;
#else
          if (!isRefSet(getModRefInfo(AA, maybeReader, maybeReaderLoc,
                                      call->getArgOperand(6),
                                      MemoryLocation::UnknownSize)))
            return false;
#endif
        }
      }
    }
    if (auto II = dyn_cast<IntrinsicInst>(call)) {
      if (II->getIntrinsicID() == Intrinsic::stacksave)
        return false;
      if (II->getIntrinsicID() == Intrinsic::stackrestore)
        return false;
      if (II->getIntrinsicID() == Intrinsic::trap)
        return false;
      if (II->getIntrinsicID() == Intrinsic::assume)
        return false;
#if LLVM_VERSION_MAJOR >= 13
      if (II->getIntrinsicID() == Intrinsic::experimental_noalias_scope_decl)
        return false;
#endif
    }

    if (auto iasm = dyn_cast<InlineAsm>(call->getCalledOperand())) {
      if (StringRef(iasm->getAsmString()).contains("exit"))
        return false;
    }
  }
  if (auto call = dyn_cast_or_null<CallInst>(maybeReader)) {
    StringRef funcName = getFuncNameFromCall(call);

    if (isDebugFunction(call->getCalledFunction()))
      return false;

    if (isAllocationFunction(funcName, TLI) ||
        isDeallocationFunction(funcName, TLI) ||
        isRustNoAllocShimFunction(funcName)) {
      return false;
    }

    if (isMemFreeLibMFunction(funcName)) {
      return false;
    }

    if (auto II = dyn_cast<IntrinsicInst>(call)) {
      if (II->getIntrinsicID() == Intrinsic::stacksave)
        return false;
      if (II->getIntrinsicID() == Intrinsic::stackrestore)
        return false;
      if (II->getIntrinsicID() == Intrinsic::trap)
        return false;
      if (II->getIntrinsicID() == Intrinsic::assume)
        return false;
#if LLVM_VERSION_MAJOR >= 13
      if (II->getIntrinsicID() == Intrinsic::experimental_noalias_scope_decl)
        return false;
#endif
    }
  }
  if (auto call = dyn_cast<InvokeInst>(maybeWriter)) {
    StringRef funcName = getFuncNameFromCall(call);

    if (isDebugFunction(call->getCalledFunction()))
      return false;

    if (isAllocationFunction(funcName, TLI) ||
        isDeallocationFunction(funcName, TLI) ||
        isRustNoAllocShimFunction(funcName)) {
      return false;
    }

    if (isMemFreeLibMFunction(funcName)) {
      return false;
    }
    if (funcName == "jl_array_copy" || funcName == "ijl_array_copy")
      return false;

    if (funcName == "jl_genericmemory_copy_slice" ||
        funcName == "ijl_genericmemory_copy_slice")
      return false;

    if (funcName == "jl_idtable_rehash" || funcName == "ijl_idtable_rehash")
      return false;

    if (auto iasm = dyn_cast<InlineAsm>(call->getCalledOperand())) {
      if (StringRef(iasm->getAsmString()).contains("exit"))
        return false;
    }
  }
  if (auto call = dyn_cast_or_null<InvokeInst>(maybeReader)) {
    StringRef funcName = getFuncNameFromCall(call);

    if (isDebugFunction(call->getCalledFunction()))
      return false;

    if (isAllocationFunction(funcName, TLI) ||
        isDeallocationFunction(funcName, TLI) ||
        isRustNoAllocShimFunction(funcName)) {
      return false;
    }

    if (isMemFreeLibMFunction(funcName)) {
      return false;
    }
  }
  assert(maybeWriter->mayWriteToMemory());
  if (maybeReaderLoc) {
    if (!isModSet(getModRefInfo(AA, maybeWriter, *maybeReaderLoc)))
      return false;
  } else {
    assert(maybeReader->mayReadFromMemory());
  }

  if (auto li = dyn_cast_or_null<LoadInst>(maybeReader)) {
    if (TR) {
      auto TT = TR->query(li)[{-1}];
      if (TT != BaseType::Unknown && TT != BaseType::Anything) {
        if (auto si = dyn_cast<StoreInst>(maybeWriter)) {
          auto TT2 = TR->query(si->getValueOperand())[{-1}];
          if (TT2 != BaseType::Unknown && TT2 != BaseType::Anything) {
            if (TT != TT2)
              return false;
          }
          auto &dl = li->getParent()->getParent()->getParent()->getDataLayout();
          auto len =
              (dl.getTypeSizeInBits(si->getValueOperand()->getType()) + 7) / 8;
          TT2 = TR->query(si->getPointerOperand()).Lookup(len, dl)[{-1}];
          if (TT2 != BaseType::Unknown && TT2 != BaseType::Anything) {
            if (TT != TT2)
              return false;
          }
        }
      }
    }
    if (!isModSet(getModRefInfo(AA, maybeWriter, MemoryLocation::get(li))))
      return false;
  }
  if (auto rmw = dyn_cast_or_null<AtomicRMWInst>(maybeReader)) {
    if (!isModSet(getModRefInfo(AA, maybeWriter, MemoryLocation::get(rmw))))
      return false;
  }
  if (auto xch = dyn_cast_or_null<AtomicCmpXchgInst>(maybeReader)) {
    if (!isModSet(getModRefInfo(AA, maybeWriter, MemoryLocation::get(xch))))
      return false;
  }
  if (auto mti = dyn_cast_or_null<MemTransferInst>(maybeReader)) {
    if (!isModSet(
            getModRefInfo(AA, maybeWriter, MemoryLocation::getForSource(mti))))
      return false;
  }

  if (auto loc = getWriteLocation(maybeWriter)) {
    return isRefSet(
        getModRefInfo(AA, maybeReader, maybeReaderLoc, loc->Ptr, loc->Size));
  }

  if (!maybeReader ||
      isa<LoadInst, AtomicRMWInst, AtomicCmpXchgInst, MemTransferInst>(
          maybeReader))
    return true;

  if (auto cb = dyn_cast<CallInst>(maybeReader)) {
    return isModOrRefSet(AA.getModRefInfo(maybeWriter, cb));
  }
  if (auto cb = dyn_cast<InvokeInst>(maybeReader)) {
    return isModOrRefSet(AA.getModRefInfo(maybeWriter, cb));
  }
  llvm::errs() << " maybeReader: " << *maybeReader
               << " maybeWriter: " << *maybeWriter << "\n";
  llvm_unreachable("unknown inst2");
}

/// Return whether maybeWriter can write to memory at maybeReader
bool writesToMemoryReadBy(llvm::AAResults &AA, llvm::TargetLibraryInfo &TLI,
                          const llvm::MemoryLocation &maybeReader,
                          llvm::Instruction *maybeWriter) {
  if (!writesToMemoryReadBy(/*TR=*/nullptr, AA, TLI, &maybeReader,
                            /*maybeReader=*/nullptr, maybeWriter))
    return false;
  const llvm::Value *base =
      maybeReader.Ptr ? getBaseObject(maybeReader.Ptr) : nullptr;
  if (base && base != maybeReader.Ptr && base->getType()->isPointerTy()) {
    auto baseLoc =
        llvm::MemoryLocation::getBeforeOrAfter(base, maybeReader.AATags);
    if (!writesToMemoryReadBy(/*TR=*/nullptr, AA, TLI, &baseLoc,
                              /*maybeReader=*/nullptr, maybeWriter))
      return false;
  }
  return true;
}

/// Return whether maybeReader can read from memory written to by maybeWriter
bool writesToMemoryReadBy(const TypeResults *TR, llvm::AAResults &AA,
                          llvm::TargetLibraryInfo &TLI,
                          llvm::Instruction *maybeReader,
                          llvm::Instruction *maybeWriter) {
  return writesToMemoryReadBy(TR, AA, TLI, /*maybeReaderLoc=*/nullptr,
                              maybeReader, maybeWriter);
}

// Find the base pointer of ptr and the offset in bytes from the start of
// the returned base pointer to this value.
AllocaInst *getBaseAndOffset(Value *ptr, size_t &offset) {
  offset = 0;
  while (true) {
    if (auto CI = dyn_cast<CastInst>(ptr)) {
      ptr = CI->getOperand(0);
      continue;
    }
    if (auto CI = dyn_cast<GetElementPtrInst>(ptr)) {
      auto &DL = CI->getParent()->getParent()->getParent()->getDataLayout();
#if LLVM_VERSION_MAJOR >= 20
      SmallMapVector<Value *, APInt, 4> VariableOffsets;
#else
      MapVector<Value *, APInt> VariableOffsets;
#endif
      auto width = sizeof(size_t) * 8;
      APInt Offset(width, 0);
      bool success = collectOffset(cast<GEPOperator>(CI), DL, width,
                                   VariableOffsets, Offset);
      if (!success || VariableOffsets.size() != 0 || Offset.isNegative()) {
        return nullptr;
      }
      offset += Offset.getZExtValue();
      ptr = CI->getOperand(0);
      continue;
    }
    if (isa<AllocaInst>(ptr)) {
      break;
    }
    if (auto LI = dyn_cast<LoadInst>(ptr)) {
      if (auto S = simplifyLoad(LI)) {
        ptr = S;
        continue;
      }
    }
    return nullptr;
  }
  return cast<AllocaInst>(ptr);
}

// Find all user instructions of AI, returning tuples of <instruction, value,
// byte offet from AI> Unlike a simple get users, this will recurse through any
// constant gep offsets and casts
SmallVector<std::tuple<Instruction *, Value *, size_t>, 1>
findAllUsersOf(Value *AI) {
  SmallVector<std::pair<Value *, size_t>, 1> todo;
  todo.emplace_back(AI, 0);

  SmallVector<std::tuple<Instruction *, Value *, size_t>, 1> users;
  while (todo.size()) {
    auto pair = todo.pop_back_val();
    Value *ptr = pair.first;
    size_t suboff = pair.second;

    for (auto U : ptr->users()) {
      if (auto CI = dyn_cast<CastInst>(U)) {
        todo.emplace_back(CI, suboff);
        continue;
      }
      if (auto CI = dyn_cast<GetElementPtrInst>(U)) {
        auto &DL = CI->getParent()->getParent()->getParent()->getDataLayout();
#if LLVM_VERSION_MAJOR >= 20
        SmallMapVector<Value *, APInt, 4> VariableOffsets;
#else
        MapVector<Value *, APInt> VariableOffsets;
#endif
        auto width = sizeof(size_t) * 8;
        APInt Offset(width, 0);
        bool success = collectOffset(cast<GEPOperator>(CI), DL, width,
                                     VariableOffsets, Offset);

        if (!success || VariableOffsets.size() != 0 || Offset.isNegative()) {
          users.emplace_back(cast<Instruction>(U), ptr, suboff);
          continue;
        }
        todo.emplace_back(CI, suboff + Offset.getZExtValue());
        continue;
      }
      users.emplace_back(cast<Instruction>(U), ptr, suboff);
      continue;
    }
  }
  return users;
}

// Given a pointer, find all values of size `valSz` which could be loaded from
// that pointer when indexed at offset. If it is impossible to guarantee that
// the set contains all such values, set legal to false
SmallVector<std::pair<Value *, size_t>, 1>
getAllLoadedValuesFrom(AllocaInst *ptr0, size_t offset, size_t valSz,
                       bool &legal) {
  SmallVector<std::pair<Value *, size_t>, 1> options;

  auto todo = findAllUsersOf(ptr0);
  std::set<std::tuple<Instruction *, Value *, size_t>> seen;

  while (todo.size()) {
    auto pair = todo.pop_back_val();
    if (seen.count(pair))
      continue;
    seen.insert(pair);
    Instruction *U = std::get<0>(pair);
    Value *ptr = std::get<1>(pair);
    size_t suboff = std::get<2>(pair);

    // Read only users do not set the memory inside of ptr
    if (isa<LoadInst>(U)) {
      continue;
    }
    if (auto MTI = dyn_cast<MemTransferInst>(U))
      if (MTI->getOperand(0) != ptr) {
        continue;
      }
    if (auto I = dyn_cast<Instruction>(U)) {
      if (!I->mayWriteToMemory() && I->getType()->isVoidTy())
        continue;
    }

    if (auto SI = dyn_cast<StoreInst>(U)) {
      auto &DL = SI->getParent()->getParent()->getParent()->getDataLayout();

      // We are storing into the ptr
      if (SI->getPointerOperand() == ptr) {
        auto storeSz =
            (DL.getTypeStoreSizeInBits(SI->getValueOperand()->getType()) + 7) /
            8;
        // If store is before the load would start
        if (storeSz + suboff <= offset)
          continue;
        // if store starts after load would start
        if (offset + valSz <= suboff)
          continue;

        if (offset >= suboff && offset + valSz <= suboff + storeSz) {
          options.emplace_back(SI->getValueOperand(), offset - suboff);
          continue;
        }
      }

      // We capture our pointer of interest, if it is stored into an alloca,
      // all loads of said alloca would potentially store into.
      if (SI->getValueOperand() == ptr) {
        if (suboff == 0) {
          size_t mid_offset = 0;
          if (auto AI2 =
                  getBaseAndOffset(SI->getPointerOperand(), mid_offset)) {
            bool sublegal = true;
            auto ptrSz = (DL.getTypeStoreSizeInBits(ptr->getType()) + 7) / 8;
            auto subPtrs =
                getAllLoadedValuesFrom(AI2, mid_offset, ptrSz, sublegal);
            if (!sublegal) {
              legal = false;
              return options;
            }
            for (auto &&[subPtr, subOff] : subPtrs) {
              if (subOff != 0)
                return options;
              for (const auto &pair3 : findAllUsersOf(subPtr)) {
                todo.emplace_back(std::move(pair3));
              }
            }
            continue;
          }
        }
      }
    }

    if (auto II = dyn_cast<IntrinsicInst>(U)) {
      if (II->getCalledFunction()->getName() == "llvm.enzyme.lifetime_start" ||
          II->getCalledFunction()->getName() == "llvm.enzyme.lifetime_end")
        continue;
      if (II->getIntrinsicID() == Intrinsic::lifetime_start ||
          II->getIntrinsicID() == Intrinsic::lifetime_end)
        continue;
    }

    // If we copy into the ptr at a location that includes the offset, consider
    // all sub uses
    if (auto MTI = dyn_cast<MemTransferInst>(U)) {
      if (auto CI = dyn_cast<ConstantInt>(MTI->getLength())) {
        if (MTI->getOperand(0) == ptr) {
          auto storeSz = CI->getValue();

          // If store is before the load would start
          if ((storeSz + suboff).ule(offset))
            continue;

          // if store starts after load would start
          if (offset + valSz <= suboff)
            continue;

          if (suboff == 0 && CI->getValue().uge(offset + valSz)) {
            size_t midoffset = 0;
            auto AI2 = getBaseAndOffset(MTI->getOperand(1), midoffset);
            if (!AI2) {
              legal = false;
              return options;
            }
            if (midoffset != 0) {
              legal = false;
              return options;
            }
            for (const auto &pair3 : findAllUsersOf(AI2)) {
              todo.emplace_back(std::move(pair3));
            }
            continue;
          }
        }
      }
    }

    legal = false;
    return options;
  }

  return options;
}

// Perform mem2reg/sroa to identify the innermost value being represented.
Value *simplifyLoad(Value *V, size_t valSz, size_t preOffset) {
  if (auto LI = dyn_cast<LoadInst>(V)) {
    if (valSz == 0) {
      auto &DL = LI->getParent()->getParent()->getParent()->getDataLayout();
      valSz = (DL.getTypeSizeInBits(LI->getType()) + 7) / 8;
    }

    Value *ptr = LI->getPointerOperand();
    size_t offset = 0;

    if (auto ptr2 = simplifyLoad(ptr)) {
      ptr = ptr2;
    }
    auto AI = getBaseAndOffset(ptr, offset);
    if (!AI) {
      return nullptr;
    }
    offset += preOffset;

    bool legal = true;
    auto opts = getAllLoadedValuesFrom(AI, offset, valSz, legal);

    if (!legal) {
      return nullptr;
    }
    const DataLayout &DL = LI->getModule()->getDataLayout();
    std::set<Value *> res;
    for (auto &&[opt, startOff] : opts) {
      Value *v2 = simplifyLoad(opt, valSz, startOff);
      if (v2) {
        res.insert(v2);
        continue;
      }
      size_t optSizeInBytes = (DL.getTypeSizeInBits(opt->getType()) + 7) / 8;
      if (startOff != 0 || optSizeInBytes != valSz)
        return nullptr;
      res.insert(opt);
    }
    if (res.size() != 1) {
      return nullptr;
    }
    Value *retval = *res.begin();
    return retval;
  }
  if (auto EVI = dyn_cast<ExtractValueInst>(V)) {
    IRBuilder<> B(EVI);
    auto em =
        GradientUtils::extractMeta(B, EVI->getAggregateOperand(),
                                   EVI->getIndices(), "", /*fallback*/ false);
    if (em != nullptr) {
      if (auto SL2 = simplifyLoad(em, valSz))
        em = SL2;
      return em;
    }
    if (auto LI = dyn_cast<LoadInst>(EVI->getAggregateOperand())) {
      auto offset = preOffset;

      auto &DL = LI->getParent()->getParent()->getParent()->getDataLayout();
      offset += (size_t)getAggregateElementOffset(
          DL, EVI->getOperand(0)->getType(), EVI->getIndices());

      if (valSz == 0) {
        auto &DL = EVI->getParent()->getParent()->getParent()->getDataLayout();
        valSz = (DL.getTypeSizeInBits(EVI->getType()) + 7) / 8;
      }
      return simplifyLoad(LI, valSz, offset);
    }
  }
  return nullptr;
}

Value *GetFunctionValFromValue(Value *fn) {
  while (!isa<Function>(fn)) {
    if (auto ci = dyn_cast<CastInst>(fn)) {
      fn = ci->getOperand(0);
      continue;
    }
    if (auto ci = dyn_cast<ConstantExpr>(fn)) {
      if (ci->isCast()) {
        fn = ci->getOperand(0);
        continue;
      }
    }
    if (auto ci = dyn_cast<BlockAddress>(fn)) {
      fn = ci->getFunction();
      continue;
    }
    if (auto *GA = dyn_cast<GlobalAlias>(fn)) {
      fn = GA->getAliasee();
      continue;
    }
    if (auto *Call = dyn_cast<CallInst>(fn)) {
      if (auto F = Call->getCalledFunction()) {
        SmallPtrSet<Value *, 1> ret;
        for (auto &BB : *F) {
          if (auto RI = dyn_cast<ReturnInst>(BB.getTerminator())) {
            ret.insert(RI->getReturnValue());
          }
        }
        if (ret.size() == 1) {
          auto val = *ret.begin();
          val = GetFunctionValFromValue(val);
          if (isa<Constant>(val)) {
            fn = val;
            continue;
          }
          if (auto arg = dyn_cast<Argument>(val)) {
            fn = Call->getArgOperand(arg->getArgNo());
            continue;
          }
        }
      }
    }
    if (auto *Call = dyn_cast<InvokeInst>(fn)) {
      if (auto F = Call->getCalledFunction()) {
        SmallPtrSet<Value *, 1> ret;
        for (auto &BB : *F) {
          if (auto RI = dyn_cast<ReturnInst>(BB.getTerminator())) {
            ret.insert(RI->getReturnValue());
          }
        }
        if (ret.size() == 1) {
          auto val = *ret.begin();
          while (isa<LoadInst>(val)) {
            auto v2 = simplifyLoad(val);
            if (v2) {
              val = v2;
              continue;
            }
            break;
          }
          if (isa<Constant>(val)) {
            fn = val;
            continue;
          }
          if (auto arg = dyn_cast<Argument>(val)) {
            fn = Call->getArgOperand(arg->getArgNo());
            continue;
          }
        }
      }
    }
    if (auto S = simplifyLoad(fn)) {
      fn = S;
      continue;
    }
    break;
  }

  return fn;
}

Function *GetFunctionFromValue(Value *fn) {
  return dyn_cast<Function>(GetFunctionValFromValue(fn));
}

Function *getFirstFunctionDefinition(Module &M) {
  for (auto &F : M) {
    if (!F.isDeclaration()) {
      return &F;
    }
  }
  return nullptr;
}

/// Decompose `in` as `prefix + floatType + stem + suffix` using the supplied
/// tables, setting the out-parameters to the entries that matched.
///
/// No name the tables in `extractBLAS` can spell decomposes in more than one
/// way, so peeling the fixed parts off either end of `in` and looking up what
/// remains is equivalent to comparing `in` against every name the tables can
/// generate -- but it allocates nothing. That matters: `extractBLAS` runs for
/// every call instruction visited by type analysis and by
/// `is_use_directly_needed_in_reverse`, and materialising the ~1200 candidate
/// `std::string`s per query dominated compile time on call-heavy modules that
/// contain no BLAS at all.
static bool matchBLASName(StringRef in, ArrayRef<const char *> prefixes,
                          ArrayRef<const char *> floatTypes,
                          ArrayRef<const char *> stems,
                          ArrayRef<const char *> suffixes,
                          const char *&prefixOut, const char *&floatTypeOut,
                          const char *&stemOut, const char *&suffixOut) {
  for (const char *p : prefixes) {
    StringRef afterPrefix = in;
    if (!afterPrefix.consume_front(p))
      continue;
    for (const char *t : floatTypes) {
      StringRef afterType = afterPrefix;
      if (!afterType.consume_front(t))
        continue;
      for (const char *s : suffixes) {
        StringRef stem = afterType;
        if (!stem.consume_back(s))
          continue;
        for (const char *f : stems) {
          if (stem != f)
            continue;
          prefixOut = p;
          floatTypeOut = t;
          stemOut = f;
          suffixOut = s;
          return true;
        }
      }
    }
  }
  return false;
}

#if LLVM_VERSION_MAJOR >= 16
std::optional<BlasInfo> extractBLAS(llvm::StringRef in)
#else
llvm::Optional<BlasInfo> extractBLAS(llvm::StringRef in)
#endif
{
  static const char *extractable[] = {
      "scal",  "axpy",  "axpby", "gemv",  "gemm",  "syrk", "nrm2",  "trmm",
      "trmv",  "trsm",  "symm",  "potrf", "potrs", "copy", "syr2k", "getrf",
      "getrs", "trtrs", "getri", "symv",  "lacpy", "trsv",
  };
  // spmv exists for complex types on CPU (LAPACK), but only real on cuBLAS.
  static const char *cpuAllTypes[] = {"spmv"};
  static const char *realOnly[] = {"dot", "ger"};
  static const char *cplxOnly[] = {
      "dotu", "dotc", "geru",  "gerc", "hemv", "hpmv",
      "hemm", "herk", "her2k", "her",  "her2", "hpr2",
  };
  static const char *floatType[] = {"s", "d", "c", "z"};
  static const char *realFloatType[] = {"s", "d"};
  static const char *cplxFloatType[] = {"c", "z"};
  static const char *prefixes[] = {"" /*Fortran*/, "cblas_"};
  static const char *suffixes[] = {"", "_", "64_", "_64_"};

  const char *p = nullptr, *t = nullptr, *f = nullptr, *s = nullptr;
  if (matchBLASName(in, prefixes, floatType, extractable, suffixes, p, t, f,
                    s) ||
      matchBLASName(in, prefixes, floatType, cpuAllTypes, suffixes, p, t, f,
                    s) ||
      matchBLASName(in, prefixes, realFloatType, realOnly, suffixes, p, t, f,
                    s) ||
      matchBLASName(in, prefixes, cplxFloatType, cplxOnly, suffixes, p, t, f,
                    s)) {
    bool is64 = llvm::StringRef(s).contains("64");
    return BlasInfo{
        t, p, s, f, is64,
    };
  }

  // CBLAS complex dot subroutines: cblas_{c,z}dot{u,c}_sub[suffix]
  static const char *cblasPrefixes[] = {"cblas_"};
  static const char *dotSubStems[] = {"dotu_sub", "dotc_sub"};
  if (matchBLASName(in, cblasPrefixes, cplxFloatType, dotSubStems, suffixes, p,
                    t, f, s)) {
    bool is64 = llvm::StringRef(s).contains("64");
    return BlasInfo{
        t, p, s, f, is64,
    };
  }

  // Routines whose c/z symbols also spell the real type (scnrm2, zdscal, ...).
  for (const BlasSymbol &sym : blasSymbols()) {
    if (StringRef(sym.c) == "c" && StringRef(sym.z) == "z")
      continue;
    const char *types[] = {sym.c, sym.z};
    const char *stems[] = {sym.stem};
    if (matchBLASName(in, prefixes, types, stems, suffixes, p, t, f, s)) {
      bool is64 = llvm::StringRef(s).contains("64");
      return BlasInfo{
          t == sym.c ? "c" : "z", p, s, sym.function, is64,
      };
    }
  }

  // c interface to cublas
  static const char *cuCFloatType[] = {"S", "D", "C", "Z"};
  static const char *cuCRealFloatType[] = {"S", "D"};
  static const char *cuCCplxFloatType[] = {"C", "Z"};
  static const char *cuCPrefixes[] = {"cublas"};
  static const char *cuSuffixes[] = {"", "_v2", "_64", "_v2_64"};
  if (matchBLASName(in, cuCPrefixes, cuCFloatType, extractable, cuSuffixes, p,
                    t, f, s) ||
      matchBLASName(in, cuCPrefixes, cuCRealFloatType, cpuAllTypes, cuSuffixes,
                    p, t, f, s) ||
      matchBLASName(in, cuCPrefixes, cuCRealFloatType, realOnly, cuSuffixes, p,
                    t, f, s) ||
      matchBLASName(in, cuCPrefixes, cuCCplxFloatType, cplxOnly, cuSuffixes, p,
                    t, f, s)) {
    // cublas<t>trmm stores its result to a separate matrix, unlike the
    // in-place trmm, and so has derivative rules of its own.
    if (llvm::StringRef(f) == "trmm")
      f = "trmm_oop";
    bool is64 = llvm::StringRef(s).contains("64");
    return BlasInfo{
        t, p, s, f, is64,
    };
  }
  for (const BlasSymbol &sym : blasSymbols()) {
    if (StringRef(sym.c) == "c" && StringRef(sym.z) == "z")
      continue;
    std::string upperC = sym.c, upperZ = sym.z;
    upperC[0] = toupper(upperC[0]);
    upperZ[0] = toupper(upperZ[0]);
    const char *types[] = {upperC.c_str(), upperZ.c_str()};
    const char *stems[] = {sym.stem};
    if (matchBLASName(in, cuCPrefixes, types, stems, cuSuffixes, p, t, f, s)) {
      bool is64 = llvm::StringRef(s).contains("64");
      return BlasInfo{
          t == types[0] ? "C" : "Z", p, s, sym.function, is64,
      };
    }
  }

  // Fortran interface to cublas
  static const char *cuFFloatType[] = {"s", "d", "c", "z"};
  static const char *cuFPrefixes[] = {"cublas_"};
  static const char *cuFSuffixes[] = {""};
  if (matchBLASName(in, cuFPrefixes, cuFFloatType, extractable, cuFSuffixes, p,
                    t, f, s) ||
      matchBLASName(in, cuFPrefixes, realFloatType, cpuAllTypes, cuFSuffixes, p,
                    t, f, s) ||
      matchBLASName(in, cuFPrefixes, realFloatType, realOnly, cuFSuffixes, p, t,
                    f, s) ||
      matchBLASName(in, cuFPrefixes, cplxFloatType, cplxOnly, cuFSuffixes, p, t,
                    f, s)) {
    return BlasInfo{
        t, p, "", f, false,
    };
  }
  for (const BlasSymbol &sym : blasSymbols()) {
    if (StringRef(sym.c) == "c" && StringRef(sym.z) == "z")
      continue;
    const char *types[] = {sym.c, sym.z};
    const char *stems[] = {sym.stem};
    if (matchBLASName(in, cuFPrefixes, types, stems, cuFSuffixes, p, t, f, s)) {
      return BlasInfo{
          t == sym.c ? "c" : "z", p, "", sym.function, false,
      };
    }
  }

  return {};
}

llvm::Constant *getUndefinedValueForType(llvm::Module &M, llvm::Type *T,
                                         bool forceZero) {
  if (EnzymeUndefinedValueForType)
    return cast<Constant>(
        unwrap(EnzymeUndefinedValueForType(wrap(&M), wrap(T), forceZero)));
  else if (EnzymeZeroCache || forceZero)
    return Constant::getNullValue(T);
  else
    return UndefValue::get(T);
}

llvm::Value *SanitizeDerivatives(llvm::Value *val, llvm::Value *toset,
                                 llvm::IRBuilder<> &BuilderM,
                                 llvm::Value *mask) {
  if (EnzymeCheckDerivativeNaN && toset->getType()->isFPOrFPVectorTy()) {
    auto current_bb = BuilderM.GetInsertBlock();
    auto fn = current_bb->getParent();
    auto mod = fn->getParent();
    auto &Context = mod->getContext();

    std::string type_str;
    llvm::raw_string_ostream type_ss(type_str);
    toset->getType()->print(type_ss);
    std::string fn_name = "__enzyme_sanitize_nan_" + type_str;

    llvm::FunctionType *SanitizeFT = llvm::FunctionType::get(
        llvm::Type::getVoidTy(Context),
        {toset->getType(), getInt8PtrTy(Context)}, false);

    auto SanitizeFCallee = mod->getOrInsertFunction(fn_name, SanitizeFT);
    llvm::Function *SanitizeF =
        llvm::cast<llvm::Function>(SanitizeFCallee.getCallee());

    if (SanitizeF->empty()) {
      SanitizeF->setLinkage(Function::LinkageTypes::InternalLinkage);
      llvm::BasicBlock *entry =
          llvm::BasicBlock::Create(Context, "entry", SanitizeF);
      llvm::BasicBlock *good =
          llvm::BasicBlock::Create(Context, "good", SanitizeF);
      llvm::BasicBlock *bad =
          llvm::BasicBlock::Create(Context, "bad", SanitizeF);

      llvm::IRBuilder<> B(entry);
      llvm::Value *inp = SanitizeF->getArg(0);
      llvm::Value *msg_ptr = SanitizeF->getArg(1);

      llvm::Value *cmp = B.CreateFCmpUNO(inp, inp);
      if (auto VT = llvm::dyn_cast<llvm::VectorType>(inp->getType())) {
#if LLVM_VERSION_MAJOR >= 12
        unsigned len = VT->getElementCount().getKnownMinValue();
#else
        unsigned len = VT->getNumElements();
#endif
        llvm::Value *res = B.CreateExtractElement(cmp, (uint64_t)0);
        for (unsigned i = 1; i < len; ++i) {
          res = B.CreateOr(res, B.CreateExtractElement(cmp, (uint64_t)i));
        }
        cmp = res;
      }
      B.CreateCondBr(cmp, bad, good);

      B.SetInsertPoint(good);
      B.CreateRetVoid();

      B.SetInsertPoint(bad);
      if (CustomErrorHandler) {
        LLVMBuilderRef BR = startCallbackBuilder(B);
        CustomErrorHandler("NaN Error", wrap(inp), ErrorType::NaNError, nullptr,
                           wrap(msg_ptr), BR);
        finishCallbackBuilder(BR, B);
      } else {
        llvm::FunctionType *PutsFT = llvm::FunctionType::get(
            llvm::Type::getInt32Ty(Context), {getInt8PtrTy(Context)}, false);
        auto PutsF = mod->getOrInsertFunction("puts", PutsFT);
        B.CreateCall(PutsF, msg_ptr);

        llvm::FunctionType *ExitFT =
            llvm::FunctionType::get(llvm::Type::getVoidTy(Context),
                                    {llvm::Type::getInt32Ty(Context)}, false);
        auto ExitF = mod->getOrInsertFunction("exit", ExitFT);
        B.CreateCall(
            ExitF, llvm::ConstantInt::get(llvm::Type::getInt32Ty(Context), 1));
      }
      B.CreateUnreachable();
    }

    std::string stringv = "Enzyme: Found nan while computing derivative of ";
    if (val) {
      std::string str;
      llvm::raw_string_ostream ss(str);
      if (auto inst = llvm::dyn_cast<llvm::Instruction>(val)) {
        ss << *inst << "\n";
        emit_backtrace(inst, ss);
      } else {
        ss << *val << "\n";
      }
      stringv += ss.str();
    } else {
      stringv += "\n";
    }

    BuilderM.CreateCall(SanitizeFCallee, {toset, getString(*mod, stringv)});
  }

  if (EnzymeSanitizeDerivatives) {
    LLVMBuilderRef BR = startCallbackBuilder(BuilderM);
    Value *res = unwrap(
        EnzymeSanitizeDerivatives(wrap(val), wrap(toset), BR, wrap(mask)));
    finishCallbackBuilder(BR, BuilderM);
    return res;
  }
  return toset;
}

llvm::FastMathFlags getFast() {
  llvm::FastMathFlags f;
  if (EnzymeFastMath)
    f.set();
  return f;
}

void addValueToCache(llvm::Value *arg, bool cache_arg, llvm::Type *ty,
                     llvm::SmallVectorImpl<llvm::Value *> &cacheValues,
                     llvm::IRBuilder<> &BuilderZ, const Twine &name) {
  if (!cache_arg)
    return;
  if (!arg->getType()->isPointerTy()) {
    assert(arg->getType() == ty);
    cacheValues.push_back(arg);
    return;
  }
#if LLVM_VERSION_MAJOR < 17
  auto PT = cast<PointerType>(arg->getType());
#if LLVM_VERSION_MAJOR <= 14
  if (PT->getElementType() != ty)
    arg = BuilderZ.CreatePointerCast(
        arg, getPointerType(ty, PT->getAddressSpace()), "pcld." + name);
#else
  auto PT2 = getPointerType(ty, PT->getAddressSpace());
  if (!PT->isOpaqueOrPointeeTypeMatches(PT2))
    arg = BuilderZ.CreatePointerCast(
        arg, getPointerType(ty, PT->getAddressSpace()), "pcld." + name);
#endif
#endif
  // A complex number is a <2 x fp> that is only aligned as its real type.
  const DataLayout &DL =
      BuilderZ.GetInsertBlock()->getModule()->getDataLayout();
  cacheValues.push_back(BuilderZ.CreateAlignedLoad(
      ty, arg, DL.getABITypeAlign(ty->getScalarType()), "avld." + name));
}

// julia_decl null means not julia decl, otherwise it is the integer type needed
// to cast to
llvm::Value *to_blas_callconv(IRBuilder<> &B, llvm::Value *V, bool byRef,
                              bool cublas, IntegerType *julia_decl,
                              IRBuilder<> &entryBuilder,
                              llvm::Twine const &name) {
  if (!byRef)
    return V;

  Value *allocV =
      entryBuilder.CreateAlloca(V->getType(), nullptr, "byref." + name);
  B.CreateStore(V, allocV);

  if (julia_decl)
    allocV = B.CreatePointerCast(allocV, getInt8PtrTy(V->getContext()),
                                 "intcast." + name);

  return allocV;
}
llvm::Constant *getBlasFPConstant(llvm::Type *fpType, double val) {
  if (auto VT = dyn_cast<FixedVectorType>(fpType)) {
    assert(VT->getNumElements() == 2 && "complex BLAS type must be <2 x fp>");
    auto eltTy = VT->getElementType();
    return ConstantVector::get(
        {ConstantFP::get(eltTy, val), ConstantFP::get(eltTy, 0.0)});
  }
  return ConstantFP::get(fpType, val);
}

llvm::Value *to_blas_fp_callconv(IRBuilder<> &B, llvm::Value *V, bool byRef,
                                 Type *fpTy, IRBuilder<> &entryBuilder,
                                 llvm::Twine const &name) {
  if (!byRef)
    return V;

  Value *allocV =
      entryBuilder.CreateAlloca(V->getType(), nullptr, "byref." + name);
  B.CreateStore(V, allocV);

  if (fpTy)
    allocV = B.CreatePointerCast(allocV, fpTy, "fpcast." + name);

  return allocV;
}

Value *is_lower(IRBuilder<> &B, Value *uplo, bool byRef, bool cublas) {
  if (cublas && !byRef) {
    Value *isNormal = nullptr;
    isNormal = B.CreateICmpEQ(
        uplo, ConstantInt::get(uplo->getType(),
                               /*cublasFillMode_t::CUBLAS_FILL_MODE_LOWER*/ 0));
    return isNormal;
  }
  if (auto CI = dyn_cast<ConstantInt>(uplo)) {
    if (CI->getValue() == 'L' || CI->getValue() == 'l')
      return ConstantInt::getTrue(B.getContext());
    if (CI->getValue() == 'U' || CI->getValue() == 'u')
      return ConstantInt::getFalse(B.getContext());
  }
  if (byRef) {
    // can't inspect opaque ptr, so assume 8 (Julia)
    IntegerType *charTy = IntegerType::get(uplo->getContext(), 8);
    uplo = B.CreateLoad(charTy, uplo, "loaded.trans");

    auto isL = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'L'));
    auto isl = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'l'));
    // fortran blas
    return B.CreateOr(isl, isL);
  } else {
    // we can inspect scalars
    auto capi = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 122));
    // TODO we really should just return capi, but for sake of consistency,
    // we will accept either here.
    auto isL = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'L'));
    auto isl = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'l'));
    return B.CreateOr(capi, B.CreateOr(isl, isL));
  }
}

Value *is_nonunit(IRBuilder<> &B, Value *uplo, bool byRef, bool cublas) {
  if (cublas && !byRef) {
    Value *isNormal = nullptr;
    isNormal =
        B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(),
                                              /*CUBLAS_DIAG_NON_UNIT*/ 0));
    return isNormal;
  }
  if (auto CI = dyn_cast<ConstantInt>(uplo)) {
    if (CI->getValue() == 'N' || CI->getValue() == 'n')
      return ConstantInt::getTrue(B.getContext());
    if (CI->getValue() == 'U' || CI->getValue() == 'u')
      return ConstantInt::getFalse(B.getContext());
  }
  if (byRef) {
    // can't inspect opaque ptr, so assume 8 (Julia)
    IntegerType *charTy = IntegerType::get(uplo->getContext(), 8);
    uplo = B.CreateLoad(charTy, uplo, "loaded.nonunit");

    auto isL = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'N'));
    auto isl = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'n'));
    // fortran blas
    return B.CreateOr(isl, isL);
  } else {
    // we can inspect scalars
    auto capi = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 131));
    // TODO we really should just return capi, but for sake of consistency,
    // we will accept either here.
    auto isL = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'N'));
    auto isl = B.CreateICmpEQ(uplo, ConstantInt::get(uplo->getType(), 'n'));
    return B.CreateOr(capi, B.CreateOr(isl, isL));
  }
}

llvm::Value *is_normal(IRBuilder<> &B, llvm::Value *trans, bool byRef,
                       bool cublas) {
  if (cublas && !byRef) {
    Value *isNormal = nullptr;
    isNormal = B.CreateICmpEQ(
        trans, ConstantInt::get(trans->getType(),
                                /*cublasOperation_t::CUBLAS_OP_N*/ 0));
    return isNormal;
  }
  // Explicitly support 'N' always, since we use in the rule infra
  if (auto CI = dyn_cast<ConstantInt>(trans)) {
    if (CI->getValue() == 'N' || CI->getValue() == 'n')
      return ConstantInt::getTrue(
          B.getContext()); //(Type::getInt1Ty(B.getContext()), true);
  }
  if (byRef) {
    // can't inspect opaque ptr, so assume 8 (Julia)
    IntegerType *charTy = IntegerType::get(trans->getContext(), 8);
    trans = B.CreateLoad(charTy, trans, "loaded.trans");

    auto isN = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'N'));
    auto isn = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'n'));
    // fortran blas
    return B.CreateOr(isn, isN);
  } else {
    // TODO we really should just return capi, but for sake of consistency,
    // we will accept either here.
    // we can inspect scalars
    auto capi = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 111));
    auto isN = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'N'));
    auto isn = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'n'));
    // fortran blas
    return B.CreateOr(capi, B.CreateOr(isn, isN));
  }
}

llvm::Value *is_conj_trans(IRBuilder<> &B, llvm::Value *trans, bool byRef,
                           bool cublas) {
  if (cublas && !byRef)
    return B.CreateICmpEQ(
        trans, ConstantInt::get(trans->getType(),
                                /*cublasOperation_t::CUBLAS_OP_C*/ 2));
  if (auto *CI = dyn_cast<ConstantInt>(trans)) {
    if (CI->getValue() == 'C' || CI->getValue() == 'c')
      return ConstantInt::getTrue(B.getContext());
    if (CI->getValue() == 'N' || CI->getValue() == 'n' ||
        CI->getValue() == 'T' || CI->getValue() == 't')
      return ConstantInt::getFalse(B.getContext());
  }
  if (byRef) {
    IntegerType *charTy = IntegerType::get(trans->getContext(), 8);
    trans = B.CreateLoad(charTy, trans, "loaded.trans");
    auto isC = B.CreateICmpEQ(trans, ConstantInt::get(charTy, 'C'));
    auto isc = B.CreateICmpEQ(trans, ConstantInt::get(charTy, 'c'));
    return B.CreateOr(isc, isC);
  }
  auto capi = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 113));
  auto isC = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'C'));
  auto isc = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'c'));
  return B.CreateOr(capi, B.CreateOr(isc, isC));
}

llvm::Value *is_left(IRBuilder<> &B, llvm::Value *side, bool byRef,
                     bool cublas) {
  if (cublas && !byRef) {
    Value *isNormal = nullptr;
    isNormal = B.CreateICmpEQ(
        side, ConstantInt::get(side->getType(),
                               /*cublasSideMode_t::CUBLAS_SIDE_LEFT*/ 0));
    return isNormal;
  }
  // Explicitly support 'L'/'R' always, since we use in the rule infra
  if (auto CI = dyn_cast<ConstantInt>(side)) {
    if (CI->getValue() == 'L' || CI->getValue() == 'l')
      return ConstantInt::getTrue(B.getContext());
    if (CI->getValue() == 'R' || CI->getValue() == 'r')
      return ConstantInt::getFalse(B.getContext());
  }
  if (byRef) {
    // can't inspect opaque ptr, so assume 8 (Julia)
    IntegerType *charTy = IntegerType::get(side->getContext(), 8);
    side = B.CreateLoad(charTy, side, "loaded.side");

    auto isL = B.CreateICmpEQ(side, ConstantInt::get(side->getType(), 'L'));
    auto isl = B.CreateICmpEQ(side, ConstantInt::get(side->getType(), 'l'));
    // fortran blas
    return B.CreateOr(isl, isL);
  } else {
    // TODO we really should just return capi, but for sake of consistency,
    // we will accept either here.
    // we can inspect scalars
    auto capi = B.CreateICmpEQ(side, ConstantInt::get(side->getType(), 141));
    auto isL = B.CreateICmpEQ(side, ConstantInt::get(side->getType(), 'L'));
    auto isl = B.CreateICmpEQ(side, ConstantInt::get(side->getType(), 'l'));
    // fortran blas
    return B.CreateOr(capi, B.CreateOr(isl, isL));
  }
}

// Ok. Here we are.
// netlib declares trans args as something out of
// N,n,T,t,C,c, represented as 8 bit chars.
// However, if we ask openBlas c ABI,
// it is one of the following 32 bit integers values:
// enum CBLAS_TRANSPOSE {CblasNoTrans=111, CblasTrans=112, CblasConjTrans=113};
static bool isComplexFloatType(StringRef floatType) {
  return floatType == "c" || floatType == "C" || floatType == "z" ||
         floatType == "Z";
}

llvm::Value *transpose(std::string floatType, IRBuilder<> &B, llvm::Value *V,
                       bool cublas) {
  llvm::Type *T = V->getType();
  const bool isComplex = isComplexFloatType(floatType);
  if (cublas) {
    // CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2.
    auto isT0 = B.CreateICmpEQ(V, ConstantInt::get(T, 0));
    return B.CreateSelect(isT0, ConstantInt::get(T, isComplex ? 2 : 1),
                          ConstantInt::get(T, 0));
  } else if (T->isIntegerTy(8)) {
    if (isComplex) {
      // Map 'n'->'c', 'N'->'C', 'c'/'t'->'n', 'C'/'T'->'N' (default 'N').
      auto isn = B.CreateICmpEQ(V, ConstantInt::get(T, 'n'));
      auto sel1 = B.CreateSelect(isn, ConstantInt::get(T, 'c'),
                                 ConstantInt::get(T, 'N'));

      auto isN = B.CreateICmpEQ(V, ConstantInt::get(T, 'N'));
      auto sel2 = B.CreateSelect(isN, ConstantInt::get(T, 'C'), sel1);

      auto isc = B.CreateICmpEQ(V, ConstantInt::get(T, 'c'));
      auto ist = B.CreateICmpEQ(V, ConstantInt::get(T, 't'));
      auto sel3 =
          B.CreateSelect(B.CreateOr(isc, ist), ConstantInt::get(T, 'n'), sel2);

      auto isC = B.CreateICmpEQ(V, ConstantInt::get(T, 'C'));
      return B.CreateSelect(isC, ConstantInt::get(T, 'N'), sel3);
    } else {
      // the base case here of 'C' or 'c' becomes simply 'N'
      auto isn = B.CreateICmpEQ(V, ConstantInt::get(T, 'n'));
      auto sel1 = B.CreateSelect(isn, ConstantInt::get(T, 't'),
                                 ConstantInt::get(T, 'N'));

      auto isN = B.CreateICmpEQ(V, ConstantInt::get(T, 'N'));
      auto sel2 = B.CreateSelect(isN, ConstantInt::get(T, 'T'), sel1);

      auto ist = B.CreateICmpEQ(V, ConstantInt::get(T, 't'));
      auto sel3 = B.CreateSelect(ist, ConstantInt::get(T, 'n'), sel2);

      auto isT = B.CreateICmpEQ(V, ConstantInt::get(T, 'T'));
      return B.CreateSelect(isT, ConstantInt::get(T, 'N'), sel3);
    }

  } else if (T->isIntegerTy(32)) {
    // Map CblasNoTrans (111) -> CblasConjTrans (113, complex) / CblasTrans
    // (112, real); CblasTrans/CblasConjTrans -> CblasNoTrans (111).
    auto is111 = B.CreateICmpEQ(V, ConstantInt::get(T, 111));
    return B.CreateSelect(is111, ConstantInt::get(T, isComplex ? 113 : 112),
                          ConstantInt::get(T, 111));
  } else {
    std::string s;
    llvm::raw_string_ostream ss(s);
    ss << "cannot handle unknown trans blas value\n" << V;
    if (CustomErrorHandler) {
      CustomErrorHandler(ss.str().c_str(), nullptr, ErrorType::NoDerivative,
                         nullptr, nullptr, nullptr);
    } else {
      EmitFailure("unknown trans blas value", B.getCurrentDebugLocation(),
                  B.GetInsertBlock()->getParent(), ss.str());
    }
    return V;
  }
}

// Implement the following logic to get the width of a matrix
// if (cache_A) {
//   ld_A = (arg_transa == 'N') ? arg_k : arg_m;
// } else {
//   ld_A = arg_lda;
// }
llvm::Value *get_cached_mat_width(llvm::IRBuilder<> &B,
                                  llvm::ArrayRef<llvm::Value *> trans,
                                  llvm::Value *arg_ld, llvm::Value *dim1,
                                  llvm::Value *dim2, bool cacheMat, bool byRef,
                                  bool cublas, llvm::Value *layout) {
  if (!cacheMat)
    return arg_ld;

  assert(trans.size() == 1);
  if (dim1 == dim2)
    return dim1;

  llvm::Value *useDim2 = is_normal(B, trans[0], byRef, cublas);
  if (layout && !llvm::isa<llvm::UndefValue>(layout)) {
    llvm::Value *isRM =
        B.CreateICmpEQ(layout, llvm::ConstantInt::get(layout->getType(), 101));
    useDim2 = B.CreateXor(useDim2, isRM);
  }
  llvm::Value *width = CreateSelect(B, useDim2, dim2, dim1);

  return width;
}

llvm::Value *transpose(std::string floatType, llvm::IRBuilder<> &B,
                       llvm::Value *V, bool byRef, bool cublas,
                       llvm::IntegerType *julia_decl,
                       llvm::IRBuilder<> &entryBuilder,
                       const llvm::Twine &name) {
  const bool isComplex = isComplexFloatType(floatType);
  if (!byRef) {
    // Explicitly support char flags, since we use them in the rule infra.
    if (auto CI = dyn_cast<ConstantInt>(V)) {
      if (isComplex) {
        if (CI->getValue() == 'N')
          return ConstantInt::get(CI->getType(), 'C');
        if (CI->getValue() == 'n')
          return ConstantInt::get(CI->getType(), 'c');
        if (CI->getValue() == 'C' || CI->getValue() == 'T')
          return ConstantInt::get(CI->getType(), 'N');
        if (CI->getValue() == 'c' || CI->getValue() == 't')
          return ConstantInt::get(CI->getType(), 'n');
      } else {
        if (CI->getValue() == 'N')
          return ConstantInt::get(CI->getType(), 'T');
        if (CI->getValue() == 'n')
          return ConstantInt::get(CI->getType(), 't');
        if (CI->getValue() == 'T' || CI->getValue() == 'C')
          return ConstantInt::get(CI->getType(), 'N');
        if (CI->getValue() == 't' || CI->getValue() == 'c')
          return ConstantInt::get(CI->getType(), 'n');
      }
    }

    // cblas
    if (!cublas)
      return B.CreateSelect(
          B.CreateICmpEQ(V, ConstantInt::get(V->getType(), 111)),
          ConstantInt::get(V->getType(), isComplex ? 113 : 112),
          ConstantInt::get(V->getType(), 111));
  }

  if (byRef) {
    auto charType = IntegerType::get(V->getContext(), 8);
    V = B.CreateLoad(charType, V, "ld." + name);
  }

  V = transpose(floatType, B, V, cublas && !byRef);

  return to_blas_callconv(B, V, byRef, cublas, julia_decl, entryBuilder,
                          "transpose." + name);
}

llvm::Value *load_if_ref(llvm::IRBuilder<> &B, llvm::Type *intType,
                         llvm::Value *V, bool byRef) {
  if (!byRef)
    return V;

  if (V->getType()->isIntegerTy())
    V = B.CreateIntToPtr(V, getUnqual(intType));
  else
    V = B.CreatePointerCast(
        V, getPointerType(intType,
                          cast<PointerType>(V->getType())->getAddressSpace()));
  LoadInst *L = B.CreateLoad(intType, V);
  // A complex number is represented as a vector, but is only aligned as its
  // real type.
  if (intType->isVectorTy())
    L->setAlignment(
        B.GetInsertBlock()->getModule()->getDataLayout().getABITypeAlign(
            intType->getScalarType()));
  return L;
}

SmallVector<llvm::Value *, 1> get_blas_row(llvm::IRBuilder<> &B,
                                           ArrayRef<llvm::Value *> transA,
                                           bool byRef, bool cublas) {
  assert(transA.size() == 1);
  auto trans = transA[0];
  if (byRef) {
    auto charType = IntegerType::get(trans->getContext(), 8);
    trans = B.CreateLoad(charType, trans, "ld.row.trans");
  }

  Value *cond = nullptr;
  if (!cublas || byRef) {

    if (!byRef) {
      cond = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 111));
    } else {
      auto isn = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'n'));
      auto isN = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 'N'));
      cond = B.CreateOr(isN, isn);
    }
  } else {
    // CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2
    // TODO: verify
    cond = B.CreateICmpEQ(trans, ConstantInt::get(trans->getType(), 0));
  }
  return {cond};
}
SmallVector<llvm::Value *, 1> get_blas_row(llvm::IRBuilder<> &B,
                                           ArrayRef<llvm::Value *> transA,
                                           ArrayRef<llvm::Value *> row,
                                           ArrayRef<llvm::Value *> col,
                                           bool byRef, bool cublas) {
  auto conds = get_blas_row(B, transA, byRef, cublas);
  assert(row.size() == col.size());
  SmallVector<Value *, 1> toreturn;
  for (size_t i = 0; i < row.size(); i++) {
    auto lhs = row[i];
    auto rhs = col[i];
    if (lhs->getType() != rhs->getType())
      rhs = B.CreatePointerCast(rhs, lhs->getType());
    toreturn.push_back(B.CreateSelect(conds[0], lhs, rhs));
  }
  return toreturn;
}

// return how many Special pointers are in T (count > 0),
// and if there is anything else in T (all == false)
CountTrackedPointers::CountTrackedPointers(Type *T) {
  if (isa<PointerType>(T)) {
    if (isSpecialPtr(T)) {
      count++;
      if (T->getPointerAddressSpace() != AddressSpace::Tracked)
        derived = true;
    }
  } else if (isa<StructType>(T) || isa<ArrayType>(T) || isa<VectorType>(T)) {
    for (Type *ElT : T->subtypes()) {
      auto sub = CountTrackedPointers(ElT);
      count += sub.count;
      all &= sub.all;
      derived |= sub.derived;
    }
    if (isa<ArrayType>(T))
      count *= cast<ArrayType>(T)->getNumElements();
    else if (isa<VectorType>(T)) {
#if LLVM_VERSION_MAJOR >= 12
      count *= cast<VectorType>(T)->getElementCount().getKnownMinValue();
#else
      count *= cast<VectorType>(T)->getNumElements();
#endif
    }
  }
  if (count == 0)
    all = false;
}

#if LLVM_VERSION_MAJOR >= 20
bool collectOffset(GEPOperator *gep, const DataLayout &DL, unsigned BitWidth,
                   SmallMapVector<Value *, APInt, 4> &VariableOffsets,
                   APInt &ConstantOffset)
#else
bool collectOffset(GEPOperator *gep, const DataLayout &DL, unsigned BitWidth,
                   MapVector<Value *, APInt> &VariableOffsets,
                   APInt &ConstantOffset)
#endif
{
#if LLVM_VERSION_MAJOR >= 13
  return gep->collectOffset(DL, BitWidth, VariableOffsets, ConstantOffset);
#else
  assert(BitWidth == DL.getIndexSizeInBits(gep->getPointerAddressSpace()) &&
         "The offset bit width does not match DL specification.");

  auto CollectConstantOffset = [&](APInt Index, uint64_t Size) {
    Index = Index.sextOrTrunc(BitWidth);
    APInt IndexedSize = APInt(BitWidth, Size);
    ConstantOffset += Index * IndexedSize;
  };

  for (gep_type_iterator GTI = gep_type_begin(gep), GTE = gep_type_end(gep);
       GTI != GTE; ++GTI) {
    // Scalable vectors are multiplied by a runtime constant.
    bool ScalableType = isa<ScalableVectorType>(GTI.getIndexedType());

    Value *V = GTI.getOperand();
    StructType *STy = GTI.getStructTypeOrNull();
    // Handle ConstantInt if possible.
    if (auto ConstOffset = dyn_cast<ConstantInt>(V)) {
      if (ConstOffset->isZero())
        continue;
      // If the type is scalable and the constant is not zero (vscale * n * 0 =
      // 0) bailout.
      // TODO: If the runtime value is accessible at any point before DWARF
      // emission, then we could potentially keep a forward reference to it
      // in the debug value to be filled in later.
      if (ScalableType)
        return false;
      // Handle a struct index, which adds its field offset to the pointer.
      if (STy) {
        unsigned ElementIdx = ConstOffset->getZExtValue();
        const StructLayout *SL = DL.getStructLayout(STy);
        // Element offset is in bytes.
        CollectConstantOffset(APInt(BitWidth, SL->getElementOffset(ElementIdx)),
                              1);
        continue;
      }
      CollectConstantOffset(ConstOffset->getValue(),
                            DL.getTypeAllocSize(GTI.getIndexedType()));
      continue;
    }

    if (STy || ScalableType)
      return false;
    APInt IndexedSize =
        APInt(BitWidth, DL.getTypeAllocSize(GTI.getIndexedType()));
    // Insert an initial offset of 0 for V iff none exists already, then
    // increment the offset by IndexedSize.
    if (IndexedSize != 0) {
      VariableOffsets.insert({V, APInt(BitWidth, 0)});
      VariableOffsets[V] += IndexedSize;
    }
  }
  return true;
#endif
}

llvm::CallInst *createIntrinsicCall(llvm::IRBuilderBase &B,
                                    llvm::Intrinsic::ID ID, llvm::Type *RetTy,
                                    llvm::ArrayRef<llvm::Value *> Args,
                                    llvm::Instruction *FMFSource,
                                    const llvm::Twine &Name) {
#if LLVM_VERSION_MAJOR >= 23
  llvm::CallInst *nres = dyn_cast<llvm::CallInst>(
      B.CreateIntrinsic(RetTy, ID, Args, FMFSource, Name));
#elif LLVM_VERSION_MAJOR >= 16
  llvm::CallInst *nres = B.CreateIntrinsic(RetTy, ID, Args, FMFSource, Name);
#else
  SmallVector<Intrinsic::IITDescriptor, 1> Table;
  Intrinsic::getIntrinsicInfoTableEntries(ID, Table);
  ArrayRef<Intrinsic::IITDescriptor> TableRef(Table);

  SmallVector<Type *, 2> ArgTys;
  ArgTys.reserve(Args.size());
  for (auto &I : Args)
    ArgTys.push_back(I->getType());
  FunctionType *FTy = FunctionType::get(RetTy, ArgTys, false);
  SmallVector<Type *, 2> OverloadTys;
  Intrinsic::MatchIntrinsicTypesResult Res =
      matchIntrinsicSignature(FTy, TableRef, OverloadTys);
  (void)Res;
  assert(Res == Intrinsic::MatchIntrinsicTypes_Match && TableRef.empty() &&
         "Wrong types for intrinsic!");
  Function *Fn = Intrinsic::getDeclaration(B.GetInsertPoint()->getModule(), ID,
                                           OverloadTys);
  CallInst *nres = B.CreateCall(Fn, Args, {}, Name);
  if (FMFSource)
    nres->copyFastMathFlags(FMFSource);
#endif
  return nres;
}

/* Bithack to compute 1 ulp as follows:
double ulp(double res) {
  double nres = res;
  (*(uint64_t*)&nres) = 0x1 ^ *(uint64_t*)&nres;
  return abs(nres - res);
}
*/
llvm::Value *get1ULP(llvm::IRBuilder<> &builder, llvm::Value *res) {
  auto ty = res->getType();
  unsigned tsize = builder.GetInsertBlock()
                       ->getParent()
                       ->getParent()
                       ->getDataLayout()
                       .getTypeSizeInBits(ty);

  auto ity = IntegerType::get(ty->getContext(), tsize);

  auto as_int = builder.CreateBitCast(res, ity);
  auto masked = builder.CreateXor(as_int, ConstantInt::get(ity, 1));
  auto neighbor = builder.CreateBitCast(masked, ty);

  auto diff = builder.CreateFSub(res, neighbor);

  auto absres = builder.CreateIntrinsic(Intrinsic::fabs,
                                        ArrayRef<Type *>(diff->getType()),
                                        ArrayRef<Value *>(diff));

  return absres;
}

llvm::Value *EmitNoDerivativeError(const std::string &message,
                                   llvm::Instruction &inst,
                                   GradientUtils *gutils,
                                   llvm::IRBuilder<> &Builder2,
                                   llvm::Value *condition) {
  if (CustomErrorHandler) {
    LLVMBuilderRef BR = startCallbackBuilder(Builder2);
    Value *res = unwrap(CustomErrorHandler(message.c_str(), wrap(&inst),
                                           ErrorType::NoDerivative, gutils,
                                           wrap(condition), BR));
    finishCallbackBuilder(BR, Builder2);
    return res;
  } else if (EnzymeRuntimeError) {
    auto &M = *inst.getParent()->getParent()->getParent();
    FunctionType *FT = FunctionType::get(Type::getInt32Ty(M.getContext()),
                                         {getInt8PtrTy(M.getContext())}, false);
    std::string str;
    raw_string_ostream ss(str);
    ss << message << "\n";
    emit_backtrace(&inst, ss);
    auto msg = getString(M, ss.str());
    ;
    auto PutsF = M.getOrInsertFunction("puts", FT);
    Builder2.CreateCall(PutsF, msg);

    FunctionType *FT2 =
        FunctionType::get(Type::getVoidTy(M.getContext()),
                          {Type::getInt32Ty(M.getContext())}, false);

    auto ExitF = M.getOrInsertFunction("exit", FT2);
    Builder2.CreateCall(ExitF,
                        ConstantInt::get(Type::getInt32Ty(M.getContext()), 1));
    return nullptr;
  } else {
    if (StringRef(message).contains("cannot handle above cast")) {
      gutils->TR.dump();
    }
    EmitFailure("NoDerivative", inst.getDebugLoc(), &inst, message);
    return nullptr;
  }
}

bool EmitNoDerivativeError(const std::string &message, Value *todiff,
                           RequestContext &context) {
  Value *toshow = todiff;
  if (context.req) {
    toshow = context.req;
  }
  if (CustomErrorHandler) {
    LLVMBuilderRef BR =
        context.ip ? startCallbackBuilder(*context.ip) : nullptr;
    CustomErrorHandler(message.c_str(), wrap(toshow), ErrorType::NoDerivative,
                       nullptr, wrap(todiff), BR);
    if (BR)
      finishCallbackBuilder(BR, *context.ip);
    return true;
  } else if (context.ip && EnzymeRuntimeError) {
    auto &M = *context.ip->GetInsertBlock()->getParent()->getParent();
    FunctionType *FT = FunctionType::get(Type::getInt32Ty(M.getContext()),
                                         {getInt8PtrTy(M.getContext())}, false);
    std::string str;
    raw_string_ostream ss(str);
    ss << message << "\n";
    if (auto inst = dyn_cast<Instruction>(todiff))
      emit_backtrace(inst, ss);
    auto msg = getString(M, ss.str());
    auto PutsF = M.getOrInsertFunction("puts", FT);
    context.ip->CreateCall(PutsF, msg);

    FunctionType *FT2 =
        FunctionType::get(Type::getVoidTy(M.getContext()),
                          {Type::getInt32Ty(M.getContext())}, false);

    auto ExitF = M.getOrInsertFunction("exit", FT2);
    context.ip->CreateCall(
        ExitF, ConstantInt::get(Type::getInt32Ty(M.getContext()), 1));
    return true;
  } else if (context.req) {
    EmitFailure("NoDerivative", context.req->getDebugLoc(), context.req,
                message);
    return true;
  } else if (auto arg = dyn_cast<Instruction>(todiff)) {
    auto loc = arg->getDebugLoc();
    EmitFailure("NoDerivative", loc, arg, message);
    return true;
  }
  return false;
}

void EmitNoTypeError(const std::string &message, llvm::Value &val,
                     const llvm::DebugLoc &Loc, GradientUtils *gutils,
                     llvm::IRBuilder<> &Builder2) {
  auto inst = dyn_cast<Instruction>(&val);
  Function *F = inst ? inst->getParent()->getParent() : gutils->oldFunc;
  if (CustomErrorHandler) {
    LLVMBuilderRef BR = startCallbackBuilder(Builder2);
    CustomErrorHandler(message.c_str(), wrap(&val), ErrorType::NoType,
                       gutils->TR.analyzer, nullptr, BR);
    finishCallbackBuilder(BR, Builder2);
  } else if (EnzymeRuntimeError) {
    auto &M = *F->getParent();
    FunctionType *FT = FunctionType::get(Type::getInt32Ty(M.getContext()),
                                         {getInt8PtrTy(M.getContext())}, false);
    std::string str;
    raw_string_ostream ss(str);
    ss << message << "\n";
    if (inst)
      emit_backtrace(inst, ss);
    auto msg = getString(M, ss.str());
    auto PutsF = M.getOrInsertFunction("puts", FT);
    Builder2.CreateCall(PutsF, msg);

    FunctionType *FT2 =
        FunctionType::get(Type::getVoidTy(M.getContext()),
                          {Type::getInt32Ty(M.getContext())}, false);

    auto ExitF = M.getOrInsertFunction("exit", FT2);
    Builder2.CreateCall(ExitF,
                        ConstantInt::get(Type::getInt32Ty(M.getContext()), 1));
  } else {
    // Without a custom handler, append the function and its type analysis.
    // (A custom handler is given the analyzer and the value and can produce
    // these itself, if and as much as it wants.)
    std::string str;
    raw_string_ostream ss(str);
    ss << message << "\n";
    ss << "fn: " << *F << "\n";
    if (gutils)
      gutils->TR.dump(ss);
    EmitFailure("CannotDeduceType", Loc, F, ss.str());
  }
}

void EmitNoTypeError(const std::string &message, llvm::Instruction &inst,
                     GradientUtils *gutils, llvm::IRBuilder<> &Builder2) {
  EmitNoTypeError(message, inst, inst.getDebugLoc(), gutils, Builder2);
}

llvm::Value *EmitNoShadowError(const std::string &message, llvm::Value &val,
                               const llvm::DebugLoc &Loc, GradientUtils *gutils,
                               llvm::IRBuilder<> &Builder2,
                               llvm::StringRef RemarkName) {
  auto *inst = dyn_cast<Instruction>(&val);
  Function *F = inst ? inst->getParent()->getParent() : gutils->oldFunc;
  if (CustomErrorHandler) {
    LLVMBuilderRef BR = startCallbackBuilder(Builder2);
    Value *res = unwrap(CustomErrorHandler(
        message.c_str(), wrap(&val), ErrorType::NoShadow, gutils, nullptr, BR));
    finishCallbackBuilder(BR, Builder2);
    return res;
  } else if (EnzymeRuntimeError) {
    auto &M = *F->getParent();
    FunctionType *FT = FunctionType::get(Type::getInt32Ty(M.getContext()),
                                         {getInt8PtrTy(M.getContext())}, false);
    std::string str;
    raw_string_ostream ss(str);
    ss << message << "\n";
    if (inst)
      emit_backtrace(inst, ss);
    auto msg = getString(M, ss.str());
    auto PutsF = M.getOrInsertFunction("puts", FT);
    Builder2.CreateCall(PutsF, msg);

    FunctionType *FT2 =
        FunctionType::get(Type::getVoidTy(M.getContext()),
                          {Type::getInt32Ty(M.getContext())}, false);

    auto ExitF = M.getOrInsertFunction("exit", FT2);
    Builder2.CreateCall(ExitF,
                        ConstantInt::get(Type::getInt32Ty(M.getContext()), 1));
    return nullptr;
  } else {
    EmitFailure(RemarkName, Loc, F, message);
    return nullptr;
  }
}

llvm::MDNode *sliceTrueType(const llvm::MDNode *md, size_t start,
                            size_t length) {
  // Each (type, offset) entry describes the bytes from its offset up to the
  // next entry's offset.
  size_t end = start + length;
  if (end < start)
    end = SIZE_MAX;
  llvm::SmallVector<llvm::Metadata *, 8> out;
  auto I64 = llvm::Type::getInt64Ty(md->getContext());
  for (size_t i = 0; i < md->getNumOperands(); i += 2) {
    size_t offset =
        llvm::cast<llvm::ConstantInt>(
            llvm::cast<llvm::ConstantAsMetadata>(md->getOperand(i + 1))
                ->getValue())
            ->getZExtValue();
    if (offset >= end)
      break;
    size_t next = SIZE_MAX;
    if (i + 3 < md->getNumOperands())
      next = llvm::cast<llvm::ConstantInt>(
                 llvm::cast<llvm::ConstantAsMetadata>(md->getOperand(i + 3))
                     ->getValue())
                 ->getZExtValue();
    if (next <= start)
      continue;
    size_t newoff = offset <= start ? 0 : offset - start;
    out.push_back(md->getOperand(i));
    out.push_back(
        llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(I64, newoff)));
  }
  if (out.empty())
    return nullptr;
  return llvm::MDNode::get(md->getContext(), out);
}

void dumpModule(llvm::Module *mod) { llvm::errs() << *mod << "\n"; }

void dumpValue(llvm::Value *val) { llvm::errs() << *val << "\n"; }

void dumpBlock(llvm::BasicBlock *blk) { llvm::errs() << *blk << "\n"; }

void dumpType(llvm::Type *ty) { llvm::errs() << *ty << "\n"; }

void dumpTypeResults(TypeResults &TR) { TR.dump(); }

bool isNVLoad(const llvm::Value *V) {
  auto II = dyn_cast<IntrinsicInst>(V);
  if (!II)
    return false;
  switch (II->getIntrinsicID()) {
  case Intrinsic::nvvm_ldu_global_i:
  case Intrinsic::nvvm_ldu_global_p:
  case Intrinsic::nvvm_ldu_global_f:
#if LLVM_VERSION_MAJOR < 20
  case Intrinsic::nvvm_ldg_global_i:
  case Intrinsic::nvvm_ldg_global_p:
  case Intrinsic::nvvm_ldg_global_f:
#endif
    return true;
  default:
    return false;
  }
  return false;
}

bool notCapturedBefore(llvm::Value *V, Instruction *inst,
                       size_t checkLoadCaptures, Instruction *startinst,
                       llvm::TargetLibraryInfo *TLI) {
  if (isa<ConstantPointerNull, UndefValue, PoisonValue>(V))
    return true;
  // The point after which uses count; only needed to bound the search by inst.
  Instruction *VI = startinst;
  if (!VI)
    VI = dyn_cast<Instruction>(V);
  if (VI)
    VI = VI->getNextNode();
  else if (inst)
    VI = &*inst->getParent()->getParent()->getEntryBlock().begin();
  SmallPtrSet<BasicBlock *, 1> regionBetween;
  if (inst) {
    SmallVector<BasicBlock *, 1> todo;
    todo.push_back(VI->getParent());
    while (todo.size()) {
      auto cur = todo.pop_back_val();
      if (regionBetween.count(cur))
        continue;
      regionBetween.insert(cur);
      if (cur == inst->getParent())
        continue;
      for (auto BB : successors(cur))
        todo.push_back(BB);
    }
  }
  SmallVector<std::tuple<Instruction *, size_t, Value *>, 1> todo;
  for (auto U : V->users()) {
    if (auto I = dyn_cast<Instruction>(U)) {
      todo.emplace_back(cast<Instruction>(I), checkLoadCaptures, V);
    }
  }
  std::set<std::tuple<Value *, size_t, Value *>> seen;
  while (todo.size()) {
    auto pair = todo.pop_back_val();
    if (seen.count(pair))
      continue;
    seen.insert(pair);
    auto UI = std::get<0>(pair);
    auto level = std::get<1>(pair);
    auto prev = std::get<2>(pair);
    if (inst) {
      if (!regionBetween.count(UI->getParent()))
        continue;
      if (UI->getParent() == VI->getParent()) {
        if (UI->comesBefore(VI))
          continue;
      }
      if (UI->getParent() == inst->getParent())
        if (inst->comesBefore(UI))
          continue;
    }

    if (isPointerArithmeticInst(UI, /*includephi*/ true,
                                /*includebin*/ true)) {
      for (auto U2 : UI->users()) {
        auto UI2 = cast<Instruction>(U2);
        todo.emplace_back(UI2, level, UI);
      }
      continue;
    }

    if (isa<MemSetInst>(UI))
      continue;

    if (isa<MemTransferInst>(UI)) {
      if (level == 0)
        continue;
      if (UI->getOperand(1) != prev)
        continue;
    }

    if (auto CI = dyn_cast<CallBase>(UI)) {
      // Freeing the memory does not capture it.
      if (TLI && level == 0 && isDeallocationCall(CI, *TLI))
        continue;
#if LLVM_VERSION_MAJOR >= 14
      for (size_t i = 0, size = CI->arg_size(); i < size; i++)
#else
      for (size_t i = 0, size = CI->getNumArgOperands(); i < size; i++)
#endif
      {
        if (prev == CI->getArgOperand(i)) {
          if (isNoCapture(CI, i) && level == 0)
            continue;
          return false;
        }
      }
      // This call does not capture; keep checking the remaining users.
      continue;
    }

    if (isa<CmpInst>(UI)) {
      continue;
    }
    if (isa<LoadInst>(UI)) {
      if (level) {
        for (auto U2 : UI->users()) {
          auto UI2 = cast<Instruction>(U2);
          todo.emplace_back(UI2, level - 1, UI);
        }
      }
      continue;
    }
    // storing into it.
    if (auto SI = dyn_cast<StoreInst>(UI)) {
      if (SI->getValueOperand() != prev) {
        continue;
      }
    }
    return false;
  }
  return true;
}

bool notCaptured(llvm::Value *V, llvm::TargetLibraryInfo *TLI) {
  return notCapturedBefore(V, nullptr, 0, nullptr, TLI);
}

// Compare two pointers whose (single) base objects are lhs and rhs.
// Return true if guaranteed not to alias
// Return false if guaranteed to alias [with possible offset depending on flag].
// Return {} if no information is given.
#if LLVM_VERSION_MAJOR >= 16
static std::optional<bool>
#else
static llvm::Optional<bool>
#endif
areBaseObjectsGuaranteedNoAlias(TargetLibraryInfo &TLI, llvm::AAResults &AA,
                                llvm::DominatorTree &DT, llvm::LoopInfo &LI,
                                llvm::Value *op0, llvm::Value *op1,
                                llvm::Value *lhs, llvm::Value *rhs) {
  if (lhs == rhs) {
    return false;
  }
  if (auto i1 = dyn_cast<Instruction>(op1))
    if (isa<ConstantPointerNull>(op0) &&
        hasMetadata(i1, LLVMContext::MD_nonnull)) {
      return true;
    }
  if (auto i0 = dyn_cast<Instruction>(op0))
    if (isa<ConstantPointerNull>(op1) &&
        hasMetadata(i0, LLVMContext::MD_nonnull)) {
      return true;
    }

  if (!lhs->getType()->isPointerTy() && !rhs->getType()->isPointerTy())
    return {};

  if (lhs->getType()->isPointerTy() && rhs->getType()->isPointerTy()) {
    bool hasNullOrUndef = false;
    for (auto obj : getBaseObjects(lhs, /*offsetAllowed=*/true)) {
      if (isa<ConstantPointerNull, UndefValue>(obj)) {
        hasNullOrUndef = true;
        break;
      }
    }
    if (!hasNullOrUndef) {
      for (auto obj : getBaseObjects(rhs, /*offsetAllowed=*/true)) {
        if (isa<ConstantPointerNull, UndefValue>(obj)) {
          hasNullOrUndef = true;
          break;
        }
      }
    }
    if (!hasNullOrUndef && AA.isNoAlias(MemoryLocation::getBeforeOrAfter(lhs),
                                        MemoryLocation::getBeforeOrAfter(rhs)))
      return true;
  }

  bool noalias_lhs = isNoAlias(lhs);
  bool noalias_rhs = isNoAlias(rhs);

  bool noalias[2] = {noalias_lhs, noalias_rhs};

  for (int i = 0; i < 2; i++) {
    int start_i = i;
    Value *start = (i == 0) ? lhs : rhs;
    int end_i = 1 - i;
    Value *end = (i == 0) ? rhs : lhs;

    if (noalias[start_i]) {
      if (noalias[end_i]) {
        return true;
      }
      if (isa<Argument>(end)) {
        return true;
      }

      if (auto starti = dyn_cast<Instruction>(start)) {
        // If end dominates start, then since start is noalias at its creation,
        // it is definitionally not aliasing end
        if (DT.dominates(end, starti)) {
          return true;
        }
      }

      if (auto endi = dyn_cast<Instruction>(end)) {
        if (isAllocationCall(start, TLI)) {
          if (auto ld = dyn_cast<LoadInst>(endi)) {
            if (getBaseObject(ld->getOperand(0), true) == start)
              continue;
          }
        }
        if (notCapturedBefore(start, endi, 0)) {
          return true;
        }
      }
    }

    if (auto ld = dyn_cast<LoadInst>(start)) {
      auto base = getBaseObject(ld->getOperand(0), /*offsetAllowed*/ true);
      auto end_base = getBaseObject(end, /*offsetAllowed*/ true);
      if (isAllocationCall(base, TLI) || isa<AllocaInst>(base)) {
        auto alloc_call = cast<Instruction>(base);
        // Even if the alloc was written into:
        // if either:
        //    end didn't alias any other value at time of construction
        // AND
        //    end was not captured prior to the load,
        //  it cannot possibly alias.
        //
        //  In this case, end is a fresh (aka non
        //  aliasing) pointer, which means no other pointers in scope could
        //  point to, none of which were captured.
        //
        //  It is not sufficient here to merely prove end dominates alloc_call
        //  and is not captured, since there could be an aliasing pointer to end
        //  which is captured.
        if (end_base != alloc_call && noalias[end_i] &&
            notCapturedBefore(end_base, ld, 0, alloc_call)) {
          return true;
        }

        // However if nothing was written to the alloc prior to the load, we
        // know that there is no way to dataflow end into start, so we now
        // merely must prove there is no way to dataflow start into end.

        bool alloc_written = false;
        allInstructionsBetween(LI, alloc_call, ld, [&](Instruction *I) -> bool {
          if (!I->mayWriteToMemory())
            return /*earlyBreak*/ false;

          if (writesToMemoryReadBy(nullptr, AA, TLI,
                                   /*maybeReader*/ ld,
                                   /*maybeWriter*/ I)) {
            alloc_written = true;
            return /*earlyBreak*/ true;
          }
          return /*earlyBreak*/ false;
        });

        if (!alloc_written && end_base != alloc_call) {
          // If end is marked noalias at the time of construction it
          // definitionally cannot alias another potential load out of alloc. If
          // the base of end occurs prior to alloc_call (and is distinct from
          // alloc_call), there is no way for alloc_call to dataflow into end.
          if (noalias[end_i] || DT.dominates(end_base, alloc_call)) {
            return true;
          }

          // If the allocation was not written into prior to ld, any pointer
          // value loaded from it must have been created by one of the loads
          // reading from alloc_call. If every load out of alloc_call is
          // distinct from end, and was neither captured before end nor created
          // after end, alloc_call's loaded values cannot dataflow into end.
          SmallVector<Value *, 8> worklist;
          SmallPtrSet<Value *, 8> visited;
          SmallVector<LoadInst *, 8> alloc_loads;

          worklist.push_back(alloc_call);
          visited.insert(alloc_call);

          while (!worklist.empty()) {
            Value *V = worklist.pop_back_val();
            for (User *U : V->users()) {
              if (!visited.insert(U).second)
                continue;
              if (isPointerArithmeticInst(U, /*includephi*/ true,
                                          /*includebin*/ true)) {
                worklist.push_back(U);
              } else if (auto LI = dyn_cast<LoadInst>(U)) {
                alloc_loads.push_back(LI);
              }
            }
          }

          bool all_loads_no_alias = true;
          for (LoadInst *alloc_load : alloc_loads) {
            if (alloc_load == end) {
              all_loads_no_alias = false;
              break;
            }
            if (auto end_inst = dyn_cast<Instruction>(end)) {
              if (DT.dominates(end_inst, alloc_load)) {
                continue;
              }
            }
            if (!notCapturedBefore(alloc_load, dyn_cast<Instruction>(end), 0)) {
              all_loads_no_alias = false;
              break;
            }
          }

          if (all_loads_no_alias) {
            return true;
          }
        }
      }
    }
  }

  return {};
}

// Return true if guaranteed not to alias
// Return false if guaranteed to alias [with possible offset depending on flag].
// Return {} if no information is given.
#if LLVM_VERSION_MAJOR >= 16
std::optional<bool>
#else
llvm::Optional<bool>
#endif
arePointersGuaranteedNoAlias(TargetLibraryInfo &TLI, llvm::AAResults &AA,
                             llvm::DominatorTree &DT, llvm::LoopInfo &LI,
                             llvm::Value *op0, llvm::Value *op1,
                             bool offsetAllowed) {
  // Look through phis and selects: a pointer such as `xp = phi [x2, &s[i]]`
  // may be based on any of several objects, and the per-object reasoning
  // below (noalias, not captured, ...) is only valid for a single, known base.
  auto lhsObjs = getBaseObjects(op0, offsetAllowed);
  auto rhsObjs = getBaseObjects(op1, offsetAllowed);

  if (lhsObjs.empty() || rhsObjs.empty())
    return {};

  if (lhsObjs.size() == 1 && rhsObjs.size() == 1)
    return areBaseObjectsGuaranteedNoAlias(TLI, AA, DT, LI, op0, op1,
                                           lhsObjs[0], rhsObjs[0]);

  // With several candidate bases, the pointers are guaranteed not to alias
  // only if every pair of candidates is. A shared candidate means they may
  // alias (but, unlike the single-base case, not that they must).
  for (auto lhs : lhsObjs) {
    for (auto rhs : rhsObjs) {
      if (lhs == rhs)
        return {};
      auto res =
          areBaseObjectsGuaranteedNoAlias(TLI, AA, DT, LI, lhs, rhs, lhs, rhs);
      if (!res || !*res)
        return {};
    }
  }
  return true;
}

static Value *constantInBoundsGEPHelper(llvm::IRBuilder<> &B, llvm::Type *type,
                                        llvm::Value *value,
                                        ArrayRef<unsigned> path) {
  SmallVector<Value *, 2> vals;
  vals.push_back(ConstantInt::get(B.getInt64Ty(), 0));
  for (auto v : path) {
    vals.push_back(ConstantInt::get(B.getInt32Ty(), v));
  }
  return B.CreateInBoundsGEP(type, value, vals);
}

llvm::Value *moveSRetToFromRoots(llvm::IRBuilder<> &B, llvm::Type *jltype,
                                 llvm::Value *sret, llvm::Type *root_ty,
                                 llvm::Value *rootRet, size_t rootOffset,
                                 SRetRootMovement direction) {
  std::deque<std::pair<llvm::Type *, std::vector<unsigned>>> todo = {
      {jltype, {}}};
  SmallVector<Value *> extracted;
  Value *val = sret;
  auto rootOffset0 = rootOffset;
  while (!todo.empty()) {
    auto cur = std::move(todo[0]);
    todo.pop_front();
    auto path = std::move(cur.second);
    auto ty = cur.first;

    if (auto PT = dyn_cast<PointerType>(ty)) {
      if (!isSpecialPtr(PT))
        continue;

      Value *loc = nullptr;
      switch (direction) {
      case SRetRootMovement::SRetPointerToRootPointer:
      case SRetRootMovement::SRetValueToRootPointer:
      case SRetRootMovement::RootPointerToSRetPointer:
      case SRetRootMovement::RootPointerToSRetValue:
        loc = constantInBoundsGEPHelper(B, root_ty, rootRet, rootOffset);
        break;
      default:
        llvm_unreachable("Unhandled");
      }
      switch (direction) {
      case SRetRootMovement::SRetPointerToRootPointer: {
        Value *outloc = constantInBoundsGEPHelper(B, jltype, sret, path);
        outloc = B.CreateLoad(ty, outloc);
        B.CreateStore(outloc, loc);
        break;
      }
      case SRetRootMovement::SRetValueToRootPointer: {
        Value *outloc = GradientUtils::extractMeta(B, sret, path);
        outloc = B.CreatePointerCast(
            outloc,
            getPointerType(StructType::get(outloc->getContext(), {}), Tracked));
        B.CreateStore(outloc, loc);
        break;
      }
      case SRetRootMovement::RootPointerToSRetValue: {
        loc = B.CreateLoad(ty, loc);
        val = B.CreateInsertValue(val, loc, path);
        break;
      }
      case SRetRootMovement::NullifySRetValue: {
        loc = getUndefinedValueForType(
            *B.GetInsertBlock()->getParent()->getParent(), ty, false);
        val = B.CreateInsertValue(val, loc, path);
        break;
      }
      case SRetRootMovement::RootPointerToSRetPointer: {
        Value *outloc = constantInBoundsGEPHelper(B, jltype, sret, path);
        loc = B.CreateLoad(ty, loc);
        extracted.push_back(loc);
        B.CreateStore(loc, outloc);
        break;
      }
      default:
        llvm_unreachable("Unhandled");
        break;
      }

      rootOffset += 1;
      continue;
    }

    if (auto AT = dyn_cast<ArrayType>(ty)) {
      for (size_t i = 0, E = AT->getNumElements(); i < E; i++) {
        std::vector<unsigned> path2(path);
        path2.push_back(E - 1 - i);
        todo.emplace_front(AT->getElementType(), path2);
      }
      continue;
    }

    if (auto VT = dyn_cast<VectorType>(ty)) {
      for (size_t i = 0, E = VT->getElementCount().getKnownMinValue(); i < E;
           i++) {
        std::vector<unsigned> path2(path);
        path2.push_back(E - 1 - i);
        todo.emplace_front(VT->getElementType(), path2);
      }
      continue;
    }

    if (auto ST = dyn_cast<StructType>(ty)) {
      for (size_t i = 0, E = ST->getNumElements(); i < E; i++) {
        std::vector<unsigned> path2(path);
        path2.push_back(E - 1 - i);
        todo.emplace_front(ST->getTypeAtIndex(E - 1 - i), path2);
      }
      continue;
    }
  }

  if (direction == SRetRootMovement::RootPointerToSRetPointer) {
    auto obj = getBaseObject(sret);
    auto PT = cast<PointerType>(obj->getType());
    assert(PT->getAddressSpace() == 0 || PT->getAddressSpace() == 10);
    if (PT->getAddressSpace() == 10 && extracted.size()) {
      extracted.insert(extracted.begin(), obj);
      auto JLT = getPointerType(StructType::get(PT->getContext(), {}), 10);
      auto FT =
          FunctionType::get(Type::getVoidTy(PT->getContext()), {JLT}, true);
      auto wb = getJuliaObjectWriteBarrier(
          *B.GetInsertBlock()->getParent()->getParent(), FT);
      assert(obj->getType() == JLT);
      B.CreateCall(wb, extracted);
    }
  }

  CountTrackedPointers tracked(jltype);
  assert(rootOffset - rootOffset0 == tracked.count);

  return val;
}

void copyNonJLValueInto(llvm::IRBuilder<> &B, llvm::Type *curType,
                        llvm::Type *dstType, llvm::Value *dst,
                        llvm::ArrayRef<unsigned> dstPrefix0,
                        llvm::Type *srcType, llvm::Value *src,
                        llvm::ArrayRef<unsigned> srcPrefix0, bool shouldZero) {
  std::deque<
      std::tuple<llvm::Type *, std::vector<unsigned>, std::vector<unsigned>>>
      todo = {{curType,
               std::vector<unsigned>(dstPrefix0.begin(), dstPrefix0.end()),
               std::vector<unsigned>(srcPrefix0.begin(), srcPrefix0.end())}};

  auto &M = *B.GetInsertBlock()->getParent()->getParent();

  size_t numRootsSeen = 0;

  while (!todo.empty()) {
    auto cur = std::move(todo[0]);
    auto &&[ty, dstPrefix, srcPrefix] = cur;
    todo.pop_front();

    if (auto PT = dyn_cast<PointerType>(ty)) {
      if (PT->getAddressSpace() == 10) {
        numRootsSeen++;
        if (shouldZero) {
          Value *out = dst;
          if (dstPrefix.size() > 0)
            out = constantInBoundsGEPHelper(B, dstType, out, dstPrefix);
          B.CreateStore(getUndefinedValueForType(M, ty), out);
        }
      }
      // We don't actually need pointers either here
      continue;
    }

    if (auto AT = dyn_cast<ArrayType>(ty)) {
      for (size_t i = 0, E = AT->getNumElements(); i < E; i++) {
        std::vector<unsigned> nextDst(dstPrefix);
        std::vector<unsigned> nextSrc(srcPrefix);
        nextDst.push_back(E - 1 - i);
        nextSrc.push_back(E - 1 - i);
        todo.emplace_front(AT->getElementType(), std::move(nextDst),
                           std::move(nextSrc));
      }
      continue;
    }

    if (auto ST = dyn_cast<StructType>(ty)) {
      for (size_t i = 0, E = ST->getNumElements(); i < E; i++) {
        std::vector<unsigned> nextDst(dstPrefix);
        std::vector<unsigned> nextSrc(srcPrefix);
        nextDst.push_back(E - 1 - i);
        nextSrc.push_back(E - 1 - i);
        todo.emplace_front(ST->getElementType(E - 1 - i), std::move(nextDst),
                           std::move(nextSrc));
      }
      continue;
    }

    Value *out = dst;
    if (dstPrefix.size() > 0)
      out = constantInBoundsGEPHelper(B, dstType, out, dstPrefix);

    Value *in = src;
    if (srcPrefix.size() > 0)
      in = constantInBoundsGEPHelper(B, srcType, in, srcPrefix);

    auto ld = B.CreateLoad(ty, in);
    B.CreateStore(ld, out);
  }

  CountTrackedPointers tracked(curType);
  assert(numRootsSeen == tracked.count);
  (void)tracked;
  (void)numRootsSeen;
}

llvm::SmallVector<llvm::Value *, 1> getJuliaObjects(llvm::Value *v,
                                                    llvm::IRBuilder<> &B) {
  std::deque<Value *> todo = {v};
  SmallVector<Value *, 1> done;
  while (todo.size()) {
    auto cur = todo.front();
    todo.pop_front();
    auto T = cur->getType();
    if (!anyJuliaObjects(T)) {
      continue;
    }
    if (isSpecialPtr(T)) {
      done.push_back(cur);
      continue;
    }
    if (auto ST = dyn_cast<StructType>(T)) {
      for (size_t i = 0, E = ST->getNumElements(); i < E; i++) {
        auto T2 = ST->getElementType(E - 1 - i);
        if (anyJuliaObjects(T2)) {
          auto V2 = B.CreateExtractValue(cur, E - 1 - i);
          todo.push_front(V2);
        }
      }
      continue;
    }
    if (auto AT = dyn_cast<ArrayType>(T)) {
      for (size_t i = 0, E = AT->getNumElements(); i < E; i++) {
        todo.push_front(B.CreateExtractValue(cur, E - 1 - i));
      }
      continue;
    }
    if (auto VT = dyn_cast<VectorType>(T)) {
      assert(!VT->getElementCount().isScalable());
      size_t numElems = VT->getElementCount().getKnownMinValue();
      for (size_t i = 0; i < numElems; i++) {
        todo.push_front(B.CreateExtractElement(cur, numElems - 1 - i));
      }
      continue;
    }
    llvm_unreachable("unknown source of julia type");
  }
  return done;
}

bool isNoEscapingAllocation(const llvm::Function *F) {
  if (F->hasFnAttribute("enzyme_no_escaping_allocation"))
    return true;
  if (F->getName() == "llvm.enzyme.lifetime_start" ||
      F->getName() == "llvm.enzyme.lifetime_end" ||
      isRustPrintFunction(F->getName())) {
    return true;
  }
  using namespace llvm;
  switch (F->getIntrinsicID()) {
  case Intrinsic::memset:
  case Intrinsic::memcpy:
  case Intrinsic::memmove:
#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::experimental_noalias_scope_decl:
#endif
  case Intrinsic::objectsize:
  case Intrinsic::floor:
  case Intrinsic::ceil:
  case Intrinsic::trunc:
  case Intrinsic::rint:
  case Intrinsic::lrint:
  case Intrinsic::llrint:
  case Intrinsic::nearbyint:
  case Intrinsic::round:
  case Intrinsic::roundeven:
  case Intrinsic::lround:
  case Intrinsic::llround:
#if LLVM_VERSION_MAJOR <= 20
  case Intrinsic::nvvm_barrier0:
#else
  case Intrinsic::nvvm_barrier_cta_sync_aligned_all:
  case Intrinsic::nvvm_barrier_cta_sync_aligned_count:
#endif
#if LLVM_VERSION_MAJOR < 22 || defined(ENZYME_LLVM22_PRERELEASE)
  case Intrinsic::nvvm_barrier0_popc:
  case Intrinsic::nvvm_barrier0_and:
  case Intrinsic::nvvm_barrier0_or:
#else
  case Intrinsic::nvvm_barrier_cta_red_and_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_and_aligned_count:
  case Intrinsic::nvvm_barrier_cta_red_or_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_or_aligned_count:
  case Intrinsic::nvvm_barrier_cta_red_popc_aligned_all:
  case Intrinsic::nvvm_barrier_cta_red_popc_aligned_count:
#endif
  case Intrinsic::nvvm_membar_cta:
  case Intrinsic::nvvm_membar_gl:
  case Intrinsic::nvvm_membar_sys:
  case Intrinsic::amdgcn_s_barrier:
  case Intrinsic::assume:
  case Intrinsic::lifetime_start:
  case Intrinsic::lifetime_end:
#if LLVM_VERSION_MAJOR <= 16
  case Intrinsic::dbg_addr:
#endif

  case Intrinsic::dbg_declare:
  case Intrinsic::dbg_value:
  case Intrinsic::dbg_label:
#if LLVM_VERSION_MAJOR >= 20
  case Intrinsic::fake_use:
#endif
  case Intrinsic::invariant_start:
  case Intrinsic::invariant_end:
  case Intrinsic::var_annotation:
  case Intrinsic::ptr_annotation:
  case Intrinsic::annotation:
  case Intrinsic::codeview_annotation:
  case Intrinsic::expect:
  case Intrinsic::type_test:
  case Intrinsic::donothing:
  case Intrinsic::prefetch:
  case Intrinsic::trap:
  case Intrinsic::is_constant:
#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::smax:
  case Intrinsic::smin:
  case Intrinsic::umax:
  case Intrinsic::umin:
#endif
  case Intrinsic::ctlz:
  case Intrinsic::cttz:
  case Intrinsic::sadd_with_overflow:
  case Intrinsic::uadd_with_overflow:
  case Intrinsic::ssub_with_overflow:
  case Intrinsic::usub_with_overflow:
  case Intrinsic::smul_with_overflow:
  case Intrinsic::umul_with_overflow:
#if LLVM_VERSION_MAJOR >= 12
  case Intrinsic::abs:
#endif
  case Intrinsic::sqrt:
  case Intrinsic::exp:
  case Intrinsic::cos:
  case Intrinsic::sin:
#if LLVM_VERSION_MAJOR >= 19
  case Intrinsic::tanh:
  case Intrinsic::cosh:
  case Intrinsic::sinh:
#endif
  case Intrinsic::copysign:
  case Intrinsic::fabs:
    return true;
  default:
    break;
  }
  return false;
}
