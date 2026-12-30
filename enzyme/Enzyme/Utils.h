//===- Utils.h - Declaration of miscellaneous utilities -------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// If using this code in an academic setting, please cite the following:
// @misc{enzymeGithub,
//  author = {William S. Moses and Valentin Churavy},
//  title = {Enzyme: High Performance Automatic Differentiation of LLVM},
//  year = {2020},
//  howpublished = {\url{https://github.com/wsmoses/Enzyme}},
//  note = {commit xxxxxxx}
// }
//
//===----------------------------------------------------------------------===//
//
// This file declares miscellaneous utilities that are used as part of the
// AD process.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_UTILS_H
#define ENZYME_UTILS_H

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Type.h"

#include "llvm/IR/Function.h"
#include "llvm/IR/IntrinsicInst.h"

#include "llvm/IR/ValueMap.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/Support/CommandLine.h"

#include "llvm/IR/Instructions.h"

// LLVM 24 split BranchInst into CondBrInst and UncondBrInst. These helpers
// ask the questions Enzyme asks of a branch in one spelling for every
// supported LLVM; successors need no helper, Instruction::getSuccessor and
// getNumSuccessors say them generically on both sides of the split.
static inline bool isAnyBranch(const llvm::Value *V) {
#if LLVM_VERSION_MAJOR >= 24
  return llvm::isa<llvm::CondBrInst, llvm::UncondBrInst>(V);
#else
  return llvm::isa<llvm::BranchInst>(V);
#endif
}

static inline bool isConditionalBranch(const llvm::Value *V) {
#if LLVM_VERSION_MAJOR >= 24
  return llvm::isa<llvm::CondBrInst>(V);
#else
  if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(V))
    return BI->isConditional();
  return false;
#endif
}

static inline bool isUnconditionalBranch(const llvm::Value *V) {
#if LLVM_VERSION_MAJOR >= 24
  return llvm::isa<llvm::UncondBrInst>(V);
#else
  if (auto *BI = llvm::dyn_cast<llvm::BranchInst>(V))
    return BI->isUnconditional();
  return false;
#endif
}

// LLVM 23 persists every function's GUID as `!guid` metadata and
// CloneFunctionInto copies it, so a derivative clone would share its primal's
// GUID. LTO keys per-function state by GUID and then mishandles the pair; a
// definition that is reachable only through the clone (e.g. a registered
// custom rule) is dropped to a declaration and the link fails. Give a fresh
// clone a GUID derived from its own name. No-op before LLVM 23.
static inline void resetClonedGUID(llvm::Function *F) {
#if LLVM_VERSION_MAJOR >= 23
  F->reassignGUID();
#else
  (void)F;
#endif
}

/// Undo on a clone what PreserveNVVM's begin pass did to the function it was
/// cloned from: restore its inlining attributes and drop the prev_* attributes,
/// so that the end pass does not give the clone the original's linkage.
static inline void dropPreservedLinkage(llvm::Function *F) {
  if (!F->hasFnAttribute("prev_fixup"))
    return;
  F->removeFnAttr("prev_fixup");
  if (F->hasFnAttribute("prev_always_inline")) {
    F->addFnAttr(llvm::Attribute::AlwaysInline);
    F->removeFnAttr("prev_always_inline");
  }
  if (F->hasFnAttribute("prev_no_inline"))
    F->removeFnAttr("prev_no_inline");
  else
    F->removeFnAttr(llvm::Attribute::NoInline);
  F->removeFnAttr("prev_linkage");
  F->removeFnAttr("prev_compiler_used");
}

/// The condition of a branch isConditionalBranch says yes to.
static inline llvm::Value *getBranchCondition(llvm::Value *V) {
#if LLVM_VERSION_MAJOR >= 24
  return llvm::cast<llvm::CondBrInst>(V)->getCondition();
#else
  return llvm::cast<llvm::BranchInst>(V)->getCondition();
#endif
}

static inline void setBranchCondition(llvm::Value *V, llvm::Value *Cond) {
#if LLVM_VERSION_MAJOR >= 24
  llvm::cast<llvm::CondBrInst>(V)->setCondition(Cond);
#else
  llvm::cast<llvm::BranchInst>(V)->setCondition(Cond);
#endif
}

#if LLVM_VERSION_MAJOR >= 24
static inline llvm::Instruction *
createUnconditionalBranch(llvm::BasicBlock *Target,
                          llvm::InsertPosition InsertBefore) {
  return llvm::UncondBrInst::Create(Target, InsertBefore);
}
#else
// llvm::InsertPosition arrives later than some supported majors; accept
// whatever this LLVM's BranchInst::Create does.
template <typename PosT>
static inline llvm::Instruction *
createUnconditionalBranch(llvm::BasicBlock *Target, PosT InsertBefore) {
  return llvm::BranchInst::Create(Target, InsertBefore);
}
#endif

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringMap.h"

#include "llvm/IR/Dominators.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/IntrinsicsNVPTX.h"

#include <map>
#include <set>

#if LLVM_VERSION_MAJOR >= 16
#include <optional>
#endif

#if LLVM_VERSION_MAJOR >= 23
#define amd_target amdgpu
#else
#define amd_target amdgcn
#endif

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/TargetParser/Triple.h"
#else
#include "llvm/ADT/Triple.h"
#endif

#include "llvm/Support/AMDGPUMetadata.h"

// Returns true if the given target triple is a GPU kernel architecture
// (NVPTX, AMDGPU, or Apple Metal AIR).
static inline bool isGPUArch(const llvm::Triple &TT) {
  auto Arch = TT.getArch();
  return Arch == llvm::Triple::nvptx || Arch == llvm::Triple::nvptx64 ||
         Arch == llvm::Triple::amd_target || TT.getArchName() == "air64";
}

// Returns the address space used for GPU shared/threadgroup memory.
static inline unsigned getGPUSharedAddrSpace(const llvm::Triple &TT) {
  return TT.getArch() == llvm::Triple::amd_target
             ? (unsigned)llvm::AMDGPU::HSAMD::AddressSpaceQualifier::Local
             : 3;
}

#include "llvm/IR/DiagnosticInfo.h"

#include "llvm/Analysis/OptimizationRemarkEmitter.h"

#include "TypeAnalysis/ConcreteType.h"

class TypeResults;

namespace llvm {
class ScalarEvolution;
class SCEV;
class SCEVAddRecExpr;
} // namespace llvm

enum class ErrorType {
  NoDerivative = 0,
  NoShadow = 1,
  IllegalTypeAnalysis = 2,
  NoType = 3,
  IllegalFirstPointer = 4,
  InternalError = 5,
  TypeDepthExceeded = 6,
  MixedActivityError = 7,
  IllegalReplaceFicticiousPHIs = 8,
  GetIndexError = 9,
  NoTruncate = 10,
  GCRewrite = 11,
  NaNError = 12,
  ShowInternalError = 12,
  NoAccumulate = 13,
};

extern "C" {
/// Print additional debug info relevant to performance
extern llvm::cl::opt<bool> EnzymePrintPerf;
extern llvm::cl::opt<bool> EnzymeNonPower2Cache;
extern llvm::cl::opt<int> EnzymeMaxTapeFields;
extern llvm::cl::opt<bool> EnzymeBlasCopy;
extern llvm::cl::opt<bool> EnzymeLapackCopy;
extern llvm::cl::opt<bool> EnzymeJuliaAddrLoad;
extern llvm::cl::opt<bool> EnzymeRuntimeError;
extern LLVMValueRef (*CustomErrorHandler)(const char *, LLVMValueRef, ErrorType,
                                          const void *, LLVMValueRef,
                                          LLVMBuilderRef);
}

/// Hand the builder @p B to a C API callback. LLVM 24 made LLVMBuilderRef a
/// builder the C API owns (llvm/llvm-project#234620) and removed
/// wrap(IRBuilder<> *), so this creates a C API builder positioned where @p B
/// is. Pass the result to finishCallbackBuilder once the callback returned: it
/// moves @p B to where the callback left the C API builder and frees it.
/// Before LLVM 24 both are a plain wrap of @p B.
LLVMBuilderRef startCallbackBuilder(llvm::IRBuilder<> &B);
void finishCallbackBuilder(LLVMBuilderRef Ref, llvm::IRBuilder<> &B);

llvm::SmallVector<llvm::Instruction *, 2> PostCacheStore(llvm::StoreInst *SI,
                                                         llvm::IRBuilder<> &B);

llvm::Value *CreateAllocation(llvm::IRBuilder<> &B, llvm::Type *T,
                              llvm::Value *Count, const llvm::Twine &Name = "",
                              llvm::CallInst **caller = nullptr,
                              llvm::Instruction **ZeroMem = nullptr,
                              bool isDefault = false);
llvm::CallInst *CreateDealloc(llvm::IRBuilder<> &B, llvm::Value *ToFree);
void ZeroMemory(llvm::IRBuilder<> &Builder, llvm::Type *T, llvm::Value *obj,
                bool isTape);

llvm::Value *CreateReAllocation(llvm::IRBuilder<> &B, llvm::Value *prev,
                                llvm::Type *T, llvm::Value *OuterCount,
                                llvm::Value *InnerCount,
                                const llvm::Twine &Name = "",
                                llvm::CallInst **caller = nullptr,
                                bool ZeroMem = false);

llvm::PointerType *getDefaultAnonymousTapeType(llvm::LLVMContext &C);

/// Whether a tape of type \p T has more scalar fields than
/// -enzyme-max-tape-fields allows to be returned by value. Such a tape is kept
/// in heap memory and passed around by pointer, since code generation cannot
/// lower aggregates with very many fields. Disabled by default.
bool isLargeTapeType(llvm::Type *T);

/// Cap the alignment of a load or store to heap-allocated tape memory (from
/// CreateAllocation) to at most 8 bytes, matching
/// CacheUtility::getCacheAlignment.
static inline llvm::Align getHeapTapeAlignment(llvm::Align ABIAlign) {
  return std::min(ABIAlign, llvm::Align(8));
}

class GradientUtils;
extern llvm::StringMap<std::function<llvm::Value *(
    llvm::IRBuilder<> &, llvm::CallInst *, llvm::ArrayRef<llvm::Value *>,
    GradientUtils *)>>
    shadowHandlers;

static inline bool EmitWarningEnabled(const llvm::LLVMContext &Ctx) {
  return EnzymePrintPerf ||
         Ctx.getDiagHandlerPtr()->isPassedOptRemarkEnabled("enzyme");
}

template <typename... Args>
void EmitWarning(llvm::StringRef RemarkName,
                 const llvm::DiagnosticLocation &Loc,
                 const llvm::BasicBlock *BB, const Args &...args) {

  llvm::LLVMContext &Ctx = BB->getContext();
  if (Ctx.getDiagHandlerPtr()->isPassedOptRemarkEnabled("enzyme")) {
    std::string str;
    llvm::raw_string_ostream ss(str);
    (ss << ... << args);
    auto R = llvm::OptimizationRemark("enzyme", RemarkName, Loc, BB)
             << ss.str();
    Ctx.diagnose(R);
  }

  if (EnzymePrintPerf)
    (llvm::errs() << ... << args) << "\n";
}

template <typename... Args>
void EmitWarning(llvm::StringRef RemarkName, const llvm::Instruction &I,
                 const Args &...args) {
  EmitWarning(RemarkName, I.getDebugLoc(), I.getParent(), args...);
}

class EnzymeWarning final : public llvm::DiagnosticInfoUnsupported {
public:
  EnzymeWarning(const llvm::Twine &Msg, const llvm::DiagnosticLocation &Loc,
                const llvm::Instruction *CodeRegion);
  EnzymeWarning(const llvm::Twine &Msg, const llvm::DiagnosticLocation &Loc,
                const llvm::Function *CodeRegion);
};

void diagnoseEnzymeUnsupported(
    llvm::LLVMContext &Context,
    const llvm::DiagnosticInfoUnsupported &Diagnostic);

/// Emit a diagnostic which is always shown, unlike EmitWarning which requires
/// the user to opt in with -Rpass=enzyme. Use this for messages which describe
/// a potential correctness problem (e.g. mismatched activity) as opposed to a
/// performance note.
template <typename... Args>
void EmitWarningAlways(llvm::StringRef RemarkName,
                       const llvm::DiagnosticLocation &Loc,
                       const llvm::Function &F, const Args &...args) {
  // DiagnosticInfoUnsupported does not copy its message, so keep the backing
  // storage alive until diagnoseEnzymeUnsupported() returns.
  std::string str = "Enzyme: ";
  llvm::raw_string_ostream ss(str);
  (ss << ... << args);
  diagnoseEnzymeUnsupported(F.getContext(), EnzymeWarning(str, Loc, &F));
}

template <typename... Args>
void EmitWarningAlways(llvm::StringRef RemarkName, const llvm::Instruction &I,
                       const Args &...args) {
  EmitWarningAlways(RemarkName, I.getDebugLoc(), *I.getParent()->getParent(),
                    args...);
}

template <typename... Args>
void EmitWarningAlways(llvm::StringRef RemarkName, const llvm::Function &F,
                       const Args &...args) {
  EmitWarningAlways(RemarkName, F.getSubprogram(), F, args...);
}

/// Remedy appended to mismatched-activity warnings, which are emitted when a
/// value Enzyme proved inactive is used where an active value may be required.
static constexpr const char *MixedActivityHint =
    ". If this value may be active at runtime, enable runtime activity "
    "analysis (pass \"enzyme_runtime_activity\" to __enzyme_autodiff); "
    "otherwise its derivative will be assumed zero.";

template <typename... Args>
void EmitWarning(llvm::StringRef RemarkName, const llvm::Function &F,
                 const Args &...args) {
  llvm::LLVMContext &Ctx = F.getContext();
  if (Ctx.getDiagHandlerPtr()->isPassedOptRemarkEnabled("enzyme")) {
    std::string str;
    llvm::raw_string_ostream ss(str);
    (ss << ... << args);
    auto R = llvm::OptimizationRemark("enzyme", RemarkName, &F) << ss.str();
    Ctx.diagnose(R);
  }
  if (EnzymePrintPerf)
    (llvm::errs() << ... << args) << "\n";
}

class EnzymeFailure final : public llvm::DiagnosticInfoUnsupported {
public:
  EnzymeFailure(const llvm::Twine &Msg, const llvm::DiagnosticLocation &Loc,
                const llvm::Instruction *CodeRegion);
  EnzymeFailure(const llvm::Twine &Msg, const llvm::DiagnosticLocation &Loc,
                const llvm::Function *CodeRegion);
};

// Forward declaration needed for EmitFailure template
llvm::Function *getFirstFunctionDefinition(llvm::Module &M);

template <typename... Args>
void EmitFailure(llvm::StringRef RemarkName,
                 const llvm::DiagnosticLocation &Loc,
                 const llvm::Instruction *CodeRegion, Args &...args) {
  std::string Message = "Enzyme: ";
  llvm::raw_string_ostream Stream(Message);
  (Stream << ... << args);
  diagnoseEnzymeUnsupported(CodeRegion->getContext(),
                            EnzymeFailure(Message, Loc, CodeRegion));
}

template <typename... Args>
void EmitFailure(llvm::StringRef RemarkName,
                 const llvm::DiagnosticLocation &Loc,
                 const llvm::Function *CodeRegion, Args &...args) {
  std::string Message = "Enzyme: ";
  llvm::raw_string_ostream Stream(Message);
  (Stream << ... << args);
  diagnoseEnzymeUnsupported(CodeRegion->getContext(),
                            EnzymeFailure(Message, Loc, CodeRegion));
}

template <typename... Args>
void EmitFailure(llvm::StringRef RemarkName, llvm::Module &M, Args &...args) {
  // Use the first function definition in the module as context for the
  // diagnostic
  if (llvm::Function *FirstFunc = getFirstFunctionDefinition(M)) {
    EmitFailure(RemarkName, FirstFunc->getSubprogram(), FirstFunc, args...);
  } else {
    // Fallback if no functions in module
    std::string *str = new std::string();
    llvm::raw_string_ostream ss(*str);
    (ss << ... << args);
    llvm::report_fatal_error(llvm::StringRef(*str));
  }
}

static inline llvm::Function *isCalledFunction(llvm::Value *val) {
  if (llvm::CallInst *CI = llvm::dyn_cast<llvm::CallInst>(val)) {
    return CI->getCalledFunction();
  }
  return nullptr;
}

class GradientUtils;
struct RequestContext;
llvm::Value *EmitNoDerivativeError(const std::string &message,
                                   llvm::Instruction &inst,
                                   GradientUtils *gutils, llvm::IRBuilder<> &B,
                                   llvm::Value *condition = nullptr);
bool EmitNoDerivativeError(const std::string &message, llvm::Value *todiff,
                           RequestContext &ctx);

/// Report that a type needed to differentiate could not be deduced. val is
/// the value whose type is unknown, which need not be an instruction (e.g. an
/// argument), and Loc is where to report the error, in the function of val if
/// it is an instruction and the one gutils is differentiating otherwise.
void EmitNoTypeError(const std::string &, llvm::Value &val,
                     const llvm::DebugLoc &Loc, GradientUtils *gutils,
                     llvm::IRBuilder<> &B);

/// As above, reported at the location of inst.
void EmitNoTypeError(const std::string &, llvm::Instruction &inst,
                     GradientUtils *gutils, llvm::IRBuilder<> &B);

/// Report that a shadow value could not be found for val. val need not be an
/// instruction (e.g. it may be an argument, global variable, or constant), and
/// Loc is where to report the error, in the function of val if it is an
/// instruction and the one gutils is differentiating otherwise. Returns the
/// shadow value supplied by a custom error handler, or nullptr if none was
/// supplied.
llvm::Value *EmitNoShadowError(const std::string &message, llvm::Value &val,
                               const llvm::DebugLoc &Loc, GradientUtils *gutils,
                               llvm::IRBuilder<> &B,
                               llvm::StringRef RemarkName = "NoShadow");

/// Get LLVM fast math flags
llvm::FastMathFlags getFast();

/// Pick the maximum value
template <typename T> static inline T max(T a, T b) {
  if (a > b)
    return a;
  return b;
}
/// Pick the maximum value
template <typename T> static inline T min(T a, T b) {
  if (a < b)
    return a;
  return b;
}

/// Output a set as a string
template <typename T>
static inline std::string to_string(const std::set<T> &us) {
  std::string s = "{";
  for (const auto &y : us)
    s += std::to_string(y) + ",";
  return s + "}";
}

/// Print a map, optionally with a shouldPrint function
/// to decide to print a given value
template <typename T, typename N>
static inline void dumpMap(
    const llvm::ValueMap<T, N> &o,
    llvm::function_ref<bool(const llvm::Value *)> shouldPrint = [](T) {
      return true;
    }) {
  llvm::errs() << "<begin dump>\n";
  for (auto a : o) {
    if (shouldPrint(a.first))
      llvm::errs() << "key=" << *a.first << " val=" << *a.second << "\n";
  }
  llvm::errs() << "</end dump>\n";
}

/// Print a set
template <typename T>
static inline void dumpSet(const llvm::SmallPtrSetImpl<T *> &o) {
  llvm::errs() << "<begin dump>\n";
  for (auto a : o)
    llvm::errs() << *a << "\n";
  llvm::errs() << "</end dump>\n";
}

template <typename T>
static inline void dumpSet(const llvm::SetVector<T *> &o) {
  llvm::errs() << "<begin dump>\n";
  for (auto a : o)
    llvm::errs() << *a << "\n";
  llvm::errs() << "</end dump>\n";
}

/// Get the next non-debug instruction, if one exists
static inline llvm::Instruction *
getNextNonDebugInstructionOrNull(llvm::Instruction *Z) {
  for (llvm::Instruction *I = Z->getNextNode(); I; I = I->getNextNode())
    if (!llvm::isa<llvm::DbgInfoIntrinsic>(I))
      return I;
  return nullptr;
}

/// Get the next non-debug instruction, erring if none exists
static inline llvm::Instruction *
getNextNonDebugInstruction(llvm::Instruction *Z) {
  auto z = getNextNonDebugInstructionOrNull(Z);
  if (z)
    return z;
  llvm::errs() << *Z->getParent() << "\n";
  llvm::errs() << *Z << "\n";
  llvm_unreachable("No valid subsequent non debug instruction");
  exit(1);
  return nullptr;
}

/// Check if a global has metadata
static inline llvm::MDNode *hasMetadata(const llvm::GlobalObject *O,
                                        llvm::StringRef kind) {
  return O->getMetadata(kind);
}

/// Check if an instruction has metadata
static inline llvm::MDNode *hasMetadata(const llvm::Instruction *O,
                                        llvm::StringRef kind) {
  return O->getMetadata(kind);
}
static inline llvm::MDNode *hasMetadata(const llvm::Instruction *O,
                                        unsigned kind) {
  return O->getMetadata(kind);
}

/// Potential return type of generated functions
enum class ReturnType {
  /// Return is a struct of all args and the original return
  ArgsWithReturn,
  /// Return is a struct of all args and two of the original return
  ArgsWithTwoReturns,
  /// Return is a struct of all args
  Args,
  /// Return is a tape type and the original return
  TapeAndReturn,
  /// Return is a tape type and the two of the original return
  TapeAndTwoReturns,
  /// Return is a tape type
  Tape,
  TwoReturns,
  Return,
  Void,
};

#include "EnzymeCallMarkers.h"

enum class BATCH_TYPE {
  SCALAR = 0,
  VECTOR = 1,
};

enum class DerivativeMode {
  ForwardMode = 0,
  ReverseModePrimal = 1,
  ReverseModeGradient = 2,
  ReverseModeCombined = 3,
  ForwardModeSplit = 4,
  ForwardModeError = 5,
};

enum class ProbProgMode {
  Likelihood = 0,
  Trace = 1,
  Condition = 2,
};

/// Classification of value as an original program
/// variable, a derivative variable, neither, or both.
/// This type is used both in differential use analysis
/// and to describe argument bundles.
enum class ValueType {
  // A value that is neither a value in the original
  // program, nor the derivative.
  None = 0,
  // The original program value
  Primal = 1,
  // The derivative value
  Shadow = 2,
  // Both the original program value and the shadow.
  Both = Primal | Shadow,
};

static inline std::string to_string(ValueType mode) {
  switch (mode) {
  case ValueType::None:
    return "None";
  case ValueType::Primal:
    return "Primal";
  case ValueType::Shadow:
    return "Shadow";
  case ValueType::Both:
    return "Both";
  }
  llvm_unreachable("illegal valuetype");
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                            ValueType mode) {
  return os << to_string(mode);
}

static inline std::string to_string(DerivativeMode mode) {
  switch (mode) {
  case DerivativeMode::ForwardMode:
    return "ForwardMode";
  case DerivativeMode::ForwardModeError:
    return "ForwardModeError";
  case DerivativeMode::ForwardModeSplit:
    return "ForwardModeSplit";
  case DerivativeMode::ReverseModePrimal:
    return "ReverseModePrimal";
  case DerivativeMode::ReverseModeGradient:
    return "ReverseModeGradient";
  case DerivativeMode::ReverseModeCombined:
    return "ReverseModeCombined";
  }
  llvm_unreachable("illegal derivative mode");
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                            DerivativeMode mode) {
  return os << to_string(mode);
}

/// Convert DIFFE_TYPE to a string
static inline std::string to_string(DIFFE_TYPE t) {
  switch (t) {
  case DIFFE_TYPE::OUT_DIFF:
    return "OUT_DIFF";
  case DIFFE_TYPE::CONSTANT:
    return "CONSTANT";
  case DIFFE_TYPE::DUP_ARG:
    return "DUP_ARG";
  case DIFFE_TYPE::DUP_NONEED:
    return "DUP_NONEED";
  default:
    assert(0 && "illegal diffetype");
    return "";
  }
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                            DIFFE_TYPE mode) {
  return os << to_string(mode);
}

/// Convert ReturnType to a string
static inline std::string to_string(ReturnType t) {
  switch (t) {
  case ReturnType::ArgsWithReturn:
    return "ArgsWithReturn";
  case ReturnType::ArgsWithTwoReturns:
    return "ArgsWithTwoReturns";
  case ReturnType::Args:
    return "Args";
  case ReturnType::TapeAndReturn:
    return "TapeAndReturn";
  case ReturnType::TapeAndTwoReturns:
    return "TapeAndTwoReturns";
  case ReturnType::Tape:
    return "Tape";
  case ReturnType::TwoReturns:
    return "TwoReturns";
  case ReturnType::Return:
    return "Return";
  case ReturnType::Void:
    return "Void";
  }
  llvm_unreachable("illegal ReturnType");
}

static inline llvm::raw_ostream &operator<<(llvm::raw_ostream &os,
                                            ReturnType mode) {
  return os << to_string(mode);
}

#include <set>

/// Attempt to automatically detect the differentiable
/// classification based off of a given type
static inline DIFFE_TYPE whatType(llvm::Type *arg, DerivativeMode mode,
                                  bool integersAreConstant,
                                  std::set<llvm::Type *> &seen) {
  assert(arg);
  if (seen.find(arg) != seen.end())
    return DIFFE_TYPE::CONSTANT;
  seen.insert(arg);

  if (arg->isVoidTy() || arg->isEmptyTy()) {
    return DIFFE_TYPE::CONSTANT;
  }

  if (arg->isPointerTy()) {
#if LLVM_VERSION_MAJOR >= 17
    return DIFFE_TYPE::DUP_ARG;
#else
#if LLVM_VERSION_MAJOR >= 15
    if (!arg->getContext().supportsTypedPointers()) {
      return DIFFE_TYPE::DUP_ARG;
    }
#elif LLVM_VERSION_MAJOR >= 13
    if (arg->isOpaquePointerTy()) {
      return DIFFE_TYPE::DUP_ARG;
    }
#endif
    switch (whatType(arg->getPointerElementType(), mode, integersAreConstant,
                     seen)) {
    case DIFFE_TYPE::OUT_DIFF:
      return DIFFE_TYPE::DUP_ARG;
    case DIFFE_TYPE::CONSTANT:
      return DIFFE_TYPE::CONSTANT;
    case DIFFE_TYPE::DUP_ARG:
      return DIFFE_TYPE::DUP_ARG;
    case DIFFE_TYPE::DUP_NONEED:
      llvm_unreachable("impossible case");
    }
    assert(arg);
    llvm::errs() << "arg: " << *arg << "\n";
    assert(0 && "Cannot handle type0");
    return DIFFE_TYPE::CONSTANT;
#endif
  } else if (arg->isArrayTy()) {
    return whatType(llvm::cast<llvm::ArrayType>(arg)->getElementType(), mode,
                    integersAreConstant, seen);
  } else if (arg->isStructTy()) {
    auto st = llvm::cast<llvm::StructType>(arg);
    if (st->getNumElements() == 0)
      return DIFFE_TYPE::CONSTANT;

    auto ty = DIFFE_TYPE::CONSTANT;
    for (unsigned i = 0; i < st->getNumElements(); ++i) {
      auto midTy =
          whatType(st->getElementType(i), mode, integersAreConstant, seen);
      switch (midTy) {
      case DIFFE_TYPE::OUT_DIFF:
        switch (ty) {
        case DIFFE_TYPE::OUT_DIFF:
        case DIFFE_TYPE::CONSTANT:
          ty = DIFFE_TYPE::OUT_DIFF;
          break;
        case DIFFE_TYPE::DUP_ARG:
          ty = DIFFE_TYPE::DUP_ARG;
          return ty;
        case DIFFE_TYPE::DUP_NONEED:
          llvm_unreachable("impossible case");
        }
        break;
      case DIFFE_TYPE::CONSTANT:
        switch (ty) {
        case DIFFE_TYPE::OUT_DIFF:
          ty = DIFFE_TYPE::OUT_DIFF;
          break;
        case DIFFE_TYPE::CONSTANT:
          break;
        case DIFFE_TYPE::DUP_ARG:
          ty = DIFFE_TYPE::DUP_ARG;
          return ty;
        case DIFFE_TYPE::DUP_NONEED:
          llvm_unreachable("impossible case");
        }
        break;
      case DIFFE_TYPE::DUP_ARG:
        return DIFFE_TYPE::DUP_ARG;
      case DIFFE_TYPE::DUP_NONEED:
        llvm_unreachable("impossible case");
      }
    }
    return ty;
  } else if (arg->isIntOrIntVectorTy() || arg->isFunctionTy()) {
    return integersAreConstant ? DIFFE_TYPE::CONSTANT : DIFFE_TYPE::DUP_ARG;
  } else if (arg->isFPOrFPVectorTy()) {
    return (mode == DerivativeMode::ForwardMode ||
            mode == DerivativeMode::ForwardModeSplit ||
            mode == DerivativeMode::ForwardModeError)
               ? DIFFE_TYPE::DUP_ARG
               : DIFFE_TYPE::OUT_DIFF;
  } else {
    assert(arg);
    llvm::errs() << "arg: " << *arg << "\n";
    assert(0 && "Cannot handle type");
    return DIFFE_TYPE::CONSTANT;
  }
}

llvm::Value *get1ULP(llvm::IRBuilder<> &builder, llvm::Value *res);

static inline DIFFE_TYPE whatType(llvm::Type *arg, DerivativeMode mode) {
  std::set<llvm::Type *> seen;
  return whatType(arg, mode, /*intconst*/ true, seen);
}

/// Check whether this instruction is returned
static inline bool isReturned(llvm::Instruction *inst) {
  for (const auto a : inst->users()) {
    if (llvm::isa<llvm::ReturnInst>(a))
      return true;
  }
  return false;
}

/// Convert a floating point type to an integer type
/// of the same size
static inline llvm::Type *FloatToIntTy(llvm::Type *T) {
  assert(T->isFPOrFPVectorTy());
  if (auto ty = llvm::dyn_cast<llvm::VectorType>(T)) {
    return llvm::VectorType::get(FloatToIntTy(ty->getElementType()),
                                 ty->getElementCount());
  }
  if (T->isHalfTy())
    return llvm::IntegerType::get(T->getContext(), 16);
  if (T->isBFloatTy())
    return llvm::IntegerType::get(T->getContext(), 16);
  if (T->isFloatTy())
    return llvm::IntegerType::get(T->getContext(), 32);
  if (T->isDoubleTy())
    return llvm::IntegerType::get(T->getContext(), 64);
  if (T->isX86_FP80Ty())
    return llvm::IntegerType::get(T->getContext(), 80);
  if (T->isFP128Ty())
    return llvm::IntegerType::get(T->getContext(), 128);
  assert(0 && "unknown floating point type");
  return nullptr;
}

/// Convert a integer type to a floating point type
/// of the same size
static inline llvm::Type *IntToFloatTy(llvm::Type *T) {
  assert(T->isIntOrIntVectorTy());
  if (auto ty = llvm::dyn_cast<llvm::VectorType>(T)) {
    return llvm::VectorType::get(IntToFloatTy(ty->getElementType()),
                                 ty->getElementCount());
  }
  if (auto ty = llvm::dyn_cast<llvm::IntegerType>(T)) {
    switch (ty->getBitWidth()) {
    case 16:
      return llvm::Type::getHalfTy(T->getContext());
      // return llvm::Type::getBFloat16Ty(T->getContext());
    case 32:
      return llvm::Type::getFloatTy(T->getContext());
    case 64:
      return llvm::Type::getDoubleTy(T->getContext());
    case 80:
      return llvm::Type::getX86_FP80Ty(T->getContext());
    case 128:
      return llvm::Type::getFP128Ty(T->getContext());
    }
  }
  assert(0 && "unknown int to floating point type");
  return nullptr;
}

static inline bool isDebugFunction(llvm::Function *called) {
  if (!called)
    return false;
  if (called->getName() == "llvm.enzyme.lifetime_start" ||
      called->getName() == "llvm.enzyme.lifetime_end") {
    return true;
  }
  switch (called->getIntrinsicID()) {
  case llvm::Intrinsic::dbg_declare:
  case llvm::Intrinsic::dbg_value:
  case llvm::Intrinsic::dbg_label:
#if LLVM_VERSION_MAJOR >= 20
  case llvm::Intrinsic::fake_use:
#endif
#if LLVM_VERSION_MAJOR <= 16
  case llvm::Intrinsic::dbg_addr:
#endif
  case llvm::Intrinsic::lifetime_start:
  case llvm::Intrinsic::lifetime_end:
    return true;
  default:
    break;
  }
  return false;
}

static inline bool startsWith(llvm::StringRef string, llvm::StringRef prefix) {
#if LLVM_VERSION_MAJOR >= 18
  return string.starts_with(prefix);
#else
  return string.startswith(prefix);
#endif // LLVM_VERSION_MAJOR
}

static inline bool endsWith(llvm::StringRef string, llvm::StringRef suffix) {
#if LLVM_VERSION_MAJOR >= 18
  return string.ends_with(suffix);
#else
  return string.endswith(suffix);
#endif // LLVM_VERSION_MAJOR
}

/// Spelling of a BLAS routine whose library symbol is not
/// <type letter><name>, as declared in BlasDerivatives.td.
struct BlasSymbol {
  /// Name of the derivative rule.
  const char *function;
  /// Name of the routine in the library, without type letters.
  const char *stem;
  /// Type letters of the c and z variants.
  const char *c;
  const char *z;
};

struct BlasInfo {
  std::string floatType;
  std::string prefix;
  std::string suffix;
  std::string function;
  bool is64;

  bool isComplex() const {
    return floatType == "c" || floatType == "C" || floatType == "z" ||
           floatType == "Z";
  }

  /// Whether scalars of the element type are passed by reference: always in
  /// Fortran and to cuBLAS, and for complex types in CBLAS.
  bool byRefFloat() const {
    return prefix == "" || prefix == "cublas_" || prefix == "cublas" ||
           (prefix == "cblas_" && isComplex());
  }
  /// Whether such a scalar is passed by a reference that can be read on the
  /// host. The scalars of the cuBLAS C API may live on the device.
  bool hostRefFloat() const { return byRefFloat() && prefix != "cublas"; }
  /// Whether this is the cuBLAS v2 C API (which returns scalars via a trailing
  /// pointer argument).
  bool cublasv2() const {
    return prefix == "cublas" && llvm::StringRef(suffix).contains("v2");
  }

  /// Return the BLAS library symbol name for routine \p func in this library's
  /// calling convention and scalar precision (handling 2-letter complex
  /// prefixes such as scnrm2/dznrm2 and csscal/zdscal, cuBLAS trmm_oop/geam,
  /// and cuBLAS v2 copy).
  std::string funcName(llvm::StringRef func) const;

  llvm::Type *fpType(llvm::LLVMContext &ctx, bool to_scalar = false) const;
  llvm::IntegerType *intType(llvm::LLVMContext &ctx) const;
};

#if LLVM_VERSION_MAJOR >= 16
std::optional<BlasInfo> extractBLAS(llvm::StringRef in);
#else
llvm::Optional<BlasInfo> extractBLAS(llvm::StringRef in);
#endif

/// Restrict an `enzyme_truetype` annotation describing a memory region to the
/// byte range [start, start + length), rebasing its offsets to that range.
/// Returns nullptr if no type information covers the range.
llvm::MDNode *sliceTrueType(const llvm::MDNode *md, size_t start,
                            size_t length);

bool isAtomic(llvm::Value *origptr, bool AtomicAdd, llvm::Function *newFunc);

/// Returns the synchronization scope for Enzyme-synthesized atomic adjoint
/// accumulations on the target of \p M. On GPU architectures, adjoint
/// accumulations only synchronize threads on the same device, avoiding
/// system-scope atomics that are slower or unsupported on platforms without
/// host-native atomics (e.g., NVPTX before sm_60, Pascal GPUs under
/// Windows/WDDM, and Tegra before sm_72).
static inline llvm::SyncScope::ID getAtomicSyncScope(const llvm::Module &M) {
  auto &Ctx = M.getContext();
  auto TT = llvm::Triple(M.getTargetTriple());
  auto Arch = TT.getArch();
  if (TT.isNVPTX() || TT.isSPIR() || TT.isSPIRV() ||
      startsWith(TT.getArchName(), "air64")) {
    return Ctx.getOrInsertSyncScopeID("device");
  }
  if (Arch == llvm::Triple::amd_target) {
    return Ctx.getOrInsertSyncScopeID("agent");
  }
  return llvm::SyncScope::System;
}

/// Create function for type that performs the derivative memcpy on floating
/// point memory
llvm::Function *getOrInsertDifferentialFloatMemcpy(
    llvm::Module &M, llvm::Type *T, unsigned dstalign, unsigned srcalign,
    unsigned dstaddr, unsigned srcaddr, unsigned bitwidth, bool runtimeActivity,
    bool atomic);

/// Get or create an internal helper function implementing floating-point
/// atomic min/max (`AtomicRMWInst::FMin` or `AtomicRMWInst::FMax`) via an
/// atomic load and CAS retry loop, returning `{ old_val, changed }` where
/// `changed` is true iff `val` replaced the value in memory.
llvm::Function *getOrInsertAtomicFloatMinMax(
    llvm::Module &M, llvm::Type *T, llvm::AtomicRMWInst::BinOp Op,
    unsigned AddrSpace = 0, llvm::MaybeAlign Alignment = llvm::MaybeAlign(),
    llvm::AtomicOrdering Order = llvm::AtomicOrdering::Monotonic,
    llvm::SyncScope::ID SSID = llvm::SyncScope::System,
    bool IsVolatile = false);

/// Create function for type that performs memcpy with a stride using blas copy
void callMemcpyStridedBlas(llvm::IRBuilder<> &B, llvm::Module &M, BlasInfo blas,
                           llvm::ArrayRef<llvm::Value *> args,
                           llvm::Type *cublas_retty,
                           llvm::ArrayRef<llvm::OperandBundleDef> bundles);

/// Create function for type that performs memcpy using lapack copy
void callMemcpyStridedLapack(llvm::IRBuilder<> &B, llvm::Module &M,
                             BlasInfo blas, llvm::ArrayRef<llvm::Value *> args,
                             llvm::ArrayRef<llvm::OperandBundleDef> bundles);

llvm::CallInst *
getorInsertInnerProd(llvm::IRBuilder<> &B, llvm::Module &M, BlasInfo blas,
                     llvm::StringRef calledName, llvm::IntegerType *IT,
                     llvm::Type *BlasPT, llvm::Type *BlasIT, llvm::Type *fpTy,
                     llvm::ArrayRef<llvm::Value *> args,
                     const llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                     bool byRef, bool cublas, bool julia_decl);

/// Create function for type that performs memcpy with a stride
llvm::Function *getOrInsertMemcpyStrided(llvm::Module &M,
                                         llvm::Type *elementType,
                                         llvm::PointerType *T, llvm::Type *IT,
                                         unsigned dstalign, unsigned srcalign);

/// Create function that copies `num` values of type `elementType`, which
/// are `stride` bytes apart starting at `src`, to the consecutive elements
/// of `dst`. The stride may be negative, and need not be a multiple of the
/// size of the type.
llvm::Function *
getOrInsertMemcpyByteStrided(llvm::Module &M, llvm::Type *elementType,
                             llvm::PointerType *DstT, llvm::PointerType *SrcT,
                             llvm::IntegerType *IT, unsigned dstalign,
                             unsigned srcalign);

/// Turned out to be a faster alternatives to lapacks lacpy function
llvm::Function *getOrInsertMemcpyMat(llvm::Module &M, llvm::Type *elementType,
                                     llvm::PointerType *PT,
                                     llvm::IntegerType *IT, unsigned dstalign,
                                     unsigned srcalign);

/// Create function for type that performs the derivative memmove on floating
/// point memory
llvm::Function *getOrInsertDifferentialFloatMemmove(
    llvm::Module &M, llvm::Type *T, unsigned dstalign, unsigned srcalign,
    unsigned dstaddr, unsigned srcaddr, unsigned bitwidth, bool runtimeActivity,
    bool atomic);

llvm::Function *getOrInsertCheckedFree(llvm::Module &M, llvm::CallInst *call,
                                       llvm::Type *Type, unsigned width);

/// Create function for type that performs the derivative MPI_Wait
llvm::Function *getOrInsertDifferentialMPI_Wait(llvm::Module &M,
                                                llvm::ArrayRef<llvm::Type *> T,
                                                llvm::Type *reqType,
                                                llvm::StringRef caller);

/// Create function to computer nearest power of two
llvm::Value *nextPowerOfTwo(llvm::IRBuilder<> &B, llvm::Value *V);

/// Insert into a map
template <typename K, typename V>
static inline typename std::map<K, V>::iterator
insert_or_assign(std::map<K, V> &map, K &key, V &&val) {
  auto found = map.find(key);
  if (found != map.end()) {
    map.erase(found);
  }
  return map.emplace(key, val).first;
}

/// Insert into a map
template <typename K, typename V>
static inline typename std::map<K, V>::iterator
insert_or_assign2(std::map<K, V> &map, K key, V val) {
  auto found = map.find(key);
  if (found != map.end()) {
    map.erase(found);
  }
  return map.emplace(key, val).first;
}

template <typename K, typename V>
static inline V *findInMap(std::map<K, V> &map, K key) {
  auto found = map.find(key);
  if (found == map.end())
    return nullptr;
  V *val = &found->second;
  return val;
}

#include "llvm/IR/CFG.h"
#include <deque>
#include <functional>
/// Call the function f for all instructions that happen after inst
/// If the function returns true, the iteration will early exit
static inline void
allFollowersOf(llvm::Instruction *inst,
               llvm::function_ref<bool(llvm::Instruction *)> f) {

  for (auto uinst = inst->getNextNode(); uinst != nullptr;
       uinst = uinst->getNextNode()) {
    if (f(uinst))
      return;
  }

  std::deque<llvm::BasicBlock *> todo;
  std::set<llvm::BasicBlock *> done;
  for (auto suc : llvm::successors(inst->getParent())) {
    todo.push_back(suc);
  }
  while (todo.size()) {
    auto BB = todo.front();
    todo.pop_front();
    if (done.count(BB))
      continue;
    done.insert(BB);
    for (auto &ni : *BB) {
      if (f(&ni))
        return;
      if (&ni == inst)
        break;
    }
    for (auto suc : llvm::successors(BB)) {
      todo.push_back(suc);
    }
  }
}

/// Call the function f for all instructions that happen before inst
/// If the function returns true, the iteration will early exit
static inline void
allPredecessorsOf(llvm::Instruction *inst,
                  llvm::function_ref<bool(llvm::Instruction *)> f) {

  for (auto uinst = inst->getPrevNode(); uinst != nullptr;
       uinst = uinst->getPrevNode()) {
    if (f(uinst))
      return;
  }

  std::deque<llvm::BasicBlock *> todo;
  std::set<llvm::BasicBlock *> done;
  for (auto suc : llvm::predecessors(inst->getParent())) {
    todo.push_back(suc);
  }
  while (todo.size()) {
    auto BB = todo.front();
    todo.pop_front();
    if (done.count(BB))
      continue;
    done.insert(BB);

    llvm::BasicBlock::reverse_iterator I = BB->rbegin(), E = BB->rend();
    for (; I != E; ++I) {
      if (f(&*I))
        return;
      if (&*I == inst)
        break;
    }
    for (auto suc : llvm::predecessors(BB)) {
      todo.push_back(suc);
    }
  }
}

/// Call the function f for all instructions that happen before inst
/// If the function returns true, the iteration will early exit
static inline void
allDomPredecessorsOf(llvm::Instruction *inst, llvm::DominatorTree &DT,
                     llvm::function_ref<bool(llvm::Instruction *)> f) {

  for (auto uinst = inst->getPrevNode(); uinst != nullptr;
       uinst = uinst->getPrevNode()) {
    if (f(uinst))
      return;
  }

  std::deque<llvm::BasicBlock *> todo;
  std::set<llvm::BasicBlock *> done;
  for (auto suc : llvm::predecessors(inst->getParent())) {
    todo.push_back(suc);
  }
  while (todo.size()) {
    auto BB = todo.front();
    todo.pop_front();
    if (done.count(BB))
      continue;
    done.insert(BB);

    if (DT.properlyDominates(BB, inst->getParent())) {
      llvm::BasicBlock::reverse_iterator I = BB->rbegin(), E = BB->rend();
      for (; I != E; ++I) {
        if (f(&*I))
          return;
        if (&*I == inst)
          break;
      }
      for (auto suc : llvm::predecessors(BB)) {
        todo.push_back(suc);
      }
    }
  }
}

/// Call the function f for all instructions that happen before inst
/// If the function returns true, the iteration will early exit
static inline void
allUnsyncdPredecessorsOf(llvm::Instruction *inst,
                         llvm::function_ref<bool(llvm::Instruction *)> f,
                         llvm::function_ref<void()> preEntry) {

  for (auto uinst = inst->getPrevNode(); uinst != nullptr;
       uinst = uinst->getPrevNode()) {
    if (auto II = llvm::dyn_cast<llvm::IntrinsicInst>(uinst)) {
      if (II->getIntrinsicID() == llvm::Intrinsic::amdgcn_s_barrier) {
        return;
      }
#if LLVM_VERSION_MAJOR > 20
      if (II->getIntrinsicID() ==
          llvm::Intrinsic::nvvm_barrier_cta_sync_aligned_all) {
        return;
      }
#else
      if (II->getIntrinsicID() == llvm::Intrinsic::nvvm_barrier0) {
        return;
      }
#endif
    }
    if (f(uinst))
      return;
  }

  std::deque<llvm::BasicBlock *> todo;
  std::set<llvm::BasicBlock *> done;
  for (auto suc : llvm::predecessors(inst->getParent())) {
    todo.push_back(suc);
  }
  while (todo.size()) {
    auto BB = todo.front();
    todo.pop_front();
    if (done.count(BB))
      continue;
    done.insert(BB);

    bool syncd = false;
    llvm::BasicBlock::reverse_iterator I = BB->rbegin(), E = BB->rend();
    for (; I != E; ++I) {
      if (auto II = llvm::dyn_cast<llvm::IntrinsicInst>(&*I)) {
        if (II->getIntrinsicID() == llvm::Intrinsic::amdgcn_s_barrier) {
          syncd = true;
          break;
        }
#if LLVM_VERSION_MAJOR > 20
        if (II->getIntrinsicID() ==
            llvm::Intrinsic::nvvm_barrier_cta_sync_aligned_all) {
#else
        if (II->getIntrinsicID() == llvm::Intrinsic::nvvm_barrier0) {
#endif
          syncd = true;
          break;
        }
      }
      if (f(&*I))
        return;
      if (&*I == inst)
        break;
    }
    if (!syncd) {
      for (auto suc : llvm::predecessors(BB)) {
        todo.push_back(suc);
      }
      if (&BB->getParent()->getEntryBlock() == BB) {
        preEntry();
      }
    }
  }
}

#include "llvm/Analysis/LoopInfo.h"

static inline llvm::Loop *getAncestor(llvm::Loop *R1, llvm::Loop *R2) {
  if (!R1 || !R2)
    return nullptr;
  for (llvm::Loop *L1 = R1; L1; L1 = L1->getParentLoop())
    for (llvm::Loop *L2 = R2; L2; L2 = L2->getParentLoop()) {
      if (L1 == L2) {
        return L1;
      }
    }
  return nullptr;
}

/// Whether BB executes on every iteration of L: it dominates every latch of L
/// and every block that L exits into, other than those in Unreachable (the
/// blocks which only lead to unreachable).
static inline bool executesEveryIteration(
    const llvm::BasicBlock *BB, const llvm::Loop *L,
    const llvm::DominatorTree &DT,
    const llvm::SmallPtrSetImpl<llvm::BasicBlock *> &Unreachable) {
  llvm::SmallVector<llvm::BasicBlock *, 4> Blocks;
  L->getLoopLatches(Blocks);
  L->getExitBlocks(Blocks);
  for (llvm::BasicBlock *Block : Blocks)
    if (!Unreachable.count(Block) && !DT.dominates(BB, Block))
      return false;
  return true;
}

// Add all of the stores which may execute after the instruction `inst`
// into the resutls vector.
void mayExecuteAfter(llvm::SmallVectorImpl<llvm::Instruction *> &results,
                     llvm::Instruction *inst,
                     const llvm::SetVector<llvm::Instruction *> &stores,
                     const llvm::Loop *region);

/// Return whether maybeWriter can write to memory at maybeReader
bool writesToMemoryReadBy(llvm::AAResults &AA, llvm::TargetLibraryInfo &TLI,
                          const llvm::MemoryLocation &maybeReader,
                          llvm::Instruction *maybeWriter);

/// Return whether maybeReader can read from memory written to by maybeWriter
bool writesToMemoryReadBy(const TypeResults *TR, llvm::AAResults &AA,
                          llvm::TargetLibraryInfo &TLI,
                          llvm::Instruction *maybeReader,
                          llvm::Instruction *maybeWriter);

// A more advanced version of writesToMemoryReadBy, where the writing
// instruction comes after the reading function. Specifically, even if the two
// instructions may access the same location, this variant checks whether
// also checks whether ScalarEvolution ensures that a subsequent write will not
// overwrite the value read by the load.
//   A simple example: the load/store might write/read from the same
//   location. However, no store will overwrite a previous load.
//   for(int i=0; i<N; i++) {
//      load A[i-1]
//      store A[i] = ...
//   }
bool overwritesToMemoryReadBy(const TypeResults *TR, llvm::AAResults &AA,
                              llvm::TargetLibraryInfo &TLI,
                              llvm::ScalarEvolution &SE, llvm::LoopInfo &LI,
                              llvm::DominatorTree &DT,
                              llvm::Instruction *maybeReader,
                              llvm::Instruction *maybeWriter,
                              llvm::Loop *scope = nullptr);
static inline void
/// Call the function f for all instructions that happen between inst1 and inst2
/// If the function returns true, the iteration will early exit
allInstructionsBetween(llvm::LoopInfo &LI, llvm::Instruction *inst1,
                       llvm::Instruction *inst2,
                       llvm::function_ref<bool(llvm::Instruction *)> f) {
  assert(inst1->getParent()->getParent() == inst2->getParent()->getParent());
  for (auto uinst = inst1->getNextNode(); uinst != nullptr;
       uinst = uinst->getNextNode()) {
    if (f(uinst))
      return;
    if (uinst == inst2)
      return;
  }

  std::set<llvm::Instruction *> instructions;

  llvm::Loop *l1 = LI.getLoopFor(inst1->getParent());
  while (l1 && !l1->contains(inst2->getParent()))
    l1 = l1->getParentLoop();

  // Do all instructions from inst1 up to first instance of inst2's start block
  {
    std::deque<llvm::BasicBlock *> todo;
    std::set<llvm::BasicBlock *> done;
    for (auto suc : llvm::successors(inst1->getParent())) {
      todo.push_back(suc);
    }
    while (todo.size()) {
      auto BB = todo.front();
      todo.pop_front();
      if (done.count(BB))
        continue;
      done.insert(BB);

      for (auto &ni : *BB) {
        instructions.insert(&ni);
      }
      for (auto suc : llvm::successors(BB)) {
        if (!l1 || suc != l1->getHeader()) {
          todo.push_back(suc);
        }
      }
    }
  }

  allPredecessorsOf(inst2, [&](llvm::Instruction *I) -> bool {
    if (instructions.find(I) == instructions.end())
      return /*earlyReturn*/ false;
    return f(I);
  });
}

enum class MPI_CallType {
  ISEND = 1,
  IRECV = 2,
};

enum class MPI_Elem {
  Buf = 0,
  Count = 1,
  DataType = 2,
  Src = 3,
  Tag = 4,
  Comm = 5,
  Call = 6,
  Old = 7
};

/// Pointer into the given address space. From LLVM 17 on, and on LLVM 15/16
/// whenever the context has opaque pointers enabled, the element type is
/// ignored -- so callers with no element type to hand may pass any type
/// belonging to the right context (see getInt8PtrTy).
static inline llvm::PointerType *getPointerType(llvm::Type *T,
                                                unsigned AddressSpace = 0) {
#if LLVM_VERSION_MAJOR >= 17
  // NOLINTNEXTLINE(enzyme-pointer-type): this is the wrapper
  return llvm::PointerType::get(T->getContext(), AddressSpace);
#else
  // NOLINTNEXTLINE(enzyme-pointer-type): this is the wrapper
  return llvm::PointerType::get(T, AddressSpace);
#endif
}

static inline llvm::PointerType *getInt8PtrTy(llvm::LLVMContext &Context,
                                              unsigned AddressSpace = 0) {
  return getPointerType(llvm::Type::getInt8Ty(Context), AddressSpace);
}

static inline llvm::PointerType *getUnqual(llvm::Type *T) {
  return getPointerType(T);
}

/// The same pointer type, in a different address space. On a typed-pointer
/// build the pointee type is carried over; an opaque pointer has none to carry.
/// Prefer this to rebuilding a pointer type by hand: it says that only the
/// address space changes, rather than leaving it to the reader to check that
/// dropping the pointee was deliberate.
static inline llvm::PointerType *changePointerAddrSpace(llvm::PointerType *PT,
                                                        unsigned AddressSpace) {
#if LLVM_VERSION_MAJOR < 17
  if (PT->getContext().supportsTypedPointers())
    return getPointerType(PT->getPointerElementType(), AddressSpace);
#endif
  // NOLINTNEXTLINE(enzyme-pointer-type): this is the wrapper
  return llvm::PointerType::get(PT->getContext(), AddressSpace);
}

/// The byte offset of the aggregate element addressed by `Idxs` within `T`,
/// that is, what `gep T, ptr, 0, Idxs...` would compute. The data layout
/// already records this, so read it off directly rather than materializing a
/// throwaway GEP and folding it: callers run this once per field of every
/// aggregate they walk.
static inline uint64_t
getAggregateElementOffset(const llvm::DataLayout &DL, llvm::Type *T,
                          llvm::ArrayRef<unsigned> Idxs) {
  uint64_t Offset = 0;
  for (unsigned Idx : Idxs) {
    llvm::Type *ElTy =
        llvm::GetElementPtrInst::getTypeAtIndex(T, (uint64_t)Idx);
    assert(ElTy && "index out of range of aggregate type");
    if (auto ST = llvm::dyn_cast<llvm::StructType>(T)) {
      Offset += DL.getStructLayout(ST)->getElementOffset(Idx);
    } else {
      // Array and vector elements sit at successive multiples of the element's
      // alloc size, which is the stride a gep applies to a sequential index.
      uint64_t Stride = DL.getTypeAllocSize(ElTy);
      Offset += Idx * Stride;
    }
    T = ElTy;
  }
  return Offset;
}

/// The byte offset of element `Idx` of the aggregate type `T`.
static inline uint64_t getAggregateElementOffset(const llvm::DataLayout &DL,
                                                 llvm::Type *T, uint64_t Idx) {
  unsigned Idxs[1] = {(unsigned)Idx};
  return getAggregateElementOffset(DL, T, Idxs);
}

static inline llvm::StructType *getMPIHelper(llvm::LLVMContext &Context) {
  using namespace llvm;
  auto i64 = Type::getInt64Ty(Context);
  Type *types[] = {
      /*buf      0 */ getInt8PtrTy(Context),
      /*count    1 */ i64,
      /*datatype 2 */ getInt8PtrTy(Context),
      /*src      3 */ i64,
      /*tag      4 */ i64,
      /*comm     5 */ getInt8PtrTy(Context),
      /*fn       6 */ Type::getInt8Ty(Context),
      /*old      7 */ getInt8PtrTy(Context),
  };
  return StructType::get(Context, types, false);
}

template <MPI_Elem E, bool Pointer = true>
static inline llvm::Value *getMPIMemberPtr(llvm::IRBuilder<> &B, llvm::Value *V,
                                           llvm::Type *T) {
  using namespace llvm;
  auto i64 = Type::getInt64Ty(V->getContext());
  auto i32 = Type::getInt32Ty(V->getContext());
  auto c0_64 = ConstantInt::get(i64, 0);

  if (Pointer) {
    return B.CreateInBoundsGEP(T, V,
                               {c0_64, ConstantInt::get(i32, (uint64_t)E)});
  } else {
    return B.CreateExtractValue(V, {(unsigned)E});
  }
}

/// `templateFn` is the MPI entry point this reduction is being built for; the
/// MPI_Op_create it needs is named to match.
llvm::Value *getOrInsertOpFloatSum(llvm::Module &M, llvm::Function *templateFn,
                                   llvm::Type *OpPtr, llvm::Type *OpType,
                                   ConcreteType CT, llvm::Type *intType,
                                   llvm::IRBuilder<> &B2);

class AssertingReplacingVH final : public llvm::CallbackVH {
public:
  AssertingReplacingVH() = default;

  AssertingReplacingVH(llvm::Value *new_value) { setValPtr(new_value); }

  void deleted() override final {
    assert(0 && "attempted to delete value with remaining handle use");
    llvm_unreachable("attempted to delete value with remaining handle use");
  }

  void allUsesReplacedWith(llvm::Value *new_value) override final {
    setValPtr(new_value);
  }
  virtual ~AssertingReplacingVH() {}
};

template <typename T> static inline llvm::Function *getFunctionFromCall(T *op) {
  const llvm::Function *called = nullptr;
  using namespace llvm;
  const llvm::Value *callVal;
  callVal = op->getCalledOperand();
  while (!called) {
    if (auto castinst = dyn_cast<ConstantExpr>(callVal))
      if (castinst->isCast()) {
        callVal = castinst->getOperand(0);
        continue;
      }
    if (auto fn = dyn_cast<Function>(callVal)) {
      called = fn;
      break;
    }
    if (auto alias = dyn_cast<GlobalAlias>(callVal)) {
      callVal = alias->getAliasee();
      continue;
    }
    break;
  }
  return called ? const_cast<llvm::Function *>(called) : nullptr;
}

static inline llvm::StringRef getFuncName(llvm::Function *called) {
  if (called->hasFnAttribute("enzyme_math"))
    return called->getFnAttribute("enzyme_math").getValueAsString();
  else if (called->hasFnAttribute("enzyme_allocator"))
    return "enzyme_allocator";
  else
    return called->getName();
}

static inline llvm::StringRef getFuncNameFromCall(const llvm::CallBase *op) {
  auto AttrList =
      op->getAttributes().getAttributes(llvm::AttributeList::FunctionIndex);
  if (AttrList.hasAttribute("enzyme_math"))
    return AttrList.getAttribute("enzyme_math").getValueAsString();
  if (AttrList.hasAttribute("enzyme_allocator"))
    return "enzyme_allocator";

  if (auto called = getFunctionFromCall(op)) {
    return getFuncName(called);
  }
  return "";
}

/// Julia write barriers. Before julia#62737 these are
/// `julia.write_barrier(parent, children...)` (and
/// `julia.write_barrier_binding`); since then codegen emits
/// `julia.object_write_barrier(parent, children...)` and the field-aware
/// `julia.field_write_barrier.p11/.p13(parent, slot, child, slot, child...)`,
/// where each slot is a derived pointer into parent that child is stored to.
static inline bool isJuliaFieldWriteBarrier(llvm::StringRef name) {
  return name == "julia.field_write_barrier.p11" ||
         name == "julia.field_write_barrier.p13";
}

static inline bool isJuliaWriteBarrier(llvm::StringRef name) {
  return name == "julia.write_barrier" ||
         name == "julia.write_barrier_binding" ||
         name == "julia.object_write_barrier" || isJuliaFieldWriteBarrier(name);
}

/// Get the whole-object write barrier `(parent, children...)` to emit into M:
/// `julia.object_write_barrier` if M already uses the julia#62737 barriers,
/// `julia.write_barrier` otherwise.
static inline llvm::FunctionCallee
getJuliaObjectWriteBarrier(llvm::Module &M, llvm::FunctionType *FT) {
  for (auto name :
       {"julia.object_write_barrier", "julia.field_write_barrier.p11",
        "julia.field_write_barrier.p13"})
    if (M.getFunction(name))
      return M.getOrInsertFunction("julia.object_write_barrier", FT);
  return M.getOrInsertFunction("julia.write_barrier", FT);
}

/// Compute the shadow of the write barrier CB, given the activity and shadow
/// of its operands. Fills args and returns the callee to call with them (CB's
/// own, or a whole-object barrier if a field barrier cannot keep its slots),
/// or a null callee if no shadow barrier is needed.
template <typename IsConstant, typename Shadow>
static inline llvm::FunctionCallee
getShadowJuliaWriteBarrier(llvm::CallBase *CB,
                           llvm::SmallVectorImpl<llvm::Value *> &args,
                           IsConstant isConstant, Shadow shadow) {
  using namespace llvm;
  args.clear();
  Value *parent = CB->getArgOperand(0);
  if (isConstant(parent))
    return FunctionCallee();
  FunctionCallee callee(CB->getFunctionType(), CB->getCalledOperand());
  SmallVector<Value *, 4> ops = {parent};
  if (!isJuliaFieldWriteBarrier(getFuncNameFromCall(CB))) {
    for (unsigned i = 1; i < CB->arg_size(); i++)
      if (!isConstant(CB->getArgOperand(i)))
        ops.push_back(CB->getArgOperand(i));
    for (auto op : ops)
      args.push_back(shadow(op));
    return callee;
  }
  // Keep the (slot, child) pairs whose child is active. A slot into an active
  // parent should itself be active; if not, fall back to a whole-object
  // barrier of the shadow parent, which is always correct.
  SmallVector<std::pair<Value *, Value *>, 2> pairs;
  bool constantSlot = false;
  for (unsigned i = 1; i + 1 < CB->arg_size(); i += 2) {
    Value *slot = CB->getArgOperand(i);
    Value *child = CB->getArgOperand(i + 1);
    if (isConstant(child))
      continue;
    constantSlot |= isConstant(slot);
    pairs.emplace_back(slot, child);
  }
  if (pairs.empty())
    return FunctionCallee();
  if (constantSlot) {
    auto FT = FunctionType::get(Type::getVoidTy(CB->getContext()),
                                {parent->getType()}, true);
    callee = getJuliaObjectWriteBarrier(*CB->getModule(), FT);
  }
  for (auto &pair : pairs) {
    if (!constantSlot)
      ops.push_back(pair.first);
    ops.push_back(pair.second);
  }
  for (auto op : ops)
    args.push_back(shadow(op));
  return callee;
}

static inline bool hasNoCache(llvm::Value *op) {
  using namespace llvm;
  if (auto CB = dyn_cast<CallBase>(op)) {
    if (auto called = getFunctionFromCall(CB)) {
      if (called->hasFnAttribute("enzyme_nocache"))
        return true;
    }
    if (EnzymeJuliaAddrLoad && getFuncNameFromCall(CB) == "julia.gc_loaded") {
      return true;
    }
  }
  if (auto I = dyn_cast<Instruction>(op))
    if (hasMetadata(I, "enzyme_nocache"))
      return true;

  if (EnzymeJuliaAddrLoad) {
    if (auto PT = dyn_cast<PointerType>(op->getType())) {
      if (PT->getAddressSpace() == 11 || PT->getAddressSpace() == 13) {
        if (isa<CastInst>(op) || isa<GetElementPtrInst>(op))
          return true;
      }
      // The data pointer loaded from a Julia array is reloaded in the reverse
      // pass rather than cached.
      if (PT->getAddressSpace() == 13 && isa<LoadInst>(op))
        return true;
    }
  }
  if (auto IT = dyn_cast<IntegerType>(op->getType()))
    if (!isPowerOf2_64(IT->getBitWidth()) && !EnzymeNonPower2Cache)
      return true;

  return false;
}

#if LLVM_VERSION_MAJOR >= 16
static inline std::optional<size_t>
getAllocationIndexFromCall(const llvm::CallBase *op)
#else
static inline llvm::Optional<size_t>
getAllocationIndexFromCall(const llvm::CallBase *op)
#endif
{
  auto AttrList =
      op->getAttributes().getAttributes(llvm::AttributeList::FunctionIndex);
  if (AttrList.hasAttribute("enzyme_allocator")) {
    size_t res;
    bool b = AttrList.getAttribute("enzyme_allocator")
                 .getValueAsString()
                 .getAsInteger(10, res);
    (void)b;
    assert(!b);
#if LLVM_VERSION_MAJOR >= 16
    return std::optional<size_t>(res);
#else
    return llvm::Optional<size_t>(res);
#endif
  }

  if (auto called = getFunctionFromCall(op)) {
    if (called->hasFnAttribute("enzyme_allocator")) {
      size_t res;
      bool b = called->getFnAttribute("enzyme_allocator")
                   .getValueAsString()
                   .getAsInteger(10, res);
      (void)b;
      assert(!b);
#if LLVM_VERSION_MAJOR >= 16
      return std::optional<size_t>(res);
#else
      return llvm::Optional<size_t>(res);
#endif
    }
  }
#if LLVM_VERSION_MAJOR >= 16
  return std::optional<size_t>();
#else
  return llvm::Optional<size_t>();
#endif
}

template <typename T>
static inline llvm::Function *getDeallocatorFnFromCall(T *op) {
  if (auto MD = hasMetadata(op, "enzyme_deallocator_fn")) {
    auto md2 = llvm::cast<llvm::MDTuple>(MD);
    assert(md2->getNumOperands() == 1);
    return llvm::cast<llvm::Function>(
        llvm::cast<llvm::ConstantAsMetadata>(md2->getOperand(0))->getValue());
  }
  if (auto called = getFunctionFromCall(op)) {
    if (auto MD = hasMetadata(called, "enzyme_deallocator_fn")) {
      auto md2 = llvm::cast<llvm::MDTuple>(MD);
      assert(md2->getNumOperands() == 1);
      return llvm::cast<llvm::Function>(
          llvm::cast<llvm::ConstantAsMetadata>(md2->getOperand(0))->getValue());
    }
  }
  llvm::errs() << "dealloc fn: " << *op->getParent()->getParent()->getParent()
               << "\n";
  llvm_unreachable("Illegal deallocatorfn");
}

template <typename T>
static inline std::vector<ssize_t> getDeallocationIndicesFromCall(T *op) {
  llvm::StringRef res = "";
  auto AttrList =
      op->getAttributes().getAttributes(llvm::AttributeList::FunctionIndex);
  if (AttrList.hasAttribute("enzyme_deallocator"))
    res = AttrList.getAttribute("enzyme_deaellocator").getValueAsString();

  if (auto called = getFunctionFromCall(op)) {
    if (called->hasFnAttribute("enzyme_deallocator"))
      res = called->getFnAttribute("enzyme_deallocator").getValueAsString();
  }
  if (res.size() == 0)
    llvm_unreachable("Illegal deallocator");
  llvm::SmallVector<llvm::StringRef, 1> inds;
  res.split(inds, ",");
  std::vector<ssize_t> vinds;
  for (auto ind : inds) {
    ssize_t Result;
    bool b = ind.getAsInteger(10, Result);
    (void)b;
    assert(!b);
    vinds.push_back(Result);
  }
  return vinds;
}

llvm::Function *
getOrInsertDifferentialWaitallSave(llvm::Module &M,
                                   llvm::ArrayRef<llvm::Type *> T,
                                   llvm::PointerType *reqType);

void ErrorIfRuntimeInactive(llvm::IRBuilder<> &B, llvm::Value *primal,
                            llvm::Value *shadow, const char *Message,
                            llvm::DebugLoc &&loc, llvm::Instruction *orig);

llvm::Function *GetFunctionFromValue(llvm::Value *fn);

llvm::Function *getFirstFunctionDefinition(llvm::Module &M);

llvm::Value *simplifyLoad(llvm::Value *LI, size_t valSz = 0,
                          size_t preOffset = 0);

// Whether a custom derivative was registered for the function or call through
// metadata (__enzyme_register_derivative and friends).
template <typename T> static inline bool hasCustomRuleMetadata(const T *V) {
  return hasMetadata(V, "enzyme_augment") ||
         hasMetadata(V, "enzyme_gradient") ||
         hasMetadata(V, "enzyme_derivative") ||
         hasMetadata(V, "enzyme_splitderivative");
}

static inline bool shouldDisableNoWrite(const llvm::CallInst *CI) {
  auto F = getFunctionFromCall(CI);
  auto funcName = getFuncNameFromCall(CI);

  if (CI->hasFnAttr("enzyme_preserve_primal") || hasCustomRuleMetadata(CI) ||
      (F && (F->hasFnAttribute("enzyme_preserve_primal") ||
             hasCustomRuleMetadata(F))) ||
      !F) {
    return true;
  }
  if (funcName == "MPI_Wait" || funcName == "MPI_Waitall") {
    return true;
  }
  return false;
}

static inline bool isIntelSubscriptIntrinsic(const llvm::IntrinsicInst &II) {
  return startsWith(getFuncNameFromCall(&II), "llvm.intel.subscript");
}

static inline bool isIntelSubscriptIntrinsic(const llvm::Value *val) {
  if (auto II = llvm::dyn_cast<llvm::IntrinsicInst>(val)) {
    return isIntelSubscriptIntrinsic(*II);
  }
  return false;
}

static inline bool isPointerArithmeticInst(const llvm::Value *V,
                                           bool includephi = true,
                                           bool includebin = true) {
  if (llvm::isa<llvm::CastInst>(V) || llvm::isa<llvm::GetElementPtrInst>(V) ||
      (includephi && llvm::isa<llvm::PHINode>(V)))
    return true;

  if (includebin)
    if (auto BI = llvm::dyn_cast<llvm::BinaryOperator>(V)) {
      switch (BI->getOpcode()) {
      case llvm::BinaryOperator::Add:
      case llvm::BinaryOperator::Sub:
      case llvm::BinaryOperator::Mul:
      case llvm::BinaryOperator::SDiv:
      case llvm::BinaryOperator::UDiv:
      case llvm::BinaryOperator::SRem:
      case llvm::BinaryOperator::URem:
      case llvm::BinaryOperator::Or:
      case llvm::BinaryOperator::And:
      case llvm::BinaryOperator::Shl:
      case llvm::BinaryOperator::LShr:
      case llvm::BinaryOperator::AShr:
        return true;
      default:
        break;
      }
    }

  if (isIntelSubscriptIntrinsic(V)) {
    return true;
  }

  if (auto *Call = llvm::dyn_cast<llvm::CallInst>(V)) {
    auto funcName = getFuncNameFromCall(Call);
    if (funcName == "julia.pointer_from_objref") {
      return true;
    }
    if (funcName == "julia.gc_loaded") {
      return true;
    }
#if LLVM_VERSION_MAJOR >= 16
    if (auto *Intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(Call)) {
      if (Intrinsic->getIntrinsicID() == llvm::Intrinsic::threadlocal_address) {
        return true;
      }
    }
#endif
    if (funcName.contains("__enzyme_todense")) {
      return true;
    }
    if (funcName.contains("__enzyme_ignore_derivatives")) {
      return true;
    }
  }

  return false;
}

static inline llvm::Value *getBaseObject(llvm::Value *V,
                                         bool offsetAllowed = true) {
  while (true) {
    if (auto CI = llvm::dyn_cast<llvm::CastInst>(V)) {
      V = CI->getOperand(0);
      continue;
    } else if (auto CI = llvm::dyn_cast<llvm::GetElementPtrInst>(V)) {
      if (offsetAllowed || CI->hasAllZeroIndices()) {
        V = CI->getOperand(0);
        continue;
      }
    } else if (auto II = llvm::dyn_cast<llvm::IntrinsicInst>(V);
               II && isIntelSubscriptIntrinsic(*II)) {
      if (offsetAllowed) {
        V = II->getOperand(3);
        continue;
      }
    } else if (auto CI = llvm::dyn_cast<llvm::PHINode>(V)) {
      if (CI->getNumIncomingValues() == 1) {
        V = CI->getOperand(0);
        continue;
      }
    } else if (auto *GA = llvm::dyn_cast<llvm::GlobalAlias>(V)) {
      if (GA->isInterposable())
        break;
      V = GA->getAliasee();
      continue;
    } else if (auto CE = llvm::dyn_cast<llvm::ConstantExpr>(V)) {
      if (CE->isCast() || CE->getOpcode() == llvm::Instruction::GetElementPtr) {
        V = CE->getOperand(0);
        continue;
      }
    } else if (auto *Call = llvm::dyn_cast<llvm::CallInst>(V)) {
      auto funcName = getFuncNameFromCall(Call);
      auto AttrList = Call->getAttributes().getAttributes(
          llvm::AttributeList::FunctionIndex);
      if (AttrList.hasAttribute("enzyme_pointermath") && offsetAllowed) {
        size_t res = 0;
        bool failed = AttrList.getAttribute("enzyme_pointermath")
                          .getValueAsString()
                          .getAsInteger(10, res);
        (void)failed;
        assert(!failed);
        V = Call->getArgOperand(res);
        continue;
      }
      if (funcName == "julia.pointer_from_objref") {
        V = Call->getArgOperand(0);
        continue;
      }
      if (funcName == "julia.gc_loaded") {
        V = Call->getArgOperand(1);
        continue;
      }
#if LLVM_VERSION_MAJOR >= 16
      if (auto *Intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(Call)) {
        if (Intrinsic->getIntrinsicID() ==
            llvm::Intrinsic::threadlocal_address) {
          V = Call->getArgOperand(0);
          continue;
        }
      }
#endif
      if (funcName == "jl_reshape_array" || funcName == "ijl_reshape_array") {
        V = Call->getArgOperand(1);
        continue;
      }
      if (funcName.contains("__enzyme_ignore_derivatives")) {
        V = Call->getArgOperand(0);
        continue;
      }
      if (funcName.contains("__enzyme_todense")) {
#if LLVM_VERSION_MAJOR >= 14
        size_t numargs = Call->arg_size();
#else
        size_t numargs = Call->getNumArgOperands();
#endif
        if (numargs == 3) {
          V = Call->getArgOperand(2);
          continue;
        }
      }
      if (auto fn = getFunctionFromCall(Call)) {
        auto AttrList = fn->getAttributes().getAttributes(
            llvm::AttributeList::FunctionIndex);
        if (AttrList.hasAttribute("enzyme_pointermath") && offsetAllowed) {
          size_t res = 0;
          bool failed = AttrList.getAttribute("enzyme_pointermath")
                            .getValueAsString()
                            .getAsInteger(10, res);
          (void)failed;
          assert(!failed);
          V = Call->getArgOperand(res);
          continue;
        }
        bool found = false;
        for (auto &arg : fn->args()) {
          if (arg.hasAttribute(llvm::Attribute::Returned)) {
            found = true;
            V = Call->getArgOperand(arg.getArgNo());
          }
        }
        if (found)
          continue;
      }

      // CaptureTracking can know about special capturing properties of some
      // intrinsics like launder.invariant.group, that can't be expressed with
      // the attributes, but have properties like returning aliasing pointer.
      // Because some analysis may assume that nocaptured pointer is not
      // returned from some special intrinsic (because function would have to
      // be marked with returns attribute), it is crucial to use this function
      // because it should be in sync with CaptureTracking. Not using it may
      // cause weird miscompilations where 2 aliasing pointers are assumed to
      // noalias.
      if (offsetAllowed)
        if (auto *RP =
                llvm::getArgumentAliasingToReturnedPointer(Call, false)) {
          V = RP;
          continue;
        }
    }

    if (offsetAllowed)
      if (auto I = llvm::dyn_cast<llvm::Instruction>(V)) {
#if LLVM_VERSION_MAJOR >= 12
        auto V2 = llvm::getUnderlyingObject(I, 100);
#else
        auto V2 = llvm::GetUnderlyingObject(
            I, I->getParent()->getParent()->getParent()->getDataLayout(), 100);
#endif
        if (V2 != V) {
          V = V2;
          break;
        }
      }
    break;
  }
  return V;
}
static inline const llvm::Value *getBaseObject(const llvm::Value *V) {
  return getBaseObject(const_cast<llvm::Value *>(V));
}

static inline llvm::SetVector<llvm::Value *>
getBaseObjects(llvm::Value *V, bool offsetAllowed = true) {
  llvm::SmallPtrSet<llvm::Value *, 1> seen;
  llvm::SetVector<llvm::Value *> results;
  llvm::SmallVector<llvm::Value *, 1> todo = {V};

  while (todo.size()) {
    auto obj = todo.back();
    todo.pop_back();
    if (seen.contains(obj))
      continue;
    seen.insert(obj);

    if (auto PN = llvm::dyn_cast<llvm::PHINode>(obj)) {
      for (auto &x : PN->incoming_values()) {
        todo.push_back(x);
      }
      continue;
    }

    if (auto SI = llvm::dyn_cast<llvm::SelectInst>(obj)) {
      todo.push_back(SI->getTrueValue());
      todo.push_back(SI->getFalseValue());
      continue;
    }

    auto cur = getBaseObject(obj, offsetAllowed);
    if (cur != obj) {
      todo.push_back(cur);
      continue;
    }

    results.insert(obj);
  }
  return results;
}

/// Return the destination MemoryLocation written by a StoreInst,
/// AtomicRMWInst, AtomicCmpXchgInst, or (non-atomic) MemIntrinsic, or
/// std::nullopt for other instructions.
static inline std::optional<llvm::MemoryLocation>
getWriteLocation(const llvm::Instruction *I) {
  if (auto *MI = llvm::dyn_cast<llvm::MemIntrinsic>(I))
    return llvm::MemoryLocation::getForDest(MI);
  if (llvm::isa<llvm::StoreInst, llvm::AtomicRMWInst, llvm::AtomicCmpXchgInst>(
          I))
    return llvm::MemoryLocation::get(I);
  return std::nullopt;
}

static inline llvm::ModRefInfo getModRefInfo(llvm::AAResults &AA,
                                             const llvm::Instruction *I,
                                             const llvm::MemoryLocation &loc) {
  auto res = AA.getModRefInfo(I, loc);
  if (llvm::isNoModRef(res))
    return res;
  const llvm::Value *base = loc.Ptr ? getBaseObject(loc.Ptr) : nullptr;
  if (base && base != loc.Ptr && base->getType()->isPointerTy()) {
#if LLVM_VERSION_MAJOR >= 16
    res &= AA.getModRefInfo(I, llvm::MemoryLocation::getBeforeOrAfter(base));
#else
    res = llvm::intersectModRef(
        res, AA.getModRefInfo(I, llvm::MemoryLocation::getBeforeOrAfter(base)));
#endif
    if (llvm::isNoModRef(res))
      return res;
  }
  // Prior to LLVM 23 (llvm-project#205010), BasicAA::aliasGEP gives up with
  // MayAlias when both accesses have unknown size and the other pointer is not
  // a GEP (e.g., gep(phi(...)) vs an allocation with beforeOrAfterPointer()).
  // Also strip Enzyme-specific pointer wrappers (via getBaseObject) from the
  // instruction's pointer operand.
  if (loc.Ptr) {
    if (auto iloc = llvm::MemoryLocation::getOrNone(I); iloc && iloc->Ptr) {
      bool hasSyncEffects = false;
      if (I->isAtomic()) {
        if (auto *LI = llvm::dyn_cast<llvm::LoadInst>(I))
          hasSyncEffects = llvm::isStrongerThanMonotonic(LI->getOrdering());
        else if (auto *SI = llvm::dyn_cast<llvm::StoreInst>(I))
          hasSyncEffects = llvm::isStrongerThanMonotonic(SI->getOrdering());
        else if (auto *RMW = llvm::dyn_cast<llvm::AtomicRMWInst>(I))
          hasSyncEffects = llvm::isStrongerThanMonotonic(RMW->getOrdering());
        else if (auto *CX = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(I))
          hasSyncEffects =
              llvm::isStrongerThanMonotonic(CX->getMergedOrdering());
      }
      if (!hasSyncEffects) {
        const llvm::Value *ibase = getBaseObject(iloc->Ptr);
        if (ibase && ibase != iloc->Ptr && ibase->getType()->isPointerTy()) {
          auto ibaseLoc = llvm::MemoryLocation::getBeforeOrAfter(ibase);
          if (AA.isNoAlias(ibaseLoc, loc) ||
              (base && base != loc.Ptr && base->getType()->isPointerTy() &&
               AA.isNoAlias(ibaseLoc,
                            llvm::MemoryLocation::getBeforeOrAfter(base))))
            return llvm::ModRefInfo::NoModRef;
        }
      }
    }
  }
  return res;
}

static inline llvm::ModRefInfo getModRefInfo(llvm::AAResults &AA,
                                             const llvm::Instruction *I,
                                             const llvm::Value *P,
                                             llvm::LocationSize Size) {
  return getModRefInfo(AA, I, llvm::MemoryLocation(P, Size));
}

static inline llvm::ModRefInfo
getModRefInfo(llvm::AAResults &AA, const llvm::Instruction *maybeReader,
              const llvm::MemoryLocation *maybeReaderLoc, const llvm::Value *P,
              llvm::LocationSize Size) {
  if (maybeReader)
    return getModRefInfo(AA, maybeReader, P, Size);
  assert(maybeReaderLoc);
  if (!maybeReaderLoc->Ptr || !P)
    return llvm::ModRefInfo::Ref;
  if (AA.isNoAlias(*maybeReaderLoc, llvm::MemoryLocation(P, Size)))
    return llvm::ModRefInfo::NoModRef;
  const llvm::Value *base = getBaseObject(P);
  if (base && base != P && base->getType()->isPointerTy()) {
    if (AA.isNoAlias(*maybeReaderLoc,
                     llvm::MemoryLocation::getBeforeOrAfter(base)))
      return llvm::ModRefInfo::NoModRef;
  }
  return llvm::ModRefInfo::Ref;
}

static inline bool isReadOnly(const llvm::Function *F, ssize_t arg = -1) {
  if (F->onlyReadsMemory())
    return true;

  if (F->hasFnAttribute(llvm::Attribute::ReadOnly) ||
      F->hasFnAttribute(llvm::Attribute::ReadNone))
    return true;
  if (arg != -1) {
    if (F->hasParamAttribute(arg, llvm::Attribute::ReadOnly) ||
        F->hasParamAttribute(arg, llvm::Attribute::ReadNone))
      return true;
#if LLVM_VERSION_MAJOR >= 16
    // Later LLVM folds readonly/readnone into the memory(...) attribute. The
    // argument's bytes must not be written through the argument pointers
    // (ArgMem) nor through anything else that could alias them (Other);
    // inaccessible memory cannot alias an argument, so it alone may be
    // written.
    {
      auto ME = F->getMemoryEffects();
      if (!llvm::isModSet(
              ME.getModRef(llvm::MemoryEffects::Location::ArgMem)) &&
          !llvm::isModSet(ME.getModRef(llvm::MemoryEffects::Location::Other)))
        return true;
    }
#endif
    // if (F->getAttributes().hasParamAttribute(arg, "enzyme_ReadOnly") ||
    //     F->getAttributes().hasParamAttribute(arg, "enzyme_ReadNone"))
    //   return true;
  }
  return false;
}

static inline bool isReadOnly(const llvm::CallBase *call, ssize_t arg = -1) {
  if (call->onlyReadsMemory())
    return true;
  if (arg != -1 && call->onlyReadsMemory(arg))
    return true;
#if LLVM_VERSION_MAJOR >= 16
  if (arg != -1) {
    // Use the callee's effects only under a matching calling convention,
    // for the same reason as the attribute path below. As above, both the
    // argument-memory and aliasable-other locations must be write-free.
    auto F2 = getFunctionFromCall(call);
    if (!F2 || F2->getCallingConv() == call->getCallingConv()) {
      auto ME = call->getMemoryEffects();
      if (!llvm::isModSet(
              ME.getModRef(llvm::MemoryEffects::Location::ArgMem)) &&
          !llvm::isModSet(ME.getModRef(llvm::MemoryEffects::Location::Other)))
        return true;
    }
  }
#endif

  if (auto F = getFunctionFromCall(call)) {
    // Do not use function attrs for if different calling conv, such as a julia
    // call wrapping args into an array. This is because the wrapped array
    // may be nocapure/readonly, but the actual arg (which will be put in the
    // array) may not be.
    if (F->getCallingConv() == call->getCallingConv())
      if (isReadOnly(F, arg))
        return true;
  }
  return false;
}

// Whether the function does not write to memory visible before the function in
// all cases that it doesn't error. In other words, the legal operations here
// are:
//  1) Throw [in which case any operation guaranteed to throw is valid]
//  2) Read from any memory
//  3) Write to memory which did not exist prior to the function call, i.e.
//     memory allocated within the call to F (including a local alloca, or a
//     malloc call, even if returned), and to an sret and/or returnroots
//     parameter (which must be an alloca).
// A call to F may thus return memory it wrote, directly or through such a
// parameter.
static inline bool isLocalReadOnlyOrThrow(const llvm::Function *F) {
  if (isReadOnly(F))
    return true;

  if (F->hasFnAttribute("enzyme_LocalReadOnlyOrThrow") ||
      F->hasFnAttribute("enzyme_ReadOnlyOrThrow"))
    return true;

  return false;
}

static inline bool isLocalReadOnlyOrThrow(const llvm::CallBase *call) {
  if (isReadOnly(call))
    return true;

  if (call->hasFnAttr("enzyme_LocalReadOnlyOrThrow") ||
      call->hasFnAttr("enzyme_ReadOnlyOrThrow"))
    return true;

  if (auto F = getFunctionFromCall(call)) {
    // Do not use function attrs for if different calling conv, such as a julia
    // call wrapping args into an array. This is because the wrapped array
    // may be nocapure/readonly, but the actual arg (which will be put in the
    // array) may not be.
    if (F->getCallingConv() == call->getCallingConv())
      if (isLocalReadOnlyOrThrow(F))
        return true;
  }
  return false;
}

// Whether the function does not write to memory visible outside the function in
// all cases that it doesn't error. In other words, the legal operations here
// are:
//  1) Throw [in which case any operation guaranteed to throw is valid]
//  2) Read from any memory
//  3) Write to memory whose lifetime is entirely contained within the call to
//     F (including a local alloca, or a malloc call locally freed), but not
//     to memory it returns or otherwise lets escape, even if allocated within
//     it.
// Allocating memory, even memory F returns, is not a write. A call to F thus
// never returns memory it wrote: if it returns a pointer, derivatives can only
// flow through the memory it points to, not through the call. A function that
// may return memory it wrote, including memory a callee wrote and returned to
// it, is only local read-only-or-throw.
static inline bool isReadOnlyOrThrow(const llvm::Function *F) {
  if (isReadOnly(F))
    return true;

  if (F->hasFnAttribute("enzyme_ReadOnlyOrThrow"))
    return true;

  return false;
}

static inline bool isReadOnlyOrThrow(const llvm::CallBase *call) {
  if (isReadOnly(call))
    return true;

  if (call->hasFnAttr("enzyme_ReadOnlyOrThrow"))
    return true;

  if (auto F = getFunctionFromCall(call)) {
    // Do not use function attrs for if different calling conv, such as a julia
    // call wrapping args into an array. This is because the wrapped array
    // may be nocapure/readonly, but the actual arg (which will be put in the
    // array) may not be.
    if (F->getCallingConv() == call->getCallingConv())
      if (isReadOnlyOrThrow(F))
        return true;
  }
  return false;
}

static inline bool isWriteOnly(const llvm::Function *F, ssize_t arg = -1) {
#if LLVM_VERSION_MAJOR >= 14
  if (F->onlyWritesMemory())
    return true;
#endif
  if (F->hasFnAttribute(llvm::Attribute::WriteOnly) ||
      F->hasFnAttribute(llvm::Attribute::ReadNone))
    return true;
  if (arg != -1) {
    if (F->hasParamAttribute(arg, llvm::Attribute::WriteOnly) ||
        F->hasParamAttribute(arg, llvm::Attribute::ReadNone))
      return true;
#if LLVM_VERSION_MAJOR >= 16
    // As in isReadOnly: the argument's bytes must be unread both through the
    // argument pointers and through anything that could alias them; only
    // inaccessible memory may be read.
    {
      auto ME = F->getMemoryEffects();
      if (!llvm::isRefSet(
              ME.getModRef(llvm::MemoryEffects::Location::ArgMem)) &&
          !llvm::isRefSet(ME.getModRef(llvm::MemoryEffects::Location::Other)))
        return true;
    }
#endif
  }
  return false;
}

static inline bool isWriteOnly(const llvm::CallBase *call, ssize_t arg = -1) {
#if LLVM_VERSION_MAJOR >= 14
  if (call->onlyWritesMemory())
    return true;
  if (arg != -1 && call->onlyWritesMemory(arg))
    return true;
#if LLVM_VERSION_MAJOR >= 16
  if (arg != -1) {
    auto F2 = getFunctionFromCall(call);
    if (!F2 || F2->getCallingConv() == call->getCallingConv()) {
      auto ME = call->getMemoryEffects();
      if (!llvm::isRefSet(
              ME.getModRef(llvm::MemoryEffects::Location::ArgMem)) &&
          !llvm::isRefSet(ME.getModRef(llvm::MemoryEffects::Location::Other)))
        return true;
    }
  }
#endif
#else
  if (call->hasFnAttr(llvm::Attribute::WriteOnly) ||
      call->hasFnAttr(llvm::Attribute::ReadNone))
    return true;
  if (arg != -1) {
    if (call->dataOperandHasImpliedAttr(arg + 1, llvm::Attribute::WriteOnly) ||
        call->dataOperandHasImpliedAttr(arg + 1, llvm::Attribute::ReadNone))
      return true;
  }
#endif

  if (auto F = getFunctionFromCall(call)) {
    // Do not use function attrs for if different calling conv, such as a julia
    // call wrapping args into an array. This is because the wrapped array
    // may be nocapure/readonly, but the actual arg (which will be put in the
    // array) may not be.
    if (F->getCallingConv() == call->getCallingConv())
      return isWriteOnly(F, arg);
  }
  return false;
}

static inline bool isReadNone(const llvm::CallBase *call, ssize_t arg = -1) {
  return isReadOnly(call, arg) && isWriteOnly(call, arg);
}

static inline bool isReadNone(const llvm::Function *F, ssize_t arg = -1) {
  return isReadOnly(F, arg) && isWriteOnly(F, arg);
}

static inline bool isNoCapture(const llvm::CallBase *call, size_t idx) {
  if (call->doesNotCapture(idx))
    return true;

  if (auto F = getFunctionFromCall(call)) {
    // Do not use function attrs for if different calling conv, such as a julia
    // call wrapping args into an array. This is because the wrapped array
    // may be nocapure/readonly, but the actual arg (which will be put in the
    // array) may not be.
    if (F->getCallingConv() == call->getCallingConv())
      if (idx < F->arg_size() && F->getArg(idx)->hasNoCaptureAttr())
        return true;
    // if (F->getAttributes().hasParamAttribute(idx, "enzyme_NoCapture"))
    //   return true;
  }
  return false;
}

static inline bool isNoAlias(const llvm::CallBase *call) {
  if (call->returnDoesNotAlias())
    return true;

  if (auto F = getFunctionFromCall(call)) {
    if (F->returnDoesNotAlias())
      return true;
  }
  return false;
}

static inline bool isNoAlias(const llvm::Value *val) {
  if (auto CB = llvm::dyn_cast<llvm::CallBase>(val))
    return isNoAlias(CB);
  if (auto arg = llvm::dyn_cast<llvm::Argument>(val)) {
    return arg->hasNoAliasAttr();
  }
  if (llvm::isa<llvm::AllocaInst>(val))
    return true;
  return false;
}

/// LLVM flang runtime functions that neither free memory of the program nor
/// return or store an allocation into it: I/O (which frees only the I/O
/// statement state that _FortranAioBegin* allocated and
/// _FortranAioEndIoStatement releases), FLUSH, the scalar character
/// inquiries and comparison, and MOD/MODULO.
bool isFlangRuntimeNoFree(llvm::StringRef name);

bool isNoEscapingAllocation(const llvm::Function *F);
static inline bool isNoEscapingAllocation(const llvm::CallBase *call) {
  auto AttrList =
      call->getAttributes().getAttributes(llvm::AttributeList::FunctionIndex);
  if (AttrList.hasAttribute("enzyme_no_escaping_allocation"))
    return true;
  if (auto F = getFunctionFromCall(call)) {
    auto res = isNoEscapingAllocation(F);
    // if (!res && F->empty()) {
    //    llvm::errs() << "  may escape:" << *call << "\n";
    //}
    return res;
  }
  return false;
}

bool attributeKnownFunctions(llvm::Function &F);

llvm::Constant *getUndefinedValueForType(llvm::Module &M, llvm::Type *T,
                                         bool forceZero = false);

llvm::Value *SanitizeDerivatives(llvm::Value *val, llvm::Value *toset,
                                 llvm::IRBuilder<> &BuilderM,
                                 llvm::Value *mask = nullptr);

static inline llvm::Value *CreateSelect(llvm::IRBuilder<> &Builder2,
                                        llvm::Value *cmp, llvm::Value *tval,
                                        llvm::Value *fval,
                                        const llvm::Twine &Name = "") {
  if (auto cmpi = llvm::dyn_cast<llvm::ConstantInt>(cmp)) {
    if (cmpi->isZero())
      return fval;
    else
      return tval;
  }
  return Builder2.CreateSelect(cmp, tval, fval, Name);
}

static inline llvm::Value *checkedMul(bool strongZero,
                                      llvm::IRBuilder<> &Builder2,
                                      llvm::Value *idiff, llvm::Value *pres,
                                      const llvm::Twine &Name = "") {
  llvm::Value *res = Builder2.CreateFMul(idiff, pres, Name);
  if (strongZero) {
    llvm::Value *zero = llvm::Constant::getNullValue(idiff->getType());
    if (auto C = llvm::dyn_cast<llvm::ConstantFP>(pres))
      if (!C->isInfinity() && !C->isNaN())
        return res;
    res = Builder2.CreateSelect(Builder2.CreateFCmpOEQ(idiff, zero), zero, res);
  }
  return res;
}
static inline llvm::Value *checkedDiv(bool strongZero,
                                      llvm::IRBuilder<> &Builder2,
                                      llvm::Value *idiff, llvm::Value *pres,
                                      const llvm::Twine &Name = "") {
  llvm::Value *res = Builder2.CreateFDiv(idiff, pres, Name);
  if (strongZero) {
    llvm::Value *zero = llvm::Constant::getNullValue(idiff->getType());
    if (auto C = llvm::dyn_cast<llvm::ConstantFP>(pres))
      if (!C->isZero() && !C->isNaN())
        return res;
    res = Builder2.CreateSelect(Builder2.CreateFCmpOEQ(idiff, zero), zero, res);
  }
  return res;
}

/// Bits of the integer value V that are zero by construction, whatever the
/// values of its operands: the high bits of a zext and the low bits of a shl by
/// a constant. The shadow of V is computed by the same zext or shl of the
/// shadow of the operand, so these bits are zero in the shadow as well. Returns
/// an empty mask otherwise.
static inline llvm::APInt structurallyZeroBits(const llvm::Value *V) {
  auto IT = llvm::dyn_cast<llvm::IntegerType>(V->getType());
  if (!IT)
    return llvm::APInt();
  unsigned bits = IT->getBitWidth();
  if (auto ZE = llvm::dyn_cast<llvm::ZExtInst>(V)) {
    unsigned from = ZE->getOperand(0)->getType()->getScalarSizeInBits();
    return llvm::APInt::getHighBitsSet(bits, bits - from);
  }
  if (auto BO = llvm::dyn_cast<llvm::BinaryOperator>(V))
    if (BO->getOpcode() == llvm::Instruction::Shl)
      if (auto CI = llvm::dyn_cast<llvm::ConstantInt>(BO->getOperand(1)))
        if (CI->getValue().ult(bits))
          return llvm::APInt::getLowBitsSet(bits, CI->getZExtValue());
  return llvm::APInt(bits, 0);
}

/// Whether `or` of V0 and V1 only combines disjoint bit fields that are zero by
/// construction (e.g. two floats packed into one integer by zext, shl and or).
/// The shadows of such an `or` are then combined by `or` as well.
static inline bool isStructurallyDisjointOr(const llvm::Value *V0,
                                            const llvm::Value *V1) {
  auto m0 = structurallyZeroBits(V0);
  auto m1 = structurallyZeroBits(V1);
  if (m0.getBitWidth() == 0 || m0.getBitWidth() != m1.getBitWidth())
    return false;
  return (m0 | m1).isAllOnes();
}

static inline bool containsOnlyAtMostTopBit(const llvm::Value *V,
                                            llvm::Type *FT,
                                            const llvm::DataLayout &dl,
                                            llvm::Type **vFT = nullptr) {
  using namespace llvm;
  if (!V)
    return false;
  if (auto CI = dyn_cast_or_null<ConstantInt>(V)) {
    if (CI->isZero()) {
      if (vFT)
        *vFT = FT;
      return true;
    }
    if (dl.getTypeSizeInBits(FT) == dl.getTypeSizeInBits(CI->getType())) {
      if (CI->isNegative() && CI->isMinValue(/*signed*/ true)) {
        if (vFT)
          *vFT = FT;
        return true;
      }
    }
  }
  if (auto CV = dyn_cast_or_null<ConstantVector>(V)) {
    bool legal = true;
    for (size_t i = 0, end = CV->getNumOperands(); i < end; ++i) {
      legal &= containsOnlyAtMostTopBit(CV->getOperand(i), FT, dl);
    }
    if (legal && vFT) {
#if LLVM_VERSION_MAJOR >= 12
      *vFT = VectorType::get(FT, CV->getType()->getElementCount());
#else
      *vFT = VectorType::get(FT, CV->getType()->getNumElements());
#endif
    }
    return legal;
  }

  if (auto CV = dyn_cast_or_null<ConstantDataVector>(V)) {
    bool legal = true;
    for (size_t i = 0, end = CV->getNumElements(); i < end; ++i) {
      auto CI = CV->getElementAsAPInt(i);
#if LLVM_VERSION_MAJOR > 16
      if (CI.isZero())
        continue;
#else
      if (CI.isNullValue())
        continue;
#endif
      if (dl.getTypeSizeInBits(FT) !=
          dl.getTypeSizeInBits(CV->getElementType())) {
        legal = false;
        break;
      }
      if (!CI.isMinSignedValue()) {
        legal = false;
        break;
      }
    }
    if (legal && vFT) {
#if LLVM_VERSION_MAJOR >= 12
      *vFT = VectorType::get(FT, CV->getType()->getElementCount());
#else
      *vFT = VectorType::get(FT, CV->getType()->getNumElements());
#endif
    }
    return legal;
  }
  if (auto BO = dyn_cast<BinaryOperator>(V)) {
    if (BO->getOpcode() == Instruction::And) {
      for (size_t i = 0; i < 2; i++) {
        if (containsOnlyAtMostTopBit(BO->getOperand(i), FT, dl))
          return true;
      }
      return false;
    }
  }
  return false;
}

void addValueToCache(llvm::Value *arg, bool cache_arg, llvm::Type *ty,
                     llvm::SmallVectorImpl<llvm::Value *> &cacheValues,
                     llvm::IRBuilder<> &BuilderZ, const llvm::Twine &name = "");

llvm::Value *load_if_ref(llvm::IRBuilder<> &B, llvm::Type *intType,
                         llvm::Value *V, bool byRef);

/// Emit Y = beta * Y + alpha * X for the m x n matrices X and Y, for the BLAS
/// library called by \p calledName.
/// \p args are [layout or handle,] m, n, [alpha, X, ldx,] [beta,] Y, ldy
/// [, Z, ldz], where Y is only scaled if X is left out, and Y is not scaled
/// if beta is left out. With the cuBLAS C API the result is stored to Z rather
/// than to Y if Z is given.
void callMatAxpby(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Emit y = beta * y for the n elements of the vector y with increment incy,
/// for the BLAS library called by \p calledName. Unlike scal, this clears y
/// without reading it if beta is zero, and scales it if incy is negative.
/// \p args are [handle,] n, beta, y, incy.
void callVecScal(llvm::IRBuilder<> &B, BlasInfo blas,
                 llvm::StringRef calledName, llvm::Type *blasFPType,
                 llvm::Type *blasIntType, llvm::Type *vecType,
                 llvm::ArrayRef<llvm::Value *> args,
                 llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                 llvm::Value *cond = nullptr);

/// Subtract alpha * x_i * dy_i from the i-th diagonal element of the packed
/// symmetric matrix dAP, removing the diagonal double-counting from spr2.
/// \p args are [layout,] uplo, n, alpha, x, incx, dy, incy, dAP.
void callSpmvDiagUpdate(llvm::IRBuilder<> &B, BlasInfo blas,
                        llvm::StringRef calledName, llvm::Type *blasFPType,
                        llvm::Type *blasIntType, llvm::Type *vecType,
                        llvm::ArrayRef<llvm::Value *> args,
                        llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                        llvm::Value *cond = nullptr);

/// Emit dB += alpha * op(tri(dA)) * B if side is left, and
/// dB += alpha * B * op(tri(dA)) otherwise, where tri(dA) is the triangle of dA
/// that uplo selects, without its diagonal if diag is unit.
/// \p args are [layout or handle,] side, uplo, trans, diag, m, n, alpha, dA,
/// lda, B, ldb, dB, lddb.
void callTriMatMulAdd(llvm::IRBuilder<> &B, BlasInfo blas,
                      llvm::StringRef calledName, llvm::Type *blasFPType,
                      llvm::Type *blasIntType, llvm::Type *vecType,
                      llvm::ArrayRef<llvm::Value *> args,
                      llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                      llvm::Value *cond = nullptr);

/// Emit dx += alpha * op(tri(dA)) * x, where tri(dA) is the triangle of dA that
/// uplo selects, without its diagonal if diag is unit.
/// \p args are [layout or handle,] uplo, trans, diag, n, alpha, dA, lda, x,
/// incx, dx, incdx.
void callTriVecMulAdd(llvm::IRBuilder<> &B, BlasInfo blas,
                      llvm::StringRef calledName, llvm::Type *blasFPType,
                      llvm::Type *blasIntType, llvm::Type *vecType,
                      llvm::ArrayRef<llvm::Value *> args,
                      llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                      llvm::Value *cond = nullptr);

/// Emit dA += alpha * tri(u * v^T) if trans is normal, and
/// dA += alpha * tri(v * u^T) otherwise, accumulating into the uplo triangle of
/// dA and skipping the diagonal if diag is unit.
/// \p args are [layout or handle,] uplo, trans, diag, n, alpha, u, incu, v,
/// incv, dA, ldda.
void callTriRank1Update(llvm::IRBuilder<> &B, BlasInfo blas,
                        llvm::StringRef calledName, llvm::Type *blasFPType,
                        llvm::Type *blasIntType, llvm::Type *vecType,
                        llvm::ArrayRef<llvm::Value *> args,
                        llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                        llvm::Value *cond = nullptr);

/// Clear the part of the m x n matrix Y selected by uplo without reading it:
/// the upper or the lower trapezoid, or all of Y for any other uplo, as for
/// lacpy.
/// \p args are [layout,] uplo, m, n, Y, ldy.
void callMatZero(llvm::IRBuilder<> &B, BlasInfo blas,
                 llvm::StringRef calledName, llvm::Type *blasFPType,
                 llvm::Type *blasIntType, llvm::Type *vecType,
                 llvm::ArrayRef<llvm::Value *> args,
                 llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                 llvm::Value *cond = nullptr);

/// Reverse-mode adjoint for lacpy (B = uplo(A)): accumulates
/// uplo(dA) += uplo(dB) and clears uplo(dB) = 0 for the upper or lower
/// trapezoid (or full m x n matrix for any other uplo), handling Fortran,
/// CBLAS (row- and column-major), and cuBLAS.
/// \p args are [layout or handle,] uplo, m, n, dA, ldda, dB, lddb.
void callLacpyRev(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Emit tri(Y) = beta * tri(Y) + alpha * tri(X) for the triangle selected by
/// uplo of the n x n matrices X and Y, for the BLAS library called by
/// \p calledName.
/// \p args are [layout or handle,] uplo, n, [alpha, X, ldx,] [beta,] Y, ldy,
/// where Y is not scaled if beta is left out, and only scaled if alpha, X, and
/// ldx are left out. Scaling by a beta of zero clears tri(Y) without reading
/// it.
void callTriMatAxpby(llvm::IRBuilder<> &B, BlasInfo blas,
                     llvm::StringRef calledName, llvm::Type *blasFPType,
                     llvm::Type *blasIntType, llvm::Type *vecType,
                     llvm::ArrayRef<llvm::Value *> args,
                     llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                     llvm::Value *cond = nullptr);

/// Reverse-mode adjoint with respect to A for syrk:
/// updates dA += alpha * (dC + dC^T) * A (trans == 'N') or
/// dA += alpha * A * (dC + dC^T) (trans != 'N'), where dC is stored in its
/// uplo triangle. Doubles the diagonal of dC around symm and halves it back.
/// \p args are [layout or handle,] uplo, trans, n, k, alpha, A, lda, dC, lddc,
/// dA, ldda.
void callSyrkRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode adjoint with respect to A and B for trsm:
/// op(A) * X = alpha * B (side == 'L') or X * op(A) = alpha * B (side == 'R').
/// Solves dB := op(A)^{-T} * dB (or dB * op(A)^{-T}) in place, accumulates
/// dA -= tri(dB * X^T) (and transposed/right variants) into the uplo triangle
/// of dA (skipping the diagonal if diag is unit), and scales dB by alpha.
/// \p args are [layout or handle,] side, uplo, transa, transaT, diag, m, n,
/// alpha, A, lda, X, ldx, dB, lddb, dA, ldda.
void callTriSolveAdjA(llvm::IRBuilder<> &B, BlasInfo blas,
                      llvm::StringRef calledName, llvm::Type *blasFPType,
                      llvm::Type *blasIntType, llvm::Type *vecType,
                      llvm::ArrayRef<llvm::Value *> args,
                      llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                      llvm::Value *cond = nullptr);

/// Blocked triangular rank-k update for reverse-mode trmm/trtrs/trsm adjoints
/// w.r.t. A: accumulates alpha * op1 * op2 into the uplo triangle of dA
/// (skipping the diagonal if diag is unit). Uses a stack-allocated diagonal
/// tile (NB = 64) on host with a contiguous axpy fast path when p == 1.
/// \p args are [layout or handle,] side, uplo, transa, diag, m, n, alpha,
/// dB, lddb, B, ldb, dA, ldda.
void callTriRankKUpdate(llvm::IRBuilder<> &B, BlasInfo blas,
                        llvm::StringRef calledName, llvm::Type *blasFPType,
                        llvm::Type *blasIntType, llvm::Type *vecType,
                        llvm::ArrayRef<llvm::Value *> args,
                        llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                        llvm::Value *cond = nullptr);

/// Solve op(A) * X = B in place in B, dispatching to trsv when nrhs == 1 and
/// trsm otherwise.
/// \p args are [layout or handle,] uplo, trans, diag, n, nrhs, A, lda, B, ldb.
void callTriSolve(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Combined reverse-mode adjoint w.r.t. A and B for real Cholesky solve
/// (potrs): F F^T X = B (F = L or U^T), using post-primal X. Uses a 5 n^2 r
/// path with TriRankKUpdate (and trsv/trmv when nrhs == 1) when nrhs <= n, and
/// a 4 n^2 r + n^3 syr2k + trmm path when nrhs > n.
/// \p args are [layout or handle,] uplo, n, nrhs, A, lda, X, ldx, dB, lddb,
/// dA, ldda.
void callPotrsRev(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Forward-mode tangent for potrs (F F^H X = B, F = L for 'L' or U^H for 'U'),
/// called after the primal overwrites B with X:
/// dB := F^{-H} (F^{-1} (dB - dF (F^H X)) - dF^H X).
/// \p args are [layout or handle,] uplo, n, nrhs, A, lda, dA, ldda, X, ldx,
/// dB, lddb.
void callPotrsFwd(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Forward-mode tangent for Cholesky factorization (potrf): A = L L^H or U^H U.
/// Updates the uplo triangle of dA in place using a blocked Murray (2016)
/// algorithm (real and complex s/d/c/z), skipping execution when *info != 0.
/// \p args are [layout or handle,] uplo, n, A, lda, dA, ldda, info.
void callPotrfFwd(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode adjoint for real Cholesky factorization (potrf): A = L L^T or
/// U^T U. Updates the uplo triangle of dA in place using a blocked Murray
/// (2016) algorithm (triangle-only storage convention, zero heap allocation).
/// \p args are [layout or handle,] uplo, n, A, lda, dA, ldda.
void callPotrfRev(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

// julia_decl null means not julia decl, otherwise it is the integer type needed
// to cast to
llvm::Value *to_blas_callconv(llvm::IRBuilder<> &B, llvm::Value *V, bool byRef,
                              bool cublas, llvm::IntegerType *julia_decl,
                              llvm::IRBuilder<> &entryBuilder,
                              llvm::Twine const & = "");
llvm::Value *to_blas_fp_callconv(llvm::IRBuilder<> &B, llvm::Value *V,
                                 bool byRef, llvm::Type *julia_decl,
                                 llvm::IRBuilder<> &entryBuilder,
                                 llvm::Twine const & = "");

/// Create the BLAS floating-point constant `val` of type `fpType`. Complex
/// BLAS types are represented as `<2 x fp>` vectors holding `{re, im}`, for
/// which `ConstantFP::get` would splat `val` into both lanes and produce
/// `val + val*im`. Here the real lane holds `val` and the imaginary lane zero.
llvm::Constant *getBlasFPConstant(llvm::Type *fpType, double val);

/// Return an i1 checking whether BLAS scalar value \p val of type \p fpType
/// equals the real constant \p c (with imaginary part 0 for `<2 x fp>`).
llvm::Value *isBlasFPConst(llvm::IRBuilder<> &B, llvm::Type *fpType,
                           llvm::Value *val, double c);

/// Convert a complex value between `<2 x fp>` and a 2-element `{fp, fp}`
/// struct (used by C99/Fortran complex return ABIs). Returns \p val unchanged
/// when its type already matches \p targetTy.
llvm::Value *convertComplexReturn(llvm::IRBuilder<> &B, llvm::Value *val,
                                  llvm::Type *targetTy);

/// Return the complex conjugate of \p val if it is a `<2 x fp>` vector, and
/// \p val unchanged otherwise.
llvm::Value *emitBlasConj(llvm::IRBuilder<> &B, llvm::Value *val);

/// Conjugate a BLAS scalar argument (by value or by reference). Returns \p arg
/// unchanged for real types.
llvm::Value *emitBlasConjArg(llvm::IRBuilder<> &B, llvm::Type *fpType,
                             llvm::Value *arg, llvm::IRBuilder<> &entryBuilder,
                             const llvm::Twine &name = "conj");

/// Lift a real BLAS scalar argument to a complex `<2 x fp>` argument `{r, 0}`
/// in the target BLAS calling convention. Returns \p arg unchanged for real
/// BLAS types.
llvm::Value *emitBlasRealToComplexArg(llvm::IRBuilder<> &B, llvm::Type *fpType,
                                      llvm::Type *realFpType, llvm::Value *arg,
                                      bool byRefFloat, llvm::Type *blasFPType,
                                      llvm::IRBuilder<> &entryBuilder,
                                      const llvm::Twine &name = "to.complex");

/// Compute complex dot product `x^H * y` (when \p isConj) or `x^T * y`
/// (when !\p isConj), returning a `<2 x fp>` value.
/// \p args are [handle,] n, x, incx, y, incy.
llvm::Value *callDotC(llvm::IRBuilder<> &B, BlasInfo blas,
                      llvm::StringRef calledName, llvm::Type *blasFPType,
                      llvm::Type *blasIntType, llvm::Type *vecType,
                      llvm::ArrayRef<llvm::Value *> args,
                      llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                      bool isConj, llvm::Value *cond = nullptr);

/// Compute `Re(x^H * y)` for complex vectors, returning a scalar real value
/// (`float` or `double`).
/// \p args are [handle,] n, x, incx, y, incy.
llvm::Value *callRealDotC(llvm::IRBuilder<> &B, BlasInfo blas,
                          llvm::StringRef calledName, llvm::Type *blasFPType,
                          llvm::Type *blasIntType, llvm::Type *vecType,
                          llvm::ArrayRef<llvm::Value *> args,
                          llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                          llvm::Value *cond = nullptr);

/// Emit `y += alpha * conj(x)` for complex vectors.
/// \p args are [handle,] n, alpha, x, incx, y, incy.
void callConjAxpy(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Compute `t = x^T * y` (!isConj) or `t = x^H * y` (isConj) and write
/// `*res = t` when `accum == 0` or `*res += t` when `accum != 0`.
/// \p args are n, x, incx, y, incy, accum, res.
void callDotSubAddImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                       llvm::StringRef calledName, llvm::Type *blasFPType,
                       llvm::Type *blasIntType, llvm::Type *vecType,
                       llvm::ArrayRef<llvm::Value *> args,
                       llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                       bool isConj, llvm::Value *cond = nullptr);

/// Clear a single scalar output slot `*res = 0`.
/// \p args are [handle,] res.
void callScalarZero(llvm::IRBuilder<> &B, BlasInfo blas,
                    llvm::StringRef calledName, llvm::Type *blasFPType,
                    llvm::Type *blasIntType, llvm::Type *vecType,
                    llvm::ArrayRef<llvm::Value *> args,
                    llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                    llvm::Value *cond = nullptr);

/// Compute `y += alpha * op(A) * conj(x)` for complex matrices/vectors.
/// \p args are [layout/handle,] trans, m, n, alpha, A, lda, x, incx, y, incy.
void callConjGemv(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode complex `gemv` adjoint w.r.t. `A`.
/// \p args are [layout/handle,] transa, m, n, alpha, x, incx, dy, incy, dA,
/// ldda.
void callGemvRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode complex `gemv` adjoint w.r.t. `x`.
/// \p args are [layout/handle,] transa, m, n, alpha, A, lda, dy, incy, dx,
/// incx.
void callGemvRevX(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode complex `gemm` adjoint w.r.t. `A` (isArgA) or `B` (!isArgA).
/// \p args are [layout/handle,] transa, transb, m, n, k, alpha, other, ldother,
/// dC, lddc, dOut, ldout.
void callGemmRevImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                     llvm::StringRef calledName, llvm::Type *blasFPType,
                     llvm::Type *blasIntType, llvm::Type *vecType,
                     llvm::ArrayRef<llvm::Value *> args,
                     llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                     bool isArgA, llvm::Value *cond = nullptr);

/// Reverse-mode complex `trmv` (!isSolve) or `trsv` (isSolve) adjoint w.r.t.
/// `x`: dx := op(A)^H * dx or op(A)^{-H} * dx (handling trans in
/// {'N','T','C'}). \p args are [layout/handle,] uplo, trans, diag, n, A, lda,
/// dx, incdx.
void callTriVecRevXImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                        llvm::StringRef calledName, llvm::Type *blasFPType,
                        llvm::Type *blasIntType, llvm::Type *vecType,
                        llvm::ArrayRef<llvm::Value *> args,
                        llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                        bool isSolve, llvm::Value *cond = nullptr);

/// Reverse-mode complex `trmm` (!isSolve) or `trsm` (isSolve, A inactive)
/// adjoint w.r.t. `B`: dB := conj(alpha) * op(A)^{H or -H} * dB (or from
/// right). \p args are [layout/handle,] side, uplo, transa, diag, m, n, alpha,
/// A, lda, dB, lddb.
void callTriMatOpRevBImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                          llvm::StringRef calledName, llvm::Type *blasFPType,
                          llvm::Type *blasIntType, llvm::Type *vecType,
                          llvm::ArrayRef<llvm::Value *> args,
                          llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                          bool isSolve, llvm::Value *cond = nullptr);

/// Reverse-mode complex `trtrs` adjoint w.r.t. `B`:
/// dB := op(A)^{-H} * dB (handling trans in {'N', 'T', 'C'}).
/// \p args are [layout/handle,] uplo, trans, diag, n, nrhs, A, lda, dB, lddb.
void callTriSolveRevB(llvm::IRBuilder<> &B, BlasInfo blas,
                      llvm::StringRef calledName, llvm::Type *blasFPType,
                      llvm::Type *blasIntType, llvm::Type *vecType,
                      llvm::ArrayRef<llvm::Value *> args,
                      llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                      llvm::Value *cond = nullptr);

/// Zeroes the imaginary part of the diagonal of an n x n complex matrix (e.g.,
/// Hermitian output of herk/her2k/her/her2).
/// \p args are [layout/handle,] n, mat, ld.
void callHermZeroDiagImag(llvm::IRBuilder<> &B, BlasInfo blas,
                          llvm::StringRef calledName, llvm::Type *blasFPType,
                          llvm::Type *blasIntType, llvm::Type *vecType,
                          llvm::ArrayRef<llvm::Value *> args,
                          llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                          llvm::Value *cond = nullptr);

/// Complex reverse-mode `symv` adjoint w.r.t. symmetric `A`:
/// dA_{ii} += conj(alpha)*conj(x_i)*dy_i,
/// dA_{ij} += conj(alpha)*(conj(x_j)*dy_i + conj(x_i)*dy_j) for i != j in uplo.
/// \p args are [layout/handle,] uplo, n, alpha, x, incx, dy, incy, dA, ldda.
void callSymvRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Complex reverse-mode `spmv` adjoint w.r.t. packed symmetric `ap`.
/// \p args are [layout,] uplo, n, alpha, x, incx, dy, incy, dap.
void callSpmvRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Complex reverse-mode `symv` (!isPacked) or `spmv` (isPacked) adjoint w.r.t.
/// `x`: dx += conj(alpha * A * conj(dy)).
/// \p args are [layout/handle,] uplo, n, alpha, A[, lda], dy, incy, dx, incdx.
void callSymVecRevXImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                        llvm::StringRef calledName, llvm::Type *blasFPType,
                        llvm::Type *blasIntType, llvm::Type *vecType,
                        llvm::ArrayRef<llvm::Value *> args,
                        llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                        bool isPacked, llvm::Value *cond = nullptr);

/// Reverse-mode `hemv` adjoint w.r.t. Hermitian `A` via `her2` with diagonal
/// preservation (halving the real update and preserving Im(dA_ii)).
/// \p args are [layout/handle,] uplo, n, alpha, x, incx, dy, incy, dA, ldda.
void callHemvRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode `hpmv` adjoint w.r.t. packed Hermitian `ap` via `hpr2` with
/// diagonal preservation.
/// \p args are [layout/handle,] uplo, n, alpha, x, incx, dy, incy, dap.
void callHpmvRevA(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode `her`/`her2` vector adjoint:
/// dx += alpha * herm_doubled(dA) * v, doubling Re(diag(dA)) around `hemv`.
/// \p args are [layout/handle,] uplo, n, alpha, dA, ldda, v, incv, dx, incdx.
void callHerRevX(llvm::IRBuilder<> &B, BlasInfo blas,
                 llvm::StringRef calledName, llvm::Type *blasFPType,
                 llvm::Type *blasIntType, llvm::Type *vecType,
                 llvm::ArrayRef<llvm::Value *> args,
                 llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                 llvm::Value *cond = nullptr);

/// Reverse-mode `her` (!isHer2, real scalar) or `her2` (isHer2, complex scalar)
/// adjoint w.r.t. `alpha`.
/// \p args are [layout/handle,] uplo, n, dA, ldda, x, incx[, y, incy].
llvm::Value *callHerRevAlphaImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                                 llvm::StringRef calledName,
                                 llvm::Type *blasFPType,
                                 llvm::Type *blasIntType, llvm::Type *vecType,
                                 llvm::ArrayRef<llvm::Value *> args,
                                 llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                                 bool isHer2, llvm::Value *cond = nullptr);

/// Reverse-mode complex `symm` (!isHerm) or `hemm` (isHerm) adjoint w.r.t. `A`
/// via `syr2k`/`her2k` with diagonal preservation.
/// \p args are [layout/handle,] side, uplo, m, n, alpha, B, ldb, dC, lddc,
/// dA, ldda.
void callSymHermMatRevAImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                            llvm::StringRef calledName, llvm::Type *blasFPType,
                            llvm::Type *blasIntType, llvm::Type *vecType,
                            llvm::ArrayRef<llvm::Value *> args,
                            llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                            bool isHerm, llvm::Value *cond = nullptr);

/// Complex reverse-mode `symm` adjoint w.r.t. `B`:
/// dB += conj(alpha * op_symm(A, conj(dC))).
/// \p args are [layout/handle,] side, uplo, m, n, alpha, A, lda, dC, lddc,
/// dB, lddb.
void callSymmRevB(llvm::IRBuilder<> &B, BlasInfo blas,
                  llvm::StringRef calledName, llvm::Type *blasFPType,
                  llvm::Type *blasIntType, llvm::Type *vecType,
                  llvm::ArrayRef<llvm::Value *> args,
                  llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                  llvm::Value *cond = nullptr);

/// Reverse-mode `herk`/`her2k` matrix adjoint via `hemm` with doubled real
/// diagonal of `dC`.
/// \p args are [layout/handle,] uplo, trans, n, k, alpha, X, ldx, dC, lddc,
/// dY, lddy.
void callHermRankKRevImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                          llvm::StringRef calledName, llvm::Type *blasFPType,
                          llvm::Type *blasIntType, llvm::Type *vecType,
                          llvm::ArrayRef<llvm::Value *> args,
                          llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                          llvm::StringRef helperName, unsigned alphaConjMode,
                          llvm::Value *cond = nullptr);

/// Triangular Frobenius inner product over the `uplo` triangle of n x n
/// matrices (`hermDiag` uses real-only diagonal products and returns real).
/// \p args are [layout/handle,] uplo, n, A, lda, B.
llvm::Value *
callTriInnerProdImpl(llvm::IRBuilder<> &B, BlasInfo blas,
                     llvm::StringRef calledName, llvm::Type *blasFPType,
                     llvm::Type *blasIntType, llvm::Type *vecType,
                     llvm::ArrayRef<llvm::Value *> args,
                     llvm::ArrayRef<llvm::OperandBundleDef> bundles,
                     bool hermDiag, llvm::Value *cond = nullptr);

/// Reverse-mode `syrk`/`syr2k`/`herk`/`her2k` scalar `alpha` adjoint via an
/// O(nk) temporary.
/// \p args are [layout/handle,] uplo, trans, n, k, A, lda[, B, ldb], dC, lddc.
llvm::Value *callRankKRevAlphaImpl(
    llvm::IRBuilder<> &B, BlasInfo blas, llvm::StringRef calledName,
    llvm::Type *blasFPType, llvm::Type *blasIntType, llvm::Type *vecType,
    llvm::ArrayRef<llvm::Value *> args,
    llvm::ArrayRef<llvm::OperandBundleDef> bundles, llvm::StringRef helperName,
    bool isHerm, bool isRank2K, llvm::Value *cond = nullptr);

static inline bool isKnownFalse(llvm::Value *V) {
  auto *CI = llvm::dyn_cast_or_null<llvm::ConstantInt>(V);
  return CI && CI->isZero();
}

static inline bool isKnownTrue(llvm::Value *V) {
  auto *CI = llvm::dyn_cast_or_null<llvm::ConstantInt>(V);
  return CI && CI->isOne();
}

static inline llvm::Value *andCond(llvm::IRBuilder<> &B, llvm::Value *A,
                                   llvm::Value *BVal) {
  if (auto *CA = llvm::dyn_cast<llvm::ConstantInt>(A))
    return CA->isOne() ? BVal : A;
  if (auto *CB = llvm::dyn_cast<llvm::ConstantInt>(BVal))
    return CB->isOne() ? A : BVal;
  return A == BVal ? A : B.CreateAnd(A, BVal);
}

static inline llvm::Value *orCond(llvm::IRBuilder<> &B, llvm::Value *A,
                                  llvm::Value *BVal) {
  if (auto *CA = llvm::dyn_cast<llvm::ConstantInt>(A))
    return CA->isOne() ? A : BVal;
  if (auto *CB = llvm::dyn_cast<llvm::ConstantInt>(BVal))
    return CB->isOne() ? BVal : A;
  return A == BVal ? A : B.CreateOr(A, BVal);
}

static inline llvm::Value *notCond(llvm::IRBuilder<> &B, llvm::Value *A) {
  if (auto *CA = llvm::dyn_cast<llvm::ConstantInt>(A))
    return B.getInt1(CA->isZero());
  return B.CreateNot(A);
}

/// Emit a call to \p callee guarded by an AlwaysInline helper when \p cond is a
/// non-constant i1, avoiding splitting the caller's basic block mid-forward-
/// pass. Returns the call result (or null/zero when \p cond is false for
/// non-void callees). Emits a direct call when \p cond is null or constant 1.
llvm::Value *callIfBlasCond(llvm::IRBuilder<> &B, llvm::Value *cond,
                            llvm::FunctionCallee callee, llvm::StringRef tag,
                            llvm::ArrayRef<llvm::Value *> args,
                            llvm::ArrayRef<llvm::OperandBundleDef> bundles);

/// Store \p val into \p ptr with \p align when \p cond holds, using an
/// AlwaysInline helper if \p cond is dynamic so the caller's basic block is
/// not split mid-forward-pass.
void storeIfBlasCond(llvm::IRBuilder<> &B, llvm::Value *cond, llvm::Value *val,
                     llvm::Value *ptr, llvm::Align align);

/// Return an i1 that is true unless \p alpha (and, if non-null, \p dalpha)
/// equals zero (preserving IEEE NaN comparisons without fast-math flags).
llvm::Value *isBlasFPNonZero(llvm::IRBuilder<> &B, llvm::Type *fpType,
                             llvm::Type *blasFPType, llvm::Value *alpha,
                             llvm::Value *dalpha);

llvm::Value *get_cached_mat_width(llvm::IRBuilder<> &B,
                                  llvm::ArrayRef<llvm::Value *> trans,
                                  llvm::Value *arg_ld, llvm::Value *dim_1,
                                  llvm::Value *dim_2, bool cacheMat, bool byRef,
                                  bool cublas, llvm::Value *layout = nullptr);

template <typename T>
static inline void append(llvm::SmallVectorImpl<T> &vec) {}
template <typename T, typename... T2>
static inline void append(llvm::SmallVectorImpl<T> &vec, llvm::ArrayRef<T> vals,
                          T2 &&...ts) {
  vec.append(vals.begin(), vals.end());
  append(vec, std::forward<T2>(ts)...);
}
template <typename... T>
static inline llvm::SmallVector<llvm::Value *, 1> concat_values(T &&...t) {
  llvm::SmallVector<llvm::Value *, 1> res;
  append(res, std::forward<T>(t)...);
  return res;
}

llvm::Value *is_normal(llvm::IRBuilder<> &B, llvm::Value *trans, bool byRef,
                       bool cublas);
llvm::Value *is_conj_trans(llvm::IRBuilder<> &B, llvm::Value *trans, bool byRef,
                           bool cublas);
llvm::Value *is_left(llvm::IRBuilder<> &B, llvm::Value *side, bool byRef,
                     bool cublas);
llvm::Value *is_lower(llvm::IRBuilder<> &B, llvm::Value *uplo, bool byRef,
                      bool cublas);
llvm::Value *is_nonunit(llvm::IRBuilder<> &B, llvm::Value *uplo, bool byRef,
                        bool cublas);

llvm::Value *lookup_with_layout(llvm::IRBuilder<> &B, llvm::Type *fpType,
                                llvm::Value *layout, llvm::Value *base,
                                llvm::Value *lda, llvm::Value *row,
                                llvm::Value *col);

// first one assume V is an Integer
llvm::Value *transpose(std::string floatType, llvm::IRBuilder<> &B,
                       llvm::Value *V, bool cublas);
// secon one assume V is an Integer or a ptr to an int (depends on byRef)
llvm::Value *transpose(std::string floatType, llvm::IRBuilder<> &B,
                       llvm::Value *V, bool byRef, bool cublas,
                       llvm::IntegerType *IT, llvm::IRBuilder<> &entryBuilder,
                       const llvm::Twine &name);
llvm::SmallVector<llvm::Value *, 1>
get_blas_row(llvm::IRBuilder<> &B, llvm::ArrayRef<llvm::Value *> trans,
             llvm::ArrayRef<llvm::Value *> row,
             llvm::ArrayRef<llvm::Value *> col, bool byRef, bool cublas);

llvm::SmallVector<llvm::Value *, 1>
get_blas_row(llvm::IRBuilder<> &B, llvm::ArrayRef<llvm::Value *> trans,
             bool byRef, bool cublas);

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-variable"
#else
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif

// Parameter attributes from the original function/call that
// we should preserve on the primal of the derivative code.
static inline llvm::Attribute::AttrKind PrimalParamAttrsToPreserve[] = {
  llvm::Attribute::AttrKind::ReadOnly,
  llvm::Attribute::AttrKind::WriteOnly,
  llvm::Attribute::AttrKind::ZExt,
  llvm::Attribute::AttrKind::SExt,
  llvm::Attribute::AttrKind::InReg,
  llvm::Attribute::AttrKind::ByVal,
#if LLVM_VERSION_MAJOR >= 12
  llvm::Attribute::AttrKind::ByRef,
#endif
  llvm::Attribute::AttrKind::Preallocated,
  llvm::Attribute::AttrKind::InAlloca,
#if LLVM_VERSION_MAJOR >= 13
  llvm::Attribute::AttrKind::ElementType,
#endif
#if LLVM_VERSION_MAJOR >= 15
  llvm::Attribute::AttrKind::AllocAlign,
#endif
  llvm::Attribute::AttrKind::NoFree,
  llvm::Attribute::AttrKind::Alignment,
  llvm::Attribute::AttrKind::StackAlignment,
#if LLVM_VERSION_MAJOR >= 20
  llvm::Attribute::AttrKind::Captures,
#else
  llvm::Attribute::AttrKind::NoCapture,
#endif
  llvm::Attribute::AttrKind::ReadNone
};

// Parameter attributes from the original function/call that
// we should preserve on the shadow of the derivative code.
// Note that this will not occur on vectore > 1.
static inline llvm::Attribute::AttrKind ShadowParamAttrsToPreserve[] = {
  llvm::Attribute::AttrKind::ZExt,
  llvm::Attribute::AttrKind::SExt,
#if LLVM_VERSION_MAJOR >= 13
  llvm::Attribute::AttrKind::ElementType,
#endif
  llvm::Attribute::AttrKind::NoFree,
  llvm::Attribute::AttrKind::Alignment,
  llvm::Attribute::AttrKind::StackAlignment,
#if LLVM_VERSION_MAJOR >= 20
  llvm::Attribute::AttrKind::Captures,
#else
  llvm::Attribute::AttrKind::NoCapture,
#endif
  llvm::Attribute::AttrKind::ReadNone,
};
#ifdef __clang__
#pragma clang diagnostic pop
#else
#pragma GCC diagnostic pop
#endif

static inline llvm::Function *
getIntrinsicDeclaration(llvm::Module *M, llvm::Intrinsic::ID id,
                        llvm::ArrayRef<llvm::Type *> Tys = {}) {
#if LLVM_VERSION_MAJOR >= 20
  return llvm::Intrinsic::getOrInsertDeclaration(M, id, Tys);
#else
  return llvm::Intrinsic::getDeclaration(M, id, Tys);
#endif
}

static inline llvm::Instruction *getFirstNonPHI(llvm::BasicBlock *B) {
#if LLVM_VERSION_MAJOR >= 18
  // NOLINTNEXTLINE(enzyme-first-non-phi): this is the wrapper
  return &*B->getFirstNonPHIIt();
#else
  // NOLINTNEXTLINE(enzyme-first-non-phi): this is the wrapper
  return B->getFirstNonPHI();
#endif
}

// LLVM 24 dropped the llvm::Instruction* overloads of insertBefore and
// moveBefore in favour of ones taking a position in the instruction list.
static inline void insertBeforeInst(llvm::Instruction *I,
                                    llvm::Instruction *Before) {
#if LLVM_VERSION_MAJOR >= 24
  I->insertBefore(Before->getIterator());
#else
  I->insertBefore(Before);
#endif
}

static inline void moveBeforeInst(llvm::Instruction *I,
                                  llvm::Instruction *Before) {
#if LLVM_VERSION_MAJOR >= 24
  I->moveBefore(Before->getIterator());
#else
  I->moveBefore(Before);
#endif
}

static inline llvm::Instruction *getFirstNonPHIOrDbg(llvm::BasicBlock *B) {
#if LLVM_VERSION_MAJOR >= 24
  // NOLINTNEXTLINE(enzyme-first-non-phi): this is the wrapper
  return &*B->getFirstNonPHIOrPseudoProbe();
#elif LLVM_VERSION_MAJOR >= 20
  // NOLINTNEXTLINE(enzyme-first-non-phi): this is the wrapper
  return &*B->getFirstNonPHIOrDbg();
#else
  // NOLINTNEXTLINE(enzyme-first-non-phi): this is the wrapper
  return B->getFirstNonPHIOrDbg();
#endif
}

static inline llvm::Instruction *
getFirstNonPHIOrDbgOrLifetime(llvm::BasicBlock *B) {
#if LLVM_VERSION_MAJOR >= 24
  return &*B->getFirstNonPHIOrLifetime();
#elif LLVM_VERSION_MAJOR >= 20
  return &*B->getFirstNonPHIOrDbgOrLifetime();
#else
  return B->getFirstNonPHIOrDbgOrLifetime();
#endif
}

static inline void addCallSiteNoCapture(llvm::CallBase *call, size_t idx) {
#if LLVM_VERSION_MAJOR > 20
  call->addParamAttr(
      idx, llvm::Attribute::get(call->getContext(), llvm::Attribute::Captures,
                                llvm::CaptureInfo::none().toIntValue()));
#else
  call->addParamAttr(idx, llvm::Attribute::NoCapture);
#endif
}

static inline void addFunctionNoCapture(llvm::Function *call, size_t idx) {
#if LLVM_VERSION_MAJOR > 20
  call->addParamAttr(
      idx, llvm::Attribute::get(call->getContext(), llvm::Attribute::Captures,
                                llvm::CaptureInfo::none().toIntValue()));
#else
  call->addParamAttr(idx, llvm::Attribute::NoCapture);
#endif
}

[[nodiscard]] static inline llvm::AttributeList
addFunctionNoCapture(llvm::LLVMContext &ctx, llvm::AttributeList list,
                     size_t idx) {
  unsigned idxs = {(unsigned)idx};
#if LLVM_VERSION_MAJOR > 20
  return list.addParamAttribute(
      ctx, idxs,
      llvm::Attribute::get(ctx, llvm::Attribute::Captures,
                           llvm::CaptureInfo::none().toIntValue()));
#else
  return list.addParamAttribute(ctx, idxs, llvm::Attribute::NoCapture);
#endif
}

static inline llvm::Type *getSubType(llvm::Type *T) { return T; }

template <typename Arg1, typename... Args>
static inline llvm::Type *getSubType(llvm::Type *T, Arg1 i, Args... args) {
  if (auto AT = llvm::dyn_cast<llvm::ArrayType>(T))
    return getSubType(AT->getElementType(), args...);
  if (auto VT = llvm::dyn_cast<llvm::VectorType>(T))
    return getSubType(VT->getElementType(), args...);
  if (auto ST = llvm::dyn_cast<llvm::StructType>(T)) {
    assert((int)i != -1);
    return getSubType(ST->getElementType(i), args...);
  }
  llvm::errs() << *T << "\n";
  llvm_unreachable("unknown subtype");
}

enum AddressSpace {
  Generic = 0,
  Tracked = 10,
  Derived = 11,
  CalleeRooted = 12,
  Loaded = 13,
  FirstSpecial = Tracked,
  LastSpecial = Loaded,
};
struct CountTrackedPointers {
  unsigned count = 0;
  bool all = true;
  bool derived = false;
  CountTrackedPointers(llvm::Type *T);
};
static inline bool isSpecialPtr(llvm::Type *Ty) {
  llvm::PointerType *PTy = llvm::dyn_cast<llvm::PointerType>(Ty);
  if (!PTy)
    return false;
  unsigned AS = PTy->getAddressSpace();
  return AddressSpace::FirstSpecial <= AS && AS <= AddressSpace::LastSpecial;
}

#if LLVM_VERSION_MAJOR >= 20
bool collectOffset(
    llvm::GEPOperator *gep, const llvm::DataLayout &DL, unsigned BitWidth,
    llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> &VariableOffsets,
    llvm::APInt &ConstantOffset);
#else
bool collectOffset(llvm::GEPOperator *gep, const llvm::DataLayout &DL,
                   unsigned BitWidth,
                   llvm::MapVector<llvm::Value *, llvm::APInt> &VariableOffsets,
                   llvm::APInt &ConstantOffset);
#endif

llvm::CallInst *createIntrinsicCall(llvm::IRBuilderBase &B,
                                    llvm::Intrinsic::ID ID, llvm::Type *RetTy,
                                    llvm::ArrayRef<llvm::Value *> Args,
                                    llvm::Instruction *FMFSource = nullptr,
                                    const llvm::Twine &Name = "");

bool isNVLoad(const llvm::Value *V);

//! Check if value if b captured after definition before executing inst.
//! If checkLoadCaptured != 0, also consider catpures of any loads of the value
//! as a capture (for the number of loads set). With TLI, passing the value to
//! a deallocation function is not a capture.
bool notCapturedBefore(llvm::Value *V, llvm::Instruction *inst,
                       size_t checkLoadCaptured,
                       llvm::Instruction *startinst = nullptr,
                       llvm::TargetLibraryInfo *TLI = nullptr);

//! Check if value if b captured
bool notCaptured(llvm::Value *V, llvm::TargetLibraryInfo *TLI = nullptr);

// Return true if guaranteed not to alias
// Return false if guaranteed to alias [with possible offset depending on flag].
// Return {} if no information is given.
#if LLVM_VERSION_MAJOR >= 16
std::optional<bool>
#else
llvm::Optional<bool>
#endif
arePointersGuaranteedNoAlias(llvm::TargetLibraryInfo &TLI, llvm::AAResults &AA,
                             llvm::DominatorTree &DT, llvm::LoopInfo &LI,
                             llvm::Value *op0, llvm::Value *op1,
                             bool offsetAllowed = false);

/// MPI routines recognized by Enzyme, keyed by their lowercase,
/// underscore-free base name and mapped to the canonical C name (without the
/// profiling "P" prefix).
static const std::pair<const char *, const char *> KnownMPIFunctions[] = {
    {"abort", "MPI_Abort"},
    {"allgather", "MPI_Allgather"},
    {"allreduce", "MPI_Allreduce"},
    {"barrier", "MPI_Barrier"},
    {"bcast", "MPI_Bcast"},
    {"brecv", "MPI_Brecv"},
    {"bsend", "MPI_Bsend"},
    {"comm_accept", "MPI_Comm_accept"},
    {"comm_call_errhandler", "MPI_Comm_call_errhandler"},
    {"comm_compare", "MPI_Comm_compare"},
    {"comm_connect", "MPI_Comm_connect"},
    {"comm_create", "MPI_Comm_create"},
    {"comm_create_errhandler", "MPI_Comm_create_errhandler"},
    {"comm_create_group", "MPI_Comm_create_group"},
    {"comm_disconnect", "MPI_Comm_disconnect"},
    {"comm_dup", "MPI_Comm_dup"},
    {"comm_free", "MPI_Comm_free"},
    {"comm_get_info", "MPI_Comm_get_info"},
    {"comm_get_name", "MPI_Comm_get_name"},
    {"comm_get_parent", "MPI_Comm_get_parent"},
    {"comm_idup", "MPI_Comm_idup"},
    {"comm_join", "MPI_Comm_join"},
    {"comm_rank", "MPI_Comm_rank"},
    {"comm_remote_size", "MPI_Comm_remote_size"},
    {"comm_set_info", "MPI_Comm_set_info"},
    {"comm_set_name", "MPI_Comm_set_name"},
    {"comm_size", "MPI_Comm_size"},
    {"comm_spawn", "MPI_Comm_spawn"},
    {"comm_spawn_multiple", "MPI_Comm_spawn_multiple"},
    {"comm_split", "MPI_Comm_split"},
    {"finalize", "MPI_Finalize"},
    {"gather", "MPI_Gather"},
    {"get_count", "MPI_Get_count"},
    {"get_processor_name", "MPI_Get_processor_name"},
    {"graph_create", "MPI_Graph_create"},
    {"init", "MPI_Init"},
    {"intercomm_create", "MPI_Intercomm_create"},
    {"irecv", "MPI_Irecv"},
    {"isend", "MPI_Isend"},
    {"op_create", "MPI_Op_create"},
    {"probe", "MPI_Probe"},
    {"recv", "MPI_Recv"},
    {"reduce", "MPI_Reduce"},
    {"reduce_scatter_block", "MPI_Reduce_scatter_block"},
    {"scatter", "MPI_Scatter"},
    {"send", "MPI_Send"},
    {"ssend", "MPI_Ssend"},
    {"test", "MPI_Test"},
    {"type_size", "MPI_Type_size"},
    {"wait", "MPI_Wait"},
    {"waitall", "MPI_Waitall"},
    {"wtime", "MPI_Wtime"},
};

/// Canonicalize the name of an MPI routine across calling conventions: both
/// the C convention ("MPI_Recv", "PMPI_Recv") and common Fortran ABI
/// manglings ("mpi_recv_", "mpi_recv__", "pmpi_recv_", "MPI_RECV", ...) map
/// to the canonical C name without profiling prefix (e.g. "MPI_Recv").
/// Returns an empty StringRef if the name is not a known MPI routine.
static inline llvm::StringRef canonicalizeMPIName(llvm::StringRef Name) {
  llvm::StringRef Base = Name;
  if (!Base.consume_front_insensitive("pmpi_") &&
      !Base.consume_front_insensitive("mpi_"))
    return "";
  while (Base.consume_back("_")) {
  }
  if (Base.empty())
    return "";
  for (const auto &E : KnownMPIFunctions)
    if (Base.equals_insensitive(E.first))
      return E.second;
  return "";
}

/// True if `Name` uses a Fortran ABI mangling of an MPI routine (trailing
/// underscore(s), e.g. "mpi_recv_", "mpi_comm_rank__"). Such calls pass all
/// arguments by reference and take an extra trailing `ierr` argument.
static inline bool isFortranMPICall(llvm::StringRef Name) {
  return endsWith(Name, "_") && !canonicalizeMPIName(Name).empty();
}

static inline std::tuple<llvm::StringRef, llvm::StringRef, llvm::StringRef>
tripleSplitDollar(llvm::StringRef caller) {
  if (!startsWith(caller, "ejl")) {
    return {"", caller, ""};
  }
  auto &&[prefix, todo] = caller.split("$");
  auto &&[name, postfix] = todo.split("$");
  return std::make_tuple(prefix, name, postfix);
}

static inline std::string getRenamedPerCallingConv(llvm::StringRef caller,
                                                   llvm::StringRef callee) {
  if (startsWith(caller, "ejl")) {
    auto &&[prefix, name, postfix] = tripleSplitDollar(caller);
    return (prefix + "$" + getRenamedPerCallingConv(name, callee) + "$" +
            postfix)
        .str();
  }
  if (startsWith(caller, "PMPI_")) {
    assert(startsWith(callee, "MPI"));
    return ("P" + callee).str();
  }
  // A caller using a Fortran MPI ABI convention (e.g. "mpi_reduce_") needs
  // the callee mangled the same way so that the call resolves against the
  // MPI library's Fortran bindings (e.g. "mpi_bcast_").
  if (startsWith(callee, "MPI_") && isFortranMPICall(caller)) {
    bool profiling = caller.substr(0, 5).equals_insensitive("pmpi_");
    size_t underscores = 0;
    while (underscores < caller.size() &&
           caller[caller.size() - 1 - underscores] == '_')
      underscores++;
    std::string result = profiling ? "pmpi_" : "mpi_";
    result += callee.drop_front(strlen("MPI_")).lower();
    result.append(underscores, '_');
    return result;
  }
  return callee.str();
}

/// Declare `callee` in `M` under whatever naming convention the frontend used
/// to reach `templateFn`, recording the plain name in enzyme_math so that the
/// declaration is still recognized afterwards. A helper introduced next to a
/// call has to follow that call's convention to resolve at link time: Julia,
/// for one, names its lazily bound ccalls "ejlstr$<function>$<library>" and
/// loads those libraries RTLD_LOCAL, so a plainly named declaration would not
/// be reachable via dlsym.
llvm::FunctionCallee getOrInsertPerCallingConv(llvm::Module &M,
                                               llvm::Function *templateFn,
                                               llvm::StringRef callee,
                                               llvm::FunctionType *FT);

static inline std::string convertSRetTypeToString(llvm::Type *T) {
  return std::to_string((size_t)T);
}

static inline llvm::Type *
convertSRetTypeFromString(llvm::StringRef str, llvm::LLVMContext *C = nullptr) {
  if (str == "test_type") {
    assert(C);
    llvm::SmallVector<llvm::Type *, 1> elts;
    elts.push_back(
        getPointerType(llvm::StructType::get(*C, {}), AddressSpace::Tracked));
    llvm::Type *inner = llvm::StructType::get(*C, elts);
    llvm::SmallVector<llvm::Type *, 1> innerElts;
    innerElts.push_back(inner);
    return llvm::StructType::get(*C, innerElts);
  }
  if (str == "test_type2") {
    assert(C);
    return llvm::ArrayType::get(llvm::Type::getInt64Ty(*C), 6);
  }
  if (str == "test_type3") {
    assert(C);
    llvm::SmallVector<llvm::Type *, 1> elts;
    elts.push_back(llvm::Type::getDoubleTy(*C));
    return llvm::StructType::get(*C, elts);
  }
  if (str == "test_type4") {
    assert(C);
    llvm::SmallVector<llvm::Type *, 3> elts;
    elts.push_back(llvm::ArrayType::get(llvm::Type::getDoubleTy(*C), 2));
    elts.push_back(llvm::Type::getDoubleTy(*C));
    elts.push_back(llvm::Type::getInt64Ty(*C));
    return llvm::StructType::get(*C, elts);
  }
  if (str == "test_type5") {
    assert(C);
    llvm::SmallVector<llvm::Type *, 3> elts;
    elts.push_back(llvm::ArrayType::get(llvm::Type::getDoubleTy(*C), 1));
    elts.push_back(llvm::Type::getDoubleTy(*C));
    elts.push_back(llvm::Type::getInt64Ty(*C));
    return llvm::StructType::get(*C, elts);
  }
  if (str == "test_type6") {
    assert(C);
    llvm::SmallVector<llvm::Type *, 2> elts;
    elts.push_back(
        getPointerType(llvm::StructType::get(*C, {}), AddressSpace::Tracked));
    elts.push_back(llvm::Type::getInt64Ty(*C));
    return llvm::StructType::get(*C, elts);
  }
  size_t idx;
  bool failed = str.consumeInteger(10, idx);
  (void)failed;
  assert(!failed);
  return (llvm::Type *)idx;
}

static inline size_t convertRRootCountFromString(llvm::StringRef str) {
  size_t idx;
  bool failed = str.consumeInteger(10, idx);
  (void)failed;
  assert(!failed);
  return idx;
}

static inline bool hasSRetRRootsOrUnionSRet(llvm::CallBase *CB) {
  if (CB->hasStructRetAttr())
    return true;
  for (size_t i = 0; i < CB->arg_size(); i++) {
    if (CB->getAttributeAtIndex(llvm::AttributeList::FirstArgIndex + i,
                                "enzymejl_sret_union_bytes")
            .isValid())
      return true;
    if (CB->getAttributeAtIndex(llvm::AttributeList::FirstArgIndex + i,
                                "enzymejl_returnRoots")
            .isValid())
      return true;
  }
  return false;
}

enum class SRetRootMovement {
  SRetPointerToRootPointer = 0,
  SRetValueToRootPointer = 1,
  RootPointerToSRetValue = 2,
  RootPointerToSRetPointer = 3,
  NullifySRetValue = 4,
};

llvm::Value *moveSRetToFromRoots(llvm::IRBuilder<> &B, llvm::Type *jltype,
                                 llvm::Value *sret, llvm::Type *root_ty,
                                 llvm::Value *rootRet, size_t rootOffset,
                                 SRetRootMovement direction);

void copyNonJLValueInto(llvm::IRBuilder<> &B, llvm::Type *curType,
                        llvm::Type *dstType, llvm::Value *dst,
                        llvm::ArrayRef<unsigned> dstPrefix, llvm::Type *srcType,
                        llvm::Value *src, llvm::ArrayRef<unsigned> srcPrefix,
                        bool shouldZero);

static bool anyJuliaObjects(llvm::Type *T) {
  if (isSpecialPtr(T))
    return true;
  if (auto ST = llvm::dyn_cast<llvm::StructType>(T)) {
    for (auto elem : ST->elements()) {
      if (anyJuliaObjects(elem))
        return true;
    }
    return false;
  }
  if (auto AT = llvm::dyn_cast<llvm::ArrayType>(T)) {
    return anyJuliaObjects(AT->getElementType());
  }
  if (auto VT = llvm::dyn_cast<llvm::VectorType>(T)) {
    return anyJuliaObjects(VT->getElementType());
  }
  return false;
}

llvm::SmallVector<llvm::Value *, 1> getJuliaObjects(llvm::Value *v,
                                                    llvm::IRBuilder<> &B);

// Find all user instructions of AI, returning tuples of <instruction, value,
// byte offet from AI> Unlike a simple get users, this will recurse through any
// constant gep offsets and casts
llvm::SmallVector<std::tuple<llvm::Instruction *, llvm::Value *, size_t>, 1>
findAllUsersOf(llvm::Value *AI);

static bool hasTerminator(llvm::BasicBlock *BB) {
#if LLVM_VERSION_MAJOR >= 23
  return BB->hasTerminator();
#else
  return BB->getTerminator();
#endif
}

/// The value of the add recurrence AR at iteration It, like
/// SCEVAddRecExpr::evaluateAtIteration, but without the widening that its
/// BinomialCoefficient performs: LLVM computes I*(I-1)/2 in a type one bit
/// wider than AR so that the halving is exact, and SCEVExpander then has to
/// materialize a canonical induction variable of that wider type, a new
/// loop-carried phi. Here the halving is done on whichever of I and I-1 is
/// even, in the wider of AR's and It's own types, so that every product is of
/// exact integers and no new type appears. Recurrences of degree at most
/// three are handled this way; higher degrees fall back to LLVM's version.
const llvm::SCEV *evaluateAtIterationWithoutExt(const llvm::SCEVAddRecExpr *AR,
                                                const llvm::SCEV *It,
                                                llvm::ScalarEvolution &SE);

/// The initializer of the shadow of \p GV when this module defines \p GV with
/// external linkage and that shadow is not all zero: \p GV has a nonzero
/// initializer whose every byte the `enzyme_type` metadata of \p GV types as
/// non-pointer data. Floating-point bytes become zero and integer bytes keep
/// their value. Returns nullptr otherwise.
llvm::Constant *getInitializedGlobalShadowInit(llvm::GlobalVariable &GV);

#endif // ENZYME_UTILS_H
