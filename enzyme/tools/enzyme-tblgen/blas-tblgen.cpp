//===- blas-tblgen.cpp - Top-Level TableGen implementation for Enzyme
//-------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the main function for Enzyme's TableGen.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/PrettyStackTrace.h"
#include "llvm/Support/Signals.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Main.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"

#include "caching.h"
#include "datastructures.h"

#include <algorithm>
#include <set>
#include <string>
#include <vector>

using namespace llvm;

// TODO: add this to .td file and generate it based on that
std::string get_blas_ret_ty(StringRef dfnc_name) {
  if (has_real_return(dfnc_name))
    return "realFpType";
  if (has_active_return(dfnc_name))
    return "fpType";
  return "Builder2.getVoidTy()";
}

static ArgType get_blas_ret_arg_ty(StringRef dfnc_name) {
  if (has_real_return(dfnc_name))
    return ArgType::real_fp;
  if (has_active_return(dfnc_name))
    return ArgType::fp;
  return ArgType::len;
}

bool hasDiffeRet(const Init *resultTree) {
  if (auto resultRoot = dyn_cast<DagInit>(resultTree)) {
    auto opName = resultRoot->getOperator()->getAsString();
    auto Def = cast<DefInit>(resultRoot->getOperator())->getDef();
    if (opName == "DiffeRetIndex" || Def->isSubClassOf("DiffeRetIndex")) {
      return true;
    }
    for (auto arg : resultRoot->getArgs()) {
      if (hasDiffeRet(arg))
        return true;
    }
  }
  if (auto DefArg = dyn_cast<DefInit>(resultTree)) {
    auto Def = DefArg->getDef();
    if (Def->isSubClassOf("DiffeRetIndex")) {
      return true;
    }
  }
  return false;
}

static bool hasAdjoint(const TGPattern &pattern, const Init *resultTree,
                       StringRef argName) {
  if (auto resultRoot = dyn_cast<DagInit>(resultTree)) {
    auto opName = resultRoot->getOperator()->getAsString();
    auto Def = cast<DefInit>(resultRoot->getOperator())->getDef();
    if (opName == "Shadow" || Def->isSubClassOf("Shadow")) {
      if (resultRoot->getNumArgs() != 1)
        PrintFatalError(pattern.getLoc(), "only single op shadow supported");
      if (!resultRoot->getArgName(0))
        PrintFatalError(pattern.getLoc(),
                        "only shadow of arg name is supported");

      auto name = resultRoot->getArgName(0)->getAsUnquotedString();
      return name == argName;
    }
    for (auto arg : resultRoot->getArgs()) {
      if (hasAdjoint(pattern, arg, argName))
        return true;
    }
  }
  return false;
}

bool hasActiveRevRule(const TGPattern &pattern) {
  for (Rule rule : pattern.getRules()) {
    const auto Def = cast<DefInit>(rule.getRuleDag()->getOperator())->getDef();
    if (Def->getName() != "InactiveArgSpec" &&
        !Def->isSubClassOf("InactiveArgSpec"))
      return true;
  }
  return false;
}

static bool hasActiveFwdRule(const TGPattern &pattern) {
  const auto Def = cast<DefInit>(pattern.getDuals()->getOperator())->getDef();
  return Def->getName() != "InactiveArgSpec" &&
         !Def->isSubClassOf("InactiveArgSpec");
}

// handleBLAS is called in the AdjointGenerator.h
static bool dagUsesChar(const Init *I) {
  if (auto *DI = dyn_cast<DefInit>(I))
    return DI->getDef()->isSubClassOf("Char");
  if (auto *Dag = dyn_cast<DagInit>(I)) {
    if (auto *Op = dyn_cast<DefInit>(Dag->getOperator()))
      if (Op->getDef()->isSubClassOf("Char"))
        return true;
    for (unsigned i = 0; i < Dag->getNumArgs(); ++i)
      if (dagUsesChar(Dag->getArg(i)))
        return true;
  }
  return false;
}

static bool patternUsesChar(const TGPattern &pattern) {
  if (dagUsesChar(pattern.getDuals()))
    return true;
  for (const auto &rule : pattern.getRules())
    if (dagUsesChar(rule.getRuleDag()))
      return true;
  return false;
}

void emit_handleBLAS(ArrayRef<TGPattern> blasPatterns, raw_ostream &os) {
  os << "bool handleBLAS(llvm::CallInst &call, llvm::Function *called,"
        "BlasInfo blas,const std::vector<bool> &overwritten_args) {         \n"
     << "  using llvm::Type;                                                \n"
     << "  bool result = true;                                              \n"
     << "  if (!gutils->isConstantInstruction(&call)) {                     \n"
     << "    Type *fpType = blas.fpType(call.getContext());                 \n";
  bool first = true;
  for (auto &&pattern : blasPatterns) {
    bool hasRev = hasActiveRevRule(pattern);
    if (!hasRev && !hasActiveFwdRule(pattern))
      continue;
    auto name = pattern.getName();
    os << "    " << ((first) ? "" : "} else ") << " if (blas.function == \""
       << name << "\") {                           \n";
    // Without a reverse mode rule the function is only handled here in
    // forward mode, and left to the general handling of calls otherwise.
    if (!hasRev)
      os << "      if (Mode != DerivativeMode::ForwardMode &&\n"
         << "          Mode != DerivativeMode::ForwardModeSplit)\n"
         << "        return false;\n";
    os << "      result = handle_" << name
       << "(blas, call, called, overwritten_args, fpType);                 \n";
    first = false;
  }
  os << "    } else {                                                       \n"
     << "      return false;                                                \n"
     << "    }                                                              \n"
     << "  } else {                                                         \n"
     << "    auto found = gutils->knownRecomputeHeuristic.find(&call);      \n"
     << "    auto end = gutils->knownRecomputeHeuristic.end();              \n"
     << "    bool shouldErase = true;\n"
     << "    if (found != end) {\n"
     << "      if (!found->second) {                                        \n"
     << "       auto newCall = gutils->getNewFromOriginal(&call);\n"
     << "       llvm::IRBuilder<> BuilderZ(newCall);\n"
     << "       gutils->cacheForReverse(BuilderZ, newCall,\n"
     << "       getIndex(&call, CacheType::Self, BuilderZ));\n"
     << "       shouldErase = false;\n"
     << "      }\n"
     << "    }\n"
     << "    if (shouldErase) {\n"
     << "      if (Mode == DerivativeMode::ReverseModeGradient) {             "
        "\n"
     << "        eraseIfUnused(call, /*erase*/ true, /*check*/ false);        "
        "\n"
     << "      } else {                                                       "
        "\n"
     << "        eraseIfUnused(call);                                         "
        "\n"
     << "      }                                                              "
        "\n"
     << "    }\n"
     << "  }\n"
     << "  return result;                                                   \n"
     << "}                                                                  \n";
}

void emit_beginning(const TGPattern &pattern, raw_ostream &os) {
  auto name = pattern.getName();
  os << "\nbool handle_" << name
     << "(BlasInfo blas, llvm::CallInst &call, llvm::Function *called,\n"
     << "    const std::vector<bool> &overwritten_args, "
        "llvm::Type *fpType) "
        "{\n"
     << "  \n"
     << "#ifdef __clang__\n"
     << "#pragma clang diagnostic push\n"
     << "#pragma clang diagnostic ignored \"-Wunused-variable\"\n"
     << "#pragma clang diagnostic ignored \"-Wunused-but-set-variable\"\n"
     << "#else\n"
     << "#pragma GCC diagnostic push\n"
     << "#pragma GCC diagnostic ignored \"-Wunused-variable\"\n"
     << "#pragma GCC diagnostic ignored \"-Wunused-but-set-variable\"\n"
     << "#endif\n"
     << "  using namespace llvm;\n"
     << "  CallInst *const newCall = "
        "cast<CallInst>(gutils->getNewFromOriginal(&call));\n"
     << "  IRBuilder<> BuilderZ(newCall);\n"
     << "  BuilderZ.setFastMathFlags(getFast());\n"
     << "  IRBuilder<> allocationBuilder(gutils->inversionAllocs);\n"
     << "  allocationBuilder.setFastMathFlags(getFast());\n"
     << "  // never cache in Fwd Mode\n"
     << "  const bool cacheMode = (Mode != DerivativeMode::ForwardMode);\n"
     << "  Type *realFpType = blas.fpType(call.getContext(), true);\n"
     << "  (void)realFpType;\n";
}

void emit_free_and_ending(const TGPattern &pattern, raw_ostream &os) {
  os << "  if (Mode == DerivativeMode::ReverseModeCombined ||\n"
     << "      Mode == DerivativeMode::ReverseModeGradient ||\n"
     << "      Mode == DerivativeMode::ForwardModeSplit) {\n"
     << "    if (shouldFree()) {\n";

  auto nameVec = pattern.getArgNames();
  auto typeMap = pattern.getArgTypeMap();
  if (pattern.cacheAfterPrimal()) {
    auto allInputs = get_all_input_mats(pattern);
    for (size_t argIdx : pattern.getActiveArgs()) {
      if (isVecLikeArg(typeMap.lookup(argIdx)) &&
          allInputs.count(nameVec[argIdx])) {
        auto name = nameVec[argIdx];
        os << "      if (cache_input_" << name << ") {\n"
           << "        FreeBlasTmp(Builder2, cublas, free_input_" << name
           << ", nullptr, /*markCacheFree=*/true);\n"
           << "      }\n";
      }
    }
  }

  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    if (isVecLikeArg(ty)) {
      auto name = nameVec[i];
      os << "      if (cache_" << name << ") {\n"
         << "        FreeBlasTmp(Builder2, cublas, free_" << name
         << ", nullptr, /*markCacheFree=*/true);\n"
         << "      }\n";
    }
  }

  os << "    }\n"
     << "  }\n"
     << "                                                                   \n";

  os << "  if (cublas && Mode == DerivativeMode::ReverseModeGradient && "
        "call.getType()->isIntegerTy()) {        \n"
     << "     gutils->replaceAWithB(gutils->getNewFromOriginal(&call), "
        "Constant::getNullValue(call.getType()));\n"
     << "  }\n";

  os << "  bool shouldErase = true;\n";
  os << "  if (gutils->knownRecomputeHeuristic.find(&call) !=\n"
     << "    gutils->knownRecomputeHeuristic.end()) {\n"
     << "    if (!gutils->knownRecomputeHeuristic[&call]) {\n"
     << "     auto cv = gutils->cacheForReverse(BuilderZ, newCall,\n"
     << "     getIndex(&call, CacheType::Self, BuilderZ));\n"
     << "     shouldErase = false;\n"
     << "    }\n"
     << "  }\n"
     << "  if (shouldErase) {\n"
     << "    if (Mode == DerivativeMode::ReverseModeGradient) {        \n"
     << "      eraseIfUnused(call, /*erase*/ true, /*check*/ false);        \n"
     << "    } else {                                                       \n"
     << "      eraseIfUnused(call);                                         \n"
     << "    }                                                              \n"
     << "  }\n"
     << "  return true;\n"
     << "#ifdef __clang__\n"
     << "#pragma clang diagnostic pop\n"
     << "#else\n"
     << "#pragma GCC diagnostic pop\n"
     << "#endif\n"
     << "}\n\n";
}

void emit_helper(const TGPattern &pattern, raw_ostream &os) {
  auto nameVec = pattern.getArgNames();
  assert(nameVec.size() > 0);
  auto argTypeMap = pattern.getArgTypeMap();
  bool lv23 = pattern.isBLASLevel2or3();
  const auto mutArgSet = pattern.getMutableArgs();

  os << "  const bool byRef = blas.prefix == \"\" || blas.prefix == "
        "\"cublas_\";\n";
  os << "const bool byRefFloat = blas.byRefFloat();\n";
  os << "(void)byRefFloat;\n";
  os << "  const bool cblas = blas.prefix == \"cblas_\";\n";
  os << "  const bool byRefRealFloat = byRef || blas.prefix == \"cublas\";\n";
  os << "  (void)byRefRealFloat;\n";
  os << "  const bool cublas = blas.prefix == \"cublas_\" || blas.prefix == "
        "\"cublas\";\n";
  os << "const bool cublasv2 = blas.cublasv2();\n";
  if (has_active_return(pattern.getName())) {
    os << "  if (byRef && !cublas && call.getType()->isVoidTy())\n"
       << "    return false;\n";
  }
  os << "  Value *cacheval = nullptr;\n\n";
  // lv 2 or 3 functions have an extra arg under the cblas_ abi
  os << "  const int offset = (";
  if (lv23) {
    os << "(cblas || cublas)";
  } else {
    os << "cublas";
  }
  os << " ? 1 : 0);\n";
  size_t fixedArgs = lv23 ? nameVec.size() - 1 : nameVec.size();
  os << "  const size_t minArgs = " << fixedArgs << " + offset"
     << (has_active_return(pattern.getName()) ? " + (cublasv2 ? 1 : 0)" : "")
     << ";\n"
     << "  if (call.arg_size() < minArgs)\n"
     << "    return false;\n";

  os << "// Next ones shall only be called in the cublas case,\n"
     << "// they have incorrect meaning otherwise\n"
     << "  const int pos_handle = 0;\n"
     << "  Value *orig_handle = nullptr;\n"
     << "  Value *arg_handle = nullptr;\n"
     << "  Type *type_handle = nullptr;\n"
     << "  bool overwritten_handle = true;\n"
     << "  if (cublas) {\n"
     << "    orig_handle = call.getArgOperand(pos_handle);\n"
     << "    arg_handle = gutils->getNewFromOriginal(orig_handle);\n"
     << "    type_handle = arg_handle->getType();\n"
     << "    overwritten_handle"
     << " = (cacheMode ? overwritten_args[pos_handle] : false);\n\n"
     << "  }\n\n";
  if (lv23) {
    auto name = nameVec[0];
    os << "// Next ones shall only be called in the cblas case,\n"
       << "// they have incorrect meaning otherwise\n"
       << "  const int pos_" << name << " = 0;\n"
       << "  Value *const orig_" << name << " = cblas ? call.getArgOperand(pos_"
       << name << ") : nullptr;\n"
       << "  Value * arg_" << name
       << " = cblas ? gutils->getNewFromOriginal(orig_" << name
       << ") : nullptr;\n"
       << "  const auto type_" << name << " = cblas ? arg_" << name
       << "->getType() : nullptr;\n"
       << "  const bool overwritten_" << name
       << " = ((cacheMode && cblas) ? overwritten_args[pos_" << name
       << "] : false);\n\n";
  }

  auto actArgs = pattern.getActiveArgs();
  for (size_t i = (lv23 ? 1 : 0); i < nameVec.size(); i++) {
    auto name = nameVec[i];
    size_t j = (lv23 ? i - 1 : i);
    os << "  const int pos_" << name << " = " << j << " + offset;\n"
       << "  const auto orig_" << name << " = call.getArgOperand(pos_" << name
       << ");\n"
       << "  auto arg_" << name << " = gutils->getNewFromOriginal(orig_" << name
       << ");\n"
       << "  const auto type_" << name << " = arg_" << name << "->getType();\n"
       << "  const bool overwritten_" << name;
    // if (pattern.getMutableArgs().count(i))
    //  os << " = (cacheMode ? true : false);\n";
    // else
    os << " = (cacheMode ? overwritten_args[pos_" << name << "] : false);\n";
    if (std::count(actArgs.begin(), actArgs.end(), i)) {
      os << "  bool active_" << name << " = !gutils->isConstantValue(orig_"
         << name << ");\n"
         << "  Value *rt_inactive_" << name << " = nullptr;\n";
    }
    os << "\n";
  }

  os << "\n  // <X> is inactive either if gutils->isConstantValue(<X>)\n"
     << "  // returns true, or if runtimeActivity is on and the\n"
     << "  // shadow points to the primal arg.\n";

  // Forward mode computes per-lane activity predicates inside applyChainRule.
  os << "  if (gutils->runtimeActivity && Mode != DerivativeMode::ForwardMode "
        "&&\n"
     << "      Mode != DerivativeMode::ForwardModeSplit) {\n";
  for (size_t i = 0; i < actArgs.size(); i++) {
    auto name = nameVec[actArgs[i]];

    // floats are passed by calue, except of the Fortran Abi (byRef)
    auto ty = argTypeMap.lookup(actArgs[i]);
    os << "    if (";
    if (ty == ArgType::fp)
      os << "byRefFloat && ";
    else if (ty == ArgType::real_fp)
      os << "byRefRealFloat && ";
    os << "active_" << name << ") {\n"
       << "      auto shadow_" << name << " = gutils->invertPointerM(orig_"
       << name << ", BuilderZ);\n"
       << "      if (gutils->getWidth() == 1)\n"
       << "        rt_inactive_" << name << " = BuilderZ.CreateICmpEQ(shadow_"
       << name << ", arg_" << name << ", \"rt.tmp.inactive.\" \"" << name
       << "\");\n"
       << "      else {\n"
       << "        Type *rtArrTy = ArrayType::get(BuilderZ.getInt1Ty(), "
          "gutils->getWidth());\n"
       << "        rt_inactive_" << name << " = UndefValue::get(rtArrTy);\n"
       << "        for (size_t i = 0; i < gutils->getWidth(); i++) {\n"
       << "          auto rt_inactive_" << name
       << "_tmp = BuilderZ.CreateICmpEQ(gutils->extractMeta(BuilderZ, shadow_"
       << name << ", i), arg_" << name << ", \"rt.tmp.inactive.\" \"" << name
       << ".\" + std::to_string(i));\n"
       << "          rt_inactive_" << name
       << " = BuilderZ.CreateInsertValue(rt_inactive_" << name
       << ", rt_inactive_" << name << "_tmp, {(unsigned)i});\n"
       << "        }\n"
       << "      }\n"
       << "    }\n";
  }
  // Blas functions return one float XOR modify one output arg.
  // If we have runtimeActivity and the output arg is inactive,
  // we don't need to do anything here and can return early.
  if (mutArgSet.size() == 1) {
    for (auto pos : mutArgSet) {
      auto name = nameVec[pos];
      os << "    Value *rt_inactive_out = nullptr;\n";
      os << "    if (active_" << name << ") {\n"
         << "      rt_inactive_out = rt_inactive_" << name << ";\n"
         << "    } else if (gutils->getWidth() == 1) {\n"
         << "      rt_inactive_out = "
            "ConstantInt::getTrue(BuilderZ.getContext());\n"
         << "    } else {\n"
         << "      rt_inactive_out = ConstantArray::get(\n"
         << "          ArrayType::get(BuilderZ.getInt1Ty(), "
            "gutils->getWidth()),\n"
         << "          SmallVector<Constant *, 4>(gutils->getWidth(),\n"
         << "                                     "
            "ConstantInt::getTrue(BuilderZ.getContext())));\n"
         << "    }\n";
      break;
    }
    for (size_t i = 0; i < actArgs.size(); i++) {
      auto name = nameVec[actArgs[i]];
      os << "    if (active_" << name << ") {\n"
         << "      if (!rt_inactive_" << name << ") {\n"
         << "        rt_inactive_" << name << " = rt_inactive_out;\n"
         << "      } else if (gutils->getWidth() == 1) {\n"
         << "        rt_inactive_" << name
         << " = BuilderZ.CreateOr(rt_inactive_" << name
         << ", rt_inactive_out, \"rt.inactive.\" \"" << name << "\");\n"
         << "      } else {\n"
         << "        Value *combined = UndefValue::get(rt_inactive_" << name
         << "->getType());\n"
         << "        for (size_t i = 0; i < gutils->getWidth(); i++) {\n"
         << "          Value *lane = BuilderZ.CreateOr(\n"
         << "              gutils->extractMeta(BuilderZ, rt_inactive_" << name
         << ", i),\n"
         << "              gutils->extractMeta(BuilderZ, rt_inactive_out, "
            "i),\n"
         << "              \"rt.inactive.\" \"" << name
         << ".\" + std::to_string(i));\n"
         << "          combined = BuilderZ.CreateInsertValue(combined, lane, "
            "{(unsigned)i});\n"
         << "        }\n"
         << "        rt_inactive_" << name << " = combined;\n"
         << "      }\n"
         << "    }\n";
    }
  }

  os << "  }\n";

  bool hasFP = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::fp) {
      os << "  Type* blasFPType = type_" << name.value() << ";\n";
      hasFP = true;
      break;
    }
  }
  if (!hasFP)
    os << "  Type* blasFPType = byRefFloat ? "
          "(Type*)getUnqual(fpType) "
          ": (Type*)fpType;\n";

  bool hasRealFP = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::real_fp) {
      os << "  Type *blasRealFPType = type_" << name.value() << ";\n";
      hasRealFP = true;
      break;
    }
  }
  if (!hasRealFP)
    os << "  Type *blasRealFPType = byRefRealFloat ? "
          "(Type *)getUnqual(realFpType) : (Type *)realFpType;\n";
  os << "  (void)blasRealFPType;\n";

  bool hasChar = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::diag || ty == ArgType::side || ty == ArgType::uplo ||
        ty == ArgType::trans) {
      os << "  Type* blasCharType = type_" << name.value() << ";\n";
      hasChar = true;
      break;
    }
  }
  if (!hasChar)
    os << "  Type* blasCharType = byRef ? "
          "(Type*) getInt8PtrTy(call.getContext()) : "
          "(Type*) (cblas ? Type::getInt32Ty(call.getContext()) : "
          "Type::getInt8Ty(call.getContext()));\n";

  bool hasCublasEnum = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::trans || ty == ArgType::side || ty == ArgType::uplo) {
      os << "  Type *cublasEnumType = nullptr;\n";
      os << "  if (cublas) cublasEnumType = type_" << name.value() << ";\n";
      hasCublasEnum = true;
      break;
    }
  }
  if (!hasCublasEnum && patternUsesChar(pattern)) {
    os << "  Type *cublasEnumType = cublas ? "
          "(Type*)Type::getInt32Ty(call.getContext()) : nullptr;\n";
  }

  bool hasInt = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::len || ty == ArgType::vincInc || ty == ArgType::mldLD) {
      os << "  Type* blasIntType = type_" << name.value() << ";\n";
      hasInt = true;
      break;
    }
  }
  (void)hasInt;
  assert(hasInt);

  os << "  Type* cublas_retty = nullptr;\n"
     << "  Value* cublas_handle = nullptr;\n"
     << "  if (cublas) {\n"
     << "    cublas_retty = call.getFunctionType()->getReturnType();\n"
     << "    cublas_handle = call.getArgOperand(0);\n"
     << "  }\n";

  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (isVecLikeArg(ty)) {
      os << "  const bool julia_decl = !type_" << name.value()
         << "->isPointerTy();\n";
      os << "  Type* type_vec_like = type_" << name.value() << ";\n";
      return;
    }
  }
  PrintFatalError(pattern.getLoc(), "Blas function without vector or matrix?");
}

void emit_scalar_types(const TGPattern &pattern, raw_ostream &os) {
  // We only look at the type of the first integer showing up.
  // This allows to learn if we use Fortran abi (byRef) or cabi
  std::string name = "";
  bool foundInt = false;

  auto inputTypes = pattern.getArgTypeMap();
  auto nameVec = pattern.getArgNames();

  for (auto val : inputTypes) {
    if (val.second == ArgType::len) {
      foundInt = true;
      name = nameVec[val.first];
      break;
    }
  }
  (void)foundInt;
  assert(foundInt && "no int type found in blas call");

  os << "  // fpType already given by blas type (s, d, c, z) \n"
     << "  if (!byRef && !cublas) {\n"
     << "    if (auto *IT = dyn_cast<IntegerType>(blasIntType))\n"
     << "      blas.is64 = IT->getBitWidth() == 64;\n"
     << "  }\n"
     << "  IntegerType *intType = blas.intType(call.getContext());\n"
     << "  IntegerType *charType = IntegerType::get(intType->getContext(), "
        "8);\n\n";
  os << "  IntegerType *julia_decl_type = nullptr;\n"
     << "  if (julia_decl)\n"
     << "    julia_decl_type = intType;\n";

  auto argTypeMap = pattern.getArgTypeMap();
  bool hasTrans = patternUsesChar(pattern);
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1 &&
           "missing argument type in BLAS pattern");
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::trans || ty == ArgType::side || ty == ArgType::uplo) {
      hasTrans = true;
      break;
    }
  }
  if (hasTrans) {
    os << "  Value *valueN = nullptr;\n"
       << "  Value *valueT = nullptr;\n"
       << "  Value *valueC = nullptr;\n"
       << "  Value *valueG = nullptr;\n"
       << "  Value *valuer = nullptr;\n"
       << "  Value *valuel = nullptr;\n"
       << "  Value *valueR = nullptr;\n"
       << "  Value *valueL = nullptr;\n"
       << "  Value *valueU = nullptr;\n"
       << "  if (cublas && !byRef) {\n"
       << "    valueN = ConstantInt::get(cublasEnumType, "
          "cublasOperation_t::CUBLAS_OP_N);\n"
       << "    valueT = ConstantInt::get(cublasEnumType, "
          "cublasOperation_t::CUBLAS_OP_T);\n"
       << "    valueC = ConstantInt::get(cublasEnumType, "
          "cublasOperation_t::CUBLAS_OP_C);\n"
       << "    valuel = ConstantInt::get(cublasEnumType, "
          "cublasSideMode_t::CUBLAS_SIDE_LEFT);\n"
       << "    valuer = ConstantInt::get(cublasEnumType, "
          "cublasSideMode_t::CUBLAS_SIDE_RIGHT);\n"
       << "    valueL = ConstantInt::get(cublasEnumType, "
          "cublasSideMode_t::CUBLAS_SIDE_LEFT);\n"
       << "    valueR = ConstantInt::get(cublasEnumType, "
          "cublasSideMode_t::CUBLAS_SIDE_RIGHT);\n"
       << "    valueU = ConstantInt::get(cublasEnumType, "
          "cublasFillMode_t::CUBLAS_FILL_MODE_UPPER);\n"
       << "    valueG = ConstantInt::get(cublasEnumType, "
          "cublasFillMode_t::CUBLAS_FILL_MODE_FULL);\n"
       << "  } else {\n"
       << "    valueN = ConstantInt::get(charType, 'N');\n"
       << "    valueT = ConstantInt::get(charType, 'T');\n"
       << "    valueC = ConstantInt::get(charType, 'C');\n"
       << "    valueG = ConstantInt::get(charType, 'G');\n"
       << "    valuer = ConstantInt::get(charType, 'r');\n"
       << "    valuel = ConstantInt::get(charType, 'l');\n"
       << "    valueR = ConstantInt::get(charType, 'R');\n"
       << "    valueL = ConstantInt::get(charType, 'L');\n"
       << "    valueU = ConstantInt::get(charType, 'U');\n"
       << "  }\n\n";
  }
}

void extract_scalar(StringRef name, StringRef elemTy, raw_ostream &os) {
  os << "      if (cache_" << name << ") {\n"
     << "        arg_" << name << " = (cacheTypes.size() == 1)\n"
     << "                    ? cacheval\n"
     << "                    : Builder2.CreateExtractValue(cacheval, "
     << "{cacheidx}, \"tape.ext." << name << "\");\n"
     << "        auto alloc = allocationBuilder.CreateAlloca(" << elemTy
     << ", nullptr, \"byref." << name << "\");\n"
     << "        Builder2.CreateStore(arg_" << name << ", alloc);\n"
     << "        arg_" << name << " = Builder2.CreatePointerCast(\n"
     << "            alloc, type_" << name << ", \"cast." << name << "\");\n"
     << "        cacheidx++;\n"
     << "      }\n"
     << "\n";
}

void extract_input_mat(StringRef name, const std::vector<StringRef> &actName,
                       raw_ostream &os) {
  if (actName.size() == 0)
    return;
  os << "    if (";
  for (size_t i = 0; i < actName.size(); i++) {
    if (i != 0)
      os << " || ";
    os << "active_" << actName[i];
  }
  os << ") {\n"
     << "      input_" << name << " = (cacheTypes.size() == 1)\n"
     << "                  ? cacheval\n"
     << "                  : Builder2.CreateExtractValue(cacheval, "
        "{cacheidx}, \"tape.ext."
     << name << "\");\n"
     << "      if (type_" << name << "->isIntegerTy()) {\n"
     << "        input_" << name << " = Builder2.CreatePtrToInt(input_" << name
     << ", type_" << name << ");\n"
     << "      } else if (input_" << name << "->getType() != type_" << name
     << "){\n"
     << "        input_" << name << " = Builder2.CreatePointerCast(input_"
     << name << ", type_" << name << ");\n"
     << "      }\n"
     << "    }\n";
}

void extract_mat_or_vec(StringRef name, raw_ostream &os) {
  os << "    if (cache_" << name << ") {\n"
     << "      arg_" << name << " = (cacheTypes.size() == 1)\n"
     << "                  ? cacheval\n"
     << "                  : Builder2.CreateExtractValue(cacheval, "
        "{cacheidx}, \"tape.ext."
     << name << "\");\n"
     << "      free_" << name << " = arg_" << name << ";\n"
     << "      if (type_" << name << "->isIntegerTy()) {\n"
     << "        arg_" << name << " = Builder2.CreatePtrToInt(arg_" << name
     << ", type_" << name << ");\n"
     << "      } else if (arg_" << name << "->getType() != type_" << name
     << "){\n"
     << "        arg_" << name << " = Builder2.CreatePointerCast(arg_" << name
     << ", type_" << name << ");\n"
     << "      }\n"
     << "      cacheidx++;\n"
     << "    }\n";
}

void emit_extract_calls(const TGPattern &pattern, raw_ostream &os) {
  const auto typeMap = pattern.getArgTypeMap();
  const auto nameVec = pattern.getArgNames();
  const auto activeArgs = pattern.getActiveArgs();
  auto rules = pattern.getRules();

  os << "  if (Mode == DerivativeMode::ReverseModeCombined ||\n"
     << "      Mode == DerivativeMode::ReverseModeGradient ||\n"
     << "      Mode == DerivativeMode::ForwardModeSplit) {\n"
     << "\n"
     << "    if (cachetype) {\n"
     << "      if (Mode != DerivativeMode::ReverseModeCombined) {\n"
     << "        cacheval = BuilderZ.CreatePHI(cachetype, 0);\n"
     << "      }\n"
     << "      cacheval = gutils->cacheForReverse(\n"
     << "          BuilderZ, cacheval, getIndex(&call, CacheType::Tape, "
        "BuilderZ));\n"
     << "      if (Mode != DerivativeMode::ForwardModeSplit)\n"
     << "        cacheval = lookup(cacheval, Builder2);\n"
     << "    }\n"
     << "\n";

  if (pattern.cacheAfterPrimal()) {
    auto allInputs = get_all_input_mats(pattern);
    for (size_t i : activeArgs) {
      auto ty = typeMap.lookup(i);
      if (!isVecLikeArg(ty))
        continue;
      auto name = nameVec[i];
      if (!allInputs.count(name))
        continue;
      os << "    if (cache_input_" << name << ") {\n"
         << "      input_" << name << " = (cacheTypes.size() == 1)\n"
         << "                  ? cacheval\n"
         << "                  : Builder2.CreateExtractValue(cacheval, "
            "{cacheidx}, \"tape.ext.input."
         << name << "\");\n"
         << "      free_input_" << name << " = input_" << name << ";\n"
         << "      if (type_" << name << "->isIntegerTy()) {\n"
         << "        input_" << name << " = Builder2.CreatePtrToInt(input_"
         << name << ", type_" << name << ");\n"
         << "      } else if (input_" << name << "->getType() != type_" << name
         << ") {\n"
         << "        input_" << name << " = Builder2.CreatePointerCast(input_"
         << name << ", type_" << name << ");\n"
         << "      }\n"
         << "      cacheidx++;\n"
         << "    }\n";
    }
  }

  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    auto name = nameVec[i];
    // this branch used "true_" << name everywhere instead of "arg_" << name
    // before. probably randomly, but check to make sure
    if (ty == ArgType::len || ty == ArgType::vincInc || ty == ArgType::mldLD) {
      os << "    if (byRef) {\n";
      extract_scalar(name, "intType", os);
      os << "    }\n";
    } else if (ty == ArgType::fp) {
      os << "    if (blas.hostRefFloat()) {\n";
      extract_scalar(name, "fpType", os);
      os << "    }\n";
    } else if (ty == ArgType::real_fp) {
      os << "    if (byRef) {\n";
      extract_scalar(name, "realFpType", os);
      os << "    }\n";
    } else if (ty == ArgType::trans || ty == ArgType::uplo ||
               ty == ArgType::diag || ty == ArgType::side) {
      // we are in the byRef branch and char flags only exist in lv23.
      os << "    if (byRef) {\n";
      extract_scalar(name, "charType", os);
      os << "    }\n";
    }
  }

  // Extract vector, packed-matrix, and matrix caches in the same activeArgs
  // order that emit_vec_like_copy pushed them into cacheValues.
  for (size_t j = 0; j < activeArgs.size(); j++) {
    size_t i = activeArgs[j];
    auto ty = typeMap.lookup(i);
    if (ty != ArgType::mldData && ty != ArgType::ap && ty != ArgType::vincData)
      continue;
    auto name = nameVec[i];
    if (!pattern.cacheAfterPrimal()) {
      // we not only use arg_<X>, but also input_<X>
      std::vector<StringRef> activeUsersOfInput;
      for (auto pair : llvm::enumerate(activeArgs)) {
        auto inps = get_input_mat(rules[pair.index()].getRuleDag());
        if (inps.find(name) != inps.end())
          activeUsersOfInput.push_back(nameVec[pair.value()]);
      }
      extract_input_mat(name, activeUsersOfInput, os);
    }
    extract_mat_or_vec(name, os);
  }

  os << "  } else {\n"
     << "\n";

  for (size_t i = 0; i < nameVec.size(); i++) {
    if (typeMap.lookup(i) != ArgType::vincData)
      continue;
    auto vecName = nameVec[i];
    os << "    if (type_" << vecName << "->isIntegerTy())\n"
       << "      arg_" << vecName << " = Builder2.CreatePtrToInt(arg_"
       << vecName << ", type_" << vecName << ");\n";
  }

  os << "  }\n";
}

// Will be used by Julia
SmallString<80> ValueType_helper(const TGPattern &pattern, ssize_t actPos,
                                 const DagInit *ruleDag) {
  const auto nameVec = pattern.getArgNames();
  const auto typeMap = pattern.getArgTypeMap();
  SmallString<80> valueTypes{};

  // Skip layout (pos 0) for level 2/3 patterns, as it only exists for CBLAS.
  const size_t startPos = pattern.isBLASLevel2or3() ? 1 : 0;
  for (size_t pos = startPos; pos < nameVec.size(); pos++) {
    auto name = nameVec[pos];
    auto ty = typeMap.lookup(pos);
    const bool isAct = actPos == -1 || (actPos >= 0 && pos == (size_t)actPos);

    if (pos > startPos)
      valueTypes.append(", ");

    if (ty == ArgType::len || ty == ArgType::vincInc || ty == ArgType::mldLD ||
        is_char_arg(ty) || ty == ArgType::info) {
      valueTypes.append("ValueType::Primal");
    } else if (ty == ArgType::fp || ty == ArgType::real_fp) {
      valueTypes.append("ValueType::Both");
    } else if (!ruleDag || hasAdjoint(pattern, ruleDag, name) || isAct) {
      valueTypes.append("ValueType::Both");
    } else {
      valueTypes.append("ValueType::Primal");
    }
  }
  return valueTypes;
}

// todo: update rt_active_<X> to use actual dag requirements,
// possibly by or-ing them
void emit_runtime_condition(const DagInit *ruleDag, StringRef name,
                            StringRef tab, StringRef B, raw_ostream &os) {
  os << tab << "BasicBlock *nextBlock_" << name << " = nullptr;\n"
     << tab << "if (gutils->runtimeActivity && cacheMode && lane_rt_inactive_"
     << name << ") {\n"
     << tab << "  BasicBlock *current = Builder2.GetInsertBlock();\n"
     << tab << "  auto activeBlock = gutils->addReverseBlock(current,"
     << "bb_name + \"." << name << ".active\");\n"
     << tab << "  nextBlock_" << name << " = gutils->addReverseBlock("
     << "activeBlock, bb_name + \"." << name
     << ".done\", /*fork*/true, /*push*/false);\n"
     << tab << "  " << B << ".CreateCondBr(lane_rt_inactive_" << name
     << ", nextBlock_" << name << ", activeBlock);\n"
     << tab << "  " << B << ".SetInsertPoint(activeBlock);\n"
     << tab << "}\n";
}

void emit_runtime_continue(const DagInit *ruleDag, StringRef name,
                           StringRef tab, StringRef B, raw_ostream &os) {
  os << tab << "if (nextBlock_" << name << ") {\n"
     << tab << "  " << B << ".CreateBr(nextBlock_" << name << ");\n"
     << tab << "  " << B << ".SetInsertPoint(nextBlock_" << name << ");\n"
     << "      {\n"
     << "        auto found = gutils->reverseBlockToPrimal.find(nextBlock_"
     << name << ");\n"
     << "        assert(found != gutils->reverseBlockToPrimal.end());\n"
     << "        SmallVector<BasicBlock *, 4> &vec =\n"
     << "          gutils->reverseBlocks[found->second];\n"
     << "        assert(vec.size());\n"
     << "        vec.push_back(nextBlock_" << name << ");\n"
     << "      }\n"
     << tab << "}\n";
}

static std::string getCblasFlagEnumExpr(ArgType ty, StringRef val) {
  switch (ty) {
  case ArgType::trans:
    if (val == "N" || val == "n")
      return "CBLAS_TRANSPOSE::CblasNoTrans";
    if (val == "T" || val == "t")
      return "CBLAS_TRANSPOSE::CblasTrans";
    if (val == "C" || val == "c")
      return "(blas.isComplex() "
             "? CBLAS_TRANSPOSE::CblasConjTrans "
             ": CBLAS_TRANSPOSE::CblasTrans)";
    return "";
  case ArgType::uplo:
    if (val == "U" || val == "u")
      return "CBLAS_UPLO::CblasUpper";
    if (val == "L" || val == "l")
      return "CBLAS_UPLO::CblasLower";
    return "";
  case ArgType::diag:
    if (val == "N" || val == "n")
      return "CBLAS_DIAG::CblasNonUnit";
    if (val == "U" || val == "u")
      return "CBLAS_DIAG::CblasUnit";
    return "";
  case ArgType::side:
    if (val == "L" || val == "l")
      return "CBLAS_SIDE::CblasLeft";
    if (val == "R" || val == "r")
      return "CBLAS_SIDE::CblasRight";
    return "";
  default:
    return "";
  }
}

void rev_call_args(bool forward, Twine argName, const TGPattern &pattern,
                   const DagInit *ruleDag, raw_ostream &os, StringRef func,
                   ArgType ty, const StringMap<Twine> &vars,
                   const TGPattern *callee = nullptr);

// Emit the corresponding code rom (ruleDag arg # pos), given
// that the arg being differentiated is argAct.
// The map offsetToBaseNames takes vinc, ld, and maps them to
// the arg name of the original vector/matrix
static void emit_primal_call_args(bool forward, Twine argName,
                                  const TGPattern &pattern, ArgType retArgTy,
                                  raw_ostream &os) {
  const auto nameVec = pattern.getArgNames();
  const auto typeMap = pattern.getArgTypeMap();
  os << "        std::vector<Value *>" << argName << ";\n";
  if (!nameVec.empty() && typeMap.lookup(0) == ArgType::cblas_layout)
    os << "        if (cblas) " << argName << ".push_back(arg_layout);\n";
  os << "        if (cublas) " << argName << ".push_back("
     << (forward ? "arg_handle" : "lookup(arg_handle, Builder2)") << ");\n";
  for (size_t pos = 0; pos < nameVec.size(); pos++) {
    ArgType ty = typeMap.lookup(pos);
    if (ty == ArgType::cblas_layout || ty == ArgType::vincInc)
      continue;
    if (ty == ArgType::mldData || ty == ArgType::mldLD)
      PrintFatalError(pattern.getLoc(),
                      "PrimalRet fallback does not support matrix arguments");
    StringRef name = nameVec[pos];
    os << "        " << argName << ".push_back(arg_" << name << ");\n";
    if (ty == ArgType::vincData) {
      StringRef incName = nameVec[pos + 1];
      os << "        " << argName << ".push_back(cache_" << name
         << " ? const_one : arg_" << incName << ");\n";
    }
  }
  if (retArgTy == ArgType::fp) {
    os << "           if (cublasv2) " << argName
       << ".push_back(allocationBuilder.CreateAlloca(fpType));\n";
  } else if (retArgTy == ArgType::real_fp) {
    os << "           if (cublasv2) " << argName
       << ".push_back(allocationBuilder.CreateAlloca(realFpType));\n";
  }
}

static void emit_nested_blas_call(bool forward, const TGPattern &pattern,
                                  const DagInit *callDag, StringRef dfnc_name,
                                  const DagInit *bundleDag, raw_ostream &os,
                                  const StringMap<Twine> &vars) {
  ArgType retArgTy = get_blas_ret_arg_ty(dfnc_name);
  assert((retArgTy == ArgType::fp || retArgTy == ArgType::real_fp) &&
         "nested BlasCall argument must return a floating-point scalar");
  const char *retTyStr = retArgTy == ArgType::real_fp ? "realFpType" : "fpType";
  const char *retByRefStr =
      retArgTy == ArgType::real_fp ? "byRefRealFloat" : "byRefFloat";
  const char *retBlasTyStr =
      retArgTy == ArgType::real_fp ? "blasRealFPType" : "blasFPType";
  os << "({";
  os << "      // BlasCall " << dfnc_name << " (Arg)\n";

  if (callDag)
    rev_call_args(forward, "marg", pattern, callDag, os, dfnc_name, retArgTy,
                  vars);
  else
    emit_primal_call_args(forward, "marg", pattern, retArgTy, os);

  os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
     << ValueType_helper(pattern, /*actArg*/ 10000, bundleDag)
     << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
  os << "    SmallVector<Type*, 1> tys; for (auto arg : marg) "
        "tys.push_back(arg->getType());\n";

  std::string dfnc_ret_ty = get_blas_ret_ty(dfnc_name);
  os << "    llvm::FunctionType *FT" << dfnc_name << " = FunctionType::get("
     << "cublasv2 ? Type::getVoidTy(fpType->getContext()) : " << dfnc_ret_ty
     << ", tys, false);\n";

  os << "    auto str_" << dfnc_name << " = blas.funcName(\"" << dfnc_name
     << "\");\n";

  os << "    auto derivcall_" << dfnc_name
     << " = gutils->oldFunc->getParent()->getOrInsertFunction(\n"
     << "  getRenamedPerCallingConv(called->getName(), str_" << dfnc_name
     << "), FT" << dfnc_name << ");\n";

  os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
     << ".getCallee()))\n"
     << "    {\n"
     << "      F->addFnAttr(\"enzyme_math\", str_" << dfnc_name << ");\n"
     << "      auto newF = attribute_" << dfnc_name << "(blas, F);\n"
     << "      derivcall_" << dfnc_name << " = FunctionCallee(derivcall_"
     << dfnc_name << ".getFunctionType(), newF);\n"
     << "    }\n\n";
  if (forward) {
    os << "    Value *cubcall = callIfBlasCond(Builder2, callCond, "
          "derivcall_"
       << dfnc_name << ", getRenamedPerCallingConv(called->getName(), str_"
       << dfnc_name << "), marg, Defs);\n"
       << "    Value *resval = cublasv2 ? CreateSelect(Builder2, callCond, "
          "Builder2.CreateLoad("
       << retTyStr << ", marg[marg.size()-1]), Constant::getNullValue("
       << retTyStr << ")) : cubcall;\n";
  } else {
    os << "    auto cubcall = cast<CallInst>(Builder2.CreateCall(derivcall_"
       << dfnc_name << ", marg, Defs));\n"
       << "    Value *resval = cublasv2 ? (Value*)Builder2.CreateLoad("
       << retTyStr << ", marg[marg.size()-1]) : (Value*)cubcall;\n";
  }
  os << "    SmallVector<Value*, 1> resvec(1, to_blas_fp_callconv("
        "Builder2, resval, "
     << retByRefStr << ", " << retBlasTyStr
     << ", allocationBuilder, \"blascall\"));\n"
     << "    resvec;\n";
  os << " })\n";
}

void rev_call_arg(bool forward, const DagInit *ruleDag,
                  const TGPattern &pattern, size_t pos, raw_ostream &os,
                  const StringMap<Twine> &vars) {
  const auto nameMap = pattern.getArgNameMap();
  const auto typeMap = pattern.getArgTypeMap();
  auto arg = ruleDag->getArg(pos);
  if (auto Dag = dyn_cast<DagInit>(arg)) {
    auto Def = cast<DefInit>(Dag->getOperator())->getDef();

    if (Def->isSubClassOf("MagicInst")) {
      if (Def->getName() == "Rows" || Def->isSubClassOf("Rows")) {
        os << "({";
        for (size_t i = Dag->getNumArgs() - 1;; i--) {
          os << "auto brow_" << i << " = ";
          rev_call_arg(forward, Dag, pattern, i, os, vars);
          os << "; ";
          if (i == 0)
            break;
        }
        if (Dag->getNumArgs() == 1)
          os << "SmallVector<Value*, 1> vals = {to_blas_callconv(Builder2, ";
        os << "get_blas_row(Builder2, ";
        for (size_t i = 0; i < Dag->getNumArgs(); i++) {
          os << "brow_" << i;
          os << ", ";
        }
        os << "byRef, cublas)";
        if (Dag->getNumArgs() == 1)
          os << "[0], byRef, cublas, julia_decl_type, allocationBuilder, "
                "\"\")}; vals";
        os << ";})";
        return;
      }
      if (Def->getName() == "Concat") {
        os << "({";
        for (size_t i = 0; i < Dag->getNumArgs(); i++) {
          os << "auto concat_" << i << " = ";
          rev_call_arg(forward, Dag, pattern, i, os, vars);
          os << "; ";
        }
        os << "concat_values<";
        for (size_t i = 0; i < Dag->getNumArgs(); i++) {
          if (i != 0)
            os << ", ";
          os << "ArrayRef<Value*>";
        }
        os << ">(";
        for (size_t i = 0; i < Dag->getNumArgs(); i++) {
          if (i != 0)
            os << ", ";
          os << "concat_" << i;
        }
        os << "); })";
        return;
      }
      if (Def->getName() == "ld") {
        if (Dag->getNumArgs() != 5)
          PrintFatalError(pattern.getLoc(), "only 5-arg ld operands supported");
        //(ld $A, $transa, $lda, $m, $k)
        const auto ldName = Dag->getArgNameStr(2);
        const auto dim1Name = Dag->getArgNameStr(3);
        const auto dim2Name = Dag->getArgNameStr(4);
        const auto matName = Dag->getArgNameStr(0);
        const auto matIdx = nameMap.lookup(matName);
        const auto relDims = pattern.getRelatedLengthArgs(matIdx);
        bool isSideSquare =
            relDims.size() == 3 && typeMap.lookup(relDims[0]) == ArgType::side;
        bool hasLayout =
            typeMap.count(0) && typeMap.lookup(0) == ArgType::cblas_layout;
        os << "(cache_" << matName
           << " ? SmallVector<Value *, 1>{get_cached_mat_width(Builder2, ";
        rev_call_arg(forward, Dag, pattern, 1, os, vars);
        os << ", arg_" << ldName << ", arg_" << dim1Name << ", arg_" << dim2Name
           << ", true, byRef, cublas";
        if (hasLayout && !isSideSquare)
          os << ", cblas ? arg_layout : nullptr";
        os << ")} : SmallVector<Value *, 1>{arg_" << ldName << "})";
        return;
      }
      if (Def->getName() == "MatLD") {
        if (Dag->getNumArgs() != 3)
          PrintFatalError(pattern.getLoc(),
                          "only 3-arg MatLD operands supported");
        const auto layoutName = Dag->getArgNameStr(0);
        os << "({ SmallVector<Value *, 1> m_ar, n_ar;\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 1, os, vars);
        os << ") m_ar.push_back(tmp);\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 2, os, vars);
        os << ") n_ar.push_back(tmp);\n"
           << "assert(m_ar.size() == 1 && n_ar.size() == 1);\n"
           << "Value *res = m_ar[0];\n"
           << "if (cblas && m_ar[0] != n_ar[0] && !isa<UndefValue>(arg_"
           << layoutName << ")) {\n"
           << "  Value *isRM = Builder2.CreateICmpEQ(arg_" << layoutName
           << ", ConstantInt::get(type_" << layoutName << ", 101));\n"
           << "  res = CreateSelect(Builder2, isRM, n_ar[0], m_ar[0]);\n"
           << "}\n"
           << "SmallVector<Value *, 1>{res}; })";
        return;
      }
      if (Def->getName() == "NonEmptyLen") {
        if (Dag->getNumArgs() != 3)
          PrintFatalError(pattern.getLoc(), "NonEmptyLen expects (m, n, len)");
        const auto mName = Dag->getArgNameStr(0);
        const auto nName = Dag->getArgNameStr(1);
        os << "({ SmallVector<Value *, 1> len_ar;\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 2, os, vars);
        os << ") len_ar.push_back(tmp);\n"
           << "assert(len_ar.size() == 1);\n"
           << "Value *res = len_ar[0];\n"
           << "auto *mCI = dyn_cast<ConstantInt>(arg_" << mName << ");\n"
           << "auto *nCI = dyn_cast<ConstantInt>(arg_" << nName << ");\n"
           << "if (!(mCI && mCI->getValue().isStrictlyPositive() && nCI && "
              "nCI->getValue().isStrictlyPositive())) {\n"
           << "  Value *zero = ConstantInt::get(intType, 0);\n"
           << "  Value *mVal = load_if_ref(Builder2, intType, arg_" << mName
           << ", byRef);\n"
           << "  Value *nVal = load_if_ref(Builder2, intType, arg_" << nName
           << ", byRef);\n"
           << "  Value *mEmpty = Builder2.CreateICmpSLE(mVal, zero);\n"
           << "  Value *nEmpty = Builder2.CreateICmpSLE(nVal, zero);\n"
           << "  Value *empty = Builder2.CreateOr(mEmpty, nEmpty);\n"
           << "  Value *lenVal = load_if_ref(Builder2, intType, len_ar[0], "
              "byRef);\n"
           << "  Value *effLen = CreateSelect(Builder2, empty, zero, lenVal);\n"
           << "  res = to_blas_callconv(Builder2, effLen, byRef, cublas, "
              "julia_decl_type, allocationBuilder, \"eff.len\");\n"
           << "}\n"
           << "SmallVector<Value *, 1>{res}; })";
        return;
      }
      if (Def->getName() == "BlasConjIfNotC") {
        if (Dag->getNumArgs() != 2)
          PrintFatalError(pattern.getLoc(),
                          "BlasConjIfNotC expects (scalar, trans)");
        const auto transName = Dag->getArgNameStr(1);
        os << "({ SmallVector<Value *, 1> carg;\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 0, os, vars);
        os << ") carg.push_back(tmp);\n"
           << "assert(carg.size() == 1);\n"
           << "Value *unless = blas.isComplex() ? is_conj_trans(Builder2, arg_"
           << transName << ", byRef, cublas) : nullptr;\n"
           << "SmallVector<Value *, 1> res = {blas.isComplex() ? "
              "emitBlasConjArg(Builder2, fpType, carg[0], allocationBuilder, "
              "\"conj\", unless) : carg[0]};\n"
           << "res; })";
        return;
      }
      if (Def->getName() == "is_left") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "only 1-arg ld operands supported");
        const auto sideName = Dag->getArgNameStr(0);
        os << "{to_blas_callconv(Builder2, is_left(Builder2, arg_" << sideName
           << ", byRef, cublas), byRef, cublas, julia_decl_type, "
              "allocationBuilder, \"isleft\")}";
        return;
      }
      if (Def->getName() == "BlasConj") {
        // (BlasConj $alpha), (BlasConj $alpha, $trans), which leaves alpha as
        // it is if trans is 'T', or (BlasConj $alpha, $trans, $ifN), which
        // also leaves it if ifN is not 'N'.
        if (Dag->getNumArgs() < 1 || Dag->getNumArgs() > 3)
          PrintFatalError(pattern.getLoc(),
                          "BlasConj takes a scalar and up to two trans flags");
        os << "({ SmallVector<Value *, 1> carg;\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 0, os, vars);
        os << ") carg.push_back(tmp);\n"
           << "assert(carg.size() == 1);\n"
           << "Value *unless = nullptr;\n";
        // Each test of a flag is bound to a local: as sibling arguments of one
        // call, the compiler would choose the order they are emitted in.
        if (Dag->getNumArgs() >= 2) {
          os << "if (blas.isComplex()) {\n"
             << "  unless = is_plain_trans(Builder2, arg_"
             << Dag->getArgNameStr(1) << ", byRef, cublas);\n";
          if (Dag->getNumArgs() == 3)
            os << "  Value *notN = Builder2.CreateNot(is_normal(Builder2, arg_"
               << Dag->getArgNameStr(2) << ", byRef, cublas));\n"
               << "  unless = Builder2.CreateOr(unless, notN);\n";
          os << "}\n";
        }
        os << "SmallVector<Value *, 1> res = {blas.isComplex() ? "
              "emitBlasConjArg(Builder2, fpType, carg[0], allocationBuilder, "
              "\"conj\", unless) : carg[0]};\n"
           << "res; })";
        return;
      }
      if (Def->getName() == "ToComplex") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "only 1-arg ToComplex supported");
        os << "({ SmallVector<Value *, 1> rarg;\n"
           << "for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 0, os, vars);
        os << ") rarg.push_back(tmp);\n"
           << "assert(rarg.size() == 1);\n"
           << "SmallVector<Value *, 1> res = {blas.isComplex() ? "
              "emitBlasRealToComplexArg(Builder2, fpType, realFpType, rarg[0], "
              "byRefFloat, blasFPType, allocationBuilder, \"to.complex\") : "
              "rarg[0]};\n"
           << "res; })";
        return;
      }
      if (Def->getName() == "PrimalRet") {
        if (Dag->getNumArgs() != 0)
          PrintFatalError(pattern.getLoc(), "PrimalRet takes no arguments");
        os << "({ SmallVector<Value *, 1> pret;\n"
           << "if (primal_ret) {\n"
           << "  Value *kept = "
           << (forward ? "primal_ret" : "lookup(primal_ret, Builder2)") << ";\n"
           << "  pret.push_back(to_blas_fp_callconv(Builder2, kept, "
           << (has_real_return(pattern.getName())
                   ? "byRefRealFloat, blasRealFPType"
                   : "byRefFloat, blasFPType")
           << ", allocationBuilder, \"primal.ret\"));\n"
           << "} else {\n"
           << "  for (auto tmp : ";
        emit_nested_blas_call(forward, pattern, /*callDag=*/nullptr,
                              pattern.getName(), Dag, os, vars);
        os << ") pret.push_back(tmp);\n"
           << "}\n"
           << "pret; })";
        return;
      }
      if (Def->getName() == "HermTrans") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "HermTrans takes a trans argument");
        const auto transName = Dag->getArgNameStr(0);
        os << "{blas.isComplex() ? conj_trans_like(Builder2, arg_" << transName
           << ", byRef, cublas, charType, allocationBuilder, \"" << transName
           << "\") : arg_" << transName << '}';
        return;
      }
      if (Def->getName() == "trans_to_side") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(),
                          "only 1-arg trans_to_side operands supported");
        const auto transName = Dag->getArgNameStr(0);
        os << "({ Value *normal = is_normal(Builder2, arg_" << transName
           << ", byRef, cublas); Value *res;\n"
           << "if (cublas && !byRef) {\n"
           << "  res = CreateSelect(Builder2, normal, "
              "ConstantInt::get(type_"
           << transName << ", 0), ConstantInt::get(type_" << transName
           << ", 1));\n"
           << "} else if (!byRef && type_" << transName
           << "->isIntegerTy(32)) {\n"
           << "  res = CreateSelect(Builder2, normal, "
              "ConstantInt::get(type_"
           << transName << ", 141), ConstantInt::get(type_" << transName
           << ", 142));\n"
           << "} else {\n"
           << "  res = CreateSelect(Builder2, normal, "
              "ConstantInt::get(charType, 'L'), "
              "ConstantInt::get(charType, 'R'));\n"
           << "}\n"
           << "SmallVector<Value *, 1> vs = {to_blas_callconv(Builder2, res, "
              "byRef, cublas, julia_decl_type, allocationBuilder, "
              "\"trans_to_side."
           << transName << "\")}; vs; })";
        return;
      }
      if (Def->getName() == "side_to_trans") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(),
                          "only 1-arg side_to_trans operands supported");
        const auto sideName = Dag->getArgNameStr(0);
        os << "({ Value *left = is_left(Builder2, arg_" << sideName
           << ", byRef, cublas); Value *res;\n"
           << "if (cublas && !byRef) {\n"
           << "  res = CreateSelect(Builder2, left, "
              "ConstantInt::get(type_"
           << sideName << ", 0), ConstantInt::get(type_" << sideName
           << ", 1));\n"
           << "} else if (!byRef && type_" << sideName
           << "->isIntegerTy(32)) {\n"
           << "  res = CreateSelect(Builder2, left, "
              "ConstantInt::get(type_"
           << sideName << ", 111), ConstantInt::get(type_" << sideName
           << ", 112));\n"
           << "} else {\n"
           << "  Value *V = load_if_ref(Builder2, charType, arg_" << sideName
           << ", byRef);\n"
           << "  Value *nCh = CreateSelect(Builder2, "
              "Builder2.CreateICmpEQ(V, ConstantInt::get(charType, 'l')), "
              "ConstantInt::get(charType, 'n'), "
              "ConstantInt::get(charType, 'N'));\n"
           << "  Value *tCh = CreateSelect(Builder2, "
              "Builder2.CreateICmpEQ(V, ConstantInt::get(charType, 'r')), "
              "ConstantInt::get(charType, 't'), "
              "ConstantInt::get(charType, 'T'));\n"
           << "  res = CreateSelect(Builder2, left, nCh, tCh);\n"
           << "}\n"
           << "SmallVector<Value *, 1> vs = {to_blas_callconv(Builder2, res, "
              "byRef, cublas, julia_decl_type, allocationBuilder, "
              "\"side_to_trans."
           << sideName << "\")}; vs; })";
        return;
      }
    } else if (Def->getName() == "Shadow" || Def->isSubClassOf("Shadow")) {
      if (Dag->getNumArgs() != 1)
        PrintFatalError(pattern.getLoc(), "only single op shadow supported");
      if (!Dag->getArgName(0))
        PrintFatalError(pattern.getLoc(),
                        "only shadow of arg name is supported");

      auto name = Dag->getArgName(0)->getAsUnquotedString();
      os << "{d_" << name;
      ssize_t argPosition = -1;
      for (size_t i = 0; i < pattern.getArgNames().size(); i++) {
        if (pattern.getArgNames()[i] == name) {
          argPosition = i;
          break;
        }
      }
      if (argPosition == -1) {
        errs() << "couldn't find name: " << name << " ap=" << argPosition
               << "\n";
        PrintFatalError(Def->getLoc(), "arg not in inverted nameMap!");
      }
      auto ty = pattern.getTypeOfArg(name);
      if (ty == ArgType::vincData || ty == ArgType::mldData) {
        auto incName = pattern.getArgNames()[argPosition + 1];
        os << ", arg_" << incName;
      } else {
        assert(ty == ArgType::fp || ty == ArgType::real_fp ||
               ty == ArgType::fp_out || ty == ArgType::ap);
      }
      os << '}';
      return;
    }
    if (Def->getName() == "InactiveArgSpec" ||
        Def->isSubClassOf("InactiveArgSpec")) {
      if (Def->getValueAsBit("asserting")) {
        os << "            ({std::string s;\n";
        os << "            llvm::raw_string_ostream ss(s);\n";
        os << "            ss << \"in Mode: \" << to_string(Mode) << "
              "\"\\n\";\n";
        os << "            ss << \"cannot handle blas argument within "
           << pattern.getName() << " of \" << call;\n";
        os << "            EmitNoDerivativeError(ss.str(), call, gutils, "
              "Builder2);\n";
        os << "            ArrayRef<Value*>(); })";
      }
      return;
    }
    if (Def->isSubClassOf("Binop")) {
      auto op = Def->getValueAsString("s");
      os << "({";
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        os << "SmallVector<Value*, 1> marg_" << i << ";\n";
        os << " for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, i, os, vars);
        os << " ) marg_" << i << ".push_back(tmp);\n";
      }
      os << "SmallVector<Value*, 1> vals;\n";
      os << "for(size_t i=0; i<marg_" << (Dag->getNumArgs() - 1)
         << ".size(); i++) {\n";

      const auto tys = Def->getValueAsListOfStrings("tys");
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        bool isFP = tys[i] == "fpType";
        bool isRealFP = tys[i] == "realFpType";
        const char *refFlag =
            isFP ? "byRefFloat" : (isRealFP ? "byRefRealFloat" : "byRef");
        os << "  auto subarg_" << i << " = ";
        if (op != "Select" || i == 0)
          os << "load_if_ref(Builder2, " << tys[i] << ", marg_" << i << "[marg_"
             << i << ".size() == 1 ? 0 : i], " << refFlag << ')';
        else if (op == "Select" && i == 2)
          os << "Builder2.CreateBitCast(marg_2[marg_2.size() == 1 ? 0 : i], "
                "marg_1[marg_1.size() == 1 ? 0 : i]->getType())";
        else
          os << "marg_" << i << "[marg_" << i << ".size() == 1 ? 0 : i]";
        os << ";\n";
      }

      if (op == "FDivOrZero") {
        if (Dag->getNumArgs() != 2)
          PrintFatalError(pattern.getLoc(), "FDivOrZero takes two operands");
        bool resRealFP = tys[0] == "realFpType";
        os << "  Value *quot = Builder2.CreateFDiv(subarg_0, subarg_1);\n";
        os << "  Value *isZero = Builder2.CreateFCmpOEQ(subarg_1, "
              "ConstantFP::get(subarg_1->getType(), 0.0));\n";
        os << "  Value *sel = CreateSelect(Builder2, isZero, "
              "ConstantFP::get(quot->getType(), 0.0), quot);\n";
        os << "  vals.push_back(to_blas_fp_callconv(Builder2, sel, "
           << (resRealFP ? "byRefRealFloat, blasRealFPType"
                         : "byRefFloat, blasFPType")
           << ", allocationBuilder, \"FDivOrZero\"));\n"
              " }\n vals; })";
        return;
      }
      os << "  vals.push_back(";
      if (op != "Select")
        os << "to_blas_callconv(Builder2, ";
      if (op == "Select")
        os << " CreateSelect(Builder2, ";
      else
        os << "Builder2.Create" << op << "(";

      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        if (i != 0)
          os << ", ";
        os << "subarg_" << i;
      }
      if (op != "Select")
        os << "), byRef, cublas, julia_decl_type, "
              "allocationBuilder, \""
           << Def->getValueAsString("s") << "\" )";
      else
        os << ")";
      os << ");\n }\n vals; })";
      return;
    }
    if (Def->isSubClassOf("BlasCall")) {
      emit_nested_blas_call(forward, pattern, Dag, Def->getValueAsString("s"),
                            Dag, os, vars);
      return;
    }
    if (Def->getName() == "FirstUse" || Def->isSubClassOf("FirstUse")) {
      auto var = Def->getValueAsString("var");
      os << "({";
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        os << "SmallVector<Value*, 1> farg_" << i << ";\n";
        os << " for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, i, os, vars);
        os << " ) farg_" << i << ".push_back(tmp);\n";
      }
      os << "SmallVector<Value*, 1> vals;\n";
      os << "for (size_t i=0; i<farg_0.size(); i++)\n";
      os << "  vals.push_back(farg_0[i] == farg_1[i] ? farg_0[i] : "
            "CreateSelect(Builder2, first_use_"
         << var << ", farg_0[i], farg_1[i]));\n";
      if (forward)
        os << "first_use_" << var << " = andCond(Builder2, first_use_" << var
           << ", notCond(Builder2, callCond));\n";
      else
        os << "first_use_" << var << " = Builder2.getFalse();\n";

      os << " vals; })";
      return;
    }
    if (Def->getName() == "First") {
      os << "({";
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        os << "SmallVector<Value*, 1> sarg;\n";
        os << " for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, 0, os, vars);
        os << " ) { sarg.push_back(tmp); break; }\n";
      }
      os << " sarg; })";
      return;
    }
    if (Def->getName() == "Lookup" || Def->getName() == "LoadLookup") {
      os << "({";
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        os << "SmallVector<Value*, 1> larg_" << i << ";\n";
        os << " for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, i, os, vars);
        os << " ) larg_" << i << ".push_back(tmp);\n";
      }
      os << " Value *ptr = larg_1[0];\n";

      os << " Value *ld_lookup = load_if_ref(Builder2, intType, larg_1[1], "
            "byRef);\n";

      auto SDI = dyn_cast<DagInit>(Dag->getArg(1));
      auto SDI2 =
          SDI ? dyn_cast<DefInit>(SDI->getOperator())->getDef() : nullptr;
      auto SDI3 = (SDI2 && SDI2->getName() == "Concat")
                      ? dyn_cast<DefInit>(SDI->getArg(0))
                      : nullptr;
      bool constint = SDI3 && SDI3->getDef()->isSubClassOf("ConstantInt");

      if (Dag->getNumArgs() == 4) {
        os << " Value *layoutptr = cblas ? load_if_ref(Builder2, charType, "
              "larg_0[0], "
              "byRef) : nullptr;\n";
      } else {
        os << " Value *layoutptr = nullptr;\n";
      }
      os << " Value *row = load_if_ref(Builder2, "
            "intType, larg_2[0], byRef);\n";
      if (Dag->getNumArgs() == 4) {
        os << " Value *col = load_if_ref(Builder2, "
              "intType, larg_3[0], byRef);\n";
      } else {
        os << " Value *col = nullptr;\n";
      }
      if (constint)
        os << " ptr = nullptr;\n";
      os << " ptr = lookup_with_layout(Builder2, fpType, layoutptr, ptr, "
            "ld_lookup, row, col);\n";
      if (constint)
        os << " ptr = to_blas_callconv(Builder2, ptr, byRef, cublas, nullptr, "
              "allocationBuilder, \"offset\");\n";
      if (Def->getName() == "LoadLookup") {
        os << "  if (!byRefFloat) ptr = Builder2.CreateLoad(fpType, ptr);\n";
        os << "  SmallVector<Value*, 1> vals = { ptr };\n";
      } else {
        os << "  SmallVector<Value*, 1> vals = { ptr, larg_1[1] };\n";
      }
      os << "vals; })";
      return;
    }

    errs() << *Dag << "\n";
    errs() << *Def << "\n";
    errs() << Def->getName() << "\n";
    PrintFatalError(Def->getLoc(), "Dag/Def that isn't a DiffeRet!!");
  } else if (auto DefArg = dyn_cast<DefInit>(arg)) {
    auto Def = DefArg->getDef();
    if (Def->isSubClassOf("DiffeRetIndex")) {
      os << "{dif}";
    } else if (Def->isSubClassOf("input")) {
      auto name = Def->getValueAsString("name");
      os << "{input_" << name;
      size_t argPosition = (size_t)(-1);
      for (size_t i = 0; i < pattern.getArgNames().size(); i++) {
        if (pattern.getArgNames()[i] == name) {
          argPosition = i;
          break;
        }
      }
      if (argPosition == (size_t)(-1)) {
        errs() << "couldn't find name: " << name << " ap=" << argPosition
               << "\n";
        PrintFatalError(Def->getLoc(), "arg not in inverted nameMap!");
      }
      auto ty = pattern.getTypeOfArg(name);
      auto incName = pattern.getArgNames()[argPosition + 1];
      if (ty == ArgType::vincData)
        os << ", (" << (pattern.cacheAfterPrimal() ? "cache_input_" : "cache_")
           << name << " ? const_one : arg_" << incName << ')';
      else
        assert(ty == ArgType::fp || ty == ArgType::ap ||
               ty == ArgType::mldData);
      os << "}";
    } else if (Def->isSubClassOf("use")) {
      auto name = Def->getValueAsString("name");
      os << "{mat_" << name << "}";
    } else if (Def->isSubClassOf("Constant")) {
      auto val = Def->getValueAsString("value");
      os << "{to_blas_fp_callconv(Builder2, getBlasFPConstant(fpType, " << val
         << "), byRefFloat, blasFPType, allocationBuilder, \"constant.fp."
         << val << "\")}";
    } else if (Def->isSubClassOf("RealConstant")) {
      auto val = Def->getValueAsString("value");
      os << "{to_blas_fp_callconv(Builder2, ConstantFP::get(realFpType, " << val
         << "), byRefRealFloat, blasRealFPType, allocationBuilder, "
            "\"constant.rfp."
         << val << "\")}";
    } else if (Def->isSubClassOf("Char")) {
      auto val = Def->getValueAsString("value");
      if (val == "N") {
        os << "{to_blas_callconv(Builder2, valueN, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.N\")}";
      } else if (val == "T") {
        os << "{to_blas_callconv(Builder2, valueT, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.T\")}";
      } else if (val == "G") {
        os << "{to_blas_callconv(Builder2, valueG, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.G\")}";
      } else if (val == "r") {
        os << "{to_blas_callconv(Builder2, valuer, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.r\")}";
      } else if (val == "l") {
        os << "{to_blas_callconv(Builder2, valuel, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.l\")}";
      } else if (val == "R") {
        os << "{to_blas_callconv(Builder2, valueR, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.R\")}";
      } else if (val == "L") {
        os << "{to_blas_callconv(Builder2, valueL, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.L\")}";
      } else if (val == "U") {
        os << "{to_blas_callconv(Builder2, valueU, byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.U\")}";
      } else if (val == "C") {
        os << "{to_blas_callconv(Builder2, blas.isComplex() ? valueC : valueT, "
              "byRef, cublas, nullptr, "
              "allocationBuilder, \"constant.char.C\")}";
        // C is not supported yet
        //} else if (val == "C") {
      } else {
        errs() << "unknown char: '" << val << "'\n";
        PrintFatalError(Def->getLoc(), "unknown char");
      }
    } else if (Def->isSubClassOf("Alloca")) {
      auto val = Def->getValueAsInt("value");
      (void)val;
      assert(val == 1);
      os << "{allocationBuilder.CreateAlloca(intType)}";
    } else if (Def->isSubClassOf("ConstantInt")) {
      auto val = Def->getValueAsInt("value");
      os << "{to_blas_callconv(Builder2, ConstantInt::get(intType, " << val
         << "), byRef, cublas, julia_decl_type, allocationBuilder, "
            "\"constant.int."
         << val << "\")}";
    } else if (Def->isSubClassOf("transpose")) {
      auto name = Def->getValueAsString("name");
      os << "{(arg_transposed_" << name
         << " = (!gutils->runtimeActivity && arg_transposed_" << name
         << ") ? arg_transposed_" << name << " : "
         << "transpose(blas.floatType, Builder2, arg_" << name
         << ", byRef, cublas, charType, allocationBuilder, \"" << name
         << "\"))}";
    } else {
      errs() << Def->getName() << "\n";
      PrintFatalError(Def->getLoc(), "Unknown Def (1)");
    }
  } else {
    auto name = ruleDag->getArgNameStr(pos);
    if (name == "") {
      llvm::errs() << "ruleDag: " << *ruleDag << "\n";
      PrintFatalError(pattern.getLoc(),
                      "arg has no name!" + std::to_string(pos));
      assert(name != "");
    }
    auto varfn = vars.find(name);
    if (varfn != vars.end()) {
      os << "{" << varfn->second << "}";
      return;
    }
    // get the position of the argument in the primary blas call
    if (nameMap.count(name) != 1) {
      errs() << "couldn't find name: " << name << "\n";
      PrintFatalError(pattern.getLoc(), "arg not in nameMap!");
    }
    assert(nameMap.count(name) == 1);

    auto argPosition = nameMap.lookup(name);
    // and based on that get the fp/int + scalar/vector type
    auto ty = typeMap.lookup(argPosition);

    switch (ty) {
    case ArgType::cblas_layout:
    case ArgType::len:
    case ArgType::fp:
    case ArgType::real_fp:
    case ArgType::fp_out:
    case ArgType::ap:
    case ArgType::trans:
    case ArgType::diag:
    case ArgType::uplo:
    case ArgType::side:
    case ArgType::info:
    case ArgType::vincInc:
    case ArgType::vincData:
    case ArgType::mldLD:
    case ArgType::mldData: {
      os << "{";
      os << "arg_" << name;
      if (ty == ArgType::vincData) {
        auto incName = pattern.getArgNames()[argPosition + 1];
        os << ", (cache_" << name << " ? const_one : arg_" << incName << ")";
      }
      if (ty == ArgType::mldData) {
        auto ldName = pattern.getArgNames()[argPosition + 1];
        // if this matrix got cached, we need more complex logic
        // to determine the next arg. Assume users do this manually
      }

      os << "}";
      return;
    }
    default:
      errs() << "forward: " << forward << " name: " << name
             << " typename: " << ty << "\n";
      PrintFatalError(pattern.getLoc(), "arg type not implemented!");
    }
  }
}

// fill the result string and return the number of added args
void rev_call_args(bool forward, Twine argName, const TGPattern &pattern,
                   const DagInit *ruleDag, raw_ostream &os, StringRef func,
                   ArgType ty, const StringMap<Twine> &vars,
                   const TGPattern *callee) {
  const auto nameMap = pattern.getArgNameMap();
  size_t numArgs = ruleDag->getNumArgs();

  os << "        std::vector<Value *>" << argName << ";\n";

  // layout exist only under the cBLas ABI and not for all fncs.
  bool fncHasLayout = (ruleDag->getArgNameStr(0) == "layout");
  if (fncHasLayout) {
    // Fnc has a layout if cBLAS, that makes it more complex.
    // Distinguish later trough byRef if it is cblas (thus has layout)
    os << "        if (cblas) " << argName << ".push_back(arg_layout);\n";
  }
  os << "        if (cublas) " << argName << ".push_back(";
  if (!forward)
    os << "lookup(";
  os << "arg_handle";
  if (!forward)
    os << ", Builder2)";
  os << ");\n";

  bool inLeadingFlags = (callee != nullptr);
  for (size_t pos = fncHasLayout ? 1 : 0; pos < numArgs; pos++) {
    std::string cblasEnum;
    if (inLeadingFlags) {
      const auto &calleeTypes = callee->getArgTypeMap();
      auto tyIt = calleeTypes.find(pos);
      if (tyIt != calleeTypes.end() &&
          (tyIt->second == ArgType::trans || tyIt->second == ArgType::uplo ||
           tyIt->second == ArgType::diag || tyIt->second == ArgType::side)) {
        if (auto *DI = dyn_cast<DefInit>(ruleDag->getArg(pos)))
          if (DI->getDef()->isSubClassOf("Char"))
            cblasEnum = getCblasFlagEnumExpr(
                tyIt->second, DI->getDef()->getValueAsString("value"));
      } else {
        inLeadingFlags = false;
      }
    }
    if (!cblasEnum.empty()) {
      os << "        if (cblas && blasCharType->isIntegerTy(32))\n"
         << "          " << argName
         << ".push_back(ConstantInt::get(blasCharType, " << cblasEnum << "));\n"
         << "        else\n"
         << "          for (auto item : ";
      rev_call_arg(forward, ruleDag, pattern, pos, os, vars);
      os << ") " << argName << ".push_back(item);\n";
    } else {
      os << "        for (auto item : ";
      rev_call_arg(forward, ruleDag, pattern, pos, os, vars);
      os << ") " << argName << ".push_back(item);\n";
    }
  }
  os << "        if (byRef) {\n";
  int n = 0;
  if (callee) {
    for (const auto &entry : callee->getArgTypeMap()) {
      ArgType at = entry.second;
      if (at == ArgType::trans || at == ArgType::uplo || at == ArgType::diag ||
          at == ArgType::side)
        n++;
    }
  }
  if (n != 0) {
    os << "    auto tmpF_" << func
       << " = gutils->oldFunc->getParent()->getFunction(\n"
       << "  getRenamedPerCallingConv(called->getName(), blas.funcName(\""
       << func << "\")));\n";

    for (int i = 0; i < n; i++)
      os << "           " << argName << ".push_back(ConstantInt::get((tmpF_"
         << func << " && tmpF_" << func
         << "->getFunctionType()->getNumParams() > " << argName
         << ".size() ) ? tmpF_" << func << "->getFunctionType()->getParamType("
         << argName << ".size()) : intType, 1));\n";
  }
  os << "        }\n";
  if (ty == ArgType::fp) {
    os << "           if (cublasv2) " << argName
       << ".push_back(allocationBuilder.CreateAlloca(fpType));\n";
  } else if (ty == ArgType::real_fp) {
    os << "           if (cublasv2) " << argName
       << ".push_back(allocationBuilder.CreateAlloca(realFpType));\n";
  }
}

void emit_tmp_free(const Record *Def, raw_ostream &os, StringRef builder) {
  const auto args = Def->getValueAsListOfStrings("args");
  // allocating tmp variables is optional, return if not required
  if (args.size() == 0)
    return;
  const auto matName = args[0];
  const std::string allocName = ("mat_" + matName).str();
  os << "    FreeBlasTmp(" << builder << ", cublas, true_" << allocName
     << ", ident_" << allocName << ");\n";
}

void emit_tmp_creation(const Record *Def, raw_ostream &os, StringRef builder) {
  const auto args = Def->getValueAsListOfStrings("args");
  // allocating tmp variables is optional, return if not required
  if (args.size() == 0)
    return;

  // First, let's prepare some cache for the vec or mat
  assert(args.size() >= 2);
  auto action = args[1];
  assert(action == "product" || action == "is_normal" ||
         action == "triangular" || action == "vector" || action == "is_left");
  if (action == "product") {
    const auto matName = args[0];
    const std::string dim1 = ("arg_" + args[2]).str();
    const std::string dim2 = ("arg_" + args[3]).str();
    os << "    Value *len1 = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n"
       << "    Value *len2 = load_if_ref(" << builder << ", intType," << dim2
       << ", byRef);\n"
       << "    Value *size_" << matName << " = " << builder
       << ".CreateNUWMul(len1, len2, \"size_" << matName << "\");\n";
  } else if (action == "is_normal") {
    assert(args.size() == 5);
    const auto vecName = args[0];
    const std::string trans = ("arg_" + args[2]).str();
    const std::string dim1 = ("arg_" + args[3]).str();
    const std::string dim2 = ("arg_" + args[4]).str();
    os << "    Value *len1 = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n"
       << "    Value *len2 = load_if_ref(" << builder << ", intType," << dim2
       << ", byRef);\n";
    os << "    Value *size_" << vecName << " = " << builder
       << ".CreateSelect(is_normal(" << builder << ", " << trans
       << ", byRef, cublas), len1, len2);\n";
  } else if (action == "is_left") {
    assert(args.size() == 5);
    const auto vecName = args[0];
    const std::string trans = ("arg_" + args[2]).str();
    const std::string dim1 = ("arg_" + args[3]).str();
    const std::string dim2 = ("arg_" + args[4]).str();
    os << "    Value *len1 = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n"
       << "    Value *len2 = load_if_ref(" << builder << ", intType," << dim2
       << ", byRef);\n";
    os << "    Value *size_" << vecName << " = " << builder
       << ".CreateSelect(is_left(" << builder << ", " << trans
       << ", byRef, cublas), len1, len2);\n";
  } else if (action == "vector") {
    assert(args.size() == 3);
    const auto vecName = args[0];
    const std::string dim1 = ("arg_" + args[2]).str();
    os << "    Value *len1 = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n";
    os << "    Value *size_" << vecName << " = len1;\n";
  } else if (action == "triangular") {
    assert(args.size() == 3);
    const auto vecName = args[0];
    const std::string dim1 = ("arg_" + args[2]).str();
    os << "    Value *len = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n";
    //  Size has to be (at least)
    //  ( ( n*( n + 1 ) )/2 )
    os << "    Value *size_" << vecName << " = " << builder
       << ".CreateMul(len, len);\n";
  }
  const auto matName = args[0];
  const std::string allocName = ("mat_" + matName).str();
  // cuBLAS takes its vectors and matrices in device memory.
  os << "    MDNode *ident_" << allocName << " = nullptr;\n"
     << "    Value * true_" << allocName << " = CreateBlasTmp(" << builder
     << ", allocationBuilder, cublas, fpType, size_" << matName << ", \""
     << allocName << "\", ident_" << allocName << ");\n";
  os << "    Value * " << allocName << " = true_" << allocName << ";\n"
     << "    if (type_vec_like->isIntegerTy()) {\n"
     << "      " << allocName << " = " << builder << ".CreatePtrToInt("
     << allocName << ", type_vec_like);\n"
     << "    } else if (" << allocName << "->getType() != type_vec_like){\n"
     << "      " << allocName << " = " << builder << ".CreatePointerCast("
     << allocName << ", type_vec_like);\n"
     << "    }\n";
}

void if_rule_condition_inner(const TGPattern &pattern, const DagInit *ruleDag,
                             StringRef name, StringRef tab, raw_ostream &os,
                             llvm::StringSet<> &seen) {
  auto opName = ruleDag->getOperator()->getAsString();
  auto Def = cast<DefInit>(ruleDag->getOperator())->getDef();
  if (Def->isSubClassOf("GuardedSeq"))
    return;
  if (opName == "Shadow" || Def->isSubClassOf("Shadow")) {
    if (ruleDag->getNumArgs() != 1)
      PrintFatalError(pattern.getLoc(), "only single op shadow supported");
    if (!ruleDag->getArgName(0))
      PrintFatalError(pattern.getLoc(), "only shadow of arg name is supported");

    auto name = ruleDag->getArgName(0)->getAsUnquotedString();
    seen.insert(name);
  }
  for (size_t pos = 0; pos < ruleDag->getNumArgs();) {
    auto arg = ruleDag->getArg(pos);
    if (auto sub_Dag = dyn_cast<DagInit>(arg)) {
      if_rule_condition_inner(pattern, sub_Dag, name, tab, os, seen);
    }
    pos++;
  }
}

// primal arguments are always available,
// shadow arguments (d_<X>) might not, so check if they are active
void emit_if_rule_condition(const TGPattern &pattern, const DagInit *ruleDag,
                            StringRef name, StringRef tab, raw_ostream &os,
                            StringRef extraCond = "") {
  llvm::StringSet<> seen = llvm::StringSet<>();

  if_rule_condition_inner(pattern, ruleDag, name, tab, os, seen);

  // this will only run once, at the end of the outermost call
  os << tab << "if (";
  bool seenAnd = false;
  if (name.size()) {
    os << "active_" << name;
    seenAnd = true;
  }
  for (auto name : seen.keys()) {
    if (seenAnd)
      os << " && ";
    os << "d_" << name.str();
    seenAnd = true;
  }
  if (extraCond.size()) {
    if (seenAnd)
      os << " && ";
    os << extraCond;
  }
  os << ") {\n";
}

// The derivative code only obtains the shadow of an argument where it uses
// it, as the shadow need not exist otherwise. Each use is described by the
// arguments that all have to be active for the code that makes it to be
// emitted.
using ShadowUses = std::vector<std::set<std::string>>;

static bool compareShadowUse(const std::set<std::string> &lhs,
                             const std::set<std::string> &rhs) {
  return lhs.size() != rhs.size() ? lhs.size() < rhs.size() : lhs < rhs;
}

// Forward mode: a call is emitted if the arguments whose shadows it names, and
// those required by the GuardedSeqs around it, are all active.
static void collectFwdShadowUses(const TGPattern &pattern, const DagInit *dag,
                                 StringRef argName,
                                 const std::set<std::string> &req,
                                 ShadowUses &uses) {
  const Record *Def = cast<DefInit>(dag->getOperator())->getDef();
  // A shadow outside of a call is taken to be used whenever it is active.
  if (Def->getName() == "Shadow" || Def->isSubClassOf("Shadow") ||
      Def->isSubClassOf("BlasCall") || Def->isSubClassOf("BlasDot") ||
      Def->isSubClassOf("FrobInnerProd") || Def->isSubClassOf("BlasHelper")) {
    StringSet<> seen;
    if_rule_condition_inner(pattern, dag, "", "", nulls(), seen);
    std::set<std::string> names = req;
    for (StringRef name : seen.keys())
      names.insert(name.str());
    // The guard of a call inspects the shadow of its scalar if it is active.
    if (Def->isSubClassOf("BlasCall") &&
        !Def->getValueAsString("guardFlag").empty() &&
        Def->getValueAsString("guardScalar") == argName)
      names.insert(argName.str());
    if (names.count(argName.str()))
      uses.push_back(std::move(names));
    return;
  }
  std::set<std::string> subReq = req;
  if (Def->isSubClassOf("GuardedSeq"))
    for (StringRef name : Def->getValueAsListOfStrings("req"))
      subReq.insert(name.str());
  for (const Init *arg : dag->getArgs())
    if (auto *sub = dyn_cast<DagInit>(arg))
      collectFwdShadowUses(pattern, sub, argName, subReq, uses);
}

// Reverse mode: the rule of an argument is emitted if that argument and the
// arguments whose shadows the rule names are all active. Scalars are left out,
// as the shadow of a scalar is not obtained in reverse mode.
static void collectRevShadowUses(const TGPattern &pattern, StringRef argName,
                                 ShadowUses &uses) {
  const auto nameVec = pattern.getArgNames();
  for (const Rule &rule : pattern.getRules()) {
    StringSet<> seen;
    if_rule_condition_inner(pattern, rule.getRuleDag(), "", "", nulls(), seen);
    if (!seen.count(argName))
      continue;
    std::set<std::string> names = {nameVec[rule.getHandledArgIdx()]};
    for (StringRef name : seen.keys()) {
      const ArgType ty = pattern.getTypeOfArg(name);
      if (isVecLikeArg(ty) || ty == ArgType::fp_out)
        names.insert(name.str());
    }
    uses.push_back(std::move(names));
  }
}

// The condition, over the active_<arg> variables, under which the derivative
// code of pattern uses the shadow of argName ("false" if it never does): in
// forward mode in the calls of ArgDuals, in reverse mode in the rules of
// ArgDerivatives. The differential use analysis reports shadows as needed
// under the same condition.
std::string shadowUseCond(const TGPattern &pattern, StringRef argName,
                          bool forward) {
  ShadowUses uses;
  if (forward)
    collectFwdShadowUses(pattern, pattern.getDuals(), argName, {}, uses);
  else
    collectRevShadowUses(pattern, argName, uses);

  // Smallest first, to drop the uses that another one implies.
  llvm::sort(uses, compareShadowUse);
  ShadowUses minimal;
  for (const auto &use : uses) {
    bool implied = false;
    for (const auto &other : minimal) {
      if (std::includes(use.begin(), use.end(), other.begin(), other.end())) {
        implied = true;
        break;
      }
    }
    if (!implied)
      minimal.push_back(use);
  }

  if (minimal.empty())
    return "false";
  std::string res;
  for (const auto &use : minimal) {
    std::string term;
    for (const std::string &name : use)
      term += (term.empty() ? "active_" : " && active_") + name;
    if (use.size() > 1 && minimal.size() > 1)
      term = "(" + term + ")";
    res += (res.empty() ? "" : " || ") + term;
  }
  // A single variable is left as it is.
  const bool simple = minimal.size() == 1 && minimal.front().size() == 1;
  return simple ? res : "(" + res + ")";
}

// Emits d_<name>, the shadow of an argument, which is null unless the
// derivative code uses it.
static void emit_shadow(const TGPattern &pattern, StringRef name, bool forward,
                        raw_ostream &os) {
  const std::string cond = shadowUseCond(pattern, name, forward);
  os << "    Value *d_" << name << " = ";
  if (cond == "false") {
    os << "nullptr;\n";
    return;
  }
  std::string shadow =
      ("gutils->invertPointerM(orig_" + name + ", Builder2)").str();
  if (!forward)
    shadow = "lookup(" + shadow + ", Builder2)";
  os << cond << '\n' << "     ? " << shadow << '\n' << "     : nullptr;\n";
}

bool containsDef(const DagInit *dag, StringRef name) {
  auto *Def = cast<DefInit>(dag->getOperator())->getDef();
  if (Def->getName() == name || Def->isSubClassOf(name))
    return true;
  for (size_t i = 0; i < dag->getNumArgs(); i++)
    if (auto *sub = dyn_cast<DagInit>(dag->getArg(i)))
      if (containsDef(sub, name))
        return true;
  return false;
}

// Forward mode: emits `Value *<var>`, which holds for the lanes in which
// <condVar> holds and the arguments in names are active. It is a ConstantInt
// unless runtime activity makes it depend on the shadows.
static void emit_fwd_cond(StringRef var, StringRef condVar,
                          ArrayRef<StringRef> names, raw_ostream &os) {
  os << "      Value *" << var << " = " << condVar << ";\n";
  for (StringRef name : names)
    os << "      " << var << " = andCond(Builder2, " << var << ", lane_active_"
       << name << ");\n";
}

// Forward mode: emits <var>, the condition under which the calls of ruleDag
// run (all the shadows it uses are active), and opens a block that is skipped
// if they never do.
void emit_fwd_call_cond(const TGPattern &pattern, const DagInit *ruleDag,
                        StringRef condVar, raw_ostream &os,
                        StringRef var = "callCond") {
  llvm::StringSet<> seen;
  if_rule_condition_inner(pattern, ruleDag, "", "", os, seen);
  // Sorted, as the order of the emitted instructions depends on it.
  SmallVector<StringRef, 4> shadows(seen.keys().begin(), seen.keys().end());
  llvm::sort(shadows);
  emit_fwd_cond(var, condVar, shadows, os);
  os << "      if (!isKnownFalse(" << var << ")) {\n";
}

void emit_dag(const StringMap<TGPattern> &patternMap, bool forward,
              Twine resultVarName, const DagInit *ruleDag, Twine argPrefix,
              raw_ostream &os, StringRef argName, ssize_t actArg,
              const TGPattern &pattern, bool runtimeChecked,
              StringMap<Twine> &vars, StringRef condVar = "") {
  const auto opName = ruleDag->getOperator()->getAsString();
  const auto Def = cast<DefInit>(ruleDag->getOperator())->getDef();
  if (Def->isSubClassOf("DiffeRetIndex")) {
    os << resultVarName << " = dif;\n";
    return;
  }
  if (Def->getName() == "InactiveArgSpec" ||
      Def->isSubClassOf("InactiveArgSpec")) {
    if (Def->getValueAsBit("asserting")) {
      os << "            std::string s;\n";
      os << "            llvm::raw_string_ostream ss(s);\n";
      os << "            ss << \"in Mode: \" << to_string(Mode) << \"\\n\";\n";
      os << "            ss << \"cannot handle blas argument " << argName
         << " within " << pattern.getName() << " of \" << call;\n";
      os << "            EmitNoDerivativeError(ss.str(), call, gutils, "
            "Builder2);\n";
    }
    return;
  }
  if (Def->isSubClassOf("BlasCall")) {
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    const auto dfnc_name = Def->getValueAsString("s");
    auto ty = get_blas_ret_arg_ty(dfnc_name);
    const char *retTyStr = ty == ArgType::real_fp ? "realFpType" : "fpType";
    os << "        {\n";
    if (forward)
      emit_fwd_call_cond(pattern, ruleDag, condVar, os);
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);
    os << "      // BlasCall " << dfnc_name << "\n";
    const StringRef guardFlag = Def->getValueAsString("guardFlag");
    const StringRef guardScalar = Def->getValueAsString("guardScalar");
    const bool guardFwdAlphaZero = forward && !guardFlag.empty();
    if (guardFwdAlphaZero) {
      if (guardScalar.empty())
        PrintFatalError(pattern.getLoc(),
                        "BlasCall guardFlag requires a non-empty guardScalar");
      // Once the flag is consumed the scalar is already applied to the
      // shadow, so the call must not run if the scalar and its shadow are
      // zero. cuBLAS scalars may live on the device and are not inspected.
      os << "      Value *runCond = callCond;\n"
         << "      if (!cublas && !isKnownTrue(first_use_" << guardFlag
         << ")) {\n"
         << "        runCond = andCond(Builder2, callCond, orCond(Builder2, "
            "first_use_"
         << guardFlag << ", isBlasFPNonZero(Builder2, fpType, blasFPType, arg_"
         << guardScalar << ", d_" << guardScalar << ")));\n"
         << "      }\n";
    }
    auto calleeIt = patternMap.find(dfnc_name);
    const TGPattern *callee =
        calleeIt != patternMap.end() ? &calleeIt->second : nullptr;
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, dfnc_name, ty, vars,
                  callee);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    os << "    SmallVector<Type*, 1> tys; for (auto arg : " << argPrefix
       << ") "
          "tys.push_back(arg->getType());\n";

    std::string dfnc_ret_ty = get_blas_ret_ty(dfnc_name);
    os << "    llvm::FunctionType *FT" << dfnc_name << " = FunctionType::get("
       << "cublasv2 ? Type::getVoidTy(fpType->getContext()) : " << dfnc_ret_ty
       << ", tys, false);\n";

    os << "    auto str_" << dfnc_name << " = blas.funcName(\"" << dfnc_name
       << "\");\n";

    os << "    auto derivcall_" << dfnc_name
       << " = gutils->oldFunc->getParent()->getOrInsertFunction(\n"
       << "  getRenamedPerCallingConv(called->getName(), str_" << dfnc_name
       << "), FT" << dfnc_name << ");\n";

    os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
       << ".getCallee()))\n"
       << "    {\n"
       << "      F->addFnAttr(\"enzyme_math\", str_" << dfnc_name << ");\n"
       << "      auto newF = attribute_" << dfnc_name << "(blas, F);\n"
       << "      derivcall_" << dfnc_name << " = FunctionCallee(derivcall_"
       << dfnc_name << ".getFunctionType(), newF);\n"
       << "    }\n\n";
    if (guardFwdAlphaZero) {
      os << "    callIfBlasCond(Builder2, runCond, derivcall_" << dfnc_name
         << ", getRenamedPerCallingConv(called->getName(), str_" << dfnc_name
         << "), " << argPrefix << ", Defs);\n";
    } else if (forward) {
      os << "    Value *cubcall = callIfBlasCond(Builder2, callCond, derivcall_"
         << dfnc_name << ", getRenamedPerCallingConv(called->getName(), str_"
         << dfnc_name << "), " << argPrefix << ", Defs);\n";
      if ((ty == ArgType::fp || ty == ArgType::real_fp) &&
          !resultVarName.isTriviallyEmpty()) {
        os << "    " << resultVarName << " = cubcall;\n";
        os << "    if (cublasv2) " << resultVarName
           << " = CreateSelect(Builder2, callCond, Builder2.CreateLoad("
           << retTyStr << ", " << argPrefix << '[' << argPrefix
           << ".size()-1]), Constant::getNullValue(" << retTyStr << "));\n";
      }
    } else {
      os << "    auto cubcall = cast<CallInst>(Builder2.CreateCall(derivcall_"
         << dfnc_name << ", " << argPrefix << ", Defs));\n";
      if ((ty == ArgType::fp || ty == ArgType::real_fp) &&
          !resultVarName.isTriviallyEmpty()) {
        os << "        " << resultVarName << " = cubcall;\n";
        os << "         if (cublasv2) " << resultVarName
           << " = Builder2.CreateLoad(" << retTyStr << ", " << argPrefix << '['
           << argPrefix << ".size()-1]);\n";
      }
    }
    if (forward)
      os << "      }\n";

    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("BlasDot")) {
    const bool isConj = Def->getValueAsBit("isConj");
    const bool realPart = Def->getValueAsBit("realPart");
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    os << "        {\n";
    if (forward)
      emit_fwd_call_cond(pattern, ruleDag, condVar, os);
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);
    os << "      // BlasDot\n";
    os << "      if (blas.isComplex()) {\n";
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ArgType::len,
                  vars);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    os << "        Value *dotres = ";
    if (realPart)
      os << "callRealDotC(Builder2, blas, called->getName(), blasFPType, "
            "blasIntType, type_vec_like, ArrayRef<Value *>("
         << argPrefix << "), Defs" << (forward ? ", callCond" : "") << ");\n";
    else
      os << "callDotC(Builder2, blas, called->getName(), blasFPType, "
            "blasIntType, type_vec_like, ArrayRef<Value *>("
         << argPrefix << "), Defs, " << (isConj ? "true" : "false")
         << (forward ? ", callCond" : "") << ");\n";
    if (!resultVarName.isTriviallyEmpty())
      os << "        " << resultVarName << " = dotres;\n";
    os << "      } else {\n";
    auto calleeIt = patternMap.find("dot");
    const TGPattern *callee =
        calleeIt != patternMap.end() ? &calleeIt->second : nullptr;
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "dot", ArgType::fp,
                  vars, callee);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    os << "        SmallVector<Type*, 1> tys; for (auto arg : " << argPrefix
       << ") tys.push_back(arg->getType());\n";
    os << "        llvm::FunctionType *FTdot = FunctionType::get("
       << "cublasv2 ? Type::getVoidTy(fpType->getContext()) : fpType, tys, "
          "false);\n";
    os << "        auto str_dot = blas.funcName(\"dot\");\n";
    os << "        auto derivcall_dot = "
          "gutils->oldFunc->getParent()->getOrInsertFunction("
          "getRenamedPerCallingConv(called->getName(), str_dot), FTdot);\n";
    os << "        if (auto F = dyn_cast<Function>(derivcall_dot.getCallee())) "
          "{\n"
       << "          F->addFnAttr(\"enzyme_math\", str_dot);\n"
       << "          auto newF = attribute_dot(blas, F);\n"
       << "          derivcall_dot = "
          "FunctionCallee(derivcall_dot.getFunctionType(), newF);\n"
       << "        }\n";
    if (forward) {
      os << "        Value *cubcall = callIfBlasCond(Builder2, callCond, "
            "derivcall_dot, getRenamedPerCallingConv(called->getName(), "
            "str_dot), "
         << argPrefix << ", Defs);\n";
      if (!resultVarName.isTriviallyEmpty()) {
        os << "        " << resultVarName << " = cubcall;\n"
           << "        if (cublasv2) " << resultVarName
           << " = CreateSelect(Builder2, callCond, Builder2.CreateLoad(fpType, "
           << argPrefix << '[' << argPrefix
           << ".size()-1]), Constant::getNullValue(fpType));\n";
      }
    } else {
      os << "        auto cubcall = "
            "cast<CallInst>(Builder2.CreateCall(derivcall_dot, "
         << argPrefix << ", Defs));\n";
      if (!resultVarName.isTriviallyEmpty()) {
        os << "        " << resultVarName << " = cubcall;\n"
           << "        if (cublasv2) " << resultVarName
           << " = Builder2.CreateLoad(fpType, " << argPrefix << '[' << argPrefix
           << ".size()-1]);\n";
      }
    }
    os << "      }\n";
    if (forward)
      os << "      }\n";
    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("FrobInnerProd")) {
    assert((ruleDag->getNumArgs() == 5 || ruleDag->getNumArgs() == 6) &&
           "FrobInnerProd expects 5 or 6 arguments");
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    os << "        {\n";
    os << "      // FrobInnerProd\n";
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);
    // Pass ArgType::len so rev_call_args does not append a cublasv2 output
    // alloca; getorInsertInnerProd always returns the scalar dot product.
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ArgType::len,
                  vars);

    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";

    os << "    auto derivcall_inner_prod = \n"
          "      getorInsertInnerProd(Builder2, "
          "*gutils->oldFunc->getParent(), blas, called->getName(), intType, "
          "type_vec_like, type_n, fpType, "
       << "ArrayRef<Value *>(" << argPrefix
       << "), Defs, byRef, cublas, julia_decl);\n"
       << "        CallInst *cubcall = "
          "cast<CallInst>(derivcall_inner_prod);\n";

    if (!resultVarName.isTriviallyEmpty()) {
      os << "        " << resultVarName << " = cubcall;\n";
    }

    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);

    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }

  if (Def->getName() == "IfComplex") {
    assert(ruleDag->getNumArgs() == 2 &&
           "IfComplex expects (complexDag, realDag)");
    os << "        {\n"
       << "      // IfComplex\n"
       << "      if (blas.isComplex()) {\n";
    emit_dag(patternMap, forward, resultVarName,
             cast<DagInit>(ruleDag->getArg(0)), argPrefix + "_c", os, argName,
             actArg, pattern, runtimeChecked, vars, condVar);
    os << "      } else {\n";
    emit_dag(patternMap, forward, resultVarName,
             cast<DagInit>(ruleDag->getArg(1)), argPrefix + "_r", os, argName,
             actArg, pattern, runtimeChecked, vars, condVar);
    os << "      }\n"
       << "        }\n";
    return;
  }

  if (Def->getName() == "BlasConj") {
    assert(ruleDag->getNumArgs() == 1 && "BlasConj expects 1 argument");
    emit_dag(patternMap, forward, resultVarName,
             cast<DagInit>(ruleDag->getArg(0)), argPrefix + "_conj", os,
             argName, actArg, pattern, runtimeChecked, vars, condVar);
    os << "      if (" << resultVarName << " && blas.isComplex())\n"
       << "        " << resultVarName << " = emitBlasConj(Builder2, "
       << resultVarName << ");\n";
    return;
  }

  if (Def->getName() == "BlasConjIfNotC") {
    assert(ruleDag->getNumArgs() == 2 && "BlasConjIfNotC expects (dag, trans)");
    const auto transName = ruleDag->getArgNameStr(1);
    emit_dag(patternMap, forward, resultVarName,
             cast<DagInit>(ruleDag->getArg(0)), argPrefix + "_conj", os,
             argName, actArg, pattern, runtimeChecked, vars, condVar);
    os << "      if (" << resultVarName << " && blas.isComplex()) {\n"
       << "        Value *isC = is_conj_trans(Builder2, arg_" << transName
       << ", byRef, cublas);\n"
       << "        auto *CI = dyn_cast<ConstantInt>(isC);\n"
       << "        if (!CI || CI->isZero()) {\n"
       << "          Value *conjVal = emitBlasConj(Builder2, " << resultVarName
       << ");\n"
       << "          " << resultVarName << " = CreateSelect(Builder2, isC, "
       << resultVarName << ", conjVal);\n"
       << "        }\n"
       << "      }\n";
    return;
  }

  if (Def->getName() == "KeepResult") {
    assert(ruleDag->getNumArgs() == 1 && "KeepResult expects 1 argument");
    emit_dag(patternMap, forward, resultVarName,
             cast<DagInit>(ruleDag->getArg(0)), argPrefix + "_res", os, argName,
             actArg, pattern, runtimeChecked, vars, condVar);
    return;
  }

  if (Def->isSubClassOf("Seq")) {
    os << "        {\n";
    os << "      // Seq\n";

    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);

    // We might need to create a tmp vec or matrix
    emit_tmp_creation(Def, os, "Builder2");

    for (auto var : Def->getValueAsListOfStrings("vars")) {
      os << "     Value *first_use_" << var << " = Builder2.getTrue();\n";
    }

    // handle seq rules
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      auto sub_Dag = cast<DagInit>(subArg);
      const Record *subDef = cast<DefInit>(sub_Dag->getOperator())->getDef();
      if (forward && i + 1 < ruleDag->getNumArgs() &&
          containsDef(sub_Dag, "AfterPrimal"))
        PrintFatalError(pattern.getLoc(),
                        "AfterPrimal must be the last element of a Seq");
      bool passResult =
          (i == ruleDag->getNumArgs() - 1) || subDef->getName() == "KeepResult";
      emit_dag(patternMap, forward, passResult ? resultVarName : llvm::Twine(),
               sub_Dag, argName + "_" + std::to_string(i), os, argName, actArg,
               pattern, /*runtimeChecked*/ true, vars, condVar);
    }
    emit_tmp_free(Def, os, "Builder2");

    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);
    os << "        }\n";
    return;
  }
  // Derivatives emitted by a helper function in Utils.cpp,
  // which is given the arguments of the rule.
  if (Def->isSubClassOf("BlasHelper")) {
    StringRef helper = Def->getValueAsString("fn");
    const bool returnsScalar = Def->getValueAsBit("returnsScalar");
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    if (Def->getValueAsBit("complexOnly"))
      os << "        if (blas.isComplex())\n";
    os << "        {\n";
    os << "      // " << helper << "\n";
    if (forward)
      emit_fwd_call_cond(pattern, ruleDag, condVar, os);
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ArgType::len,
                  vars);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    os << "        ";
    if (returnsScalar && !resultVarName.isTriviallyEmpty())
      os << resultVarName << " = ";
    os << helper
       << "(Builder2, blas, called->getName(), blasFPType, blasIntType, "
          "type_vec_like, ArrayRef<Value *>("
       << argPrefix << "), Defs";
    for (StringRef c : Def->getValueAsListOfStrings("consts"))
      os << ", " << c;
    os << (forward ? ", callCond" : "") << ");\n";
    if (forward)
      os << "      }\n";
    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->getName() == "FirstUse" || Def->isSubClassOf("FirstUse")) {
    auto var = Def->getValueAsString("var");
    os << "        {\n";
    os << "      // FirstUse\n";
    if (!forward) {
      os << "          auto CI = cast<ConstantInt>(first_use_" << var << ");\n";
      os << "        if (CI->isOne()) {\n";
      emit_dag(patternMap, forward, resultVarName,
               cast<DagInit>(ruleDag->getArg(0)),
               argName + "_" + std::to_string(0), os, argName, actArg, pattern,
               runtimeChecked, vars);
      os << "        }\n";
      if (ruleDag->getNumArgs() == 2) {
        os << "        else {\n";
        emit_dag(patternMap, forward, resultVarName,
                 cast<DagInit>(ruleDag->getArg(1)),
                 argName + "_" + std::to_string(1), os, argName, actArg,
                 pattern, runtimeChecked, vars);
        os << "        }\n";
      }
    } else {
      std::string fuVar = (condVar + "_fu").str();
      std::string tCond = (condVar + "_t").str();
      // The flag as it is before the first operand, which may clear it.
      os << "        Value *" << fuVar << " = first_use_" << var << ";\n";
      os << "        Value *" << tCond << " = andCond(Builder2, " << condVar
         << ", " << fuVar << ");\n";
      os << "        if (!isKnownFalse(" << tCond << ")) {\n";
      emit_dag(patternMap, forward, resultVarName,
               cast<DagInit>(ruleDag->getArg(0)),
               argName + "_" + std::to_string(0), os, argName, actArg, pattern,
               runtimeChecked, vars, tCond);
      os << "        }\n";
      if (ruleDag->getNumArgs() == 2) {
        std::string eCond = (condVar + "_e").str();
        os << "        Value *" << eCond << " = andCond(Builder2, " << condVar
           << ", notCond(Builder2, " << fuVar << "));\n";
        os << "        if (!isKnownFalse(" << eCond << ")) {\n";
        emit_dag(patternMap, forward, resultVarName,
                 cast<DagInit>(ruleDag->getArg(1)),
                 argName + "_" + std::to_string(1), os, argName, actArg,
                 pattern, runtimeChecked, vars, eCond);
        os << "        }\n";
      }
    }
    os << "        }\n";
    return;
  }

  if (Def->getName() == "AfterPrimal" || Def->isSubClassOf("AfterPrimal")) {
    assert(forward && "only implemented for forward mode");
    os << "        {\n";
    os << "      // AfterPrimal\n";
    os << "      IRBuilder<>::InsertPointGuard guard(Builder2);\n";
    os << "      Builder2.SetInsertPoint(afterPrimal);\n";
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++)
      emit_dag(patternMap, forward,
               i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
               cast<DagInit>(ruleDag->getArg(i)),
               argName + "_" + std::to_string(i), os, argName, actArg, pattern,
               runtimeChecked, vars, condVar);
    os << "        }\n";
    return;
  }

  if (Def->isSubClassOf("GuardedSeq")) {
    const auto req = Def->getValueAsListOfStrings("req");
    os << "        {\n";
    os << "      // GuardedSeq\n";
    if (forward) {
      std::string gCond = (condVar + "_g").str();
      os << "      if (";
      for (size_t i = 0; i < req.size(); i++)
        os << (i ? " && " : "") << "d_" << req[i];
      os << ") {\n";
      emit_fwd_cond(gCond, condVar, req, os);
      os << "        if (!isKnownFalse(" << gCond << ")) {\n";
      for (size_t i = 0; i < ruleDag->getNumArgs(); i++)
        emit_dag(patternMap, forward,
                 i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
                 cast<DagInit>(ruleDag->getArg(i)),
                 argName + "_" + std::to_string(i), os, argName, actArg,
                 pattern, runtimeChecked, vars, gCond);
      os << "        }\n";
      os << "      }\n";
    } else {
      os << "      if (";
      for (size_t i = 0; i < req.size(); i++)
        os << (i ? " && " : "") << "active_" << req[i] << " && d_" << req[i];
      os << ") {\n";
      std::string gName = (argPrefix + "_guard").str();
      os << "        BasicBlock *nextBlock_" << gName << " = nullptr;\n"
         << "        if (gutils->runtimeActivity && cacheMode) {\n"
         << "          Value *rt_skip = nullptr;\n";
      for (StringRef r : req) {
        os << "          if (lane_rt_inactive_" << r << ")\n"
           << "            rt_skip = rt_skip ? Builder2.CreateOr(rt_skip, "
              "lane_rt_inactive_"
           << r << ") : lane_rt_inactive_" << r << ";\n";
      }
      os << "          if (rt_skip) {\n"
         << "            BasicBlock *current = Builder2.GetInsertBlock();\n"
         << "            auto activeBlock = gutils->addReverseBlock(current, "
            "bb_name + \"."
         << gName << ".active\");\n"
         << "            nextBlock_" << gName
         << " = gutils->addReverseBlock(activeBlock, bb_name + \"." << gName
         << ".done\", /*fork*/true, /*push*/false);\n"
         << "            Builder2.CreateCondBr(rt_skip, nextBlock_" << gName
         << ", activeBlock);\n"
         << "            Builder2.SetInsertPoint(activeBlock);\n"
         << "          }\n"
         << "        }\n";
      for (size_t i = 0; i < ruleDag->getNumArgs(); i++)
        emit_dag(patternMap, forward,
                 i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
                 cast<DagInit>(ruleDag->getArg(i)),
                 argName + "_" + std::to_string(i), os, argName, actArg,
                 pattern, /*runtimeChecked*/ true, vars);
      emit_runtime_continue(ruleDag, gName, "        ", "Builder2", os);
      os << "      }\n";
    }
    os << "        }\n";
    return;
  }

  if (Def->isSubClassOf("FAdd")) {
    assert(forward);

    os << "        {\n";
    os << "      // FAdd\n";

    // A term whose call is skipped at runtime is zero.
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      auto sub_Dag = cast<DagInit>(subArg);
      os << "      Value *sub_" << i << " = nullptr;\n";
      emit_dag(patternMap, forward, llvm::Twine("sub_") + std::to_string(i),
               sub_Dag, argName + "_" + std::to_string(i), os, argName, actArg,
               pattern, /*runtimeChecked*/ false, vars, condVar);
      os << "       if (sub_" << i << " && " << resultVarName << ") "
         << resultVarName << " = Builder2.CreateFAdd(" << resultVarName
         << ", sub_" << i << ");\n";
      os << "       else if (sub_" << i << ") " << resultVarName << " = sub_"
         << i << ";\n";
    }
    os << "         if (!" << resultVarName << ") " << resultVarName
       << " = Constant::getNullValue(fpType);\n";
    os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("BFDiv") || Def->getName() == "BFDiv" ||
      Def->getName() == "BFDivOrZero") {
    assert(forward);
    bool ZeroOnZeroDivisor = Def->getName() == "BFDivOrZero";
    std::string divCond = (condVar + "_div").str();
    os << "        {\n";
    os << "      // BFDiv\n";
    auto subNum = ruleDag->getArg(0);
    auto sub_Num = cast<DagInit>(subNum);
    // The quotient is zero, and the denominator is not evaluated, in the lanes
    // in which the numerator's call is skipped.
    const Record *numDef = cast<DefInit>(sub_Num->getOperator())->getDef();
    if (!numDef->isSubClassOf("BlasCall") && !numDef->isSubClassOf("BlasDot"))
      PrintFatalError(
          pattern.getLoc(),
          "BFDiv is only implemented for a BlasCall or BlasDot numerator");
    os << "      Value *subnum = nullptr;\n";
    os << "      Value *subdenom = nullptr;\n";
    emit_fwd_call_cond(pattern, sub_Num, condVar, os, divCond);
    emit_dag(patternMap, forward, "subnum", sub_Num,
             argName + "_" + std::to_string(0), os, argName, actArg, pattern,
             runtimeChecked, vars, divCond);
    os << "      }\n";
    os << "       if (subnum) {\n";
    os << "        Value *callCond = " << divCond << ";\n";
    os << "        SmallVector<Value*, 1> subdenomar;";
    os << "        for (auto item : ";

    rev_call_arg(forward, ruleDag, pattern, 1, os, vars);
    os << ") subdenomar.push_back(item);\n";
    os << "           assert(subdenomar.size() == 1);\n";
    os << "           Type *divTy = subnum->getType();\n";
    os << "           bool divByRef = (divTy == realFpType) ? byRefRealFloat "
          ": byRefFloat;\n";
    os << "           subdenom = subdenomar[0];\n";
    os << "           subdenom = load_if_ref(Builder2, divTy, subdenom, "
          "divByRef);\n";
    os << "           assert(subnum);\n";
    os << "           assert(subdenom);\n";
    os << resultVarName << " = Builder2.CreateFDiv(subnum, subdenom);\n";
    if (ZeroOnZeroDivisor) {
      os << "           Value *isZeroDenom = Builder2.CreateFCmpOEQ(subdenom, "
            "ConstantFP::get(divTy, 0.0));\n";
      os << resultVarName
         << " = CreateSelect(Builder2, isZeroDenom, ConstantFP::get(divTy, "
            "0.0), "
         << resultVarName << ");\n";
    }
    os << resultVarName << " = CreateSelect(Builder2, " << divCond << ", "
       << resultVarName << ", Constant::getNullValue(divTy));\n";
    os << "         } else " << resultVarName << " = Constant::getNullValue("
       << (has_real_return(pattern.getName()) ? "realFpType" : "fpType")
       << ");\n";
    os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("For") || Def->getName() == "For") {
    assert(!forward);
    const auto idx = Def->getValueAsString("idx");

    os << "        {\n";
    os << "      // For\n";
    if (!runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", os);

    os << "      auto lim_ar = ";

    rev_call_arg(forward, ruleDag, pattern, 0, os, vars);
    os << ";\n";

    os << "      Value *lim = (*lim_ar.begin());\n";
    os << "      lim = load_if_ref(Builder2, intType, lim, byRef);\n";

    os << "      BasicBlock *current = Builder2.GetInsertBlock();\n"
       << "      auto loopBlock = gutils->addReverseBlock(current,"
       << "current->getName() + \"_loop\");\n"
       << "      auto endBlock = gutils->addReverseBlock(loopBlock,"
       << "current->getName() + \"_end\", /*fork*/true, /*push*/false);\n";
    os << "      Builder2.CreateCondBr(Builder2.CreateICmpEQ(lim, "
          "ConstantInt::get(lim->getType(), 0)), endBlock, loopBlock);\n";
    os << "      Builder2.SetInsertPoint(loopBlock);\n";
    os << "      auto phi_" << idx
       << " = Builder2.CreatePHI(lim->getType(), 2);\n";
    os << "      phi_" << idx
       << "->addIncoming(ConstantInt::get(lim->getType(), 0), current);\n";
    os << "      auto phi_" << idx << "_inc = Builder2.CreateAdd(phi_" << idx
       << ", "
          "ConstantInt::get(lim->getType(), 1), \"\", true, true);\n";
    os << "      auto phi_b_" << idx << " = to_blas_callconv(Builder2, phi_"
       << idx;
    if (Def->getValueAsBit("offset"))
      os << "_inc";
    os << ", byRef, cublas, julia_decl_type, allocationBuilder, \"for." << idx
       << "\");\n";

    os << "      Value *for_res = nullptr;\n";
    assert(vars.find(idx) == vars.end());
    vars.insert(std::make_pair(idx, "phi_b_" + llvm::Twine(idx)));
    emit_dag(patternMap, forward, "for_res", cast<DagInit>(ruleDag->getArg(1)),
             argName + "_" + std::to_string(0), os, argName, actArg, pattern,
             /*runtimeChecked*/ true, vars);
    vars.erase(idx);

    os << "      phi_" << idx << "->addIncoming(phi_" << idx
       << "_inc, Builder2.GetInsertBlock());\n";
    os << "      Builder2.CreateCondBr(Builder2.CreateICmpEQ(lim, phi_" << idx
       << "_inc), "
          "endBlock, loopBlock);\n";

    os << "      Builder2.SetInsertPoint(endBlock);\n";
    os << "      {\n";
    os << "        auto found = gutils->reverseBlockToPrimal.find(endBlock);\n";
    os << "        assert(found != gutils->reverseBlockToPrimal.end());\n";
    os << "        SmallVector<BasicBlock *, 4> &vec =\n";
    os << "          gutils->reverseBlocks[found->second];\n";
    os << "        assert(vec.size());\n";
    os << "        vec.push_back(endBlock);\n";
    os << "      }\n";
    if (!runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", os);

    os << "        }\n";
    return;
  }

  llvm::errs() << "Unhandled handle: " << *Def;
  PrintFatalError(pattern.getLoc(), "Unknown Def (2)");
}

void emit_fwd_rewrite_rules(const StringMap<TGPattern> &patternMap,
                            const TGPattern &pattern, raw_ostream &os) {
  os << "  /* fwd-rewrite */                                 \n"
     << "  if (Mode == DerivativeMode::ForwardMode ||        \n"
     << "      Mode == DerivativeMode::ForwardModeSplit) {   \n\n";

  // just make this const one available now to have less variable name repition
  os << "Value * const_one = to_blas_callconv(Builder2, "
        "ConstantInt::get(intType, 1), "
     << "byRef, cublas, julia_decl_type, allocationBuilder, \"int.one\");\n";

  const auto nameVec = pattern.getArgNames();
  const auto inputTypes = pattern.getArgTypeMap();
  const auto activeArgs = pattern.getActiveArgs();
  for (auto inputType : inputTypes) {
    auto ty = inputType.second;
    if (isVecLikeArg(ty) || ty == ArgType::fp_out || ty == ArgType::fp ||
        ty == ArgType::real_fp)
      emit_shadow(pattern, nameVec[inputType.first], /*forward*/ true, os);
  }

  auto duals = pattern.getDuals();
  const auto Def = cast<DefInit>(duals->getOperator())->getDef();

  if (containsDef(duals, "AfterPrimal")) {
    os << "    Instruction *afterPrimal = "
          "gutils->getNewFromOriginal(&call)->getNextNode();\n";
    if (Def->getName() == "AfterPrimal" || Def->isSubClassOf("AfterPrimal")) {
      os << "    Builder2.SetInsertPoint(afterPrimal);\n";
    }
  }
  // Past the placeholder of the call's shadow, which setDiffe erases.
  if (containsDef(duals, "PrimalRet"))
    os << "    if (primal_ret)\n"
       << "      Builder2.SetInsertPoint(gutils->getFirstNonPHIOrPlaceholder(\n"
       << "          newCall->getNextNode()));\n";

  const bool activeRet =
      has_active_return(pattern.getName()) && hasActiveFwdRule(pattern);
  const char *retTyStr =
      has_real_return(pattern.getName()) ? "realFpType" : "fpType";
  if (activeRet) {
    os << "    Value *orig_cublas_res = nullptr;\n"
       << "    Value *d_cublas_res = nullptr;\n"
       << "    if (cublasv2) {\n"
       << "      orig_cublas_res = call.getArgOperand(" << inputTypes.size()
       << " + offset);\n"
       << "      if (!gutils->isConstantValue(orig_cublas_res))\n"
       << "        d_cublas_res = gutils->invertPointerM(orig_cublas_res, "
          "Builder2);\n"
       << "    }\n";
  }

  os << "    Value *dres = applyChainRule(\n"
     << "        "
     << (activeRet ? "cublasv2 ? Type::getVoidTy(call.getContext()) : " : "")
     << "call.getType(), Builder2,\n"
     << "        [&](";
  bool first = true;
  for (auto activeArg : activeArgs) {
    auto name = nameVec[activeArg];
    os << ((first) ? "" : ", ") << "Value *d_" << name;
    first = false;
  }
  if (activeRet) {
    os << ((first) ? "" : ", ") << "Value *d_cublas_res";
    first = false;
  }
  os << "  ) {\n"
     << "      Value *dres = nullptr;\n";
  if (hasActiveFwdRule(pattern)) {
    os << "      Value *rtCond = Builder2.getTrue();\n"
       << "      (void)rtCond;\n";
    if (activeRet) {
      os << "      if (cublasv2) {\n"
         << "        if (!d_cublas_res)\n"
         << "          rtCond = Builder2.getFalse();\n"
         << "        else if (gutils->runtimeActivity)\n"
         << "          rtCond = Builder2.CreateICmpNE(d_cublas_res, "
            "gutils->getNewFromOriginal(orig_cublas_res), "
            "\"rt.active.res\");\n"
         << "      }\n";
    }
    // With runtime activity, an argument is inactive in the lanes in which its
    // shadow is the argument itself. The original argument is compared, as
    // arg_<name> may by now be a cached copy. Scalars passed by value have no
    // such encoding.
    for (auto activeArg : activeArgs) {
      auto name = nameVec[activeArg];
      auto ty = inputTypes.lookup(activeArg);
      const char *refGuard =
          ty == ArgType::fp
              ? " && byRefFloat"
              : (ty == ArgType::real_fp ? " && byRefRealFloat" : "");
      os << "      Value *lane_active_" << name << " = Builder2.getTrue();\n"
         << "      if (gutils->runtimeActivity && d_" << name << refGuard
         << ")\n"
         << "        lane_active_" << name << " = Builder2.CreateICmpNE(d_"
         << name << ", gutils->getNewFromOriginal(orig_" << name
         << "), \"rt.active." << name << "\");\n"
         << "      (void)lane_active_" << name << ";\n";
    }
  }

  StringMap<Twine> vars;
  emit_dag(patternMap, /*forward*/ true, "dres", duals, "args", os, "",
           /*actArg*/ -1, pattern, /*runtimeChecked*/ false, vars, "rtCond");

  if (activeRet) {
    os << "      if (cublasv2) {\n"
       << "        if (d_cublas_res) {\n"
       << "          Value *resVal = dres ? dres : Constant::getNullValue("
       << retTyStr << ");\n"
       << "          const Align resAlign(std::min<uint64_t>("
          "gutils->oldFunc->getParent()->getDataLayout().getTypeAllocSize("
          "realFpType), 8));\n"
       << "          storeIfBlasCond(Builder2, rtCond, resVal, d_cublas_res, "
          "resAlign);\n"
       << "        }\n"
       << "        return static_cast<Value *>(nullptr);\n"
       << "      }\n";
  }
  os << "      if (!dres && !call.getType()->isVoidTy()) dres = "
        "Constant::getNullValue(call.getType());\n"
     << "      if (dres && !call.getType()->isVoidTy() && dres->getType() != "
        "call.getType())\n"
     << "        dres = convertComplexReturn(Builder2, dres, "
        "call.getType());\n";
  os << "      return dres;\n"
     << "    },\n"
     << "    ";

  first = true;
  for (auto activeArg : activeArgs) {
    os << ((first) ? "" : ", ") << "d_" + nameVec[activeArg];
    first = false;
  }
  if (activeRet) {
    os << ((first) ? "" : ", ") << "d_cublas_res";
    first = false;
  }
  os << ");\n";
  os << "    if (" << (activeRet ? "!cublasv2 && " : "")
     << "!gutils->isConstantValue(&call))\n";
  os << "      setDiffe(&call, dres, Builder2);\n";
  if (containsDef(duals, "AfterPrimal")) {
    os << "    if (Mode == DerivativeMode::ForwardModeSplit)\n"
       << "      Builder2.SetInsertPoint(afterPrimal);\n";
  }
  os << "  }\n";
}

void emit_rev_rewrite_rules(const StringMap<TGPattern> &patternMap,
                            TGPattern &pattern, raw_ostream &os) {

  const auto nameVec = pattern.getArgNames();
  const auto typeMap = pattern.getArgTypeMap();
  const auto rules = pattern.getRules();
  const auto activeArgs = pattern.getActiveArgs();
  const bool lv23 = pattern.isBLASLevel2or3();

  // If any of the rule uses DiffeRet, the primary function has a ret val
  // and we should emit the code for handling it.
  bool hasDiffeRetVal = false;
  for (auto derivOp : rules) {
    hasDiffeRetVal |= hasDiffeRet(derivOp.getRuleDag());
  }

  os << "  /* rev-rewrite */                                 \n"
     << "  if (Mode == DerivativeMode::ReverseModeCombined ||\n"
     << "      Mode == DerivativeMode::ReverseModeGradient) {\n";

  if (!pattern.supportsComplexReverse()) {
    os << "    if (blas.isComplex()) {\n"
       << "      std::string s;\n"
       << "      llvm::raw_string_ostream ss(s);\n"
       << "      ss << \"" << pattern.getName() << "\" << \"\\n\";\n"
       << "      ss << \"Complex inputs not yet supported in reverse mode for "
          "BLAS calls\" << "
          "\"\\n\";\n"
       << "      EmitNoDerivativeError(ss.str(), call, gutils, Builder2);\n"
       << "    } else {\n";
  }

  const char *retTyStr =
      has_real_return(pattern.getName()) ? "realFpType" : "fpType";
  os << "    Value *alloc = nullptr;\n"
     << "    if (byRef && !cublasv2) {\n"
     << "      alloc = allocationBuilder.CreateAlloca(" << retTyStr
     << ", nullptr, \"ret\");\n"
     << "    }\n\n";

  if (hasDiffeRetVal) {
    os << "    Value *dif = cublasv2 ? "
          "gutils->invertPointerM(call.getArgOperand("
       << typeMap.size() << " + offset), Builder2) : diffe(&call, Builder2);\n";
  }

  for (size_t i = 0; i < nameVec.size(); i++) {
    const auto name = nameVec[i];
    const auto ty = typeMap.lookup(i);
    if (isVecLikeArg(ty) || ty == ArgType::fp_out) {
      emit_shadow(pattern, name, /*forward*/ false, os);
    } else if (ty == ArgType::fp) {
      os << "    Value *d_" << name << " = UndefValue::get(fpType);\n";
    } else if (ty == ArgType::real_fp) {
      os << "    Value *d_" << name << " = UndefValue::get(realFpType);\n";
    }
  }

  // We need to lookup all args which we haven't cached or overwritten and which
  // are required.
  for (size_t i = 0; i < nameVec.size(); i++) {
    const auto name = nameVec[i];
    const auto ty = typeMap.lookup(i);
    // those do have special handling
    if (ty == ArgType::cblas_layout) {
      os << "    if (cblas && arg_" << name << ")\n"
         << "      arg_" << name << " = lookup(arg_" << name
         << ", Builder2);\n";
    } else {
      os << "    if (!cache_" << name << " && need_" << name << ")\n"
         << "      arg_" << name << " = lookup(arg_" << name
         << ", Builder2);\n";
    }
  }

  os << "  if (gutils->runtimeActivity && cacheMode) {\n";
  for (size_t i = 0; i < activeArgs.size(); i++) {
    auto name = nameVec[activeArgs[i]];
    os << "    if (rt_inactive_" << name << ") {\n"
       << "      rt_inactive_" << name << " = lookup(rt_inactive_" << name
       << ", Builder2);\n"
       << "    }\n";
  }
  os << "  }\n";

  // now we can use it to transpose our trans arguments if they exist
  for (size_t i = (lv23 ? 1 : 0); i < nameVec.size(); i++) {
    auto name = nameVec[i];
    if (typeMap.lookup(i) == ArgType::trans) {
      os << "    llvm::Value* arg_transposed_" << name << " = nullptr;\n";
    }
  }

  os << "    applyChainRule(\n"
     << "      Builder2,\n"
     << "      [&](";
  bool first = true;
  for (auto arg : activeArgs) {
    const auto name = nameVec[arg];
    const auto ty = typeMap.lookup(arg);
    // We don't pass in shadows of fp values,
    // we just create and struct-return the shadows
    if (ty == ArgType::fp || ty == ArgType::real_fp)
      continue;
    os << ((first) ? "" : ", ") << "Value *"
       << "d_" + name;
    first = false;
  }
  for (auto arg : activeArgs) {
    const auto name = nameVec[arg];
    os << ((first) ? "" : ", ") << "Value *lane_rt_inactive_" << name;
    first = false;
  }

  if (hasDiffeRetVal) {
    os << ((first) ? "" : ", ") << "Value *dif) {\n"
       << "        if (!cublasv2 && dif->getType() != " << retTyStr << ")\n"
       << "          dif = convertComplexReturn(Builder2, dif, " << retTyStr
       << ");\n"
       << "        if (byRef && !cublasv2) {\n"
       << "          Builder2.CreateStore(dif, alloc);\n"
       << "          dif = alloc;\n"
       << "        }\n";
  } else {
    os << ") {\n";
  }
  for (auto arg : activeArgs)
    os << "      (void)lane_rt_inactive_" << nameVec[arg] << ";\n";

  // just make this const one available now to have less variable name repition
  os << "Value * const_one = to_blas_callconv(Builder2, "
        "ConstantInt::get(intType, 1), "
     << "byRef, cublas, julia_decl_type, allocationBuilder, \"int.one\");\n";

  SmallVector<size_t, 8> ruleOrder;
  const auto ruleOrderNames = pattern.getRuleOrder();
  if (!ruleOrderNames.empty()) {
    if (ruleOrderNames.size() != activeArgs.size())
      PrintFatalError(pattern.getLoc(),
                      "ruleOrder must list every active argument");
    for (StringRef rname : ruleOrderNames) {
      bool found = false;
      for (size_t idx = 0; idx < activeArgs.size(); idx++) {
        if (nameVec[activeArgs[idx]] == rname) {
          ruleOrder.push_back(idx);
          found = true;
          break;
        }
      }
      if (!found)
        PrintFatalError(pattern.getLoc(),
                        "Unknown active argument in ruleOrder: " +
                            Twine(rname));
    }
  } else {
    for (size_t iteri = 0; iteri < activeArgs.size(); iteri++)
      ruleOrder.push_back(
          pattern.reverseRuleOrder() ? (activeArgs.size() - 1 - iteri) : iteri);
  }
  StringMap<std::string> combinedUpdaters;
  os << "      auto bb_name = Builder2.GetInsertBlock()->getName();\n";
  for (size_t i : ruleOrder) {
    std::string extraCond;
    auto rule = rules[i];
    const size_t actArg = activeArgs[i];
    const auto ruleDag = rule.getRuleDag();
    const auto name = nameVec[actArg];
    const auto nameMap = rule.getArgNameMap();
    const auto ty = typeMap.lookup(actArg);
    const auto opName = ruleDag->getOperator()->getAsString();

    const std::string combinedUpdater = combinedUpdaters.lookup(name);
    if (!combinedUpdater.empty()) {
      if (!extraCond.empty())
        extraCond += " && ";
      extraCond += "(!active_" + combinedUpdater +
                   " || (gutils->runtimeActivity && cacheMode && "
                   "lane_rt_inactive_" +
                   combinedUpdater + "))";
    }

    emit_if_rule_condition(pattern, ruleDag, name, "      ", os, extraCond);
    if (!combinedUpdater.empty()) {
      os << "        Value *saved_rt_inactive_" << name
         << " = lane_rt_inactive_" << name << ";\n"
         << "        if (gutils->runtimeActivity && active_" << combinedUpdater
         << " && cacheMode &&\n"
         << "            lane_rt_inactive_" << combinedUpdater << ") {\n"
         << "          Value *not_inactive_" << combinedUpdater
         << " = Builder2.CreateNot(lane_rt_inactive_" << combinedUpdater
         << ");\n"
         << "          lane_rt_inactive_" << name << " = lane_rt_inactive_"
         << name << " ? Builder2.CreateOr(lane_rt_inactive_" << name
         << ", not_inactive_" << combinedUpdater << ", \"rt.skip." << name
         << "\") : not_inactive_" << combinedUpdater << ";\n"
         << "        }\n";
    }
    os << "        Value *toadd = nullptr;\n";
    StringMap<Twine> vars;
    emit_dag(patternMap, /*forward*/ false, "toadd", ruleDag, "args1", os, name,
             actArg, pattern, /*runtimeChecked*/ false, vars);
    if (ty == ArgType::fp || ty == ArgType::real_fp) {
      const char *valTy = ty == ArgType::real_fp ? "realFpType" : "fpType";
      const char *refFlag =
          ty == ArgType::real_fp ? "byRefRealFloat" : "byRefFloat";
      os << "        if (toadd) {\n";
      os << "          IRBuilder <>Builder3(&call);\n";
      os << "          Builder3.setFastMathFlags(getFast());\n";
      os << "          if (auto I = dyn_cast<Instruction>(toadd)) "
            "Builder3.SetInsertPoint(I->getNextNode() ? I->getNextNode() : "
            "I);\n";
      os << "          if (" << refFlag << ") {\n"
         << "            const DataLayout &DL = "
            "called->getParent()->getDataLayout();\n"
         << "            ((DiffeGradientUtils *)gutils)\n"
         << "                ->addToInvertedPtrDiffe(\n"
         << "                    &call, nullptr, " << valTy << ", 0,\n"
         << "                    DL.getTypeSizeInBits(" << valTy
         << ") / 8, orig_" << name << ", toadd,\n"
         << "                    (isa<Instruction>(toadd) &&\n"
         << "                     cast<Instruction>(toadd)->getNextNode())\n"
         << "                        ? Builder3\n"
         << "                        : Builder2,\n"
         << "                    " << valTy << "->isVectorTy()\n"
         << "                        ? MaybeAlign(DL.getABITypeAlign(" << valTy
         << "->getScalarType()))\n"
         << "                        : MaybeAlign());\n"
         << "          } else {\n"
         << "            addToDiffe(orig_" << name
         << ", toadd, (isa<Instruction>(toadd) && "
            "cast<Instruction>(toadd)->getNextNode()) ? Builder3 : Builder2, "
            "type_"
         << name << ");\n"
         << "          }\n"
         << "        }\n";
    }
    if (!combinedUpdater.empty())
      os << "        lane_rt_inactive_" << name << " = saved_rt_inactive_"
         << name << ";\n";
    os << "      }\n";
    if (auto *opDef = dyn_cast<DefInit>(ruleDag->getOperator())) {
      const auto *def = opDef->getDef();
      if (def->getValue("alsoUpdates")) {
        for (StringRef updated : def->getValueAsListOfStrings("alsoUpdates")) {
          if (!combinedUpdaters.try_emplace(updated, name).second)
            PrintFatalError(pattern.getLoc(),
                            "Multiple rules declare alsoUpdates for " +
                                Twine(updated));
        }
      }
    }
  }
  if (hasDiffeRetVal) {
    os << "    if (cublasv2) {\n";
    os << "      auto mod = gutils->oldFunc->getParent();\n";
    os << "      auto DL = mod->getDataLayout();\n";
    os << "      Value* inps[] = { gutils->lookupM(dif, Builder2), "
          "Constant::getNullValue(Type::getInt32Ty(dif->getContext())), "
          "ConstantInt::get(Type::getInt64Ty(dif->getContext()), "
          "DL.getTypeSizeInBits("
       << retTyStr << ") / 8) };\n";
    os << "      Type *tys[] = { inps[0]->getType(), inps[1]->getType(), "
          "inps[2]->getType() };\n";
    os << "      Builder2.CreateCall(mod->getOrInsertFunction(\"cudaMemset\", "
          "FunctionType::get(Type::getVoidTy(dif->getContext()), tys, false)), "
          "inps);\n";
    os << "   }\n";
  }

  os << "    },\n"
     << "    ";

  first = true;
  for (auto arg : activeArgs) {
    const auto name = nameVec[arg];
    const auto ty = typeMap.lookup(arg);
    // We don't pass in shadows of fp values,
    // we just create and struct-return the shadows
    if (ty == ArgType::fp || ty == ArgType::real_fp)
      continue;
    os << ((first) ? "" : ", ") << "d_" + name;
    first = false;
  }
  for (auto arg : activeArgs) {
    const auto name = nameVec[arg];
    os << ((first) ? "" : ", ") << "rt_inactive_" << name;
    first = false;
  }
  if (hasDiffeRetVal) {
    os << ((first) ? "" : ", ") << "dif);\n";
    os << "  if (!cublasv2)\n"
       << "    setDiffe(\n"
       << "      &call,\n"
       << "      "
          "Constant::getNullValue(gutils->getShadowType(call.getType())),\n"
       << "      Builder2);\n";
  } else {
    os << "  );\n";
  }

  if (!pattern.supportsComplexReverse())
    os << "    }\n";
  os << "  }\n";
}

// For the rules that read it through PrimalRet, the value the call returned:
// null unless the derivative can use it.
static void emit_primal_ret(const TGPattern &pattern, raw_ostream &os) {
  bool used = containsDef(pattern.getDuals(), "PrimalRet");
  for (const auto &rule : pattern.getRules())
    used |= containsDef(rule.getRuleDag(), "PrimalRet");
  if (!used)
    return;
  if (!has_active_return(pattern.getName()))
    PrintFatalError(pattern.getLoc(), "PrimalRet needs a returned scalar");
  // A routine that returns its result through a pointer (cuBLAS v2), or in
  // another type, has no such value.
  os << "  Value *primal_ret = nullptr;\n"
     << "  if (newCall->getType() == "
     << (has_real_return(pattern.getName()) ? "realFpType" : "fpType")
     << ") {\n"
     << "    if (Mode == DerivativeMode::ForwardMode) {\n"
     << "      if (!unnecessaryInstructions.count(&call))\n"
     << "        primal_ret = newCall;\n"
     << "    } else {\n"
     << "      auto kept = gutils->knownRecomputeHeuristic.find(&call);\n"
     << "      if (kept != gutils->knownRecomputeHeuristic.end() &&\n"
     << "          !kept->second)\n"
     << "        primal_ret = newCall;\n"
     << "    }\n"
     << "  }\n";
}

// Further optimization: re-use / share caches where possible

/*
 * We create the following variables:
 */
void emitBlasDerivatives(const RecordKeeper &RK, raw_ostream &os) {
  emitSourceFileHeader("Rewriters", os);
  const auto &blasPatterns = RK.getAllDerivedDefinitions("CallBlasPattern");

  SmallVector<TGPattern, 8> newBlasPatterns;
  StringMap<TGPattern> patternMap;
  for (auto &&pattern : blasPatterns) {
    auto parsedPattern = TGPattern(pattern);
    newBlasPatterns.push_back(TGPattern(pattern));
    auto newEntry = std::pair<std::string, TGPattern>(parsedPattern.getName(),
                                                      parsedPattern);
    patternMap.insert(newEntry);
  }

  emit_handleBLAS(newBlasPatterns, os);

  // https://docs.altimesh.com/api/Hybridizer.Runtime.CUDAImports.cublasOperation_t.html
  os << "enum cublasOperation_t {\n"
     << "  CUBLAS_OP_N = 0,\n"
     << "  CUBLAS_OP_T = 1,\n"
     << "  CUBLAS_OP_C = 2,\n"
     << "};\n";
  os << "enum cublasSideMode_t {\n"
     << "  CUBLAS_SIDE_LEFT = 0,\n"
     << "  CUBLAS_SIDE_RIGHT = 1,\n"
     << "};\n";
  os << "enum cublasFillMode_t {\n"
     << "  CUBLAS_FILL_MODE_LOWER = 0,\n"
     << "  CUBLAS_FILL_MODE_UPPER = 1,\n"
     << "  CUBLAS_FILL_MODE_FULL = 2,\n"
     << "};\n";
  os << "enum CBLAS_TRANSPOSE {\n"
     << "  CblasNoTrans = 111,\n"
     << "  CblasTrans = 112,\n"
     << "  CblasConjTrans = 113,\n"
     << "};\n";
  os << "enum CBLAS_UPLO {\n"
     << "  CblasUpper = 121,\n"
     << "  CblasLower = 122,\n"
     << "};\n";
  os << "enum CBLAS_DIAG {\n"
     << "  CblasNonUnit = 131,\n"
     << "  CblasUnit = 132,\n"
     << "};\n";
  os << "enum CBLAS_SIDE {\n"
     << "  CblasLeft = 141,\n"
     << "  CblasRight = 142,\n"
     << "};\n";

  for (auto &&newPattern : newBlasPatterns) {
    if (!hasActiveRevRule(newPattern) && !hasActiveFwdRule(newPattern))
      continue;

    emit_beginning(newPattern, os);
    emit_helper(newPattern, os);
    emit_scalar_types(newPattern, os);

    emit_caching(newPattern, os);
    emit_extract_calls(newPattern, os);
    emit_primal_ret(newPattern, os);

    emit_fwd_rewrite_rules(patternMap, newPattern, os);
    emit_rev_rewrite_rules(patternMap, newPattern, os);

    //// writeEnums(pattern, blas_modes, os);
    emit_free_and_ending(newPattern, os);
  }
}
