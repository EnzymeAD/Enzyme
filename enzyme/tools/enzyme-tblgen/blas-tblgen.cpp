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

using namespace llvm;

// TODO: add this to .td file and generate it based on that
std::string get_blas_ret_ty(StringRef dfnc_name) {
  if (has_active_return(dfnc_name))
    return "fpType";
  else
    return "Builder2.getVoidTy()";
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

bool hasAdjoint(const TGPattern &pattern, const Init *resultTree,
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

static void checkBlasCallsInDag(const RecordKeeper &RK,
                                ArrayRef<const Record *> blasPatterns,
                                StringRef blasName, const DagInit *toSearch) {

  // For nested FAdd, ... rules which don't directly call a blass fnc
  for (size_t i = 0; i < toSearch->getNumArgs(); i++) {
    if (auto arg = dyn_cast<DagInit>(toSearch->getArg(i))) {
      checkBlasCallsInDag(RK, blasPatterns, blasName, arg);
    }
  }
}

/// Here we check that all the Blas derivatives who call another
/// blas function will use the correct amount of args
/// Later we might check for "types" too.
static void checkBlasCalls(const RecordKeeper &RK,
                           ArrayRef<const Record *> blasPatterns) {
  for (auto &&pattern : blasPatterns) {
    auto argOps = pattern->getValueAsListInit("ArgDerivatives");
    // for each possibly active parameter
    for (auto argOp : *argOps) {
      auto resultRoot = cast<DagInit>(argOp);
      checkBlasCallsInDag(RK, blasPatterns, pattern->getName(), resultRoot);
    }
  }
}

static bool hasActiveRevRule(const TGPattern &pattern) {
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
     << "  const bool cacheMode = (Mode != DerivativeMode::ForwardMode);\n";
  if (pattern.getRecord()->getValueAsInt("fortranArguments")) {
    os << R"cpp(
  auto Compatible = [&](Function *F, unsigned Base, unsigned Chars) {
    if (F->isVarArg() || !F->getReturnType()->isVoidTy() ||
        (F->arg_size() != Base && F->arg_size() != Base + Chars)) return false;
    for (unsigned I = 0; I < F->arg_size(); ++I) {
      auto T = F->getFunctionType()->getParamType(I);
      if (I < Base) {
        if (auto P = dyn_cast<PointerType>(T)) { if (P->getAddressSpace() != 0) return false; }
        else return false;
      } else if (!T->isIntegerTy()) return false;
    }
    return true;
  };
)cpp";
    const auto R = pattern.getRecord();
    os << "bool ValidABI = blas.prefix.empty() && (blas.floatType == \"s\" || "
          "blas.floatType == \"d\") && Compatible(called, "
       << R->getValueAsInt("fortranArguments") << ", "
       << R->getValueAsInt("fortranCharacters")
       << ") && call.getFunctionType() == called->getFunctionType();\n";
    for (auto ABI : R->getValueAsListOfDefs("requiredABIs")) {
      os << "if (auto F = "
            "called->getParent()->getFunction(getRenamedPerCallingConv(called->"
            "getName(), blas.floatType + \""
         << ABI->getValueAsString("routine")
         << "\" + blas.suffix))) ValidABI &= Compatible(F, "
         << ABI->getValueAsInt("arguments") << ", "
         << ABI->getValueAsInt("characters") << ");\n";
    }
    os << "if (!ValidABI) { EmitNoDerivativeError(\"" << name
       << " requires compatible Fortran by-reference BLAS/LAPACK "
          "declarations\", call, gutils, BuilderZ); return true; }\n";
  }
  const auto R = pattern.getRecord();
  os << "if (false";
  if (R->getValueAsBit("staticActivityOnly"))
    os << " || gutils->runtimeActivity";
  if (!R->getValueAsBit("supportsSplitForward"))
    os << " || Mode == DerivativeMode::ForwardModeSplit";
  for (auto Arg : R->getValueAsListOfStrings("requiredActiveArgs")) {
    auto Pos = pattern.getArgNameMap().lookup(Arg);
    os << " || gutils->isConstantValue(call.getArgOperand("
       << Pos - (pattern.isBLASLevel2or3() ? 1 : 0) << "))";
  }
  os << ") { EmitNoDerivativeError(\"" << name
     << " requires the declared active arguments and supported activity "
        "mode\", call, gutils, BuilderZ); return true; }\n";
}

void emit_free_and_ending(const TGPattern &pattern, raw_ostream &os) {
  os << "  if (Mode == DerivativeMode::ReverseModeCombined ||\n"
     << "      Mode == DerivativeMode::ReverseModeGradient ||\n"
     << "      Mode == DerivativeMode::ForwardModeSplit) {\n"
     << "    if (shouldFree()) {\n";

  auto nameVec = pattern.getArgNames();
  auto typeMap = pattern.getArgTypeMap();
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    if (isVecLikeArg(ty)) {
      auto name = nameVec[i];
      os << "      if (cache_" << name << ") {\n"
         << "        {\n"
         << "          CallInst *freecall = CreateDealloc(Builder2, free_"
         << name << ");\n"
         << "          if (freecall) {\n"
         << "            auto ident = "
            "MDNode::getDistinct(freecall->getContext(), "
            "{ConstantAsMetadata::get(ConstantInt::getFalse(freecall->"
            "getContext()))});\n"
         << "            freecall->setMetadata(\"enzyme_cache_free\", "
            "MDNode::get(freecall->getContext(), {ident}));\n"
         << "          }\n"
         << "        }\n"
         << "      }\n";
    }
  }

  // next one is to handle input<name> usages.
  // Disabled for now, since input<X> and arg_x
  // overlap in the case that x will be cached.
  // This is ok for now since we don't have any rule which
  // would overwrite x internally. Figure out what to do
  // once we hit more complex rules that make good tests.
  // auto activeArgs = pattern.getActiveArgs();
  // auto rules = pattern.getRules();
  // std::string toCache = "";
  // for (size_t a = 0; a < activeArgs.size(); a++) {
  //  auto rule = rules[a];
  //  auto i = activeArgs[a];
  //  auto name = nameVec[i];
  //  const DagInit *ruleDag = rule.getRuleDag();
  //  std::string toCache = get_input_mat(ruleDag);
  //  if (toCache != "") {
  //    os << "      if (active_" << name << ") {\n"
  //       << "        CreateDealloc(Builder2, free_input_" << toCache << ");\n"
  //       << "      }\n";
  //    break;
  //  }
  //}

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
  os << "const bool byRefFloat = byRef || blas.prefix == \"cublas\";\n";
  os << "(void)byRefFloat;\n";
  os << "  const bool cblas = blas.prefix == \"cblas_\";\n";
  os << "  const bool cublas = blas.prefix == \"cublas_\" || blas.prefix == "
        "\"cublas\";\n";
  os << "const bool cublasv2 = blas.prefix == "
        "\"cublas\" && StringRef(blas.suffix).contains(\"v2\");\n";
  os << "  Value *cacheval = nullptr;\n\n";
  // lv 2 or 3 functions have an extra arg under the cblas_ abi
  os << "  const int offset = (";
  if (lv23) {
    os << "(cblas || cublas)";
  } else {
    os << "cublas";
  }
  os << " ? 1 : 0);\n";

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
  if (get_blas_ret_ty(pattern.getName()) == "fpType") {
    os << "  if (cublasv2) {\n"
       << "    const int pos_ret = " << nameVec.size() << ";\n"
       << "    const auto orig_ret = call.getArgOperand(pos_ret);\n"
       << "    auto arg_ret = gutils->getNewFromOriginal(orig_ret);\n"
       << "    const auto type_ret = arg_ret->getType();\n"
       // TODO: check next line
       << "    const bool overwritten_ret = (cacheMode ? "
          "overwritten_args[pos_ret] : false);\n"
       << "    bool active_ret = !gutils->isConstantValue(orig_ret);\n"
       << "    Value *rt_inactive_ret = nullptr;\n"
       << "  }\n\n";
  }

  os << "\n  // <X> is inactive either if gutils->isConstantValue(<X>)\n"
     << "  // returns true, or if runtimeActivity is on and the\n"
     << "  // shadow points to the primal arg.\n";

  os << "  if(gutils->runtimeActivity) {\n";
  os << "    Value *anyRuntimeActivity = nullptr;\n";
  for (size_t i = 0; i < actArgs.size(); i++) {
    auto name = nameVec[actArgs[i]];

    // floats are passed by calue, except of the Fortran Abi (byRef)
    auto ty = argTypeMap.lookup(actArgs[i]);
    os << "    if (";
    if (ty == ArgType::fp)
      os << "byRefFloat && ";
    os << "active_" << name << ") {\n"
       << "      auto shadow_" << name << " = gutils->invertPointerM(orig_"
       << name << ", BuilderZ);\n"
       << "      if (gutils->getWidth() == 1)\n"
       << "        rt_inactive_" << name << " = BuilderZ.CreateICmpEQ(shadow_"
       << name << ", arg_" << name << ", \"rt.tmp.inactive.\" \"" << name
       << "\");\n"
       << "      else {\n"
       << "        for (size_t i=0; i<gutils->getWidth(); i++) {\n"
       << "          auto rt_inactive_" << name
       << "_tmp = BuilderZ.CreateICmpEQ(gutils->extractMeta(BuilderZ, shadow_"
       << name << ", i), arg_" << name << ", \"rt.tmp.inactive.\" \"" << name
       << ".\" + std::to_string(i));\n"
       << "          if (i == 0) rt_inactive_" << name << " = rt_inactive_"
       << name << "_tmp;\n"
       << "          else rt_inactive_" << name
       << " = BuilderZ.CreateOr(rt_inactive_" << name << ", rt_inactive_"
       << name << "_tmp);\n"
       << "        }\n"
       << "      }\n"
       << "      if (Mode == DerivativeMode::ForwardMode || Mode == "
          "DerivativeMode::ForwardModeSplit) anyRuntimeActivity = "
          "anyRuntimeActivity ? BuilderZ.CreateOr(anyRuntimeActivity, "
          "rt_inactive_"
       << name << ") : rt_inactive_" << name << ";\n"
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
         << "    } else {\n"
         << "      rt_inactive_out = "
            "ConstantInt::getTrue(BuilderZ.getContext());\n"
         << "    }\n";
      break;
    }
    for (size_t i = 0; i < actArgs.size(); i++) {
      auto name = nameVec[actArgs[i]];
      // floats are passed by calue, except of the Fortran Abi (byRef)
      auto ty = argTypeMap.lookup(actArgs[i]);
      os << "    if (";
      if (ty == ArgType::fp)
        os << "byRefFloat && ";
      os << "active_" << name << ") {\n"
         << "      rt_inactive_" << name << " = BuilderZ.CreateOr(rt_inactive_"
         << name << ", rt_inactive_out, \"rt.inactive.\" \"" << name << "\");\n"
         << "      if (Mode == DerivativeMode::ForwardMode || Mode == "
            "DerivativeMode::ForwardModeSplit) anyRuntimeActivity = "
            "anyRuntimeActivity ? BuilderZ.CreateOr(anyRuntimeActivity, "
            "rt_inactive_"
         << name << ") : rt_inactive_" << name << ";\n"
         << "    }\n";
    }
  }

  os << "    if ((Mode == DerivativeMode::ForwardMode || Mode == "
        "DerivativeMode::ForwardModeSplit) && anyRuntimeActivity) {\n"
     << "      std::string s;\n"
     << "      llvm::raw_string_ostream ss(s);\n"
     << "      ss << \"" << pattern.getName() << "\" << \"\\n\";\n"
     << "      ss << \"Runtime Activity not yet implemented for Forward-Mode "
        "BLAS calls\" << "
        "\"\\n\";\n"
     << "      EmitNoDerivativeError(ss.str(), call, gutils, BuilderZ, "
        "anyRuntimeActivity);\n"
     << "    }\n";

  os << "  }\n";

  bool hasFP = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1);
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

  bool hasChar = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1);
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
          "(Type*) Type::getInt8Ty(call.getContext());\n";

  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1);
    auto ty = argTypeMap.lookup(name.index());
    if (ty == ArgType::trans || ty == ArgType::side || ty == ArgType::uplo) {
      os << "  Type *cublasEnumType = nullptr;\n";
      os << "  if (cublas) cublasEnumType = type_" << name.value() << ";\n";
      break;
    }
  }

  bool hasInt = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1);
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
    assert(argTypeMap.count(name.index()) == 1);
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
     << "  IntegerType *intType = blas.intType(call.getContext());\n"
     << "  IntegerType *charType = IntegerType::get(intType->getContext(), "
        "8);\n\n";
  os << "  IntegerType *julia_decl_type = nullptr;\n"
     << "  if (julia_decl)\n"
     << "    julia_decl_type = intType;\n";

  auto argTypeMap = pattern.getArgTypeMap();
  bool hasTrans = false;
  for (auto name : enumerate(nameVec)) {
    assert(argTypeMap.count(name.index()) == 1);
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
       << "  if (cublas) {\n"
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
     << "      free_input_" << name << " = input_" << name << ";\n"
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
      os << "    if (byRefFloat) {\n";
      extract_scalar(name, "fpType", os);
      os << "    }\n";
    } else if (ty == ArgType::trans || ty == ArgType::uplo ||
               ty == ArgType::diag || ty == ArgType::side) {
      // we are in the byRef branch and char flags only exist in lv23.
      os << "    if (byRef) {\n";
      extract_scalar(name, "charType", os);
      os << "    }\n";
    }
  }

  // Match the declared argument order used by cacheTypes and cacheValues,
  // including inactive arrays required by an active derivative.
  for (size_t i = 0; i < nameVec.size(); i++) {
    if (!isVecLikeArg(typeMap.lookup(i)))
      continue;
    auto name = nameVec[i];
    {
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

    // caching a vector implies that the corresponding inc will now be 1.
    // We still don't overwritte it here, since it's shadow, or another var
    // might use it. So instead we insert a constantint 1 on the call site.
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

  // start with 1 since layout is only used for cblas (!byRef)

  for (size_t pos = 1; pos < nameVec.size();) {
    auto name = nameVec[pos];
    auto ty = typeMap.lookup(pos);

    if (pos > 1) {
      valueTypes.append(", ");
    }

    if (ty == ArgType::len) {
      valueTypes.append("ValueType::Primal");
    } else if (ty == ArgType::fp) {
      auto floatName = nameVec[pos];
      if (pos == actPos || actPos == -1) {
        valueTypes.append("ValueType::Both");
      } else {
        valueTypes.append((Twine("cache_") + floatName +
                           " ? ValueType::Both : ValueType::Both")
                              .str());
      }
    } else if (ty == ArgType::vincData) {
      const auto nextName = nameVec[pos + 1];
      // Check that the next should be an increment
      assert(typeMap.lookup(pos + 1) == ArgType::vincInc);
      auto shadowRes =
          (!ruleDag || hasAdjoint(pattern, ruleDag, name) || actPos == pos)
              ? "ValueType::Both"
              : "ValueType::Primal";
      const auto vecName = nameVec[pos];
      if (pos == actPos || actPos == -1) {
        valueTypes.append(shadowRes);
        valueTypes.append(", ValueType::Primal");
      } else {
        valueTypes.append("cache_");
        valueTypes.append(vecName);
        valueTypes.append(" ? ");
        valueTypes.append(shadowRes);
        valueTypes.append(" : ");
        valueTypes.append(shadowRes);
      }
      pos++; // extra inc, since vector cover two args (vincInc+vincData)
    } else {
      // TODO
      if (!ruleDag || hasAdjoint(pattern, ruleDag, name) || actPos == pos) {
        valueTypes.append("ValueType::Both");
      } else {
        valueTypes.append("ValueType::Primal");
      }
    }
    pos++;
  }
  return valueTypes;
}

// todo: update rt_active_<X> to use actual dag requirements,
// possibly by or-ing them
void emit_runtime_condition(const DagInit *ruleDag, StringRef name,
                            StringRef tab, StringRef B, bool isFP,
                            raw_ostream &os) {
  os << tab << "BasicBlock *nextBlock_" << name << " = nullptr;\n"
     << tab << "if (gutils->runtimeActivity && cacheMode"
     << (isFP ? " && byRefFloat" : "") << ") {\n"
     << tab << "  BasicBlock *current = Builder2.GetInsertBlock();\n"
     << tab << "  auto activeBlock = gutils->addReverseBlock(current,"
     << "bb_name + \"." << name << ".active\");\n"
     << tab << "  nextBlock_" << name << " = gutils->addReverseBlock("
     << "activeBlock, bb_name + \"." << name
     << ".done\", /*fork*/true, /*push*/false);\n"
     << tab << "  " << B << ".CreateCondBr(rt_inactive_" << name
     << ", nextBlock_" << name << ", activeBlock);\n"
     << tab << "  " << B << ".SetInsertPoint(activeBlock);\n"
     << tab << "}\n";
}

void emit_runtime_continue(const DagInit *ruleDag, StringRef name,
                           StringRef tab, StringRef B, bool isFP,
                           raw_ostream &os) {
  os << tab << "if (nextBlock_" << name << (isFP ? " && byRefFloat" : "")
     << ") {\n"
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

void rev_call_args(bool forward, Twine argName, const TGPattern &pattern,
                   const DagInit *ruleDag, raw_ostream &os, StringRef func,
                   ArgType ty, const StringMap<Twine> &vars);

// Emit the corresponding code rom (ruleDag arg # pos), given
// that the arg being differentiated is argAct.
// The map offsetToBaseNames takes vinc, ld, and maps them to
// the arg name of the original vector/matrix
void rev_call_arg(bool forward, const DagInit *ruleDag,
                  const TGPattern &pattern, size_t pos, raw_ostream &os,
                  const StringMap<Twine> &vars) {
  const auto nameMap = pattern.getArgNameMap();
  const auto typeMap = pattern.getArgTypeMap();
  auto arg = ruleDag->getArg(pos);
  if (auto Dag = dyn_cast<DagInit>(arg)) {
    auto Def = cast<DefInit>(Dag->getOperator())->getDef();

    if (Def->getName() == "ShadowNoInc" || Def->isSubClassOf("ShadowNoInc")) {
      if (Dag->getNumArgs() != 1)
        PrintFatalError(pattern.getLoc(), "only single op shadow supported");
      if (!Dag->getArgName(0))
        PrintFatalError(pattern.getLoc(),
                        "only shadow of arg name is supported");

      auto name = Dag->getArgName(0)->getAsUnquotedString();
      os << "{d_" << name;
      os << "}";
      return;
    }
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
        os << "{get_cached_mat_width(Builder2, ";
        rev_call_arg(forward, Dag, pattern, 1, os, vars);
        os << ", arg_" << ldName << ", arg_" << dim1Name << ", arg_" << dim2Name
           << ", cache_" << matName << ", byRef, cublas)}";
        return;
      }
      if (Def->getName() == "is_zero") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "only 1-arg ld operands supported");
        const auto name = Dag->getArgNameStr(0);
        os << "    ({ auto V = load_if_ref(Builder2, intType, arg_" << name
           << ", byRef);\n";
        os << "    SmallVector<Value*, 1> vs = {to_blas_callconv(Builder2, "
              "Builder2.CreateICmpEQ(V, ConstantInt::get(V->getType(), 0)), "
              "byRef, cublas, julia_decl_type, allocationBuilder, "
              "\"is_zero\")};\n";
        os << "    vs; })";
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
      if (Def->getName() == "is_lower") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "only 1-arg ld operands supported");
        const auto uploName = Dag->getArgNameStr(0);
        os << "{to_blas_callconv(Builder2, is_lower(Builder2, arg_" << uploName
           << ", byRef, cublas), byRef, cublas, julia_decl_type, "
              "allocationBuilder, \"isleft\")}";
        return;
      }
      if (Def->getName() == "is_nonunit") {
        if (Dag->getNumArgs() != 1)
          PrintFatalError(pattern.getLoc(), "only 1-arg ld operands supported");
        const auto uploName = Dag->getArgNameStr(0);
        os << "{to_blas_callconv(Builder2, is_nonunit(Builder2, arg_"
           << uploName
           << ", byRef, cublas), byRef, cublas, julia_decl_type, "
              "allocationBuilder, \"isnonunit\")}";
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
      auto incName = pattern.getArgNames()[argPosition + 1];
      if (ty == ArgType::vincData || ty == ArgType::mldData)
        os << ", arg_" << incName;
      else
        assert(ty == ArgType::fp || ty == ArgType::ap);
      os << "}";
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
    if (Def->isSubClassOf("IntMatchers")) {
      if (Dag->getNumArgs() != 1)
        PrintFatalError(pattern.getLoc(),
                        "only single op IntMatchers supported");
      if (!Dag->getArgName(0))
        PrintFatalError(pattern.getLoc(),
                        "only IntMatchers of arg name is supported");
      auto name = Dag->getArgName(0)->getAsUnquotedString();
      const auto before = Def->getValueAsListOfStrings("before");
      const auto after = Def->getValueAsListOfStrings("after");
      auto inty = Def->getValueAsString("inty");
      auto outty = Def->getValueAsString("outty");
      os << "({";
      os << "    auto V = arg_" << name << ";\n";
      os << "    if (byRef) V = Builder2.CreateLoad(" << inty << ", V, \"ld."
         << name << "\");\n";
      os << "    Value *res = ConstantInt::get(" << outty << ", " << after[0]
         << ");\n";
      for (size_t i = 1; i < before.size(); i++) {
        os << "    res = CreateSelect(Builder2, Builder2.CreateICmpEQ(V, "
              "ConstantInt::get(V->getType(), "
           << before[i] << ")), ConstantInt::get(res->getType(), " << after[i]
           << "), res);\n";
      }
      os << "SmallVector<Value *, 1>vs = { to_blas_callconv(Builder2, res, "
            "byRef, cublas, julia_decl_type, allocationBuilder, \""
         << Def->getName() << "." << name << "\") }; vs; })";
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
        os << "  auto subarg_" << i << " = ";
        if (op != "Select" || i == 0)
          os << "load_if_ref(Builder2, " << tys[i] << ", marg_" << i << "[marg_"
             << i << ".size() == 1 ? 0 : i], byRef)";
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
        os << "  Value *quot = Builder2.CreateFDiv(subarg_0, subarg_1);\n";
        os << "  vals.push_back(to_blas_callconv(Builder2, "
              "CreateSelect(Builder2, Builder2.CreateFCmpOEQ(subarg_1, "
              "ConstantFP::get(subarg_1->getType(), 0.0)), "
              "ConstantFP::get(quot->getType(), 0.0), quot), byRef, cublas, "
              "julia_decl_type, allocationBuilder, \"FDivOrZero\"));\n"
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
    if (Def->isSubClassOf("BIntrinsic")) {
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
      os << "   SmallVector<Type*, 1> types;\n";
      const auto types = Def->getValueAsListOfInts("types");
      for (auto idx : types) {
        os << "  types.push_back(marg_" << idx << "[0].getType());\n";
      }
      os << "   Value* args[] = {";
      const auto tys = Def->getValueAsListOfStrings("tys");
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        if (i != 0)
          os << ", ";
        os << "load_if_ref(Builder2, " << tys[i] << ", marg_" << i << "[marg_"
           << i << ".size() == 1 ? 0 : i], byRef)";
      }
      os << "\n";

      os << " vals.push_back(";
      os << "to_blas_callconv(Builder2, ";
      os << "Builder2.CreateIntrinsic(Intrinsic::" << op << ", types, args)";
      os << ", byRef, cublas, julia_decl_type, "
            "allocationBuilder, \""
         << Def->getValueAsString("s") << "\" )";
      os << ");\n vals; })";
      return;
    }
    if (Def->isSubClassOf("BlasCall")) {
      const auto dfnc_name = Def->getValueAsString("s");
      assert(get_blas_ret_ty(dfnc_name) == "fpType");
      os << "({";
      os << "      // BlasCall " << dfnc_name << " (Arg)\n";

      rev_call_args(forward, "marg", pattern, Dag, os, dfnc_name, ArgType::fp,
                    vars);

      if (pattern.getRecord()->getValueAsBit("outline"))
        os << "SmallVector<OperandBundleDef, 0> Defs;\n";
      else
        os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
           << ValueType_helper(pattern, /*actArg*/ 10000, Dag)
           << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
      os << "    SmallVector<Type*, 1> tys; for (auto arg : marg) "
            "tys.push_back(arg->getType());\n";

      std::string dfnc_ret_ty = get_blas_ret_ty(dfnc_name);
      os << "    llvm::FunctionType *FT" << dfnc_name << " = FunctionType::get("
         << "cublasv2 ? Type::getVoidTy(fpType->getContext()) : " << dfnc_ret_ty
         << ", tys, false);\n";

      os << "    auto str_" << dfnc_name
         << " = blas.prefix + blas.floatType + \"" << dfnc_name;
      if (dfnc_name == "copy")
        os << "\" + cublasv2 ? \"\" : blas.suffix;\n";
      else
        os << "\" + blas.suffix;\n";

      os << "    auto derivcall_" << dfnc_name
         << " = gutils->oldFunc->getParent()->getOrInsertFunction(\n"
         << "  getRenamedPerCallingConv(called->getName(), str_" << dfnc_name
         << "), FT" << dfnc_name << ");\n";

      os << "    if ("
         << (pattern.getRecord()->getValueAsBit("preserveFortranABI") ? "false"
                                                                      : "true")
         << ")\n";
      os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
         << ".getCallee()))\n"
         << "    {\n"
         << "      F->addFnAttr(\"enzyme_math\", str_" << dfnc_name << ");\n"
         << "      auto newF = attribute_" << dfnc_name << "(blas, F);\n"
         << "      derivcall_" << dfnc_name << " = FunctionCallee(derivcall_"
         << dfnc_name << ".getFunctionType(), newF);\n"
         << "    }\n\n";
      os << "    auto cubcall = cast<CallInst>(Builder2.CreateCall(derivcall_"
         << dfnc_name << ", marg, Defs));\n";
      os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
         << ".getCallee()->stripPointerCasts())) "
            "cubcall->setCallingConv(F->getCallingConv());\n";
      os << "         SmallVector<Value*, 1> resvec(1, cublasv2 ? "
         << " (Value*)Builder2.CreateLoad(fpType, marg[marg.size()-1]) : "
            "(Value*)cubcall);\n"
         << "         resvec[0] = to_blas_fp_callconv(Builder2, resvec[0], "
            "byRefFloat, blasFPType, allocationBuilder, \"blascall\");\n"
         << "         resvec;\n";
      os << " })\n";
      return;
    }
    if (Def->getName() == "FirstUse" || Def->isSubClassOf("FirstUse")) {
      os << "({";
      for (size_t i = 0; i < Dag->getNumArgs(); i++) {
        os << "SmallVector<Value*, 1> farg_" << i << ";\n";
        os << " for (auto tmp : ";
        rev_call_arg(forward, Dag, pattern, i, os, vars);
        os << " ) farg_" << i << ".push_back(tmp);\n";
      }
      os << "SmallVector<Value*, 1> vals;\n";
      os << "for (size_t i=0; i<farg_0.size(); i++) \n";
      os << "  vals.push_back(CreateSelect(Builder2, first_use_"
         << Def->getValueAsString("var") << ", farg_0[i], farg_1[i]));\n";
      os << "first_use_" << Def->getValueAsString("var")
         << " = Builder2.getFalse();\n";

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
        os << ", (cache_" << name << " ? const_one : arg_" << incName << ")";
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
        os << "{to_blas_callconv(Builder2, (blas.floatType == \"z\" || "
              "blas.floatType == \"c\") ? valueC : valueT, byRef, cublas, "
              "nullptr, "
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
    case ArgType::ap:
    case ArgType::ivec:
    case ArgType::trans:
    case ArgType::diag:
    case ArgType::uplo:
    case ArgType::side:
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
                   ArgType ty, const StringMap<Twine> &vars) {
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

  for (size_t pos = fncHasLayout ? 1 : 0; pos < numArgs; pos++) {
    os << "        for (auto item : ";
    rev_call_arg(forward, ruleDag, pattern, pos, os, vars);
    os << ") " << argName << ".push_back(item);\n";
  }
  os << "        if (byRef) {\n";
  int n = 0;
  if (func == "gemv" || func == "lascl" || func == "potrs" || func == "potrf" ||
      func == "lacpy" || func == "spmv" || func == "spr2" || func == "symv" ||
      func == "getrs")
    n = 1;
  if (func == "gemm" || func == "syrk" || func == "syr2k" || func == "symm")
    n = 2;
  if (func == "trmv" || func == "trtrs")
    n = 3;
  if (func == "trmm" || func == "trsm")
    n = 4;
  if (n != 0) {
    os << "    auto tmpF_" << func
       << " = gutils->oldFunc->getParent()->getFunction(\n"
       << "  getRenamedPerCallingConv(called->getName(), blas.prefix + "
          "blas.floatType + \""
       << func;

    if (func == "copy")
      os << "\" + (cublasv2 ? \"\" : blas.suffix)));\n";
    else
      os << "\" + blas.suffix));\n";

    for (int i = 0; i < n; i++) {
      os << "if (!tmpF_" << func << " || tmpF_" << func
         << "->getFunctionType()->getNumParams() > " << argName << ".size())\n";
      os << "           " << argName << ".push_back(ConstantInt::get((tmpF_"
         << func << " && tmpF_" << func
         << "->getFunctionType()->getNumParams() > " << argName
         << ".size() ) ? tmpF_" << func << "->getFunctionType()->getParamType("
         << argName << ".size()) : "
         << (pattern.getRecord()->getValueAsBit("preserveFortranABI")
                 ? "gutils->oldFunc->getParent()->getDataLayout()."
                   "getIntPtrType(call.getContext())"
                 : "intType")
         << ", 1));\n";
    }
  }
  os << "        }\n";
  if (ty == ArgType::fp) {
    os << "           if (cublasv2) " << argName
       << ".push_back(Builder2.CreateAlloca(fpType));\n";
  }
}

void emit_tmp_free(const Record *Def, raw_ostream &os, StringRef builder) {
  const auto args = Def->getValueAsListOfStrings("args");
  // allocating tmp variables is optional, return if not required
  if (args.size() == 0)
    return;
  const auto matName = args[0];
  const std::string allocName = ("mat_" + matName).str();
  os << "    {\n"
     << "      CallInst *freecall = CreateDealloc(" << builder << ", true_"
     << allocName << ");\n"
     << "      if (freecall && ident_" << allocName << ") {\n"
     << "        freecall->setMetadata(\"enzyme_cache_free\", "
        "MDNode::get(freecall->getContext(), {ident_"
     << allocName << "}));\n"
     << "      }\n"
     << "    }\n";
}

void emit_tmp_creation(const Record *Def, raw_ostream &os, StringRef builder,
                       bool wideIndex) {
  const auto args = Def->getValueAsListOfStrings("args");
  // allocating tmp variables is optional, return if not required
  if (args.size() == 0)
    return;

  // First, let's prepare some cache for the vec or mat
  assert(args.size() >= 2);
  auto action = args[1];
  assert(action == "product" || action == "is_normal" ||
         action == "triangular" || action == "vector" ||
         action == "zerotriangular" || action == "is_left");
  if (action == "product") {
    const auto matName = args[0];
    const std::string dim1 = ("arg_" + args[2]).str();
    const std::string dim2 = ("arg_" + args[3]).str();
    os << "    Value *len1 = load_if_ref(" << builder << ", intType," << dim1
       << ", byRef);\n"
       << "    Value *len2 = load_if_ref(" << builder << ", intType," << dim2
       << ", byRef);\n";
    if (wideIndex)
      os << "    auto sizeType = "
            "gutils->oldFunc->getParent()->getDataLayout().getIntPtrType(call."
            "getContext());\n"
         << "    Value *size_" << matName << " = " << builder << ".CreateMul("
         << builder << ".CreateZExtOrTrunc(len1, sizeType), " << builder
         << ".CreateZExtOrTrunc(len2, sizeType), \"size_" << matName
         << "\");\n";
    else
      os << "    Value *size_" << matName << " = " << builder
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
  } else if (action == "triangular" || action == "zerotriangular") {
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
  os << "    CallInst * malloccall_" << allocName << " = nullptr;\n";
  os << "    Value * true_" << allocName << " = CreateAllocation(" << builder
     << ", fpType, size_" << matName << ", \"" << allocName
     << "\", &malloccall_" << allocName << ");\n";
  os << "    MDNode *ident_" << allocName << " = nullptr;\n"
     << "    if (malloccall_" << allocName << ") {\n"
     << "      ident_" << allocName << " = MDNode::getDistinct(malloccall_"
     << allocName
     << "->getContext(), "
        "{ConstantAsMetadata::get(ConstantInt::getTrue(malloccall_"
     << allocName << "->getContext()))});\n"
     << "      malloccall_" << allocName
     << "->setMetadata(\"enzyme_cache_alloc\", MDNode::get(malloccall_"
     << allocName << "->getContext(), {ident_" << allocName << "}));\n"
     << "    }\n";
  if (action == "zerotriangular") {
    os << "    {\n";
    os << "    auto &M = *" << builder
       << ".GetInsertBlock()->getParent()->getParent();\n";
    os << "    auto AlignI = M.getDataLayout().getTypeAllocSizeInBits(fpType) "
          "/ 8;\n";
    os << "    auto Align = ConstantInt::get(intType, AlignI);\n";
    os << "    auto PT = cast<PointerType>(malloccall_" << allocName
       << "->getType());\n";
    os << "    Value *tozero = malloccall_" << allocName << ";\n";
    os << "\n";
    os << "    bool needsCast = false;\n";
    os << "#if LLVM_VERSION_MAJOR < 17\n";
    os << "#if LLVM_VERSION_MAJOR >= 15\n";
    os << "    if (PT->getContext().supportsTypedPointers()) {\n";
    os << "#endif\n";
    os << "      needsCast = !PT->getPointerElementType()->isIntegerTy(8);\n";
    os << "#if LLVM_VERSION_MAJOR >= 15\n";
    os << "    }\n";
    os << "#endif\n";
    os << "#endif\n";
    os << "    if (needsCast)\n";
    os << "      tozero = " << builder << ".CreatePointerCast(\n";
    os << "          tozero, "
          "getPointerType(Type::getInt8Ty(PT->getContext()),\n";
    os << "                                   PT->getAddressSpace()));\n";
    os << "    Value *args[] = {\n";
    os << "        tozero, "
          "ConstantInt::get(Type::getInt8Ty(malloccall_"
       << allocName << "->getContext()), 0),\n";
    os << "        " << builder << ".CreateMul(Align, size_" << args[0]
       << ", \"\", true, true),\n";
    os << "        ConstantInt::getFalse(malloccall_" << allocName
       << "->getContext())};\n";
    os << "    Type *tys[] = {args[0]->getType(), args[2]->getType()};\n";
    os << "\n";
    os << "    " << builder << ".CreateCall(\n";
    os << "        getIntrinsicDeclaration(&M, Intrinsic::memset, tys), "
          "args);\n";
    os << "    }\n";
  }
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
  if (opName == "Shadow" || Def->isSubClassOf("Shadow") ||
      opName == "ShadowNoInc" || Def->isSubClassOf("ShadowNoInc")) {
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
    seenAnd = true;
  }
  if (!seenAnd)
    os << "true";
  os << ") {\n";
}

void emit_dag(bool forward, Twine resultVarName, const DagInit *ruleDag,
              Twine argPrefix, raw_ostream &os, StringRef argName,
              ssize_t actArg, const TGPattern &pattern, bool runtimeChecked,
              StringMap<Twine> &vars) {
  const auto opName = ruleDag->getOperator()->getAsString();
  const auto Def = cast<DefInit>(ruleDag->getOperator())->getDef();
  if (Def->isSubClassOf("IfActive")) {
    os << "if (active_" << Def->getValueAsString("name") << ") {\n";
    emit_dag(forward, resultVarName, cast<DagInit>(ruleDag->getArg(0)),
             argPrefix + "_active", os, argName, actArg, pattern,
             runtimeChecked, vars);
    os << "}\n";
    return;
  }
  if (opName == "IfNormal" || opName == "IfSolveValid") {
    if (!pattern.getRecord()->getValueAsBit("outline"))
      PrintFatalError(pattern.getLoc(),
                      "conditional BLAS statements require an outlined rule");
    os << "{\n";
    unsigned Body = opName == "IfNormal" ? 1 : 5;
    for (unsigned I = 0; I < Body; ++I) {
      os << "auto guardArg" << I << " = ";
      rev_call_arg(forward, ruleDag, pattern, I, os, vars);
      os << ";\n";
    }
    if (opName == "IfNormal")
      os << "Value *condition = is_normal(Builder2, *guardArg0.begin(), byRef, "
            "cublas);\n";
    else
      os << "Value *condition = blasSolveValid(Builder2, charType, intType, "
            "*guardArg0.begin(), *guardArg1.begin(), *guardArg2.begin(), "
            "*guardArg3.begin(), *guardArg4.begin(), byRef);\n";
    os << "auto current = Builder2.GetInsertBlock();\n";
    const bool outlined = pattern.getRecord()->getValueAsBit("outline");
    if (forward || outlined) {
      os << "auto done = current->splitBasicBlock(Builder2.GetInsertPoint(), "
            "\"blas.guard.done\");\n"
            "current->getTerminator()->eraseFromParent();\n"
            "auto yes = BasicBlock::Create(call.getContext(), "
            "\"blas.guard.yes\", current->getParent(), done);\n"
            "auto no = BasicBlock::Create(call.getContext(), "
            "\"blas.guard.no\", current->getParent(), done);\n";
    } else {
      os << "auto yes = gutils->addReverseBlock(current, \"blas.guard.yes\");\n"
            "auto no = gutils->addReverseBlock(yes, \"blas.guard.no\", true, "
            "false);\n"
            "auto done = gutils->addReverseBlock(no, \"blas.guard.done\", "
            "true, false);\n";
    }
    os << "Builder2.SetInsertPoint(current);\n"
          "Builder2.CreateCondBr(condition, yes, no);\n";
    if (forward || outlined)
      os << "BranchInst::Create(done, yes);\nBranchInst::Create(done, no);\n"
            "Builder2.SetInsertPoint(yes->getTerminator());\n";
    else
      os << "Builder2.SetInsertPoint(yes);\n";
    emit_dag(forward, resultVarName, cast<DagInit>(ruleDag->getArg(Body)),
             argPrefix + "_yes", os, argName, actArg, pattern, runtimeChecked,
             vars);
    if (forward || outlined)
      os << "Builder2.SetInsertPoint(no->getTerminator());\n";
    else
      os << "Builder2.CreateBr(done);\nBuilder2.SetInsertPoint(no);\n";
    if (opName == "IfNormal")
      emit_dag(forward, resultVarName, cast<DagInit>(ruleDag->getArg(2)),
               argPrefix + "_no", os, argName, actArg, pattern, runtimeChecked,
               vars);
    if (forward || outlined)
      os << "Builder2.SetInsertPoint(done, done->begin());\n";
    else
      os << "Builder2.CreateBr(done);\nBuilder2.SetInsertPoint(done);\n";
    if (!forward && !outlined)
      os << "gutils->reverseBlocks[gutils->reverseBlockToPrimal.find(done)->"
            "second].push_back(done);\n";
    os << "}\n";
    return;
  }
  if (Def->isSubClassOf("MatrixUpdate")) {
    os << "{\n";
    for (unsigned I = 0; I < 6; ++I) {
      os << "SmallVector<Value *, 2> updateArg" << I << "; for (auto V : ";
      rev_call_arg(forward, ruleDag, pattern, I, os, vars);
      os << ") updateArg" << I << ".push_back(V);\n";
    }
    auto Region = Def->getValueAsString("region");
    if (Region != "all" && Region != "upper" && Region != "strict_lower")
      PrintFatalError(pattern.getLoc(), "unknown MatrixUpdate region");
    os << "auto helper = blasMatrixUpdate(*gutils->oldFunc->getParent(), "
          "fpType, intType, "
       << (Region == "all"     ? 0
           : Region == "upper" ? 1
                               : 2)
       << ", " << Def->getValueAsBit("add")
       << ");\n"
          "auto pointer = [&](Value *V) -> Value * { return "
          "V->getType()->isIntegerTy() ? "
          "Builder2.CreateIntToPtr(V, getUnqual(fpType)) : "
          "Builder2.CreatePointerCast(V, getUnqual(fpType)); };\n"
          "Value *columnMajor = Builder2.getTrue();\n"
          "if (cblas) columnMajor = "
          "Builder2.CreateICmpEQ(load_if_ref(Builder2, intType, updateArg0[0], "
          "byRef), ConstantInt::get(intType, 102));\n"
          "Builder2.CreateCall(helper, {columnMajor, load_if_ref(Builder2, "
          "intType, updateArg1[0], byRef), "
          "load_if_ref(Builder2, intType, updateArg2[0], byRef), "
          "load_if_ref(Builder2, fpType, updateArg3[0], byRefFloat), "
          "pointer(updateArg4[0]), load_if_ref(Builder2, intType, "
          "updateArg4[1], byRef), "
          "pointer(updateArg5[0]), load_if_ref(Builder2, intType, "
          "updateArg5[1], byRef)});\n}\n";
    return;
  }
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
    auto ty =
        get_blas_ret_ty(dfnc_name) == "fpType" ? ArgType::fp : ArgType::len;
    os << "        {\n";
    if (!forward && !runtimeChecked &&
        !pattern.getRecord()->getValueAsBit("outline"))
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2",
                             (ty == ArgType::fp), os);
    os << "      // BlasCall " << dfnc_name << "\n";
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, dfnc_name, ty,
                  vars);
    if (pattern.getRecord()->getValueAsBit("outline"))
      os << "SmallVector<OperandBundleDef, 0> Defs;\n";
    else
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

    // trmm_oop is the trmm of the cuBLAS C API.
    os << "    auto str_" << dfnc_name << " = blas.prefix + blas.floatType + \""
       << (dfnc_name == "trmm_oop" ? "trmm" : dfnc_name) << "\" + ";
    if (dfnc_name == "copy")
      os << "(cublasv2 ? \"\" : blas.suffix);\n";
    else
      os << "blas.suffix;\n";

    if (dfnc_name == "lascl") {
      os << "    if (cblas && !EnzymeLapackCopy && "
            "!gutils->oldFunc->getParent()->getFunction("
            "getRenamedPerCallingConv(called->getName(), str_lascl))) {\n"
         << "      callLasclHelper(Builder2, *gutils->oldFunc->getParent(), "
            "blas, "
         << argPrefix << ", Defs);\n"
         << "    } else {\n";
    }

    os << "    auto derivcall_" << dfnc_name
       << " = gutils->oldFunc->getParent()->getOrInsertFunction(\n"
       << "  getRenamedPerCallingConv(called->getName(), str_" << dfnc_name
       << "), FT" << dfnc_name << ");\n";

    os << "    if ("
       << (pattern.getRecord()->getValueAsBit("preserveFortranABI") ? "false"
                                                                    : "true")
       << ")\n";
    os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
       << ".getCallee()))\n"
       << "    {\n"
       << "      F->addFnAttr(\"enzyme_math\", str_" << dfnc_name << ");\n"
       << "      auto newF = attribute_" << dfnc_name << "(blas, F);\n"
       << "      derivcall_" << dfnc_name << " = FunctionCallee(derivcall_"
       << dfnc_name << ".getFunctionType(), newF);\n"
       << "    }\n\n";
    os << "    auto cubcall = cast<CallInst>(Builder2.CreateCall(derivcall_"
       << dfnc_name << ", " << argPrefix << ", Defs));\n";
    os << "    if (auto F = dyn_cast<Function>(derivcall_" << dfnc_name
       << ".getCallee()->stripPointerCasts())) "
          "cubcall->setCallingConv(F->getCallingConv());\n";
    if (ty == ArgType::fp && !resultVarName.isTriviallyEmpty()) {
      os << "        " << resultVarName << " = cubcall;\n";
      os << "         if (cublasv2) " << resultVarName
         << " = Builder2.CreateLoad(fpType, " << argPrefix << "[" << argPrefix
         << ".size()-1]);\n";
    }
    if (dfnc_name == "lascl") {
      os << "    }\n";
    }

    if (!forward && !runtimeChecked &&
        !pattern.getRecord()->getValueAsBit("outline"))
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2",
                            (ty == ArgType::fp), os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("DiagUpdateSPMV")) {
    assert(ruleDag->getNumArgs() == 6);
    auto ty = ArgType::ap;
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    os << "        {\n";
    os << "      // DiagUpdateSPMV\n";
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", true,
                             os);
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ty, vars);

    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    // Now that we have the defs, we can create the call
    assert(ty == ArgType::ap);
    os << "callSPMVDiagUpdate(Builder2, *gutils->oldFunc->getParent(), blas, "
          "intType, blasCharType, blasFPType, type_vec_like, type_n, fpType, "
          "ArrayRef<Value *>("
       << argPrefix
       << "), "
          "Defs, byRef, julia_decl);\n";
    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", true, os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("FrobInnerProd")) {
    assert(ruleDag->getNumArgs() == 4);
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    auto ty = ArgType::fp;
    os << "        {\n";
    os << "      // FrobInnerProd\n";
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", true,
                             os);
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ty, vars);

    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";

    os << "    auto derivcall_inner_prod = \n"
          "      getorInsertInnerProd(Builder2, "
          "*gutils->oldFunc->getParent(), blas, intType, type_vec_like, "
          "type_n, fpType, "
       << "ArrayRef<Value *>(" << argPrefix
       << "), Defs, byRef, cublas, julia_decl);\n"
       << "        CallInst *cubcall = "
          "cast<CallInst>(derivcall_inner_prod);\n";

    if (ty == ArgType::fp && !resultVarName.isTriviallyEmpty()) {
      os << "        " << resultVarName << " = cubcall;\n";
    }

    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", true, os);

    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }

  if (Def->isSubClassOf("Seq")) {
    os << "        {\n";
    os << "      // Seq\n";

    if (!forward && !runtimeChecked &&
        !pattern.getRecord()->getValueAsBit("outline"))
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", true,
                             os);

    // We might need to create a tmp vec or matrix
    emit_tmp_creation(Def, os, "Builder2",
                      pattern.getRecord()->getValueAsBit("outline"));

    for (auto var : Def->getValueAsListOfStrings("vars")) {
      os << "     Value *first_use_" << var << " = Builder2.getTrue();\n";
    }

    // handle seq rules
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      auto sub_Dag = cast<DagInit>(subArg);
      emit_dag(forward,
               i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
               sub_Dag, argName + "_" + std::to_string(i), os, argName, actArg,
               pattern, /*runtimeChecked*/ true, vars);
    }
    emit_tmp_free(Def, os, "Builder2");

    if (!forward && !runtimeChecked &&
        !pattern.getRecord()->getValueAsBit("outline"))
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", true, os);
    os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("CopyLowerToUpper")) {
    if (ruleDag->getNumArgs() != 4)
      PrintFatalError(pattern.getLoc(),
                      "only 4-arg copy lower to upper operands supported");

    os << "        {\n";
    os << "        // LowerToUpper\n";
    // handle seq rules
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      if (i != 2)
        os << "        Value *arg_" << i << "[] = ";
      else
        os << "        SmallVector<Value*, 2> arg_" << i
           << ";\n  for (auto v : ";
      rev_call_arg(forward, ruleDag, pattern, i, os, vars);
      if (i == 2)
        os << ") arg_" << i << ".push_back(v)";
      os << ";\n";
    }

    os << " copy_lower_to_upper(Builder2, fpType, blas, byRef, \n";
    os << "                     arg_0[0] ? load_if_ref(Builder2, charType, "
          "arg_0[0], byRef) : nullptr,\n";
    os << "                     is_lower(Builder2, arg_1[0], byRef, cublas),\n";
    os << "                     arg_2[0],\n";
    os << "                     load_if_ref(Builder2, intType, arg_2[1], "
          "byRef),\n";
    os << "                     load_if_ref(Builder2, intType, arg_3[0], "
          "byRef)\n";
    os << "                     );\n";

    os << "        }\n";
    return;
  }
  // Derivatives emitted by a helper function in Utils.cpp,
  // which is given the arguments of the rule.
  const char *helper = nullptr;
  if (Def->isSubClassOf("MatAxpby"))
    helper = "callMatAxpby";
  if (Def->isSubClassOf("TriMatMulAdd"))
    helper = "callTriMatMulAdd";
  if (Def->isSubClassOf("TriVecMulAdd"))
    helper = "callTriVecMulAdd";
  if (Def->isSubClassOf("TriMatAxpby"))
    helper = "callTriMatAxpby";
  if (Def->isSubClassOf("TriSolveAdjA"))
    helper = "callTriSolveAdjA";
  if (helper) {
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    os << "        {\n";
    os << "      // " << helper << "\n";
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2", false,
                             os);
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ArgType::len,
                  vars);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";
    os << "        " << helper
       << "(Builder2, blas, called->getName(), blasFPType, blasIntType, "
          "type_vec_like, ArrayRef<Value *>("
       << argPrefix << "), Defs);\n";
    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2", false,
                            os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("MemcpyMatAdd")) {

    assert(!forward);
    if (forward)
      emit_if_rule_condition(pattern, ruleDag, "", "      ", os);
    auto ty = ArgType::len;
    os << "        {\n";
    if (!forward && !runtimeChecked)
      emit_runtime_condition(ruleDag, argName, "        ", "Builder2",
                             (ty == ArgType::fp), os);
    os << "      // MemcpyMatAdd\n";
    rev_call_args(forward, argPrefix, pattern, ruleDag, os, "", ty, vars);
    os << "        const auto Defs = gutils->getInvertedBundles(&call, {"
       << ValueType_helper(pattern, actArg, ruleDag)
       << "}, Builder2, /* lookup */ " << (!forward) << ");\n";

    for (int i : {0, 1, 2, 4, 6})
      os << "        " << argPrefix << "[" << i << "] = load_if_ref(Builder2, "
         << ((i == 0) ? "charType" : "intType") << ", " << argPrefix << "[" << i
         << "], byRef);\n";

    os << "        auto dmemcpymat = "
          "getOrInsertDifferentialFloatMemcpyMat(*gutils->oldFunc->getParent(),"
          " fpType, cast<PointerType>("
       << argPrefix << "[" << argPrefix
       << ".size() - 2]->getType()), intType, charType, 0, 0, "
       << Def->getValueAsBit("shouldZero") << ");\n";

    os << "    auto cubcall = cast<CallInst>(Builder2.CreateCall(dmemcpymat, "
       << argPrefix << ", Defs));\n";

    if (!forward && !runtimeChecked)
      emit_runtime_continue(ruleDag, argName, "        ", "Builder2",
                            (ty == ArgType::fp), os);
    os << "        }\n";
    if (forward)
      os << "        }\n";
    return;
  }
  if (Def->getName() == "FirstUse" || Def->isSubClassOf("FirstUse")) {
    os << "        {\n";
    os << "      // FirstUse\n";
    os << "          auto CI = cast<ConstantInt>(first_use_"
       << Def->getValueAsString("var") << ");\n";
    os << "        if (CI->isOne()) {\n";
    emit_dag(forward, resultVarName, cast<DagInit>(ruleDag->getArg(0)),
             argName + "_" + std::to_string(0), os, argName, actArg, pattern,
             runtimeChecked, vars);
    os << "        }\n";
    if (ruleDag->getNumArgs() == 2) {
      os << "        else {\n";
      emit_dag(forward, resultVarName, cast<DagInit>(ruleDag->getArg(1)),
               argName + "_" + std::to_string(1), os, argName, actArg, pattern,
               runtimeChecked, vars);
      os << "        }\n";
    }
    os << "        }\n";
    return;
  }

  if (Def->getName() == "AfterPrimal" || Def->isSubClassOf("AfterPrimal")) {
    assert(forward && "only implemented for forward mode");
    os << "        {\n";
    // An outlined root already calls the helper after the primal. Keep its
    // body in the helper instead of moving it back into the caller.
    if (!pattern.getRecord()->getValueAsBit("outline") ||
        ruleDag != pattern.getDuals()) {
      os << "      // AfterPrimal\n";
      os << "      IRBuilder<>::InsertPointGuard guard(Builder2);\n";
      os << "      Builder2.SetInsertPoint(afterPrimal);\n";
    }
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++)
      emit_dag(forward,
               i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
               cast<DagInit>(ruleDag->getArg(i)),
               argName + "_" + std::to_string(i), os, argName, actArg, pattern,
               runtimeChecked, vars);
    os << "        }\n";
    return;
  }

  if (Def->isSubClassOf("GuardedSeq")) {
    assert(forward && "only implemented for forward mode");
    os << "        {\n";
    os << "      // GuardedSeq\n";
    os << "      if (";
    const auto req = Def->getValueAsListOfStrings("req");
    for (size_t i = 0; i < req.size(); i++)
      os << (i ? " && " : "") << "d_" << req[i];
    os << ") {\n";
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++)
      emit_dag(forward,
               i == ruleDag->getNumArgs() - 1 ? resultVarName : llvm::Twine(),
               cast<DagInit>(ruleDag->getArg(i)),
               argName + "_" + std::to_string(i), os, argName, actArg, pattern,
               runtimeChecked, vars);
    os << "      }\n";
    os << "        }\n";
    return;
  }

  if (Def->isSubClassOf("FAdd")) {
    assert(forward);

    os << "        {\n";
    os << "      // FAdd\n";

    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      auto sub_Dag = cast<DagInit>(subArg);
      os << "      Value *sub_" << i << " = nullptr;\n";
      emit_dag(forward, llvm::Twine("sub_") + std::to_string(i), sub_Dag,
               argName + "_" + std::to_string(i), os, argName, actArg, pattern,
               /*runtimeChecked*/ false, vars);
      os << "       if(sub_" << i << " && " << resultVarName << ") "
         << resultVarName << " = Builder2.CreateFAdd(" << resultVarName
         << ", sub_" << i << ");\n";
      os << "       else if(sub_" << i << ") " << resultVarName << " = sub_"
         << i << ";\n";
    }
    os << "         if (!" << resultVarName << ") " << resultVarName
       << " = ConstantFP::get(fpType, 0.0);\n";
    os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("BFDiv") || Def->getName() == "BFDiv" ||
      Def->getName() == "BFDivOrZero") {
    assert(forward);
    bool ZeroOnZeroDivisor = Def->getName() == "BFDivOrZero";
    os << "        {\n";
    os << "      // BFDiv\n";
    auto subNum = ruleDag->getArg(0);
    auto sub_Num = cast<DagInit>(subNum);
    os << "      Value *subnum = nullptr;\n";
    os << "      Value *subdenom = nullptr;\n";
    emit_dag(forward, "subnum", sub_Num, argName + "_" + std::to_string(0), os,
             argName, actArg, pattern, runtimeChecked, vars);
    os << "       if(subnum) {\n";
    os << "        SmallVector<Value*, 1> subdenomar;";
    os << "        for (auto item : ";

    rev_call_arg(forward, ruleDag, pattern, 1, os, vars);
    os << ") subdenomar.push_back(item);\n";
    os << "           assert(subdenomar.size() == 1);\n";
    os << "           subdenom = subdenomar[0];\n";
    os << "           subdenom = load_if_ref(Builder2, fpType, subdenom, "
          "byRefFloat);\n";
    os << "           assert(subnum);\n";
    os << "           assert(subdenom);\n";
    os << resultVarName << " = Builder2.CreateFDiv(subnum, subdenom);\n";
    if (ZeroOnZeroDivisor)
      os << resultVarName << " = CreateSelect(Builder2, "
         << "Builder2.CreateFCmpOEQ(subdenom, ConstantFP::get(fpType, 0.0)), "
         << "ConstantFP::get(fpType, 0.0), " << resultVarName << ");\n";
    os << "         } else " << resultVarName
       << " = ConstantFP::get(fpType, 0.0);\n";
    os << "        }\n";
    return;
  }
  if (Def->isSubClassOf("BIntrinsic")) {
    auto op = Def->getValueAsString("s");
    assert(forward);
    os << "        {\n";
    os << "      // BIntrinsic " << op << "\n";

    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      auto sub_Dag = cast<DagInit>(subArg);
      os << "      Value *sub_" << i << " = nullptr;\n";
      emit_dag(forward, llvm::Twine("sub_") + std::to_string(i), sub_Dag,
               argName + "_" + std::to_string(i), os, argName, actArg, pattern,
               runtimeChecked, vars);
    }
    os << "      Value* args[] = {";
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      if (i != 0)
        os << ", ";
      os << "sub_" << i;
    }
    os << "};\n";
    os << "   Type* types[] = {";
    const auto types = Def->getValueAsListOfInts("types");
    bool seentype = false;
    for (auto idx : types) {
      if (seentype)
        os << ", ";
      seentype = true;
      os << "sub_" << idx << "->getType()";
    }
    os << "};\n";
    os << "    " << resultVarName
       << " = Builder2.CreateIntrinsic(Intrinsic::" << op
       << ", types, args);\n";
    os << "  }";
    return;
  }
  if (Def->isSubClassOf("For") || Def->getName() == "For") {
    assert(!forward);
    const auto idx = Def->getValueAsString("idx");

    os << "        {\n";
    os << "      // For\n";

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
    emit_dag(forward, "for_res", cast<DagInit>(ruleDag->getArg(1)),
             argName + "_" + std::to_string(0), os, argName, actArg, pattern,
             /*runtimeChecked*/ false, vars);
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

    os << "        }\n";
    return;
  }

  llvm::errs() << "Unhandled handle: " << *Def;
  PrintFatalError(pattern.getLoc(), "Unknown Def (2)");
}

// Outline control-flow-heavy declarative rules without splitting mapped primal
// blocks. Each lane passes only its own shadows; discrete caches stay shared.
void emit_outline_begin(const TGPattern &pattern, raw_ostream &os,
                        bool forward) {
  os << "{ SmallVector<Value *, 16> ruleArgs;\n";
  const auto names = pattern.getArgNames();
  const auto types = pattern.getArgTypeMap();
  SmallVector<size_t, 16> captured;
  for (size_t I = pattern.isBLASLevel2or3() ? 1 : 0; I < names.size(); ++I) {
    if (types.lookup(I) == ArgType::info ||
        (!forward && pattern.getArgUsers().lookup(I).empty()))
      continue;
    captured.push_back(I);
  }
  for (auto I : captured)
    os << "ruleArgs.push_back(arg_" << names[I] << ");\n";
  StringSet<> inputs;
  if (!forward)
    for (auto rule : pattern.getRules())
      for (auto &input : get_input_mat(rule.getRuleDag()))
        inputs.insert(input.getKey());
  for (auto &input : inputs)
    os << "bool hasInput_" << input.getKey() << " = input_" << input.getKey()
       << " != nullptr; if (hasInput_" << input.getKey()
       << ") ruleArgs.push_back(input_" << input.getKey() << ");\n";
  for (auto I : pattern.getActiveArgs())
    os << "if (active_" << names[I] << ") ruleArgs.push_back(d_" << names[I]
       << ");\n";
  os << "SmallVector<Type *, 16> ruleTypes; for (auto V : ruleArgs) "
        "ruleTypes.push_back(V->getType());\n"
        "auto ruleFunction = "
        "Function::Create(FunctionType::get(Builder2.getVoidTy(), ruleTypes, "
        "false), "
        "GlobalValue::InternalLinkage, \"__enzyme_blas_rule_"
     << pattern.getName() << (forward ? "_forward" : "_reverse")
     << "\", gutils->oldFunc->getParent());\n"
        "{ auto entry = BasicBlock::Create(call.getContext(), \"allocs\", "
        "ruleFunction);\n"
        "auto body = BasicBlock::Create(call.getContext(), \"body\", "
        "ruleFunction);\n"
        "BranchInst::Create(body, entry);\n"
        "IRBuilder<> allocationBuilder(entry->getTerminator());\n"
        "IRBuilder<> Builder2(body); Builder2.CreateRetVoid(); "
        "Builder2.SetInsertPoint(body->getTerminator());\n"
        "unsigned ruleIndex = 0;\n";
  for (auto I : captured) {
    os << "Value *arg_" << names[I]
       << " = ruleFunction->getArg(ruleIndex++);\n";
    if (types.lookup(I) == ArgType::trans)
      os << "Value *arg_transposed_" << names[I] << " = nullptr;\n";
  }
  for (auto &input : inputs)
    os << "Value *input_" << input.getKey() << " = hasInput_" << input.getKey()
       << " ? ruleFunction->getArg(ruleIndex++) : nullptr;\n";
  for (auto I : pattern.getActiveArgs())
    os << "Value *d_" << names[I] << " = active_" << names[I]
       << " ? ruleFunction->getArg(ruleIndex++) : nullptr;\n";
  if (forward)
    os << "Value *const_one = to_blas_callconv(Builder2, "
          "ConstantInt::get(intType, 1), byRef, cublas, julia_decl_type, "
          "allocationBuilder, \"int.one\");\n";
}

void emit_outline_end(raw_ostream &os) {
  os << "} Builder2.CreateCall(ruleFunction, ruleArgs); }\n";
}

static bool containsDef(const DagInit *dag, StringRef name) {
  auto *Def = cast<DefInit>(dag->getOperator())->getDef();
  if (Def->getName() == name || Def->isSubClassOf(name))
    return true;
  for (size_t i = 0; i < dag->getNumArgs(); i++)
    if (auto *sub = dyn_cast<DagInit>(dag->getArg(i)))
      if (containsDef(sub, name))
        return true;
  return false;
}

void emit_fwd_rewrite_rules(const TGPattern &pattern, raw_ostream &os) {
  os << "  /* fwd-rewrite */                                 \n"
     << "  if (Mode == DerivativeMode::ForwardMode ||        \n"
     << "      Mode == DerivativeMode::ForwardModeSplit) {   \n"
     << "                                                    \n"
     << "    auto callval = call.getCalledOperand();       \n\n";

  // just make this const one available now to have less variable name repition
  os << "Value * const_one = to_blas_callconv(Builder2, "
        "ConstantInt::get(intType, 1), "
     << "byRef, cublas, julia_decl_type, allocationBuilder, \"int.one\");\n";

  const auto nameVec = pattern.getArgNames();
  const auto inputTypes = pattern.getArgTypeMap();
  const auto activeArgs = pattern.getActiveArgs();
  for (auto inputType : inputTypes) {
    auto ty = inputType.second;
    if (isVecLikeArg(ty) && ty != ArgType::ivec) {
      const auto name = nameVec[inputType.first];
      os << "    Value *d_" << name << " = active_" << name << "\n"
         << "     ? gutils->invertPointerM(orig_" << name << ", Builder2)\n"
         << "     : nullptr;\n";
    }
    if (ty == ArgType::fp) {
      const auto name = nameVec[inputType.first];
      os << "    Value *d_" << name
         << " = Constant::getNullValue(gutils->getShadowType(fpType));\n";
      os << "    if (Mode == DerivativeMode::ForwardMode || Mode == "
            "DerivativeMode::ForwardModeSplit) {\n";
      os << "      d_" << name << " = active_" << name << "\n"
         << "     ? gutils->invertPointerM(orig_" << name << ", Builder2)\n"
         << "     : nullptr;\n";
      os << "    }\n";
    }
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

  os << "    Value *dres = applyChainRule(\n"
     << "        call.getType(), Builder2,\n"
     << "        [&](";
  bool first = true;
  for (auto activeArg : activeArgs) {
    auto name = nameVec[activeArg];
    os << ((first) ? "" : ", ") << "Value *d_" << name;
    first = false;
  }
  os << "  ) {\n"
     << "      Value *dres = nullptr;\n";

  StringMap<Twine> vars;
  if (pattern.getRecord()->getValueAsBit("outline"))
    emit_outline_begin(pattern, os, true);
  emit_dag(/*forward*/ true, "dres", duals, "args", os, "",
           /*actArg*/ -1, pattern, /*runtimeChecked*/ false, vars);
  if (pattern.getRecord()->getValueAsBit("outline"))
    emit_outline_end(os);

  os << "      if (!dres && !call.getType()->isVoidTy()) dres = "
        "Constant::getNullValue(call.getType());\n";
  os << "      return dres;\n"
     << "    },\n"
     << "    ";

  first = true;
  for (auto activeArg : activeArgs) {
    os << ((first) ? "" : ", ") << "d_" + nameVec[activeArg];
    first = false;
  }
  os << ");\n";
  os << "    if (!gutils->isConstantValue(&call))\n";
  os << "      setDiffe(&call, dres, Builder2);\n";
  os << "  }\n";
}

void emit_deriv_rule(const StringMap<TGPattern> &patternMap, Rule &rule,
                     StringSet<> &handled, raw_ostream &os) {}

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

  os << "    if (blas.floatType == \"c\" || blas.floatType == \"C\" || "
        "blas.floatType == \"z\" || blas.floatType == \"Z\") {\n"
     << "      std::string s;\n"
     << "      llvm::raw_string_ostream ss(s);\n"
     << "      ss << \"" << pattern.getName() << "\" << \"\\n\";\n"
     << "      ss << \"Complex inputs not yet supported in reverse mode for "
        "BLAS calls\" << "
        "\"\\n\";\n"
     << "      EmitNoDerivativeError(ss.str(), call, gutils, Builder2);\n"
     << "    }\n";

  os << "    Value *alloc = nullptr;\n"
     << "    if (byRef && !cublas) {\n"
     << "      alloc = allocationBuilder.CreateAlloca(fpType, nullptr, "
        "\"ret\");\n"
     << "    }\n\n";

  if (hasDiffeRetVal) {
    os << "    Value *dif = cublasv2 ? "
          "gutils->invertPointerM(call.getArgOperand("
       << typeMap.size() << " + offset), Builder2) : diffe(&call, Builder2);\n";
  }

  // We only emit one derivcall per blass call type.
  // This verifies that we don't end up with multiple declarations.
  StringSet<> handled{};
  for (auto rule : rules) {
    emit_deriv_rule(patternMap, rule, handled, os);
  }

  for (size_t i = 0; i < nameVec.size(); i++) {
    const auto name = nameVec[i];
    const auto ty = typeMap.lookup(i);
    if (isVecLikeArg(ty) && ty != ArgType::ivec) {
      os << "    Value *d_" << name << " = active_" << name << "\n"
         << "     ? lookup(gutils->invertPointerM(orig_" << name
         << ", Builder2), Builder2)\n"
         << "     : nullptr;\n";
    } else if (ty == ArgType::fp) {
      os << "    Value *d_" << name << " = UndefValue::get(fpType);\n";
    }
  }

  // We need to lookup all args which we haven't cached or overwritten and which
  // are required.
  for (size_t i = 0; i < nameVec.size(); i++) {
    const auto name = nameVec[i];
    const auto ty = typeMap.lookup(i);
    // those do have special handling
    if (ty != ArgType::cblas_layout) {
      os << "    if (!cache_" << name << " && need_" << name << ")\n"
         << "      arg_" << name << " = lookup(arg_" << name
         << ", Builder2);\n";
    }
  }

  os << "  if(gutils->runtimeActivity && cacheMode) {\n";
  for (size_t i = 0; i < activeArgs.size(); i++) {
    auto name = nameVec[activeArgs[i]];

    // floats are passed by calue, except of the Fortran Abi (byRef)
    auto ty = typeMap.lookup(activeArgs[i]);
    os << "    if (";
    if (ty == ArgType::fp)
      os << "byRef && ";
    os << "active_" << name << ") {\n"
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
    if (ty == ArgType::fp)
      continue;
    os << ((first) ? "" : ", ") << "Value *"
       << "d_" + name;
    first = false;
  }

  if (hasDiffeRetVal) {
    os << ((first) ? "" : ", ") << "Value *dif) {\n"
       << "        if (byRef && !cublasv2) {\n"
       << "          Builder2.CreateStore(dif, alloc);\n"
       << "          dif = alloc;\n"
       << "        }\n";
  } else {
    os << ") {\n";
  }

  if (pattern.getRecord()->getValueAsBit("outline"))
    emit_outline_begin(pattern, os, false);
  // just make this const one available now to have less variable name repition
  os << "Value * const_one = to_blas_callconv(Builder2, "
        "ConstantInt::get(intType, 1), "
     << "byRef, cublas, julia_decl_type, allocationBuilder, \"int.one\");\n";

  os << "      auto bb_name = Builder2.GetInsertBlock()->getName();\n";
  for (size_t iteri = 0; iteri < activeArgs.size(); iteri++) {
    // trtrs do in reversed arg order.
    size_t i = (pattern.getName() != "trtrs") ? iteri
                                              : (activeArgs.size() - 1 - iteri);
    StringRef extraCond;
    auto rule = rules[i];
    const size_t actArg = activeArgs[i];
    const auto ruleDag = rule.getRuleDag();
    const auto name = nameVec[actArg];
    const auto nameMap = rule.getArgNameMap();
    const auto ty = typeMap.lookup(actArg);
    const auto opName = ruleDag->getOperator()->getAsString();

    if (pattern.getName() == "lacpy") {
      if (name == "B") {
        extraCond = "!active_A";
      }
    }

    emit_if_rule_condition(pattern, ruleDag, name, "      ", os, extraCond);
    os << "        Value *toadd = nullptr;\n";
    StringMap<Twine> vars;
    emit_dag(/*forward*/ false, "toadd", ruleDag, "args1", os, name, actArg,
             pattern, /*runtimeChecked*/ false, vars);
    if (ty == ArgType::fp) {
      os << "        if (toadd) {\n";
      os << "          IRBuilder <>Builder3(&call);\n";
      os << "          Builder3.setFastMathFlags(getFast());\n";
      os << "          if (auto I = dyn_cast<Instruction>(toadd)) "
            "Builder3.SetInsertPoint(I->getNextNode() ? I->getNextNode() : "
            "I);\n";
      os << "          if (byRefFloat) {\n"
         << "            ((DiffeGradientUtils *)gutils)"
         << "->addToInvertedPtrDiffe(&call, nullptr, fpType, 0, "
         << "(called->getParent()->getDataLayout().getTypeSizeInBits(fpType)/"
            "8), orig_"
         << name
         << ", toadd, (isa<Instruction>(toadd) && "
            "cast<Instruction>(toadd)->getNextNode()) ? Builder3 : Builder2);\n"
         << "          } else {\n"
         << "            addToDiffe(orig_" << name
         << ", toadd, (isa<Instruction>(toadd) && "
            "cast<Instruction>(toadd)->getNextNode()) ? Builder3 : Builder2, "
            "type_"
         << name << ");\n"
         << "          }\n"
         << "        }\n";
    }
    os << "      }\n";
  }
  if (pattern.getRecord()->getValueAsBit("outline"))
    emit_outline_end(os);
  if (hasDiffeRetVal) {
    os << "    if (cublasv2) {\n";
    os << "      auto mod = gutils->oldFunc->getParent();\n";
    os << "      auto DL = mod->getDataLayout();\n";
    os << "      Value* inps[] = { gutils->lookupM(dif, Builder2), "
          "Constant::getNullValue(Type::getInt32Ty(dif->getContext())), "
          "ConstantInt::get(Type::getInt64Ty(dif->getContext()), "
          "DL.getTypeSizeInBits(fpType) / 8) };\n";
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
    if (ty == ArgType::fp)
      continue;
    os << ((first) ? "" : ", ") << "d_" + name;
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

  os << "  }\n";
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
    if (pattern->getValueAsBit("outline")) {
      if (has_active_return(parsedPattern.getName()) ||
          !pattern->getValueAsBit("staticActivityOnly") ||
          !pattern->getValueAsInt("fortranArguments"))
        PrintFatalError(
            parsedPattern.getLoc(),
            "outlined BLAS rules require a static-activity void Fortran ABI");
      for (auto I : parsedPattern.getActiveArgs())
        if (parsedPattern.getArgTypeMap().lookup(I) == ArgType::fp)
          PrintFatalError(parsedPattern.getLoc(),
                          "outlined scalar-result rules are not supported");
    }
    newBlasPatterns.push_back(TGPattern(pattern));
    auto newEntry = std::pair<std::string, TGPattern>(parsedPattern.getName(),
                                                      parsedPattern);
    patternMap.insert(newEntry);
  }

  // Make sure that we only call blass function b for calculating the derivative
  // of a iff we have defined b and pass the right amount of parameters.
  // TODO: type check params, as far as possible
  checkBlasCalls(RK, blasPatterns);
  // //checkBlasCalls2(newBlasPatterns);
  emit_handleBLAS(newBlasPatterns, os);
  // // emitEnumMatcher(blas_modes, os);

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

  os << R"cpp(
// Reusable guards and masked matrix updates for declarative solve rules.
llvm::Value *blasSolveValid(llvm::IRBuilder<> &B, llvm::IntegerType *CT, llvm::IntegerType *IT,
                      llvm::Value *Trans, llvm::Value *N, llvm::Value *R, llvm::Value *LDA,
                      llvm::Value *LDB, bool ByRef) {
  using namespace llvm;
  Trans = load_if_ref(B, CT, Trans, ByRef);
  N = load_if_ref(B, IT, N, ByRef);
  R = load_if_ref(B, IT, R, ByRef);
  LDA = load_if_ref(B, IT, LDA, ByRef);
  LDB = load_if_ref(B, IT, LDB, ByRef);
  Value *Mode = B.getFalse();
  for (char C : {'N', 'n', 'T', 't', 'C', 'c'})
    Mode = B.CreateOr(Mode, B.CreateICmpEQ(Trans, ConstantInt::get(CT, C)));
  auto Positive = B.CreateAnd(B.CreateICmpSGT(N, ConstantInt::get(IT, 0)),
                              B.CreateICmpSGT(R, ConstantInt::get(IT, 0)));
  return B.CreateAnd(Mode, B.CreateAnd(Positive,
      B.CreateAnd(B.CreateICmpSGE(LDA, N), B.CreateICmpSGE(LDB, N))));
}

llvm::Function *blasMatrixUpdate(llvm::Module &M, llvm::Type *FP, llvm::IntegerType *IT,
                           unsigned Region, bool Add) {
  using namespace llvm;
  auto Name = "__enzyme_blas_matrix_update_" + std::to_string(Region) +
              (Add ? "_add_" : "_copy_") + (FP->isDoubleTy() ? "d" : "s") +
              std::to_string(IT->getBitWidth());
  if (auto F = M.getFunction(Name)) return F;
  auto FT = FunctionType::get(Type::getVoidTy(M.getContext()),
      {Type::getInt1Ty(M.getContext()), IT, IT, FP, getUnqual(FP), IT,
       getUnqual(FP), IT}, false);
  auto F = Function::Create(FT, GlobalValue::InternalLinkage, Name, M);
  auto Entry = BasicBlock::Create(M.getContext(), "entry", F);
  auto Col = BasicBlock::Create(M.getContext(), "col", F);
  auto Row = BasicBlock::Create(M.getContext(), "row", F);
  auto NextCol = BasicBlock::Create(M.getContext(), "nextcol", F);
  auto End = BasicBlock::Create(M.getContext(), "end", F);
  IRBuilder<> B(Entry);
  auto Index = M.getDataLayout().getIntPtrType(M.getContext());
  auto Rows = B.CreateZExtOrTrunc(F->getArg(1), Index);
  auto Cols = B.CreateZExtOrTrunc(F->getArg(2), Index);
  auto SrcLD = B.CreateZExtOrTrunc(F->getArg(5), Index);
  auto DstLD = B.CreateZExtOrTrunc(F->getArg(7), Index);
  auto Zero = ConstantInt::get(Index, 0);
  auto One = ConstantInt::get(Index, 1);
  B.CreateCondBr(B.CreateAnd(B.CreateICmpSGT(F->getArg(1), ConstantInt::get(IT, 0)),
                            B.CreateICmpSGT(F->getArg(2), ConstantInt::get(IT, 0))), Col, End);
  B.SetInsertPoint(Col);
  auto J = B.CreatePHI(Index, 2, "j");
  J->addIncoming(Zero, Entry);
  B.CreateBr(Row);
  B.SetInsertPoint(Row);
  auto I = B.CreatePHI(Index, 2, "i");
  I->addIncoming(Zero, Col);
  auto Offset = [&](Value *LD) {
    return B.CreateSelect(F->getArg(0), B.CreateAdd(I, B.CreateMul(J, LD)),
                          B.CreateAdd(J, B.CreateMul(I, LD)));
  };
  auto Src = B.CreateInBoundsGEP(FP, F->getArg(4), Offset(SrcLD));
  auto Dst = B.CreateInBoundsGEP(FP, F->getArg(6), Offset(DstLD));
  Value *Selected = Region == 0 ? (Value *)B.getTrue() :
      Region == 1 ? B.CreateICmpULE(I, J) : B.CreateICmpUGT(I, J);
  auto Delta = B.CreateFMul(F->getArg(3), B.CreateLoad(FP, Src));
  Value *Old = Add ? (Value *)B.CreateLoad(FP, Dst) : ConstantFP::get(FP, 0);
  B.CreateStore(B.CreateSelect(Selected, Add ? B.CreateFAdd(Old, Delta) : Delta, Old), Dst);
  auto INext = B.CreateAdd(I, One);
  I->addIncoming(INext, Row);
  B.CreateCondBr(B.CreateICmpULT(INext, Rows), Row, NextCol);
  B.SetInsertPoint(NextCol);
  auto JNext = B.CreateAdd(J, One);
  J->addIncoming(JNext, NextCol);
  B.CreateCondBr(B.CreateICmpULT(JNext, Cols), Col, End);
  B.SetInsertPoint(End);
  B.CreateRetVoid();
  return F;
}

llvm::Function *blasCacheCopy(llvm::Module &M, llvm::Type *Elem, llvm::IntegerType *IT) {
  using namespace llvm;
  auto Name = "__enzyme_blas_cache_copy_" +
      (Elem->isIntegerTy() ? std::string("i") + std::to_string(Elem->getIntegerBitWidth()) :
       Elem->isDoubleTy() ? std::string("d") : std::string("s")) +
      "_" + std::to_string(IT->getBitWidth());
  if (auto F = M.getFunction(Name)) return F;
  auto PT = getUnqual(Elem);
  auto F = Function::Create(FunctionType::get(PT,
      {Type::getInt1Ty(M.getContext()), PT, IT, IT, IT}, false),
      GlobalValue::InternalLinkage, Name, M);
  auto Entry = BasicBlock::Create(M.getContext(), "entry", F);
  auto Work = BasicBlock::Create(M.getContext(), "work", F);
  auto Empty = BasicBlock::Create(M.getContext(), "empty", F);
  auto Col = BasicBlock::Create(M.getContext(), "col", F);
  auto Row = BasicBlock::Create(M.getContext(), "row", F);
  auto NextCol = BasicBlock::Create(M.getContext(), "nextcol", F);
  auto End = BasicBlock::Create(M.getContext(), "end", F);
  IRBuilder<> B(Entry);
  auto Positive = B.CreateAnd(B.CreateICmpSGT(F->getArg(2), ConstantInt::get(IT, 0)),
                              B.CreateICmpSGT(F->getArg(3), ConstantInt::get(IT, 0)));
  B.CreateCondBr(B.CreateAnd(F->getArg(0), Positive), Work, Empty);
  B.SetInsertPoint(Empty);
  B.CreateRet(ConstantPointerNull::get(PT));
  B.SetInsertPoint(Work);
  auto Index = M.getDataLayout().getIntPtrType(M.getContext());
  auto Rows = B.CreateZExtOrTrunc(F->getArg(2), Index);
  auto Cols = B.CreateZExtOrTrunc(F->getArg(3), Index);
  auto LD = B.CreateZExtOrTrunc(F->getArg(4), Index);
  auto Out = CreateAllocation(B, Elem, B.CreateMul(Rows, Cols), "blas.cache");
  auto Zero = ConstantInt::get(Index, 0);
  auto One = ConstantInt::get(Index, 1);
  B.CreateBr(Col);
  B.SetInsertPoint(Col);
  auto J = B.CreatePHI(Index, 2); J->addIncoming(Zero, Work);
  B.CreateBr(Row);
  B.SetInsertPoint(Row);
  auto I = B.CreatePHI(Index, 2); I->addIncoming(Zero, Col);
  auto Src = B.CreateInBoundsGEP(Elem, F->getArg(1), B.CreateAdd(I, B.CreateMul(J, LD)));
  auto Dst = B.CreateInBoundsGEP(Elem, Out, B.CreateAdd(I, B.CreateMul(J, Rows)));
  B.CreateStore(B.CreateLoad(Elem, Src), Dst);
  auto INext = B.CreateAdd(I, One); I->addIncoming(INext, Row);
  B.CreateCondBr(B.CreateICmpULT(INext, Rows), Row, NextCol);
  B.SetInsertPoint(NextCol);
  auto JNext = B.CreateAdd(J, One); J->addIncoming(JNext, NextCol);
  B.CreateCondBr(B.CreateICmpULT(JNext, Cols), Col, End);
  B.SetInsertPoint(End); B.CreateRet(Out);
  return F;
}
)cpp";

  for (auto &&newPattern : newBlasPatterns) {
    if (!hasActiveRevRule(newPattern) && !hasActiveFwdRule(newPattern))
      continue;

    emit_beginning(newPattern, os);
    emit_helper(newPattern, os);
    emit_scalar_types(newPattern, os);

    os << "Value *blasCacheValid = BuilderZ.getTrue();\n";
    const auto guard =
        newPattern.getRecord()->getValueAsListOfStrings("solveGuard");
    if (!guard.empty()) {
      os << "if (Mode == DerivativeMode::ReverseModeCombined || Mode == "
            "DerivativeMode::ReverseModePrimal)\n"
            "blasCacheValid = blasSolveValid(BuilderZ, charType, intType";
      for (auto arg : guard)
        os << ", arg_" << arg;
      os << ", byRef);\n";
    }
    emit_caching(newPattern, os);
    emit_extract_calls(newPattern, os);

    emit_fwd_rewrite_rules(newPattern, os);
    emit_rev_rewrite_rules(patternMap, newPattern, os);

    //// writeEnums(pattern, blas_modes, os);
    emit_free_and_ending(newPattern, os);
  }
}
