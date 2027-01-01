#ifndef ENZYME_TBLGEN_BLAS_DIFF_USE_UPDATER_H
#define ENZYME_TBLGEN_BLAS_DIFF_USE_UPDATER_H

#include "blas-tblgen.h"
#include "caching.h"
#include "datastructures.h"
#include "enzyme-tblgen.h"
#include "llvm/Support/raw_ostream.h"

inline void emit_BLASDiffUse(TGPattern &pattern, llvm::raw_ostream &os) {
  auto typeMap = pattern.getArgTypeMap();
  auto argUsers = pattern.getArgUsers();
  bool lv23 = pattern.isBLASLevel2or3();
  auto nameVec = pattern.getArgNames();
  auto actArgs = pattern.getActiveArgs();

  auto name = pattern.getName();
  if (!hasActiveRevRule(pattern))
    return;

  os << "if (blas.function == \"" << name << "\") {\n";

  os << "  const bool byRef = blas.prefix == \"\" || blas.prefix == "
        "\"cublas_\";\n";
  os << "const bool byRefFloat = blas.byRefFloat();\n";
  os << "(void)byRefFloat;\n";
  os << "  const bool byRefRealFloat = byRef || blas.prefix == \"cublas\";\n";
  os << "  (void)byRefRealFloat;\n";
  if (lv23)
    os << "  const bool cblas = blas.prefix == \"cblas_\";\n";
  os << "  const bool cublas = blas.prefix == \"cublas_\" || blas.prefix == "
        "\"cublas\";\n";
  if (has_active_return(name)) {
    os << "  if (byRef && !cublas && CI->getType()->isVoidTy())\n"
       << "    return false;\n";
  }
  os << "  const bool cublasv2 = blas.cublasv2();\n";
  os << "  (void)cublasv2;\n";
  // The derivative code of forward mode and that of reverse mode use different
  // shadows.
  os << "  const bool fwdShadow = shadow && (mode == "
        "DerivativeMode::ForwardMode || mode == "
        "DerivativeMode::ForwardModeSplit);\n";
  os << "  const bool revShadow = shadow && !fwdShadow;\n";
  os << "  (void)fwdShadow;\n";
  os << "  (void)revShadow;\n";
  // lv 2 or 3 functions have an extra arg under the cblas_ abi
  os << "  const int offset = (";
  if (lv23) {
    os << "(cblas || cublas)";
  } else {
    os << "cublas";
  }
  os << " ? 1 : 0);\n";

  os << " if (cublas && !shadow && val == CI->getArgOperand(0)) return true;\n";

  if (lv23) {
    auto layout_users = argUsers.lookup(0);
    os << "  if (!byRef && val == CI->getArgOperand(0)) {\n";
    for (auto user : layout_users) {
      os << "    if (!gutils->isConstantValue(CI->getOperand(" << user
         << "))) return true;\n";
    }
    os << "  }\n";
  }

  // initialize arg_ arguments
  for (size_t argPos = (lv23 ? 1 : 0); argPos < typeMap.size(); argPos++) {
    assert(argPos < nameVec.size());
    auto name = nameVec[argPos];
    size_t i = (lv23 ? argPos - 1 : argPos);
    os << "  auto pos_" << name << " = " << i << " + offset "
       << ";\n";
    os << "  auto arg_" << name << " = CI->getArgOperand(pos_" << name
       << ");\n";
    os << "  const bool overwritten_" << name;

    // if (pattern.getMutableArgs().count(argPos))
    //  os << " = (cacheMode ? true : false);\n\n";
    // else
    os << " = (cacheMode ? (overwritten_args_ptr ? "
          "(*overwritten_args_ptr)[pos_"
       << name << "] : true ) : false);\n\n";
  }

  // initialize active_ arguments
  for (auto arg : actArgs) {
    auto name = nameVec[arg];
    os << "  bool active_" << name << " = !gutils->isConstantValue(arg_" << name
       << ");\n";
    os << "  if (!shadow && gutils->runtimeActivity && active_" << name
       << ") return true;\n";
  }

  emit_need_cache_info(pattern, os);

  for (size_t argPos = (lv23 ? 1 : 0); argPos < typeMap.size(); argPos++) {
    auto argname = nameVec[argPos];
    os << "  {\n";

    os << "  SmallVector<ValueType, 1> valTys = {"
       << ValueType_helper(pattern, argPos, nullptr) << "}\n;";
    if (lv23) {
      // add extra cblas_arg for the !byRef case
      os << " valTys.insert(valTys.begin(), ValueType::Primal);\n";
    }

    os << "  if (val == arg_" << argname
       << " || gutils->usedInRooting(CI, valTys, val, shadow)) {\n";

    // In forward mode the shadow is needed by the calls that use it, whether
    // the argument is passed by reference or not.
    const std::string fwdCond =
        shadowUseCond(pattern, argname, /*forward*/ true);
    if (fwdCond != "false")
      os << "    if (fwdShadow && " << fwdCond << ") return true;\n";

    // We need the shadow of the value we're updating
    if (typeMap[argPos] == ArgType::fp) {
      os << "    if (revShadow && byRefFloat && active_" << argname
         << ") return true;\n";
    } else if (typeMap[argPos] == ArgType::real_fp) {
      os << "    if (revShadow && byRefRealFloat && active_" << argname
         << ") return true;\n";
    } else if (typeMap[argPos] == ArgType::vincData ||
               typeMap[argPos] == ArgType::mldData ||
               typeMap[argPos] == ArgType::ap ||
               typeMap[argPos] == ArgType::fp_out) {
      if (std::count(actArgs.begin(), actArgs.end(), argPos)) {
        os << "    if (revShadow && gutils->runtimeActivity && active_"
           << argname << ") return true;\n";
      }
      const std::string revCond =
          shadowUseCond(pattern, argname, /*forward*/ false);
      if (revCond != "false")
        os << "    if (revShadow && " << revCond << ") return true;\n";
    }

    os << "    if (!shadow && need_" << argname
       << " && ((cacheMode && overwritten_args_ptr && (mode == "
          "DerivativeMode::ReverseModeGradient)) ? !cache_"
       << argname << " : true ))\n"
       << "      return true;\n";
    os << "  }\n";
    os << "  }\n";
  }

  // If any of the rule uses DiffeRet, the primary function has a ret val
  // and we should emit the code for handling it.
  bool hasDiffeRetVal = false;
  for (auto derivOp : pattern.getRules()) {
    hasDiffeRetVal |= hasDiffeRet(derivOp.getRuleDag());
  }

  if (hasDiffeRetVal) {
    size_t ptrRetArg = typeMap.size();
    auto retarg =
        "CI->getArgOperand(" + std::to_string(ptrRetArg) + " + offset)";
    os << "  if (cublasv2) {\n";
    os << "    if (!gutils->isConstantValue(" << retarg << "))\n";
    os << "      if ((shadow || gutils->runtimeActivity) && val == " << retarg
       << ") return true;\n";
    os << "    if (mode != DerivativeMode::ReverseModeGradient && !shadow && "
          "val == "
       << retarg << ") return true;\n";
    os << "  }\n";
  }

  os << "  return false;\n";
  os << "}\n";
}

// Whether the value the call CI returns is needed by its own reverse rules:
// those that read it through PrimalRet, if their argument is active.
inline void emit_BLASRetDiffUse(const TGPattern &pattern,
                                llvm::raw_ostream &os) {
  const bool lv23 = pattern.isBLASLevel2or3();
  const auto rules = pattern.getRules();
  const auto actArgs = pattern.getActiveArgs();
  bool used = false;
  for (size_t i = 0; i < rules.size(); i++) {
    if (!containsDef(rules[i].getRuleDag(), "PrimalRet"))
      continue;
    if (!used) {
      used = true;
      os << "if (blas.function == \"" << pattern.getName() << "\") {\n"
         << "  if (CI->getType() != blas.fpType(CI->getContext(), "
         << (has_real_return(pattern.getName()) ? "true" : "false") << "))\n"
         << "    return false;\n"
         << "  const bool cublas = blas.prefix == \"cublas_\" || blas.prefix "
            "== \"cublas\";\n"
         << "  const int offset = "
         << (lv23 ? "blas.prefix == \"cblas_\" || cublas" : "cublas") << ";\n";
    }
    os << "  if (!gutils->isConstantValue(CI->getArgOperand("
       << (actArgs[i] - (lv23 ? 1 : 0)) << " + offset)))\n"
       << "    return true;\n";
  }
  if (used)
    os << "  return false;\n"
       << "}\n";
}

inline void emitBlasDiffUse(const RecordKeeper &RK, llvm::raw_ostream &os) {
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

  os << "#ifdef BLAS_RETURN_DIFF_USE\n";
  for (auto &&newPattern : newBlasPatterns)
    emit_BLASRetDiffUse(newPattern, os);
  os << "#else\n";

  os << "switch(user->getOpcode()) {\n";
  emitDiffUse(RK, os, InstDerivatives);
  os << "  default: break;\n";
  os << "}\n";
  os << "if (auto BO = dyn_cast<BinaryOperator>(user)) {\n";
  os << "  switch(BO->getOpcode()) {\n";
  emitDiffUse(RK, os, BinopDerivatives);
  os << "    default: break;\n";
  os << "  }\n";
  os << "}\n";
  os << "if (auto CI = dyn_cast<CallInst>(user)) {\n";
  os << "  switch(ID) {\n";
  os << "    default: break;\n";
  emitDiffUse(RK, os, IntrDerivatives);
  os << "  }\n";

  os << "  auto funcName = getFuncNameFromCall(CI);\n";

  emitDiffUse(RK, os, CallDerivatives);

  os << "    auto blasMetaData = extractBLAS(funcName);\n";
  os << "    if (blasMetaData)\n";
  os << "    {\n";
  os << "      auto Mode = gutils->mode;\n";
  os << "      const bool cacheMode = (Mode != DerivativeMode::ForwardMode);\n";
  os << "      const std::vector<bool> *overwritten_args_ptr = nullptr;\n";
  os << "      if (gutils->overwritten_args_map_ptr) {\n";
  os << "        auto found = \n";
  os << "          gutils->overwritten_args_map_ptr->find(const_cast<CallInst "
        "*>(CI));\n";
  os << "        assert(found != gutils->overwritten_args_map_ptr->end());\n";
  os << "        overwritten_args_ptr = &found->second.second;\n";
  os << "      }\n";
  os << "      BlasInfo blas = *blasMetaData;\n";
  for (auto &&newPattern : newBlasPatterns) {
    emit_BLASDiffUse(newPattern, os);
  }
  os << "    }\n";
  os << "}\n";
  os << "#endif\n";
}

#endif // ENZYME_TBLGEN_BLAS_DIFF_USE_UPDATER_H
