#include "caching.h"
// clang-format off
//

using namespace llvm;

// scalar (e.g xinc) is needed to be preserved if
// 1) it is potentially overwritten AND EITHER
//     a) x is active (for performing the shadow increment) or
//     b) we're not caching x and need xinc to compute the
//     derivative of a different variable
void emit_need_cache_info(const TGPattern &pattern, raw_ostream &os) {
  auto typeMap = pattern.getArgTypeMap();
  auto nameVec = pattern.getArgNames();
  const auto argUsers = pattern.getArgUsers();
  
  os 
<< "  // len, fp, etc. must be preserved if overwritten\n";
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    // how about layout?
    if (ty == ArgType::cblas_layout) {
      continue;
    }
    auto name = nameVec[i];
    const auto users = argUsers.lookup(i);

    if (users.size() == 0) {
os << "  bool need_" << name << " = false;\n";
    } else {
      os 
<< "  bool need_" << name
<< " = ";
      bool first = true;
      for (size_t user: users) {
        auto userName = nameVec[user];
        os << (first ? "" : " || ")
<< "active_" << userName;
        first = false;
      }
      os 
<< ";\n";
    }
  }
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    // how about layout?
    if (ty == ArgType::cblas_layout) {
      continue;
    }
    auto name = nameVec[i];
    os << "  bool cache_" << name << " = cacheMode";
    // scalars passed by value don't have to be cached
    if (ty == ArgType::fp_out)
      os << " && false";
    else if (ty == ArgType::fp)
      os << " && blas.hostRefFloat()";
    else if (!isVecLikeArg(ty))
      os << " && byRef";
    os << " && overwritten_" << name << " && need_" << name << ";\n";
  }
}

// TODO: maybe update to return set<StringRef>,
// for the case of multiple inputs
void get_input_mat(const DagInit *ruleDag, StringSet<> &inputs) {
    for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
      auto subArg = ruleDag->getArg(i);
      if (auto sub_Dag = dyn_cast<DagInit>(subArg))
          get_input_mat(sub_Dag, inputs);
      else if (auto def = dyn_cast<DefInit>(subArg)) {
          const auto Def = def->getDef();
        if (Def->isSubClassOf("input")) {
          inputs.insert(Def->getValueAsString("name"));
        }
      }
    }
}
StringSet<> get_input_mat(const DagInit *ruleDag) {
    StringSet<> inputs;
    get_input_mat(ruleDag, inputs);
    return inputs;
}

StringSet<> get_all_input_mats(const TGPattern &pattern) {
  StringSet<> inputs;
  for (const auto &rule : pattern.getRules())
    get_input_mat(rule.getRuleDag(), inputs);
  return inputs;
}

static void collect_shadow_args(const DagInit *ruleDag, StringSet<> &shadows) {
  auto *Def = cast<DefInit>(ruleDag->getOperator())->getDef();
  if (Def->getName() == "Shadow" || Def->isSubClassOf("Shadow")) {
    if (ruleDag->getNumArgs() == 1 && ruleDag->getArgName(0))
      shadows.insert(ruleDag->getArgName(0)->getAsUnquotedString());
    return;
  }
  for (size_t i = 0; i < ruleDag->getNumArgs(); i++) {
    if (auto *subDag = dyn_cast<DagInit>(ruleDag->getArg(i)))
      collect_shadow_args(subDag, shadows);
  }
}

void emit_input_caching(const TGPattern &pattern, raw_ostream &os) {
  // now we check for primal<X> usages, those must be cached,
  // if the corresponding rule is active
  auto rules = pattern.getRules();
  const auto nameVec = pattern.getArgNames();
  const auto activeArgs = pattern.getActiveArgs();
  const auto typeMap = pattern.getArgTypeMap();
  if (rules.size() != activeArgs.size()) {
    llvm::errs() << " rules.size() = " << rules.size() << "   activeArgs.size()=" << activeArgs.size() << "\n";
    PrintFatalError(pattern.getLoc(), "Wrong number of rules per number of input arguments");
  }
  if (pattern.cacheAfterPrimal()) {
    // When cacheAfterPrimal is set, cache_<X> holds the post-primal value of X,
    // so any rule using input<X> caches the pre-primal value separately in
    // cache_input_<X>.
    auto allInputs = get_all_input_mats(pattern);
    for (size_t argIdx : activeArgs) {
      if (!isVecLikeArg(typeMap.lookup(argIdx)))
        continue;
      auto inpName = nameVec[argIdx];
      if (!allInputs.count(inpName))
        continue;
      os << "  bool cache_input_" << inpName << " = false;\n";
    }
    for (size_t i = 0; i < rules.size(); i++) {
      auto rule = rules[i];
      const auto activeArg = activeArgs[i];
      const auto name = nameVec[activeArg];
      const DagInit *ruleDag = rule.getRuleDag();
      auto ruleInputs = get_input_mat(ruleDag);
      if (ruleInputs.empty())
        continue;
      StringSet<> shadows;
      collect_shadow_args(ruleDag, shadows);
      for (size_t argIdx : activeArgs) {
        if (!isVecLikeArg(typeMap.lookup(argIdx)))
          continue;
        auto inpName = nameVec[argIdx];
        if (!ruleInputs.count(inpName))
          continue;
        os << "  // cache pre-primal " << inpName << " for input<" << inpName
           << ">\n"
           << "  if (cacheMode && active_" << name;
        for (size_t sIdx : activeArgs) {
          if (shadows.count(nameVec[sIdx]) && nameVec[sIdx] != name)
            os << " && active_" << nameVec[sIdx];
        }
        os << ") {\n"
           << "    cache_input_" << inpName << " = true;\n"
           << "  }\n";
      }
    }
    return;
  }
  for (size_t i = 0; i < rules.size(); i++) {
    auto rule = rules[i];
    const auto activeArg = activeArgs[i];
    const auto name = nameVec[activeArg];
    const DagInit *ruleDag = rule.getRuleDag();
    // will update it directly in the next PR for nested rules
    for (auto &toCache : get_input_mat(ruleDag)) {
      os << "  // we cache the following matrix,\n"
         << "  // since one rule uses input<" << toCache.getKey() << ">\n"
         << "  if (cacheMode && active_" << name << ") {\n"
         << "    need_" << toCache.getKey() << " = true;\n"
         << "    cache_" << toCache.getKey() << " = true;\n"
         << "  }\n";
    }

  }
}

void emit_cacheTypes(const TGPattern &pattern, raw_ostream &os) {
  auto typeMap = pattern.getArgTypeMap();
  auto nameVec = pattern.getArgNames();
  if (pattern.cacheAfterPrimal()) {
    auto allInputs = get_all_input_mats(pattern);
    for (size_t argIdx : pattern.getActiveArgs()) {
      auto ty = typeMap.lookup(argIdx);
      if (isVecLikeArg(ty) && allInputs.count(nameVec[argIdx])) {
        os << "  if (cache_input_" << nameVec[argIdx] << ")\n"
           << "    cacheTypes.push_back(getUnqual(fpType));\n";
      }
    }
  }
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    const char* scalarType;
    if (ty == ArgType::len || ty == ArgType::vincInc || ty == ArgType::mldLD) {
      scalarType = "intType";
    } else if (ty == ArgType::trans || ty == ArgType::uplo ||
               ty == ArgType::diag || ty == ArgType::side) {      
      scalarType = "charType";
    } else if (ty == ArgType::fp) {
      scalarType = "fpType";
    } else if (ty == ArgType::real_fp) {
      scalarType = "realFpType";
    } else {
      assert(ty == ArgType::cblas_layout || isVecLikeArg(ty) ||
             ty == ArgType::info || ty == ArgType::fp_out);
      continue;
    }
  os
<< "  if (cache_" << nameVec[i] << ")\n"
<< "    cacheTypes.push_back(" << scalarType << ");\n";
  }
  // second loop, because we first cache scalars, then vectors
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    if (isVecLikeArg(ty)) {
      os
<< "  if (cache_" << nameVec[i] << ")\n"
<< "    cacheTypes.push_back(getUnqual(fpType));\n";
    }
  }
}

void emit_vec_like_copy(const TGPattern &pattern, raw_ostream &os,
                        bool inputOnly) {
  auto actArgs = pattern.getActiveArgs();
  auto typeMap = pattern.getArgTypeMap();
  auto nameVec = pattern.getArgNames();
  StringSet<> allInputs;
  if (inputOnly)
    allInputs = get_all_input_mats(pattern);

  std::string valueTypes = "";
  { bool comma = false;
  for (auto i : nameVec) {
    if (comma) valueTypes += ", ";
    valueTypes += "ValueType::None";
    comma = true;
  }
  }

  for (size_t i = 0; i < actArgs.size(); i++) {
    size_t argIdx = actArgs[i];
    auto ty = typeMap.lookup(argIdx);
    if (ty != ArgType::ap && ty != ArgType::mldData && ty != ArgType::vincData)
      continue;
    auto name = nameVec[argIdx];
    if (inputOnly && !allInputs.count(name))
      continue;
    const std::string cacheFlag =
        inputOnly ? ("cache_input_" + name) : ("cache_" + name);
    const std::string skipFreeVar =
        inputOnly ? ("skip_free_input_" + name) : ("skip_free_" + name);
    const std::string cacheEntryVar =
        inputOnly ? ("cache_entry_input_" + name) : ("cache_entry_" + name);
    const std::string allocLabel =
        inputOnly ? ("cache.input." + name) : ("cache." + name);
    const unsigned slotId = static_cast<unsigned>(argIdx * 2 + (inputOnly ? 1 : 0));
    const char *afterPrimalStr =
        (pattern.cacheAfterPrimal() && !inputOnly) ? "true" : "false";
    auto dimensions = pattern.getRelatedLengthArgs(argIdx);

    os
<< "    if (" << cacheFlag << ") {\n"
<< "      GradientUtils::BlasArrayCacheKey cacheKey;\n"
<< "      cacheKey.origPtr = orig_" << name << ";\n"
<< "      cacheKey.fpType = fpType;\n"
<< "      cacheKey.intType = intType;\n"
<< "      cacheKey.cublas = cublas;\n"
<< "      cacheKey.byRef = byRef;\n";
    if (ty == ArgType::ap) {
      os
<< "      cacheKey.kind = GradientUtils::BlasArrayCacheKey::Kind::Packed;\n"
<< "      cacheKey.dim0 = orig_" << nameVec[dimensions[0]] << ";\n";
    } else if (ty == ArgType::vincData) {
      assert(typeMap.lookup(argIdx+1) == ArgType::vincInc &&
             "expected increment argument after vector pointer");
      os
<< "      cacheKey.kind = GradientUtils::BlasArrayCacheKey::Kind::Vec;\n"
<< "      cacheKey.stride = orig_" << nameVec[argIdx+1] << ";\n";
      if (dimensions.size() == 3) {
        os
<< "      cacheKey.modeFlag = orig_" << nameVec[dimensions[0]] << ";\n"
<< "      cacheKey.dim0 = orig_" << nameVec[dimensions[1]] << ";\n"
<< "      cacheKey.dim1 = orig_" << nameVec[dimensions[2]] << ";\n";
      } else {
        os
<< "      cacheKey.dim0 = orig_" << nameVec[dimensions[0]] << ";\n";
      }
    } else {
      assert(ty == ArgType::mldData && "expected matrix data argument");
      assert(typeMap.lookup(argIdx+1) == ArgType::mldLD &&
             "expected leading dimension argument after matrix pointer");
      size_t d0 = dimensions.size() == 2 ? dimensions[0] : dimensions[1];
      size_t d1 = dimensions.size() == 2 ? dimensions[1] : dimensions[2];
      os
<< "      cacheKey.kind = GradientUtils::BlasArrayCacheKey::Kind::Mat;\n"
<< "      cacheKey.lapackCopy = !cublas && EnzymeLapackCopy;\n"
<< "      cacheKey.dim0 = orig_" << nameVec[d0] << ";\n"
<< "      cacheKey.dim1 = orig_" << nameVec[d1] << ";\n"
<< "      cacheKey.stride = orig_" << nameVec[argIdx+1] << ";\n";
      if (pattern.isBLASLevel2or3())
        os << "      cacheKey.layout = cblas ? orig_layout : nullptr;\n";
      if (dimensions.size() == 3) {
        auto startty = pattern.getTypeOfArg(nameVec[dimensions[0]]);
        if (startty == ArgType::trans) {
          os << "      cacheKey.modeFlag = orig_" << nameVec[dimensions[0]] << ";\n";
        } else if (startty == ArgType::uplo) {
          os << "      cacheKey.uplo = cacheKey.lapackCopy ? orig_" << nameVec[dimensions[0]] << " : nullptr;\n";
        } else if (startty == ArgType::side) {
          os << "      cacheKey.modeFlag = orig_" << nameVec[dimensions[0]] << ";\n"
             << "      cacheKey.isSide = true;\n";
        }
      }
    }
    os
<< "      if (Value *reused = gutils->tryReuseBlasArrayCache(cacheKey, &call, " << slotId << ", " << afterPrimalStr << ", BuilderZ, " << skipFreeVar << ", " << cacheEntryVar << ")) {\n"
<< "        cacheValues.push_back(reused);\n"
<< "      } else {\n"
<< "      BasicBlock *cacheInsBB = BuilderZ.GetInsertBlock();\n"
<< "      Instruction *cachePrevInst = BuilderZ.GetInsertPoint() == cacheInsBB->begin() ? nullptr : &*std::prev(BuilderZ.GetInsertPoint());\n";

    if (ty == ArgType::ap) {
      os
<< "      Value *n_val = load_if_ref(BuilderZ, intType, arg_" << nameVec[dimensions[0]] << ", byRef);\n"
<< "      Value *zero_int = ConstantInt::get(intType, 0);\n"
<< "      Value *n_pos = BuilderZ.CreateSelect(BuilderZ.CreateICmpSLE(n_val, zero_int), zero_int, n_val);\n"
<< "      const DataLayout &DL = gutils->oldFunc->getParent()->getDataLayout();\n"
<< "      Type *sizeTy = DL.getIntPtrType(call.getContext(), 0);\n"
<< "      Value *n_ext = BuilderZ.CreateZExtOrTrunc(n_pos, sizeTy);\n"
<< "      Value *malloc_size = BuilderZ.CreateLShr(BuilderZ.CreateMul(n_ext, BuilderZ.CreateAdd(n_ext, ConstantInt::get(sizeTy, 1))), 1);\n"
<< "      MDNode *ident = nullptr;\n"
<< "      auto malins = CreateBlasTmp(BuilderZ, allocationBuilder, cublas, fpType, malloc_size, \"" << allocLabel << "\", ident, /*guaranteedFree=*/false);\n"
<< "      if (malins->getType() != getUnqual(fpType))\n"
<< "        malins = BuilderZ.CreatePointerCast(malins, getUnqual(fpType));\n"
<< "      ValueType valueTypes[] = {" << valueTypes << "};\n"
<< "      valueTypes[" << argIdx << "] = ValueType::Primal;\n";
      for (auto len_pos : pattern.getRelatedLengthArgs(argIdx, /*hideuplo*/true)) {
        os << "      if (byRef) valueTypes[" << len_pos << "] = ValueType::Primal;\n";
      }
      os
<< "      if (cublas) {\n"
<< "        Value *dst = malins;\n"
<< "        if (type_vec_like->isIntegerTy())\n"
<< "          dst = BuilderZ.CreatePtrToInt(dst, type_vec_like);\n"
<< "        else if (dst->getType() != type_vec_like)\n"
<< "          dst = BuilderZ.CreatePointerCast(dst, type_vec_like);\n"
<< "        Value *n_elems = BuilderZ.CreateZExtOrTrunc(malloc_size, intType);\n"
<< "        Value *arg_n_elems = to_blas_callconv(BuilderZ, n_elems, byRef, cublas, julia_decl_type, allocationBuilder);\n"
<< "        Value *arg_one = to_blas_callconv(BuilderZ, ConstantInt::get(intType, 1), byRef, cublas, julia_decl_type, allocationBuilder);\n"
<< "        Value *args[6] = {arg_handle, arg_n_elems, arg_" << name << ", arg_one, dst, arg_one};\n"
<< "        const auto bundles = gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false);\n"
<< "        callMemcpyStridedBlas(BuilderZ, *gutils->oldFunc->getParent(), blas, args, cublas_retty, bundles);\n"
<< "      } else {\n"
<< "        Value *src = arg_" << name << ";\n"
<< "        if (src->getType()->isIntegerTy())\n"
<< "          src = BuilderZ.CreateIntToPtr(src, malins->getType());\n"
<< "        Value *bytes = BuilderZ.CreateMul(malloc_size, ConstantInt::get(sizeTy, DL.getTypeAllocSize(fpType)));\n"
<< "        Value *margs[] = {malins, src, bytes, llvm::ConstantInt::getFalse(IntegerType::getInt1Ty(call.getContext()))};\n"
<< "        Type *tys[] = {margs[0]->getType(), margs[1]->getType(), margs[2]->getType()};\n"
<< "        auto memcpyF = getIntrinsicDeclaration(gutils->oldFunc->getParent(), Intrinsic::memcpy, tys);\n"
<< "        BuilderZ.CreateCall(memcpyF, margs, gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false));\n"
<< "      }\n"
<< "      " << cacheEntryVar << " = gutils->recordBlasArrayCache(cacheKey, &call, " << slotId << ", " << afterPrimalStr << ", malins, cacheInsBB, cachePrevInst, BuilderZ);\n"
<< "      cacheValues.push_back(malins);\n"
<< "      }\n"
<< "    }\n";
  } else if (ty == ArgType::vincData) {
    auto vecName = nameVec[argIdx];
    auto incName = nameVec[argIdx+1];
    os
<< "      Value *malloc_size;\n"
<< "      // arg_malloc_size will keep the original type\n"
<< "      Value *arg_malloc_size;\n";

    if (dimensions.size() == 3) {
        auto startty = pattern.getTypeOfArg(nameVec[dimensions[0]]); 
        (void)startty;
        assert(startty == ArgType::trans);
os
<< "      auto norm = is_normal(BuilderZ, arg_" << nameVec[dimensions[0]] << ", byRef, cublas);\n"
<< "      malloc_size = CreateSelect(BuilderZ, norm, arg_" << nameVec[dimensions[1]] << ", arg_" << nameVec[dimensions[2]] << ");\n";
    } else {
      os 
<< "      malloc_size = arg_" << nameVec[dimensions[0]] << ";\n";
    }
    os
<< "      arg_malloc_size = malloc_size;\n"
<< "      malloc_size = load_if_ref(BuilderZ, intType, malloc_size, byRef);\n"
<< "      MDNode *ident = nullptr;\n"
<< "      auto malins = CreateBlasTmp(BuilderZ, allocationBuilder, cublas, fpType, malloc_size, \"" << allocLabel << "\", ident, /*guaranteedFree=*/false);\n"
<< "      if (malins->getType() != getUnqual(fpType))\n"
<< "        malins = BuilderZ.CreatePointerCast(malins, getUnqual(fpType));\n"
<< "      ValueType valueTypes[] = {" << valueTypes << "};\n"
<< "      valueTypes[" << argIdx << "] = ValueType::Primal;\n"
<< "      if (byRef) valueTypes[" << argIdx+1 << "] = ValueType::Primal;\n";
    for (auto len_pos : pattern.getRelatedLengthArgs(argIdx, /*hideuplo*/true) ) {
os << "      if (byRef) valueTypes[" << len_pos << "] = ValueType::Primal;\n";
    }
os << "      if (cublas) {\n"
<< "          Value *dst = malins;\n"
<< "          if (type_vec_like->isIntegerTy())\n"
<< "            dst = BuilderZ.CreatePtrToInt(dst, type_vec_like);\n"
<< "          else if (dst->getType() != type_vec_like)\n"
<< "            dst = BuilderZ.CreatePointerCast(dst, type_vec_like);\n"
<< "          Value *arg_one = to_blas_callconv(BuilderZ, ConstantInt::get(intType, 1), byRef, cublas, julia_decl_type, allocationBuilder);\n"
<< "          Value *args[6] = {arg_handle, arg_malloc_size, arg_" << vecName << ", arg_" << incName << ", dst, arg_one};\n"
<< "          const auto bundles = gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false);\n"
<< "          callMemcpyStridedBlas(BuilderZ, *gutils->oldFunc->getParent(), blas, args, cublas_retty, bundles);\n"
<< "        } else if (EnzymeBlasCopy) {\n"
<< "        Value *args[5] = {arg_malloc_size, arg_" << vecName << ", arg_" << incName << ", malins, to_blas_callconv(BuilderZ, ConstantInt::get(intType, 1), byRef, cublas, julia_decl_type, allocationBuilder)};\n"
<< "        callMemcpyStridedBlas(BuilderZ, *gutils->oldFunc->getParent(), blas, args, Type::getVoidTy(call.getContext()), gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false));\n"
<< "      } else {\n"
<< "       auto dmemcpy = getOrInsertMemcpyStrided(*gutils->oldFunc->getParent(), fpType, cast<PointerType>(malins->getType()), intType, 0, 0);\n"
<< "        Value *inc = load_if_ref(BuilderZ, intType, arg_" << incName << ", byRef);\n"
<< "        Value *args[4] = {malins, arg_" << vecName << ", malloc_size, inc};\n"
<< "        if (args[1]->getType()->isIntegerTy())\n"
<< "          args[1] = BuilderZ.CreateIntToPtr(args[1], malins->getType());\n"
<< "        else if (args[1]->getType() != malins->getType())\n"
<< "          args[1] = BuilderZ.CreatePointerCast(args[1], malins->getType());\n"
<< "        BuilderZ.CreateCall(dmemcpy, args,\n"
<< "            gutils->getInvertedBundles(&call, valueTypes,\n"
<< "            BuilderZ, /*lookup*/ false));\n"
<< "      }\n"
<< "      " << cacheEntryVar << " = gutils->recordBlasArrayCache(cacheKey, &call, " << slotId << ", " << afterPrimalStr << ", malins, cacheInsBB, cachePrevInst, BuilderZ);\n"
<< "      cacheValues.push_back(malins);\n"
<< "      }\n"
<< "    }\n";
  } else {
    auto matName = nameVec[argIdx];
    auto ldName = nameVec[argIdx+1];
    std::string dim1, dim2;
    if (dimensions.size() == 2) {
      // mat is invariant to transpose
      dim1 = "arg_" + nameVec[dimensions[0]]; 
      dim2 = "arg_" + nameVec[dimensions[1]];
    } else {
      assert(dimensions.size() == 3);
      dim1 = "arg_" + nameVec[dimensions[1]];
      dim2 = "arg_" + nameVec[dimensions[2]];
    }
    os
<< "      auto charTy = IntegerType::get(intType->getContext(), 8);\n"
<< "      Value *M, *N;\n";

    std::string uplostr = "        Value *uplo = llvm::ConstantInt::get(charTy, 0);\n" // garbage data, just should not match U or L
                          "        uplo = to_blas_callconv(BuilderZ, uplo, byRef, cublas, nullptr, allocationBuilder, \"copy.garbage\");\n";
    if (dimensions.size() == 3) {
        auto startty = pattern.getTypeOfArg(nameVec[dimensions[0]]); 
        if (startty == ArgType::trans) {
      os 
<< "      Value *normal = is_normal(BuilderZ, arg_" << nameVec[dimensions[0]] << ", byRef, cublas);\n"
<< "      M = BuilderZ.CreateSelect(normal, " << dim1 << ", " << dim2 << ");\n"
<< "      N = BuilderZ.CreateSelect(normal, " << dim2 << ", " << dim1 << ");\n";
        } else if (startty == ArgType::uplo) {
os << "      M = " << dim1 << ";\n"
<< "      N = " << dim2 << ";\n";
uplostr = "        Value *uplo = arg_" + nameVec[dimensions[0]] + ";\n";
        } else if (startty == ArgType::side) {
os
<< "      Value *normal = is_left(BuilderZ, arg_" << nameVec[dimensions[0]] << ", byRef, cublas);\n"
<< "      M = N = BuilderZ.CreateSelect(normal, " << dim1 << ", " << dim2 << ");\n";
        } else {
            assert(0 &&" unknown startty");
        }
    } else {
      os 
<< "      M = " << dim1 << ";\n"
<< "      N = " << dim2 << ";\n";
    }

    os
<< "      auto *len1 = load_if_ref(BuilderZ, intType, M, byRef);\n"
<< "      auto *len2 = load_if_ref(BuilderZ, intType, N, byRef);\n"
<< "      auto *ext1 = widenBlasCountToSizeT(BuilderZ, len1);\n"
<< "      auto *ext2 = widenBlasCountToSizeT(BuilderZ, len2);\n"
<< "      auto *matSize = BuilderZ.CreateMul(ext1, ext2);\n"
<< "      MDNode *ident = nullptr;\n"
<< "      auto malins = CreateBlasTmp(BuilderZ, allocationBuilder, cublas, fpType, matSize, \"" << allocLabel << "\", ident, /*guaranteedFree=*/false);\n"
<< "      if (malins->getType() != getUnqual(fpType))\n"
<< "        malins = BuilderZ.CreatePointerCast(malins, getUnqual(fpType));\n"
<< "      SmallVector<ValueType, 7> valueTypes = {" << valueTypes << "};\n"
<<"       valueTypes[" << argIdx << "] = ValueType::Primal;\n"
<< "      if (byRef) valueTypes[" << argIdx+1 << "] = ValueType::Primal;\n";
    for (auto len_pos : pattern.getRelatedLengthArgs(argIdx, /*hideuplo*/true) ) {
os << "      if (byRef) valueTypes[" << len_pos << "] = ValueType::Primal;\n";
    }
os << "      if (cublas) {\n"
<< "        Value *dst = malins;\n"
<< "        if (type_vec_like->isIntegerTy())\n"
<< "          dst = BuilderZ.CreatePtrToInt(dst, type_vec_like);\n"
<< "        else if (dst->getType() != type_vec_like)\n"
<< "          dst = BuilderZ.CreatePointerCast(dst, type_vec_like);\n"
<< "        Value *oneFp = to_blas_fp_callconv(BuilderZ, getBlasFPConstant(fpType, 1.0), byRefFloat, blasFPType, allocationBuilder, \"cache.one\");\n"
<< "        Value *zeroFp = to_blas_fp_callconv(BuilderZ, getBlasFPConstant(fpType, 0.0), byRefFloat, blasFPType, allocationBuilder, \"cache.zero\");\n"
<< "        Value *args[9] = {arg_handle, M, N, oneFp, arg_" << matName << ", arg_" << ldName << ", zeroFp, dst, M};\n"
<< "        const auto bundles = gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false);\n"
<< "        callMatAxpby(BuilderZ, blas, called->getName(), blasFPType, blasIntType, type_vec_like, args, bundles);\n"
<< "      } else if (EnzymeLapackCopy) {\n"
<< uplostr
<< "        Value *ldDst = M;\n"
<< "        if (cblas && M != N && !isa<UndefValue>(arg_layout)) {\n"
<< "          Value *isRM = BuilderZ.CreateICmpEQ(arg_layout, ConstantInt::get(type_layout, 101));\n"
<< "          ldDst = CreateSelect(BuilderZ, isRM, N, M);\n"
<< "        }\n"
<< "        SmallVector<Value *, 7> args = {uplo, M, N, arg_" << matName << ", arg_" << ldName << ", malins, ldDst};\n"
<< "        if (!byRef) {\n"
<< "           args.insert(args.begin(), arg_layout); valueTypes.insert(valueTypes.begin(), ValueType::Primal); }\n"
<< "        else\n"
<< "           args.push_back(ConstantInt::get(intType, 1));\n"
<< "        callMemcpyStridedLapack(BuilderZ, *gutils->oldFunc->getParent(), blas, args, gutils->getInvertedBundles(&call, valueTypes, BuilderZ, /*lookup*/false));\n"
<< "      } else {\n"
<< "        auto dmemcpy = getOrInsertMemcpyMat(*gutils->oldFunc->getParent(), fpType, cast<PointerType>(malins->getType()), intType, 0, 0);\n"
<< "        Value *len_lda = load_if_ref(BuilderZ, intType, arg_" << ldName << ", byRef);\n"
<< "        Value *cpyInner = len1;\n"
<< "        Value *cpyOuter = len2;\n"
<< "        if (cblas && M != N && !isa<UndefValue>(arg_layout)) {\n"
<< "          Value *isRM = BuilderZ.CreateICmpEQ(arg_layout, ConstantInt::get(type_layout, 101));\n"
<< "          cpyInner = CreateSelect(BuilderZ, isRM, len2, len1);\n"
<< "          cpyOuter = CreateSelect(BuilderZ, isRM, len1, len2);\n"
<< "        }\n"
<< "        Value *args[5] = {malins, arg_" << matName << ", cpyInner, cpyOuter, len_lda};\n"
<< "        if (args[1]->getType()->isIntegerTy())\n"
<< "          args[1] = BuilderZ.CreateIntToPtr(args[1], malins->getType());\n"
<< "        else if (args[1]->getType() != malins->getType())\n"
<< "          args[1] = BuilderZ.CreatePointerCast(args[1], malins->getType());\n"
<< "        BuilderZ.CreateCall(dmemcpy, args,\n"
<< "            gutils->getInvertedBundles(&call, valueTypes,\n"
<< "            BuilderZ, /*lookup*/ false));\n"
<< "      }\n"
<< "      " << cacheEntryVar << " = gutils->recordBlasArrayCache(cacheKey, &call, " << slotId << ", " << afterPrimalStr << ", malins, cacheInsBB, cachePrevInst, BuilderZ);\n"
<< "      cacheValues.push_back(malins);\n"
<< "      }\n"
<< "    }\n";
    }
  }
}

void emit_cache_for_reverse(const TGPattern &pattern, raw_ostream &os) {
  auto typeMap = pattern.getArgTypeMap();
  auto nameVec = pattern.getArgNames();
  const auto activeArgs = pattern.getActiveArgs();
  auto rules = pattern.getRules();

  if (pattern.cacheAfterPrimal()) {
    auto allInputs = get_all_input_mats(pattern);
    for (size_t argIdx : activeArgs) {
      if (isVecLikeArg(typeMap.lookup(argIdx)) &&
          allInputs.count(nameVec[argIdx])) {
        auto name = nameVec[argIdx];
        os << "  bool skip_free_input_" << name << " = false;\n"
           << "  int cache_entry_input_" << name << " = -1;\n";
      }
    }
  }
  for (size_t i = 0; i < nameVec.size(); i++) {
    if (isVecLikeArg(typeMap.lookup(i))) {
      auto name = nameVec[i];
      os << "  bool skip_free_" << name << " = false;\n"
         << "  int cache_entry_" << name << " = -1;\n";
    }
  }

  os 
<< "  if ((Mode == DerivativeMode::ReverseModeCombined ||\n"
<< "       Mode == DerivativeMode::ReverseModePrimal) && cachetype) {\n"
<< "    SmallVector<Value *, 2> cacheValues;\n";
if (pattern.cacheAfterPrimal()) {
  if (!get_all_input_mats(pattern).empty())
    emit_vec_like_copy(pattern, os, /*inputOnly=*/true);
  os << "BuilderZ.SetInsertPoint(gutils->getNewFromOriginal(&call)->getNextNode());\n";
}
  for (size_t i = 0; i < nameVec.size(); i++) {
    auto ty = typeMap.lookup(i);
    auto name = nameVec[i];

    const char* scalType;
    const char* refCond = "byRef";
    if (ty == ArgType::len || ty == ArgType::vincInc || ty == ArgType::mldLD) {
      scalType = "intType";
    } else if (ty == ArgType::trans || ty == ArgType::uplo ||
               ty == ArgType::diag || ty == ArgType::side) {
      scalType = "charType";
    } else if (ty == ArgType::fp) {
      scalType = "fpType";
      refCond = "blas.hostRefFloat()";
    } else if (ty == ArgType::real_fp) {
      scalType = "realFpType";
    } else {
      continue;
    }
    os << "    if (" << refCond << ")\n"
       << "      addValueToCache(arg_" << name << ", cache_" << name << ", "
       << scalType << ", cacheValues, BuilderZ, \"" << name << "\");\n";
  }

  // handle vec, ap and mat
  emit_vec_like_copy(pattern, os);

  os
<< "    if (cacheValues.size() == 1) {\n"
<< "      cacheval = cacheValues[0];\n"
<< "    } else {\n"
<< "      cacheval = UndefValue::get(cachetype);\n"
<< "      for (auto&& tup : llvm::enumerate(cacheValues))\n"
<< "        cacheval = BuilderZ.CreateInsertValue(cacheval, tup.value(), tup.index());\n"
<< "    }\n"
<< "    // The loads of addValueToCache read memory that may be overwritten before\n"
<< "    // the reverse pass, so it is not safe to recompute them.\n"
<< "    if (auto *I = dyn_cast<Instruction>(cacheval))\n"
<< "      for (Value *cv : cacheValues)\n"
<< "        if (isa<LoadInst>(cv)) {\n"
<< "          I->setMetadata(\"enzyme_mustcache\", MDNode::get(I->getContext(), {}));\n"
<< "          break;\n"
<< "        }\n"
<< "    gutils->cacheForReverse(BuilderZ, cacheval,\n"
<< "                            getIndex(&call, CacheType::Tape, BuilderZ));\n"
<< "  }\n"
<< "  unsigned cacheidx = 0;\n";

  assert(rules.size() == activeArgs.size());
  for (size_t a = 0; a < rules.size(); a++) {
    auto rule = rules[a];
    auto i = activeArgs[a];
    auto name = nameVec[i];
    auto ty = typeMap.lookup(i);
    if (ty == ArgType::vincData) {
      assert(typeMap.lookup(i+1) == ArgType::vincInc);
      auto vecName = nameVec[i];
      os
<< "  Value *free_" << vecName << " = nullptr;\n";
    } else if (ty == ArgType::ap) {
      auto apName = nameVec[i];
      os << "  Value *free_" << apName << " = nullptr;\n";      
    } else if (ty == ArgType::mldData) {
      assert(typeMap.lookup(i+1) == ArgType::mldLD);
      auto vecName = nameVec[i];
      os
<< "  Value *free_" << vecName << " = nullptr;\n";
     
    }

    bool seen = false;
    for (auto rule2 : rules) {
        auto inps = get_input_mat(rule2.getRuleDag());
        seen |= inps.find(name) != inps.end();
    }
    if (seen) {
      os << "  Value *input_" << name << " = nullptr;\n";
      if (pattern.cacheAfterPrimal())
        os << "  Value *free_input_" << name << " = nullptr;\n";
    }
  }

  os
<< "  IRBuilder<> Builder2(&call);\n"               
<< "  switch (Mode) {\n"                            
<< "    case DerivativeMode::ReverseModeCombined:\n"
<< "    case DerivativeMode::ReverseModeGradient:\n"
<< "      getReverseBuilder(Builder2);\n"
<< "      break;\n"
<< "    case DerivativeMode::ForwardModeError:\n"
<< "      llvm_unreachable(\"blas forward error rules not enabled\");\n"
<< "    case DerivativeMode::ForwardMode:\n"
<< "    case DerivativeMode::ForwardModeSplit:\n"
<< "      Builder2.SetInsertPoint(BuilderZ.GetInsertBlock(),\n"
<< "                              BuilderZ.GetInsertPoint());\n"
<< "      Builder2.setFastMathFlags(getFast());\n"
<< "      break;\n"
<< "    case DerivativeMode::ReverseModePrimal:\n"
<< "      break;\n"
<< "  }\n\n";
}

void emit_caching(const TGPattern &pattern, raw_ostream &os) {


  // 1. No caching for fwd-mode
  // 2. Deactivate caching for uncacheable_args
  // 3. Only caching if we do need the primary for an active gradient.
  // 4. (New) Cache vec if it is overwritten but the input vec is required.
  os 
<< "  SmallVector<Type *, 2> cacheTypes;\n\n";

  emit_need_cache_info(pattern, os);
  emit_input_caching(pattern, os);
  emit_cacheTypes(pattern, os);

  os
<< "  Type *cachetype = nullptr;\n"
<< "  switch (cacheTypes.size()) {\n"
<< "  case 0:\n"
<< "    break;\n"
<< "  case 1:\n"
<< "    cachetype = cacheTypes[0];\n"
<< "    break;\n"
<< "  default:\n"
<< "    cachetype = StructType::get(call.getContext(), cacheTypes);\n"
<< "    break;\n"
<< "  }\n\n";

  emit_cache_for_reverse(pattern, os);
}
