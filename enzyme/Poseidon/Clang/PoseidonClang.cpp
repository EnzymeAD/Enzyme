//===- PoseidonClang.cpp - Clang attributes for Poseidon ------------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaDiagnostic.h"

using namespace clang;

namespace {

struct PoseidonOptimizeAttrInfo : public ParsedAttrInfo {
  PoseidonOptimizeAttrInfo() {
    // GNU-style __attribute__((example)) and C++/C23-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "poseidon_optimize"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "poseidon_optimize"},
#else
      {ParsedAttr::AS_C2x, "poseidon_optimize"},
#endif
      {ParsedAttr::AS_CXX11, "poseidon_optimize"},
      {ParsedAttr::AS_CXX11, "poseidon::optimize"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    if (isa<FunctionDecl>(D))
      return true;
    S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
        << Attr
#if LLVM_VERSION_MAJOR > 16
        << Attr.isRegularKeywordAttribute()
#endif
        << "functions";
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    D->addAttr(AnnotateAttr::Create(S.Context, "poseidon_optimize", nullptr, 0,
                                    Attr.getRange()));
    return AttributeApplied;
  }
};

} // namespace

static ParsedAttrInfoRegistry::Add<PoseidonOptimizeAttrInfo>
    X("poseidon_optimize", "");
