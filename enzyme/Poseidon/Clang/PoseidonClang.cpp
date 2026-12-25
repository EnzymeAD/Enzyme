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
#include "clang/AST/Expr.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Lexer.h"
#include "clang/Sema/DeclSpec.h"
#if LLVM_VERSION_MAJOR > 16
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#endif
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaDiagnostic.h"

using namespace clang;

namespace {

/// Whether an argument follows `Attr` in the source. Clang skips the one of a
/// plugin's attribute spelled with a scope.
bool hasSkippedArgument(Sema &S, const ParsedAttr &Attr) {
  const SourceManager &SM = S.getSourceManager();
  auto Next = Lexer::findNextToken(SM.getSpellingLoc(Attr.getRange().getEnd()),
                                   SM, S.getLangOpts());
  return Attr.hasScope() && Next && Next->is(tok::l_paren);
}

/// The argument of `Attr` as a double. Clang parses a lone name in a plugin's
/// attribute as an identifier, so it is looked up here.
ExprResult parseAccuracyTarget(Sema &S, const ParsedAttr &Attr) {
  EnterExpressionEvaluationContext Constant(
      S, Sema::ExpressionEvaluationContext::ConstantEvaluated);
  ExprResult Arg;
  if (Attr.isArgIdent(0)) {
    IdentifierLoc *Name = Attr.getArgAsIdent(0);
    CXXScopeSpec Scope;
    UnqualifiedId Id;
#if LLVM_VERSION_MAJOR > 20
    Id.setIdentifier(Name->getIdentifierInfo(), Name->getLoc());
#else
    Id.setIdentifier(Name->Ident, Name->Loc);
#endif
    Arg = S.ActOnIdExpression(S.getCurScope(), Scope, SourceLocation(), Id,
                              /*IsCall=*/false, /*IsAddressOfOperand=*/false);
    if (Arg.isInvalid())
      return ExprError();
  } else {
    Arg = Attr.getArgAsExpr(0);
  }
  return S.BuildCStyleCastExpr(
      Arg.get()->getBeginLoc(),
      S.Context.getTrivialTypeSourceInfo(S.Context.DoubleTy),
      Arg.get()->getEndLoc(), Arg.get());
}

struct PoseidonOptimizeAttrInfo : public ParsedAttrInfo {
  PoseidonOptimizeAttrInfo() {
    OptArgs = 1;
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
    if (hasSkippedArgument(S, Attr)) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          DiagnosticsEngine::Error, "'poseidon::optimize' attribute takes no "
                                    "accuracy target; use 'poseidon_optimize'");
      S.Diag(Attr.getLoc(), ID);
      return AttributeNotApplied;
    }
    // Without a target the argument is the int 0: clang types
    // llvm.global.annotations after its first entry, and on AMDGPU an entry
    // without arguments has another type.
    bool HasTarget = Attr.getNumArgs() != 0;
    ExprResult Parsed = HasTarget ? parseAccuracyTarget(S, Attr)
                                  : S.ActOnIntegerConstant(Attr.getLoc(), 0);
    if (Parsed.isInvalid())
      return AttributeNotApplied;
    Expr *Arg = Parsed.get();
    if (!S.ConstantFoldAttrArgs(Attr, Arg))
      return AttributeNotApplied;
    // A target that depends on a template parameter has no value yet; the pass
    // checks it.
    auto *Value = dyn_cast<ConstantExpr>(Arg);
    if (HasTarget && Value) {
      const llvm::APFloat &Target = Value->getAPValueResult().getFloat();
      if (!Target.isFiniteNonZero() || Target.isNegative()) {
        unsigned ID = S.getDiagnostics().getCustomDiagID(
            DiagnosticsEngine::Error, "'poseidon_optimize' attribute requires "
                                      "a positive finite accuracy target");
        S.Diag(Attr.getLoc(), ID);
        return AttributeNotApplied;
      }
    }
    D->addAttr(AnnotateAttr::Create(S.Context, "poseidon_optimize", &Arg, 1,
                                    Attr.getRange()));
    return AttributeApplied;
  }
};

} // namespace

static ParsedAttrInfoRegistry::Add<PoseidonOptimizeAttrInfo>
    X("poseidon_optimize", "");
