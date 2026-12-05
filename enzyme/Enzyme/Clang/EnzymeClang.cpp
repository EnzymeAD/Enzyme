//===- EnzymeClang.cpp - Automatic Differentiation Transformation Pass ----===//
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
// This file contains a clang plugin for Enzyme.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/Attr.h"
#include "clang/AST/DeclGroup.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/MacroBuilder.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Frontend/FrontendAction.h"
#include "clang/Frontend/FrontendPluginRegistry.h"
#include "clang/Lex/HeaderSearch.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaDiagnostic.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/Path.h"

#include "../Utils.h"

#include "bundled_includes.h"

using namespace clang;

template <typename ConsumerType>
class EnzymeAction final : public clang::PluginASTAction {
protected:
  std::unique_ptr<clang::ASTConsumer>
  CreateASTConsumer(clang::CompilerInstance &CI,
                    llvm::StringRef InFile) override {
    return std::unique_ptr<clang::ASTConsumer>(new ConsumerType(CI));
  }

  bool ParseArgs(const clang::CompilerInstance &CI,
                 const std::vector<std::string> &args) override {
    return true;
  }

  PluginASTAction::ActionType getActionType() override {
    return AddBeforeMainAction;
  }
};

void MakeGlobalOfFn(FunctionDecl *FD, CompilerInstance &CI) {
  // if (FD->isLateTemplateParsed()) return;
  // TODO save any type info into string like attribute
}

struct Visitor : public RecursiveASTVisitor<Visitor> {
  CompilerInstance &CI;
  Visitor(CompilerInstance &CI) : CI(CI) {}
  bool VisitFunctionDecl(FunctionDecl *FD) {
    MakeGlobalOfFn(FD, CI);
    return true;
  }
};

#if LLVM_VERSION_MAJOR >= 18
extern "C" void registerEnzyme(llvm::PassBuilder &PB);
#endif

namespace {

/// Whether this declaration of D is a definition, and hence whether clang will
/// emit an annotation on it -- annotations are only emitted for the entities a
/// translation unit defines.
bool isDefinitionInThisTU(const Decl *D) {
  if (auto FD = dyn_cast<FunctionDecl>(D))
    return FD->isThisDeclarationADefinition();
  if (auto VD = dyn_cast<VarDecl>(D))
    return VD->isThisDeclarationADefinition() != VarDecl::DeclarationOnly;
  return false;
}

/// Synthesize the global registering D with Enzyme, whose initializer is the
/// address of D. Kind is the Enzyme registration kind, e.g. "inactivefn".
/// Returns false if D is templated, and so has no address to register yet.
bool registerEnzymeGlobal(Sema &S, Decl *D, StringRef Kind) {
  auto &AST = S.getASTContext();

  // The registration global is emitted alongside D, so step out of any
  // enclosing record.
  DeclContext *declCtx = D->getDeclContext();
  for (auto tmpCtx = declCtx; tmpCtx; tmpCtx = tmpCtx->getParent()) {
    if (tmpCtx->isRecord()) {
      declCtx = tmpCtx->getParent();
    }
  }

  auto VD = cast<ValueDecl>(D);
  auto loc = D->getLocation();
  auto T = VD->getType();
  auto FT = AST.getPointerType(T);

  auto DR = DeclRefExpr::Create(AST, NestedNameSpecifierLoc(), loc, VD, false,
                                loc, T, ExprValueKind::VK_LValue, VD,
                                /*TemplateArgs*/ nullptr);
  auto rval = ExprValueKind::VK_PRValue;
  Expr *expr = nullptr;
  if (isa<FunctionDecl>(D)) {
    expr =
        ImplicitCastExpr::Create(AST, FT, CastKind::CK_FunctionToPointerDecay,
                                 DR, nullptr, rval, FPOptionsOverride());
  } else {
    expr = UnaryOperator::Create(AST, DR, UnaryOperatorKind::UO_AddrOf, FT,
                                 rval, clang::ExprObjectKind ::OK_Ordinary, loc,
                                 /*canoverflow*/ false, FPOptionsOverride());
  }

  // A templated declaration has no address until it is instantiated.
  if (expr->isValueDependent())
    return false;

  auto &Id = AST.Idents.get(
      (StringRef("__enzyme_") + Kind + "_autoreg_" + VD->getNameAsString())
          .str());
  auto V = VarDecl::Create(AST, declCtx, loc, loc, &Id, FT, nullptr, SC_None);
  V->setStorageClass(SC_PrivateExtern);
  V->addAttr(clang::UsedAttr::CreateImplicit(AST));
  V->setInit(expr);
  S.MarkVariableReferenced(loc, V);
  S.getASTConsumer().HandleTopLevelDecl(DeclGroupRef(V));
  return true;
}

/// The Enzyme registration kind matching an annotation emitted by one of the
/// marker attributes, or the empty string for any other annotation.
StringRef enzymeRegistrationKind(StringRef Annotation, const Decl *D) {
  if (isa<FunctionDecl>(D))
    return llvm::StringSwitch<StringRef>(Annotation)
        .Case("enzyme_inactivefn", "inactivefn")
        .Case("enzyme_inactivenoblockfn", "inactivenoblockfn")
        .Case("enzyme_nofree", "nofree")
        .Case("enzyme_no_escaping_allocation", "no_escaping_allocation")
        .Case("enzyme_sparse_accumulate", "sparse_accumulate")
        .Default("");
  if (isa<VarDecl>(D))
    return llvm::StringSwitch<StringRef>(Annotation)
        .Case("enzyme_inactive", "inactive_global")
        .Case("enzyme_nofree", "nofree")
        .Default("");
  return "";
}

/// Clang only emits annotations for the entities a translation unit defines, so
/// a declaration carrying one of the marker annotations but defined elsewhere
/// needs a registration global to force the reference instead.
void registerEnzymeDeclIfNotDefinedHere(Sema &S, Decl *D) {
  if (!isa<FunctionDecl>(D) && !isa<VarDecl>(D))
    return;
  if (isDefinitionInThisTU(D))
    return;
  for (auto A : D->specific_attrs<AnnotateAttr>()) {
    StringRef Kind = enzymeRegistrationKind(A->getAnnotation(), D);
    if (!Kind.empty())
      registerEnzymeGlobal(S, D, Kind);
  }
}

} // namespace

/// Whether Loc lies in one of clang's device math wrapper headers, whose
/// functions forward to libdevice (__nv_*) or ocml (__ocml_*). Keeping every
/// wrapper alive keeps the implementation of each math function in the module,
/// so a derivative that needs one the program never called (for example log
/// for pow, or cosh for tanh) still lowers to a device call instead of an
/// unavailable libcall. The header is reached through a backslash path on
/// Windows, so only its file name is compared.
static bool isGPUMathWrapperHeader(const SourceManager &SM,
                                   SourceLocation Loc) {
  PresumedLoc Presumed = SM.getPresumedLoc(Loc);
  if (Presumed.isInvalid())
    return false;
  StringRef FileName = llvm::sys::path::filename(
      Presumed.getFilename(), llvm::sys::path::Style::windows_backslash);
  return FileName == "__clang_cuda_math.h" || FileName == "__clang_hip_math.h";
}

class EnzymePlugin final : public clang::ASTConsumer {
  clang::CompilerInstance &CI;

public:
  EnzymePlugin(clang::CompilerInstance &CI) : CI(CI) {

    FrontendOptions &Opts = CI.getFrontendOpts();
    CodeGenOptions &CGOpts = CI.getCodeGenOpts();
    auto PluginName = "ClangEnzyme-" + std::to_string(LLVM_VERSION_MAJOR);
    bool contains = false;
#if LLVM_VERSION_MAJOR < 18
    std::string pluginPath;
#endif
    for (auto P : Opts.Plugins)
      if (endsWith(llvm::sys::path::stem(P), PluginName)) {
#if LLVM_VERSION_MAJOR < 18
        pluginPath = P;
#endif
        for (auto passPlugin : CGOpts.PassPlugins) {
          if (endsWith(llvm::sys::path::stem(passPlugin), PluginName)) {
            contains = true;
            break;
          }
        }
      }

    if (!contains) {
#if LLVM_VERSION_MAJOR >= 18
      CGOpts.PassBuilderCallbacks.push_back(registerEnzyme);
#else
      CGOpts.PassPlugins.push_back(pluginPath);
#endif
    }
    CI.getPreprocessorOpts().Includes.push_back("/enzyme/enzyme/version");

    std::string PredefineBuffer;
    PredefineBuffer.reserve(4080);
    llvm::raw_string_ostream Predefines(PredefineBuffer);
    Predefines << CI.getPreprocessor().getPredefines();
    MacroBuilder Builder(Predefines);
    Builder.defineMacro("ENZYME_VERSION_MAJOR",
                        std::to_string(ENZYME_VERSION_MAJOR));
    Builder.defineMacro("ENZYME_VERSION_MINOR",
                        std::to_string(ENZYME_VERSION_MINOR));
    Builder.defineMacro("ENZYME_VERSION_PATCH",
                        std::to_string(ENZYME_VERSION_PATCH));
    CI.getPreprocessor().setPredefines(Predefines.str());

    auto baseFS = &CI.getFileManager().getVirtualFileSystem();
    llvm::vfs::OverlayFileSystem *fuseFS(
        new llvm::vfs::OverlayFileSystem(baseFS));
    IntrusiveRefCntPtr<llvm::vfs::InMemoryFileSystem> fs(
        new llvm::vfs::InMemoryFileSystem());

    struct tm y2k = {};

    y2k.tm_hour = 0;
    y2k.tm_min = 0;
    y2k.tm_sec = 0;
    y2k.tm_year = 100;
    y2k.tm_mon = 0;
    y2k.tm_mday = 1;
    time_t timer = mktime(&y2k);
    // The bundled headers are named "/enzymeroot/<header>". Such a name is
    // absolute on POSIX, but not on Windows, where it lacks a drive, and the
    // in-memory file system resolves any path which is not absolute against
    // its working directory -- which pushOverlay changes below. Root the
    // headers in the root of the working directory instead ("/" on POSIX,
    // e.g. "C:\" on Windows), which is absolute on every platform.
    llvm::SmallString<128> EnzymeRoot;
    if (auto CWD = baseFS->getCurrentWorkingDirectory())
      EnzymeRoot = llvm::sys::path::root_path(*CWD);
    if (EnzymeRoot.empty())
      EnzymeRoot = "/";
    llvm::sys::path::append(EnzymeRoot, "enzymeroot");

    for (const auto &pair : include_headers) {
      StringRef RelPath(pair[0]);
      bool HasPrefix = RelPath.consume_front("/enzymeroot/");
      assert(HasPrefix && "bundled header is not under /enzymeroot/");
      (void)HasPrefix;
      llvm::SmallString<128> Path(EnzymeRoot);
      llvm::sys::path::append(Path, RelPath);
      fs->addFile(Path, timer,
                  llvm::MemoryBuffer::getMemBuffer(
                      StringRef(pair[1]), StringRef(pair[0]),
                      /*RequiresNullTerminator*/ true));
    }

    fuseFS->pushOverlay(fs);
    fuseFS->pushOverlay(baseFS);
    CI.getFileManager().setVirtualFileSystem(fuseFS);

    auto DE = CI.getFileManager().getDirectoryRef(EnzymeRoot);
    assert(DE);
    auto DL = DirectoryLookup(*DE, SrcMgr::C_User,
                              /*isFramework=*/false);
    CI.getPreprocessor().getHeaderSearchInfo().AddSearchPath(DL,
                                                             /*isAngled=*/true);
  }
  ~EnzymePlugin() {}
  void HandleTranslationUnit(ASTContext &context) override {}
  bool HandleTopLevelDecl(clang::DeclGroupRef dg) override {
    using namespace clang;
    DeclGroupRef::iterator it;

    // Visitor v(CI);
    // Forcibly require emission of all libdevice
    for (it = dg.begin(); it != dg.end(); ++it) {
      // v.TraverseDecl(*it);
      // Whether a declaration is defined here is only settled once it reaches
      // the consumer, so this is where a marked declaration defined in another
      // translation unit picks up its registration global.
      registerEnzymeDeclIfNotDefinedHere(CI.getSema(), *it);
      if (auto FD = dyn_cast<FunctionDecl>(*it)) {
        if (!FD->hasAttr<clang::CUDADeviceAttr>())
          continue;

        if (!FD->getIdentifier())
          continue;
        if (!isGPUMathWrapperHeader(CI.getSourceManager(), FD->getLocation()))
          continue;

        FD->addAttr(UsedAttr::CreateImplicit(CI.getASTContext()));
      }
      if (auto FD = dyn_cast<VarDecl>(*it)) {
        HandleCXXStaticMemberVarInstantiation(FD);
      }
    }
    return true;
  }
  void HandleCXXStaticMemberVarInstantiation(clang::VarDecl *V) override {
    if (!V->getIdentifier())
      return;
    auto name = V->getName();
    if (!(name.contains("__enzyme_inactive_global") ||
          name.contains("__enzyme_shadow_global") ||
          name.contains("__enzyme_inactivefn") ||
          name.contains("__enzyme_inactivenoblockfn") ||
          name.contains("__enzyme_shouldrecompute") ||
          name.contains("__enzyme_function_like") ||
          name.contains("__enzyme_allocation_like") ||
          name.contains("__enzyme_register_gradient") ||
          name.contains("__enzyme_register_derivative") ||
          name.contains("__enzyme_register_splitderivative")))
      return;

    V->addAttr(clang::UsedAttr::CreateImplicit(CI.getASTContext()));
    return;
  }
};

// register the PluginASTAction in the registry.
static clang::FrontendPluginRegistry::Add<EnzymeAction<EnzymePlugin>>
    X("enzyme", "Enzyme Plugin");

#if LLVM_VERSION_MAJOR > 10
namespace {

bool isGlobalDecl(const Decl *D) {
  auto VD = dyn_cast<VarDecl>(D);
  return VD && VD->hasGlobalStorage();
}

/// Shared check for the registration attributes which apply to both functions
/// and global variables.
bool appertainsToFunctionOrGlobal(Sema &S, const ParsedAttr &Attr,
                                  const Decl *D) {
  if (isa<FunctionDecl>(D) || isGlobalDecl(D))
    return true;

  S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
      << Attr << " applies to functions and globals only";
  return false;
}

/// Shared implementation of the attributes which mark a declaration for Enzyme.
///
/// These lower to an annotation, which clang propagates through template
/// instantiation for us, so the attribute also applies to declarations written
/// inside a template -- where the alternative of taking the address of the
/// declaration is not possible until instantiation. FnAnnotation is used for
/// functions and VarAnnotation for variables.
///
/// Clang only emits annotations for the entities a translation unit defines,
/// so a declaration defined elsewhere additionally needs a registration global
/// to force the reference. Whether a function declarator will have a body is
/// not yet known here, as attributes are processed before the body is parsed,
/// so that is left to registerEnzymeDeclIfNotDefinedHere once the declaration
/// reaches the AST consumer.
///
/// A class member never reaches the consumer on its own, so it is registered
/// here instead, and for the same reason without knowing whether it is defined
/// in this translation unit. A member defined here therefore gets both
/// lowerings; they mark it identically, and the redundant global is consumed by
/// PreserveNVVM like any other.
ParsedAttrInfo::AttrHandling handleEnzymeMarkerAttr(Sema &S, Decl *D,
                                                    const ParsedAttr &Attr,
                                                    StringRef AttrName,
                                                    StringRef FnAnnotation,
                                                    StringRef VarAnnotation) {
  if (Attr.getNumArgs() != 0) {
    unsigned ID = S.getDiagnostics().getCustomDiagID(
        DiagnosticsEngine::Error, "'%0' attribute requires zero arguments");
    S.Diag(Attr.getLoc(), ID) << AttrName;
    return ParsedAttrInfo::AttributeNotApplied;
  }

  StringRef Annotation = isa<FunctionDecl>(D) ? FnAnnotation : VarAnnotation;
  D->addAttr(
      AnnotateAttr::Create(S.Context, Annotation, nullptr, 0, Attr.getRange()));

  if (D->getDeclContext()->isRecord())
    registerEnzymeDeclIfNotDefinedHere(S, D);
  return ParsedAttrInfo::AttributeApplied;
}

struct EnzymeFunctionLikeAttrInfo : public ParsedAttrInfo {
  EnzymeFunctionLikeAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_function_like"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_function_like"},
#else
      {ParsedAttr::AS_C2x, "enzyme_function_like"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_function_like"},
      {ParsedAttr::AS_CXX11, "enzyme::function_like"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    // This attribute appertains to functions only.
    if (!isa<FunctionDecl>(D)) {
      S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
          << Attr << "functions";
      return false;
    }
    return true;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    if (Attr.getNumArgs() != 1) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          DiagnosticsEngine::Error,
          "'enzyme_function' attribute requires a single string argument");
      S.Diag(Attr.getLoc(), ID);
      return AttributeNotApplied;
    }
    auto *Arg0 = Attr.getArgAsExpr(0);
    StringLiteral *Literal = dyn_cast<StringLiteral>(Arg0->IgnoreParenCasts());
    if (!Literal) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          DiagnosticsEngine::Error, "first argument to 'enzyme_function_like' "
                                    "attribute must be a string literal");
      S.Diag(Attr.getLoc(), ID);
      return AttributeNotApplied;
    }
    D->addAttr(AnnotateAttr::Create(
        S.Context, ("enzyme_function_like=" + Literal->getString()).str(),
        nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeFunctionLikeAttrInfo>
    X3("enzyme_function_like", "");

struct EnzymeShouldRecomputeAttrInfo : public ParsedAttrInfo {
  EnzymeShouldRecomputeAttrInfo() {
    OptArgs = 1;
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_shouldrecompute"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_shouldrecompute"},
#else
      {ParsedAttr::AS_C2x, "enzyme_shouldrecompute"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_shouldrecompute"},
      {ParsedAttr::AS_CXX11, "enzyme::shouldrecompute"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    // This attribute appertains to functions only.
    if (isa<FunctionDecl>(D))
      return true;
    if (auto VD = dyn_cast<VarDecl>(D)) {
      if (VD->hasGlobalStorage())
        return true;
    }
    S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
        << Attr << "functions and globals";
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    if (Attr.getNumArgs() != 0) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          DiagnosticsEngine::Error,
          "'enzyme_inactive' attribute requires zero arguments");
      S.Diag(Attr.getLoc(), ID);
      return AttributeNotApplied;
    }
    D->addAttr(AnnotateAttr::Create(S.Context, "enzyme_shouldrecompute",
                                    nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeShouldRecomputeAttrInfo>
    ESR("enzyme_shouldrecompute", "");

struct EnzymeInactiveAttrInfo : public ParsedAttrInfo {
  EnzymeInactiveAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_inactive"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_inactive"},
#else
      {ParsedAttr::AS_C2x, "enzyme_inactive"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_inactive"},
      {ParsedAttr::AS_CXX11, "enzyme::inactive"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    return appertainsToFunctionOrGlobal(S, Attr, D);
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    return handleEnzymeMarkerAttr(S, D, Attr, "enzyme_inactive",
                                  /*FnAnnotation*/ "enzyme_inactivefn",
                                  /*VarAnnotation*/ "enzyme_inactive");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeInactiveAttrInfo> X4("enzyme_inactive",
                                                              "");

struct EnzymeInactiveNoblockAttrInfo : public ParsedAttrInfo {
  EnzymeInactiveNoblockAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_inactive_noblock"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_inactive_noblock"},
#else
      {ParsedAttr::AS_C2x, "enzyme_inactive_noblock"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_inactive_noblock"},
      {ParsedAttr::AS_CXX11, "enzyme::inactive_noblock"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    return appertainsToFunctionOrGlobal(S, Attr, D);
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    return handleEnzymeMarkerAttr(S, D, Attr, "enzyme_inactive_noblock",
                                  /*FnAnnotation*/ "enzyme_inactivenoblockfn",
                                  /*VarAnnotation*/ "enzyme_inactive");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeInactiveNoblockAttrInfo>
    X4_nb("enzyme_inactive_noblock", "");

struct EnzymeElementwiseReadAttrInfo : public ParsedAttrInfo {
  EnzymeElementwiseReadAttrInfo() {
    OptArgs = 1;
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_elementwise_read"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_elementwise_read"},
#else
      {ParsedAttr::AS_C2x, "enzyme_elementwise_read"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_elementwise_read"},
      {ParsedAttr::AS_CXX11, "enzyme::elementwise_read"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    if (isa<FunctionDecl>(D))
      return true;
    S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
        << Attr << "functions";
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    if (Attr.getNumArgs() != 0) {
      unsigned ID = S.getDiagnostics().getCustomDiagID(
          DiagnosticsEngine::Error,
          "'enzyme_elementwise_read' attribute requires zero arguments");
      S.Diag(Attr.getLoc(), ID);
      return AttributeNotApplied;
    }
    D->addAttr(AnnotateAttr::Create(S.Context, "enzyme_elementwise_read",
                                    nullptr, 0, Attr.getRange()));
    return AttributeApplied;
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeElementwiseReadAttrInfo>
    XElemRead("enzyme_elementwise_read", "");

struct EnzymeNoFreeAttrInfo : public ParsedAttrInfo {
  EnzymeNoFreeAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_nofree"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_nofree"},
#else
      {ParsedAttr::AS_C2x, "enzyme_nofree"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_nofree"},
      {ParsedAttr::AS_CXX11, "enzyme::nofree"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    return appertainsToFunctionOrGlobal(S, Attr, D);
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    return handleEnzymeMarkerAttr(S, D, Attr, "enzyme_nofree",
                                  /*FnAnnotation*/ "enzyme_nofree",
                                  /*VarAnnotation*/ "enzyme_nofree");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeNoFreeAttrInfo> X5("enzyme_nofree",
                                                            "");

struct EnzymeNoEscapingAllocationAttrInfo : public ParsedAttrInfo {
  EnzymeNoEscapingAllocationAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_no_escaping_allocation"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_no_escaping_allocation"},
#else
      {ParsedAttr::AS_C2x, "enzyme_no_escaping_allocation"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_no_escaping_allocation"},
      {ParsedAttr::AS_CXX11, "enzyme::no_escaping_allocation"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    // This attribute appertains to functions only.
    if (isa<FunctionDecl>(D))
      return true;
    S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
        << Attr << "functions";
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    return handleEnzymeMarkerAttr(
        S, D, Attr, "enzyme_no_escaping_allocation",
        /*FnAnnotation*/ "enzyme_no_escaping_allocation",
        /*VarAnnotation*/ "enzyme_no_escaping_allocation");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeNoEscapingAllocationAttrInfo>
    XNoEscAlloc("enzyme_no_escaping_allocation", "");

struct EnzymeSparseAccumulateAttrInfo : public ParsedAttrInfo {
  EnzymeSparseAccumulateAttrInfo() {
    OptArgs = 1;
    // GNU-style __attribute__(("example")) and C++/C2x-style [[example]] and
    // [[plugin::example]] supported.
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_sparse_accumulate"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_sparse_accumulate"},
#else
      {ParsedAttr::AS_C2x, "enzyme_sparse_accumulate"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_sparse_accumulate"},
      {ParsedAttr::AS_CXX11, "enzyme::sparse_accumulate"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    // This attribute appertains to functions only.
    if (isa<FunctionDecl>(D))
      return true;
    S.Diag(Attr.getLoc(), diag::warn_attribute_wrong_decl_type_str)
        << Attr << "functions";
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    return handleEnzymeMarkerAttr(S, D, Attr, "enzyme_sparse_accumulate",
                                  /*FnAnnotation*/ "enzyme_sparse_accumulate",
                                  /*VarAnnotation*/ "enzyme_sparse_accumulate");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeSparseAccumulateAttrInfo>
    SparseX("enzyme_sparse_accumulate", "");

struct EnzymeNoTypeAnalysisAttrInfo : public ParsedAttrInfo {
  EnzymeNoTypeAnalysisAttrInfo() {
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_notypeanalysis"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_notypeanalysis"},
#else
      {ParsedAttr::AS_C2x, "enzyme_notypeanalysis"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_notypeanalysis"},
      {ParsedAttr::AS_CXX11, "enzyme::notypeanalysis"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    return appertainsToFunctionOrGlobal(S, Attr, D);
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    // For now enzyme::notypeanalysis corresponds to the internal attribute
    // enzyme_ta_norecur
    return handleEnzymeMarkerAttr(S, D, Attr, "enzyme_notypeanalysis",
                                  /*FnAnnotation*/ "enzyme_ta_norecur",
                                  /*VarAnnotation*/ "enzyme_ta_norecur");
  }
};

static ParsedAttrInfoRegistry::Add<EnzymeNoTypeAnalysisAttrInfo>
    enzyme_notypeanalysis("enzyme_notypeanalysis", "");

} // namespace

/// Emit a used `__enzyme_shadow_global_<name>` pair `{&VD, &Shadow}` in each
/// translation unit that sees the attribute.
static void registerEnzymeShadowGlobal(Sema &S, VarDecl *VD, VarDecl *Shadow) {
  ASTContext &AST = S.getASTContext();
  SourceLocation Loc = VD->getLocation();

  DeclContext *DeclCtx = VD->getDeclContext();
  for (DeclContext *CurrentCtx = DeclCtx; CurrentCtx;
       CurrentCtx = CurrentCtx->getParent()) {
    if (CurrentCtx->isRecord())
      DeclCtx = CurrentCtx->getParent();
  }

  auto AddressOf = [&](VarDecl *TargetDecl) -> Expr * {
    QualType TargetType = TargetDecl->getType();
    DeclRefExpr *DeclRef = DeclRefExpr::Create(
        AST, NestedNameSpecifierLoc(), Loc, TargetDecl,
        /*RefersToEnclosingVariableOrCapture=*/false, Loc, TargetType,
        ExprValueKind::VK_LValue, TargetDecl, /*TemplateArgs=*/nullptr);
    UnaryOperator *Address = UnaryOperator::Create(
        AST, DeclRef, UnaryOperatorKind::UO_AddrOf,
        AST.getPointerType(TargetType), ExprValueKind::VK_PRValue,
        clang::ExprObjectKind::OK_Ordinary, Loc, /*CanOverflow=*/false,
        FPOptionsOverride());
    return ImplicitCastExpr::Create(
        AST, AST.VoidPtrTy, CastKind::CK_BitCast, Address,
        /*BasePath=*/nullptr, ExprValueKind::VK_PRValue, FPOptionsOverride());
  };
  Expr *Pair[] = {AddressOf(VD), AddressOf(Shadow)};
  auto *Init = cast<InitListExpr>(S.ActOnInitList(Loc, Pair, Loc).get());
  QualType PairArrayType =
      AST.getConstantArrayType(AST.VoidPtrTy, llvm::APInt(32, 2), nullptr,
#if LLVM_VERSION_MAJOR >= 18
                               ArraySizeModifier::Normal,
#else
                               ArrayType::Normal,
#endif
                               0);
  Init->setType(PairArrayType);

  llvm::SmallString<64> GlobalName("__enzyme_shadow_global_");
  GlobalName += VD->getQualifiedNameAsString();
  IdentifierInfo &Id = AST.Idents.get(GlobalName);
  VarDecl *RegistrationVar = VarDecl::Create(
      AST, DeclCtx, Loc, Loc, &Id, PairArrayType, /*TInfo=*/nullptr, SC_None);
  RegistrationVar->setStorageClass(SC_PrivateExtern);
  RegistrationVar->addAttr(clang::UsedAttr::CreateImplicit(AST));
  RegistrationVar->setInit(Init);
  S.MarkVariableReferenced(Loc, RegistrationVar);
  S.getASTConsumer().HandleTopLevelDecl(DeclGroupRef(RegistrationVar));
}

namespace {

/// Declares a global variable (or an array with one element per vector lane) as
/// the shadow of another global variable.
struct EnzymeShadowAttrInfo : public ParsedAttrInfo {
  EnzymeShadowAttrInfo() {
    OptArgs = 1;
    static constexpr Spelling S[] = {
      {ParsedAttr::AS_GNU, "enzyme_shadow"},
#if LLVM_VERSION_MAJOR > 17
      {ParsedAttr::AS_C23, "enzyme_shadow"},
#else
      {ParsedAttr::AS_C2x, "enzyme_shadow"},
#endif
      {ParsedAttr::AS_CXX11, "enzyme_shadow"},
      {ParsedAttr::AS_CXX11, "enzyme::shadow"}
    };
    Spellings = S;
  }

  bool diagAppertainsToDecl(Sema &S, const ParsedAttr &Attr,
                            const Decl *D) const override {
    if (isGlobalDecl(D))
      return true;
    // warn_attribute_wrong_decl_type_str takes different arguments across
    // Clang versions.
    unsigned ID = S.getDiagnostics().getCustomDiagID(
        DiagnosticsEngine::Warning,
        "'enzyme_shadow' attribute only applies to global variables");
    S.Diag(Attr.getLoc(), ID);
    return false;
  }

  AttrHandling handleDeclAttribute(Sema &S, Decl *D,
                                   const ParsedAttr &Attr) const override {
    auto EmitError = [&](StringRef Message) {
      unsigned ID =
          S.getDiagnostics().getCustomDiagID(DiagnosticsEngine::Error, "%0");
      S.Diag(Attr.getLoc(), ID) << Message;
      return AttributeNotApplied;
    };
    if (Attr.getNumArgs() != 1) {
      // Clang drops plugin [[...]] arguments before Clang 18 and in scoped
      // spellings such as [[enzyme::shadow(x)]].
      return EmitError("'enzyme_shadow' attribute requires the global variable "
                       "holding the shadow as its argument, as in "
                       "__attribute__((enzyme_shadow(x_shadow)))");
    }
    auto *VD = cast<VarDecl>(D);
    VarDecl *Shadow = nullptr;
    if (Attr.isArgIdent(0)) {
      // Plain identifier arguments reach plugin attributes unresolved.
      IdentifierLoc *IdentArg = Attr.getArgAsIdent(0);
#if LLVM_VERSION_MAJOR >= 21
      IdentifierInfo *Ident = IdentArg->getIdentifierInfo();
      SourceLocation IdentLoc = IdentArg->getLoc();
#else
      IdentifierInfo *Ident = IdentArg->Ident;
      SourceLocation IdentLoc = IdentArg->Loc;
#endif
      Shadow = dyn_cast_or_null<VarDecl>(S.LookupSingleName(
          S.getCurScope(), Ident, IdentLoc, Sema::LookupOrdinaryName));
    } else if (auto *DeclRef = dyn_cast<DeclRefExpr>(
                   Attr.getArgAsExpr(0)->IgnoreParenImpCasts())) {
      Shadow = dyn_cast<VarDecl>(DeclRef->getDecl());
    }
    if (!Shadow || !Shadow->hasGlobalStorage())
      return EmitError(
          "the argument of 'enzyme_shadow' must be a global variable");
    if (VD->getType()->isDependentType() ||
        Shadow->getType()->isDependentType())
      return EmitError("'enzyme_shadow' does not support templated globals");

    ASTContext &AST = S.getASTContext();
    QualType GlobalType = VD->getType();
    QualType ShadowType = Shadow->getType();
    bool Matches = AST.hasSameUnqualifiedType(GlobalType, ShadowType);
    if (!Matches) {
      if (const ConstantArrayType *ArrayType =
              AST.getAsConstantArrayType(ShadowType))
        Matches =
            AST.hasSameUnqualifiedType(GlobalType, ArrayType->getElementType());
    }
    if (!Matches)
      return EmitError("the shadow given to 'enzyme_shadow' must have the type "
                       "of the global, or be an array of that type (one "
                       "element per vector lane)");

    // Avoid emitting duplicate pairs on redeclarations.
    for (VarDecl *Redecl : VD->redecls()) {
      if (Redecl == VD)
        continue;
      for (const auto *Annot : Redecl->specific_attrs<AnnotateAttr>()) {
        if (Annot->getAnnotation() == "enzyme_shadow")
          return AttributeApplied;
      }
    }
    D->addAttr(AnnotateAttr::Create(S.Context, "enzyme_shadow", nullptr, 0,
                                    Attr.getRange()));
    registerEnzymeShadowGlobal(S, VD, Shadow);
    return AttributeApplied;
  }
};

} // namespace

static ParsedAttrInfoRegistry::Add<EnzymeShadowAttrInfo>
    EnzymeShadowAttr("enzyme_shadow", "");

#endif
