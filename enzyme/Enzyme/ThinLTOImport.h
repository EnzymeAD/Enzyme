//===- ThinLTOImport.h - Bring functions to differentiate into ThinLTO ----===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Under ThinLTO, Enzyme differentiates in each post-link backend, which only
// sees its own module plus the functions the thin link imported into it. The
// function importer follows call edges of the module summary, but a function
// passed to __enzyme_autodiff is only referenced, so it is never imported.
//
// The pre-link half of this pass asks for those functions: it adds an anchor
// function whose function_entry_count metadata lists their GUIDs, which the
// module summary turns into critical call edges (the mechanism sample PGO uses
// to replay its profiled imports). The post-link half drops the anchor and
// makes the imported functions internal, as available_externally bodies are
// dropped before Enzyme runs.
//
// Linking a declaration against its definition keeps neither the metadata
// PreserveNVVM lowered onto the declaration nor a registration global that
// nothing references, so a custom rule or __enzyme_inactivefn in an object
// file that only declares the function would be lost. Early in the pre-link,
// such a module packs those registration globals into its registry, a function
// that the modules with __enzyme_* calls import alongside the functions to
// differentiate and unpack at post-link.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_THINLTO_IMPORT_H
#define ENZYME_THINLTO_IMPORT_H

#include "PassUtils.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/PassManager.h"

// Enzyme defers differentiation to the ThinLTO post-link from LLVM 20 on.
#if LLVM_VERSION_MAJOR >= 20

/// At ThinLTO pre-link, packs the registry and asks the thin link to import
/// the functions that __enzyme_* calls differentiate. At ThinLTO post-link,
/// unpacks the registries and keeps the bodies of the imported functions until
/// Enzyme has run.
class EnzymeThinLTOImportPass final
    : public PassParent<EnzymeThinLTOImportPass> {
  friend PassParent<EnzymeThinLTOImportPass>;

public:
  enum class Step {
    /// Early in the pre-link, before unused declarations are dropped.
    PackRegistry,
    /// Early in a full LTO pre-link: marks the shadows the program defines by
    /// name, so the link still tells them from static variables.
    KeepShadows,
    /// Early in a full LTO link: keeps the globals with a shadow of the program
    /// whole until Enzyme runs.
    KeepShadowedGlobals,
    /// At the end of the pre-link.
    RequestImports,
    /// Early in the post-link.
    LocalizeImports,
    /// Early in a post-link that differentiates while the imported bodies are
    /// still available_externally: unpacks the registries, drops the anchor
    /// and the imported bodies that call __enzyme_*, without internal copies.
    UnpackRegistry,
  };

private:
  Step S;
  static llvm::AnalysisKey Key;

public:
  explicit EnzymeThinLTOImportPass(Step S) : S(S) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

/// Lets optimizations change the globals again that the pre-Enzyme steps of
/// EnzymeThinLTOImportPass kept whole for their shadows. Returns whether there
/// were any.
bool releaseShadowedGlobals(llvm::Module &M);

#endif // LLVM_VERSION_MAJOR >= 20

#endif // ENZYME_THINLTO_IMPORT_H
