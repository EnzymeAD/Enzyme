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
//===----------------------------------------------------------------------===//

#ifndef ENZYME_THINLTO_IMPORT_H
#define ENZYME_THINLTO_IMPORT_H

#include "PassUtils.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/PassManager.h"

// Enzyme defers differentiation to the ThinLTO post-link from LLVM 20 on.
#if LLVM_VERSION_MAJOR >= 20

/// At ThinLTO pre-link, asks the thin link to import the functions that
/// __enzyme_* calls differentiate. At ThinLTO post-link, keeps the bodies of
/// the imported ones until Enzyme has run.
class EnzymeThinLTOImportPass final
    : public PassParent<EnzymeThinLTOImportPass> {
  friend PassParent<EnzymeThinLTOImportPass>;
  bool PostLink;
  static llvm::AnalysisKey Key;

public:
  explicit EnzymeThinLTOImportPass(bool PostLink) : PostLink(PostLink) {}
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};

#endif // LLVM_VERSION_MAJOR >= 20

#endif // ENZYME_THINLTO_IMPORT_H
