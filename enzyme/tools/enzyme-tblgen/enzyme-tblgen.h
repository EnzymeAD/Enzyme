//===- enzyme-tblgen.h - Top-Level TableGen headers for Enzyme ------------===//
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
#ifndef ENZYME_TBLGEN_H
#define ENZYME_TBLGEN_H 1

#include <llvm/TableGen/Record.h>

enum ActionType {
  MLIRDerivatives,
  CallDerivatives,
  InstDerivatives,
  BinopDerivatives,
  IntrDerivatives,
  GenBlasDerivatives,
  UpdateBlasDecl,
  UpdateBlasTA,
  GenBlasDiffUse,
  GenHeaderVariables,
};

/// When Enable is set, wraps the code emitted for one pattern in an
/// `#if LLVM_VERSION_MAJOR` block if the pattern sets minVer or maxVer (0
/// leaves a bound open), and closes the block when it goes out of scope.
class LLVMVersionGuard {
  llvm::raw_ostream &OS;
  bool Active = false;

public:
  LLVMVersionGuard(llvm::raw_ostream &OS, const llvm::Record *Pattern,
                   bool Enable = true)
      : OS(OS) {
    if (!Enable)
      return;
    int64_t MinVer = Pattern->getValueAsInt("minVer");
    int64_t MaxVer = Pattern->getValueAsInt("maxVer");
    if (MinVer == 0 && MaxVer == 0)
      return;
    Active = true;
    OS << "#if ";
    if (MinVer != 0)
      OS << "LLVM_VERSION_MAJOR >= " << MinVer;
    if (MinVer != 0 && MaxVer != 0)
      OS << " && ";
    if (MaxVer != 0)
      OS << "LLVM_VERSION_MAJOR <= " << MaxVer;
    OS << "\n";
  }
  ~LLVMVersionGuard() {
    if (Active)
      OS << "#endif\n";
  }
};

void emitDiffUse(const llvm::RecordKeeper &recordKeeper, llvm::raw_ostream &os,
                 ActionType intrinsic);

#endif
