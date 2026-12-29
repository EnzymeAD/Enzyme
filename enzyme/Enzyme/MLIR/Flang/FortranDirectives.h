//===- FortranDirectives.h - !$enzyme directives ----------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_MLIR_IMPLEMENTATIONS_FORTRANDIRECTIVES_H
#define ENZYME_MLIR_IMPLEMENTATIONS_FORTRANDIRECTIVES_H

#include "llvm/ADT/StringRef.h"

#include <memory>
#include <string>

namespace mlir {
class Pass;
namespace enzyme {
/// Creates the pass that turns the !$enzyme directives, which flang lowers
/// onto their subject as `enzyme.<keyword>` attributes, into the registrations
/// and function attributes Enzyme reads.
std::unique_ptr<Pass> createFortranDirectivesPass();
void registerFortranDirectivesPass();

/// The name of the attribute that carries the directive `keyword` on its
/// subject: a unit attribute, the dictionary of its arguments, or an array of
/// the argument dictionaries of repeated directives that disagree.
std::string directiveAttrName(llvm::StringRef keyword);

/// Claims the !$enzyme directives with flang's plugin directives and adds
/// the enzyme-fortran-directives pass to flang's pipeline.
void registerFlangEnzymeDirectives();
} // namespace enzyme
} // namespace mlir

#endif // ENZYME_MLIR_IMPLEMENTATIONS_FORTRANDIRECTIVES_H
