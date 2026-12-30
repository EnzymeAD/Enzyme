//===- TestDialect.h - Test dialect for Enzyme MLIR tests -------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_MLIR_DIALECT_TEST_TESTDIALECT_H
#define ENZYME_MLIR_DIALECT_TEST_TESTDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"

#include "Dialect/Test/TestOpsDialect.h.inc"

#define GET_OP_CLASSES
#include "Dialect/Test/TestOps.h.inc"

#endif // ENZYME_MLIR_DIALECT_TEST_TESTDIALECT_H
