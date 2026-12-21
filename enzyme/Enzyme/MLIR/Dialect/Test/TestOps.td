//===- TestOps.td - Test dialect for Enzyme MLIR tests -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines a dialect holding operations that exist only to exercise
// Enzyme MLIR functionality in lit tests.
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_MLIR_DIALECT_TEST_TESTOPS_TD
#define ENZYME_MLIR_DIALECT_TEST_TESTOPS_TD

include "mlir/IR/OpBase.td"

def Test_Dialect : Dialect {
  let name = "test";
  let summary = "Operations used only by Enzyme MLIR tests";
  let cppNamespace = "::mlir::enzyme::test";
}

class Test_Op<string mnemonic, list<Trait> traits = []>
    : Op<Test_Dialect, mnemonic, traits>;

def Test_RecvOp : Test_Op<"recv"> {
  let summary = "Receives a value from another process";
  let description = [{
    Returns a value received from another process with message tag `tag`. The
    received value does not depend on `tag`, so its activity cannot be derived
    from the activity of the operands.
  }];
  let arguments = (ins I32:$tag);
  let results = (outs AnyFloat:$result);
  let assemblyFormat = "$tag attr-dict `:` functional-type($tag, $result)";
}

#endif // ENZYME_MLIR_DIALECT_TEST_TESTOPS_TD
