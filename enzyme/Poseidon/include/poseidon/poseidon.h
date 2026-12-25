//===- poseidon.h - Mark code for Poseidon to optimize ----------*- C++ -*-===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_POSEIDON_H
#define POSEIDON_POSEIDON_H

/// Marks the function it precedes for Poseidon to optimize.
#define POSEIDON_OPTIMIZE __attribute__((annotate("poseidon")))

#endif // POSEIDON_POSEIDON_H
