//===- Narrowing.h - shared staging after a precision change --------------===//
//
//                             Enzyme Project
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Narrowing of FP64 values staged through shared (addrspace(3)) memory once a
// precision change narrows the arithmetic that reads them. Pricing and
// materialization apply the same narrowings in the same order, through
// narrowSharedStaging, so that a candidate is charged for the traffic the
// emitted kernel performs.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_NARROWING_H
#define POSEIDON_TECHNIQUES_PRECISION_NARROWING_H

#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Function.h"

namespace poseidon {

class Session;
struct Options;
struct Subgraph;

/// The formats narrowSharedStaging gives a buffer that reaches the site as a
/// parameter. The emitted site takes Both; a pricing clone takes one, because
/// narrowing an expansion's operand buffer to one float zeroes its `lo`
/// component and prices the expansion as free.
enum class ParamNarrowing { Both, FP32, Pairs };

/// Narrows each shared buffer of F after a precision change: to FP32 if every
/// reader of a staged value rounds it to FP32 or compares it against zero, to
/// df64 pairs if every one splits it into a pair or compares it against zero. A
/// buffer the launch also accesses outside the site, or that F accesses in a
/// way the narrowing does not rewrite, stays as it is. `Proxy` is the function
/// the site arguments were recorded against: F at materialization, the site
/// function when pricing a clone.
void narrowSharedStaging(Session &S, llvm::Function &F, llvm::Function &Proxy,
                         ParamNarrowing param);

/// Under -poseidon-subgraph-merge-staging, merges every group of the
/// subgraphs of F that touch a common staging buffer (a pointer argument or an
/// addrspace(3) global reached by a load feeding the subgraph or a store
/// consuming it) into one, so that the tier of its precision unit is the
/// buffer's.
void mergeSharedStagingSubgraphs(const Options &O, llvm::Function &F,
                                 llvm::SmallVectorImpl<Subgraph> &subgraphs);

} // namespace poseidon
#endif // POSEIDON_TECHNIQUES_PRECISION_NARROWING_H
