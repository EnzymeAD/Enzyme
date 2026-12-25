//===- SiteFormats.h - the cheapest formats of a whole site ---------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// FP64 or FP32 for every operation of a site at once. The cost of an
// assignment is the operations' prices plus a conversion for each value read
// in the other format; its error is, to first order, a sum over the roundings
// it makes (RelativeError.h). At a given price of error the cheapest
// assignment is then a minimum cut of a graph over the site's values.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_TECHNIQUES_PRECISION_SITE_FORMATS_H
#define POSEIDON_TECHNIQUES_PRECISION_SITE_FORMATS_H

#include "Core/FPNode.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Error.h"

#include <vector>

namespace poseidon {

class Session;
struct SiteState;

class SiteFormats {
public:
  /// The site `Site`, whose block `BB` ran `RunsOf(BB)` times.
  static llvm::Expected<SiteFormats>
  of(Session &S, SiteState &Site,
     llvm::function_ref<double(const llvm::BasicBlock *)> RunsOf);

  /// An assignment: the operations in FP32, and its cost and error in the
  /// graph's terms.
  struct Assignment {
    llvm::SetVector<FPLLValue *> Narrow;
    double Cost = 0.0, Error = 0.0;
  };
  /// The assignment that minimizes Cost + ErrorPrice x Error.
  Assignment cheapest(double ErrorPrice) const;

private:
  // What has a format: an operation, a PHI, select or comparison, a local
  // array. FP32 throughout costs `Narrow` and errs by `Error`, FP64 costs
  // `Wide`.
  struct Item {
    FPLLValue *Op = nullptr;
    double Wide = 0.0, Narrow = 0.0, Error = 0.0;
    bool Fixed = false;
  };
  // A value, given by the item `From` and read by the items `To`, each kFP64
  // for code whose format stays. One reader in FP32 of a value in FP64 costs
  // `Trunc` and errs by `Error`, or by the reads' own errors `ReadErrors`, +inf
  // for one that cannot be; one
  // in FP64 of a value in FP32 costs `Ext`.
  static constexpr int kFP64 = -1;
  struct Flow {
    int From = kFP64;
    llvm::SmallVector<int, 4> To;
    llvm::SmallVector<double, 4> ReadErrors;
    double Trunc = 0.0, Ext = 0.0, Error = 0.0;
  };

  std::vector<Item> Items;
  std::vector<Flow> Flows;
};

} // namespace poseidon
#endif // POSEIDON_TECHNIQUES_PRECISION_SITE_FORMATS_H
