//===- SiteImage.h - what a strategy is materialized in -------------------===//
//
// Part of the Enzyme Project, under the Apache License v2.0 with LLVM
// Exceptions. See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A unit rewrites a site through an image of it: the site itself, or a copy of
// its function that a strategy is priced in and that is then erased.
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_CORE_SITE_IMAGE_H
#define POSEIDON_CORE_SITE_IMAGE_H

#include "Core/FPNode.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>

namespace llvm {
class Function;
class Value;
} // namespace llvm

namespace poseidon {

struct SiteState;

/// The site, or a copy of it, with the values, nodes and subgraphs of the
/// site's state in it.
class SiteImage {
public:
  /// The site itself.
  explicit SiteImage(SiteState &Site) : Site(Site) {}
  /// A copy of the site's function as it stands, erased with the image.
  static SiteImage copyOf(SiteState &Site);
  SiteImage(SiteImage &&) = default;
  ~SiteImage();

  /// Whether this is the site itself.
  bool isSite() const { return !Copy; }
  /// The function rewritten here.
  llvm::Function &function() const;
  /// The site's function, which its callers and its record name.
  llvm::Function &siteFunction() const;
  /// The expression graph over function().
  FPGraph &graph();
  /// The subgraphs of the site, in its order.
  llvm::MutableArrayRef<Subgraph> subgraphs();
  /// The image of `SG`, a subgraph of the site.
  Subgraph &of(const Subgraph &SG);
  /// The image of `V`, a value of the site as it stood when it was copied.
  llvm::Value *of(llvm::Value *V) const;
  /// The image of `N`, the node of a value of the site.
  FPLLValue *of(FPLLValue *N) const;

private:
  struct CopyState {
    llvm::Function *F = nullptr;
    FPGraph Graph;
    llvm::SmallVector<Subgraph, 1> Subgraphs;
    llvm::DenseMap<llvm::Value *, llvm::Value *> Values;
    llvm::DenseMap<const FPNode *, FPNode *> Nodes;
  };
  SiteState &Site;
  std::unique_ptr<CopyState> Copy;
};

} // namespace poseidon
#endif // POSEIDON_CORE_SITE_IMAGE_H
