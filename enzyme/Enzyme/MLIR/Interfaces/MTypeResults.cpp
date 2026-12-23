//===- MTypeResults.cpp - Type facts for MLIR activity analysis -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// MTypeResults answers the activity analysis's questions about what a value
// holds. Nothing is inferred: every answer is read off the value's type, which
// is exact where the type says what a value holds and Unknown elsewhere.
//
//===----------------------------------------------------------------------===//

#include "EnzymeLogic.h"

#include "Dialect/Ops.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"

using namespace mlir;
using namespace mlir::enzyme;

MTypeTree MTypeResults::query(Value val) const {
  // TODO: cache the tree per type in a DenseMap<Type, MTypeTree> once
  // building it is more than a few isa checks.
  MTypeTree tree;
  return tree;
}

MConcreteType MTypeResults::intType(size_t num, Value val, bool errIfNotFound,
                                    bool pointerIntSame) const {
  if (isa<IntegerType, IndexType>(val.getType()))
    return BaseType::Integer;
  if (errIfNotFound)
    llvm_unreachable("MTypeResults::intType: could not deduce the type of the "
                     "value from its MLIR type");
  return BaseType::Unknown;
}

MConcreteType MTypeResults::firstPointer(size_t num, Value val,
                                         bool errIfNotFound,
                                         bool pointerIntSame) const {
  if (errIfNotFound)
    llvm_unreachable("MTypeResults::firstPointer: could not deduce the pointee "
                     "type of the value from its MLIR type");
  return BaseType::Unknown;
}

/// Returns whether a value of `type` may be or contain a pointer.
static bool typeMayContainPointer(Type type) {
  if (isa<FloatType, IntegerType, IndexType, NoneType, TokenType,
          LLVM::LLVMVoidType>(type))
    return false;
  if (auto complexTy = dyn_cast<ComplexType>(type))
    return typeMayContainPointer(complexTy.getElementType());
  if (auto vecTy = dyn_cast<VectorType>(type))
    return typeMayContainPointer(vecTy.getElementType());
  if (auto tensorTy = dyn_cast<TensorType>(type))
    return typeMayContainPointer(tensorTy.getElementType());
  if (auto arrTy = dyn_cast<LLVM::LLVMArrayType>(type))
    return typeMayContainPointer(arrTy.getElementType());
  if (auto structTy = dyn_cast<LLVM::LLVMStructType>(type)) {
    if (structTy.isOpaque())
      return true;
    return llvm::any_of(structTy.getBody(), typeMayContainPointer);
  }
  if (auto tupleTy = dyn_cast<TupleType>(type))
    return llvm::any_of(tupleTy.getTypes(), typeMayContainPointer);
  return true;
}

bool MTypeResults::anyPointer(Value val) const {
  MConcreteType dt = query(val)[{-1}];
  if (dt != BaseType::Anything && dt != BaseType::Unknown)
    return dt == BaseType::Pointer;
  return typeMayContainPointer(val.getType());
}

/// Builds the node of the entries in [begin, end), which share their first
/// `depth` offsets: its type is that of the entry of exactly `depth` offsets,
/// if any, and its subtrees group the longer entries by their next offset.
static TypeTreeAttr getTypeTreeNode(
    MLIRContext *context, MTypeTree::ConcreteTypeMapType::const_iterator begin,
    MTypeTree::ConcreteTypeMapType::const_iterator end, size_t depth) {
  BaseType kind = BaseType::Unknown;
  Type floatType;
  // The mapping orders an entry before its extensions.
  if (begin != end && begin->first.size() == depth) {
    kind = begin->second.SubTypeEnum;
    floatType = begin->second.isFloat();
    ++begin;
  }
  SmallVector<int64_t> offsets;
  SmallVector<TypeTreeAttr> subtrees;
  while (begin != end) {
    int offset = begin->first[depth];
    auto groupEnd = std::find_if(begin, end, [&](const auto &entry) {
      return entry.first[depth] != offset;
    });
    if (TypeTreeAttr subtree =
            getTypeTreeNode(context, begin, groupEnd, depth + 1)) {
      offsets.push_back(offset);
      subtrees.push_back(subtree);
    }
    begin = groupEnd;
  }
  if (kind == BaseType::Unknown && subtrees.empty())
    return {};
  return TypeTreeAttr::get(context, kind, floatType, offsets, subtrees);
}

TypeTreeAttr mlir::enzyme::getTypeTreeAttr(MLIRContext *context,
                                           const MTypeTree &tree) {
  const MTypeTree::ConcreteTypeMapType &mapping = tree.getMapping();
  return getTypeTreeNode(context, mapping.begin(), mapping.end(),
                         /*depth=*/0);
}

MTypeTree mlir::enzyme::pointerTo(MTypeTree pointee) {
  pointee.insert({}, BaseType::Pointer);
  return pointee.Only(-1, nullptr);
}

MTypeTree mlir::enzyme::everywhere(MConcreteType type) {
  return MTypeTree(type).Only(-1, nullptr);
}
