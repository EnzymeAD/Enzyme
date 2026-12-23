//===- FIRTypeAnnotations.cpp - Fortran types for LLVM Enzyme -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Carries the type information that FIR has and LLVM IR lacks to Enzyme's
// LLVM-level type analysis, which already reads `!enzyme_type` metadata on
// globals and allocas (the layout of their memory) and `"enzyme_type"`
// attributes on function arguments.
//
// The enzyme-fir-type-annotations pass runs at flang's FIROptLast extension
// point, while FIR still knows the Fortran types (and the declares still name
// the COMMON storage of each variable), and attaches `enzyme.type` (an
// #enzyme.type_tree) to the operations that survive code generation. The
// translation of the enzyme dialect (Target/EnzymeToLLVMIRTranslation.cpp)
// turns them into that metadata when flang translates to
// LLVM IR. FlangEnzymeMLIR runs it in flang (FlangEnzymeMLIRPlugin.cpp).
// Nothing here needs a change to flang.
//
// Annotated are only the objects whose untyped copies Enzyme cannot otherwise
// type (MITgcm's tutorial_tracer_adjsens needs COMMON blocks and local
// variables, OpenAD's ShallowWater module variables), and the descriptors of
// dummy arguments:
//   - COMMON blocks: the scalar type at each member offset, from all the
//     declares of the unit, if they lay out all of the block and agree.
//     This types, e.g., a memset that memcpyopt fused from the stores to
//     adjacent members.
//   - Other globals of a REAL or COMPLEX scalar or array, e.g. module
//     variables: that type at every offset. This types, e.g., a memcpy
//     between two module arrays.
//   - Local variables. flang's conversion of fir.alloca to LLVM keeps only
//     its bindc_name, so `enzyme.type` cannot go on it: the function lists
//     the types of its locals by their uniq_name instead
//     (`flang_enzyme.local_types`), and the pass sets that as the bindc_name
//     of each listed alloca. The translation of the attribute hands each
//     entry to the translation of `enzyme.type` on the alloca of that name.
//   - Dummy arguments passed by descriptor: the layout of the descriptor (an
//     `"enzyme_type"` attribute on the argument), which follows from the
//     declared type alone. Not the type of the data it describes, which may
//     be part of a larger object of other types.
//   - Loads and stores of REAL and COMPLEX values: the type of the bytes they
//     access (`enzyme.truetype`, translated to `!enzyme_truetype`). This
//     types the element accesses of memory that has no layout above, e.g.
//     explicit-shape dummy arrays and members of mixed or large COMMON
//     blocks, without saying anything about the rest of that memory.
//
//===----------------------------------------------------------------------===//

#include "Flang/FIRTypeAnnotations.h"

#include "Dialect/Dialect.h"
#include "Dialect/Ops.h"
#include "Interfaces/EnzymeLogic.h"
#include "Target/EnzymeToLLVMIRTranslation.h"

#include "flang/Common/ISO_Fortran_binding_wrapper.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "flang/Optimizer/Support/InternalNames.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/LLVMTranslationInterface.h"
#include "mlir/Target/LLVMIR/ModuleTranslation.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/CommandLine.h"

#include <cstddef>
#include <map>
#include <optional>

using namespace mlir;

//===----------------------------------------------------------------------===//
// Type trees
//===----------------------------------------------------------------------===//

using enzyme::everywhere;
using enzyme::MConcreteType;
using enzyme::MTypeTree;
using enzyme::pointerTo;

//===----------------------------------------------------------------------===//
// Local variables
//===----------------------------------------------------------------------===//

namespace {
/// Holds `flang_enzyme.local_types`, the attribute of a function that types
/// its local variables by name, and its translation to LLVM IR.
class FlangEnzymeDialect : public Dialect {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FlangEnzymeDialect)

  explicit FlangEnzymeDialect(MLIRContext *ctx);
  static StringRef getDialectNamespace() { return "flang_enzyme"; }
  /// {name = [type tree, size in bytes or -1 if not constant]}.
  static StringRef getLocalTypesAttrName() {
    return "flang_enzyme.local_types";
  }
};

struct LocalTypesTranslation : public LLVMTranslationDialectInterface {
  using LLVMTranslationDialectInterface::LLVMTranslationDialectInterface;

  /// Translates `enzyme.type` on each alloca of the function that is a listed
  /// local of the listed size. Amended after the body of the function is
  /// translated, so the allocas are mapped.
  LogicalResult
  amendOperation(Operation *op, ArrayRef<llvm::Instruction *> instructions,
                 NamedAttribute attribute,
                 LLVM::ModuleTranslation &moduleTranslation) const final {
    if (attribute.getName() != FlangEnzymeDialect::getLocalTypesAttrName())
      return success();
    auto locals = dyn_cast<DictionaryAttr>(attribute.getValue());
    if (!locals)
      return op->emitError() << attribute.getName() << " must be a dictionary";
    MLIRContext *ctx = op->getContext();
    auto *enzymeDialect = ctx->getLoadedDialect<enzyme::EnzymeDialect>();
    auto *enzymeTranslation =
        enzymeDialect
            ? enzymeDialect
                  ->getRegisteredInterface<LLVMTranslationDialectInterface>()
            : nullptr;
    if (!enzymeTranslation)
      return op->emitError() << attribute.getName()
                             << " needs the translation of the enzyme dialect";
    auto typeName =
        StringAttr::get(ctx, enzyme::EnzymeDialect::getTypeTreeAttrName());
    WalkResult result = op->walk([&](LLVM::AllocaOp alloca) {
      auto name = alloca->getAttrOfType<StringAttr>("bindc_name");
      auto entry = name ? locals.getAs<ArrayAttr>(name) : ArrayAttr();
      if (!entry || entry.size() != 2)
        return WalkResult::advance();
      auto tree = dyn_cast<enzyme::TypeTreeAttr>(entry[0]);
      auto bytes = dyn_cast<IntegerAttr>(entry[1]);
      auto *inst = dyn_cast_or_null<llvm::AllocaInst>(
          moduleTranslation.lookupValue(alloca.getResult()));
      if (!tree || !bytes || !inst)
        return WalkResult::advance();
      // The pass keys a local on its uniq_name. As a check, only an alloca of
      // the listed size is the listed local.
      std::optional<llvm::TypeSize> size =
          inst->getAllocationSize(inst->getDataLayout());
      int64_t expected = bytes.getInt();
      if (expected >= 0 ? (!size || size->isScalable() ||
                           (int64_t)size->getFixedValue() != expected)
                        : size.has_value())
        return WalkResult::advance();
      if (failed(enzymeTranslation->amendOperation(
              alloca, {inst}, NamedAttribute(typeName, tree),
              moduleTranslation)))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
  }
};
} // namespace

FlangEnzymeDialect::FlangEnzymeDialect(MLIRContext *ctx)
    : Dialect(getDialectNamespace(), ctx, TypeID::get<FlangEnzymeDialect>()) {
  addInterfaces<LocalTypesTranslation>();
}

//===----------------------------------------------------------------------===//
// FIR types
//===----------------------------------------------------------------------===//

// The concrete type and size in bytes of a scalar Fortran type, if it has
// one. The size is the distance between two array elements.
static std::optional<std::pair<MConcreteType, int64_t>>
scalarType(Type ty, const DataLayout &dl) {
  // REAL(2), REAL(3), REAL(4), REAL(8) and REAL(16). REAL(10) (x87 extended
  // precision) is left alone: its 10 bytes are padded to a size that depends
  // on the target.
  if (auto ft = dyn_cast<FloatType>(ty)) {
    if (!(ft.isF16() || ft.isBF16() || ft.isF32() || ft.isF64() || ft.isF128()))
      return std::nullopt;
    return std::make_pair(MConcreteType(ft), (int64_t)ft.getWidth() / 8);
  }
  // INTEGER of any kind is an iN of the kind's bytes. Enzyme's Integer has
  // no width: it says that the bytes it covers are not a floating-point
  // value or a pointer, so the width is only the size.
  if (auto it = dyn_cast<IntegerType>(ty))
    return std::make_pair(MConcreteType(BaseType::Integer),
                          (int64_t)it.getWidth() / 8);
  // Enzyme's TypeTree has no boolean type: its concrete types are Integer,
  // Float, Pointer and Anything. A LOGICAL is stored as an integer of its
  // kind's bytes, and as such it is Integer.
  if (auto lt = dyn_cast<fir::LogicalType>(ty))
    return std::make_pair(MConcreteType(BaseType::Integer),
                          (int64_t)lt.getFKind());
  return std::nullopt;
}

/// The size in bytes of the types addLayout handles.
static std::optional<int64_t> sizeOf(Type ty, const DataLayout &dl) {
  if (auto ct = dyn_cast<mlir::ComplexType>(ty)) {
    auto part = scalarType(ct.getElementType(), dl);
    return part ? std::optional<int64_t>(2 * part->second) : std::nullopt;
  }
  if (auto ch = dyn_cast<fir::CharacterType>(ty))
    return ch.hasConstantLen()
               ? std::optional<int64_t>(ch.getLen() * ch.getFKind())
               : std::nullopt;
  if (auto seq = dyn_cast<fir::SequenceType>(ty)) {
    if (seq.hasDynamicExtents())
      return std::nullopt;
    auto ele = sizeOf(seq.getEleTy(), dl);
    if (!ele)
      return std::nullopt;
    int64_t n = *ele;
    for (int64_t e : seq.getShape())
      n *= e;
    return n;
  }
  auto s = scalarType(ty, dl);
  return s ? std::optional<int64_t>(s->second) : std::nullopt;
}

/// The one scalar type of all of a value of type `ty`, if it has one: of a
/// scalar, of an array of scalars, Integer for CHARACTER data. COMPLEX has
/// one too (both parts are the same).
static std::optional<MConcreteType> uniformType(Type ty, const DataLayout &dl) {
  ty = fir::unwrapSequenceType(ty);
  if (isa<fir::CharacterType>(ty))
    return MConcreteType(BaseType::Integer);
  if (auto ct = dyn_cast<mlir::ComplexType>(ty))
    ty = ct.getElementType();
  if (auto sc = scalarType(ty, dl))
    return sc->first;
  return std::nullopt;
}

/// Add the scalar types of a value of type `ty` at `offset` to `layout`.
/// Arrays are expanded element by element up to `budget` entries.
static bool addLayout(Type ty, int64_t offset, const DataLayout &dl,
                      std::map<int64_t, MConcreteType> &layout,
                      int64_t &budget) {
  if (auto ct = dyn_cast<mlir::ComplexType>(ty)) {
    auto part = scalarType(ct.getElementType(), dl);
    if (!part)
      return false;
    layout.insert_or_assign(offset, part->first);
    layout.insert_or_assign(offset + part->second, part->first);
    budget -= 2;
    return budget >= 0;
  }
  if (auto ch = dyn_cast<fir::CharacterType>(ty)) {
    // Character data: bytes (or kind-sized units) of Integer.
    if (!ch.hasConstantLen())
      return false;
    int64_t n = ch.getLen() * ch.getFKind();
    for (int64_t i = 0; i < n; i += ch.getFKind())
      layout.insert_or_assign(offset + i, MConcreteType(BaseType::Integer));
    budget -= n;
    return budget >= 0;
  }
  if (auto seq = dyn_cast<fir::SequenceType>(ty)) {
    if (seq.hasDynamicExtents())
      return false;
    Type ele = seq.getEleTy();
    std::optional<int64_t> eleSizeOpt = sizeOf(ele, dl);
    if (!eleSizeOpt || *eleSizeOpt <= 0)
      return false;
    int64_t eleSize = *eleSizeOpt;
    int64_t count = 1;
    for (int64_t e : seq.getShape())
      count *= e;
    for (int64_t i = 0; i < count; ++i)
      if (!addLayout(ele, offset + i * eleSize, dl, layout, budget))
        return false;
    return true;
  }
  auto s = scalarType(ty, dl);
  if (!s)
    return false;
  layout.insert_or_assign(offset, s->first);
  return --budget >= 0;
}

/// The fir.global that `v` addresses, through converts and coordinates.
static fir::GlobalOp getStorageGlobal(Value v, SymbolTable &symbols) {
  while (Operation *def = v.getDefiningOp()) {
    if (auto addr = dyn_cast<fir::AddrOfOp>(def))
      return symbols.lookup<fir::GlobalOp>(addr.getSymbol().getRootReference());
    if (auto cvt = dyn_cast<fir::ConvertOp>(def)) {
      v = cvt.getValue();
      continue;
    }
    return {};
  }
  return {};
}

/// Enzyme's type analysis drops offsets beyond -enzyme-max-type-offset, and
/// then takes the types it keeps for the whole block (e.g. a REAL*8 array
/// followed by a REAL*4 one all for REAL*8). Larger blocks stay unannotated.
static int64_t maxTypeOffset() { return TypeTreeTraits<Type>::maxOffset(); }

/// The type tree of `bytes` bytes of scalars `t` of `eleSize` bytes, typed
/// offset by offset.
static MTypeTree typedOffsets(const MConcreteType &t, int64_t eleSize,
                              int64_t bytes) {
  MTypeTree tree;
  for (int64_t off = 0; off < bytes; off += eleSize)
    tree.insert({(int)off}, t);
  return tree;
}

// How many layout entries one COMMON block may get; a block of large arrays
// stays unannotated rather than blowing up the metadata.
static constexpr int64_t kLayoutBudget = 1 << 14;

// The type tree of a local variable of FIR type `ty` (its alloca: Pointer to
// the data) and its size in bytes (-1 if not constant), if it has one type.
static std::optional<std::pair<enzyme::TypeTreeAttr, int64_t>>
localType(Type ty, const DataLayout &dl) {
  MLIRContext *ctx = ty.getContext();
  Type ele = fir::unwrapSequenceType(ty);
  std::optional<MConcreteType> t = uniformType(ele, dl);
  if (!t)
    return std::nullopt;
  std::optional<int64_t> size = sizeOf(ty, dl);
  if (isa<fir::CharacterType>(ele))
    return std::make_pair(
        enzyme::getTypeTreeAttr(
            ctx, pointerTo(everywhere(MConcreteType(BaseType::Integer)))),
        size ? *size : -1);
  if (auto ct = dyn_cast<mlir::ComplexType>(ele))
    ele = ct.getElementType();
  int64_t eleSize = scalarType(ele, dl)->second;
  MTypeTree data = size && *size <= maxTypeOffset()
                       ? typedOffsets(*t, eleSize, *size)
                       : everywhere(*t); // a whole object: nothing follows
  return std::make_pair(enzyme::getTypeTreeAttr(ctx, pointerTo(data)),
                        size ? *size : -1);
}

//===----------------------------------------------------------------------===//
// Descriptors
//===----------------------------------------------------------------------===//

// The byte offsets of the fields of a descriptor: CFI_cdesc_t of
// ISO_Fortran_binding.h, which flang's codegen lays out the same way
// (flang/Optimizer/CodeGen/DescriptorModel.h). Each dim is a CFI_dim_t
// { lower_bound, extent, sm (the stride in bytes) }.
using Fortran::ISO::CFI_cdesc_t;
using Fortran::ISO::CFI_dim_t;
using Fortran::ISO::CFI_index_t;
static constexpr int kDescBaseAddr = offsetof(CFI_cdesc_t, base_addr);
static constexpr int kDescElemLen = offsetof(CFI_cdesc_t, elem_len);
static constexpr int kDescVersion = offsetof(CFI_cdesc_t, version);
static constexpr int kDescRank = offsetof(CFI_cdesc_t, rank);
static constexpr int kDescType = offsetof(CFI_cdesc_t, type);
static constexpr int kDescAttribute = offsetof(CFI_cdesc_t, attribute);
static constexpr int kDescExtra = offsetof(CFI_cdesc_t, extra);
static constexpr int kDescDims = offsetof(CFI_cdesc_t, dim);
static constexpr int kDescDimFieldSize = sizeof(CFI_index_t);
static constexpr int kDescDimFields = sizeof(CFI_dim_t) / sizeof(CFI_index_t);

/// The type tree of a pointer to a descriptor of FIR type `box`: its base
/// address a Pointer, the other fields of the header Integer, and so the
/// fields of its dims if its rank is known. All of it follows from the
/// declared type, whatever the descriptor describes, and covers only the
/// bytes of the descriptor. Left alone are the data the base address points
/// to (the actual argument of a dummy may be a section of a component, which
/// other data of other types follow, and Enzyme's types have no extent) and
/// the addendum of a derived type's descriptor after the dims.
static enzyme::TypeTreeAttr descriptorType(fir::BaseBoxType box) {
  MTypeTree desc;
  desc.insert({kDescBaseAddr}, BaseType::Pointer);
  for (int off : {kDescElemLen, kDescVersion, kDescRank, kDescType,
                  kDescAttribute, kDescExtra})
    desc.insert({off}, BaseType::Integer);
  if (auto seq =
          dyn_cast<fir::SequenceType>(fir::unwrapPassByRefType(box.getEleTy())))
    if (!seq.hasUnknownShape()) // else assumed rank
      for (unsigned i = 0; i < kDescDimFields * seq.getDimension(); ++i)
        desc.insert({(int)(kDescDims + kDescDimFieldSize * i)},
                    BaseType::Integer);
  return enzyme::getTypeTreeAttr(box.getContext(), pointerTo(desc));
}

static llvm::cl::opt<bool>
    annotateHeap("enzyme-fir-heap-types", llvm::cl::init(true),
                 llvm::cl::desc("Annotate heap allocations (fir.allocmem) "
                                "with the type of their data"));

namespace {
struct FIRTypeAnnotationsPass
    : public PassWrapper<FIRTypeAnnotationsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FIRTypeAnnotationsPass)

  StringRef getArgument() const final { return "enzyme-fir-type-annotations"; }
  StringRef getDescription() const final {
    return "Annotate FIR with the types LLVM Enzyme's type analysis reads "
           "(enzyme.type, translated to !enzyme_type)";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    // The translation of the enzyme dialect turns the type trees into
    // Enzyme's metadata and attributes when flang translates to LLVM IR.
    registry.insert<fir::FIROpsDialect, FlangEnzymeDialect>();
    enzyme::registerEnzymeDialectTranslation(registry);
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTable symbols(module);
    DataLayout dl(module);
    MLIRContext *ctx = &getContext();

    // COMMON (and other storage-associated) globals: the member layout from
    // every declare naming the global as its storage.
    // The layout is all or nothing: Enzyme's type analysis takes the types
    // it knows at some offsets of a block for the whole block. So a block is
    // annotated only if the declares of the unit lay out all of its bytes,
    // and agree, and it fits in Enzyme's type offsets -- or, whatever its
    // size, if all of its members have the same scalar type (e.g. a block
    // of CHARACTER data, Integer bytes), as that type at every offset.
    struct Layout {
      std::map<int64_t, MConcreteType> types;
      // The one scalar type of all members, if they have one (e.g. Integer
      // for CHARACTER members): a block of it can be annotated whatever its
      // size, as that type at every offset.
      std::optional<MConcreteType> uniform;
      bool mixed = false;
      // [begin, end) of the bytes the declares lay out
      std::map<int64_t, int64_t> covered;
      bool unknown = false;
    };
    std::map<Operation *, Layout> layouts;
    module.walk([&](fir::FortranVariableStorageOpInterface decl) {
      Value storage = decl.getStorage();
      if (!storage)
        return;
      fir::GlobalOp global = getStorageGlobal(storage, symbols);
      if (!global)
        return;
      Layout &layout = layouts[global];
      std::map<int64_t, MConcreteType> member;
      int64_t budget = kLayoutBudget;
      Type ty = fir::unwrapRefType(decl->getResult(0).getType());
      int64_t offset = decl.getStorageOffset();
      std::optional<int64_t> size = sizeOf(ty, dl);
      if (!size) {
        layout.unknown = layout.mixed = true;
        return;
      }
      int64_t &end = layout.covered[offset];
      end = std::max(end, offset + *size);
      std::optional<MConcreteType> uniform = uniformType(ty, dl);
      if (!uniform || (layout.uniform && *layout.uniform != *uniform))
        layout.mixed = true;
      else
        layout.uniform = uniform;
      // A member that cannot be laid out (dynamic size, derived type, too
      // large) leaves the block unknown, unless it is uniform.
      if (layout.unknown || !addLayout(ty, offset, dl, member, budget)) {
        layout.unknown = true;
        return;
      }
      for (auto &[off, t] : member) {
        auto [it, inserted] = layout.types.try_emplace(off, t);
        if (!inserted && it->second != t) {
          layout.unknown = true;
          return;
        }
      }
    });
    for (auto &[op, layout] : layouts) {
      std::optional<int64_t> globalSize =
          sizeOf(cast<fir::GlobalOp>(op).getType(), dl);
      int64_t reached = 0;
      for (auto [begin, end] : layout.covered) {
        if (begin > reached)
          break;
        reached = std::max(reached, end);
      }
      if (!globalSize || reached < *globalSize)
        continue;
      if (!layout.mixed && layout.uniform) {
        op->setAttr(enzyme::EnzymeDialect::getTypeTreeAttrName(),
                    enzyme::getTypeTreeAttr(
                        ctx, pointerTo(everywhere(*layout.uniform))));
        continue;
      }
      if (layout.unknown || *globalSize > maxTypeOffset())
        continue;
      MTypeTree data;
      for (auto &[off, t] : layout.types)
        data.insert({(int)off}, t);
      if (data.isKnown())
        op->setAttr(enzyme::EnzymeDialect::getTypeTreeAttrName(),
                    enzyme::getTypeTreeAttr(ctx, pointerTo(data)));
    }

    // A Cray pointer holds an address in an INTEGER: it is not an Integer.
    llvm::DenseSet<Operation *> crayPointers;
    module.walk([&](fir::DeclareOp decl) {
      if (!cast<fir::FortranVariableOpInterface>(decl.getOperation())
               .isCrayPointer())
        return;
      if (fir::GlobalOp global = getStorageGlobal(decl.getMemref(), symbols))
        crayPointers.insert(global);
    });

    // Other globals, e.g. module variables. A global is a whole object:
    // nothing follows its data, so a floating-point type holds at every offset.
    // So does an INTEGER type for the SAVE variables of a procedure (internal
    // globals), whose loads and stores flang's TBAA does not type.
    for (auto global : module.getOps<fir::GlobalOp>()) {
      if (layouts.count(global))
        continue;
      std::optional<MConcreteType> t = uniformType(global.getType(), dl);
      if (!t)
        continue;
      bool isSavedInteger =
          isa<IntegerType>(fir::unwrapSequenceType(global.getType())) &&
          global.getLinkage() == fir::LinkageEnum::Internal &&
          !crayPointers.count(global);
      if (!t->isFloat() && !isSavedInteger)
        continue;
      global->setAttr(enzyme::EnzymeDialect::getTypeTreeAttrName(),
                      enzyme::getTypeTreeAttr(ctx, pointerTo(everywhere(*t))));
    }

    // Dummy arguments passed by descriptor (assumed-shape, ALLOCATABLE and
    // POINTER dummies): the layout of the descriptor. Without it, Enzyme
    // cannot type the bounds and strides that index the data (e.g. the
    // `mul nsw` of a stride in an assumed-shape loop at -O1). Module
    // procedures also where they are only declared (from the module file),
    // so that units agree; an external procedure only where it is defined,
    // since a declaration may have been made up from the actual arguments of
    // a call through an implicit interface.
    for (auto fn : module.getOps<func::FuncOp>()) {
      if (fn.isDeclaration() &&
          fir::NameUniquer::deconstruct(fn.getSymName()).second.modules.empty())
        continue;
      for (auto [i, ty] : llvm::enumerate(fn.getFunctionType().getInputs()))
        if (auto box = dyn_cast<fir::BaseBoxType>(fir::unwrapRefType(ty)))
          if (!fn.getArgAttr(i, enzyme::EnzymeDialect::getTypeTreeAttrName()))
            fn.setArgAttr(i, enzyme::EnzymeDialect::getTypeTreeAttrName(),
                          descriptorType(box));
    }

    // Local variables: CHARACTER data (copied with untyped memcpys), and
    // REAL, INTEGER, LOGICAL and COMPLEX scalars and arrays, whose loads and
    // stores flang's TBAA does not type (e.g. an INTEGER count that a callee
    // fills by reference and shift operations then use, MITgcm's
    // ctrl_getobcs*). An alloca is a whole object, so nothing follows the
    // data: a constant size up to Enzyme's type offsets is typed offset by
    // offset, any other at every offset. The conversion of fir.alloca to LLVM
    // keeps only its bindc_name, so the function lists its variables by name,
    // with their size for the translation to check.
    //
    // A bindc_name is not unique in a function: two BLOCKs may each declare a
    // `v`, and inlining brings in the locals of the callees (ICON's
    // nwp_nh_interface has a CHARACTER and a TYPE(t_wtr_prog) local of the
    // same name). The uniq_name is (_QFcollideB1Ev, _QFcollideB2Ev), so a
    // typed local is keyed on it, and its bindc_name, which after this point
    // only names the LLVM alloca, becomes that key. Inlined copies of one
    // procedure share a uniq_name and a type. A key with locals of different
    // types is still left out.
    for (auto fn : module.getOps<func::FuncOp>()) {
      llvm::StringMap<std::pair<enzyme::TypeTreeAttr, int64_t>> types;
      llvm::StringSet<> ambiguous;
      SmallVector<std::pair<fir::AllocaOp, StringAttr>> keyed;
      fn.walk([&](fir::AllocaOp alloca) {
        if (!alloca.getBindcName())
          return;
        StringAttr key = alloca.getUniqNameAttr();
        if (!key)
          key = alloca.getBindcNameAttr();
        std::optional<std::pair<enzyme::TypeTreeAttr, int64_t>> t =
            localType(alloca.getInType(), dl);
        auto [it, inserted] = types.try_emplace(
            key.strref(),
            t ? *t : std::pair<enzyme::TypeTreeAttr, int64_t>{{}, 0});
        if (!t || (!inserted && it->second != *t))
          ambiguous.insert(key.strref());
        keyed.push_back({alloca, key});
      });
      for (auto [alloca, key] : keyed)
        if (!ambiguous.contains(key.strref()) &&
            key != alloca.getBindcNameAttr())
          alloca.setBindcNameAttr(key);
      SmallVector<NamedAttribute> locals;
      for (auto &entry : types)
        if (!ambiguous.contains(entry.getKey()))
          locals.push_back(NamedAttribute(
              StringAttr::get(ctx, entry.getKey()),
              ArrayAttr::get(ctx,
                             {entry.getValue().first,
                              IntegerAttr::get(IntegerType::get(ctx, 64),
                                               entry.getValue().second)})));
      llvm::sort(locals, [](const NamedAttribute &a, const NamedAttribute &b) {
        return a.getName().strref() < b.getName().strref();
      });
      if (!locals.empty())
        fn->setAttr(FlangEnzymeDialect::getLocalTypesAttrName(),
                    DictionaryAttr::get(ctx, locals));
    }

    // Heap allocations (ALLOCATABLE and POINTER data, temporaries): the
    // allocated type is a REAL, INTEGER, LOGICAL or COMPLEX scalar or array,
    // typed as a local of that type is (a whole object, so at every offset
    // if its size is not constant). Flang's codegen keeps the attribute on
    // the call to the allocation function. CHARACTER and derived-type data
    // stay unannotated.
    if (annotateHeap)
      module.walk([&](fir::AllocMemOp heap) {
        if (heap->hasAttr(enzyme::EnzymeDialect::getTypeTreeAttrName()))
          return;
        Type ty = heap.getInType();
        if (isa<fir::CharacterType>(fir::unwrapSequenceType(ty)))
          return;
        if (auto t = localType(ty, dl))
          heap->setAttr(enzyme::EnzymeDialect::getTypeTreeAttrName(), t->first);
      });

    auto accessType = [&](Type ty) -> enzyme::TypeTreeAttr {
      if (auto ct = dyn_cast<mlir::ComplexType>(ty))
        ty = ct.getElementType();
      if (!isa<FloatType>(ty))
        return {};
      std::optional<std::pair<MConcreteType, int64_t>> t = scalarType(ty, dl);
      if (!t)
        return {};
      return enzyme::getTypeTreeAttr(ctx, everywhere(t->first));
    };
    StringRef trueType = enzyme::EnzymeDialect::getTrueTypeAttrName();
    module.walk([&](Operation *op) {
      if (auto load = dyn_cast<fir::LoadOp>(op)) {
        if (auto tt = accessType(load.getType()))
          load->setAttr(trueType, tt);
      } else if (auto store = dyn_cast<fir::StoreOp>(op)) {
        if (auto tt = accessType(store.getValue().getType()))
          store->setAttr(trueType, tt);
      }
    });
  }
};
} // namespace

std::unique_ptr<Pass> mlir::enzyme::createFIRTypeAnnotationsPass() {
  return std::make_unique<FIRTypeAnnotationsPass>();
}

void mlir::enzyme::registerFIRTypeAnnotationsPass() {
  PassRegistration<FIRTypeAnnotationsPass>();
}
