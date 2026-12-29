//===- FortranDirectives.cpp - !$enzyme directives ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Fortran source directives for Enzyme, defined through flang's plugin
// directives (FlangEnzymeDirectives.cpp). Flang resolves their names and
// lowers each onto the operation of its subject, where
// FlangEnzymeDirectives.cpp attaches it as an `enzyme.<keyword>` attribute.
// The enzyme-fortran-directives pass turns those into what Enzyme reads, which
// works for both the MLIR and the LLVM route:
//
//   !$enzyme inactive [(proc)]       llvm.passthrough "enzyme_inactive"
//                                        and __enzyme_inactivefn registration
//   !$enzyme inactive(var | /blk/)   __enzyme_inactive_global registration
//   !$enzyme no_escaping_allocation [(proc)]
//                                        __enzyme_no_escaping_allocation
//                                        registration (no allocation of the
//                                        procedure outlives it)
//   !$enzyme nofree [(proc)]         __enzyme_nofree registration: the
//                                        procedure frees no memory that
//                                        Enzyme tracks (inactive does not
//                                        imply it)
//   !$enzyme custom_rule [(proc)] (augmented=a, reverse=r)
//                                        __enzyme_register_gradient {p, a, r}
//   !$enzyme custom_rule [(proc)] (forward=f)
//                                        __enzyme_register_derivative {p, f}
//
//===----------------------------------------------------------------------===//

#include "Flang/FortranDirectives.h"

#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

using namespace mlir;

namespace {

/// Appends `entry` to the llvm.passthrough attribute of `function`, which
/// becomes the string function attributes of the llvm.func.
static void addPassthrough(Operation *function, StringRef entry) {
  MLIRContext *context = function->getContext();
  SmallVector<Attribute> entries;
  if (auto existing = function->getAttrOfType<ArrayAttr>("llvm.passthrough"))
    entries.append(existing.begin(), existing.end());
  for (Attribute present : entries)
    if (auto string = dyn_cast<StringAttr>(present);
        string && string.getValue() == entry)
      return;
  entries.push_back(StringAttr::get(context, entry));
  function->setAttr("llvm.passthrough", ArrayAttr::get(context, entries));
}

/// Creates a global named `name`, unless one exists, whose initializer is a
/// tuple of the addresses of `symbols` (functions as procedure pointers,
/// globals as raw pointers), as Enzyme's registration markers expect.
static LogicalResult createRegistration(ModuleOp module, Location loc,
                                        StringRef name,
                                        ArrayRef<FlatSymbolRefAttr> symbols) {
  if (module.lookupSymbol(name))
    return success();
  MLIRContext *context = module.getContext();
  OpBuilder builder(module.getBodyRegion());
  builder.setInsertionPointToEnd(module.getBody());
  SmallVector<Type> types;
  for (FlatSymbolRefAttr symbol : symbols) {
    Operation *op = module.lookupSymbol(symbol);
    if (isa_and_nonnull<func::FuncOp>(op))
      types.push_back(
          fir::BoxProcType::get(context, FunctionType::get(context, {}, {})));
    else if (isa_and_nonnull<fir::GlobalOp>(op))
      types.push_back(
          fir::LLVMPointerType::get(context, IntegerType::get(context, 8)));
    else
      return emitError(loc) << "no function or global " << symbol;
  }
  Type tupleType = TupleType::get(context, types);
  auto global = fir::GlobalOp::create(
      builder, loc, name, /*isConstant=*/false,
      /*isTarget=*/false, tupleType,
      // Every unit that has the directive emits it. Weak, not internal:
      // nothing refers to it, and with LTO it has to survive the optimization
      // before the link, where Enzyme runs.
      fir::LinkageAttr::get(context, fir::LinkageEnum::Weak));
  Region &region = global.getRegion();
  Block *init = region.empty() ? builder.createBlock(&region) : &region.front();
  builder.setInsertionPointToStart(init);
  Value tuple = fir::UndefOp::create(builder, loc, tupleType);
  for (auto [index, symbol] : llvm::enumerate(symbols)) {
    Operation *op = module.lookupSymbol(symbol);
    Value element;
    if (auto function = dyn_cast<func::FuncOp>(op)) {
      Value address = fir::AddrOfOp::create(builder, loc,
                                            function.getFunctionType(), symbol);
      element = fir::EmboxProcOp::create(builder, loc, types[index], address);
    } else {
      auto variable = cast<fir::GlobalOp>(op);
      Value address = fir::AddrOfOp::create(
          builder, loc, fir::ReferenceType::get(variable.getType()), symbol);
      element = fir::ConvertOp::create(builder, loc, types[index], address);
    }
    tuple = fir::InsertValueOp::create(
        builder, loc, tupleType, tuple, element,
        builder.getArrayAttr(
            {builder.getIntegerAttr(builder.getIndexType(), index)}));
  }
  fir::HasValueOp::create(builder, loc, tuple);
  return success();
}

/// The name of a registration: `__enzyme_<kind>.<subject>`. Unlike a name
/// starting with the subject's, flang's external name conversion leaves it
/// alone (it would make `_QMmEv.__enzyme_x` `_QMmEvX__enzyme_x`), so that a
/// link can keep all of them with --undefined-glob='__enzyme_*'.
static std::string registrationName(StringRef kind, StringRef subject) {
  return (kind + "." + subject).str();
}

/// The keywords of the directives that the pass lowers.
static constexpr StringRef directiveKeywords[] = {
    "inactive", "no_escaping_allocation", "nofree", "custom_rule"};

/// The symbol that the argument `key` of a directive names, or null.
static FlatSymbolRefAttr getSymbolArgument(DictionaryAttr args, StringRef key) {
  return args ? dyn_cast_or_null<FlatSymbolRefAttr>(args.get(key)) : nullptr;
}

/// Creates the registrations and attributes that the directive `keyword` with
/// arguments `args` on `subject` stands for.
static LogicalResult lowerDirective(ModuleOp module, Operation *subject,
                                    StringRef keyword, DictionaryAttr args) {
  auto subjectSymbol =
      FlatSymbolRefAttr::get(SymbolTable::getSymbolName(subject));
  StringRef subjectName = SymbolTable::getSymbolName(subject).getValue();
  Location loc = subject->getLoc();

  if (keyword == "no_escaping_allocation" || keyword == "nofree") {
    if (!isa<func::FuncOp>(subject))
      return emitError(loc) << "enzyme " << keyword
                            << " applies to a procedure";
    return createRegistration(
        module, loc,
        registrationName("__enzyme_" + keyword.str(), subjectName),
        {subjectSymbol});
  }
  if (keyword == "inactive") {
    if (isa<func::FuncOp>(subject)) {
      // Read by Enzyme-MLIR; LLVM Enzyme reads the registration, which also
      // keeps the procedure from being inlined before it differentiates.
      addPassthrough(subject, "enzyme_inactive");
      // Inlined (with LTO, before Enzyme runs), its body would be
      // differentiated like the caller's.
      addPassthrough(subject, "noinline");
      return createRegistration(
          module, loc, registrationName("__enzyme_inactivefn", subjectName),
          {subjectSymbol});
    }
    return createRegistration(
        module, loc, registrationName("__enzyme_inactive_global", subjectName),
        {subjectSymbol});
  }
  if (keyword == "custom_rule") {
    if (!isa<func::FuncOp>(subject))
      return emitError(loc) << "enzyme custom_rule applies to a procedure";
    // Enzyme sees the calls only if they survive until it runs, which with
    // LTO is after the optimization of each unit.
    addPassthrough(subject, "noinline");
    FlatSymbolRefAttr forward = getSymbolArgument(args, "forward");
    FlatSymbolRefAttr augmented = getSymbolArgument(args, "augmented");
    FlatSymbolRefAttr reverse = getSymbolArgument(args, "reverse");
    if ((augmented == nullptr) != (reverse == nullptr))
      return emitError(loc) << "enzyme custom_rule needs both augmented= and "
                               "reverse= for reverse mode";
    if (!forward && !reverse)
      return emitError(loc) << "enzyme custom_rule needs forward=, or "
                               "augmented= and reverse=";
    if (forward &&
        failed(createRegistration(
            module, loc,
            registrationName("__enzyme_register_derivative", subjectName),
            {subjectSymbol, forward})))
      return failure();
    if (reverse &&
        failed(createRegistration(
            module, loc,
            registrationName("__enzyme_register_gradient", subjectName),
            {subjectSymbol, augmented, reverse})))
      return failure();
    return success();
  }
  return emitError(loc) << "unknown enzyme directive " << keyword;
}

struct FortranDirectivesPass
    : public PassWrapper<FortranDirectivesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FortranDirectivesPass)

  StringRef getArgument() const final { return "enzyme-fortran-directives"; }
  StringRef getDescription() const final {
    return "Turn !$enzyme directives (enzyme.<keyword> attributes) into "
           "the markers Enzyme reads";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<fir::FIROpsDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    // Registrations name functions and globals, so a directive on a local
    // variable or a dummy argument has nothing to register.
    WalkResult nested = module.walk([&](Operation *op) {
      if (op->getParentOp() == module.getOperation())
        return WalkResult::advance();
      for (StringRef keyword : directiveKeywords)
        if (op->hasAttr(mlir::enzyme::directiveAttrName(keyword))) {
          op->emitError() << "enzyme " << keyword
                          << " applies to procedures, module variables and "
                             "COMMON blocks";
          return WalkResult::interrupt();
        }
      return WalkResult::advance();
    });
    if (nested.wasInterrupted())
      return signalPassFailure();
    SmallVector<std::tuple<Operation *, StringRef, DictionaryAttr>> work;
    for (Operation &op : module.getBody()->getOperations())
      for (StringRef keyword : directiveKeywords) {
        Attribute attribute =
            op.getAttr(mlir::enzyme::directiveAttrName(keyword));
        if (!attribute)
          continue;
        if (isa<ArrayAttr>(attribute)) {
          op.emitError() << "conflicting enzyme " << keyword << " directives";
          return signalPassFailure();
        }
        work.push_back({&op, keyword, dyn_cast<DictionaryAttr>(attribute)});
      }
    for (auto [op, keyword, args] : work)
      if (failed(lowerDirective(module, op, keyword, args)))
        return signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> mlir::enzyme::createFortranDirectivesPass() {
  return std::make_unique<FortranDirectivesPass>();
}

void mlir::enzyme::registerFortranDirectivesPass() {
  PassRegistration<FortranDirectivesPass>();
}

std::string mlir::enzyme::directiveAttrName(StringRef keyword) {
  return ("enzyme." + keyword).str();
}
