//===- FlangEnzymeDirectives.cpp - !$enzyme in flang ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The !$enzyme directives, defined with flang's plugin directives
// (flang/Support/PluginDirectives.h): this file parses them; flang resolves
// their names, checks their kinds and lowers each onto the operation of its
// subject, where this file attaches it as an `enzyme.<keyword>` attribute: a
// unit attribute, or the dictionary of its arguments. The
// enzyme-fortran-directives pass (FortranDirectives.cpp) turns those into the
// registrations Enzyme reads. Module files do not carry the directives: they
// act in the unit that has them, and in the others through LTO.
//
// Built into FlangEnzymeMLIR only if flang has plugin directives. Flang loads
// FlangEnzymeMLIR (with -load, or through FlangEnzyme's loader) before it
// parses, so the directives are claimed in time.
//
//===----------------------------------------------------------------------===//

#include "Flang/FortranDirectives.h"

#include "flang/Lower/PluginDirectives.h"
#include "flang/Optimizer/Passes/Pipelines.h"
#include "flang/Support/PluginDirectives.h"
#include "flang/Tools/CrossToolHelpers.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/Pass/PassManager.h"

namespace {

/// The forms of the !$enzyme directives, in flang's call-style syntax.
static const std::vector<Fortran::common::PluginDirectiveCallStyle> &
enzymeDirectives() {
  using namespace Fortran::common;
  using Kind = PluginDirectiveValueKind;
  constexpr auto Entities = PluginDirectiveSubject::Entities;
  static const std::vector<PluginDirectiveCallStyle> forms{
      // inactive [(proc | var | /blk/ [, ...])]
      {"inactive", Entities, Kind::Entity, 0, 64, {}},
      // no_escaping_allocation [(proc)]
      {"no_escaping_allocation", Entities, Kind::Procedure, 0, 1, {}},
      // nofree [(proc)]
      {"nofree", Entities, Kind::Procedure, 0, 1, {}},
      // custom_rule [(proc)] (forward=f | augmented=a, reverse=r)
      {"custom_rule",
       Entities,
       Kind::Procedure,
       0,
       1,
       {{"forward", Kind::Procedure},
        {"augmented", Kind::Procedure},
        {"reverse", Kind::Procedure}}},
  };
  return forms;
}

/// Parses the text of a !$enzyme directive after its prefix into `result`.
static void
parseEnzymeDirective(std::string_view text,
                     Fortran::common::PluginDirectiveParse &result) {
  Fortran::common::parseCallStyleDirective(text, enzymeDirectives(), result);
  // Checks that need more than one argument, before flang resolves names.
  if (result.keyword != "custom_rule" || !result.errors().empty())
    return;
  bool forward = false, augmented = false, reverse = false;
  for (const auto &value : result.values) {
    forward |= value.keyword == "forward";
    augmented |= value.keyword == "augmented";
    reverse |= value.keyword == "reverse";
  }
  if (augmented != reverse)
    result.addError(text, "custom_rule needs both augmented= and reverse= "
                          "for reverse mode");
  else if (!forward && !reverse)
    result.addError(text,
                    "custom_rule needs forward=, or augmented= and reverse=");
}

/// Attaches \p directive to its operation as `enzyme.<keyword>`: a unit
/// attribute, or the dictionary of its arguments. A repeated directive merges
/// its arguments into the dictionary; if an argument it repeats has another
/// value, the attribute becomes the array of both dictionaries, which the
/// enzyme-fortran-directives pass reports.
static void
lowerEnzymeDirective(const Fortran::lower::LoweredPluginDirective &directive) {
  mlir::Operation *op = directive.op;
  mlir::MLIRContext *context = op->getContext();
  std::string name = mlir::enzyme::directiveAttrName(directive.keyword);
  mlir::Attribute existing = op->getAttr(name);
  if (!existing) {
    op->setAttr(name, directive.args.empty()
                          ? mlir::Attribute(mlir::UnitAttr::get(context))
                          : mlir::Attribute(directive.args));
    return;
  }
  if (directive.args.empty())
    return;
  if (auto conflicting = mlir::dyn_cast<mlir::ArrayAttr>(existing)) {
    llvm::SmallVector<mlir::Attribute> all(conflicting.begin(),
                                           conflicting.end());
    all.push_back(directive.args);
    op->setAttr(name, mlir::ArrayAttr::get(context, all));
    return;
  }
  mlir::NamedAttrList merged;
  if (auto existingArgs = mlir::dyn_cast<mlir::DictionaryAttr>(existing))
    merged.append(existingArgs.getValue());
  for (mlir::NamedAttribute arg : directive.args) {
    mlir::Attribute previous = merged.get(arg.getName());
    if (previous && previous != arg.getValue()) {
      op->setAttr(name,
                  mlir::ArrayAttr::get(context, {existing, directive.args}));
      return;
    }
    merged.set(arg.getName(), arg.getValue());
  }
  op->setAttr(name, merged.getDictionary(context));
}

} // namespace

void mlir::enzyme::registerFlangEnzymeDirectives() {
  // `!$enzyme ...` is a comment to compilers without this plugin, as
  // Tapenade's `!$AD` is.
  Fortran::common::registerPluginDirectives({"enzyme", parseEnzymeDirective});
  Fortran::lower::registerPluginDirectiveLowering("enzyme",
                                                  lowerEnzymeDirective);
  fir::registerPassPipelineConfigCallback(
      [](MLIRToLLVMPassPipelineConfig &config) {
        // The directives are on the functions and globals of the module from
        // lowering on; turn them into registrations early, before anything
        // could remove a declaration only they refer to.
        config.registerHLFIROptEarlyEPCallbacks(
            [](mlir::PassManager &pm, llvm::OptimizationLevel) {
              pm.addPass(mlir::enzyme::createFortranDirectivesPass());
            });
      });
}
