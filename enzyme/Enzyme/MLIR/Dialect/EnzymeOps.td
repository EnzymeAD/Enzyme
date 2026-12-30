//===- EnzymeOps.td - Enzyme dialect ops ------------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYME_OPS
#define ENZYME_OPS

include "EnzymeEnums.td"

include "Dialect.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/EnumAttr.td"

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"

include "mlir/IR/AttrTypeBase.td"

include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/Dialect/Arith/IR/ArithOpsInterfaces.td"


def PseudoAliasClassAttr : Enzyme_Attr<"PseudoAliasClass", "pseudoclass"> {
  let summary = "A pseudo alias class represents a memory allocation passed into a function.";

  let parameters = (ins
    "FlatSymbolRefAttr":$function,
    "unsigned":$argNumber,
    "unsigned":$depth
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "FlatSymbolRefAttr":$function,
                                        "unsigned":$argNumber,
                                        "unsigned":$depth), [{
      return $_get(function.getContext(), function, argNumber, depth);
    }]>
  ];

  let assemblyFormat = "`<` $function `(` $argNumber `,` $depth `)` `>`";
}

def OriginAttrInterface : AttrInterface<"OriginAttr"> {
  let cppNamespace = "::mlir::enzyme";
}

def ArgumentOriginAttr : Enzyme_Attr<"ArgumentOrigin", "argorigin", [OriginAttrInterface]> {
  let summary = "An argument origin is a unique way of referring to a function argument.";

  let parameters = (ins
    "FlatSymbolRefAttr":$function,
    "unsigned":$argNumber
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "FlatSymbolRefAttr":$function,
                                        "unsigned":$argNumber), [{
      return $_get(function.getContext(), function, argNumber);
    }]>
  ];

  let assemblyFormat = "`<` $function `(` $argNumber `)` `>`";
}

def ReturnOriginAttr : Enzyme_Attr<"ReturnOrigin", "retorigin", [OriginAttrInterface]> {
  let summary = "A return origin is a unique way of referring to a return value.";

  let parameters = (ins
    "FlatSymbolRefAttr":$function,
    "unsigned":$returnNumber
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "FlatSymbolRefAttr":$function,
                                        "unsigned":$returnNumber), [{
      return $_get(function.getContext(), function, returnNumber);
    }]>
  ];

  let assemblyFormat = "`<` $function `(` $returnNumber `)` `>`";
}

def TypeTreeAttr : Enzyme_Attr<"TypeTree", "type_tree"> {
  let summary = "Enzyme's type tree of a value";
  let description = [{
    The type tree that Enzyme's LLVM type analysis reads from `!enzyme_type`
    metadata and `"enzyme_type"` attributes. A node has the concrete type of
    the value, if known: `integer`, `pointer`, `anything`, or a floating-point
    type. Its subtrees are the type trees of the memory that the value points
    to, each at a byte offset, where -1 means every offset. The subtrees are
    kept sorted by offset; an offset may appear only once.

    ```mlir
    #enzyme.type_tree<{-1: pointer {0: f64, 8: integer}}>
    ```
  }];

  let parameters = (ins
    "::BaseType":$kind,
    OptionalParameter<"::mlir::Type">:$floatType,
    ArrayRefParameter<"int64_t">:$offsets,
    ArrayRefParameter<"::mlir::enzyme::TypeTreeAttr">:$subtrees
  );

  let skipDefaultBuilders = 1;
  let builders = [
    AttrBuilder<(ins "::BaseType":$kind,
                     "::mlir::Type":$floatType,
                     "::llvm::ArrayRef<int64_t>":$offsets,
                     "::llvm::ArrayRef<::mlir::enzyme::TypeTreeAttr>":$subtrees), [{
      assert((!floatType || kind == ::BaseType::Float) &&
             "only a float node has a floating-point type");
      ::llvm::SmallVector<int64_t> sortedOffsets(offsets);
      ::llvm::SmallVector<::mlir::enzyme::TypeTreeAttr> sortedSubtrees(subtrees);
      ::mlir::enzyme::detail::sortTypeTreeSubtrees(sortedOffsets, sortedSubtrees);
      return $_get($_ctxt, kind, floatType, sortedOffsets, sortedSubtrees);
    }]>,
    AttrBuilder<(ins "::mlir::FloatType":$floatType,
                     CArg<"::llvm::ArrayRef<int64_t>", "{}">:$offsets,
                     CArg<"::llvm::ArrayRef<::mlir::enzyme::TypeTreeAttr>", "{}">:$subtrees), [{
      return get($_ctxt, ::BaseType::Float, floatType,
                 offsets, subtrees);
    }]>
  ];

  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

def ActivityArrayAttr : TypedArrayAttrBase<
    ActivityAttr, "Array of argument activity states">;

def PlaceholderOp : Enzyme_Op<"placeholder",
    [Pure]> {
  let results = (outs AnyType:$output);
}

def ForwardDiffOp : Enzyme_Op<"fwddiff",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Perform forward mode AD on a funcop";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $fn `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{

    /// Collect all primal input values
    ::llvm::SmallVector<::mlir::Value> getPrimalInputs() {
      return ::mlir::enzyme::detail::filterGradInputs<ForwardDiffOp, false>(
          *this);
    }

    /// Collect all input shadow values(for primals with activity marked as
    /// `enzyme_dup`/`enzyme_dupnoneed`
    ::llvm::SmallVector<::mlir::Value> getShadows() {
      return ::mlir::enzyme::detail::filterGradInputs<ForwardDiffOp, true, true,
                                                      false>(*this);
    }

    /// Collect OpOperands for all shadow inputs.
    ::llvm::SmallVector<::mlir::OpOperand *> getShadowOperands() {
      return ::mlir::enzyme::detail::filterGradInputOperands<
          ForwardDiffOp, true, true, true>(*this);
    }

    /// Collect OpResults for all shadow outputs.
    ::llvm::SmallVector<::mlir::OpResult> getShadowResults() {
      return ::mlir::enzyme::detail::filterGradResults<ForwardDiffOp, true>(
          *this);
    }
  }];
}

def AutoDiffOp : Enzyme_Op<"autodiff",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Perform reverse mode AD on a funcop";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero, DefaultValuedAttr<BoolAttr, "false">:$atomic_add);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $fn `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];

  let hasCanonicalizer = 1;

  let extraClassDeclaration = [{

    /// Collect all primal input values
    ::llvm::SmallVector<::mlir::Value> getPrimalInputs() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffOp, false>(*this);
    }

    /// Collect all input shadow values(for primals with activity marked as
    /// `enzyme_dup`/`enzyme_dupnoneed`
    ::llvm::SmallVector<::mlir::Value> getShadows() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffOp, true, true,
                                                      false>(*this);
    }

    /// Collect all output co-tangent values(for outputs with ret_activity
    /// marked as `enzyme_active`/`enzyme_activenoneed`
    ::llvm::SmallVector<::mlir::Value> getDifferentialReturns() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffOp, true, false,
                                                      true>(*this);
    }

    /// Collect OpOperands for all shadow and differential-return inputs.
    ::llvm::SmallVector<::mlir::OpOperand *> getShadowOperands() {
      return ::mlir::enzyme::detail::filterGradInputOperands<
          AutoDiffOp, true, true, true>(*this);
    }

    /// Collect OpResults for all shadow/gradient outputs.
    ::llvm::SmallVector<::mlir::OpResult> getShadowResults() {
      return ::mlir::enzyme::detail::filterGradResults<AutoDiffOp, true>(*this);
    }
  }];
}

def JacobianOp : Enzyme_Op<"jacobian",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Compute Jacobian for a function";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $fn `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];
}

def AnyTape : Type<CPred<"::llvm::isa<mlir::enzyme::TapeType>($_self)">, "enzyme tape">;

def AutoDiffSplitModePrimalOp : Enzyme_Op<"autodiff_split_mode.primal",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Runs an augmented primal that can later be used to generate reverse with enzyme.autodiff_deferred_reverse";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero);
  let results = (outs Variadic<AnyType>:$outputs, AnyTape:$tape);
  let assemblyFormat = [{
    $fn `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];
}

def AutoDiffSplitModeReverseOp : Enzyme_Op<"autodiff_split_mode.reverse",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Runs the reverse from an enzyme.autodiff_deferred_primal result";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, AnyTape:$tape,
                   ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $fn `(` operands `)` prop-dict attr-dict `:` functional-type(operands, results)
  }];
}

def SplitRuleSetOp : Enzyme_Op<"split_rule_set", [
    IsolatedFromAbove, NoRegionArguments, NoTerminator, SingleBlock, Symbol,
    SymbolName, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "The split rules of a function";
  let description = [{
    Holds the `enzyme.split_rule`s of the function `fn`, at most one per
    activity, width and strong zero. Split mode derives a rule for each such
    configuration a call to `fn` is differentiated with and adds it to the set,
    creating the set if needed. The set is not a symbol table: symbols used in
    its rules resolve in the enclosing one.
  }];
  let arguments = (ins SymbolNameAttr:$sym_name, FlatSymbolRefAttr:$fn);
  let regions = (region SizedRegion<1>:$body);
  let results = (outs);

  let assemblyFormat = [{
    $sym_name `for` $fn attr-dict-with-keyword $body
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Returns the rule named `name`, or null if there is none.
    ::mlir::enzyme::SplitRuleOp lookupRule(::llvm::StringRef name);

    // Always public: calls name the set from other functions.
    ::mlir::SymbolTable::Visibility getVisibility() {
      return ::mlir::SymbolTable::Visibility::Public;
    }
    void setVisibility(::mlir::SymbolTable::Visibility) {}
  }];
}

def SplitRuleOp : Enzyme_Op<"split_rule", [
    HasParent<"SplitRuleSetOp">, IsolatedFromAbove]> {
  let summary = "An augmented primal and reverse sharing a tape";
  let description = [{
    Split mode derivative of the enclosing set's function for the activities
    `activity` and `ret_activity`, vector width `width` and `strong_zero`.
    The `enzyme.split_rule.augmented_primal` computes the primal and pushes
    what the `enzyme.split_rule.reverse` pops, through caches initialized in
    the rule's body.
  }];
  let arguments = (ins SymbolNameAttr:$rule_name,
                       TypeAttrOf<FunctionType>:$function_type,
                       ActivityArrayAttr:$activity,
                       ActivityArrayAttr:$ret_activity,
                       DefaultValuedAttr<I64Attr, "1">:$width,
                       DefaultValuedAttr<BoolAttr, "false">:$strong_zero);
  let regions = (region AnyRegion:$body);
  let results = (outs);

  let assemblyFormat = [{
    $rule_name $body prop-dict attr-dict-with-keyword
  }];

  let extraClassDeclaration = [{
    SplitRuleSetOp getRuleSet();
  }];
}

def SplitRuleAugmentedPrimalOp : Enzyme_Op<"split_rule.augmented_primal", [
    HasParent<"SplitRuleOp">,
    AutomaticAllocationScope,
    AffineScope]> {
  let summary = "Defines the augmented primal of a split rule";
  let arguments = (ins TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs,
                       UnitAttr:$no_inline);
  let regions = (region AnyRegion:$body);
  let results = (outs);

  let hasCustomAssemblyFormat = 1;
}

def SplitRuleReverseOp : Enzyme_Op<"split_rule.reverse", [
    HasParent<"SplitRuleOp">,
    AutomaticAllocationScope,
    AffineScope]> {
  let summary = "Defines the reverse of a split rule.";
  let arguments = (ins TypeAttrOf<FunctionType>:$function_type,
                       OptionalAttr<DictArrayAttr>:$arg_attrs,
                       OptionalAttr<DictArrayAttr>:$res_attrs,
                       UnitAttr:$no_inline);
  let regions = (region AnyRegion:$body);
  let results = (outs);

  let hasCustomAssemblyFormat = 1;
}

def CallAugmentedPrimalOp : Enzyme_Op<"call_augmented_primal", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Calls the augmented primal of a split rule";
  let description = [{
    Calls the augmented primal of the rule `rule` of the set `rule_set`. The
    returned tape is passed to the matching `enzyme.call_reverse`.
  }];
  let arguments = (ins FlatSymbolRefAttr:$rule_set, SymbolNameAttr:$rule,
                       Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs, AnyTape:$tape);

  let assemblyFormat = [{
    $rule_set `[` $rule `]` `` `(` $inputs `)` attr-dict `:`
    functional-type($inputs, results)
  }];
}

def CallReverseOp : Enzyme_Op<"call_reverse", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Calls the reverse of a split rule";
  let description = [{
    Calls the reverse of the rule `rule` of the set `rule_set`, with the tape
    of the matching `enzyme.call_augmented_primal`.
  }];
  let arguments = (ins FlatSymbolRefAttr:$rule_set, SymbolNameAttr:$rule,
                       Variadic<AnyType>:$inputs, AnyTape:$tape);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $rule_set `[` $rule `]` `` `(` operands `)` attr-dict `:`
    functional-type(operands, results)
  }];
}

def AutoDiffRegionOp : Enzyme_Op<"autodiff_region", [AutomaticAllocationScope]> {
  let summary = "Perform reverse mode AD on a child region";
  let arguments = (ins Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero, DefaultValuedAttr<BoolAttr, "false">:$atomic_add, OptionalAttr<StrAttr>:$fn);
  let regions = (region AnyRegion:$body);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    `(` $inputs `)` $body prop-dict attr-dict-with-keyword `:` functional-type($inputs, results)
  }];

  let hasCanonicalizer=1;

  let extraClassDeclaration = [{

    /// Collect all primal input values
    ::llvm::SmallVector<::mlir::Value> getPrimalInputs() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffRegionOp, false>(
          *this);
    }

    /// Collect all input shadow values(for primals with activity marked as
    /// `enzyme_dup`/`enzyme_dupnoneed`
    ::llvm::SmallVector<::mlir::Value> getShadows() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffRegionOp, true,
                                                      true, false>(*this);
    }

    /// Collect all output co-tangent values(for outputs with ret_activity
    /// marked as `enzyme_active`/`enzyme_activenoneed`
    ::llvm::SmallVector<::mlir::Value> getDifferentialReturns() {
      return ::mlir::enzyme::detail::filterGradInputs<AutoDiffRegionOp, true,
                                                      false, true>(*this);
    }

    /// Collect OpOperands for all shadow and differential-return inputs.
    ::llvm::SmallVector<::mlir::OpOperand *> getShadowOperands() {
      return ::mlir::enzyme::detail::filterGradInputOperands<
          AutoDiffRegionOp, true, true, true>(*this);
    }

    /// Collect OpResults for all shadow/gradient outputs.
    ::llvm::SmallVector<::mlir::OpResult> getShadowResults() {
      return ::mlir::enzyme::detail::filterGradResults<AutoDiffRegionOp, true>(
          *this);
    }

  }];
}

def ForwardDiffRegionOp : Enzyme_Op<"fwddiff_region", [AutomaticAllocationScope]> {
  let summary = "Perform forward mode AD on a child region";
  let arguments = (ins Variadic<AnyType>:$inputs, ActivityArrayAttr:$activity, ActivityArrayAttr:$ret_activity, DefaultValuedAttr<I64Attr, "1">:$width, DefaultValuedAttr<BoolAttr, "false">:$strong_zero, OptionalAttr<StrAttr>:$fn);
  let regions = (region AnyRegion:$body);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    `(` $inputs `)` $body prop-dict attr-dict-with-keyword `:` functional-type($inputs, results)
  }];

  let hasCanonicalizer = 1;
  let extraClassDeclaration = [{

    /// Collect all primal input values
    ::llvm::SmallVector<::mlir::Value> getPrimalInputs() {
      return ::mlir::enzyme::detail::filterGradInputs<ForwardDiffRegionOp, false>(
          *this);
    }

    /// Collect all input shadow values(for primals with activity marked as
    /// `enzyme_dup`/`enzyme_dupnoneed`
    ::llvm::SmallVector<::mlir::Value> getShadows() {
      return ::mlir::enzyme::detail::filterGradInputs<ForwardDiffRegionOp, true,
                                                      true, false>(*this);
    }

    /// Collect OpOperands for all shadow inputs.
    ::llvm::SmallVector<::mlir::OpOperand *> getShadowOperands() {
      return ::mlir::enzyme::detail::filterGradInputOperands<
          ForwardDiffRegionOp, true, true, true>(*this);
    }

    /// Collect OpResults for all shadow outputs.
    ::llvm::SmallVector<::mlir::OpResult> getShadowResults() {
      return ::mlir::enzyme::detail::filterGradResults<ForwardDiffRegionOp,
                                                       true>(*this);
    }

  }];
}

def YieldOp : Enzyme_Op<"yield", [Pure, ReturnLike, Terminator,
    ParentOneOf<["AutoDiffRegionOp", "ForwardDiffRegionOp", "SplitRuleReverseOp", "SplitRuleAugmentedPrimalOp", "SplitRuleOp"]>]> {
  let summary = "Yield values at the end of an autodiff_region, or split rule ops";
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = [{
    attr-dict ($operands^ `:` type($operands))?
  }];
}

def BatchOp : Enzyme_Op<"batch",
    [DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Perform reverse mode AD on a funcop";
  let arguments = (ins FlatSymbolRefAttr:$fn, Variadic<AnyType>:$inputs, DenseI64ArrayAttr:$batch_shape);
  let results = (outs Variadic<AnyType>:$outputs);

  let assemblyFormat = [{
    $fn `(` $inputs `)` prop-dict attr-dict `:` functional-type($inputs, results)
  }];
}

def PushOp : Enzyme_Op<"push", [
    TypesMatchWith<"type of 'value' matches element type of 'cache'",
                   "cache", "value",
                   "::llvm::cast<enzyme::CacheType>($_self).getType()">]> {
  let summary = "Push value to cache";
  let arguments = (ins Arg<AnyType, "the cache to push to", [MemWrite]>:$cache, AnyType:$value);
}

def PopOp : Enzyme_Op<"pop", [
    TypesMatchWith<"type of 'output' matches element type of 'cache'",
                   "cache", "output",
                   "::llvm::cast<enzyme::CacheType>($_self).getType()">]> {
  let summary = "Retrieve information for the reverse mode pass.";
  let arguments = (ins Arg<AnyType, "the cache to pop from", [MemRead, MemWrite]>:$cache);
  let results = (outs AnyType:$output);
}

def BinomialProgressScalarOrTensor : AnyTypeOf<[
    AnySignlessIntegerOrIndex,
    TensorOf<[AnySignlessInteger, Index]>],
    "signless integer, index, or tensor thereof">;

def BinomialProgressOp : Enzyme_Op<"binomial_progress",
    [Pure, SameOperandsAndResultType]> {
  let summary = "Revolve binomial checkpointing split";
  let description = [{
    Given `num_steps` remaining iterations and a `budget` of available
    checkpoints, returns how many steps to advance before placing the next
    checkpoint. This is the classic Revolve "split" function used for binomial
    checkpointing of loops.

    Writing `beta(s, t) = C(s + t, t)` for the longest chain reversible with `s`
    checkpoints and at most `t` recomputations of each step, and taking `t`
    minimal with `beta(budget, t) >= num_steps`, every advance in

        [ num_steps - beta(budget-1, t) , beta(budget, t-1) ]

    attains that optimal `t`, and the interval is non-empty by Pascal's rule
    `beta(s,t) = beta(s-1,t) + beta(s,t-1)`. This op returns the lower edge,
    clamped to `[1, num_steps-1]`, which also lands within a few percent of the
    minimal *total* recomputation.

    Two boundary cases matter to callers. `num_steps <= 1` returns `num_steps`
    (so 0 or 1). `budget <= 1` returns `num_steps`: with one checkpoint left the
    entire remaining stretch is replayed from it, so the advance covers all of
    it. That is also what makes the advances chosen for successive slots sum to
    exactly the trip count across `budget` slots, which lets a driver that
    iterates once per checkpoint still reach the end of the primal.

    The result is an advance *distance*, not a repetition count: it grows like
    `num_steps`, not like `num_steps^(1/budget)`.

    `num_steps` and `budget` may be an index, a signless integer of any
    width, or a tensor thereof (with the result taking the same type). The
    tensor forms carry the scalar computation for dialects whose scalars are
    tensors: stablehlo callers use `tensor<i64>`, a rank-0 ranked tensor.
  }];
  let arguments = (ins BinomialProgressScalarOrTensor:$num_steps,
                       BinomialProgressScalarOrTensor:$budget);
  let results = (outs BinomialProgressScalarOrTensor:$result);
  let assemblyFormat = "$num_steps `,` $budget attr-dict `:` type($result)";
  let hasFolder = 1;
}

def InitOp : Enzyme_Op<"init",
    [DeclareOpInterfaceMethods<PromotableAllocationOpInterface>]> {
  let summary = "Create enzyme.gradient and enzyme.cache";
  let arguments = (ins );
  let results = (outs Res<AnyType, "", [MemAlloc<DefaultResource, 0, FullEffect>]>);
}

def Cache : Enzyme_Type<"Cache"> {
  let summary = "Cache for reverse pass";
  let description = [{
    "Cache for reverse pass"
  }];
  let parameters = (ins "Type":$type);
  let mnemonic = "Cache";
  let assemblyFormat = "`<` $type `>`";
}

def Tape : Enzyme_Type<"Tape"> {
  let summary = "Tape for reverse deferred";
  let description = [{
    "Tape for reverse deferred"
  }];
  let parameters = (ins);
  let mnemonic = "Tape";
}

def Gradient : Enzyme_Type<"Gradient"> {
  let summary = "Mutable storage for accumulating gradients";
  let description = [{
    Mutable storage for accumulating derivatives of immutable types (e.g. adding all the partial derivatives from users of a float64)
  }];
  let parameters = (ins "Type":$basetype);
  let mnemonic = "Gradient";
  let assemblyFormat = "`<` $basetype `>`";
}

def LoadOp : Enzyme_Op<"load",
    [TypesMatchWith<"type of 'result' matches element type of 'memref'",
                    "memref", "result",
                    "::llvm::cast<MemRefType>($_self).getElementType()">,
     AttrSizedOperandSegments]> {
  let summary = "Load from a memref, annotated with dimension sizes for dynamic dims";
  let arguments = (ins Arg<AnyMemRef, "the reference to load from",
                           [MemRead]>:$memref,
                       Variadic<Index>:$indices,
                       Variadic<Index>:$sizes,
                       DenseI64ArrayAttr:$static_sizes);
  let results = (outs AnyType:$result);
  let assemblyFormat = [{
    $memref `[` $indices `]` `(` custom<DynamicIndexList>($sizes, $static_sizes) `)` attr-dict `:` type($memref)
  }];
}

def StoreOp : Enzyme_Op<"store",
    [TypesMatchWith<"type of 'value' matches element type of 'memref'",
                     "memref", "value",
                     "::llvm::cast<MemRefType>($_self).getElementType()">,
     AttrSizedOperandSegments]> {
  let summary = "Store to a memref, annotated with dimension sizes for dynamic dims";
  let arguments = (ins AnyType:$value,
                       Arg<AnyMemRef, "the reference to store to",
                           [MemWrite]>:$memref,
                       Variadic<Index>:$indices,
                       Variadic<Index>:$sizes,
                       DenseI64ArrayAttr:$static_sizes);
  let assemblyFormat = [{
    $value `,` $memref `[` $indices `]` `(` custom<DynamicIndexList>($sizes, $static_sizes) `)` attr-dict `:` type($memref)
  }];
}

def FillZeroOp : Enzyme_Op<"fill_zero", []> {
  let summary = "Fill memory with zero values";
  let arguments = (ins Arg<AnyMemRef, "the argument to fill", [MemWrite]>:$memref);
  let assemblyFormat = [{
    $memref attr-dict `:` type($memref)
  }];
}

def SetOp : Enzyme_Op<"set",
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
     TypesMatchWith<"type of 'value' matches element type of 'gradient'",
                    "gradient", "value",
                    "::llvm::cast<enzyme::GradientType>($_self).getBasetype()">]> {
  let summary = "Store the current value of the gradient";
  let arguments = (ins Arg<AnyType, "the reference to store to",
                           [MemWrite]>:$gradient, AnyType : $value);
  let results = (outs );
}

def GetOp : Enzyme_Op<"get",
    [DeclareOpInterfaceMethods<PromotableMemOpInterface>,
     DeclareOpInterfaceMethods<SafeMemorySlotAccessOpInterface>,
     TypesMatchWith<"type of 'result' matches element type of 'gradient'",
                    "gradient", "result",
                    "::llvm::cast<enzyme::GradientType>($_self).getBasetype()">]> {
  let summary = "Load current value of gradient";
  let arguments = (ins Arg<AnyType, "the reference to load from",
                           [MemRead]>:$gradient);
  let results = (outs AnyType:$result);
}

def AddToOp : Enzyme_Op<"addTo", [Pure, Terminator, ReturnLike]>,
    Arguments<(ins Variadic<AnyType>:$values)> {
  let summary = "Linalg add to operation";
  let description = [{
    TODO
  }];
  let builders = [OpBuilder<(ins), [{ /* nothing to do */ }]>];
  let hasCustomAssemblyFormat = 0;
  let hasVerifier = 0;
}

def GenericAdjointOp : Enzyme_Op<"genericAdjoint", [AttrSizedOperandSegments]> {
  let description = [{ }];

  let arguments = (ins Variadic<AnyType>:$inputs,
                       Variadic<AnyShaped>:$outputs,
                       AffineMapArrayAttr:$indexing_maps,
                       ArrayAttr:$iterator_types,
                       OptionalAttr<StrAttr>:$doc,
                       OptionalAttr<StrAttr>:$library_call);
  let results = (outs Variadic<AnyRankedTensor>:$result_tensors);
  let regions = (region AnyRegion:$region);

}

def BroadcastOp : Enzyme_Op<"broadcast"> {
  let description = [{
  Broadcast the operand by adding extra dimensions with sizes provided by the `shape` attribute to the front.
  For scalar operands, ranked tensor is created.

  NOTE: Only works for scalar and *ranked* tensor operands for now.
  }];

  let arguments = (ins AnyType:$input, DenseI64ArrayAttr:$shape);
  let results = (outs AnyRankedTensor:$output);

  let builders = [
    OpBuilder<(ins "Value":$input, "ArrayRef<int64_t>":$shape)>
  ];
}

def TransposeOp : Enzyme_Op<"transpose", [Pure]> {
  let summary = "Transpose a ranked tensor according to a dimension permutation";
  let description = [{
    Permutes the dimensions of a ranked tensor `input` according to
    `permutation`, where output dimension `i` corresponds to input dimension
    `permutation[i]`.
  }];

  let arguments = (ins AnyRankedTensor:$input, DenseI64ArrayAttr:$permutation);
  let results = (outs AnyRankedTensor:$output);

  let assemblyFormat = [{
    $input prop-dict attr-dict `:` type($input) `->` type($output)
  }];

  let builders = [
    OpBuilder<(ins "Value":$input, "ArrayRef<int64_t>":$permutation)>
  ];
  let hasFolder = 1;
}

def IgnoreDerivativesOp : Enzyme_Op<"ignore_derivatives",
    [Pure, SameOperandsAndResultElementType, SameOperandsAndResultShape]> {
  let summary = "Prevents the flow of gradients (and higher-order derivatives) by creating a new value that is detached from the original value. This is an identity operation on the primal.";
  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $input attr-dict `:` type($input) `->` type($output)
  }];
}

def ConcatOp : Enzyme_Op<"concat"> {
  let summary = "Concatenate list of input arguments into a single batched value";
  let description = [{
    Concat list of input arguments into a generic value
  }];

  let arguments = (ins Variadic<AnyType>:$inputs);
  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    `(` $inputs `)` attr-dict `:` functional-type($inputs, results)
  }];
}

def ExtractOp : Enzyme_Op<"extract"> {
  let summary = "Extract value from batched operand at index";
  let description = [{
    Extract value from batched operand at index
  }];

  let arguments = (ins AnyType:$input, I64Attr:$index);
  let results = (outs AnyType:$output);

  let assemblyFormat = [{
     $input `[` $index `]` attr-dict `:` functional-type($input, results)
  }];
}

def DumpOp : Enzyme_Op<"dump"> {
  let summary = "Debug operation to dump a tensor value at runtime";
  let description = [{
    Debug operation that dumps a tensor value with a label.
  }];

  let arguments = (ins
    AnyType:$value,
    StrAttr:$label
  );

  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $value prop-dict attr-dict `:` functional-type($value, results)
  }];
}

def AtomicRMWOp : Enzyme_Op<"atomic_rmw", [
      AllTypesMatch<["value", "result"]>,
      TypesMatchWith<"value type matches element type of memref",
                     "memref", "value",
                     "::llvm::cast<MemRefType>($_self).getElementType()">,
      DeclareOpInterfaceMethods<ArithFastMathInterface>,
    ]> {
  let summary = "atomic rmw operation with ordering";
  let description = [{
    `ignore_denormal_mode` allows a floating-point operation to ignore the
    denormal mode, as on `llvm.atomicrmw`.
  }];

  let results = (outs AnyType:$result);

  let arguments = (ins
      AtomicRMWKindAttr:$kind,
      AtomicOrdering:$ordering,
      AnyType:$value,
      Arg<AnyMemRef, "the reference to rmw", [MemRead, MemWrite]>:$memref,
      Variadic<Index>:$indices,
      OptionalAttr<IntValidAlignment<I64Attr>>:$alignment,
      DefaultValuedAttr<Arith_FastMathAttr,
                        "::mlir::arith::FastMathFlags::none">:$fastmath,
      UnitAttr:$ignore_denormal_mode);

  let assemblyFormat = [{
    $kind $value `,` $memref `[` $indices `]` $ordering
    (`ignore_denormal_mode` $ignore_denormal_mode^)? (`fastmath` `` $fastmath^)?
    prop-dict attr-dict `:` `(` type($value) `,` type($memref) `)` `->`
    type($result)
  }];

  let hasCanonicalizeMethod = 1;
  let hasFolder = 1;

  let extraClassDeclaration = [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getMemref().getType());
    }
  }];
}

def AffineAtomicRMWOp : Enzyme_Op<"affine_atomic_rmw", [
      DeclareOpInterfaceMethods<ArithFastMathInterface>,
    ]> {
  let summary = "affine atomic rmw operation";
  let description = [{
    `ignore_denormal_mode` allows a floating-point operation to ignore the
    denormal mode, as on `llvm.atomicrmw`.
  }];

  let results = (outs AnyType:$result);

  let arguments = (ins AtomicRMWKindAttr:$kind, AtomicOrdering:$ordering,
      AnyType:$value,
      Arg<AnyMemRef, "the reference to rmw", [MemRead, MemWrite]>:$memref,
      Variadic<Index>:$indices, AffineMapAttr:$map,
      OptionalAttr<IntValidAlignment<I64Attr>>:$alignment,
      DefaultValuedAttr<Arith_FastMathAttr,
                        "::mlir::arith::FastMathFlags::none">:$fastmath,
      UnitAttr:$ignore_denormal_mode);

  let assemblyFormat = [{
    $kind $value `,` $memref `,` `(` $map `)` `[` $indices `]` $ordering
    (`ignore_denormal_mode` $ignore_denormal_mode^)? (`fastmath` `` $fastmath^)?
    prop-dict attr-dict `:` `(` type($value) `,` type($memref) `)` `->`
    type($result)
  }];

  let hasCanonicalizeMethod = 1;
  let hasFolder = 1;
}

#endif // ENZYME_OPS
