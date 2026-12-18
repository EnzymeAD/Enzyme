//===- Passes.td - Poseidon MLIR passes -----------------------------------===//
//
// Part of the Poseidon Project, under the Apache License v2.0 with LLVM
// Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef POSEIDON_MLIR_PASSES
#define POSEIDON_MLIR_PASSES

include "mlir/Pass/PassBase.td"

def PoseidonRewritePass : Pass<"poseidon-rewrite", "func::FuncOp"> {
  let summary = "Rewrite chains of elementwise floating-point tensor ops";
  let description = [{
    Finds chains of elementwise ops on floating-point tensors, writes each
    chain as an FPCore expression, asks Herbie for a more accurate expression,
    and replaces the chain with the one Herbie returns. The ops are those of
    the dialects that have an FPCoreDialectInterface, and a rewrite is built
    from the ops of the dialect of the op it replaces.

    Herbie's answers come from a results.json of an earlier run
    (herbie-results), or from running Herbie on each function (run-herbie).
    Without either, the chains are only found.

    With profile, a JSON file of poseidon-profile's results, each core states
    the range of each of its inputs as its :pre, so that Herbie samples where
    the program runs. The file maps each core's name to its "ranges", an
    object from input name to [min, max], and its "sensitivity", the SumSens,
    SumGrad, SumAbsGrad and NonFinite poseidon-profile describes, e.g.
    {"f/0": {"ranges": {"x0": [1e8, 1e15]}, "sensitivity": {"SumSens": 2.5,
    "SumGrad": -4, "SumAbsGrad": 4, "NonFinite": 0}}}, where a number may
    also be one of "inf", "-inf" and "nan". A core with an input that takes
    one value, or not only finite ones, or with a SumAbsGrad and a NonFinite
    of 0, which no result depends on, is left as is.

    With candidates, a directory, the candidates of each core Herbie
    answered for that can be built are written to <function>.json, with
    Herbie's error and cost: {"f/0": {"start": 25.1, "candidates":
    [{"expr": "...", "error": 10.7, "cost": 3.2}, ...]}}. With choice=measured,
    the pass chooses nothing: it builds, for each core choices names, the
    expression it names, e.g. {"f/0": "(log1p.f32 x0)"}, and leaves the
    other cores as they are. The program that calls it measures which
    candidate is best on its own inputs.

    Rules over sum reductions and products propose candidates too, each
    match a unit of its own, <function>/r<k> in the order the ops are
    walked, listed in candidates with no error or cost: at a + or - of two
    sums over the same dimensions, merge-sums (sum(a) - sum(b) as
    sum(a - b)) and merge-sums-wide (the same in the next wider type); at a
    sum, wide-accumulator (accumulated in the next wider type and rounded at
    once) and wide-through (rounded after the add and subtract ops that
    consume it, which compute in the wider type); at a contraction with free
    dimensions, wide-product and wide-product-through, likewise; at
    sqrt(sum(x * x)), scaled-norm (scaled by the greatest |x|); at a sum over
    windows, and at a tree of add and subtract ops of at least
    unrolled-sum-min-terms terms, wide-accumulator and wide-through, a term
    that is a product multiplied in the wider type. Each but merge-sums and
    scaled-norm is also offered in limbs, its value the unevaluated sum of
    floats: of an f32 root in 2 and 3 f32 and 2 f64 (named with
    "-2xf32", "-3xf32", "-2xf64"), of an f64 root in 2 and 3 f64, with
    products exact and sums as MultiFloats.jl adds; a contraction with free
    dimensions only up to limb-product-max-terms terms. Only choices builds
    them, e.g. {"f/r0": "merge-sums"}. A rewrite reads only its own inputs,
    as earlier rewrites left them, so overlapping units may be chosen
    together; a chosen rule whose root another chosen rewrite replaced is
    not applied, with a remark.
  }];
  let options = [
    Option<"remarkFPCore", "remark-fpcore", "bool", /*default=*/"false",
           "Emit a remark on each chain output with its FPCore expression, "
           "and with its sensitivity from the profile">,
    Option<"herbieResults", "herbie-results", "std::string",
           /*default=*/"\"\"",
           "A results.json from an earlier Herbie run, read instead of "
           "running Herbie">,
    Option<"profile", "profile", "std::string", /*default=*/"\"\"",
           "A JSON file of the input ranges and the sensitivity of each core">,
    Option<"choice", "choice", "mlir::poseidon::CandidateChoice",
           /*default=*/"mlir::poseidon::CandidateChoice::Random",
           "How a rewrite is chosen among the candidates that can be built",
           [{::llvm::cl::values(
             clEnumValN(mlir::poseidon::CandidateChoice::Random, "random",
                        "At random, drawn from the seed"),
             clEnumValN(mlir::poseidon::CandidateChoice::MostAccurate,
                        "most-accurate",
                        "The lowest error Herbie estimates, then the lowest "
                        "cost"),
             clEnumValN(mlir::poseidon::CandidateChoice::Measured,
                        "measured",
                        "The one choices names, chosen by measuring the "
                        "program; none without choices"))}]>,
    Option<"candidates", "candidates", "std::string", /*default=*/"\"\"",
           "A directory to write, for each function, the candidates of its "
           "cores that can be built, to <function>.json">,
    Option<"choices", "choices", "std::string", /*default=*/"\"\"",
           "With choice=measured, a JSON file of the candidate to build for "
           "each core, by core name">,
    Option<"unrolledSumMinTerms", "unrolled-sum-min-terms", "unsigned",
           /*default=*/"8",
           "The fewest terms of a tree of add and subtract ops that is "
           "offered as a sum unit">,
    Option<"limbProductMaxTerms", "limb-product-max-terms", "uint64_t",
           /*default=*/"16777216",
           "The most terms (result elements times the contracted extent) of "
           "a contraction with free dimensions that is offered in more than "
           "one limb, where each term is built">,
    Option<"seed", "seed", "uint64_t", /*default=*/"0",
           "Seed of the random choice among Herbie's candidates">,
    Option<"runHerbie", "run-herbie", "bool", /*default=*/"false",
           "Run Herbie on each function's chains (ignored with "
           "herbie-results)">,
    Option<"herbieBinary", "herbie-binary", "std::string",
           /*default=*/"\"\"",
           "The Herbie executable (empty: the one configured at build time)">,
    Option<"herbiePlatform", "herbie-platform", "std::string",
           /*default=*/"\"\"",
           "A Herbie platform: a .rkt file, or a name compiled into Herbie "
           "(empty: Herbie's default)">,
    Option<"herbieTimeout", "herbie-timeout", "unsigned", /*default=*/"1800",
           "Seconds Herbie may spend on one function (0: no limit)">,
    Option<"herbieThreads", "herbie-threads", "int", /*default=*/"8",
           "Herbie worker threads, one process each">,
    Option<"herbieSeed", "herbie-seed", "unsigned", /*default=*/"239778888",
           "Herbie's own random seed">,
    Option<"herbieCache", "herbie-cache", "std::string",
           /*default=*/"\"./.poseidon\"",
           "Directory of cached Herbie results (empty: no cache)">,
  ];
}

def PoseidonProfilePass : Pass<"poseidon-profile", "ModuleOp"> {
  let summary = "Return the input ranges and the sensitivity of "
                "poseidon-rewrite's cores";
  let description = [{
    Adds results to each function with chains, for each core poseidon-rewrite
    would write, in its order. First, for each of the core's inputs, the
    least and then the greatest element of the input, with the result
    attribute poseidon.bound, "min" or "max", and poseidon.input, the input's
    name. Then the statistics LLVM Poseidon's profiler keeps of an
    instruction's adjoint g and value v, here over the elements of the core's
    output where both are finite: SumSens, the sum of |g v|; SumGrad, the sum
    of g; and SumAbsGrad, the sum of |g|. Then NonFinite, the number of the
    other elements, where g is not 0. Each has poseidon.sensitivity, the
    statistic's name. All are 0-d tensors with poseidon.core, the core's
    name. Running the function gives the profile poseidon-rewrite reads.

    The adjoint g of a core's output is the derivative of the sum of the
    elements of the function's floating-point results with respect to the
    output, as the uses outside its chain read it. It is computed by
    enzyme.autodiff, in reverse mode, of a private clone of the function
    named <function>.poseidon.perturbed, in which those uses read the output
    plus a new argument, at 0; the enzyme pass then differentiates it.

    The function must have no callers in the module, its floating-point
    results must be ranked tensors, and every core must be computed in its
    entry block.
  }];
  let dependentDialects = ["enzyme::EnzymeDialect"];
}

#endif // POSEIDON_MLIR_PASSES
