//===- ImpulseAttributes.td - Impulse dialect attributes ---*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef IMPULSE_ATTRIBUTES
#define IMPULSE_ATTRIBUTES

include "ImpulseEnums.td"
include "Dialect.td"

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

class Impulse_Attr<string name, string attrMnemonic, list<Trait> traits = []>
    : AttrDef<Impulse_Dialect, name, traits> {
  let mnemonic = attrMnemonic;
}

def RngDistributionAttr : EnumAttr<Impulse_Dialect, RngDistribution, "rng_distribution">;

def TransposeAttr : EnumAttr<Impulse_Dialect, Transpose, "transpose">;

def SupportAttr : Impulse_Attr<"Support", "support"> {
  let summary = "Support of a distribution";
  let description = [{
    The set of values on which a density is nonzero. INTERVAL reads
    `lower_bound` and `upper_bound`, GREATER_THAN reads `lower_bound`, and
    LESS_THAN reads `upper_bound`; the bounds are written `lower = a` and
    `upper = b`. For SIMPLEX, `event_size` is the length K of one simplex, and
    a value of m*K elements holds m simplices. The other kinds take no
    parameters.

    Each kind is the image of a bijection from unconstrained values: REAL x;
    POSITIVE exp(x); UNIT_INTERVAL 1 / (1 + exp(-x)); INTERVAL lower_bound +
    (upper_bound - lower_bound) / (1 + exp(-x)); GREATER_THAN lower_bound +
    exp(x); LESS_THAN upper_bound - exp(x), each elementwise; SIMPLEX the
    stick-breaking map from m*(K-1) values to m simplices. The unconstrained
    coordinates of a value are its preimage.
  }];
  let parameters = (ins
    "SupportKind":$kind,
    OptionalParameter<"FloatAttr">:$lower_bound,
    OptionalParameter<"FloatAttr">:$upper_bound,
    OptionalParameter<"IntegerAttr">:$event_size
  );
  let extraClassDeclaration = [{
    /// The number of unconstrained values that `constrainedSize` values on
    /// this support map to: K - 1 per simplex of K for SIMPLEX, else
    /// `constrainedSize`.
    int64_t getUnconstrainedSize(int64_t constrainedSize) const;
  }];
  // Comma-led optional groups cannot parse `<LESS_THAN, upper = y>`.
  let assemblyFormat = [{
    `<` $kind `` custom<SupportParams>($lower_bound, $upper_bound, $event_size)
    `>`
  }];
}

def HMCConfigAttr : Impulse_Attr<"HMCConfig", "hmc_config"> {
  let summary = "Configuration for HMC inference";
  let description = [{
    Parameters of Hamiltonian Monte Carlo with a fixed trajectory.
    - trajectory_length: the integration time of one transition.
    - adapt_step_size (default true): adapt the step size during warmup by
      dual averaging toward a mean acceptance probability of 0.8.
    - adapt_mass_matrix (default true): adapt the inverse mass matrix during
      warmup to the covariance of the warmup samples.
    - num_steps (default 0): when positive, each transition takes exactly
      `num_steps` leapfrog steps of the current step size and
      `trajectory_length` is ignored; when 0, it takes
      ceil(trajectory_length / step_size) steps of size
      trajectory_length / ceil(trajectory_length / step_size).
  }];
  let parameters = (ins
    "FloatAttr":$trajectory_length,
    DefaultValuedParameter<"bool", "true">:$adapt_step_size,
    DefaultValuedParameter<"bool", "true">:$adapt_mass_matrix,
    DefaultValuedParameter<"int64_t", "0">:$num_steps
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

def NUTSConfigAttr : Impulse_Attr<"NUTSConfig", "nuts_config"> {
  let summary = "Configuration for NUTS inference";
  let description = [{
    Parameters of the No-U-Turn Sampler.
    - max_tree_depth (default 10): the maximum depth of the trajectory tree; a
      transition takes at most 2^max_tree_depth - 1 leapfrog steps.
    - max_delta_energy (default 1000): a leapfrog step whose energy exceeds
      the initial energy of the transition by more than this diverges.
    - adapt_step_size (default true): adapt the step size during warmup by
      dual averaging toward a mean acceptance probability of 0.8.
    - adapt_mass_matrix (default true): adapt the inverse mass matrix during
      warmup to the covariance of the warmup samples.
  }];
  let parameters = (ins
    DefaultValuedParameter<"int64_t", "10">:$max_tree_depth,
    OptionalParameter<"FloatAttr">:$max_delta_energy,
    DefaultValuedParameter<"bool", "true">:$adapt_step_size,
    DefaultValuedParameter<"bool", "true">:$adapt_mass_matrix
  );
  let assemblyFormat = "`<` struct(params) `>`";
}

def SymbolAttr : Impulse_Attr<"Symbol", "symbol"> {
  let summary = "Name of a sample site within its model";
  let description = [{
    An opaque integer that names a sample site within its model; the sites of
    one model must have distinct symbols.
  }];
  let parameters = (ins "uint64_t":$id);
  let assemblyFormat = "`<` $id `>`";
}

def AddressAttr : TypedArrayAttrBase<SymbolAttr, "Address as an array of symbols">;
def AddressArrayAttr : TypedArrayAttrBase<AddressAttr, "Array of addresses">;

#endif // IMPULSE_ATTRIBUTES
