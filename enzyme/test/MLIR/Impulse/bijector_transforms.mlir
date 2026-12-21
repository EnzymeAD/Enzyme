// RUN: %eopt --expand-impulse --canonicalize --split-input-file %s | FileCheck %s

// HMC and NUTS move constrained sites in unconstrained coordinates.

// z = logit(x); logdet = -softplus(z) - softplus(-z).
module {
  func.func private @d(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @lp(%x : tensor<f64>, %p : tensor<f64>) -> tensor<f64>
  func.func @test(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @d(%rng, %p) <{ logpdf_fn = @lp, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<UNIT_INTERVAL> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }
  func.func @nuts(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[0.5]]> : tensor<1x1xf64>
    %imm = arith.constant dense<[[1.0]]> : tensor<1x1xf64>
    %ss = arith.constant dense<0.1> : tensor<f64>
    %res:4 = impulse.infer @test(%rng, %p) given %init_trace
      init_inverse_mass_matrix = %imm init_step_size = %ss
      <{ nuts_config = #impulse.nuts_config<max_tree_depth = 1>, name = "nuts", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK-LABEL: func.func @nuts
// CHECK: %[[X:.+]] = impulse.slice %{{.+}} {{.*}} : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[OMX:.+]] = arith.subf %{{.+}}, %[[X]] : tensor<1xf64>
// CHECK-NEXT: %[[LX:.+]] = math.log %[[X]] : tensor<1xf64>
// CHECK-NEXT: %[[L1MX:.+]] = math.log %[[OMX]] : tensor<1xf64>
// CHECK-NEXT: %[[Z:.+]] = arith.subf %[[LX]], %[[L1MX]] : tensor<1xf64>
// CHECK: math.log1p %{{.+}} : tensor<1xf64>
// CHECK: math.log1p %{{.+}} : tensor<1xf64>
// CHECK: %[[LSP:.+]] = arith.negf %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[LP:.+]] = arith.subf %[[LSP]], %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[SUM:.+]] = impulse.dot %[[LP]], %{{.+}}
// CHECK: enzyme.autodiff_region
// CHECK: impulse.logistic %{{.+}} : (tensor<1xf64>) -> tensor<1xf64>

// -----

// z = logit((x-a)/(b-a)); logdet adds the constant n*log(b-a).
module {
  func.func private @d(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @lp(%x : tensor<f64>, %p : tensor<f64>) -> tensor<f64>
  func.func @test(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @d(%rng, %p) <{ logpdf_fn = @lp, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<INTERVAL, lower = 2.000000e+00 : f64, upper = 5.000000e+00 : f64> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }
  func.func @nuts(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[0.3]]> : tensor<1x1xf64>
    %imm = arith.constant dense<[[1.0]]> : tensor<1x1xf64>
    %ss = arith.constant dense<0.1> : tensor<f64>
    %res:4 = impulse.infer @test(%rng, %p) given %init_trace
      init_inverse_mass_matrix = %imm init_step_size = %ss
      <{ nuts_config = #impulse.nuts_config<max_tree_depth = 1>, name = "nuts", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK-LABEL: func.func @nuts
// CHECK: %[[X:.+]] = impulse.slice %{{.+}} {{.*}} : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[SH:.+]] = arith.subf %[[X]], %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[NORM:.+]] = arith.divf %[[SH]], %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[OMN:.+]] = arith.subf %{{.+}}, %[[NORM]] : tensor<1xf64>
// CHECK-NEXT: %[[LN:.+]] = math.log %[[NORM]] : tensor<1xf64>
// CHECK-NEXT: %[[L1MN:.+]] = math.log %[[OMN]] : tensor<1xf64>
// CHECK-NEXT: %[[Z:.+]] = arith.subf %[[LN]], %[[L1MN]] : tensor<1xf64>
// CHECK: math.log1p %{{.+}} : tensor<1xf64>
// CHECK: math.log1p %{{.+}} : tensor<1xf64>
// CHECK: %[[LP:.+]] = arith.subf %{{.+}}, %{{.+}} : tensor<1xf64>
// CHECK: %[[SUM:.+]] = impulse.dot %[[LP]], %{{.+}}
// CHECK: arith.addf %[[SUM]], %{{.+}} : tensor<f64>
// CHECK: enzyme.autodiff_region
// CHECK: %[[SIG:.+]] = impulse.logistic %{{.+}} : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[SC:.+]] = arith.mulf %[[SIG]], %{{.+}} : tensor<1xf64>

// -----

module {
  func.func private @d(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @lp(%x : tensor<f64>, %p : tensor<f64>) -> tensor<f64>
  func.func @test(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @d(%rng, %p) <{ logpdf_fn = @lp, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<GREATER_THAN, lower = 1.000000e+00 : f64> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }
  func.func @nuts(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[2.0]]> : tensor<1x1xf64>
    %imm = arith.constant dense<[[1.0]]> : tensor<1x1xf64>
    %ss = arith.constant dense<0.1> : tensor<f64>
    %res:4 = impulse.infer @test(%rng, %p) given %init_trace
      init_inverse_mass_matrix = %imm init_step_size = %ss
      <{ nuts_config = #impulse.nuts_config<max_tree_depth = 1>, name = "nuts", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK-LABEL: func.func @nuts
// CHECK: %[[X:.+]] = impulse.slice %{{.+}} {{.*}} : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[SH:.+]] = arith.subf %[[X]], %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[Z:.+]] = math.log %[[SH]] : tensor<1xf64>
// CHECK: impulse.dot %{{.+}}, %{{.+}} {{.*}} -> tensor<f64>
// CHECK: enzyme.autodiff_region
// CHECK: %[[E:.+]] = math.exp %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[C:.+]] = arith.addf %[[E]], %{{.+}} : tensor<1xf64>

// -----

module {
  func.func private @d(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @lp(%x : tensor<f64>, %p : tensor<f64>) -> tensor<f64>
  func.func @test(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @d(%rng, %p) <{ logpdf_fn = @lp, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<LESS_THAN, upper = 4.000000e+00 : f64> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }
  func.func @nuts(%rng : tensor<2xui64>, %p : tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[2.0]]> : tensor<1x1xf64>
    %imm = arith.constant dense<[[1.0]]> : tensor<1x1xf64>
    %ss = arith.constant dense<0.1> : tensor<f64>
    %res:4 = impulse.infer @test(%rng, %p) given %init_trace
      init_inverse_mass_matrix = %imm init_step_size = %ss
      <{ nuts_config = #impulse.nuts_config<max_tree_depth = 1>, name = "nuts", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK-LABEL: func.func @nuts
// CHECK: %[[X:.+]] = impulse.slice %{{.+}} {{.*}} : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[SH:.+]] = arith.subf %{{.+}}, %[[X]] : tensor<1xf64>
// CHECK-NEXT: %[[Z:.+]] = math.log %[[SH]] : tensor<1xf64>
// CHECK: impulse.dot %{{.+}}, %{{.+}} {{.*}} -> tensor<f64>
// CHECK: enzyme.autodiff_region
// CHECK: %[[E:.+]] = math.exp %{{.+}} : tensor<1xf64>
// CHECK-NEXT: %[[C:.+]] = arith.subf %{{.+}}, %[[E]] : tensor<1xf64>

// -----

module {
  func.func private @exponential(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @logpdf(%x : tensor<f64>, %rate : tensor<f64>) -> tensor<f64>

  func.func @test(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @exponential(%rng, %rate) <{ logpdf_fn = @logpdf, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<POSITIVE> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %t:2 = impulse.sample @exponential(%s#0, %rate) <{ logpdf_fn = @logpdf, symbol = #impulse.symbol<2>, name="t", support = #impulse.support<POSITIVE> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %t#0, %t#1 : tensor<2xui64>, tensor<f64>
  }

  // CHECK-LABEL: func.func @hmc
  func.func @hmc(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<1x2xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[1.0, 1.0]]> : tensor<1x2xf64>

    %inverse_mass_matrix = arith.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
    %step_size = arith.constant dense<0.1> : tensor<f64>

    %res:4 = impulse.infer @test(%rng, %rate) given %init_trace
      init_inverse_mass_matrix = %inverse_mass_matrix
      init_step_size = %step_size
      <{ hmc_config = #impulse.hmc_config<trajectory_length = 1.000000e+00 : f64>, name = "hmc", selection = [[#impulse.symbol<1>], [#impulse.symbol<2>]], all_addresses = [[#impulse.symbol<1>], [#impulse.symbol<2>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<f64>, tensor<1x2xf64>, tensor<2x2xf64>, tensor<f64>) -> (tensor<1x2xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x2xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK: %[[INIT_TRACE:.+]] = arith.constant dense<1.0{{.*}}> : tensor<1x2xf64>
// CHECK: impulse.dynamic_slice %[[INIT_TRACE]]
// CHECK: impulse.dynamic_update_slice
// CHECK: impulse.dynamic_slice %[[INIT_TRACE]]
// CHECK: %[[EXTRACTED_POS:.+]] = impulse.dynamic_update_slice
// CHECK: %[[FLATTENED:.+]] = impulse.reshape %[[EXTRACTED_POS]] : (tensor<1x2xf64>) -> tensor<2xf64>

// CHECK: %[[SAMPLE1:.+]] = impulse.slice %[[FLATTENED]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[LOG1:.+]] = math.log %[[SAMPLE1]] : tensor<1xf64>
// CHECK-NEXT: %[[SAMPLE2:.+]] = impulse.slice %[[FLATTENED]] <start_indices = [1], limit_indices = [2], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[LOG2:.+]] = math.log %[[SAMPLE2]] : tensor<1xf64>

// One whole-slice dynamic_update_slice per site, not a per-element scatter.
// CHECK-NEXT: %[[POS1:.+]] = impulse.dynamic_update_slice %{{.+}}, %[[LOG1]], %{{.+}} : (tensor<2xf64>, tensor<1xf64>, tensor<i64>) -> tensor<2xf64>
// CHECK-NEXT: %[[UNCONSTRAINED_POS:.+]] = impulse.dynamic_update_slice %[[POS1]], %[[LOG2]], %{{.+}} : (tensor<2xf64>, tensor<1xf64>, tensor<i64>) -> tensor<2xf64>
// CHECK-NEXT: %[[UNCONSTRAINED_POS_2D:.+]] = impulse.reshape %[[UNCONSTRAINED_POS]] : (tensor<2xf64>) -> tensor<1x2xf64>

// The initial generate reads the constrained position.
// CHECK: impulse.dynamic_slice
// CHECK: impulse.dynamic_update_slice
// CHECK: impulse.dynamic_slice
// CHECK: impulse.dynamic_update_slice
// CHECK: %[[INIT_GEN:.+]]:4 = call @test.generate{{.*}}(%{{.+}}, %{{.+}}, %{{.+}})
// CHECK: %[[NEG_WEIGHT:.+]] = arith.negf %[[INIT_GEN]]#1 : tensor<f64>

// CHECK: %[[JAC_POS:.+]] = impulse.reshape %[[UNCONSTRAINED_POS_2D]] : (tensor<1x2xf64>) -> tensor<2xf64>
// CHECK: %[[Z1:.+]] = impulse.slice %[[JAC_POS]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[SUM1:.+]] = impulse.dot %[[Z1]], %{{.+}} {{.*}} : (tensor<1xf64>, tensor<1xf64>) -> tensor<f64>
// CHECK: %[[PARTIAL_SUM:.+]] = arith.addf %[[SUM1]], %{{.+}} : tensor<f64>
// CHECK: %[[Z2:.+]] = impulse.slice %[[JAC_POS]] <start_indices = [1], limit_indices = [2], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[SUM2:.+]] = impulse.dot %[[Z2]], %{{.+}} {{.*}} : (tensor<1xf64>, tensor<1xf64>) -> tensor<f64>
// CHECK: %[[TOTAL_JACOBIAN:.+]] = arith.addf %[[PARTIAL_SUM]], %[[SUM2]] : tensor<f64>

// CHECK: %[[U0:.+]] = arith.subf %[[NEG_WEIGHT]], %[[TOTAL_JACOBIAN]] : tensor<f64>

// CHECK: %[[AUTODIFF:.+]] = enzyme.autodiff_region(%[[UNCONSTRAINED_POS_2D]], %{{.+}}) {
// CHECK: ^bb0(%[[ARG:.+]]: tensor<1x2xf64>):
// CHECK: %[[ARG_1D:.+]] = impulse.reshape %[[ARG]] : (tensor<1x2xf64>) -> tensor<2xf64>
// CHECK-NEXT: %[[Z_SAMPLE1:.+]] = impulse.slice %[[ARG_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[EXP1:.+]] = math.exp %[[Z_SAMPLE1]] : tensor<1xf64>
// CHECK-NEXT: %[[Z_SAMPLE2:.+]] = impulse.slice %[[ARG_1D]] <start_indices = [1], limit_indices = [2], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[EXP2:.+]] = math.exp %[[Z_SAMPLE2]] : tensor<1xf64>

// CHECK-NEXT: %[[C_POS1:.+]] = impulse.dynamic_update_slice %{{.+}}, %[[EXP1]], %{{.+}} : (tensor<2xf64>, tensor<1xf64>, tensor<i64>) -> tensor<2xf64>
// CHECK-NEXT: %[[CONSTRAINED_POS:.+]] = impulse.dynamic_update_slice %[[C_POS1]], %[[EXP2]], %{{.+}} : (tensor<2xf64>, tensor<1xf64>, tensor<i64>) -> tensor<2xf64>
// CHECK-NEXT: impulse.reshape %[[CONSTRAINED_POS]] : (tensor<2xf64>) -> tensor<1x2xf64>
// CHECK: %[[GEN_RES:.+]]:4 = func.call @test.generate{{.*}}
// CHECK: %[[NEG_GEN_WEIGHT:.+]] = arith.negf %[[GEN_RES]]#1 : tensor<f64>

// CHECK: %[[ARG_1D_2:.+]] = impulse.reshape %[[ARG]] : (tensor<1x2xf64>) -> tensor<2xf64>
// CHECK: %[[ARG_Z1:.+]] = impulse.slice %[[ARG_1D_2]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[ARG_DOT1:.+]] = impulse.dot %[[ARG_Z1]], %{{.+}}
// CHECK: %[[ARG_PARTIAL:.+]] = arith.addf %[[ARG_DOT1]], %{{.+}} : tensor<f64>
// CHECK: %[[ARG_Z2:.+]] = impulse.slice %[[ARG_1D_2]] <start_indices = [1], limit_indices = [2], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[ARG_DOT2:.+]] = impulse.dot %[[ARG_Z2]], %{{.+}}
// CHECK: %[[JAC_SUM:.+]] = arith.addf %[[ARG_PARTIAL]], %[[ARG_DOT2]] : tensor<f64>
// CHECK: %[[ADJUSTED_U:.+]] = arith.subf %[[NEG_GEN_WEIGHT]], %[[JAC_SUM]] : tensor<f64>
// CHECK: enzyme.yield %[[ADJUSTED_U]], %{{.+}} : tensor<f64>, tensor<2xui64>
// CHECK: }

// CHECK: impulse.for

// CHECK: enzyme.autodiff_region
// CHECK: math.exp
// CHECK: math.exp
// CHECK: call @test.generate
// CHECK: enzyme.yield
// CHECK: }

// CHECK: math.exp
// CHECK: arith.minimumf
// CHECK: impulse.random
// CHECK: arith.cmpf olt
// CHECK: %[[FINAL_SELECT:.+]] = impulse.select
// CHECK: %[[FINAL_1D:.+]] = impulse.reshape %[[FINAL_SELECT]] : (tensor<1x2xf64>) -> tensor<2xf64>
// CHECK: %[[FINAL_SAMPLE1:.+]] = impulse.slice %[[FINAL_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[FINAL_EXP1:.+]] = math.exp %[[FINAL_SAMPLE1]] : tensor<1xf64>
// CHECK: %[[FINAL_SAMPLE2:.+]] = impulse.slice %[[FINAL_1D]] <start_indices = [1], limit_indices = [2], strides = [1]> : (tensor<2xf64>) -> tensor<1xf64>
// CHECK: %[[FINAL_EXP2:.+]] = math.exp %[[FINAL_SAMPLE2]] : tensor<1xf64>

// CHECK: impulse.dynamic_update_slice
// CHECK: return

// CHECK-LABEL: func.func @test.generate
// CHECK: impulse.slice %{{.+}} <start_indices = [0, 0], limit_indices = [1, 1], strides = [1, 1]>
// CHECK: impulse.reshape
// CHECK: call @logpdf
// CHECK: impulse.slice %{{.+}} <start_indices = [0, 1], limit_indices = [1, 2], strides = [1, 1]>
// CHECK: impulse.reshape
// CHECK: call @logpdf
// CHECK: return

// -----

// K = 3 simplex: the trace is 3 wide, the unconstrained position K - 1 = 2.

module {
  func.func private @dirichlet(%rng : tensor<2xui64>, %alpha : tensor<3xf64>) -> (tensor<2xui64>, tensor<3xf64>)
  func.func private @logpdf(%x : tensor<3xf64>, %alpha : tensor<3xf64>) -> tensor<f64>

  func.func @test(%rng : tensor<2xui64>, %alpha : tensor<3xf64>) -> (tensor<2xui64>, tensor<3xf64>) {
    %s:2 = impulse.sample @dirichlet(%rng, %alpha) <{ logpdf_fn = @logpdf, symbol = #impulse.symbol<1>, name="s", support = #impulse.support<SIMPLEX, event_size = 3 : i64> }> : (tensor<2xui64>, tensor<3xf64>) -> (tensor<2xui64>, tensor<3xf64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<3xf64>
  }

  // CHECK-LABEL: func.func @nuts
  func.func @nuts(%rng : tensor<2xui64>, %alpha : tensor<3xf64>) -> (tensor<1x3xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>) {
    %init_trace = arith.constant dense<[[0.2, 0.3, 0.5]]> : tensor<1x3xf64>
    %inverse_mass_matrix = arith.constant dense<[[1.0, 0.0], [0.0, 1.0]]> : tensor<2x2xf64>
    %step_size = arith.constant dense<0.1> : tensor<f64>

    %res:4 = impulse.infer @test(%rng, %alpha) given %init_trace
      init_inverse_mass_matrix = %inverse_mass_matrix
      init_step_size = %step_size
      <{ nuts_config = #impulse.nuts_config<max_tree_depth = 2>, name = "nuts", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
      : (tensor<2xui64>, tensor<3xf64>, tensor<1x3xf64>, tensor<2x2xf64>, tensor<f64>) -> (tensor<1x3xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>)
    return %res#0, %res#1, %res#2, %res#3 : tensor<1x3xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>
  }
}

// CHECK: %[[GATHER:.+]] = impulse.dynamic_update_slice %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}} : (tensor<1x3xf64>, tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[U1D:.+]] = impulse.reshape %[[GATHER]] : (tensor<1x3xf64>) -> tensor<3xf64>
// CHECK-NEXT: %[[USLICE:.+]] = impulse.slice %[[U1D]] <start_indices = [0], limit_indices = [3], strides = [1]> : (tensor<3xf64>) -> tensor<3xf64>
// CHECK-NEXT: %[[YMAT:.+]] = impulse.reshape %[[USLICE]] : (tensor<3xf64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[YCROP:.+]] = impulse.slice %[[YMAT]] <start_indices = [0, 0], limit_indices = [1, 2], strides = [1, 1]> : (tensor<1x3xf64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[CUM:.+]] = impulse.dot %[[YCROP]], %{{.+}} {{.*}} : (tensor<1x2xf64>, tensor<2x2xf64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[Z1M:.+]] = arith.subf %{{.+}}, %[[CUM]] : tensor<1x2xf64>
// CHECK-NEXT: %[[RATIO:.+]] = arith.divf %[[YCROP]], %[[Z1M]] : tensor<1x2xf64>
// CHECK-NEXT: %[[LOGR:.+]] = math.log %[[RATIO]] : tensor<1x2xf64>
// CHECK-NEXT: %[[X:.+]] = arith.addf %[[LOGR]], %{{.+}} : tensor<1x2xf64>
// CHECK-NEXT: %[[XFLAT:.+]] = impulse.reshape %[[X]] : (tensor<1x2xf64>) -> tensor<2xf64>
// CHECK-NEXT: %[[UPOS:.+]] = impulse.reshape %[[XFLAT]] : (tensor<2xf64>) -> tensor<1x2xf64>

// CHECK: enzyme.autodiff_region(%[[UPOS]], %{{.+}})
// CHECK: %[[XSHC:.+]] = arith.subf %{{.+}}, %{{.+}} : tensor<1x2xf64>
// CHECK-NEXT: %[[ZC:.+]] = impulse.logistic %[[XSHC]] : (tensor<1x2xf64>) -> tensor<1x2xf64>
// CHECK-NEXT: %{{.+}} = arith.maximumf %[[XSHC]], %{{.+}} : tensor<1x2xf64>
// CHECK: math.log1p %{{.+}} : tensor<1x2xf64>
// CHECK: %[[LOG1MZC:.+]] = arith.negf %{{.+}} : tensor<1x2xf64>
// CHECK-NEXT: %[[LOGPC:.+]] = impulse.dot %[[LOG1MZC]], %{{.+}} {{.*}} : (tensor<1x2xf64>, tensor<2x2xf64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[PC:.+]] = math.exp %[[LOGPC]] : tensor<1x2xf64>
// CHECK-NEXT: %[[YBODY:.+]] = arith.mulf %[[ZC]], %[[PC]] : tensor<1x2xf64>
// CHECK-NEXT: %[[TOTAL:.+]] = impulse.dot %[[LOG1MZC]], %{{.+}} {{.*}} : (tensor<1x2xf64>, tensor<2x1xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[REM:.+]] = math.exp %[[TOTAL]] : tensor<1x1xf64>
// CHECK-NEXT: %[[YBUF0:.+]] = impulse.dynamic_update_slice %{{.+}}, %[[YBODY]], %{{.+}}, %{{.+}} : (tensor<1x3xf64>, tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[YBUF1:.+]] = impulse.dynamic_update_slice %[[YBUF0]], %[[REM]], %{{.+}}, %{{.+}} : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>

// CHECK: impulse.for
// CHECK-SAME: iter_args({{.*}} : tensor<1x2xf64>, tensor<1x2xf64>, tensor<f64>, tensor<2xui64>, tensor<1x3xf64>, tensor<1x2xi1>, tensor<1xf64>)

