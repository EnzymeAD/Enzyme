// RUN: %eopt --expand-impulse --split-input-file %s | FileCheck %s

// The position holds the nested site first and the top-level site second, as in
// `selection`. The trace has them in the other order.

module {
  func.func private @normal(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @logpdf(%x : tensor<f64>, %mean : tensor<f64>) -> tensor<f64>

  func.func @inner(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %z:2 = impulse.sample @normal(%rng, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<11> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %y:2 = impulse.sample @normal(%z#0, %z#1) <{ logpdf = @logpdf, symbol = #impulse.symbol<12> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %y#0, %y#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @model(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %a:2 = impulse.sample @normal(%rng, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<1> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %s:2 = impulse.sample @inner(%a#0, %a#1) <{ symbol = #impulse.symbol<2> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @hmc(%rng : tensor<2xui64>, %mean : tensor<f64>, %trace : tensor<1x3xf64>, %step_size : tensor<f64>) -> tensor<1x2xf64> {
    %res:9 = impulse.infer @model(%rng, %mean) given %trace step_size = %step_size <{ hmc_config = #impulse.hmc_config<trajectory_length = 1.0>, selection = [[#impulse.symbol<2>, #impulse.symbol<12>], [#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>], [#impulse.symbol<2>, #impulse.symbol<11>], [#impulse.symbol<2>, #impulse.symbol<12>]], num_warmup = 0, num_samples = 1 }> : (tensor<2xui64>, tensor<f64>, tensor<1x3xf64>, tensor<f64>) -> (tensor<1x2xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>, tensor<1x2xf64>, tensor<1x2xf64>, tensor<f64>, tensor<f64>, tensor<1x2xf64>)
    return %res#0 : tensor<1x2xf64>
  }
}

// CHECK-LABEL: func.func @hmc(
// CHECK-SAME: %[[RNG:.+]]: tensor<2xui64>, %[[MEAN:.+]]: tensor<f64>, %[[TRACE:.+]]: tensor<1x3xf64>, %[[STEP:.+]]: tensor<f64>
// CHECK-DAG: %[[C1:.+]] = arith.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C2:.+]] = arith.constant dense<2> : tensor<i64>
// CHECK-DAG: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<1x2xf64>
// CHECK-DAG: %[[C0:.+]] = arith.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[ONE:.+]] = arith.constant dense<1.000000e+00> : tensor<f64>
// CHECK: %[[KEYS:.+]]:3 = impulse.randomSplit
//
// The start position.
//
// CHECK-NEXT: %[[Y:.+]] = impulse.dynamic_slice %[[TRACE]], %[[C0]], %[[C2]] <slice_sizes = [1, 1]> : (tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[Q_Y:.+]] = impulse.dynamic_update_slice %[[INIT]], %[[Y]], %[[C0]], %[[C0]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[A:.+]] = impulse.dynamic_slice %[[TRACE]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x3xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[Q0:.+]] = impulse.dynamic_update_slice %[[Q_Y]], %[[A]], %[[C0]], %[[C1]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
//
// The trace at the start position.
//
// CHECK-NEXT: %[[Y0:.+]] = impulse.dynamic_slice %[[Q0]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TRACE_Y:.+]] = impulse.dynamic_update_slice %[[TRACE]], %[[Y0]], %[[C0]], %[[C2]] : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[A0:.+]] = impulse.dynamic_slice %[[Q0]], %[[C0]], %[[C1]] <slice_sizes = [1, 1]> : (tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TRACE0:.+]] = impulse.dynamic_update_slice %[[TRACE_Y]], %[[A0]], %[[C0]], %[[C0]] : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[GEN0:.+]]:4 = call @model.generate_1(%[[TRACE0]], %[[KEYS]]#1, %[[MEAN]]) : (tensor<1x3xf64>, tensor<2xui64>, tensor<f64>) -> (tensor<1x3xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
// CHECK-NEXT: %[[U0:.+]] = arith.negf %[[GEN0]]#1 : tensor<f64>
//
// The trace at a position, in the gradient.
//
// CHECK-NEXT: %[[GRAD:.+]]:3 = enzyme.autodiff_region(%[[Q0]], %[[ONE]]) {
// CHECK-NEXT: ^bb0(%[[Q:.+]]: tensor<1x2xf64>):
// CHECK-NEXT: %[[QY:.+]] = impulse.dynamic_slice %[[Q]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TY:.+]] = impulse.dynamic_update_slice %[[TRACE]], %[[QY]], %[[C0]], %[[C2]] : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[QA:.+]] = impulse.dynamic_slice %[[Q]], %[[C0]], %[[C1]] <slice_sizes = [1, 1]> : (tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TA:.+]] = impulse.dynamic_update_slice %[[TY]], %[[QA]], %[[C0]], %[[C0]] : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[GEN:.+]]:4 = func.call @model.generate_0(%[[TA]], %[[KEYS]]#1, %[[MEAN]]) : (tensor<1x3xf64>, tensor<2xui64>, tensor<f64>) -> (tensor<1x3xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
// CHECK-NEXT: %[[NEG:.+]] = arith.negf %[[GEN]]#1 : tensor<f64>
// CHECK-NEXT: enzyme.yield %[[NEG]], %[[GEN]]#2 : tensor<f64>, tensor<2xui64>

// -----

module {
  func.func private @exponential(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @logpdf(%x : tensor<f64>, %rate : tensor<f64>) -> tensor<f64>

  func.func @inner(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %z:2 = impulse.sample @exponential(%rng, %rate) <{ logpdf = @logpdf, symbol = #impulse.symbol<11>, support = #impulse.support<POSITIVE> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %z#0, %z#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @model(%rng : tensor<2xui64>, %rate : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @inner(%rng, %rate) <{ symbol = #impulse.symbol<1> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @hmc_positive(%rng : tensor<2xui64>, %rate : tensor<f64>, %trace : tensor<1x1xf64>, %step_size : tensor<f64>) -> tensor<1x1xf64> {
    %res:9 = impulse.infer @model(%rng, %rate) given %trace step_size = %step_size <{ hmc_config = #impulse.hmc_config<trajectory_length = 1.0>, selection = [[#impulse.symbol<1>, #impulse.symbol<11>]], all_addresses = [[#impulse.symbol<1>, #impulse.symbol<11>]], num_warmup = 0, num_samples = 1 }> : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>, tensor<f64>, tensor<1x1xf64>)
    return %res#0 : tensor<1x1xf64>
  }
}

// CHECK-LABEL: func.func @hmc_positive(
// CHECK-SAME: %[[RNG:.+]]: tensor<2xui64>, %[[RATE:.+]]: tensor<f64>, %[[TRACE:.+]]: tensor<1x1xf64>, %[[STEP:.+]]: tensor<f64>
// CHECK-DAG: %[[ONES:.+]] = arith.constant dense<1.000000e+00> : tensor<1xf64>
// CHECK-DAG: %[[ZERO:.+]] = arith.constant dense<0.000000e+00> : tensor<f64>
// CHECK-DAG: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<1x1xf64>
// CHECK-DAG: %[[C0:.+]] = arith.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[ONE:.+]] = arith.constant dense<1.000000e+00> : tensor<f64>
// CHECK: %[[KEYS:.+]]:3 = impulse.randomSplit
//
// The start position is the logarithm of the value in the trace.
//
// CHECK-NEXT: %[[Z:.+]] = impulse.dynamic_slice %[[TRACE]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[X0:.+]] = impulse.dynamic_update_slice %[[INIT]], %[[Z]], %[[C0]], %[[C0]] : (tensor<1x1xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[X0_1D:.+]] = impulse.reshape %[[X0]] : (tensor<1x1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[X0_SLICE:.+]] = impulse.slice %[[X0_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[LOG:.+]] = math.log %[[X0_SLICE]] : tensor<1xf64>
// CHECK-NEXT: %[[Q0:.+]] = impulse.reshape %[[LOG]] : (tensor<1xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[X:.+]] = impulse.dynamic_slice %[[X0]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TRACE0:.+]] = impulse.dynamic_update_slice %[[TRACE]], %[[X]], %[[C0]], %[[C0]] : (tensor<1x1xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
//
// The potential subtracts the log determinant of the Jacobian.
//
// CHECK-NEXT: %[[GEN0:.+]]:4 = call @model.generate_1(%[[TRACE0]], %[[KEYS]]#1, %[[RATE]]) : (tensor<1x1xf64>, tensor<2xui64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
// CHECK-NEXT: %[[NLP:.+]] = arith.negf %[[GEN0]]#1 : tensor<f64>
// CHECK-NEXT: %[[Q0_1D:.+]] = impulse.reshape %[[Q0]] : (tensor<1x1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[Q0_SLICE:.+]] = impulse.slice %[[Q0_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[JAC0:.+]] = impulse.dot %[[Q0_SLICE]], %[[ONES]] <lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]> : (tensor<1xf64>, tensor<1xf64>) -> tensor<f64>
// CHECK-NEXT: %[[JAC0_SUM:.+]] = arith.addf %[[JAC0]], %[[ZERO]] : tensor<f64>
// CHECK-NEXT: %[[U0:.+]] = arith.subf %[[NLP]], %[[JAC0_SUM]] : tensor<f64>
// CHECK-NEXT: %[[GRAD:.+]]:3 = enzyme.autodiff_region(%[[Q0]], %[[ONE]]) {
// CHECK-NEXT: ^bb0(%[[Q:.+]]: tensor<1x1xf64>):
// CHECK-NEXT: %[[Q_1D:.+]] = impulse.reshape %[[Q]] : (tensor<1x1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[Q_SLICE:.+]] = impulse.slice %[[Q_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[EXP:.+]] = math.exp %[[Q_SLICE]] : tensor<1xf64>
// CHECK-NEXT: %[[X_NEW:.+]] = impulse.reshape %[[EXP]] : (tensor<1xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[X_COL:.+]] = impulse.dynamic_slice %[[X_NEW]], %[[C0]], %[[C0]] <slice_sizes = [1, 1]> : (tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[TRACE_NEW:.+]] = impulse.dynamic_update_slice %[[TRACE]], %[[X_COL]], %[[C0]], %[[C0]] : (tensor<1x1xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[GEN:.+]]:4 = func.call @model.generate_0(%[[TRACE_NEW]], %[[KEYS]]#1, %[[RATE]]) : (tensor<1x1xf64>, tensor<2xui64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
// CHECK-NEXT: %[[NEG:.+]] = arith.negf %[[GEN]]#1 : tensor<f64>
// CHECK-NEXT: %[[J_1D:.+]] = impulse.reshape %[[Q]] : (tensor<1x1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[J_SLICE:.+]] = impulse.slice %[[J_1D]] <start_indices = [0], limit_indices = [1], strides = [1]> : (tensor<1xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[JAC:.+]] = impulse.dot %[[J_SLICE]], %[[ONES]] <lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]> : (tensor<1xf64>, tensor<1xf64>) -> tensor<f64>
// CHECK-NEXT: %[[JAC_SUM:.+]] = arith.addf %[[JAC]], %[[ZERO]] : tensor<f64>
// CHECK-NEXT: %[[U:.+]] = arith.subf %[[NEG]], %[[JAC_SUM]] : tensor<f64>
// CHECK-NEXT: enzyme.yield %[[U]], %[[GEN]]#2 : tensor<f64>, tensor<2xui64>
