// RUN: %eopt %s --split-input-file --verify-diagnostics

// Verifier diagnostics of the Impulse ops and attributes.

func.func @if_true_branch_type_mismatch(%pred : tensor<i1>, %a : tensor<2xf64>, %b : tensor<1x2xf64>) -> tensor<1x2xf64> {
  // expected-error @below {{'impulse.if' op true branch yields ('tensor<2xf64>') but results are ('tensor<1x2xf64>')}}
  %r = impulse.if(%pred) ({
    impulse.yield %a : tensor<2xf64>
  }, {
    impulse.yield %b : tensor<1x2xf64>
  }) : (tensor<i1>) -> tensor<1x2xf64>
  return %r : tensor<1x2xf64>
}

// -----

func.func @if_false_branch_type_mismatch(%pred : tensor<i1>, %a : tensor<2xf64>, %b : tensor<1x2xf64>) -> tensor<2xf64> {
  // expected-error @below {{'impulse.if' op false branch yields ('tensor<1x2xf64>') but results are ('tensor<2xf64>')}}
  %r = impulse.if(%pred) ({
    impulse.yield %a : tensor<2xf64>
  }, {
    impulse.yield %b : tensor<1x2xf64>
  }) : (tensor<i1>) -> tensor<2xf64>
  return %r : tensor<2xf64>
}

// -----

func.func @if_yield_count_mismatch(%pred : tensor<i1>, %a : tensor<f64>) -> tensor<f64> {
  // expected-error @below {{'impulse.if' op true branch yields ('tensor<f64>', 'tensor<f64>') but results are ('tensor<f64>')}}
  %r = impulse.if(%pred) ({
    impulse.yield %a, %a : tensor<f64>, tensor<f64>
  }, {
    impulse.yield %a : tensor<f64>
  }) : (tensor<i1>) -> tensor<f64>
  return %r : tensor<f64>
}

// -----

func.func @simulate_missing_fn(%seed : tensor<2xui64>) -> tensor<1x1xf64> {
  // expected-error @below {{'impulse.simulate' op `fn` references '@missing', which is not a func.func}}
  %res:3 = impulse.simulate @missing(%seed) <{ all_addresses = [[#impulse.symbol<1>]] }> : (tensor<2xui64>) -> (tensor<1x1xf64>, tensor<f64>, tensor<2xui64>)
  return %res#0 : tensor<1x1xf64>
}

// -----

func.func private @sampler(%seed : tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)

func.func @sample_missing_logpdf(%seed : tensor<2xui64>) -> tensor<f64> {
  // expected-error @below {{'impulse.sample' op `logpdf_fn` references '@missing', which is not a func.func}}
  %r:2 = impulse.sample @sampler(%seed) <{ logpdf_fn = @missing, symbol = #impulse.symbol<1> }> : (tensor<2xui64>) -> (tensor<2xui64>, tensor<f64>)
  return %r#1 : tensor<f64>
}

// -----

func.func @select_type_mismatch(%cond : tensor<i1>, %a : tensor<2xf64>, %b : tensor<3xf64>) -> tensor<2xf64> {
  // expected-error @below {{'impulse.select' op failed to verify that all of {true_value, false_value, result} have same type}}
  %r = impulse.select %cond, %a, %b : (tensor<i1>, tensor<2xf64>, tensor<3xf64>) -> tensor<2xf64>
  return %r : tensor<2xf64>
}

// -----

func.func private @normal(%rng : tensor<2xui64>, %mean : tensor<f64>, %stddev : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
func.func private @logpdf(%x : tensor<f64>, %mean : tensor<f64>, %stddev : tensor<f64>) -> tensor<f64>

func.func @model_b(%rng : tensor<2xui64>, %mean : tensor<f64>, %stddev : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
  %s:2 = impulse.sample @normal(%rng, %mean, %stddev) <{ logpdf_fn = @logpdf, symbol = #impulse.symbol<1>, name="s" }> : (tensor<2xui64>, tensor<f64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
}

func.func @bad_no_mode(%rng : tensor<2xui64>, %mean : tensor<f64>, %stddev : tensor<f64>) {
  %init_trace = arith.constant dense<[[0.0]]> : tensor<1x1xf64>
  %lr = arith.constant dense<0.05> : tensor<f64>
  // expected-error @below {{exactly one of hmc_config or nuts_config must be specified}}
  %res:4 = impulse.infer @model_b(%rng, %mean, %stddev) given %init_trace
    init_step_size = %lr
    <{ name = "bad", selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }>
    : (tensor<2xui64>, tensor<f64>, tensor<f64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1xf64>, tensor<1xf64>, tensor<2xui64>)
  return
}
