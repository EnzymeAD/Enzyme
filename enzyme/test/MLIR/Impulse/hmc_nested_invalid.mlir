// RUN: %eopt %s --expand-impulse --split-input-file --verify-diagnostics

func.func private @normal(tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
func.func private @logpdf(tensor<f64>, tensor<f64>) -> tensor<f64>

func.func @inner(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
  %z:2 = impulse.sample @normal(%rng, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<11> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  %y:2 = impulse.sample @normal(%z#0, %z#1) <{ logpdf = @logpdf, symbol = #impulse.symbol<12> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  return %y#0, %y#1 : tensor<2xui64>, tensor<f64>
}

func.func @model(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
  %s:2 = impulse.sample @inner(%rng, %mean) <{ symbol = #impulse.symbol<1> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
}

func.func @not_in_trace(%rng : tensor<2xui64>, %mean : tensor<f64>, %trace : tensor<1x1xf64>, %step_size : tensor<f64>) -> tensor<1x1xf64> {
  // expected-error @below {{Symbol in selection not found in all_addresses}}
  %res:9 = impulse.infer @model(%rng, %mean) given %trace step_size = %step_size <{ hmc_config = #impulse.hmc_config<trajectory_length = 1.0>, selection = [[#impulse.symbol<1>, #impulse.symbol<12>]], all_addresses = [[#impulse.symbol<1>, #impulse.symbol<11>]], num_warmup = 0, num_samples = 1 }> : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>, tensor<f64>, tensor<1x1xf64>)
  return %res#0 : tensor<1x1xf64>
}

// -----

func.func private @normal(tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
func.func private @logpdf(tensor<f64>, tensor<f64>) -> tensor<f64>

func.func @inner(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
  %z:2 = impulse.sample @normal(%rng, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<11> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  %y:2 = impulse.sample @normal(%z#0, %z#1) <{ logpdf = @logpdf, symbol = #impulse.symbol<12> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  return %y#0, %y#1 : tensor<2xui64>, tensor<f64>
}

func.func @model(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
  %s:2 = impulse.sample @inner(%rng, %mean) <{ symbol = #impulse.symbol<1> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  return %s#0, %s#1 : tensor<2xui64>, tensor<f64>
}

func.func @nested_call(%rng : tensor<2xui64>, %mean : tensor<f64>, %trace : tensor<1x1xf64>, %step_size : tensor<f64>) -> tensor<1x1xf64> {
  // expected-error @below {{Address in selection is a nested call, not a distribution}}
  %res:9 = impulse.infer @model(%rng, %mean) given %trace step_size = %step_size <{ hmc_config = #impulse.hmc_config<trajectory_length = 1.0>, selection = [[#impulse.symbol<1>]], all_addresses = [[#impulse.symbol<1>]], num_warmup = 0, num_samples = 1 }> : (tensor<2xui64>, tensor<f64>, tensor<1x1xf64>, tensor<f64>) -> (tensor<1x1xf64>, tensor<1x2xi1>, tensor<1xf64>, tensor<2xui64>, tensor<1x1xf64>, tensor<1x1xf64>, tensor<f64>, tensor<f64>, tensor<1x1xf64>)
  return %res#0 : tensor<1x1xf64>
}
