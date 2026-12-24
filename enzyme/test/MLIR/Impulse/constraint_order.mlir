// RUN: %eopt --expand-impulse %s | FileCheck %s

// `constrained_addresses` can list the addresses below one nested call apart
// from each other. The nested constraint has them next to each other.

module {
  func.func private @normal(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
  func.func private @logpdf(%x : tensor<f64>, %mean : tensor<f64>) -> tensor<f64>

  func.func @inner(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %z:2 = impulse.sample @normal(%rng, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<11> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %y:2 = impulse.sample @normal(%z#0, %z#1) <{ logpdf = @logpdf, symbol = #impulse.symbol<12> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %y#0, %z#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @model(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %s:2 = impulse.sample @inner(%rng, %mean) <{ symbol = #impulse.symbol<1> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %a:2 = impulse.sample @normal(%s#0, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<2> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %a#0, %a#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @outer(%rng : tensor<2xui64>, %mean : tensor<f64>) -> (tensor<2xui64>, tensor<f64>) {
    %m:2 = impulse.sample @model(%rng, %mean) <{ symbol = #impulse.symbol<3> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    %b:2 = impulse.sample @normal(%m#0, %mean) <{ logpdf = @logpdf, symbol = #impulse.symbol<4> }> : (tensor<2xui64>, tensor<f64>) -> (tensor<2xui64>, tensor<f64>)
    return %b#0, %b#1 : tensor<2xui64>, tensor<f64>
  }

  func.func @one_level(%rng : tensor<2xui64>, %mean : tensor<f64>, %constraint : tensor<1x3xf64>) -> tensor<f64> {
    %res:4 = impulse.generate @model(%rng, %mean) given %constraint <{ selection = [[#impulse.symbol<1>, #impulse.symbol<11>], [#impulse.symbol<1>, #impulse.symbol<12>], [#impulse.symbol<2>]], constrained_addresses = [[#impulse.symbol<1>, #impulse.symbol<11>], [#impulse.symbol<2>], [#impulse.symbol<1>, #impulse.symbol<12>]] }> : (tensor<2xui64>, tensor<f64>, tensor<1x3xf64>) -> (tensor<1x3xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
    return %res#1 : tensor<f64>
  }

  func.func @two_levels(%rng : tensor<2xui64>, %mean : tensor<f64>, %constraint : tensor<1x4xf64>) -> tensor<f64> {
    %res:4 = impulse.generate @outer(%rng, %mean) given %constraint <{ selection = [[#impulse.symbol<3>, #impulse.symbol<1>, #impulse.symbol<11>], [#impulse.symbol<3>, #impulse.symbol<1>, #impulse.symbol<12>], [#impulse.symbol<3>, #impulse.symbol<2>], [#impulse.symbol<4>]], constrained_addresses = [[#impulse.symbol<3>, #impulse.symbol<1>, #impulse.symbol<12>], [#impulse.symbol<4>], [#impulse.symbol<3>, #impulse.symbol<2>], [#impulse.symbol<3>, #impulse.symbol<1>, #impulse.symbol<11>]] }> : (tensor<2xui64>, tensor<f64>, tensor<1x4xf64>) -> (tensor<1x4xf64>, tensor<f64>, tensor<2xui64>, tensor<f64>)
    return %res#1 : tensor<f64>
  }
}

// CHECK-LABEL: func.func @outer.generate(
// CHECK-SAME: %[[CONSTRAINT:.+]]: tensor<1x4xf64>, %[[RNG:.+]]: tensor<2xui64>, %[[MEAN:.+]]: tensor<f64>)
// CHECK-DAG: %[[C0:.+]] = arith.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = arith.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<1x3xf64>
// CHECK: %[[FIRST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 0], limit_indices = [1, 1], strides = [1, 1]> : (tensor<1x4xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[SUB1:.+]] = impulse.dynamic_update_slice %[[INIT]], %[[FIRST]], %[[C0]], %[[C0]] : (tensor<1x3xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %[[REST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 2], limit_indices = [1, 4], strides = [1, 1]> : (tensor<1x4xf64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[SUB2:.+]] = impulse.dynamic_update_slice %[[SUB1]], %[[REST]], %[[C0]], %[[C1]] : (tensor<1x3xf64>, tensor<1x2xf64>, tensor<i64>, tensor<i64>) -> tensor<1x3xf64>
// CHECK-NEXT: %{{.+}}:4 = call @model.generate(%[[SUB2]], %[[RNG]], %[[MEAN]])

// CHECK-LABEL: func.func @model.generate(
// CHECK-SAME: %[[CONSTRAINT:.+]]: tensor<1x3xf64>, %[[RNG:.+]]: tensor<2xui64>, %[[MEAN:.+]]: tensor<f64>)
// CHECK-DAG: %[[C0:.+]] = arith.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = arith.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<1x2xf64>
// CHECK: %[[FIRST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 0], limit_indices = [1, 1], strides = [1, 1]> : (tensor<1x3xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[SUB1:.+]] = impulse.dynamic_update_slice %[[INIT]], %[[FIRST]], %[[C0]], %[[C0]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[REST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 2], limit_indices = [1, 3], strides = [1, 1]> : (tensor<1x3xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[SUB2:.+]] = impulse.dynamic_update_slice %[[SUB1]], %[[REST]], %[[C0]], %[[C1]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
// CHECK-NEXT: %{{.+}}:4 = call @inner.generate(%[[SUB2]], %[[RNG]], %[[MEAN]])

// CHECK-LABEL: func.func @model.generate_0(
// CHECK-SAME: %[[CONSTRAINT:.+]]: tensor<1x3xf64>, %[[RNG:.+]]: tensor<2xui64>, %[[MEAN:.+]]: tensor<f64>)
// CHECK-DAG: %[[C0:.+]] = arith.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = arith.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[INIT:.+]] = arith.constant dense<0.000000e+00> : tensor<1x2xf64>
// CHECK: %[[FIRST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 0], limit_indices = [1, 1], strides = [1, 1]> : (tensor<1x3xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[SUB1:.+]] = impulse.dynamic_update_slice %[[INIT]], %[[FIRST]], %[[C0]], %[[C0]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
// CHECK-NEXT: %[[REST:.+]] = impulse.slice %[[CONSTRAINT]] <start_indices = [0, 2], limit_indices = [1, 3], strides = [1, 1]> : (tensor<1x3xf64>) -> tensor<1x1xf64>
// CHECK-NEXT: %[[SUB2:.+]] = impulse.dynamic_update_slice %[[SUB1]], %[[REST]], %[[C0]], %[[C1]] : (tensor<1x2xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<1x2xf64>
// CHECK-NEXT: %{{.+}}:4 = call @inner.generate_0(%[[SUB2]], %[[RNG]], %[[MEAN]])
