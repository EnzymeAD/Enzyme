// RUN: %eopt %s --enzyme-wrap="infn=main outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math --canonicalize | FileCheck %s

module {
  func.func @main(%arg0: f32) -> f32 {
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index

    %res = scf.for %i = %lb to %ub step %step iter_args(%x = %arg0) -> (f32) {
      %s = math.sin %x : f32
      %inner = scf.for %j = %lb to %ub step %step iter_args(%y = %x) -> (f32) {
        %m = arith.mulf %s, %y : f32
        scf.yield %m : f32
      } {enzyme.enable_checkpointing = true, enzyme.checkpoint_period = 2 : i64, enzyme.cache_use_tensor}
      scf.yield %inner : f32
    } {enzyme.cache_use_tensor}

    return %res : f32
  }
}

// CHECK-LABEL: func.func @main
// The forward pass computes the outer-body value once and the inner
// checkpointed loop reads it.
// CHECK:       %[[sin:.+]] = math.sin %[[x:.+]] : f32
// CHECK:       scf.for
// CHECK:         arith.mulf %[[sin]], %{{.+}} : f32

// In the reverse pass the outer-body value is recomputed from the cached
// carry, and both the segment replay and the reverse loop use that value.
// CHECK:       %[[rx:.+]] = tensor.extract %{{.+}}[%{{.+}}] : tensor<4xf32>
// CHECK-NEXT:  %[[rsin:.+]] = math.sin %[[rx]] : f32
// CHECK:       arith.mulf %[[rsin]], %{{.+}} : f32
// CHECK:       arith.mulf %{{.+}}, %[[rsin]] fastmath<fast> : f32
