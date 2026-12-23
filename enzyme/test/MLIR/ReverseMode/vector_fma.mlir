// RUN: %eopt --split-input-file --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

func.func @fma(%x: vector<4xf64>, %y: vector<4xf64>, %z: vector<4xf64>) -> vector<4xf64> {
  %res = vector.fma %x, %y, %z : vector<4xf64>
  return %res : vector<4xf64>
}

func.func @dfma(%x: vector<4xf64>, %y: vector<4xf64>, %z: vector<4xf64>, %dr: vector<4xf64>) -> (vector<4xf64>, vector<4xf64>, vector<4xf64>) {
  %r:3 = enzyme.autodiff @fma(%x, %y, %z, %dr) <{ activity=[#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>) -> (vector<4xf64>, vector<4xf64>, vector<4xf64>)
  return %r#0, %r#1, %r#2 : vector<4xf64>, vector<4xf64>, vector<4xf64>
}

// CHECK-LABEL: func.func private @diffefma(
// CHECK-SAME:      %[[x:.+]]: vector<4xf64>, %[[y:.+]]: vector<4xf64>, %[[z:.+]]: vector<4xf64>, %[[dr:.+]]: vector<4xf64>)
// CHECK-NEXT:    %[[dx:.+]] = arith.mulf %[[dr]], %[[y]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[dy:.+]] = arith.mulf %[[dr]], %[[x]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    return %[[dx]], %[[dy]], %[[dr]] : vector<4xf64>, vector<4xf64>, vector<4xf64>

// -----

// The three operand gradients accumulate into one shadow: dr * (2x + 1).
func.func @fma_same(%x: vector<4xf64>) -> vector<4xf64> {
  %res = vector.fma %x, %x, %x : vector<4xf64>
  return %res : vector<4xf64>
}

func.func @dfma_same(%x: vector<4xf64>, %dr: vector<4xf64>) -> vector<4xf64> {
  %r = enzyme.autodiff @fma_same(%x, %dr) <{ activity=[#enzyme.activity<enzyme_active>], ret_activity=[#enzyme.activity<enzyme_activenoneed>] }> : (vector<4xf64>, vector<4xf64>) -> vector<4xf64>
  return %r : vector<4xf64>
}

// CHECK-LABEL: func.func private @diffefma_same(
// CHECK-SAME:      %[[x:.+]]: vector<4xf64>, %[[dr:.+]]: vector<4xf64>)
// CHECK-NEXT:    %[[a:.+]] = arith.mulf %[[dr]], %[[x]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[b:.+]] = arith.mulf %[[dr]], %[[x]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[s:.+]] = arith.addf %[[a]], %[[b]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[r:.+]] = arith.addf %[[s]], %[[dr]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    return %[[r]] : vector<4xf64>
