// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math --cse %s | FileCheck %s

module {
  func.func @fma(%x: vector<4xf64>, %y: vector<4xf64>, %z: vector<4xf64>) -> vector<4xf64> {
    %res = vector.fma %x, %y, %z : vector<4xf64>
    return %res : vector<4xf64>
  }

  func.func @dfma(%x: vector<4xf64>, %dx: vector<4xf64>, %y: vector<4xf64>, %dy: vector<4xf64>, %z: vector<4xf64>, %dz: vector<4xf64>) -> vector<4xf64> {
    %r = enzyme.fwddiff @fma(%x, %dx, %y, %dy, %z, %dz) <{ activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>], ret_activity=[#enzyme.activity<enzyme_dupnoneed>] }> : (vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>, vector<4xf64>) -> vector<4xf64>
    return %r : vector<4xf64>
  }
}

// CHECK:  func.func private @fwddiffefma(%[[x:.+]]: vector<4xf64>, %[[dx:.+]]: vector<4xf64>, %[[y:.+]]: vector<4xf64>, %[[dy:.+]]: vector<4xf64>, %[[z:.+]]: vector<4xf64>, %[[dz:.+]]: vector<4xf64>) -> vector<4xf64> {
// CHECK-NEXT:    %[[a:.+]] = arith.mulf %[[dx]], %[[y]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[b:.+]] = arith.mulf %[[dy]], %[[x]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[s:.+]] = arith.addf %[[a]], %[[b]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    %[[r:.+]] = arith.addf %[[s]], %[[dz]] fastmath<fast> : vector<4xf64>
// CHECK-NEXT:    return %[[r]] : vector<4xf64>
// CHECK-NEXT:  }
