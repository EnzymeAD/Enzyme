// RUN: %eopt --enzyme %s | FileCheck %s
// RUN: %eopt --enzyme="dataflow=true" %s | FileCheck %s

module {
  func.func @square(%x : memref<?xf64>, %y : memref<?xf64>, %n : index) {
    affine.parallel (%i) = (0) to (symbol(%n)) {
      %v = affine.load %x[%i] : memref<?xf64>
      %s = arith.mulf %v, %v : f64
      affine.store %s, %y[%i] : memref<?xf64>
    }
    return
  }

  func.func @dsquare(%x : memref<?xf64>, %dx : memref<?xf64>, %y : memref<?xf64>, %dy : memref<?xf64>, %n : index) {
    enzyme.fwddiff @square(%x, %dx, %y, %dy, %n) <{
      activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
      ret_activity=[]
    }> : (memref<?xf64>, memref<?xf64>, memref<?xf64>, memref<?xf64>, index) -> ()
    return
  }

  func.func @sum_squares(%x : memref<?xf64>, %n : index) -> f64 {
    %sum = affine.parallel (%i) = (0) to (symbol(%n)) reduce ("addf") -> (f64) {
      %v = affine.load %x[%i] : memref<?xf64>
      %s = arith.mulf %v, %v : f64
      affine.yield %s : f64
    }
    return %sum : f64
  }

  func.func @dsum_squares(%x : memref<?xf64>, %dx : memref<?xf64>, %n : index) -> (f64, f64) {
    %r:2 = enzyme.fwddiff @sum_squares(%x, %dx, %n) <{
      activity=[#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>],
      ret_activity=[#enzyme.activity<enzyme_dup>]
    }> : (memref<?xf64>, memref<?xf64>, index) -> (f64, f64)
    return %r#0, %r#1 : f64, f64
  }
}

// CHECK:  func.func private @fwddiffesquare(%[[x:.+]]: memref<?xf64>, %[[dx:.+]]: memref<?xf64>, %[[y:.+]]: memref<?xf64>, %[[dy:.+]]: memref<?xf64>, %[[n:.+]]: index) {
// CHECK-NEXT:    affine.parallel (%[[i:.+]]) = (0) to (symbol(%[[n]])) {
// CHECK-NEXT:      %[[dv:.+]] = affine.load %[[dx]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:      %[[v:.+]] = affine.load %[[x]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:      %[[l:.+]] = arith.mulf %[[dv]], %[[v]] fastmath<fast> : f64
// CHECK-NEXT:      %[[r:.+]] = arith.mulf %[[dv]], %[[v]] fastmath<fast> : f64
// CHECK-NEXT:      %[[ds:.+]] = arith.addf %[[l]], %[[r]] fastmath<fast> : f64
// CHECK-NEXT:      %[[s:.+]] = arith.mulf %[[v]], %[[v]] : f64
// CHECK-NEXT:      affine.store %[[ds]], %[[dy]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:      affine.store %[[s]], %[[y]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:    }
// CHECK-NEXT:    return
// CHECK-NEXT:  }

// CHECK-LABEL: func.func private @fwddiffesum_squares(
// CHECK-SAME:      %[[x:.+]]: memref<?xf64>, %[[dx:.+]]: memref<?xf64>, %[[n:.+]]: index) -> (f64, f64) {
// CHECK-NEXT:    %[[res:.+]]:2 = affine.parallel (%[[i:.+]]) = (0) to (symbol(%[[n]])) reduce ("addf", "addf") -> (f64, f64) {
// CHECK-NEXT:      %[[dv:.+]] = affine.load %[[dx]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:      %[[v:.+]] = affine.load %[[x]][%[[i]]] : memref<?xf64>
// CHECK-NEXT:      %[[l:.+]] = arith.mulf %[[dv]], %[[v]] fastmath<fast> : f64
// CHECK-NEXT:      %[[r:.+]] = arith.mulf %[[dv]], %[[v]] fastmath<fast> : f64
// CHECK-NEXT:      %[[ds:.+]] = arith.addf %[[l]], %[[r]] fastmath<fast> : f64
// CHECK-NEXT:      %[[s:.+]] = arith.mulf %[[v]], %[[v]] : f64
// CHECK-NEXT:      affine.yield %[[s]], %[[ds]] : f64, f64
// CHECK:         return %[[res]]#0, %[[res]]#1 : f64, f64
