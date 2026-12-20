// RUN: %eopt --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

func.func @sq(%x: f64) -> f64 {
  %r = math.sqrt %x : f64
  return %r : f64
}

func.func @dsq(%x: f64, %dr: f64) -> f64 {
  %r = enzyme.autodiff @sq(%x, %dr) <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>], strong_zero = true}> : (f64, f64) -> f64
  return %r : f64
}

// CHECK-LABEL: func.func private @diffesq(
// CHECK-SAME: %[[X:.+]]: f64, %[[DR:.+]]: f64)
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f64
// CHECK: %[[AT_ZERO:.*]] = arith.cmpf oeq, %[[X]], %[[ZERO]]
// CHECK: %[[INACTIVE:.*]] = arith.cmpf oeq, %[[DR]], %[[ZERO]]
// CHECK: %[[Q:.*]] = arith.divf %[[DR]],
// CHECK: %[[GUARDED:.*]] = arith.select %[[INACTIVE]], %[[ZERO]], %[[Q]]
// CHECK: %[[RES:.*]] = arith.select %[[AT_ZERO]], %[[ZERO]], %[[GUARDED]]
// CHECK: return %[[RES]]
