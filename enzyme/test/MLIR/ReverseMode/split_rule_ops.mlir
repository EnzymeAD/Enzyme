// RUN: %eopt %s | %eopt | FileCheck %s

module {
  func.func @square(%x: f32) -> f32 {
    %0 = arith.mulf %x, %x : f32
    return %0 : f32
  }

  enzyme.split_rule_set @square_split_rules for @square {
    enzyme.split_rule @rule_0 {
      %cache = "enzyme.init"() : () -> !enzyme.Cache<f32>
      enzyme.split_rule.augmented_primal (%x: f32) -> f32 {
        "enzyme.push"(%cache, %x) : (!enzyme.Cache<f32>, f32) -> ()
        %0 = arith.mulf %x, %x : f32
        enzyme.yield %0 : f32
      }
      enzyme.split_rule.reverse (%dr: f32) -> f32 {
        %x = "enzyme.pop"(%cache) : (!enzyme.Cache<f32>) -> f32
        %0 = arith.mulf %dr, %x : f32
        %1 = arith.addf %0, %0 : f32
        enzyme.yield %1 : f32
      }
      enzyme.yield
    } <{function_type = (f32) -> f32,
        activity = [#enzyme.activity<enzyme_active>],
        ret_activity = [#enzyme.activity<enzyme_active>]}>
  }

  func.func @call_rule(%x: f32, %dr: f32) -> (f32, f32) {
    %r, %tape = enzyme.call_augmented_primal @square_split_rules[@rule_0](%x) : (f32) -> (f32, !enzyme.Tape)
    %dx = enzyme.call_reverse @square_split_rules[@rule_0](%dr, %tape) : (f32, !enzyme.Tape) -> f32
    return %r, %dx : f32, f32
  }

  func.func @split_mode(%x: f32, %dr: f32) -> (f32, f32) {
    %r, %tape = enzyme.autodiff_split_mode.primal @square(%x) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f32) -> (f32, !enzyme.Tape)
    %dx = enzyme.autodiff_split_mode.reverse @square(%dr, %tape) <{
      activity = [#enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f32, !enzyme.Tape) -> f32
    return %r, %dx : f32, f32
  }
}

// CHECK-LABEL: enzyme.split_rule_set @square_split_rules for @square {
// CHECK-NEXT:    enzyme.split_rule @rule_0 {
// CHECK-NEXT:      %[[CACHE:.+]] = "enzyme.init"() : () -> !enzyme.Cache<f32>
// CHECK-NEXT:      enzyme.split_rule.augmented_primal (%[[X:.+]]: f32) -> f32 {
// CHECK-NEXT:        "enzyme.push"(%[[CACHE]], %[[X]]) : (!enzyme.Cache<f32>, f32) -> ()
// CHECK-NEXT:        %[[SQ:.+]] = arith.mulf %[[X]], %[[X]] : f32
// CHECK-NEXT:        enzyme.yield %[[SQ]] : f32
// CHECK:           }
// CHECK-NEXT:      enzyme.split_rule.reverse (%[[DR:.+]]: f32) -> f32 {
// CHECK-NEXT:        %[[XR:.+]] = "enzyme.pop"(%[[CACHE]]) : (!enzyme.Cache<f32>) -> f32
// CHECK-NEXT:        %[[M:.+]] = arith.mulf %[[DR]], %[[XR]] : f32
// CHECK-NEXT:        %[[DX:.+]] = arith.addf %[[M]], %[[M]] : f32
// CHECK-NEXT:        enzyme.yield %[[DX]] : f32
// CHECK:           }
// CHECK-NEXT:      enzyme.yield
// CHECK-NEXT:    } <function_type = (f32) -> f32, activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]>

// CHECK-LABEL: func.func @call_rule(
// CHECK-SAME:      %[[X:.+]]: f32, %[[DR:.+]]: f32)
// CHECK-NEXT:    %[[R:.+]], %[[TAPE:.+]] = enzyme.call_augmented_primal @square_split_rules[@rule_0](%[[X]]) : (f32) -> (f32, !enzyme.Tape)
// CHECK-NEXT:    %[[DX:.+]] = enzyme.call_reverse @square_split_rules[@rule_0](%[[DR]], %[[TAPE]]) : (f32, !enzyme.Tape) -> f32
// CHECK-NEXT:    return %[[R]], %[[DX]] : f32, f32

// CHECK-LABEL: func.func @split_mode(
// CHECK-SAME:      %[[X:.+]]: f32, %[[DR:.+]]: f32)
// CHECK-NEXT:    %[[R:.+]], %[[TAPE:.+]] = enzyme.autodiff_split_mode.primal @square(%[[X]]) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]> : (f32) -> (f32, !enzyme.Tape)
// CHECK-NEXT:    %[[DX:.+]] = enzyme.autodiff_split_mode.reverse @square(%[[DR]], %[[TAPE]]) <activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]> : (f32, !enzyme.Tape) -> f32
// CHECK-NEXT:    return %[[R]], %[[DX]] : f32, f32
