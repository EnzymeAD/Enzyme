// RUN: %eopt --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --lower-enzyme-split-rules-to-func --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s
// RUN: %eopt --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" %s | FileCheck %s --check-prefix=SET

// @mul is called with two different activities, so it gets one split rule per
// activity, and the third call reuses the rule of the first.

module {
  func.func @mul(%arg0: f32, %arg1: f32) -> f32 {
    %0 = arith.mulf %arg0, %arg1 : f32
    return %0 : f32
  }

  func.func @main(%arg0: f32) -> f32 {
    %c = arith.constant 3.0 : f32
    %0 = func.call @mul(%arg0, %arg0) : (f32, f32) -> f32
    %1 = func.call @mul(%arg0, %c) : (f32, f32) -> f32
    %2 = func.call @mul(%0, %arg0) : (f32, f32) -> f32
    %3 = arith.addf %1, %2 : f32
    return %3 : f32
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME:      %[[X:.+]]: f32, %[[DRES:.+]]: f32) -> f32
// CHECK:         %[[C3:.+]] = arith.constant 3.000000e+00 : f32
// CHECK:         %[[P0:.+]]:3 = call @[[DUP:mul_split_rule[_0-9]*]]_primal(%[[X]], %[[X]]) : (f32, f32) -> (f32, f32, f32)
// CHECK:         %[[P1:.+]]:2 = call @[[CONST:mul_split_rule[_0-9]*]]_primal(%[[X]], %[[C3]]) : (f32, f32) -> (f32, f32)
// CHECK:         %[[P2:.+]]:3 = call @[[DUP]]_primal(%[[P0]]#0, %[[X]])
// CHECK:         %[[R2:.+]]:2 = call @[[DUP]]_reverse(%[[DRES]], %[[P2]]#1, %[[P2]]#2)
// CHECK:         call @[[CONST]]_reverse(%[[DRES]], %[[P1]]#1)
// CHECK:         call @[[DUP]]_reverse(%[[R2]]#0, %[[P0]]#1, %[[P0]]#2)

// CHECK-DAG:   func.func private @[[DUP]]_reverse(%{{.+}}: f32, %{{.+}}: f32, %{{.+}}: f32) -> (f32, f32)
// CHECK-DAG:   func.func private @[[CONST]]_reverse(%{{.+}}: f32, %{{.+}}: f32) -> f32

// SET-LABEL: enzyme.split_rule_set @mul_split_rules for @mul {
// SET:         enzyme.split_rule @[[DUP:rule_[0-9]+]] {
// SET:         } <function_type = (f32, f32) -> f32, activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]>
// SET-NEXT:    enzyme.split_rule @[[CONST:rule_[0-9]+]] {
// SET:         } <function_type = (f32, f32) -> f32, activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_const>], ret_activity = [#enzyme.activity<enzyme_active>]>
// SET-NEXT:  }
// SET-LABEL: func.func @main(
// SET:         enzyme.call_augmented_primal @mul_split_rules[@[[DUP]]](
// SET:         enzyme.call_augmented_primal @mul_split_rules[@[[CONST]]](
// SET:         enzyme.call_augmented_primal @mul_split_rules[@[[DUP]]](
