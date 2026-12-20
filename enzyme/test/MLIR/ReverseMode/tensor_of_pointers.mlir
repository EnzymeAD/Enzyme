// RUN: %eopt %s --enzyme-wrap="infn=choose outfn= argTys=enzyme_dup,enzyme_dup,enzyme_const retTys=enzyme_dup mode=ReverseModeCombined" | FileCheck %s

// A tensor of pointers has a shadow of pointers. Check the shadow select
// before canonicalization can remove its unused result.
func.func @choose(%a: tensor<4x!llvm.ptr>, %b: tensor<4x!llvm.ptr>, %cond: i1)
    -> tensor<4x!llvm.ptr> {
  %r = arith.select %cond, %a, %b : tensor<4x!llvm.ptr>
  return %r : tensor<4x!llvm.ptr>
}

// CHECK-LABEL: func.func @choose(
// CHECK-SAME: %[[A:[^:]+]]: tensor<4x!llvm.ptr>, %[[DA:[^:]+]]: tensor<4x!llvm.ptr>,
// CHECK-SAME: %[[B:[^:]+]]: tensor<4x!llvm.ptr>, %[[DB:[^:]+]]: tensor<4x!llvm.ptr>, %[[COND:[^:]+]]: i1)
// CHECK-DAG: arith.select %[[COND]], %[[DA]], %[[DB]] : tensor<4x!llvm.ptr>
// CHECK-DAG: %[[R:[^ ]+]] = arith.select %[[COND]], %[[A]], %[[B]] : tensor<4x!llvm.ptr>
// CHECK: return %[[R]] : tensor<4x!llvm.ptr>
