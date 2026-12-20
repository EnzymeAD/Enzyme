// RUN: %eopt %s --enzyme-wrap="infn=choose outfn= argTys=enzyme_dup,enzyme_const,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --split-input-file --verify-diagnostics

// An inactive init operand cannot supply the zero-trip result's shadow.
func.func @choose(%a: memref<4xf32>, %b: memref<4xf32>, %n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @below {{cannot differentiate mutable iter_arg #0 with mixed activity}}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%unused = %b)
      -> (memref<4xf32>) {
    scf.yield %a : memref<4xf32>
  }
  %value = memref.load %r[%c0] : memref<4xf32>
  return %value : f32
}

// -----

// An inactive yield operand cannot supply the shadow after an iteration.
func.func @choose(%a: memref<4xf32>, %b: memref<4xf32>, %n: index) -> f32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @below {{cannot differentiate mutable iter_arg #0 with mixed activity}}
  %r = scf.for %i = %c0 to %n step %c1 iter_args(%unused = %a)
      -> (memref<4xf32>) {
    scf.yield %b : memref<4xf32>
  }
  %value = memref.load %r[%c0] : memref<4xf32>
  return %value : f32
}
