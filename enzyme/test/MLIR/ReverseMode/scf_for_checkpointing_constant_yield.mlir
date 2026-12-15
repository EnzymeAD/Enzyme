// RUN: %eopt %s --enzyme-wrap="infn=binomial outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math | FileCheck %s --check-prefix=BINOMIAL
// RUN: %eopt %s --enzyme-wrap="infn=periodic outfn= argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-simplify-math | FileCheck %s --check-prefix=PERIODIC

// The second iter_arg starts out active, but the body yields a constant for
// it: its slot is active while the yielded value is not, so the reverse loop
// must not seed or zero an adjoint for that constant.

module {
  func.func @binomial(%x: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %two = arith.constant 2.0 : f32
    %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%z = %x, %y = %x) -> (f32, f32) {
      %m = arith.mulf %z, %y : f32
      scf.yield %m, %two : f32, f32
    } {enzyme.enable_checkpointing = true,
       enzyme.binomial_checkpointing,
       enzyme.checkpoint_period = 2 : i64}
    return %r#0 : f32
  }

  func.func @periodic(%x: f32) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %two = arith.constant 2.0 : f32
    %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%z = %x, %y = %x) -> (f32, f32) {
      %m = arith.mulf %z, %y : f32
      scf.yield %m, %two : f32, f32
    } {enzyme.enable_checkpointing = true,
       enzyme.checkpoint_period = 2 : i64}
    return %r#0 : f32
  }
}

// The adjoint of the constant yield is dropped: the reverse step derives both
// adjoints from the incoming adjoint of %z alone.

// BINOMIAL-LABEL: func.func @binomial(
// BINOMIAL:         %[[R:.+]]:3 = scf.for {{.*}} = %arg1, {{.*}} -> (index, f32, f32) {
// BINOMIAL:           %[[S:.+]]:4 = scf.while
// BINOMIAL:           %[[DZ:.+]] = arith.mulf %[[ADJ:arg[0-9]+]], %[[S]]#3 fastmath<fast> : f32
// BINOMIAL-NEXT:      %[[DY:.+]] = arith.mulf %[[ADJ]], %[[S]]#2 fastmath<fast> : f32
// BINOMIAL-NEXT:      scf.yield %[[S]]#1, %[[DZ]], %[[DY]] : index, f32, f32
// BINOMIAL:         %[[DX:.+]] = arith.addf %[[R]]#1, %[[R]]#2 fastmath<fast> : f32
// BINOMIAL:         return %[[DX]] : f32

// PERIODIC-LABEL: func.func @periodic(
// PERIODIC:         %[[R:.+]]:2 = scf.for {{.*}}(%{{.*}} = %arg1, {{.*}} -> (f32, f32) {
// PERIODIC:             %[[DZ:.+]] = arith.mulf %[[ADJ:arg[0-9]+]], %{{.+}} fastmath<fast> : f32
// PERIODIC-NEXT:        %[[DY:.+]] = arith.mulf %[[ADJ]], %{{.+}} fastmath<fast> : f32
// PERIODIC-NEXT:        scf.yield %[[DZ]], %[[DY]] : f32, f32
// PERIODIC:         %[[DX:.+]] = arith.addf %[[R]]#0, %[[R]]#1 fastmath<fast> : f32
// PERIODIC:         return %[[DX]] : f32
