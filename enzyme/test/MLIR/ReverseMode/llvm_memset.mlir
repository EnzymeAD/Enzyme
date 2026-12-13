// RUN: %eopt --split-input-file --enzyme --canonicalize --remove-unnecessary-enzyme-ops --enzyme-simplify-math %s | FileCheck %s

// The adjoint of a memset depends on what the memory holds, as it does in
// AdjointGenerator::visitMemSetCommon.
//
// Floating-point data: what the memset writes depends on no input, so the
// adjoint the memory has gathered by the time the reverse sweep gets back to
// the memset belongs to nothing and is cleared, the way the adjoint of a store
// clears the slot it overwrote. The forward sweep leaves the shadow alone: it
// may hold an adjoint the caller seeded.
//
// Here the TBAA tag of the memset says the memory holds doubles.

#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_char = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_double = #llvm.tbaa_type_desc<id = "double", members = {<#tbaa_char, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_double, access_type = #tbaa_double, offset = 0>

module {
  llvm.func @f(%p: !llvm.ptr, %x: f64) -> f64 {
    %c0 = llvm.mlir.constant(0 : i8) : i8
    %n = llvm.mlir.constant(8 : i64) : i64
    "llvm.intr.memset"(%p, %c0, %n) <{isVolatile = false, tbaa = [#tbaa_tag]}> : (!llvm.ptr, i8, i64) -> ()
    llvm.store %x, %p : f64, !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f64
    %r = arith.mulf %v, %v : f64
    llvm.return %r : f64
  }

  func.func @df(%p: !llvm.ptr, %dp: !llvm.ptr, %x: f64, %dr: f64) -> f64 {
    %dx = enzyme.autodiff @f(%p, %dp, %x, %dr) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (!llvm.ptr, !llvm.ptr, f64, f64) -> f64
    return %dx : f64
  }
}

// CHECK-LABEL: llvm.func @diffef(
// CHECK-SAME:    %[[p:.+]]: !llvm.ptr, %[[dp:.+]]: !llvm.ptr,
// CHECK-DAG:     %[[zero:.+]] = llvm.mlir.constant(0 : i8) : i8
// CHECK-DAG:     %[[len:.+]] = llvm.mlir.constant(8 : i64) : i64
// CHECK-NOT:     "llvm.intr.memset"(%[[dp]]
// CHECK:         "llvm.intr.memset"(%[[p]], %[[zero]], %[[len]])
// CHECK-NOT:     "llvm.intr.memset"(%[[dp]]
// The adjoints of the load and the store.
// CHECK:         llvm.store %{{.+}}, %[[dp]] : f64, !llvm.ptr
// CHECK:         llvm.load %[[dp]] : !llvm.ptr -> f64
// The adjoint of the memset clears what is left.
// CHECK:         "llvm.intr.memset"(%[[dp]], %[[zero]], %[[len]])
// CHECK:         llvm.return

// -----

// Pointers and integers: their shadow is structural and has no adjoint to
// accumulate. The forward sweep fills the shadow as the primal is filled, and
// the reverse sweep does nothing.
//
// Here the frontend says what the memset writes, as an enzyme.type attribute:
// a double followed by a pointer. The two halves are treated each as its own.

module {
  llvm.func @g(%p: !llvm.ptr, %x: f64) -> f64 {
    %c0 = llvm.mlir.constant(0 : i8) : i8
    %n = llvm.mlir.constant(16 : i64) : i64
    "llvm.intr.memset"(%p, %c0, %n) <{isVolatile = false}> {enzyme.type = #enzyme.type_tree<{0: f64, 8: pointer}>} : (!llvm.ptr, i8, i64) -> ()
    llvm.store %x, %p : f64, !llvm.ptr
    %v = llvm.load %p : !llvm.ptr -> f64
    %r = arith.mulf %v, %v : f64
    llvm.return %r : f64
  }

  func.func @dg(%p: !llvm.ptr, %dp: !llvm.ptr, %x: f64, %dr: f64) -> f64 {
    %dx = enzyme.autodiff @g(%p, %dp, %x, %dr) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (!llvm.ptr, !llvm.ptr, f64, f64) -> f64
    return %dx : f64
  }
}

// CHECK-LABEL: llvm.func @diffeg(
// CHECK-SAME:    %[[p:.+]]: !llvm.ptr, %[[dp:.+]]: !llvm.ptr,
// CHECK-DAG:     %[[zero:.+]] = llvm.mlir.constant(0 : i8) : i8
// CHECK-DAG:     %[[eight:.+]] = llvm.mlir.constant(8 : i64) : i64
// CHECK-DAG:     %[[len:.+]] = llvm.mlir.constant(16 : i64) : i64
// The forward sweep fills the shadow of the pointer half, and only that.
// CHECK:         %[[rest:.+]] = llvm.sub %[[len]], %[[eight]] : i64
// CHECK:         %[[dptr:.+]] = llvm.getelementptr %[[dp]][8] : (!llvm.ptr) -> !llvm.ptr, i8
// CHECK:         "llvm.intr.memset"(%[[dptr]], %[[zero]], %[[rest]])
// CHECK:         "llvm.intr.memset"(%[[p]], %[[zero]], %[[len]])
// The reverse sweep clears the shadow of the double half, and only that.
// CHECK:         llvm.load %[[dp]] : !llvm.ptr -> f64
// CHECK:         "llvm.intr.memset"(%[[dp]], %[[zero]], %[[eight]])
// CHECK-NOT:     "llvm.intr.memset"
// CHECK:         llvm.return

// -----

// Memory that holds no floating-point data at all: the whole of the shadow is
// filled in the forward sweep, and the reverse sweep has nothing to clear.

module {
  llvm.func @h(%p: !llvm.ptr, %n: i64, %x: f64) -> f64 {
    %c0 = llvm.mlir.constant(0 : i8) : i8
    "llvm.intr.memset"(%p, %c0, %n) <{isVolatile = false}> {enzyme.type = #enzyme.type_tree<{-1: integer}>} : (!llvm.ptr, i8, i64) -> ()
    %r = arith.mulf %x, %x : f64
    llvm.return %r : f64
  }

  func.func @dh(%p: !llvm.ptr, %dp: !llvm.ptr, %n: i64, %x: f64, %dr: f64) -> f64 {
    %dx = enzyme.autodiff @h(%p, %dp, %n, %x, %dr) <{
      activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_const>, #enzyme.activity<enzyme_active>],
      ret_activity = [#enzyme.activity<enzyme_activenoneed>]
    }> : (!llvm.ptr, !llvm.ptr, i64, f64, f64) -> f64
    return %dx : f64
  }
}

// CHECK-LABEL: llvm.func @diffeh(
// CHECK-SAME:    %[[p:.+]]: !llvm.ptr, %[[dp:.+]]: !llvm.ptr, %[[n:.+]]: i64,
// CHECK:         %[[zero:.+]] = llvm.mlir.constant(0 : i8) : i8
// CHECK-DAG:     "llvm.intr.memset"(%[[dp]], %[[zero]], %[[n]])
// CHECK-DAG:     "llvm.intr.memset"(%[[p]], %[[zero]], %[[n]])
// CHECK-NOT:     "llvm.intr.memset"
// CHECK:         llvm.return
