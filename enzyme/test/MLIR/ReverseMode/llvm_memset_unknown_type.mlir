// RUN: %eopt --enzyme --verify-diagnostics %s

// The adjoint of a memset depends on what the memory holds: the shadow of
// floating-point data is cleared in the reverse sweep, that of pointers and
// integers is filled in the forward sweep. With nothing to say which -- no
// enzyme.type attribute, no TBAA tag, and nothing from type analysis --
// either choice could be the wrong derivative, so it is an error.

module {
  llvm.func @f(%p: !llvm.ptr, %x: f64) -> f64 {
    %c0 = llvm.mlir.constant(0 : i8) : i8
    %n = llvm.mlir.constant(8 : i64) : i64
    // expected-error @below {{cannot deduce type of memset}}
    "llvm.intr.memset"(%p, %c0, %n) <{isVolatile = false}> : (!llvm.ptr, i8, i64) -> ()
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
