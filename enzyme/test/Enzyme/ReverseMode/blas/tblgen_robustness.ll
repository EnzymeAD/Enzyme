; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies three BLAS tblgen robustness fixes:
; 1. Unprototyped / vararg BLAS declarations do not crash attributeBLAS or
;    handle_<name> when inspecting parameter types or arguments.
; 2. Non-constant CBLAS layout arguments in loops are unwrapped via lookup()
;    in reverse mode rather than failing SSA dominance verification.
; 3. ILP64 CBLAS calls without a 64_ suffix infer blas.is64 from the integer
;    argument width and pass i64 unit strides to generated helper BLAS calls.

declare double @ddot_(...)
declare double @cblas_ddot(i64, ptr, i64, ptr, i64)
declare void @cblas_dgemv(i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @__enzyme_autodiff(...)

define double @f_vararg_decl(i32 %n, ptr %x) {
entry:
  %n_a = alloca i32, align 4
  %one = alloca i32, align 4
  store i32 %n, ptr %n_a, align 4
  store i32 1, ptr %one, align 4
  %r = call double (...) @ddot_(ptr %n_a, ptr %x, ptr %one, ptr %x, ptr %one)
  ret double %r
}

define void @rev_vararg_decl(i32 %n, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_vararg_decl, i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @f_layout_loop(ptr %layouts, i32 %m, i32 %n, ptr %A, ptr %x, ptr %y, i32 %iters) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inext, %loop ]
  %lp = getelementptr inbounds i32, ptr %layouts, i32 %i
  %lay = load i32, ptr %lp, align 4
  call void @cblas_dgemv(i32 %lay, i32 111, i32 %m, i32 %n, double 1.0, ptr %A, i32 %m, ptr %x, i32 1, double 1.0, ptr %y, i32 1)
  %inext = add nuw nsw i32 %i, 1
  %cond = icmp slt i32 %inext, %iters
  br i1 %cond, label %loop, label %exit
exit:
  ret void
}

define void @rev_layout_loop(ptr %layouts, i32 %m, i32 %n, ptr %A, ptr %x, ptr %dx, ptr %y, ptr %dy, i32 %iters) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_layout_loop, metadata !"enzyme_const", ptr %layouts, i32 %m, i32 %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %iters)
  ret void
}

define double @f_ilp64_cblas(i64 %n, ptr %x, ptr %y) {
entry:
  %r = call double @cblas_ddot(i64 %n, ptr %x, i64 1, ptr %y, i64 1)
  store double 0.0, ptr %x, align 8
  ret double %r
}

define void @rev_ilp64_cblas(i64 %n, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ilp64_cblas, i64 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK-LABEL: define internal void @diffef_vararg_decl(
; CHECK: call double (...) @ddot_(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffef_layout_loop(
; CHECK: loop:
; CHECK: %lay = load i32, ptr %lp
; CHECK: call void @cblas_dgemv(i32 %lay,
; CHECK: invertloop:
; CHECK: %[[LAY:.+]] = load i32, ptr %{{.+}}
; CHECK: call void @cblas_dgemv(i32 %[[LAY]],
; CHECK: br i1 %{{.+}}, label %invertentry, label %incinvertloop

; CHECK-LABEL: define internal void @diffef_ilp64_cblas(
; CHECK: call void @cblas_dcopy(i64 %n, ptr %x, i64 1, ptr %{{.+}}, i64 1)
; CHECK: call void @cblas_daxpy(i64 %n, double %{{.+}}, ptr %{{.+}}, i64 1, ptr %"x'", i64 1)
; CHECK: call void @cblas_daxpy(i64 %n, double %{{.+}}, ptr %{{.+}}, i64 1, ptr %"y'", i64 1)
; CHECK: ret void
