; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; %r is recomputed in the reverse pass from %r.next = select(%z, %d, 1.0), so
; %d is needed in the reverse pass as well. %arg is directly needed by the
; call, and querying it must not record %r and %r.next as unneeded while the
; query for %arg is still in progress.

@enzyme_const = external global i32

declare void @__enzyme_autodiff(ptr, ...)

define void @df(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %flags) {
  call void (ptr, ...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, ptr %y, ptr %dy, ptr @enzyme_const, ptr %flags)
  ret void
}

define void @f(ptr %x, ptr %y, ptr %flags) {
  %c1 = load i1, ptr %flags
  %p2 = getelementptr i8, ptr %flags, i64 1
  %c2 = load i1, ptr %p2
  %r = call double @layer(ptr %x, i1 %c1, i1 %c2)
  store double %r, ptr %y, align 8, !tbaa !0
  ret void
}

define double @layer(ptr %x, i1 %outer.exit, i1 %inner.cont) {
entry:
  br label %outer

outer:
  %acc = phi double [ 0.000000e+00, %entry ], [ %r.next, %inner ]
  br i1 %outer.exit, label %exit, label %outer.body

outer.body:
  %x0 = load double, ptr %x, align 8, !tbaa !0
  br label %inner

inner:
  %r = phi double [ %r.next, %inner ], [ 0.000000e+00, %outer.body ]
  %arg = fadd double %r, %x0
  %d = call double @g(double %arg)
  %z = fcmp oeq double %d, 0.000000e+00
  %r.next = select i1 %z, double %d, double 1.000000e+00
  br i1 %inner.cont, label %inner, label %outer

exit:
  ret double %acc
}

define double @g(double %v) {
  %w = fmul double %v, %v
  ret double %w
}

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}

; CHECK: define internal { { ptr, ptr }, double } @augmented_layer(
; CHECK: %d = call fast double @augmented_g(double %arg)
; CHECK: store double %d, ptr
; CHECK: define internal void @diffelayer(
; CHECK-NOT: _replacement
; CHECK: %d{{[0-9]+}} = load double, ptr %{{.+}}, align 8, !invariant.group
; CHECK: call { double } @diffeg(double
