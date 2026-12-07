; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify)" -enzyme-global-activity=1 -S | FileCheck %s; fi

; Under global activity, a call to a function marked enzyme_inactive must
; keep calling the primal, even if the callee may allocate. Differentiating
; it would also differentiate @ext_io, which has no derivative.

declare ptr @malloc(i64)
declare void @ext_io(ptr) nofree

@buf = global ptr null

define void @inact(ptr %unit) nofree "enzyme_inactive" {
entry:
  %m = call ptr @malloc(i64 8)
  store ptr %m, ptr @buf
  call void @ext_io(ptr %unit)
  ret void
}

define double @f(double %x, ptr %unit) {
entry:
  call void @inact(ptr %unit)
  %mul = fmul double %x, %x
  ret double %mul
}

declare double @__enzyme_autodiff(...)

define double @test(double %x, ptr %unit) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x, metadata !"enzyme_const", ptr %unit)
  ret double %r
}

; CHECK: define internal { double } @diffef(double %x, ptr %unit, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @inact(ptr %unit)
; CHECK-NOT: @augmented_inact
; CHECK-NOT: @diffeinact
; CHECK-NOT: @diffeext_io
