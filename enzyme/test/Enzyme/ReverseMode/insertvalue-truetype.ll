; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; The types of the aggregate an insertvalue updates come from enzyme_truetype,
; also the ones past -enzyme-max-type-offset: the derivative of the double at
; byte 16 is propagated to the aggregate operand, that of the integer is not.

declare void @__enzyme_autodiff(...)

define void @f(ptr %a, ptr %b, ptr %out) {
entry:
  %agg = load { double, i64, i64 }, ptr %a, align 8, !enzyme_truetype !0
  %l = load double, ptr %b, align 8
  %v = fmul double %l, %l
  %r = insertvalue { double, i64, i64 } %agg, double %v, 0, !enzyme_truetype !0
  store { double, i64, i64 } %r, ptr %out, align 8, !enzyme_truetype !0
  ret void
}

define void @d(ptr %a, ptr %da, ptr %b, ptr %db, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %a, ptr %da, ptr %b, ptr %db, ptr %out, ptr %dout)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 16}

; CHECK: define internal void @diffef(
; CHECK-NOT: ptr %"agg'de", i32 0, i32 1
; CHECK: %[[g:.+]] = getelementptr inbounds{{.*}} { double, i64, i64 }, ptr %"agg'de", i32 0, i32 2
; CHECK-NEXT: %[[l:.+]] = load i64, ptr %[[g]]
; CHECK-NEXT: %[[b1:.+]] = bitcast i64 %[[l]] to double
; CHECK-NEXT: %[[b2:.+]] = bitcast i64 %{{.+}} to double
; CHECK-NEXT: %[[a:.+]] = fadd fast double %[[b1]], %[[b2]]
; CHECK-NOT: ptr %"agg'de", i32 0, i32 1
