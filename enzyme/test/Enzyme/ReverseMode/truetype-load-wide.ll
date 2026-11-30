; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; The loaded value is wider than -enzyme-max-type-offset: the types enzyme_truetype
; gives for its bytes past that offset must not be lost.

declare void @__enzyme_autodiff(...)

define double @f(ptr %a) {
entry:
  %l = load [2 x i64], ptr %a, align 8, !enzyme_truetype !0
  %e = extractvalue [2 x i64] %l, 1
  %d = bitcast i64 %e to double
  %r = fmul double %d, %d
  ret double %r
}

define void @d(ptr %a, ptr %da) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %a, ptr %da)
  ret void
}

!0 = !{!"Integer", i64 0, !"Float@double", i64 8}

; CHECK: define internal void @diffef(
; CHECK: %[[dp:.+]] = getelementptr inbounds i8, ptr %"a'", i64 8
; CHECK: %[[prev:.+]] = load double, ptr %[[dp]], align 8
; CHECK-NEXT: %[[add:.+]] = fadd fast double %[[prev]], %gep.load
; CHECK-NEXT: store double %[[add]], ptr %[[dp]], align 8
; CHECK-NEXT: ret void
