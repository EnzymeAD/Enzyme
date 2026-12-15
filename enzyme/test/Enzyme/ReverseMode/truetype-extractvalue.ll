; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-max-type-offset=4 -S | FileCheck %s; fi

; Reverse mode on an extractvalue past -enzyme-max-type-offset: enzyme_truetype
; gives the extracted value's type so its adjoint flows back into the aggregate.

declare { double, i64 } @__enzyme_autodiff(...)

define double @f({ double, i64 } %agg) {
entry:
  %e = extractvalue { double, i64 } %agg, 1, !enzyme_truetype !0
  %d = bitcast i64 %e to double
  %r = fmul double %d, %d
  ret double %r
}

define { double, i64 } @d({ double, i64 } %agg) {
entry:
  %r = call { double, i64 } (...) @__enzyme_autodiff(ptr @f, { double, i64 } %agg)
  ret { double, i64 } %r
}

!0 = !{!"Float@double", i64 0}

; CHECK-LABEL: define internal { { double, i64 } } @diffef(
; CHECK: %e = extractvalue { double, i64 } %agg, 1
; CHECK-NEXT: %d = bitcast i64 %e to double
; CHECK-NEXT: %[[df0:.+]] = fmul fast double %differeturn, %d
; CHECK-NEXT: %[[df1:.+]] = fmul fast double %differeturn, %d
; CHECK-NEXT: %[[sum:.+]] = fadd fast double %[[df0]], %[[df1]]
; CHECK-NEXT: %[[gep:.+]] = getelementptr inbounds { double, i64 }, ptr %"agg'de", i32 0, i32 1
; CHECK-NEXT: %[[ld:.+]] = load i64, ptr %[[gep]]
; CHECK-NEXT: %[[bc0:.+]] = bitcast i64 %[[ld]] to double
; CHECK-NEXT: %[[acc:.+]] = fadd fast double %[[bc0]], %[[sum]]
; CHECK-NEXT: %[[bc1:.+]] = bitcast double %[[acc]] to i64
; CHECK-NEXT: store i64 %[[bc1]], ptr %[[gep]]
