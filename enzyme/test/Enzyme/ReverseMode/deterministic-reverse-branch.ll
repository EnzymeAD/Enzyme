; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg)" -S | FileCheck %s

; Non-dominating 3-way merge with an active phi exercises both the phi-condition
; selector (replacePHIs / phiTargetToPreds) and the reverse branch selector
; (targetToPreds). Both must number predecessors in CFG predecessor order
; (%L2, %L1, %L0) rather than by BasicBlock pointer address.

declare double @__enzyme_autodiff(ptr, ...)

define double @f(double %x, i64 %a, i1 %c) {
entry:
  %c0 = icmp eq i64 %a, 0
  br i1 %c0, label %L0, label %L1

L0:
  br i1 %c, label %L1, label %merge

L1:
  %x1 = fmul double %x, 2.000000e+00
  %c1 = icmp eq i64 %a, 1
  br i1 %c1, label %L2, label %merge

L2:
  %x2 = fmul double %x, 3.000000e+00
  br label %merge

merge:
  %p = phi double [ %x, %L0 ], [ %x1, %L1 ], [ %x2, %L2 ]
  ret double %p
}

define double @caller(double %x, i64 %a, i1 %c) {
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @f, double %x, i64 %a, i1 %c)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffef(
; CHECK: merge:
; CHECK-NEXT:   [[BRSEL:%.+]] = phi i8 [ 0, %L2 ], [ 1, %L1 ], [ 2, %L0 ]
; CHECK-NEXT:   [[PHISEL:%.+]] = phi i8 [ 0, %L2 ], [ 1, %L1 ], [ 2, %L0 ]
; CHECK-NEXT:   br label %invertmerge

; CHECK: invertmerge:
; CHECK-NEXT:   [[IS_L2:%.+]] = icmp eq i8 0, [[PHISEL]]
; CHECK-NEXT:   [[IS_L1:%.+]] = icmp eq i8 1, [[PHISEL]]
; CHECK-NEXT:   [[IS_L0:%.+]] = icmp eq i8 2, [[PHISEL]]
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L2]], double %differeturn, double 0.000000e+00
; CHECK-NEXT:   %{{.+}} = fadd fast double 0.000000e+00, %differeturn
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L2]], double %{{.+}}, double 0.000000e+00
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L1]], double %differeturn, double 0.000000e+00
; CHECK-NEXT:   %{{.+}} = fadd fast double 0.000000e+00, %differeturn
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L1]], double %{{.+}}, double 0.000000e+00
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L0]], double %differeturn, double 0.000000e+00
; CHECK-NEXT:   %{{.+}} = fadd fast double 0.000000e+00, %differeturn
; CHECK-NEXT:   %{{.+}} = select fast i1 [[IS_L0]], double %{{.+}}, double 0.000000e+00
; CHECK-NEXT:   switch i8 [[BRSEL]], label %invertL0 [
; CHECK-NEXT:     i8 0, label %invertL2
; CHECK-NEXT:     i8 1, label %invertL1
; CHECK-NEXT:   ]
