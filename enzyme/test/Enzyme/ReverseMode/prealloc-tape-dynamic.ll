; RUN: if [ %llvmver -ge 17 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preallocated-tape -S 2>&1 | FileCheck %s; fi

; The trip count of this loop is only known once it has run, so its cache cannot
; be allocated beforehand.

define double @grow(double %x) {
entry:
  br label %loop

loop:
  %s = phi double [ %x, %entry ], [ %next, %loop ]
  %sq = fmul double %s, %s
  %next = fadd double %sq, 1.0
  %done = fcmp ogt double %next, 100.0
  br i1 %done, label %exit, label %loop

exit:
  ret double %next
}

define double @dgrow(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @grow, double %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)

; CHECK: Enzyme: cannot preallocate the cache s of diffegrow: the trip count of the loop at loop is not known before the loop runs
