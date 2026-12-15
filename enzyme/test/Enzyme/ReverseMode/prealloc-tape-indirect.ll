; RUN: if [ %llvmver -ge 17 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preallocated-tape -S 2>&1 | FileCheck %s; fi

; The trip count is loaded from memory that is not an argument, so a caller
; cannot compute the size of the cache from the arguments.

define double @prod(ptr noalias readonly %x, ptr noalias readonly %pp) {
entry:
  %np = load ptr, ptr %pp, align 8
  %n = load i64, ptr %np, align 8
  %cmp = icmp eq i64 %n, 0
  br i1 %cmp, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %s = phi double [ 1.0, %entry ], [ %mul, %loop ]
  %gep = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %gep, align 8
  %mul = fmul double %s, %v
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ 1.0, %entry ], [ %mul, %loop ]
  ret double %r
}

define void @dprod(ptr %x, ptr %dx, ptr %pp) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %pp)
  ret void
}

declare double @__enzyme_autodiff(...)

; CHECK: Enzyme: cannot preallocate a loop cache of diffeprod: its size is not a function of the arguments alone, it depends on   %n = load i64, ptr %np
