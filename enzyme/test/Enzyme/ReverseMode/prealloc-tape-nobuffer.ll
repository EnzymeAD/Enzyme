; RUN: if [ %llvmver -ge 17 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preallocated-tape -S 2>&1 | FileCheck %s; fi

; A derivative that needs loop caches cannot go without a cache buffer.

define double @prod(ptr noalias readonly %x, i64 %n) {
entry:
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

define void @dprod(ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

declare double @__enzyme_autodiff(...)

; CHECK: error: {{.*}}The derivative needs memory for its loop caches, pass it after enzyme_tapebuffer in
