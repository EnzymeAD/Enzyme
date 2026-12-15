; RUN: if [ %llvmver -ge 17 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preallocated-tape -S 2>&1 | FileCheck %s; fi

; The trip count of the inner loop depends on the iteration of the outer one,
; so its cache is allocated once per outer iteration.

define double @tri(ptr noalias readonly %x, i64 %n) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %inci, %outer.latch ]
  %so = phi double [ 1.0, %entry ], [ %mul, %outer.latch ]
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %incj, %inner ]
  %s = phi double [ %so, %outer ], [ %mul, %inner ]
  %gep = getelementptr inbounds double, ptr %x, i64 %j
  %v = load double, ptr %gep, align 8
  %mul = fmul double %s, %v
  %incj = add nuw nsw i64 %j, 1
  %donej = icmp ugt i64 %incj, %i
  br i1 %donej, label %outer.latch, label %inner

outer.latch:
  %inci = add nuw nsw i64 %i, 1
  %donei = icmp eq i64 %inci, %n
  br i1 %donei, label %exit, label %outer

exit:
  ret double %mul
}

define void @dtri(ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @tri, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

declare double @__enzyme_autodiff(...)

; CHECK: Enzyme: cannot preallocate memory of diffetri: its size is not a function of the arguments alone, it depends on %iv = phi
