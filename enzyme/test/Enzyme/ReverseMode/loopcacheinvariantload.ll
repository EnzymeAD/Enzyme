; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,loop(loop-deletion),correlated-propagation,%simplifycfg)" -S | FileCheck %s; fi

; The value read by a load does not depend on the iteration of a loop around it
; when neither its address nor the memory at that address change in that loop.
; Its cache then does not need a dimension for that loop.

declare void @__enzyme_autodiff(...)

; The address does not change in either loop: a single value is kept.
define void @scalar(ptr noalias %scale, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %s = load double, ptr %scale, align 8
  %yj_gep = getelementptr inbounds double, ptr %y, i64 %j
  %yj = load double, ptr %yj_gep, align 8
  %prod = fmul fast double %s, %yj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, 4
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %scale, align 8
  ret void
}

; The address changes with the outer loop only: one value per outer iteration.
define void @row(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %idx = mul nuw nsw i64 %k, 2
  %xk_gep = getelementptr inbounds double, ptr %x, i64 %idx
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %xk = load double, ptr %xk_gep, align 8
  %yj_gep = getelementptr inbounds double, ptr %y, i64 %j
  %yj = load double, ptr %yj_gep, align 8
  %prod = fmul fast double %xk, %yj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, 4
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; The inner loop writes to the memory read: every value has to be kept.
define void @written(ptr noalias %acc, ptr noalias %y) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %a = load double, ptr %acc, align 8
  %yj_gep = getelementptr inbounds double, ptr %y, i64 %j
  %yj = load double, ptr %yj_gep, align 8
  %prod = fmul fast double %a, %yj
  store double %prod, ptr %acc, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, 4
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz) {
entry:
  call void (...) @__enzyme_autodiff(ptr @scalar, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @row, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @written, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK-LABEL: define internal void @diffescalar(
; CHECK-NOT: @malloc
; CHECK: invertloop2:
; CHECK: fmul fast double %{{.+}}, %s

; CHECK-LABEL: define internal void @differow(
; CHECK: %[[cache:.+]] = tail call {{.*}}@malloc(i64 32)
; CHECK: for.body.i:
; CHECK: %src.i.l.i = load double, ptr
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %[[cache]], i64 %idx.i
; CHECK-NEXT: store double %src.i.l.i, ptr %dst.i.i, align 8
; CHECK: loop2:
; CHECK-NOT: store double %xk,
; CHECK: invertloop2:
; CHECK: getelementptr inbounds double, ptr %[[cache]], i64 %"iv'ac.0"

; CHECK-LABEL: define internal void @diffewritten(
; CHECK: @malloc(i64 128)
