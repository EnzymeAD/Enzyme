; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,loop(loop-deletion),correlated-propagation,%simplifycfg)" -S | FileCheck %s; fi

; A load whose address is an add recurrence of a loop reads a value that
; depends on that loop through its induction variable alone. When no copy
; ahead of the loops is possible (the load does not execute on every iteration,
; or the recurrence is not affine), its cache is still hoisted out of the loops
; further out in which neither the recurrence nor the memory read change, and
; filled by storing each value as it is read.

declare void @__enzyme_autodiff(...)

; Unit stride, inner loop guarded by runtime n > 0 inside the outer loop: no
; memcpy may be hoisted out of loop1, so the hoisted cache is filled by stores.
define void @guarded_unit(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %n) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %cleanup, label %loop2.ph

loop2.ph:
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop2.ph ], [ %j1, %loop2 ]
  %x_gep = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, %n
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; Non-unit stride in the same guarded inner loop.
define void @guarded_stride(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %n) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %cleanup, label %loop2.ph

loop2.ph:
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop2.ph ], [ %j1, %loop2 ]
  %idx = mul nuw nsw i64 %j, 2
  %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, %n
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; Non-affine add recurrence: x[j * j].
define void @non_affine(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %idx = mul nuw nsw i64 %j, %j
  %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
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

; Conditional load with unit stride and runtime trip count.
define void @cond_unit(ptr noalias %x, ptr noalias %c, ptr noalias %y, ptr noalias %z, i64 %n) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %cleanup, label %loop2.ph

loop2.ph:
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop2.ph ], [ %j1, %latch ]
  %c_gep = getelementptr inbounds i8, ptr %c, i64 %j
  %cj = load i8, ptr %c_gep, align 1
  %skip = icmp eq i8 %cj, 0
  br i1 %skip, label %latch, label %body

body:
  %x_gep = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  br label %latch

latch:
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, %n
  br i1 %exit2, label %cleanup, label %loop2

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

; The start of the recurrence changes in the outer loop, and the load is
; conditional: every value has to be kept.
define void @cond_outer_start(ptr noalias %x, ptr noalias %c, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %latch ]
  %c_gep = getelementptr inbounds i8, ptr %c, i64 %j
  %cj = load i8, ptr %c_gep, align 1
  %skip = icmp eq i8 %cj, 0
  br i1 %skip, label %latch, label %body

body:
  %j2 = mul nuw nsw i64 %j, 2
  %idx = add nuw nsw i64 %j2, %k
  %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  br label %latch

latch:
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

; Two sibling loops behind a runtime guard reading x[2 * j]: the second reuses
; the hoisted store-filled cache of the first, indexed by its own induction
; variable.
define void @siblings_guarded(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %n) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %cleanup, label %loop2.ph

loop2.ph:
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop2.ph ], [ %j1, %loop2 ]
  %j2 = mul nuw nsw i64 %j, 2
  %x_gep = getelementptr inbounds double, ptr %x, i64 %j2
  %xj = load double, ptr %x_gep, align 8
  %prod = fmul fast double %yk, %xj
  %out_idx = add nuw nsw i64 %j, %k
  %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
  store double %prod, ptr %z_gep, align 8
  %j1 = add nuw nsw i64 %j, 1
  %exit2 = icmp eq i64 %j1, %n
  br i1 %exit2, label %mid, label %loop2

mid:
  br label %loop3

loop3:
  %i = phi i64 [ 0, %mid ], [ %i1, %loop3 ]
  %i2 = mul nuw nsw i64 %i, 2
  %x_gep2 = getelementptr inbounds double, ptr %x, i64 %i2
  %xi = load double, ptr %x_gep2, align 8
  %out_idx2 = add nuw nsw i64 %i, %k
  %z_gep2 = getelementptr inbounds double, ptr %z, i64 %out_idx2
  %prod2 = fmul fast double %yk, %xi
  store double %prod2, ptr %z_gep2, align 8
  %i1 = add nuw nsw i64 %i, 1
  %exit3 = icmp eq i64 %i1, %n
  br i1 %exit3, label %cleanup, label %loop3

cleanup:
  %k1 = add nuw nsw i64 %k, 1
  %exit1 = icmp eq i64 %k1, 4
  br i1 %exit1, label %exit, label %loop1

exit:
  store double 0.000000e+00, ptr %x, align 8
  ret void
}

define void @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %c, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @guarded_unit, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @guarded_stride, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @non_affine, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @cond_unit, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @cond_outer_start, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @siblings_guarded, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, i64 %n)
  ret void
}

; The inner loop is behind a runtime n > 0 guard inside loop1, so a memcpy
; cannot be hoisted out of loop1. The cache is still hoisted to the entry block
; with max(n, 0) slots, filled by a store after the load in loop2, and read back
; at the induction variable of the reverse of loop2.
; CHECK: define internal void @diffeguarded_unit(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[i0:[0-9]+]] = add i64 %n, -1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp slt i64 %n, 0
; CHECK-NEXT: %[[i2:[0-9]+]] = select i1 %[[i1]], i64 0, i64 %n
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i2]], 8
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %empty = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty, label %cleanup, label %loop2
; CHECK: loop2: ; preds = %loop1, %loop2
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %iv1
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, %n
; CHECK-NEXT: br i1 %exit2, label %cleanup, label %loop2
; CHECK: cleanup: ; preds = %loop2, %loop1
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2, %invertcleanup
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i13:[0-9]+]], %invertloop2 ]
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %"yk'de.0"
; CHECK-NEXT: store double %[[i5]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"xj'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"xj'de.2", %invertcleanup ]
; CHECK-NEXT: %"prod'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"prod'de.2", %invertcleanup ]
; CHECK-NEXT: %"yk'de.1" = phi double [ %[[i13]], %incinvertloop2 ], [ 0.000000e+00, %invertcleanup ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ %[[i19:[0-9]+]], %incinvertloop2 ], [ %[[i0]], %invertcleanup ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %"prod'de.1", %[[i8]]
; CHECK-NEXT: %[[i10:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i11:[0-9]+]] = load double, ptr %[[i10]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i12:[0-9]+]] = fmul fast double %[[i9]], %[[i11]]
; CHECK-NEXT: %[[i13]] = fadd fast double %"yk'de.1", %[[i12]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = fmul fast double %[[i9]], %yk_unwrap
; CHECK-NEXT: %[[i15:[0-9]+]] = fadd fast double %"xj'de.1", %[[i14]]
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fadd fast double %[[i16]], %[[i15]]
; CHECK-NEXT: store double %[[i17]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i18]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i19]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"xj'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop1 ]
; CHECK-NEXT: %empty_unwrap = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty_unwrap, label %invertloop1, label %invertloop2
; CHECK-NEXT: }

; The same with a stride of two: no strided copy is hoisted out of loop1, and
; the hoisted cache is filled by stores in loop2.
; CHECK: define internal void @diffeguarded_stride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[i0:[0-9]+]] = add i64 %n, -1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp slt i64 %n, 0
; CHECK-NEXT: %[[i2:[0-9]+]] = select i1 %[[i1]], i64 0, i64 %n
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i2]], 8
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %empty = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty, label %cleanup, label %loop2
; CHECK: loop2: ; preds = %loop1, %loop2
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, %n
; CHECK-NEXT: br i1 %exit2, label %cleanup, label %loop2
; CHECK: cleanup: ; preds = %loop2, %loop1
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2, %invertcleanup
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i13:[0-9]+]], %invertloop2 ]
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %"yk'de.0"
; CHECK-NEXT: store double %[[i5]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"xj'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"xj'de.2", %invertcleanup ]
; CHECK-NEXT: %"prod'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"prod'de.2", %invertcleanup ]
; CHECK-NEXT: %"yk'de.1" = phi double [ %[[i13]], %incinvertloop2 ], [ 0.000000e+00, %invertcleanup ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ %[[i19:[0-9]+]], %incinvertloop2 ], [ %[[i0]], %invertcleanup ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %"prod'de.1", %[[i8]]
; CHECK-NEXT: %[[i10:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i11:[0-9]+]] = load double, ptr %[[i10]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i12:[0-9]+]] = fmul fast double %[[i9]], %[[i11]]
; CHECK-NEXT: %[[i13]] = fadd fast double %"yk'de.1", %[[i12]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = fmul fast double %[[i9]], %yk_unwrap
; CHECK-NEXT: %[[i15:[0-9]+]] = fadd fast double %"xj'de.1", %[[i14]]
; CHECK-NEXT: %idx_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fadd fast double %[[i16]], %[[i15]]
; CHECK-NEXT: store double %[[i17]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i18]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i19]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"xj'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop1 ]
; CHECK-NEXT: %empty_unwrap = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty_unwrap, label %invertloop1, label %invertloop2
; CHECK-NEXT: }

; The address is a non-affine add recurrence (x[j * j]), so no copy ahead of
; the loops applies. The cache is still hoisted out of loop1 (4 doubles instead
; of 16) and filled by stores in loop2.
; CHECK: define internal void @diffenon_affine(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop2
; CHECK: loop2: ; preds = %loop2, %loop1
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = mul nuw nsw i64 %iv1, %iv1
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i0:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i0]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, 4
; CHECK-NEXT: br i1 %exit2, label %cleanup, label %loop2
; CHECK: cleanup: ; preds = %loop2
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i1:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i2:[0-9]+]] = fadd fast double %[[i1]], %[[i9:[0-9]+]]
; CHECK-NEXT: store double %[[i2]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i3]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i4:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i9]], %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i14:[0-9]+]], %incinvertloop2 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i5:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i7:[0-9]+]] = load double, ptr %[[i6]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i8:[0-9]+]] = fmul fast double %[[i5]], %[[i7]]
; CHECK-NEXT: %[[i9]] = fadd fast double %"yk'de.0", %[[i8]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = fmul fast double %[[i5]], %yk_unwrap
; CHECK-NEXT: %idx_unwrap = mul nuw nsw i64 %"iv1'ac.0", %"iv1'ac.0"
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i11:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i12:[0-9]+]] = fadd fast double %[[i11]], %[[i10]]
; CHECK-NEXT: store double %[[i12]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i13]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i14]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i4]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertloop2
; CHECK-NEXT: }

; Unit stride, but the load only runs on some iterations and loop2 is guarded by
; runtime n > 0: the cache has max(n, 0) slots, filled by stores in body, with
; no memcpy.
; CHECK: define internal void @diffecond_unit(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[i0:[0-9]+]] = add i64 %n, -1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp slt i64 %n, 0
; CHECK-NEXT: %[[i2:[0-9]+]] = select i1 %[[i1]], i64 0, i64 %n
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i2]], 8
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %empty = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty, label %cleanup, label %loop2
; CHECK: loop2: ; preds = %loop1, %latch
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %latch ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %c_gep = getelementptr inbounds i8, ptr %c, i64 %iv1
; CHECK-NEXT: %cj = load i8, ptr %c_gep, align 1, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %skip = icmp eq i8 %cj, 0
; CHECK-NEXT: br i1 %skip, label %latch, label %body
; CHECK: body: ; preds = %loop2
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %iv1
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %latch
; CHECK: latch: ; preds = %body, %loop2
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, %n
; CHECK-NEXT: br i1 %exit2, label %cleanup, label %loop2
; CHECK: cleanup: ; preds = %latch, %loop1
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2, %invertcleanup
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.3", %invertcleanup ], [ %"xj'de.1", %invertloop2 ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.3", %invertcleanup ], [ %"prod'de.1", %invertloop2 ]
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %"yk'de.1", %invertloop2 ]
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %"yk'de.0"
; CHECK-NEXT: store double %[[i5]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertlatch, %invertbody
; CHECK-NEXT: %"xj'de.1" = phi double [ %"xj'de.2", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"prod'de.1" = phi double [ %"prod'de.2", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"yk'de.1" = phi double [ %"yk'de.2", %invertlatch ], [ %[[i15:[0-9]+]], %invertbody ]
; CHECK-NEXT: %[[i8:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i8]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i9:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertlatch
; CHECK: invertbody: ; preds = %invertlatch
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i10:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = fadd fast double %"prod'de.2", %[[i10]]
; CHECK-NEXT: %[[i12:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i13:[0-9]+]] = load double, ptr %[[i12]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = fmul fast double %[[i11]], %[[i13]]
; CHECK-NEXT: %[[i15]] = fadd fast double %"yk'de.2", %[[i14]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i16:[0-9]+]] = fmul fast double %[[i11]], %yk_unwrap
; CHECK-NEXT: %[[i17:[0-9]+]] = fadd fast double %"xj'de.2", %[[i16]]
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i18:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i19:[0-9]+]] = fadd fast double %[[i18]], %[[i17]]
; CHECK-NEXT: store double %[[i19]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop2
; CHECK: invertlatch: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"xj'de.2" = phi double [ %"xj'de.1", %incinvertloop2 ], [ %"xj'de.3", %invertcleanup ]
; CHECK-NEXT: %"prod'de.2" = phi double [ %"prod'de.1", %incinvertloop2 ], [ %"prod'de.3", %invertcleanup ]
; CHECK-NEXT: %"yk'de.2" = phi double [ %"yk'de.1", %incinvertloop2 ], [ 0.000000e+00, %invertcleanup ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ %[[i9]], %incinvertloop2 ], [ %[[i0]], %invertcleanup ]
; CHECK-NEXT: %c_gep_unwrap = getelementptr inbounds i8, ptr %c, i64 %"iv1'ac.0"
; CHECK-NEXT: %cj_unwrap = load i8, ptr %c_gep_unwrap, align 1, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %skip_unwrap = icmp eq i8 %cj_unwrap, 0
; CHECK-NEXT: br i1 %skip_unwrap, label %invertloop2, label %invertbody
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"xj'de.3" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.3" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop1 ]
; CHECK-NEXT: %empty_unwrap = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty_unwrap, label %invertloop1, label %invertlatch
; CHECK-NEXT: }

; The start of the recurrence depends on loop1 and the load is conditional, so
; neither a copy nor hoisting applies: the cache keeps 16 doubles.
; CHECK: define internal void @diffecond_outer_start(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(128) dereferenceable_or_null(128) ptr @malloc(i64 128), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop2
; CHECK: loop2: ; preds = %latch, %loop1
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %latch ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %c_gep = getelementptr inbounds i8, ptr %c, i64 %iv1
; CHECK-NEXT: %cj = load i8, ptr %c_gep, align 1, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %skip = icmp eq i8 %cj, 0
; CHECK-NEXT: br i1 %skip, label %latch, label %body
; CHECK: body: ; preds = %loop2
; CHECK-NEXT: %j2 = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %idx = add nuw nsw i64 %j2, %iv
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i0:[0-9]+]] = mul nuw nsw i64 %iv, 4
; CHECK-NEXT: %[[i1:[0-9]+]] = add nuw nsw i64 %iv1, %[[i0]]
; CHECK-NEXT: %[[i2:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %[[i1]]
; CHECK-NEXT: store double %xj, ptr %[[i2]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %latch
; CHECK: latch: ; preds = %body, %loop2
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, 4
; CHECK-NEXT: br i1 %exit2, label %cleanup, label %loop2
; CHECK: cleanup: ; preds = %latch
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i3:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = fadd fast double %[[i3]], %"yk'de.0"
; CHECK-NEXT: store double %[[i4]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i5]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i6:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertlatch, %invertbody
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.1", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.1", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"yk'de.0" = phi double [ %"yk'de.1", %invertlatch ], [ %[[i16:[0-9]+]], %invertbody ]
; CHECK-NEXT: %[[i7:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i7]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i8:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertlatch
; CHECK: invertbody: ; preds = %invertlatch
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i9:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i10:[0-9]+]] = fadd fast double %"prod'de.1", %[[i9]]
; CHECK-NEXT: %[[i11:[0-9]+]] = mul nuw nsw i64 %"iv'ac.0", 4
; CHECK-NEXT: %[[i12:[0-9]+]] = add nuw nsw i64 %"iv1'ac.0", %[[i11]]
; CHECK-NEXT: %[[i13:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %[[i12]]
; CHECK-NEXT: %[[i14:[0-9]+]] = load double, ptr %[[i13]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i15:[0-9]+]] = fmul fast double %[[i10]], %[[i14]]
; CHECK-NEXT: %[[i16]] = fadd fast double %"yk'de.1", %[[i15]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fmul fast double %[[i10]], %yk_unwrap
; CHECK-NEXT: %[[i18:[0-9]+]] = fadd fast double %"xj'de.1", %[[i17]]
; CHECK-NEXT: %j2_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %idx_unwrap = add nuw nsw i64 %j2_unwrap, %"iv'ac.0"
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i19:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i20:[0-9]+]] = fadd fast double %[[i19]], %[[i18]]
; CHECK-NEXT: store double %[[i20]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop2
; CHECK: invertlatch: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"xj'de.1" = phi double [ %"xj'de.2", %invertcleanup ], [ %"xj'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"prod'de.1" = phi double [ %"prod'de.2", %invertcleanup ], [ %"prod'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"yk'de.1" = phi double [ 0.000000e+00, %invertcleanup ], [ %"yk'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i8]], %incinvertloop2 ]
; CHECK-NEXT: %c_gep_unwrap = getelementptr inbounds i8, ptr %c, i64 %"iv1'ac.0"
; CHECK-NEXT: %cj_unwrap = load i8, ptr %c_gep_unwrap, align 1, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %skip_unwrap = icmp eq i8 %cj_unwrap, 0
; CHECK-NEXT: br i1 %skip_unwrap, label %invertloop2, label %invertbody
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"xj'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i6]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertlatch
; CHECK-NEXT: }

; Both guarded sibling loops read x[2 * j]. The second reuses the hoisted
; store-filled cache of the first, indexed by its own induction variable.
; CHECK: define internal void @diffesiblings_guarded(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[i0:[0-9]+]] = add i64 %n, -1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp slt i64 %n, 0
; CHECK-NEXT: %[[i2:[0-9]+]] = select i1 %[[i1]], i64 0, i64 %n
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[i2]], 8
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull ptr @malloc(i64 %mallocsize), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %empty = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty, label %cleanup, label %loop2
; CHECK: loop2: ; preds = %loop1, %loop2
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %j2 = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %j2
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i3]], align 8, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %exit2 = icmp eq i64 %iv.next2, %n
; CHECK-NEXT: br i1 %exit2, label %loop3, label %loop2
; CHECK: loop3: ; preds = %loop2, %loop3
; CHECK-NEXT: %iv3 = phi i64 [ %iv.next4, %loop3 ], [ 0, %loop2 ]
; CHECK-NEXT: %iv.next4 = add nuw nsw i64 %iv3, 1
; CHECK-NEXT: %i2 = mul nuw nsw i64 %iv3, 2
; CHECK-NEXT: %x_gep2 = getelementptr inbounds double, ptr %x, i64 %i2
; CHECK-NEXT: %xi = load double, ptr %x_gep2, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %out_idx2 = add nuw nsw i64 %iv3, %iv
; CHECK-NEXT: %z_gep2 = getelementptr inbounds double, ptr %z, i64 %out_idx2
; CHECK-NEXT: %prod2 = fmul fast double %yk, %xi
; CHECK-NEXT: store double %prod2, ptr %z_gep2, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %exit3 = icmp eq i64 %iv.next4, %n
; CHECK-NEXT: br i1 %exit3, label %cleanup, label %loop3
; CHECK: cleanup: ; preds = %loop3, %loop1
; CHECK-NEXT: %exit1 = icmp eq i64 %iv.next, 4
; CHECK-NEXT: br i1 %exit1, label %exit, label %loop1
; CHECK: exit: ; preds = %cleanup
; CHECK-NEXT: store double 0.000000e+00, ptr %x, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"x'", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertentry: ; preds = %invertloop1
; CHECK-NEXT: tail call void @free(ptr nonnull %[[cache]]), !enzyme_cache_free !{{[0-9]+}}
; CHECK-NEXT: ret void
; CHECK: invertloop1: ; preds = %invertloop2, %invertcleanup
; CHECK-NEXT: %"prod2'de.0" = phi double [ %"prod2'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"xi'de.0" = phi double [ %"xi'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.2", %invertcleanup ], [ 0.000000e+00, %invertloop2 ]
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i13:[0-9]+]], %invertloop2 ]
; CHECK-NEXT: %"yk_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"y'", i64 %"iv'ac.0"
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %"yk'de.0"
; CHECK-NEXT: store double %[[i5]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertloop3, %incinvertloop2
; CHECK-NEXT: %"xj'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"xj'de.2", %invertloop3 ]
; CHECK-NEXT: %"prod'de.1" = phi double [ 0.000000e+00, %incinvertloop2 ], [ %"prod'de.2", %invertloop3 ]
; CHECK-NEXT: %"yk'de.1" = phi double [ %[[i13]], %incinvertloop2 ], [ %[[i25:[0-9]+]], %invertloop3 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ %[[i19:[0-9]+]], %incinvertloop2 ], [ %[[i0]], %invertloop3 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fadd fast double %"prod'de.1", %[[i8]]
; CHECK-NEXT: %[[i10:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i11:[0-9]+]] = load double, ptr %[[i10]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i12:[0-9]+]] = fmul fast double %[[i9]], %[[i11]]
; CHECK-NEXT: %[[i13]] = fadd fast double %"yk'de.1", %[[i12]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = fmul fast double %[[i9]], %yk_unwrap
; CHECK-NEXT: %[[i15:[0-9]+]] = fadd fast double %"xj'de.1", %[[i14]]
; CHECK-NEXT: %j2_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %j2_unwrap
; CHECK-NEXT: %[[i16:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i17:[0-9]+]] = fadd fast double %[[i16]], %[[i15]]
; CHECK-NEXT: store double %[[i17]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i18:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i18]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i19]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertloop3: ; preds = %invertcleanup, %incinvertloop3
; CHECK-NEXT: %"prod2'de.1" = phi double [ 0.000000e+00, %incinvertloop3 ], [ %"prod2'de.2", %invertcleanup ]
; CHECK-NEXT: %"xi'de.1" = phi double [ 0.000000e+00, %incinvertloop3 ], [ %"xi'de.2", %invertcleanup ]
; CHECK-NEXT: %"yk'de.2" = phi double [ %[[i25]], %incinvertloop3 ], [ 0.000000e+00, %invertcleanup ]
; CHECK-NEXT: %"iv3'ac.0" = phi i64 [ %[[i31:[0-9]+]], %incinvertloop3 ], [ %[[i0]], %invertcleanup ]
; CHECK-NEXT: %out_idx2_unwrap = add nuw nsw i64 %"iv3'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep2'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx2_unwrap
; CHECK-NEXT: %[[i20:[0-9]+]] = load double, ptr %"z_gep2'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep2'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i21:[0-9]+]] = fadd fast double %"prod2'de.1", %[[i20]]
; CHECK-NEXT: %[[i22:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv3'ac.0"
; CHECK-NEXT: %[[i23:[0-9]+]] = load double, ptr %[[i22]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i24:[0-9]+]] = fmul fast double %[[i21]], %[[i23]]
; CHECK-NEXT: %[[i25]] = fadd fast double %"yk'de.2", %[[i24]]
; CHECK-NEXT: %[[ykgep:.+]] = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %[[ykuw:.+]] = load double, ptr %[[ykgep]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i26:[0-9]+]] = fmul fast double %[[i21]], %[[ykuw]]
; CHECK-NEXT: %[[i27:[0-9]+]] = fadd fast double %"xi'de.1", %[[i26]]
; CHECK-NEXT: %i2_unwrap = mul nuw nsw i64 %"iv3'ac.0", 2
; CHECK-NEXT: %"x_gep2'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %i2_unwrap
; CHECK-NEXT: %[[i28:[0-9]+]] = load double, ptr %"x_gep2'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i29:[0-9]+]] = fadd fast double %[[i28]], %[[i27]]
; CHECK-NEXT: store double %[[i29]], ptr %"x_gep2'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i30:[0-9]+]] = icmp eq i64 %"iv3'ac.0", 0
; CHECK-NEXT: br i1 %[[i30]], label %invertloop2, label %incinvertloop3
; CHECK: incinvertloop3: ; preds = %invertloop3
; CHECK-NEXT: %[[i31]] = add nsw i64 %"iv3'ac.0", -1
; CHECK-NEXT: br label %invertloop3
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"prod2'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod2'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"xj'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"xi'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xi'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop1 ]
; CHECK-NEXT: %empty_unwrap = icmp slt i64 %n, 1
; CHECK-NEXT: br i1 %empty_unwrap, label %invertloop1, label %invertloop3
; CHECK-NEXT: }
