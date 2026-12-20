; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,loop(loop-deletion),correlated-propagation,%simplifycfg)" -S | FileCheck %s; fi

; A load whose address advances by a fixed stride in a loop, and which
; executes on every iteration of it, reads values that can be copied into its
; cache ahead of the loop. If the stride is the size of the value, that copy is
; a memcpy. Otherwise it is a call of a helper which copies one value per
; iteration, and like the memcpy it is hoisted out of the loops further out in
; which nothing it depends on changes.

declare void @__enzyme_autodiff(...)

; Constant non-unit stride: x[2 * j]
define void @const_stride(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %idx = mul nuw nsw i64 %j, 2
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

; Stride only known at runtime: x[stride * j]
define void @runtime_stride(ptr noalias %x, ptr noalias %y, ptr noalias %z, i64 %stride) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %idx = mul nsw i64 %j, %stride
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

; Negative stride: x[3 - j]
define void @neg_stride(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %idx = sub nsw i64 3, %j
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

; The stride changes with the outer loop: x[k * j]. The copy stays ahead of
; the inner loop.
define void @outer_stride(ptr noalias %x, ptr noalias %y, ptr noalias %z) {
entry:
  br label %loop1

loop1:
  %k = phi i64 [ 0, %entry ], [ %k1, %cleanup ]
  %yk_gep = getelementptr inbounds double, ptr %y, i64 %k
  %yk = load double, ptr %yk_gep, align 8
  br label %loop2

loop2:
  %j = phi i64 [ 0, %loop1 ], [ %j1, %loop2 ]
  %idx = mul nuw nsw i64 %j, %k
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

; The load only executes on some iterations: a copy ahead of the loop would
; read memory the function does not, so the hoisted cache is filled by storing
; each value as it is read.
define void @cond_load(ptr noalias %x, ptr noalias %c, ptr noalias %y, ptr noalias %z) {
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
  %idx = mul nuw nsw i64 %j, 2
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

define void @caller(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %z, ptr %dz, ptr %c, i64 %stride) {
entry:
  call void (...) @__enzyme_autodiff(ptr @const_stride, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @runtime_stride, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz, metadata !"enzyme_const", i64 %stride)
  call void (...) @__enzyme_autodiff(ptr @neg_stride, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @outer_stride, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  call void (...) @__enzyme_autodiff(ptr @cond_load, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %c, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_dup", ptr %z, ptr %dz)
  ret void
}

; The cache of %xj has one slot per iteration of loop2 (4 doubles) rather than
; one per iteration of loop1 and loop2 (16). It is allocated in the entry block
; and filled there by the copy loop of the helper, which is inlined, and there
; is no store to it in loop2. The reverse pass reads it at the induction
; variable of the reverse of loop2.

; The cache of %xj has one slot per iteration of loop2 (4 doubles) rather than
; one per iteration of loop1 and loop2 (16). It is allocated in the entry block
; and filled there by the copy loop of the helper, which is inlined, and there
; is no store to it in loop2. The reverse pass reads it at the induction
; variable of the reverse of loop2.

; The cache of %xj has one slot per iteration of loop2 (4 doubles) rather than
; one per iteration of loop1 and loop2 (16). It is allocated in the entry block
; and filled there by the copy loop of the helper, which is inlined, and there
; is no store to it in loop2. The reverse pass reads it at the induction
; variable of the reverse of loop2.
; CHECK: define internal void @diffeconst_stride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: br label %for.body.i
; CHECK: for.body.i: ; preds = %for.body.i, %entry
; CHECK-NEXT: %idx.i = phi i64 [ 0, %entry ], [ %idx.next.i, %for.body.i ]
; CHECK-NEXT: %off.i = mul nsw i64 %idx.i, 16
; CHECK-NEXT: %[[i0:[0-9]+]] = getelementptr i8, ptr %x, i64 %off.i
; CHECK-NEXT: %src.i.l.i = load double, ptr %[[i0]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %[[cache]], i64 %idx.i
; CHECK-NEXT: store double %src.i.l.i, ptr %dst.i.i, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %idx.next.i = add nuw i64 %idx.i, 1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp eq i64 4, %idx.next.i
; CHECK-NEXT: br i1 %[[i1]], label %loop1, label %for.body.i
; CHECK: loop1: ; preds = %for.body.i, %cleanup
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %for.body.i ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop2
; CHECK: loop2: ; preds = %loop2, %loop1
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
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
; CHECK-NEXT: %[[i2:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = fadd fast double %[[i2]], %[[i10:[0-9]+]]
; CHECK-NEXT: store double %[[i3]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i4]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i5:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i10]], %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i15:[0-9]+]], %incinvertloop2 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i6:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i7:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %[[i7]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fmul fast double %[[i6]], %[[i8]]
; CHECK-NEXT: %[[i10]] = fadd fast double %"yk'de.0", %[[i9]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = fmul fast double %[[i6]], %yk_unwrap
; CHECK-NEXT: %idx_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fadd fast double %[[i12]], %[[i11]]
; CHECK-NEXT: store double %[[i13]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i14]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i15]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i5]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertloop2
; CHECK-NEXT: }

; The helper: copy %num doubles which are %stride bytes apart.
; CHECK: define internal void @__enzyme_memcpy_double_64_da8sa8bytestride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[i0:[0-9]+]] = icmp eq i64 %num, 0
; CHECK-NEXT: br i1 %[[i0]], label %for.end, label %for.body
; CHECK: for.body: ; preds = %entry, %for.body
; CHECK-NEXT: %idx = phi i64 [ %idx.next, %for.body ], [ 0, %entry ]
; CHECK-NEXT: %off = mul nsw i64 %idx, %stride
; CHECK-NEXT: %[[i1:[0-9]+]] = getelementptr i8, ptr %src, i64 %off
; CHECK-NEXT: %src.i.l = load double, ptr %[[i1]], align 8
; CHECK-NEXT: %dst.i = getelementptr inbounds double, ptr %dst, i64 %idx
; CHECK-NEXT: store double %src.i.l, ptr %dst.i, align 8
; CHECK-NEXT: %idx.next = add nuw i64 %idx, 1
; CHECK-NEXT: %[[i2:[0-9]+]] = icmp eq i64 %num, %idx.next
; CHECK-NEXT: br i1 %[[i2]], label %for.end, label %for.body
; CHECK: for.end: ; preds = %for.body, %entry
; CHECK-NEXT: ret void
; CHECK-NEXT: }

; The same with a stride that is not known at compile time, which is scaled to
; bytes ahead of the copy.
; CHECK: define internal void @differuntime_stride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %_unwrap = shl i64 %stride, 3
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: br label %for.body.i
; CHECK: for.body.i: ; preds = %for.body.i, %entry
; CHECK-NEXT: %idx.i = phi i64 [ 0, %entry ], [ %idx.next.i, %for.body.i ]
; CHECK-NEXT: %off.i = mul nsw i64 %idx.i, %_unwrap
; CHECK-NEXT: %[[i0:[0-9]+]] = getelementptr i8, ptr %x, i64 %off.i
; CHECK-NEXT: %src.i.l.i = load double, ptr %[[i0]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %[[cache]], i64 %idx.i
; CHECK-NEXT: store double %src.i.l.i, ptr %dst.i.i, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %idx.next.i = add nuw i64 %idx.i, 1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp eq i64 4, %idx.next.i
; CHECK-NEXT: br i1 %[[i1]], label %loop1, label %for.body.i
; CHECK: loop1: ; preds = %for.body.i, %cleanup
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %for.body.i ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop2
; CHECK: loop2: ; preds = %loop2, %loop1
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = mul nsw i64 %iv1, %stride
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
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
; CHECK-NEXT: %[[i2:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = fadd fast double %[[i2]], %[[i10:[0-9]+]]
; CHECK-NEXT: store double %[[i3]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i4]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i5:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i10]], %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i15:[0-9]+]], %incinvertloop2 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i6:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i7:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %[[i7]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fmul fast double %[[i6]], %[[i8]]
; CHECK-NEXT: %[[i10]] = fadd fast double %"yk'de.0", %[[i9]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = fmul fast double %[[i6]], %yk_unwrap
; CHECK-NEXT: %idx_unwrap = mul nsw i64 %"iv1'ac.0", %stride
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fadd fast double %[[i12]], %[[i11]]
; CHECK-NEXT: store double %[[i13]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i14]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i15]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i5]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertloop2
; CHECK-NEXT: }

; The same with a negative stride. The copy starts at the address read by the
; first iteration, x + 24.
; CHECK: define internal void @diffeneg_stride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[start:.+]] = getelementptr i8, ptr %x, i64 24
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: br label %for.body.i
; CHECK: for.body.i: ; preds = %for.body.i, %entry
; CHECK-NEXT: %idx.i = phi i64 [ 0, %entry ], [ %idx.next.i, %for.body.i ]
; CHECK-NEXT: %off.i = mul nsw i64 %idx.i, -8
; CHECK-NEXT: %[[i0:[0-9]+]] = getelementptr i8, ptr %[[start]], i64 %off.i
; CHECK-NEXT: %src.i.l.i = load double, ptr %[[i0]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %[[cache]], i64 %idx.i
; CHECK-NEXT: store double %src.i.l.i, ptr %dst.i.i, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %idx.next.i = add nuw i64 %idx.i, 1
; CHECK-NEXT: %[[i1:[0-9]+]] = icmp eq i64 4, %idx.next.i
; CHECK-NEXT: br i1 %[[i1]], label %loop1, label %for.body.i
; CHECK: loop1: ; preds = %for.body.i, %cleanup
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %for.body.i ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: br label %loop2
; CHECK: loop2: ; preds = %loop2, %loop1
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %loop1 ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = sub nsw i64 3, %iv1
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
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
; CHECK-NEXT: %[[i2:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = fadd fast double %[[i2]], %[[i10:[0-9]+]]
; CHECK-NEXT: store double %[[i3]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i4:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i4]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i5:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i10]], %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i15:[0-9]+]], %incinvertloop2 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i6:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i7:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %[[i7]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = fmul fast double %[[i6]], %[[i8]]
; CHECK-NEXT: %[[i10]] = fadd fast double %"yk'de.0", %[[i9]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = fmul fast double %[[i6]], %yk_unwrap
; CHECK-NEXT: %idx_unwrap = sub nsw i64 3, %"iv1'ac.0"
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fadd fast double %[[i12]], %[[i11]]
; CHECK-NEXT: store double %[[i13]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i14:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i14]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i15]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertloop2
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i5]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertloop2
; CHECK-NEXT: }

; The stride changes in loop1, so the copy stays in loop1 and the cache keeps
; one slot per iteration of loop1 and loop2 (16 doubles).
; CHECK: define internal void @diffeouter_stride(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(128) dereferenceable_or_null(128) ptr @malloc(i64 128), !enzyme_cache_alloc !{{[0-9]+}}
; CHECK-NEXT: br label %loop1
; CHECK: loop1: ; preds = %cleanup, %entry
; CHECK-NEXT: %iv = phi i64 [ %iv.next, %cleanup ], [ 0, %entry ]
; CHECK-NEXT: %iv.next = add nuw nsw i64 %iv, 1
; CHECK-NEXT: %yk_gep = getelementptr inbounds double, ptr %y, i64 %iv
; CHECK-NEXT: %yk = load double, ptr %yk_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %_unwrap = shl nuw nsw i64 %iv, 3
; CHECK-NEXT: %[[i0:[0-9]+]] = mul nuw nsw i64 %iv, 4
; CHECK-NEXT: %[[i1:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %[[i0]]
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: call void @llvm.experimental.noalias.scope.decl(metadata !{{[0-9]+}})
; CHECK-NEXT: br label %for.body.i
; CHECK: for.body.i: ; preds = %for.body.i, %loop1
; CHECK-NEXT: %idx.i = phi i64 [ 0, %loop1 ], [ %idx.next.i, %for.body.i ]
; CHECK-NEXT: %off.i = mul nsw i64 %idx.i, %_unwrap
; CHECK-NEXT: %[[i2:[0-9]+]] = getelementptr i8, ptr %x, i64 %off.i
; CHECK-NEXT: %src.i.l.i = load double, ptr %[[i2]], align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %dst.i.i = getelementptr inbounds double, ptr %[[i1]], i64 %idx.i
; CHECK-NEXT: store double %src.i.l.i, ptr %dst.i.i, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %idx.next.i = add nuw i64 %idx.i, 1
; CHECK-NEXT: %[[i3:[0-9]+]] = icmp eq i64 4, %idx.next.i
; CHECK-NEXT: br i1 %[[i3]], label %loop2, label %for.body.i
; CHECK: loop2: ; preds = %for.body.i, %loop2
; CHECK-NEXT: %iv1 = phi i64 [ %iv.next2, %loop2 ], [ 0, %for.body.i ]
; CHECK-NEXT: %iv.next2 = add nuw nsw i64 %iv1, 1
; CHECK-NEXT: %idx = mul nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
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
; CHECK-NEXT: %[[i4:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i5:[0-9]+]] = fadd fast double %[[i4]], %[[i14:[0-9]+]]
; CHECK-NEXT: store double %[[i5]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i6:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i6]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i7:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"yk'de.0" = phi double [ 0.000000e+00, %invertcleanup ], [ %[[i14]], %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i19:[0-9]+]], %incinvertloop2 ]
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i8:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i9:[0-9]+]] = mul nuw nsw i64 %"iv'ac.0", 4
; CHECK-NEXT: %[[i10:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %[[i9]]
; CHECK-NEXT: %[[i11:[0-9]+]] = getelementptr inbounds double, ptr %[[i10]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i12:[0-9]+]] = load double, ptr %[[i11]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fmul fast double %[[i8]], %[[i12]]
; CHECK-NEXT: %[[i14]] = fadd fast double %"yk'de.0", %[[i13]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i15:[0-9]+]] = fmul fast double %[[i8]], %yk_unwrap
; CHECK-NEXT: %idx_unwrap = mul nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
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
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i7]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertloop2
; CHECK-NEXT: }

; No copy ahead of the loops: the cache is still hoisted out of loop1 (4 doubles
; instead of 16) and filled by a store after the load in body.
; CHECK: define internal void @diffecond_load(
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[cache:.+]] = tail call noalias nonnull dereferenceable(32) dereferenceable_or_null(32) ptr @malloc(i64 32), !enzyme_cache_alloc !{{[0-9]+}}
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
; CHECK-NEXT: %idx = mul nuw nsw i64 %iv1, 2
; CHECK-NEXT: %x_gep = getelementptr inbounds double, ptr %x, i64 %idx
; CHECK-NEXT: %xj = load double, ptr %x_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %prod = fmul fast double %yk, %xj
; CHECK-NEXT: %out_idx = add nuw nsw i64 %iv1, %iv
; CHECK-NEXT: %z_gep = getelementptr inbounds double, ptr %z, i64 %out_idx
; CHECK-NEXT: store double %prod, ptr %z_gep, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i0:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %iv1
; CHECK-NEXT: store double %xj, ptr %[[i0]], align 8, !invariant.group !{{[0-9]+}}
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
; CHECK-NEXT: %[[i1:[0-9]+]] = load double, ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i2:[0-9]+]] = fadd fast double %[[i1]], %"yk'de.0"
; CHECK-NEXT: store double %[[i2]], ptr %"yk_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i3:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0
; CHECK-NEXT: br i1 %[[i3]], label %invertentry, label %incinvertloop1
; CHECK: incinvertloop1: ; preds = %invertloop1
; CHECK-NEXT: %[[i4:[0-9]+]] = add nsw i64 %"iv'ac.0", -1
; CHECK-NEXT: br label %invertcleanup
; CHECK: invertloop2: ; preds = %invertlatch, %invertbody
; CHECK-NEXT: %"xj'de.0" = phi double [ %"xj'de.1", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"prod'de.0" = phi double [ %"prod'de.1", %invertlatch ], [ 0.000000e+00, %invertbody ]
; CHECK-NEXT: %"yk'de.0" = phi double [ %"yk'de.1", %invertlatch ], [ %[[i12:[0-9]+]], %invertbody ]
; CHECK-NEXT: %[[i5:[0-9]+]] = icmp eq i64 %"iv1'ac.0", 0
; CHECK-NEXT: br i1 %[[i5]], label %invertloop1, label %incinvertloop2
; CHECK: incinvertloop2: ; preds = %invertloop2
; CHECK-NEXT: %[[i6:[0-9]+]] = add nsw i64 %"iv1'ac.0", -1
; CHECK-NEXT: br label %invertlatch
; CHECK: invertbody: ; preds = %invertlatch
; CHECK-NEXT: %out_idx_unwrap = add nuw nsw i64 %"iv1'ac.0", %"iv'ac.0"
; CHECK-NEXT: %"z_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"z'", i64 %out_idx_unwrap
; CHECK-NEXT: %[[i7:[0-9]+]] = load double, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: store double 0.000000e+00, ptr %"z_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i8:[0-9]+]] = fadd fast double %"prod'de.1", %[[i7]]
; CHECK-NEXT: %[[i9:[0-9]+]] = getelementptr inbounds double, ptr %[[cache]], i64 %"iv1'ac.0"
; CHECK-NEXT: %[[i10:[0-9]+]] = load double, ptr %[[i9]], align 8, !invariant.group !{{[0-9]+}}, !enzyme_type !{{[0-9]+}}
; CHECK-NEXT: %[[i11:[0-9]+]] = fmul fast double %[[i8]], %[[i10]]
; CHECK-NEXT: %[[i12]] = fadd fast double %"yk'de.1", %[[i11]]
; CHECK-NEXT: %yk_gep_unwrap = getelementptr inbounds double, ptr %y, i64 %"iv'ac.0"
; CHECK-NEXT: %yk_unwrap = load double, ptr %yk_gep_unwrap, align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %[[i13:[0-9]+]] = fmul fast double %[[i8]], %yk_unwrap
; CHECK-NEXT: %[[i14:[0-9]+]] = fadd fast double %"xj'de.1", %[[i13]]
; CHECK-NEXT: %idx_unwrap = mul nuw nsw i64 %"iv1'ac.0", 2
; CHECK-NEXT: %"x_gep'ipg_unwrap" = getelementptr inbounds double, ptr %"x'", i64 %idx_unwrap
; CHECK-NEXT: %[[i15:[0-9]+]] = load double, ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: %[[i16:[0-9]+]] = fadd fast double %[[i15]], %[[i14]]
; CHECK-NEXT: store double %[[i16]], ptr %"x_gep'ipg_unwrap", align 8, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}
; CHECK-NEXT: br label %invertloop2
; CHECK: invertlatch: ; preds = %invertcleanup, %incinvertloop2
; CHECK-NEXT: %"xj'de.1" = phi double [ %"xj'de.2", %invertcleanup ], [ %"xj'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"prod'de.1" = phi double [ %"prod'de.2", %invertcleanup ], [ %"prod'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"yk'de.1" = phi double [ 0.000000e+00, %invertcleanup ], [ %"yk'de.0", %incinvertloop2 ]
; CHECK-NEXT: %"iv1'ac.0" = phi i64 [ 3, %invertcleanup ], [ %[[i6]], %incinvertloop2 ]
; CHECK-NEXT: %c_gep_unwrap = getelementptr inbounds i8, ptr %c, i64 %"iv1'ac.0"
; CHECK-NEXT: %cj_unwrap = load i8, ptr %c_gep_unwrap, align 1, !alias.scope !{{[0-9]+}}, !noalias !{{[0-9]+}}, !invariant.group !{{[0-9]+}}
; CHECK-NEXT: %skip_unwrap = icmp eq i8 %cj_unwrap, 0
; CHECK-NEXT: br i1 %skip_unwrap, label %invertloop2, label %invertbody
; CHECK: invertcleanup: ; preds = %exit, %incinvertloop1
; CHECK-NEXT: %"xj'de.2" = phi double [ 0.000000e+00, %exit ], [ %"xj'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"prod'de.2" = phi double [ 0.000000e+00, %exit ], [ %"prod'de.0", %incinvertloop1 ]
; CHECK-NEXT: %"iv'ac.0" = phi i64 [ 3, %exit ], [ %[[i4]], %incinvertloop1 ]
; CHECK-NEXT: br label %invertlatch
; CHECK-NEXT: }
