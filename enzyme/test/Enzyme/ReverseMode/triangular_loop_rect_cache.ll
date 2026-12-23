; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,early-cse,instsimplify),verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Small affine-bounded (triangular) inner loops inside statically constant outer
; loops are hoisted to a single flat rectangular buffer instead of allocating a
; separate row inside each outer iteration. Loops exceeding the default 4096-
; element cap or with a non-constant outer bound keep jagged allocations.

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

@fmt5 = private unnamed_addr constant [26 x i8] c"%.1f %.1f %.1f %.1f %.1f\0A\00"
@fmt3 = private unnamed_addr constant [16 x i8] c"%.1f %.1f %.1f\0A\00"

; Decreasing triangle: for (n = 0; n < 3; ++n) for (i = n + 1; i < 5; ++i) a[i] *= a[i].
; 3 * 4 * 8 = 96 bytes flat.
define void @tri_dec(ptr %a) {
entry:
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %start = add nuw nsw i64 %n, 1
  br label %inner

inner:
  %i = phi i64 [ %start, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, 5
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, 3
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

; Increasing triangle: for (n = 0; n < 3; ++n) for (i = 0; i <= n; ++i) a[i] *= a[i].
; 3 * 3 * 8 = 72 bytes flat.
define void @tri_inc(ptr %a) {
entry:
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %end = add nuw nsw i64 %n, 1
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, %end
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, 3
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

; Split mode: augmented primal allocates one 96-byte buffer and reverse frees
; it once, verifying both passes compute the same rectangular stride.
define internal void @tri_split(ptr %a) noinline {
entry:
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %start = add nuw nsw i64 %n, 1
  br label %inner

inner:
  %i = phi i64 [ %start, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, 5
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, 3
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

define void @tri_split_wrap(ptr %a) {
entry:
  call void @tri_split(ptr %a)
  %p0 = getelementptr inbounds double, ptr %a, i64 0
  %v0 = load double, ptr %p0, align 8
  %sq0 = fmul double %v0, %v0
  store double %sq0, ptr %p0, align 8
  ret void
}

; Large triangle: 100 * 100 = 10000 > 4096 -> stays jagged.
define void @tri_large(ptr %a) {
entry:
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %end = add nuw nsw i64 %n, 1
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, %end
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, 100
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

; Dynamic outer bound (N >= 1) -> stays jagged.
define void @tri_dyn(ptr %a, i64 %N) {
entry:
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %end = add nuw nsw i64 %n, 1
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, %end
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, %N
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

define void @d_large(ptr %a, ptr %da) {
  call void (...) @__enzyme_autodiff(ptr @tri_large, metadata !"enzyme_dup", ptr %a, ptr %da)
  ret void
}

define void @d_dyn(ptr %a, ptr %da, i64 %N) {
  call void (...) @__enzyme_autodiff(ptr @tri_dyn, metadata !"enzyme_dup", ptr %a, ptr %da, i64 %N)
  ret void
}

; Non-constant start bounded only by !range metadata -> stays jagged so
; augmented and gradient passes cannot disagree if the load is replaced by a
; tape extractvalue or placeholder without range metadata before getContext.
define void @tri_range(ptr %a, ptr %kp) {
entry:
  %k = load i64, ptr %kp, align 8, !range !0
  br label %outer

outer:
  %n = phi i64 [ 0, %entry ], [ %n.next, %outer.latch ]
  %sum = add nuw nsw i64 %k, %n
  %end = add nuw nsw i64 %sum, 1
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %i.next = add nuw nsw i64 %i, 1
  %ic = icmp eq i64 %i.next, %end
  br i1 %ic, label %outer.latch, label %inner

outer.latch:
  %n.next = add nuw nsw i64 %n, 1
  %oc = icmp eq i64 %n.next, 3
  br i1 %oc, label %exit, label %outer

exit:
  ret void
}

define void @d_range(ptr %a, ptr %da, ptr %kp) {
  call void (...) @__enzyme_autodiff(ptr @tri_range, metadata !"enzyme_dup", ptr %a, ptr %da, metadata !"enzyme_const", ptr %kp)
  ret void
}

!0 = !{i64 0, i64 4}

define i32 @main() {
entry:
  %a = alloca [5 x double], align 8
  %da = alloca [5 x double], align 8
  %p0 = getelementptr [5 x double], ptr %a, i64 0, i64 0
  %p1 = getelementptr [5 x double], ptr %a, i64 0, i64 1
  %p2 = getelementptr [5 x double], ptr %a, i64 0, i64 2
  %p3 = getelementptr [5 x double], ptr %a, i64 0, i64 3
  %p4 = getelementptr [5 x double], ptr %a, i64 0, i64 4
  %d0 = getelementptr [5 x double], ptr %da, i64 0, i64 0
  %d1 = getelementptr [5 x double], ptr %da, i64 0, i64 1
  %d2 = getelementptr [5 x double], ptr %da, i64 0, i64 2
  %d3 = getelementptr [5 x double], ptr %da, i64 0, i64 3
  %d4 = getelementptr [5 x double], ptr %da, i64 0, i64 4

  ; tri_dec: a=[2,3,2,2,1], da=[1,1,1,1,1] -> da=[1, 6, 32, 1024, 8]
  store double 2.0, ptr %p0, align 8
  store double 3.0, ptr %p1, align 8
  store double 2.0, ptr %p2, align 8
  store double 2.0, ptr %p3, align 8
  store double 1.0, ptr %p4, align 8
  store double 1.0, ptr %d0, align 8
  store double 1.0, ptr %d1, align 8
  store double 1.0, ptr %d2, align 8
  store double 1.0, ptr %d3, align 8
  store double 1.0, ptr %d4, align 8
  call void (...) @__enzyme_autodiff(ptr @tri_dec, metadata !"enzyme_dup", ptr %a, ptr %da)
  %g0 = load double, ptr %d0, align 8
  %g1 = load double, ptr %d1, align 8
  %g2 = load double, ptr %d2, align 8
  %g3 = load double, ptr %d3, align 8
  %g4 = load double, ptr %d4, align 8
  call i32 (ptr, ...) @printf(ptr @fmt5, double %g0, double %g1, double %g2, double %g3, double %g4)

  ; tri_inc: a=[2,3,5], da=[1,1,1] -> da=[1024, 108, 10]
  store double 2.0, ptr %p0, align 8
  store double 3.0, ptr %p1, align 8
  store double 5.0, ptr %p2, align 8
  store double 1.0, ptr %d0, align 8
  store double 1.0, ptr %d1, align 8
  store double 1.0, ptr %d2, align 8
  call void (...) @__enzyme_autodiff(ptr @tri_inc, metadata !"enzyme_dup", ptr %a, ptr %da)
  %h0 = load double, ptr %d0, align 8
  %h1 = load double, ptr %d1, align 8
  %h2 = load double, ptr %d2, align 8
  call i32 (ptr, ...) @printf(ptr @fmt3, double %h0, double %h1, double %h2)

  ; tri_split_wrap: same as tri_dec plus a[0] *= a[0] -> da=[4, 6, 32, 1024, 8]
  store double 2.0, ptr %p0, align 8
  store double 3.0, ptr %p1, align 8
  store double 2.0, ptr %p2, align 8
  store double 2.0, ptr %p3, align 8
  store double 1.0, ptr %p4, align 8
  store double 1.0, ptr %d0, align 8
  store double 1.0, ptr %d1, align 8
  store double 1.0, ptr %d2, align 8
  store double 1.0, ptr %d3, align 8
  store double 1.0, ptr %d4, align 8
  call void (...) @__enzyme_autodiff(ptr @tri_split_wrap, metadata !"enzyme_dup", ptr %a, ptr %da)
  %s0 = load double, ptr %d0, align 8
  %s1 = load double, ptr %d1, align 8
  %s2 = load double, ptr %d2, align 8
  %s3 = load double, ptr %d3, align 8
  %s4 = load double, ptr %d4, align 8
  call i32 (ptr, ...) @printf(ptr @fmt5, double %s0, double %s1, double %s2, double %s3, double %s4)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffetri_large(
; CHECK: call {{.*}}@malloc(i64 800)
; CHECK-LABEL: outer:
; CHECK: call {{.*}}@malloc(

; CHECK-LABEL: define internal void @diffetri_dyn(
; CHECK: call {{.*}}@malloc(
; CHECK-LABEL: outer:
; CHECK: call {{.*}}@malloc(

; CHECK-LABEL: define internal void @diffetri_range(
; CHECK: call {{.*}}@malloc(i64 24)
; CHECK-LABEL: outer:
; CHECK: call {{.*}}@malloc(

; CHECK-LABEL: define internal void @diffetri_dec(
; CHECK: call {{.*}}@malloc(i64 96)
; CHECK-NOT: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal void @diffetri_inc(
; CHECK: call {{.*}}@malloc(i64 72)
; CHECK-NOT: @malloc(
; CHECK: ret void

; CHECK-LABEL: define internal ptr @augmented_tri_split(
; CHECK: call {{.*}}@malloc(i64 96)
; CHECK-NOT: @malloc(
; CHECK: ret ptr

; CHECK-LABEL: define internal void @diffetri_split(
; CHECK-NOT: @malloc(
; CHECK: call void @free(
; CHECK-NOT: @free(
; CHECK: ret void

; EXEC: 1.0 6.0 32.0 1024.0 8.0
; EXEC-NEXT: 1024.0 108.0 10.0
; EXEC-NEXT: 4.0 6.0 32.0 1024.0 8.0
