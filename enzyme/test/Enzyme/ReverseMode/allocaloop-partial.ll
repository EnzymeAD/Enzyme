; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Regression test for https://github.com/EnzymeAD/Enzyme/issues/4155:
; A loop-scoped allocation (alloca or malloc) whose shadow is initialized in
; the primal (primalInitialize=true, e.g. because part of the allocation has
; unknown type or holds a pointer) is allocated in the forward/replay loop
; rather than rematerialized in prepRematerializedLoopEntry, so it must be
; zero-initialized when allocated.

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

@.fmt = private unnamed_addr constant [16 x i8] c"%.6f %.6f %.6f\0A\00"
@x = global [3 x double] [double 0.3, double 0.35, double 0.4]

define internal void @square(ptr nocapture %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  ret void
}

define double @f_alloca(ptr noalias nocapture readonly %x, i64 %n) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %s = phi double [ 1.0, %entry ], [ %snext, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = alloca [16 x i8], align 16
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %sum = fadd double %s, %xi
  store double %sum, ptr %a, align 16
  call void @square(ptr %a)
  %snext = load double, ptr %a, align 16
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = phi double [ 1.0, %entry ], [ %snext, %loop ]
  ret double %res
}

define double @f_malloc(ptr noalias nocapture readonly %x, i64 %n) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %s = phi double [ 1.0, %entry ], [ %snext, %loop ]
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %a = call noalias ptr @malloc(i64 16)
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp, align 8
  %sum = fadd double %s, %xi
  store double %sum, ptr %a, align 8
  call void @square(ptr %a)
  %snext = load double, ptr %a, align 8
  call void @free(ptr %a)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = phi double [ 1.0, %entry ], [ %snext, %loop ]
  ret double %res
}

define i32 @main() {
entry:
  %dx0 = alloca [3 x double], align 16
  store [3 x double] zeroinitializer, ptr %dx0, align 16
  call void (...) @__enzyme_autodiff(ptr @f_alloca, metadata !"enzyme_dup", ptr @x, ptr %dx0, metadata !"enzyme_const", i64 3)
  %a0 = load double, ptr %dx0, align 8
  %p1 = getelementptr inbounds double, ptr %dx0, i64 1
  %a1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %dx0, i64 2
  %a2 = load double, ptr %p2, align 8
  %r0 = call i32 (ptr, ...) @printf(ptr @.fmt, double %a0, double %a1, double %a2)

  %dx1 = alloca [3 x double], align 16
  store [3 x double] zeroinitializer, ptr %dx1, align 16
  %dt1 = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @f_alloca, metadata !"enzyme_dup", ptr @x, ptr %dx1, metadata !"enzyme_const", i64 3)
  %t1 = extractvalue { ptr, double } %dt1, 0
  call void (...) @__enzyme_reverse(ptr @f_alloca, metadata !"enzyme_dup", ptr @x, ptr %dx1, metadata !"enzyme_const", i64 3, double 1.0, ptr %t1)
  %b0 = load double, ptr %dx1, align 8
  %q1 = getelementptr inbounds double, ptr %dx1, i64 1
  %b1 = load double, ptr %q1, align 8
  %q2 = getelementptr inbounds double, ptr %dx1, i64 2
  %b2 = load double, ptr %q2, align 8
  %r1 = call i32 (ptr, ...) @printf(ptr @.fmt, double %b0, double %b1, double %b2)

  %dx2 = alloca [3 x double], align 16
  store [3 x double] zeroinitializer, ptr %dx2, align 16
  call void (...) @__enzyme_autodiff(ptr @f_malloc, metadata !"enzyme_dup", ptr @x, ptr %dx2, metadata !"enzyme_const", i64 3)
  %c0 = load double, ptr %dx2, align 8
  %u1 = getelementptr inbounds double, ptr %dx2, i64 1
  %c1 = load double, ptr %u1, align 8
  %u2 = getelementptr inbounds double, ptr %dx2, i64 2
  %c2 = load double, ptr %u2, align 8
  %r2 = call i32 (ptr, ...) @printf(ptr @.fmt, double %c0, double %c1, double %c2)

  %dx3 = alloca [3 x double], align 16
  store [3 x double] zeroinitializer, ptr %dx3, align 16
  %dt3 = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @f_malloc, metadata !"enzyme_dup", ptr @x, ptr %dx3, metadata !"enzyme_const", i64 3)
  %t3 = extractvalue { ptr, double } %dt3, 0
  call void (...) @__enzyme_reverse(ptr @f_malloc, metadata !"enzyme_dup", ptr @x, ptr %dx3, metadata !"enzyme_const", i64 3, double 1.0, ptr %t3)
  %d0 = load double, ptr %dx3, align 8
  %v1 = getelementptr inbounds double, ptr %dx3, i64 1
  %d1 = load double, ptr %v1, align 8
  %v2 = getelementptr inbounds double, ptr %dx3, i64 2
  %d2 = load double, ptr %v2, align 8
  %r3 = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2)

  ret i32 0
}

; CHECK-LABEL: define internal void @diffef_alloca(
; CHECK: loop:
; CHECK:   %"a'mi" = alloca [16 x i8]{{(, i64 1)?}}, align 16
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; CHECK-LABEL: define internal { ptr, double } @augmented_f_alloca(
; CHECK: loop:
; CHECK:   %"a'mi" = alloca [16 x i8]{{(, i64 1)?}}, align 16
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; CHECK-LABEL: define internal void @diffef_alloca.{{[0-9]+}}(
; CHECK: loop:
; CHECK:   %"a'mi" = alloca [16 x i8]{{(, i64 1)?}}, align 16
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; CHECK-LABEL: define internal void @diffef_malloc(
; CHECK: loop:
; CHECK:   %"a'mi" = {{(tail )?}}call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; CHECK-LABEL: define internal { ptr, double } @augmented_f_malloc(
; CHECK: loop:
; CHECK:   %"a'mi" = {{(tail )?}}call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; CHECK-LABEL: define internal void @diffef_malloc.{{[0-9]+}}(
; CHECK: loop:
; CHECK:   %"a'mi" = {{(tail )?}}call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(16) dereferenceable_or_null(16) %"a'mi", i8 0, i64 16, i1 false)

; EVAL: 96.778906 37.222656 9.123200
; EVAL-NEXT: 96.778906 37.222656 9.123200
; EVAL-NEXT: 96.778906 37.222656 9.123200
; EVAL-NEXT: 96.778906 37.222656 9.123200
