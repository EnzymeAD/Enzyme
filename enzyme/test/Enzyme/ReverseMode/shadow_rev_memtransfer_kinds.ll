; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=MOVE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=VAR; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s --check-prefix=MIXED; fi

; Further memory transfers on local arrays (see shadow_rev_memtransfer.ll).
;
; @movefloat: a memmove of floating point data is handled like a memcpy, so
; the shadow of %a is allocated in the reverse pass.
;
; @copyvar: a memcpy of %n doubles whose length is only known at run time.
; The shadow of %a is allocated in the reverse pass with the same length, and
; the reverse of the copy adds %bytes / 8 doubles of it into the shadow of %in.
;
; @copymixed: the copied elements are { double, i64 }. The augmented forward
; pass copies the shadows of the integers, so the shadow of %a must be
; allocated there.

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @__enzyme_autodiff(...)

define void @movefloat(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 80)
  call void @llvm.memmove.p0.p0.i64(ptr %a, ptr %in, i64 80, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %ap, align 8
  %sq = fmul double %x, %x
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %sq, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 10
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  ret void
}

define void @copyvar(ptr noalias nocapture readonly %in, ptr noalias nocapture %out, i64 %n) noinline {
entry:
  %bytes = shl nuw nsw i64 %n, 3
  %a = call noalias ptr @malloc(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 %bytes, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %ap = getelementptr inbounds double, ptr %a, i64 %i
  %x = load double, ptr %ap, align 8
  %sq = fmul double %x, %x
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %sq, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  ret void
}

define void @copymixed(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %a = call noalias ptr @malloc(i64 160)
  call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 160, i1 false)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %xp = getelementptr inbounds { double, i64 }, ptr %a, i64 %i, i32 0
  %x = load double, ptr %xp, align 8
  %kp = getelementptr inbounds { double, i64 }, ptr %a, i64 %i, i32 1
  %k = load i64, ptr %kp, align 8
  %kf = sitofp i64 %k to double
  %m = fmul double %x, %kf
  %op = getelementptr inbounds double, ptr %out, i64 %i
  store double %m, ptr %op, align 8
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 10
  br i1 %done, label %exit, label %loop

exit:
  call void @free(ptr %a)
  ret void
}

define void @caller(ptr %in, ptr %min, ptr %out, i64 %n, i64 %iters) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inext, %loop ]
  call void @movefloat(ptr %in, ptr %out)
  call void @copyvar(ptr %in, ptr %out, i64 %n)
  call void @copymixed(ptr %min, ptr %out)
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %iters
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @dcaller(ptr %in, ptr %din, ptr %min, ptr %dmin, ptr %out, ptr %dout, i64 %n, i64 %iters) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr %in, ptr %din, metadata !"enzyme_dup", ptr %min, ptr %dmin, metadata !"enzyme_dup", ptr %out, ptr %dout, i64 %n, i64 %iters)
  ret void
}

; MOVE: define internal ptr @augmented_movefloat(
; MOVE-NEXT: entry:
; MOVE-NEXT:   %a = call noalias ptr @malloc(i64 80)
; MOVE-NEXT:   call void @llvm.memmove.p0.p0.i64(ptr %a, ptr %in, i64 80, i1 false)
; MOVE-NOT: memset
; MOVE: ret ptr %a

; MOVE: define internal void @diffemovefloat({{.*}}, ptr %a)
; MOVE-NEXT: entry:
; MOVE-NEXT:   %"a'mi" = call noalias nonnull dereferenceable(80) dereferenceable_or_null(80) ptr @malloc(i64 80)
; MOVE-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(80) dereferenceable_or_null(80) %"a'mi", i8 0, i64 80, i1 false)

; VAR: define internal ptr @augmented_copyvar(
; VAR-NEXT: entry:
; VAR-NEXT:   %bytes = shl nuw nsw i64 %n, 3
; VAR-NEXT:   %a = call noalias ptr @malloc(i64 %bytes)
; VAR-NEXT:   call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 %bytes, i1 false)
; VAR-NOT: memset
; VAR: ret ptr %a

; VAR: define internal void @diffecopyvar({{.*}}, i64 %n, ptr %a)
; VAR-NEXT: entry:
; VAR-NEXT:   %bytes = shl nuw nsw i64 %n, 3
; VAR-NEXT:   %"a'mi" = call noalias nonnull ptr @malloc(i64 %bytes)
; VAR-NEXT:   call void @llvm.memset.p0.i64(ptr nonnull %"a'mi", i8 0, i64 %bytes, i1 false)
; VAR: invertentry:
; VAR-NEXT:   %[[COUNT:.+]] = udiv i64 %bytes, 8
; VAR: %[[DST:.+]] = getelementptr inbounds double, ptr %"a'mi", i64 %[[IDX:.+]]
; VAR-NEXT:   %[[DSTL:.+]] = load double, ptr %[[DST]], align 1
; VAR-NEXT:   store double 0.000000e+00, ptr %[[DST]], align 1
; VAR-NEXT:   %[[SRC:.+]] = getelementptr inbounds double, ptr %"in'", i64 %[[IDX]]
; VAR-NEXT:   %[[SRCL:.+]] = load double, ptr %[[SRC]], align 1
; VAR-NEXT:   %[[SUM:.+]] = fadd fast double %[[SRCL]], %[[DSTL]]
; VAR-NEXT:   store double %[[SUM]], ptr %[[SRC]], align 1
; VAR: icmp eq i64 %[[COUNT]],

; MIXED: define internal { ptr, ptr } @augmented_copymixed(
; MIXED-NEXT: entry:
; MIXED:   %"a'mi" = call noalias nonnull dereferenceable(160) dereferenceable_or_null(160) ptr @malloc(i64 160)
; MIXED:   call void @llvm.memset.p0.i64(ptr nonnull dereferenceable(160) dereferenceable_or_null(160) %"a'mi", i8 0, i64 160, i1 false)
; MIXED:   %a = call noalias nonnull dereferenceable(160) dereferenceable_or_null(160) ptr @malloc(i64 160)
; MIXED:   call void @llvm.memcpy.p0.p0.i64(ptr align 1 %{{.+}}, ptr align 1 %{{.+}}, i64 8, i1 false)
; MIXED:   call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %in, i64 160, i1 false)

; MIXED: define internal void @diffecopymixed({{.*}}, { ptr, ptr } %tapeArg)
; MIXED-NOT: @malloc
; MIXED: call void @free(ptr nonnull %"a'mi")
