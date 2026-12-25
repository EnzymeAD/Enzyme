; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme-max-tape-fields=4 -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-max-tape-fields=4 -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-max-tape-fields=4 -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; Verify that enzyme_nofree propagates to non-inlined callees in split reverse
; mode across:
;   1. a regular split callee with a loop cache (@square),
;   2. a recursive callee whose heap tape is loaded via deferredTapeType (@rec),
;   3. a large-tape callee whose heap tape is passed by ref (@big),
; while a readnone callee running in ReverseModeCombined (@iter_sq) still frees
; its own temporary loop cache.

@fmt2 = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00"
@fmt4 = private unnamed_addr constant [21 x i8] c"%.2f %.2f %.2f %.2f\0A\00"

declare i32 @printf(ptr, ...)
declare void @__enzyme_augmentfwd(...)
declare double @__enzyme_augmentfwd_f64(...)
declare void @__enzyme_reverse(...)
declare double @__enzyme_reverse_f64(...)
declare <8 x double> @llvm.sin.v8f64(<8 x double>)

; 1. Non-inlined callee with a loop cache (by-value tape).
define void @square(ptr %w, i32 %n) noinline {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %idx = zext i32 %i to i64
  %p = getelementptr inbounds double, ptr %w, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %inc = add nuw nsw i32 %i, 1
  %cmp = icmp eq i32 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret void
}

define void @f_square(ptr %w, i32 %n) {
entry:
  call void @square(ptr %w, i32 %n)
  ret void
}

; 2. Recursive callee whose heap tape has <= 4 scalar fields (deferredTapeType).
define double @rec(double %x, i32 %n) noinline {
entry:
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %recurse, label %base

recurse:
  %sq = fmul double %x, %x
  %n1 = sub i32 %n, 1
  %r1 = call double @rec(double %sq, i32 %n1)
  %r2 = call double @rec(double %r1, i32 %n1)
  %out = fmul double %r1, %r2
  ret double %out

base:
  %b = fmul double %x, %x
  ret double %b
}

define double @f_rec(double %x, i32 %n) {
entry:
  %r = call double @rec(double %x, i32 %n)
  ret double %r
}

; 3. Large-tape callee (> 4 scalar fields -> tapeByRef).
define void @big(ptr %x) noinline {
entry:
  %v = load <8 x double>, ptr %x, align 8
  %s = call <8 x double> @llvm.sin.v8f64(<8 x double> %v)
  store <8 x double> %s, ptr %x, align 8
  ret void
}

define void @f_big(ptr %x) {
entry:
  call void @big(ptr %x)
  ret void
}

; 4. Readnone callee with a loop (runs in ReverseModeCombined inside reverse).
define double @iter_sq(double %x, i32 %n) noinline readnone {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %v = phi double [ %x, %entry ], [ %sq, %loop ]
  %sq = fmul double %v, %v
  %inc = add nuw nsw i32 %i, 1
  %cmp = icmp eq i32 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %sq
}

define void @f_readnone(ptr %w, i32 %n) {
entry:
  %v = load double, ptr %w, align 8
  %r = call double @iter_sq(double %v, i32 %n)
  store double %r, ptr %w, align 8
  ret void
}

define i32 @main() {
entry:
  ; 1. @f_square: one tape, two reverses (nofree then free)
  %w = alloca [4 x double], align 8
  %dw = alloca [4 x double], align 8
  %t1 = alloca ptr, align 8
  %w0 = getelementptr inbounds [4 x double], ptr %w, i64 0, i64 0
  %w1 = getelementptr inbounds [4 x double], ptr %w, i64 0, i64 1
  %w2 = getelementptr inbounds [4 x double], ptr %w, i64 0, i64 2
  %w3 = getelementptr inbounds [4 x double], ptr %w, i64 0, i64 3
  store double 1.0, ptr %w0, align 8
  store double 2.0, ptr %w1, align 8
  store double 3.0, ptr %w2, align 8
  store double 4.0, ptr %w3, align 8
  %dw0 = getelementptr inbounds [4 x double], ptr %dw, i64 0, i64 0
  %dw1 = getelementptr inbounds [4 x double], ptr %dw, i64 0, i64 1
  %dw2 = getelementptr inbounds [4 x double], ptr %dw, i64 0, i64 2
  %dw3 = getelementptr inbounds [4 x double], ptr %dw, i64 0, i64 3
  call void (...) @__enzyme_augmentfwd(ptr @f_square, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 4, metadata !"enzyme_tape", ptr %t1)
  store double 1.0, ptr %dw0, align 8
  store double 1.0, ptr %dw1, align 8
  store double 1.0, ptr %dw2, align 8
  store double 1.0, ptr %dw3, align 8
  call void (...) @__enzyme_reverse(ptr @f_square, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 4, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %t1)
  %s10 = load double, ptr %dw0, align 8
  %s11 = load double, ptr %dw1, align 8
  %s12 = load double, ptr %dw2, align 8
  %s13 = load double, ptr %dw3, align 8
  call i32 (ptr, ...) @printf(ptr @fmt4, double %s10, double %s11, double %s12, double %s13)
  store double 1.0, ptr %dw0, align 8
  store double 1.0, ptr %dw1, align 8
  store double 1.0, ptr %dw2, align 8
  store double 1.0, ptr %dw3, align 8
  call void (...) @__enzyme_reverse(ptr @f_square, metadata !"enzyme_dup", ptr %w, ptr %dw, i32 4, metadata !"enzyme_tape", ptr %t1)
  %s20 = load double, ptr %dw0, align 8
  %s21 = load double, ptr %dw1, align 8
  %s22 = load double, ptr %dw2, align 8
  %s23 = load double, ptr %dw3, align 8
  call i32 (ptr, ...) @printf(ptr @fmt4, double %s20, double %s21, double %s22, double %s23)

  ; 2. @f_rec: one tape, two reverses (nofree then free)
  %t2 = alloca ptr, align 8
  %pr = call double (...) @__enzyme_augmentfwd_f64(ptr @f_rec, double 2.0, metadata !"enzyme_const", i32 1, metadata !"enzyme_tape", ptr %t2)
  %dr1 = call double (...) @__enzyme_reverse_f64(ptr @f_rec, double 2.0, metadata !"enzyme_const", i32 1, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %t2)
  %dr2 = call double (...) @__enzyme_reverse_f64(ptr @f_rec, double 2.0, metadata !"enzyme_const", i32 1, metadata !"enzyme_tape", ptr %t2)
  call i32 (ptr, ...) @printf(ptr @fmt2, double %dr1, double %dr2)

  ; 3. @f_big: one tape, two reverses (nofree then free)
  %bx = alloca <8 x double>, align 64
  %bdx = alloca <8 x double>, align 64
  %t3 = alloca ptr, align 8
  store <8 x double> <double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0, double 0.0>, ptr %bx, align 64
  call void (...) @__enzyme_augmentfwd(ptr @f_big, metadata !"enzyme_dup", ptr %bx, ptr %bdx, metadata !"enzyme_tape", ptr %t3)
  store <8 x double> <double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0>, ptr %bdx, align 64
  call void (...) @__enzyme_reverse(ptr @f_big, metadata !"enzyme_dup", ptr %bx, ptr %bdx, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %t3)
  %b1 = load double, ptr %bdx, align 8
  store <8 x double> <double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0>, ptr %bdx, align 64
  call void (...) @__enzyme_reverse(ptr @f_big, metadata !"enzyme_dup", ptr %bx, ptr %bdx, metadata !"enzyme_tape", ptr %t3)
  %b2 = load double, ptr %bdx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %b1, double %b2)

  ; 4. @f_readnone: one tape, two reverses (nofree then free)
  %rw = alloca double, align 8
  %rdw = alloca double, align 8
  %t4 = alloca ptr, align 8
  store double 2.0, ptr %rw, align 8
  call void (...) @__enzyme_augmentfwd(ptr @f_readnone, metadata !"enzyme_dup", ptr %rw, ptr %rdw, i32 2, metadata !"enzyme_tape", ptr %t4)
  store double 1.0, ptr %rdw, align 8
  call void (...) @__enzyme_reverse(ptr @f_readnone, metadata !"enzyme_dup", ptr %rw, ptr %rdw, i32 2, metadata !"enzyme_nofree", metadata !"enzyme_tape", ptr %t4)
  %rn1 = load double, ptr %rdw, align 8
  store double 1.0, ptr %rdw, align 8
  call void (...) @__enzyme_reverse(ptr @f_readnone, metadata !"enzyme_dup", ptr %rw, ptr %rdw, i32 2, metadata !"enzyme_tape", ptr %t4)
  %rn2 = load double, ptr %rdw, align 8
  call i32 (ptr, ...) @printf(ptr @fmt2, double %rn1, double %rn2)

  ret i32 0
}

; EXEC: 2.00 4.00 6.00 8.00
; EXEC-NEXT: 2.00 4.00 6.00 8.00
; EXEC-NEXT: 24576.00 24576.00
; EXEC-NEXT: 1.00 1.00
; EXEC-NEXT: 32.00 32.00

; CHECK-LABEL: define i32 @main()
; CHECK:   call void @[[SQ_NF:diffef_square[^(\s]*]](
; CHECK:   call void @[[SQ_FREE:diffef_square[^(\s]*]](
; CHECK:   call { double } @[[REC_NF:diffef_rec[^(\s]*]](
; CHECK:   call { double } @[[REC_FREE:diffef_rec[^(\s]*]](
; CHECK:   call void @[[BIG_NF:diffef_big[^(\s]*]](
; CHECK:   call void @[[BIG_FREE:diffef_big[^(\s]*]](
; CHECK:   call void @[[RN_NF:diffef_readnone[^(\s]*]](
; CHECK:   call void @[[RN_FREE:diffef_readnone[^(\s]*]](

; CHECK: define internal void @[[SQ_NF]](
; CHECK-NOT: @free(
; CHECK:   call void @[[CALLEE_SQ_NF:diffesquare[^(\s]*]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[CALLEE_SQ_NF]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[SQ_FREE]](
; CHECK:   call void @free(
; CHECK:   call void @[[CALLEE_SQ_FREE:diffesquare[^(\s]*]](
; CHECK: {{^}$}}

; CHECK: define internal void @[[CALLEE_SQ_FREE]](
; CHECK:   call void @free(
; CHECK: {{^}$}}

; CHECK: define internal { double } @[[REC_NF]](
; CHECK-NOT: @free(
; CHECK:   %[[RLD:.+]] = load { ptr, double, ptr, double }, ptr
; CHECK-NOT: @free(
; CHECK:   call { double } @[[CALLEE_REC_NF:differec[^(\s]*]]({{.*}}, { ptr, double, ptr, double } %[[RLD]])
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal { double } @[[CALLEE_REC_NF]](
; CHECK-NOT: @free(
; CHECK:   call { double } @[[CALLEE_REC_NF]](
; CHECK-NOT: @free(
; CHECK:   call { double } @[[CALLEE_REC_NF]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal { double } @[[REC_FREE]](
; CHECK:   call void @free(
; CHECK:   call void @free(
; CHECK:   call { double } @[[CALLEE_REC_FREE:differec[^(\s]*]](
; CHECK: {{^}$}}

; CHECK: define internal { double } @[[CALLEE_REC_FREE]](
; CHECK:   call void @free(
; CHECK:   call { double } @[[CALLEE_REC_FREE]](
; CHECK:   call void @free(
; CHECK:   call { double } @[[CALLEE_REC_FREE]](
; CHECK: {{^}$}}

; CHECK: define internal void @[[BIG_NF]](
; CHECK-NOT: @free(
; CHECK:   call void @[[CALLEE_BIG_NF:diffebig[^(\s]*]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[CALLEE_BIG_NF]]({{.*}}nofree{{.*}}readonly{{.*}}%tapeArg)
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[BIG_FREE]](
; CHECK:   call void @free(
; CHECK:   call void @[[CALLEE_BIG_FREE:diffebig[^(\s]*]](
; CHECK: {{^}$}}

; CHECK: define internal void @[[CALLEE_BIG_FREE]](
; CHECK:   call void @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[RN_NF]](
; CHECK-NOT: @free(
; CHECK:   call { double } @[[ITER_SQ:diffeiter_sq[^(\s]*]](
; CHECK-NOT: @free(
; CHECK: {{^}$}}

; CHECK: define internal { double } @[[ITER_SQ]](
; CHECK:   call {{.*}}ptr @malloc(
; CHECK:   call void @free(
; CHECK: {{^}$}}

; CHECK: define internal void @[[RN_FREE]](
; CHECK:   call void @free(
; CHECK:   call { double } @[[ITER_SQ]](
; CHECK: {{^}$}}
