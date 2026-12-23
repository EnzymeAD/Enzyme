; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - ; fi

; With opaque pointers, a single-pointer anonymous tape has the same `ptr` type
; as the pointer to the tape allocation. ForwardModeSplit must still load the
; tape pointer from the allocation (and must not load an extra level when the
; tape is returned directly via a fixed-size `enzyme_allocated` buffer).

declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare double @__enzyme_fwdsplit(ptr, ...)
declare void @abort()

define double @sumsquare(ptr nocapture readonly %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %add, %loop ]
  %p = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  %add = fadd double %acc, %sq
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %add
}

define double @sumsquare_alloc(ptr nocapture readonly %x, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %add, %loop ]
  %p = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  %add = fadd double %acc, %sq
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %add
}

; CHECK-LABEL: define internal double @fwddiffesumsquare(
; CHECK: %truetape = load ptr, ptr %tapeArg

; CHECK-LABEL: define internal double @fwddiffesumsquare_alloc(
; CHECK-NOT: %truetape = load
; CHECK: ret double

define i32 @main() {
entry:
  %x = alloca [2 x double], align 8
  %dx = alloca [2 x double], align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  store double 3.000000e+00, ptr %x, align 8
  store double 4.000000e+00, ptr %x1, align 8
  store double 1.000000e+00, ptr %dx, align 8
  store double 1.000000e+00, ptr %dx1, align 8

  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @sumsquare, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2)
  %tape = extractvalue { ptr, double } %aug, 0
  store double 1.000000e+02, ptr %x, align 8
  store double 1.000000e+02, ptr %x1, align 8
  %d1 = call double (ptr, ...) @__enzyme_fwdsplit(ptr @sumsquare, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2, ptr %tape)
  %ok1 = fcmp oeq double %d1, 1.400000e+01
  br i1 %ok1, label %check2, label %fail

check2:
  store double 3.000000e+00, ptr %x, align 8
  store double 4.000000e+00, ptr %x1, align 8
  %buf = alloca ptr, align 8
  %p2 = call { double } (ptr, ...) @__enzyme_augmentfwd(ptr @sumsquare_alloc, metadata !"enzyme_allocated", i64 8, metadata !"enzyme_tape", ptr %buf, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2)
  store double 1.000000e+02, ptr %x, align 8
  store double 1.000000e+02, ptr %x1, align 8
  %d2 = call double (ptr, ...) @__enzyme_fwdsplit(ptr @sumsquare_alloc, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 8, metadata !"enzyme_tape", ptr %buf, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2)
  %ok2 = fcmp oeq double %d2, 1.400000e+01
  br i1 %ok2, label %done, label %fail

fail:
  call void @abort()
  unreachable

done:
  ret i32 0
}
