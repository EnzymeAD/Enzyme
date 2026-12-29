; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=EVAL

; An outer dynamic loop that contains a dynamic subloop cannot assume size one
; even when all instructions in the loop nest are inactive: nested caches
; allocated per outer iteration are freed in the reverse pass of the inner
; preheader indexed by the outer loop's reverse counter. Initializing the outer
; reverse counter to 0 instead of its dynamic loop limit frees an uninitialized
; slot (if iteration 0 skipped the inner loop) and leaks all later iterations.

; EVAL: ok

@fmt = private unnamed_addr constant [4 x i8] c"ok\0A\00", align 1

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define i1 @cond_outer(i64 %iv1) noinline readonly {
entry:
  %c = icmp ne i64 %iv1, 0
  ret i1 %c
}

define i1 @cond_inner_exit(i64 %iv1, i64 %iv2) noinline readonly {
entry:
  %c1 = icmp eq i64 %iv1, 1
  %c2 = icmp eq i64 %iv2, 0
  %c = and i1 %c1, %c2
  ret i1 %c
}

define void @nested_inactive(ptr nocapture readonly %arr) {
entry:
  br label %outer

outer:
  %iv1 = phi i64 [ 0, %entry ], [ %iv1.next, %outer.latch ]
  %iv1.next = add nuw nsw i64 %iv1, 1
  %c1 = call i1 @cond_outer(i64 %iv1) "enzyme_inactive"
  br i1 %c1, label %inner.preheader, label %outer.latch

inner.preheader:
  br label %inner

inner:
  %iv2 = phi i64 [ 0, %inner.preheader ], [ %iv2.next, %inner.body ]
  %iv2.next = add nuw nsw i64 %iv2, 1
  %exit_both = call i1 @cond_inner_exit(i64 %iv1, i64 %iv2) "enzyme_inactive"
  br i1 %exit_both, label %common.ret, label %inner.body

inner.body:
  %p = getelementptr inbounds i64, ptr %arr, i64 %iv2
  %v = load i64, ptr %p, align 8
  %c2 = icmp eq i64 %v, 0
  br i1 %c2, label %inner, label %outer.latch

outer.latch:
  br label %outer

common.ret:
  ret void
}

define i32 @main() {
entry:
  %arr = alloca [4 x i64], align 8
  store i64 1, ptr %arr, align 8
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @nested_inactive, metadata !"enzyme_const", ptr %arr)
  call void (...) @__enzyme_reverse(ptr @nested_inactive, metadata !"enzyme_const", ptr %arr, ptr %tape)
  call i32 (ptr, ...) @printf(ptr @fmt)
  ret i32 0
}

; CHECK: define internal void @diffenested_inactive(
; CHECK: entry:
; CHECK:   %loopLimit_cache = alloca i64, align 8
; CHECK: invertcommon.ret:
; CHECK-NEXT:   %[[LIM:.+]] = load i64, ptr %loopLimit_cache, align 8
; CHECK-NEXT:   br label %mergeinvertinner_common.ret
; CHECK: mergeinvertinner_common.ret:
; CHECK-NEXT:   store i64 %[[LIM]], ptr %"iv'ac"
; CHECK-NEXT:   store i64 0, ptr %"iv1'ac"
; CHECK-NEXT:   br label %invertinner
