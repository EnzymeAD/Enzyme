; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

declare double @__enzyme_autodiff(...)

; Recursive function whose augmented primal returns a heap-allocated tape
; pointer storing multiple values ({ ptr, double, ptr, double }).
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

; Calling @rec inside a loop in ReverseModeCombined with its return used in a
; nonlinear op calls the recursive @augmented_rec (heap tape pointer). Deferring
; the tape load/free to Builder2 caches only the 8-byte tape pointer per
; iteration instead of the full 32-byte tape struct.
define double @loop_caller(ptr nocapture readonly %arr, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 1.0, %entry ], [ %acc.next, %loop ]
  %p = getelementptr inbounds double, ptr %arr, i64 %i
  %v = load double, ptr %p, align 8
  %r = call double @rec(double %v, i32 2)
  %acc.next = fmul double %acc, %r
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define double @d_rec(double %x, i32 %n) {
  %d = call double (...) @__enzyme_autodiff(ptr @rec, double %x, i32 %n)
  ret double %d
}

define void @d_loop(ptr %arr, ptr %darr, i64 %n) {
  call double (...) @__enzyme_autodiff(ptr @loop_caller, metadata !"enzyme_dup", ptr %arr, ptr %darr, i64 %n)
  ret void
}

; In ReverseModeGradient (@differec.2), the heap tape is passed by caller-owned
; read-only pointer: no full-struct load or stack alloca is emitted, base-case
; paths perform no tape loads, recursive calls receive their child tape pointer
; directly, and each child tape is freed by the caller after the call returns.
; CHECK-LABEL: define internal { double } @differec.2(double %x, i32 %n, double %differeturn, ptr noalias {{(nocapture )?}}nofree readonly {{(captures\(none\) )?}}dereferenceable(32) %tapeArg)
; CHECK-NOT: alloca {
; CHECK-NOT: load {
; CHECK: entry:
; CHECK-NOT: load
; CHECK-NOT: @free(
; CHECK: recurse:
; CHECK-NOT: load {
; CHECK:   %[[TP1:.+]] = load ptr, ptr %tapeArg, align 8
; CHECK-NEXT:   call {{(fast )?}}{ double } @differec.2(double %{{.+}}, i32 %{{.+}}, double %{{.+}}, ptr %[[TP1]])
; CHECK-NEXT:   {{(tail )?}}call void @free(ptr nonnull %[[TP1]])
; CHECK:   %[[TP2:.+]] = load ptr, ptr %{{.+}}, align 8
; CHECK-NEXT:   call {{(fast )?}}{ double } @differec.2(double %{{.+}}, i32 %{{.+}}, double %{{.+}}, ptr %[[TP2]])
; CHECK-NEXT:   {{(tail )?}}call void @free(ptr nonnull %[[TP2]])
; CHECK: invertbase:
; CHECK-NOT: load
; CHECK-NOT: @free(
; CHECK:   br label %invertentry

; In @diffeloop_caller, the loop caches only 8-byte tape pointers (not the
; 32-byte tape struct), passes the pointer directly to @differec.2 in
; invertloop, and frees it after the call returns.
; CHECK-LABEL: define internal void @diffeloop_caller(
; CHECK: entry:
; CHECK:   mul nuw nsw i64 %n, 8
; CHECK:   mul nuw nsw i64 %n, 8
; CHECK:   mul nuw nsw i64 %n, 8
; CHECK-NOT: mul nuw nsw i64 %n, 32
; CHECK: loop:
; CHECK:   %r_augmented = call { ptr, double } @augmented_rec(
; CHECK:   %subcache = extractvalue { ptr, double } %r_augmented, 0
; CHECK-NOT: load {
; CHECK-NOT: call void @free(
; CHECK:   store ptr %subcache, ptr %{{.+}}, align 8
; CHECK: invertloop:
; CHECK:   %[[LPTR:.+]] = load ptr, ptr %{{.+}}, align 8
; CHECK-NOT: load {
; CHECK-NEXT:   call {{(fast )?}}{ double } @differec.2(double %{{.+}}, i32 2, double %{{.+}}, ptr %[[LPTR]])
; CHECK-NEXT:   {{(tail )?}}call void @free(ptr nonnull %[[LPTR]])
