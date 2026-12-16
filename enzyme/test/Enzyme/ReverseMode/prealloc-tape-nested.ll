; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preallocated-tape -S | FileCheck %s; fi

; A function that is not inlined takes its cache buffer out of the buffer of
; its caller, which adds the size the callee reports to its own.

define void @prod(ptr noalias readonly %x, ptr noalias writeonly %out, i64 %n) noinline {
entry:
  %cmp = icmp eq i64 %n, 0
  br i1 %cmp, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %s = phi double [ 1.0, %entry ], [ %mul, %loop ]
  %gep = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %gep, align 8
  %mul = fmul double %s, %v
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  %r = phi double [ 1.0, %entry ], [ %mul, %loop ]
  store double %r, ptr %out, align 8
  ret void
}

define void @outer(ptr noalias readonly %x, ptr noalias %out, i64 %n) {
entry:
  %m = add i64 %n, 2
  call void @prod(ptr %x, ptr %out, i64 %m)
  %r = load double, ptr %out, align 8
  %sq = fmul double %r, %r
  store double %sq, ptr %out, align 8
  ret void
}

define void @douter(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n, ptr %buf) {
entry:
  call void (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", i64 %n, metadata !"enzyme_tapebuffer", ptr %buf)
  ret void
}

declare void @__enzyme_autodiff(...)

; CHECK: define internal void @diffeouter(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", ptr noalias captures(none) %out, ptr captures(none) %"out'", i64 %n, ptr nonnull align 16 %tapebuffer) #[[ATTR:[0-9]+]]
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M:.+]] = add i64 %n, 2
; CHECK-NEXT:   %[[SUB:.+]] = call i64 @augmented_prod.tapesize(ptr %x, ptr %"x'", ptr %out, ptr %"out'", i64 %[[M]])
; CHECK:   %subtapebuffer = getelementptr inbounds i8, ptr %tapebuffer, i64 0
; CHECK-NOT: @malloc
; CHECK-NOT: @__enzyme_tape_alloc(i64 %
; CHECK:   %_augmented = call ptr @augmented_prod(ptr %x, ptr %"x'", ptr %out, ptr %"out'", i64 %m, ptr %subtapebuffer)
; CHECK-NOT: @free
; CHECK:   call void @diffeprod(

; CHECK: define internal ptr @augmented_prod(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", ptr noalias writeonly captures(none) %out, ptr captures(none) %"out'", i64 %n, ptr nonnull align 16 %tapebuffer)
; CHECK:   %s_malloccache = getelementptr inbounds i8, ptr %tapebuffer, i64 0

; CHECK: define internal i64 @augmented_prod.tapesize(ptr noalias readnone %x, ptr readnone %"x'", ptr noalias readnone %out, ptr readnone %"out'", i64 %n)

; CHECK: define internal void @diffeprod(
; CHECK-NOT: @free
; CHECK: ret void

; CHECK: define internal i64 @diffeouter.tapesize(ptr noalias readnone %x, ptr readnone %"x'", ptr noalias readnone %out, ptr readnone %"out'", i64 %n)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[M2:.+]] = add i64 %n, 2
; CHECK-NEXT:   %[[SUB2:.+]] = call i64 @augmented_prod.tapesize(ptr %x, ptr %"x'", ptr %out, ptr %"out'", i64 %[[M2]])

; CHECK: attributes #[[ATTR]] = { {{.*}}"enzyme_tapebuffer" "enzyme_tapesize"="diffeouter.tapesize"
