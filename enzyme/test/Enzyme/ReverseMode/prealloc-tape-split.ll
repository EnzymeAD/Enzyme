; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; In split mode the augmented forward pass takes its tape and its caches from
; the buffer, and stores the addresses of the caches in the tape. The reverse
; pass frees neither.

define void @prod(ptr noalias readonly %x, ptr noalias %out, i64 %n) {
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

define void @dprod(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n, ptr %buf) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", i64 %n, metadata !"enzyme_tapebuffer", ptr %buf)
  call void (...) @__enzyme_reverse(ptr @prod, metadata !"enzyme_preallocated_tape", metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", i64 %n, ptr %tape)
  ret void
}

define i64 @size(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n) {
entry:
  %r = call i64 (...) @__enzyme_augmenttapesize(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", i64 %n)
  ret i64 %r
}

declare i64 @__enzyme_augmenttapesize(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; CHECK: define i64 @size(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SIZE:.+]] = call i64 @augmented_prod.tapesize(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %n)
; CHECK-NEXT:   ret i64 %[[SIZE]]

; CHECK: define internal ptr @augmented_prod(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", ptr noalias writeonly captures(none) %out, ptr captures(none) %"out'", i64 %n, ptr nonnull align 16 %tapebuffer) #[[ATTR:[0-9]+]]
; CHECK: %tapemem = getelementptr inbounds i8, ptr %tapebuffer, i64 0
; CHECK-NEXT: %s_malloccache = getelementptr inbounds i8, ptr %tapebuffer, i64 16
; CHECK-NEXT: %v_malloccache = getelementptr inbounds i8, ptr %tapebuffer, i64 %tapesize
; CHECK-NOT: @__enzyme_tape_alloc(i64 %
; CHECK-NOT: @malloc
; CHECK: store ptr %s_malloccache, ptr %{{.+}}, align 8
; CHECK: store ptr %v_malloccache, ptr %{{.+}}, align 8

; CHECK: define internal i64 @augmented_prod.tapesize(ptr noalias readnone %x, ptr readnone %"x'", ptr noalias readnone %out, ptr readnone %"out'", i64 %n)
; CHECK: ret i64 %{{.+}}

; The reverse pass gets the caches through the tape. It takes a buffer as well,
; for values that it recomputes and caches itself; here there are none, so the
; size is zero and the call passes null.
; CHECK: define internal void @diffeprod(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", ptr noalias writeonly captures(none) %out, ptr captures(none) %"out'", i64 %n, ptr noalias captures(none) dereferenceable(16) %tapeArg, ptr %tapebuffer)
; CHECK-NOT: @free
; CHECK: ret void

; CHECK: define internal i64 @diffeprod.tapesize(ptr noalias readnone %x, ptr readnone %"x'", ptr noalias readnone %out, ptr readnone %"out'", i64 %n, ptr noalias readnone dereferenceable(16) %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   ret i64 0

; CHECK: attributes #[[ATTR]] = { {{.*}}"enzyme_tapebuffer" "enzyme_tapesize"="augmented_prod.tapesize"
