; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-global-activity=1 -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; LLVM 15 and 16 pick other values to cache here (%lo and %hi rather than %n),
; which avoids the layout question this test is about. The layout below was
; checked on LLVM 24.
;
; In split mode the augmented forward pass and the reverse pass must lay out
; the cache of %v the same way. The inner trip count %n comes from loads of
; @bounds that may be overwritten after the call, so the reverse pass cannot
; recompute it before the outer loop and allocates the cache per outer
; iteration. The forward pass used to reuse %lo and %hi, which dominate the
; outer preheader there, and allocate a single flat cache instead; the reverse
; pass then read its first element as a pointer.

@bounds = global [2 x i32] zeroinitializer
@g = global [64 x double] zeroinitializer

define void @f() {
entry:
  %lo = load i32, ptr @bounds, align 4
  %hi = load i32, ptr getelementptr inbounds (i8, ptr @bounds, i64 4), align 4
  br label %outer

outer:
  %j = phi i64 [ 0, %entry ], [ %j.next, %outer.latch ]
  %lo64 = sext i32 %lo to i64
  %hi64 = sext i32 %hi to i64
  %n = sub nsw i64 %hi64, %lo64
  %nonempty = icmp sgt i64 %n, -1
  br i1 %nonempty, label %inner, label %outer.latch

inner:
  %b = phi i64 [ 0, %outer ], [ %b.next, %inner ]
  %b.next = add nuw nsw i64 %b, 1
  %j8 = mul nsw i64 %j, 8
  %idx = add nsw i64 %j8, %b
  %p = getelementptr inbounds double, ptr @g, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %done = icmp eq i64 %b, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %j.next = add nuw nsw i64 %j, 1
  %more = icmp ult i64 %j.next, 2
  br i1 %more, label %outer, label %exit

exit:
  ret void
}

declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define void @caller() {
  %tape = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @f)
  call void (ptr, ...) @__enzyme_reverse(ptr @f, ptr %tape)
  ret void
}

; The forward pass allocates the cache of %v once per outer iteration ...
; CHECK: define internal ptr @augmented_f()
; CHECK: %v_malloccache = {{.*}}call {{.*}}ptr @malloc(i64 16)
; CHECK: inner.preheader:
; CHECK-NEXT:   %[[n1:.+]] = add nsw i64 %n, 1
; CHECK-NEXT:   %[[slot:.+]] = getelementptr inbounds [8 x i8], ptr %v_malloccache, i64 %iv
; CHECK-NEXT:   %mallocsize = mul nuw nsw i64 %[[n1]], 8
; CHECK-NEXT:   %[[inner:.+]] = {{.*}}call {{.*}}ptr @malloc(i64 %mallocsize)
; CHECK-NEXT:   store ptr %[[inner]], ptr %[[slot]]
; CHECK: inner:
; CHECK:   %[[s1:.+]] = getelementptr inbounds [8 x i8], ptr %v_malloccache, i64 %iv
; CHECK-NEXT:   %[[p1:.+]] = load ptr, ptr %[[s1]]
; CHECK-NEXT:   %[[e1:.+]] = getelementptr inbounds [8 x i8], ptr %[[p1]], i64 %iv1
; CHECK-NEXT:   store double %v, ptr %[[e1]]

; ... and the reverse pass reads it the same way.
; CHECK: define internal void @diffef(ptr %tapeArg)
; CHECK: invertinner:
; CHECK: %[[s2:.+]] = getelementptr inbounds [8 x i8], ptr %{{.+}}, i64 %"iv'ac.0"
; CHECK-NEXT: %[[p2:.+]] = load ptr, ptr %[[s2]]
; CHECK-NEXT: %[[e2:.+]] = getelementptr inbounds [8 x i8], ptr %[[p2]], i64 %"iv1'ac.0"
; CHECK-NEXT: %{{.+}} = load double, ptr %[[e2]]
