; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; The cache of a loop whose trip count is an argument comes out of a buffer the
; caller supplies as the last argument of the derivative, here after
; enzyme_tapebuffer. Its size is computed in the entry block, and by a function
; of its own, which __enzyme_tapesize calls.

define double @prod(ptr noalias readonly %x, i64 %n) {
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
  ret double %r
}

define void @dprod(ptr %x, ptr %dx, i64 %n, ptr %buf) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_tapebuffer", ptr %buf)
  ret void
}

define i64 @size(ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call i64 (...) @__enzyme_tapesize(ptr @prod, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret i64 %r
}

declare double @__enzyme_autodiff(...)
declare i64 @__enzyme_tapesize(...)

; CHECK: define void @dprod(ptr %x, ptr %dx, i64 %n, ptr %buf)
; CHECK-NEXT: entry:
; CHECK-NEXT:   call void @diffeprod(ptr %x, ptr %dx, i64 %n, double 1.000000e+00, ptr %buf)

; CHECK: define i64 @size(ptr %x, ptr %dx, i64 %n)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SIZE:.+]] = call i64 @diffeprod.tapesize(ptr %x, ptr %dx, i64 %n, double 1.000000e+00)
; CHECK-NEXT:   ret i64 %[[SIZE]]

; CHECK: define internal void @diffeprod(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", i64 %n, double %differeturn, ptr nonnull align 16 %tapebuffer) #[[ATTR:[0-9]+]]
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[BTC:.+]] = add i64 %n, -1
; CHECK-NEXT:   %[[TRIPS:.+]] = add i64 %[[BTC]], 1
; CHECK-NEXT:   %[[BYTES:.+]] = mul i64 %[[TRIPS]], 8
; CHECK-NEXT:   %[[PAD:.+]] = add i64 %[[BYTES]], 15
; CHECK-NEXT:   %[[ALIGNED:.+]] = and i64 %[[PAD]], -16
; CHECK-NEXT:   %tapesize = add i64 0, %[[ALIGNED]]
; CHECK-NEXT:   %s_malloccache = getelementptr inbounds i8, ptr %tapebuffer, i64 0
; CHECK-NOT: @malloc
; CHECK-NOT: @free
; CHECK-NOT: @__enzyme_tape_alloc(i64 %
; CHECK: store ptr %s_malloccache, ptr %s_cache

; CHECK: define internal i64 @diffeprod.tapesize(ptr noalias readnone %x, ptr readnone %"x'", i64 %n, double %differeturn) #[[SATTR:[0-9]+]]
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[SBTC:.+]] = add i64 %n, -1
; CHECK-NEXT:   %[[STRIPS:.+]] = add i64 %[[SBTC]], 1
; CHECK-NEXT:   %[[SBYTES:.+]] = mul i64 %[[STRIPS]], 8
; CHECK-NEXT:   %[[SPAD:.+]] = add i64 %[[SBYTES]], 15
; CHECK-NEXT:   %[[SALIGNED:.+]] = and i64 %[[SPAD]], -16
; CHECK-NEXT:   %tapesize = add i64 0, %[[SALIGNED]]
; CHECK-NEXT:   ret i64 %tapesize

; CHECK: attributes #[[ATTR]] = { {{.*}}"enzyme_tapebuffer" "enzyme_tapesize"="diffeprod.tapesize"
; CHECK: attributes #[[SATTR]] = { {{.*}}"enzyme_tapesize_fn"
