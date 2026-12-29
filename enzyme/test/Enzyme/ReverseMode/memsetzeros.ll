; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; A memset is an inactive instruction, yet its reverse pass zeroes the shadow
; of an active destination. A loop with an unknown trip count which contains
; one must therefore run all of its iterations in the reverse pass, not only
; the first, as it does for a store of a constant (storezeros.ll).

declare i1 @cmp()

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)

define void @f(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %y) {
entry:
  br label %loop

loop:
  %i = phi i64 [ %i.next, %loop ], [ 0, %entry ]
  %i.next = add nuw nsw i64 %i, 1
  %p = getelementptr inbounds double, ptr %y, i64 %i
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 8, i1 false)
  %done = call i1 @cmp() "enzyme_inactive"
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK: %loopLimit_cache = alloca i64

; CHECK: {{^}}exit:
; CHECK-NEXT: %[[LIMIT:.+]] = phi i64 [ %iv, %loop ]
; CHECK-NEXT: store i64 %[[LIMIT]], ptr %loopLimit_cache

; CHECK: {{^}}invertloop:
; CHECK: call void @llvm.memset.p0.i64(ptr %"p'ipg_unwrap", i8 0, i64 8, i1 false)

; CHECK: {{^}}invertexit:
; CHECK-NEXT: %[[REVLIMIT:.+]] = load i64, ptr %loopLimit_cache
; CHECK-NEXT: br label %mergeinvertloop_exit

; CHECK: {{^}}mergeinvertloop_exit:
; CHECK-NEXT: store i64 %[[REVLIMIT]], ptr %"iv'ac"
