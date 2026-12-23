; RUN: if [ %llvmver -ge 22 ]; then %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The lifetime markers of an alloca that becomes a malloc do not capture it,
; so a call that does not receive the array cannot write it.

declare void @log_progress() "enzyme_inactive"

define void @touch(ptr captures(none) %a) noinline {
entry:
  %v = load double, ptr %a, align 8
  %w = fadd double %v, 1.000000e+00
  store double %w, ptr %a, align 8
  ret void
}

define void @square_sum(ptr captures(none) %x, ptr captures(none) %out) noinline {
entry:
  %arr = alloca [16 x double], align 8
  call void @llvm.lifetime.start.p0(ptr %arr)
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %i.next, %fill ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8
  %ap = getelementptr inbounds double, ptr %arr, i64 %i
  store double %xv, ptr %ap, align 8
  %i.next = add nuw nsw i64 %i, 1
  %fill.done = icmp eq i64 %i.next, 16
  br i1 %fill.done, label %mid, label %fill

mid:
  call void @touch(ptr %arr)
  br label %sum

sum:
  %j = phi i64 [ 0, %mid ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %mid ], [ %acc.next, %sum ]
  %bp = getelementptr inbounds double, ptr %arr, i64 %j
  %bv = load double, ptr %bp, align 8
  %sq = fmul double %bv, %bv
  %acc.next = fadd double %acc, %sq
  %j.next = add nuw nsw i64 %j, 1
  %sum.done = icmp eq i64 %j.next, 16
  br i1 %sum.done, label %exit, label %sum

exit:
  call void @log_progress()
  call void @llvm.lifetime.end.p0(ptr %arr)
  store double %acc.next, ptr %out, align 8
  ret void
}

declare ptr @__enzyme_augmentfwd(...)

define ptr @test(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @square_sum, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret ptr %tape
}

declare void @llvm.lifetime.start.p0(ptr captures(none))
declare void @llvm.lifetime.end.p0(ptr captures(none))

; CHECK: define internal ptr @augmented_square_sum(
; CHECK-NOT: _malloccache
; CHECK: call void @log_progress()
