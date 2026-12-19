; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @blk_ stands for a Fortran COMMON block with two members: bytes [0,16)
; and [16,32). The accesses are at non-constant offsets, so only flang's
; TBAA tag "global data/blk_/bytes_A_to_B" bounds them to one member.
; @tick writes the first member after it is loaded, so that load is cached.
; Nothing reachable writes the second member, so its load is recomputed.

@blk_ = global [32 x i8] zeroinitializer

define void @tick(i64 %j) {
entry:
  %k = and i64 %j, 1
  %off = shl i64 %k, 3
  %p = getelementptr inbounds i8, ptr @blk_, i64 %off
  %v = load double, ptr %p, !tbaa !5
  %v1 = fadd double %v, 1.000000e+00
  store double %v1, ptr %p, !tbaa !5
  ret void
}

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %k = and i64 %i, 1
  %off = shl i64 %k, 3
  %pa = getelementptr inbounds i8, ptr @blk_, i64 %off
  %a = load double, ptr %pa, !tbaa !5
  %offb = add i64 %off, 16
  %pb = getelementptr inbounds i8, ptr @blk_, i64 %offb
  %b = load double, ptr %pb, !tbaa !7
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %m = fmul double %xv, %a
  %m2 = fmul double %m, %b
  call void @tick(i64 %i)
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %m2, ptr %yp
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

!0 = !{!"Flang function root _QPf"}
!1 = !{!"any access", !0, i64 0}
!2 = !{!"any data access", !1, i64 0}
!3 = !{!"global data", !2, i64 0}
!4 = !{!"global data/blk_/bytes_0_to_15", !3, i64 0}
!5 = !{!4, !4, i64 0}
!6 = !{!"global data/blk_/bytes_16_to_31", !3, i64 0}
!7 = !{!6, !6, i64 0}

; Only the values of the first member (%a) and of %xv are cached; the second
; member is reloaded.
; CHECK: define internal void @diffef(
; CHECK-COUNT-2: !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: invertloop:
; CHECK: %b_unwrap = load double, ptr %pb_unwrap
