; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-global-activity -passes="enzyme" -S | FileCheck %s; fi

; @sub is differentiated in split mode, so its reverse pass first emits
; placeholders for the values it reads back from the tape and then replaces
; each one by unwrapping the cache load right before it. Two placeholders of
; one reverse block need the trip count of the dynamic loop %head. The lookup
; of the earlier one must not reuse the loop-limit load emitted for the later
; one, which does not dominate it ("Instruction does not dominate all uses").

@g = global [100 x double] zeroinitializer, !enzyme_shadow !0
@dg = global [100 x double] zeroinitializer

declare void @__enzyme_autodiff(...)

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)

define void @dsquare(ptr %n, ptr %m, ptr %v) {
entry:
  call void (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %v)
  ret void
}

define void @outer(ptr %n, ptr %m, ptr %v) {
entry:
  call fastcc void @sub(i1 false, ptr %n, ptr %m, ptr %v)
  call void @llvm.memcpy.p0.p0.i64(ptr %n, ptr %m, i64 4, i1 false)
  store i32 0, ptr %n, align 4
  ret void
}

define internal fastcc void @sub(i1 %c, ptr %n, ptr %m, ptr %v) {
entry:
  br i1 %c, label %exit, label %head

head:
  %nv = load i32, ptr %n, align 4
  %n64 = sext i32 %nv to i64
  %mv = load i32, ptr %m, align 4
  %m64 = sext i32 %mv to i64
  %gp = getelementptr [8 x i8], ptr getelementptr (i8, ptr @g, i64 -24), i64 %m64
  store double 0.000000e+00, ptr %gp, align 8
  %gp2 = getelementptr [8 x i8], ptr getelementptr (i8, ptr @g, i64 -16), i64 %n64
  store double 0.000000e+00, ptr %gp2, align 8
  br i1 %c, label %head, label %outer.ph

exit:
  ret void

outer.ph:
  %oiv = phi i64 [ %oiv.next, %outer.latch ], [ %m64, %head ]
  br label %inner

inner:
  %iv = phi i64 [ %n64, %outer.ph ], [ 0, %inner ]
  %cnt = phi i64 [ %n64, %outer.ph ], [ %cnt.next, %inner ]
  %ip = getelementptr [8 x i8], ptr getelementptr (i8, ptr @g, i64 -8), i64 %iv
  store double 0.000000e+00, ptr %ip, align 8
  %cnt.next = add i64 %cnt, -1
  %inner.cond = icmp sgt i64 %cnt, 0
  br i1 %inner.cond, label %inner, label %outer.latch

outer.latch:
  %oiv.next = add i64 %oiv, -1
  %outer.cond = icmp sgt i64 %oiv, 0
  br i1 %outer.cond, label %outer.ph, label %exit
}

!0 = !{ptr @dg}

; Every tape value read back at the exit of %head is indexed by a loop-limit
; load of the same block that precedes it; the second one in %invertinner
; reuses the first.

; CHECK: define internal fastcc void @diffesub(
; CHECK: invertinner:
; CHECK: %[[L1:.+]] = load i64, ptr %loopLimit_cache, align 8, !invariant.group
; CHECK-NEXT: %[[G1:.+]] = getelementptr inbounds i32, ptr %{{.+}}, i64 %[[L1]]
; CHECK-NEXT: load i32, ptr %[[G1]]
; CHECK: %[[G2:.+]] = getelementptr inbounds i32, ptr %{{.+}}, i64 %[[L1]]
; CHECK-NEXT: load i32, ptr %[[G2]]
; CHECK: invertouter.latch:
; CHECK: %[[L3:.+]] = load i64, ptr %loopLimit_cache, align 8, !invariant.group
; CHECK-NEXT: %[[G3:.+]] = getelementptr inbounds i32, ptr %{{.+}}, i64 %[[L3]]
; CHECK-NEXT: load i32, ptr %[[G3]]
