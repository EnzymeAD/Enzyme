; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-defer-vectorization" -S | FileCheck %s --check-prefix=HOLD; fi
; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-defer-vectorization,enzyme-release-vectorization" -S | FileCheck %s --check-prefix=RELEASE; fi

; A full LTO pre-link that defers differentiation keeps its loops scalar, and
; the post-link restores the functions and loops exactly as they were.

define void @plain(ptr %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  %v = load double, ptr %p
  %m = fmul double %v, %v
  store double %m, ptr %p
  %i.next = add nuw i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit, !llvm.loop !0

exit:
  ret void
}

; Neither the user's noimplicitfloat nor their unroll request change.
define void @user_hints(ptr %a, i64 %n) noimplicitfloat {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  store double 0.0, ptr %p
  %i.next = add nuw i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit, !llvm.loop !2

exit:
  ret void
}

; A loop without a loop ID gets none back.
define void @no_loop_id(ptr %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %p = getelementptr inbounds double, ptr %a, i64 %i
  store double 1.0, ptr %p
  %i.next = add nuw i64 %i, 1
  %c = icmp ult i64 %i.next, %n
  br i1 %c, label %loop, label %exit

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.mustprogress"}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.unroll.count", i32 4}

; HOLD: define void @plain(ptr %a, i64 %n) #[[#HELD:]]
; HOLD: br i1 %c, label %loop, label %exit, !llvm.loop ![[#PLAIN:]]
; HOLD: define void @user_hints(ptr %a, i64 %n) #[[#USER:]]
; HOLD: br i1 %c, label %loop, label %exit, !llvm.loop ![[#USERLOOP:]]
; HOLD: define void @no_loop_id(ptr %a, i64 %n) #[[#HELD]]
; HOLD: br i1 %c, label %loop, label %exit, !llvm.loop ![[#NOID:]]
; HOLD-DAG: attributes #[[#HELD]] = { noimplicitfloat "enzyme-deferred-vectorization" }
; HOLD-DAG: attributes #[[#USER]] = { noimplicitfloat }
; HOLD-DAG: ![[#PLAIN]] = distinct !{![[#PLAIN]], ![[#MUSTPROGRESS:]], ![[#DISABLE:]], ![[#MARKER:]]}
; HOLD-DAG: ![[#MUSTPROGRESS]] = !{!"llvm.loop.mustprogress"}
; HOLD-DAG: ![[#DISABLE]] = !{!"llvm.loop.unroll.disable"}
; HOLD-DAG: ![[#MARKER]] = !{!"enzyme.deferred.unroll"}
; HOLD-DAG: ![[#USERLOOP]] = distinct !{![[#USERLOOP]], ![[#COUNT:]]}
; HOLD-DAG: ![[#COUNT]] = !{!"llvm.loop.unroll.count", i32 4}
; HOLD-DAG: ![[#NOID]] = distinct !{![[#NOID]], ![[#DISABLE]], ![[#MARKER]]}

; RELEASE: define void @plain(ptr %a, i64 %n) {
; RELEASE: br i1 %c, label %loop, label %exit, !llvm.loop ![[#PLAIN:]]
; RELEASE: define void @user_hints(ptr %a, i64 %n) #[[#USER:]]
; RELEASE: br i1 %c, label %loop, label %exit, !llvm.loop ![[#USERLOOP:]]
; RELEASE: define void @no_loop_id(ptr %a, i64 %n) {
; RELEASE: br i1 %c, label %loop, label %exit{{$}}
; RELEASE-NOT: enzyme-deferred-vectorization
; RELEASE-DAG: attributes #[[#USER]] = { noimplicitfloat }
; RELEASE-DAG: ![[#PLAIN]] = distinct !{![[#PLAIN]], ![[#MUSTPROGRESS:]]}
; RELEASE-DAG: ![[#MUSTPROGRESS]] = !{!"llvm.loop.mustprogress"}
; RELEASE-DAG: ![[#USERLOOP]] = distinct !{![[#USERLOOP]], ![[#COUNT:]]}
