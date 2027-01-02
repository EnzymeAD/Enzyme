; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-flang-descriptor-types" -S | FileCheck %s --check-prefix=TAG; fi
; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-flang-descriptor-types,function(sroa),print-type-analysis" -type-analysis-func=element -disable-output 2>&1 | FileCheck %s --check-prefix=TYPE; fi

; flang gives every field of a Fortran descriptor the TBAA type "descriptor
; member", also the copy it makes to read a component or a module variable.

%desc = type { ptr, i64, i32, i8, i8, i8, i8, [1 x [3 x i64]] }

@work = global %desc zeroinitializer, align 8

define double @element() {
entry:
  %local = alloca %desc, align 8
  call void @llvm.memcpy.p0.p0.i32(ptr align 8 %local, ptr align 8 @work, i32 48, i1 false), !tbaa !0
  %lbp = getelementptr %desc, ptr %local, i32 0, i32 7, i32 0, i32 0
  %lb = load i64, ptr %lbp, align 8, !tbaa !0
  %off = sub nsw i64 1, %lb
  %base = load ptr, ptr %local, align 8, !tbaa !0
  %p = getelementptr double, ptr %base, i64 %off
  %v = load double, ptr %p, align 8
  ret double %v
}

; A copy of only a part of a descriptor keeps its tag: its fields are unknown.
define void @partial(ptr %src) {
entry:
  %local = alloca %desc, align 8
  call void @llvm.memcpy.p0.p0.i32(ptr align 8 %local, ptr align 8 %src, i32 24, i1 false), !tbaa !0
  ret void
}

declare void @llvm.memcpy.p0.p0.i32(ptr noalias writeonly captures(none), ptr noalias readonly captures(none), i32, i1 immarg)

!0 = !{!1, !1, i64 0}
!1 = !{!"descriptor member", !2, i64 0}
!2 = !{!"any access", !3, i64 0}
!3 = !{!"Flang function root _QMmPelement"}

; TAG-LABEL: define double @element(
; TAG: call void @llvm.memcpy{{.*}}, i32 48, i1 false), !tbaa.struct ![[STRUCT:[0-9]+]]
; TAG: load i64, {{.*}} !tbaa ![[INT:[0-9]+]]
; TAG: load ptr, {{.*}} !tbaa ![[PTR:[0-9]+]]
; TAG-LABEL: define void @partial(
; TAG: call void @llvm.memcpy{{.*}}, i32 24, i1 false), !tbaa ![[MEMBER:[0-9]+]]
; TAG-DAG: ![[STRUCT]] = !{i64 0, i64 8, ![[PTR]], i64 8, i64 8, ![[INT]], i64 16, i64 4, ![[INT]], i64 20, i64 1, ![[INT]], i64 21, i64 1, ![[INT]], i64 22, i64 1, ![[INT]], i64 23, i64 1, ![[INT]], i64 24, i64 8, ![[INT]], i64 32, i64 8, ![[INT]], i64 40, i64 8, ![[INT]]}
; TAG-DAG: ![[PTR]] = !{![[PTRTY:[0-9]+]], ![[PTRTY]], i64 0}
; TAG-DAG: ![[PTRTY]] = !{!"any pointer", ![[MEMBERTY:[0-9]+]], i64 0}
; TAG-DAG: ![[INT]] = !{![[INTTY:[0-9]+]], ![[INTTY]], i64 0}
; TAG-DAG: ![[INTTY]] = !{!"long", ![[MEMBERTY]], i64 0}
; TAG-DAG: ![[MEMBER]] = !{![[MEMBERTY]], ![[MEMBERTY]], i64 0}

; TYPE-LABEL: element -
; TYPE: %{{.+}} = load ptr, ptr @work, {{.*}}: {[-1]:Pointer
; TYPE: %{{.+}} = load i64, ptr getelementptr {{.*}}@work, {{.*}}: {[-1]:Integer}
; TYPE: %off = sub nsw i64 1, %{{.+}}: {[-1]:Integer}
