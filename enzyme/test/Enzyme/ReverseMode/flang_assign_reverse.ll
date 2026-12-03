; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse mode of flang's _FortranAAssign calls the flang runtime: the
; augmented forward pass mirrors a (re)allocation of `to` in its shadow, and
; the reverse pass moves the adjoint of REAL and COMPLEX elements.

declare void @_FortranAAssign(ptr, ptr, ptr, i32)

define void @f(ptr %to, ptr %from) {
entry:
  call void @_FortranAAssign(ptr %to, ptr %from, ptr null, i32 0)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %to, ptr %dto, ptr %from, ptr %dfrom) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %to, ptr %dto, metadata !"enzyme_dup", ptr %from, ptr %dfrom)
  ret void
}

; CHECK-LABEL: define internal void @diffef(ptr %to, ptr %"to'", ptr {{.*}}%from, ptr {{.*}}%"from'")
; CHECK: call void @_FortranAShape(ptr %[[BEFORE:.+]], ptr %to, i32 8, ptr null, i32 0)
; CHECK: call void @_FortranAAssign(ptr %to, ptr %from, ptr null, i32 0)
; CHECK: call void @_FortranAShape(ptr %[[AFTER:.+]], ptr %to, i32 8, ptr null, i32 0)
; CHECK-NEXT: call i32 @memcmp(ptr %[[BEFORE]], ptr %[[AFTER]], i64 120)
; CHECK: %[[DTO:.+]] = call ptr @malloc(i64 768)
; CHECK-NEXT: %[[OLD:.+]] = getelementptr inbounds i8, ptr %[[DTO]], i64 384
; CHECK: %[[MOVED:.+]] = select i1 %[[NEEDED:.+]], ptr %"to'", ptr %[[OLD]]
; CHECK-NEXT: call i32 @_FortranAMoveAlloc(ptr %[[OLD]], ptr %[[MOVED]],
; CHECK: call void @_FortranAAllocatableApplyMold(ptr %"to'", ptr %to,
; CHECK-NEXT: call i32 @_FortranAAllocatableAllocate(ptr %"to'",
; CHECK: call void @llvm.memset
; CHECK-NEXT: call void @_FortranAPointerAssociate(ptr %[[DTO]], ptr %to)
; CHECK: %[[DFROM:.+]] = call ptr @malloc(i64 384)
; CHECK-NEXT: call void @_FortranAPointerAssociate(ptr %[[DFROM]], ptr %from)
; CHECK: %[[SAVED:.+]] = select i1 %[[NEEDED]], ptr %[[OLD]], ptr null

; CHECK: flang.assign.adjoint:
; CHECK: call void @_FortranACopyInAssign(ptr %[[TAKEN:.+]], ptr %[[DTO]],
; CHECK: call void @_FortranACopyInAssign(ptr %[[ZERO:.+]], ptr %[[DTO]],
; CHECK: call void @llvm.memset
; CHECK-NEXT: call void @_FortranACopyOutAssign(ptr %[[DTO]], ptr %[[ZERO]],
; CHECK: call void @_FortranASpread(ptr %[[STACKED:.+]], ptr %[[DFROM]],
; CHECK: call void @llvm.memcpy
; CHECK: call void @_FortranASumDim(ptr %[[SUM:.+]], ptr %[[STACKED]],
; CHECK-NEXT: call void @_FortranACopyOutAssign(ptr %[[DFROM]], ptr %[[SUM]],
; CHECK-NEXT: call i32 @_FortranAAllocatableDeallocate(ptr %[[STACKED]],
; CHECK-NEXT: call i32 @_FortranAAllocatableDeallocate(ptr %[[TAKEN]],

; CHECK: flang.assign.error:
; CHECK-NEXT: call void @_FortranAReportFatalUserError(
; CHECK-NEXT: unreachable

; CHECK: flang.assign.restore:
; CHECK: %[[REALLOCATED:.+]] = icmp ne ptr %[[SAVED]], null
; CHECK: %[[TARGET:.+]] = select i1 %[[REALLOCATED]], ptr %"to'", ptr %[[UNUSED:.+]]
; CHECK: %[[SOURCE:.+]] = select i1 %[[REALLOCATED]], ptr %[[SAVED]], ptr %[[UNUSED]]
; CHECK-NEXT: call i32 @_FortranAMoveAlloc(ptr %[[TARGET]], ptr %[[SOURCE]],
; CHECK-NEXT: call void @free(ptr %[[DTO]])
; CHECK-NEXT: call void @free(ptr %[[DFROM]])

; CHECK-NOT: __enzyme_flang
