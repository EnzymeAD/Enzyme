; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse mode of flang's _FortranAAssign. Its helpers call the flang
; runtime: the augmented forward pass mirrors a (re)allocation of `to` in its
; shadow, and the reverse pass moves the adjoint of REAL and COMPLEX elements.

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

; CHECK-LABEL: define internal void @diffef(ptr %to, ptr %"to'", ptr %from, ptr %"from'")
; CHECK: %[[BEFORE:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %to, ptr %to)
; CHECK-NEXT: call void @_FortranAAssign(ptr %to, ptr %from, ptr null, i32 0)
; CHECK-NEXT: %[[OLD:.+]] = call ptr @__enzyme_flang_shadow_realloc(ptr %"to'", ptr %to, ptr %[[BEFORE]], ptr null, i32 0)
; CHECK-NEXT: %[[DTO:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %to, ptr %"to'")
; CHECK-NEXT: %[[DFROM:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %from, ptr %"from'")
; CHECK-NEXT: call void @free(ptr %[[BEFORE]])
; CHECK: call void @__enzyme_flang_assign_reverse(ptr %"to'", ptr %[[DTO]], ptr %[[DFROM]], ptr %[[OLD]])

; CHECK-LABEL: define internal ptr @__enzyme_flang_shadow_realloc(
; CHECK: error:
; CHECK-NEXT: call void @_FortranAReportFatalUserError(
; CHECK-NEXT: unreachable
; CHECK: call void @_FortranAShape(
; CHECK: call void @_FortranAShape(
; CHECK: realloc:
; CHECK: call i32 @_FortranAMoveAlloc(ptr %[[SAVED:.+]], ptr %0,
; CHECK-NEXT: call void @_FortranACopyInAssign(ptr %0, ptr %1,
; CHECK: call void @llvm.memset
; CHECK-NEXT: ret ptr %[[SAVED]]

; CHECK-LABEL: define internal ptr @__enzyme_flang_descriptor_save(
; CHECK: call void @_FortranAPointerAssociate(ptr %[[COPY:.+]], ptr %0)
; CHECK: %[[BASE:.+]] = load ptr,
; CHECK-NEXT: store ptr %[[BASE]], ptr %[[COPY]]

; CHECK-LABEL: define internal void @__enzyme_flang_assign_reverse(
; CHECK: adjoint:
; CHECK: call void @_FortranACopyInAssign(ptr %[[TAKEN:.+]], ptr %1,
; CHECK: call void @_FortranACopyInAssign(ptr %[[ZERO:.+]], ptr %1,
; CHECK: call void @llvm.memset
; CHECK-NEXT: call void @_FortranACopyOutAssign(ptr %1, ptr %[[ZERO]],
; CHECK: accumulate:
; CHECK: call void @_FortranASpread(ptr %[[STACKED:.+]], ptr %2,
; CHECK: call void @llvm.memcpy
; CHECK: call void @_FortranASumDim(ptr %[[SUM:.+]], ptr %[[STACKED]],
; CHECK-NEXT: call void @_FortranACopyOutAssign(ptr %2, ptr %[[SUM]],
; CHECK: old:
; CHECK: call i32 @_FortranAMoveAlloc(ptr %0, ptr %3,
