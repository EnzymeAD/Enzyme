; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse mode of flang's _FortranAAssign. The augmented forward pass
; checks the element type of `to` before anything reads its shadow, and the
; reverse pass moves the adjoint with one kernel per REAL kind: the runtime
; requires `to` and `from` to have the same type.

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
; CHECK: %[[BEFORE:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %to)
; CHECK-NEXT: call void @_FortranAAssign(ptr %to, ptr %from, ptr null, i32 0)
; CHECK-NEXT: %[[OLD:.+]] = call ptr @__enzyme_flang_shadow_realloc__FortranAAssign(ptr %"to'", ptr %"from'", ptr %to, ptr %[[BEFORE]], ptr null, i32 0)
; CHECK-NEXT: %[[DTO:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %"to'")
; CHECK-NEXT: %[[DFROM:.+]] = call ptr @__enzyme_flang_descriptor_save(ptr %"from'")
; CHECK: call void @__enzyme_flang_assign_reverse(ptr %"to'", ptr %[[DTO]], ptr %[[DFROM]], ptr %[[OLD]])

; CHECK-LABEL: define internal ptr @__enzyme_flang_shadow_realloc__FortranAAssign(
; CHECK: entry:
; CHECK: %[[CLASS:.+]] = call i32 @__enzyme_flang_type_class(
; CHECK-NEXT: %[[BAD:.+]] = icmp eq i32 %[[CLASS]], 3
; CHECK-NEXT: br i1 %[[BAD]], label %error, label %supported
; CHECK: error:
; CHECK-NEXT: call void @_FortranAReportFatalUserError(
; CHECK-NEXT: unreachable

; CHECK-LABEL: define internal void @__enzyme_flang_assign_reverse(
; CHECK: %[[RCLASS:.+]] = call i32 @__enzyme_flang_type_class(
; CHECK-NEXT: switch i32 %[[RCLASS]], label %restore [
; CHECK-NEXT: i32 1, label %[[F32:.+]]
; CHECK-NEXT: i32 2, label %[[F64:.+]]
; CHECK-NEXT: ]
; CHECK: call void @__enzyme_flang_assign_reverse_f32(
; CHECK: call void @__enzyme_flang_assign_reverse_f64(
; CHECK-NOT: _FortranAReportFatalUserError
; CHECK-LABEL: define internal void @__enzyme_flang_assign_reverse_f32(
