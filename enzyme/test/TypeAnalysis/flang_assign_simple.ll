; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=f -S -o /dev/null | FileCheck %s

; The descriptors of flang's AssignSimple are typed like those of Assign.

declare void @_FortranAAssignSimple(ptr, ptr, ptr, i32)

define void @f(ptr %to, ptr %from, ptr %file) {
entry:
  call void @_FortranAAssignSimple(ptr %to, ptr %from, ptr %file, i32 7)
  ret void
}

; CHECK: ptr %to: {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer
; CHECK: ptr %from: {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Integer
; CHECK: ptr %file: {[-1]:Pointer}
