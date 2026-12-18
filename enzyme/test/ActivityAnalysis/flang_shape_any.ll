; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=f -S -o /dev/null | FileCheck %s

; flang's SHAPE and ANY inquiries are inactive.

declare void @_FortranAShape(ptr, ptr, i32, ptr, i32)
declare i1 @_FortranAAny(ptr, ptr, i32, i32)

define i1 @f(ptr %x, ptr %shape) {
entry:
  call void @_FortranAShape(ptr %shape, ptr %x, i32 8, ptr null, i32 0)
  %any = call i1 @_FortranAAny(ptr %x, ptr null, i32 0, i32 0)
  ret i1 %any
}

; CHECK: entry
; CHECK-NEXT:   call void @_FortranAShape(ptr %shape, ptr %x, i32 8, ptr null, i32 0): icv:1 ici:1
; CHECK-NEXT:   %any = call i1 @_FortranAAny(ptr %x, ptr null, i32 0, i32 0): icv:1 ici:1
