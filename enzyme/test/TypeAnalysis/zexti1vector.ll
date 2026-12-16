; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=caller -S -o /dev/null | FileCheck %s; fi

; The zext of an i1 is Anything, which says nothing of its operand: the compare
; has to stay an Integer.

define void @caller(ptr %x, ptr %m) {
entry:
  %v = load <2 x double>, ptr %x, align 8
  %c = fcmp ogt <2 x double> %v, zeroinitializer
  %z = zext <2 x i1> %c to <2 x i32>
  store <2 x i32> %z, ptr %m, align 4
  ret void
}

; CHECK: caller - {} |{[-1]:Pointer}:{} {[-1]:Pointer}:{}
; CHECK-NEXT: ptr %x: {[-1]:Pointer}
; CHECK-NEXT: ptr %m: {[-1]:Pointer}
; CHECK-NEXT: entry
; CHECK-NEXT:   %v = load <2 x double>, ptr %x, align 8: {}
; CHECK-NEXT:   %c = fcmp ogt <2 x double> %v, zeroinitializer: {[-1]:Integer}
; CHECK-NEXT:   %z = zext <2 x i1> %c to <2 x i32>: {[-1]:Anything}
; CHECK-NEXT:   store <2 x i32> %z, ptr %m, align 4: {}
; CHECK-NEXT:   ret void: {}
