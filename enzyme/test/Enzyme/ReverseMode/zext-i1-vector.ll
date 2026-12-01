; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The fcmp result is active here (the zext of an i1 is typed Anything), so the
; zext adjoint must handle an i1 operand without needing an adding type.

define void @square(ptr %x, ptr %m, ptr %y) {
entry:
  %v = load <2 x double>, ptr %x, align 8
  %c = fcmp ogt <2 x double> %v, zeroinitializer
  %z = zext <2 x i1> %c to <2 x i32>
  store <2 x i32> %z, ptr %m, align 4
  %sq = fmul <2 x double> %v, %v
  store <2 x double> %sq, ptr %y, align 8
  ret void
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx, ptr %m, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @square, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %m, ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal void @diffesquare(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture writeonly %m, ptr nocapture writeonly %y, ptr nocapture %"y'")
; CHECK: invertentry:
; CHECK-NEXT:   %0 = load <2 x double>, ptr %"y'", align 8
; CHECK-NEXT:   store <2 x double> zeroinitializer, ptr %"y'", align 8
; CHECK:   %[[a:.+]] = fmul fast <2 x double> %{{.+}}, %v
; CHECK:   %[[b:.+]] = fmul fast <2 x double> %{{.+}}, %v
; CHECK:   store <2 x i32> zeroinitializer, ptr %"z'de", align 8
; CHECK-NEXT:   %[[d:.+]] = load <2 x double>, ptr %"v'de", align 16
; CHECK-NEXT:   store <2 x double> zeroinitializer, ptr %"v'de", align 16
; CHECK-NEXT:   %[[px:.+]] = load <2 x double>, ptr %"x'", align 8
; CHECK-NEXT:   %[[s:.+]] = fadd fast <2 x double> %[[px]], %[[d]]
; CHECK-NEXT:   store <2 x double> %[[s]], ptr %"x'", align 8
; CHECK-NEXT:   ret void
