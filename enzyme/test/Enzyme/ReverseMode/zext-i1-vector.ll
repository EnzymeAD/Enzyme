; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; A compare of active values is inactive, and so is the mask extended from it,
; both when the mask is stored to inactive and to active memory.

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

define void @test(ptr %x, ptr %dx, ptr %m, ptr %dm, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @square, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %m, ptr %y, ptr %dy)
  call void (...) @__enzyme_autodiff(ptr @square, ptr %x, ptr %dx, ptr %m, ptr %dm, ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal void @diffesquare(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture writeonly %m, ptr nocapture writeonly %y, ptr nocapture %"y'")
; CHECK-NOT: alloca <2 x i32>
; CHECK: invertentry:
; CHECK:   store <2 x double> %{{.+}}, ptr %"x'", align 8
; CHECK-NEXT:   ret void

; CHECK: define internal void @diffesquare.{{[0-9]+}}(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture writeonly %m, ptr nocapture %"m'", ptr nocapture writeonly %y, ptr nocapture %"y'")
; CHECK-NOT: alloca <2 x i32>
; CHECK: invertentry:
; CHECK:   store <2 x double> %{{.+}}, ptr %"x'", align 8
; CHECK-NEXT:   ret void
