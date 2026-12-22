; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -instsimplify -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme,function(instsimplify)" -enzyme-preopt=false -S | FileCheck %s

; x > y ? x : y, which Clang selects on the bits of float vectors when it does
; not optimize
define <2 x double> @tester(<2 x double> %x, <2 x double> %y) {
entry:
  %cmp = fcmp ogt <2 x double> %x, %y
  %mask = sext <2 x i1> %cmp to <2 x i64>
  %not = xor <2 x i64> %mask, <i64 -1, i64 -1>
  %csty = bitcast <2 x double> %y to <2 x i64>
  %cstx = bitcast <2 x double> %x to <2 x i64>
  %andy = and <2 x i64> %csty, %not
  %andx = and <2 x i64> %cstx, %mask
  %sel = or <2 x i64> %andy, %andx
  %res = bitcast <2 x i64> %sel to <2 x double>
  ret <2 x double> %res
}

define <2 x double> @test_derivative(<2 x double> %x, <2 x double> %dx, <2 x double> %y, <2 x double> %dy) {
entry:
  %0 = tail call <2 x double> (<2 x double> (<2 x double>, <2 x double>)*, ...) @__enzyme_fwddiff(<2 x double> (<2 x double>, <2 x double>)* nonnull @tester, <2 x double> %x, <2 x double> %dx, <2 x double> %y, <2 x double> %dy)
  ret <2 x double> %0
}

declare <2 x double> @__enzyme_fwddiff(<2 x double> (<2 x double>, <2 x double>)*, ...)

; CHECK: define internal <2 x double> @fwddiffetester(<2 x double> %x, <2 x double> %"x'", <2 x double> %y, <2 x double> %"y'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <2 x double> %x, %y
; CHECK-NEXT:   %mask = sext <2 x i1> %cmp to <2 x i64>
; CHECK-NEXT:   %not = xor <2 x i64> %mask, <i64 -1, i64 -1>
; CHECK-NEXT:   %[[dy0:.+]] = bitcast <2 x double> %"y'" to <2 x i64>
; CHECK-NEXT:   %[[dx0:.+]] = bitcast <2 x double> %"x'" to <2 x i64>
; CHECK-NEXT:   %[[dy1:.+]] = and <2 x i64> %[[dy0]], %not
; CHECK-NEXT:   %[[dx1:.+]] = and <2 x i64> %[[dx0]], %mask
; CHECK-NEXT:   %[[d:.+]] = or <2 x i64> %[[dy1]], %[[dx1]]
; CHECK-NEXT:   %[[res:.+]] = bitcast <2 x i64> %[[d]] to <2 x double>
; CHECK-NEXT:   ret <2 x double> %[[res]]
; CHECK-NEXT: }
