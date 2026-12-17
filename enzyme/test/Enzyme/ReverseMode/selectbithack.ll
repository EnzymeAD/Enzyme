; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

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

; x > 0 ? x : 0, whose zero Clang folds into the integers
define <2 x double> @relu(<2 x double> %x) {
entry:
  %cmp = fcmp ogt <2 x double> %x, zeroinitializer
  %mask = sext <2 x i1> %cmp to <2 x i64>
  %not = xor <2 x i64> %mask, <i64 -1, i64 -1>
  %cstx = bitcast <2 x double> %x to <2 x i64>
  %and0 = and <2 x i64> zeroinitializer, %not
  %andx = and <2 x i64> %cstx, %mask
  %sel = or <2 x i64> %and0, %andx
  %res = bitcast <2 x i64> %sel to <2 x double>
  ret <2 x double> %res
}

define { <2 x double>, <2 x double> } @test_derivative(<2 x double> %x, <2 x double> %y) {
entry:
  %0 = tail call { <2 x double>, <2 x double> } (<2 x double> (<2 x double>, <2 x double>)*, ...) @__enzyme_autodiff(<2 x double> (<2 x double>, <2 x double>)* nonnull @tester, <2 x double> %x, <2 x double> %y)
  ret { <2 x double>, <2 x double> } %0
}

define <2 x double> @test_relu(<2 x double> %x) {
entry:
  %0 = tail call <2 x double> (<2 x double> (<2 x double>)*, ...) @__enzyme_autodiff2(<2 x double> (<2 x double>)* nonnull @relu, <2 x double> %x)
  ret <2 x double> %0
}

declare { <2 x double>, <2 x double> } @__enzyme_autodiff(<2 x double> (<2 x double>, <2 x double>)*, ...)

declare <2 x double> @__enzyme_autodiff2(<2 x double> (<2 x double>)*, ...)

; CHECK: define internal { <2 x double>, <2 x double> } @diffetester(<2 x double> %x, <2 x double> %y, <2 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <2 x double> %x, %y
; CHECK-NEXT:   %mask = sext <2 x i1> %cmp to <2 x i64>
; CHECK-NEXT:   %not = xor <2 x i64> %mask, <i64 -1, i64 -1>
; CHECK-NEXT:   %[[dy0:.+]] = bitcast <2 x double> %differeturn to <2 x i64>
; CHECK-NEXT:   %[[dx0:.+]] = bitcast <2 x double> %differeturn to <2 x i64>
; CHECK-NEXT:   %[[dx1:.+]] = and <2 x i64> %[[dx0]], %mask
; CHECK-NEXT:   %[[dy1:.+]] = and <2 x i64> %[[dy0]], %not
; CHECK-NEXT:   %[[dx:.+]] = bitcast <2 x i64> %[[dx1]] to <2 x double>
; CHECK-NEXT:   %[[dy:.+]] = bitcast <2 x i64> %[[dy1]] to <2 x double>
; CHECK-NEXT:   %[[r0:.+]] = insertvalue { <2 x double>, <2 x double> } {{(undef|poison)}}, <2 x double> %[[dx]], 0
; CHECK-NEXT:   %[[r1:.+]] = insertvalue { <2 x double>, <2 x double> } %[[r0]], <2 x double> %[[dy]], 1
; CHECK-NEXT:   ret { <2 x double>, <2 x double> } %[[r1]]
; CHECK-NEXT: }

; CHECK: define internal { <2 x double> } @differelu(<2 x double> %x, <2 x double> %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %cmp = fcmp ogt <2 x double> %x, zeroinitializer
; CHECK-NEXT:   %mask = sext <2 x i1> %cmp to <2 x i64>
; CHECK-NEXT:   %[[dx0:.+]] = bitcast <2 x double> %differeturn to <2 x i64>
; CHECK-NEXT:   %[[dx1:.+]] = and <2 x i64> %[[dx0]], %mask
; CHECK-NEXT:   %[[dx:.+]] = bitcast <2 x i64> %[[dx1]] to <2 x double>
; CHECK-NEXT:   %[[r0:.+]] = insertvalue { <2 x double> } {{(undef|poison)}}, <2 x double> %[[dx]], 0
; CHECK-NEXT:   ret { <2 x double> } %[[r0]]
; CHECK-NEXT: }
