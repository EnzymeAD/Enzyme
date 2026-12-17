; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -simplifycfg -instsimplify -adce -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg,instsimplify,adce)" -S | FileCheck %s

define double @tester(double %x) {
entry:
  %0 = tail call double @llvm.nvvm.rcp.approx.ftz.d(double %x)
  ret double %0
}

define double @test_derivative(double %x) {
entry:
  %0 = tail call double (double (double)*, ...) @__enzyme_autodiff(double (double)* nonnull @tester, double %x)
  ret double %0
}

declare double @llvm.nvvm.rcp.approx.ftz.d(double)

declare double @__enzyme_autodiff(double (double)*, ...)

; CHECK: define internal {{(dso_local )?}}{ double } @diffetester(double %x, double %[[differet:.+]])
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[r:.+]] = call {{(fast )?}}double @llvm.nvvm.rcp.approx.ftz.d(double %x)
; CHECK-NEXT:   %[[sq:.+]] = fmul fast double %[[r]], %[[r]]
; CHECK-NEXT:   %[[m:.+]] = fmul fast double %[[differet]], %[[sq]]
; CHECK-NEXT:   %[[n:.+]] = {{(fneg fast double|fsub fast double -0.000000e\+00,)}} %[[m]]
; CHECK-NEXT:   %[[iv:.+]] = insertvalue { double } {{(undef|poison)}}, double %[[n]], 0
; CHECK-NEXT:   ret { double } %[[iv]]
; CHECK-NEXT: }
