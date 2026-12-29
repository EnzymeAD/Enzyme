; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -sroa -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,sroa,instsimplify,%simplifycfg)" -S | FileCheck %s

declare float @xlogy_jlf(float, float)
declare double @xlog1py_jl(double, double)
declare float @xlog1py_jlf(float, float)
declare double @xexpy_jl(double, double)
declare double @xlogx_jl(double)
declare double @logistic_jl(double)
declare double @logaddexp_jl(double, double)
declare double @logsubexp_jl(double, double)

declare { float, float } @__enzyme_autodiff_f2(...)
declare { double, double } @__enzyme_autodiff_d2(...)
declare double @__enzyme_autodiff_d1(...)

define float @test_xlogyf(float %x, float %y) {
entry:
  %r = tail call float @xlogy_jlf(float %x, float %y)
  ret float %r
}

define { float, float } @d_xlogyf(float %x, float %y) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff_f2(ptr @test_xlogyf, float %x, float %y)
  ret { float, float } %r
}

define double @test_xlog1py(double %x, double %y) {
entry:
  %r = tail call double @xlog1py_jl(double %x, double %y)
  ret double %r
}

define { double, double } @d_xlog1py(double %x, double %y) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_d2(ptr @test_xlog1py, double %x, double %y)
  ret { double, double } %r
}

define float @test_xlog1pyf(float %x, float %y) {
entry:
  %r = tail call float @xlog1py_jlf(float %x, float %y)
  ret float %r
}

define { float, float } @d_xlog1pyf(float %x, float %y) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff_f2(ptr @test_xlog1pyf, float %x, float %y)
  ret { float, float } %r
}

define double @test_xexpy(double %x, double %y) {
entry:
  %r = tail call double @xexpy_jl(double %x, double %y)
  ret double %r
}

define { double, double } @d_xexpy(double %x, double %y) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_d2(ptr @test_xexpy, double %x, double %y)
  ret { double, double } %r
}

define double @test_xlogx(double %x) {
entry:
  %r = tail call double @xlogx_jl(double %x)
  ret double %r
}

define double @d_xlogx(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff_d1(ptr @test_xlogx, double %x)
  ret double %r
}

define double @test_logistic(double %x) {
entry:
  %r = tail call double @logistic_jl(double %x)
  ret double %r
}

define double @d_logistic(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff_d1(ptr @test_logistic, double %x)
  ret double %r
}

define double @test_logaddexp(double %x, double %y) {
entry:
  %r = tail call double @logaddexp_jl(double %x, double %y)
  ret double %r
}

define { double, double } @d_logaddexp(double %x, double %y) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_d2(ptr @test_logaddexp, double %x, double %y)
  ret { double, double } %r
}

define double @test_logsubexp(double %x, double %y) {
entry:
  %r = tail call double @logsubexp_jl(double %x, double %y)
  ret double %r
}

define { double, double } @d_logsubexp(double %x, double %y) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_d2(ptr @test_logsubexp, double %x, double %y)
  ret { double, double } %r
}

; CHECK: define internal { float, float } @diffetest_xlogyf(float %x, float %y, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[LOG:.+]] = call fast float @llvm.log.f32(float %y)
; CHECK-NEXT:   %[[DX:.+]] = fmul fast float %[[LOG]], %differeturn
; CHECK-NEXT:   %[[ISZ:.+]] = fcmp fast oeq float %x, 0.000000e+00
; CHECK-NEXT:   %[[DIV:.+]] = fdiv fast float %x, %y
; CHECK-NEXT:   %[[MUL:.+]] = fmul fast float %[[DIV]], %differeturn
; CHECK-NEXT:   %[[DY:.+]] = select fast i1 %[[ISZ]], float 0.000000e+00, float %[[MUL]]
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { float, float } undef, float %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { float, float } %[[INS0]], float %[[DY]], 1
; CHECK-NEXT:   ret { float, float } %[[INS1]]

; CHECK: define internal { double, double } @diffetest_xlog1py(double %x, double %y, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[L1P:.+]] = call fast double @log1p(double %y)
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[L1P]], %differeturn
; CHECK-NEXT:   %[[ISZ:.+]] = fcmp fast oeq double %x, 0.000000e+00
; CHECK-NEXT:   %[[YP1:.+]] = fadd fast double %y, 1.000000e+00
; CHECK-NEXT:   %[[DIV:.+]] = fdiv fast double %x, %[[YP1]]
; CHECK-NEXT:   %[[MUL:.+]] = fmul fast double %[[DIV]], %differeturn
; CHECK-NEXT:   %[[DY:.+]] = select fast i1 %[[ISZ]], double 0.000000e+00, double %[[MUL]]
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { double, double } undef, double %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { double, double } %[[INS0]], double %[[DY]], 1
; CHECK-NEXT:   ret { double, double } %[[INS1]]

; CHECK: declare double @log1p(double) #[[ATTR:[0-9]+]]

; CHECK: define internal { float, float } @diffetest_xlog1pyf(float %x, float %y, float %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[L1PF:.+]] = call fast float @log1pf(float %y)
; CHECK-NEXT:   %[[DX:.+]] = fmul fast float %[[L1PF]], %differeturn
; CHECK-NEXT:   %[[ISZ:.+]] = fcmp fast oeq float %x, 0.000000e+00
; CHECK-NEXT:   %[[YP1:.+]] = fadd fast float %y, 1.000000e+00
; CHECK-NEXT:   %[[DIV:.+]] = fdiv fast float %x, %[[YP1]]
; CHECK-NEXT:   %[[MUL:.+]] = fmul fast float %[[DIV]], %differeturn
; CHECK-NEXT:   %[[DY:.+]] = select fast i1 %[[ISZ]], float 0.000000e+00, float %[[MUL]]
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { float, float } undef, float %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { float, float } %[[INS0]], float %[[DY]], 1
; CHECK-NEXT:   ret { float, float } %[[INS1]]

; CHECK: declare float @log1pf(float) #[[ATTR]]

; CHECK: define internal { double, double } @diffetest_xexpy(double %x, double %y, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[EXP:.+]] = call fast double @llvm.exp.f64(double %y)
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[EXP]], %differeturn
; CHECK-NEXT:   %[[XE:.+]] = call fast double @xexpy_jl(double %x, double %y)
; CHECK-NEXT:   %[[DY:.+]] = fmul fast double %[[XE]], %differeturn
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { double, double } undef, double %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { double, double } %[[INS0]], double %[[DY]], 1
; CHECK-NEXT:   ret { double, double } %[[INS1]]

; CHECK: define internal { double } @diffetest_xlogx(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[LOG:.+]] = call fast double @llvm.log.f64(double %x)
; CHECK-NEXT:   %[[LP1:.+]] = fadd fast double %[[LOG]], 1.000000e+00
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[LP1]], %differeturn
; CHECK-NEXT:   %[[INS:.+]] = insertvalue { double } undef, double %[[DX]], 0
; CHECK-NEXT:   ret { double } %[[INS]]

; CHECK: define internal { double } @diffetest_logistic(double %x, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[S1:.+]] = call fast double @logistic_jl(double %x)
; CHECK-NEXT:   %[[NX:.+]] = fneg fast double %x
; CHECK-NEXT:   %[[S2:.+]] = call fast double @logistic_jl(double %[[NX]])
; CHECK-NEXT:   %[[PROD:.+]] = fmul fast double %[[S1]], %[[S2]]
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[PROD]], %differeturn
; CHECK-NEXT:   %[[INS:.+]] = insertvalue { double } undef, double %[[DX]], 0
; CHECK-NEXT:   ret { double } %[[INS]]

; CHECK: define internal { double, double } @diffetest_logaddexp(double %x, double %y, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[L1:.+]] = call fast double @logaddexp_jl(double %x, double %y)
; CHECK-NEXT:   %[[SUB1:.+]] = fsub fast double %x, %[[L1]]
; CHECK-NEXT:   %[[E1:.+]] = call fast double @llvm.exp.f64(double %[[SUB1]])
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[E1]], %differeturn
; CHECK-NEXT:   %[[L2:.+]] = call fast double @logaddexp_jl(double %x, double %y)
; CHECK-NEXT:   %[[SUB2:.+]] = fsub fast double %y, %[[L2]]
; CHECK-NEXT:   %[[E2:.+]] = call fast double @llvm.exp.f64(double %[[SUB2]])
; CHECK-NEXT:   %[[DY:.+]] = fmul fast double %[[E2]], %differeturn
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { double, double } undef, double %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { double, double } %[[INS0]], double %[[DY]], 1
; CHECK-NEXT:   ret { double, double } %[[INS1]]

; CHECK: define internal { double, double } @diffetest_logsubexp(double %x, double %y, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[CMP1:.+]] = fcmp fast ole double %y, %x
; CHECK-NEXT:   %[[L1:.+]] = call fast double @logsubexp_jl(double %x, double %y)
; CHECK-NEXT:   %[[SUB1:.+]] = fsub fast double %x, %[[L1]]
; CHECK-NEXT:   %[[EX:.+]] = call fast double @llvm.exp.f64(double %[[SUB1]])
; CHECK-NEXT:   %[[NEX:.+]] = fneg fast double %[[EX]]
; CHECK-NEXT:   %[[SEL1:.+]] = select fast i1 %[[CMP1]], double %[[EX]], double %[[NEX]]
; CHECK-NEXT:   %[[DX:.+]] = fmul fast double %[[SEL1]], %differeturn
; CHECK-NEXT:   %[[CMP2:.+]] = fcmp fast ole double %y, %x
; CHECK-NEXT:   %[[L2:.+]] = call fast double @logsubexp_jl(double %x, double %y)
; CHECK-NEXT:   %[[SUB2:.+]] = fsub fast double %y, %[[L2]]
; CHECK-NEXT:   %[[EY:.+]] = call fast double @llvm.exp.f64(double %[[SUB2]])
; CHECK-NEXT:   %[[NEY:.+]] = fneg fast double %[[EY]]
; CHECK-NEXT:   %[[SEL2:.+]] = select fast i1 %[[CMP2]], double %[[NEY]], double %[[EY]]
; CHECK-NEXT:   %[[DY:.+]] = fmul fast double %[[SEL2]], %differeturn
; CHECK-NEXT:   %[[INS0:.+]] = insertvalue { double, double } undef, double %[[DX]], 0
; CHECK-NEXT:   %[[INS1:.+]] = insertvalue { double, double } %[[INS0]], double %[[DY]], 1
; CHECK-NEXT:   ret { double, double } %[[INS1]]

; CHECK: attributes #[[ATTR]] = { {{.*}}nounwind{{.*}} {{(readnone|memory\(none\))}} }
