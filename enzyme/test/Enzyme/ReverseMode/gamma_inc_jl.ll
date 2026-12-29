; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -mem2reg -sroa -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,sroa,instsimplify,%simplifycfg)" -S | FileCheck %s

declare [2 x double] @gamma_inc_jl(double, double, i64)
declare [2 x float] @gamma_inc_jlf(float, float, i64)

declare { double, double } @__enzyme_autodiff_both(...)
declare double @__enzyme_autodiff_one(...)
declare { float, float } @__enzyme_autodiff_f(...)

define double @both(double %a, double %x, i64 %ind) {
entry:
  %pq = tail call [2 x double] @gamma_inc_jl(double %a, double %x, i64 %ind)
  %p = extractvalue [2 x double] %pq, 0
  %q = extractvalue [2 x double] %pq, 1
  %s = fmul double %q, 2.000000e+00
  %r = fadd double %p, %s
  ret double %r
}

define { double, double } @d_both(double %a, double %x, i64 %ind) {
entry:
  %r = call { double, double } (...) @__enzyme_autodiff_both(ptr @both, double %a, double %x, metadata !"enzyme_const", i64 %ind)
  ret { double, double } %r
}

define double @only_x(double %a, double %x, i64 %ind) {
entry:
  %pq = tail call [2 x double] @gamma_inc_jl(double %a, double %x, i64 %ind)
  %p = extractvalue [2 x double] %pq, 0
  ret double %p
}

define double @d_only_x(double %a, double %x, i64 %ind) {
entry:
  %r = call double (...) @__enzyme_autodiff_one(ptr @only_x, metadata !"enzyme_const", double %a, double %x, metadata !"enzyme_const", i64 %ind)
  ret double %r
}

define float @both_f32(float %a, float %x, i64 %ind) {
entry:
  %pq = tail call [2 x float] @gamma_inc_jlf(float %a, float %x, i64 %ind)
  %p = extractvalue [2 x float] %pq, 0
  ret float %p
}

define { float, float } @d_both_f32(float %a, float %x, i64 %ind) {
entry:
  %r = call { float, float } (...) @__enzyme_autodiff_f(ptr @both_f32, float %a, float %x, metadata !"enzyme_const", i64 %ind)
  ret { float, float } %r
}

; CHECK: define internal { double, double } @diffeboth(double %a, double %x, i64 %ind, double %differeturn)
; CHECK: call fast double @gamma_inc_da(double %a, double %x)
; CHECK-NOT: @gamma_inc_da
; CHECK: call fast double @gamma_inc_dx(double %a, double %x)
; CHECK-NOT: @gamma_inc_dx
; CHECK: ret { double, double }

; CHECK: declare double @gamma_inc_da(double, double) #[[ATTR:[0-9]+]]
; CHECK: declare double @gamma_inc_dx(double, double) #[[ATTR]]

; CHECK: define internal { double } @diffeonly_x(double %a, double %x, i64 %ind, double %differeturn)
; CHECK-NOT: @gamma_inc_da
; CHECK: call fast double @gamma_inc_dx(double %a, double %x)
; CHECK-NOT: @gamma_inc_da
; CHECK: ret { double }

; CHECK: define internal { float, float } @diffeboth_f32(float %a, float %x, i64 %ind, float %differeturn)
; CHECK: call fast float @gamma_inc_daf(float %a, float %x)
; CHECK: call fast float @gamma_inc_dxf(float %a, float %x)
; CHECK: ret { float, float }

; CHECK: declare float @gamma_inc_daf(float, float) #[[ATTR]]
; CHECK: declare float @gamma_inc_dxf(float, float) #[[ATTR]]
; CHECK: attributes #[[ATTR]] = { {{.*}}nounwind{{.*}} {{(readnone|memory\(none\))}} }
