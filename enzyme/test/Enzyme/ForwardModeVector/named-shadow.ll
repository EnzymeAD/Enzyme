; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify)" -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed 's/\[3 x double\] zero/[2 x double] zero/' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=SMALL; fi

; The lanes of a shadow that the program defines are consecutive copies of the
; global.

@g = global double 2.000000e+00, align 8
@g_shadow = global [3 x double] zeroinitializer, align 8

define double @f(double %x) {
entry:
  %e = load double, ptr @g, align 8
  %r = fmul double %x, %e
  ret double %r
}

define [3 x double] @df(double %x) {
entry:
  %d = call [3 x double] (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 3, double %x, double 0.000000e+00, double 0.000000e+00, double 0.000000e+00)
  ret [3 x double] %d
}

declare [3 x double] @__enzyme_fwddiff(...)

; CHECK: define internal [3 x double] @fwddiffe3f(double %x, [3 x double] %"x'")
; CHECK: load double, ptr @g_shadow, align 8
; CHECK: load double, ptr getelementptr inbounds{{.*}}@g_shadow, i{{32 0, i32 1|64 8}})
; CHECK: load double, ptr getelementptr inbounds{{.*}}@g_shadow, i{{32 0, i32 2|64 16}})

; SMALL: shadow global g_shadow is too small for 3 copies of g
