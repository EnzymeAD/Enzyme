; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify)" -enzyme-preopt=false -enzyme-globals-default-inactive -S | FileCheck %s; fi

; A variable of the program named <name>_shadow is the shadow of its global
; <name>, whose uses are then active.

@ext = external global double, align 8
@ext_shadow = external global double, align 8

; The initializer is not typed.
@desc = global { ptr, i64 } { ptr null, i64 8 }, align 8
@desc_shadow = global [16 x i8] zeroinitializer, align 8

; A link that internalized the program.
@int = internal global double 1.000000e+00, align 8
@int_shadow = internal global double 0.000000e+00, align 8

; Two static variables.
@stat = internal global double 1.000000e+00, align 8
@stat_shadow = internal global double 0.000000e+00, align 8

; Too small to be a shadow.
@small = global [2 x double] zeroinitializer, align 8
@small_shadow = global double 0.000000e+00, align 8

@llvm.compiler.used = appending global [1 x ptr] [ptr @int_shadow], section "llvm.metadata"

; CHECK: @ext = external global double, align 8, !enzyme_shadow ![[EXT:[0-9]+]]
; CHECK: @desc = global { ptr, i64 } { ptr null, i64 8 }, align 8, !enzyme_shadow ![[DESC:[0-9]+]]
; CHECK: @int = internal global double 1.000000e+00, align 8, !enzyme_shadow ![[INT:[0-9]+]]
; CHECK: @stat = internal global double 1.000000e+00, align 8{{$}}
; CHECK: @small = global [2 x double] zeroinitializer, align 8{{$}}

define double @f(double %x) {
entry:
  %e = load double, ptr @ext, align 8
  %i = load double, ptr @int, align 8
  %s = load double, ptr @stat, align 8
  %m = load double, ptr @small, align 8
  %a = fadd double %e, %i
  %b = fadd double %a, %s
  %c = fadd double %b, %m
  %r = fmul double %x, %c
  ret double %r
}

define double @df(double %x) {
entry:
  %d = call double (...) @__enzyme_fwddiff(ptr @f, double %x, double 1.000000e+00)
  ret double %d
}

declare double @__enzyme_fwddiff(...)

; CHECK: define internal double @fwddiffef(double %x, double %"x'")
; CHECK-DAG: load double, ptr @ext_shadow
; CHECK-DAG: load double, ptr @int_shadow
; CHECK-NOT: @stat_shadow
; CHECK-NOT: @small_shadow
; CHECK: ret double

; CHECK-DAG: ![[EXT]] = !{ptr @ext_shadow}
; CHECK-DAG: ![[DESC]] = !{ptr @desc_shadow}
; CHECK-DAG: ![[INT]] = !{ptr @int_shadow}
