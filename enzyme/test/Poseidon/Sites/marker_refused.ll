; DEFINE: %{case} =
; DEFINE: %{one} = sed -e '/; [A-Z]*$/!b' -e '/; %{case}$/!d' %s
; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon" -poseidon-cache=%t/c -disable-output
; DEFINE: %{check} = 2>&1 | FileCheck --implicit-check-not=error: %s --check-prefix
; DEFINE: %{use} = -poseidon-profile-use=%S/../Inputs/unrelated_site_profile
; REDEFINE: %{case} = TWICE
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = TWICELIST
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = NONCONST
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = NOTFP
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = NOVALUE
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = FEW
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = UNMARKED
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = DANGLING
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = NOSHADOW
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = MORE
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = FEWER
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = UNKNOWN
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = MADESHADOW
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = TYPELIST
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = TYPE
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = VALUE
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = PAIR
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; RUN: %{one} | not %{opt} -poseidon-profile-generate %{check}=%{case}
; REDEFINE: %{case} = PAIRLIST
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; RUN: %{one} | not %{opt} -poseidon-profile-generate %{check}=%{case}
; REDEFINE: %{case} = POINTER
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; RUN: %{one} | not %{opt} -poseidon-profile-generate %{check}=%{case}
; REDEFINE: %{case} = UNKNOWNBODY
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = NOBODY
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}
; REDEFINE: %{case} = MARKED
; RUN: %{one} | not %{opt} %{use} %{check}=%{case}

; Marker calls that cannot be a site: a target that is missing, not a constant
; or given twice, a list that does not fit the function, and a value a
; profiling run cannot return. Each run keeps the lines that end with its check
; prefix, as the opt of LLVM 21 and 22 stops at the first error.

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [11 x i8] c"refused.cc\00", section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @marked, ptr @.str, ptr @.file, i32 1, ptr null }], section "llvm.metadata"

define void @wave(ptr %x, ptr %y, i32 %n) {
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %y
  ret void
}

define double @damp(ptr %x, double %s) {
  %v = load double, ptr %x
  %r = fmul double %v, %s
  ret double %r
}

define { double, double } @pair(double %x) {
  %sq = fmul double %x, %x
  %a = insertvalue { double, double } poison, double %x, 0
  %b = insertvalue { double, double } %a, double %sq, 1
  ret { double, double } %b
}

define ptr @next(ptr %x) {
  %v = load double, ptr %x
  %sq = fmul double %v, %v
  %big = fcmp ogt double %sq, 1.0
  %p = getelementptr double, ptr %x, i64 1
  %r = select i1 %big, ptr %p, ptr %x
  ret ptr %r
}

define double @marked(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

declare double @declared(double)

define void @site(ptr %x, ptr %y, ptr %dy, i32 %n, double %a) {
; TWICE: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call of wave gives its accuracy target twice, each time after poseidon_tau; give it once{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"poseidon_tau", double 1.0e-4, ptr %x, ptr %y, i32 %n, metadata !"poseidon_tau", double 1.0e-4) ; TWICE
; TWICELIST: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call of wave gives its accuracy target twice, each time after poseidon_tau; give it once{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"poseidon_tau", double 1.0e-4, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y, ptr %dy, i32 %n, metadata !"poseidon_tau", double 1.0e-4) ; TWICELIST
; NONCONST: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: the accuracy target of wave must be a compile-time floating-point constant (a literal, a macro or a constant expression){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"poseidon_tau", double %a, ptr %x, ptr %y, i32 %n) ; NONCONST
; NOTFP: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: the accuracy target of wave must be a compile-time floating-point constant (a literal, a macro or a constant expression){{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"poseidon_tau", ptr %x, ptr %y, i32 %n) ; NOTFP
; NOVALUE: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: poseidon_tau without a value{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, ptr %x, ptr %y, i32 %n, metadata !"poseidon_tau") ; NOVALUE
; FEW: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call passes 2 argument(s) to wave, which takes 3, and none of them is an activity marker; pass wave's own arguments, or an explicit list that puts enzyme_dup before each pointer and its shadow after it, or enzyme_const before it{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, ptr %x, ptr %y) ; FEW
; UNMARKED: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: parameter 1 of wave is a pointer without an activity marker in an explicit list; put enzyme_dup before it and its shadow after it, or enzyme_const before it{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_const", ptr %x, ptr %y, ptr %dy, i32 %n) ; UNMARKED
; DANGLING: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: activity marker without an argument{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const") ; DANGLING
; NOSHADOW: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: parameter 1 of wave is marked as duplicated and its shadow does not follow it{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_const", ptr %x, metadata !"enzyme_dup", ptr %y) ; NOSHADOW
; MORE: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: more arguments than wave has parameters{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %y, i32 %n, i32 %n) ; MORE
; FEWER: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: decoded 2 argument(s) for wave, which takes 3{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %y) ; FEWER
; UNKNOWN: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: unsupported Poseidon annotation argument enzyme_unknown{{$}}
  call void (ptr, ...) @__poseidon_optimize(ptr @wave, metadata !"enzyme_unknown", ptr %x, ptr %y, i32 %n) ; UNKNOWN
; MADESHADOW: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: poseidon_shadow on parameter 1 of damp, which is not a pointer{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr @damp, metadata !"enzyme_const", ptr %x, metadata !"poseidon_shadow", double %a) ; MADESHADOW
; TYPELIST: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call passes damp arguments of other types than it takes{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr @damp, metadata !"enzyme_const", ptr %x, i32 2) ; TYPELIST
; TYPE: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call passes damp arguments of other types than it takes, and none of them is an activity marker; pass its own arguments{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr @damp, ptr %x, i32 2) ; TYPE
; VALUE: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: this call uses the value of wave as another type than it returns; give the call wave's return type{{$}}
  %r = call double (ptr, ...) @__poseidon_optimize.f64(ptr @wave, ptr %x, ptr %y, i32 %n) ; VALUE
  store double %r, ptr %y ; VALUE
; PAIR: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: pair returns a value that is not an integer, half, bfloat, float or double, so this call cannot be a Poseidon site{{$}}
  call { double, double } (ptr, ...) @__poseidon_optimize.pair(ptr @pair, double %a) ; PAIR
; PAIRLIST: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: pair returns a pointer or a struct, so this call cannot be a Poseidon site{{$}}
  call { double, double } (ptr, ...) @__poseidon_optimize.pair(ptr @pair, metadata !"enzyme_out", double %a) ; PAIRLIST
; POINTER: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: next returns a pointer or a struct, so this call cannot be a Poseidon site{{$}}
  call ptr (ptr, ...) @__poseidon_optimize.ptr(ptr @next, metadata !"enzyme_dup", ptr %x, ptr %y) ; POINTER
; UNKNOWNBODY: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: failed to find the annotated function in ptr %x{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr %x, double %a) ; UNKNOWNBODY
; NOBODY: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: declared has no body in this translation unit, so this call cannot be a Poseidon site{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr @declared, double %a) ; NOBODY
; MARKED: error: <unknown>:0:0: in function site void (ptr, ptr, ptr, i32, double): Poseidon: marked carries poseidon_optimize, so every call of it is already a site; remove this __poseidon_optimize or the annotation{{$}}
  call double (ptr, ...) @__poseidon_optimize.f64(ptr @marked, double %a) ; MARKED
  ret void
}

declare void @__poseidon_optimize(ptr, ...)
declare double @__poseidon_optimize.f64(ptr, ...)
declare { double, double } @__poseidon_optimize.pair(ptr, ...)
declare ptr @__poseidon_optimize.ptr(ptr, ...)
