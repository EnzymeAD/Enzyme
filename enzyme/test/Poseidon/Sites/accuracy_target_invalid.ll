; DEFINE: %{opt} = %opt %newLoadEnzyme -passes="poseidon" -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-cache=%t/c -disable-output
; DEFINE: %{check} = 2>&1 | FileCheck %s --implicit-check-not=error: --implicit-check-not=warning:
; RUN: rm -rf %t && split-file %s %t
; RUN: sed 's/@TAU@/0.000000e+00/' %t/annotated.ll | not %{opt} %{check} --check-prefix=ANNOTATED -DV=0
; RUN: sed 's/@TAU@/-1.000000e-06/' %t/annotated.ll | not %{opt} %{check} --check-prefix=ANNOTATED -DV=-1e-06
; RUN: sed 's/@TAU@/0x7FF8000000000000/' %t/annotated.ll | not %{opt} %{check} --check-prefix=ANNOTATED -DV=nan
; RUN: sed 's/@TAU@/0.000000e+00/' %t/marker.ll | not %{opt} %{check} --check-prefix=MARKER -DV=0
; RUN: sed 's/@TAU@/-1.000000e-06/' %t/marker.ll | not %{opt} %{check} --check-prefix=MARKER -DV=-1e-06
; RUN: sed 's/@TAU@/0x7FF8000000000000/' %t/marker.ll | not %{opt} %{check} --check-prefix=MARKER -DV=nan
; RUN: sed 's/@TAU@/0.000000e+00/' %t/explicit.ll | not %{opt} %{check} --check-prefix=MARKER -DV=0
; RUN: sed 's/@TAU@/-1.000000e-06/' %t/explicit.ll | not %{opt} %{check} --check-prefix=MARKER -DV=-1e-06
; RUN: sed 's/@TAU@/0x7FF8000000000000/' %t/explicit.ll | not %{opt} %{check} --check-prefix=MARKER -DV=nan

; An accuracy target of 0, a negative one or NaN is an error at its site in
; every form a site takes: an annotation, and a marker call's poseidon_tau
; after an explicit or an automatic list. One form per module, as the opt of
; LLVM 21 and 22 stops at the first error.

; ANNOTATED: error: <unknown>:0:0: in function annotated double (double): Poseidon: annotated carries the accuracy target [[V]], which is not a positive finite number
; MARKER: error: <unknown>:0:0: in function site double (double): Poseidon: the accuracy target [[V]] of body is not a positive finite number

;--- annotated.ll
@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.file = private unnamed_addr constant [7 x i8] c"tau.cc\00", section "llvm.metadata"
@.tau = private unnamed_addr constant { double } { double @TAU@ }, section "llvm.metadata"
@llvm.global.annotations = appending global [1 x { ptr, ptr, ptr, i32, ptr }] [{ ptr, ptr, ptr, i32, ptr } { ptr @annotated, ptr @.str, ptr @.file, i32 1, ptr @.tau }], section "llvm.metadata"

define double @annotated(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

;--- marker.ll
define double @body(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

define double @site(double %x) {
  %r = call double (ptr, ...) @__poseidon_optimize(ptr @body, double %x, metadata !"poseidon_tau", double @TAU@)
  ret double %r
}

declare double @__poseidon_optimize(ptr, ...)

;--- explicit.ll
define double @body(double %x) {
  %r = fmul double %x, %x
  ret double %r
}

define double @site(double %x) {
  %r = call double (ptr, ...) @__poseidon_optimize(ptr @body, metadata !"enzyme_out", double %x, metadata !"poseidon_tau", double @TAU@)
  ret double %r
}

declare double @__poseidon_optimize(ptr, ...)
