; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC

; When a callee is differentiated in combined mode (ReverseModeCombined), its
; forward and reverse passes execute back-to-back inside a single call with no
; caller code in between. It must not inherit the caller's
; subsequent_calls_may_write or overwritten_args flags, which otherwise force
; redundant caching of read-only inputs inside nested split-mode calls.

@g = global double 2.000000e+00, align 8
@fmt = private unnamed_addr constant [6 x i8] c"%.2f\0A\00"

declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

define internal double @leaf(ptr nocapture readonly %x) noinline {
entry:
  %vx = load double, ptr %x, align 8
  %vg = load double, ptr @g, align 8
  %p = fmul double %vx, %vg
  ret double %p
}

; @leaf is called twice so it stays split inside @diffemid.
define internal double @mid(ptr nocapture readonly %x) noinline {
entry:
  %a = call double @leaf(ptr %x)
  %b = call double @leaf(ptr %x)
  %prod = fmul double %a, %b
  ret double %prod
}

; Passing %out as enzyme_dupnoneed makes the trailing store unnecessary, so
; @outer combines @mid even though CacheAnalysis records both
; subsequent_calls_may_write=true and overwritten_args[0]=true for the call.
define double @outer(ptr %x, ptr %out) {
entry:
  %r = call double @mid(ptr %x)
  store double 0.000000e+00, ptr %out, align 8
  ret double %r
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %out = alloca double, align 8
  %dout = alloca double, align 8
  store double 3.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %out, align 8
  store double 0.000000e+00, ptr %dout, align 8
  ; f(x) = (g * x)^2 = 4 * x^2 -> f'(3) = 24
  call double (...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dupnoneed", ptr %out, ptr %dout)
  %dxv = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %dxv)
  ret i32 0
}

; CHECK-NOT: @augmented_mid
; CHECK-LABEL: define internal {{.*}}@diffeouter(
; CHECK: call {{.*}}@diffemid(
; CHECK-LABEL: define internal {{(fastcc )?}}double @augmented_leaf(

; EXEC: 24.00
