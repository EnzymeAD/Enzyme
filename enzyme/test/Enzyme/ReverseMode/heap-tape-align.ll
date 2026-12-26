; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=4 -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=DEFAULT
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-max-tape-fields=4 -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL

; Heap-allocated tapes come from malloc (or CustomAllocator), so stores into
; and loads from them must not exceed 8-byte alignment even when the tape holds
; over-aligned vector types (e.g. <8 x double>, ABI alignment 64).

declare <8 x double> @llvm.sin.v8f64(<8 x double>)

; 1. Single-element unwrapped large heap tape (-enzyme-max-tape-fields=4).
define void @f_single(ptr %x) noinline {
entry:
  %a = load <8 x double>, ptr %x, align 8
  %s = call <8 x double> @llvm.sin.v8f64(<8 x double> %a)
  store <8 x double> %s, ptr %x, align 8
  ret void
}

define void @g_single(ptr %x) {
entry:
  call void @f_single(ptr %x)
  call void @f_single(ptr %x)
  ret void
}

; 2. Mixed-alignment struct heap tape: { <8 x double>, i1 }.
;    The i1 store keeps align 1; the vector store and struct load are capped at
;    align 8.
define void @f_mixed(ptr %x, ptr %bp) noinline {
entry:
  %b = load i8, ptr %bp, align 1
  %a = load <8 x double>, ptr %x, align 8
  %s = call <8 x double> @llvm.sin.v8f64(<8 x double> %a)
  %cond = icmp ne i8 %b, 0
  %res = select i1 %cond, <8 x double> %s, <8 x double> %a
  store <8 x double> %res, ptr %x, align 8
  store i8 0, ptr %bp, align 1
  ret void
}

define void @g_mixed(ptr %x, ptr %bp) {
entry:
  call void @f_mixed(ptr %x, ptr %bp)
  call void @f_mixed(ptr %x, ptr %bp)
  ret void
}

; 3. Recursive function with a vector cached value (exercises heap tape stores,
;    tapeByRef loads with -enzyme-max-tape-fields=4, and deferred subcall
;    tapeld loads with default flags).
define double @rec_vec(ptr %x, i32 %n) noinline {
entry:
  %c = icmp sgt i32 %n, 0
  br i1 %c, label %recurse, label %base

recurse:
  %a = load <8 x double>, ptr %x, align 8
  %s = call <8 x double> @llvm.sin.v8f64(<8 x double> %a)
  store <8 x double> %s, ptr %x, align 8
  %n1 = sub i32 %n, 1
  %r = call double @rec_vec(ptr %x, i32 %n1)
  %a0 = extractelement <8 x double> %a, i32 0
  %out = fmul double %r, %a0
  ret double %out

base:
  ret double 1.000000e+00
}

define double @call_rec(ptr %x, i32 %n) {
entry:
  %r = call double @rec_vec(ptr %x, i32 %n)
  %sq = fmul double %r, %r
  ret double %sq
}

; 4. Anonymous split mode (ReverseModeGradient and ForwardModeSplit).
define void @anon_vec(ptr %x) noinline {
entry:
  %a = load <8 x double>, ptr %x, align 8
  %s = call <8 x double> @llvm.sin.v8f64(<8 x double> %a)
  store <8 x double> %s, ptr %x, align 8
  ret void
}

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_fwdsplit(...)
declare i32 @printf(ptr, ...)

@fmt = private constant [16 x i8] c"%f %f %f %f %f\0A\00"

define void @test_single(ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @g_single, ptr %x, ptr %dx)
  ret void
}

define void @test_mixed(ptr %x, ptr %dx, ptr %bp) {
entry:
  call void (...) @__enzyme_autodiff(ptr @g_mixed, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %bp)
  ret void
}

define void @test_rec(ptr %x, ptr %dx, i32 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @call_rec, ptr %x, ptr %dx, i32 %n)
  ret void
}

define void @test_anon_rev(ptr %x, ptr %dx) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @anon_vec, ptr %x, ptr %dx)
  call void (...) @__enzyme_reverse(ptr @anon_vec, ptr %x, ptr %dx, ptr %t)
  ret void
}

define void @test_anon_fwd(ptr %x, ptr %dx) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @anon_vec, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx)
  call void (...) @__enzyme_fwdsplit(ptr @anon_vec, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %t)
  ret void
}

define i32 @main() {
entry:
  %x1 = alloca <8 x double>, align 8
  %dx1 = alloca <8 x double>, align 8
  store <8 x double> <double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1>, ptr %x1, align 8
  store <8 x double> <double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0>, ptr %dx1, align 8
  call void @test_single(ptr %x1, ptr %dx1)
  %r1 = load double, ptr %dx1, align 8

  %x2 = alloca <8 x double>, align 8
  %dx2 = alloca <8 x double>, align 8
  %bp = alloca i8, align 1
  store <8 x double> <double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1>, ptr %x2, align 8
  store <8 x double> <double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0>, ptr %dx2, align 8
  store i8 1, ptr %bp, align 1
  call void @test_mixed(ptr %x2, ptr %dx2, ptr %bp)
  %r2 = load double, ptr %dx2, align 8

  %x3 = alloca <8 x double>, align 8
  %dx3 = alloca <8 x double>, align 8
  store <8 x double> <double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1>, ptr %x3, align 8
  store <8 x double> <double 0.0e+0, double 0.0e+0, double 0.0e+0, double 0.0e+0, double 0.0e+0, double 0.0e+0, double 0.0e+0, double 0.0e+0>, ptr %dx3, align 8
  call void @test_rec(ptr %x3, ptr %dx3, i32 2)
  %r3 = load double, ptr %dx3, align 8

  %x4 = alloca <8 x double>, align 8
  %dx4 = alloca <8 x double>, align 8
  store <8 x double> <double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1>, ptr %x4, align 8
  store <8 x double> <double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0>, ptr %dx4, align 8
  call void @test_anon_rev(ptr %x4, ptr %dx4)
  %r4 = load double, ptr %dx4, align 8

  %x5 = alloca <8 x double>, align 8
  %dx5 = alloca <8 x double>, align 8
  store <8 x double> <double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1, double 5.0e-1>, ptr %x5, align 8
  store <8 x double> <double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0, double 1.0e+0>, ptr %dx5, align 8
  call void @test_anon_fwd(ptr %x5, ptr %dx5)
  %r5 = load double, ptr %dx5, align 8

  call i32 (ptr, ...) @printf(ptr @fmt, double %r1, double %r2, double %r3, double %r4, double %r5)
  ret i32 0
}

; d/dx (x * sin(x))^2 at x = 0.5 is 2 * x * sin(x) * (sin(x) + x * cos(x)) = 0.440217.
; EVAL: 0.778644 0.877583 0.440217 0.877583 0.877583

; CHECK-LABEL: define internal ptr @augmented_f_single(
; CHECK: %[[mem1:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 64)
; CHECK: store <8 x double> %a, ptr %[[mem1]], align 8

; CHECK-LABEL: define internal void @diffef_single.{{[0-9]+}}(
; CHECK: %a = load <8 x double>, ptr %tapeArg, align 8

; CHECK-LABEL: define internal ptr @augmented_f_mixed(
; CHECK: %[[mem2:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 128)
; CHECK: store <8 x double> %a, ptr %[[mem2]], align 8
; CHECK: store i1 %cond, ptr %{{.+}}, align 1

; CHECK-LABEL: define internal void @diffef_mixed.{{[0-9]+}}(
; CHECK: %truetape = load { <8 x double>, i1 }, ptr %tapeArg, align 8

; CHECK-LABEL: define internal { ptr, double } @augmented_rec_vec(
; CHECK: %[[mem3:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 128)
; CHECK: store <8 x double> %a, ptr %{{.+}}, align 8

; CHECK-LABEL: define internal void @differec_vec(
; CHECK: %truetape = load { ptr, double, <8 x double> }, ptr %tapeArg, align 8

; CHECK-LABEL: define internal ptr @augmented_anon_vec(
; CHECK: %[[mem4:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 64)
; CHECK: store <8 x double> %a, ptr %[[mem4]], align 8

; CHECK-LABEL: define internal void @diffeanon_vec(
; CHECK: %a = load <8 x double>, ptr %tapeArg, align 8

; CHECK-LABEL: define internal void @fwddiffeanon_vec(
; CHECK: %a = load <8 x double>, ptr %tapeArg, align 8

; DEFAULT-LABEL: define internal void @diffecall_rec(
; DEFAULT: %tapeld = load { ptr, double, <8 x double> }, ptr %subcache, align 8

; DEFAULT-LABEL: define internal { ptr, double } @augmented_rec_vec(
; DEFAULT: %[[dmem3:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 128)
; DEFAULT: store <8 x double> %a, ptr %{{.+}}, align 8

; DEFAULT-LABEL: define internal void @differec_vec(
; DEFAULT: %tapeld = load { ptr, double, <8 x double> }, ptr %{{.+}}, align 8

; DEFAULT-LABEL: define internal ptr @augmented_anon_vec(
; DEFAULT: %[[dmem4:.+]] = {{(tail )?}}call {{.*}}ptr @malloc(i64 64)
; DEFAULT: store <8 x double> %a, ptr %[[dmem4]], align 8

; DEFAULT-LABEL: define internal void @diffeanon_vec(
; DEFAULT: %a = load <8 x double>, ptr %tapeArg, align 8

; DEFAULT-LABEL: define internal void @fwddiffeanon_vec(
; DEFAULT: %a = load <8 x double>, ptr %tapeArg, align 8
