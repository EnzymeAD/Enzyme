; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-pack" -S | FileCheck %s; fi

; The pre-link defines the shadow of a global that other object files can see
; when the global's initializer gives it a nonzero shadow: integers keep their
; value and floating-point values become zero. Other object files only give the
; shadow a zero-initialized common symbol, which this definition overrides.

@mixed = global { i32, double, [2 x i64] } { i32 5, double 2.0, [2 x i64] [i64 7, i64 0] }, align 8
@floats = global [2 x double] [double 1.0, double 2.0], align 8
@chars = global [4 x i8] c"abcd", align 1
@ptr = global ptr @floats, align 8
@local = internal global i32 3
@weak = weak global i32 3
@defined = global i32 3
@defined_shadow = global i32 0

; CHECK: @defined_shadow = global i32 0
; CHECK: @mixed_shadow = global { i32, double, [2 x i64] } { i32 5, double 0.000000e+00, [2 x i64] [i64 7, i64 0] }, align 8
; CHECK-NOT: @floats_shadow =
; CHECK-NOT: @chars_shadow =
; CHECK-NOT: @ptr_shadow =
; CHECK-NOT: @local_shadow =
; CHECK-NOT: @weak_shadow =
; CHECK-NOT: _shadow_shadow
; CHECK: @llvm.compiler.used = appending global {{.*}}@mixed_shadow
