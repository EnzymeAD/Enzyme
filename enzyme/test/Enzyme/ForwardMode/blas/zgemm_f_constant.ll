; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -enzyme-detect-readthrow=0 | FileCheck %s

; Forward mode of complex gemm: the second BLAS call accumulates into the shadow
; of C with beta = 1. For complex types the constant one must be {1.0, 0.0},
; not the splat {1.0, 1.0} (which would scale the accumulated tangent by 1 + im).

declare void @zgemm_64_(ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr nocapture readonly, ptr, ptr nocapture readonly, ptr, ptr nocapture readonly, ptr nocapture readonly, ptr, ptr nocapture readonly, i64, i64)

define void @f(ptr %C, ptr %A, ptr %B) {
entry:
  %transa = alloca i8, align 1
  %transb = alloca i8, align 1
  %m = alloca i64, align 16
  %n = alloca i64, align 16
  %k = alloca i64, align 16
  %alpha = alloca <2 x double>, align 16
  %lda = alloca i64, align 16
  %ldb = alloca i64, align 16
  %beta = alloca <2 x double>, align 16
  %ldc = alloca i64, align 16
  store i8 78, ptr %transa, align 1
  store i8 78, ptr %transb, align 1
  store i64 4, ptr %m, align 16
  store i64 4, ptr %n, align 16
  store i64 8, ptr %k, align 16
  store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %alpha, align 16
  store i64 4, ptr %lda, align 16
  store i64 8, ptr %ldb, align 16
  store <2 x double> zeroinitializer, ptr %beta, align 16
  store i64 4, ptr %ldc, align 16
  call void @zgemm_64_(ptr %transa, ptr %transb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @active(ptr %C, ptr %dC, ptr %A, ptr %dA, ptr %B, ptr %dB) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB)
  ret void
}

; The A * dB term uses the primal beta; the dA * B term must then accumulate with
; beta = {1.0, 0.0}.
; CHECK: call void @zgemm_64_(ptr %transa, ptr %transb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %"B'", ptr %ldb, ptr %beta, ptr %"C'", ptr %ldc, i64 1, i64 1)
; CHECK-NEXT: store <2 x double> <double 1.000000e+00, double 0.000000e+00>, ptr %[[one:.+]], align 16
; CHECK-NEXT: call void @zgemm_64_(ptr %transa, ptr %transb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %"A'", ptr %lda, ptr %B, ptr %ldb, ptr %[[one]], ptr %"C'", ptr %ldc, i64 1, i64 1)
