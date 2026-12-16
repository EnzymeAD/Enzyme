; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-print-diffuse -S 2>&1 | FileCheck %s

; Forward-only BLAS patterns (such as cuBLAS trmm_oop) have no reverse-mode
; rule, so BlasDiffUse must skip them and fall through to general call analysis
; rather than unconditionally returning false for their operands.

define i32 @cublasDtrmm_v2(ptr %h, i32 %side, i32 %uplo, i32 %trans, i32 %diag, i32 %m, i32 %n, ptr readonly noalias %alpha, ptr readonly noalias %A, i32 %lda, ptr readonly noalias %B, i32 %ldb, ptr writeonly noalias %C, i32 %ldc) noinline {
entry:
  %a = load double, ptr %A, align 8
  %b = load double, ptr %B, align 8
  %mf = sitofp i32 %m to double
  %p1 = fmul double %a, %b
  %p2 = fmul double %p1, %mf
  store double %p2, ptr %C, align 8
  ret i32 0
}

define double @f(ptr noalias %h, ptr noalias %mp, ptr noalias %A, ptr noalias %B) {
entry:
  %C = alloca double, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %nsum, %loop ]
  %m = load i32, ptr %mp, align 4
  %st = call i32 @cublasDtrmm_v2(ptr %h, i32 0, i32 0, i32 0, i32 0, i32 %m, i32 1, ptr null, ptr %A, i32 1, ptr %B, i32 1, ptr %C, i32 1)
  store i32 0, ptr %mp, align 4
  %r = load double, ptr %C, align 8
  %nsum = fadd double %sum, %r
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, 4
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %nsum
}

declare void @__enzyme_autodiff(...)

define void @df(ptr %h, ptr %mp, ptr %A, ptr %dA, ptr %B, ptr %dB) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %h, metadata !"enzyme_const", ptr %mp, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_dup", ptr %B, ptr %dB)
  ret void
}

; CHECK: Need direct primal(ReverseModeCombined) of   %m = load i32, ptr %mp, align 4 in reverse from fallback   %st = call i32 @cublasDtrmm_v2(
