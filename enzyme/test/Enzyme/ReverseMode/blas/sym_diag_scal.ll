; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The adjoint of the symmetric matrix of symv and symm is a rank-2 update of
; its stored triangle (syr2, syr2k), which adds to each diagonal entry twice
; what it is due. The diagonal is doubled before the update and halved after
; it, which needs no temporary.

declare void @cblas_dsymv(i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @cblas_dsymm(i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_symv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %x, double %beta, ptr noalias %y) {
entry:
  call void @cblas_dsymv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %x, i32 1, double %beta, ptr %y, i32 1)
  ret void
}

define void @f_symm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, double %beta, ptr noalias %C, i32 %ldc) {
entry:
  call void @cblas_dsymm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, i32 %ldc)
  ret void
}

define void @d_symv(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %x, double %beta, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_symv, i32 %layout, i32 %uplo, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", double %beta, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

define void @d_symm(i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, i32 %ldb, double %beta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_symm, i32 %layout, i32 %side, i32 %uplo, i32 %m, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_const", ptr %B, i32 %ldb, metadata !"enzyme_const", double %beta, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

; CHECK-LABEL: define internal void @diffef_symv(
; CHECK: invertentry:
; CHECK-NEXT: %[[INC0:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %n, double 2.000000e+00, ptr %"A'", i32 %[[INC0]])
; CHECK-NEXT: call void @cblas_dsyr2(i32 %layout, i32 %uplo, i32 %n, double %alpha, ptr %x, i32 1, ptr %"y'", i32 1, ptr %"A'", i32 %lda)
; CHECK-NEXT: %[[INC1:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %n, double 5.000000e-01, ptr %"A'", i32 %[[INC1]])
; CHECK-NOT: @malloc

; CHECK-LABEL: define internal void @diffef_symm(
; CHECK: invertentry:
; CHECK: %[[K0:.+]] = select i1 %{{.+}}, i32 %m, i32 %n
; CHECK-NEXT: %[[INC0:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %[[K0]], double 2.000000e+00, ptr %"A'", i32 %[[INC0]])
; CHECK: call void @cblas_dsyr2k(i32 %layout, i32 %uplo, i32 %{{.+}}, i32 %{{.+}}, i32 %{{.+}}, double %alpha, ptr %B, i32 %ldb, ptr %"C'", i32 %ldc, double 1.000000e+00, ptr %"A'", i32 %lda)
; CHECK: %[[K1:.+]] = select i1 %{{.+}}, i32 %m, i32 %n
; CHECK-NEXT: %[[INC1:.+]] = add i32 %lda, 1
; CHECK-NEXT: call void @cblas_dscal(i32 %[[K1]], double 5.000000e-01, ptr %"A'", i32 %[[INC1]])
; CHECK-NOT: @malloc
