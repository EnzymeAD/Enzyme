; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; 1. Verify lookup_with_layout widens LP64 (i32) leading dimensions and indices
;    to pointer index width (i64) so large matrices (>2^31 elements) do not
;    overflow i32 address arithmetic.
; 2. Verify attributeBLAS annotates packed-matrix (ArgType::ap) arguments on
;    spmv declarations with nocapture readonly.

declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @dspmv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)
declare void @__enzyme_autodiff(...)

define void @f_gemm_dyn(i32 %m, i32 %n, i32 %k, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc) {
entry:
  call void @cblas_dgemm(i32 102, i32 111, i32 111, i32 %m, i32 %n, i32 %k, double 1.0, ptr %A, i32 %lda, ptr %B, i32 %ldb, double 0.0, ptr %C, i32 %ldc)
  ret void
}

define void @test_gemm_dyn(i32 %m, i32 %n, i32 %k, ptr %A, ptr %dA, i32 %lda, ptr %B, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_gemm_dyn, i32 %m, i32 %n, i32 %k, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_const", ptr %B, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

define void @f_spmv(ptr %uplo, ptr %n, ptr %alpha, ptr %ap, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy) {
entry:
  call void @dspmv_(ptr %uplo, ptr %n, ptr %alpha, ptr %ap, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  ret void
}

define void @test_spmv(ptr %uplo, ptr %n, ptr %alpha, ptr %ap, ptr %dap, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %dy, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_spmv, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %alpha, metadata !"enzyme_dup", ptr %ap, ptr %dap, metadata !"enzyme_const", ptr %x, metadata !"enzyme_const", ptr %incx, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %incy)
  ret void
}

; CHECK: declare void @dspmv_(ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", ptr {{(nocapture readonly|readonly captures\(none\))}}, ptr {{(nocapture|captures\(none\))}}, ptr {{(nocapture readonly|readonly captures\(none\))}} "enzyme_inactive", i64{{.*}})

; CHECK-LABEL: define internal void @diffef_gemm_dyn(
; CHECK: zero.i:
; CHECK-NEXT: %zero.j.i = phi i32 [ 0, %work.i ], [ %zero.next.i, %zero.i ]
; CHECK-NEXT: %[[LDC64:.+]] = sext i32 %ldc to i64
; CHECK-NEXT: %[[J64:.+]] = sext i32 %zero.j.i to i64
; CHECK-NEXT: %[[OFF:.+]] = mul i64 %[[J64]], %[[LDC64]]
; CHECK-NEXT: %[[GEP:.+]] = getelementptr double, ptr %"C'", i64 %[[OFF]]
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr %[[GEP]], i8 0, i64 %{{.+}}, i1 false)
; CHECK-NEXT: %zero.next.i = add nuw nsw i32 %zero.j.i, 1
; CHECK-NEXT: %[[DONE:.+]] = icmp eq i32 %zero.next.i, %eff.outer.y.i
; CHECK-NEXT: br i1 %[[DONE]], label %zero.end.i, label %zero.i
