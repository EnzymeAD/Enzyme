; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Test FrobInnerProd / getorInsertInnerProd across:
; 1. cuBLAS v2 (cublasDgemm_v2 -> cublasDdot_v2 with handle + result pointer)
; 2. Legacy cuBLAS (cublasDgemm -> cublasDdot with handle returning double)
; 3. Rectangular CBLAS RowMajor (MatLD = n, inner = n, outer = m)
; 4. Fortran + Julia ejl renaming + i64 julia_decl pointer arguments
; All in one module to also verify no __enzyme_inner_prod* symbol collisions.

declare i32 @cublasDgemm_v2(ptr, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare i32 @cublasDgemm(ptr, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, ptr, i32)
declare void @cblas_dgemm(i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32, double, ptr, i32)
declare void @dgemm_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64, i64)
declare void @"ejlstr$dgemm_64_$test"(ptr, ptr, ptr, ptr, ptr, ptr, i64, ptr, i64, ptr, ptr, i64, ptr, i64, i64) "enzyme_math"="dgemm_64_"

declare void @__enzyme_autodiff(...)
declare double @__enzyme_autodiff_d(...)

; 1. cuBLAS v2 active alpha & beta
define void @f_cublas_v2(ptr %h, i32 %m, i32 %n, i32 %k, ptr noalias %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %beta, ptr noalias %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDgemm_v2(ptr %h, i32 0, i32 0, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %C, i32 %ldc)
  ret void
}

define void @active_cublas_v2(ptr %h, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %dalpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %dbeta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_v2, metadata !"enzyme_const", ptr %h, i32 %m, i32 %n, i32 %k, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_const", ptr %B, i32 %ldb, metadata !"enzyme_dup", ptr %beta, ptr %dbeta, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

; 2. Legacy cuBLAS active alpha
define void @f_cublas_legacy(ptr %h, i32 %m, i32 %n, i32 %k, ptr noalias %alpha, ptr noalias %A, i32 %lda, ptr noalias %B, i32 %ldb, ptr noalias %beta, ptr noalias %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDgemm(ptr %h, i32 0, i32 0, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %C, i32 %ldc)
  ret void
}

define void @active_cublas_legacy(ptr %h, i32 %m, i32 %n, i32 %k, ptr %alpha, ptr %dalpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %beta, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cublas_legacy, metadata !"enzyme_const", ptr %h, i32 %m, i32 %n, i32 %k, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_const", ptr %B, i32 %ldb, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

; 3. Rectangular CBLAS RowMajor (m=2, n=5, k=3, ldb=7): T (k x n = 3 x 5) ld
;    must be 5 (n), loop inner length 5, outer trip count 3.
define void @f_cblas_rm(double %alpha, ptr noalias %A, ptr noalias %B, ptr noalias %C) {
entry:
  call void @cblas_dgemm(i32 101, i32 111, i32 111, i32 2, i32 5, i32 3, double %alpha, ptr %A, i32 3, ptr %B, i32 7, double 0.000000e+00, ptr %C, i32 7)
  ret void
}

define double @active_cblas_rm(double %alpha, ptr %A, ptr %B, ptr %C, ptr %dC) {
entry:
  %r = call double (...) @__enzyme_autodiff_d(ptr @f_cblas_rm, metadata !"enzyme_out", double %alpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %B, metadata !"enzyme_dup", ptr %C, ptr %dC)
  ret double %r
}

; 4. Fortran dgemm_ + Julia ejl i64 declaration in the same module
define void @f_fortran(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc) {
entry:
  call void @dgemm_(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @active_fortran(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %dalpha, ptr %A, ptr %lda, ptr %B, ptr %ldb, ptr %beta, ptr %C, ptr %dC, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_fortran, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %B, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %C, ptr %dC, metadata !"enzyme_const", ptr %ldc)
  ret void
}

define void @f_ejl(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %Ap, ptr %lda, ptr %Bp, ptr %ldb, ptr %beta, ptr %Cp, ptr %ldc) {
entry:
  %A = ptrtoint ptr %Ap to i64
  %B = ptrtoint ptr %Bp to i64
  %C = ptrtoint ptr %Cp to i64
  call void @"ejlstr$dgemm_64_$test"(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, i64 %A, ptr %lda, i64 %B, ptr %ldb, ptr %beta, i64 %C, ptr %ldc, i64 1, i64 1)
  ret void
}

define void @active_ejl(ptr %ta, ptr %tb, ptr %m, ptr %n, ptr %k, ptr %alpha, ptr %dalpha, ptr %Ap, ptr %lda, ptr %Bp, ptr %ldb, ptr %beta, ptr %Cp, ptr %dCp, ptr %ldc) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_ejl, metadata !"enzyme_const", ptr %ta, metadata !"enzyme_const", ptr %tb, metadata !"enzyme_const", ptr %m, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %Ap, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %Bp, metadata !"enzyme_const", ptr %ldb, metadata !"enzyme_const", ptr %beta, metadata !"enzyme_dup", ptr %Cp, ptr %dCp, metadata !"enzyme_const", ptr %ldc)
  ret void
}

; CHECK-LABEL: define internal void @diffef_cublas_v2(
; cuBLAS caches overwritten arguments and rule temporaries in device memory.
; CHECK-NOT: @malloc
; CHECK: call i32 @cudaMalloc(ptr %[[C_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[C_CACHE:.+]] = load ptr, ptr %[[C_SLOT]]
; CHECK: call void @cublasDgeam(ptr %h, i32 0, i32 0, i32 %m, i32 %n, ptr %byref.cache.one, ptr %C, i32 %ldc, ptr %byref.cache.zero, ptr %[[C_CACHE]], i32 %m, ptr %[[C_CACHE]], i32 %m)
; CHECK: call i32 @cudaMalloc(ptr %[[T_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[T_V2:.+]] = load ptr, ptr %[[T_SLOT]]
; CHECK: call void @cublasDdot_v2(ptr %h, i32 %mat.size.i, ptr %B, i32 1, ptr %[[T_V2]], i32 1, ptr %dot.res.i)
; CHECK-NEXT: %dot.val.i = load double, ptr %dot.res.i
; CHECK: call void @cublasDdot_v2(ptr %h, i32 %{{.+}}, ptr %A.i.i, i32 1, ptr %B.i.i, i32 1, ptr %dot.res.i)
; CHECK-NEXT: %dot.val{{[0-9]*}}.i = load double, ptr %dot.res.i
; CHECK: call i32 @cudaFree(ptr %[[T_V2]])
; CHECK: call void @cublasDdot_v2(ptr %h, i32 %{{.+}}, ptr %"C'", i32 1, ptr %[[C_CACHE]], i32 1, ptr %dot.res.i{{[0-9]*}})
; CHECK: call i32 @cudaFree(ptr %[[C_CACHE]])
; CHECK-NOT: @free

; CHECK: define internal double @__enzyme_inner_prodcublasD_v2(ptr %handle, i32 %blasm, i32 %blasn, ptr {{(nocapture readonly|readonly captures\(none\))}} %A, i32 %lda, ptr {{(nocapture readonly|readonly captures\(none\))}} %B) #[[CUBLAS_ATTR:[0-9]+]]

; CHECK-LABEL: define internal void @diffef_cublas_legacy(
; CHECK: call i32 @cudaMalloc(ptr %[[T_LEG_SLOT:.+]], i64 %{{.+}})
; CHECK-NEXT: %[[T_LEG:.+]] = load ptr, ptr %[[T_LEG_SLOT]]
; CHECK: call fast double @cublasDdot(ptr %h, i32 %mat.size.i, ptr %B, i32 1, ptr %[[T_LEG]], i32 1)
; CHECK: call fast double @cublasDdot(ptr %h, i32 %{{.+}}, ptr %A.i.i, i32 1, ptr %B.i.i, i32 1)
; CHECK: call i32 @cudaFree(ptr %[[T_LEG]])

; CHECK-LABEL: define internal { double } @diffef_cblas_rm(
; CHECK: call void @cblas_dgemm(i32 101, i32 112, i32 111, i32 3, i32 5, i32 2, double 1.000000e+00, ptr %{{.+}}, i32 3, ptr %{{.+}}, i32 7, double 0.000000e+00, ptr %[[T_RM:.+]], i32 5)
; CHECK: %A.i.i = getelementptr inbounds double, ptr %B, i64 %Aidx.i
; CHECK-NEXT: %B.i.i = getelementptr inbounds double, ptr %[[T_RM]], i64 %Bidx.i
; CHECK-NEXT: call fast double @cblas_ddot(i32 5, ptr {{(nocapture readonly |readonly captures\(none\) )?}}%A.i.i, i32 1, ptr {{(nocapture readonly |readonly captures\(none\) )?}}%B.i.i, i32 1)
; CHECK-NEXT: %Aidx.next.i = add nuw i64 %Aidx.i, 7
; CHECK-NEXT: %Bidx.next.i = add nuw i64 %Bidx.i, 5
; CHECK-NEXT: %iter.next.i = add i32 %iteration.i, 1
; CHECK: icmp eq i32 %iter.next.i, 3

; CHECK: define internal double @__enzyme_inner_prodcblas_d(i32 %layout, i32 %blasm, i32 %blasn, ptr {{(noalias nocapture readonly|noalias readonly captures\(none\))}} %A, i32 %lda, ptr {{(noalias nocapture readonly|noalias readonly captures\(none\))}} %B) #[[CPU_ATTR:[0-9]+]]

; CHECK-LABEL: define internal void @diffef_fortran(
; CHECK: call fast double @ddot_(ptr %{{.+}}, ptr %B, ptr %{{.+}}, ptr %{{.+}}, ptr %{{.+}})

; CHECK: define internal double @__enzyme_inner_prodd_(ptr {{(nocapture readonly|readonly captures\(none\))}} %blasm, ptr {{(nocapture readonly|readonly captures\(none\))}} %blasn, ptr {{(noalias nocapture readonly|noalias readonly captures\(none\))}} %A, ptr {{(nocapture readonly|readonly captures\(none\))}} %lda, ptr {{(noalias nocapture readonly|noalias readonly captures\(none\))}} %B) #[[CPU_ATTR]]

; CHECK-LABEL: define internal void @diffef_ejl(
; CHECK: call fast double @"ejlstr$ddot_64_$test"(

; CHECK: define internal double @__enzyme_inner_prodd_64__ejlstr_test(ptr {{(nocapture readonly|readonly captures\(none\))}} %blasm, ptr {{(nocapture readonly|readonly captures\(none\))}} %blasn, i64 %A, ptr {{(nocapture readonly|readonly captures\(none\))}} %lda, i64 %B) #[[EJL_ATTR:[0-9]+]]

; CHECK-DAG: attributes #[[CUBLAS_ATTR]] = { alwaysinline {{(inaccessiblemem_or_argmemonly )?}}mustprogress nofree norecurse nounwind willreturn{{( memory\(argmem: readwrite, inaccessiblemem: readwrite\))?}} }
; CHECK-DAG: attributes #[[CPU_ATTR]] = { alwaysinline {{(argmemonly )?}}mustprogress nofree norecurse nosync nounwind {{(readonly )?}}willreturn{{( memory\(argmem: read\))?}} }
; CHECK-DAG: attributes #[[EJL_ATTR]] = { alwaysinline mustprogress nofree norecurse nosync nounwind {{(readonly )?}}willreturn{{( memory\(read\))?}} }
