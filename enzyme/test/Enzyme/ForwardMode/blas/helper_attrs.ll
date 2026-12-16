; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; Verifies function and parameter attributes on BLAS helpers, recursive
; TriRankKUpdate helpers, cuBLAS out-of-place MatAxpby, and callIfBlasCond
; wrappers under runtime activity.

declare double @cblas_ddot(i32, ptr, i32, ptr, i32)
declare void @cblas_dlacpy(i32, i32, i32, i32, ptr, i32, ptr, i32)
declare void @dpotrf_(ptr, ptr, ptr, ptr, ptr, i64)
declare void @cblas_dtrmm(i32, i32, i32, i32, i32, i32, i32, double, ptr, i32, ptr, i32)
declare i32 @cublasDtrmm_v2(ptr, i32, i32, i32, i32, i32, i32, ptr, ptr, i32, ptr, i32, ptr, i32)
declare double @__enzyme_fwddiff(...)
declare void @__enzyme_autodiff(...)

define double @f_dot(i32 %n, ptr %x, ptr %y) {
entry:
  %r = call double @cblas_ddot(i32 %n, ptr %x, i32 1, ptr %y, i32 1)
  ret double %r
}

define double @test_dot_rt(i32 %n, ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @f_dot, metadata !"enzyme_runtime_activity", i32 %n, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret double %r
}

define void @f_lacpy(i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_dlacpy(i32 102, i32 122, i32 %m, i32 %n, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @test_lacpy_rt(i32 %m, i32 %n, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @f_lacpy, metadata !"enzyme_runtime_activity", i32 %m, i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define void @f_potrf(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info) {
entry:
  call void @dpotrf_(ptr %uplo, ptr %n, ptr %A, ptr %lda, ptr %info, i64 1)
  ret void
}

define void @test_potrf(ptr %uplo, ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %info) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @f_potrf, metadata !"enzyme_const", ptr %uplo, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %info)
  ret void
}

define void @f_trmm(i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb) {
entry:
  call void @cblas_dtrmm(i32 102, i32 141, i32 122, i32 111, i32 131, i32 %m, i32 %n, double %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb)
  ret void
}

define void @test_trmm_fwd(i32 %m, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @f_trmm, i32 %m, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define void @test_trmm_rev(i32 %m, i32 %n, double %alpha, ptr %A, ptr %dA, i32 %lda, ptr %B, ptr %dB, i32 %ldb) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_trmm, i32 %m, i32 %n, metadata !"enzyme_const", double %alpha, metadata !"enzyme_dup", ptr %A, ptr %dA, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb)
  ret void
}

define i32 @f_cublas_trmm_oop(ptr %h, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc) {
entry:
  %r = call i32 @cublasDtrmm_v2(ptr %h, i32 0, i32 0, i32 0, i32 0, i32 %m, i32 %n, ptr %alpha, ptr %A, i32 %lda, ptr %B, i32 %ldb, ptr %C, i32 %ldc)
  ret i32 %r
}

define void @test_cublas_trmm_oop(ptr %h, i32 %m, i32 %n, ptr %alpha, ptr %dalpha, ptr %A, i32 %lda, ptr %B, ptr %dB, i32 %ldb, ptr %C, ptr %dC, i32 %ldc) {
entry:
  call double (...) @__enzyme_fwddiff(ptr @f_cublas_trmm_oop, metadata !"enzyme_const", ptr %h, i32 %m, i32 %n, metadata !"enzyme_dup", ptr %alpha, ptr %dalpha, metadata !"enzyme_const", ptr %A, i32 %lda, metadata !"enzyme_dup", ptr %B, ptr %dB, i32 %ldb, metadata !"enzyme_dup", ptr %C, ptr %dC, i32 %ldc)
  ret void
}

; CHECK: ; Function Attrs: alwaysinline {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind readonly willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: read\))}}
; CHECK-NEXT: define internal double @__enzyme_if_cond_cblas_ddot_i1_i32_p0_i32_p0_i32_f64(i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_if_cond_cblas_dlacpy_i1_i32_i32_i32_i32_p0_i32_p0_i32(i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture|captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_mat_zero_cblas_d_i32_i32_i32_i32_p0_i32(i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture writeonly|noalias writeonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_if_cond___enzyme_mat_zero_cblas_d_i32_i32_i32_i32_p0_i32_i1_i32_i32_i32_i32_p0_i32(i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture writeonly|noalias writeonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(argmemonly.*mustprogress nofree norecurse nosync nounwind willreturn|mustprogress nofree norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_potrf_fwd_d__p0_p0_p0_p0_p0_p0_p0(ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(noalias nocapture|noalias captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(inaccessiblemem_or_argmemonly.*mustprogress norecurse nosync nounwind willreturn|mustprogress norecurse nosync nounwind willreturn.*memory\(argmem: readwrite, inaccessiblemem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_tri_matmul_add_cblas_d_i32_i32_i32_i32_i32_i32_i32_f64_p0_i32_p0_i32_p0_i32(i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, double %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture|noalias captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: {{.*(argmemonly.*mustprogress nofree noinline norecurse nosync nounwind willreturn|mustprogress nofree noinline norecurse nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_tri_rank_k_blk_cblas_d_i32_i1_i1_i1_i32_i32_f64_p0_i32_i32_p0_i32_i32_p0_i32_i32_i32_i32(i32 %{{[0-9]+}}, i1 %{{[0-9]+}}, i1 %{{[0-9]+}}, i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, double %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture|noalias captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}})

; CHECK: ; Function Attrs: {{.*(argmemonly.*mustprogress nofree nosync nounwind willreturn|mustprogress nofree nosync nounwind willreturn.*memory\(argmem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_tri_rank_k_rec_cblas_d_i32_i1_i1_i1_i32_i32_f64_p0_i32_i32_p0_i32_i32_p0_i32_i32_i32_i32(i32 %{{[0-9]+}}, i1 %{{[0-9]+}}, i1 %{{[0-9]+}}, i1 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, double %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture|noalias captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(noalias nocapture|noalias captures\(none\))}} %{{[0-9]+}})

; CHECK: ; Function Attrs: alwaysinline {{.*(inaccessiblemem_or_argmemonly.*mustprogress nofree norecurse nounwind willreturn|mustprogress nofree norecurse nounwind willreturn.*memory\(argmem: readwrite, inaccessiblemem: readwrite\))}}
; CHECK-NEXT: define internal void @__enzyme_mat_axpby_cublasD_v2_p0_i32_i32_p0_p0_i32_p0_p0_i32_p0_i32(ptr %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, ptr {{(nocapture readonly|readonly captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}}, ptr {{(nocapture|captures\(none\))}} %{{[0-9]+}}, i32 %{{[0-9]+}})
