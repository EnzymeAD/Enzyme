;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -S -enzyme-detect-readthrow=0 | FileCheck %s

; dsyrk	(	character 	UPLO,
; character 	TRANS,
; integer 	N,
; integer 	K,
; double precision 	ALPHA,
; double precision, dimension(lda,*) 	A,
; integer 	LDA,
; double precision 	BETA,
; double precision, dimension(ldc,*) 	C,
; integer 	LDC
; )

declare void @dpotrf_64_(i8* nocapture readonly, i64* nocapture readonly, i8* nocapture readonly, i64* nocapture readonly, i8* nocapture, i64)

define void @f(i8* %A) {
entry:
  %info = alloca i64, align 1
  %info_p = bitcast i64* %info to i8*
  %uplo = alloca i8, align 1
  %n = alloca i64, align 16
  %lda = alloca i64, align 16
  store i8 85, i8* %uplo, align 1
  store i64 4, i64* %n, align 16
  store i64 4, i64* %lda, align 16
  call void @dpotrf_64_(i8* %uplo, i64* %n, i8* %A, i64* %lda, i8* %info_p, i64 1) 
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %A, i8* %dA) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*)* @f, metadata !"enzyme_dup", i8* %A, i8* %dA)
  ret void
}

; CHECK: define internal void @diffef({{(ptr|i8\*)}} %A, {{(ptr|i8\*)}} %"A'")
; CHECK: entry:
; CHECK-NOT: @malloc
; CHECK:   alloca [4096 x double]
; CHECK:   call void @dpotrf_64_(

; CHECK: invertentry:
; CHECK-NOT: @malloc
; CHECK:   call void @dsymm_64_(
; CHECK:   call void @dtrsm_64_(
; CHECK:   call void @dgemm_64_(
; CHECK:   ret void
