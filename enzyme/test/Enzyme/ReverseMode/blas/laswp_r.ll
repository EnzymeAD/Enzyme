; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare void @dlaswp_64_(ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @dlaswp_(ptr, ptr, ptr, ptr, ptr, ptr, ptr)
declare void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr, i64, ptr, ptr, ptr, i64, ptr) "enzyme_math"="dlaswp_64_"
declare void @cblas_dlaswp(i32, i32, ptr, i32, i32, i32, ptr, i32)
declare void @__enzyme_autodiff(...)

define void @f_real(ptr noalias %n, ptr noalias %A, ptr noalias %lda, ptr noalias %k1, ptr noalias %k2, ptr noalias %ipiv, ptr noalias %incx) {
entry:
  call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  ret void
}

define void @active_A(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @const_A(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_const", ptr %n, metadata !"enzyme_const", ptr %A, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @rtact_A(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_real, metadata !"enzyme_runtime_activity", metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

; The pivots and the increment are overwritten after the call.
define void @f_overwrite(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  store i64 1, ptr %ipiv, align 8
  store i64 1, ptr %incx, align 8
  ret void
}

define void @active_ow(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

; The pivots are 32-bit integers.
define void @f_overwrite32(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @dlaswp_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  store i32 1, ptr %ipiv, align 4
  ret void
}

define void @active_ow32(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_overwrite32, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

; Julia passes the matrix and the pivots as integers.
define void @f_julia(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  %Ai = ptrtoint ptr %A to i64
  %ipivi = ptrtoint ptr %ipiv to i64
  call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %Ai, ptr %lda, ptr %k1, ptr %k2, i64 %ipivi, ptr %incx)
  store i64 1, ptr %ipiv, align 8
  ret void
}

define void @active_julia(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_julia, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

define void @f_cblas(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx) {
entry:
  call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
  store i32 1, ptr %ipiv, align 4
  ret void
}

define void @active_cblas(i32 %layout, i32 %n, ptr %A, ptr %dA, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_cblas, metadata !"enzyme_const", i32 %layout, metadata !"enzyme_const", i32 %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", i32 %lda, metadata !"enzyme_const", i32 %k1, metadata !"enzyme_const", i32 %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", i32 %incx)
  ret void
}

; The call is in a function whose caller overwrites the pivots and the
; increment, so that the copies are passed from the forward to the reverse
; pass of that function.
define void @f_inner(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  ret void
}

define void @f_split(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void @f_inner(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
  store i64 1, ptr %ipiv, align 8
  store i64 1, ptr %incx, align 8
  ret void
}

define void @active_split(ptr %n, ptr %A, ptr %dA, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f_split, metadata !"enzyme_const", ptr %n, metadata !"enzyme_dup", ptr %A, ptr %dA, metadata !"enzyme_const", ptr %lda, metadata !"enzyme_const", ptr %k1, metadata !"enzyme_const", ptr %k2, metadata !"enzyme_const", ptr %ipiv, metadata !"enzyme_const", ptr %incx)
  ret void
}

; CHECK-LABEL: define void @active_A(
; CHECK: call void @[[REAL:diffef_real[^ (]*]](
; CHECK-LABEL: define void @const_A(
; CHECK: call void @[[CONST:diffef_real[^ (]*]](
; CHECK-LABEL: define void @rtact_A(
; CHECK: call void @[[RT:diffef_real[^ (]*]](
; CHECK-LABEL: define void @active_ow(
; CHECK: call void @[[OW:diffef_overwrite[^ (]*]](
; CHECK-LABEL: define void @active_ow32(
; CHECK: call void @[[OW32:diffef_overwrite32[^ (]*]](
; CHECK-LABEL: define void @active_julia(
; CHECK: call void @[[JL:diffef_julia[^ (]*]](
; CHECK-LABEL: define void @active_cblas(
; CHECK: call void @[[CBLAS:diffef_cblas[^ (]*]](
; CHECK-LABEL: define void @active_split(
; CHECK: call void @[[SPLIT:diffef_split[^ (]*]](

; The interchanges are undone in the opposite order, which is what laswp does
; for the opposite increment.
; CHECK: define internal void @[[REAL]](
; CHECK: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: br label %invertentry
; CHECK: invertentry:
; CHECK: store i64 0, ptr %byref.constant.int.0
; CHECK-NEXT: %[[ZERO:.+]] = load i64, ptr %byref.constant.int.0
; CHECK-NEXT: %[[INC:.+]] = load i64, ptr %incx
; CHECK-NEXT: %[[NEG:.+]] = sub i64 %[[ZERO]], %[[INC]]
; CHECK-NEXT: store i64 %[[NEG]], ptr %byref.Sub
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %byref.Sub)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CONST]](
; CHECK-NEXT: entry:
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT: ret void

; CHECK: define internal void @[[RT]](
; CHECK: %rt.tmp.inactive.A = icmp eq ptr %"A'", %A
; CHECK: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: br label %invertentry
; CHECK: br i1 %rt.inactive.A, label %invertentry.A.done, label %invertentry.A.active
; CHECK: invertentry.A.active:
; CHECK: call void @dlaswp_64_(ptr %n, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %byref.Sub)
; CHECK-NEXT: br label %invertentry.A.done
; CHECK: invertentry.A.done:
; CHECK-NEXT: ret void

; The k1 + (k2 - k1) * abs(incx) pivots that laswp reads, which are none if
; incx is zero or k2 is less than k1, are copied before they are overwritten.
; CHECK: define internal void @[[OW]](
; CHECK: %avld.incx = load i64, ptr %incx
; CHECK-NEXT: %[[K1:.+]] = load i64, ptr %k1
; CHECK-NEXT: %[[K2:.+]] = load i64, ptr %k2
; CHECK-NEXT: %[[INC:.+]] = load i64, ptr %incx
; CHECK-NEXT: %[[NEG:.+]] = sub i64 0, %[[INC]]
; CHECK-NEXT: %[[ISNEG:.+]] = icmp slt i64 %[[INC]], 0
; CHECK-NEXT: %[[ABS:.+]] = select i1 %[[ISNEG]], i64 %[[NEG]], i64 %[[INC]]
; CHECK-NEXT: %[[DIFF:.+]] = sub i64 %[[K2]], %[[K1]]
; CHECK-NEXT: %[[SPAN:.+]] = mul i64 %[[DIFF]], %[[ABS]]
; CHECK-NEXT: %[[LEN:.+]] = add i64 %[[K1]], %[[SPAN]]
; CHECK-NEXT: %[[NOINC:.+]] = icmp eq i64 %[[ABS]], 0
; CHECK-NEXT: %[[NORANGE:.+]] = icmp slt i64 %[[K2]], %[[K1]]
; CHECK-NEXT: %[[EMPTY:.+]] = or i1 %[[NOINC]], %[[NORANGE]]
; CHECK-NEXT: %[[NONPOS:.+]] = icmp sle i64 %[[LEN]], 0
; CHECK-NEXT: %[[UNUSED:.+]] = or i1 %[[EMPTY]], %[[NONPOS]]
; CHECK-NEXT: %[[CLAMP:.+]] = select i1 %[[UNUSED]], i64 0, i64 %[[LEN]]
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[CLAMP]], 8
; CHECK-NEXT: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %[[CLAMP]], 8
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %malloccall, ptr %ipiv, i64 %[[BYTES]], i1 false)
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: store i64 1, ptr %ipiv
; CHECK-NEXT: store i64 1, ptr %incx
; CHECK-NEXT: br label %invertentry
; CHECK: invertentry:
; CHECK: store i64 %avld.incx, ptr %byref.incx
; CHECK: %[[RINC:.+]] = load i64, ptr %byref.incx
; CHECK-NEXT: %[[RNEG:.+]] = sub i64 %{{.+}}, %[[RINC]]
; CHECK-NEXT: store i64 %[[RNEG]], ptr %byref.Sub
; CHECK-NEXT: call void @dlaswp_64_(ptr %byref.n, ptr %"A'", ptr %byref.lda, ptr %byref.k1, ptr %byref.k2, ptr %malloccall, ptr %byref.Sub)
; CHECK-NEXT: tail call void @free(ptr nonnull %malloccall)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[OW32]](
; CHECK: %[[CLAMP:.+]] = select i1 %{{.+}}, i32 0, i32 %{{.+}}
; CHECK-NEXT: %[[EXT:.+]] = zext i32 %[[CLAMP]] to i64
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[EXT]], 4
; CHECK-NEXT: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %[[EXT]], 4
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %malloccall, ptr %ipiv, i64 %[[BYTES]], i1 false)
; CHECK-NEXT: call void @dlaswp_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK: call void @dlaswp_(ptr %byref.n, ptr %"A'", ptr %byref.lda, ptr %byref.k1, ptr %byref.k2, ptr %malloccall, ptr %byref.Sub)
; CHECK-NEXT: tail call void @free(ptr nonnull %malloccall)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[JL]](
; CHECK: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT: %[[SRC:.+]] = inttoptr i64 %ipivi to ptr
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %{{.+}}, 8
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %malloccall, ptr %[[SRC]], i64 %[[BYTES]], i1 false)
; CHECK-NEXT: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %n, i64 %Ai, ptr %lda, ptr %k1, ptr %k2, i64 %ipivi, ptr %incx)
; CHECK: %[[CACHE:.+]] = ptrtoint ptr %malloccall to i64
; CHECK: call void @"ejlstr$dlaswp_64_$libblastrampoline"(ptr %byref.n, i64 %"Ai'ipc", ptr %byref.lda, ptr %byref.k1, ptr %byref.k2, i64 %[[CACHE]], ptr %byref.Sub)
; CHECK-NEXT: tail call void @free(ptr nonnull %malloccall)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[CBLAS]](
; CHECK: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %{{.+}}, 4
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %malloccall, ptr %ipiv, i64 %[[BYTES]], i1 false)
; CHECK-NEXT: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %A, i32 %lda, i32 %k1, i32 %k2, ptr %ipiv, i32 %incx)
; CHECK-NEXT: store i32 1, ptr %ipiv
; CHECK-NEXT: br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT: %[[NEG:.+]] = sub i32 0, %incx
; CHECK-NEXT: call void @cblas_dlaswp(i32 %layout, i32 %n, ptr %"A'", i32 %lda, i32 %k1, i32 %k2, ptr %malloccall, i32 %[[NEG]])
; CHECK-NEXT: tail call void @free(ptr nonnull %malloccall)
; CHECK-NEXT: ret void

; CHECK: define internal void @[[SPLIT]](
; CHECK-NEXT: entry:
; CHECK-NEXT: %_augmented = call { i64, i64, i64, i64, i64, ptr } @[[AUG:augmented_f_inner[^ (]*]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)
; CHECK-NEXT: store i64 1, ptr %ipiv
; CHECK-NEXT: store i64 1, ptr %incx
; CHECK-NEXT: br label %invertentry
; CHECK: invertentry:
; CHECK-NEXT: call void @[[REV:diffef_inner[^ (]*]](ptr %n, ptr %A, ptr %"A'", ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx, { i64, i64, i64, i64, i64, ptr } %_augmented)
; CHECK-NEXT: ret void

; The copy of the pivots is the last element of the tape.
; CHECK: define internal { i64, i64, i64, i64, i64, ptr } @[[AUG]](
; CHECK: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %{{.+}}, 8
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr %malloccall, ptr %ipiv, i64 %[[BYTES]], i1 false)
; CHECK: %[[TAPE:.+]] = insertvalue { i64, i64, i64, i64, i64, ptr } %{{.+}}, ptr %malloccall, 5
; CHECK-NEXT: store { i64, i64, i64, i64, i64, ptr } %[[TAPE]], ptr
; CHECK-NEXT: call void @dlaswp_64_(ptr %n, ptr %A, ptr %lda, ptr %k1, ptr %k2, ptr %ipiv, ptr %incx)

; CHECK: define internal void @[[REV]](
; CHECK: %tape.ext.incx = extractvalue { i64, i64, i64, i64, i64, ptr } %{{.+}}, 4
; CHECK-NEXT: store i64 %tape.ext.incx, ptr %byref.incx
; CHECK-NEXT: %tape.ext.ipiv = extractvalue { i64, i64, i64, i64, i64, ptr } %{{.+}}, 5
; CHECK: call void @dlaswp_64_(ptr %byref.n, ptr %"A'", ptr %byref.lda, ptr %byref.k1, ptr %byref.k2, ptr %tape.ext.ipiv, ptr %byref.Sub)
; CHECK-NEXT: tail call void @free(ptr nonnull %tape.ext.ipiv)
; CHECK-NEXT: ret void
