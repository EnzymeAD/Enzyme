; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg,dce,instcombine)" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-argmem-type-disambig=false -passes="enzyme,function(mem2reg,%simplifycfg,dce,instcombine)" -S | FileCheck %s --check-prefix=NODISAMBIG; fi

; Verify that writesToMemoryReadBy honors memory(argmem: ...) and memory(read)
; in the presence of non-writing Julia operand bundles ("jl_roots"), and uses
; TypeAnalysis to prove that argmem-only writes into a homogeneous scalar buffer
; cannot clobber loads of disjoint scalar/pointer types.

declare void @dgemv_64_(ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr readonly, ptr, ptr readonly, i64) #0
declare void @write_doubles_inactive(ptr, i64) #2
declare i64 @readonly_jl_roots(ptr) #3
declare void @__enzyme_autodiff(...)

; Case 1: argmem-only BLAS call with "jl_roots" bundle writing to a homogeneous
; double* buffer (%ydata with [-1,-1]:Float@double). Loads of %len (i64) and
; %adata/%xdata/%ydata (ptr) from struct headers are disjoint from Float@double,
; so none of them need to be cached in the tape (augmented callee returns void).
define void @gemv_wrapper(ptr %hdrA, ptr %hdrX, ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}" %hdrY, ptr addrspace(10) %root) {
entry:
  %trans = alloca i8, align 1
  %alpha = alloca double, align 8
  %beta = alloca double, align 8
  %inc = alloca i64, align 8
  %m = alloca i64, align 8
  %n = alloca i64, align 8
  store i8 78, ptr %trans, align 1
  store double 1.0, ptr %alpha, align 8
  store double 0.0, ptr %beta, align 8
  store i64 1, ptr %inc, align 8

  %adata_slot = getelementptr inbounds { ptr, i64 }, ptr %hdrA, i64 0, i32 0
  %adata = load ptr, ptr %adata_slot, align 8
  %len_slot = getelementptr inbounds { ptr, i64 }, ptr %hdrA, i64 0, i32 1
  %len = load i64, ptr %len_slot, align 8
  store i64 %len, ptr %m, align 8
  store i64 %len, ptr %n, align 8

  %xdata = load ptr, ptr %hdrX, align 8
  %ydata = load ptr, ptr %hdrY, align 8

  call void @dgemv_64_(ptr readonly %trans, ptr readonly %m, ptr readonly %n, ptr readonly %alpha, ptr readonly %adata, ptr readonly %m, ptr readonly %xdata, ptr readonly %inc, ptr readonly %beta, ptr %ydata, ptr readonly %inc, i64 1) #0 [ "jl_roots"(ptr addrspace(10) %root) ]
  ret void
}

define double @call_gemv(ptr %hdrA, ptr %hdrX, ptr %hdrY, ptr addrspace(10) %root) {
entry:
  call void @gemv_wrapper(ptr %hdrA, ptr %hdrX, ptr %hdrY, ptr addrspace(10) %root)
  %ydata = load ptr, ptr %hdrY, align 8
  %val = load double, ptr %ydata, align 8
  ret double %val
}

define void @caller_gemv(ptr %hdrA, ptr %hdrX, ptr %dhdrX, ptr %hdrY, ptr %dhdrY, ptr addrspace(10) %root) {
entry:
  call void (...) @__enzyme_autodiff(ptr @call_gemv, metadata !"enzyme_const", ptr %hdrA, metadata !"enzyme_dup", ptr %hdrX, ptr %dhdrX, metadata !"enzyme_dup", ptr %hdrY, ptr %dhdrY, metadata !"enzyme_const", ptr addrspace(10) %root)
  ret void
}

; Case 2: Same BLAS call, but %hdrY only knows offset 0 is Float@double (no
; [-1,-1] wildcard). Must remain conservative and cache header loads in the tape.
define void @gemv_partial_type(ptr %hdrA, ptr %hdrX, ptr %hdrY, ptr addrspace(10) %root) {
entry:
  %trans = alloca i8, align 1
  %alpha = alloca double, align 8
  %beta = alloca double, align 8
  %inc = alloca i64, align 8
  %m = alloca i64, align 8
  %n = alloca i64, align 8
  store i8 78, ptr %trans, align 1
  store double 1.0, ptr %alpha, align 8
  store double 0.0, ptr %beta, align 8
  store i64 1, ptr %inc, align 8

  %adata_slot = getelementptr inbounds { ptr, i64 }, ptr %hdrA, i64 0, i32 0
  %adata = load ptr, ptr %adata_slot, align 8
  %len_slot = getelementptr inbounds { ptr, i64 }, ptr %hdrA, i64 0, i32 1
  %len = load i64, ptr %len_slot, align 8
  store i64 %len, ptr %m, align 8
  store i64 %len, ptr %n, align 8

  %xdata = load ptr, ptr %hdrX, align 8
  %ydata = load ptr, ptr %hdrY, align 8

  call void @dgemv_64_(ptr readonly %trans, ptr readonly %m, ptr readonly %n, ptr readonly %alpha, ptr readonly %adata, ptr readonly %m, ptr readonly %xdata, ptr readonly %inc, ptr readonly %beta, ptr %ydata, ptr readonly %inc, i64 1) #0 [ "jl_roots"(ptr addrspace(10) %root) ]
  ret void
}

define double @call_gemv_partial(ptr %hdrA, ptr %hdrX, ptr %hdrY, ptr addrspace(10) %root) {
entry:
  call void @gemv_partial_type(ptr %hdrA, ptr %hdrX, ptr %hdrY, ptr addrspace(10) %root)
  %ydata = load ptr, ptr %hdrY, align 8
  %val = load double, ptr %ydata, align 8
  ret double %val
}

define void @caller_gemv_partial(ptr %hdrA, ptr %hdrX, ptr %dhdrX, ptr %hdrY, ptr %dhdrY, ptr addrspace(10) %root) {
entry:
  call void (...) @__enzyme_autodiff(ptr @call_gemv_partial, metadata !"enzyme_const", ptr %hdrA, metadata !"enzyme_dup", ptr %hdrX, ptr %dhdrX, metadata !"enzyme_dup", ptr %hdrY, ptr %dhdrY, metadata !"enzyme_const", ptr addrspace(10) %root)
  ret void
}

; Case 3: Argmem-only writer with an unknown operand bundle ("deopt"). Must
; remain conservative and keep the i64 load before the call (cannot reload after).
define double @unknown_bundle_callee(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %buf, ptr %idxp, ptr %x) {
entry:
  %idx = load i64, ptr %idxp, align 8
  call void @write_doubles_inactive(ptr %buf, i64 1) #2 [ "deopt"() ]
  %gep = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %gep, align 8
  %r = fmul double %v, %v
  ret double %r
}

define void @caller_unknown_bundle(ptr %buf, ptr %idxp, ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @unknown_bundle_callee, metadata !"enzyme_const", ptr %buf, metadata !"enzyme_const", ptr %idxp, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; Case 4: Same-type load (double) across argmem-only double* writer without
; noalias must STILL be kept live across the call (cannot reload after call).
define double @same_type_callee(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" %buf, ptr %scalep, ptr addrspace(10) %root) {
entry:
  %s = load double, ptr %scalep, align 8
  %x = load double, ptr %buf, align 8
  call void @write_doubles_inactive(ptr %buf, i64 1) #2 [ "jl_roots"(ptr addrspace(10) %root) ]
  %r = fmul double %x, %s
  ret double %r
}

define void @caller_same_type(ptr %buf, ptr %dbuf, ptr %scalep, ptr addrspace(10) %root) {
entry:
  call void (...) @__enzyme_autodiff(ptr @same_type_callee, metadata !"enzyme_dup", ptr %buf, ptr %dbuf, metadata !"enzyme_const", ptr %scalep, metadata !"enzyme_const", ptr addrspace(10) %root)
  ret void
}

; Case 5: memory(read) call with "jl_roots" does not write any memory, so even
; a matching-type double load needed in the reverse pass (%v for d(v*v)/dv)
; does not need to be cached across it (augmented_readonly_sub returns double
; only, and differeadonly_sub reloads %v).
define double @readonly_sub(ptr %buf, ptr addrspace(10) %root) {
entry:
  %v = load double, ptr %buf, align 8
  %k = call i64 @readonly_jl_roots(ptr %buf) #3 [ "jl_roots"(ptr addrspace(10) %root) ]
  %kf = sitofp i64 %k to double
  %v2 = fmul double %v, %v
  %r = fadd double %v2, %kf
  ret double %r
}

define double @call_readonly_sub(ptr %buf, ptr addrspace(10) %root) {
entry:
  %r = call double @readonly_sub(ptr %buf, ptr addrspace(10) %root)
  %r2 = fmul double %r, %r
  ret double %r2
}

define void @caller_readonly_bundle(ptr %buf, ptr %dbuf, ptr addrspace(10) %root) {
entry:
  call void (...) @__enzyme_autodiff(ptr @call_readonly_sub, metadata !"enzyme_dup", ptr %buf, ptr %dbuf, metadata !"enzyme_const", ptr addrspace(10) %root)
  ret void
}

; Case 6: Argmem-only writer taking a pointer whose target contains Pointer at
; depth 2 (not a homogeneous non-pointer scalar buffer) must remain conservative
; and keep the i64 load before the call.
define double @ptr_target_callee(ptr "enzyme_type"="{[-1]:Pointer, [-1,-1]:Pointer}" %ptrs, ptr %idxp, ptr %x, ptr addrspace(10) %root) {
entry:
  %idx = load i64, ptr %idxp, align 8
  call void @write_doubles_inactive(ptr %ptrs, i64 1) #2 [ "jl_roots"(ptr addrspace(10) %root) ]
  %gep = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %gep, align 8
  %r = fmul double %v, %v
  ret double %r
}

define void @caller_ptr_target(ptr %ptrs, ptr %idxp, ptr %x, ptr %dx, ptr addrspace(10) %root) {
entry:
  call void (...) @__enzyme_autodiff(ptr @ptr_target_callee, metadata !"enzyme_const", ptr %ptrs, metadata !"enzyme_const", ptr %idxp, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr addrspace(10) %root)
  ret void
}

attributes #0 = { nounwind nofree memory(argmem: readwrite) }
attributes #2 = { nounwind nofree memory(argmem: readwrite) "enzyme_inactive" }
attributes #3 = { nounwind nofree memory(read) "enzyme_inactive" }

; CHECK: define internal void @augmented_gemv_wrapper({{.*}}ptr addrspace(10) %root)
; CHECK: define internal void @diffegemv_wrapper({{.*}}ptr addrspace(10) %root)

; NODISAMBIG: define internal { ptr, ptr, ptr, i64 } @augmented_gemv_wrapper(

; CHECK: define internal { ptr, ptr, ptr, i64 } @augmented_gemv_partial_type(

; CHECK: define internal void @diffeunknown_bundle_callee(
; CHECK:   %idx = load i64, ptr %idxp
; CHECK:   call void @write_doubles_inactive(ptr %buf, i64 1) {{.*}}[ "deopt"() ]

; CHECK: define internal void @diffesame_type_callee(
; CHECK:   %s = load double, ptr %scalep
; CHECK:   call void @write_doubles_inactive(ptr %buf, i64 1) {{.*}}[ "jl_roots"(ptr addrspace(10) %root) ]

; CHECK: define internal double @augmented_readonly_sub({{.*}}ptr addrspace(10) %root)
; CHECK: define internal void @differeadonly_sub({{.*}}ptr addrspace(10) %root, double %differeturn)
; CHECK:   %v = load double, ptr %buf

; CHECK: define internal void @diffeptr_target_callee(
; CHECK:   %idx = load i64, ptr %idxp
; CHECK:   call void @write_doubles_inactive(ptr %ptrs, i64 1) {{.*}}[ "jl_roots"(ptr addrspace(10) %root) ]
