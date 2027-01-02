; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; A Julia MemoryRef holds a pointer to data next to the memory which owns them.
; Reading the data preserves the memory and goes through the pointer. The
; reverse pass goes through the pointer of the shadow, which is on the tape, so
; the tape has to hold the memory of the shadow as well, which nothing else
; uses, for the reverse pass to preserve it.

declare token @llvm.julia.gc_preserve_begin(...) #0

declare void @llvm.julia.gc_preserve_end(token) #0

declare void @inactive(ptr) #0

declare ptr @julia.pointer_from_objref(ptr addrspace(10)) #1

declare noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr) #2

declare void @dgemv_(ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, i64)

declare void @__enzyme_autodiff(...)

define double @read(ptr %ref) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  %val = load double, ptr %ptr, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %val
}

; Nothing which this preserve covers is differentiated.
define double @show(ptr %ref, double %x) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  call void @inactive(ptr %ptr)
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %x
}

; A pointer store only runs on the shadow in the forward pass, so the reverse
; pass does not need to keep the memory of the shadow on the tape.
define void @storep(ptr %ref, ptr %val) {
entry:
  %ptr = load ptr, ptr %ref, align 8, !tbaa !2
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
  store ptr %val, ptr %ptr, align 8, !tbaa !2
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret void
}

; Only the argument whose pointer is accessed needs its shadow preserved.
define double @two_args(ptr addrspace(10) noalias %a, ptr addrspace(10) noalias %b) {
entry:
  %pa = call ptr @julia.pointer_from_objref(ptr addrspace(10) %a)
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %b)
  %val = load double, ptr %pa, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret double %val
}

; A returned allocation whose shadow is not needed in the reverse pass does not
; get taped just because it shares a preserve with an active memory read.
define ptr addrspace(10) @mem_and_returned_alloc(ptr %ref, ptr %out) {
entry:
  %ptr = load ptr, ptr %ref, align 8
  %slot = getelementptr inbounds { ptr, ptr addrspace(10) }, ptr %ref, i64 0, i32 1
  %mem = load ptr addrspace(10), ptr %slot, align 8
  %unused = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 16, ptr null)
  store i64 42, ptr addrspace(10) %unused, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %unused)
  %v = load double, ptr %ptr, align 8
  store double %v, ptr %out, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret ptr addrspace(10) %unused
}

declare ptr @__enzyme_virtualreverse(...)

define ptr @dread() {
entry:
  %r = call ptr (...) @__enzyme_virtualreverse(ptr @read)
  ret ptr %r
}

define ptr @dshow() {
entry:
  %r = call ptr (...) @__enzyme_virtualreverse(ptr @show)
  ret ptr %r
}

define ptr @dstorep() {
entry:
  %r = call ptr (...) @__enzyme_virtualreverse(ptr @storep)
  ret ptr %r
}

define ptr @dtwo_args() {
entry:
  %r = call ptr (...) @__enzyme_virtualreverse(ptr @two_args)
  ret ptr %r
}

define ptr @dmem_and_returned_alloc() {
entry:
  %r = call ptr (...) @__enzyme_virtualreverse(ptr @mem_and_returned_alloc)
  ret ptr %r
}

; BLAS gemv! into a MemoryRef-backed destination y (Enzyme.jl#3871): the
; shadow root of y is only referenced by gc_preserve_begin, and must be
; preserved so the reverse pass can safely read/update dy.
define void @gemv_memoryref(ptr %t, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %yref, ptr %yroot_ptr, ptr %incy) {
entry:
  %y = load ptr, ptr %yref, align 8
  %yroot = load ptr addrspace(10), ptr %yroot_ptr, align 8
  %tok = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %yroot)
  call void @dgemv_(ptr %t, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %y, ptr %incy, i64 1)
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret void
}

define void @dgemv_memoryref(ptr %t, ptr %m, ptr %n, ptr %alpha, ptr %A, ptr %dA, ptr %lda, ptr %x, ptr %incx, ptr %beta, ptr %yref, ptr %dyref, ptr %yroot_ptr, ptr %dyroot_ptr, ptr %incy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @gemv_memoryref,
    metadata !"enzyme_const", ptr %t,
    metadata !"enzyme_const", ptr %m,
    metadata !"enzyme_const", ptr %n,
    metadata !"enzyme_const", ptr %alpha,
    metadata !"enzyme_dup", ptr %A, ptr %dA,
    metadata !"enzyme_const", ptr %lda,
    metadata !"enzyme_const", ptr %x,
    metadata !"enzyme_const", ptr %incx,
    metadata !"enzyme_const", ptr %beta,
    metadata !"enzyme_dup", ptr %yref, ptr %dyref,
    metadata !"enzyme_dup", ptr %yroot_ptr, ptr %dyroot_ptr,
    metadata !"enzyme_const", ptr %incy)
  ret void
}

attributes #0 = { nofree "enzyme_inactive" }
attributes #1 = { nounwind readnone }
attributes #2 = { nounwind }

!0 = !{!"omnipotent char", !1, i64 0}
!1 = !{!"Simple C/C++ TBAA"}
!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !0, i64 0}

; CHECK: define internal { ptr, double } @augmented_read(ptr {{.*}}%ref, ptr {{.*}}%"ref'")
; CHECK: %"mem'ipl" = load ptr addrspace(10), ptr %"slot'ipg"
; CHECK: store ptr addrspace(10) %"mem'ipl", ptr
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'ipl")
; CHECK-NEXT: %val = load double, ptr %ptr
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal void @differead(ptr {{.*}}%ref, ptr {{.*}}%"ref'", double %differeturn, ptr {{.*}}%tapeArg)
; CHECK-DAG: %"ptr'il_phi" = extractvalue {{.*}} %truetape
; CHECK-DAG: %"mem'il_phi" = extractvalue {{.*}} %truetape
; CHECK: invertentry:
; CHECK: [[RTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'il_phi")
; CHECK: store double %{{.+}}, ptr %"ptr'il_phi"
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[RTOK]])
; CHECK-NEXT: ret void

; CHECK: define internal { ptr, double } @augmented_show(ptr {{.*}}%ref, ptr {{.*}}%"ref'", double %x)
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
; CHECK-NEXT: call void @inactive(ptr %ptr)
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal { double } @diffeshow(ptr {{.*}}%ref, ptr {{.*}}%"ref'", double %x, double %differeturn, ptr {{.*}}%tapeArg)
; CHECK: invertentry:
; CHECK: [[RTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[RTOK]])

; CHECK: define internal ptr @augmented_storep(ptr {{.*}}%ref, ptr {{.*}}%"ref'", ptr %val, ptr %"val'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'ipl")
; CHECK-NEXT: store ptr %"val'", ptr %"ptr'ipl"
; CHECK-NEXT: store ptr %val, ptr %ptr
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[TOK]])

; CHECK: define internal void @diffestorep(ptr {{.*}}%ref, ptr {{.*}}%"ref'", ptr %val, ptr %"val'", ptr {{.*}}%tapeArg)
; CHECK: invertentry:
; CHECK: [[RTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem)
; CHECK-NEXT: call void @llvm.julia.gc_preserve_end(token [[RTOK]])

; CHECK: define internal { ptr, double } @augmented_two_args(ptr addrspace(10) noalias %a, ptr addrspace(10) %"a'", ptr addrspace(10) noalias %b, ptr addrspace(10) %"b'")
; CHECK: [[TOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %"a'", ptr addrspace(10) %b)

; CHECK: define internal void @diffetwo_args(ptr addrspace(10) noalias %a, ptr addrspace(10) %"a'", ptr addrspace(10) noalias %b, ptr addrspace(10) %"b'", double %differeturn, ptr {{.*}}%tapeArg)
; CHECK: invertentry:
; CHECK: [[RTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %a, ptr addrspace(10) %"a'", ptr addrspace(10) %b)

; CHECK: define internal void @diffemem_and_returned_alloc(ptr {{.*}}%ref, ptr {{.*}}%"ref'", ptr {{.*}}%out, ptr {{.*}}%"out'", ptr {{.*}}%tapeArg)
; CHECK: invertentry:
; CHECK: [[RTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %mem, ptr addrspace(10) %"mem'il_phi", ptr addrspace(10) %unused)
; CHECK: call void @llvm.julia.gc_preserve_end(token [[RTOK]])

; CHECK: define internal void @diffegemv_memoryref(
; CHECK: %"yroot'ipl" = load ptr addrspace(10), ptr %"yroot_ptr'"
; CHECK: [[GTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %yroot, ptr addrspace(10) %"yroot'ipl")
; CHECK: call void @dgemv_(
; CHECK: call void @llvm.julia.gc_preserve_end(token [[GTOK]])
; CHECK: [[RGTOK:%.+]] = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %yroot, ptr addrspace(10) %"yroot'ipl")
; CHECK: call void @dger_(
; CHECK: call void @llvm.julia.gc_preserve_end(token [[RGTOK]])
; CHECK: ret void
