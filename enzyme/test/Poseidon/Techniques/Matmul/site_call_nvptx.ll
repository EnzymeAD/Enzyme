; DEFINE: %{opt} = %opt - %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t/prof -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-print -S
; DEFINE: %{lib} = %{opt} -poseidon-tau=1e-12
; DEFINE: %{raise} = %{opt} -poseidon-tau=1e-6 -poseidon-matmul-library-calls=false
; RUN: rm -rf %t && split-file %s %t && mkdir %t/prof
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/gemm_body.fpprofile

; A library call takes the place of a kernel's launch, and an in-kernel raise
; puts block barriers into the site's body, so neither is applied where some
; threads of a launch do not reach the site.
; RUN: cat %t/body.ll %t/guarded.ll | %{lib} -o - 2>&1 | FileCheck --check-prefixes=LIB,GUARDED --implicit-check-not='wrote descriptor' %s
; RUN: cat %t/body.ll %t/guarded.ll | %{raise} -o - 2>&1 | FileCheck --check-prefixes=RAISE,GUARDED %s
; LIB: not every thread of its kernel guarded_kernel reaches the site once, and the library call takes the place of the whole launch
; RAISE: not offered: in-kernel raise: not every thread of the block reaches the site in guarded_kernel once{{$}}
; GUARDED: define {{.*}} @guarded_kernel(
; GUARDED: call void @gemm_body(

; The call of another function with the site's arguments is not the site.
; RUN: cat %t/body.ll %t/other.ll | %{raise} -o - 2>&1 | FileCheck --check-prefix=OTHER %s
; OTHER: not offered: in-kernel raise: not every thread of the block reaches the site in other_kernel once{{$}}
; OTHER: call void @record(
; OTHER: call void @gemm_body(

; A site in a function is reached as every call of the function is.
; RUN: cat %t/body.ll %t/middle.ll | %{lib} -o - 2>&1 | FileCheck --check-prefix=MIDDLE-LIB --implicit-check-not='wrote descriptor' %s
; RUN: cat %t/body.ll %t/middle.ll | %{raise} -o - 2>&1 | FileCheck --check-prefix=MIDDLE %s
; RUN: cat %t/body.ll %t/middle.ll | sed '/^again:/,/^}/{/@middle/d}' | %{raise} -o - 2>&1 | FileCheck --check-prefix=MIDDLE-ONCE %s
; MIDDLE-LIB: it is called from middle, which is not a kernel the host launches
; MIDDLE: not offered: in-kernel raise: not every thread of the block reaches the site in middle once{{$}}
; MIDDLE: define {{.*}} @middle(
; MIDDLE: call void @gemm_body(
; MIDDLE-ONCE: define {{.*}} @middle(
; MIDDLE-ONCE: call void @preprocess_gemm_body(

; The threads of a block fill one tile of each operand, each from the address its
; own call passes, so they all have to pass one matrix. The host reads the operands
; of a library call from the launch.
; RUN: cat %t/body.ll %t/thread.ll | %{lib} -o - 2>&1 | FileCheck --check-prefixes=THREAD-LIB,THREAD --implicit-check-not='wrote descriptor' %s
; RUN: cat %t/body.ll %t/thread.ll | %{raise} -o - 2>&1 | FileCheck --check-prefixes=THREAD-RAISE,THREAD %s
; RUN: cat %t/body.ll %t/through.ll | %{raise} -o - 2>&1 | FileCheck --check-prefix=THROUGH %s
; RUN: cat %t/body.ll %t/block.ll | %{raise} -o - 2>&1 | FileCheck --check-prefix=BLOCK --implicit-check-not='not offered' %s
; RUN: cat %t/body.ll %t/block.ll | sed '/@block_kernel/s/readonly //' | %{raise} -o - 2>&1 | FileCheck --check-prefix=COPY %s
; THREAD-LIB: an operand or dimension of the product is not an argument of the kernel thread_kernel, from which the host reads it
; THREAD-RAISE: not offered: in-kernel raise: the threads of a block may not read one matrix A, whose address depends on threadIdx.x in thread_kernel{{$}}
; THREAD: define {{.*}} @thread_kernel(
; THREAD: call void @gemm_body(
; THROUGH: not offered: in-kernel raise: the threads of a block may not read one matrix B, whose address depends on %{{.+}} in through_kernel{{$}}
; THROUGH: define {{.*}} @shifted(
; THROUGH: call void @gemm_body(
; BLOCK: define {{.*}} @block_kernel(
; BLOCK: call void @preprocess_gemm_body(
; COPY: not offered: in-kernel raise: the threads of a block may not read one matrix A, whose address depends on %operands in block_kernel{{$}}

; What is offered and applied for one kernel's call of a body is not reused for
; another's: the later kernels keep their other work, offset and condition, and
; get what an earlier one could not have.
; RUN: cat %t/body.ll %t/plain.ll %t/work.ll | %{lib} -o - 2>&1 | FileCheck --check-prefixes=PLAIN,WORK --implicit-check-not='wrote descriptor' %s
; RUN: cat %t/body.ll %t/plain.ll %t/offset.ll | %{lib} -o - 2>&1 | FileCheck --check-prefixes=PLAIN,OFFSET --implicit-check-not='wrote descriptor' %s
; RUN: cat %t/body.ll %t/plain.ll %t/guarded.ll | %{raise} -o - 2>&1 | FileCheck --check-prefixes=RAISED,KEPT %s
; RUN: cat %t/body.ll %t/plain.ll %t/work.ll | %{raise} -o - 2>&1 | FileCheck --check-prefixes=RAISED,RAISED-TWICE --implicit-check-not='call void @gemm_body(' %s
; RUN: cat %t/body.ll %t/guarded.ll %t/plain.ll | %{lib} -o - 2>&1 | FileCheck --check-prefixes=GUARDED-FIRST,PLAIN %s
; RUN: cat %t/body.ll %t/guarded.ll %t/plain.ll | %{raise} -o - 2>&1 | FileCheck --check-prefixes=GUARDED,RAISED %s
; GUARDED-FIRST: not every thread of its kernel guarded_kernel reaches the site once
; PLAIN: [poseidon] wrote descriptor for plain_kernel: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)
; PLAIN: define {{.*}} @plain_kernel(
; PLAIN: call void @preprocess_gemm_body{{.*}}(
; RAISED: define {{.*}} @plain_kernel(
; RAISED: call void @preprocess_gemm_body{{.*}}(
; WORK: define {{.*}} @work_kernel(
; WORK: call void @gemm_body(
; WORK: store double 1.000000e+00, ptr %D
; OFFSET: define {{.*}} @offset_kernel(
; OFFSET: %[[OFF:.+]] = getelementptr inbounds i8, ptr %A, i64 2048
; OFFSET: call void @gemm_body(ptr %[[OFF]],
; KEPT: define {{.*}} @guarded_kernel(
; KEPT: call void @gemm_body(
; RAISED-TWICE: define {{.*}} @work_kernel(
; RAISED-TWICE: call void @preprocess_gemm_body{{.+}}(

//--- body.ll
source_filename = "site_call.cu"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@enzyme_const = dso_local addrspace(1) externally_initialized global i32 0, align 4
@llvm.compiler.used = appending global [1 x ptr] [ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr)], section "llvm.metadata"

define dso_local void @gemm_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %row = shl nuw nsw i32 %ty, 4
  br label %loop

loop:
  %k = phi i32 [ 0, %entry ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %fma, %loop ]
  %aidx = add nuw nsw i32 %k, %row
  %aidx64 = zext nneg i32 %aidx to i64
  %aaddr = getelementptr inbounds nuw [8 x i8], ptr %A, i64 %aidx64
  %a = load double, ptr %aaddr, align 8
  %krow = shl nuw nsw i32 %k, 4
  %bidx = add nuw nsw i32 %krow, %tx
  %bidx64 = zext nneg i32 %bidx to i64
  %baddr = getelementptr inbounds nuw [8 x i8], ptr %B, i64 %bidx64
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i32 %k, 1
  %done = icmp eq i32 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %cidx = add nuw nsw i32 %row, %tx
  %cidx64 = zext nneg i32 %cidx to i64
  %caddr = getelementptr inbounds nuw [8 x i8], ptr %C, i64 %cidx64
  store double %fma, ptr %caddr, align 8
  ret void
}

declare void @__poseidon_optimize(ptr, ...)
declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.y()

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
attributes #1 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }

//--- guarded.ll
define dso_local ptx_kernel void @guarded_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
entry:
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %some = icmp ult i32 %tx, 8
  br i1 %some, label %site, label %done

site:
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %B, i32 %const, ptr %C)
  br label %done

done:
  ret void
}

//--- other.ll
declare void @record(ptr, ptr, ptr)

define dso_local ptx_kernel void @other_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
entry:
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  call void @record(ptr %A, ptr %B, ptr %C)
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %some = icmp ult i32 %tx, 8
  br i1 %some, label %site, label %done

site:
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %B, i32 %const, ptr %C)
  br label %done

done:
  ret void
}

//--- middle.ll
define dso_local void @middle(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %B, i32 %const, ptr %C)
  ret void
}

define dso_local ptx_kernel void @outer_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, i32 %mask) #1 {
entry:
  call void @middle(ptr %A, ptr %B, ptr %C)
  %some = icmp ne i32 %mask, 0
  br i1 %some, label %again, label %done

again:
  call void @middle(ptr %A, ptr %B, ptr %C)
  br label %done

done:
  ret void
}

//--- plain.ll
define dso_local ptx_kernel void @plain_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %B, i32 %const, ptr %C)
  ret void
}

//--- work.ll
define dso_local ptx_kernel void @work_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %D) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %B, i32 %const, ptr %C)
  store double 1.000000e+00, ptr %D, align 8
  ret void
}

//--- offset.ll
define dso_local ptx_kernel void @offset_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %off = getelementptr inbounds i8, ptr %A, i64 2048
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %off, i32 %const, ptr %B, i32 %const, ptr %C)
  ret void
}

//--- thread.ll
define dso_local ptx_kernel void @thread_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %off = getelementptr inbounds [8 x i8], ptr %A, i32 %tx
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %off, i32 %const, ptr %B, i32 %const, ptr %C)
  ret void
}

//--- through.ll
define dso_local void @shifted(ptr noundef %A, ptr noundef %B, i32 noundef %shift, ptr noundef %C) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %off = getelementptr inbounds [8 x i8], ptr %B, i32 %shift
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %A, i32 %const, ptr %off, i32 %const, ptr %C)
  ret void
}

define dso_local ptx_kernel void @through_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C) #1 {
entry:
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %some = icmp ult i32 %ty, 8
  br i1 %some, label %first, label %second

first:
  store double 0.000000e+00, ptr %C, align 8
  br label %second

second:
  %which = phi i32 [ 0, %entry ], [ 256, %first ]
  call void @shifted(ptr %A, ptr %B, i32 %which, ptr %C)
  ret void
}

//--- block.ll
%struct.Operands = type { ptr, ptr, ptr }

declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()

define dso_local ptx_kernel void @block_kernel(ptr noundef readonly byval(%struct.Operands) align 8 %operands) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %A = load ptr, ptr %operands, align 8
  %B.field = getelementptr inbounds nuw i8, ptr %operands, i64 8
  %B = load ptr, ptr %B.field, align 8
  %C.field = getelementptr inbounds nuw i8, ptr %operands, i64 16
  %C = load ptr, ptr %C.field, align 8
  %bz = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.z()
  %off = getelementptr inbounds [2048 x i8], ptr %A, i32 %bz
  call void (ptr, ...) @__poseidon_optimize(ptr noundef nonnull @gemm_body, i32 %const, ptr %off, i32 %const, ptr %B, i32 %const, ptr %C)
  ret void
}
