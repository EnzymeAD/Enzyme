; RUN: rm -rf %t && mkdir -p %t/prof
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/or_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/one_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/and_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/fold_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/intra_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/ptr_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/index_body.fpprofile
; RUN: cp %S/../../Inputs/matmul_site_profile/matmul_body.fpprofile %t/prof/gather_body.fpprofile
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-cache=%t/c -poseidon-enable-algebraic=false \
; RUN:   -poseidon-enable-precision=false -poseidon-enable-matmul -poseidon-matmul-library-calls=false -poseidon-tau=1e-6 -poseidon-cost-model=%cost_models/cm_sm_120_synthetic.csv -poseidon-print -S \
; RUN:   -o %t/out.ll 2>&1 | FileCheck %s
; RUN: FileCheck --check-prefix=IR %s < %t/out.ll

; A body whose loop runs only for the threads passing a guard on the global row
; and column raises only in blocks of the profiled shape all of whose threads
; pass it; ptr, index and gather_body are clang -O2 forms of such bodies.

; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: [poseidon] preprocess_intra_body: not every thread of the block reaches the reduction loop once, so it has no in-kernel raise
; CHECK: [poseidon] preprocess_intra_body: tau={{[^ ]+}} S={{[^ ]+}} A0=0.000000e+00 selected cost=0.000000e+00 accCost=0.000000e+00 rel=0.000000e+00
; CHECK-NOT: Applying solution for matmul
; CHECK: Found 1 matrix product(s) in preprocess_ptr_body
; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: Found 1 matrix product(s) in preprocess_index_body
; CHECK: Applying solution for matmul[0] -> tcec n=2 wmma m16n16k16 f16/f32 (#1)
; CHECK: [poseidon] reject loop in preprocess_gather_body: an operand's address is not an affine function of the loop's counter
; CHECK-NOT: Applying solution for matmul

; IR-LABEL: define {{.*}} @preprocess_or_body(
; IR: %oob = or i1 %r.oob, %c.oob
; IR-NEXT: br i1 %oob, label %out, label %body
; IR: [[SX:%[0-9]+]] = icmp eq i32 %nx, 16
; IR-NEXT: [[SY:%[0-9]+]] = icmp eq i32 %ny, 16
; IR-NEXT: [[SXY:%[0-9]+]] = and i1 [[SX]], [[SY]]
; IR-NEXT: [[NZ:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%[0-9]+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%[0-9]+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: %raise.inside = icmp samesign ult i32 %bx, 2
; IR-NEXT: [[X:%[0-9]+]] = and i1 %raise.inside, [[SHAPE]]
; IR-NEXT: %raise.inside1 = icmp samesign ult i32 %by, 3
; IR-NEXT: [[XY:%[0-9]+]] = and i1 %raise.inside1, [[X]]
; IR-NEXT: br i1 [[XY]], label %raise.entry, label %loop.preheader
; IR: {{^}}exit:
; IR-NEXT: %raise.result = phi double [ %{{[0-9]+}}, %tcec_store_gate.merge ], [ %fma.15, %loop.preheader ]
; IR: store double %raise.result, ptr %caddr, align 8

; IR-LABEL: define {{.*}} @preprocess_one_body(
; IR: br i1 %r.in, label %body, label %out
; IR: [[SX:%[0-9]+]] = icmp eq i32 %nx, 16
; IR-NEXT: [[SY:%[0-9]+]] = icmp eq i32 %ny, 16
; IR-NEXT: [[SXY:%[0-9]+]] = and i1 [[SX]], [[SY]]
; IR-NEXT: [[NZ:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%[0-9]+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%[0-9]+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: %raise.inside = icmp samesign ult i32 %by, 3
; IR-NEXT: [[Y:%[0-9]+]] = and i1 %raise.inside, [[SHAPE]]
; IR-NEXT: br i1 [[Y]], label %raise.entry, label %loop.preheader
; IR: %raise.result = phi double

; IR-LABEL: define {{.*}} @preprocess_and_body(
; IR: %in = and i1 %r.in, %c.in
; IR-NEXT: br i1 %in, label %body, label %out
; IR: [[SX:%[0-9]+]] = icmp eq i32 %nx, 16
; IR-NEXT: [[SY:%[0-9]+]] = icmp eq i32 %ny, 16
; IR-NEXT: [[SXY:%[0-9]+]] = and i1 [[SX]], [[SY]]
; IR-NEXT: [[NZ:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%[0-9]+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%[0-9]+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: %raise.inside = icmp samesign ult i32 %bx, 2
; IR-NEXT: [[X:%[0-9]+]] = and i1 %raise.inside, [[SHAPE]]
; IR-NEXT: %raise.inside1 = icmp samesign ult i32 %by, 3
; IR-NEXT: [[XY:%[0-9]+]] = and i1 %raise.inside1, [[X]]
; IR-NEXT: br i1 [[XY]], label %raise.entry, label %loop.preheader
; IR: %raise.result = phi double

; IR-LABEL: define {{.*}} @preprocess_fold_body(
; IR: %in = icmp ult i32 %rc, 64
; IR-NEXT: br i1 %in, label %body, label %out
; IR: [[SX:%[0-9]+]] = icmp eq i32 %nx, 16
; IR-NEXT: [[SY:%[0-9]+]] = icmp eq i32 %ny, 16
; IR-NEXT: [[SXY:%[0-9]+]] = and i1 [[SX]], [[SY]]
; IR-NEXT: [[NZ:%[0-9]+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%[0-9]+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%[0-9]+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: [[BXY:%[0-9]+]] = or i32 %by, %bx
; IR-NEXT: [[IN:%[0-9]+]] = icmp samesign ult i32 [[BXY]], 4
; IR-NEXT: [[RAISE:%[0-9]+]] = and i1 [[IN]], [[SHAPE]]
; IR-NEXT: br i1 [[RAISE]], label %raise.entry, label %loop.preheader
; IR: %raise.result = phi double

; IR-LABEL: define {{.*}} @preprocess_ptr_body(
; IR: [[S1:%.+]] = icmp eq i32 %{{.+}}, 16
; IR-NEXT: [[S2:%.+]] = icmp eq i32 %{{.+}}, 16
; IR-NEXT: [[SXY:%.+]] = and i1 [[S1]], [[S2]]
; IR-NEXT: [[NZ:%.+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%.+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%.+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: [[BXY:%.+]] = or i32 %{{.+}}, %{{.+}}
; IR-NEXT: [[IN:%.+]] = icmp samesign ult i32 [[BXY]], 2
; IR-NEXT: [[RAISE:%.+]] = and i1 [[IN]], [[SHAPE]]
; IR-NEXT: br i1 [[RAISE]], label %raise.entry, label %{{.+}}
; IR: %raise.result = phi double

; IR-LABEL: define {{.*}} @preprocess_index_body(
; IR: [[S1:%.+]] = icmp eq i32 %{{.+}}, 16
; IR-NEXT: [[S2:%.+]] = icmp eq i32 %{{.+}}, 16
; IR-NEXT: [[SXY:%.+]] = and i1 [[S1]], [[S2]]
; IR-NEXT: [[NZ:%.+]] = tail call i32 @llvm.nvvm.read.ptx.sreg.ntid.z()
; IR-NEXT: [[SZ:%.+]] = icmp eq i32 [[NZ]], 1
; IR-NEXT: [[SHAPE:%.+]] = and i1 [[SZ]], [[SXY]]
; IR-NEXT: [[BXY:%.+]] = or i32 %{{.+}}, %{{.+}}
; IR-NEXT: [[IN:%.+]] = icmp samesign ult i32 [[BXY]], 2
; IR-NEXT: [[RAISE:%.+]] = and i1 [[IN]], [[SHAPE]]
; IR-NEXT: br i1 [[RAISE]], label %raise.entry, label %{{.+}}
; IR: %raise.result = phi double
; IR: [[COL8:%.+]] = shl nuw nsw i32 %13, 3
; IR-NEXT: [[COL8W:%.+]] = zext nneg i32 [[COL8]] to i64
; IR-NEXT: [[BCOL:%.+]] = getelementptr i8, ptr %1, i64 [[COL8W]]
; IR-NEXT: [[TX8:%.+]] = shl nuw nsw i32 %12, 3
; IR-NEXT: [[TX8W:%.+]] = zext nneg i32 [[TX8]] to i64
; IR-NEXT: [[BACK:%.+]] = sub nsw i64 0, [[TX8W]]
; IR-NEXT: {{%.+}} = getelementptr i8, ptr [[BCOL]], i64 [[BACK]]

source_filename = "loop_guard.cu"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@enzyme_const = dso_local addrspace(1) externally_initialized global i32 0, align 4
@enzyme_dup = dso_local addrspace(1) externally_initialized global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr)], section "llvm.metadata"

define dso_local void @or_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %bx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bxn = mul i32 %bx, %nx
  %col = add i32 %bxn, %tx
  %by = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %byn = mul i32 %by, %ny
  %row = add i32 %byn, %ty
  %r.oob = icmp sgt i32 %row, 47
  %c.oob = icmp ugt i32 %col, 31
  %oob = or i1 %r.oob, %c.oob
  br i1 %oob, label %out, label %body

body:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %aoff = shl nsw i64 %row64, 4
  %arow = getelementptr inbounds double, ptr %A, i64 %aoff
  %bcol = getelementptr inbounds double, ptr %B, i64 %col64
  br label %loop

loop:
  %k = phi i64 [ 0, %body ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %body ], [ %fma, %loop ]
  %aaddr = getelementptr inbounds double, ptr %arow, i64 %k
  %a = load double, ptr %aaddr, align 8
  %koff = shl nsw i64 %k, 5
  %baddr = getelementptr inbounds double, ptr %bcol, i64 %koff
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %coff = shl nsw i64 %row64, 5
  %crow = getelementptr inbounds double, ptr %C, i64 %coff
  %caddr = getelementptr inbounds double, ptr %crow, i64 %col64
  store double %fma, ptr %caddr, align 8
  br label %out

out:
  ret void
}

define dso_local void @one_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %bx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bxn = mul i32 %bx, %nx
  %col = add i32 %bxn, %tx
  %by = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %byn = mul i32 %by, %ny
  %row = add i32 %byn, %ty
  %r.in = icmp slt i32 %row, 48
  br i1 %r.in, label %body, label %out

body:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %aoff = shl nsw i64 %row64, 4
  %arow = getelementptr inbounds double, ptr %A, i64 %aoff
  %bcol = getelementptr inbounds double, ptr %B, i64 %col64
  br label %loop

loop:
  %k = phi i64 [ 0, %body ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %body ], [ %fma, %loop ]
  %aaddr = getelementptr inbounds double, ptr %arow, i64 %k
  %a = load double, ptr %aaddr, align 8
  %koff = shl nsw i64 %k, 5
  %baddr = getelementptr inbounds double, ptr %bcol, i64 %koff
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %coff = shl nsw i64 %row64, 5
  %crow = getelementptr inbounds double, ptr %C, i64 %coff
  %caddr = getelementptr inbounds double, ptr %crow, i64 %col64
  store double %fma, ptr %caddr, align 8
  br label %out

out:
  ret void
}

define dso_local void @and_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %bx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bxn = mul i32 %bx, %nx
  %col = add i32 %bxn, %tx
  %by = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %byn = mul i32 %by, %ny
  %row = add i32 %byn, %ty
  %r.in = icmp ult i32 %row, 48
  %c.in = icmp slt i32 %col, 32
  %in = and i1 %r.in, %c.in
  br i1 %in, label %body, label %out

body:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %aoff = shl nsw i64 %row64, 4
  %arow = getelementptr inbounds double, ptr %A, i64 %aoff
  %bcol = getelementptr inbounds double, ptr %B, i64 %col64
  br label %loop

loop:
  %k = phi i64 [ 0, %body ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %body ], [ %fma, %loop ]
  %aaddr = getelementptr inbounds double, ptr %arow, i64 %k
  %a = load double, ptr %aaddr, align 8
  %koff = shl nsw i64 %k, 5
  %baddr = getelementptr inbounds double, ptr %bcol, i64 %koff
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %coff = shl nsw i64 %row64, 5
  %crow = getelementptr inbounds double, ptr %C, i64 %coff
  %caddr = getelementptr inbounds double, ptr %crow, i64 %col64
  store double %fma, ptr %caddr, align 8
  br label %out

out:
  ret void
}

define dso_local void @fold_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %bx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bxn = mul i32 %bx, %nx
  %col = add i32 %bxn, %tx
  %by = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %byn = mul i32 %by, %ny
  %row = add i32 %byn, %ty
  %rc = or i32 %row, %col
  %in = icmp ult i32 %rc, 64
  br i1 %in, label %body, label %out

body:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %aoff = shl nsw i64 %row64, 4
  %arow = getelementptr inbounds double, ptr %A, i64 %aoff
  %bcol = getelementptr inbounds double, ptr %B, i64 %col64
  br label %loop

loop:
  %k = phi i64 [ 0, %body ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %body ], [ %fma, %loop ]
  %aaddr = getelementptr inbounds double, ptr %arow, i64 %k
  %a = load double, ptr %aaddr, align 8
  %koff = shl nsw i64 %k, 5
  %baddr = getelementptr inbounds double, ptr %bcol, i64 %koff
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %coff = shl nsw i64 %row64, 5
  %crow = getelementptr inbounds double, ptr %C, i64 %coff
  %caddr = getelementptr inbounds double, ptr %crow, i64 %col64
  store double %fma, ptr %caddr, align 8
  br label %out

out:
  ret void
}

define dso_local void @intra_body(ptr noundef readonly captures(none) %A, ptr noundef readonly captures(none) %B, ptr noundef writeonly captures(none) %C) #0 {
entry:
  %bx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %nx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %tx = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %bxn = mul i32 %bx, %nx
  %col = add i32 %bxn, %tx
  %by = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %ny = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %ty = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %byn = mul i32 %by, %ny
  %row = add i32 %byn, %ty
  %some = icmp ult i32 %tx, 8
  br i1 %some, label %body, label %out

body:
  %row64 = sext i32 %row to i64
  %col64 = sext i32 %col to i64
  %aoff = shl nsw i64 %row64, 4
  %arow = getelementptr inbounds double, ptr %A, i64 %aoff
  %bcol = getelementptr inbounds double, ptr %B, i64 %col64
  br label %loop

loop:
  %k = phi i64 [ 0, %body ], [ %k.next, %loop ]
  %acc = phi double [ 0.000000e+00, %body ], [ %fma, %loop ]
  %aaddr = getelementptr inbounds double, ptr %arow, i64 %k
  %a = load double, ptr %aaddr, align 8
  %koff = shl nsw i64 %k, 5
  %baddr = getelementptr inbounds double, ptr %bcol, i64 %koff
  %b = load double, ptr %baddr, align 8
  %fma = tail call double @llvm.fmuladd.f64(double %a, double %b, double %acc)
  %k.next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %k.next, 16
  br i1 %done, label %exit, label %loop

exit:
  %coff = shl nsw i64 %row64, 5
  %crow = getelementptr inbounds double, ptr %C, i64 %coff
  %caddr = getelementptr inbounds double, ptr %crow, i64 %col64
  store double %fma, ptr %caddr, align 8
  br label %out

out:
  ret void
}

define dso_local ptx_kernel void @or_body_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %dC) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %dup = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @or_body, i32 noundef %const, ptr noundef %A, i32 noundef %const, ptr noundef %B, i32 noundef %dup, ptr noundef %C, ptr noundef %dC) #2
  ret void
}

define dso_local ptx_kernel void @one_body_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %dC) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %dup = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @one_body, i32 noundef %const, ptr noundef %A, i32 noundef %const, ptr noundef %B, i32 noundef %dup, ptr noundef %C, ptr noundef %dC) #2
  ret void
}

define dso_local ptx_kernel void @and_body_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %dC) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %dup = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @and_body, i32 noundef %const, ptr noundef %A, i32 noundef %const, ptr noundef %B, i32 noundef %dup, ptr noundef %C, ptr noundef %dC) #2
  ret void
}

define dso_local ptx_kernel void @fold_body_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %dC) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %dup = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @fold_body, i32 noundef %const, ptr noundef %A, i32 noundef %const, ptr noundef %B, i32 noundef %dup, ptr noundef %C, ptr noundef %dC) #2
  ret void
}

define dso_local ptx_kernel void @intra_body_kernel(ptr noundef %A, ptr noundef %B, ptr noundef %C, ptr noundef %dC) #1 {
  %const = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %dup = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @intra_body, i32 noundef %const, ptr noundef %A, i32 noundef %const, ptr noundef %B, i32 noundef %dup, ptr noundef %C, ptr noundef %dC) #2
  ret void
}

define dso_local void @ptr_body(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef readonly captures(none) %1, ptr nofree noundef writeonly captures(none) %2) #3 {
  %4 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %5 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %6 = mul nuw nsw i32 %4, %5
  %7 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %8 = add nuw nsw i32 %6, %7
  %9 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %10 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = mul i32 %9, %10
  %12 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %13 = add i32 %11, %12
  %14 = icmp samesign ugt i32 %8, 39
  %15 = icmp sgt i32 %13, 31
  %16 = or i1 %14, %15
  br i1 %16, label %39, label %17

17:                                               ; preds = %3
  %18 = zext nneg i32 %8 to i64
  %19 = shl nuw nsw i64 %18, 7
  %20 = getelementptr inbounds nuw i8, ptr %0, i64 %19
  %21 = sext i32 %13 to i64
  %22 = getelementptr inbounds [8 x i8], ptr %1, i64 %21
  br label %27

23:                                               ; preds = %27
  %24 = shl nuw nsw i64 %18, 8
  %25 = getelementptr i8, ptr %2, i64 %24
  %26 = getelementptr [8 x i8], ptr %25, i64 %21
  store double %36, ptr %26, align 8, !tbaa !11
  br label %39

27:                                               ; preds = %17, %27
  %28 = phi i32 [ 0, %17 ], [ %37, %27 ]
  %29 = phi double [ 0.000000e+00, %17 ], [ %36, %27 ]
  %30 = zext nneg i32 %28 to i64
  %31 = getelementptr inbounds nuw [8 x i8], ptr %20, i64 %30
  %32 = load double, ptr %31, align 8, !tbaa !11
  %33 = shl nuw nsw i64 %30, 8
  %34 = getelementptr inbounds nuw i8, ptr %22, i64 %33
  %35 = load double, ptr %34, align 8, !tbaa !11
  %36 = tail call double @llvm.fmuladd.f64(double %32, double %35, double %29)
  %37 = add nuw nsw i32 %28, 1
  %38 = icmp eq i32 %37, 16
  br i1 %38, label %23, label %27, !llvm.loop !13

39:                                               ; preds = %3, %23
  ret void
}

define dso_local void @index_body(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef readonly captures(none) %1, ptr nofree noundef writeonly captures(none) %2) #3 {
  %4 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %5 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %6 = mul nuw nsw i32 %4, %5
  %7 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %8 = add nuw nsw i32 %6, %7
  %9 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %10 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %11 = mul i32 %9, %10
  %12 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %13 = add i32 %11, %12
  %14 = icmp samesign ugt i32 %8, 39
  %15 = icmp sgt i32 %13, 31
  %16 = or i1 %14, %15
  br i1 %16, label %39, label %17

17:                                               ; preds = %3
  %18 = shl nuw nsw i32 %8, 4
  br label %24

19:                                               ; preds = %24
  %20 = shl nuw nsw i32 %8, 5
  %21 = add nsw i32 %20, %13
  %22 = sext i32 %21 to i64
  %23 = getelementptr inbounds [8 x i8], ptr %2, i64 %22
  store double %36, ptr %23, align 8, !tbaa !11
  br label %39

24:                                               ; preds = %17, %24
  %25 = phi i32 [ 0, %17 ], [ %37, %24 ]
  %26 = phi double [ 0.000000e+00, %17 ], [ %36, %24 ]
  %27 = add nuw nsw i32 %25, %18
  %28 = zext nneg i32 %27 to i64
  %29 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %28
  %30 = load double, ptr %29, align 8, !tbaa !11
  %31 = shl nuw nsw i32 %25, 5
  %32 = add nsw i32 %31, %13
  %33 = sext i32 %32 to i64
  %34 = getelementptr inbounds [8 x i8], ptr %1, i64 %33
  %35 = load double, ptr %34, align 8, !tbaa !11
  %36 = tail call double @llvm.fmuladd.f64(double %30, double %35, double %26)
  %37 = add nuw nsw i32 %25, 1
  %38 = icmp eq i32 %37, 16
  br i1 %38, label %19, label %24, !llvm.loop !16

39:                                               ; preds = %3, %19
  ret void
}

define dso_local void @gather_body(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef readonly captures(none) %1, ptr nofree noundef writeonly captures(none) %2, ptr nofree noundef readonly captures(none) %3) #3 {
  %5 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
  %6 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.y()
  %7 = mul nuw nsw i32 %5, %6
  %8 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %9 = add nuw nsw i32 %7, %8
  %10 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
  %11 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
  %12 = mul i32 %10, %11
  %13 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %14 = add i32 %12, %13
  %15 = icmp samesign ugt i32 %9, 39
  %16 = icmp sgt i32 %14, 31
  %17 = or i1 %15, %16
  br i1 %17, label %43, label %18

18:                                               ; preds = %4
  %19 = shl nuw nsw i32 %9, 4
  br label %25

20:                                               ; preds = %25
  %21 = shl nuw nsw i32 %9, 5
  %22 = add nsw i32 %21, %14
  %23 = sext i32 %22 to i64
  %24 = getelementptr inbounds [8 x i8], ptr %2, i64 %23
  store double %40, ptr %24, align 8, !tbaa !11
  br label %43

25:                                               ; preds = %18, %25
  %26 = phi i32 [ 0, %18 ], [ %41, %25 ]
  %27 = phi double [ 0.000000e+00, %18 ], [ %40, %25 ]
  %28 = add nuw nsw i32 %26, %19
  %29 = zext nneg i32 %28 to i64
  %30 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %29
  %31 = load double, ptr %30, align 8, !tbaa !11
  %32 = zext nneg i32 %26 to i64
  %33 = getelementptr inbounds nuw [4 x i8], ptr %3, i64 %32
  %34 = load i32, ptr %33, align 4, !tbaa !17
  %35 = shl nsw i32 %34, 5
  %36 = add nsw i32 %35, %14
  %37 = sext i32 %36 to i64
  %38 = getelementptr inbounds [8 x i8], ptr %1, i64 %37
  %39 = load double, ptr %38, align 8, !tbaa !11
  %40 = tail call double @llvm.fmuladd.f64(double %31, double %39, double %27)
  %41 = add nuw nsw i32 %26, 1
  %42 = icmp eq i32 %41, 16
  br i1 %42, label %20, label %25, !llvm.loop !18

43:                                               ; preds = %4, %20
  ret void
}

define dso_local ptx_kernel void @_Z10ptr_kernelPKdS0_PdS1_(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3) local_unnamed_addr #4 {
  %5 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4, !tbaa !17
  %6 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4, !tbaa !17
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @ptr_body, i32 noundef %5, ptr noundef %0, i32 noundef %5, ptr noundef %1, i32 noundef %6, ptr noundef %2, ptr noundef %3) #2
  ret void
}

define dso_local ptx_kernel void @_Z12index_kernelPKdS0_PdS1_(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3) local_unnamed_addr #4 {
  %5 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4, !tbaa !17
  %6 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4, !tbaa !17
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @index_body, i32 noundef %5, ptr noundef %0, i32 noundef %5, ptr noundef %1, i32 noundef %6, ptr noundef %2, ptr noundef %3) #2
  ret void
}

define dso_local ptx_kernel void @_Z13gather_kernelPKdS0_PdS1_PKi(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3, ptr noundef %4) local_unnamed_addr #4 {
  %6 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4, !tbaa !17
  %7 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4, !tbaa !17
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_iPKiEET_PvDpT0_(ptr noundef nonnull @gather_body, i32 noundef %6, ptr noundef %0, i32 noundef %6, ptr noundef %1, i32 noundef %7, ptr noundef %2, ptr noundef %3, i32 noundef %6, ptr noundef %4) #2
  ret void
}

declare dso_local void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_iPKiEET_PvDpT0_(ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, ptr noundef, i32 noundef, ptr noundef) local_unnamed_addr #2
declare dso_local void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, ptr noundef) local_unnamed_addr #2
declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.y()
declare noundef range(i32 0, 2147483647) i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()
declare noundef range(i32 0, 65535) i32 @llvm.nvvm.read.ptx.sreg.ctaid.y()
declare noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.x()
declare noundef range(i32 1, 1025) i32 @llvm.nvvm.read.ptx.sreg.ntid.y()


attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind memory(argmem: readwrite) "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #1 = { convergent mustprogress noinline norecurse nounwind "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #2 = { convergent nounwind "uniform-work-group-size" }
attributes #3 = { mustprogress nofree noinline norecurse nosync nounwind memory(argmem: readwrite) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88" "uniform-work-group-size" }
attributes #4 = { convergent mustprogress noinline norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88" "uniform-work-group-size" }

!8 = !{!"int", !9, i64 0}
!9 = !{!"omnipotent char", !10, i64 0}
!10 = !{!"Simple C++ TBAA"}
!11 = !{!12, !12, i64 0}
!12 = !{!"double", !9, i64 0}
!13 = distinct !{!13, !14, !15}
!14 = !{!"llvm.loop.mustprogress"}
!15 = !{!"llvm.loop.unroll.disable"}
!16 = distinct !{!16, !14, !15}
!17 = !{!8, !8, i64 0}
!18 = distinct !{!18, !14, !15}
