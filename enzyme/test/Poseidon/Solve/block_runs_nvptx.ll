; RUN: rm -rf %t && split-file %s %t
; RUN: sed -E '/^f(pext_float_to_double|ptrunc_double_to_float),/s/,[^,]*$/,512/' %cost_models/cm_sm_120_synthetic.csv > %t/cm.csv
; RUN: %opt %t/kernel.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%t/cm.csv -poseidon-tau=1e-3 \
; RUN:   -poseidon-print -S -poseidon-cache=%t/c 2>&1 | FileCheck %s
; RUN: %opt %t/never.ll %newLoadEnzyme -passes="poseidon,poseidon-finalize" \
; RUN:   -poseidon-kernels=.* -poseidon-profile-use=%t/prof -poseidon-early-prune -poseidon-enable-algebraic=false \
; RUN:   -poseidon-precision-expansions=false -poseidon-precision-three-tier=false \
; RUN:   -poseidon-precision-tier-step=100 -poseidon-cost-model=%t/cm.csv -poseidon-tau=1e-3 \
; RUN:   -poseidon-print -S -poseidon-cache=%t/n 2>&1 | FileCheck --check-prefix=NEVER %s

; 64 of the 1024 threads run the site, whose operations are all in loops, so
; that no count of the profile is the site's. Each run of the site's first
; block takes the first loop, whose 128 iterations bound the 1024 runs the
; grid allows it, and with them the price of the two conversions there. FP32,
; which the solver's sum has convert the inputs in the loops, is off its
; frontier and still priced whole.

; CHECK: [poseidon] strategy of 2 step(s), uniform: the units' prices sum to 1.001953e+00, the whole site costs -8.215763e-01
; CHECK: selected cost=-8.215763e-01
; CHECK: [poseidon] pin: k:P0=All FP64(0%) + FP32(100%),k:P1=All FP64(0%) + FP32(100%)

; The run never took %rare, of whose operations the profile has no record, so
; that the conversion it needs costs nothing.

; NEVER: [poseidon] strategy of 1 step(s): the units' prices sum to -5.536024e-01, the whole site costs -6.735642e-01
; NEVER: [poseidon] pin: never:P0=All FP64(0%) + FP32(100%)

;--- prof/k.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 4
CanonicalHash = 738e4986cd327312
0
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 256.0
	SumGrad = 128.0
	SumAbsGrad = 128.0
	Exec = 128
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
1
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
2
	MinRes = 1.0
	MaxRes = 8.0
	SumSens = 2048.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 3
	Operand[0] = [1.0, 2.0, 1.0]
	Operand[1] = [1.0, 2.0, 1.0]
	Operand[2] = [1.0, 2.0, 1.0]
;--- prof/never.fpprofile
MaxBlockDims = 256 1 1
MaxGridDims = 4 1 1
LaunchCount = 4
CanonicalHash = 81a13ba3c6f3cb11
0
	MinRes = 1.0
	MaxRes = 1.1
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 1.1, 1.0]
	Operand[1] = [1.0, 1.1, 1.0]
1
	MinRes = 1.0
	MaxRes = 1.1
	SumSens = 1024.0
	SumGrad = 1024.0
	SumAbsGrad = 1024.0
	Exec = 1024
	NumOperands = 2
	Operand[0] = [1.0, 1.1, 1.0]
	Operand[1] = [1.0, 1.1, 1.0]
;--- kernel.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @k(ptr noundef readonly captures(none) %in, ptr noundef writeonly captures(none) %out, i32 noundef %m, i32 noundef %l) #0 {
entry:
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %runs = icmp samesign ult i32 %tid, 16
  br i1 %runs, label %first, label %exit

first:
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [16 x i8], ptr %in, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  br label %loop

loop:
  %n = phi i32 [ 0, %first ], [ %n.next, %loop ]
  %x = phi double [ %a, %first ], [ %x.next, %loop ]
  %x.next = tail call double @llvm.fmuladd.f64(double %x, double %b, double %a)
  %n.next = add nuw nsw i32 %n, 1
  %done = icmp eq i32 %n.next, %m
  br i1 %done, label %second, label %loop

second:
  %j = phi i32 [ 0, %loop ], [ %j.next, %second ]
  %y = phi double [ %x.next, %loop ], [ %y.next, %second ]
  %t = fmul double %y, %b
  %y.next = tail call double @llvm.fmuladd.f64(double %t, double %t, double %a)
  %j.next = add nuw nsw i32 %j, 1
  %end = icmp eq i32 %j.next, %l
  br i1 %end, label %last, label %second

last:
  %po = getelementptr inbounds nuw [8 x i8], ptr %out, i64 %i
  store double %y.next, ptr %po, align 8
  br label %exit

exit:
  ret void
}

declare double @llvm.fmuladd.f64(double, double, double)
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
;--- never.ll
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

define ptx_kernel void @never(ptr noundef captures(none) %p) #0 {
  %tid = tail call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %i = zext nneg i32 %tid to i64
  %pa = getelementptr inbounds nuw [16 x i8], ptr %p, i64 %i
  %pb = getelementptr inbounds nuw i8, ptr %pa, i64 8
  %a = load double, ptr %pa, align 8
  %b = load double, ptr %pb, align 8
  %x = fmul double %a, %b
  %y = fmul double %x, %b
  %seen = fcmp oeq double %a, 7.0
  br i1 %seen, label %rare, label %join

rare:
  %q = fdiv double %x, %b
  store double %q, ptr %pb, align 8
  br label %join

join:
  store double %y, ptr %pa, align 8
  ret void
}

declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x()
attributes #0 = { mustprogress nofree norecurse nosync nounwind willreturn "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" }
