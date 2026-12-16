; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL

; Regression test for WAW hazard checking in legalCombinedForwardReverse:
; Deferring a call (or a dependent write in its usetree) into the reverse pass
; is illegal when a subsequent unmoved write (or a later loop iteration of the
; same write) overwrites aliasing memory.

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

@fmt_waw = private constant [25 x i8] c"waw %.4f %.4f %.4f\0A\00\00\00\00\00\00"
@fmt_waw2 = private constant [26 x i8] c"waw2 %.4f %.4f %.4f\0A\00\00\00\00\00\00"
@fmt_loop = private constant [36 x i8] c"loop %.4f %.4f %.4f %.4f\0A\00\00\00\00\00\00\00\00\00\00\00"
@fmt_ok = private constant [25 x i8] c"ok %.4f %.4f %.4f\0A\00\00\00\00\00\00\00"

define internal void @write_only_chunk(ptr noalias readonly %x, ptr noalias writeonly %out) noinline {
entry:
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

; Case 1: direct WAW between write-only subcall and subsequent store to %out.
define void @f_waw(ptr noalias readonly %x, ptr noalias %out) noinline {
entry:
  call void @write_only_chunk(ptr %x, ptr %out)
  store double 5.0, ptr %out, align 8
  ret void
}

; Case 2: indirect WAW between deferred store in usetree and subsequent store to %out.
define void @f_waw2(ptr noalias readonly %x, ptr noalias %out) noinline {
entry:
  %tmp = alloca double, align 8
  call void @write_only_chunk(ptr %x, ptr %tmp)
  %v = load double, ptr %tmp, align 8
  store double %v, ptr %out, align 8
  store double 5.0, ptr %out, align 8
  ret void
}

; Case 3: loop-carried WAW — running write_only_chunk in reverse loop order
; leaves iteration 0's write in %out instead of iteration 2's write.
define void @f_waw_loop(ptr noalias readonly %x, ptr noalias %out) noinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  call void @write_only_chunk(ptr %xp, ptr %out)
  %inc = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %inc, 3
  br i1 %cond, label %exit, label %loop

exit:
  ret void
}

; Case 4: no WAW when subsequent store writes to a disjoint noalias destination.
define void @f_no_waw(ptr noalias readonly %x, ptr noalias %out1, ptr noalias %out2) noinline {
entry:
  call void @write_only_chunk(ptr %x, ptr %out1)
  store double 5.0, ptr %out2, align 8
  ret void
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %out = alloca double, align 8
  %dout = alloca double, align 8

  ; Case 1: direct WAW
  store double 3.0, ptr %x, align 8
  store double 0.0, ptr %dx, align 8
  store double 0.0, ptr %out, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_autodiff(ptr @f_waw, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %o1 = load double, ptr %out, align 8
  %do1 = load double, ptr %dout, align 8
  %dx1 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_waw, double %o1, double %do1, double %dx1)

  ; Case 2: indirect WAW
  store double 3.0, ptr %x, align 8
  store double 0.0, ptr %dx, align 8
  store double 0.0, ptr %out, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_autodiff(ptr @f_waw2, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %o2 = load double, ptr %out, align 8
  %do2 = load double, ptr %dout, align 8
  %dx2 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_waw2, double %o2, double %do2, double %dx2)

  ; Case 3: loop-carried WAW
  %xs = alloca [3 x double], align 8
  %dxs = alloca [3 x double], align 8
  store [3 x double] [double 2.0, double 3.0, double 4.0], ptr %xs, align 8
  store [3 x double] zeroinitializer, ptr %dxs, align 8
  store double 0.0, ptr %out, align 8
  store double 1.0, ptr %dout, align 8
  call void (...) @__enzyme_autodiff(ptr @f_waw_loop, metadata !"enzyme_dup", ptr %xs, ptr %dxs, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %ol = load double, ptr %out, align 8
  %dxs0 = load double, ptr %dxs, align 8
  %dxs1p = getelementptr inbounds [3 x double], ptr %dxs, i64 0, i64 1
  %dxs1 = load double, ptr %dxs1p, align 8
  %dxs2p = getelementptr inbounds [3 x double], ptr %dxs, i64 0, i64 2
  %dxs2 = load double, ptr %dxs2p, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_loop, double %ol, double %dxs0, double %dxs1, double %dxs2)

  ; Case 4: no WAW (disjoint destinations)
  %out2 = alloca double, align 8
  %dout2 = alloca double, align 8
  store double 3.0, ptr %x, align 8
  store double 0.0, ptr %dx, align 8
  store double 0.0, ptr %out, align 8
  store double 1.0, ptr %dout, align 8
  store double 0.0, ptr %out2, align 8
  store double 1.0, ptr %dout2, align 8
  call void (...) @__enzyme_autodiff(ptr @f_no_waw, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %out2, ptr %dout2)
  %ok1 = load double, ptr %out, align 8
  %ok2 = load double, ptr %out2, align 8
  %okdx = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_ok, double %ok1, double %ok2, double %okdx)
  ret i32 0
}

; EVAL: waw 5.0000 0.0000 0.0000
; EVAL-NEXT: waw2 5.0000 0.0000 0.0000
; EVAL-NEXT: loop 16.0000 0.0000 0.0000 8.0000
; EVAL-NEXT: ok 9.0000 5.0000 6.0000

; CHECK: define internal void @diffef_waw(
; CHECK: entry:
; CHECK-NEXT: call void @augmented_write_only_chunk(ptr %x, ptr %"x'", ptr %out, ptr %"out'")
; CHECK-NEXT: store double 5.000000e+00, ptr %out, align 8

; CHECK: define internal void @diffef_waw2(
; CHECK: entry:
; CHECK: call void @augmented_write_only_chunk{{.*}}(ptr %x, ptr %"x'", ptr %tmp, ptr %"tmp'ipa")
; CHECK-NEXT: %v = load double, ptr %tmp, align 8
; CHECK-NEXT: store double %v, ptr %out, align 8
; CHECK-NEXT: store double 5.000000e+00, ptr %out, align 8

; CHECK: define internal void @diffef_waw_loop(
; CHECK: loop:
; CHECK: call void @augmented_write_only_chunk{{.*}}(ptr %xp, ptr %"xp'ipg", ptr %out, ptr %"out'")

; CHECK: define internal void @diffef_no_waw(
; CHECK: entry:
; CHECK-NOT: @augmented_write_only_chunk
; CHECK: store double 5.000000e+00, ptr %out2, align 8
; CHECK: call void @diffewrite_only_chunk{{.*}}(ptr %x, ptr %"x'", ptr %out1, ptr %"out1'")
