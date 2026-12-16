; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL

; Regression test for non-float MemTransferInst in legalCombinedForwardReverse:
; SubTransferHelper emits a forward-pass shadow copy for any non-float segment
; of an active-destination MemTransferInst. If the call that initializes the
; source memory is deferred to the reverse sweep, the forward shadow copy reads
; uninitialized shadow memory. Pure-float MemTransferInsts only need reverse
; shadow accumulation and can still use combined forward/reverse mode.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

%mixed = type { ptr, double }

@fmt_ptr = private constant [13 x i8] c"ptr %d %d\0A\00\00\00"
@fmt_mix = private constant [26 x i8] c"mix %d %d %.4f %.4f\0A\00\00\00\00\00\00"
@fmt_flt = private constant [25 x i8] c"flt %.4f %.4f %.4f\0A\00\00\00\00\00\00"

define internal void @write_ptr(ptr noalias %x, ptr noalias writeonly %out) noinline {
entry:
  store ptr %x, ptr %out, align 8
  ret void
}

; Case 1: pointer-only memcpy into active destination must not combine @write_ptr.
define void @f_ptr_memcpy(ptr noalias %x, ptr noalias %out) noinline {
entry:
  %tmp = alloca ptr, align 8
  call void @write_ptr(ptr %x, ptr %tmp)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 8, i1 false)
  ret void
}

define internal void @write_mixed(ptr noalias %x, ptr noalias writeonly %out) noinline {
entry:
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store ptr %x, ptr %out, align 8
  %fp = getelementptr inbounds %mixed, ptr %out, i64 0, i32 1
  store double %sq, ptr %fp, align 8
  ret void
}

; Case 2: mixed { ptr, double } struct memcpy must not combine @write_mixed.
define void @f_mixed_memcpy(ptr noalias %x, ptr noalias %out) noinline {
entry:
  %tmp = alloca %mixed, align 8
  call void @write_mixed(ptr %x, ptr %tmp)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 16, i1 false)
  ret void
}

define internal void @write_floats(ptr noalias readonly %x, ptr noalias writeonly %out) noinline {
entry:
  %v = load double, ptr %x, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  %p80 = getelementptr inbounds double, ptr %out, i64 80
  store double %v, ptr %p80, align 8
  ret void
}

; Case 3: pure-float memcpy (even larger than MaxTypeOffset = 500 bytes) only
; performs reverse-pass shadow accumulation and can still use combined mode.
define void @f_float_memcpy(ptr noalias readonly %x, ptr noalias %out) noinline {
entry:
  %tmp = alloca [84 x double], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %tmp, i8 0, i64 672, i1 false)
  call void @write_floats(ptr %x, ptr %tmp)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 672, i1 false)
  ret void
}

define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  store double 3.0, ptr %x, align 8
  store double 0.0, ptr %dx, align 8

  ; Case 1: pointer memcpy
  %pout = alloca ptr, align 8
  %pdout = alloca ptr, align 8
  store ptr null, ptr %pout, align 8
  store ptr null, ptr %pdout, align 8
  call void (...) @__enzyme_autodiff(ptr @f_ptr_memcpy, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %pout, ptr %pdout)
  %pv = load ptr, ptr %pout, align 8
  %pdv = load ptr, ptr %pdout, align 8
  %peq1 = icmp eq ptr %pv, %x
  %peq2 = icmp eq ptr %pdv, %dx
  %peq1i = zext i1 %peq1 to i32
  %peq2i = zext i1 %peq2 to i32
  call i32 (ptr, ...) @printf(ptr @fmt_ptr, i32 %peq1i, i32 %peq2i)

  ; Case 2: mixed { ptr, double } memcpy
  %mout = alloca %mixed, align 8
  %mdout = alloca %mixed, align 8
  call void @llvm.memset.p0.i64(ptr align 8 %mout, i8 0, i64 16, i1 false)
  call void @llvm.memset.p0.i64(ptr align 8 %mdout, i8 0, i64 16, i1 false)
  %mdout_f = getelementptr inbounds %mixed, ptr %mdout, i64 0, i32 1
  store double 1.0, ptr %mdout_f, align 8
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @f_mixed_memcpy, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %mout, ptr %mdout)
  %mpv = load ptr, ptr %mout, align 8
  %mpdv = load ptr, ptr %mdout, align 8
  %meq1 = icmp eq ptr %mpv, %x
  %meq2 = icmp eq ptr %mpdv, %dx
  %meq1i = zext i1 %meq1 to i32
  %meq2i = zext i1 %meq2 to i32
  %mout_f = getelementptr inbounds %mixed, ptr %mout, i64 0, i32 1
  %mfv = load double, ptr %mout_f, align 8
  %mdx = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_mix, i32 %meq1i, i32 %meq2i, double %mfv, double %mdx)

  ; Case 3: pure-float memcpy (>500 bytes)
  %fout = alloca [84 x double], align 8
  %fdout = alloca [84 x double], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %fout, i8 0, i64 672, i1 false)
  call void @llvm.memset.p0.i64(ptr align 8 %fdout, i8 0, i64 672, i1 false)
  store double 1.0, ptr %fdout, align 8
  %fdout80 = getelementptr inbounds [84 x double], ptr %fdout, i64 0, i64 80
  store double 1.0, ptr %fdout80, align 8
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @f_float_memcpy, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %fout, ptr %fdout)
  %fo0 = load double, ptr %fout, align 8
  %fout80 = getelementptr inbounds [84 x double], ptr %fout, i64 0, i64 80
  %fo80 = load double, ptr %fout80, align 8
  %fdx = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_flt, double %fo0, double %fo80, double %fdx)
  ret i32 0
}

; EVAL: ptr 1 1
; EVAL-NEXT: mix 1 1 9.0000 6.0000
; EVAL-NEXT: flt 9.0000 3.0000 7.0000

; CHECK: define internal void @diffef_ptr_memcpy(
; CHECK: entry:
; CHECK: call void @augmented_write_ptr(ptr %x, ptr %"x'", ptr %tmp, ptr %"tmp'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %"out'", ptr align 8 %"tmp'ipa", i64 8, i1 false)
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 8, i1 false)

; CHECK: define internal void @diffef_mixed_memcpy(
; CHECK: entry:
; CHECK: call void @augmented_write_mixed(ptr %x, ptr %"x'", ptr %tmp, ptr %"tmp'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %"out'", ptr align 8 %"tmp'ipa", i64 8, i1 false)
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 16, i1 false)

; CHECK: define internal void @diffef_float_memcpy(
; CHECK: entry:
; CHECK-NOT: @augmented_write_floats
; CHECK: call void @diffewrite_floats(ptr %x, ptr %"x'", ptr %tmp, ptr %"tmp'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %out, ptr align 8 %tmp, i64 672, i1 false)
