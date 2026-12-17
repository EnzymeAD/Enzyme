; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL

; Regression test for https://github.com/EnzymeAD/Enzyme/issues/4058:
; legalCombinedForwardReverse must propagate memory dependencies transitively
; through instructions that both read and write memory (such as llvm.memcpy).
; Otherwise @chunk and the subsequent memcpy can be deferred to the reverse
; sweep while a forward loop still reads the memcpy destination to compute a
; Duplicated output.

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

@fmt_loop = private constant [25 x i8] c"loop %.4f %.4f %.4f\0A\00\00\00\00\00"
@fmt_chain = private constant [26 x i8] c"chain %.4f %.4f %.4f\0A\00\00\00\00\00"
@fmt_sbb = private constant [20 x i8] c"sbb %.4f %.4f\0A\00\00\00\00\00\00"

define internal void @chunk(ptr noalias noundef nonnull align 8 dereferenceable(672) %poly) noinline {
entry:
  %p1 = getelementptr inbounds double, ptr %poly, i64 1
  %v1 = load double, ptr %p1, align 8
  %p10 = getelementptr inbounds double, ptr %poly, i64 10
  %v10 = load double, ptr %p10, align 8
  %mul = fmul double %v1, %v10
  %p54 = getelementptr inbounds double, ptr %poly, i64 54
  store double %mul, ptr %p54, align 8
  ret void
}

; Case 1: issue #4058 — @chunk writes %poly1, memcpy copies %poly1 -> %poly2,
; loop reads %poly2 and accumulates into Duplicated %res.
define void @f_loop(ptr noalias readonly %x, ptr noalias readonly %w, ptr noalias %res) noinline {
entry:
  %poly1 = alloca [84 x double], align 8
  %poly2 = alloca [84 x double], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %poly1, i8 0, i64 672, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly1, ptr align 8 %x, i64 56, i1 false)
  call void @chunk(ptr %poly1)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
  %init = load double, ptr %res, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ %init, %entry ], [ %add, %loop ]
  %wp = getelementptr inbounds double, ptr %w, i64 %i
  %wv = load double, ptr %wp, align 8
  %pp = getelementptr inbounds double, ptr %poly2, i64 %i
  %pv = load double, ptr %pp, align 8
  %prod = fmul double %wv, %pv
  %add = fadd double %acc, %prod
  %inc = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %inc, 84
  br i1 %cond, label %exit, label %loop

exit:
  store double %add, ptr %res, align 8
  ret void
}

; Case 2: multi-hop memcpy chain (%poly1 -> %poly2 -> %poly3 -> loop).
define void @f_chain(ptr noalias readonly %x, ptr noalias readonly %w, ptr noalias %res) noinline {
entry:
  %poly1 = alloca [84 x double], align 8
  %poly2 = alloca [84 x double], align 8
  %poly3 = alloca [84 x double], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %poly1, i8 0, i64 672, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly1, ptr align 8 %x, i64 56, i1 false)
  call void @chunk(ptr %poly1)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly3, ptr align 8 %poly2, i64 672, i1 false)
  %init = load double, ptr %res, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ %init, %entry ], [ %add, %loop ]
  %wp = getelementptr inbounds double, ptr %w, i64 %i
  %wv = load double, ptr %wp, align 8
  %pp = getelementptr inbounds double, ptr %poly3, i64 %i
  %pv = load double, ptr %pp, align 8
  %prod = fmul double %wv, %pv
  %add = fadd double %acc, %prod
  %inc = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %inc, 84
  br i1 %cond, label %exit, label %loop

exit:
  store double %add, ptr %res, align 8
  ret void
}

; Case 3: valid single-BB pure-float memcpy chain can still use combined mode.
define void @f_singlebb(ptr noalias readonly %x, ptr noalias readonly %w, ptr noalias %res) noinline {
entry:
  %poly1 = alloca [84 x double], align 8
  %poly2 = alloca [84 x double], align 8
  call void @llvm.memset.p0.i64(ptr align 8 %poly1, i8 0, i64 672, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly1, ptr align 8 %x, i64 56, i1 false)
  call void @chunk(ptr %poly1)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
  %wv = load double, ptr %w, align 8
  %pv = load double, ptr %poly2, align 8
  %prod = fmul double %wv, %pv
  %init = load double, ptr %res, align 8
  %add = fadd double %init, %prod
  store double %add, ptr %res, align 8
  ret void
}

define i32 @main() {
entry:
  %x = alloca [7 x double], align 8
  %dx = alloca [7 x double], align 8
  %w = alloca [84 x double], align 8
  %p = alloca double, align 8
  %res = alloca double, align 8
  %dres = alloca double, align 8
  store [7 x double] [double 0.5, double 0.6, double 0.7, double 0.8, double 0.9, double 1.0, double 1.1], ptr %x, align 8
  call void @llvm.memset.p0.i64(ptr align 8 %dx, i8 0, i64 56, i1 false)
  br label %initw

initw:
  %i = phi i64 [ 0, %entry ], [ %inc, %initw ]
  %wp = getelementptr inbounds [84 x double], ptr %w, i64 0, i64 %i
  store double 0.5, ptr %wp, align 8
  %inc = add nuw nsw i64 %i, 1
  %cond = icmp eq i64 %inc, 84
  br i1 %cond, label %run, label %initw

run:
  ; Case 1: issue #4058
  store double 0.0, ptr %p, align 8
  call void @f_loop(ptr %x, ptr %w, ptr %p)
  store double 0.0, ptr %res, align 8
  store double 1.0, ptr %dres, align 8
  call void (...) @__enzyme_autodiff(ptr @f_loop, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %pv = load double, ptr %p, align 8
  %rv = load double, ptr %res, align 8
  %dx0 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_loop, double %pv, double %rv, double %dx0)

  ; Case 2: multi-hop memcpy chain
  call void @llvm.memset.p0.i64(ptr align 8 %dx, i8 0, i64 56, i1 false)
  store double 0.0, ptr %p, align 8
  call void @f_chain(ptr %x, ptr %w, ptr %p)
  store double 0.0, ptr %res, align 8
  store double 1.0, ptr %dres, align 8
  call void (...) @__enzyme_autodiff(ptr @f_chain, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %cpv = load double, ptr %p, align 8
  %crv = load double, ptr %res, align 8
  %cdx0 = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_chain, double %cpv, double %crv, double %cdx0)

  ; Case 3: single-BB valid combined
  call void @llvm.memset.p0.i64(ptr align 8 %dx, i8 0, i64 56, i1 false)
  store double 1.0, ptr %res, align 8
  store double 1.0, ptr %dres, align 8
  call void (...) @__enzyme_autodiff(ptr @f_singlebb, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_dup", ptr %res, ptr %dres)
  %sbb_r = load double, ptr %res, align 8
  %sbb_dx = load double, ptr %dx, align 8
  call i32 (ptr, ...) @printf(ptr @fmt_sbb, double %sbb_r, double %sbb_dx)
  ret i32 0
}

; EVAL: loop 2.8000 2.8000 0.5000
; EVAL-NEXT: chain 2.8000 2.8000 0.5000
; EVAL-NEXT: sbb 1.2500 0.5000

; CHECK: define internal void @diffef_loop(
; CHECK: entry:
; CHECK: call void @augmented_chunk(ptr %poly1, ptr %"poly1'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
; CHECK: br label %loop
; CHECK: call void @diffechunk(ptr %poly1, ptr %"poly1'ipa")
; CHECK-NOT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2

; CHECK: define internal void @diffef_chain(
; CHECK: entry:
; CHECK: call void @augmented_chunk{{.*}}(ptr %poly1, ptr %"poly1'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly3, ptr align 8 %poly2, i64 672, i1 false)
; CHECK: br label %loop
; CHECK: call void @diffechunk{{.*}}(ptr %poly1, ptr %"poly1'ipa")
; CHECK-NOT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2

; CHECK: define internal void @diffef_singlebb(
; CHECK: call void @diffechunk{{.*}}(ptr %poly1, ptr %"poly1'ipa")
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 8 %poly2, ptr align 8 %poly1, i64 672, i1 false)
; CHECK-NEXT: %pv = load double, ptr %poly2, align 8
; CHECK-NEXT: %prod = fmul double %wv, %pv
; CHECK-NEXT: %add = fadd double %init, %prod
; CHECK-NEXT: store double %add, ptr %res, align 8
