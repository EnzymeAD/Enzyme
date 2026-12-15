; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s

; Regression test preserving combined-mode forward/reverse movement coverage
; from #2409 after #4092 proved the constant-input @a1 call in combined_nort.ll
; and combined_rt.ll inactive. When @callee has an active readable input (%x),
; legalCombinedForwardReverse moves @callee into the reverse pass; in runtime-
; activity mode, the dependent memcpy is also moved via postCreate and its
; operands defined in %work must be rematerialized via lookupM.

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
declare double @__enzyme_autodiff(...)

define internal fastcc void @callee(ptr noalias nocapture nofree noundef nonnull writeonly sret([2 x double]) align 8 dereferenceable(16) %out, double %x) {
entry:
  %sq = fmul double %x, %x
  store double %sq, ptr %out, align 8
  %p1 = getelementptr inbounds double, ptr %out, i64 1
  %inc = fadd double %x, 1.000000e+00
  store double %inc, ptr %p1, align 8
  ret void
}

define internal void @caller_nort(ptr noalias nocapture nofree noundef nonnull writeonly align 8 dereferenceable(24) %arg, double %x, i1 %cond) {
entry:
  %tmp = alloca [3 x double], align 8
  br i1 %cond, label %exit, label %work

work:
  %tmp_off = getelementptr inbounds double, ptr %tmp, i64 1
  call fastcc void @callee(ptr noalias nocapture nofree noundef nonnull writeonly sret([2 x double]) align 8 dereferenceable(16) %tmp_off, double %x)
  %arg_off = getelementptr inbounds double, ptr %arg, i64 1
  call void @llvm.memcpy.p0.p0.i64(ptr nocapture nofree noundef nonnull writeonly align 8 dereferenceable(16) %arg_off, ptr noundef nonnull align 8 dereferenceable(16) %tmp_off, i64 noundef 16, i1 noundef false)
  br label %exit

exit:
  ret void
}

define internal void @caller_rt(ptr noalias nocapture nofree noundef nonnull writeonly align 8 dereferenceable(24) %arg, double %x, i1 %cond) {
entry:
  %tmp = alloca [3 x double], align 8
  br i1 %cond, label %exit, label %work

work:
  %tmp_off = getelementptr inbounds double, ptr %tmp, i64 1
  call fastcc void @callee(ptr noalias nocapture nofree noundef nonnull writeonly sret([2 x double]) align 8 dereferenceable(16) %tmp_off, double %x)
  %arg_off = getelementptr inbounds double, ptr %arg, i64 1
  call void @llvm.memcpy.p0.p0.i64(ptr nocapture nofree noundef nonnull writeonly align 8 dereferenceable(16) %arg_off, ptr noundef nonnull align 8 dereferenceable(16) %tmp_off, i64 noundef 16, i1 noundef false)
  br label %exit

exit:
  ret void
}

define double @test_nort(ptr %arg, ptr %darg, double %x, i1 %cond) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @caller_nort, metadata !"enzyme_dup", ptr %arg, ptr %darg, double %x, i1 %cond)
  ret double %r
}

define double @test_rt(ptr %arg, ptr %darg, double %x, i1 %cond) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @caller_rt, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %arg, ptr %darg, double %x, i1 %cond)
  ret double %r
}

; CHECK-NOT: @augmented_callee

; CHECK-LABEL: define internal { double } @diffecaller_nort(
; CHECK: entry:
; CHECK: %"tmp'ipa" = alloca [3 x double], align 8
; CHECK: work:
; CHECK-NOT: call fastcc void @callee
; CHECK-NOT: call void @llvm.memcpy
; CHECK: br label %exit
; CHECK: __enzyme_memcpyadd_doubleda8sa8.exit:
; CHECK: %tmp_off_unwrap = getelementptr inbounds{{.*}} double, ptr %tmp, i64 1
; CHECK: call fastcc { double } @diffecallee({{.*}} %tmp_off_unwrap, {{.*}} %"tmp_off'ipg_unwrap", double %x)
; CHECK: %arg_off_unwrap = getelementptr inbounds{{.*}} double, ptr %arg, i64 1
; CHECK: call void @llvm.memcpy.p0.p0.i64({{.*}} %arg_off_unwrap, {{.*}} %tmp_off_unwrap, i64 {{(noundef )?}}16, i1 {{(noundef )?}}false)

; CHECK-LABEL: define internal { double } @diffecaller_rt(
; CHECK: entry:
; CHECK: %"tmp'ipa" = alloca [3 x double], align 8
; CHECK: work:
; CHECK-NOT: call fastcc void @callee
; CHECK-NOT: call void @llvm.memcpy
; CHECK: br label %exit
; CHECK: invertwork:
; CHECK: %arg_off_unwrap = getelementptr inbounds{{.*}} double, ptr %arg, i64 1
; CHECK: %tmp_off_unwrap = getelementptr inbounds{{.*}} double, ptr %tmp, i64 1
; CHECK: __enzyme_memcpyadd_doubleda8sa8_runtime_activity.exit:
; CHECK: call fastcc { double } @diffecallee{{(\.[0-9]+)?}}({{.*}} %tmp_off_unwrap, {{.*}} %"tmp_off'ipg_unwrap", double %x)
; CHECK: call void @llvm.memcpy.p0.p0.i64({{.*}} %arg_off_unwrap, {{.*}} %tmp_off_unwrap, i64 {{(noundef )?}}16, i1 {{(noundef )?}}false)
