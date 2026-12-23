; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -gvn -adce -S | FileCheck %s --check-prefixes=CHECK,CHECK15; fi
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(gvn,adce),verify" -S | FileCheck %s --check-prefixes=CHECK,CHECK15; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(gvn,adce),verify" -S | FileCheck %s --check-prefixes=CHECK,CHECK16; fi

; Enzyme-emitted calls to memory-free libm functions (derivative rules via
; Call<(SameFunc)> and recomputations cloned in unwrapM) are marked readnone and
; nounwind at the call site so LLVM can CSE recomputed calls with derivative
; calls under -fmath-errno. External declarations, primal calls (including
; augmented primal functions and the forward pass of combined reverse mode), and
; cloned forward-replay calls in ReverseModeGradient keep their original
; attributes.

declare double @exp(double) #0
declare double @pow(double, double) #0
declare void @sincospi(double, ptr, ptr) #1
declare double @log(double) #2
declare double @__enzyme_autodiff(...)

; Split mode: augmented primal and cloned forward-replay calls keep original
; writeonly/memory(write) effects; split reverse CSEs unwrapM-recomputed +
; derivative @exp into one readnone call and emits a readnone @pow(x, 1.5).
define internal double @split_callee(double %x, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %e = call double @exp(double %x)
  %r1 = fmul double %x, %e
  br label %exit

else:
  %p = call double @pow(double %x, double 2.500000e+00)
  %r2 = fadd double %p, 1.000000e+00
  br label %exit

exit:
  %r = phi double [ %r1, %then ], [ %r2, %else ]
  ret double %r
}

define void @split_outer(ptr %xp, ptr %out, i1 %c) {
entry:
  %x = load double, ptr %xp, align 8
  %r = call double @split_callee(double %x, i1 %c)
  store double 0.000000e+00, ptr %xp, align 8
  store double %r, ptr %out, align 8
  ret void
}

define void @d_split(ptr %xp, ptr %dxp, ptr %out, ptr %dout, i1 %c) {
entry:
  call double (...) @__enzyme_autodiff(ptr @split_outer, metadata !"enzyme_dup", ptr %xp, ptr %dxp, metadata !"enzyme_dup", ptr %out, ptr %dout, i1 %c)
  ret void
}

; Combined mode with a loop: primal loop keeps its original @exp call-site
; attributes; reverse loop recomputes @exp via unwrapM and emits @exp via the
; derivative rule, which CSE into a single readnone call.
define double @loop_exp(ptr %arr, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %p = getelementptr inbounds double, ptr %arr, i64 %i
  %v = load double, ptr %p, align 8
  %e = call double @exp(double %v)
  %nv = fmul double %v, %e
  store double %nv, ptr %p, align 8
  %inc = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %inc, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double 0.000000e+00
}

define void @d_loop_exp(ptr %arr, ptr %darr, i64 %n) {
entry:
  call double (...) @__enzyme_autodiff(ptr @loop_exp, metadata !"enzyme_dup", ptr %arr, ptr %darr, i64 %n)
  ret void
}

; Pointer-taking and strictfp calls stay untouched.
define void @call_ptr_sincospi(double %x, ptr %s, ptr %c) {
entry:
  call void @sincospi(double %x, ptr %s, ptr %c)
  ret void
}

define double @call_strictfp_log(double %x) strictfp {
entry:
  %l = call double @log(double %x) strictfp
  ret double %l
}

attributes #0 = { nounwind writeonly }
attributes #1 = { nounwind }
attributes #2 = { nounwind strictfp writeonly }

; Declarations are never mutated.
; CHECK: declare double @exp(double) #[[WRITE:[0-9]+]]
; CHECK: declare double @pow(double, double) #[[WRITE]]
; CHECK: declare void @sincospi(double, ptr, ptr) #[[PTR:[0-9]+]]
; CHECK: declare double @log(double) #[[STRICT:[0-9]+]]

; Augmented primal keeps original @exp and @pow attributes (no readnone).
; CHECK-LABEL: define internal {{.*}}@augmented_split_callee(
; CHECK: call double @exp(double %x) #[[PRIMAL:[0-9]+]]
; CHECK: call double @pow(double %x, double 2.500000e+00) #[[PRIMAL]]
; CHECK: ret

; Split reverse leaves the cloned forward-replay @exp in then: untouched, drops
; unused @pow(x, 2.5), and CSEs recomputed + derivative @exp in invertthen: into
; a single readnone call.
; CHECK-LABEL: define internal { double } @diffesplit_callee(
; CHECK-LABEL: then:
; CHECK: call double @exp(double %x) #[[PRIMAL]]
; CHECK-NOT: @pow(double %x, double 2.500000e+00)
; CHECK-LABEL: invertthen:
; CHECK: call {{(fast )?}}double @exp(double %x) #[[PURE_RECOMP:[0-9]+]]
; CHECK-NOT: call {{.*}}@exp(
; CHECK-LABEL: invertelse:
; CHECK-NOT: @pow(double %x, double 2.500000e+00)
; CHECK: call {{(fast )?}}double @pow(double %x, double 1.500000e+00) #[[PURE_DERIV:[0-9]+]]
; CHECK-NOT: @pow(
; CHECK: }

; Primal loop in combined mode stays without call-site readnone; reverse loop
; CSEs the recomputed and derivative @exp into a single readnone call.
; CHECK-LABEL: define internal void @diffeloop_exp(
; CHECK-LABEL: loop:
; CHECK: call double @exp(double %[[LV:.+]]) #[[PRIMAL]]
; CHECK-LABEL: invertloop:
; CHECK: call {{(fast )?}}double @exp(double %[[RV:.+]]) #[[PURE_RECOMP]]
; CHECK-NOT: call {{.*}}@exp(
; CHECK: }

; CHECK15-DAG: attributes #[[WRITE]] = { nounwind writeonly }
; CHECK16-DAG: attributes #[[WRITE]] = { nounwind memory(write) }
; CHECK-DAG: attributes #[[PTR]] = { nounwind }
; CHECK15-DAG: attributes #[[STRICT]] = { nounwind strictfp writeonly }
; CHECK16-DAG: attributes #[[STRICT]] = { nounwind strictfp memory(write) }
; CHECK-DAG: attributes #[[PRIMAL]] = { mustprogress willreturn }
; CHECK15-DAG: attributes #[[PURE_RECOMP]] = { {{.*}}readnone{{.*}} }
; CHECK16-DAG: attributes #[[PURE_RECOMP]] = { {{.*}}memory(none){{.*}} }
; CHECK15-DAG: attributes #[[PURE_DERIV]] = { nounwind readnone }
; CHECK16-DAG: attributes #[[PURE_DERIV]] = { nounwind memory(none) }
