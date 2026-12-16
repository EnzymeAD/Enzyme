; REQUIRES: enzyme_test_plugin
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme %loadTestCallHandler -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The tape of a call differentiated by a custom call handler is opaque, so the
; tapes of two such calls in mutually exclusive branches do not share a slot,
; unlike the doubles cached beside them: { double, double, double } instead of
; { double, double }.

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @__enzyme_test_arg_tape(ptr %out, double %scale) noinline {
entry:
  %val = load double, ptr %out, align 8
  %scaled = fmul double %val, %scale
  store double %scaled, ptr %out, align 8
  ret void
}

define void @custom_exclusive(ptr %out, ptr %q, i1 %c) noinline {
entry:
  br i1 %c, label %then, label %else

then:
  %s1 = load double, ptr %q, align 8
  %m1 = fmul double %s1, %s1
  store double %m1, ptr %q, align 8
  call void @__enzyme_test_arg_tape(ptr %out, double %m1)
  ret void

else:
  %s2 = load double, ptr %q, align 8
  %m2 = fmul double %s2, %s2
  store double %m2, ptr %q, align 8
  call void @__enzyme_test_arg_tape(ptr %out, double %m2)
  ret void
}

define void @caller(ptr %out, ptr %dout, ptr %q, ptr %dq, i1 %c) {
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @custom_exclusive, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c)
  call void (...) @__enzyme_reverse(ptr @custom_exclusive, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_dup", ptr %q, ptr %dq, i1 %c, ptr %t)
  ret void
}

; CHECK-LABEL: define internal void @diffecustom_exclusive(
; CHECK:        %truetape = load { double, double, double }, ptr %tapeArg
