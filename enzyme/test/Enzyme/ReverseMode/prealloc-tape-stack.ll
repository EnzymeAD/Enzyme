; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; The forward pass of split mode has to keep the stack allocation `%a` alive
; for the reverse pass. With a preallocated tape it is a part of the tape
; buffer, after the tape, and the reverse pass does not free it.

define void @use(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p, align 8
  ret void
}
define void @f(ptr noalias %x, ptr noalias %out) {
entry:
  %a = alloca [4 x double], align 8
  %xv = load double, ptr %x, align 8
  store double %xv, ptr %a, align 8
  call void @use(ptr %a)
  %v = load double, ptr %a, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret void
}
define void @both(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %buf) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_tapebuffer", ptr %buf, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_preallocated_tape", metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %tape)
  ret void
}
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; CHECK: define internal ptr @augmented_f(ptr noalias readonly captures(none) %x, ptr captures(none) %"x'", ptr noalias writeonly captures(none) %out, ptr captures(none) %"out'", ptr nonnull align 16 %tapebuffer)
; CHECK-NOT: @malloc
; CHECK: %tapemem = getelementptr inbounds i8, ptr %tapebuffer, i64 0
; CHECK-NEXT: %a = getelementptr inbounds i8, ptr %tapebuffer, i64 16
; CHECK-NOT: @malloc
; CHECK: ret ptr

; CHECK: define internal i64 @augmented_f.tapesize(
; CHECK: ret i64 48

; CHECK: define internal void @diffef(
; CHECK-NOT: @free
; CHECK: ret void
