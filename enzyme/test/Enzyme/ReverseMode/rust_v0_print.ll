; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-inline=1 -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-inline=1 -S | FileCheck %s

@counter = global i64 1, align 8
@futex = global i32 0, align 4

declare i64 @syscall(i64, ...)
declare void @write_stdout(ptr)

; Defined body (as under fat LTO) with cmpxchg and variadic syscall: if Enzyme
; differentiates or force-inlines _print / _eprint, differentiation fails.
define void @_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print(ptr %tpl, ptr %args) {
entry:
  %init = load atomic i64, ptr @counter monotonic, align 8
  %next = add nuw i64 %init, 1
  %cx = cmpxchg weak ptr @counter, i64 %init, i64 %next monotonic monotonic, align 8
  %ok = extractvalue { i64, i1 } %cx, 1
  br i1 %ok, label %out, label %wait

wait:
  %r = call i64 (i64, ...) @syscall(i64 202, ptr @futex, i32 128, i32 0, ptr null, ptr null, i32 0)
  br label %out

out:
  call void @write_stdout(ptr %args)
  ret void
}

define void @_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint.llvm.42(ptr %tpl, ptr %args) {
entry:
  %r = call i64 (i64, ...) @syscall(i64 202, ptr @futex, i32 128, i32 0, ptr null, ptr null, i32 0)
  call void @write_stdout(ptr %args)
  ret void
}

define void @_RNvNtCsbpInmopFggX_4core3fmt5write(ptr %dst, ptr %args) {
entry:
  %r = call i64 (i64, ...) @syscall(i64 202, ptr @futex, i32 128, i32 0, ptr null, ptr null, i32 0)
  call void @write_stdout(ptr %args)
  ret void
}

define void @fmt_usize(ptr %p) {
  ret void
}

define double @print_in_loop(ptr %x, i64 %n) {
entry:
  %args = alloca { ptr, ptr }, align 8
  %i_slot = alloca i64, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i_next, %latch ]
  %s = phi double [ 0.0, %entry ], [ %s_next, %latch ]
  %gep = getelementptr inbounds double, ptr %x, i64 %i
  %val = load double, ptr %gep, align 8
  %neg = fcmp olt double %val, 0.0
  br i1 %neg, label %do_print, label %latch

do_print:
  store i64 %i, ptr %i_slot, align 8
  store ptr %i_slot, ptr %args, align 8
  %fn_slot = getelementptr inbounds { ptr, ptr }, ptr %args, i64 0, i32 1
  store ptr @fmt_usize, ptr %fn_slot, align 8
  call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print(ptr null, ptr %args)
  call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint.llvm.42(ptr null, ptr %args)
  br label %latch

latch:
  %sq = fmul double %val, %val
  %s_next = fadd double %s, %sq
  %i_next = add nuw i64 %i, 1
  %cond = icmp eq i64 %i_next, %n
  br i1 %cond, label %exit, label %loop

exit:
  ret double %s_next
}

define double @fmt_call(double %x, ptr %dst) {
entry:
  call void @_RNvNtCsbpInmopFggX_4core3fmt5write(ptr %dst, ptr null)
  %sq = fmul double %x, %x
  ret double %sq
}

declare double @__enzyme_autodiff(ptr, ...)
declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define double @diff_combined(ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @print_in_loop, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret double %r
}

define double @diff_split(ptr %x, ptr %dx, i64 %n) {
entry:
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @print_in_loop, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  %tape = extractvalue { ptr, double } %aug, 0
  %ret = extractvalue { ptr, double } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @print_in_loop, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, double 1.0, ptr %tape)
  ret double %ret
}

define double @diff_fmt(double %x, ptr %dst) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @fmt_call, double %x, metadata !"enzyme_const", ptr %dst)
  ret double %r
}

; CHECK-NOT: define {{.*}}@augmented__RNvNtNtCsbpInmopFggX_3std2io5stdio6__print
; CHECK-NOT: define {{.*}}@diffe_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print
; CHECK-NOT: define {{.*}}@augmented__RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint
; CHECK-NOT: define {{.*}}@diffe_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint
; CHECK-NOT: define {{.*}}@augmented__RNvNtCsbpInmopFggX_4core3fmt5write
; CHECK-NOT: define {{.*}}@diffe_RNvNtCsbpInmopFggX_4core3fmt5write

; CHECK-LABEL: define internal void @diffeprint_in_loop(
; CHECK-NOT: call {{.*}}@syscall
; CHECK-NOT: cmpxchg
; CHECK: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print(
; CHECK: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint.llvm.42(

; CHECK-LABEL: define internal { ptr, double } @augmented_print_in_loop(
; CHECK: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print(
; CHECK: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint.llvm.42(

; CHECK-LABEL: define internal void @diffeprint_in_loop.{{[0-9]+}}(
; CHECK-NOT: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio6__print(
; CHECK-NOT: call void @_RNvNtNtCsbpInmopFggX_3std2io5stdio7__eprint.llvm.42(
; CHECK: ret void

; CHECK-LABEL: define internal { double } @diffefmt_call(
; CHECK-NOT: call {{.*}}@syscall
; CHECK: call void @_RNvNtCsbpInmopFggX_4core3fmt5write(
; CHECK: ret { double }
