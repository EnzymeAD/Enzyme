; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Heap-allocated tapes are passed to reverse passes as caller-owned read-only
; pointers (noalias nofree readonly nocapture/captures(none) dereferenceable(N))
; instead of being eagerly loaded as full structs and freed on entry.
; Individual fields are loaded lazily in the reverse blocks that use them, and
; the caller frees the tape after the reverse call returns.

declare double @llvm.sin.f64(double)
declare double @llvm.cos.f64(double)
declare double @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(...)
declare ptr @__enzyme_augmentfwd_void(...)
declare double @__enzyme_reverse(...)
declare void @__enzyme_reverse_void(...)
declare i32 @printf(ptr, ...)

; 1. Branch-selective split mode: both %a and %b are stored in the heap tape,
; but @diffebranch_lazy loads neither in entry, only %a in invertthen, and only
; %b in invertelse.
define void @branch_lazy(ptr %x, i1 %cond) {
entry:
  %a = load double, ptr %x, align 8
  %p1 = getelementptr inbounds double, ptr %x, i64 1
  %b = load double, ptr %p1, align 8
  br i1 %cond, label %then, label %else

then:
  %sa = call double @llvm.sin.f64(double %a)
  store double %sa, ptr %x, align 8
  br label %exit

else:
  %cb = call double @llvm.cos.f64(double %b)
  store double %cb, ptr %p1, align 8
  br label %exit

exit:
  ret void
}

; 2. Empty heap tape: reverse pass marks %tapeArg readnone (no dereferenceable)
; and caller does not call free.
define double @empty_tape(double %x) {
entry:
  %y = fadd double %x, 2.000000e+00
  ret double %y
}

; 3. Indirect calls to @nonempty_fn (non-empty heap tape) and @empty_tape (null
; tape): indirect callers leave tape ownership to the callee (which may be a
; custom gradient rule), so @diffeindirect_caller does not call free, while
; @diffenonempty_fn frees its own tape.
define double @nonempty_fn(double %x) {
entry:
  %s = call double @llvm.sin.f64(double %x)
  %r = fmul double %s, %s
  ret double %r
}

define double @indirect_caller(ptr %fn, double %x) noinline {
entry:
  %r = call double %fn(double %x)
  ret double %r
}

define double @indirect_nonempty(double %x) {
entry:
  %r = call double @indirect_caller(ptr @nonempty_fn, double %x)
  ret double %r
}

define double @indirect_empty(double %x) {
entry:
  %r = call double @indirect_caller(ptr @empty_tape, double %x)
  ret double %r
}

define void @dbranch_lazy(ptr %x, ptr %dx, i1 %cond) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd_void(ptr @branch_lazy, metadata !"enzyme_dup", ptr %x, ptr %dx, i1 %cond)
  call void (...) @__enzyme_reverse_void(ptr @branch_lazy, metadata !"enzyme_dup", ptr %x, ptr %dx, i1 %cond, ptr %tape)
  ret void
}

define double @dempty_tape(double %x) {
entry:
  %aug = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @empty_tape, double %x)
  %tape = extractvalue { ptr, double } %aug, 0
  %d = call double (...) @__enzyme_reverse(ptr @empty_tape, double %x, double 1.000000e+00, ptr %tape)
  ret double %d
}

define double @dindirect_nonempty(double %x) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @indirect_nonempty, double %x)
  ret double %d
}

define double @dindirect_empty(double %x) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @indirect_empty, double %x)
  ret double %d
}

@bx1 = global [2 x double] [double 5.000000e-01, double 7.000000e-01], align 8
@dbx1 = global [2 x double] [double 1.000000e+00, double 1.000000e+00], align 8
@bx2 = global [2 x double] [double 5.000000e-01, double 7.000000e-01], align 8
@dbx2 = global [2 x double] [double 1.000000e+00, double 1.000000e+00], align 8
@fmt = private constant [18 x i8] c"%f %f %f %f %f\0A\00\00\00", align 1

define i32 @main() {
entry:
  call void @dbranch_lazy(ptr @bx1, ptr @dbx1, i1 true)
  %r3 = load double, ptr @dbx1, align 8
  call void @dbranch_lazy(ptr @bx2, ptr @dbx2, i1 false)
  %p2 = getelementptr inbounds [2 x double], ptr @dbx2, i64 0, i64 1
  %r4 = load double, ptr %p2, align 8
  %r5 = call double @dempty_tape(double 3.000000e+00)
  %r6 = call double @dindirect_nonempty(double 5.000000e-01)
  %r7 = call double @dindirect_empty(double 3.000000e+00)
  call i32 (ptr, ...) @printf(ptr @fmt, double %r3, double %r4, double %r5, double %r6, double %r7)
  ret i32 0
}

; EVAL: 0.877583 -0.644218 1.000000 0.841471 1.000000

; CHECK-LABEL: define void @dbranch_lazy(
; CHECK: %[[btape:.+]] = call ptr @augmented_branch_lazy(ptr %x, ptr %dx, i1 %cond)
; CHECK-NEXT: call void @diffebranch_lazy(ptr %x, ptr %dx, i1 %cond, ptr %[[btape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[btape]])

; CHECK-LABEL: define double @dempty_tape(
; CHECK: call { ptr, double } @augmented_empty_tape(double %x)
; CHECK: call {{.*}}{ double } @diffeempty_tape(double %x, double 1.000000e+00, ptr %tape)
; CHECK-NOT: @free(
; CHECK: ret double

; CHECK-LABEL: define internal void @diffebranch_lazy(ptr {{.*}}%x, ptr {{.*}}%"x'", i1 %cond, ptr noalias {{(nocapture )?}}nofree readonly {{(captures\(none\) )?}}dereferenceable(16) %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NOT: load
; CHECK-NOT: @free(
; CHECK: br i1 %cond, label %invertthen, label %invertelse
; CHECK: invertthen:
; CHECK-NOT: @free(
; CHECK: load double, ptr %tapeArg, align 8
; CHECK-NOT: load double, ptr %{{.+}}, align 8
; CHECK: br label %invertentry
; CHECK: invertelse:
; CHECK-NOT: @free(
; CHECK: getelementptr inbounds {{(\{ double, double \}, ptr %tapeArg, i32 0, i32 1|i8, ptr %tapeArg, i64 8)}}
; CHECK-NEXT: load double, ptr %{{.+}}, align 8
; CHECK-NOT: load double, ptr %tapeArg
; CHECK: br label %invertentry

; CHECK-LABEL: define internal { double } @diffeempty_tape(double %x, double %differeturn, ptr noalias {{(nocapture )?}}nofree readnone {{(captures\(none\) )?}}%tapeArg)
; CHECK-NOT: dereferenceable
; CHECK-NOT: @free(
; CHECK: ret { double }

; CHECK-LABEL: define internal { double } @diffeindirect_caller(
; CHECK: %[[itape:.+]] = extractvalue { ptr, double }
; CHECK: call {{.*}}{ double } %{{.+}}(double %x, double %differeturn, ptr %[[itape]])
; CHECK-NOT: @free(
; CHECK: ret { double }
