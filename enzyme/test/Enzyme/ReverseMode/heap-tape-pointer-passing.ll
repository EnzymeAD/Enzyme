; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-caller-free-tape=false -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s --check-prefix=CALLEEFREE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-caller-free-tape=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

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

; 1. Recursive function: tape holds the child tape pointer plus intermediate
; values. On the base-case path, no tape fields are loaded; on the recursive
; path, fields are loaded lazily and the child tape is freed by the caller
; after the recursive reverse call returns.
define double @rec(double %x, i32 %n) {
entry:
  %cmp = icmp sle i32 %n, 0
  br i1 %cmp, label %base, label %recurse

base:
  ret double %x

recurse:
  %s = call double @llvm.sin.f64(double %x)
  %n1 = sub nsw i32 %n, 1
  %sub = call double @rec(double %s, i32 %n1)
  %res = fmul double %sub, %s
  ret double %res
}

; 2. Loop calling @rec: forward loop caches only the 8-byte tape pointer per
; iteration, and reverse loop passes it directly to @differec and frees it
; after the reverse call returns.
define double @loop_caller(double %x, i32 %n) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %fi = sitofp i32 %i to double
  %off = fmul double %fi, 1.000000e-01
  %arg = fadd double %x, %off
  %r = call double @rec(double %arg, i32 2)
  %sq = fmul double %r, %r
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; 3. Branch-selective split mode: both %a and %b are stored in the heap tape,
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

; 4. Empty heap tape: reverse pass marks %tapeArg readnone (no dereferenceable)
; and caller does not call free.
define double @empty_tape(double %x) {
entry:
  %y = fadd double %x, 2.000000e+00
  ret double %y
}

; 5. Indirect calls to @rec_wrapper (non-empty heap tape) and @empty_tape (null
; tape): indirect callers leave tape ownership to the callee (which may be a
; custom gradient rule), so @diffeindirect_caller does not call free.
define double @rec_wrapper(double %x) {
entry:
  %r = call double @rec(double %x, i32 2)
  ret double %r
}

define double @indirect_caller(ptr %fn, double %x) noinline {
entry:
  %r = call double %fn(double %x)
  ret double %r
}

define double @indirect_nonempty(double %x) {
entry:
  %r = call double @indirect_caller(ptr @rec_wrapper, double %x)
  ret double %r
}

define double @indirect_empty(double %x) {
entry:
  %r = call double @indirect_caller(ptr @empty_tape, double %x)
  ret double %r
}

define double @drec(double %x, i32 %n) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @rec, double %x, i32 %n)
  ret double %d
}

define double @dloop_caller(double %x, i32 %n) {
entry:
  %d = call double (...) @__enzyme_autodiff(ptr @loop_caller, double %x, i32 %n)
  ret double %d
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
@fmt = private constant [24 x i8] c"%f %f %f %f %f %f %f\0A\00\00\00", align 1

define i32 @main() {
entry:
  %r1 = call double @drec(double 5.000000e-01, i32 2)
  %r2 = call double @dloop_caller(double 5.000000e-01, i32 3)
  call void @dbranch_lazy(ptr @bx1, ptr @dbx1, i1 true)
  %r3 = load double, ptr @dbx1, align 8
  call void @dbranch_lazy(ptr @bx2, ptr @dbx2, i1 false)
  %p2 = getelementptr inbounds [2 x double], ptr @dbx2, i64 0, i64 1
  %r4 = load double, ptr %p2, align 8
  %r5 = call double @dempty_tape(double 3.000000e+00)
  %r6 = call double @dindirect_nonempty(double 5.000000e-01)
  %r7 = call double @dindirect_empty(double 3.000000e+00)
  call i32 (ptr, ...) @printf(ptr @fmt, double %r1, double %r2, double %r3, double %r4, double %r5, double %r6, double %r7)
  ret i32 0
}

; EVAL: 0.531108 0.669137 0.877583 -0.644218 1.000000 0.531108 1.000000

; CHECK-LABEL: define void @dbranch_lazy(
; CHECK: %[[btape:.+]] = call ptr @augmented_branch_lazy(ptr %x, ptr %dx, i1 %cond)
; CHECK-NEXT: call void @diffebranch_lazy(ptr %x, ptr %dx, i1 %cond, ptr %[[btape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[btape]])

; CHECK-LABEL: define double @dempty_tape(
; CHECK: call { ptr, double } @augmented_empty_tape(double %x)
; CHECK: call {{.*}}{ double } @diffeempty_tape(double %x, double 1.000000e+00, ptr %tape)
; CHECK-NOT: @free(
; CHECK: ret double

; CHECK-LABEL: define internal { double } @differec(double %x, i32 %n, double %differeturn)
; CHECK: %[[augrec:.+]] = call { ptr, double } @augmented_rec(
; CHECK-NEXT: %[[subtape:.+]] = extractvalue { ptr, double } %[[augrec]], 0
; CHECK: call {{.*}}{ double } @differec.{{[0-9]+}}({{.*}}, ptr %[[subtape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[subtape]])

; CHECK-LABEL: define internal { double } @differec.{{[0-9]+}}(double %x, i32 %n, double %differeturn, ptr noalias {{(nocapture )?}}nofree readonly {{(captures\(none\) )?}}dereferenceable(16) %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT: %cmp = icmp sle i32 %n, 0
; CHECK-NEXT: br i1 %cmp, label %invertentry, label %recurse
; CHECK-EMPTY:
; CHECK-NEXT: recurse:
; CHECK-NOT: load {
; CHECK: %[[childtape:.+]] = load ptr, ptr %tapeArg, align 8
; CHECK-NEXT: call {{.*}}{ double } @differec.{{[0-9]+}}({{.*}}, ptr %[[childtape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[childtape]])
; CHECK: invertentry:
; CHECK-NOT: load
; CHECK-NOT: @free(
; CHECK: ret { double }

; CHECK-LABEL: define internal { double } @diffeloop_caller(double %x, i32 %n, double %differeturn)
; CHECK: invertloop:
; CHECK: %[[ltape:.+]] = load ptr, ptr %{{.+}}
; CHECK-NEXT: call {{.*}}{ double } @differec.{{[0-9]+}}({{.*}}, ptr %[[ltape]])
; CHECK-NEXT: {{(tail )?}}call void @free(ptr nonnull %[[ltape]])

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

; CALLEEFREE-LABEL: define internal { double } @differec(double %x, i32 %n, double %differeturn)
; CALLEEFREE: %[[cfaug:.+]] = call { ptr, double } @augmented_rec(
; CALLEEFREE-NEXT: %[[cfsub:.+]] = extractvalue { ptr, double } %[[cfaug]], 0
; CALLEEFREE: call {{.*}}{ double } @differec.{{[0-9]+}}({{.*}}, ptr %[[cfsub]])
; CALLEEFREE-NOT: @free(
; CALLEEFREE: ret { double }

; CALLEEFREE-LABEL: define internal { double } @differec.{{[0-9]+}}(double %x, i32 %n, double %differeturn, ptr noalias {{(nocapture|captures\(none\))}} dereferenceable(16) %tapeArg)
; CALLEEFREE-NEXT: entry:
; CALLEEFREE-NEXT: %truetape = load { ptr, double }, ptr %tapeArg, align 8
; CALLEEFREE-NEXT: {{(tail )?}}call void @free(ptr nonnull %tapeArg)
