; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - ; fi

; The loop phi %r depends on itself through %r.next. If asking whether %x0 is
; needed records %r as unneeded, the function consuming the tape recomputes %r
; by replaying the loop, which reloads %m from memory overwritten since.

@mem = global double 0.000000e+00

declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare double @__enzyme_fwdsplit(ptr, ...)
declare void @abort()

define double @g(double %v) {
entry:
  %w = fmul double %v, %v
  ret double %w
}

define double @f(ptr %x, i64 %n) {
entry:
  %x0 = load double, ptr %x, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r.next, %loop ]
  %arg = fadd double %r, %x0
  %d = call double @g(double %arg)
  %z = fcmp olt double %d, 2.000000e+00
  %s = select i1 %z, double %d, double 1.000000e+00
  %m = load double, ptr @mem, align 8
  %r.next = fadd double %s, %m
  %i.next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %i.next, %n
  br i1 %cmp, label %exit, label %loop

exit:
  ret double %r.next
}

; f(x) = (x^2 + x)^2 for two iterations and small x, so f'(0.5) = 3.
define i32 @main() {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  store double 5.000000e-01, ptr %x, align 8
  store double 1.000000e+00, ptr %dx, align 8
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2)
  %tape = extractvalue { ptr, double } %aug, 0
  store double 3.500000e+00, ptr @mem, align 8
  %d = call double (ptr, ...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_nofree", metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 2, ptr %tape)
  %ok = fcmp oeq double %d, 3.000000e+00
  br i1 %ok, label %done, label %fail

fail:
  call void @abort()
  unreachable

done:
  ret i32 0
}
