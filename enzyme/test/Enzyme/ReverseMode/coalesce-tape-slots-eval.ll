; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-coalesce-tape=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi

; The derivatives computed from a tape whose slots are shared: the entry block
; of @f, each of its three mutually exclusive branches and the block they all
; reach cache the values they overwrite, and only values of different branches
; may share a slot.

@.fmt = private unnamed_addr constant [11 x i8] c"%.2f %.2f\0A\00", align 1

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @f(ptr %p, ptr %q, i32 %tag) noinline {
; p = p * p
entry:
  %a = load double, ptr %p, align 8
  %r = fmul double %a, %a
  store double %r, ptr %p, align 8
  switch i32 %tag, label %b2 [
    i32 0, label %b0
    i32 1, label %b1
  ]

; p = p * p. The block which the branches reach comes before them, so that its
; tape value is seen before theirs.
end:
  %a3 = load double, ptr %p, align 8
  %r3 = fmul double %a3, %a3
  store double %r3, ptr %p, align 8
  ret void

; p = p * p * q, q = q * q
b0:
  %a0 = load double, ptr %p, align 8
  %c0 = load double, ptr %q, align 8
  %aa0 = fmul double %a0, %a0
  %r0 = fmul double %aa0, %c0
  store double %r0, ptr %p, align 8
  %cc0 = fmul double %c0, %c0
  store double %cc0, ptr %q, align 8
  br label %end

; p = p * p * p
b1:
  %a1 = load double, ptr %p, align 8
  %aa1 = fmul double %a1, %a1
  %r1 = fmul double %aa1, %a1
  store double %r1, ptr %p, align 8
  br label %end

; q = q * q * q
b2:
  %c2 = load double, ptr %q, align 8
  %cc2 = fmul double %c2, %c2
  %r2 = fmul double %cc2, %c2
  store double %r2, ptr %q, align 8
  br label %end
}

; Prints the derivatives of p + q after @f with respect to p = 2 and q = 3
; before it.
define void @grad(i32 %tag) {
  %p = alloca double, align 8
  %dp = alloca double, align 8
  %q = alloca double, align 8
  %dq = alloca double, align 8
  store double 2.000000e+00, ptr %p, align 8
  store double 1.000000e+00, ptr %dp, align 8
  store double 3.000000e+00, ptr %q, align 8
  store double 1.000000e+00, ptr %dq, align 8
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i32 %tag)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, i32 %tag, ptr %tape)
  %dpv = load double, ptr %dp, align 8
  %dqv = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %dpv, double %dqv)
  ret void
}

define i32 @main() {
  call void @grad(i32 0)
  call void @grad(i32 1)
  call void @grad(i32 2)
  ret i32 0
}

; CHECK: 9216.00 1542.00
; CHECK-NEXT: 24576.00 1.00
; CHECK-NEXT: 32.00 27.00
