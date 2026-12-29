; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@dense = internal global [1 x double] zeroinitializer
@in = internal constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@.fmt = private unnamed_addr constant [8 x i8] c"d=%.1f\0A\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)

define internal double @dense_load(i64 %off) #0 {
  ret double 0.0
}

define internal void @dense_store(double %val, i64 %off) #0 {
  %idx = lshr exact i64 %off, 3
  %p = getelementptr inbounds [1 x double], ptr @dense, i64 0, i64 %idx
  store double %val, ptr %p, align 8
  ret void
}

; Non-accumulating (overwriting) todense store must NOT be rewritten to store
; only %delta, or the final iteration would overwrite @dense[0] with 0.0.
define void @test_invariant_overwriting_todense(ptr %x, i64 %col, i64 %N) {
entry:
  %dout = call ptr (...) @__enzyme_todense(ptr @dense_load, ptr @dense_store)
  %p = getelementptr inbounds double, ptr %dout, i64 0
  store double 0.0, ptr %p, align 8
  br label %loop

loop:
  %acc = phi double [ 0.0, %entry ], [ %next, %loop ]
  %idy = phi i64 [ 0, %entry ], [ %inext, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %idy
  %xv = load double, ptr %xp, align 8
  %c = icmp eq i64 %idy, %col
  %d = fmul fast double %xv, 2.0
  %delta = select i1 %c, double %d, double 0.0
  %next = fadd fast double %delta, %acc
  store double %next, ptr %p, align 8
  %inext = add nuw i64 %idy, 1
  %done = icmp eq i64 %inext, %N
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define i32 @main() {
  call void @test_invariant_overwriting_todense(ptr @in, i64 1, i64 4)
  %d = load double, ptr @dense, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %d)
  ret i32 0
}

attributes #0 = { alwaysinline }

; EVAL: d=4.0
