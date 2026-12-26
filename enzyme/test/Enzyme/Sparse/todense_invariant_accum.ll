; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-auto-sparsity=1 -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

@nnz = internal global i64 0
@sum = internal global double 0.0
@in = internal constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@.fmt = private unnamed_addr constant [18 x i8] c"nnz=%ld sum=%.1f\0A\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_todense(...)

define internal void @inner_store(i64 %row, i64 %col, double %val) #0 {
  %n = load i64, ptr @nnz, align 8
  %n1 = add i64 %n, 1
  store i64 %n1, ptr @nnz, align 8
  %s = load double, ptr @sum, align 8
  %s1 = fadd double %s, %val
  store double %s1, ptr @sum, align 8
  ret void
}

define internal double @sparse_load(i64 %off, i64 %col) #1 {
  ret double 0.0
}

define internal void @sparse_store(double %val, i64 %off, i64 %col) #1 {
entry:
  %z = fcmp oeq double %val, 0.0
  br i1 %z, label %ret, label %do
do:
  %row = lshr exact i64 %off, 3
  call void @inner_store(i64 %row, i64 %col, double %val)
  br label %ret
ret:
  ret void
}

; Loop-invariant fadd reduction store to an accumulating sparse todense pointer:
; must store only the per-iteration delta (not the running prefix sum), so
; without auto-sparsity it emits 4 entries (one per col, not 10), and with
; auto-sparsity it solves cleanly to idy == col.
; CHECK-LABEL: define void @test_invariant_sparse_accum(
; CHECK: call void @test_invariant_sparse_accum.loop(i64 %{{.+}}, i64 %col,
define void @test_invariant_sparse_accum(ptr %x, i64 %N) {
entry:
  br label %outer

outer:
  %col = phi i64 [ 0, %entry ], [ %cnext, %outer.latch ]
  %dout = call ptr (...) @__enzyme_todense(ptr @sparse_load, ptr @sparse_store, i64 %col)
  %p = getelementptr inbounds double, ptr %dout, i64 0
  store double 0.0, ptr %p, align 8
  br label %loop

loop:
  %acc = phi double [ 0.0, %outer ], [ %next, %loop ]
  %idy = phi i64 [ 0, %outer ], [ %inext, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %idy
  %xv = load double, ptr %xp, align 8
  %c = icmp eq i64 %idy, %col
  %d = fmul fast double %xv, 2.0
  %delta = select i1 %c, double %d, double 0.0
  %next = fadd fast double %delta, %acc
  store double %next, ptr %p, align 8
  %inext = add nuw i64 %idy, 1
  %done = icmp eq i64 %inext, %N
  br i1 %done, label %outer.latch, label %loop

outer.latch:
  %cnext = add nuw i64 %col, 1
  %cdone = icmp eq i64 %cnext, %N
  br i1 %cdone, label %exit, label %outer

exit:
  ret void
}

; Loop-invariant fsub reduction store (`acc - delta`) must store `-delta`.
; CHECK-LABEL: define void @test_invariant_sparse_accum_sub(
; CHECK: call void @test_invariant_sparse_accum_sub.loop(i64 %{{.+}}, i64 %col,
define void @test_invariant_sparse_accum_sub(ptr %x, i64 %N) {
entry:
  br label %outer

outer:
  %col = phi i64 [ 0, %entry ], [ %cnext, %outer.latch ]
  %dout = call ptr (...) @__enzyme_todense(ptr @sparse_load, ptr @sparse_store, i64 %col)
  %p = getelementptr inbounds double, ptr %dout, i64 0
  store double 0.0, ptr %p, align 8
  br label %loop

loop:
  %acc = phi double [ 0.0, %outer ], [ %next, %loop ]
  %idy = phi i64 [ 0, %outer ], [ %inext, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %idy
  %xv = load double, ptr %xp, align 8
  %c = icmp eq i64 %idy, %col
  %d = fmul fast double %xv, 2.0
  %delta = select i1 %c, double %d, double 0.0
  %next = fsub fast double %acc, %delta
  store double %next, ptr %p, align 8
  %inext = add nuw i64 %idy, 1
  %done = icmp eq i64 %inext, %N
  br i1 %done, label %outer.latch, label %loop

outer.latch:
  %cnext = add nuw i64 %col, 1
  %cdone = icmp eq i64 %cnext, %N
  br i1 %cdone, label %exit, label %outer

exit:
  ret void
}

define i32 @main() {
  call void @test_invariant_sparse_accum(ptr @in, i64 4)
  %n1 = load i64, ptr @nnz, align 8
  %s1 = load double, ptr @sum, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i64 %n1, double %s1)
  store i64 0, ptr @nnz, align 8
  store double 0.0, ptr @sum, align 8
  call void @test_invariant_sparse_accum_sub(ptr @in, i64 4)
  %n2 = load i64, ptr @nnz, align 8
  %s2 = load double, ptr @sum, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, i64 %n2, double %s2)
  ret i32 0
}

attributes #0 = { noinline "enzyme_sparse_accumulate" }
attributes #1 = { alwaysinline }

; EVAL: nnz=4 sum=20.0
; EVAL-NEXT: nnz=4 sum=-20.0
