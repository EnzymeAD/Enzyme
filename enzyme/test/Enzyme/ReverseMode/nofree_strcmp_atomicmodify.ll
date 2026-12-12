; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify)" -S | FileCheck %s; fi

@.str1 = private unnamed_addr constant [4 x i8] c"abc\00", align 1
@.str2 = private unnamed_addr constant [4 x i8] c"abd\00", align 1

declare noalias ptr @malloc(i64)
declare void @free(ptr)
; CHECK: ; Function Attrs: {{.*}}nofree{{.*}}memory(read)
; CHECK-NEXT: declare i32 @"ejlptr$strcmp$0"(i64, i64)
declare i32 @"ejlptr$strcmp$0"(i64, i64) #0
; CHECK: ; Function Attrs: {{.*}}nofree{{.*}}memory(argmem: read)
; CHECK-NEXT: declare ptr @"ejlptr$memchr$0"(ptr readonly, i32, i64)
declare ptr @"ejlptr$memchr$0"(ptr, i32, i64) #1
declare i32 @"ejlptr$fputc$0"(i32, ptr) #2
declare { i64, i64 } @julia.atomicmodify.i64.p0(ptr, ptr, i8, i8, ...)
declare double @__enzyme_autodiff(...)

define internal i64 @iadd_op(i64 %old, i64 %v) #3 {
  %r = add i64 %old, %v
  ret i64 %r
}

define internal i64 @freeing_op(i64 %old, i64 %v) {
  %p = inttoptr i64 %v to ptr
  call void @free(ptr %p)
  %r = add i64 %old, 1
  ret i64 %r
}

define internal void @refresh_helper(ptr nocapture %out, ptr %counter, ptr %buf) noinline {
entry:
  %a = ptrtoint ptr @.str1 to i64
  %b = ptrtoint ptr @.str2 to i64
  %cmp = call i32 @"ejlptr$strcmp$0"(i64 %a, i64 %b)
  %found = call ptr @"ejlptr$memchr$0"(ptr nonnull @.str1, i32 98, i64 3)
  %put = call i32 @"ejlptr$fputc$0"(i32 65, ptr %found)
  %on1 = call { i64, i64 } (ptr, ptr, i8, i8, ...) @julia.atomicmodify.i64.p0(ptr align 8 %counter, ptr nonnull @iadd_op, i8 6, i8 1, i64 1)
  %bufi = ptrtoint ptr %buf to i64
  %on2 = call { i64, i64 } (ptr, ptr, i8, i8, ...) @julia.atomicmodify.i64.p0(ptr align 8 %counter, ptr nonnull @freeing_op, i8 6, i8 1, i64 %bufi)
  %old1 = extractvalue { i64, i64 } %on1, 0
  %old2 = extractvalue { i64, i64 } %on2, 0
  %c64 = sext i32 %cmp to i64
  %p64 = sext i32 %put to i64
  %s1 = add i64 %c64, %p64
  %s2 = add i64 %s1, %old1
  %s3 = add i64 %s2, %old2
  store i64 %s3, ptr %out, align 8
  ret void
}

; CHECK-LABEL: define double @caller(
define double @caller(double %x, ptr %counter, ptr %buf) {
entry:
  ; CHECK: %[[GRAD:.+]] = call{{( fast)?}} { double } @diffecompute(double %x, ptr %counter, ptr %buf, double 1.000000e+00)
  ; CHECK: %[[RES:.+]] = extractvalue { double } %[[GRAD]], 0
  ; CHECK: ret double %[[RES]]
  %dx = call double (...) @__enzyme_autodiff(ptr @compute, double %x, metadata !"enzyme_const", ptr %counter, metadata !"enzyme_const", ptr %buf)
  ret double %dx
}

; CHECK-LABEL: define internal { double } @diffecompute(
define double @compute(double %x, ptr %counter, ptr %buf) {
entry:
  %scratch = call noalias ptr @malloc(i64 8)
  store double %x, ptr %scratch, align 8
  %out = alloca i64, align 8
  ; CHECK: call void @nofree_refresh_helper(
  call void @refresh_helper(ptr nonnull %out, ptr %counter, ptr %buf)
  %loaded = load double, ptr %scratch, align 8
  call void @free(ptr %scratch)
  %sq = fmul double %loaded, %loaded
  ret double %sq
}

; CHECK-LABEL: define internal void @nofree_refresh_helper(
; CHECK: call i32 @"ejlptr$strcmp$0"(
; CHECK: call ptr @"ejlptr$memchr$0"(
; CHECK: call i32 @"ejlptr$fputc$0"(
; CHECK: call { i64, i64 } (ptr, ptr, i8, i8, ...) @julia.atomicmodify.i64.p0(ptr align 8 %counter, ptr nonnull @iadd_op, i8 6, i8 1, i64 1)
; CHECK: call { i64, i64 } (ptr, ptr, i8, i8, ...) @julia.atomicmodify.i64.p0(ptr align 8 %counter, ptr nonnull @nofree_freeing_op, i8 6, i8 1, i64 %bufi)

; CHECK-LABEL: define internal i64 @nofree_freeing_op(
; CHECK-NOT: @free(
; CHECK: ret i64 %r

attributes #0 = { "enzyme_math"="strcmp" }
attributes #1 = { "enzyme_math"="memchr" }
attributes #2 = { "enzyme_math"="fputc" }
attributes #3 = { nofree }
