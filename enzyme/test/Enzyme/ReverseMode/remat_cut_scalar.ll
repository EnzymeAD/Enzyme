; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; %p is overwritten by @clobber, so a value loaded from it has to be cached if
; the reverse pass needs it. %l, loaded from the rematerializable allocation
; %a, is needed for the control flow of the reverse pass.

declare void @__enzyme_autodiff(...)

declare void @clobber(ptr) "enzyme_inactive" nofree

; A single stored value: cache it and recreate %a in the reverse pass, rather
; than keeping %a alive until the reverse pass.
define internal void @g_value(ptr %x, ptr %p, i64 %j) {
entry:
  %a = alloca [4 x i64], align 8
  %v1 = load i64, ptr %p, align 8
  %a1 = getelementptr i64, ptr %a, i64 %j
  store i64 %v1, ptr %a1, align 8
  %l = load i64, ptr %a, align 8
  call void @clobber(ptr %p)
  %c = icmp sgt i64 %l, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_value(ptr %x, ptr %y, ptr %p, i64 %j) {
  call void @g_value(ptr %x, ptr %p, i64 %j)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_value(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %p, i64 %j) {
  call void (...) @__enzyme_autodiff(ptr @f_value, ptr %x, ptr %dx, ptr %y, ptr %dy, metadata !"enzyme_const", ptr %p, i64 %j)
  ret void
}

; CHECK: define internal { i64, double } @augmented_g_value(
; CHECK: define internal void @diffeg_value(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %p, i64 %j, { i64, double } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   [[A:%.+]] = alloca [4 x i64], i64 1, align 8
; CHECK-NEXT:   %v1 = extractvalue { i64, double } %tapeArg, 0
; CHECK-NEXT:   %a1 = getelementptr i64, ptr [[A]], i64 %j
; CHECK-NEXT:   store i64 %v1, ptr %a1, align 8
; CHECK-NEXT:   %l = load i64, ptr [[A]], align 8
; CHECK-NEXT:   %c = icmp sgt i64 %l, 0
; CHECK-NEXT:   br i1 %c

; The same for a single index of the address stored to.
define internal void @g_index(ptr %x, ptr %p, i64 %j) {
entry:
  %a = alloca [4 x i64], align 8
  %i1 = load i64, ptr %p, align 8
  %a1 = getelementptr i64, ptr %a, i64 %i1
  store i64 %j, ptr %a1, align 8
  %aj = getelementptr i64, ptr %a, i64 %j
  %l = load i64, ptr %aj, align 8
  call void @clobber(ptr %p)
  %c = icmp sgt i64 %l, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_index(ptr %x, ptr %y, ptr %p, i64 %j) {
  call void @g_index(ptr %x, ptr %p, i64 %j)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_index(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %p, i64 %j) {
  call void (...) @__enzyme_autodiff(ptr @f_index, ptr %x, ptr %dx, ptr %y, ptr %dy, metadata !"enzyme_const", ptr %p, i64 %j)
  ret void
}

; CHECK: define internal { i64, double } @augmented_g_index(
; CHECK: define internal void @diffeg_index(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %p, i64 %j, { i64, double } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   [[A:%.+]] = alloca [4 x i64], i64 1, align 8
; CHECK-NEXT:   %i1 = extractvalue { i64, double } %tapeArg, 0
; CHECK-NEXT:   %a1 = getelementptr i64, ptr [[A]], i64 %i1
; CHECK-NEXT:   store i64 %j, ptr %a1, align 8
; CHECK-NEXT:   %aj = getelementptr i64, ptr [[A]], i64 %j
; CHECK-NEXT:   %l = load i64, ptr %aj, align 8
; CHECK-NEXT:   %c = icmp sgt i64 %l, 0
; CHECK-NEXT:   br i1 %c

; The address stored to is also loaded from. The address points into %a, so
; it must not be cached in place of its index.
define internal void @g_same(ptr %x, ptr %p, i64 %j) {
entry:
  %a = alloca [4 x i64], align 8
  %i1 = load i64, ptr %p, align 8
  %a1 = getelementptr i64, ptr %a, i64 %i1
  store i64 %j, ptr %a1, align 8
  %l = load i64, ptr %a1, align 8
  call void @clobber(ptr %p)
  %c = icmp sgt i64 %l, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_same(ptr %x, ptr %y, ptr %p, i64 %j) {
  call void @g_same(ptr %x, ptr %p, i64 %j)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_same(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %p, i64 %j) {
  call void (...) @__enzyme_autodiff(ptr @f_same, ptr %x, ptr %dx, ptr %y, ptr %dy, metadata !"enzyme_const", ptr %p, i64 %j)
  ret void
}

; CHECK: define internal { i64, double } @augmented_g_same(
; CHECK: define internal void @diffeg_same(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %p, i64 %j, { i64, double } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   [[A:%.+]] = alloca [4 x i64], i64 1, align 8
; CHECK-NEXT:   %i1 = extractvalue { i64, double } %tapeArg, 0
; CHECK-NEXT:   %a1 = getelementptr i64, ptr [[A]], i64 %i1
; CHECK-NEXT:   store i64 %j, ptr %a1, align 8
; CHECK-NEXT:   %l = load i64, ptr %a1, align 8
; CHECK-NEXT:   %c = icmp sgt i64 %l, 0
; CHECK-NEXT:   br i1 %c

; Two stored values: the min cut itself prefers the one allocation to the two
; values, so %a is cached whole and the stored values are not cached.
define internal void @g_two(ptr %x, ptr %p, i64 %j) {
entry:
  %a = alloca [4 x i64], align 8
  %p1 = getelementptr i64, ptr %p, i64 1
  %v1 = load i64, ptr %p, align 8
  %v2 = load i64, ptr %p1, align 8
  store i64 %v1, ptr %a, align 8
  %a1 = getelementptr i64, ptr %a, i64 1
  store i64 %v2, ptr %a1, align 8
  %aj = getelementptr i64, ptr %a, i64 %j
  %l = load i64, ptr %aj, align 8
  call void @clobber(ptr %p)
  %c = icmp sgt i64 %l, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_two(ptr %x, ptr %y, ptr %p, i64 %j) {
  call void @g_two(ptr %x, ptr %p, i64 %j)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_two(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %p, i64 %j) {
  call void (...) @__enzyme_autodiff(ptr @f_two, ptr %x, ptr %dx, ptr %y, ptr %dy, metadata !"enzyme_const", ptr %p, i64 %j)
  ret void
}

; CHECK: define internal { ptr, double } @augmented_g_two(
; CHECK: define internal void @diffeg_two(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr %p, i64 %j, { ptr, double } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   [[A:%.+]] = extractvalue { ptr, double } %tapeArg, 0
; CHECK-NEXT:   %aj = getelementptr i64, ptr [[A]], i64 %j
; CHECK-NEXT:   %l = load i64, ptr %aj, align 8
; CHECK-NEXT:   %c = icmp sgt i64 %l, 0
; CHECK-NEXT:   br i1 %c
