; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Two allocations are rematerialized in the reverse pass. The address of the
; store into %b is loaded from %a, and %a is needed only for that address.
; Whether %a is rematerialized must not depend on %a coming before %b.

declare void @__enzyme_autodiff(...)

define internal void @g(ptr %x, i64 %k, i64 %m, i64 %n) {
entry:
  %a = alloca [4 x i64], align 8
  %b = alloca [4 x i64], align 8
  %pa = getelementptr i64, ptr %a, i64 %k
  store i64 %n, ptr %pa, align 8
  %qa = getelementptr i64, ptr %a, i64 %m
  %ia = load i64, ptr %qa, align 8
  %pb = getelementptr i64, ptr %b, i64 %ia
  store i64 %n, ptr %pb, align 8
  %qb = getelementptr i64, ptr %b, i64 %m
  %vb = load i64, ptr %qb, align 8
  %c = icmp sgt i64 %vb, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f(ptr %x, ptr %y, i64 %k, i64 %m, i64 %n) {
  call void @g(ptr %x, i64 %k, i64 %m, i64 %n)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n)
  ret void
}

; The reverse pass rebuilds %a, reloads the index from it and replays the
; store into %b before reading %b.
; CHECK: define internal void @diffeg(ptr {{.*}}%x, ptr {{.*}}%"x'", i64 %k, i64 %m, i64 %n, double %xv)
; CHECK-NEXT: entry:
; CHECK-DAG:   [[B:%.+]] = alloca [4 x i64], i64 1, align 8
; CHECK-DAG:   [[A:%.+]] = alloca [4 x i64], i64 1, align 8
; CHECK:   [[PA:%.+]] = getelementptr i64, ptr [[A]], i64 %k
; CHECK-NEXT:   store i64 %n, ptr [[PA]], align 8
; CHECK-NEXT:   [[QA:%.+]] = getelementptr i64, ptr [[A]], i64 %m
; CHECK-NEXT:   [[IA:%.+]] = load i64, ptr [[QA]], align 8
; CHECK-NEXT:   [[PB:%.+]] = getelementptr i64, ptr [[B]], i64 [[IA]]
; CHECK-NEXT:   store i64 %n, ptr [[PB]], align 8
; CHECK-NEXT:   [[QB:%.+]] = getelementptr i64, ptr [[B]], i64 %m
; CHECK-NEXT:   [[VB:%.+]] = load i64, ptr [[QB]], align 8
; CHECK-NEXT:   [[C:%.+]] = icmp sgt i64 [[VB]], 0
; CHECK-NEXT:   br i1 [[C]]

; Asking whether %b is needed reaches %pb, the address of a store into %b,
; before the load of %b that makes it needed. %pb, and with it %ia and %a, must
; still be found needed afterwards, or the store into %a is not replayed.

define internal void @g_address_first(ptr %x, i64 %k, i64 %m, i64 %n) {
entry:
  %b = alloca [4 x i64], align 8
  %a = alloca [4 x i64], align 8
  %pa = getelementptr i64, ptr %a, i64 %k
  %qa = getelementptr i64, ptr %a, i64 %m
  store i64 %n, ptr %pa, align 8
  %ia = load i64, ptr %qa, align 8
  %pb = getelementptr i64, ptr %b, i64 %ia
  %qb = getelementptr i64, ptr %b, i64 %m
  store i64 %n, ptr %pb, align 8
  %vb = load i64, ptr %qb, align 8
  %c = icmp sgt i64 %vb, 0
  br i1 %c, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_address_first(ptr %x, ptr %y, i64 %k, i64 %m, i64 %n) {
  call void @g_address_first(ptr %x, i64 %k, i64 %m, i64 %n)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_address_first(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @f_address_first, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n)
  ret void
}

; CHECK: define internal void @diffeg_address_first(
; CHECK:   [[PA:%.+]] = getelementptr i64, ptr [[A:%.+]], i64 %k
; CHECK-NEXT:   [[QA:%.+]] = getelementptr i64, ptr [[A]], i64 %m
; CHECK-NEXT:   store i64 %n, ptr [[PA]], align 8
; CHECK-NEXT:   [[IA:%.+]] = load i64, ptr [[QA]], align 8
; CHECK-NEXT:   [[PB:%.+]] = getelementptr i64, ptr [[B:%.+]], i64 [[IA]]
; CHECK-NEXT:   [[QB:%.+]] = getelementptr i64, ptr [[B]], i64 %m
; CHECK-NEXT:   store i64 %n, ptr [[PB]], align 8
; CHECK-NEXT:   [[VB:%.+]] = load i64, ptr [[QB]], align 8

; The same through two levels: the index into %c is loaded from %b, and the
; index into %b from %a.

define internal void @g_chain(ptr %x, i64 %k, i64 %m, i64 %n) {
entry:
  %a = alloca [4 x i64], align 8
  %c = alloca [4 x i64], align 8
  %b = alloca [4 x i64], align 8
  %pa = getelementptr i64, ptr %a, i64 %k
  store i64 %n, ptr %pa, align 8
  %qa = getelementptr i64, ptr %a, i64 %m
  %ia = load i64, ptr %qa, align 8
  %pb = getelementptr i64, ptr %b, i64 %ia
  store i64 %n, ptr %pb, align 8
  %qb = getelementptr i64, ptr %b, i64 %m
  %ib = load i64, ptr %qb, align 8
  %pc = getelementptr i64, ptr %c, i64 %ib
  store i64 %n, ptr %pc, align 8
  %qc = getelementptr i64, ptr %c, i64 %m
  %vc = load i64, ptr %qc, align 8
  %cc = icmp sgt i64 %vc, 0
  br i1 %cc, label %sq, label %exit

sq:
  %xv = load double, ptr %x, align 8
  %x2 = fmul double %xv, %xv
  store double %x2, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @f_chain(ptr %x, ptr %y, i64 %k, i64 %m, i64 %n) {
  call void @g_chain(ptr %x, i64 %k, i64 %m, i64 %n)
  %v = load double, ptr %x, align 8
  %v2 = fmul double %v, %v
  store double %v2, ptr %y, align 8
  ret void
}

define void @test_chain(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @f_chain, ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %k, i64 %m, i64 %n)
  ret void
}

; CHECK: define internal void @diffeg_chain(
; CHECK:   [[PA:%.+]] = getelementptr i64, ptr [[A:%.+]], i64 %k
; CHECK-NEXT:   store i64 %n, ptr [[PA]], align 8
; CHECK-NEXT:   [[QA:%.+]] = getelementptr i64, ptr [[A]], i64 %m
; CHECK-NEXT:   [[IA:%.+]] = load i64, ptr [[QA]], align 8
; CHECK-NEXT:   [[PB:%.+]] = getelementptr i64, ptr [[B:%.+]], i64 [[IA]]
; CHECK-NEXT:   store i64 %n, ptr [[PB]], align 8
; CHECK-NEXT:   [[QB:%.+]] = getelementptr i64, ptr [[B]], i64 %m
; CHECK-NEXT:   [[IB:%.+]] = load i64, ptr [[QB]], align 8
; CHECK-NEXT:   [[PC:%.+]] = getelementptr i64, ptr [[C:%.+]], i64 [[IB]]
; CHECK-NEXT:   store i64 %n, ptr [[PC]], align 8
; CHECK-NEXT:   [[QC:%.+]] = getelementptr i64, ptr [[C]], i64 %m
; CHECK-NEXT:   [[VC:%.+]] = load i64, ptr [[QC]], align 8
