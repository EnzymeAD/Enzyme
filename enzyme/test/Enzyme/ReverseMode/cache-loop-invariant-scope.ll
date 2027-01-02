; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; The load of c[ip[i]] sits in the inner loop, in a block that runs only for odd j,
; so LICM does not hoist it. Its address depends only on the outer index and
; nothing in the loop nest writes c or ip. The store to c after the
; nest means it must be cached for the reverse pass. The cache needs one entry
; per outer iteration (n doubles), not one per inner iteration (n * 4).

; EVAL: dx0=1.000000 dx1=3.000000 dx2=1.000000 dx3=3.000000 dx4=1.000000 dx7=2.000000 dx8=1.000000 dx11=1.000000

source_filename = "cache-loop-invariant-scope.ll"

@.fmt = private unnamed_addr constant [58 x i8] c"dx0=%f dx1=%f dx2=%f dx3=%f dx4=%f dx7=%f dx8=%f dx11=%f\0A\00", align 1

define void @f(ptr noalias %x, ptr noalias %c, ptr noalias %ip, i64 %n) {
entry:
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  %base = mul nuw nsw i64 %i, 4
  br label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner.latch ]
  %idx = add nuw nsw i64 %base, %j
  %xp = getelementptr inbounds double, ptr %x, i64 %idx
  %jodd = and i64 %j, 1
  %isodd = icmp ne i64 %jodd, 0
  br i1 %isodd, label %scale, label %inner.latch

scale:
  %ipp = getelementptr inbounds i64, ptr %ip, i64 %i
  %k = load i64, ptr %ipp, align 8
  %cp = getelementptr inbounds double, ptr %c, i64 %k
  %ci = load double, ptr %cp, align 8
  %xv = load double, ptr %xp, align 8
  %m = fmul double %xv, %ci
  store double %m, ptr %xp, align 8
  br label %inner.latch

inner.latch:
  %j.next = add nuw nsw i64 %j, 1
  %j.done = icmp eq i64 %j.next, 4
  br i1 %j.done, label %outer.latch, label %inner

outer.latch:
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, %n
  br i1 %i.done, label %exit, label %outer

exit:
  store double 0.000000e+00, ptr %c, align 8
  store i64 0, ptr %ip, align 8
  ret void
}

declare void @__enzyme_autodiff(...)

define void @df(ptr %x, ptr %dx, ptr %c, ptr %ip, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %c, metadata !"enzyme_const", ptr %ip, i64 %n)
  ret void
}

declare i32 @printf(ptr, ...)

define i32 @main() {
entry:
  %x = alloca [12 x double], align 8
  %dx = alloca [12 x double], align 8
  %c = alloca [3 x double], align 8
  %ip = alloca [3 x i64], align 8
  br label %init

init:
  %k = phi i64 [ 0, %entry ], [ %k.next, %init ]
  %xk = getelementptr inbounds double, ptr %x, i64 %k
  store double 5.000000e+00, ptr %xk, align 8
  %dxk = getelementptr inbounds double, ptr %dx, i64 %k
  store double 1.000000e+00, ptr %dxk, align 8
  %k.next = add nuw nsw i64 %k, 1
  %k.done = icmp eq i64 %k.next, 12
  br i1 %k.done, label %initc, label %init

initc:
  store double 1.000000e+00, ptr %c, align 8
  %c1 = getelementptr inbounds double, ptr %c, i64 1
  store double 2.000000e+00, ptr %c1, align 8
  %c2 = getelementptr inbounds double, ptr %c, i64 2
  store double 3.000000e+00, ptr %c2, align 8
  store i64 2, ptr %ip, align 8
  %ip1 = getelementptr inbounds i64, ptr %ip, i64 1
  store i64 1, ptr %ip1, align 8
  %ip2 = getelementptr inbounds i64, ptr %ip, i64 2
  store i64 0, ptr %ip2, align 8
  call void @df(ptr %x, ptr %dx, ptr %c, ptr %ip, i64 3)
  %d0 = load double, ptr %dx, align 8
  %p1 = getelementptr inbounds double, ptr %dx, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %dx, i64 2
  %d2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %dx, i64 3
  %d3 = load double, ptr %p3, align 8
  %p4 = getelementptr inbounds double, ptr %dx, i64 4
  %d4 = load double, ptr %p4, align 8
  %p7 = getelementptr inbounds double, ptr %dx, i64 7
  %d7 = load double, ptr %p7, align 8
  %p8 = getelementptr inbounds double, ptr %dx, i64 8
  %d8 = load double, ptr %p8, align 8
  %p11 = getelementptr inbounds double, ptr %dx, i64 11
  %d11 = load double, ptr %p11, align 8
  %r = call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2, double %d3, double %d4, double %d7, double %d8, double %d11)
  ret i32 0
}

; CHECK-LABEL: define internal void @diffef(
; CHECK: %[[TC:.+]] = add nsw i64 %{{.*}}, 1
; CHECK-NEXT: %mallocsize = mul nuw nsw i64 %[[TC]], 8
; CHECK-NEXT: %{{.*}} = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
