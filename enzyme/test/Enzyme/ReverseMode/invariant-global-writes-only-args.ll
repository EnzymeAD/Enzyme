; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Like invariant-global.ll, but @tick also calls @nf_sync_, a function without
; a body. Registered with __enzyme_writes_only_args, it writes only through its
; argument, so the analysis does not give up and @scale is still reloaded.
;
; @scale is set up before the differentiated call and nothing reachable from
; it writes @scale, so the reverse pass reloads it instead of caching it.
; @counter is written by @tick, which runs after the load, so its load is
; cached. @setup, which runs before, stores the address of @target in
; @pointer, and @tick writes @target through that pointer, so the load of
; @target is cached too.

@scale = global double 2.000000e+00
@counter = global double 0.000000e+00
@target = global double 1.000000e+00
@pointer = global ptr null

define void @tick() {
entry:
  %c = load double, ptr @counter
  %c1 = fadd double %c, 1.000000e+00
  store double %c1, ptr @counter
  %p = load ptr, ptr @pointer
  store double %c1, ptr %p
  %r = call i32 @nf_sync_(ptr @counter)
  ret void
}

declare i32 @nf_sync_(ptr)

@__enzyme_writes_only_args_nf_sync = global ptr @nf_sync_

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %s = load double, ptr @scale
  %c = load double, ptr @counter
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %m = fmul double %xv, %s
  %t = load double, ptr @target
  %m1 = fmul double %m, %c
  %m2 = fmul double %m1, %t
  call void @tick()
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %m2, ptr %yp
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @setup() {
entry:
  store double 3.000000e+00, ptr @scale
  store ptr @target, ptr @pointer
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void @setup()
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

; Only the values of @counter and @target (and of %xv) are cached; @scale is
; reloaded.
; CHECK: define internal void @diffef(
; CHECK-COUNT-3: !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: invertloop:
; CHECK: %s_unwrap = load double, ptr @scale
