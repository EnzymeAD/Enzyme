; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @desc stands for the base address of a Fortran allocatable in a COMMON
; block or module. ALLOCATE inside the differentiated loop writes it through
; its argument, so the reverse pass must not reload it.
; @scale is written by nothing reachable, so its load is recomputed.

@scale = global double 2.000000e+00
@data = global double 3.000000e+00
@desc = global ptr @data

declare i32 @_FortranAAllocatableAllocate(ptr, i1, ptr, ptr, i32) #0

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %s = load double, ptr @scale
  %base = load ptr, ptr @desc
  %d = load double, ptr %base
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %m = fmul double %xv, %s
  %m2 = fmul double %m, %d
  %st = call i32 @_FortranAAllocatableAllocate(ptr @desc, i1 false, ptr null, ptr null, i32 0)
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %m2, ptr %yp
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, i64 %n)
  ret void
}

declare void @__enzyme_autodiff(...)

; The value loaded through the base address, its shadow address and %xv are
; cached; @scale is reloaded.
; CHECK: define internal void @diffef(
; CHECK-COUNT-3: !enzyme_cache_alloc
; CHECK-NOT: !enzyme_cache_alloc
; CHECK: store double %d, ptr
; CHECK: invertloop:
; CHECK: %s_unwrap = load double, ptr @scale
; CHECK-NOT: load ptr, ptr @desc

attributes #0 = { nofree "enzyme_inactive" }
