; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @fill stores the address of @data_ in a local descriptor, copies the
; descriptor to a second local one and passes that to the flang runtime,
; which writes @data_ through it. @data_ itself holds no pointers, but the
; copy carries the pointer to it, so the load of @data_ is cached.

@data_ = global [80 x i8] zeroinitializer, !enzyme_type !0

define void @fill() {
entry:
  %box = alloca { ptr, i64 }
  %copy = alloca { ptr, i64 }
  store ptr @data_, ptr %box
  call void @llvm.memcpy.p0.p0.i64(ptr %copy, ptr %box, i64 16, i1 false)
  call void @_FortranAAssign(ptr %copy, ptr null, ptr null, i32 0)
  ret void
}

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @_FortranAAssign(ptr, ptr, ptr, i32)

define void @f(ptr %x, ptr %y, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %s = load double, ptr @data_
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp
  %m = fmul double %xv, %s
  call void @fill()
  %yp = getelementptr inbounds double, ptr %y, i64 %i
  store double %m, ptr %yp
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

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}

; CHECK: define internal void @diffef(
; CHECK: %s_malloccache = {{.*}} !enzyme_cache_alloc
