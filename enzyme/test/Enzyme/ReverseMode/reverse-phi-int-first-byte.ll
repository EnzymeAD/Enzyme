; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The i1 load types only the first byte of %flag as an integer, so the i32
; reloads and their phi are known to be integers at byte 0 only. The phi is
; passed to an active call, and its reverse pass must treat it as an integer.

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define internal void @g(i32 %n, ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

define void @f(ptr %x, ptr %flag, i1 %c) {
entry:
  %l = load i1, ptr %flag, align 4
  br i1 %c, label %left, label %right

left:
  %i1v = load i32, ptr %flag, align 4
  br label %merge

right:
  %i2v = load i32, ptr %flag, align 4
  br label %merge

merge:
  %phi = phi i32 [ %i1v, %left ], [ %i2v, %right ]
  call void @g(i32 %phi, ptr %x)
  ret void
}

define void @test(ptr %x, ptr %dx, ptr %flag, ptr %dflag, i1 %c) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %flag, ptr %dflag, metadata !"enzyme_const", i1 %c)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %flag, ptr %dflag, metadata !"enzyme_const", i1 %c, ptr %tape)
  ret void
}

; CHECK: define internal void @diffef(ptr {{.*}}%x, ptr {{.*}}%"x'", ptr {{.*}}%flag, ptr {{.*}}%"flag'", i1 %c, ptr %tapeArg)
; CHECK: call void @diffeg(i32 %{{.+}}, i32 %{{.+}}, ptr %x, ptr %"x'", double %{{.+}})
; CHECK-NEXT: ret void
