; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; In the reverse pass of @f the stack allocations %a and %b are recreated in
; the allocation block, so the phi of them is recomputed in %invertmerge from
; incoming values that have no original block.

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @f(ptr %x, i1 %c, i1 %d) {
entry:
  %a = alloca double, align 8
  %b = alloca double, align 8
  %v0 = load double, ptr %x, align 8
  br i1 %d, label %body, label %exit

body:
  br i1 %c, label %left, label %right

left:
  store double %v0, ptr %a, align 8
  br label %merge

right:
  store double %v0, ptr %b, align 8
  br label %merge

merge:
  %p = phi ptr [ %a, %left ], [ %b, %right ]
  %v = load double, ptr %p, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  br label %exit

exit:
  ret void
}

define void @test(ptr %x, ptr %dx, i1 %c, i1 %d) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i1 %c, metadata !"enzyme_const", i1 %d)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i1 %c, metadata !"enzyme_const", i1 %d, ptr %tape)
  ret void
}

; CHECK: define internal void @diffef(ptr {{.*}}%x, ptr {{.*}}%"x'", i1 %c, i1 %d, ptr noalias {{(nocapture )?}}nofree readonly {{(captures\(none\) )?}}dereferenceable(8) %tapeArg)
; CHECK: entry:
; CHECK-DAG: %[[B:.+]] = alloca double, i64 1, align 8
; CHECK-DAG: %[[A:.+]] = alloca double, i64 1, align 8
; CHECK: invertmerge:
; CHECK: %[[P:.+]] = select i1 %c, ptr %[[A]], ptr %[[B]]
; CHECK-NEXT: %[[V:.+]] = load double, ptr %[[P]], align 8
; CHECK: fmul fast double %{{.+}}, %[[V]]
