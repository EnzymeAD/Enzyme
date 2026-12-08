; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; An outer loop whose only exit (%exit) is reached from an inner loop
; (%inner_header). The inner loop's other exit (%inner_exit) stays inside the
; outer loop and branches unconditionally back to %outer_header -> %inner_header.
; getExitBlocks must still recognize %inner_exit as an exit of the inner loop
; (it can reach %exit via the outer loop), so the inner loop's dynamic limit is
; recorded on %inner_exit and restored into the inner reverse counter when
; reversing %inner_exit -> %inner_body.

declare void @__enzyme_autodiff(...)
declare i64 @llvm.umax.i64(i64, i64)

define internal void @step(ptr noalias %out, double %v, i1 %empty) noinline {
entry:
  %sq = fmul double %v, %v
  br i1 %empty, label %set, label %add

set:
  store double %sq, ptr %out, align 8
  ret void

add:
  %old = load double, ptr %out, align 8
  %sum = fadd double %old, %sq
  store double %sum, ptr %out, align 8
  ret void
}

define void @f(ptr noalias readonly %x, i64 %n, ptr noalias %out) {
entry:
  br label %outer_header

outer_header:                                     ; preds = %inner_exit, %entry
  %p_start = phi i64 [ %p_next, %inner_exit ], [ 0, %entry ]
  %empty = phi i1 [ false, %inner_exit ], [ true, %entry ]
  %bound = call i64 @llvm.umax.i64(i64 %p_start, i64 %n)
  br label %inner_header

inner_header:                                     ; preds = %inner_body, %outer_header
  %p = phi i64 [ %p_next, %inner_body ], [ %p_start, %outer_header ]
  %done = icmp eq i64 %p, %bound
  br i1 %done, label %exit, label %inner_body

exit:                                             ; preds = %inner_header
  ret void

inner_body:                                       ; preds = %inner_header
  %p_next = add i64 %p, 1
  %xp = getelementptr inbounds double, ptr %x, i64 %p
  %xv = load double, ptr %xp, align 8
  %skip = fcmp olt double %xv, 0.000000e+00
  br i1 %skip, label %inner_header, label %inner_exit

inner_exit:                                       ; preds = %inner_body
  %p_next_lcssa = phi i64 [ %p_next, %inner_body ]
  %xv_lcssa = phi double [ %xv, %inner_body ]
  call void @step(ptr %out, double %xv_lcssa, i1 %empty)
  br label %outer_header
}

define void @df(ptr %x, ptr %dx, i64 %n, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK-LABEL: define internal void @diffef(
; CHECK-DAG:   %[[OUTER_AC:"iv'ac"]] = alloca i64, align 8
; CHECK-DAG:   %[[INNER_AC:"iv1'ac"]] = alloca i64, align 8
; CHECK-DAG:   %[[LIMCACHE:loopLimit_cache[0-9]*]] = alloca ptr, align 8
; CHECK: outer_header:
; CHECK:   %[[OUTER_IV:iv[0-9]*]] = phi i64
; CHECK: inner_header:
; CHECK:   %[[INNER_IV:iv[0-9]+]] = phi i64
; CHECK: exit:
; CHECK:   %[[EXIT_LIM:[0-9]+]] = phi i64 [ %[[INNER_IV]], %inner_header ]
; CHECK:   %[[EXIT_PTR:[0-9]+]] = load ptr, ptr %[[LIMCACHE]]
; CHECK-NEXT:   %[[EXIT_GEP:[0-9]+]] = getelementptr inbounds {{.*}}, ptr %[[EXIT_PTR]], i64 %[[OUTER_IV]]
; CHECK-NEXT:   store i64 %[[EXIT_LIM]], ptr %[[EXIT_GEP]]
; CHECK: inner_exit:
; CHECK:   %[[INNER_EXIT_LIM:[0-9]+]] = phi i64 [ %[[INNER_IV]], %inner_body ]
; CHECK-NEXT:   %[[IE_PTR:[0-9]+]] = load ptr, ptr %[[LIMCACHE]]
; CHECK-NEXT:   %[[IE_GEP:[0-9]+]] = getelementptr inbounds {{.*}}, ptr %[[IE_PTR]], i64 %[[OUTER_IV]]
; CHECK-NEXT:   store i64 %[[INNER_EXIT_LIM]], ptr %[[IE_GEP]]
; CHECK: invertinner_exit:
; CHECK:   call {{.*}}@diffestep(
; CHECK:   %[[REV_PTR:[0-9]+]] = load ptr, ptr %[[LIMCACHE]]
; CHECK-NEXT:   %[[REV_IV:[0-9]+]] = load i64, ptr %[[OUTER_AC]]
; CHECK-NEXT:   %[[REV_GEP:[0-9]+]] = getelementptr inbounds {{.*}}, ptr %[[REV_PTR]], i64 %[[REV_IV]]
; CHECK-NEXT:   %[[REV_LIM:[0-9]+]] = load i64, ptr %[[REV_GEP]]
; CHECK-NEXT:   br label %mergeinvertinner_header_inner_exit
; CHECK: mergeinvertinner_header_inner_exit:
; CHECK-NEXT:   store i64 %[[REV_LIM]], ptr %[[INNER_AC]]
; CHECK-NEXT:   br label %invertinner_body
