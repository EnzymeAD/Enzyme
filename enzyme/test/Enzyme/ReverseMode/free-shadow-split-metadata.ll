; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; Check !enzyme_cache_alloc / !enzyme_cache_free metadata on shadow allocations
; freed in split mode:
; 1. @helper_batch (width=2, shadow from tape): @diffe2helper_batch must not
;    emit dead extractvalue instructions with !enzyme_cache_alloc after free.
; 2. @helper_multi (width=1, multi-field tape): the extractvalue of the shadow
;    from %tapeArg must not receive !enzyme_cache_alloc.
; 3. @helper_local (width=1, backwards-only shadow created in @diffe*): the
;    local shadow malloc and its free must be paired with i1 true.

declare void @__enzyme_autodiff(...)

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @keep(ptr) nofree "enzyme_inactive"

define internal void @helper_batch(ptr %x) noinline {
entry:
  %p = call noalias ptr @malloc(i64 8)
  call void @keep(ptr %p)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %p, align 8
  %res = load double, ptr %p, align 8
  store double %res, ptr %x, align 8
  call void @free(ptr %p)
  ret void
}

define void @caller_batch(ptr %x) {
entry:
  call void @helper_batch(ptr %x)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

define internal void @helper_multi(ptr %x) noinline {
entry:
  %p = call noalias ptr @malloc(i64 8)
  call void @keep(ptr %p)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %p, align 8
  %res = load double, ptr %p, align 8
  store double %res, ptr %x, align 8
  call void @free(ptr %p)
  ret void
}

define void @caller_multi(ptr %x) {
entry:
  call void @helper_multi(ptr %x)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  store double %m, ptr %x, align 8
  ret void
}

define internal void @helper_local(ptr noalias nocapture readonly %in, ptr noalias nocapture %out) noinline {
entry:
  %s = call noalias ptr @malloc(i64 16)
  store i64 1, ptr %s, align 8
  %step = load i64, ptr %s, align 8
  %v = load double, ptr %in, align 8
  %x = getelementptr inbounds i8, ptr %s, i64 8
  store double %v, ptr %x, align 8
  %l = load double, ptr %x, align 8
  %r = fmul double %l, 2.000000e+00
  store double %r, ptr %x, align 8
  %l2 = load double, ptr %x, align 8
  %o = getelementptr inbounds double, ptr %out, i64 %step
  store double %l2, ptr %o, align 8
  call void @free(ptr %s)
  ret void
}

define void @caller_local(ptr readonly %in, ptr %out) {
entry:
  call void @helper_local(ptr %in, ptr %out)
  %o = getelementptr inbounds double, ptr %out, i64 1
  %v = load double, ptr %o, align 8
  %m = fmul double %v, %v
  store double %m, ptr %o, align 8
  ret void
}

define void @test_batch(ptr %x, ptr %dx1, ptr %dx2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller_batch, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2)
  ret void
}

define void @test_multi(ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller_multi, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

define void @test_local(ptr %in, ptr %din, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @caller_local, metadata !"enzyme_dup", ptr %in, ptr %din, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK-LABEL: define internal void @diffe2helper_batch(
; CHECK-NOT: !enzyme_cache_alloc
; CHECK:   call void @free(ptr nonnull %{{.+}}), !enzyme_cache_free ![[FREE_B0:[0-9]+]]
; CHECK-NEXT:   %[[P1:.+]] = extractvalue [2 x ptr] %{{.+}}, 1
; CHECK-NEXT:   call void @free(ptr nonnull %[[P1]]), !enzyme_cache_free ![[FREE_B1:[0-9]+]]
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffehelper_multi(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"p'mi" = extractvalue { ptr, double } %tapeArg, 0{{$}}
; CHECK-NOT: !enzyme_cache_alloc
; CHECK:   call void @free(ptr nonnull %"p'mi"), !enzyme_cache_free ![[FREE_M:[0-9]+]]
; CHECK-NEXT:   ret void

; CHECK-LABEL: define internal void @diffehelper_local(
; CHECK:   %"s'mi" = call noalias nonnull {{.*}}ptr @malloc(i64 16){{.*}}, !enzyme_cache_alloc ![[LOCAL_MD:[0-9]+]]
; CHECK:   call void @free(ptr nonnull %"s'mi"), !enzyme_cache_free ![[LOCAL_MD]]

; CHECK-DAG: ![[FREE_B0]] = !{![[FREE_B0_IN:[0-9]+]]}
; CHECK-DAG: ![[FREE_B0_IN]] = distinct !{i1 false}
; CHECK-DAG: ![[FREE_B1]] = !{![[FREE_B1_IN:[0-9]+]]}
; CHECK-DAG: ![[FREE_B1_IN]] = distinct !{i1 false}
; CHECK-DAG: ![[FREE_M]] = !{![[FREE_M_IN:[0-9]+]]}
; CHECK-DAG: ![[FREE_M_IN]] = distinct !{i1 false}
; CHECK-DAG: ![[LOCAL_MD]] = !{![[LOCAL_IN:[0-9]+]]}
; CHECK-DAG: ![[LOCAL_IN]] = distinct !{i1 true}
