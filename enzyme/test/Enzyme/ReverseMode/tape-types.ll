; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The stores of the tape of an augmented function are annotated with
; `enzyme_truetype` when the cached instruction has an `enzyme_truetype`, or is
; a float or an integer throughout. The load of a tape kept in memory is
; annotated with `enzyme_truetype` only when every slot has one and the struct
; has no padding.

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; Single-slot tape: unwrapped double.
define void @single(ptr %p) noinline {
entry:
  %v = load double, ptr %p, align 8
  %s = fmul double %v, %v
  store double %s, ptr %p, align 8
  ret void
}

; Struct tape where every slot is typed and there is no padding: { i64, double }.
define void @all_known(ptr %p, ptr %ip) noinline {
entry:
  %i = load i64, ptr %ip, align 8
  %g = getelementptr inbounds double, ptr %p, i64 %i
  %v = load double, ptr %g, align 8
  %s = fmul double %v, %v
  store double %s, ptr %g, align 8
  store i64 0, ptr %ip, align 8
  ret void
}

; Struct tape combining an existing `enzyme_truetype` with a double:
; { { double, i64 }, double }.
define void @truetype(ptr %p, ptr %q) noinline {
entry:
  %agg = load { double, i64 }, ptr %p, align 8, !enzyme_truetype !0
  %v = extractvalue { double, i64 } %agg, 0
  %i = extractvalue { double, i64 } %agg, 1
  %g = getelementptr inbounds double, ptr %q, i64 %i
  %w = load double, ptr %g, align 8
  %s = fmul double %v, %w
  store double %s, ptr %g, align 8
  store { double, i64 } zeroinitializer, ptr %p, align 8
  ret void
}

; Partially typed tape: caches a pointer shadow (untyped) and a double.
; The double store gets `enzyme_truetype`, the tape load does not.
define void @partial(ptr %pp) noinline {
entry:
  %p = load ptr, ptr %pp, align 8
  %v = load double, ptr %p, align 8
  %s = fmul double %v, %v
  store double %s, ptr %p, align 8
  store ptr null, ptr %pp, align 8
  ret void
}

; Struct tape with padding: { i8, double }. Each store gets `enzyme_truetype`,
; the tape load does not.
define void @padded(ptr %p, ptr %bp) noinline {
entry:
  %b = load i8, ptr %bp, align 1
  %i = zext i8 %b to i64
  %g = getelementptr inbounds double, ptr %p, i64 %i
  %v = load double, ptr %g, align 8
  %s = fmul double %v, %v
  store double %s, ptr %g, align 8
  store i8 0, ptr %bp, align 1
  ret void
}

; Loop cache: pointer, neither store nor load gets `enzyme_truetype`.
define void @loop(ptr %p, i64 %n) noinline {
entry:
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %i.next, %body ]
  %g = getelementptr inbounds double, ptr %p, i64 %i
  %v = load double, ptr %g, align 8
  %s = fmul double %v, %v
  store double %s, ptr %g, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %body

exit:
  ret void
}

define void @caller(ptr %p, ptr %dp, ptr %q, ptr %dq, i64 %n) {
  %t0 = call ptr (...) @__enzyme_augmentfwd(ptr @single, metadata !"enzyme_dup", ptr %p, ptr %dp)
  call void (...) @__enzyme_reverse(ptr @single, metadata !"enzyme_dup", ptr %p, ptr %dp, ptr %t0)
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @all_known, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq)
  call void (...) @__enzyme_reverse(ptr @all_known, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq)
  call void (...) @__enzyme_reverse(ptr @truetype, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, ptr %t2)
  %t3 = call ptr (...) @__enzyme_augmentfwd(ptr @partial, metadata !"enzyme_dup", ptr %p, ptr %dp)
  call void (...) @__enzyme_reverse(ptr @partial, metadata !"enzyme_dup", ptr %p, ptr %dp, ptr %t3)
  %t4 = call ptr (...) @__enzyme_augmentfwd(ptr @padded, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq)
  call void (...) @__enzyme_reverse(ptr @padded, metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_dup", ptr %q, ptr %dq, ptr %t4)
  %t5 = call ptr (...) @__enzyme_augmentfwd(ptr @loop, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 %n)
  call void (...) @__enzyme_reverse(ptr @loop, metadata !"enzyme_dup", ptr %p, ptr %dp, i64 %n, ptr %t5)
  ret void
}

!0 = !{!"Float@double", i64 0, !"Integer", i64 8}

; CHECK-LABEL: define internal ptr @augmented_single(
; CHECK:        store double %v, ptr %{{.+}}, align 8, !enzyme_truetype ![[DBL:[0-9]+]]

; CHECK-LABEL: define internal void @diffesingle(
; CHECK:        %v = load double, ptr %tapeArg, align 8{{.*}}, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal ptr @augmented_all_known(
; CHECK:        store i64 %i, ptr %{{.+}}, !enzyme_truetype ![[INT:[0-9]+]]
; CHECK:        store double %v, ptr %{{.+}}, align 8, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal void @diffeall_known(
; CHECK:        %truetape = load { i64, double }, ptr %tapeArg, align 8{{.*}}, !enzyme_truetype ![[ALL:[0-9]+]]

; CHECK-LABEL: define internal ptr @augmented_truetype(
; CHECK:        store { double, i64 } %agg, ptr %{{.+}}, align 8, !enzyme_truetype ![[AGG:[0-9]+]]
; CHECK:        store double %w, ptr %{{.+}}, align 8, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal void @diffetruetype(
; CHECK:        %truetape = load { { double, i64 }, double }, ptr %tapeArg, align 8{{.*}}, !enzyme_truetype ![[TRUETYPE:[0-9]+]]

; CHECK-LABEL: define internal ptr @augmented_partial(
; CHECK:        store ptr %"p'ipl", ptr %{{[^,]+}}, align 8{{$}}
; CHECK:        store double %v, ptr %{{.+}}, align 8, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal void @diffepartial(
; CHECK:        %truetape = load { ptr, double }, ptr %tapeArg, align 8, !enzyme_mustcache !{{[0-9]+$}}
; CHECK:        extractvalue { ptr, double } %truetape, 0{{$}}
; CHECK:        extractvalue { ptr, double } %truetape, 1, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal ptr @augmented_padded(
; CHECK:        store i8 %b, ptr %{{.+}}, !enzyme_truetype ![[INT]]
; CHECK:        store double %v, ptr %{{.+}}, align 8, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal void @diffepadded(
; CHECK:        %truetape = load { i8, double }, ptr %tapeArg, align 8, !enzyme_mustcache !{{[0-9]+$}}
; CHECK:        extractvalue { i8, double } %truetape, 0, !enzyme_truetype ![[INT]]
; CHECK:        extractvalue { i8, double } %truetape, 1, !enzyme_truetype ![[DBL]]

; CHECK-LABEL: define internal ptr @augmented_loop(
; CHECK:        store ptr %{{.+}}, ptr %{{[^,]+}}, align 8{{$}}

; CHECK-LABEL: define internal void @diffeloop(
; CHECK:        %truetape = load ptr, ptr %tapeArg, align 8, !enzyme_mustcache !{{[0-9]+$}}

; CHECK-DAG: ![[AGG]] = !{!"Float@double", i64 0, !"Integer", i64 8}
; CHECK-DAG: ![[DBL]] = !{!"Float@double", i64 0}
; CHECK-DAG: ![[INT]] = !{!"Integer", i64 0}
; CHECK-DAG: ![[ALL]] = !{!"Integer", i64 0, !"Float@double", i64 8}
; CHECK-DAG: ![[TRUETYPE]] = !{!"Float@double", i64 0, !"Integer", i64 8, !"Float@double", i64 16}
