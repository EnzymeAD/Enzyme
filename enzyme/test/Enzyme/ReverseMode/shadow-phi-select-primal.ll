; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The reverse pass needs the shadow of %p to increment the derivative of what
; it points to. That shadow is the select (or phi) of the shadows of %p1 and
; %p2: the reverse pass needs those, but not %p1 and %p2 themselves.

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define ptr @get(ptr %pp) noinline {
  %p = load ptr, ptr %pp, align 8
  ret ptr %p
}

define void @sel(ptr %pp1, ptr %pp2, ptr %out, i1 %c) {
entry:
  %p1 = call ptr @get(ptr %pp1)
  %p2 = call ptr @get(ptr %pp2)
  %p = select i1 %c, ptr %p1, ptr %p2
  %v = load double, ptr %p, align 8
  store double %v, ptr %out, align 8
  ret void
}

define void @phi(ptr %pp1, ptr %pp2, ptr %out, i1 %c) {
entry:
  %p1 = call ptr @get(ptr %pp1)
  %p2 = call ptr @get(ptr %pp2)
  br i1 %c, label %left, label %merge

left:
  br label %merge

merge:
  %p = phi ptr [ %p1, %left ], [ %p2, %entry ]
  %v = load double, ptr %p, align 8
  store double %v, ptr %out, align 8
  ret void
}

define void @caller(ptr %pp1, ptr %dpp1, ptr %pp2, ptr %dpp2, ptr %out, ptr %dout, i1 %c) {
  %t1 = call ptr (...) @__enzyme_augmentfwd(ptr @sel, metadata !"enzyme_dup", ptr %pp1, ptr %dpp1, metadata !"enzyme_dup", ptr %pp2, ptr %dpp2, metadata !"enzyme_dup", ptr %out, ptr %dout, i1 %c)
  call void (...) @__enzyme_reverse(ptr @sel, metadata !"enzyme_dup", ptr %pp1, ptr %dpp1, metadata !"enzyme_dup", ptr %pp2, ptr %dpp2, metadata !"enzyme_dup", ptr %out, ptr %dout, i1 %c, ptr %t1)
  %t2 = call ptr (...) @__enzyme_augmentfwd(ptr @phi, metadata !"enzyme_dup", ptr %pp1, ptr %dpp1, metadata !"enzyme_dup", ptr %pp2, ptr %dpp2, metadata !"enzyme_dup", ptr %out, ptr %dout, i1 %c)
  call void (...) @__enzyme_reverse(ptr @phi, metadata !"enzyme_dup", ptr %pp1, ptr %dpp1, metadata !"enzyme_dup", ptr %pp2, ptr %dpp2, metadata !"enzyme_dup", ptr %out, ptr %dout, i1 %c, ptr %t2)
  ret void
}

; The tape holds the shadows of %p1 and %p2 only.
; CHECK-LABEL: define internal ptr @augmented_sel(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[tape:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NOT:    store ptr %p1,
; CHECK:        store ptr %"p1'ac", ptr %{{.+}}, align 8
; CHECK-NOT:    store ptr %p2,
; CHECK:        store ptr %"p2'ac", ptr %{{.+}}, align 8
; CHECK:        ret ptr %[[tape]]

; CHECK-LABEL: define internal void @diffesel(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, ptr }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %"p1'ip_phi" = extractvalue { ptr, ptr } %truetape, {{[01]}}
; CHECK-NEXT:   %"p2'ip_phi" = extractvalue { ptr, ptr } %truetape, {{[01]}}
; CHECK-NEXT:   %[[dp:.+]] = select i1 %c, ptr %"p1'ip_phi", ptr %"p2'ip_phi"
; CHECK:        store double %{{.+}}, ptr %[[dp]], align 8

; CHECK-LABEL: define internal ptr @augmented_phi(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[tape:.+]] = tail call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) ptr @malloc(i64 16)
; CHECK-NOT:    store ptr %p1,
; CHECK:        store ptr %"p1'ac", ptr %{{.+}}, align 8
; CHECK-NOT:    store ptr %p2,
; CHECK:        store ptr %"p2'ac", ptr %{{.+}}, align 8
; CHECK:        ret ptr %[[tape]]

; CHECK-LABEL: define internal void @diffephi(
; CHECK-NEXT: entry:
; CHECK-NEXT:   %truetape = load { ptr, ptr }, ptr %tapeArg, align 8
; CHECK-NEXT:   tail call void @free(ptr nonnull %tapeArg)
; CHECK-NEXT:   %"p1'ip_phi" = extractvalue { ptr, ptr } %truetape, {{[01]}}
; CHECK-NEXT:   %"p2'ip_phi" = extractvalue { ptr, ptr } %truetape, {{[01]}}
; CHECK-NEXT:   %[[dp:.+]] = select i1 %c, ptr %"p1'ip_phi", ptr %"p2'ip_phi"
; CHECK:        store double %{{.+}}, ptr %[[dp]], align 8
