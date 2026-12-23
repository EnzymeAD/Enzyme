; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s

; The [freeing] guard in legalCombinedForwardReverse must check whether any
; moved (non-unnecessary) instruction in usetree reads or writes memory, not
; only origop. Otherwise a readnone callee with moved store or load followers
; can be combined and hoisted past a following free (use-after-free).

declare double @__enzyme_autodiff(...)
declare noalias ptr @malloc(i64)
declare void @free(ptr nocapture)

define internal double @sq_readnone(double %x) noinline readnone nounwind {
entry:
  %r = fmul double %x, %x
  ret double %r
}

define internal void @wrap_readnone_store_free(double %x, ptr noalias %out) {
entry:
  %buf = call noalias ptr @malloc(i64 8)
  %r = call double @sq_readnone(double %x)
  store double %r, ptr %out, align 8
  %ri = fptosi double %r to i64
  store i64 %ri, ptr %buf, align 8
  call void @free(ptr %buf)
  ret void
}

define internal void @wrap_readnone_load_free(double %x, ptr noalias %out, ptr noalias %out2) {
entry:
  %buf = call noalias ptr @malloc(i64 8)
  store double 1.000000e+00, ptr %buf, align 8
  %r = call double @sq_readnone(double %x)
  store double %r, ptr %out, align 8
  %ri = fptosi double %r to i64
  %idx = and i64 %ri, 0
  %p = getelementptr double, ptr %buf, i64 %idx
  %v = load double, ptr %p, align 8
  store double %v, ptr %out2, align 8
  call void @free(ptr %buf)
  ret void
}

define double @d_store(double %x, ptr %out, ptr %dout) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @wrap_readnone_store_free, double %x, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret double %r
}

define double @d_load(double %x, ptr %out, ptr %dout, ptr %out2) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @wrap_readnone_load_free, double %x, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %out2)
  ret double %r
}

; CHECK-LABEL: define internal { double } @diffewrap_readnone_store_free(
; CHECK: call {{.*}}@sq_readnone(
; CHECK: store i64 %{{.+}}, ptr %buf
; CHECK: call void @free(ptr %buf)
; CHECK-LABEL: invertentry:
; CHECK-NOT: %buf
; CHECK: ret { double }

; CHECK-LABEL: define internal { double } @diffewrap_readnone_load_free(
; CHECK: call {{.*}}@sq_readnone(
; CHECK: load double, ptr %p
; CHECK: call void @free(ptr %buf)
; CHECK-LABEL: invertentry:
; CHECK-NOT: %buf
; CHECK-NOT: %p
; CHECK: ret { double }
