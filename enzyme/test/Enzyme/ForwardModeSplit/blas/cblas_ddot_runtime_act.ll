; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -enzyme-detect-readthrow=0 -S | FileCheck %s

declare double @__enzyme_fwdsplit(...)
declare double @cblas_ddot(i32, ptr, i32, ptr, i32)

define double @f(i32 %len, ptr %m, i32 %incm, ptr %n, i32 %incn) {
entry:
  %call = call double @cblas_ddot(i32 %len, ptr %m, i32 %incm, ptr %n, i32 %incn)
  ret double %call
}

define double @active(i32 %len, ptr %m, ptr %dm, i32 %incm, ptr %n, ptr %dn, i32 %incn) {
entry:
  %r = call double (...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_runtime_activity", i32 %len, ptr %m, ptr %dm, i32 %incm, ptr %n, ptr %dn, i32 %incn, ptr null)
  ret double %r
}

; In ForwardModeSplit, activity checks must compare shadows against the original
; primal pointers (%m, %n), not against the malloc'd tape copies (%tape.ext.*).
; CHECK-LABEL: define internal double @fwddiffef(i32 %len, ptr %m, ptr %"m'", i32 %incm, ptr %n, ptr %"n'", i32 %incn, ptr %tapeArg)
; CHECK: %tape.ext.x = extractvalue { ptr, ptr } %{{.+}}, 0
; CHECK: %tape.ext.y = extractvalue { ptr, ptr } %{{.+}}, 1
; CHECK: %rt.active.x = icmp ne ptr %"m'", %m
; CHECK: %rt.active.y = icmp ne ptr %"n'", %n
; CHECK: br i1 %rt.active.x,
; CHECK: call fast double @cblas_ddot(i32 %len, ptr {{.*}}%"m'", i32 %incm, ptr {{.*}}%tape.ext.y, i32 1)
; CHECK: br i1 %rt.active.y,
; CHECK: call fast double @cblas_ddot(i32 %len, ptr {{.*}}%tape.ext.x, i32 1, ptr {{.*}}%"n'", i32 %incn)
; CHECK: call void @free(ptr nonnull %tape.ext.x)
; CHECK: call void @free(ptr nonnull %tape.ext.y)
; CHECK: ret double
