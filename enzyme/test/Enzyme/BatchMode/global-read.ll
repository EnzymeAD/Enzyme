; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S | FileCheck %s

; Reading from constant GlobalVariables (directly, via GEP, or passed as scalar
; arguments to defined or external callees) must succeed in BatchMode.

@table = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 5.000000e+00]

declare [2 x double] @__enzyme_batch(...)
declare double @ext_lookup(double, ptr readonly)

define double @scale_from_table(double %x, ptr %tbl) {
entry:
  %c = load double, ptr %tbl, align 8
  %r = fmul double %x, %c
  ret double %r
}

define double @kernel(double %x, i64 %idx) {
entry:
  %gep = getelementptr inbounds [2 x double], ptr @table, i64 0, i64 %idx
  %w = load double, ptr %gep, align 8
  %a = fmul double %x, %w
  %b = call double @scale_from_table(double %a, ptr @table)
  %c = call double @ext_lookup(double %b, ptr readonly @table)
  ret double %c
}

define [2 x double] @batch_test(double %x0, double %x1, i64 %idx0, i64 %idx1) {
entry:
  %res = call [2 x double] (...) @__enzyme_batch(ptr @kernel, metadata !"enzyme_width", i64 2, metadata !"enzyme_vector", double %x0, double %x1, metadata !"enzyme_vector", i64 %idx0, i64 %idx1)
  ret [2 x double] %res
}

; CHECK-LABEL: define internal [2 x double] @batch_kernel([2 x double] %x, [2 x i64] %idx)
; CHECK: getelementptr inbounds [2 x double], ptr @table, i64 0, i64
; CHECK: getelementptr inbounds [2 x double], ptr @table, i64 0, i64
; CHECK: call [2 x double] @batch_scale_from_table([2 x double] {{%.+}}, ptr @table)
; CHECK: call double @ext_lookup(double {{%.+}}, ptr readonly @table)
; CHECK: call double @ext_lookup(double {{%.+}}, ptr readonly @table)
; CHECK: ret [2 x double]
