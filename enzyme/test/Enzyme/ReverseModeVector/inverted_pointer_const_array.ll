; REQUIRES: enzyme_test_plugin
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme %loadTestCallHandler -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi

; The shadow of %p is the ConstantArray [@g, @g, @g], which has no uses. Up to
; LLVM 20, linking a module destroys every such array, and the call in %bb2
; does the same while @callee is being differentiated. Enzyme visits a block
; backwards, so the derivative of the load of %p is generated after that call,
; and must still find the shadow of %p.

@g = global double 0.0, align 8

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_test_const_array_shadow(ptr)
declare void @__enzyme_test_drop_const_arrays()

define void @callee(ptr %out, double %x) {
entry:
  %p = call ptr @__enzyme_test_const_array_shadow(ptr @g)
  br label %bb2

bb2:
  %v = load double, ptr %p, align 8
  call void @__enzyme_test_drop_const_arrays()
  %prod = fmul double %v, %x
  store double %prod, ptr %out, align 8
  ret void
}

define void @caller(ptr %out, ptr %dout1, ptr %dout2, ptr %dout3, double %x) {
entry:
  call void (...) @__enzyme_autodiff(ptr @callee, metadata !"enzyme_width", i64 3, metadata !"enzyme_dup", ptr %out, ptr %dout1, ptr %dout2, ptr %dout3, double %x)
  ret void
}

; CHECK: define internal { [3 x double] } @diffe3callee(
; CHECK: invertbb2:
; CHECK: store double %{{.+}}, ptr @g, align 8
; CHECK: store double %{{.+}}, ptr @g, align 8
; CHECK: store double %{{.+}}, ptr @g, align 8
; CHECK: br label %invertentry
