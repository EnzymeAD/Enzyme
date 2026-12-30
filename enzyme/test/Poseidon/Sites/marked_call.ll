; RUN: %opt < %s %OPnewLoadEnzyme -passes="poseidon,verify" -S 2>&1 | FileCheck %s --implicit-check-not=warning

; CHECK: warning: {{.*}}in function call{{.*}}this call is marked __poseidon_optimize, but Poseidon does not optimize anything yet; it is left as written
; CHECK: warning: {{.*}}in function call_promoted{{.*}}this call is marked __poseidon_optimize
; CHECK: warning: {{.*}}in function invoke{{.*}}this call is marked __poseidon_optimize
; CHECK: warning: {{.*}}in function call_struct{{.*}}this call is marked __poseidon_optimize

%struct = type { [4 x double] }

define double @scale(double %x, i32 signext %n) {
  %y = sitofp i32 %n to double
  %z = fmul double %x, %y
  ret double %z
}

declare float @scale_float(float, i16 signext)
declare void @scale_struct(ptr sret(%struct), ptr byval(%struct), double)

; CHECK-LABEL: define double @call(
; CHECK-NEXT:    [[Y:%.+]] = call double @scale(double %x, i32 signext %n)
; CHECK-NEXT:    ret double [[Y]]
define double @call(double %x, i32 %n) {
  %y = call double (ptr, ...) @__poseidon_optimize(ptr @scale, double %x, i32 %n)
  ret double %y
}

; C passes a float to `...` as a double and a short as an int.
; CHECK-LABEL: define float @call_promoted(
; CHECK-NEXT:    [[X:%.+]] = fptrunc double %x to float
; CHECK-NEXT:    [[N:%.+]] = trunc i32 %n to i16
; CHECK-NEXT:    [[Y:%.+]] = call float @scale_float(float [[X]], i16 signext [[N]])
; CHECK-NEXT:    ret float [[Y]]
define float @call_promoted(double %x, i32 %n) {
  %y = call float (ptr, ...) @__poseidon_optimize_float(ptr @scale_float, double %x, i32 %n)
  ret float %y
}

; A template instantiation, where the call may throw.
; CHECK-LABEL: define void @invoke(
; CHECK-NEXT:    {{.+}} = invoke double @scale(double %x, i32 signext %n)
; CHECK-NEXT:            to label %done unwind label %failed
define void @invoke(double %x, i32 %n) personality ptr @__gxx_personality_v0 {
  invoke void @_Z19__poseidon_optimizeIJdiEEvPFdDpT_ES0_(ptr @scale, double %x, i32 %n)
          to label %done unwind label %failed

done:
  ret void

failed:
  %e = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %e
}

; The memory for the returned struct comes before the function.
; CHECK-LABEL: define void @call_struct(
; CHECK-NEXT:    call void @scale_struct(ptr sret(%struct) %r, ptr byval(%struct) %s, double %x)
define void @call_struct(ptr %r, ptr %s, double %x) {
  call void (ptr, ptr, ...) @__poseidon_optimize_struct(ptr sret(%struct) %r, ptr @scale_struct, ptr byval(%struct) %s, double %x)
  ret void
}

declare double @__poseidon_optimize(ptr, ...)
declare float @__poseidon_optimize_float(ptr, ...)
declare void @_Z19__poseidon_optimizeIJdiEEvPFdDpT_ES0_(ptr, double, i32)
declare void @__poseidon_optimize_struct(ptr sret(%struct), ptr, ...)
declare i32 @__gxx_personality_v0(...)
