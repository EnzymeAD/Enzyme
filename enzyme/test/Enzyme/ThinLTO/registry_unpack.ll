; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-postlink" -S | FileCheck %s; fi

; The registry and carriers other modules packed, as the thin link imports
; them: the registry of the prevailing object file with the carriers it calls,
; and carriers of the symbols this module knows of. Unpacking recreates the
; registrations, which PreserveNVVM then lowers. Those of symbols this module
; only declares stay for the module that defines them.

@arr = external global [100 x double], align 8

declare void @g(ptr, ptr)
declare ptr @aug_g(ptr, ptr, ptr, ptr)
; The bodies of a rule and its callee that a carrier made this module import.
; Enzyme needs them to know what the rule writes.
define available_externally void @rev_g(ptr %a, ptr %b, ptr %c, ptr %d, ptr %e) {
  call void @rev_helper(ptr %a)
  ret void
}
define available_externally void @rev_helper(ptr %a) {
  store double 0.0, ptr %a
  ret void
}
declare void @h(ptr)
declare void @__enzyme_thinlto_global.__enzyme_register_gradient_g(...)
declare void @__enzyme_thinlto_global.__enzyme_inactivefn_h(...)
declare void @__enzyme_thinlto_global.__enzyme_nofree_h(...)
declare void @__enzyme_thinlto_global.__enzyme_inactive_global_arr(...)
; A carrier the thin link did not import.
declare void @__enzyme_thinlto_registry.__enzyme_function_like.k()

define available_externally void @__enzyme_thinlto_registry() {
  call void @__enzyme_thinlto_registry.__enzyme_register_gradient.g()
  call void @__enzyme_thinlto_registry.__enzyme_function_like.k()
  ; The pre-link inlined this carrier.
  call void (...) @__enzyme_thinlto_global.__enzyme_inactivefn_h(ptr @h)
  ret void
}
define available_externally void @__enzyme_thinlto_registry.__enzyme_register_gradient.g() {
  call void (...) @__enzyme_thinlto_global.__enzyme_register_gradient_g([3 x ptr] [ptr @g, ptr @aug_g, ptr @rev_g])
  ret void
}
define available_externally void @__enzyme_thinlto_registry.__enzyme_nofree.h() {
  call void (...) @__enzyme_thinlto_global.__enzyme_nofree_h(ptr @h)
  ret void
}
define available_externally void @__enzyme_thinlto_registry.__enzyme_inactive_global.arr() {
  call void (...) @__enzyme_thinlto_global.__enzyme_inactive_global_arr(ptr @arr)
  ret void
}

; CHECK: @arr = external global [100 x double], align 8, !enzyme_inactive !0
; CHECK: @__enzyme_inactivefn_h = internal global ptr @h
; CHECK: @__enzyme_register_gradient_g = internal global [3 x ptr] [ptr @g, ptr @aug_g, ptr @rev_g]
; CHECK: @__enzyme_nofree_h = internal global ptr @h
; CHECK-NOT: __enzyme_thinlto_

; CHECK: declare !enzyme_augment ![[AUG:[0-9]+]] !enzyme_gradient ![[REV:[0-9]+]] void @g(ptr, ptr)
; PreserveNVVM keeps the rule; its callee gets a local copy.
; CHECK: define void @rev_g(ptr %a, ptr %b, ptr %c, ptr %d, ptr %e) #[[PREV:[0-9]+]] {
; CHECK-NEXT:   call void @rev_helper.enzyme.thinlto(ptr %a)
; CHECK: define internal void @rev_helper.enzyme.thinlto(ptr %a)
; CHECK: declare void @h(ptr) #[[H:[0-9]+]]
; CHECK-NOT: __enzyme_thinlto_

; CHECK: attributes #[[PREV]] = { "prev_fixup" "prev_linkage"="1" }
; CHECK: attributes #[[H]] = { nofree {{.*}}"enzyme_inactive"
; CHECK: ![[AUG]] = !{ptr @aug_g}
; CHECK: ![[REV]] = !{ptr @rev_g}
