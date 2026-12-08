; RUN: if [ %llvmver -ge 20 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-thinlto-pack" -S | FileCheck %s; fi
; Without the registration globals, an annotated declaration alone does not
; make a registry: the attribute already travels with every declaration.
; RUN: if [ %llvmver -ge 20 ]; then grep -v REGISTRATION %s | %opt %newLoadEnzyme -passes="enzyme-thinlto-pack" -S | FileCheck %s --check-prefix=ANNOT; fi

; Registrations of functions and globals this module only declares move into
; its registry. Those of definitions stay where they are.

@arr = external global [100 x double], align 16
@__enzyme_register_gradient_g = global [3 x ptr] [ptr @g, ptr @aug_g, ptr @rev_g] ; REGISTRATION
@__enzyme_inactivefn_h = global ptr @h ; REGISTRATION
@__enzyme_nofree_h = global ptr @h ; REGISTRATION
@__enzyme_no_escaping_allocation_h = global ptr @h ; REGISTRATION
@__enzyme_inactive_global_arr = global ptr @arr ; REGISTRATION
@__enzyme_register_gradient_local = global [3 x ptr] [ptr @local, ptr @aug_g, ptr @rev_g] ; REGISTRATION
@llvm.used = appending global [5 x ptr] [ptr @__enzyme_register_gradient_g, ptr @__enzyme_inactivefn_h, ptr @__enzyme_nofree_h, ptr @__enzyme_inactive_global_arr, ptr @__enzyme_register_gradient_local], section "llvm.metadata" ; REGISTRATION

declare void @g(ptr, ptr)
declare ptr @aug_g(ptr, ptr, ptr, ptr)
declare void @rev_g(ptr, ptr, ptr, ptr, ptr)
declare void @h(ptr)
declare void @annotated(ptr) #0

define void @local(ptr %x, ptr %y) {
  ret void
}

attributes #0 = { "enzyme_inactive" }

; CHECK: @arr = external global [100 x double]{{$}}
; CHECK-NOT: @__enzyme_register_gradient_g =
; CHECK-NOT: @__enzyme_inactivefn_h =
; CHECK: @__enzyme_register_gradient_local = global
; CHECK: @llvm.used = appending global [2 x ptr] [ptr @__enzyme_register_gradient_local, ptr @__enzyme_thinlto_registry]

; The registry calls the declared functions the registrations name, which
; never runs but makes a module importing the registry import their bodies.
; CHECK: define void @__enzyme_thinlto_registry() #[[REG:[0-9]+]] {
; CHECK-NEXT:   call void @g(ptr null, ptr null) #[[NOINL:[0-9]+]]
; CHECK-NEXT:   %{{.+}} = call ptr @aug_g(ptr null, ptr null, ptr null, ptr null) #[[NOINL]]
; CHECK-NEXT:   call void @rev_g(ptr null, ptr null, ptr null, ptr null, ptr null) #[[NOINL]]
; CHECK-NEXT:   call void @h(ptr null) #[[NOINL]]
; CHECK-NEXT:   call void (...) @__enzyme_thinlto_global.__enzyme_register_gradient_g([3 x ptr] [ptr @g, ptr @aug_g, ptr @rev_g])
; CHECK-NEXT:   call void (...) @__enzyme_thinlto_global.__enzyme_inactivefn_h(ptr @h)
; CHECK-NEXT:   call void (...) @__enzyme_thinlto_global.__enzyme_nofree_h(ptr @h)
; CHECK-NEXT:   call void (...) @__enzyme_thinlto_global.__enzyme_no_escaping_allocation_h(ptr @h)
; CHECK-NEXT:   call void (...) @__enzyme_thinlto_global.__enzyme_inactive_global_arr(ptr @arr)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
; CHECK: attributes #[[REG]] = { noinline optnone }
; CHECK: attributes #[[NOINL]] = { noinline }

; ANNOT-NOT: __enzyme_thinlto
; ANNOT: declare void @annotated(ptr) #0
; ANNOT-NOT: __enzyme_thinlto
