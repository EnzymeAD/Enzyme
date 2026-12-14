; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -enzyme-preopt=false -enzyme-global-activity -S | FileCheck %s; fi

; The C registrations declare @nf_sync_ as void(void), while the Fortran caller
; passes an integer by reference and uses the result. Once the IR linker has
; merged the two (LTO, ThinLTO import), the call's function type is not
; @nf_sync_'s. The registered inactive, nofree and no-escaping-allocation
; routine is replayed as is, instead of being differentiated as a subcall.

@fid = global i32 3

declare void @nf_sync_()

@__enzyme_inactivefn_nf_sync_ = global ptr @nf_sync_
@__enzyme_nofree_nf_sync_ = global ptr @nf_sync_
@__enzyme_no_escaping_allocation_nf_sync_ = global ptr @nf_sync_

define void @square(ptr %x) {
entry:
  %v = load double, ptr %x
  %m = fmul double %v, %v
  store double %m, ptr %x
  %r = call i32 @nf_sync_(ptr @fid)
  ret void
}

define void @dsquare(ptr %x, ptr %dx) {
entry:
  call void (...) @__enzyme_autodiff(ptr @square, ptr %x, ptr %dx)
  ret void
}

declare void @__enzyme_autodiff(...)

; CHECK: define internal void @diffesquare(ptr {{.*}}%x, ptr {{.*}}%"x'")
; CHECK-NOT: augmented
; CHECK: %r = call i32 @nf_sync_(ptr {{.*}}@fid)
; CHECK: invertentry:
; CHECK: ret void
