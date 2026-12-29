! !$enzyme directives, defined by the FlangEnzymeMLIR plugin through
! flang's plugin directives: flang resolves their names to symbols (here
! procedures defined later under CONTAINS), lowers each onto its subject,
! where the plugin attaches it as an `enzyme.<keyword>` attribute.
!
! REQUIRES: flang_directives
! RUN: rm -rf %t && mkdir -p %t
! RUN: %fc -fc1 %flangFc1Directives -emit-fir -module-dir %t %s -o %t/rules.fir
! RUN: FileCheck %s < %t/rules.fir
! RUN: FileCheck %s --check-prefix=NOFREE < %t/rules.fir

module rules
  implicit none
  public
  !$enzyme custom_rule(f, augmented=f_aug, reverse=f_rev)
contains
  subroutine f(x, y)
    real, intent(in) :: x
    real, intent(out) :: y
    y = 2.0 * x
  end subroutine f
  subroutine f_aug(x, dx, y, dy)
    real, intent(in) :: x, dx
    real, intent(out) :: y
    real, intent(inout) :: dy
    call f(x, y)
  end subroutine f_aug
  subroutine f_rev(x, dx, y, dy)
    real, intent(in) :: x, y
    real, intent(inout) :: dx, dy
    dx = dx + dy
    dy = 0.0
  end subroutine f_rev
  real function timer()
    !$enzyme inactive
    !$enzyme no_escaping_allocation
    timer = 0.0
  end function timer
  real function clock()
    !$enzyme inactive
    !$enzyme nofree
    clock = 0.0
  end function clock
end module rules

! The plugin's pass turns them into the markers Enzyme reads.
! CHECK-DAG: func.func @_QMrulesPf({{.*}}enzyme.custom_rule = {augmented = @_QMrulesPf_aug, reverse = @_QMrulesPf_rev}
! CHECK-DAG: fir.global weak @__enzyme_register_gradient._QMrulesPf : tuple<!fir.boxproc<() -> ()>, !fir.boxproc<() -> ()>, !fir.boxproc<() -> ()>>
! CHECK-DAG: func.func @_QMrulesPtimer(){{.*}}enzyme.inactive, enzyme.no_escaping_allocation{{.*}}llvm.passthrough = ["enzyme_inactive", "noinline"]
! CHECK-DAG: fir.global weak @__enzyme_inactivefn._QMrulesPtimer
! CHECK-DAG: fir.global weak @__enzyme_nofree._QMrulesPclock
! CHECK-DAG: fir.global weak @__enzyme_no_escaping_allocation._QMrulesPtimer
! An inactive procedure may still free memory: only the directive says that it
! does not.
! NOFREE-NOT: __enzyme_nofree._QMrulesPtimer
