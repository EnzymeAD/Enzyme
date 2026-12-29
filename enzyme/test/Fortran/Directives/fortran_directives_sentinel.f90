! The !$enzyme sentinel: the module below lowers to its FIR and
! registrations. A directive continues on a line that starts with !$enzyme&.
! Compilers without the plugin read !$enzyme lines as comments. !$ followed by a blank remains OpenMP conditional
! compilation. !DIR$ ENZYME is not a directive of the plugin: flang ignores it
! with a warning, as any !DIR$ directive it does not know.
!
! REQUIRES: flang_directives
! RUN: rm -rf %t && mkdir -p %t/plugin %t/omp
! RUN: %fc -fc1 %flangFc1Directives -cpp -emit-fir -module-dir %t/plugin %s -o %t/plugin.fir
! RUN: FileCheck %s < %t/plugin.fir
!
! With -fopenmp, !$enzyme is still the directive, and !$ x = ... is code.
! RUN: %fc -fc1 %flangFc1Directives -cpp -fopenmp -emit-fir -module-dir %t/omp %s -o %t/omp.fir
! RUN: FileCheck %s < %t/omp.fir
! RUN: FileCheck %s --check-prefix=OMP < %t/omp.fir
! RUN: FileCheck %s --check-prefix=NOOMP < %t/plugin.fir
!
! Without the plugin, !$enzyme is a comment.
! RUN: %fc -fc1 -cpp -fsyntax-only -module-dir %t %s 2>&1 | FileCheck %s --check-prefix=NOPLUGIN --allow-empty
!
! With the plugin, !DIR$ ENZYME is not known.
! RUN: %fc -fc1 %flangFc1Directives -cpp -DDIR -emit-fir -module-dir %t %s -o %t/dir.fir 2>&1 | FileCheck %s --check-prefix=DIR
! RUN: FileCheck %s --check-prefix=DIR-FIR < %t/dir.fir
! RUN: FileCheck %s --check-prefix=DIR-NOREG < %t/dir.fir

module sentinel_rules
  implicit none
  public
  real :: a
  ! allow(common-block)
  common /blk/ a
  real :: c
  ! allow(common-block)
  common /consts/ c
  !$enzyme custom_rule(f, augmented=f_aug, reverse=f_rev)
  !$ENZYME inactive(/blk/, &
  !$enzyme&  /consts/)
contains
  subroutine f(x, y)
    real, intent(in) :: x
    real, intent(out) :: y
    y = 2.0 * x * c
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
    dx = dx + 2.0 * c * dy
    dy = 0.0
  end subroutine f_rev
  real function timer()
    !$enzyme inactive
    timer = 0.0
  end function timer
  subroutine scale(x)
    real, intent(inout) :: x
!$ x = 3.0 * x
    x = a * x
  end subroutine scale
end module sentinel_rules

#ifdef DIR
real function not_a_directive()
  implicit none
  !DIR$ ENZYME inactive
  not_a_directive = 0.0
end function not_a_directive
#endif

! CHECK-DAG: func.func @_QMsentinel_rulesPf({{.*}}enzyme.custom_rule = {augmented = @_QMsentinel_rulesPf_aug, reverse = @_QMsentinel_rulesPf_rev}
! CHECK-DAG: fir.global weak @__enzyme_register_gradient._QMsentinel_rulesPf
! CHECK-DAG: fir.global common @blk_({{.*}}enzyme.inactive
! CHECK-DAG: fir.global weak @__enzyme_inactive_global.blk_
! CHECK-DAG: fir.global common @consts_({{.*}}enzyme.inactive
! CHECK-DAG: fir.global weak @__enzyme_inactive_global.consts_
! CHECK-DAG: func.func @_QMsentinel_rulesPtimer(){{.*}}enzyme.inactive
! CHECK-DAG: fir.global weak @__enzyme_inactivefn._QMsentinel_rulesPtimer

! OMP-LABEL: func.func @_QMsentinel_rulesPscale(
! OMP: arith.constant 3.000000e+00 : f32
! NOOMP-LABEL: func.func @_QMsentinel_rulesPscale(
! NOOMP-NOT: arith.constant 3.000000e+00 : f32
! NOOMP: return

! NOPLUGIN-NOT: {{warning|error}}

! DIR: warning: Unrecognized compiler directive was ignored
! DIR-FIR: func.func @_QPnot_a_directive() -> f32 {
! DIR-NOREG-NOT: __enzyme_inactivefn._QPnot_a_directive
