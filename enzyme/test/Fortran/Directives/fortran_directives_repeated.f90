! A directive repeated on one subject merges into one attribute: a repeated
! inactive stays a unit attribute, and the arguments of two custom_rule
! directives combine, so that both registrations are made. Two values for
! the same argument are an error.
!
! REQUIRES: flang_directives
! RUN: rm -rf %t && mkdir -p %t
! RUN: %fc -fc1 %flangFc1Directives -cpp -emit-fir -module-dir %t %s -o - | FileCheck %s
! RUN: not %fc -fc1 %flangFc1Directives -cpp -DCONFLICT -emit-fir -module-dir %t %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONFLICT

module repeated
  implicit none
  public
  !$enzyme custom_rule(f, forward=f_fwd)
  !$enzyme custom_rule(f, augmented=f_aug, reverse=f_rev)
#ifdef CONFLICT
  !$enzyme custom_rule(f, forward=f_aug)
#endif
contains
  subroutine f(x, y)
    real, intent(in) :: x
    real, intent(out) :: y
    y = 2.0 * x
  end subroutine f
  subroutine f_fwd(x, dx, y, dy)
    real, intent(in) :: x, dx
    real, intent(out) :: y, dy
    y = 2.0 * x
    dy = 2.0 * dx
  end subroutine f_fwd
  subroutine f_aug(x, dx, y, dy)
    real, intent(in) :: x, dx
    real, intent(out) :: y
    real, intent(inout) :: dy
    call f(x, y)
  end subroutine f_aug
  subroutine f_rev(x, dx, y, dy)
    real, intent(in) :: x, y
    real, intent(inout) :: dx, dy
    dx = dx + 2.0 * dy
    dy = 0.0
  end subroutine f_rev
  real function timer()
    !$enzyme inactive
    !$enzyme inactive
    timer = 0.0
  end function timer
end module repeated

! CHECK-DAG: func.func @_QMrepeatedPf({{.*}}enzyme.custom_rule = {augmented = @_QMrepeatedPf_aug, forward = @_QMrepeatedPf_fwd, reverse = @_QMrepeatedPf_rev}
! CHECK-DAG: fir.global weak @__enzyme_register_derivative._QMrepeatedPf
! CHECK-DAG: fir.global weak @__enzyme_register_gradient._QMrepeatedPf
! CHECK-DAG: func.func @_QMrepeatedPtimer(){{.*}}enzyme.inactive{{[,}]}}
! CHECK-DAG: fir.global weak @__enzyme_inactivefn._QMrepeatedPtimer

! CONFLICT: error: {{.*}}conflicting enzyme custom_rule directives
