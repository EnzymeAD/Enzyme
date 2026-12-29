! A directive on a local variable or a dummy argument has nothing to register:
! Enzyme's registrations name procedures and globals.
!
! REQUIRES: flang_directives
! RUN: rm -rf %t && mkdir -p %t
! RUN: not %fc -fc1 %flangFc1Directives -emit-fir -module-dir %t %s -o /dev/null 2>&1 | FileCheck %s

module local_directives
  implicit none
  private
  public :: f
contains
  real function f(x)
    real, intent(in) :: x
    real :: t
    ! CHECK: error: {{.*}}enzyme inactive applies to procedures, module variables and COMMON blocks
    !$enzyme inactive(t)
    t = x
    f = t
  end function f
end module local_directives
