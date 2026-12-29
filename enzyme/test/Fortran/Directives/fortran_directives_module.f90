! !$enzyme custom_rule across translation units. Module files do not carry
! the directive, so the unit that only USEs the module does not register the
! rule: it reaches the derivative through the link. Linked with full LTO,
! the registration of the unit with the directive (by then the
! !enzyme_augment and !enzyme_gradient of double_value, which keep the
! PRIVATE rule procedures) is there when Enzyme runs. Under ThinLTO the
! object file with the directive exports that rule to the unit that
! differentiates the call, which only declares double_value. double_value is
! 2x but differentiates like log1p: 1/(1+x) = 0.3333 at x = 2.
!
! REQUIRES: flang_directives, flangenzyme_lld
! RUN: rm -rf %t && mkdir -p %t
! RUN: %fc -cpp -DRULES -flto -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/rules.o
! RUN: %fc -cpp -flto -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/main.o
! RUN: llvm-dis %t/rules.o -o - | FileCheck %s --check-prefix=REG
! RUN: llvm-dis %t/main.o -o - | FileCheck %s --check-prefix=NOREG
! RUN: %fc -flto -O2 %flangEnzymeConfig %t/main.o %t/rules.o -o %t/full && %t/full | FileCheck %s
! RUN: %fc -cpp -DRULES -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/rules-thin.o
! RUN: %fc -cpp -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/main-thin.o
! RUN: %fc -flto=thin -O2 %flangEnzymeConfig %t/main-thin.o %t/rules-thin.o -o %t/thin && %t/thin | FileCheck %s

! REG: define {{.*}}@_QMprivate_rulesPdouble_value({{.*}}!enzyme_augment ![[#]] !enzyme_gradient
! NOREG-NOT: !enzyme_gradient
! NOREG-NOT: __enzyme_register_gradient

#ifdef RULES
module private_rules
  implicit none
  private
  public :: double_value
  !$enzyme custom_rule(double_value, augmented=augment_double_value, reverse=reverse_double_value)
contains
  subroutine double_value(x, y)
    real, intent(in) :: x
    real, intent(out) :: y
    y = 2.0 * x
  end subroutine double_value
  subroutine augment_double_value(x, dx, y, dy)
    real, intent(in) :: x, dx
    real, intent(out) :: y
    real, intent(inout) :: dy
    call double_value(x, y)
  end subroutine augment_double_value
  subroutine reverse_double_value(x, dx, y, dy)
    real, intent(in) :: x, y
    real, intent(inout) :: dx, dy
    dx = dx + dy / (1.0 + x)
    dy = 0.0
  end subroutine reverse_double_value
end module private_rules
#else
module user
  use private_rules, only: double_value
  implicit none
  public
contains
  real function wrapper(x)
    real, intent(in) :: x
    call double_value(x, wrapper)
  end function wrapper
end module user

program main
  use enzyme, only: enzyme_autodiff
  use user, only: wrapper
  implicit none
  real :: x, dx
  x = 2.0
  dx = 0.0
  call enzyme_autodiff(wrapper, x, dx)
  print "(F6.4)", dx
end program main
#endif

! CHECK: 0.3333
