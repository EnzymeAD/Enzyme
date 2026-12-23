! REQUIRES: fortran
! RUN: %fc -flto -O1 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -S -o %t.ll && %fc -flto -O1 %t.ll -o %t1 && %t1 | FileCheck %s
! The config-file LTO route needs ld.lld beside the compiler or on PATH
! (-fuse-ld=lld in FlangEnzyme-XX.cfg is rejected without it).
! RUN: %if flangenzyme_lld %{ %fc -flto -O1 -c %loadFortran %s -o %t.o && %fc -flto -O1 %flangEnzymeConfig %t.o -o %t2 && %t2 | FileCheck %s %}

module polymorphicArgument
  use, intrinsic :: iso_c_binding, only: c_int
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  public

  type :: activation_t
    integer :: selection = 1
  end type activation_t

contains

  real function evaluate(self, x)
    class(activation_t), intent(in) :: self
    real, intent(in) :: x

    select case (self%selection)
    case (1)
      evaluate = 1/(1 + exp(-x))
    case default
      evaluate = x
    end select
  end function evaluate

  real function differentiate(self, x)
    class(activation_t), intent(in) :: self
    real, intent(in) :: x
    real :: dx

    dx = 0
    call enzyme_autodiff(evaluate, enzyme_const, self, enzyme_dup, x, dx)
    differentiate = dx
  end function differentiate

end module polymorphicArgument

program main
  use polymorphicArgument, only: activation_t, differentiate
  implicit none

  type(activation_t) :: activation
  real :: x

  ! Test selection = 1 branch
  x = 0.5
  print *, differentiate(activation, x)

  ! Test other branch
  activation%selection = 0
  print *, differentiate(activation, x)
end program main

! CHECK: {{0?}}.23500372
! CHECK-NEXT: {{1\.0?}}
