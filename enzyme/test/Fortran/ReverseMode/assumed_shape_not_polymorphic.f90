! REQUIRES: fortran
! RUN: %fc -flto -O1 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -S -o %t.ll && %fc -flto -O1 %t.ll -o %t1 && %t1 | FileCheck %s
! The config-file LTO route needs ld.lld beside the compiler or on PATH
! (-fuse-ld=lld in FlangEnzyme-XX.cfg is rejected without it).
! RUN: %if flangenzyme_lld %{ %fc -flto -O1 -c %loadFortran %s -o %t.o && %fc -flto -O1 %flangEnzymeConfig %t.o -o %t2 && %t2 | FileCheck %s %}

! An assumed-shape array descriptor has the same base-address member as a
! scalar polymorphic descriptor. Here only the first element is read, so the
! callee may only load the base address from the descriptor. It must not be
! mistaken for a polymorphic argument.

module assumedShapeNotPolymorphic
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  public

contains

  real function evaluate(a, x)
    real, intent(in) :: a(:)
    real, intent(in) :: x

    evaluate = a(1) * x * x
  end function evaluate

  real function differentiate(a, x)
    real, intent(in) :: a(:)
    real, intent(in) :: x
    real :: dx

    dx = 0
    call enzyme_autodiff(evaluate, enzyme_const, a, enzyme_dup, x, dx)
    differentiate = dx
  end function differentiate

end module assumedShapeNotPolymorphic

program main
  use assumedShapeNotPolymorphic, only: differentiate
  implicit none

  real :: a(3), x

  a = [3.0, 5.0, 7.0]
  x = 2.0
  print *, differentiate(a, x)
end program main

! CHECK: {{12\.0*}}
