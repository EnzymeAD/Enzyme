! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: %fc -flto -O0 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O0 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}

! Forward over reverse mode through the flang runtime's array assignment and
! SUM: the reverse pass calls the flang runtime, which the forward mode
! differentiates in turn.

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff, enzyme_fwddiff
  implicit none
  integer :: n
  real(real64) :: x(4), v(4), g(4), hv(4)

  n = 4
  x = [1, 2, 3, 4]
  v = [1, 1, 1, 1]
  hv = 0
  call enzyme_fwddiff(gradient, enzyme_const, n, enzyme_dup, x, v, &
                      enzyme_dup, g, hv)
  print *, int(g)
  print *, int(hv)

contains

  ! f = x(1)**3 + (x(2) + 1) * x(3)**3
  subroutine f(n, x, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: y
    real(real64), allocatable :: t(:)
    real(real64) :: u(2)
    t = x(1:n:2) * x(1:n:2) * x(1:n:2)
    u = t
    u(2:1:-1) = u * x(2)
    y = sum(u, mask=u > 2) + sum(t)
  end subroutine f

  subroutine gradient(n, x, g)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: g(n)
    real(real64) :: y, dy
    g = 0
    dy = 1
    call enzyme_autodiff(f, enzyme_const, n, enzyme_dup, x, g, &
                         enzyme_dup, y, dy)
  end subroutine gradient

end program main

! CHECK: 3 27 81 0
! CHECK-NEXT: 6 27 81 0
