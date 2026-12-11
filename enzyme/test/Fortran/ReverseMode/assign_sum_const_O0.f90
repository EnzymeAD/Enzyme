! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: %fc -flto -O0 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O0 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}

! Reverse mode through array assignment from, and SUM of, an inactive
! array: the array must be left unchanged.

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  integer :: n
  real(real64) :: x(3), dx(3), p(3), y, dy

  n = 3
  x = [1, 2, 3]
  p = [4, 5, 6]

  dx = 0
  dy = 1
  call enzyme_autodiff(assign, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_const, p, enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dx(1)), int(dx(2)), int(dx(3))
  print *, int(p(1)), int(p(2)), int(p(3))

  dx = 0
  dy = 1
  call enzyme_autodiff(total, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_const, p, enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dx(1)), int(dx(2)), int(dx(3))
  print *, int(p(1)), int(p(2)), int(p(3))

contains

  ! y = sum(2 p x)
  subroutine assign(n, x, p, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n), p(n)
    real(real64), intent(out) :: y
    real(real64) :: t(n), u(n)
    integer :: i
    t = p
    t(n:1:-1) = 2 * t(n:1:-1)
    u = x
    u = u * t
    y = 0
    do i = 1, n
      y = y + u(i)
    end do
  end subroutine assign

  ! y = 2 sum(p) x1
  subroutine total(n, x, p, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n), p(n)
    real(real64), intent(out) :: y
    y = sum(p) * x(1) * 2
  end subroutine total

end program main

! CHECK: 64
! CHECK-NEXT: 8 10 12
! CHECK-NEXT: 4 5 6
! CHECK-NEXT: 30
! CHECK-NEXT: 30 0 0
! CHECK-NEXT: 4 5 6
