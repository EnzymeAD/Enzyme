! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: %fc -flto -O0 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O0 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}

! Forward mode through array assignment from, and SUM of, an inactive
! array, whose tangent is zero, and through PACK with a VECTOR argument.

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_fwddiff
  implicit none
  integer :: n
  real(real64) :: x(4), dx(4), p(4), y, dy

  n = 4
  x = [1, 2, 3, 4]
  p = [4, 5, 6, 7]
  dx = [1, 1, 1, 1]

  dy = 0
  call enzyme_fwddiff(assign, enzyme_const, n, enzyme_dup, x, dx, &
                      enzyme_const, p, enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dy)

  dy = 0
  call enzyme_fwddiff(total, enzyme_const, n, enzyme_dup, x, dx, &
                      enzyme_const, p, enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dy)

  dy = 0
  call enzyme_fwddiff(packed, enzyme_const, n, enzyme_dup, x, dx, &
                      enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dy)

contains

  ! y = sum(2 p x^2)
  subroutine assign(n, x, p, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n), p(n)
    real(real64), intent(out) :: y
    real(real64) :: t(n), u(n)
    integer :: i
    t = p
    t(n:1:-1) = 2 * t(n:1:-1)
    u = x
    u = u * u * t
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

  ! r = [x3, x4, 10 x3, 10 x4], y = sum_i i r_i
  subroutine packed(n, x, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: y
    real(real64) :: w(n), r(n)
    integer :: i
    do i = 1, n
      w(i) = 10 * x(i)
    end do
    r = pack(x, x > 2.5d0, w)
    y = 0
    do i = 1, n
      y = y + i * r(i)
    end do
  end subroutine packed

end program main

! CHECK: 380
! CHECK-NEXT: 240
! CHECK-NEXT: 44
! CHECK-NEXT: 44
! CHECK-NEXT: 261
! CHECK-NEXT: 73
