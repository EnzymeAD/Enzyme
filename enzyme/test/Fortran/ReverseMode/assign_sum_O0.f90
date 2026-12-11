! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: %fc -flto -O0 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O0 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}

! Reverse mode through the flang runtime's array assignment (_FortranAAssign,
! or _FortranAAssignSimple with newer flang) and SUM (_FortranASumReal4 and
! _FortranASumReal8), which flang calls at -O0.

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  integer :: n
  real :: x(4), dx(4), y, dy
  real(real64) :: xd(4), dxd(4), yd, dyd
  real(real64) :: xe(6), dxe(6)
  logical :: flag

  n = 4
  x = [1, 2, 3, 4]

  dx = 0
  dy = 1
  call enzyme_autodiff(realloc, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dx(1)), int(dx(2)), int(dx(3)), int(dx(4))

  dx = 0
  dy = 1
  call enzyme_autodiff(sections, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dx(1)), int(dx(2)), int(dx(3)), int(dx(4))

  xd = [1, 2, 3, 4]
  dxd = 0
  dyd = 1
  call enzyme_autodiff(sum8, enzyme_const, n, enzyme_dup, xd, dxd, &
                       enzyme_dup, yd, dyd)
  print *, int(yd)
  print *, int(dxd(1)), int(dxd(2)), int(dxd(3)), int(dxd(4))

  n = 6
  xe = [1, 2, 3, 4, 5, 6]
  dxe = 0
  dyd = 1
  call enzyme_autodiff(rank2, enzyme_const, n, enzyme_dup, xe, dxe, &
                       enzyme_dup, yd, dyd)
  print *, int(yd)
  print *, int(dxe)

  do n = 1, 2
    flag = n == 1
    dxd = 0
    dyd = 1
    call enzyme_autodiff(scalar_mask, enzyme_const, flag, enzyme_dup, xd, dxd, &
                         enzyme_dup, yd, dyd)
    print *, int(yd)
    print *, int(dxd)
  end do

contains

  subroutine realloc(n, x, y)
    integer, intent(in) :: n
    real, intent(in) :: x(n)
    real, intent(out) :: y
    real, allocatable :: t(:)
    integer :: k
    ! Allocates t from a strided section.
    t = 2 * x(1:n:2)
    y = sum(t, mask=t > 3)
    ! Reallocates t with another shape in the second iteration.
    do k = 1, 2
      t = x(1:k+1) * k
      y = y + sum(t)
    end do
  end subroutine realloc

  subroutine sections(n, x, y)
    integer, intent(in) :: n
    real, intent(in) :: x(n)
    real, intent(out) :: y
    real, allocatable :: t(:)
    ! Broadcast of a scalar.
    allocate(t(n))
    t = x(n)
    t(1:2) = t(1:2) + x(1:2) * x(1:2)
    ! Overlapping sections.
    t(1:3) = t(2:4)
    y = sum(t, mask=t > 4.5)
  end subroutine sections

  subroutine sum8(n, x, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: y
    real(real64), allocatable :: t(:)
    t = 3 * x(2:n)
    y = sum(t, mask=t > 7) + sum(x)
  end subroutine sum8

  subroutine rank2(n, x, y)
    integer, intent(in) :: n
    real(real64), intent(in) :: x(n)
    real(real64), intent(out) :: y
    real(real64) :: a(2, 3), b(2, 2)
    integer :: i, j
    do j = 1, 3
      do i = 1, 2
        a(i, j) = x(i + 2 * (j - 1))
      end do
    end do
    ! Strided and reversed sections of rank 2.
    b = a(:, 1:3:2)
    b(2:1:-1, :) = b * b
    ! Overlapping sections of rank 2.
    a(1:2, 2:3) = a(1:2, 1:2)
    y = sum(b) + sum(a(2:2, :), mask=a(2:2, :) > 3)
  end subroutine rank2

  subroutine scalar_mask(flag, x, y)
    logical, intent(in) :: flag
    real(real64), intent(in) :: x(4)
    real(real64), intent(out) :: y
    real(real64), allocatable :: t(:)
    t = 2 * x(4:1:-1)
    y = sum(t(1:4:2), mask=flag)
  end subroutine scalar_mask

end program main

! CHECK: 21
! CHECK-NEXT: 3 3 4 0
! CHECK-NEXT: 8
! CHECK-NEXT: 0 4 0 1
! CHECK-NEXT: 31
! CHECK-NEXT: 1 1 4 4
! CHECK-NEXT: 70
! CHECK-NEXT: 2 4 0 1 10 12
! CHECK-NEXT: 12
! CHECK-NEXT: 0 2 0 2
! CHECK-NEXT: 0
! CHECK-NEXT: 0 0 0 0
