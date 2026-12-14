! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: %fc -flto -O0 -c %loadFortran %s -o /dev/stdout | %opt %loadEnzyme %enzyme -o %t.ll && %fc -flto -O0 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}

! Reverse mode through a _FortranAAssign that (re)allocates its left-hand
! side. Newer flang reallocates inline, so the runtime is called directly.

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use, intrinsic :: iso_c_binding, only: c_double, c_int, c_ptr, c_null_ptr
  use enzyme, only: enzyme_const, enzyme_dup, enzyme_autodiff
  implicit none
  interface
    subroutine rtassign(to, from, file, line) bind(C, name="_FortranAAssign")
      import :: c_double, c_int, c_ptr
      implicit none
      real(c_double), allocatable, intent(inout) :: to(:)
      real(c_double), pointer, intent(in) :: from(:)
      type(c_ptr), value :: file
      integer(c_int), value :: line
    end subroutine rtassign
  end interface
  integer :: n
  real(real64) :: x(4), dx(4), y, dy

  n = 4
  x(1) = 1
  x(2) = 2
  x(3) = 3
  x(4) = 4
  dx(1) = 0
  dx(2) = 0
  dx(3) = 0
  dx(4) = 0
  dy = 1
  call enzyme_autodiff(realloc, enzyme_const, n, enzyme_dup, x, dx, &
                       enzyme_dup, y, dy)
  print *, int(y)
  print *, int(dx(1)), int(dx(2)), int(dx(3)), int(dx(4))

contains

  ! y = x1 x2 + sum_k k x_k + 100 x4
  subroutine realloc(n, x, y)
    integer, intent(in) :: n
    real(real64), intent(in), target :: x(n)
    real(real64), intent(out) :: y
    real(real64), allocatable :: t(:)
    real(real64), pointer :: p(:)
    integer :: k
    ! allocates t
    p => x(1:2)
    call rtassign(t, p, c_null_ptr, 0)
    y = t(1) * t(2)
    do k = 1, n
      ! reallocates t with another shape
      p => x(1:k)
      call rtassign(t, p, c_null_ptr, 0)
      y = y + t(k) * k
    end do
    ! same shape: no reallocation
    p => x(n:1:-1)
    call rtassign(t, p, c_null_ptr, 0)
    y = y + t(1) * 100
  end subroutine realloc

end program main

! CHECK: 432
! CHECK-NEXT: 3 3 3 104
