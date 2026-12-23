! REQUIRES: fortran
! UNSUPPORTED: ifx
! RUN: rm -rf %t.mods && mkdir -p %t.mods
! RUN: %fc -flto -O0 -c %loadFortran -module-dir %t.mods %s -o %t.bc
! RUN: %opt %loadEnzyme -passes="preserve-nvvm,enzyme,preserve-nvvm-end" %t.bc -o %t.ll
! RUN: %fc -flto -O2 %t.ll -o %t1 && %t1 | FileCheck %s
! RUN: %if flangenzyme %{ %fc -O0 %loadFortran %loadFlangEnzyme -module-dir %t.mods %s -o %t2 && %t2 | FileCheck %s %}

! A routine with a custom rule, called with constant arguments (a CHARACTER
! literal and an inactive INTEGER) from a caller that Enzyme differentiates in
! split mode, because the caller's result is used afterwards. This is how
! MITgcm calls ACTIVE_READ_3D_RL, whose rule reads and writes files.
!
! Enzyme gives the rule a shadow for each of these arguments (it passes the
! primal) and records that activity for the augmented forward pass. The reverse
! pass of the caller must still call the rule with the activity of the call.
! Without that, Enzyme asserts argsInverted[i] == DIFFE_TYPE::DUP_NONEED.

module read_ctrl_rule
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  private
  public :: read_ctrl

  type :: gradient_registration
    procedure(read_ctrl), pointer, nopass :: primal => read_ctrl
    procedure(read_ctrl_fwd), pointer, nopass :: augmented => read_ctrl_fwd
    procedure(read_ctrl_rev), pointer, nopass :: reverse => read_ctrl_rev
  end type gradient_registration

  type(gradient_registration) :: f__enzyme_register_gradient_read_ctrl

contains

  ! Scale x by 2. The file name selects nothing here, but is used, as in
  ! MITgcm: an unused argument would be dead in the primal.
  subroutine read_ctrl(fname, x, n)
    character(len=*), intent(in) :: fname
    integer, intent(in) :: n
    real(real64), intent(inout) :: x(n)
    if (fname == "none") return
    x = 2.0_real64 * x
  end subroutine read_ctrl

  ! Every non-floating-point argument is followed by its shadow, which is the
  ! primal for an inactive one. flang appends the hidden lengths of fname and
  ! dfname at the end.
  subroutine read_ctrl_fwd(fname, dfname, x, dx, n, dn)
    character(len=*), intent(in) :: fname, dfname
    integer, intent(in) :: n, dn
    real(real64), intent(inout) :: x(n), dx(n)
    write(*, "(a,a,a,i0)") "augmented ", fname, " ", len(fname)
    call read_ctrl(fname, x, n)
  end subroutine read_ctrl_fwd

  subroutine read_ctrl_rev(fname, dfname, x, dx, n, dn)
    character(len=*), intent(in) :: fname, dfname
    integer, intent(in) :: n, dn
    real(real64), intent(inout) :: x(n), dx(n)
    write(*, "(a,a,a,i0)") "reverse ", fname, " ", len(fname)
    dx = 2.0_real64 * dx
  end subroutine read_ctrl_rev

end module read_ctrl_rule

module split_caller
  use, intrinsic :: iso_fortran_env, only: real64
  use read_ctrl_rule, only: read_ctrl
  implicit none
  private
  public :: cost_fn

contains

  subroutine caller(x, n)
    integer, intent(in) :: n
    real(real64), intent(inout) :: x(n)
    call read_ctrl("xx_theta", x, n)
  end subroutine caller

  ! The cost reads x after the call, so Enzyme differentiates caller in split
  ! mode (an augmented forward pass, then a reverse pass).
  subroutine cost_fn(cost, x, n)
    integer, intent(in) :: n
    real(real64), intent(out) :: cost
    real(real64), intent(inout) :: x(n)
    integer :: i
    !dir$ noinline
    call caller(x, n)
    cost = 0.0_real64
    do i = 1, n
      cost = cost + x(i) * x(i)
    end do
  end subroutine cost_fn

end module split_caller

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_autodiff, enzyme_const, enzyme_dup
  use split_caller, only: cost_fn
  implicit none
  integer, parameter :: n = 3
  real(real64) :: x(n), dx(n), cost, dcost
  integer :: i

  x = [(real(i, real64), i = 1, n)]
  dx = 0.0_real64
  cost = 0.0_real64
  dcost = 1.0_real64
  call enzyme_autodiff(cost_fn, enzyme_dup, cost, dcost, &
                       enzyme_dup, x, dx, enzyme_const, n)
  ! cost = sum((2 x)**2), so d cost / d x = 8 x.
  write(*, "(a,3f7.2)") "dx = ", dx
end program main

! CHECK: augmented xx_theta 8
! CHECK-NEXT: reverse xx_theta 8
! CHECK-NEXT: dx =    8.00  16.00  24.00
