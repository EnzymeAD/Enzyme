! REQUIRES: fortran
! RUN: %if flangenzyme %{ %fc -O1 %loadFortran %loadFlangEnzyme %s -o %t1 && %t1 | FileCheck %s %}
! RUN: %if flangenzyme %{ %fc -O2 %loadFortran %loadFlangEnzyme %s -o %t2 && %t2 | FileCheck %s %}
! RUN: %if flangenzyme %{ %fc -O3 %loadFortran %loadFlangEnzyme %s -o %t3 && %t3 | FileCheck %s %}

! interp fills a local level mask and branches on it per profile. Inlined
! into inloop, which is differentiated in split mode, the mask is
! rematerialized for the reverse pass, while the forward replay of the
! reverse pass still branches on it.

module profiles
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  private
  public :: np, nr, nvar, maskc, w, rc, rf, depth, cost
  integer, parameter :: nr = 6, np = 4, nprof = 5, nvar = 2
  real(real64) :: maskc(np, nr, nvar), w(np)
  real(real64) :: rc(nr), rf(nr + 1), depth(nprof)

contains

  subroutine interp(out, pmask, field, v)
    real(real64), intent(out) :: out(nprof), pmask(nprof)
    real(real64), intent(in) :: field(np, nr, nvar)
    integer, intent(in) :: v
    real(real64) :: traj(nr), mask(nr), ponds(np), psum, c
    integer :: k, q, kp, kcur

    do k = 1, nr
      psum = 0
      do q = 1, np
        ponds(q) = maskc(q, k, v) * w(q)
        psum = psum + ponds(q)
      end do
      if (psum > 0) then
        traj(k) = 0
        mask(k) = 1
        psum = 1 / psum
        do q = 1, np
          traj(k) = traj(k) + field(q, k, v) * ponds(q) * psum
        end do
      else
        traj(k) = 0
        mask(k) = 0
      end if
    end do

    do kp = 1, nprof
      out(kp) = 0
      pmask(kp) = 0
    end do
    do kp = 1, nprof
      if (depth(kp) < -rc(1)) then
        out(kp) = traj(1)
        pmask(kp) = mask(1)
      else if (depth(kp) >= -rc(nr)) then
        out(kp) = traj(nr)
        pmask(kp) = mask(nr)
      else
        kcur = 0
        do k = 1, nr - 1
          if (depth(kp) >= -rc(k) .and. depth(kp) < -rc(k + 1)) kcur = k
        end do
        if (mask(kcur + 1) == 1) then
          c = (depth(kp) + rc(kcur)) / (-rc(kcur + 1) + rc(kcur))
          out(kp) = (1 - c) * traj(kcur) + c * traj(kcur + 1)
          pmask(kp) = 1
        else if (depth(kp) < -rf(kcur + 1)) then
          out(kp) = traj(kcur)
          pmask(kp) = mask(kcur)
        end if
      end if
    end do
  end subroutine interp

  subroutine inloop(field, prof_out, prof_mask)
    real(real64), intent(in) :: field(np, nr, nvar)
    real(real64), intent(out) :: prof_out(nprof, nvar), prof_mask(nprof, nvar)
    real(real64) :: out(nprof), pmask(nprof)
    integer :: v

    do v = 1, nvar
      !dir$ forceinline
      call interp(out, pmask, field, v)
      prof_out(:, v) = out
      prof_mask(:, v) = pmask
    end do
  end subroutine inloop

  real(real64) function cost(x)
    real(real64), intent(in) :: x(np, nr, nvar)
    real(real64) :: field(np, nr, nvar)
    real(real64) :: prof_out(nprof, nvar), prof_mask(nprof, nvar)

    field = x * x
    !dir$ noinline
    call inloop(field, prof_out, prof_mask)
    cost = sum(prof_mask * prof_out**2)
  end function cost

end module profiles

program main
  use, intrinsic :: iso_fortran_env, only: real64
  use enzyme, only: enzyme_autodiff
  use profiles, only: np, nr, nvar, maskc, w, rc, rf, depth, cost
  implicit none
  real(real64), parameter :: h = 1.0e-6_real64
  real(real64) :: x(np, nr, nvar), dx(np, nr, nvar), xp(np, nr, nvar)
  real(real64) :: fd, err
  integer :: k, q, v

  w = [0.1_real64, 0.2_real64, 0.3_real64, 0.4_real64]
  do k = 1, nr
    rc(k) = 0.5_real64 - k
    rf(k) = 1.0_real64 - k
    ! The first variable has fewer wet levels than the second.
    maskc(:, k, 1) = merge(1.0_real64, 0.0_real64, k < 4)
    maskc(:, k, 2) = merge(1.0_real64, 0.0_real64, k < nr)
  end do
  rf(nr + 1) = -nr
  depth = [0.2_real64, 1.3_real64, 2.6_real64, 3.9_real64, 4.7_real64]
  do v = 1, nvar
    do k = 1, nr
      do q = 1, np
        x(q, k, v) = 1 + 0.01_real64 * (q + 10 * k + 100 * v)
      end do
    end do
  end do

  dx = 0
  call enzyme_autodiff(cost, x, dx)

  err = 0
  do v = 1, nvar
    do k = 1, nr
      do q = 1, np
        xp = x
        xp(q, k, v) = x(q, k, v) + h
        fd = cost(xp)
        xp(q, k, v) = x(q, k, v) - h
        fd = (fd - cost(xp)) / (2 * h)
        err = max(err, abs(fd - dx(q, k, v)))
      end do
    end do
  end do
  if (err < 1.0e-6_real64) then
    print "(a)", "gradient matches finite differences"
  else
    print "(a,es10.3)", "gradient differs from finite differences by ", err
  end if
end program main

! CHECK: gradient matches finite differences
