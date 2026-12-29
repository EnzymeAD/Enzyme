! Two units that have the same !$enzyme directive on a procedure they only
! declare (module files do not carry it, so the second one repeats it) both
! register it. Under ThinLTO they share the carrier of the registration, and
! the link keeps one registry: no duplicate symbol, and the unit that
! differentiates sees scale as inactive.
! d/dx (x * scale(x)) with scale(x) = x taken as constant is scale(3) = 3.
!
! REQUIRES: flang_directives, flangenzyme_lld
! RUN: rm -rf %t && mkdir -p %t
! RUN: %fc -cpp -DUSE_A -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/a.o
! RUN: %fc -cpp -DUSE_B -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/b.o
! RUN: %fc -cpp -DDEFINE_SCALE -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/scale.o
! RUN: %fc -cpp -DDEFINE -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/def.o
! RUN: %fc -cpp -flto=thin -O2 -c %flangEnzymeConfig %loadFortran -module-dir %t %s -o %t/main.o
! RUN: llvm-nm %t/a.o | FileCheck %s --check-prefix=SYMBOLS
! RUN: llvm-nm %t/b.o | FileCheck %s --check-prefix=SYMBOLS
! RUN: %fc -flto=thin -O2 %flangEnzymeConfig %t/main.o %t/def.o %t/scale.o %t/a.o %t/b.o -o %t/run && %t/run | FileCheck %s

! SYMBOLS-DAG: W __enzyme_thinlto_registry
! SYMBOLS-DAG: W __enzyme_thinlto_registry.__enzyme_inactivefn.scale_
! CHECK: 3.0000

#if defined(USE_A)
module scale_interface
  implicit none
  public
  interface
    real function scale(x)
      implicit none
      real, intent(in) :: x
    end function scale
  end interface
  !$enzyme inactive(scale)
end module scale_interface

real function use_a(x)
  use scale_interface, only: scale
  implicit none
  real, intent(in) :: x
  use_a = scale(x)
end function use_a
#elif defined(USE_B)
real function use_b(x)
  use scale_interface, only: scale
  implicit none
  real, intent(in) :: x
  !$enzyme inactive(scale)
  use_b = scale(x) + 1.0
end function use_b
#elif defined(DEFINE_SCALE)
! In a unit of its own: in the unit of scaled, which does not see the
! directive, the pre-link would inline it.
real function scale(x)
  implicit none
  real, intent(in) :: x
  scale = x
end function scale
#elif defined(DEFINE)
real function scaled(x)
  implicit none
  real, intent(in) :: x
  real, external :: scale
  scaled = x * scale(x)
end function scaled
#else
program main
  use enzyme, only: enzyme_autodiff
  implicit none
  real :: x, dx
  real, external :: scaled
  x = 3.0
  dx = 0.0
  call enzyme_autodiff(scaled, x, dx)
  print "(F6.4)", dx
end program main
#endif
