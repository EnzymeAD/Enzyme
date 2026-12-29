! The enzyme-fir-type-annotations pass gives each load of a REAL or COMPLEX
! value the type of the bytes it reads (!enzyme_truetype), which Enzyme's type
! analysis reads off the load. It types element accesses of memory that has no
! layout of its own: explicit-shape dummy arrays, and members of a COMMON
! block of mixed types. Once SimplifyCFG sinks the two stores of the IF into
! one, the phi of the stored values is typed through these loads. So does a
! load of an INTEGER or LOGICAL that is narrower than a pointer; an INTEGER(8)
! may hold an address and is left alone, as are loads of other types. Where LLVM rewrites a load with another type,
! it drops the metadata, as InstCombine does when it splits the COMPLEX load
! at -O2 (so the COMPLEX load is checked at -O0).
!
! REQUIRES: flang_enzyme_mlir
! RUN: mkdir -p %t.mod
! RUN: %flang_enzyme -module-dir %t.mod -O2 -emit-llvm %s -o - | FileCheck %s
! RUN: %flang_enzyme -module-dir %t.mod -O0 -emit-llvm %s -o - | FileCheck %s --check-prefix=O0

! CHECK-LABEL: define void @swap_(
! CHECK: load double, ptr %{{[0-9]+}}, align 8, {{.*}}!enzyme_truetype ![[DBL:[0-9]+]]
! CHECK: phi double
! CHECK: load float, ptr {{.*}}, align 4, {{.*}}!enzyme_truetype ![[FLT:[0-9]+]]
! CHECK-LABEL: define i32 @ival_(
! CHECK: load i32, ptr %{{[0-9]+}}, align 4, {{.*}}!enzyme_truetype ![[INT:[0-9]+]]
! CHECK: ret i32
! CHECK-LABEL: define i64 @lval_(
! CHECK-NOT: load i64{{.*}}enzyme_truetype
! CHECK: ret i64
! CHECK-DAG: ![[DBL]] = !{!"Float@double", i64 0}
! CHECK-DAG: ![[FLT]] = !{!"Float@float", i64 0}
! CHECK-DAG: ![[INT]] = !{!"Integer", i64 0}

! O0-LABEL: define void @cplx_(
! O0: load { double, double }, ptr %{{[0-9]+}}, align 8, {{.*}}!enzyme_truetype ![[ODBL:[0-9]+]]
! O0: ![[ODBL]] = !{!"Float@double", i64 0}
! allow(procedure-not-in-module)
subroutine swap(u, v, n, flip, r)
  implicit none
  integer, intent(in) :: n
  logical, intent(in) :: flip
  double precision, intent(in) :: u(n, 2)
  double precision, intent(inout) :: v(n, 2)
  real, intent(out) :: r
  character(len=12) :: name
  double precision :: x(1000)
  real :: s
  integer :: k, i
  ! allow(common-block)
  common /mixed/ name, x, k, s
  do i = 1, n
    if (flip) then
      v(i, 1) = -u(i, 2)
    else
      v(i, 1) = u(i, 1) + x(i)
    end if
  end do
  r = s
end subroutine swap

! allow(procedure-not-in-module)
subroutine cplx(z, n, w)
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  integer, intent(in) :: n
  complex(real64), intent(in) :: z(n)
  double precision, intent(out) :: w
  w = real(z(n))
end subroutine cplx

! allow(procedure-not-in-module)
integer function ival(m, n)
  implicit none
  integer, intent(in) :: n
  integer, intent(in) :: m(n)
  ival = m(n)
end function ival

! allow(procedure-not-in-module)
function lval(m, n)
  use, intrinsic :: iso_fortran_env, only: int64
  implicit none
  integer, intent(in) :: n
  integer(int64), intent(in) :: m(n)
  integer(int64) :: lval
  lval = m(n)
end function lval
