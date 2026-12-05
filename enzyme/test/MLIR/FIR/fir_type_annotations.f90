! The FlangEnzymeMLIR plugin's enzyme-fir-type-annotations pass carries the
! FIR types of COMMON blocks and other globals, which LLVM IR erases, to LLVM
! Enzyme's type analysis as !enzyme_type metadata.
!
! REQUIRES: flang_enzyme_mlir
! RUN: mkdir -p %t.mod
! RUN: %flang_enzyme -module-dir %t.mod -O0 -emit-llvm %s -o - | FileCheck %s --check-prefixes=CHECK,O0
! RUN: %flang_enzyme -module-dir %t.mod -O2 -emit-llvm %s -o - | FileCheck %s --check-prefix=CHECK

! COMMON blocks: the type at each member offset, if the declarations lay out
! all of the block and agree. All CHECK lines here are CHECK-DAG, so each
! block's lines can sit next to the subroutine that declares it.
!
! /state/ is a REAL*8 and an INTEGER:
! CHECK-DAG: @state_ = {{.*}}global [12 x i8] {{.*}}!enzyme_type ![[STATE:[0-9]+]]
! CHECK-DAG: ![[STATE]] = !{!"Unknown", i32 -1, ![[STATEP:[0-9]+]]}
! CHECK-DAG: ![[STATEP]] = !{!"Pointer", i32 0, ![[DBL:[0-9]+]], i32 8, ![[INT:[0-9]+]]}
! CHECK-DAG: ![[DBL]] = !{!"Float@double"}
! CHECK-DAG: ![[INT]] = !{!"Integer"}
!
! /mixed/ is REAL at offset 0 here and INTEGER in other_view: it stays
! unknown.
! CHECK-DAG: @mixed_ = {{.*}}global [8 x i8] zeroinitializer, align 4{{$}}
! allow(procedure-not-in-module)
subroutine uses_common(x)
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  real(real64), intent(in) :: x
  real(real64) :: a
  integer :: n
  ! allow(common-block)
  common /state/ a, n
  real :: r, s
  ! allow(common-block)
  common /mixed/ r, s
  a = x
  n = 1
  r = 1.0
  s = 2.0
end subroutine uses_common

! /bufs/ is larger than the offsets Enzyme's type analysis keeps (500 bytes):
! it stays unknown, else Enzyme would take REAL*8, the type it keeps for the
! first 500 bytes, for all of the block.
! CHECK-DAG: @bufs_ = {{.*}}global [196608 x i8] zeroinitializer, align 8{{$}}
! allow(procedure-not-in-module)
subroutine buffers()
  use, intrinsic :: iso_fortran_env, only: real32, real64
  implicit none
  real(real64) :: b8(16384)
  real(real32) :: b4(16384)
  ! allow(common-block)
  common /bufs/ b8, b4
  b8(1) = 1.0
  b4(1) = 1.0
end subroutine buffers

! A block of a single scalar type is that type at every offset, whatever its
! size: here REAL*8 arrays, and CHARACTER data as Integer bytes.
! CHECK-DAG: @fields_ = {{.*}}global [16000 x i8] {{.*}}!enzyme_type ![[FIELDS:[0-9]+]]
! CHECK-DAG: ![[FIELDS]] = !{!"Unknown", i32 -1, ![[FIELDSP:[0-9]+]]}
! CHECK-DAG: ![[FIELDSP]] = !{!"Pointer", i32 -1, ![[DBL]]}
! CHECK-DAG: @names_ = {{.*}}global [2048 x i8] {{.*}}!enzyme_type ![[CHARS:[0-9]+]]{{$}}
! CHECK-DAG: ![[CHARS]] = !{!"Unknown", i32 -1, ![[CHARSP:[0-9]+]]}
! CHECK-DAG: ![[CHARSP]] = !{!"Pointer", i32 -1, ![[INT]]}
! allow(procedure-not-in-module)
subroutine uniform_blocks()
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  character(len=512) :: fname(3), title
  ! allow(common-block)
  common /names/ fname, title
  real(real64) :: u(1000), v(1000)
  ! allow(common-block)
  common /fields/ u, v
  fname(1) = "a"
  u(1) = 1.0
end subroutine uniform_blocks

! allow(procedure-not-in-module)
subroutine other_view()
  implicit none
  integer :: i
  real :: s
  ! allow(common-block)
  common /mixed/ i, s
  i = 2
end subroutine other_view

! EQUIVALENCE groups are laid out like COMMON blocks: x and y are REAL*8
! throughout, so their storage is REAL*8 at every offset; p and q are REAL*8
! and INTEGER*8 at offset 0, so theirs stays unknown.
! O0-DAG: @_QFequivalencedEx = {{.*}}global [16 x i8] {{.*}}!enzyme_type ![[FIELDS]]{{$}}
! O0-DAG: @_QFequivalencedEp = {{.*}}global [8 x i8] zeroinitializer, align {{[0-9]+}}{{$}}
! allow(procedure-not-in-module)
subroutine equivalenced()
  use, intrinsic :: iso_fortran_env, only: int64, real64
  implicit none
  real(real64), save :: x(2), y, p
  integer(int64), save :: q
  ! allow(equivalence-statement)
  equivalence (x(2), y)
  ! allow(equivalence-statement)
  equivalence (p, q)
  x(1) = 1
  y = 2
  p = 3
  print *, x, q
end subroutine equivalenced

! The SAVE variables of a procedure are internal globals: an INTEGER one is
! Integer at every offset, here a counter with a DATA initializer. A Cray
! pointer holds an address in an INTEGER, so it stays unannotated.
! O0-DAG: @_QFcountedEnwrite = internal global i32 0, {{.*}}!enzyme_type ![[CHARS]]{{$}}
! O0-DAG: @_QFcountedEp = internal global i64 0{{(, align [0-9]+)?$}}
! allow(procedure-not-in-module)
subroutine counted(x)
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  real(real64), intent(inout) :: x
  integer :: nwrite
  data nwrite /0/
  save nwrite
  real(real64) :: buf
  pointer (p, buf)
  save p
  nwrite = nwrite + 1
  if (nwrite > 1) x = x + buf
  p = loc(x)
end subroutine counted

! Module variables: a REAL or COMPLEX scalar or array is that type at every
! offset. An INTEGER one stays unannotated.
! CHECK-DAG: @_QMfir_globalsEfield = {{.*}}global [100 x double] {{.*}}!enzyme_type ![[FIELDS]]{{$}}
! CHECK-DAG: @_QMfir_globalsEscale = {{.*}}global double {{.*}}!enzyme_type ![[FIELDS]]{{$}}
! CHECK-DAG: @_QMfir_globalsEphase = {{.*}}global { double, double } {{.*}}!enzyme_type ![[FIELDS]]{{$}}
! CHECK-DAG: @_QMfir_globalsEcount = {{.*}}global i32 0{{(, align [0-9]+)?$}}
module fir_globals
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  public
  real(real64) :: field(100), scale
  complex(real64) :: phase
  integer :: count
end module fir_globals
