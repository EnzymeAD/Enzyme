; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The reverse of %join branches on %c, which does not dominate %join. Looking
; up %c walks every predecessor path of %join; each block of the chain %skip,
; %j0, ..., %j30 reaches the next by two edges, so GradientUtils::fixLCSSA must
; visit each block once rather than once per path (2^32 paths).

; CHECK: define internal { double } @diffef(
; CHECK: invertjoin:
; CHECK: [[C:%.+]] = icmp eq i8 %{{.+}}, 32
; CHECK: br i1 [[C]], label %invertthen, label %invertelse

define double @f(double %x, ptr %s, i64 %n, i1 %b) {
entry:
  br label %outer

outer:
  %k = phi i64 [ 0, %entry ], [ %k.next, %latch ]
  %acc = phi double [ %x, %entry ], [ %acc.next, %latch ]
  %odd = trunc i64 %k to i1
  br i1 %odd, label %skip, label %loop

loop:
  %i = phi i64 [ 0, %outer ], [ %i.next, %loop ]
  %p = getelementptr inbounds i8, ptr %s, i64 %i
  %ch = load i8, ptr %p
  %c = icmp eq i8 %ch, 32
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  br i1 %c, label %then, label %else

then:
  %mt = fmul double %acc, 2.0
  br label %join

else:
  %mf = fmul double %acc, 3.0
  br label %join

skip:
  br i1 %b, label %j0, label %j0

j0:
  br i1 %b, label %j1, label %j1

j1:
  br i1 %b, label %j2, label %j2

j2:
  br i1 %b, label %j3, label %j3

j3:
  br i1 %b, label %j4, label %j4

j4:
  br i1 %b, label %j5, label %j5

j5:
  br i1 %b, label %j6, label %j6

j6:
  br i1 %b, label %j7, label %j7

j7:
  br i1 %b, label %j8, label %j8

j8:
  br i1 %b, label %j9, label %j9

j9:
  br i1 %b, label %j10, label %j10

j10:
  br i1 %b, label %j11, label %j11

j11:
  br i1 %b, label %j12, label %j12

j12:
  br i1 %b, label %j13, label %j13

j13:
  br i1 %b, label %j14, label %j14

j14:
  br i1 %b, label %j15, label %j15

j15:
  br i1 %b, label %j16, label %j16

j16:
  br i1 %b, label %j17, label %j17

j17:
  br i1 %b, label %j18, label %j18

j18:
  br i1 %b, label %j19, label %j19

j19:
  br i1 %b, label %j20, label %j20

j20:
  br i1 %b, label %j21, label %j21

j21:
  br i1 %b, label %j22, label %j22

j22:
  br i1 %b, label %j23, label %j23

j23:
  br i1 %b, label %j24, label %j24

j24:
  br i1 %b, label %j25, label %j25

j25:
  br i1 %b, label %j26, label %j26

j26:
  br i1 %b, label %j27, label %j27

j27:
  br i1 %b, label %j28, label %j28

j28:
  br i1 %b, label %j29, label %j29

j29:
  br i1 %b, label %j30, label %j30

j30:
  br i1 %b, label %j31, label %j31

j31:
  br label %join

join:
  %acc.next = phi double [ %mt, %then ], [ %mf, %else ], [ %acc, %j31 ]
  br label %latch

latch:
  %k.next = add nuw i64 %k, 1
  %odone = icmp eq i64 %k.next, %n
  br i1 %odone, label %ret, label %outer

ret:
  ret double %acc.next
}

define double @test(double %x, ptr %s, i64 %n, i1 %b) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x, metadata !"enzyme_const", ptr %s, i64 %n, i1 %b)
  ret double %r
}

declare double @__enzyme_autodiff(...)
