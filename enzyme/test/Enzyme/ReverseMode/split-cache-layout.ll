; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=EVAL

; In split mode the augmented pass allocates the cache of %v and the reverse or
; forward split pass indexes it, so they must lay it out the same way. In @f
; the inner trip count %n is cached per outer iteration, so the cache of %v
; needs one allocation per outer iteration. In @h %n is available before the
; loop nest, so a single allocation works.

; EVAL: f reverse: 2 4 6 8
; EVAL-NEXT: f fwdsplit: 2 4 6 8
; EVAL-NEXT: h reverse: 2 4 6 8
; EVAL-NEXT: h fwdsplit: 2 4 6 8

@bounds = global [2 x i32] zeroinitializer
@g = global [4 x double] zeroinitializer, !enzyme_shadow !0
@dg = global [4 x double] zeroinitializer
@format = private constant [25 x i8] c"%s: %.0f %.0f %.0f %.0f\0A\00"
@f_reverse = private constant [10 x i8] c"f reverse\00"
@f_fwdsplit = private constant [11 x i8] c"f fwdsplit\00"
@h_reverse = private constant [10 x i8] c"h reverse\00"
@h_fwdsplit = private constant [11 x i8] c"h fwdsplit\00"

declare i32 @printf(ptr, ...)
declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)
declare void @__enzyme_fwdsplit(ptr, ...)

; Squares @g[2 * j + b] in place for j in [0, 2) and b in [0, %n].
define void @f() {
entry:
  %lo = load i32, ptr @bounds, align 4
  %hi = load i32, ptr getelementptr inbounds (i32, ptr @bounds, i64 1), align 4
  br label %outer

outer:
  %j = phi i64 [ 0, %entry ], [ %j.next, %outer.latch ]
  %lo64 = sext i32 %lo to i64
  %hi64 = sext i32 %hi to i64
  %n = xor i64 %hi64, %lo64
  br label %inner

inner:
  %b = phi i64 [ 0, %outer ], [ %b.next, %inner ]
  %j2 = mul nsw i64 %j, 2
  %idx = add nsw i64 %j2, %b
  %p = getelementptr inbounds double, ptr @g, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %b.next = add nuw nsw i64 %b, 1
  %done = icmp eq i64 %b, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %j.next = add nuw nsw i64 %j, 1
  %more = icmp ult i64 %j.next, 2
  br i1 %more, label %outer, label %exit

exit:
  ret void
}

; The cache of %v holds one allocation per outer iteration.
; CHECK-LABEL: define internal ptr @augmented_f(
; CHECK: outer:
; CHECK-NEXT: [[OUTER:%.+]] = phi i64
; CHECK: inner:
; CHECK-NEXT: [[INNER:%.+]] = phi i64
; CHECK: [[SLOT:%.+]] = getelementptr {{.+}}, ptr %{{.+}}, i64 [[OUTER]]{{$}}
; CHECK-NEXT: [[CHUNK:%.+]] = load ptr, ptr [[SLOT]],
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr [[CHUNK]], i64 [[INNER]]{{$}}
; CHECK-NEXT: store double %v, ptr [[ELEMENT]],

; CHECK-LABEL: define internal void @diffef(
; CHECK: invertinner:
; CHECK: [[CHUNK:%.+]] = load ptr, ptr %{{.+}}
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr [[CHUNK]], i64 %{{.+}}
; CHECK-NEXT: %{{.+}} = load double, ptr [[ELEMENT]],

; CHECK-LABEL: define internal void @fwddiffef(
; CHECK: outer:
; CHECK-NEXT: [[OUTER:%.+]] = phi i64
; CHECK: inner:
; CHECK-NEXT: [[INNER:%.+]] = phi i64
; CHECK: [[SLOT:%.+]] = getelementptr {{.+}}, ptr %{{.+}}, i64 [[OUTER]]{{$}}
; CHECK-NEXT: [[CHUNK:%.+]] = load ptr, ptr [[SLOT]],
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr [[CHUNK]], i64 [[INNER]]{{$}}
; CHECK-NEXT: %{{.+}} = load double, ptr [[ELEMENT]],

; Like @f, but computes %n in a loop that runs before the loop nest.
define void @h(i1 %again) {
entry:
  br label %head

head:
  %lo = load i32, ptr @bounds, align 4
  %hi = load i32, ptr getelementptr inbounds (i32, ptr @bounds, i64 1), align 4
  %lo64 = sext i32 %lo to i64
  %hi64 = sext i32 %hi to i64
  %n = xor i64 %hi64, %lo64
  br i1 %again, label %head, label %outer

outer:
  %j = phi i64 [ 0, %head ], [ %j.next, %outer.latch ]
  br label %inner

inner:
  %b = phi i64 [ 0, %outer ], [ %b.next, %inner ]
  %j2 = mul nsw i64 %j, 2
  %idx = add nsw i64 %j2, %b
  %p = getelementptr inbounds double, ptr @g, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %b.next = add nuw nsw i64 %b, 1
  %done = icmp eq i64 %b, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %j.next = add nuw nsw i64 %j, 1
  %more = icmp ult i64 %j.next, 2
  br i1 %more, label %outer, label %exit

exit:
  ret void
}

; The cache of %v is a single allocation, indexed by both loops.
; CHECK-LABEL: define internal ptr @augmented_h(
; CHECK: outer:
; CHECK-NEXT: [[OUTER:%.+]] = phi i64
; CHECK: inner:
; CHECK-NEXT: [[INNER:%.+]] = phi i64
; CHECK: [[OFFSET:%.+]] = mul nuw nsw i64 [[OUTER]], %{{.+}}
; CHECK-NEXT: [[INDEX:%.+]] = add nuw nsw i64 [[INNER]], [[OFFSET]]{{$}}
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr %{{.+}}, i64 [[INDEX]]{{$}}
; CHECK-NEXT: store double %v, ptr [[ELEMENT]],

; CHECK-LABEL: define internal void @diffeh(
; CHECK: invertinner:
; CHECK: [[OFFSET:%.+]] = mul nuw nsw i64 %{{.+}}, %{{.+}}
; CHECK-NEXT: [[INDEX:%.+]] = add nuw nsw i64 %{{.+}}, [[OFFSET]]{{$}}
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr %{{.+}}, i64 [[INDEX]]{{$}}
; CHECK-NEXT: %{{.+}} = load double, ptr [[ELEMENT]],

; CHECK-LABEL: define internal void @fwddiffeh(
; CHECK: outer:
; CHECK-NEXT: [[OUTER:%.+]] = phi i64
; CHECK: inner:
; CHECK-NEXT: [[INNER:%.+]] = phi i64
; CHECK: [[OFFSET:%.+]] = mul nuw nsw i64 [[OUTER]], %{{.+}}
; CHECK-NEXT: [[INDEX:%.+]] = add nuw nsw i64 [[INNER]], [[OFFSET]]{{$}}
; CHECK-NEXT: [[ELEMENT:%.+]] = getelementptr {{.+}}, ptr %{{.+}}, i64 [[INDEX]]{{$}}
; CHECK-NEXT: %{{.+}} = load double, ptr [[ELEMENT]],

define void @reset() {
  store i32 0, ptr @bounds, align 4
  store i32 1, ptr getelementptr inbounds (i32, ptr @bounds, i64 1), align 4
  store [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0], ptr @g, align 8
  store [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0], ptr @dg, align 8
  ret void
}

; Changes the bounds, so that %n must come from the tape.
define void @clobber() {
  store i32 0, ptr getelementptr inbounds (i32, ptr @bounds, i64 1), align 4
  ret void
}

define void @show(ptr %label) {
  %d0 = load double, ptr @dg, align 8
  %d1 = load double, ptr getelementptr inbounds (double, ptr @dg, i64 1), align 8
  %d2 = load double, ptr getelementptr inbounds (double, ptr @dg, i64 2), align 8
  %d3 = load double, ptr getelementptr inbounds (double, ptr @dg, i64 3), align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr %label, double %d0, double %d1, double %d2, double %d3)
  ret void
}

define i32 @main() {
  call void @reset()
  %tape0 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @f)
  call void @clobber()
  call void (ptr, ...) @__enzyme_reverse(ptr @f, ptr %tape0)
  call void @show(ptr @f_reverse)

  call void @reset()
  %tape1 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @f)
  call void @clobber()
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_nofree", ptr %tape1)
  call void @show(ptr @f_fwdsplit)

  call void @reset()
  %tape2 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @h, i1 false)
  call void @clobber()
  call void (ptr, ...) @__enzyme_reverse(ptr @h, i1 false, ptr %tape2)
  call void @show(ptr @h_reverse)

  call void @reset()
  %tape3 = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @h, i1 false)
  call void @clobber()
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @h, metadata !"enzyme_nofree", i1 false, ptr %tape3)
  call void @show(ptr @h_fwdsplit)
  ret i32 0
}

!0 = !{ptr @dg}
