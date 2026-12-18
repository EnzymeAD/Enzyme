; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,adce,correlated-propagation,%simplifycfg,adce),verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EVAL; fi

; Regression test for https://github.com/EnzymeAD/Enzyme/issues/4019.
; Two mutually exclusive inner loops inside an outer loop both load from the
; same array alloca %g. Loop-invariant alloca caching must key caches by
; (alloca, snapshot preheader) rather than by the alloca alone so each branch
; stores into and reads from its own snapshot cache.

@enzyme_const = global i32 0, align 4
@enzyme_dup = global i32 0, align 4
@.fmt = private unnamed_addr constant [20 x i8] c"%.4f %.4f %.4f %.4f\0A", align 1

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

define internal void @fill(ptr noalias writeonly %g, double %x) #0 {
entry:
  store double %x, ptr %g, align 8
  %g1 = getelementptr inbounds double, ptr %g, i64 1
  %x2 = fmul double %x, %x
  store double %x2, ptr %g1, align 8
  ret void
}

define void @f_branches(ptr noalias readonly %x, i64 %xlen, ptr noalias readonly %idx, ptr noalias %out, i64 %outlen) {
entry:
  %g = alloca [2 x double], align 8
  br label %outer

outer:
  %p = phi i64 [ 0, %entry ], [ %p.next, %outer.latch ]
  %first = phi i1 [ true, %entry ], [ false, %outer.latch ]
  %xp = getelementptr inbounds double, ptr %x, i64 %p
  %xv = load double, ptr %xp, align 8
  call void @fill(ptr %g, double %xv)
  br i1 %first, label %then.ph, label %else.ph

then.ph:
  br label %then.loop

then.loop:
  %n1 = phi i64 [ 0, %then.ph ], [ %n1.next, %then.loop ]
  %i1a_idx = shl nuw nsw i64 %n1, 1
  %i1a_p = getelementptr inbounds i64, ptr %idx, i64 %i1a_idx
  %i1a = load i64, ptr %i1a_p, align 8
  %g1a_p = getelementptr inbounds double, ptr %g, i64 %i1a
  %g1a = load double, ptr %g1a_p, align 8
  %i1b_idx = or i64 %i1a_idx, 1
  %i1b_p = getelementptr inbounds i64, ptr %idx, i64 %i1b_idx
  %i1b = load i64, ptr %i1b_p, align 8
  %g1b_p = getelementptr inbounds double, ptr %g, i64 %i1b
  %g1b = load double, ptr %g1b_p, align 8
  %prod1 = fmul double %g1a, %g1b
  %out1_p = getelementptr inbounds double, ptr %out, i64 %n1
  store double %prod1, ptr %out1_p, align 8
  %n1.next = add nuw nsw i64 %n1, 1
  %done1 = icmp eq i64 %n1.next, %outlen
  br i1 %done1, label %outer.latch, label %then.loop

else.ph:
  br label %else.loop

else.loop:
  %n2 = phi i64 [ 0, %else.ph ], [ %n2.next, %else.loop ]
  %i2a_idx = shl nuw nsw i64 %n2, 1
  %i2a_p = getelementptr inbounds i64, ptr %idx, i64 %i2a_idx
  %i2a = load i64, ptr %i2a_p, align 8
  %g2a_p = getelementptr inbounds double, ptr %g, i64 %i2a
  %g2a = load double, ptr %g2a_p, align 8
  %i2b_idx = or i64 %i2a_idx, 1
  %i2b_p = getelementptr inbounds i64, ptr %idx, i64 %i2b_idx
  %i2b = load i64, ptr %i2b_p, align 8
  %g2b_p = getelementptr inbounds double, ptr %g, i64 %i2b
  %g2b = load double, ptr %g2b_p, align 8
  %prod2 = fmul double %g2a, %g2b
  %out2_p = getelementptr inbounds double, ptr %out, i64 %n2
  %cur2 = load double, ptr %out2_p, align 8
  %sum2 = fadd double %cur2, %prod2
  store double %sum2, ptr %out2_p, align 8
  %n2.next = add nuw nsw i64 %n2, 1
  %done2 = icmp eq i64 %n2.next, %outlen
  br i1 %done2, label %outer.latch, label %else.loop

outer.latch:
  %p.next = add nuw nsw i64 %p, 1
  %outer.done = icmp eq i64 %p.next, %xlen
  br i1 %outer.done, label %exit, label %outer

exit:
  ret void
}

define i32 @main() {
entry:
  %x = alloca [4 x double], align 8
  %dx = alloca [4 x double], align 8
  %idx = alloca [6 x i64], align 8
  %out = alloca [3 x double], align 8
  %dout = alloca [3 x double], align 8

  store [4 x double] [double 5.000000e-01, double 5.000000e-01, double 1.000000e+00, double 2.000000e+00], ptr %x, align 8
  store [4 x double] zeroinitializer, ptr %dx, align 8
  store [6 x i64] [i64 0, i64 1, i64 0, i64 1, i64 0, i64 1], ptr %idx, align 8
  store [3 x double] zeroinitializer, ptr %out, align 8
  store [3 x double] [double 1.000000e+00, double 1.000000e+00, double 1.000000e+00], ptr %dout, align 8

  call void (...) @__enzyme_autodiff(ptr @f_branches, ptr @enzyme_dup, ptr %x, ptr %dx, i64 4, ptr @enzyme_const, ptr %idx, ptr @enzyme_dup, ptr %out, ptr %dout, i64 3)

  %d0 = load double, ptr %dx, align 8
  %p1 = getelementptr inbounds double, ptr %dx, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %dx, i64 2
  %d2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %dx, i64 3
  %d3 = load double, ptr %p3, align 8
  call i32 (ptr, ...) @printf(ptr @.fmt, double %d0, double %d1, double %d2, double %d3)
  ret i32 0
}

attributes #0 = { noinline }

; Both branch preheaders must store a snapshot of %g into their own cache,
; and the corresponding reverse loops must read from their own cache.
; CHECK-LABEL: define internal void @diffef_branches(
; CHECK: %[[CACHE1:.+]] = {{(tail )?}}call noalias nonnull ptr @malloc(i64 %{{.+}})
; CHECK: %[[CACHE2:.+]] = {{(tail )?}}call noalias nonnull ptr @malloc(i64 %{{.+}})
; CHECK: then.ph:
; CHECK:   %[[SLOT1:.+]] = getelementptr inbounds {{.+}}, ptr %[[CACHE1]], i64 %iv
; CHECK:   %[[LD1:.+]] = load [2 x double], ptr %g, align 8
; CHECK:   store [2 x double] %[[LD1]], ptr %[[SLOT1]]
; CHECK: else.ph:
; CHECK:   %[[SLOT2:.+]] = getelementptr inbounds {{.+}}, ptr %[[CACHE2]], i64 %iv
; CHECK:   %[[LD2:.+]] = load [2 x double], ptr %g, align 8
; CHECK:   store [2 x double] %[[LD2]], ptr %[[SLOT2]]
; CHECK: invertentry:
; CHECK:   {{(tail )?}}call void @free(ptr nonnull %[[CACHE1]])
; CHECK:   {{(tail )?}}call void @free(ptr nonnull %[[CACHE2]])
; CHECK: invertthen.loop:
; CHECK:   getelementptr inbounds {{.+}}, ptr %[[CACHE1]], i64 %"iv'ac.0"
; CHECK:   getelementptr inbounds {{.+}}, ptr %[[CACHE1]], i64 %"iv'ac.0"
; CHECK: invertelse.loop:
; CHECK:   getelementptr inbounds {{.+}}, ptr %[[CACHE2]], i64 %"iv'ac.0"
; CHECK:   getelementptr inbounds {{.+}}, ptr %[[CACHE2]], i64 %"iv'ac.0"

; d/dx[p] of 3 * x[p]^3 = 9 * x[p]^2 -> 2.25, 2.25, 9.0, 36.0
; EVAL: 2.2500 2.2500 9.0000 36.0000
