; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

declare i8* @malloc(i64)

define void @set(double** writeonly nocapture %p) {
entry:
  %m = call i8* @malloc(i64 8)
  %ptr = bitcast i8* %m to double*
  store double* %ptr, double** %p, align 8
  ret void
}

define double @square(double %x) {
entry:
  %a = alloca double*, align 8
  call void @set(double** %a)
  %m = load double*, double** %a, align 8
  store double %x, double* %m, align 8
  %ld = load double, double* %m, align 8
  %mul = fmul double %ld, %ld
  ret double %mul
}

declare dso_local i8* @__enzyme_virtualreverse(i8*)

define i8* @dsquare(double %x) local_unnamed_addr {
entry:
  %call = tail call i8* @__enzyme_virtualreverse(i8* bitcast (double (double)* @square to i8*))
  ret i8* %call
}

; CHECK: define internal { double } @diffesquare(double %x, double %differeturn, i8* noalias nocapture nofree readonly dereferenceable(32) %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = bitcast i8* %tapeArg to { { i8*, i8* }, i8*, double }*
; CHECK-NEXT:   %1 = getelementptr inbounds { { i8*, i8* }, i8*, double }, { { i8*, i8* }, i8*, double }* %0, i32 0, i32 1
; CHECK-NEXT:   %"malloccall'mi" = load i8*, i8** %1, align 8
; CHECK-NEXT:   %"a'ipc" = bitcast i8* %"malloccall'mi" to double**
; CHECK-NEXT:   %2 = bitcast i8* %tapeArg to { { i8*, i8* }, i8*, double }*
; CHECK-NEXT:   %3 = getelementptr inbounds { { i8*, i8* }, i8*, double }, { { i8*, i8* }, i8*, double }* %2, i32 0, i32 0
; CHECK-NEXT:   %"m'ipl" = load double*, double** %"a'ipc", align 8
; CHECK-NEXT:   %4 = bitcast i8* %tapeArg to { { i8*, i8* }, i8*, double }*
; CHECK-NEXT:   %5 = getelementptr inbounds { { i8*, i8* }, i8*, double }, { { i8*, i8* }, i8*, double }* %4, i32 0, i32 2
; CHECK-NEXT:   %[[ld:.+]] = load double, double* %5, align 8
; CHECK-NEXT:   %[[m0diffeld:.+]] = fmul fast double %differeturn, %[[ld]]
; CHECK-NEXT:   %[[m1diffeld:.+]] = fmul fast double %differeturn, %[[ld]]
; CHECK-NEXT:   %[[i1:.+]] = fadd fast double %[[m0diffeld]], %[[m1diffeld]]
; CHECK-NEXT:   %[[i2:.+]] = load double, double* %"m'ipl", align 8
; CHECK-NEXT:   %[[i3:.+]] = fadd fast double %[[i2:.+]], %[[i1:.+]]
; CHECK-NEXT:   store double %[[i3:.+]], double* %"m'ipl", align 8
; CHECK-NEXT:   %[[i4:.+]] = load double, double* %"m'ipl", align 8
; CHECK-NEXT:   store double 0.000000e+00, double* %"m'ipl", align 8
; CHECK-NEXT:   %[[tapeArg1:.+]] = load { i8*, i8* }, { i8*, i8* }* %3, align 8
; CHECK-NEXT:   call void @diffeset(double** undef, double** undef, { i8*, i8* } %[[tapeArg1]])
; CHECK-NEXT:   %[[mcfree:.+]] = load i8*, i8** %1, align 8
; CHECK-NEXT:   call void @free(i8* nonnull %[[mcfree]])
; CHECK-NEXT:   %[[i5:.+]] = insertvalue { double } undef, double %[[i4:.+]], 0
; CHECK-NEXT:   ret { double } %[[i5:.+]]
; CHECK-NEXT: }

