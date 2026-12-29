; REQUIRES: host-runtime, x86_64-linux
; RUN: rm -rf %t && mkdir %t
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,enzyme,poseidon-finalize,globaldce" -enzyme-preopt=false -poseidon-profile-generate -poseidon-cache=%t/gen -poseidon-print -S -o %t/gen.ll 2>&1 | FileCheck --check-prefix=GEN-ERR %s
; RUN: FileCheck --check-prefix=GEN %s < %t/gen.ll
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,always-inline,poseidon-finalize" -poseidon-profile-use=%S/../Inputs/unrelated_site_profile -poseidon-cache=%t/use -S -o %t/use.ll 2>&1 | FileCheck --check-prefix=USE-ERR --implicit-check-not=warning: %s
; RUN: FileCheck --check-prefix=WRITTEN --implicit-check-not=_poseidon_body %s < %t/use.ll
; RUN: %opt %s %newLoadEnzyme -passes="poseidon,poseidon-finalize" -S -o %t/off.ll 2>&1 | FileCheck --check-prefix=OFF-ERR --implicit-check-not=warning: %s
; RUN: FileCheck --check-prefix=WRITTEN --implicit-check-not=_poseidon_body %s < %t/off.ll

; poseidon_optimize on a host function makes it a wrapper around its outlined
; body. Generating, the body is a reverse-mode request whose shadows the runtime
; finds from each pointer's allocation (stack objects registered as they come
; to life and dropped wherever their function is left, globals before main); an
; FP return is seeded, an FP scalar active.
; GEN: @table = internal global [4 x double] zeroinitializer
; GEN: [[XN:@[^ ]+]] = private unnamed_addr constant [2 x i8] c"x\00"
; GEN-NEXT: [[OUTN:@[^ ]+]] = private unnamed_addr constant [4 x i8] c"out\00"
; GEN-NEXT: [[SCN:@[^ ]+]] = private unnamed_addr constant [6 x i8] c"scale\00"
; GEN-NEXT: [[SCP:@[^ ]+]] = private unnamed_addr constant [2 x i32] [i32 1, i32 2]
; GEN-NEXT: [[SCW:@[^ ]+]] = private unnamed_addr constant [2 x i32] [i32 0, i32 8]
; GEN-NEXT: [[SCNAMES:@[^ ]+]] = private unnamed_addr constant [2 x ptr] [ptr [[XN]], ptr [[OUTN]]]
; GEN: [[DXN:@[^ ]+]] = private unnamed_addr constant [2 x i8] c"x\00"
; GEN-NEXT: [[DN:@[^ ]+]] = private unnamed_addr constant [4 x i8] c"dot\00"
; GEN-NEXT: [[DP:@[^ ]+]] = private unnamed_addr constant [1 x i32] [i32 1]
; GEN-NEXT: [[DW:@[^ ]+]] = private unnamed_addr constant [1 x i32] zeroinitializer
; GEN-NEXT: [[DNAMES:@[^ ]+]] = private unnamed_addr constant [1 x ptr] [ptr [[DXN]]]
; GEN-NEXT: [[TABLE:@[^ ]+]] = private unnamed_addr constant [1 x { ptr, i64 }] [{ ptr, i64 } { ptr @table, i64 32 }]
; GEN-NEXT: @llvm.global_ctors = appending global [4 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 0, ptr @poseidon.register_static.preprocess_scale_poseidon_body, ptr null }, { i32, ptr, ptr } { i32 0, ptr @poseidon.register_static.preprocess_dot_poseidon_body, ptr null }, { i32, ptr, ptr } { i32 0, ptr [[GLOBALS:@[^ ]+]], ptr null }, { i32, ptr, ptr } { i32 65535, ptr @{{.*}}startProfiler{{.*}}, ptr @__poseidon_metric }]

; GEN-LABEL: define double @caller(ptr %out)
; GEN-NEXT: [[DEPTH:%.+]] = call i32 @__poseidon_stack_depth()
; GEN-NEXT: [[BUF:%.+]] = alloca [4 x double]
; GEN-NEXT: call void @__poseidon_stack_push(ptr [[BUF]], i64 32, i32 [[DEPTH]])
; GEN-NEXT: invoke void @scale(ptr [[BUF]], ptr %out)
; GEN-NEXT: unwind label %[[LEFT:.+]]
; GEN: invoke void @scale(ptr @table, ptr %out)
; GEN-NEXT: unwind label %[[LEFT]]
; GEN: [[D:%.+]] = invoke double @dot(ptr [[BUF]], double 2.000000e+00, i32 4)
; GEN-NEXT: unwind label %[[LEFT]]
; GEN: call void @__poseidon_stack_pop(i32 [[DEPTH]])
; GEN-NEXT: ret double [[D]]
; GEN: [[LEFT]]:
; GEN-NEXT: [[PAD:%.+]] = landingpad { ptr, i32 }
; GEN-NEXT: cleanup
; GEN-NEXT: call void @__poseidon_stack_pop(i32 [[DEPTH]])
; GEN-NEXT: resume { ptr, i32 } [[PAD]]
; GEN-LABEL: define internal void @scale_poseidon_body(ptr %x, ptr %out)
; GEN: call void @__poseidon_host_shadows(ptr [[SCN]], i32 {{[0-9]+}}, i32 2, ptr {{%.+}}, ptr [[SCP]], ptr [[SCW]], ptr [[SCNAMES]], ptr [[SHADOWS:%.+]])
; GEN: [[S0:%.+]] = getelementptr {{.*}}ptr [[SHADOWS]], {{i64 0|i32 0, i32 0}}
; GEN: [[DX:%.+]] = load ptr, ptr [[S0]]
; GEN: [[S1:%.+]] = getelementptr {{.*}}ptr [[SHADOWS]], {{i64 8|i32 0, i32 1}}
; GEN: [[DOUT:%.+]] = load ptr, ptr [[S1]]
; GEN: call void @diffepreprocess_scale_poseidon_body(ptr %x, ptr [[DX]], ptr %out, ptr [[DOUT]])
; GEN-NEXT: ret void
; GEN-LABEL: define internal double @dot_poseidon_body(ptr %x, double %s, i32 %n)
; GEN: call void @__poseidon_host_shadows(ptr [[DN]], i32 {{[0-9]+}}, i32 1, ptr {{%.+}}, ptr [[DP]], ptr [[DW]], ptr [[DNAMES]], ptr {{%.+}})
; GEN: [[DX:%.+]] = load ptr,
; GEN: [[R:%.+]] = call {{.*}} @diffepreprocess_dot_poseidon_body(ptr %x, ptr [[DX]], double %s, i32 %n, double 1.000000e+00)
; GEN: [[P:%.+]] = extractvalue { double, double } [[R]], 0
; GEN-NEXT: ret double [[P]]
; GEN: define internal void [[GLOBALS]]()
; GEN-NEXT: entry:
; GEN-NEXT: call void @__poseidon_register_globals(ptr [[TABLE]], i64 1)
; GEN-NEXT: ret void

; GEN-ERR: [poseidon] site dot: accuracy target 1e-07
; GEN-ERR: [poseidon] scale: site {{[0-9]+}}, 2 shadow buffer(s), output(s) 1, 1 call(s)
; GEN-ERR: [poseidon] dot: site {{[0-9]+}}, 1 shadow buffer(s), output(s) return, 1 call(s)

; WRITTEN-LABEL: define void @scale(ptr %x, ptr %out)
; WRITTEN: [[V:%.+]] = load double, ptr %x
; WRITTEN-NEXT: [[M:%.+]] = fmul double [[V]], 3.000000e+00
; WRITTEN-NEXT: [[A:%.+]] = fadd double [[M]], 1.000000e+00
; WRITTEN-NEXT: store double [[A]], ptr %out
; WRITTEN-NEXT: ret void
; WRITTEN-LABEL: define double @dot(ptr %x, double %s, i32 %n)
; WRITTEN: [[V:%.+]] = load double, ptr %x
; WRITTEN-NEXT: [[M:%.+]] = fmul double [[V]], %s
; WRITTEN-NEXT: [[A:%.+]] = fadd double [[M]], %s
; WRITTEN-NEXT: ret double [[A]]
; WRITTEN-LABEL: define double @caller(ptr %out)
; WRITTEN: call void @scale(ptr [[BUF:%.+]], ptr %out)
; WRITTEN-NEXT: call void @scale(ptr @table, ptr %out)
; WRITTEN-NEXT: call double @dot(ptr [[BUF]], double 2.000000e+00, i32 4)
; USE-ERR: warning: <unknown>:0:0: in function scale void (ptr, ptr): Poseidon: no profile at {{.*}}/scale.fpprofile:
; USE-ERR: warning: <unknown>:0:0: in function dot double (ptr, double, i32): Poseidon: no profile at {{.*}}/dot.fpprofile:

; OFF-ERR: warning: <unknown>:0:0: in function scale void (ptr, ptr): Poseidon: a Poseidon site was compiled without -poseidon-profile-generate or -poseidon-profile-use=<dir>, so it is left as written; compile with one of the two to profile or optimize it
; OFF-ERR: warning: <unknown>:0:0: in function dot double (ptr, double, i32): Poseidon: a Poseidon site was compiled without -poseidon-profile-generate or -poseidon-profile-use=<dir>, so it is left as written; compile with one of the two to profile or optimize it

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"poseidon_optimize\00", section "llvm.metadata"
@.str.1 = private unnamed_addr constant [9 x i8] c"host.cpp\00", section "llvm.metadata"
@.args = private unnamed_addr constant { double } { double 1.000000e-07 }, section "llvm.metadata"
@table = internal global [4 x double] zeroinitializer
@llvm.global.annotations = appending global [2 x { ptr, ptr, ptr, i32, ptr }] [
  { ptr, ptr, ptr, i32, ptr } { ptr @scale, ptr @.str, ptr @.str.1, i32 3, ptr null },
  { ptr, ptr, ptr, i32, ptr } { ptr @dot, ptr @.str, ptr @.str.1, i32 9, ptr @.args }], section "llvm.metadata"

define void @scale(ptr %x, ptr %out) {
  %v = load double, ptr %x
  %m = fmul double %v, 3.000000e+00
  %a = fadd double %m, 1.000000e+00
  store double %a, ptr %out
  ret void
}

define double @dot(ptr %x, double %s, i32 %n) {
  %v = load double, ptr %x
  %m = fmul double %v, %s
  %a = fadd double %m, %s
  ret double %a
}

define double @caller(ptr %out) {
  %buf = alloca [4 x double]
  call void @scale(ptr %buf, ptr %out)
  call void @scale(ptr @table, ptr %out)
  %d = call double @dot(ptr %buf, double 2.0, i32 4)
  ret double %d
}
