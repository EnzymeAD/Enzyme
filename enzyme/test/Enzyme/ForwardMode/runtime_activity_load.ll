; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | %lli -; fi

declare { double, i8 } @__enzyme_fwddiff_di8(...)
declare { [2 x double], i8 } @__enzyme_fwddiff_a2di8(...)
declare { ptr, { double, i8 } } @__enzyme_fwddiff_nested(...)
declare [2 x { double, i8 }] @__enzyme_fwddiff_arr(...)
declare { double, i64 } @__enzyme_fwddiff_di64(...)
declare <2 x double> @__enzyme_fwddiff_v2f64(...)
declare [2 x { double, i8 }] @__enzyme_fwddiff_w2(...)
declare { ptr, double } @__enzyme_augmentfwd_f64(...)
declare double @__enzyme_fwdsplit_f64(...)

declare <2 x double> @llvm.masked.load.v2f64.p0(ptr, i32 immarg, <2 x i1>, <2 x double>)

define { double, i8 } @load_double_i8(ptr nocapture readonly %src) noinline {
entry:
  %s = load { double, i8 }, ptr %src, align 8
  ret { double, i8 } %s
}

define { ptr, { double, i8 } } @load_nested_ptr_struct(ptr nocapture readonly %src) noinline {
entry:
  %s = load { ptr, { double, i8 } }, ptr %src, align 8
  ret { ptr, { double, i8 } } %s
}

define [2 x { double, i8 }] @load_array_struct(ptr nocapture readonly %src) noinline {
entry:
  %a = load [2 x { double, i8 }], ptr %src, align 8
  ret [2 x { double, i8 }] %a
}

define { double, i64 } @load_packed_i128(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}" %src) noinline {
entry:
  %raw = load i128, ptr %src, align 16
  %lo = trunc i128 %raw to i64
  %f = bitcast i64 %lo to double
  %hi128 = lshr i128 %raw, 64
  %hi = trunc i128 %hi128 to i64
  %s0 = insertvalue { double, i64 } undef, double %f, 0
  %s1 = insertvalue { double, i64 } %s0, i64 %hi, 1
  ret { double, i64 } %s1
}

define { double, i64 } @load_mixed_v2i64(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}" %src) noinline {
entry:
  %v = load <2 x i64>, ptr %src, align 16
  %lo = extractelement <2 x i64> %v, i32 0
  %f = bitcast i64 %lo to double
  %hi = extractelement <2 x i64> %v, i32 1
  %s0 = insertvalue { double, i64 } undef, double %f, 0
  %s1 = insertvalue { double, i64 } %s0, i64 %hi, 1
  ret { double, i64 } %s1
}

; Multi-byte float spanning multiple vector elements (<4 x i32> over {double, i64})
define { double, i64 } @load_split_v4i32(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}" %src) noinline {
entry:
  %v = load <4 x i32>, ptr %src, align 16
  %bc = bitcast <4 x i32> %v to <2 x i64>
  %lo = extractelement <2 x i64> %bc, i32 0
  %f = bitcast i64 %lo to double
  %hi = extractelement <2 x i64> %bc, i32 1
  %s0 = insertvalue { double, i64 } undef, double %f, 0
  %s1 = insertvalue { double, i64 } %s0, i64 %hi, 1
  ret { double, i64 } %s1
}

; All-float sub-aggregate inside a mixed struct uses a single select
define { [2 x double], i8 } @load_struct_allfloat_array(ptr nocapture readonly %src) noinline {
entry:
  %s = load { [2 x double], i8 }, ptr %src, align 8
  ret { [2 x double], i8 } %s
}

define <2 x double> @load_masked(ptr nocapture readonly %p, <2 x i1> %m, <2 x double> %pass) noinline {
entry:
  %v = call <2 x double> @llvm.masked.load.v2f64.p0(ptr %p, i32 8, <2 x i1> %m, <2 x double> %pass)
  ret <2 x double> %v
}

define { double, i8 } @test_load_double_i8(ptr %p, ptr %dp) noinline {
entry:
  %r = call { double, i8 } (...) @__enzyme_fwddiff_di8(ptr @load_double_i8, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { double, i8 } %r
}

define { ptr, { double, i8 } } @test_load_nested(ptr %p, ptr %dp) noinline {
entry:
  %r = call { ptr, { double, i8 } } (...) @__enzyme_fwddiff_nested(ptr @load_nested_ptr_struct, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { ptr, { double, i8 } } %r
}

define [2 x { double, i8 }] @test_load_array(ptr %p, ptr %dp) noinline {
entry:
  %r = call [2 x { double, i8 }] (...) @__enzyme_fwddiff_arr(ptr @load_array_struct, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret [2 x { double, i8 }] %r
}

define { double, i64 } @test_load_packed_i128(ptr %p, ptr %dp) noinline {
entry:
  %r = call { double, i64 } (...) @__enzyme_fwddiff_di64(ptr @load_packed_i128, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { double, i64 } %r
}

define { double, i64 } @test_load_mixed_v2i64(ptr %p, ptr %dp) noinline {
entry:
  %r = call { double, i64 } (...) @__enzyme_fwddiff_di64(ptr @load_mixed_v2i64, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { double, i64 } %r
}

define { double, i64 } @test_load_split_v4i32(ptr %p, ptr %dp) noinline {
entry:
  %r = call { double, i64 } (...) @__enzyme_fwddiff_di64(ptr @load_split_v4i32, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { double, i64 } %r
}

define { [2 x double], i8 } @test_load_struct_allfloat_array(ptr %p, ptr %dp) noinline {
entry:
  %r = call { [2 x double], i8 } (...) @__enzyme_fwddiff_a2di8(ptr @load_struct_allfloat_array, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  ret { [2 x double], i8 } %r
}

define <2 x double> @test_load_masked(ptr %p, ptr %dp, <2 x i1> %m, <2 x double> %pass, <2 x double> %dpass) noinline {
entry:
  %r = call <2 x double> (...) @__enzyme_fwddiff_v2f64(ptr @load_masked, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp, metadata !"enzyme_const", <2 x i1> %m, metadata !"enzyme_dup", <2 x double> %pass, <2 x double> %dpass)
  ret <2 x double> %r
}

define [2 x { double, i8 }] @test_load_double_i8_w2(ptr %p, ptr %dp0, ptr %dp1) noinline {
entry:
  %r = call [2 x { double, i8 }] (...) @__enzyme_fwddiff_w2(ptr @load_double_i8, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %p, ptr %dp0, ptr %dp1)
  ret [2 x { double, i8 }] %r
}

define double @load_double_i8_ret(ptr nocapture readonly %src) noinline {
entry:
  %s = load { double, i8 }, ptr %src, align 8, !invariant.load !0
  %f = extractvalue { double, i8 } %s, 0
  ret double %f
}

define double @test_load_double_i8_split(ptr %p, ptr %dp) noinline {
entry:
  %aug = call { ptr, double } (...) @__enzyme_augmentfwd_f64(ptr @load_double_i8_ret, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp)
  %t = extractvalue { ptr, double } %aug, 0
  %r = call double (...) @__enzyme_fwdsplit_f64(ptr @load_double_i8_ret, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %p, ptr %dp, ptr %t)
  ret double %r
}

define i32 @main() {
entry:
  ; 1. { double, i8 } active vs runtime-inactive (Enzyme.jl#4441)
  %s = alloca { double, i8 }, align 8
  %ds = alloca { double, i8 }, align 8
  store { double, i8 } { double 1.000000e+02, i8 1 }, ptr %s, align 8
  store { double, i8 } { double 7.000000e+00, i8 1 }, ptr %ds, align 8
  %inact_di8 = call { double, i8 } @test_load_double_i8(ptr %s, ptr %s)
  %inact_f = extractvalue { double, i8 } %inact_di8, 0
  %inact_b = extractvalue { double, i8 } %inact_di8, 1
  %ok1 = fcmp oeq double %inact_f, 0.000000e+00
  %ok2 = icmp eq i8 %inact_b, 1
  %act_di8 = call { double, i8 } @test_load_double_i8(ptr %s, ptr %ds)
  %act_f = extractvalue { double, i8 } %act_di8, 0
  %ok3 = fcmp oeq double %act_f, 7.000000e+00

  ; 2. Nested { ptr, { double, i8 } }: pointer preserved, inner float zeroed
  %ns = alloca { ptr, { double, i8 } }, align 8
  %ns0 = insertvalue { ptr, { double, i8 } } undef, ptr %s, 0
  %ns1 = insertvalue { ptr, { double, i8 } } %ns0, { double, i8 } { double 4.200000e+01, i8 1 }, 1
  store { ptr, { double, i8 } } %ns1, ptr %ns, align 8
  %inact_ns = call { ptr, { double, i8 } } @test_load_nested(ptr %ns, ptr %ns)
  %ns_ptr = extractvalue { ptr, { double, i8 } } %inact_ns, 0
  %ns_flt = extractvalue { ptr, { double, i8 } } %inact_ns, 1, 0
  %ok4 = icmp eq ptr %ns_ptr, %s
  %ok5 = fcmp oeq double %ns_flt, 0.000000e+00

  ; 3. [2 x { double, i8 }]: both elements' floats zeroed when inactive
  %arr = alloca [2 x { double, i8 }], align 8
  store [2 x { double, i8 }] [{ double, i8 } { double 1.000000e+01, i8 1 }, { double, i8 } { double 2.000000e+01, i8 0 }], ptr %arr, align 8
  %inact_arr = call [2 x { double, i8 }] @test_load_array(ptr %arr, ptr %arr)
  %arr_f0 = extractvalue [2 x { double, i8 }] %inact_arr, 0, 0
  %arr_f1 = extractvalue [2 x { double, i8 }] %inact_arr, 1, 0
  %ok6 = fcmp oeq double %arr_f0, 0.000000e+00
  %ok7 = fcmp oeq double %arr_f1, 0.000000e+00

  ; 4. Packed i128 and mixed <2 x i64>: float lane zeroed, integer lane preserved
  %di64 = alloca { double, i64 }, align 16
  store { double, i64 } { double 5.500000e+01, i64 99 }, ptr %di64, align 16
  %inact_i128 = call { double, i64 } @test_load_packed_i128(ptr %di64, ptr %di64)
  %i128_f = extractvalue { double, i64 } %inact_i128, 0
  %i128_i = extractvalue { double, i64 } %inact_i128, 1
  %ok8 = fcmp oeq double %i128_f, 0.000000e+00
  %ok9 = icmp eq i64 %i128_i, 99
  %inact_v2 = call { double, i64 } @test_load_mixed_v2i64(ptr %di64, ptr %di64)
  %v2_f = extractvalue { double, i64 } %inact_v2, 0
  %v2_i = extractvalue { double, i64 } %inact_v2, 1
  %ok10 = fcmp oeq double %v2_f, 0.000000e+00
  %ok11 = icmp eq i64 %v2_i, 99

  ; 5. Masked load: masked-on lane zeroed, masked-off lane keeps dpass
  %vec = alloca <2 x double>, align 16
  store <2 x double> <double 1.000000e+02, double 2.000000e+02>, ptr %vec, align 16
  %inact_m = call <2 x double> @test_load_masked(ptr %vec, ptr %vec, <2 x i1> <i1 true, i1 false>, <2 x double> <double 3.000000e+00, double 4.000000e+00>, <2 x double> <double 5.000000e+00, double 6.000000e+00>)
  %m0 = extractelement <2 x double> %inact_m, i32 0
  %m1 = extractelement <2 x double> %inact_m, i32 1
  %ok12 = fcmp oeq double %m0, 0.000000e+00
  %ok13 = fcmp oeq double %m1, 6.000000e+00

  ; 6. Batch width=2: lane 0 inactive, lane 1 active
  %w2 = call [2 x { double, i8 }] @test_load_double_i8_w2(ptr %s, ptr %s, ptr %ds)
  %w2_0 = extractvalue [2 x { double, i8 }] %w2, 0, 0
  %w2_1 = extractvalue [2 x { double, i8 }] %w2, 1, 0
  %ok14 = fcmp oeq double %w2_0, 0.000000e+00
  %ok15 = fcmp oeq double %w2_1, 7.000000e+00

  ; 7. ForwardModeSplit: inactive load zeroes float
  %sp_f = call double @test_load_double_i8_split(ptr %s, ptr %s)
  %ok16 = fcmp oeq double %sp_f, 0.000000e+00

  ; 8. Split <4 x i32> spanning an 8-byte double: both low i32 lanes zeroed
  %inact_v4 = call { double, i64 } @test_load_split_v4i32(ptr %di64, ptr %di64)
  %v4_f = extractvalue { double, i64 } %inact_v4, 0
  %v4_i = extractvalue { double, i64 } %inact_v4, 1
  %ok17 = fcmp oeq double %v4_f, 0.000000e+00
  %ok18 = icmp eq i64 %v4_i, 99

  ; 9. { [2 x double], i8 }: entire [2 x double] field zeroed, i8 preserved
  %a2s = alloca { [2 x double], i8 }, align 8
  store { [2 x double], i8 } { [2 x double] [double 1.500000e+00, double 2.500000e+00], i8 7 }, ptr %a2s, align 8
  %inact_a2 = call { [2 x double], i8 } @test_load_struct_allfloat_array(ptr %a2s, ptr %a2s)
  %a2_f0 = extractvalue { [2 x double], i8 } %inact_a2, 0, 0
  %a2_f1 = extractvalue { [2 x double], i8 } %inact_a2, 0, 1
  %a2_b = extractvalue { [2 x double], i8 } %inact_a2, 1
  %ok19 = fcmp oeq double %a2_f0, 0.000000e+00
  %ok20 = fcmp oeq double %a2_f1, 0.000000e+00
  %ok21 = icmp eq i8 %a2_b, 7

  %a1 = and i1 %ok1, %ok2
  %a2 = and i1 %a1, %ok3
  %a3 = and i1 %a2, %ok4
  %a4 = and i1 %a3, %ok5
  %a5 = and i1 %a4, %ok6
  %a6 = and i1 %a5, %ok7
  %a7 = and i1 %a6, %ok8
  %a8 = and i1 %a7, %ok9
  %a9 = and i1 %a8, %ok10
  %a10 = and i1 %a9, %ok11
  %a11 = and i1 %a10, %ok12
  %a12 = and i1 %a11, %ok13
  %a13 = and i1 %a12, %ok14
  %a14 = and i1 %a13, %ok15
  %a15 = and i1 %a14, %ok16
  %a16 = and i1 %a15, %ok17
  %a17 = and i1 %a16, %ok18
  %a18 = and i1 %a17, %ok19
  %a19 = and i1 %a18, %ok20
  %all = and i1 %a19, %ok21
  %ret = select i1 %all, i32 0, i32 1
  ret i32 %ret
}

; CHECK-LABEL: define internal { double, i8 } @fwddiffeload_double_i8(
; CHECK:   %"s'ipl" = load { double, i8 }, ptr %"src'", align 8
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[F0:.+]] = extractvalue { double, i8 } %"s'ipl", 0
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], double %[[F0]], double 0.000000e+00
; CHECK:   %[[INS:.+]] = insertvalue { double, i8 } %"s'ipl", double %[[SEL]], 0
; CHECK:   ret { double, i8 } %[[INS]]

; CHECK-LABEL: define internal { ptr, { double, i8 } } @fwddiffeload_nested_ptr_struct(
; CHECK:   %"s'ipl" = load { ptr, { double, i8 } }, ptr %"src'", align 8
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[INNER:.+]] = extractvalue { ptr, { double, i8 } } %"s'ipl", 1
; CHECK:   %[[F0:.+]] = extractvalue { double, i8 } %[[INNER]], 0
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], double %[[F0]], double 0.000000e+00
; CHECK:   %[[INS0:.+]] = insertvalue { double, i8 } %[[INNER]], double %[[SEL]], 0
; CHECK:   %[[INS1:.+]] = insertvalue { ptr, { double, i8 } } %"s'ipl", { double, i8 } %[[INS0]], 1
; CHECK:   ret { ptr, { double, i8 } } %[[INS1]]

; CHECK-LABEL: define internal [2 x { double, i8 }] @fwddiffeload_array_struct(
; CHECK:   %"a'ipl" = load [2 x { double, i8 }], ptr %"src'", align 8
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[E0:.+]] = extractvalue [2 x { double, i8 }] %"a'ipl", 0
; CHECK:   %[[E0F:.+]] = extractvalue { double, i8 } %[[E0]], 0
; CHECK:   %[[S0:.+]] = select i1 %[[CMP]], double %[[E0F]], double 0.000000e+00
; CHECK:   %[[I0:.+]] = insertvalue { double, i8 } %[[E0]], double %[[S0]], 0
; CHECK:   %[[A0:.+]] = insertvalue [2 x { double, i8 }] %"a'ipl", { double, i8 } %[[I0]], 0
; CHECK:   %[[E1:.+]] = extractvalue [2 x { double, i8 }] %"a'ipl", 1
; CHECK:   %[[E1F:.+]] = extractvalue { double, i8 } %[[E1]], 0
; CHECK:   %[[S1:.+]] = select i1 %[[CMP]], double %[[E1F]], double 0.000000e+00
; CHECK:   %[[I1:.+]] = insertvalue { double, i8 } %[[E1]], double %[[S1]], 0
; CHECK:   %[[A1:.+]] = insertvalue [2 x { double, i8 }] %[[A0]], { double, i8 } %[[I1]], 1
; CHECK:   ret [2 x { double, i8 }] %[[A1]]

; CHECK-LABEL: define internal { double, i64 } @fwddiffeload_packed_i128(
; CHECK:   %"raw'ipl" = load i128, ptr %"src'", align 16
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[MASKED:.+]] = and i128 %"raw'ipl", -18446744073709551616
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], i128 %"raw'ipl", i128 %[[MASKED]]
; CHECK:   trunc i128 %[[SEL]] to i64

; CHECK-LABEL: define internal { double, i64 } @fwddiffeload_mixed_v2i64(
; CHECK:   %"v'ipl" = load <2 x i64>, ptr %"src'", align 16
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[LANE0:.+]] = extractelement <2 x i64> %"v'ipl", i64 0
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], i64 %[[LANE0]], i64 0
; CHECK:   %[[INS:.+]] = insertelement <2 x i64> %"v'ipl", i64 %[[SEL]], i64 0
; CHECK:   extractelement <2 x i64> %[[INS]], i32 0

; CHECK-LABEL: define internal { double, i64 } @fwddiffeload_split_v4i32(
; CHECK:   %"v'ipl" = load <4 x i32>, ptr %"src'", align 16
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[L0:.+]] = extractelement <4 x i32> %"v'ipl", i64 0
; CHECK:   %[[S0:.+]] = select i1 %[[CMP]], i32 %[[L0]], i32 0
; CHECK:   %[[I0:.+]] = insertelement <4 x i32> %"v'ipl", i32 %[[S0]], i64 0
; CHECK:   %[[L1:.+]] = extractelement <4 x i32> %"v'ipl", i64 1
; CHECK:   %[[S1:.+]] = select i1 %[[CMP]], i32 %[[L1]], i32 0
; CHECK:   %[[I1:.+]] = insertelement <4 x i32> %[[I0]], i32 %[[S1]], i64 1
; CHECK:   bitcast <4 x i32> %[[I1]] to <2 x i64>

; CHECK-LABEL: define internal { [2 x double], i8 } @fwddiffeload_struct_allfloat_array(
; CHECK:   %"s'ipl" = load { [2 x double], i8 }, ptr %"src'", align 8
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[ARR:.+]] = extractvalue { [2 x double], i8 } %"s'ipl", 0
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], [2 x double] %[[ARR]], [2 x double] zeroinitializer
; CHECK:   %[[INS:.+]] = insertvalue { [2 x double], i8 } %"s'ipl", [2 x double] %[[SEL]], 0
; CHECK:   ret { [2 x double], i8 } %[[INS]]

; CHECK-LABEL: define internal <2 x double> @fwddiffeload_masked(
; CHECK:   %[[LOAD:.+]] = call {{.*}}<2 x double> @llvm.masked.load.v2f64.p0(ptr %"p'", i32 8, <2 x i1> %m, <2 x double> %"pass'")
; CHECK:   %[[CMP:.+]] = icmp ne ptr %p, %"p'"
; CHECK:   %[[INACT:.+]] = select <2 x i1> %m, <2 x double> zeroinitializer, <2 x double> %[[LOAD]]
; CHECK:   %[[RES:.+]] = select i1 %[[CMP]], <2 x double> %[[LOAD]], <2 x double> %[[INACT]]
; CHECK:   ret <2 x double> %[[RES]]

; CHECK-LABEL: define internal [2 x { double, i8 }] @fwddiffe2load_double_i8(
; CHECK:   %[[C0:.+]] = icmp ne ptr %src, %{{.+}}
; CHECK:   select i1 %[[C0]], double %{{.+}}, double 0.000000e+00
; CHECK:   %[[C1:.+]] = icmp ne ptr %src, %{{.+}}
; CHECK:   select i1 %[[C1]], double %{{.+}}, double 0.000000e+00

; CHECK-LABEL: define internal double @fwddiffeload_double_i8_ret(
; CHECK:   %"s'ipl" = load { double, i8 }, ptr %"src'", align 8
; CHECK:   %[[CMP:.+]] = icmp ne ptr %src, %"src'"
; CHECK:   %[[F0:.+]] = extractvalue { double, i8 } %"s'ipl", 0
; CHECK:   %[[SEL:.+]] = select i1 %[[CMP]], double %[[F0]], double 0.000000e+00
; CHECK:   ret double %[[SEL]]

!0 = !{}
