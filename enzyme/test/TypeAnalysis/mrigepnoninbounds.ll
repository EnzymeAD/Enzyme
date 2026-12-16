; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_alloca -o /dev/null | FileCheck %s --check-prefix=ALLOCA; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_alloca -S -o /dev/null | FileCheck %s --check-prefix=ALLOCA
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_inbounds_alloca -o /dev/null | FileCheck %s --check-prefix=IBALLOCA; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_inbounds_alloca -S -o /dev/null | FileCheck %s --check-prefix=IBALLOCA
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_global -o /dev/null | FileCheck %s --check-prefix=GLOBAL; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_global -S -o /dev/null | FileCheck %s --check-prefix=GLOBAL
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_deref -o /dev/null | FileCheck %s --check-prefix=DEREF; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_deref -S -o /dev/null | FileCheck %s --check-prefix=DEREF
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_nullable_arg -o /dev/null | FileCheck %s --check-prefix=ARG; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_nullable_arg -S -o /dev/null | FileCheck %s --check-prefix=ARG
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_nonnull_arg -o /dev/null | FileCheck %s --check-prefix=NONNULL; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_nonnull_arg -S -o /dev/null | FileCheck %s --check-prefix=NONNULL
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_extweak -o /dev/null | FileCheck %s --check-prefix=EXTWEAK; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_extweak -S -o /dev/null | FileCheck %s --check-prefix=EXTWEAK
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_noninbounds_alloca -o /dev/null | FileCheck %s --check-prefix=NONIB; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_noninbounds_alloca -S -o /dev/null | FileCheck %s --check-prefix=NONIB
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_null -o /dev/null | FileCheck %s --check-prefix=NULL; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_null -S -o /dev/null | FileCheck %s --check-prefix=NULL
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_inttoptr -o /dev/null | FileCheck %s --check-prefix=ITP; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_inttoptr -S -o /dev/null | FileCheck %s --check-prefix=ITP
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_ta_alloca -o /dev/null | FileCheck %s --check-prefix=TA_ALLOCA; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_ta_alloca -S -o /dev/null | FileCheck %s --check-prefix=TA_ALLOCA
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=gep_ta_nullable -o /dev/null | FileCheck %s --check-prefix=TA_NULLABLE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=gep_ta_nullable -S -o /dev/null | FileCheck %s --check-prefix=TA_NULLABLE

declare ptr @get_ptr()
@g_arr = external global [4 x double]
@g_weak = extern_weak global double

; A non-inbounds GEP on an alloca base allows mustRemainInteger to treat its
; index operand as integral.
define double @gep_alloca(i1 %c) {
entry:
  %a = alloca [4 x double], align 8
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr %a, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; ALLOCA: %z = zext i1 %c to i64: {[-1]:Integer}

; An intermediate inbounds GEP preserves the non-null object guarantee.
define double @gep_inbounds_alloca(i1 %c) {
entry:
  %a = alloca [4 x double], align 8
  %s = getelementptr inbounds double, ptr %a, i64 1
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr %s, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; IBALLOCA: %z = zext i1 %c to i64: {[-1]:Integer}

; A non-extern_weak global variable is a provably non-null allocated object.
define double @gep_global(i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr @g_arr, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; GLOBAL: %z = zext i1 %c to i64: {[-1]:Integer}

; A dereferenceable(N > 0) pointer argument is a provably non-null object.
define double @gep_deref(ptr dereferenceable(8) %p, i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr %p, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; DEREF: %z = zext i1 %c to i64: {[-1]:Integer}

; A plain pointer argument may be null at runtime, so a non-inbounds GEP on it
; may carry the pointer in the index operand and mustRemainInteger must stay false.
define double @gep_nullable_arg(ptr %p, i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr %p, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; ARG: %z = zext i1 %c to i64: {[-1]:Anything}

; nonnull alone does not rule out an integer offset cast via inttoptr.
define double @gep_nonnull_arg(ptr nonnull %p, i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr %p, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; NONNULL: %z = zext i1 %c to i64: {[-1]:Anything}

; An extern_weak global can resolve to null at runtime.
define double @gep_extweak(i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr double, ptr @g_weak, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; EXTWEAK: %z = zext i1 %c to i64: {[-1]:Anything}

; A non-inbounds intermediate GEP from an alloca could cancel the pointer to null.
define double @gep_noninbounds_alloca(i64 %neg, i1 %c) {
entry:
  %a = alloca [4 x double], align 8
  %s = getelementptr i8, ptr %a, i64 %neg
  %z = zext i1 %c to i64
  %g = getelementptr i8, ptr %s, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; NONIB: %z = zext i1 %c to i64: {[-1]:Anything}

; A non-inbounds GEP on null may carry the pointer in its index operand
; (nullptr[pointer]), so mustRemainInteger must stay false.
define double @gep_null(i1 %c) {
entry:
  %z = zext i1 %c to i64
  %g = getelementptr i8, ptr null, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; NULL: %z = zext i1 %c to i64: {[-1]:Anything}

; A non-inbounds GEP on an inttoptr base may likewise carry the pointer in its
; index operand (offset[pointer]), so mustRemainInteger must stay false.
define double @gep_inttoptr(ptr %p_off, i1 %c) {
entry:
  %off = load i64, ptr %p_off, align 8
  %base = inttoptr i64 %off to ptr
  %z = zext i1 %c to i64
  %g = getelementptr i8, ptr %base, i64 %z
  %v = load double, ptr %g, align 8
  ret double %v
}

; ITP: %z = zext i1 %c to i64: {[-1]:Anything}

; Regular visitGEPOperator also propagates Integer up to untyped indices and
; propagates pointer/pointee types through non-inbounds GEPs on provably
; non-null object bases even when mustRemainInteger is false.
define void @gep_ta_alloca(ptr %p_idx, ptr %out) {
entry:
  %a = alloca [4 x double], align 8, !enzyme_type !0
  %idx = load i64, ptr %p_idx, align 8
  store i64 %idx, ptr %out, align 8
  %g = getelementptr i8, ptr %a, i64 %idx
  ret void
}

; TA_ALLOCA: %idx = load i64, ptr %p_idx, align 8: {[-1]:Integer}
; TA_ALLOCA: %g = getelementptr i8, ptr %a, i64 %idx: {[-1]:Pointer, [-1,-1]:Float@double}

; A plain nullable pointer base does not propagate Integer to an untyped index
; or pointee type across a non-inbounds GEP.
define void @gep_ta_nullable(ptr %p_idx, ptr %out) {
entry:
  %p = call ptr @get_ptr(), !enzyme_type !0
  %idx = load i64, ptr %p_idx, align 8
  store i64 %idx, ptr %out, align 8
  %g = getelementptr i8, ptr %p, i64 %idx
  ret void
}

; TA_NULLABLE: %idx = load i64, ptr %p_idx, align 8: {}
; TA_NULLABLE: %g = getelementptr i8, ptr %p, i64 %idx: {}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 -1, !2}
!2 = !{!"Float@double"}
