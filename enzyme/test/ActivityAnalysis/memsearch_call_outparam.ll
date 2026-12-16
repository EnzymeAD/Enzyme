; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=const_outparam -o /dev/null | FileCheck %s --check-prefix=CONST; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=const_outparam -S -o /dev/null | FileCheck %s --check-prefix=CONST
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=writeonly_active_scalar -o /dev/null | FileCheck %s --check-prefix=SCALAR; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=writeonly_active_scalar -S -o /dev/null | FileCheck %s --check-prefix=SCALAR
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=captured_readnone_ptr -o /dev/null | FileCheck %s --check-prefix=CAPTURED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=captured_readnone_ptr -S -o /dev/null | FileCheck %s --check-prefix=CAPTURED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=forced_active_outparam -o /dev/null | FileCheck %s --check-prefix=FORCED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=forced_active_outparam -S -o /dev/null | FileCheck %s --check-prefix=FORCED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=mpi_recv_writeonly -activity-analysis-inactive-args -o /dev/null | FileCheck %s --check-prefix=MPI; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=mpi_recv_writeonly -activity-analysis-inactive-args -S -o /dev/null | FileCheck %s --check-prefix=MPI
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=overwrite_active_with_const_call -o /dev/null | FileCheck %s --check-prefix=OVERWRITE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=overwrite_active_with_const_call -S -o /dev/null | FileCheck %s --check-prefix=OVERWRITE
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=indirect_active_callee -o /dev/null | FileCheck %s --check-prefix=INDIRECT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=indirect_active_callee -S -o /dev/null | FileCheck %s --check-prefix=INDIRECT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme-global-activity -print-activity-analysis -activity-analysis-func=const_outparam -o /dev/null | FileCheck %s --check-prefix=GLOBALACT; fi
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-global-activity -passes="print-activity-analysis" -activity-analysis-func=const_outparam -S -o /dev/null | FileCheck %s --check-prefix=GLOBALACT
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=forced_active_metadata_outparam -o /dev/null | FileCheck %s --check-prefix=FORCEDMD; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=forced_active_metadata_outparam -S -o /dev/null | FileCheck %s --check-prefix=FORCEDMD
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=two_outparams_mixed -o /dev/null | FileCheck %s --check-prefix=MIXED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=two_outparams_mixed -S -o /dev/null | FileCheck %s --check-prefix=MIXED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=aliased_out_and_in -o /dev/null | FileCheck %s --check-prefix=ALIASED; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=aliased_out_and_in -S -o /dev/null | FileCheck %s --check-prefix=ALIASED
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=outparam_returned_ptr -activity-analysis-inactive-args -activity-analysis-duplicated-ret -o /dev/null | FileCheck %s --check-prefix=RETPTRDUP; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=outparam_returned_ptr -activity-analysis-inactive-args -activity-analysis-duplicated-ret -S -o /dev/null | FileCheck %s --check-prefix=RETPTRDUP
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=outparam_returned_ptr -activity-analysis-inactive-args -o /dev/null | FileCheck %s --check-prefix=RETPTRCONST; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=outparam_returned_ptr -activity-analysis-inactive-args -S -o /dev/null | FileCheck %s --check-prefix=RETPTRCONST
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=inactive_call_returned_ptr -activity-analysis-inactive-args -activity-analysis-duplicated-ret -o /dev/null | FileCheck %s --check-prefix=INACTIVERET; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=inactive_call_returned_ptr -activity-analysis-inactive-args -activity-analysis-duplicated-ret -S -o /dev/null | FileCheck %s --check-prefix=INACTIVERET
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-activity-analysis -activity-analysis-func=outparam_scalar_into_dup_struct -activity-analysis-duplicated-ret -o /dev/null | FileCheck %s --check-prefix=SCALARDUP; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=outparam_scalar_into_dup_struct -activity-analysis-duplicated-ret -S -o /dev/null | FileCheck %s --check-prefix=SCALARDUP

@const_tree = external global i8

declare noalias ptr @malloc(i64)
declare void @eval_const(ptr noalias nocapture writeonly sret({ ptr, i8 }), ptr noalias nocapture writeonly "enzymejl_returnRoots"="1", ptr nocapture readonly)
declare void @write_scalar(ptr nocapture writeonly, double) #0
declare void @store_captured_ptr(ptr nocapture writeonly, ptr readnone)
declare void @forced_active_write(ptr nocapture writeonly) "enzyme_active"
declare i32 @MPI_Recv(ptr nocapture writeonly, i32, ptr, i32, i32, ptr, ptr)
declare void @write_zero(ptr nocapture writeonly)
declare void @write_two_zeros(ptr nocapture writeonly, ptr nocapture writeonly)
declare void @copy_shifted(ptr nocapture writeonly, ptr nocapture readonly)
declare void @make_struct(ptr nocapture writeonly sret({ ptr, float }), ptr nocapture readonly)
declare void @inactive_make_struct(ptr nocapture writeonly sret({ ptr, float }), ptr nocapture readonly) "enzyme_inactive"

; Case 1: Local returnRoots/sret buffers passed to a call with only constant
; readable inputs. Breaking the self-cycle on %roots should prove %roots,
; %sret, and @eval_const constant.
define double @const_outparam(ptr %active_out) {
entry:
  %sret = alloca { ptr, i8 }, align 8
  %roots = call noalias ptr @malloc(i64 8)
  store ptr null, ptr %roots, align 8
  call void @eval_const(ptr noalias nocapture writeonly sret({ ptr, i8 }) %sret, ptr noalias nocapture writeonly "enzymejl_returnRoots"="1" %roots, ptr @const_tree)
  %arr = load ptr, ptr %roots, align 8
  %val = load double, ptr %arr, align 8
  store double %val, ptr %active_out, align 8
  ret double %val
}

; Case 2 (soundness): A writeonly function taking an active scalar still writes
; an active value into its nocapture writeonly out-parameter.
define double @writeonly_active_scalar(double %x) {
entry:
  %buf = alloca double, align 8
  call void @write_scalar(ptr nocapture writeonly %buf, double %x)
  %v = load double, ptr %buf, align 8
  ret double %v
}

; Case 3 (soundness): A readnone (but NOT nocapture) active pointer argument
; may have its address stored into the out-parameter.
define double @captured_readnone_ptr(ptr %active_ptr) {
entry:
  %buf = alloca ptr, align 8
  call void @store_captured_ptr(ptr nocapture writeonly %buf, ptr readnone %active_ptr)
  %p = load ptr, ptr %buf, align 8
  %v = load double, ptr %p, align 8
  ret double %v
}

; Case 4 (soundness): "enzyme_active" overrides out-parameter skipping.
define double @forced_active_outparam(double %x) {
entry:
  %buf = alloca double, align 8
  call void @forced_active_write(ptr nocapture writeonly %buf)
  %v = load double, ptr %buf, align 8
  %r = fadd double %v, %x
  ret double %r
}

; Case 5 (soundness): MPI_Recv may write active data from another rank into a
; nocapture writeonly buffer even when all other arguments are constant.
define double @mpi_recv_writeonly(ptr %dtype, ptr %comm, ptr %status) {
entry:
  %buf = alloca double, align 8
  %rc = call i32 @MPI_Recv(ptr nocapture writeonly %buf, i32 1, ptr %dtype, i32 0, i32 0, ptr %comm, ptr %status)
  %v = load double, ptr %buf, align 8
  ret double %v
}

; Case 6 (soundness): A constant writeonly call that overwrites an active buffer
; must still keep the buffer active and remain an active store (potentialStore).
define double @overwrite_active_with_const_call(i1 %cond, double %x) {
entry:
  %buf = alloca double, align 8
  store double %x, ptr %buf, align 8
  br i1 %cond, label %clobber, label %done

clobber:
  call void @write_zero(ptr nocapture writeonly %buf)
  br label %done

done:
  %v = load double, ptr %buf, align 8
  ret double %v
}

; Case 7 (soundness): An indirect call through a potentially active function
; pointer cannot be assumed to store only constants into its out-parameter.
define double @indirect_active_callee(ptr %fn_slot) {
entry:
  %buf = alloca double, align 8
  %fn = load ptr, ptr %fn_slot, align 8
  call void %fn(ptr nocapture writeonly %buf)
  %v = load double, ptr %buf, align 8
  ret double %v
}

; Case 8 (soundness): !enzyme_active metadata overrides out-parameter skipping.
define double @forced_active_metadata_outparam(double %x) {
entry:
  %buf = alloca double, align 8
  call void @write_zero(ptr nocapture writeonly %buf), !enzyme_active !0
  %v = load double, ptr %buf, align 8
  %r = fadd double %v, %x
  ret double %r
}

; Case 9 (soundness): Two out-parameters where one is constant and one is
; active. Proving %const_buf constant must not mark @write_two_zeros constant.
define double @two_outparams_mixed(i1 %cond, double %x) {
entry:
  %const_buf = alloca double, align 8
  %active_buf = alloca double, align 8
  store double %x, ptr %active_buf, align 8
  br i1 %cond, label %clobber, label %done

clobber:
  call void @write_two_zeros(ptr nocapture writeonly %const_buf, ptr nocapture writeonly %active_buf)
  br label %done

done:
  %v1 = load double, ptr %const_buf, align 8
  %v2 = load double, ptr %active_buf, align 8
  %r = fadd double %v1, %v2
  ret double %r
}

; Case 10 (soundness): Skipping a nocapture writeonly out-parameter must not
; treat an aliased readable argument derived from the same base as constant.
define double @aliased_out_and_in(double %x) {
entry:
  %buf = alloca [2 x double], align 8
  %p0 = getelementptr inbounds [2 x double], ptr %buf, i64 0, i64 0
  %p1 = getelementptr inbounds [2 x double], ptr %buf, i64 0, i64 1
  store double %x, ptr %p1, align 8
  call void @copy_shifted(ptr nocapture writeonly %p0, ptr nocapture readonly %p1)
  %v = load double, ptr %p0, align 8
  ret double %v
}

; Case 11 (soundness): A pointer loaded from a nocapture writeonly sret slot
; and returned in a duplicated return requires the sret slot and callee to stay
; active so the callee allocates a shadow pointer (even with constant inputs).
; With a constant return (Case 12), the sret slot and callee remain constant.
define { ptr, float } @outparam_returned_ptr(ptr %const_x) {
entry:
  %innersret = alloca { ptr, float }, align 8
  call void @make_struct(ptr nocapture writeonly sret({ ptr, float }) %innersret, ptr nocapture readonly %const_x)
  %p = load ptr, ptr %innersret, align 8
  %fslot = getelementptr inbounds { ptr, float }, ptr %innersret, i64 0, i32 1
  %f = load float, ptr %fslot, align 4
  %s0 = insertvalue { ptr, float } poison, ptr %p, 0
  %s1 = insertvalue { ptr, float } %s0, float %f, 1
  ret { ptr, float } %s1
}

; Case 13 (soundness): An enzyme_inactive callee is not a differentiable writer
; (no potentialStore), so the sret slot stays constant even when returned.
define { ptr, float } @inactive_call_returned_ptr(ptr %const_x) {
entry:
  %innersret = alloca { ptr, float }, align 8
  call void @inactive_make_struct(ptr nocapture writeonly sret({ ptr, float }) %innersret, ptr nocapture readonly %const_x)
  %p = load ptr, ptr %innersret, align 8
  %fslot = getelementptr inbounds { ptr, float }, ptr %innersret, i64 0, i32 1
  %f = load float, ptr %fslot, align 4
  %s0 = insertvalue { ptr, float } poison, ptr %p, 0
  %s1 = insertvalue { ptr, float } %s0, float %f, 1
  ret { ptr, float } %s1
}

; Case 14 (precision): Returning a duplicated struct whose pointer field comes
; from elsewhere, while only a scalar float loaded through the sret pointer is
; inserted, keeps the sret slot and callee constant.
define { ptr, float } @outparam_scalar_into_dup_struct(ptr %active_p) {
entry:
  %innersret = alloca { ptr, float }, align 8
  call void @make_struct(ptr nocapture writeonly sret({ ptr, float }) %innersret, ptr nocapture readonly @const_tree)
  %p = load ptr, ptr %innersret, align 8
  %v = load float, ptr %p, align 4
  %v2 = fadd float %v, 1.0
  %s0 = insertvalue { ptr, float } poison, ptr %active_p, 0
  %s1 = insertvalue { ptr, float } %s0, float %v2, 1
  ret { ptr, float } %s1
}

attributes #0 = { writeonly }
!0 = !{}

; CONST: %sret = alloca { ptr, i8 }, align 8: icv:1 ici:1
; CONST: %roots = call noalias ptr @malloc(i64 8): icv:1 ici:1
; CONST: call void @eval_const({{.*}} %sret, {{.*}} %roots, ptr @const_tree): icv:1 ici:1
; CONST: %val = load double, ptr %arr, align 8: icv:1 ici:1

; SCALAR: %buf = alloca double, align 8: icv:0 ici:1
; SCALAR: call void @write_scalar({{.*}} %buf, double %x): icv:1 ici:0
; SCALAR: %v = load double, ptr %buf, align 8: icv:0 ici:0

; CAPTURED: %buf = alloca ptr, align 8: icv:0 ici:1
; CAPTURED: call void @store_captured_ptr({{.*}} %buf, ptr readnone %active_ptr): icv:1 ici:0
; CAPTURED: %v = load double, ptr %p, align 8: icv:0 ici:0

; FORCED: %buf = alloca double, align 8: icv:0 ici:1
; FORCED: call void @forced_active_write({{.*}} %buf): icv:1 ici:0

; MPI: %buf = alloca double, align 8: icv:0 ici:1
; MPI: %rc = call i32 @MPI_Recv({{.*}} %buf, i32 1, ptr %dtype, i32 0, i32 0, ptr %comm, ptr %status): icv:1 ici:0

; OVERWRITE: %buf = alloca double, align 8: icv:0 ici:1
; OVERWRITE: call void @write_zero({{.*}} %buf): icv:1 ici:0

; INDIRECT: %buf = alloca double, align 8: icv:0 ici:1
; INDIRECT: call void %fn({{.*}} %buf): icv:1 ici:0

; GLOBALACT: %roots = call noalias ptr @malloc(i64 8): icv:0 ici:1
; GLOBALACT: call void @eval_const({{.*}} %sret, {{.*}} %roots, ptr @const_tree): icv:1 ici:0

; FORCEDMD: %buf = alloca double, align 8: icv:0 ici:1
; FORCEDMD: call void @write_zero({{.*}} %buf), !enzyme_active !0: icv:1 ici:0

; MIXED: %const_buf = alloca double, align 8: icv:1 ici:1
; MIXED: %active_buf = alloca double, align 8: icv:0 ici:1
; MIXED: call void @write_two_zeros({{.*}} %const_buf, {{.*}} %active_buf): icv:1 ici:0

; ALIASED: %buf = alloca [2 x double], align 8: icv:0 ici:1
; ALIASED: %p0 = getelementptr inbounds [2 x double], ptr %buf, i64 0, i64 0: icv:0 ici:1
; ALIASED: call void @copy_shifted({{.*}} %p0, {{.*}} %p1): icv:1 ici:0
; ALIASED: %v = load double, ptr %p0, align 8: icv:0 ici:0

; RETPTRDUP: %innersret = alloca { ptr, float }, align 8: icv:0 ici:1
; RETPTRDUP: call void @make_struct({{.*}} %innersret, {{.*}} %const_x): icv:1 ici:0
; RETPTRDUP: %p = load ptr, ptr %innersret, align 8: icv:0 ici:{{[01]}}

; RETPTRCONST: %innersret = alloca { ptr, float }, align 8: icv:1 ici:1
; RETPTRCONST: call void @make_struct({{.*}} %innersret, {{.*}} %const_x): icv:1 ici:1
; RETPTRCONST: %p = load ptr, ptr %innersret, align 8: icv:1 ici:1

; INACTIVERET: %innersret = alloca { ptr, float }, align 8: icv:1 ici:1
; INACTIVERET: call void @inactive_make_struct({{.*}} %innersret, {{.*}} %const_x): icv:1 ici:1
; INACTIVERET: %p = load ptr, ptr %innersret, align 8: icv:1 ici:1

; SCALARDUP: %innersret = alloca { ptr, float }, align 8: icv:1 ici:1
; SCALARDUP: call void @make_struct({{.*}} %innersret, {{.*}} @const_tree): icv:1 ici:1
; SCALARDUP: %p = load ptr, ptr %innersret, align 8: icv:1 ici:1
; SCALARDUP: %v = load float, ptr %p, align 4: icv:1 ici:1
; SCALARDUP: %v2 = fadd float %v, 1.000000e+00: icv:1 ici:1
