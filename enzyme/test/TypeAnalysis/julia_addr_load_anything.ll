; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=load_ptr_from_null -enzyme-julia-addr-load -S -o /dev/null | FileCheck %s --check-prefix=PTR; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=caller_struct -enzyme-julia-addr-load -S -o /dev/null | FileCheck %s --check-prefix=STRUCT; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=mixed_struct_field_anything -enzyme-julia-addr-load -S -o /dev/null | FileCheck %s --check-prefix=MIXED; fi

; With -enzyme-julia-addr-load, AugmentWithJuliaObjectType forces Julia pointer
; entries to Pointer in getAnalysis. updateAnalysis must clamp incoming
; Anything at Julia pointer offsets to Pointer before checkedOrIn; otherwise
; propagating Anything into a Julia pointer oscillates indefinitely between
; Anything (in updateAnalysis) and Pointer (in getAnalysis).

declare ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10), ptr)

define double @load_ptr_from_null(double %x) {
entry:
  %p = addrspacecast ptr addrspace(10) null to ptr addrspace(11)
  %data = load ptr, ptr addrspace(11) %p, align 8
  %p8 = getelementptr inbounds i8, ptr addrspace(11) %p, i64 8
  %mem = load ptr addrspace(10), ptr addrspace(11) %p8, align 8
  %loaded = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  %gep = getelementptr inbounds i8, ptr addrspace(13) %loaded, i64 8
  %v = load i64, ptr addrspace(13) %gep, align 8
  %f = sitofp i64 %v to double
  %r = fmul double %x, %f
  ret double %r
}

define double @callee_struct(ptr addrspace(10) %arg, double %x) {
entry:
  %p = addrspacecast ptr addrspace(10) %arg to ptr addrspace(11)
  %s = load { i64, ptr addrspace(10) }, ptr addrspace(11) %p, align 8
  %mem = extractvalue { i64, ptr addrspace(10) } %s, 1
  %data = load ptr, ptr addrspace(11) %p, align 8
  %loaded = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data)
  %v = load i64, ptr addrspace(13) %loaded, align 8
  %f = sitofp i64 %v to double
  %r = fmul double %x, %f
  ret double %r
}

define double @caller_struct(double %x) {
entry:
  %r = call double @callee_struct(ptr addrspace(10) null, double %x)
  ret double %r
}

define double @mixed_struct_field_anything(i64 %n, double %x) {
entry:
  %s0 = insertvalue { i64, ptr addrspace(10) } undef, i64 %n, 0
  %p = extractvalue { i64, ptr addrspace(10) } %s0, 1
  %p11 = addrspacecast ptr addrspace(10) %p to ptr addrspace(11)
  %v = load i64, ptr addrspace(11) %p11, align 8
  %sum = add i64 %v, %n
  %f = sitofp i64 %sum to double
  %r = fmul double %x, %f
  ret double %r
}

; PTR: load_ptr_from_null - {[-1]:Float@double} |{[-1]:Float@double}:{}
; PTR:   %mem = load ptr addrspace(10), ptr addrspace(11) %p8, align 8: {[-1]:Pointer}
; PTR:   %loaded = call ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %mem, ptr %data): {[-1]:Pointer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}

; STRUCT: caller_struct - {[-1]:Float@double} |{[-1]:Float@double}:{}
; STRUCT:   %r = call double @callee_struct(ptr addrspace(10) null, double %x): {[-1]:Float@double}

; MIXED: mixed_struct_field_anything - {[-1]:Float@double} |{[-1]:Integer}:{} {[-1]:Float@double}:{}
; MIXED:   %s0 = insertvalue { i64, ptr addrspace(10) } undef, i64 %n, 0: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer, [8]:Pointer, [8,0]:Integer, [8,1]:Integer, [8,2]:Integer, [8,3]:Integer, [8,4]:Integer, [8,5]:Integer, [8,6]:Integer, [8,7]:Integer
; MIXED:   %p = extractvalue { i64, ptr addrspace(10) } %s0, 1: {[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer}
