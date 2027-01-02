; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s; fi

; Reduced from the module that Enzyme.jl makes for EnzymeAD/Enzyme.jl#4286:
;
;   struct T{N}; data::Vector{ComplexF64}; dims::NTuple{N, Int}; end
;   mydot(a::T, b::T) = dot(a.data, b.data)
;   mix(xe, re) = T(xe.data, re.dims)
;   @noinline products(x, r) = mydot.(mix.(x, r), x)
;   total(x, r) = real(sum(products(x, r)))
;
; Julia passes `a` to mydot in the stack buffer %"new::T", which holds a
; placeholder for the pointer and the bits of `dims`, copied from the inactive
; `r`. All that is stored into the buffer is inactive, so it is constant and
; has no shadow. Activity analysis used to show only the destination of the
; copy constant and left the buffer active, so that the buffer got a zeroed
; shadow into which the copy of `dims` was not done.

; CHECK: define internal fastcc {{.*}} @augmented_julia_products_783(
; CHECK-NOT: "new::T'mi"
; CHECK: %"new::T" = tail call {{.*}}ptr @malloc(i64 32)
; CHECK-NOT: "new::T'mi"
; CHECK: define internal fastcc void @diffejulia_products_783(

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

define "enzyme_type"="{[-1]:Float@double}" double @julia_total_773(ptr addrspace(10) nocapture noundef nonnull readonly align 8 dereferenceable(24) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,0,-1]:Float@double, [-1,0,0,8]:Pointer, [-1,0,0,8,0]:Integer, [-1,0,0,8,1]:Integer, [-1,0,0,8,2]:Integer, [-1,0,0,8,3]:Integer, [-1,0,0,8,4]:Integer, [-1,0,0,8,5]:Integer, [-1,0,0,8,6]:Integer, [-1,0,0,8,7]:Integer, [-1,0,0,8,8]:Pointer, [-1,0,0,8,8,-1]:Float@double, [-1,0,0,16]:Integer, [-1,0,0,17]:Integer, [-1,0,0,18]:Integer, [-1,0,0,19]:Integer, [-1,0,0,20]:Integer, [-1,0,0,21]:Integer, [-1,0,0,22]:Integer, [-1,0,0,23]:Integer, [-1,0,8]:Integer, [-1,0,9]:Integer, [-1,0,10]:Integer, [-1,0,11]:Integer, [-1,0,12]:Integer, [-1,0,13]:Integer, [-1,0,14]:Integer, [-1,0,15]:Integer, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,0,24]:Integer, [-1,0,25]:Integer, [-1,0,26]:Integer, [-1,0,27]:Integer, [-1,0,28]:Integer, [-1,0,29]:Integer, [-1,0,30]:Integer, [-1,0,31]:Integer, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,0]:Pointer, [-1,8,8,0,0]:Pointer, [-1,8,8,0,0,-1]:Float@double, [-1,8,8,0,8]:Pointer, [-1,8,8,0,8,0]:Integer, [-1,8,8,0,8,1]:Integer, [-1,8,8,0,8,2]:Integer, [-1,8,8,0,8,3]:Integer, [-1,8,8,0,8,4]:Integer, [-1,8,8,0,8,5]:Integer, [-1,8,8,0,8,6]:Integer, [-1,8,8,0,8,7]:Integer, [-1,8,8,0,8,8]:Pointer, [-1,8,8,0,16]:Integer, [-1,8,8,0,17]:Integer, [-1,8,8,0,18]:Integer, [-1,8,8,0,19]:Integer, [-1,8,8,0,20]:Integer, [-1,8,8,0,21]:Integer, [-1,8,8,0,22]:Integer, [-1,8,8,0,23]:Integer, [-1,8,8,8]:Integer, [-1,8,8,9]:Integer, [-1,8,8,10]:Integer, [-1,8,8,11]:Integer, [-1,8,8,12]:Integer, [-1,8,8,13]:Integer, [-1,8,8,14]:Integer, [-1,8,8,15]:Integer, [-1,8,8,16]:Integer, [-1,8,8,17]:Integer, [-1,8,8,18]:Integer, [-1,8,8,19]:Integer, [-1,8,8,20]:Integer, [-1,8,8,21]:Integer, [-1,8,8,22]:Integer, [-1,8,8,23]:Integer, [-1,8,8,24]:Integer, [-1,8,8,25]:Integer, [-1,8,8,26]:Integer, [-1,8,8,27]:Integer, [-1,8,8,28]:Integer, [-1,8,8,29]:Integer, [-1,8,8,30]:Integer, [-1,8,8,31]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" "enzymejl_parmtype"="140532489259088" "enzymejl_parmtype_ref"="2" %"x::Array", ptr addrspace(10) nocapture noundef nonnull readonly align 8 dereferenceable(24) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,0,-1]:Float@double, [-1,0,0,8]:Pointer, [-1,0,0,8,0]:Integer, [-1,0,0,8,1]:Integer, [-1,0,0,8,2]:Integer, [-1,0,0,8,3]:Integer, [-1,0,0,8,4]:Integer, [-1,0,0,8,5]:Integer, [-1,0,0,8,6]:Integer, [-1,0,0,8,7]:Integer, [-1,0,0,8,8]:Pointer, [-1,0,0,8,8,-1]:Float@double, [-1,0,0,16]:Integer, [-1,0,0,17]:Integer, [-1,0,0,18]:Integer, [-1,0,0,19]:Integer, [-1,0,0,20]:Integer, [-1,0,0,21]:Integer, [-1,0,0,22]:Integer, [-1,0,0,23]:Integer, [-1,0,8]:Integer, [-1,0,9]:Integer, [-1,0,10]:Integer, [-1,0,11]:Integer, [-1,0,12]:Integer, [-1,0,13]:Integer, [-1,0,14]:Integer, [-1,0,15]:Integer, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,0,24]:Integer, [-1,0,25]:Integer, [-1,0,26]:Integer, [-1,0,27]:Integer, [-1,0,28]:Integer, [-1,0,29]:Integer, [-1,0,30]:Integer, [-1,0,31]:Integer, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,0]:Pointer, [-1,8,8,0,0]:Pointer, [-1,8,8,0,0,-1]:Float@double, [-1,8,8,0,8]:Pointer, [-1,8,8,0,8,0]:Integer, [-1,8,8,0,8,1]:Integer, [-1,8,8,0,8,2]:Integer, [-1,8,8,0,8,3]:Integer, [-1,8,8,0,8,4]:Integer, [-1,8,8,0,8,5]:Integer, [-1,8,8,0,8,6]:Integer, [-1,8,8,0,8,7]:Integer, [-1,8,8,0,8,8]:Pointer, [-1,8,8,0,16]:Integer, [-1,8,8,0,17]:Integer, [-1,8,8,0,18]:Integer, [-1,8,8,0,19]:Integer, [-1,8,8,0,20]:Integer, [-1,8,8,0,21]:Integer, [-1,8,8,0,22]:Integer, [-1,8,8,0,23]:Integer, [-1,8,8,8]:Integer, [-1,8,8,9]:Integer, [-1,8,8,10]:Integer, [-1,8,8,11]:Integer, [-1,8,8,12]:Integer, [-1,8,8,13]:Integer, [-1,8,8,14]:Integer, [-1,8,8,15]:Integer, [-1,8,8,16]:Integer, [-1,8,8,17]:Integer, [-1,8,8,18]:Integer, [-1,8,8,19]:Integer, [-1,8,8,20]:Integer, [-1,8,8,21]:Integer, [-1,8,8,22]:Integer, [-1,8,8,23]:Integer, [-1,8,8,24]:Integer, [-1,8,8,25]:Integer, [-1,8,8,26]:Integer, [-1,8,8,27]:Integer, [-1,8,8,28]:Integer, [-1,8,8,29]:Integer, [-1,8,8,30]:Integer, [-1,8,8,31]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" "enzymejl_parmtype"="140532489259088" "enzymejl_parmtype_ref"="2" %"r::Array") #0 {
top:
  %0 = call fastcc nonnull ptr addrspace(10) @julia_products_783(ptr addrspace(10) %"x::Array", ptr addrspace(10) %"r::Array")
  %1 = addrspacecast ptr addrspace(10) %0 to ptr addrspace(11)
  %.size_ptr = getelementptr i8, ptr addrspace(11) %1, i64 16
  %.size_ptr.copyload = load i64, ptr addrspace(11) %.size_ptr, align 8
  %cond = icmp eq i64 %.size_ptr.copyload, 1
  br i1 %cond, label %L24, label %L81

L24:                                              ; preds = %top
  %memoryref_data = load ptr, ptr addrspace(11) %1, align 8
  %2 = getelementptr i8, ptr addrspace(11) %1, i64 8
  %memoryref_mem = load ptr addrspace(10), ptr addrspace(11) %2, align 8
  %memoryref_data4 = call "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %memoryref_mem, ptr %memoryref_data)
  %memoryref_data4.copyload16 = load double, ptr addrspace(13) %memoryref_data4, align 8
  br label %L81

L81:                                              ; preds = %L24, %top
  %3 = phi double [ %memoryref_data4.copyload16, %L24 ], [ 0.000000e+00, %top ]
  ret double %3
}

declare ptr @julia.get_pgcstack() #1

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #2

declare noundef nonnull ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) nocapture noundef nonnull readnone, ptr noundef nonnull readnone) #3

declare noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10)) #4

declare void @julia.safepoint(ptr) #5

define fastcc nonnull "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,-1]:Float@double, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" ptr addrspace(10) @julia_products_783(ptr addrspace(10) nocapture noundef nonnull readonly align 8 dereferenceable(24) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,0,-1]:Float@double, [-1,0,0,8]:Pointer, [-1,0,0,8,0]:Integer, [-1,0,0,8,1]:Integer, [-1,0,0,8,2]:Integer, [-1,0,0,8,3]:Integer, [-1,0,0,8,4]:Integer, [-1,0,0,8,5]:Integer, [-1,0,0,8,6]:Integer, [-1,0,0,8,7]:Integer, [-1,0,0,8,8]:Pointer, [-1,0,0,8,8,-1]:Float@double, [-1,0,0,16]:Integer, [-1,0,0,17]:Integer, [-1,0,0,18]:Integer, [-1,0,0,19]:Integer, [-1,0,0,20]:Integer, [-1,0,0,21]:Integer, [-1,0,0,22]:Integer, [-1,0,0,23]:Integer, [-1,0,8]:Integer, [-1,0,9]:Integer, [-1,0,10]:Integer, [-1,0,11]:Integer, [-1,0,12]:Integer, [-1,0,13]:Integer, [-1,0,14]:Integer, [-1,0,15]:Integer, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,0,24]:Integer, [-1,0,25]:Integer, [-1,0,26]:Integer, [-1,0,27]:Integer, [-1,0,28]:Integer, [-1,0,29]:Integer, [-1,0,30]:Integer, [-1,0,31]:Integer, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,0]:Pointer, [-1,8,8,0,0]:Pointer, [-1,8,8,0,0,-1]:Float@double, [-1,8,8,0,8]:Pointer, [-1,8,8,0,8,0]:Integer, [-1,8,8,0,8,1]:Integer, [-1,8,8,0,8,2]:Integer, [-1,8,8,0,8,3]:Integer, [-1,8,8,0,8,4]:Integer, [-1,8,8,0,8,5]:Integer, [-1,8,8,0,8,6]:Integer, [-1,8,8,0,8,7]:Integer, [-1,8,8,0,8,8]:Pointer, [-1,8,8,0,16]:Integer, [-1,8,8,0,17]:Integer, [-1,8,8,0,18]:Integer, [-1,8,8,0,19]:Integer, [-1,8,8,0,20]:Integer, [-1,8,8,0,21]:Integer, [-1,8,8,0,22]:Integer, [-1,8,8,0,23]:Integer, [-1,8,8,8]:Integer, [-1,8,8,9]:Integer, [-1,8,8,10]:Integer, [-1,8,8,11]:Integer, [-1,8,8,12]:Integer, [-1,8,8,13]:Integer, [-1,8,8,14]:Integer, [-1,8,8,15]:Integer, [-1,8,8,16]:Integer, [-1,8,8,17]:Integer, [-1,8,8,18]:Integer, [-1,8,8,19]:Integer, [-1,8,8,20]:Integer, [-1,8,8,21]:Integer, [-1,8,8,22]:Integer, [-1,8,8,23]:Integer, [-1,8,8,24]:Integer, [-1,8,8,25]:Integer, [-1,8,8,26]:Integer, [-1,8,8,27]:Integer, [-1,8,8,28]:Integer, [-1,8,8,29]:Integer, [-1,8,8,30]:Integer, [-1,8,8,31]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" "enzymejl_parmtype"="140532489259088" "enzymejl_parmtype_ref"="2" %"x::Array", ptr addrspace(10) nocapture noundef nonnull readonly align 8 dereferenceable(24) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,0]:Pointer, [-1,0,0,0,-1]:Float@double, [-1,0,0,8]:Pointer, [-1,0,0,8,0]:Integer, [-1,0,0,8,1]:Integer, [-1,0,0,8,2]:Integer, [-1,0,0,8,3]:Integer, [-1,0,0,8,4]:Integer, [-1,0,0,8,5]:Integer, [-1,0,0,8,6]:Integer, [-1,0,0,8,7]:Integer, [-1,0,0,8,8]:Pointer, [-1,0,0,8,8,-1]:Float@double, [-1,0,0,16]:Integer, [-1,0,0,17]:Integer, [-1,0,0,18]:Integer, [-1,0,0,19]:Integer, [-1,0,0,20]:Integer, [-1,0,0,21]:Integer, [-1,0,0,22]:Integer, [-1,0,0,23]:Integer, [-1,0,8]:Integer, [-1,0,9]:Integer, [-1,0,10]:Integer, [-1,0,11]:Integer, [-1,0,12]:Integer, [-1,0,13]:Integer, [-1,0,14]:Integer, [-1,0,15]:Integer, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,0,24]:Integer, [-1,0,25]:Integer, [-1,0,26]:Integer, [-1,0,27]:Integer, [-1,0,28]:Integer, [-1,0,29]:Integer, [-1,0,30]:Integer, [-1,0,31]:Integer, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,0]:Pointer, [-1,8,8,0,0]:Pointer, [-1,8,8,0,0,-1]:Float@double, [-1,8,8,0,8]:Pointer, [-1,8,8,0,8,0]:Integer, [-1,8,8,0,8,1]:Integer, [-1,8,8,0,8,2]:Integer, [-1,8,8,0,8,3]:Integer, [-1,8,8,0,8,4]:Integer, [-1,8,8,0,8,5]:Integer, [-1,8,8,0,8,6]:Integer, [-1,8,8,0,8,7]:Integer, [-1,8,8,0,8,8]:Pointer, [-1,8,8,0,16]:Integer, [-1,8,8,0,17]:Integer, [-1,8,8,0,18]:Integer, [-1,8,8,0,19]:Integer, [-1,8,8,0,20]:Integer, [-1,8,8,0,21]:Integer, [-1,8,8,0,22]:Integer, [-1,8,8,0,23]:Integer, [-1,8,8,8]:Integer, [-1,8,8,9]:Integer, [-1,8,8,10]:Integer, [-1,8,8,11]:Integer, [-1,8,8,12]:Integer, [-1,8,8,13]:Integer, [-1,8,8,14]:Integer, [-1,8,8,15]:Integer, [-1,8,8,16]:Integer, [-1,8,8,17]:Integer, [-1,8,8,18]:Integer, [-1,8,8,19]:Integer, [-1,8,8,20]:Integer, [-1,8,8,21]:Integer, [-1,8,8,22]:Integer, [-1,8,8,23]:Integer, [-1,8,8,24]:Integer, [-1,8,8,25]:Integer, [-1,8,8,26]:Integer, [-1,8,8,27]:Integer, [-1,8,8,28]:Integer, [-1,8,8,29]:Integer, [-1,8,8,30]:Integer, [-1,8,8,31]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" "enzymejl_parmtype"="140532489259088" "enzymejl_parmtype_ref"="2" %"r::Array") #6 {
top:
  %"new::T" = alloca { ptr, [3 x i64] }, align 8
  %0 = alloca { ptr, [3 x i64] }, align 8
  %sret_box = alloca [2 x double], align 8
  %1 = alloca ptr addrspace(10), align 8
  %2 = alloca ptr addrspace(10), align 8
  %pgcstack = load ptr, ptr null, align 8
  store i64 0, ptr %2, align 8
  store i64 0, ptr %1, align 8
  %ptls_field = getelementptr i8, ptr %pgcstack, i64 16
  %ptls_load = load ptr, ptr %ptls_field, align 8
  %3 = getelementptr i8, ptr %ptls_load, i64 16
  %safepoint = load ptr, ptr %3, align 8
  fence seq_cst
  store i32 0, ptr %safepoint, align 4
  fence seq_cst
  %4 = addrspacecast ptr addrspace(10) %"x::Array" to ptr addrspace(11)
  %"x::Array.size_ptr" = getelementptr i8, ptr addrspace(11) %4, i64 16
  %"x::Array.size_ptr.copyload" = load i64, ptr addrspace(11) %"x::Array.size_ptr", align 8
  %5 = addrspacecast ptr addrspace(10) %"r::Array" to ptr addrspace(11)
  %"r::Array.size_ptr" = getelementptr i8, ptr addrspace(11) %5, i64 16
  %"r::Array.size_ptr.copyload" = load i64, ptr addrspace(11) %"r::Array.size_ptr", align 8
  %.not = icmp eq i64 %"r::Array.size_ptr.copyload", %"x::Array.size_ptr.copyload"
  %6 = shl i64 %"x::Array.size_ptr.copyload", 4
  %ptls_load13 = load ptr, ptr %ptls_field, align 8
  %"Memory{Complex}[]" = call noalias nonnull align 16 "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer, [-1,1]:Integer, [-1,2]:Integer, [-1,3]:Integer, [-1,4]:Integer, [-1,5]:Integer, [-1,6]:Integer, [-1,7]:Integer, [-1,8]:Pointer, [-1,8,-1]:Float@double}" ptr addrspace(10) @julia.gc_alloc_obj(ptr %ptls_load13, i64 %6, ptr addrspace(10) null) #12
  %7 = addrspacecast ptr addrspace(10) %"Memory{Complex}[]" to ptr addrspace(11)
  store i64 %"x::Array.size_ptr.copyload", ptr addrspace(11) %7, align 8
  %memory_data_ptr = getelementptr i8, ptr addrspace(11) %7, i64 8
  %memory_data = load ptr, ptr addrspace(11) %memory_data_ptr, align 8
  %current_task14 = getelementptr i8, ptr %pgcstack, i64 -152
  %"new::Array1" = call noalias nonnull align 8 dereferenceable(24) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Pointer, [-1,8,0]:Integer, [-1,8,1]:Integer, [-1,8,2]:Integer, [-1,8,3]:Integer, [-1,8,4]:Integer, [-1,8,5]:Integer, [-1,8,6]:Integer, [-1,8,7]:Integer, [-1,8,8]:Pointer, [-1,8,8,-1]:Float@double, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer}" ptr addrspace(10) @julia.gc_alloc_obj(ptr nonnull %current_task14, i64 24, ptr addrspace(10) null) #13
  %8 = addrspacecast ptr addrspace(10) %"new::Array1" to ptr addrspace(11)
  store ptr %memory_data, ptr addrspace(11) %8, align 8
  %.repack1 = getelementptr i8, ptr addrspace(11) %8, i64 8
  store ptr addrspace(10) %"Memory{Complex}[]", ptr addrspace(11) %.repack1, align 8
  %"new::Array.size_ptr" = getelementptr i8, ptr addrspace(11) %8, i64 16
  store i64 %"x::Array.size_ptr.copyload", ptr addrspace(11) %"new::Array.size_ptr", align 8
  br i1 %.not, label %guard_pass468, label %L290

L194:                                             ; preds = %guard_pass468, %L194
  %value_phi46 = phi i64 [ %18, %L194 ], [ 1, %guard_pass468 ]
  %memoryref_data = load ptr, ptr addrspace(11) %4, align 8
  %memoryref_mem = load ptr addrspace(10), ptr addrspace(11) %19, align 8
  %memoryref_offset = shl i64 %value_phi46, 5
  %9 = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer}" ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %memoryref_mem, ptr %memoryref_data)
  %10 = getelementptr i8, ptr addrspace(13) %9, i64 %memoryref_offset
  %memoryref_data50 = getelementptr i8, ptr addrspace(13) %10, i64 -32
  %11 = load ptr addrspace(10), ptr addrspace(13) %memoryref_data50, align 8
  %memoryref_data56 = load ptr, ptr addrspace(11) %5, align 8
  %memoryref_mem62 = load ptr addrspace(10), ptr addrspace(11) %20, align 8
  %12 = call "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer}" ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %memoryref_mem62, ptr %memoryref_data56)
  %13 = getelementptr i8, ptr addrspace(13) %12, i64 %memoryref_offset
  %14 = getelementptr i8, ptr addrspace(13) %13, i64 -24
  call void @llvm.memcpy.p0.p13.i64(ptr noundef nonnull align 8 dereferenceable(24) %21, ptr addrspace(13) noundef align 8 dereferenceable(24) %14, i64 24, i1 false)
  store i64 -1, ptr %0, align 8
  %15 = getelementptr i8, ptr addrspace(13) %10, i64 -24
  call void @llvm.memcpy.p0.p13.i64(ptr noundef nonnull align 8 dereferenceable(24) %22, ptr addrspace(13) noundef align 8 dereferenceable(24) %15, i64 24, i1 false)
  store ptr addrspace(10) %11, ptr %1, align 8
  store ptr addrspace(10) %11, ptr %2, align 8
  call fastcc void @julia_mydot_798(ptr noalias nocapture noundef sret([2 x double]) align 8 %sret_box, ptr addrspace(11) nocapture readonly %23, ptr nocapture readonly %1, ptr addrspace(11) nocapture readonly %24, ptr nocapture readonly %2)
  %memoryref_offset88 = shl i64 %value_phi46, 4
  %16 = getelementptr i8, ptr addrspace(13) %25, i64 %memoryref_offset88
  %memoryref_data94 = getelementptr i8, ptr addrspace(13) %16, i64 -16
  %sret_box.copyload = load i64, ptr %sret_box, align 8
  %sret_box.copyload95 = load i64, ptr %26, align 8
  store i64 %sret_box.copyload, ptr addrspace(13) %memoryref_data94, align 8
  %17 = getelementptr i8, ptr addrspace(13) %16, i64 -8
  store i64 %sret_box.copyload95, ptr addrspace(13) %17, align 8
  %18 = or i64 %value_phi46, 1
  br label %L194

L290:                                             ; preds = %top
  ret ptr addrspace(10) %"new::Array1"

guard_pass468:                                    ; preds = %top
  %19 = getelementptr i8, ptr addrspace(11) %4, i64 8
  %20 = getelementptr i8, ptr addrspace(11) %5, i64 8
  %21 = getelementptr i8, ptr %"new::T", i64 8
  %22 = getelementptr i8, ptr %0, i64 8
  %23 = addrspacecast ptr %"new::T" to ptr addrspace(11)
  %24 = addrspacecast ptr %0 to ptr addrspace(11)
  %25 = call "enzyme_type"="{[-1]:Pointer, [-1,-1]:Float@double}" ptr addrspace(13) @julia.gc_loaded(ptr addrspace(10) %"Memory{Complex}[]", ptr %memory_data)
  %26 = getelementptr i8, ptr %sret_box, i64 8
  br label %L194
}

declare void @llvm.memcpy.p0.p13.i64(ptr noalias nocapture writeonly, ptr addrspace(13) noalias nocapture readonly, i64, i1 immarg) #7

define fastcc void @julia_mydot_798(ptr noalias nocapture noundef nonnull writeonly sret([2 x double]) align 8 dereferenceable(16) "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double}" %sret_return, ptr addrspace(11) nocapture noundef nonnull readonly align 8 dereferenceable(32) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer}" "enzymejl_parmtype"="140532489466640" "enzymejl_parmtype_ref"="1" %"a::T", ptr nocapture noundef nonnull readonly align 8 dereferenceable(8) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer}" "enzymejl_parmtype"="140532485800272" "enzymejl_parmtype_ref"="1" "enzymejl_rooted_typ"="140532489466640" %.roots.a, ptr addrspace(11) nocapture noundef nonnull readonly align 8 dereferenceable(32) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer, [-1,17]:Integer, [-1,18]:Integer, [-1,19]:Integer, [-1,20]:Integer, [-1,21]:Integer, [-1,22]:Integer, [-1,23]:Integer, [-1,24]:Integer, [-1,25]:Integer, [-1,26]:Integer, [-1,27]:Integer, [-1,28]:Integer, [-1,29]:Integer, [-1,30]:Integer, [-1,31]:Integer}" "enzymejl_parmtype"="140532489466640" "enzymejl_parmtype_ref"="1" %"b::T", ptr nocapture noundef nonnull readonly align 8 dereferenceable(8) "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Pointer, [-1,0,0,-1]:Float@double, [-1,0,8]:Pointer, [-1,0,8,0]:Integer, [-1,0,8,1]:Integer, [-1,0,8,2]:Integer, [-1,0,8,3]:Integer, [-1,0,8,4]:Integer, [-1,0,8,5]:Integer, [-1,0,8,6]:Integer, [-1,0,8,7]:Integer, [-1,0,8,8]:Pointer, [-1,0,8,8,-1]:Float@double, [-1,0,16]:Integer, [-1,0,17]:Integer, [-1,0,18]:Integer, [-1,0,19]:Integer, [-1,0,20]:Integer, [-1,0,21]:Integer, [-1,0,22]:Integer, [-1,0,23]:Integer}" "enzymejl_parmtype"="140532485800272" "enzymejl_parmtype_ref"="1" "enzymejl_rooted_typ"="140532489466640" %.roots.b) #8 {
top:
  %0 = load ptr addrspace(10), ptr %.roots.a, align 8
  %1 = load ptr addrspace(10), ptr %.roots.b, align 8
  %2 = call token (...) @llvm.julia.gc_preserve_begin(ptr addrspace(10) %0, ptr addrspace(10) %1)
  call void @llvm.julia.gc_preserve_end(token %2)
  store i64 0, ptr %sret_return, align 8
  %3 = getelementptr i8, ptr %sret_return, i64 8
  store i64 0, ptr %3, align 8
  ret void
}

declare token @llvm.julia.gc_preserve_begin(...) #9

declare void @llvm.julia.gc_preserve_end(token) #9

declare double @llvm.fmuladd.f64(double, double, double) #10

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #11

declare double @__enzyme_autodiff(...)

define double @test(ptr addrspace(10) %x, ptr addrspace(10) %dx, ptr addrspace(10) %r) {
entry:
  %res = call double (...) @__enzyme_autodiff(ptr nonnull @julia_total_773, metadata !"enzyme_dup", ptr addrspace(10) %x, ptr addrspace(10) %dx, metadata !"enzyme_const", ptr addrspace(10) %r)
  ret double %res
}


attributes #0 = { "enzyme_ta_norecur" "enzymejl_mi"="140532509100560" "enzymejl_rt"="140532673998784" "frame-pointer"="all" }
attributes #1 = { nofree nosync nounwind willreturn memory(none) "enzyme_inactive" "enzyme_no_escaping_allocation" "enzyme_shouldrecompute" }
attributes #2 = { nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { nofree norecurse nosync nounwind speculatable willreturn memory(argmem: read) "enzyme_nocache" "enzyme_shouldrecompute" }
attributes #4 = { mustprogress nofree nounwind willreturn allockind("alloc,uninitialized") allocsize(1) memory(inaccessiblemem: readwrite) "enzyme_ReadOnlyOrThrow" "enzyme_no_escaping_allocation" }
attributes #5 = { nofree nosync nounwind willreturn memory(argmem: readwrite, inaccessiblemem: readwrite) "enzyme_ReadOnlyOrThrow" "enzyme_inactive" "enzyme_no_escaping_allocation" }
attributes #6 = { noinline "enzyme_ta_norecur" "enzymejl_mi"="140532509183504" "enzymejl_rt"="140532503966224" "frame-pointer"="all" }
attributes #7 = { nocallback nofree nounwind willreturn memory(argmem: readwrite) }
attributes #8 = { noinline "enzyme_math"="enzyme_custom" "enzyme_preserve_primal"="*" "enzyme_ta_norecur" "enzymejl_mi"="140532494904016" "enzymejl_rt"="140532606286624" "frame-pointer"="all" }
attributes #9 = { nofree memory(inaccessiblemem: readwrite) "enzyme_ReadOnlyOrThrow" "enzyme_inactive" "enzyme_no_escaping_allocation" }
attributes #10 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #11 = { nocallback nofree nounwind willreturn memory(argmem: write) }
attributes #12 = { nounwind willreturn allockind("alloc") memory(inaccessiblemem: readwrite) "enzyme_LocalReadOnlyOrThrow" "enzyme_no_escaping_allocation" }
attributes #13 = { nounwind willreturn allockind("alloc,uninitialized") allocsize(1) memory(inaccessiblemem: readwrite) "enzyme_LocalReadOnlyOrThrow" "enzyme_no_escaping_allocation" }
