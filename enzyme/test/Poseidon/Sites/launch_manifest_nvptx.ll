; REQUIRES: host-runtime, x86_64-linux
; DEFINE: %{dev} = %S/../Inputs/stale_cache/matmul_device.ll
; DEFINE: %{pass} = %newLoadEnzyme -passes="poseidon,poseidon-finalize"
; DEFINE: %{flags} = -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune \
; DEFINE:   -poseidon-enable-algebraic=false -poseidon-enable-precision=false \
; DEFINE:   -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv \
; DEFINE:   -poseidon-tau=1e-12 -S -o /dev/null
; RUN: rm -rf %t && mkdir %t

; The launch manifest a device compile writes for the products it dispatches
; to the host, and what the host compile of the same unit does with it. A
; device compile that dispatches nothing leaves a manifest without a launch, also
; for a module without a site; a host compile with no manifest is silent and
; keeps the launch.
; RUN: mkdir %t/write
; RUN: sed 's/ozaki_stub\.cu/tcec_matmul.cu/g' %S/../Inputs/library_call/ozaki_stub_host.ll > %t/write/host.ll
; RUN: %opt %{dev} %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/write/c -poseidon-compilation-id=u
; RUN: ls %t/write/c | FileCheck --check-prefix=WRITE-FILES --implicit-check-not=launches_ %s
; RUN: cat %t/write/c/launches_*.json | FileCheck --check-prefix=WRITE-FULL %s
; RUN: %opt %{dev} %{pass} -poseidon-enable-matmul=false %{flags} -poseidon-cache=%t/write/c -poseidon-compilation-id=u -poseidon-print 2>&1 | FileCheck --check-prefix=WRITE-NONE %s
; RUN: cat %t/write/c/launches_*.json | FileCheck --check-prefix=WRITE-EMPTY %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/write/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/write/c -poseidon-compilation-id=u -S -o - 2>&1 | FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s
; RUN: grep -v __poseidon_fp_optimize %{dev} > %t/write/siteless.ll
; RUN: %opt %t/write/siteless.ll %{pass} -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-enable-matmul -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-cache=%t/write/fresh -S -o /dev/null
; RUN: cat %t/write/fresh/launches_*.json | FileCheck --check-prefix=WRITE-EMPTY %s
; RUN: %opt %t/write/siteless.ll %{pass} -poseidon-profile-generate -poseidon-cache=%t/write/freshgen -S -o /dev/null
; RUN: cat %t/write/freshgen/launches_*.json | FileCheck --check-prefix=WRITE-EMPTY %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/write/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/write/none -poseidon-compilation-id=u -S -o %t/write/use.ll 2> %t/write/use.err
; RUN: count 0 < %t/write/use.err
; RUN: FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s < %t/write/use.ll
; RUN: %opt %loadPipeline -passes="default<O0>" %t/write/host.ll -poseidon-profile-generate -poseidon-cache=%t/write/none -poseidon-print -poseidon-compilation-id=u -S -o %t/write/gen.ll 2> %t/write/gen.err
; RUN: count 0 < %t/write/gen.err
; RUN: FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s < %t/write/gen.ll
; RUN: not ls %t/write/none

; One launch stub serves the kernel on every processor the unit is compiled for,
; so its device halves have to hand over the same launches. They hand them over
; in a directory both halves know.
; RUN: %opt %{dev} %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/write/two -poseidon-compilation-id=u
; RUN: sed 's/"sm_120"/"sm_90"/' %t/write/siteless.ll | %opt %{pass} -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-cache=%t/write/two -poseidon-compilation-id=u -disable-output
; RUN: not %opt %loadPipeline -passes="default<O0>" %t/write/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-cache=%t/write/two -poseidon-compilation-id=u -disable-output 2>&1 | FileCheck --check-prefix=DIFFER %s
; RUN: not %opt %{dev} %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache= 2>&1 | FileCheck --check-prefix=NOWHERE %s

; DIFFER: error: Poseidon: the device code of this unit takes other launches on sm_{{90|120}} than on sm_{{90|120}} ({{.*}}/two/launches_tcec_matmul.cu_{{[0-9A-F]+}}.json and {{.*}}/two/launches_tcec_matmul.cu_{{[0-9A-F]+}}.json), and one host half launches both; compile for one GPU architecture, and remove the manifest of another an earlier compile left{{$}}
; NOWHERE: error: Poseidon: this device compile hands the launches of its sites to its host half, and -poseidon-cache= names no directory to keep them in; pass -poseidon-launch-dir=<dir> to both halves{{$}}

; WRITE-FILES: {{^}}launches_tcec_matmul.cu_{{[0-9A-F]+}}.json{{$}}

; WRITE-FULL: "key": {
; WRITE-FULL-NEXT: "format": "1",
; WRITE-FULL-NEXT: "source file": "tcec_matmul.cu",
; WRITE-FULL-NEXT: "unit": "u"
; WRITE-FULL-NEXT: },
; WRITE-FULL-NEXT: "value": {
; WRITE-FULL-NEXT: "library calls": [
; WRITE-FULL-NEXT: "_Z13matmul_kernelPKdS0_PdS1_ 2 0 1 1 12 0 0 0 2 rd 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0.000000e+00 lc -1 1 0 1 0 -1 0 0 1 0"
; WRITE-FULL-NEXT: ],
; WRITE-FULL-NEXT: "profile generation": [],
; WRITE-FULL-NEXT: "target processor": "sm_120"

; WRITE-NONE-NOT: wrote descriptor
; WRITE-NONE: [poseidon] no rewrite applied for preprocess_matmul_body; calling original body {{[^ ]+}} (bit-transparent no-op){{$}}
; WRITE-NONE-NOT: wrote descriptor

; WRITE-EMPTY: "library calls": [],
; WRITE-EMPTY-NEXT: "profile generation": [],
; WRITE-EMPTY-NEXT: "target processor": "sm_120"

; OTHER: source_filename = "other_matmul.cu"
; OTHERUNIT: source_filename = "tcec_matmul.cu"
; LAUNCH-LABEL: define dso_local void @_Z28__device_stub__matmul_kernelPKdS0_PdS1_(
; LAUNCH: %[[ARGS:[0-9]+]] = alloca ptr, i64 4
; LAUNCH: call i32 @__cudaPopCallConfiguration(ptr %{{[0-9]+}}, ptr %{{[0-9]+}}, ptr %[[SHMEMP:[0-9]+]], ptr %[[STREAMP:[0-9]+]])
; LAUNCH-NEXT: %[[SHMEM:[0-9]+]] = load i64, ptr %[[SHMEMP]], align 8
; LAUNCH-NEXT: %[[STREAM:[0-9]+]] = load ptr, ptr %[[STREAMP]], align 8
; LAUNCH: call noundef i32 @cudaLaunchKernel(ptr noundef @_Z28__device_stub__matmul_kernelPKdS0_PdS1_, {{.*}}, ptr noundef %[[ARGS]], i64 noundef %[[SHMEM]], ptr noundef %[[STREAM]])

; The same for the descriptor of a profiled kernel whose annotation is then removed.
; RUN: %if cuda-toolkit %{ grep -v llvm.global.annotations %S/../Inputs/stale_cache/matmul_annotated_device.ll > %t/write/plain.ll %}
; RUN: %if cuda-toolkit %{ %opt %S/../Inputs/stale_cache/matmul_annotated_device.ll %newLoadEnzyme -passes="poseidon,enzyme,poseidon-finalize,globaldce" -enzyme-preopt=false -poseidon-profile-generate -poseidon-cache=%t/write/gen -S -o /dev/null %}
; RUN: %if cuda-toolkit %{ cat %t/write/gen/launches_*.json | FileCheck --check-prefix=WRITE-GEN %s %}
; RUN: %if cuda-toolkit %{ %opt %t/write/plain.ll %newLoadEnzyme -passes="poseidon,enzyme,poseidon-finalize,globaldce" -enzyme-preopt=false -poseidon-profile-generate -poseidon-cache=%t/write/gen -S -o /dev/null %}
; RUN: %if cuda-toolkit %{ cat %t/write/gen/launches_*.json | FileCheck --check-prefix=WRITE-EMPTY %s %}
; RUN: %if cuda-toolkit %{ %opt %loadPipeline -passes="default<O0>" %t/write/host.ll -poseidon-profile-generate -poseidon-cache=%t/write/gen -S -o %t/write/gen-after.ll %}
; RUN: %if cuda-toolkit %{ FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s < %t/write/gen-after.ll %}

; WRITE-GEN:      "library calls": [],
; WRITE-GEN-NEXT: "profile generation": [
; WRITE-GEN-NEXT:   "_Z13matmul_kernelPKdS0_PdS1_ {{[0-9]+}} 4 3 0 1 2 0 0 8"
; WRITE-GEN-NEXT: ],

; Without -poseidon-compilation-id a unit is named by HIP's compilation-unit id,
; else by the values of every Poseidon flag; a given -poseidon-compilation-id
; takes precedence over the id.
; RUN: mkdir %t/unit
; RUN: sed 's/ozaki_stub\.cu/tcec_matmul.cu/g' %S/../Inputs/library_call/ozaki_stub_host.ll > %t/unit/host.ll
; RUN: sed '/^target triple/a @__hip_cuid_0123abcd = global i8 0' %{dev} > %t/unit/dev_cuid.ll
; RUN: sed '/^target triple/a @__hip_cuid_0123abcd = global i8 0' %t/unit/host.ll > %t/unit/host_cuid.ll
; RUN: sed '/^target triple/a @__hip_cuid_89abcdef = global i8 0' %t/unit/host.ll > %t/unit/host_other_cuid.ll
; RUN: %opt %{dev} %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/unit/options -poseidon-print 2>&1 | FileCheck --check-prefix=UNIT-WROTE %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-tau=1e-12 -poseidon-cache=%t/unit/options -S -poseidon-print -o - 2>&1 | FileCheck --check-prefix=UNIT-LIBRARY-CALL %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-enable-algebraic=false -poseidon-enable-precision=false -poseidon-enable-matmul -poseidon-cost-model=%cost_models/cm_sm_120_synthetic_library.csv -poseidon-tau=1e-7 -poseidon-cache=%t/unit/options -S -o - 2>&1 | FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon_ozakiii_dgemm --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s
; RUN: %opt %t/unit/dev_cuid.ll %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/unit/cuid -poseidon-print 2>&1 | FileCheck --check-prefix=UNIT-WROTE %s
; RUN: cat %t/unit/cuid/launches_*.json | FileCheck --check-prefix=UNIT-CUID %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host_cuid.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/cuid -S -poseidon-print -o - 2>&1 | FileCheck --check-prefix=UNIT-LIBRARY-CALL %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host_other_cuid.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/cuid -S -o - 2>&1 | FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon_ozakiii_dgemm --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s
; RUN: %opt %t/unit/dev_cuid.ll %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/unit/named -poseidon-compilation-id=u -poseidon-print 2>&1 | FileCheck --check-prefix=UNIT-WROTE %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host_other_cuid.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/named -poseidon-compilation-id=u -S -poseidon-print -o - 2>&1 | FileCheck --check-prefix=UNIT-LIBRARY-CALL %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host_cuid.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/named -S -o - 2>&1 | FileCheck --check-prefix=LAUNCH --implicit-check-not=__poseidon_ozakiii_dgemm --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s

; A descriptor applies to the host compile of its source and unit only, not
; to another source whose kernel has the same mangled name or to another unit.
; RUN: sed 's/ozaki_stub\.cu/other_matmul.cu/g' %S/../Inputs/library_call/ozaki_stub_host.ll > %t/unit/other.ll
; RUN: %opt %{dev} %newLoadEnzyme -passes="poseidon,poseidon-finalize,function(mem2reg,instsimplify,simplifycfg)" -poseidon-enable-matmul %{flags} -poseidon-cache=%t/unit/same -poseidon-compilation-id=u
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/same -poseidon-compilation-id=u -poseidon-print -S -o - 2>&1 | FileCheck --check-prefix=UNIT-LIBRARY-CALL %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/other.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/same -poseidon-compilation-id=u -S -o - 2>&1 | FileCheck --check-prefixes=OTHER,LAUNCH --implicit-check-not=__poseidon_ozakiii_dgemm --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s
; RUN: %opt %loadPipeline -passes="default<O0>" %t/unit/host.ll -poseidon-profile-use=%S/../Inputs/matmul_site_profile -poseidon-early-prune -poseidon-cache=%t/unit/same -poseidon-compilation-id=v -S -o - 2>&1 | FileCheck --check-prefixes=OTHERUNIT,LAUNCH --implicit-check-not=__poseidon_ozakiii_dgemm --implicit-check-not='call {{.*}}@cudaLaunchKernel(' %s

; UNIT-WROTE: [poseidon] wrote descriptor for _Z13matmul_kernelPKdS0_PdS1_: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)

; UNIT-CUID: "unit": "0123abcd"

; UNIT-LIBRARY-CALL: [poseidon] replaced the launch in stub _Z28__device_stub__matmul_kernelPKdS0_PdS1_ with __poseidon_ozakiii_dgemm (C=arg2 A=arg0 B=arg1){{$}}
; UNIT-LIBRARY-CALL-LABEL: define {{.*}} @_Z28__device_stub__matmul_kernelPKdS0_PdS1_(
; UNIT-LIBRARY-CALL: %[[ARGS:[0-9]+]] = alloca ptr, i64 4
; UNIT-LIBRARY-CALL: call i32 @__cudaPopCallConfiguration(ptr %{{[0-9]+}}, ptr %{{[0-9]+}}, ptr %{{[0-9]+}}, ptr %[[STREAMP:[0-9]+]])
; UNIT-LIBRARY-CALL: %[[STREAM:[0-9]+]] = load ptr, ptr %[[STREAMP]], align 8
; UNIT-LIBRARY-CALL: %[[CS:[0-9]+]] = getelementptr inbounds {{ptr|i8}}, ptr %[[ARGS]], {{i32 2|i64 16}}{{$}}
; UNIT-LIBRARY-CALL-NEXT: %[[CL:[0-9]+]] = load ptr, ptr %[[CS]], align 8
; UNIT-LIBRARY-CALL-NEXT: %[[C:[0-9]+]] = load ptr, ptr %[[CL]], align 8
; UNIT-LIBRARY-CALL-NEXT: %[[AS:[0-9]+]] = getelementptr inbounds {{ptr|i8}}, ptr %[[ARGS]], {{i32 0|i64 0}}{{$}}
; UNIT-LIBRARY-CALL-NEXT: %[[AL:[0-9]+]] = load ptr, ptr %[[AS]], align 8
; UNIT-LIBRARY-CALL-NEXT: %[[A:[0-9]+]] = load ptr, ptr %[[AL]], align 8
; UNIT-LIBRARY-CALL-NEXT: %[[BS:[0-9]+]] = getelementptr inbounds {{ptr|i8}}, ptr %[[ARGS]], {{i32 1|i64 8}}{{$}}
; UNIT-LIBRARY-CALL-NEXT: %[[BL:[0-9]+]] = load ptr, ptr %[[BS]], align 8
; UNIT-LIBRARY-CALL-NEXT: %[[B:[0-9]+]] = load ptr, ptr %[[BL]], align 8
; UNIT-LIBRARY-CALL: br i1 %{{[0-9]+}}, label %[[THEN:[0-9]+]], label %[[ELSE:[0-9]+]]
; UNIT-LIBRARY-CALL: {{^}}[[THEN]]:
; UNIT-LIBRARY-CALL-NEXT: call void @__poseidon_ozakiii_dgemm(ptr %[[C]], ptr %[[A]], ptr %[[B]], i32 %{{[0-9]+}}, i32 %{{[0-9]+}}, i32 16, i32 16, i32 16, i32 16, i32 0, i32 0, i32 0, double 1.000000e+00, double 0.000000e+00, ptr %[[STREAM]], i32 12)
; UNIT-LIBRARY-CALL: {{^}}[[ELSE]]:
; UNIT-LIBRARY-CALL-NEXT: call {{.*}}@cudaLaunchKernel(

; Two kernels dispatch the product of matmul_body (alpha_kernel with A and B
; swapped): descriptors and messages come in kernel-name order, per site and
; jointly, and a repeated compile writes the same manifest and messages.
; RUN: mkdir %t/order
; RUN: %opt %s %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/order/c -poseidon-compilation-id=u 2> %t/order/site1.err -poseidon-print
; RUN: cp %t/order/c/launches_tcec_matmul.cu_*.json %t/order/site1.json
; RUN: %opt %s %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/order/c -poseidon-compilation-id=u 2> %t/order/site2.err -poseidon-print
; RUN: FileCheck --check-prefix=ORDER-LOG %s < %t/order/site1.err
; RUN: FileCheck --check-prefix=ORDER-MANIFEST -DNMA=12 -DNMM=12 %s < %t/order/site1.json
; RUN: grep 'wrote descriptor' %t/order/site1.err > %t/order/site1.wrote
; RUN: grep 'wrote descriptor' %t/order/site2.err > %t/order/site2.wrote
; RUN: diff %t/order/site1.wrote %t/order/site2.wrote
; RUN: cmp %t/order/site1.json %t/order/c/launches_tcec_matmul.cu_*.json
; RUN: %opt %s %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/order/c -poseidon-compilation-id=u -poseidon-solve-jointly 2> %t/order/joint1.err -poseidon-print
; RUN: cp %t/order/c/launches_tcec_matmul.cu_*.json %t/order/joint1.json
; RUN: %opt %s %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/order/c -poseidon-compilation-id=u -poseidon-solve-jointly 2> %t/order/joint2.err -poseidon-print
; RUN: FileCheck --check-prefix=ORDER-JOINT %s < %t/order/joint1.err
; RUN: FileCheck --check-prefix=ORDER-MANIFEST -DNMA=12 -DNMM=12 %s < %t/order/joint1.json
; RUN: grep 'wrote descriptor' %t/order/joint1.err > %t/order/joint1.wrote
; RUN: grep 'wrote descriptor' %t/order/joint2.err > %t/order/joint2.wrote
; RUN: diff %t/order/joint1.wrote %t/order/joint2.wrote
; RUN: cmp %t/order/joint1.json %t/order/c/launches_tcec_matmul.cu_*.json

; ORDER-LOG: Applying solution for matmul[0] -> ozaki-ii nm=12 wmma m16n16k16 s8/s32 (#7){{$}}
; ORDER-LOG: Applying solution for matmul[0] -> ozaki-ii nm=12 wmma m16n16k16 s8/s32 (#7){{$}}
; ORDER-LOG: [poseidon] wrote descriptor for _Z12alpha_kernelPKdS0_PdS1_: C=arg2 A=arg1 B=arg0 16x16x16 nm=12 (standalone)
; ORDER-LOG-NEXT: [poseidon] wrote descriptor for _Z13matmul_kernelPKdS0_PdS1_: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)

; ORDER-JOINT: {{^}}[poseidon] {{.+}}: tau=1.000000e-12 S={{[^ ]+}} A0={{[^ ]+}} selected cost={{[^ ]+}} accCost={{[^ ]+}} rel={{[^ ]+}}{{$}}
; ORDER-JOINT: [poseidon] wrote descriptor for _Z12alpha_kernelPKdS0_PdS1_: C=arg2 A=arg1 B=arg0 16x16x16 nm=12 (standalone)
; ORDER-JOINT-NEXT: [poseidon] wrote descriptor for _Z13matmul_kernelPKdS0_PdS1_: C=arg2 A=arg0 B=arg1 16x16x16 nm=12 (standalone)

; ORDER-MANIFEST:      "library calls": [
; ORDER-MANIFEST-NEXT:   "_Z12alpha_kernelPKdS0_PdS1_ 2 1 0 1 [[NMA]] 0 0 0 2 rd 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0.000000e+00 lc -1 1 0 1 0 -1 0 0 1 0",
; ORDER-MANIFEST-NEXT:   "_Z13matmul_kernelPKdS0_PdS1_ 2 0 1 1 [[NMM]] 0 0 0 2 rd 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0 1 16 0.000000e+00 lc -1 1 0 1 0 -1 0 0 1 0"
; ORDER-MANIFEST-NEXT: ],
; ORDER-MANIFEST-NEXT: "profile generation": []

; A manifest that cannot be written (the cache lies under a regular file) is an
; error for a dispatched product and for a profiled kernel, and nothing for a
; compile that records no descriptor.
; RUN: %if cuda-toolkit %{ mkdir %t/unwritable && echo > %t/unwritable/file %}
; RUN: %if cuda-toolkit %{ not %opt %{dev} %{pass} -poseidon-enable-matmul %{flags} -poseidon-cache=%t/unwritable/file/c -poseidon-print 2>&1 | FileCheck --check-prefix=UNWRITABLE-LIBRARY-CALL -DCACHE=%t/unwritable/file/c %s %}
; RUN: %if cuda-toolkit %{ not %opt %S/../Inputs/stale_cache/matmul_annotated_device.ll %newLoadEnzyme -passes="poseidon,enzyme,poseidon-finalize,globaldce" -enzyme-preopt=false -poseidon-profile-generate -poseidon-cache=%t/unwritable/file/c -poseidon-print -S -o /dev/null 2>&1 | FileCheck --check-prefix=UNWRITABLE-PROFILE -DCACHE=%t/unwritable/file/c %s %}
; RUN: %if cuda-toolkit %{ %opt %{dev} %{pass} -poseidon-enable-matmul=false %{flags} -poseidon-cache=%t/unwritable/file/c -poseidon-print 2>&1 | FileCheck --check-prefix=UNWRITABLE-NONE %s %}

; UNWRITABLE-LIBRARY-CALL: Applying solution for matmul[0] -> ozaki-ii nm=12 wmma m16n16k16 s8/s32 (#7){{$}}
; UNWRITABLE-LIBRARY-CALL-NOT: wrote descriptor
; UNWRITABLE-LIBRARY-CALL: error: Poseidon: cannot write the launch manifest [[CACHE]]/launches_tcec_matmul.cu_{{[0-9A-F]+}}.json: Not a directory; make the -poseidon-launch-dir directory, or else the -poseidon-cache one, writable{{$}}
; UNWRITABLE-LIBRARY-CALL-NOT: wrote descriptor

; UNWRITABLE-PROFILE-NOT: [poseidon] _Z13matmul_kernelPKdS0_PdS1_: site
; UNWRITABLE-PROFILE: error: Poseidon: cannot write the launch manifest [[CACHE]]/launches_tcec_matmul.cu_{{[0-9A-F]+}}.json: Not a directory; make the -poseidon-launch-dir directory, or else the -poseidon-cache one, writable{{$}}
; UNWRITABLE-PROFILE-NOT: [poseidon] _Z13matmul_kernelPKdS0_PdS1_: site

; UNWRITABLE-NONE: [poseidon] no rewrite applied for preprocess_matmul_body; calling original body {{[^ ]+}} (bit-transparent no-op){{$}}
; UNWRITABLE-NONE-NOT: launch manifest

source_filename = "tcec_matmul.cu"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

@enzyme_const = dso_local addrspace(1) externally_initialized global i32 0, align 4
@enzyme_dup = dso_local addrspace(1) externally_initialized global i32 0, align 4
@llvm.compiler.used = appending global [2 x ptr] [ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr)], section "llvm.metadata"

define dso_local void @matmul_body(ptr noundef readonly captures(none) %0, ptr noundef readonly captures(none) %1, ptr noundef writeonly captures(none) %2) #0 {
  %4 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %5 = tail call noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y()
  %6 = shl nuw nsw i32 %5, 4
  br label %11

7:                                                ; preds = %11
  %8 = add nuw nsw i32 %6, %4
  %9 = zext nneg i32 %8 to i64
  %10 = getelementptr inbounds nuw [8 x i8], ptr %2, i64 %9
  store double %23, ptr %10, align 8
  ret void

11:                                               ; preds = %3, %11
  %12 = phi i32 [ 0, %3 ], [ %24, %11 ]
  %13 = phi double [ 0.000000e+00, %3 ], [ %23, %11 ]
  %14 = add nuw nsw i32 %12, %6
  %15 = zext nneg i32 %14 to i64
  %16 = getelementptr inbounds nuw [8 x i8], ptr %0, i64 %15
  %17 = load double, ptr %16, align 8
  %18 = shl nuw nsw i32 %12, 4
  %19 = add nuw nsw i32 %18, %4
  %20 = zext nneg i32 %19 to i64
  %21 = getelementptr inbounds nuw [8 x i8], ptr %1, i64 %20
  %22 = load double, ptr %21, align 8
  %23 = tail call double @llvm.fmuladd.f64(double %17, double %22, double %13)
  %24 = add nuw nsw i32 %12, 1
  %25 = icmp eq i32 %24, 16
  br i1 %25, label %7, label %11
}

declare double @llvm.fmuladd.f64(double, double, double) #1

define dso_local ptx_kernel void @_Z13matmul_kernelPKdS0_PdS1_(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3) local_unnamed_addr #2 {
  %5 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %6 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @matmul_body, i32 noundef %5, ptr noundef %0, i32 noundef %5, ptr noundef %1, i32 noundef %6, ptr noundef %2, ptr noundef %3) #5
  ret void
}

define dso_local ptx_kernel void @_Z12alpha_kernelPKdS0_PdS1_(ptr noundef %0, ptr noundef %1, ptr noundef %2, ptr noundef %3) local_unnamed_addr #2 {
  %5 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_const to ptr), align 4
  %6 = load i32, ptr addrspacecast (ptr addrspace(1) @enzyme_dup to ptr), align 4
  tail call void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef nonnull @matmul_body, i32 noundef %5, ptr noundef %1, i32 noundef %5, ptr noundef %0, i32 noundef %6, ptr noundef %2, ptr noundef %3) #5
  ret void
}

declare dso_local void @_Z22__poseidon_fp_optimizeIvJiPKdiS1_iPdS2_EET_PvDpT0_(ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, i32 noundef, ptr noundef, ptr noundef) local_unnamed_addr #3
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.x() #4
declare noundef range(i32 0, 1024) i32 @llvm.nvvm.read.ptx.sreg.tid.y() #4

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind memory(argmem: readwrite) "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { convergent mustprogress noinline norecurse nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #3 = { convergent nounwind "frame-pointer"="all" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="sm_120" "target-features"="+ptx88,+sm_120" "uniform-work-group-size" }
attributes #4 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #5 = { convergent nounwind "uniform-work-group-size" }
