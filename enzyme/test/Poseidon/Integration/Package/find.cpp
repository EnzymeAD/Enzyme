// RUN: rm -rf %t && mkdir %t
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/plain -DCMAKE_CXX_COMPILER=%clang++ -DPoseidon_DIR=%poseidon_package_dir -DPOSEIDON_MODE=plain > %t/plain.log 2>&1
// RUN: FileCheck --check-prefix=TREE --implicit-check-not=Warning -DDIR=%poseidon_package_dir %s < %t/plain.log
// RUN: %cmake --build %t/plain -v > %t/plain.build.log
// RUN: FileCheck --check-prefix=PLAINCMD %s < %t/plain.build.log
// RUN: %t/plain/host | FileCheck --check-prefix=OUT %s
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/gen -DCMAKE_CXX_COMPILER=%clang++ -DPoseidon_DIR=%poseidon_package_dir -DPOSEIDON_MODE=instrument > /dev/null
// RUN: %cmake --build %t/gen > /dev/null
// RUN: env POSEIDON_PROFILE_DIR=%t/prof %t/gen/host | FileCheck --check-prefix=OUT %s
// RUN: ls %t/prof | FileCheck --check-prefix=PROF %s
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/use -DCMAKE_CXX_COMPILER=%clang++ -DPoseidon_DIR=%poseidon_package_dir -DPOSEIDON_MODE=optimize -DPOSEIDON_PROFILE=%t/prof "-DPOSEIDON_FLAGS=-poseidon-tau=1e-6 -poseidon-cost-model=%host_cost_model -poseidon-enable-algebraic=0 -poseidon-print" > /dev/null
// RUN: %cmake --build %t/use -v 2>&1 | FileCheck --check-prefix=USE %s
// RUN: %t/use/host | FileCheck --check-prefix=OUT %s
// RUN: not %cmake %cmake_generator -S %S/../../Inputs/package -B %t/newer -DCMAKE_CXX_COMPILER=%clang++ -DPoseidon_DIR=%poseidon_package_dir -DPOSEIDON_MIN_VERSION=99 2>&1 | FileCheck --check-prefix=NEWER %s
// RUN: echo 'set(CMAKE_CXX_COMPILER_ID GNU)' > %t/gcc.cmake
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/gcc -DCMAKE_CXX_COMPILER=%clang++ -DCMAKE_PROJECT_INCLUDE=%t/gcc.cmake -DPoseidon_DIR=%poseidon_package_dir 2>&1 | FileCheck --check-prefix=COMPILER -DCOMPILER=GNU %s
// RUN: echo 'set(CMAKE_CXX_COMPILER_VERSION 9.0.1)' > %t/clang9.cmake
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/clang9 -DCMAKE_CXX_COMPILER=%clang++ -DCMAKE_PROJECT_INCLUDE=%t/clang9.cmake -DPoseidon_DIR=%poseidon_package_dir 2>&1 | FileCheck --check-prefix=COMPILER -DCOMPILER="Clang 9.0.1" %s
//
// The same from an installation of this build tree.
// RUN: %cmake --install %plugin_dir --prefix %t/inst > /dev/null
// RUN: %cmake --install %poseidon_package_dir --prefix %t/inst | FileCheck --check-prefix=INSTALL -DPREFIX=%t/inst %s
// RUN: %cmake %cmake_generator -S %S/../../Inputs/package -B %t/igen -DCMAKE_CXX_COMPILER=%clang++ -DCMAKE_PREFIX_PATH=%t/inst -DPOSEIDON_MODE=instrument > %t/igen.log
// RUN: FileCheck --check-prefix=INST -DLIBDIR=%install_libdir -DPREFIX=%t/inst %s < %t/igen.log
// RUN: %cmake --build %t/igen -v > %t/igen.build.log
// RUN: FileCheck --check-prefix=INSTCMD -DLIBDIR=%install_libdir -DPREFIX=%t/inst %s < %t/igen.build.log
// RUN: env POSEIDON_PROFILE_DIR=%t/iprof %t/igen/host | FileCheck --check-prefix=OUT %s
// RUN: ls %t/iprof | FileCheck --check-prefix=PROF %s
// RUN: test -x %t/inst/bin/poseidon-clang++
// RUN: env POSEIDON_ECHO=1 %t/inst/bin/poseidon-clang++ -poseidon-profile-generate %S/../../Inputs/package/host.cpp -### -o %t/inst.exe 2>&1 | FileCheck --check-prefix=INSTDRV -DLIBDIR=%install_libdir -DPREFIX=%t/inst %s
// RUN: %if cuda-toolkit %{ llvm-readelf -d %t/inst/bin/poseidon-calibrate-library-cuda | FileCheck --check-prefix=INSTCUDA -DCUDA=%cuda_lib_dir %s %}
// RUN: %if amdgpu-device-profiler %{ llvm-readelf -d %t/inst/bin/poseidon-calibrate-library-hip | FileCheck --check-prefix=INSTHIP -DROCM=%rocm_path %s %}
// RUN: %cmake --install %poseidon_package_dir --component dev --prefix %t/dev | FileCheck --check-prefix=DEV --implicit-check-not=libposeidon --implicit-check-not=poseidon-clang %s
// RUN: %if cuda-toolkit %{ %cmake --install %poseidon_package_dir --component shlib --prefix %t/shlib | FileCheck --check-prefix=SHLIB --implicit-check-not=poseidon.h --implicit-check-not=poseidon-clang %s %}
// RUN: rm %t/inst/lib/ClangEnzyme-*.so
// RUN: not %t/inst/bin/poseidon-clang++ -c %S/../../Inputs/package/host.cpp -o %t/none.o 2>&1 | FileCheck --check-prefix=NOPLUGIN -DPREFIX=%t/inst %s

// find_package(Poseidon) from the build tree and an installation: a target
// carries the plugin and the header and links no library.

// TREE: -- Poseidon {{[0-9.]+}} from [[DIR]]
// TREE-NEXT: -- Poseidon plugin {{.*}}/Enzyme/ClangEnzyme-{{[0-9]+}}.so
// TREE-NEXT: -- Poseidon include {{.*}}/include
// TREE-NEXT: -- Poseidon HIP {{ON gfx[0-9a-f]+|OFF }}{{$}}
// PLAINCMD: clang++ {{.*}}-fplugin={{[^ ]+}}/ClangEnzyme-{{[0-9]+}}.so -fpass-plugin={{[^ ]+}}/ClangEnzyme-{{[0-9]+}}.so -I{{[^ ]+}}/include
// OUT: wave 348.384
// PROF: {{^}}_Z4wavePKdPdi.fpprofile{{$}}
// USE: clang++ {{.*}}-Xclang -mllvm -Xclang -poseidon-profile-use={{[^ ]+}}/prof -Xclang -mllvm -Xclang -poseidon-tau=1e-6 -Xclang -mllvm -Xclang -poseidon-cost-model={{[^ ]+}}/cm_cpu_host.csv -Xclang -mllvm -Xclang -poseidon-enable-algebraic=0 -Xclang -mllvm -Xclang -poseidon-print -fplugin={{[^ ]+}}/ClangEnzyme-{{[0-9]+}}.so -fpass-plugin={{[^ ]+}}/ClangEnzyme-{{[0-9]+}}.so -I{{[^ ]+}}/include {{.*}}-c {{[^ ]+}}/host.cpp{{$}}
// USE: [poseidon] preprocess__Z4wavePKdPdi_poseidon_body: tau=1.000000e-06 S=
// USE: Applying solution for precision change All FP64(0%) + FP32(100%) (#0)
// USE: [poseidon] pin: _Z4wavePKdPdi:P0=All FP64(0%) + FP32(100%)
// USE: clang++ {{.*}}CMakeFiles/host.dir/host.cpp.o -o host && :{{$}}
// NEWER: Could not find a configuration file for package "Poseidon" that is
// NEWER: compatible with requested version "99"
// COMPILER: CMake Warning
// COMPILER: CXX compiler: [[COMPILER]]
// COMPILER: Poseidon's plugin loads into clang {{[0-9]+}} only
// INSTALL: -- Installing: [[PREFIX]]/bin/poseidon-clang++
// INST: -- Poseidon {{[0-9.]+}} from [[PREFIX]]/[[LIBDIR]]/cmake/Poseidon
// INST-NEXT: -- Poseidon plugin [[PREFIX]]/lib/ClangEnzyme-{{[0-9]+}}.so
// INST-NEXT: -- Poseidon include [[PREFIX]]/include
// INSTCMD: clang++ {{.*}}-fplugin=[[PREFIX]]/lib/ClangEnzyme-{{[0-9]+}}.so -fpass-plugin=[[PREFIX]]/lib/ClangEnzyme-{{[0-9]+}}.so -I[[PREFIX]]/include -Xclang -mllvm -Xclang -poseidon-profile-generate
// INSTCMD: CMakeFiles/host.dir/host.cpp.o -o host
// The installed driver takes all from its installation and stops when the
// plugin is missing.
// INSTDRV: clang{{.*}} -fplugin=[[PREFIX]]/lib/ClangEnzyme-{{[0-9]+}}.so
// INSTDRV-SAME: -I[[PREFIX]]/include
// INSTDRV-SAME: -o {{[^ ]+}}inst.exe{{ ?$}}
// The installed calibrators find the GEMM library beside them and the GPU
// toolkit of the build, and no build tree.
// INSTCUDA: Library runpath: [$ORIGIN/../lib:[[CUDA]]]
// INSTHIP: Library runpath: [$ORIGIN/../lib:$ORIGIN/../../Enzyme:[[ROCM]]/lib]
// DEV: /include/poseidon/poseidon.h
// DEV: /PoseidonConfig.cmake
// SHLIB: /lib/libposeidon_gemm_cuda.so
// NOPLUGIN: poseidon-clang++: error: Poseidon: Enzyme's plugin not found at [[PREFIX]]/lib/ClangEnzyme-{{[0-9]+}}.so; set POSEIDON_PLUGIN{{$}}
