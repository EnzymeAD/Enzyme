# The runtime of a program Poseidon compiled: the profiler, which the plugin
# carries as bitcode and links into the modules it compiles, and the GEMM
# runtimes, one shared library for each GPU runtime of the build
# (POSEIDON_HAS_CUDA, POSEIDON_HAS_HIP) from the same sources, which the program
# opens at the first library call a matrix product is rewritten into.

# The headers the runtime sources include, for the HIP compiles' dependencies.
set(POSEIDON_RUNTIME_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/DeviceApi.h
    ${CMAKE_CURRENT_SOURCE_DIR}/gemm/LibraryCalls.h
    ${CMAKE_CURRENT_SOURCE_DIR}/gemm/LibraryCalls.def
    ${CMAKE_CURRENT_SOURCE_DIR}/gemm/GemmRuntime.h
    ${CMAKE_CURRENT_SOURCE_DIR}/profile/DeviceProfiler.h
    ${CMAKE_CURRENT_SOURCE_DIR}/profile/ProfileFormat.h
    ${CMAKE_CURRENT_SOURCE_DIR}/profile/ShadowTable.h
    ${CMAKE_CURRENT_SOURCE_DIR}/gemm/SchemeConstants.h
    ${POSEIDON_INCLUDE_DIR}/poseidon/poseidon.h)
set(POSEIDON_RUNTIME_HEADERS ${POSEIDON_RUNTIME_HEADERS} PARENT_SCOPE)

# poseidon_embed_runtime(<name> <source> <consumer> COMPILE <command>...
#                        [DEFINES <definition>...])
# <source> as bitcode the plugin carries and links into the modules it
# compiles: compiled by COMPILE and embedded as the array k<name> of
# <name>.inc, which the plugin source <consumer> includes, compiled with
# DEFINES. Does nothing without a clang++.
function(poseidon_embed_runtime name source consumer)
  if(NOT POSEIDON_HAS_CLANGXX)
    return()
  endif()
  cmake_parse_arguments(PARSE_ARGV 3 _arg "" "" "COMPILE;DEFINES")
  set(_src ${CMAKE_CURRENT_SOURCE_DIR}/${source})
  set(_bc ${POSEIDON_BINARY_DIR}/${name}.bc)
  set(_inc ${POSEIDON_BINARY_DIR}/${name}.inc)
  add_custom_command(
    OUTPUT ${_bc}
    COMMAND
      ${_arg_COMPILE}
      -I${POSEIDON_INCLUDE_DIR}
      -I${CMAKE_CURRENT_SOURCE_DIR}
      -emit-llvm
      -c
      ${_src}
      -o
      ${_bc}
    DEPENDS ${_src} ${POSEIDON_RUNTIME_HEADERS}
    WORKING_DIRECTORY ${POSEIDON_BINARY_DIR}
    VERBATIM)
  add_custom_command(
    OUTPUT ${_inc}
    COMMAND
      ${CMAKE_COMMAND} -DIN=${_bc} -DOUT=${_inc} -DNAME=k${name} -P
      ${POSEIDON_SOURCE_DIR}/cmake/EmbedFile.cmake
    DEPENDS ${_bc} ${POSEIDON_SOURCE_DIR}/cmake/EmbedFile.cmake
    VERBATIM)
  add_custom_target(poseidon_embed_${name} DEPENDS ${_inc})
  add_dependencies(PoseidonObjects poseidon_embed_${name})
  set_property(
    SOURCE ${consumer}
    DIRECTORY ${POSEIDON_SOURCE_DIR}
    APPEND
    PROPERTY COMPILE_DEFINITIONS ${_arg_DEFINES})
  set_property(
    SOURCE ${consumer}
    DIRECTORY ${POSEIDON_SOURCE_DIR}
    APPEND
    PROPERTY OBJECT_DEPENDS ${_inc})
endfunction()

# --- The profiler

# The host profiler, and the shadows of host sites, which replace malloc: to
# the compiler, the calls of it there are calls like any other. Both are linked
# into code of every language and relocation model.
set(_host_compile
    ${LLVM_TOOLS_BINARY_DIR}/clang++
    -std=c++17
    -O2
    -fPIC
    -ffp-contract=off
    -fno-exceptions
    -fno-rtti)
poseidon_embed_runtime(
  HostProfiler
  profile/Profiler.cpp
  ${POSEIDON_SOURCE_DIR}/Support/HostRuntime.cpp
  COMPILE
  ${_host_compile}
  DEFINES
  POSEIDON_HOST_RUNTIME=1)
poseidon_embed_runtime(
  HostShadows profile/Shadows.cpp ${POSEIDON_SOURCE_DIR}/Support/HostRuntime.cpp
  COMPILE ${_host_compile} -fno-builtin)

# The host half of the device profiler, for the host modules of each GPU runtime
# of the build.
if(POSEIDON_HAS_CUDA)
  poseidon_embed_runtime(
    DeviceProfilerHostCUDA
    profile/DeviceProfilerHost.cpp
    ${POSEIDON_SOURCE_DIR}/Support/HostRuntime.cpp
    COMPILE
    ${_host_compile}
    -isystem
    ${POSEIDON_CUDA_ROOT}/include
    DEFINES
    POSEIDON_DEVICE_PROFILER_HOST_CUDA=1)
endif()
if(POSEIDON_HAS_HIP)
  poseidon_embed_runtime(
    DeviceProfilerHostHIP
    profile/DeviceProfilerHost.cpp
    ${POSEIDON_SOURCE_DIR}/Support/HostRuntime.cpp
    COMPILE
    ${_host_compile}
    -D__HIP_PLATFORM_AMD__
    -isystem
    ${POSEIDON_ROCM_PATH}/include
    DEFINES
    POSEIDON_DEVICE_PROFILER_HOST_HIP=1)
endif()

# The device half, linked into each device module compiled for profile
# generation.
# The NVPTX architecture only admits the atomics the source uses; the code is
# generated for the GPU of the module the bitcode is linked into.
if(POSEIDON_HAS_CUDA)
  poseidon_embed_runtime(
    DeviceProfiler
    profile/DeviceProfilerDevice.cu
    ${POSEIDON_SOURCE_DIR}/Targets/NVPTX.cpp
    COMPILE
    ${LLVM_TOOLS_BINARY_DIR}/clang++
    -x
    cuda
    --cuda-device-only
    --cuda-gpu-arch=sm_60
    --cuda-path=${POSEIDON_CUDA_ROOT}
    -std=c++17
    -O3
    DEFINES
    POSEIDON_DEVICE_PROFILER=1)
endif()
# It links the ROCm device libraries of that processor (printf's hostcall),
# which differ per ISA, so the plugin links it only into modules for that
# processor.
if(POSEIDON_HAS_HIP)
  poseidon_embed_runtime(
    DeviceProfilerAMDGPU
    profile/DeviceProfilerDevice.cu
    ${POSEIDON_SOURCE_DIR}/Targets/AMDGPU.cpp
    COMPILE
    ${POSEIDON_HIP_CXX}
    --cuda-device-only
    --no-gpu-bundle-output
    -fgpu-rdc
    DEFINES
    POSEIDON_DEVICE_PROFILER_AMDGPU=1
    POSEIDON_DEVICE_PROFILER_AMDGPU_ARCH="${POSEIDON_AMDGPU_ARCH}")
endif()

# --- The GEMM runtimes

poseidon_embed_runtime(
  LibraryCalls gemm/LibraryCalls.cpp
  ${POSEIDON_SOURCE_DIR}/Support/HostRuntime.cpp COMPILE ${_host_compile})

# Native, Ozaki-II and direct for every GPU runtime; TCEC on cuMpSGEMM for
# CUDA only. Each library is installed beside Enzyme's plugins, to lib/, and
# finds the libraries it calls where it was linked.
set(_gemm_sources gemm/OzakiII.cu gemm/Direct.cu)
if(POSEIDON_HAS_CUDA)
  add_library(poseidon_gemm_cuda SHARED ${_gemm_sources})
  set_target_properties(
    poseidon_gemm_cuda
    PROPERTIES CUDA_RUNTIME_LIBRARY Shared INSTALL_RPATH_USE_LINK_PATH ON)
  # CMake leaves the toolkit out of the run path, as a directory nvcc links from
  # by itself.
  set_property(
    TARGET poseidon_gemm_cuda
    PROPERTY BUILD_RPATH ${CUDAToolkit_LIBRARY_DIR})
  set_property(
    TARGET poseidon_gemm_cuda
    PROPERTY INSTALL_RPATH ${CUDAToolkit_LIBRARY_DIR})
  # Optimized in every build type but Debug, as LLVM's own runtimes are;
  # -Xcompiler, since nvcc warns when its own -O is given twice.
  target_compile_options(
    poseidon_gemm_cuda
    PRIVATE $<$<NOT:$<CONFIG:Debug>>:-Xcompiler=-O3>)
  target_include_directories(
    poseidon_gemm_cuda
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${POSEIDON_INCLUDE_DIR})
  target_link_libraries(poseidon_gemm_cuda PRIVATE CUDA::cublas CUDA::cudart)
  if(POSEIDON_HAS_TCEC)
    target_sources(poseidon_gemm_cuda PRIVATE gemm/Tcec.cu)
    target_include_directories(
      poseidon_gemm_cuda
      PRIVATE ${POSEIDON_CUMPSGEMM_ROOT}/include)
    # cuMpSGEMM defines cuBLAS's GEMM entry points and comes after cuBLAS, so
    # that a call of cuBLAS reaches cuBLAS.
    target_link_libraries(
      poseidon_gemm_cuda
      PRIVATE ${POSEIDON_CUMPSGEMM_ROOT}/build/libcumpsgemm.so)
  endif()
  install(TARGETS poseidon_gemm_cuda LIBRARY DESTINATION lib COMPONENT shlib)
endif()
if(POSEIDON_HAS_HIP)
  # Compiled in the Poseidon build directory, from which clang derives the CUID
  # in the objects' symbols. The HIP headers define CUDA's directed-rounding
  # intrinsics (the Ozaki-II scaling's __dadd_ru, __fsub_rd, ...) only under
  # OCML_BASIC_ROUNDED_OPERATIONS.
  set(_objs)
  foreach(_src ${_gemm_sources})
    get_filename_component(_stem ${_src} NAME_WE)
    set(_obj ${POSEIDON_BINARY_DIR}/hip/poseidon_gemm_hip/${_stem}.o)
    add_custom_command(
      OUTPUT ${_obj}
      COMMAND
        ${POSEIDON_HIP_CXX}
        -fPIC
        -DOCML_BASIC_ROUNDED_OPERATIONS
        -I${CMAKE_CURRENT_SOURCE_DIR}
        -I${POSEIDON_INCLUDE_DIR}
        -c
        ${CMAKE_CURRENT_SOURCE_DIR}/${_src}
        -o
        ${_obj}
      DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${_src} ${POSEIDON_RUNTIME_HEADERS}
      WORKING_DIRECTORY ${POSEIDON_BINARY_DIR}
      VERBATIM)
    list(APPEND _objs ${_obj})
  endforeach()
  add_library(poseidon_gemm_hip SHARED ${_objs})
  set_target_properties(
    poseidon_gemm_hip
    PROPERTIES LINKER_LANGUAGE CXX INSTALL_RPATH_USE_LINK_PATH ON)
  target_link_libraries(
    poseidon_gemm_hip
    PRIVATE
      ${POSEIDON_ROCM_PATH}/lib/libhipblas.so
      ${POSEIDON_ROCM_PATH}/lib/libamdhip64.so)
  install(TARGETS poseidon_gemm_hip LIBRARY DESTINATION lib COMPONENT shlib)
endif()
