# A HIP project on find_package(Poseidon): SOURCE into the object libraries k
# and k_rdc under Poseidon::${ACTION}. Nothing links.
cmake_minimum_required(VERSION 3.18)
project(PoseidonPackageHIP LANGUAGES CXX)

set(SOURCE "" CACHE FILEPATH "HIP source")
set(AMDGPU_ARCH "" CACHE STRING "Processor the device code is compiled for")
set(ROCM_PATH "" CACHE PATH "ROCm installation")
set(ACTION ProfileGenerate CACHE STRING "Plain, ProfileGenerate or ProfileUse")
set(PLUGIN_FLAGS "" CACHE STRING "Flags of Poseidon and Enzyme")
set(DEFINES "" CACHE STRING "Preprocessor definitions")

set(POSEIDON_GPU_RUNTIME HIP)
find_package(Poseidon CONFIG REQUIRED)

add_library(hip_device INTERFACE)
target_compile_options(
  hip_device
  INTERFACE -x hip --offload-arch=${AMDGPU_ARCH} --rocm-path=${ROCM_PATH})

separate_arguments(PLUGIN_FLAGS UNIX_COMMAND "${PLUGIN_FLAGS}")
list(TRANSFORM PLUGIN_FLAGS PREPEND "SHELL:${POSEIDON_MLLVM} ")

configure_file(${SOURCE} ${CMAKE_BINARY_DIR}/k.cpp COPYONLY)
foreach(target k k_rdc)
  add_library(${target} OBJECT ${CMAKE_BINARY_DIR}/k.cpp)
  target_link_libraries(${target} PRIVATE hip_device Poseidon::${ACTION})
  if(PLUGIN_FLAGS)
    target_compile_options(${target} PRIVATE ${PLUGIN_FLAGS})
  endif()
  if(DEFINES)
    target_compile_definitions(${target} PRIVATE ${DEFINES})
  endif()
endforeach()
target_compile_options(k_rdc PRIVATE -fgpu-rdc)
