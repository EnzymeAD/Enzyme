# The programs a user runs: the driver poseidon-clang, the cost-model
# calibrator poseidon-calibrate with the GPU programs it runs, the
# condition-number run poseidon-kappa, the explanation reader poseidon-explain,
# and the Herbie the pass runs by default.

include(Herbie)

# --- poseidon-clang

if(Clang_FOUND)
  # The driver links LLVM and clang's driver library as clang's own tools do:
  # the shared libraries where LLVM and clang were built to link them.
  include(${CLANG_CMAKE_DIR}/AddClang.cmake)

  # One binary, two names: the C or the C++ clang, chosen from argv[0].
  set(LLVM_LINK_COMPONENTS Option Support TargetParser)
  add_llvm_executable(poseidon-clang driver/poseidon-clang.cpp)
  target_include_directories(
    poseidon-clang
    PRIVATE ${POSEIDON_INCLUDE_DIR} ${POSEIDON_SOURCE_DIR})
  target_compile_definitions(
    poseidon-clang
    PRIVATE
      POSEIDON_DRIVER_CLANG="${LLVM_TOOLS_BINARY_DIR}/clang"
      POSEIDON_DRIVER_CLANGXX="${LLVM_TOOLS_BINARY_DIR}/clang++"
      POSEIDON_DRIVER_PLUGIN="$<TARGET_FILE:ClangEnzyme-${LLVM_VERSION_MAJOR}>"
      POSEIDON_DRIVER_INCLUDE="${POSEIDON_INCLUDE_DIR}"
      POSEIDON_DRIVER_BINDIR="$<TARGET_FILE_DIR:poseidon-clang>"
      POSEIDON_DRIVER_INSTALL_INCLUDEDIR="${CMAKE_INSTALL_INCLUDEDIR}"
      POSEIDON_DRIVER_PROFILER_CUDA=$<BOOL:${POSEIDON_HAS_CUDA}>
      POSEIDON_DRIVER_PROFILER_HIP=$<BOOL:${POSEIDON_HAS_HIP}>
      POSEIDON_DRIVER_CUDA_ROOT="${POSEIDON_CUDA_ROOT}"
      POSEIDON_DRIVER_ROCM_ROOT="${POSEIDON_ROCM_PATH}")
  clang_target_link_libraries(poseidon-clang PRIVATE clangDriver)
  # Enzyme takes zlib out of LLVMSupport's interface for its table generator;
  # clang's driver library compresses offload bundles with it. Named here, zlib
  # precedes LLVMSupport on the link line, where a linker told to keep only the
  # libraries needed so far (GNU ld under gcc's defaults) would drop it.
  if(LLVM_ENABLE_ZLIB AND NOT LLVM_LINK_LLVM_DYLIB)
    target_link_libraries(poseidon-clang PRIVATE ZLIB::ZLIB)
    target_link_options(poseidon-clang PRIVATE LINKER:--no-as-needed)
  endif()
  add_dependencies(poseidon-clang ClangEnzyme-${LLVM_VERSION_MAJOR})
  add_custom_command(
    TARGET poseidon-clang
    POST_BUILD
    COMMAND
      ${CMAKE_COMMAND} -E create_symlink poseidon-clang
      $<TARGET_FILE_DIR:poseidon-clang>/poseidon-clang++)
  install(
    TARGETS poseidon-clang
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT poseidon-clang)
  install(
    FILES $<TARGET_FILE_DIR:poseidon-clang>/poseidon-clang++
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT poseidon-clang)
endif()

# --- poseidon-calibrate

# The GPU programs it runs, one per GPU runtime of the build: the operation
# microbenchmark, the streamed-traffic microbenchmark, and the library
# calibrator, which times the GEMM runtimes' entry points and so links them.
set(_calibrate_gpu_tools)
if(POSEIDON_HAS_CUDA)
  add_executable(poseidon-calibrate-ops-cuda calibrate/ops_gpu.cu)
  add_executable(poseidon-calibrate-stream-cuda calibrate/stream.cu)
  add_executable(poseidon-calibrate-library-cuda calibrate/library.cu)
  foreach(_tool ops stream library)
    target_include_directories(
      poseidon-calibrate-${_tool}-cuda
      PRIVATE
        ${POSEIDON_SOURCE_DIR} ${POSEIDON_SOURCE_DIR}/runtime
        ${POSEIDON_INCLUDE_DIR})
  endforeach()
  target_compile_definitions(
    poseidon-calibrate-library-cuda
    PRIVATE POSEIDON_TCEC=$<BOOL:${POSEIDON_HAS_TCEC}>)
  target_link_libraries(
    poseidon-calibrate-library-cuda
    PRIVATE poseidon_gemm_cuda CUDA::cublas CUDA::cudart)
  # CMake leaves the toolkit out of the run path here as well
  # (runtime/CMakeLists.txt).
  set_property(
    TARGET poseidon-calibrate-library-cuda
    PROPERTY BUILD_RPATH ${CUDAToolkit_LIBRARY_DIR})
  set_property(
    TARGET poseidon-calibrate-library-cuda
    PROPERTY INSTALL_RPATH "$ORIGIN/../lib;${CUDAToolkit_LIBRARY_DIR}")
  install(
    TARGETS poseidon-calibrate-ops-cuda poseidon-calibrate-stream-cuda
    poseidon-calibrate-library-cuda
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT poseidon-calibrate)
  list(APPEND _calibrate_gpu_tools poseidon-calibrate-ops-cuda
       poseidon-calibrate-stream-cuda poseidon-calibrate-library-cuda)
  # It compiles the harness of the in-kernel measurements.
  if(TARGET poseidon-clang)
    list(APPEND _calibrate_gpu_tools poseidon-clang)
  endif()
endif()
# poseidon_add_hip_tool(<name> <source> [<library>...])
# The program <name> compiled from <source> as HIP by the plugin's clang and
# linked with the libraries, of which the GEMM library is found in lib/ of an
# installation or in Enzyme/ of a build tree. The HIP runtime's own
# dependencies (the HSA runtime) resolve when a calibrator runs, so a host
# without the GPU stack links them too.
function(poseidon_add_hip_tool name src)
  set(_exe ${POSEIDON_BINARY_DIR}/bin/${name})
  set(_libs)
  if(ARGN)
    set(_libs -x none ${ARGN} -Wl,-rpath,$ORIGIN/../lib
        -Wl,-rpath,$ORIGIN/../../Enzyme)
  endif()
  add_custom_command(
    OUTPUT ${_exe}
    COMMAND
      ${POSEIDON_HIP_CXX}
      -I${POSEIDON_SOURCE_DIR}
      -I${POSEIDON_SOURCE_DIR}/runtime
      -I${POSEIDON_INCLUDE_DIR}
      ${CMAKE_CURRENT_SOURCE_DIR}/${src}
      ${_libs}
      -L${POSEIDON_ROCM_PATH}/lib
      -lamdhip64
      -Wl,-rpath,${POSEIDON_ROCM_PATH}/lib
      -Wl,--allow-shlib-undefined
      -o
      ${_exe}
    DEPENDS
      ${CMAKE_CURRENT_SOURCE_DIR}/${src}
      ${POSEIDON_RUNTIME_HEADERS}
      ${CMAKE_CURRENT_SOURCE_DIR}/calibrate/gpu_timing.h
      ${CMAKE_CURRENT_SOURCE_DIR}/calibrate/math_functions.def
      ${CMAKE_CURRENT_SOURCE_DIR}/calibrate/operand_min.h
      ${POSEIDON_SOURCE_DIR}/Techniques/Precision/IntegerConversions.h
      ${ARGN}
    VERBATIM)
  add_custom_target(${name} ALL DEPENDS ${_exe})
  install(
    PROGRAMS ${_exe}
    DESTINATION ${CMAKE_INSTALL_BINDIR}
    COMPONENT poseidon-calibrate)
endfunction()
if(POSEIDON_HAS_HIP)
  poseidon_add_hip_tool(poseidon-calibrate-ops-hip calibrate/ops_gpu.cu)
  poseidon_add_hip_tool(poseidon-calibrate-stream-hip calibrate/stream.cu)
  poseidon_add_hip_tool(
    poseidon-calibrate-library-hip calibrate/library.cu
    $<TARGET_FILE:poseidon_gemm_hip> ${POSEIDON_ROCM_PATH}/lib/libhipblas.so)
  add_dependencies(poseidon-calibrate-library-hip poseidon_gemm_hip)
  list(APPEND _calibrate_gpu_tools poseidon-calibrate-ops-hip
       poseidon-calibrate-stream-hip poseidon-calibrate-library-hip)
endif()

set(LLVM_LINK_COMPONENTS Support TargetParser)
add_llvm_executable(poseidon-calibrate calibrate/poseidon-calibrate.cpp
                    ${POSEIDON_SOURCE_DIR}/Model/CostTable.cpp)
target_include_directories(poseidon-calibrate PRIVATE ${POSEIDON_SOURCE_DIR})
target_compile_definitions(
  poseidon-calibrate
  PRIVATE
    POSEIDON_CALIBRATE_TCEC=$<BOOL:${POSEIDON_HAS_TCEC}>
    POSEIDON_CALIBRATE_HERBIE="${POSEIDON_HERBIE_BINARY_PATH}"
    POSEIDON_CALIBRATE_PYTHON="${POSEIDON_PYTHON}"
    POSEIDON_CALIBRATE_SRCDIR="${POSEIDON_SOURCE_DIR}")
if(_calibrate_gpu_tools)
  add_dependencies(poseidon-calibrate ${_calibrate_gpu_tools})
endif()
install(
  TARGETS poseidon-calibrate
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT poseidon-calibrate)
# The sources poseidon-calibrate runs.
install(
  FILES
  calibrate/inkernel.cu
  calibrate/gpu_timing.h
  calibrate/operand_min.h
  calibrate/math_functions.def
  calibrate/ops_cpu.py
  calibrate/herbie_platform.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/poseidon/tools/calibrate
  COMPONENT poseidon-calibrate)
install(
  FILES ${POSEIDON_SOURCE_DIR}/runtime/DeviceApi.h
  DESTINATION ${CMAKE_INSTALL_DATADIR}/poseidon/runtime
  COMPONENT poseidon-calibrate)
install(
  FILES ${POSEIDON_SOURCE_DIR}/runtime/profile/ProfileFormat.h
  DESTINATION ${CMAKE_INSTALL_DATADIR}/poseidon/runtime/profile
  COMPONENT poseidon-calibrate)

# --- poseidon-kappa and poseidon-explain

add_executable(poseidon-kappa kappa/poseidon-kappa.cpp)
target_include_directories(
  poseidon-kappa
  PRIVATE ${POSEIDON_SOURCE_DIR} ${POSEIDON_INCLUDE_DIR})
install(
  TARGETS poseidon-kappa
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT poseidon-kappa)
configure_file(
  explain/poseidon-explain ${POSEIDON_BINARY_DIR}/bin/poseidon-explain
  COPYONLY)
install(
  PROGRAMS explain/poseidon-explain
  DESTINATION ${CMAKE_INSTALL_BINDIR}
  COMPONENT poseidon-explain)
