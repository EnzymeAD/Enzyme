# The programs a user runs: the driver poseidon-clang, the condition-number
# run poseidon-kappa, the explanation reader poseidon-explain, and the Herbie
# the pass runs by default.

include(Herbie)

# --- poseidon-clang

poseidon_gemm_cuda_link_files(_rt_libs)
# Comma-separated: a compile definition is no CMake list.
string(JOIN "," POSEIDON_DRIVER_GEMM_LIBS ${_rt_libs})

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
    POSEIDON_DRIVER_PLUGIN_NAME="${POSEIDON_PLUGIN_TARGET}${CMAKE_SHARED_MODULE_SUFFIX}"
    POSEIDON_DRIVER_PLUGIN="$<TARGET_FILE:${POSEIDON_PLUGIN_TARGET}>"
    POSEIDON_DRIVER_ENZYME="${POSEIDON_ENZYME_PLUGIN}"
    POSEIDON_DRIVER_ENZYME_HIP_OPTION="${POSEIDON_ENZYME_HIP_OPTION}"
    POSEIDON_DRIVER_INCLUDE="${POSEIDON_INCLUDE_DIR}"
    POSEIDON_DRIVER_LIBDIR="${POSEIDON_BINARY_DIR}/lib"
    POSEIDON_DRIVER_BINDIR="$<TARGET_FILE_DIR:poseidon-clang>"
    POSEIDON_DRIVER_INSTALL_LIBDIR="${CMAKE_INSTALL_LIBDIR}"
    POSEIDON_DRIVER_INSTALL_INCLUDEDIR="${CMAKE_INSTALL_INCLUDEDIR}"
    POSEIDON_DRIVER_PROFILER_CUDA=$<BOOL:${POSEIDON_HAS_CUDA}>
    POSEIDON_DRIVER_PROFILER_HIP=$<BOOL:${POSEIDON_HAS_HIP}>
    POSEIDON_DRIVER_GEMM_LIBS="${POSEIDON_DRIVER_GEMM_LIBS}"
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
add_dependencies(poseidon-clang ${POSEIDON_PLUGIN_TARGET})
if(TARGET ClangEnzyme-${LLVM_VERSION_MAJOR})
  add_dependencies(poseidon-clang ClangEnzyme-${LLVM_VERSION_MAJOR})
endif()
add_custom_command(
  TARGET poseidon-clang
  POST_BUILD
  COMMAND
    ${CMAKE_COMMAND} -E create_symlink poseidon-clang
    $<TARGET_FILE_DIR:poseidon-clang>/poseidon-clang++)
install(
  TARGETS poseidon-clang
  EXPORT PoseidonTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(
  CODE
  "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink
             poseidon-clang
             \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}/poseidon-clang++\")")

# --- poseidon-kappa and poseidon-explain

add_executable(poseidon-kappa kappa/poseidon-kappa.cpp)
target_include_directories(
  poseidon-kappa
  PRIVATE ${POSEIDON_SOURCE_DIR} ${POSEIDON_INCLUDE_DIR})
install(
  TARGETS poseidon-kappa
  EXPORT PoseidonTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(PROGRAMS explain/poseidon-explain DESTINATION ${CMAKE_INSTALL_BINDIR})
