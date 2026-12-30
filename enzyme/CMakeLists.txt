cmake_minimum_required(VERSION 3.13)
project(Enzyme)

include(CMakePackageConfigHelpers)
include(CheckIncludeFile)
include(CheckIncludeFileCXX)

set(ENZYME_MAJOR_VERSION 0)
set(ENZYME_MINOR_VERSION 0)
set(ENZYME_PATCH_VERSION 79)
set(ENZYME_VERSION
    ${ENZYME_MAJOR_VERSION}.${ENZYME_MINOR_VERSION}.${ENZYME_PATCH_VERSION})

add_definitions(-DENZYME_VERSION_MAJOR=${ENZYME_MAJOR_VERSION})
add_definitions(-DENZYME_VERSION_MINOR=${ENZYME_MINOR_VERSION})
add_definitions(-DENZYME_VERSION_PATCH=${ENZYME_PATCH_VERSION})

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED ENZYME_CONFIGURED_WITH_PRESETS)
  set(CMAKE_CXX_FLAGS
      "-Wall -fno-rtti ${CMAKE_CXX_FLAGS} -Werror=implicit-fallthrough -Werror=unused-variable -Werror=dangling-else -Werror=unused-but-set-variable -Werror=return-type -Werror=nonnull -Werror=unused-result -Werror=reorder -Werror=switch")
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g -ggdb")
  set(CMAKE_CXX_FLAGS_RELEASE "-O2")
  set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -ggdb -fno-omit-frame-pointer")
endif()

#SET(CMAKE_CXX_FLAGS_DEBUG  "-O0 -g -fno-omit-frame-pointer -fsanitize=address")
# SET(CMAKE_LINKER_FLAGS_DEBUG "${CMAKE_LINKER_FLAGS_DEBUG}
# -fno-omit-frame-pointer -fsanitize=address")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(ENZYME_ENABLE_PLUGINS "Enable Clang/LLD/Opt plugins" ON)
option(ENZYME_ENABLE_BENCHMARKS "Enable benchmarks" OFF)
option(ENZYME_BC_LOADER "Enable bitcode loader" ON)
option(ENZYME_FORTRAN "Build Enzyme Fortran bindings" OFF)
option(ENZYME_CLANG "Build enzyme clang plugin" ON)
option(ENZYME_FLANG "Build enzyme flang plugin" OFF)
option(ENZYME_MLIR "Build enzyme mlir plugin" OFF)
option(ENZYME_POSEIDON "Build enzyme with poseidon" OFF)
option(
  ENZYME_IFX "Enable enzyme support for the Intel Fortran compiler IFX" OFF)
option(ENZYME_EXTERNAL_SHARED_LIB "Build external shared library" OFF)
option(
  ENZYME_APPLE_DYNAMIC_LOOKUP
  "On Apple, link Enzyme shared library with -flat_namespace/-undefined,dynamic_lookup instead of linking LLVM"
  OFF)
option(ENZYME_STATIC_LIB "Build static library" OFF)
option(ENZYME_WARN_COMPILER
       "Warn if enzyme detects potentially incompatible compiler" ON)
option(ENZYME_ENABLE_REACTANT "Build support library for Reactant C++ frontend"
       OFF)
set(ENZYME_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(ENZYME_BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR})
set(Fortran_COMPILER ${CMAKE_Fortran_COMPILER})
list(APPEND CMAKE_MODULE_PATH "${ENZYME_SOURCE_DIR}/cmake/modules")

set(LLVM_SHLIBEXT "${CMAKE_SHARED_MODULE_SUFFIX}")
if(APPLE)
  set(LLVM_SHLIBEXT ".dylib")
endif()
message(LLVM_SHLIBEXT = ${LLVM_SHLIBEXT})

set(LLVM_MAIN_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

function(enzyme_llvm_config out_var)
  set(${out_var} "" PARENT_SCOPE)
  if(NOT LLVM_CONFIG)
    return()
  endif()
  execute_process(
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE
    COMMAND "${LLVM_CONFIG}" ${ARGN}
    RESULT_VARIABLE llvm_config_result
    OUTPUT_VARIABLE llvm_config_output
    ERROR_VARIABLE llvm_config_error)
  if(NOT llvm_config_result EQUAL 0)
    message(WARNING "`${LLVM_CONFIG} ${ARGN}` failed: ${llvm_config_error}")
    return()
  endif()
  # llvm-config prints native paths, CMake wants forward slashes.
  file(TO_CMAKE_PATH "${llvm_config_output}" llvm_config_output)
  set(${out_var} "${llvm_config_output}" PARENT_SCOPE)
endfunction()

function(enzyme_find_llvm_package_dir pkg config_file lib_file out_var)
  set(${out_var} "" PARENT_SCOPE)
  set(cmake_dirs)
  foreach(cmake_dir "${LLVM_DIR}" "${LLVM_CONFIG_CMAKE_DIR}")
    if(cmake_dir)
      get_filename_component(parent_dir "${cmake_dir}" DIRECTORY)
      list(APPEND cmake_dirs "${parent_dir}")
    endif()
  endforeach()
  if(LLVM_CONFIG_LIBDIR)
    list(APPEND cmake_dirs "${LLVM_CONFIG_LIBDIR}/cmake")
  endif()
  foreach(root_dir "${LLVM_CONFIG_PREFIX}" "${LLVM_DIR}")
    if(root_dir)
      list(APPEND cmake_dirs "${root_dir}/lib/cmake" "${root_dir}/lib64/cmake")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES cmake_dirs)
  foreach(cmake_dir IN LISTS cmake_dirs)
    if(EXISTS "${cmake_dir}/${pkg}/${config_file}"
       AND EXISTS "${cmake_dir}/../${lib_file}")
      get_filename_component(found_dir "${cmake_dir}/${pkg}" REALPATH)
      set(${out_var} "${found_dir}" PARENT_SCOPE)
      return()
    endif()
  endforeach()
endfunction()

if(NOT LLVM_CONFIG)
  set(llvm_config_versioned_names)
  # This makes distros decentrailize their toolchain then ship llvm-config-x happy.
  foreach(llvm_config_major RANGE 15 40)
    list(APPEND llvm_config_versioned_names "llvm-config-${llvm_config_major}")
  endforeach()
  list(REVERSE llvm_config_versioned_names)
  set(llvm_config_names llvm-config ${llvm_config_versioned_names})

  if(LLVM_DIR)
    find_program(
      LLVM_CONFIG
      NAMES ${llvm_config_names}
      PATHS "${LLVM_DIR}/bin" "${LLVM_DIR}/../../../bin" NO_DEFAULT_PATH
      DOC "llvm-config used to locate LLVM, Clang and MLIR")
  endif()
  find_program(
    LLVM_CONFIG
    NAMES ${llvm_config_names}
    DOC "llvm-config used to locate LLVM, Clang and MLIR")
endif()
message("llvm-config: ${LLVM_CONFIG}")

enzyme_llvm_config(LLVM_CONFIG_VERSION --version)
enzyme_llvm_config(LLVM_CONFIG_CMAKE_DIR --cmakedir)
enzyme_llvm_config(LLVM_CONFIG_PREFIX --prefix)
enzyme_llvm_config(LLVM_CONFIG_LIBDIR --libdir)
enzyme_llvm_config(LLVM_CONFIG_BINDIR --bindir)

if(LLVM_CONFIG_CMAKE_DIR)
  get_filename_component(
    LLVM_CONFIG_CMAKE_DIR "${LLVM_CONFIG_CMAKE_DIR}"
    REALPATH)
endif()

if(NOT LLVM_DIR)
  if(NOT LLVM_CONFIG_CMAKE_DIR)
    message(
      SEND_ERROR
        "No LLVM_DIR given and no usable llvm-config found, pass -DLLVM_CONFIG=<path to llvm-config> or -DLLVM_DIR=<prefix>/lib/cmake/llvm")
  endif()
  set(LLVM_DIR "${LLVM_CONFIG_CMAKE_DIR}")
  message("LLVM_DIR from `${LLVM_CONFIG} --cmakedir`: ${LLVM_DIR}")
endif()

get_filename_component(
  LLVM_ABSOLUTE_DIR "${LLVM_DIR}"
  REALPATH
  BASE_DIR "${CMAKE_BINARY_DIR}")

if(NOT EXISTS "${LLVM_DIR}")
  message("Looking for LLVM_DIR at ${LLVM_DIR}")
  message(SEND_ERROR "The given LLVM_DIR (${LLVM_DIR}) does not exist. Typo?")
endif()

set(LLVM_DIR "${LLVM_ABSOLUTE_DIR}" CACHE FILEPATH "b" FORCE)

# LLVM_DIR may point at an install prefix or a build tree rather than at the
# directory holding LLVMConfig.cmake.
if(NOT EXISTS "${LLVM_DIR}/LLVMConfig.cmake")
  set(llvm_cmake_dir "")
  if(LLVM_CONFIG_CMAKE_DIR)
    # llvm-config knows which library directory is really used (lib, lib64).
    string(FIND "${LLVM_CONFIG_CMAKE_DIR}" "${LLVM_DIR}/" llvm_cmake_dir_offset)
    if(llvm_cmake_dir_offset EQUAL 0)
      set(llvm_cmake_dir "${LLVM_CONFIG_CMAKE_DIR}")
    endif()
  endif()
  if(llvm_cmake_dir)
    set(LLVM_DIR "${llvm_cmake_dir}")
  elseif(EXISTS "${LLVM_DIR}/lib/cmake/llvm/LLVMConfig.cmake")
    set(LLVM_DIR "${LLVM_DIR}/lib/cmake/llvm")
  elseif(EXISTS "${LLVM_DIR}/lib64/cmake/llvm/LLVMConfig.cmake")
    set(LLVM_DIR "${LLVM_DIR}/lib64/cmake/llvm")
  endif()
endif()

message("LLVM ABS DIR " ${LLVM_DIR})

message("CMAKE_PREFIX_PATH " ${CMAKE_PREFIX_PATH})

find_package(LLVM REQUIRED CONFIG)

if(NOT LLVM_ENABLE_PLUGINS)
  message("LLVM_ENABLE_PLUGINS OFF")
  message("Setting ENZYME_ENABLE_PLUGINS OFF")
  set(ENZYME_ENABLE_PLUGINS OFF)
endif()

if((NOT ENZYME_EXTERNAL_SHARED_LIB)
   AND (NOT ENZYME_ENABLE_PLUGINS) AND (NOT ENZYME_ENABLE_REACTANT))
  message("ENZYME_EXTERNAL_SHARED_LIB OFF")
  message("ENZYME_ENABLE_PLUGINS OFF")
  message("ENZYME_ENABLE_REACTANT OFF")
  message(
    SEND_ERROR
      "You have selected a build without creating the Enzyme plugin, nor Enzyme as a shared library, nor the support library for Reactant C++ -- and nothing will be built.")
endif()

if(NOT DEFINED LLVM_EXTERNAL_LIT)
  # An LLVM build tree generates llvm-lit into its binary directory. Installed
  # LLVMs usually do not ship it at all, hence the plain "lit" fallback, which
  # is resolved from the PATH (pip install lit) when the tests run.
  set(llvm_lit_hints)
  foreach(bin_dir "${LLVM_CONFIG_BINDIR}" "${LLVM_TOOLS_BINARY_DIR}"
          "${LLVM_DIR}/../../../bin" "${LLVM_DIR}/bin")
    if(bin_dir)
      list(APPEND llvm_lit_hints "${bin_dir}")
    endif()
  endforeach()
  find_program(
    LLVM_EXTERNAL_LIT
    NAMES llvm-lit lit
    HINTS ${llvm_lit_hints}
    DOC "lit used to run the Enzyme test suite")
  if(NOT LLVM_EXTERNAL_LIT)
    set(LLVM_EXTERNAL_LIT lit)
    message("no lit found, try to install lit using pip install lit")
  endif()
endif()

if(LLVM_EXTERNAL_LIT MATCHES "/")
  # ABSOLUTE, not REALPATH: a distro lit is often a dispatcher symlink (Gentoo
  # python-exec) that refuses to run under its resolved name.
  get_filename_component(
    LLVM_ABSOLUTE_LIT "${LLVM_EXTERNAL_LIT}"
    ABSOLUTE
    BASE_DIR "${CMAKE_BINARY_DIR}")
  set(LLVM_EXTERNAL_LIT "${LLVM_ABSOLUTE_LIT}" CACHE FILEPATH "a" FORCE)
else()
  set(LLVM_EXTERNAL_LIT "${LLVM_EXTERNAL_LIT}" CACHE FILEPATH "a" FORCE)
endif()
message("found llvm lit " ${LLVM_EXTERNAL_LIT})

list(INSERT CMAKE_PREFIX_PATH 0 "${LLVM_DIR}")
message("LLVM dir ${LLVM_DIR}")

if(ENZYME_CLANG)
  if(Clang_DIR)
    get_filename_component(
      Clang_ABSOLUTE_DIR "${Clang_DIR}"
      REALPATH
      BASE_DIR "${CMAKE_BINARY_DIR}")
    set(Clang_DIR "${Clang_ABSOLUTE_DIR}" CACHE FILEPATH "b" FORCE)
    message("clang dir defined ${Clang_DIR}")
  else()
    enzyme_find_llvm_package_dir(clang ClangConfig.cmake libclangBasic.a Clang_DIR)
    message("clang dir detected from LLVM ${Clang_DIR}")
  endif()
  if(Clang_DIR)
    list(INSERT CMAKE_PREFIX_PATH 0 "${Clang_DIR}")
  else()
    message("no clang found alongside ${LLVM_DIR}")
    message("pass -DClang_DIR=<prefix>/lib/cmake/clang for the clang plugin")
  endif()
endif()

# FlangEnzyme brings FlangEnzymeMLIR, which needs flang's pipeline callbacks.
if(ENZYME_FLANG AND LLVM_VERSION_MAJOR GREATER_EQUAL 24)
  set(ENZYME_MLIR ON CACHE BOOL "Build enzyme mlir plugin" FORCE)
endif()

if(ENZYME_MLIR)
  if(MLIR_DIR)
    get_filename_component(
      MLIR_ABSOLUTE_DIR "${MLIR_DIR}"
      REALPATH
      BASE_DIR "${CMAKE_BINARY_DIR}")
    set(MLIR_DIR "${MLIR_ABSOLUTE_DIR}" CACHE FILEPATH "b" FORCE)
    message("MLIR dir defined ${MLIR_DIR}")
  else()
    enzyme_find_llvm_package_dir(mlir MLIRConfig.cmake libMLIRIR.a MLIR_DIR)
    message("mlir dir detected from LLVM ${MLIR_DIR}")
  endif()
  if(MLIR_DIR)
    list(INSERT CMAKE_PREFIX_PATH 0 "${MLIR_DIR}")
  else()
    message(
      SEND_ERROR
        "MLIR requested but not found alongside ${LLVM_DIR}, pass -DMLIR_DIR=<prefix>/lib/cmake/mlir")
  endif()
endif()

if(ENZYME_IFX)
  add_definitions(-DENZYME_IFX=1)
  message("Building with support for the Intel Fortran compiler IFX")
endif()

list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(AddLLVM)

message("clang dir ${Clang_DIR}")
message("mlir dir ${MLIR_DIR}")

if(Clang_DIR)
  find_package(Clang REQUIRED CONFIG PATHS ${Clang_DIR} NO_DEFAULT_PATH)
  if(${Clang_FOUND})
    include_directories(${CLANG_INCLUDE_DIRS})
    message("clang inc dir ${CLANG_INCLUDE_DIRS}")
    add_definitions(${CLANG_DEFINITIONS})
  endif()
else()
  set(Clang_FOUND 0)
endif()
message("found Clang ${Clang_FOUND}")

if(MLIR_DIR)
  find_package(MLIR REQUIRED CONFIG PATHS ${MLIR_DIR} NO_DEFAULT_PATH)
  if(${MLIR_FOUND})
    include_directories(${MLIR_INCLUDE_DIRS})
    message("MLIR inc dir ${MLIR_INCLUDE_DIRS}")
    add_definitions(${MLIR_DEFINITIONS})
    add_definitions(-DENZYME_MLIR=1)
    list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
    include(TableGen)
    include(AddMLIR)
  endif()
else()
  set(MLIR_FOUND 0)
endif()
message("found MLIR ${MLIR_FOUND}")

# FlangConfig.cmake references MLIR's imported targets, so Flang must be found
# after MLIR or Flang_FOUND is false.
if(DEFINED Flang_DIR)
  find_package(Flang CONFIG PATHS ${Flang_DIR} NO_DEFAULT_PATH)
  if(${Flang_FOUND})
    include_directories(${FLANG_INCLUDE_DIRS})
    message("flang inc dir ${FLANG_INCLUDE_DIRS}")
  endif()
else()
  set(Flang_FOUND 0)
endif()
message("found Flang ${Flang_FOUND}")
# include(AddClang)

# LLVM_DEFINITIONS is a single space-separated string; split it so each flag is
# its own definition (since LLVM 22 it starts with -D_GLIBCXX_USE_CXX11_ABI=1).
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})
include_directories(${LLVM_INCLUDE_DIRS})
message("LLVM_INSTALL_PREFIX: ${LLVM_INSTALL_PREFIX}")
message("LLVM_INCLUDE_DIRS: ${LLVM_INCLUDE_DIRS}")
message("found LLVM definitions " ${LLVM_DEFINITIONS})
message("found LLVM version " ${LLVM_VERSION_MAJOR})

if(LLVM_VERSION_MAJOR LESS 15)
  message(FATAL_ERROR "LLVM version < 15 is not supported")
endif()

option(ENZYME_FLANG_VERSION "Build for non-version compliant FLANG" OFF)
if(ENZYME_FLANG_VERSION)
  add_definitions(-DFLANG=1)
endif()

# A snapshot of LLVM 22, such as the LLVM of ROCm 7.2 (22.0.0git), can predate
# API changes of the LLVM 22 release that the code uses (intrinsic names,
# SCEVExpander, PassPlugin.h): then ENZYME_LLVM22_PRERELEASE makes the code
# take the LLVM 21 branch there.
function(enzyme_check_llvm22_release_api)
  include(CheckCXXSourceCompiles)
  set(CMAKE_REQUIRED_INCLUDES ${LLVM_INCLUDE_DIRS})
  # Compile only: no LLVM library to link.
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
  check_cxx_source_compiles(
    "
#if !__has_include(\"llvm/Plugins/PassPlugin.h\")
#error \"no llvm/Plugins/PassPlugin.h\"
#endif
#include \"llvm/IR/IntrinsicsNVPTX.h\"
#include \"llvm/Transforms/Utils/ScalarEvolutionExpander.h\"
#include <type_traits>
static_assert(std::is_constructible<llvm::SCEVExpander, llvm::ScalarEvolution &, const char *, bool>::value, \"\");
int main() { return llvm::Intrinsic::nvvm_barrier_cta_red_and_aligned_all + llvm::Intrinsic::nvvm_ex2_approx; }"
    ENZYME_LLVM22_RELEASE_API)
endfunction()
if(LLVM_VERSION_MAJOR EQUAL 22)
  enzyme_check_llvm22_release_api()
  if(NOT ENZYME_LLVM22_RELEASE_API)
    message(
            "LLVM 22 snapshot without the API of the LLVM 22 release: ENZYME_LLVM22_PRERELEASE")
    add_definitions(-DENZYME_LLVM22_PRERELEASE=1)
  endif()
endif()

# Offer the user the choice of overriding the installation directories
set(INSTALL_INCLUDE_DIR include
    CACHE PATH "Installation directory for header files")
if(WIN32 AND NOT CYGWIN)
  set(DEF_INSTALL_CMAKE_DIR CMake)
else()
  set(DEF_INSTALL_CMAKE_DIR lib/cmake/Enzyme)
endif()
set(INSTALL_CMAKE_DIR ${DEF_INSTALL_CMAKE_DIR}
    CACHE PATH "Installation directory for CMake files")

list(GET LLVM_INCLUDE_DIRS 0 LLVM_IDIR)
message("first llvm include directory" ${LLVM_IDIR})

file(READ ${LLVM_IDIR}/llvm/Analysis/ScalarEvolution.h INPUT_TEXT)
string(REPLACE private public INPUT_TEXT "${INPUT_TEXT}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/include/SCEV/ScalarEvolution.h"
     "${INPUT_TEXT}")

file(READ ${LLVM_IDIR}/llvm/Analysis/TargetLibraryInfo.h INPUT_TEXT)
string(REPLACE "class TargetLibraryInfo {" "class TargetLibraryInfo {public:"
       INPUT_TEXT "${INPUT_TEXT}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/include/SCEV/TargetLibraryInfo.h"
     "${INPUT_TEXT}")

file(READ ${LLVM_IDIR}/llvm/Transforms/Utils/ScalarEvolutionExpander.h
     INPUT_TEXT)

find_library(MPFR_LIB_PATH mpfr)
check_include_file("mpfr.h" HAS_MPFR_H)
message("MPFR lib: " ${MPFR_LIB_PATH})
message("MPFR header: " ${HAS_MPFR_H})

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/include/SCEV/ScalarEvolutionExpander.h"
     "${INPUT_TEXT}")

include_directories("${CMAKE_CURRENT_BINARY_DIR}/include")

add_subdirectory(tools)
add_subdirectory(Enzyme)
if(ENZYME_BC_LOADER)
  add_subdirectory(BCLoad)
endif()
if(ENZYME_FORTRAN)
  add_subdirectory(Fortran)
endif()
if(ENZYME_POSEIDON)
  add_subdirectory(Poseidon)
endif()
if(ENZYME_ENABLE_PLUGINS)
  add_subdirectory(test)
endif()

# The benchmarks data are not in git-exported source archives to minimize size.
# Only add the benchmarks if the directory exists.
if(ENZYME_ENABLE_PLUGINS AND ENZYME_ENABLE_BENCHMARKS)
  include(FetchContent)
  fetchcontent_declare(
    cpu_benchmarks
    GIT_REPOSITORY https://github.com/EnzymeAD/enzyme-benchmarks
    GIT_TAG "ba60574cfb85ff48c56ae0d576740f4ab3ce1043")

  if(NOT cpu_benchmarks_POPULATED)
    fetchcontent_populate(cpu_benchmarks)

    add_subdirectory(
      ${cpu_benchmarks_SOURCE_DIR} ${cpu_benchmarks_BINARY_DIR}
      EXCLUDE_FROM_ALL)
  endif()
endif()

# Make relative paths absolute (needed later on)
foreach(p LIB BIN INCLUDE CMAKE)
  set(var INSTALL_${p}_DIR)
  if(NOT IS_ABSOLUTE "${${var}}")
    set(${var} "${CMAKE_INSTALL_PREFIX}/${${var}}")
  endif()
endforeach()

if(ENZYME_ENABLE_PLUGINS)
  export(
    TARGETS LLVMEnzyme-${LLVM_VERSION_MAJOR}
    FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")

  if(${Clang_FOUND})
    export(
      TARGETS ClangEnzyme-${LLVM_VERSION_MAJOR}
      APPEND
      FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
    export(
      TARGETS ClangEnzymeFlags
      APPEND
      FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")

    file(GLOB_RECURSE ENZYME_INCLUDES CONFIGURE_DEPENDS
         "${CMAKE_CURRENT_SOURCE_DIR}/include/*")
    set(bundled_includes
        "${CMAKE_CURRENT_BINARY_DIR}/Enzyme/Clang/bundled_includes.h")
    list(APPEND ENZYME_INCLUDES
         ${CMAKE_CURRENT_SOURCE_DIR}/scripts/bundle-includes.sh)
    add_custom_command(
      OUTPUT ${bundled_includes}
      COMMAND
        ${CMAKE_CURRENT_SOURCE_DIR}/scripts/bundle-includes.sh
        ${CMAKE_CURRENT_SOURCE_DIR}/include/enzyme/enzyme ${bundled_includes}
      DEPENDS ${ENZYME_INCLUDES}
      COMMENT "Bundling includes"
      VERBATIM)
    add_custom_target(bundled_includes_target DEPENDS ${bundled_includes})
    add_dependencies(ClangEnzyme-${LLVM_VERSION_MAJOR} bundled_includes_target)
    target_include_directories(
      ClangEnzyme-${LLVM_VERSION_MAJOR}
      PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/Enzyme/Clang/")
  endif()

  if(${ENZYME_FLANG})
    export(
      TARGETS FlangEnzyme-${LLVM_VERSION_MAJOR}
      APPEND
      FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
  endif()

  export(
    TARGETS LLDEnzyme-${LLVM_VERSION_MAJOR}
    APPEND
    FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
endif() #ENZYME_ENABLE_PLUGINS

export(
  TARGETS LLDEnzymeFlags
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
export(
  TARGETS LLDEnzymeAssumeUnknownNoFree
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
export(
  TARGETS LLDEnzymeLooseTypeFlags
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
export(
  TARGETS LLDEnzymePrintTypeFlags
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
export(
  TARGETS LLDEnzymePrintFlags
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
export(
  TARGETS LLDEnzymeNoStrictAliasingFlags
  APPEND
  FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")

if(ENZYME_ENABLE_REACTANT)
  export(
    TARGETS EnzymeReactantSupport-${LLVM_VERSION_MAJOR}
    APPEND
    FILE "${PROJECT_BINARY_DIR}/EnzymeTargets.cmake")
endif()

export(PACKAGE Enzyme)

set(CONF_LLVM_VERSION_MAJOR ${LLVM_VERSION_MAJOR})
set(CONF_LLVM_VERSION_MINOR ${LLVM_VERSION_MINOR})
set(CONF_LLVM_VERSION_PATCH ${LLVM_VERSION_PATCH})
set(CONF_LLVM_DIR ${LLVM_DIR})
set(CONF_LLVM_BINARY_DIR ${LLVM_BINARY_DIR})
if(${Clang_FOUND})
  get_property(CONF_CLANG_EXE TARGET clang PROPERTY LOCATION)
else()
  set(CONF_CLANG_EXE "")
endif()

set(CONF_INCLUDE_DIRS lib)
configure_file(
  cmake/EnzymeConfig.cmake.in "${PROJECT_BINARY_DIR}/EnzymeConfig.cmake"
  @ONLY)

set(CONF_INCLUDE_DIRS lib)
configure_file(
  cmake/EnzymeConfig.cmake.in
  "${PROJECT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/EnzymeConfig.cmake"
  @ONLY)

configure_file(
  cmake/EnzymeConfigVersion.cmake.in
  "${PROJECT_BINARY_DIR}/EnzymeConfigVersion.cmake"
  @ONLY)

install(
  FILES "${PROJECT_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/EnzymeConfig.cmake"
  "${PROJECT_BINARY_DIR}/EnzymeConfigVersion.cmake"
  DESTINATION "${INSTALL_CMAKE_DIR}"
  COMPONENT dev)

install(EXPORT EnzymeTargets DESTINATION "${INSTALL_CMAKE_DIR}" COMPONENT dev)
