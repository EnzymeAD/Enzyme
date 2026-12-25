# POSEIDON_HERBIE_BINARY_PATH, the Herbie executable the rewriting pass shells
# out to unless a compile names one with -poseidon-herbie-binary:
# POSEIDON_HERBIE_BINARY, the one POSEIDON_BUILD_HERBIE builds from source, or
# none. No platform is compiled into the binary: the device is not known at
# build time, so each device's platform is generated from its cost model CSV
# and passed to Herbie by path.
if(POSEIDON_HERBIE_BINARY AND POSEIDON_BUILD_HERBIE)
  message(
    FATAL_ERROR
      "POSEIDON_HERBIE_BINARY and POSEIDON_BUILD_HERBIE each give the "
      "pass its Herbie; set one of them")
endif()
set(POSEIDON_HERBIE_BINARY_PATH "${POSEIDON_HERBIE_BINARY}")
if(POSEIDON_BUILD_HERBIE)
  include(ExternalProject)
  # Names the checkout too: ExternalProject does not build again when only
  # GIT_TAG changes.
  set(_herbie_commit 884621aac3aa8a0b8f0801b67330d885ada158b0)
  # Racket packages of this checkout alone, not the user's.
  set(_raco ${CMAKE_COMMAND} -E env PLTADDONDIR=<SOURCE_DIR>/racket-packages
      raco)
  set(_raco_install
      ${_raco}
      pkg
      install
      --auto
      --no-docs
      --batch
      --skip-installed)
  # Built from the source tree, not installed as a Racket package: the module
  # names raco exe embeds are then `syntax/platform-language`, the language
  # herbie_platform.py names in the platforms it writes.
  externalproject_add(
    herbie
    GIT_REPOSITORY https://github.com/herbie-fp/herbie
    GIT_TAG ${_herbie_commit}
    PREFIX ${POSEIDON_BINARY_DIR}/herbie-${_herbie_commit}
    UPDATE_COMMAND ""
    CONFIGURE_COMMAND ""
    BUILD_IN_SOURCE 1
    BUILD_COMMAND cargo build --release --manifest-path=egg-herbie/Cargo.toml
    COMMAND ${_raco_install} ./egg-herbie
    COMMAND ${_raco_install} fpbench rival rival3
    COMMAND mkdir -p herbie-compiled/
    COMMAND
      ${_raco}
      exe
      -o
      herbie
      --orig-exe
      --embed-dlls
      --vv
      src/main.rkt
    COMMAND ${_raco} distribute herbie-compiled herbie
    INSTALL_COMMAND
      ${CMAKE_COMMAND} -E make_directory ${POSEIDON_BINARY_DIR}/herbie/install
    COMMAND
      ${CMAKE_COMMAND} -E copy_directory <SOURCE_DIR>/herbie-compiled
      ${POSEIDON_BINARY_DIR}/herbie/install/herbie)
  set(POSEIDON_HERBIE_BINARY_PATH
      "${POSEIDON_BINARY_DIR}/herbie/install/herbie/bin/herbie")
endif()
set(POSEIDON_HERBIE_BINARY_PATH "${POSEIDON_HERBIE_BINARY_PATH}"
    CACHE INTERNAL "Herbie executable the pass runs by default")
if(POSEIDON_HERBIE_BINARY_PATH)
  message(STATUS "Poseidon: herbie = ${POSEIDON_HERBIE_BINARY_PATH}")
else()
  message(STATUS "Poseidon: no Herbie, so no algebraic rewrites by default")
endif()
