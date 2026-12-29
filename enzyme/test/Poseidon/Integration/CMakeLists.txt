add_subdirectory(Model)
add_subdirectory(Package)
add_subdirectory(Pass)
add_subdirectory(Profile)
add_subdirectory(Sites)
add_subdirectory(Support)
add_subdirectory(Targets)
add_subdirectory(Techniques)
add_subdirectory(runtime)
add_subdirectory(tools)

add_lit_testsuite(
  check-poseidon-integration
  "Running Poseidon integration tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)
set_target_properties(check-poseidon-integration PROPERTIES FOLDER "Tests")
