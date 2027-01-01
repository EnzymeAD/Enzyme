add_subdirectory(Algebraic)
add_subdirectory(Matmul)
add_subdirectory(Precision)

# Run regression and unit tests
add_lit_testsuite(
  check-poseidon-techniques
  "Running Poseidon technique regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS
  ${POSEIDON_TEST_DEPS}
  ARGS
  -v)

set_target_properties(check-poseidon-techniques PROPERTIES FOLDER "Tests")
