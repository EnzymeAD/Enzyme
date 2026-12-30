foreach(plugin LLVMEnzyme ClangEnzyme LLDEnzyme)
  if(TARGET ${plugin}-${LLVM_VERSION_MAJOR})
    target_sources(
      ${plugin}-${LLVM_VERSION_MAJOR}
      PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/Core/Subgraph.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Model/CostTable.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Pass/Pipeline.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Sites/Annotations.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/Sites/CallSites.cpp)
    target_compile_definitions(
      ${plugin}-${LLVM_VERSION_MAJOR}
      PRIVATE ENZYME_POSEIDON=1)
    target_include_directories(
      ${plugin}-${LLVM_VERSION_MAJOR}
      PRIVATE ${ENZYME_SOURCE_DIR}/Enzyme ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
endforeach()
if(TARGET ClangEnzyme-${LLVM_VERSION_MAJOR})
  target_sources(
    ClangEnzyme-${LLVM_VERSION_MAJOR}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/Clang/PoseidonClang.cpp)
endif()
