add_executable(cellerator_knowledge_tal1 "${CMAKE_CURRENT_LIST_DIR}/tal1.cc")
target_link_libraries(cellerator_knowledge_tal1 PRIVATE
    cellerator_knowledge_catalog Cellerator::knowledge_perturbation)
target_compile_features(cellerator_knowledge_tal1 PRIVATE cxx_std_20)
set_target_properties(cellerator_knowledge_tal1 PROPERTIES CXX_EXTENSIONS OFF)

if(CELLERATOR_BUILD_TESTS)
    add_test(NAME knowledge_tal1 COMMAND cellerator_knowledge_tal1)
    set_tests_properties(knowledge_tal1 PROPERTIES SKIP_RETURN_CODE 77)
endif()
