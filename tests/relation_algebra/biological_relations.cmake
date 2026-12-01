add_executable(biological_relations_example ${CELLERATOR_CHECK_EXCLUDE_FROM_ALL}
    "${PROJECT_SOURCE_DIR}/tests/relation_algebra/biological_relations.cc")
target_link_libraries(biological_relations_example PRIVATE Cellerator::headers)
set_target_properties(biological_relations_example PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CELLERATOR_BUILD_TESTS)
    add_test(NAME biological_relations_example COMMAND biological_relations_example)
    set_tests_properties(biological_relations_example PROPERTIES LABELS "biology;host_only")
endif()
