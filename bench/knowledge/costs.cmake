find_package(PkgConfig REQUIRED)
pkg_check_modules(CELLERATOR_KNOWLEDGE_OPENBLAS REQUIRED IMPORTED_TARGET openblas)
add_executable(cellerator_knowledge_cost "${CMAKE_CURRENT_LIST_DIR}/cost.cc")
target_link_libraries(cellerator_knowledge_cost PRIVATE
    cellerator_knowledge_catalog Cellerator::knowledge_perturbation Cellerator::cpu_numerics
    PkgConfig::CELLERATOR_KNOWLEDGE_OPENBLAS)
if(CELLERATOR_BUILD_TESTS)
    add_test(NAME cellerator-knowledge-cost-equivalence COMMAND cellerator_knowledge_cost --check)
    set_tests_properties(cellerator-knowledge-cost-equivalence PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;OPENBLAS_NUM_THREADS=1")
endif()
