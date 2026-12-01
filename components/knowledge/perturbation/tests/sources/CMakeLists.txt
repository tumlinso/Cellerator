set(snapshot "${CMAKE_CURRENT_SOURCE_DIR}/snapshot")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB fixture_payloads CONFIGURE_DEPENDS "${snapshot}/sha256-*.data")

add_custom_command(
    OUTPUT "${generated}/catalog.cc" "${generated}/Cellerator/knowledge/generated.hh" "${generated}/snapshot.json"
    COMMAND cellerator-knowledge compile --snapshot "${snapshot}" --output "${generated}"
    DEPENDS cellerator-knowledge "${snapshot}/snapshot.json" ${fixture_payloads}
    VERBATIM)
add_executable(cellerator_knowledge_source_test source_test.cc "${generated}/catalog.cc")
target_link_libraries(cellerator_knowledge_source_test PRIVATE Cellerator::knowledge_perturbation)
target_include_directories(cellerator_knowledge_source_test PRIVATE "${generated}")
add_test(NAME cellerator_knowledge_source_metadata COMMAND cellerator_knowledge_source_test)

add_test(NAME cellerator_knowledge_offline_compile
    COMMAND "${CMAKE_COMMAND}" "-DTOOL=$<TARGET_FILE:cellerator-knowledge>"
        "-DSNAPSHOT=${snapshot}" "-DGENERATED=${generated}"
        "-DSCRATCH=${CMAKE_CURRENT_BINARY_DIR}/offline-test"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/offline_test.cmake")
set_tests_properties(cellerator_knowledge_source_metadata cellerator_knowledge_offline_compile
    PROPERTIES LABELS "knowledge;host_only")
