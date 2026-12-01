include(GNUInstallDirs)

option(CELLERATOR_KNOWLEDGE_BUILD_TOOLS "Build the native knowledge fetch and compile commands" ON)
option(CELLERATOR_KNOWLEDGE_BUILD_EXAMPLES "Build the TAL1 and PBMC learning examples" OFF)
option(CELLERATOR_KNOWLEDGE_BUILD_BENCHMARK "Build the host relation cost comparison" OFF)
set(CELLERATOR_KNOWLEDGE_SNAPSHOT "" CACHE PATH "Directory containing a fetched knowledge snapshot.json")

set(perturbation "${CMAKE_CURRENT_SOURCE_DIR}/perturbation")
add_library(cellerator_knowledge_perturbation STATIC
    perturbation/src/binding.cc
    perturbation/src/annotation_crosswalk.cc
    perturbation/src/projection.cc
    perturbation/src/routing.cc)
add_library(Cellerator::knowledge_perturbation ALIAS cellerator_knowledge_perturbation)
set_target_properties(cellerator_knowledge_perturbation PROPERTIES EXPORT_NAME knowledge_perturbation CXX_EXTENSIONS OFF)
target_compile_features(cellerator_knowledge_perturbation PUBLIC cxx_std_20)
target_include_directories(cellerator_knowledge_perturbation PUBLIC
    $<BUILD_INTERFACE:${perturbation}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(cellerator_knowledge_perturbation PUBLIC
    Cellerator::headers Cellerator::knowledge_annotation)

if(CELLERATOR_ENABLE_MODULES)
    add_library(cellerator_knowledge_perturbation_interface STATIC)
    set_target_properties(cellerator_knowledge_perturbation_interface PROPERTIES
        EXPORT_NAME knowledge_perturbation_interface_binary CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON)
    target_compile_features(cellerator_knowledge_perturbation_interface PUBLIC cxx_std_20)
    target_include_directories(cellerator_knowledge_perturbation_interface PUBLIC
        $<BUILD_INTERFACE:${perturbation}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/annotation/include>
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_sources(cellerator_knowledge_perturbation_interface PUBLIC FILE_SET CXX_MODULES
        BASE_DIRS perturbation/src FILES perturbation/src/cellerator.knowledge.perturbation.ccm)
    target_link_libraries(cellerator_knowledge_perturbation PUBLIC
        $<BUILD_INTERFACE:cellerator_knowledge_perturbation_interface>)
    install(TARGETS cellerator_knowledge_perturbation_interface EXPORT CelleratorPerturbationModuleTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        FILE_SET CXX_MODULES DESTINATION "${CMAKE_INSTALL_DATADIR}/Cellerator/modules")
    install(EXPORT CelleratorPerturbationModuleTargets NAMESPACE Cellerator::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator" CXX_MODULES_DIRECTORY perturbation-modules)
endif()

if(CELLERATOR_KNOWLEDGE_BUILD_TOOLS)
    add_subdirectory(perturbation/tools tools)
endif()
if(CELLERATOR_KNOWLEDGE_SNAPSHOT)
    if(NOT TARGET cellerator-knowledge)
        message(FATAL_ERROR "A knowledge snapshot requires CELLERATOR_KNOWLEDGE_BUILD_TOOLS=ON")
    endif()
    set(lock "${CELLERATOR_KNOWLEDGE_SNAPSHOT}/snapshot.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${lock}")
    file(READ "${lock}" manifest)
    string(JSON records LENGTH "${manifest}" records)
    set(knowledge_snapshot_inputs "${lock}")
    if(records GREATER 0)
        math(EXPR last "${records}-1")
        foreach(i RANGE 0 ${last})
            string(JSON file GET "${manifest}" records ${i} file)
            string(LENGTH "${file}" length)
            if(NOT file MATCHES "^sha256-[a-f0-9]+[.]data$" OR NOT length EQUAL 76)
                message(FATAL_ERROR "Invalid content filename in knowledge snapshot: ${file}")
            endif()
            list(APPEND knowledge_snapshot_inputs "${CELLERATOR_KNOWLEDGE_SNAPSHOT}/${file}")
        endforeach()
    endif()
    set(generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(catalog_header "${generated}/Cellerator/knowledge/generated.hh")
    add_custom_command(OUTPUT "${generated}/catalog.cc" "${catalog_header}" "${generated}/snapshot.json"
        COMMAND cellerator-knowledge compile --snapshot "${CELLERATOR_KNOWLEDGE_SNAPSHOT}" --output "${generated}"
        DEPENDS cellerator-knowledge ${knowledge_snapshot_inputs}
        COMMENT "Verify the pinned knowledge sources and compile their catalog" VERBATIM)
    add_library(cellerator_knowledge_catalog STATIC "${generated}/catalog.cc" "${catalog_header}")
    add_library(Cellerator::knowledge_catalog ALIAS cellerator_knowledge_catalog)
    set_target_properties(cellerator_knowledge_catalog PROPERTIES EXPORT_NAME knowledge_catalog CXX_EXTENSIONS OFF)
    target_link_libraries(cellerator_knowledge_catalog PUBLIC Cellerator::knowledge_perturbation)
    target_include_directories(cellerator_knowledge_catalog PUBLIC
        $<BUILD_INTERFACE:${generated}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    install(TARGETS cellerator_knowledge_catalog EXPORT CelleratorKnowledgeTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(FILES "${catalog_header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/knowledge")
    install(FILES "${generated}/snapshot.json" DESTINATION "${CMAKE_INSTALL_DATADIR}/Cellerator/knowledge")
elseif(CELLERATOR_KNOWLEDGE_BUILD_EXAMPLES OR CELLERATOR_KNOWLEDGE_BUILD_BENCHMARK)
    message(FATAL_ERROR "Select a fetched directory with CELLERATOR_KNOWLEDGE_SNAPSHOT to build knowledge consumers")
endif()

install(TARGETS cellerator_knowledge_perturbation EXPORT CelleratorKnowledgeTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(EXPORT CelleratorKnowledgeTargets NAMESPACE Cellerator:: DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator")
install(FILES KnowledgeComponent.cmake DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator")
install(DIRECTORY "${perturbation}/include/Cellerator" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")

if(CELLERATOR_BUILD_TESTS)
    add_subdirectory(perturbation/tests/binding tests/binding)
    add_subdirectory(perturbation/tests/projection tests/projection)
    add_subdirectory(perturbation/tests/routing tests/routing)
    if(CELLERATOR_KNOWLEDGE_BUILD_TOOLS)
        add_subdirectory(perturbation/tests/sources tests/sources)
    endif()
endif()
if(CELLERATOR_KNOWLEDGE_BUILD_EXAMPLES)
    include(../../examples/regulatory_knowledge/tal1.cmake)
    include(../../examples/regulatory_knowledge/pbmc.cmake)
endif()
if(CELLERATOR_KNOWLEDGE_BUILD_BENCHMARK)
    include(../../bench/knowledge/costs.cmake)
endif()
