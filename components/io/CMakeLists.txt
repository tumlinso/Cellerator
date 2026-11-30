include("${PROJECT_SOURCE_DIR}/cmake/CelleratorModuleInterfaces.cmake")
cellerator_require_module_scanner()
set(CMAKE_CXX_SCAN_FOR_MODULES ON)

option(CELLERATOR_IO_ENABLE_ANNDATA "Include the AnnData++ provider in native I/O" ON)
option(CELLERATOR_IO_ENABLE_RDS "Include the indexed RDS provider in native I/O" ON)
option(CELLERATOR_IO_ENABLE_MATRIX_MARKET "Include the Matrix Market and MEX provider in native I/O" ON)

add_library(cellerator_io STATIC cellerator.io.cc)
add_library(Cellerator::io ALIAS cellerator_io)
set_target_properties(cellerator_io PROPERTIES
    EXPORT_NAME io_binary CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
target_compile_features(cellerator_io PUBLIC cxx_std_20)
target_sources(cellerator_io PUBLIC FILE_SET CXX_MODULES FILES cellerator.io.ccm)
target_link_libraries(cellerator_io PUBLIC Cellerator::headers)
target_compile_definitions(cellerator_io PRIVATE
    CELLERATOR_IO_RDS=$<BOOL:${CELLERATOR_IO_ENABLE_RDS}>
    CELLERATOR_IO_ANNDATA=$<BOOL:${CELLERATOR_IO_ENABLE_ANNDATA}>
    CELLERATOR_IO_MATRIX_MARKET=$<BOOL:${CELLERATOR_IO_ENABLE_MATRIX_MARKET}>)

if(CELLERATOR_IO_ENABLE_RDS OR CELLERATOR_IO_ENABLE_MATRIX_MARKET)
    find_package(ZLIB REQUIRED)
    target_sources(cellerator_io PRIVATE gzip_seek.cc)
    target_link_libraries(cellerator_io PRIVATE ZLIB::ZLIB)
endif()
if(CELLERATOR_IO_ENABLE_RDS)
    find_package(Threads REQUIRED)
    target_sources(cellerator_io
        PRIVATE rds/source.cc rds/src/cellerator.rds.cc rds/src/dgcmatrix_rds.cc rds/src/rds_index.cc
        PUBLIC FILE_SET CXX_MODULES FILES rds/cellerator.rds.ccm)
    target_link_libraries(cellerator_io PRIVATE Threads::Threads)
    add_subdirectory(rds)
endif()
if(CELLERATOR_IO_ENABLE_ANNDATA)
    if(NOT TARGET anndatapp::anndatapp)
        if(NOT EXISTS "${PROJECT_SOURCE_DIR}/packages/anndatapp/CMakeLists.txt")
            message(FATAL_ERROR "Initialize packages/anndatapp or configure with CELLERATOR_IO_ENABLE_ANNDATA=OFF.")
        endif()
        add_subdirectory("${PROJECT_SOURCE_DIR}/packages/anndatapp" "${PROJECT_BINARY_DIR}/packages/anndatapp")
    endif()
    target_sources(cellerator_io
        PRIVATE anndata/source.cc anndata/cellerator.anndata.cc
        PUBLIC FILE_SET CXX_MODULES FILES anndata/cellerator.anndata.cppm)
    target_link_libraries(cellerator_io PUBLIC
        $<BUILD_INTERFACE:anndatapp::anndatapp> $<INSTALL_INTERFACE:anndatapp::anndatapp>)
endif()
if(CELLERATOR_IO_ENABLE_MATRIX_MARKET)
    target_sources(cellerator_io PRIVATE
        matrix_market/text.cc
        matrix_market/coordinate.cc
        matrix_market/index.cc
        matrix_market/mex.cc
        matrix_market/matrix_market.cc)
endif()

# CellShard can reuse the RDS BMI from a matching host build.
set(_rds_host_manifest "${PROJECT_BINARY_DIR}/CelleratorRdsHost.cmake")
if(CELLERATOR_IO_ENABLE_RDS AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
        AND CMAKE_GENERATOR STREQUAL "Ninja" AND NOT CELLERATOR_HAS_CUDA)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _rds_host_config)
    file(GENERATE OUTPUT "${_rds_host_manifest}" CONTENT
"set(Cellerator_RDS_HOST_FORMAT 1)
set(Cellerator_RDS_HOST_SOURCE_DIR [==[${PROJECT_SOURCE_DIR}]==])
set(Cellerator_RDS_HOST_COMPILER [==[${CMAKE_CXX_COMPILER}]==])
set(Cellerator_RDS_HOST_VERSION [==[${CMAKE_CXX_COMPILER_VERSION}]==])
set(Cellerator_RDS_HOST_CONFIG [==[$<CONFIG>]==])
set(Cellerator_RDS_HOST_FLAGS [==[${CMAKE_CXX_FLAGS}]==])
set(Cellerator_RDS_HOST_CONFIG_FLAGS [==[${CMAKE_CXX_FLAGS_${_rds_host_config}}]==])
set(Cellerator_RDS_HOST_BMI [==[${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/cellerator_io.dir/cellerator.io.rds.pcm]==])
set(Cellerator_RDS_HOST_LIBRARY [==[$<TARGET_FILE:cellerator_io>]==])
")
elseif(EXISTS "${_rds_host_manifest}")
    file(REMOVE "${_rds_host_manifest}")
endif()

install(TARGETS cellerator_io EXPORT CelleratorIoTargets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    FILE_SET CXX_MODULES DESTINATION "${CMAKE_INSTALL_DATADIR}/Cellerator/modules/io")
install(EXPORT CelleratorIoTargets NAMESPACE Cellerator::
    CXX_MODULES_DIRECTORY io-cxx-modules DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator")
configure_file(IoComponent.cmake.in IoComponent.cmake @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/IoComponent.cmake"
    "${PROJECT_SOURCE_DIR}/cmake/CelleratorModuleInterfaces.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator")

if(CELLERATOR_BUILD_TESTS)
    add_executable(cellerator_io_test tests/read.cc)
    set_target_properties(cellerator_io_test PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
    target_link_libraries(cellerator_io_test PRIVATE Cellerator::io)
    if(CELLERATOR_IO_ENABLE_RDS AND CELLERATOR_RDS_TEST_FIXTURE)
        target_compile_definitions(cellerator_io_test PRIVATE CELLERATOR_IO_TEST_RDS=1)
        target_link_libraries(cellerator_io_test PRIVATE Cellerator::execution_streaming)
        add_test(NAME cellerator-io-rds COMMAND cellerator_io_test "${CELLERATOR_RDS_TEST_FIXTURE}")
        set_tests_properties(cellerator-io-rds PROPERTIES FIXTURES_REQUIRED rds-fixture)
    else()
        add_test(NAME cellerator-io-buffers COMMAND cellerator_io_test)
    endif()
endif()

if(CELLERATOR_BUILD_TESTS AND CELLERATOR_IO_ENABLE_ANNDATA
    AND (ANNDATAPP_ENABLE_HDF5 OR ANNDATAPP_ENABLE_ZARR OR ANNDATAPP_HAS_HDF5 OR ANNDATAPP_HAS_ZARR))
    add_executable(cellerator_anndata_test anndata/tests/read.cpp)
    set_target_properties(cellerator_anndata_test PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
    target_link_libraries(cellerator_anndata_test PRIVATE Cellerator::io Cellerator::execution_streaming)
    add_test(NAME cellerator-anndata-read COMMAND cellerator_anndata_test)

    add_executable(cellerator_io_anndata_test tests/anndata.cc)
    set_target_properties(cellerator_io_anndata_test PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
    target_link_libraries(cellerator_io_anndata_test PRIVATE Cellerator::io)
    add_test(NAME cellerator-io-anndata COMMAND cellerator_io_anndata_test)
endif()

if(CELLERATOR_BUILD_TESTS AND CELLERATOR_IO_ENABLE_MATRIX_MARKET)
    add_executable(cellerator_io_matrix_market_test matrix_market/tests/read.cc)
    set_target_properties(cellerator_io_matrix_market_test PROPERTIES
        CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
    target_link_libraries(cellerator_io_matrix_market_test PRIVATE Cellerator::io ZLIB::ZLIB)
    add_test(NAME cellerator-io-matrix-market COMMAND cellerator_io_matrix_market_test)
endif()
