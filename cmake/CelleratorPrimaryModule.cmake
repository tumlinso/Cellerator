add_library(cellerator_module STATIC)
add_library(Cellerator::cellerator ALIAS cellerator_module)
set_target_properties(cellerator_module PROPERTIES EXPORT_NAME module_interface_binary CXX_EXTENSIONS OFF)
target_compile_features(cellerator_module PUBLIC cxx_std_20)
target_link_libraries(cellerator_module PUBLIC Cellerator::tensor)
target_sources(cellerator_module PUBLIC FILE_SET CXX_MODULES
    BASE_DIRS "${PROJECT_SOURCE_DIR}/src"
    FILES "${PROJECT_SOURCE_DIR}/src/cellerator.ccm"
          "${PROJECT_SOURCE_DIR}/src/tensor/cellerator.tensor-partition.ccm")

# Export the actual Clang/Ninja host build products for a separate configure.
if(CELLERATOR_ENABLE_CUDA STREQUAL "OFF" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang"
   AND CMAKE_GENERATOR STREQUAL "Ninja")
    set(_host_target "${CMAKE_CXX_COMPILER_TARGET}")
    if(NOT _host_target)
        execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
            OUTPUT_VARIABLE _host_target OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY)
    endif()
    get_target_property(_host_standard cellerator_module CXX_STANDARD)
    if(NOT _host_standard OR _host_standard LESS 20)
        set(_host_standard 20)
    endif()
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _host_config)
    set(_host_bmi_dir "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/cellerator_module.dir")
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/CelleratorHostModules.cmake" CONTENT
"set(Cellerator_HOST_MODULE_FORMAT 1)
set(Cellerator_HOST_MODULE_SOURCE_DIR [==[${PROJECT_SOURCE_DIR}]==])
set(Cellerator_HOST_MODULE_CLANG_VERSION [==[${CMAKE_CXX_COMPILER_VERSION}]==])
set(Cellerator_HOST_MODULE_TARGET [==[${_host_target}]==])
set(Cellerator_HOST_MODULE_CONFIG [==[${CMAKE_BUILD_TYPE}]==])
set(Cellerator_HOST_MODULE_CXX_STANDARD ${_host_standard})
set(Cellerator_HOST_MODULE_CXX_FLAGS [==[${CMAKE_CXX_FLAGS}]==])
set(Cellerator_HOST_MODULE_CONFIG_FLAGS [==[${CMAKE_CXX_FLAGS_${_host_config}}]==])
set(Cellerator_HOST_MODULE_PRIMARY [==[${_host_bmi_dir}/cellerator.pcm]==])
set(Cellerator_HOST_MODULE_TENSOR [==[${_host_bmi_dir}/cellerator-tensor.pcm]==])
set(Cellerator_HOST_MODULE_LIBRARIES [==[$<TARGET_FILE:cellerator_module>;$<TARGET_FILE:cellerator_block_masked>]==])
")
    unset(_host_target)
    unset(_host_standard)
    unset(_host_config)
    unset(_host_bmi_dir)
endif()

install(TARGETS cellerator_module EXPORT CelleratorModuleTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT NativeData
    FILE_SET CXX_MODULES DESTINATION ${CMAKE_INSTALL_DATADIR}/Cellerator/modules COMPONENT NativeData)
install(EXPORT CelleratorModuleTargets NAMESPACE Cellerator::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Cellerator
    CXX_MODULES_DIRECTORY core-modules COMPONENT NativeData)
