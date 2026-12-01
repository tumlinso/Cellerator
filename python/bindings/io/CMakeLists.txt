if(NOT TARGET Cellerator::io)
    message(FATAL_ERROR "CELLERATOR_ENABLE_IO_PYTHON requires CELLERATOR_ENABLE_IO")
endif()

include(GNUInstallDirs)
include("${PROJECT_SOURCE_DIR}/cmake/CelleratorModuleInterfaces.cmake")
cellerator_require_module_scanner()
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(cellerator_python_io MODULE NO_EXTRAS module.cc)
set_target_properties(cellerator_python_io PROPERTIES
    OUTPUT_NAME _io
    CXX_EXTENSIONS OFF
    CXX_SCAN_FOR_MODULES ON)
target_link_libraries(cellerator_python_io PRIVATE Cellerator::io)
if(TARGET Cellerator::io_autoload)
    target_sources(cellerator_python_io PRIVATE autoload.cc autoload_annotation.cc collection_read.cc)
    set_source_files_properties(autoload.cc autoload_annotation.cc collection_read.cc
        PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    if(CELLERATOR_IO_ENABLE_NATIVE)
        target_sources(cellerator_python_io PRIVATE open_collection.cc)
        set_source_files_properties(open_collection.cc PROPERTIES CXX_SCAN_FOR_MODULES OFF)
    endif()
    target_link_libraries(cellerator_python_io PRIVATE Cellerator::io_autoload)
    target_compile_definitions(cellerator_python_io PRIVATE CELLERATOR_IO_PYTHON_AUTOLOAD=1)
    foreach(provider IN ITEMS RDS ANNDATA MATRIX_MARKET NATIVE)
        if(CELLERATOR_IO_ENABLE_${provider})
            target_compile_definitions(cellerator_python_io PRIVATE CELLERATOR_IO_PYTHON_${provider}=1)
        endif()
    endforeach()
endif()
if(TARGET Cellerator::preprocess)
    target_link_libraries(cellerator_python_io PRIVATE Cellerator::preprocess)
    target_compile_definitions(cellerator_python_io PRIVATE CELLERATOR_IO_PYTHON_PREPROCESS=1)
endif()

install(TARGETS cellerator_python_io
    LIBRARY DESTINATION cellerator COMPONENT Python
    RUNTIME DESTINATION cellerator COMPONENT Python)
if(NOT TARGET cellerator_python_extensions)
    add_custom_target(cellerator_python_extensions)
endif()
add_dependencies(cellerator_python_extensions cellerator_python_io)
