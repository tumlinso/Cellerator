add_executable(cellerator_atlas "${CMAKE_CURRENT_LIST_DIR}/main.cc")
target_link_libraries(cellerator_atlas PRIVATE Cellerator::io)
if(CELLERATOR_IO_ENABLE_ANNDATA)
    target_compile_definitions(cellerator_atlas PRIVATE CELLERATOR_ATLAS_ANNDATA=1)
endif()
set_target_properties(cellerator_atlas PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
