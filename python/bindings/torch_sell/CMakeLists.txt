find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_library(CELLERATOR_TORCH_SELL_PYTHON_LIBRARY
    NAMES torch_python
    PATHS "${CELLERATOR_TORCH_LIB_DIR}"
    NO_DEFAULT_PATH REQUIRED)

pybind11_add_module(cellerator_python_torch_sell MODULE NO_EXTRAS
    "${CMAKE_CURRENT_LIST_DIR}/python_module.cc")
set_target_properties(cellerator_python_torch_sell PROPERTIES
    OUTPUT_NAME _torch_sell)
target_link_libraries(cellerator_python_torch_sell PRIVATE
    Cellerator::torch_sell "${CELLERATOR_TORCH_SELL_PYTHON_LIBRARY}")

install(TARGETS cellerator_python_torch_sell
    LIBRARY DESTINATION cellerator/tensor COMPONENT Python
    RUNTIME DESTINATION cellerator/tensor COMPONENT Python)

if(NOT TARGET cellerator_python_extensions)
    add_custom_target(cellerator_python_extensions)
endif()
add_dependencies(cellerator_python_extensions cellerator_python_torch_sell)

if(CELLERATOR_BUILD_TESTS)
    set(_sell_python_runner [=[
import runpy
import sys
import cellerator.tensor
cellerator.tensor.__path__.insert(0, sys.argv.pop(1))
runpy.run_path(sys.argv.pop(1), run_name="__main__")
]=])
    foreach(_sell_test_device IN ITEMS host cuda)
        if(_sell_test_device STREQUAL "host")
            set(_sell_test_class SellHostTests)
        else()
            set(_sell_test_class SellCudaTests)
        endif()
        add_test(NAME cellerator_torch_sell_python_${_sell_test_device}
            COMMAND "${Python_EXECUTABLE}" -c "${_sell_python_runner}"
                "$<TARGET_FILE_DIR:cellerator_python_torch_sell>"
                "${PROJECT_SOURCE_DIR}/tests/interop/test_sell_tensor.py"
                "${_sell_test_class}")
        set_tests_properties(cellerator_torch_sell_python_${_sell_test_device} PROPERTIES
            ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/python")
    endforeach()
endif()
