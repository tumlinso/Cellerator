cmake_minimum_required(VERSION 3.28)
project(CelleratorNumericalConsumer LANGUAGES CXX)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()

find_package(Cellerator CONFIG REQUIRED)
if(TARGET Cellerator::preprocess OR TARGET Cellerator::velocity OR TARGET Cellerator::io)
    message(FATAL_ERROR "Core numerical discovery unexpectedly loaded an optional component")
endif()

add_executable(cellerator_numerical_consumer main.cc)
target_link_libraries(cellerator_numerical_consumer PRIVATE Cellerator::cpu_numerics)
add_test(NAME cellerator-numerical-consumer COMMAND cellerator_numerical_consumer)
