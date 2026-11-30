cmake_minimum_required(VERSION 3.28)
project(CelleratorIoConsumer LANGUAGES CXX)

foreach(provider IN ITEMS anndata rds)
    find_package(Cellerator CONFIG QUIET COMPONENTS ${provider})
    if(Cellerator_FOUND)
        message(FATAL_ERROR "Standalone component '${provider}' was discoverable")
    endif()
endforeach()

find_package(Cellerator CONFIG REQUIRED COMPONENTS io)
if(TARGET Cellerator::anndata OR TARGET Cellerator::rds)
    message(FATAL_ERROR "I/O exposed a standalone provider target")
endif()
add_executable(io_consumer main.cc)
set_target_properties(io_consumer PROPERTIES CXX_EXTENSIONS OFF CXX_SCAN_FOR_MODULES ON)
target_link_libraries(io_consumer PRIVATE Cellerator::io)
target_compile_definitions(io_consumer PRIVATE
    TEST_ANNDATA=$<BOOL:${Cellerator_IO_HAS_ANNDATA}>
    TEST_RDS=$<BOOL:${Cellerator_IO_HAS_RDS}>)
enable_testing()
add_test(NAME io-consumer COMMAND io_consumer)
