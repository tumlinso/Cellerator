install(DIRECTORY
    "${CMAKE_CURRENT_LIST_DIR}/models/developmental_time"
    "${CMAKE_CURRENT_LIST_DIR}/models/developmental_time_trajectory"
    "${CMAKE_CURRENT_LIST_DIR}/../tests/workloads/state_reduce"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/examples/models"
    FILES_MATCHING PATTERN "*.hh" PATTERN "*.cuh"
)
install(DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../tests/workloads/trajectory"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/Cellerator/examples"
    FILES_MATCHING PATTERN "*.cuh")
