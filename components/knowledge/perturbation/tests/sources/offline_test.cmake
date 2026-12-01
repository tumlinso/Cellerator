execute_process(COMMAND "${TOOL}" compile --snapshot "${SNAPSHOT}" --output "${SCRATCH}/generated"
    COMMAND_ERROR_IS_FATAL ANY)
foreach(name IN ITEMS catalog.cc Cellerator/knowledge/generated.hh snapshot.json)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${GENERATED}/${name}" "${SCRATCH}/generated/${name}"
        COMMAND_ERROR_IS_FATAL ANY)
endforeach()

file(COPY "${SNAPSHOT}/" DESTINATION "${SCRATCH}/snapshot")
file(READ "${SNAPSHOT}/snapshot.json" manifest)
string(JSON payload GET "${manifest}" records 0 file)
configure_file("${SNAPSHOT}/${payload}" "${SCRATCH}/snapshot/${payload}" COPYONLY)
file(APPEND "${SCRATCH}/snapshot/${payload}" "corruption\n")
execute_process(COMMAND "${TOOL}" compile --snapshot "${SCRATCH}/snapshot" --output "${SCRATCH}/generated"
    RESULT_VARIABLE exit ERROR_VARIABLE error)
if(NOT exit EQUAL 1 OR NOT error MATCHES "SHA-256 mismatch")
    message(FATAL_ERROR "Expected rejection of changed payload (${exit})\n${error}")
endif()
foreach(name IN ITEMS catalog.cc snapshot.json)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files "${GENERATED}/${name}" "${SCRATCH}/generated/${name}"
        COMMAND_ERROR_IS_FATAL ANY)
endforeach()

file(CREATE_LINK "${SCRATCH}/snapshot" "${SCRATCH}/snapshot-alias" SYMBOLIC)
foreach(out IN ITEMS "${SCRATCH}/snapshot" "${SCRATCH}/snapshot-alias")
    execute_process(COMMAND "${TOOL}" compile --snapshot "${SCRATCH}/snapshot" --output "${out}"
        RESULT_VARIABLE exit ERROR_VARIABLE error)
    if(NOT exit EQUAL 1 OR NOT error MATCHES "output directory distinct")
        message(FATAL_ERROR "Expected rejection of in-place output (${exit})\n${error}")
    endif()
endforeach()
