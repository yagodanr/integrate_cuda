if (ENABLE_PVS_STUDIO)
    message("- UCU.APPS.CS: PVS Studio enabled in CMakeLists.txt")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    include(cmake/extra/PVS-Studio.cmake)
    set(ANALYZED_FILES "" CACHE INTERNAL "ANALYZED_FILES")

    # Configure PVS-Studio to exclude third-party libraries
    set(PVS_STUDIO_CONFIG_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PVS-Studio.cfg")

    foreach(TARGET ${ALL_TARGETS})
        pvs_studio_add_target(TARGET ${TARGET}.analyze ALL
                OUTPUT FORMAT errorfile
                ANALYZE ${TARGET}
                CONFIG ${PVS_STUDIO_CONFIG_FILE}
                LOG target_${TARGET}.err)
    endforeach()

else ()
    message(NOTICE "\n- UCU.APPS.CS: Consider enabling PVS-Studio in CMakeLists.txt by 'set(ENABLE_PVS_STUDIO ON)' flag or use Windows PVS Studio GUI.")
endif ()
