# inject.cmake - adds the StrixFlow DLL to FastFlowLM's own CMake project without editing it.
# Pass it as -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=<this file> -DSTRIXFLOW_DIR=<StrixFlow folder>
# [-DSTRIXFLOW_KERNELS=<kernels.zip>]. It runs once, at the top-level project() call, and defers the work to the end
# of the top-level CMakeLists.txt, when the flm target is complete: StrixFlow gets flm's sources (without main.cpp,
# server/, runner/ and pull/), include paths, definitions, options and libraries. The kernel archive
# (pack-kernels.ps1) becomes the library's SF_KERNELS resource; without it the library reads kernel set folders only.

function(_strixflow_add_target)
    if(NOT TARGET flm)
        message(FATAL_ERROR "StrixFlow: the flm target does not exist")
    endif()
    get_target_property(_sources flm SOURCES)
    list(FILTER _sources EXCLUDE REGEX "(^|[/\\\\])src[/\\\\]main\\.cpp$")
    # The command line, the HTTP server and the downloader are not part of the library.
    list(FILTER _sources EXCLUDE REGEX "(^|[/\\\\])(server|runner|pull)[/\\\\]")
    # The diffusion engine is StrixFlow's own, FastFlowLM has none (diffusion/).
    add_library(StrixFlow SHARED ${_sources} "${STRIXFLOW_DIR}/StrixFlow.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine.cpp" "${STRIXFLOW_DIR}/diffusion/engine_bundle.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine_conditions.cpp" "${STRIXFLOW_DIR}/diffusion/engine_images.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine_lora.cpp" "${STRIXFLOW_DIR}/diffusion/engine_media.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine_replay.cpp" "${STRIXFLOW_DIR}/diffusion/engine_steps.cpp"
                "${STRIXFLOW_DIR}/diffusion/families.cpp" "${STRIXFLOW_DIR}/diffusion/kernel_store.cpp"
                "${STRIXFLOW_DIR}/diffusion/model_files.cpp"
                "${STRIXFLOW_DIR}/diffusion/third_party/miniz/miniz.c")
    # miniz (the archive's inflater) is C that compiles as C++; FastFlowLM's project enables no C compiler
    set_source_files_properties("${STRIXFLOW_DIR}/diffusion/third_party/miniz/miniz.c" PROPERTIES LANGUAGE CXX)
    if(STRIXFLOW_KERNELS)
        if(NOT EXISTS "${STRIXFLOW_KERNELS}")
            message(FATAL_ERROR "StrixFlow: no kernel archive at ${STRIXFLOW_KERNELS}")
        endif()
        set(_rc "${CMAKE_CURRENT_BINARY_DIR}/strixflow_kernels.rc")
        file(CONFIGURE OUTPUT "${_rc}" CONTENT "SF_KERNELS RCDATA \"${STRIXFLOW_KERNELS}\"\n")
        set_source_files_properties("${_rc}" PROPERTIES OBJECT_DEPENDS "${STRIXFLOW_KERNELS}")
        target_sources(StrixFlow PRIVATE "${_rc}")
        message(STATUS "StrixFlow: kernel sets from ${STRIXFLOW_KERNELS}")
    endif()
    foreach(_property
            INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS COMPILE_FEATURES
            LINK_LIBRARIES LINK_OPTIONS LINK_DIRECTORIES
            CXX_STANDARD CXX_STANDARD_REQUIRED CXX_EXTENSIONS MSVC_RUNTIME_LIBRARY
            PRECOMPILE_HEADERS)
        get_target_property(_value flm ${_property})
        if(NOT "${_value}" MATCHES "NOTFOUND$")
            set_property(TARGET StrixFlow PROPERTY ${_property} "${_value}")
        endif()
    endforeach()
    get_target_property(_dependencies flm MANUALLY_ADDED_DEPENDENCIES)
    if(_dependencies)
        add_dependencies(StrixFlow ${_dependencies})
    endif()
    target_include_directories(StrixFlow PRIVATE "${STRIXFLOW_DIR}")
    # miniz reads archives only (no writing, no deflate, no files) and keeps zlib's names free
    target_compile_definitions(StrixFlow PRIVATE SF_API_BUILD MINIZ_NO_STDIO MINIZ_NO_TIME MINIZ_NO_DEFLATE_APIS
                               MINIZ_NO_ZLIB_COMPATIBLE_NAMES)
    message(STATUS "StrixFlow: target added from the flm target")
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _strixflow_add_target)
