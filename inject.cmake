# inject.cmake - adds the StrixFlow DLL to FastFlowLM's own CMake project without editing its CMake files.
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
                "${STRIXFLOW_DIR}/diffusion/engine/engine.cpp" "${STRIXFLOW_DIR}/diffusion/engine/engine_bundle.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/engine_conditions.cpp" "${STRIXFLOW_DIR}/diffusion/engine/engine_images.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/engine_lora.cpp" "${STRIXFLOW_DIR}/diffusion/engine/engine_media.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/engine_replay.cpp" "${STRIXFLOW_DIR}/diffusion/engine/engine_steps.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/families.cpp" "${STRIXFLOW_DIR}/diffusion/common/gguf.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/kernel_store.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/model_files.cpp" "${STRIXFLOW_DIR}/diffusion/engine/npu_cache.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/tensor_source.cpp" "${STRIXFLOW_DIR}/diffusion/engine/transformer_pack.cpp"
                "${STRIXFLOW_DIR}/diffusion/music/sa3_pack.cpp" "${STRIXFLOW_DIR}/diffusion/music/acestep_pack.cpp"
                "${STRIXFLOW_DIR}/diffusion/engine/gguf_models.cpp" "${STRIXFLOW_DIR}/diffusion/music/mosssfx_pack.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/speech.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_npu.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_neutts.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/speech_chatterbox.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_libra.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_magpie.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/speech_voxmel.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_qwen3tts.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/speech_tinyvoca.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_voxtral.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_higgs.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_voxcpm2.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/speech_supertonic.cpp" "${STRIXFLOW_DIR}/diffusion/speech/speech_gigaedge.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/acoustic/prosody.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/acoustic/question_rules.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/acoustic/voice_config.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/acoustic/wordpiece.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/agreement.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/english.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/foreign.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/homograph_classifier.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/homograph_model.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/homographs.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/latin.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/lexicon.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/marked.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/morph_dict.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/normalizer.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/normalizer_dates.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/normalizer_numbers.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/normalizer_units.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/numerals.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/sentence_splitter.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/stress.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/stress_dict.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/stress_model.cpp" "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/text/text_model.cpp"
                "${STRIXFLOW_DIR}/diffusion/music/music.cpp" "${STRIXFLOW_DIR}/diffusion/music/music_heartmula.cpp" "${STRIXFLOW_DIR}/diffusion/music/music_acemusic.cpp"
                "${STRIXFLOW_DIR}/diffusion/music/music_yue2.cpp" "${STRIXFLOW_DIR}/diffusion/music/music_yue2_npu.cpp"
                "${STRIXFLOW_DIR}/diffusion/music/music_heartmula_npu.cpp" "${STRIXFLOW_DIR}/diffusion/music/music_acemusic_npu.cpp"
                "${STRIXFLOW_DIR}/diffusion/music/music_acemusic_dit_npu.cpp"
                "${STRIXFLOW_DIR}/diffusion/common/flex_runner.cpp"
                "${STRIXFLOW_DIR}/diffusion/common/npu_lm.cpp" "${STRIXFLOW_DIR}/diffusion/common/npu_lm_set.cpp"
                "${STRIXFLOW_DIR}/diffusion/common/npu_q35.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/align.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/convert.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/data.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/engine.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/g2p.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/homographs.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/json.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/morphology.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/normalize.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/normalize_figures.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/normalize_numbers.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/pyre.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/sentence.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/symbols.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/tables.cpp" "${STRIXFLOW_DIR}/diffusion/speech/dizione/text.cpp"
                "${STRIXFLOW_DIR}/diffusion/speech/dizione/unicode.cpp"
                "${STRIXFLOW_DIR}/diffusion/asr/asr.cpp"
                "${STRIXFLOW_DIR}/diffusion/asr/asr_whisper.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_granite.cpp"
                "${STRIXFLOW_DIR}/diffusion/asr/asr_npu.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_nemo.cpp"
                "${STRIXFLOW_DIR}/diffusion/asr/asr_cohere.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_fastconformer.cpp"
                "${STRIXFLOW_DIR}/diffusion/asr/asr_qwen3.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_moss.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_gigaam.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_granite2b.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_voxtral.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_higgs.cpp" "${STRIXFLOW_DIR}/diffusion/asr/asr_vibevoice.cpp"
                "${STRIXFLOW_DIR}/diffusion/image/upscaler.cpp"
                "${STRIXFLOW_DIR}/diffusion/third_party/miniz/miniz.c")
    # miniz (the archive's inflater) is C that compiles as C++; FastFlowLM's project enables no C compiler
    set_source_files_properties("${STRIXFLOW_DIR}/diffusion/third_party/miniz/miniz.c" PROPERTIES LANGUAGE CXX)
    # GigaEdge's text stage spells Russian letters in char32_t literals: its files are read as UTF-8
    file(GLOB _gigaedge "${STRIXFLOW_DIR}/diffusion/speech/gigaedge/*/*.cpp")
    if(MSVC)
        set_source_files_properties(${_gigaedge} "${STRIXFLOW_DIR}/diffusion/speech/speech_gigaedge.cpp" PROPERTIES COMPILE_OPTIONS "/utf-8")
    endif()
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
    # diffusion\'s groups include each other's headers by bare name (no header name is in two of them or in FastFlowLM)
    target_include_directories(StrixFlow PRIVATE "${STRIXFLOW_DIR}"
                               "${STRIXFLOW_DIR}/diffusion/engine" "${STRIXFLOW_DIR}/diffusion/common"
                               "${STRIXFLOW_DIR}/diffusion/image" "${STRIXFLOW_DIR}/diffusion/video"
                               "${STRIXFLOW_DIR}/diffusion/music" "${STRIXFLOW_DIR}/diffusion/speech"
                               "${STRIXFLOW_DIR}/diffusion/asr")
    # miniz reads archives only (no writing, no deflate, no files) and keeps zlib's names free
    target_compile_definitions(StrixFlow PRIVATE SF_API_BUILD MINIZ_NO_STDIO MINIZ_NO_TIME MINIZ_NO_DEFLATE_APIS
                               MINIZ_NO_ZLIB_COMPATIBLE_NAMES)
    message(STATUS "StrixFlow: target added from the flm target")
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _strixflow_add_target)
