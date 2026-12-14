# Injected via `CMAKE_PROJECT_INCLUDE` by `build.rs`. Compiles the patched
# `ggml-metal-device.m` (see `update-patches`) instead of the original.
# Upstream: https://github.com/ggml-org/llama.cpp/pull/28395

# Chain to the user's `CMAKE_PROJECT_INCLUDE`, passed on by `build.rs`.
foreach(user_include IN LISTS LLAMA_RS_USER_PROJECT_INCLUDE)
    include("${user_include}")
endforeach()

include_guard(GLOBAL) # Runs after every `project()` call.
set(_llama_rs_metal_device "${CMAKE_CURRENT_LIST_DIR}/ggml-metal-device.m")

function(_llama_rs_allow_placing_model_in_static)
    if(NOT TARGET ggml-metal)
        return()
    endif()
    get_target_property(sources ggml-metal SOURCES)
    list(FIND sources ggml-metal-device.m idx)
    if(idx EQUAL -1)
        message(FATAL_ERROR "ggml-metal-device.m is not a source of ggml-metal")
    endif()
    list(REMOVE_AT sources ${idx})
    list(APPEND sources "${_llama_rs_metal_device}")
    set_property(TARGET ggml-metal PROPERTY SOURCES ${sources})
    # Keep `#include "..."` relative to the original file working.
    get_target_property(dir ggml-metal SOURCE_DIR)
    target_include_directories(ggml-metal PRIVATE "${dir}")
endfunction()

# Run once the `ggml-metal` target has been defined.
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _llama_rs_allow_placing_model_in_static)
