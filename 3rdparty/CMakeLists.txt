include(ExternalProject)
include(FetchContent)

if(DEFINED ENV{GITHUB_MIRROR} AND NOT "$ENV{GITHUB_MIRROR}" STREQUAL "")
  set(github_base_url "$ENV{GITHUB_MIRROR}")
else()
  set(github_base_url "https://github.com")
endif()

# ── FetchContent cache acceleration ──────────────────────────────────────
# Opt-in via -DTRTLLM_FETCHCONTENT_CACHE=<dir> (set by build_wheel.py's
# --use-3rdparty-cache).  See 3rdparty/fetch-cache.md for flow and rationale.
# ─────────────────────────────────────────────────────────────────────────
set(_FC_WRAPPER "${CMAKE_CURRENT_SOURCE_DIR}/fetch_cache_wrapper.py")

if(NOT WIN32 AND NOT "${TRTLLM_FETCHCONTENT_CACHE}" STREQUAL "")
  # Keep the real git in a separate cache var: GIT_EXECUTABLE gets overwritten
  # below, and find_package(Git) honors that cached value, so reusing the same
  # var would self-recurse on re-configure.
  find_program(_FC_REAL_GIT NAMES git REQUIRED)
  find_package(
    Python3
    COMPONENTS Interpreter
    REQUIRED)
  # The wrapper still reads these two via env (it's executed by cmake as
  # GIT_EXECUTABLE and has no other channel to learn them).
  set(ENV{_TRTLLM_REAL_GIT} "${_FC_REAL_GIT}")
  set(ENV{TRTLLM_FETCHCONTENT_CACHE} "${TRTLLM_FETCHCONTENT_CACHE}")
  set(GIT_EXECUTABLE
      "${_FC_WRAPPER}"
      CACHE FILEPATH "Git wrapper with reference cache acceleration" FORCE)
  # CACHE INTERNAL: sibling subdirs re-enter FetchContent_MakeAvailable in their
  # own scopes (see fetch-cache.md "Cmake internals published as CACHE
  # INTERNAL").
  set(_FC_CACHE_DIR
      "${TRTLLM_FETCHCONTENT_CACHE}"
      CACHE INTERNAL "")
  # Stored as a cmake list so `${_FC_WRITER_CMD}` expands into separate argv
  # entries when used unquoted in execute_process below.  See fetch-cache.md
  # "Cmake internals published as CACHE INTERNAL" for the writer resolution and
  # drop-in calling convention.
  if(NOT "${TRTLLM_FETCHCONTENT_UPDATE_CMD}" STREQUAL "")
    set(_FC_WRITER_CMD
        "${TRTLLM_FETCHCONTENT_UPDATE_CMD}"
        CACHE INTERNAL "")
  else()
    set(_FC_WRITER_CMD
        "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/fetch_cache.py"
        CACHE INTERNAL "")
  endif()
  message(STATUS "FetchContent cache: enabled (${_FC_CACHE_DIR})")
endif()

# Override FetchContent_MakeAvailable.  cmake auto-aliases the original to
# _FetchContent_MakeAvailable, which the macro below calls.  One dep per loop
# iteration so the log lines bracket each dep's clone+update; 12 spaces on
# continuation lines align the dep-name column.
macro(FetchContent_MakeAvailable)
  foreach(_trtllm_fc_dep IN ITEMS ${ARGV})
    message(STATUS "FetchContent[${_trtllm_fc_dep}]: clone start")
    _fetchcontent_makeavailable(${_trtllm_fc_dep})
    message(STATUS "            [${_trtllm_fc_dep}]: clone done")
    if(NOT "${_FC_CACHE_DIR}" STREQUAL "")
      _trtllm_fc_update_one("${_trtllm_fc_dep}")
      message(STATUS "            [${_trtllm_fc_dep}]: update done")
    endif()
  endforeach()
endmacro()

function(_trtllm_fc_update_one name)
  string(TOLOWER "${name}" _lc)
  if(NOT DEFINED ${_lc}_SOURCE_DIR)
    return()
  endif()
  # --log-prefix aligns the writer's output with the continuation column of the
  # surrounding cmake log.
  execute_process(
    COMMAND ${_FC_WRITER_CMD} --log-prefix "--             [${name}]: " update
            --cache-dir "${_FC_CACHE_DIR}" --src "${${_lc}_SOURCE_DIR}")
endfunction()
# ── End FetchContent cache ───────────────────────────────────────────────

# Read dependencies from fetch_content.json
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/fetch_content.json" FETCH_CONTENT_JSON)
string(JSON DEP_COUNT LENGTH "${FETCH_CONTENT_JSON}" "dependencies")
math(EXPR DEP_COUNT_MINUS_ONE "${DEP_COUNT} - 1")

foreach(DEP_IDX RANGE ${DEP_COUNT_MINUS_ONE})
  # cmake-format: off
  # Extract dependency sub-object
  string(JSON DEP_OBJECT GET "${FETCH_CONTENT_JSON}" "dependencies" ${DEP_IDX})

  # Extract required fields
  string(JSON DEP_NAME     GET "${DEP_OBJECT}" "name")
  string(JSON DEP_GIT_REPO GET "${DEP_OBJECT}" "git_repository")
  string(JSON DEP_GIT_TAG  GET "${DEP_OBJECT}" "git_tag")

  # Expand github_base_url variable in git_repository if present
  string(REPLACE "\${github_base_url}" "${github_base_url}" DEP_GIT_REPO "${DEP_GIT_REPO}")

  # Extract optional fields with error handling
  string(JSON DEP_GIT_SHALLOW            ERROR_VARIABLE _err GET "${DEP_OBJECT}" "git_shallow")
  string(JSON DEP_SOURCE_SUBDIR          ERROR_VARIABLE _err GET "${DEP_OBJECT}" "source_subdir")
  string(JSON DEP_GIT_SUBMODULES         ERROR_VARIABLE _git_submodules_error GET "${DEP_OBJECT}" "git_submodules")
  string(JSON DEP_GIT_SUBMODULES_RECURSE ERROR_VARIABLE _err GET "${DEP_OBJECT}" "git_submodules_recurse")
  string(JSON DEP_USE_URL                ERROR_VARIABLE _err GET "${DEP_OBJECT}" "use_url")
  string(JSON DEP_URL_HASH               ERROR_VARIABLE _err GET "${DEP_OBJECT}" "url_hash")
  string(JSON DEP_PATCH_FILE            ERROR_VARIABLE _err GET "${DEP_OBJECT}" "patch_file")
  # cmake-format: on

  if(DEP_NAME STREQUAL "cutlass")
    set(TRTLLM_CUTLASS_TAG "${DEP_GIT_TAG}")
  elseif(DEP_NAME STREQUAL "abseil-cpp")
    set(TRTLLM_ABSEIL_TAG "${DEP_GIT_TAG}")
  elseif(DEP_NAME STREQUAL "protobuf")
    set(TRTLLM_PROTOBUF_TAG "${DEP_GIT_TAG}")
  elseif(DEP_NAME STREQUAL "grpc")
    set(TRTLLM_GRPC_TAG "${DEP_GIT_TAG}")
  elseif(DEP_NAME STREQUAL "msa")
    # MSA JIT-compiles against the CUTLASS headers staged by TRT-LLM. Force
    # revalidation when TRT-LLM changes its CUTLASS pin.
    set(MSA_VALIDATED_CUTLASS_TAG "v4.8.0")
    if(NOT MSA_VALIDATED_CUTLASS_TAG STREQUAL TRTLLM_CUTLASS_TAG)
      message(
        FATAL_ERROR
          "MSA ${DEP_GIT_TAG} was validated with CUTLASS ${MSA_VALIDATED_CUTLASS_TAG}, "
          "but fetch_content.json selects ${TRTLLM_CUTLASS_TAG}. Revalidate MSA and "
          "update MSA_VALIDATED_CUTLASS_TAG.")
    endif()
  elseif(DEP_NAME STREQUAL "msa_v1")
    # MSA v1 JIT-compiles against the same staged CUTLASS headers.
    set(MSA_V1_VALIDATED_CUTLASS_TAG "v4.8.0")
    if(NOT MSA_V1_VALIDATED_CUTLASS_TAG STREQUAL TRTLLM_CUTLASS_TAG)
      message(
        FATAL_ERROR
          "MSA v1 ${DEP_GIT_TAG} was validated with CUTLASS ${MSA_V1_VALIDATED_CUTLASS_TAG}, "
          "but fetch_content.json selects ${TRTLLM_CUTLASS_TAG}. Revalidate MSA v1 and "
          "update MSA_V1_VALIDATED_CUTLASS_TAG.")
    endif()
  endif()

  # Build FetchContent_Declare arguments
  set(FETCH_ARGS "${DEP_NAME}")

  # Handle URL vs GIT_REPOSITORY based on use_url flag
  if(DEP_USE_URL)
    list(APPEND FETCH_ARGS URL "${DEP_GIT_REPO}/archive/${DEP_GIT_TAG}.tar.gz")
    if(DEP_URL_HASH AND NOT DEP_URL_HASH STREQUAL "")
      list(APPEND FETCH_ARGS URL_HASH "${DEP_URL_HASH}")
    endif()
  else()
    if(DEP_URL_HASH AND NOT DEP_URL_HASH STREQUAL "")
      message(
        FATAL_ERROR
          "Dependency '${DEP_NAME}' sets url_hash without use_url: true in fetch_content.json."
      )
    endif()
    list(APPEND FETCH_ARGS GIT_REPOSITORY "${DEP_GIT_REPO}" GIT_TAG
         "${DEP_GIT_TAG}")
    if(DEP_GIT_SHALLOW)
      list(APPEND FETCH_ARGS GIT_SHALLOW TRUE)
    endif()
    if(DEP_GIT_SUBMODULES_RECURSE)
      list(APPEND FETCH_ARGS GIT_SUBMODULES_RECURSE ON)
    endif()
  endif()

  if(DEP_SOURCE_SUBDIR AND NOT DEP_SOURCE_SUBDIR STREQUAL "")
    list(APPEND FETCH_ARGS SOURCE_SUBDIR "${DEP_SOURCE_SUBDIR}")
  endif()

  # patch_file is one path or a list of paths, relative to this directory and
  # applied in order.
  set(_patch_files "")
  string(
    JSON
    _patch_file_type
    ERROR_VARIABLE
    _err
    TYPE
    "${DEP_OBJECT}"
    "patch_file")
  if(_patch_file_type STREQUAL "ARRAY")
    string(JSON _patch_count LENGTH "${DEP_OBJECT}" "patch_file")
    if(_patch_count GREATER 0)
      math(EXPR _patch_last "${_patch_count} - 1")
      foreach(_patch_idx RANGE ${_patch_last})
        string(JSON _patch GET "${DEP_OBJECT}" "patch_file" ${_patch_idx})
        list(APPEND _patch_files "${CMAKE_CURRENT_SOURCE_DIR}/${_patch}")
      endforeach()
    endif()
  elseif(DEP_PATCH_FILE AND NOT DEP_PATCH_FILE STREQUAL "")
    list(APPEND _patch_files "${CMAKE_CURRENT_SOURCE_DIR}/${DEP_PATCH_FILE}")
  endif()

  if(_patch_files)
    set(_patch_command "${Python3_EXECUTABLE}"
                       "${CMAKE_CURRENT_SOURCE_DIR}/patch_dependency.py")
    # Reconfigure, and rerun the patch step, when a patch changes.
    set_property(
      DIRECTORY
      APPEND
      PROPERTY CMAKE_CONFIGURE_DEPENDS ${_patch_files})
    list(LENGTH _patch_files _patch_count)
    if(_patch_count EQUAL 1)
      list(GET _patch_files 0 _patch_file)
    else()
      # patch_dependency.py applies a single patch, so concatenate the patches
      # in order. They must touch disjoint hunks.
      set(_patch_content "")
      foreach(_patch IN LISTS _patch_files)
        file(READ "${_patch}" _patch_part)
        string(APPEND _patch_content "${_patch_part}")
      endforeach()
      set(_patch_file "${CMAKE_CURRENT_BINARY_DIR}/patches/${DEP_NAME}.patch")
      file(WRITE "${_patch_file}" "${_patch_content}")
    endif()
    file(SHA256 "${_patch_file}" _patch_sha256)
    list(
      APPEND
      FETCH_ARGS
      PATCH_COMMAND
      ${_patch_command}
      apply
      "${DEP_NAME}"
      "${_patch_file}"
      --patch-sha256
      ${_patch_sha256})
    if(NOT DEP_USE_URL)
      list(
        APPEND
        FETCH_ARGS
        UPDATE_COMMAND
        ${_patch_command}
        update
        "${DEP_NAME}"
        "${DEP_GIT_TAG}")
    endif()
  endif()

  if(_git_submodules_error STREQUAL "NOTFOUND")
    FetchContent_Declare(${FETCH_ARGS} GIT_SUBMODULES "${DEP_GIT_SUBMODULES}")
  else()
    FetchContent_Declare(${FETCH_ARGS})
  endif()

  # Special handling: Export deep_ep commit to global property
  if(DEP_NAME STREQUAL "deep_ep_download")
    set_property(GLOBAL PROPERTY DEEP_EP_COMMIT "${DEP_GIT_TAG}")
  endif()
endforeach()

# gRPC links TRT-LLM's abseil-cpp and protobuf targets instead of its
# submodules. Force revalidation when any of these pinned tags changes.
set(GRPC_VALIDATED_TAG "v1.84.5")
set(GRPC_VALIDATED_ABSEIL_TAG "20250512.1")
set(GRPC_VALIDATED_PROTOBUF_TAG "v33.6")
if(NOT TRTLLM_GRPC_TAG STREQUAL GRPC_VALIDATED_TAG
   OR NOT TRTLLM_ABSEIL_TAG STREQUAL GRPC_VALIDATED_ABSEIL_TAG
   OR NOT TRTLLM_PROTOBUF_TAG STREQUAL GRPC_VALIDATED_PROTOBUF_TAG)
  message(
    FATAL_ERROR
      "gRPC ${GRPC_VALIDATED_TAG} was validated with abseil-cpp "
      "${GRPC_VALIDATED_ABSEIL_TAG} and protobuf ${GRPC_VALIDATED_PROTOBUF_TAG}, "
      "but fetch_content.json selects grpc=${TRTLLM_GRPC_TAG}, "
      "abseil-cpp=${TRTLLM_ABSEIL_TAG}, protobuf=${TRTLLM_PROTOBUF_TAG}. "
      "Revalidate gRPC compatibility and update GRPC_VALIDATED_*_TAG in "
      "3rdparty/CMakeLists.txt.")
endif()
