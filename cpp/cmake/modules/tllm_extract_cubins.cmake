# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved. SPDX-License-Identifier: Apache-2.0
#
# Script mode helper for tllm_cubin_archive.cmake. Extracts every
# `<stem>.cubin.tar.zst` listed in LIST_FILE (one absolute path per line) into
# DEST, in this single CMake process, and then writes STAMP:
#
# cmake -DLIST_FILE=<f> -DDEST=<dir> -DSTAMP=<f> -P tllm_extract_cubins.cmake
#
# Producers pin the archive entry mtimes to 1970-01-01, so TOUCH stamps the
# extracted cubins with the current time. Otherwise they would stay older than
# their archives, and the objects that embed them would not be rebuilt.
#
# STAMP is the command's first output, the only one the Makefile generator
# checks. It gets the time this run started, and only once every archive is
# extracted: a run that stops early leaves it out of date, and an archive
# rewritten while the run goes on stays newer than it.

if(NOT LIST_FILE
   OR NOT DEST
   OR NOT STAMP)
  message(
    FATAL_ERROR "tllm_extract_cubins: LIST_FILE, DEST and STAMP must be set")
endif()

set(_started "${STAMP}.tmp")
file(TOUCH "${_started}")

# Without ENCODING, file(STRINGS) keeps only printable ASCII and would split a
# path with non-ASCII characters into pieces.
file(STRINGS "${LIST_FILE}" _archives ENCODING UTF-8)
foreach(_archive IN LISTS _archives)
  # Each archive holds exactly one `<stem>.cubin`. DEST persists between builds,
  # so remove the previous copy first: an archive that no longer contains its
  # cubin must fail here rather than leave the stale copy to be linked and the
  # build edge permanently dirty.
  get_filename_component(_name "${_archive}" NAME)
  string(REGEX REPLACE "\\.tar\\.zst$" "" _cubin "${_name}")
  file(REMOVE "${DEST}/${_cubin}")
  file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${DEST}" TOUCH)
  if(NOT EXISTS "${DEST}/${_cubin}")
    message(
      FATAL_ERROR "tllm_extract_cubins: ${_archive} did not contain ${_cubin}")
  endif()
endforeach()

file(RENAME "${_started}" "${STAMP}")
