# Generates a header with the repository's git commit, branch and local-changes state.
#
#   sgl_add_git_version_header(<target> HEADER <file name> SOURCES <source>...)
#
# The header is written to the target's binary directory, added to the target's
# private include directories and refreshed on every build. It is rewritten only
# when its content changes, so unchanged builds recompile nothing. SOURCES are
# the sources that include the header: with Ninja only they wait for the
# refresh, other generators make the whole target wait.
#
# This file is also the refresh script, run with -DSGL_GIT_VERSION_HEADER=<path>.

include_guard(GLOBAL)

find_package(Git QUIET)

set(_SGL_GIT_VERSION_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(_SGL_GIT_VERSION_SCRIPT "${CMAKE_CURRENT_LIST_FILE}")
set(_SGL_GIT_VERSION_TEMPLATE "${CMAKE_CURRENT_LIST_DIR}/git_version.h.in")

# Runs git in the repository; sets `exit_code` and `output` in the calling scope.
macro(_sgl_git_version_run_git)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" ${ARGV}
        WORKING_DIRECTORY "${_SGL_GIT_VERSION_DIR}"
        RESULT_VARIABLE exit_code
        OUTPUT_VARIABLE output
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
endmacro()

function(_sgl_git_version_write_header header)
    set(GIT_AVAILABLE "0")
    set(GIT_COMMIT "unknown")
    set(GIT_BRANCH "unknown")
    set(GIT_DIRTY "0")

    if(Git_FOUND)
        set(GIT_AVAILABLE "1")

        _sgl_git_version_run_git(log -1 --format=%h)
        if(exit_code EQUAL 0)
            set(GIT_COMMIT "${output}")
        endif()

        _sgl_git_version_run_git(symbolic-ref --short -q HEAD)
        if(exit_code EQUAL 0)
            set(GIT_BRANCH "${output}")
        endif()

        # Changed submodule commits count as local changes, but edits inside
        # submodules do not: scanning every submodule work tree costs about a
        # second on each build.
        _sgl_git_version_run_git(status --porcelain -uno --ignore-submodules=dirty)
        if(exit_code EQUAL 0 AND NOT output STREQUAL "")
            set(GIT_DIRTY "1")
        endif()
    endif()

    # configure_file leaves the header untouched when its content is unchanged.
    configure_file("${_SGL_GIT_VERSION_TEMPLATE}" "${header}" @ONLY)
endfunction()

function(sgl_add_git_version_header target)
    cmake_parse_arguments(PARSE_ARGV 1 arg "" "HEADER" "SOURCES")
    if(NOT arg_HEADER OR NOT arg_SOURCES)
        message(FATAL_ERROR "sgl_add_git_version_header requires HEADER and SOURCES")
    endif()

    set(include_dir "${CMAKE_CURRENT_BINARY_DIR}/git_version")
    set(header "${include_dir}/${arg_HEADER}")

    # Write the header during configuration so that it exists before the first build.
    _sgl_git_version_write_header("${header}")

    set(_sgl_git_version_target ${target}_git_version)
    set(_sgl_git_version_header "${header}")
    add_subdirectory("${_SGL_GIT_VERSION_DIR}/git_version" "${CMAKE_CURRENT_BINARY_DIR}/${target}_git_version")

    target_include_directories(${target} PRIVATE "${include_dir}")
    if(CMAKE_GENERATOR MATCHES "Ninja")
        # Ninja runs the refresh target through its header byproduct.
        set_property(SOURCE ${arg_SOURCES} TARGET_DIRECTORY ${target} APPEND PROPERTY OBJECT_DEPENDS "${header}")
    else()
        add_dependencies(${target} ${_sgl_git_version_target})
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE AND SGL_GIT_VERSION_HEADER)
    _sgl_git_version_write_header("${SGL_GIT_VERSION_HEADER}")
endif()
