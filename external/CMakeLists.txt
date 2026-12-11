# Avoid warning about DOWNLOAD_EXTRACT_TIMESTAMP in CMake 3.24:
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24.0")
    cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

# Use FetchContent to download and populate a package without calling add_subdirectory().
# This is used for downloading prebuilt external binaries.
macro(sgl_download_package name url)
    FetchContent_Declare(
        ${name}
        URL ${url}
        SOURCE_SUBDIR _does_not_exist_ # avoid adding contained CMakeLists.txt
        HTTP_HEADER "Authorization: token ${SLANG_GITHUB_TOKEN}"
    )
    FetchContent_GetProperties(${name})
    if(NOT ${name}_POPULATED)
        message(STATUS "Populating ${name} ...")
        FetchContent_MakeAvailable(${name})
    endif()
endmacro()

# d3d12

add_library(d3d12 INTERFACE)
target_link_libraries(d3d12 INTERFACE dxgi.lib d3d12.lib dxguid.lib)

# fmt

set(FMT_INSTALL OFF)
add_subdirectory(fmt)

# glfw

if(NOT SGL_ENABLE_GLFW MATCHES "^(ON|OFF|AUTO)$")
    message(FATAL_ERROR "SGL_ENABLE_GLFW must be ON, OFF, or AUTO (got '${SGL_ENABLE_GLFW}')")
endif()

set(SGL_HAS_GLFW OFF)
set(SGL_HAS_GLFW_X11 OFF)
set(SGL_HAS_GLFW_WAYLAND OFF)
if(NOT SGL_ENABLE_GLFW STREQUAL "OFF")
    if(WIN32 OR APPLE)
        set(SGL_HAS_GLFW ON)
    elseif(UNIX)
        # GLFW builds every Linux backend whose development dependencies are
        # available and selects one at runtime, preferring Wayland when the
        # session provides it. Backend libraries are loaded at runtime, so only
        # headers (and wayland-scanner) are required at build time.
        find_package(X11 QUIET)
        if(X11_FOUND AND X11_Xrandr_INCLUDE_PATH AND X11_Xinerama_INCLUDE_PATH
            AND X11_Xkb_INCLUDE_PATH AND X11_Xcursor_INCLUDE_PATH AND X11_Xi_INCLUDE_PATH
            AND X11_Xshape_INCLUDE_PATH)
            set(SGL_HAS_GLFW_X11 ON)
        endif()
        # Match the Wayland dependencies checked by the bundled GLFW.
        find_package(PkgConfig QUIET)
        find_program(WAYLAND_SCANNER_EXECUTABLE NAMES wayland-scanner)
        if(PKG_CONFIG_FOUND AND WAYLAND_SCANNER_EXECUTABLE)
            pkg_check_modules(SGL_WAYLAND QUIET
                wayland-client>=0.2.7
                wayland-cursor>=0.2.7
                wayland-egl>=0.2.7
                xkbcommon>=0.5.0)
            if(SGL_WAYLAND_FOUND)
                set(SGL_HAS_GLFW_WAYLAND ON)
            endif()
        endif()
        if(SGL_HAS_GLFW_X11 OR SGL_HAS_GLFW_WAYLAND)
            set(SGL_HAS_GLFW ON)
            message(STATUS "GLFW backends: X11=${SGL_HAS_GLFW_X11}, Wayland=${SGL_HAS_GLFW_WAYLAND}")
        elseif(SGL_ENABLE_GLFW STREQUAL "ON")
            message(FATAL_ERROR "GLFW requires X11 or Wayland development dependencies (SGL_ENABLE_GLFW=ON)")
        else()
            message(STATUS "GLFW disabled: X11 and Wayland development dependencies are missing (SGL_ENABLE_GLFW=AUTO)")
        endif()
    elseif(SGL_ENABLE_GLFW STREQUAL "ON")
        set(SGL_HAS_GLFW ON)
    else()
        message(STATUS "GLFW disabled: unsupported platform (SGL_ENABLE_GLFW=AUTO)")
    endif()
endif()
set(SGL_HAS_GLFW ${SGL_HAS_GLFW} PARENT_SCOPE)
set(SGL_HAS_GLFW_X11 ${SGL_HAS_GLFW_X11} PARENT_SCOPE)
set(SGL_HAS_GLFW_WAYLAND ${SGL_HAS_GLFW_WAYLAND} PARENT_SCOPE)

if(SGL_HAS_GLFW)
    set(GLFW_BUILD_EXAMPLES OFF)
    set(GLFW_BUILD_TESTS OFF)
    set(GLFW_BUILD_DOCS OFF)
    set(GLFW_INSTALL OFF)
    if(UNIX AND NOT APPLE)
        set(GLFW_BUILD_X11 ${SGL_HAS_GLFW_X11} CACHE BOOL "Build support for X11" FORCE)
        set(GLFW_BUILD_WAYLAND ${SGL_HAS_GLFW_WAYLAND} CACHE BOOL "Build support for Wayland" FORCE)
    endif()
    add_subdirectory(glfw)
endif()

# tevclient

add_subdirectory(tevclient EXCLUDE_FROM_ALL)

# nanobind

if(SGL_BUILD_PYTHON)
    add_subdirectory(nanobind)
    nanobind_build_library(nanobind SHARED)
    target_compile_definitions(nanobind PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# nanothread

set(NANOTHREAD_STATIC ON)
# Override nanothread's default -march=native on Linux aarch64 to avoid assembler
# errors when building under QEMU emulation (the host CPU may report extensions
# that the container's toolchain doesn't support).
if(SGL_LINUX AND SGL_ARCHITECTURE MATCHES "aarch64|arm64")
    set(NANOTHREAD_NATIVE_FLAGS "-march=armv8-a" CACHE STRING "" FORCE)
endif()
add_subdirectory(nanothread)
sgl_enable_sanitizers(nanothread)
# Disable LTO for nanothread as this causes problems when linking with sgl.
set_target_properties(nanothread PROPERTIES INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE)
target_compile_definitions(nanothread PRIVATE _CRT_SECURE_NO_WARNINGS)

# lmdb

add_library(lmdb STATIC)
target_include_directories(lmdb INTERFACE lmdb)
target_sources(lmdb PRIVATE lmdb/mdb.c lmdb/midl.c)
target_compile_definitions(lmdb PRIVATE _CRT_SECURE_NO_WARNINGS)
target_compile_options(lmdb PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/wd4333 /wd4172>)
target_compile_options(lmdb PRIVATE $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:GNU>>:-Wno-deprecated-declarations>)

# bc7enc (BC1-5 via rgbcx, BC7 via bc7enc)

add_library(bc7enc STATIC)
target_include_directories(bc7enc INTERFACE bc7enc)
target_sources(bc7enc PRIVATE bc7enc/rgbcx.cpp bc7enc/bc7enc.cpp)
target_compile_definitions(bc7enc PRIVATE _CRT_SECURE_NO_WARNINGS)
target_compile_options(bc7enc PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/wd4244 /wd4018 /wd4456 /wd4457 /wd4100>)
target_compile_options(bc7enc PRIVATE $<$<OR:$<CXX_COMPILER_ID:Clang>,$<CXX_COMPILER_ID:GNU>>:-Wno-sign-compare -Wno-unused-parameter -Wno-shadow>)

# slang

set(SGL_SLANG_DEBUG_INFO ON CACHE BOOL "Download debug info for slang")

set(SGL_LOCAL_SLANG OFF CACHE BOOL "Use a local build of slang instead of downloading a prebuilt binary")
set(SGL_LOCAL_SLANG_DIR "${CMAKE_SOURCE_DIR}/../slang" CACHE PATH "Path to a local slang build")
set(SGL_LOCAL_SLANG_BUILD_DIR "build/Debug" CACHE STRING "Build directory of the local slang build")

set(SGL_SLANG_VERSION "2026.24" CACHE STRING "Slang version to download when not using a local build")

set(SGL_SLANG_GLIBC_COMPAT OFF CACHE BOOL "Download glibc-2.28-compatible Slang binaries (for manylinux wheels)")

set(SLANG_URL_BASE "https://github.com/shader-slang/slang/releases/download/v${SGL_SLANG_VERSION}/slang-${SGL_SLANG_VERSION}")

if(SGL_WINDOWS)
    if(SGL_ARCHITECTURE MATCHES "x86_64")
        set(SLANG_URL "${SLANG_URL_BASE}-windows-x86_64.zip")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-windows-x86_64-debug-info.zip")
    elseif(SGL_ARCHITECTURE MATCHES "aarch64|arm64")
        set(SLANG_URL "${SLANG_URL_BASE}-windows-aarch64.zip")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-windows-aarch64-debug-info.zip")
    endif()
elseif(SGL_LINUX)
    if(SGL_SLANG_GLIBC_COMPAT)
        set(SLANG_LINUX_SUFFIX "-glibc-2.28")
    else()
        set(SLANG_LINUX_SUFFIX "")
    endif()
    if(SGL_ARCHITECTURE MATCHES "x86_64")
        set(SLANG_URL "${SLANG_URL_BASE}-linux-x86_64${SLANG_LINUX_SUFFIX}.tar.gz")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-linux-x86_64-debug-info.tar.gz")
    elseif(SGL_ARCHITECTURE MATCHES "aarch64|arm64")
        set(SLANG_URL "${SLANG_URL_BASE}-linux-aarch64${SLANG_LINUX_SUFFIX}.tar.gz")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-linux-aarch64-debug-info.tar.gz")
    endif()
elseif(SGL_MACOS)
    if(CMAKE_APPLE_SILICON_PROCESSOR MATCHES "x86_64")
        set(SLANG_URL "${SLANG_URL_BASE}-macos-x86_64.zip")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-macos-x86_64-debug-info.zip")
    else()
        set(SLANG_URL "${SLANG_URL_BASE}-macos-aarch64.zip")
        set(SLANG_DEBUG_INFO_URL "${SLANG_URL_BASE}-macos-aarch64-debug-info.zip")
    endif()
endif()

if(NOT SGL_LOCAL_SLANG)
    sgl_download_package(slang ${SLANG_URL})
endif()

set(SLANG_DIR ${slang_SOURCE_DIR})
set(SLANG_INCLUDE_DIR ${slang_SOURCE_DIR}/include)

if(SGL_LOCAL_SLANG)
    set(SLANG_DIR ${SGL_LOCAL_SLANG_DIR}/${SGL_LOCAL_SLANG_BUILD_DIR})
    set(SLANG_INCLUDE_DIR ${SGL_LOCAL_SLANG_DIR}/include)
endif()

# Slang library adding logic to find the exact filenames to use and copy
function(sgl_add_library_slang)
    if(SGL_WINDOWS)
        set(slang_lib_dir "${SLANG_DIR}/bin")
        set(slang_lib_prefix "")
        set(slang_lib_suffix "dll")
    else()
        set(slang_lib_dir "${SLANG_DIR}/lib")
        set(slang_lib_prefix "lib")
        if(SGL_MACOS)
            set(slang_lib_suffix "dylib")
        else()
            set(slang_lib_suffix "so")
        endif()
    endif()

    # Determine whether to use versioned slang-compiler or old name
    if(EXISTS ${slang_lib_dir}/${slang_lib_prefix}slang-compiler.${slang_lib_suffix})
        set(slang_lib_base slang-compiler)
        if(SGL_LOCAL_SLANG)
            # Extract slang version from local build's tag-version header
            # Only applicable for versioned slang builds (since v2025.21)
            set(SLANG_TAG_VERSION_HEADER "${SLANG_DIR}/include/slang-tag-version.h")
            if(EXISTS "${SLANG_TAG_VERSION_HEADER}")
                extract_define_from_header("${SLANG_TAG_VERSION_HEADER}" "SLANG_VERSION_NUMERIC" SLANG_VERSION_FROM_HEADER)
                if(SLANG_VERSION_FROM_HEADER)
                    set(SGL_SLANG_VERSION "${SLANG_VERSION_FROM_HEADER}")
                    message(STATUS "Using Slang version from local build: ${SGL_SLANG_VERSION}")
                else()
                    message(FATAL_ERROR "Could not extract SLANG_VERSION_NUMERIC from: ${SLANG_TAG_VERSION_HEADER}")
                endif()
            else()
                message(FATAL_ERROR "Slang tag version header not found: ${SLANG_TAG_VERSION_HEADER}")
            endif()
        endif()
        set(slang_module_version "-${SGL_SLANG_VERSION}")
    else()
        set(slang_lib_base slang)
        set(slang_module_version "")
    endif()

    set(slang_standard_module_dir "${slang_lib_dir}/slang-standard-module-${SGL_SLANG_VERSION}")

    add_library(slang SHARED IMPORTED GLOBAL)
    if(SGL_WINDOWS)
        # Windows filenames are not versioned
        set_target_properties(slang PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES ${SLANG_INCLUDE_DIR}
            IMPORTED_IMPLIB ${SLANG_DIR}/lib/${slang_lib_base}.lib
            IMPORTED_LOCATION ${SLANG_DIR}/bin/${slang_lib_base}.dll
        )
        sgl_copy_binary(${SLANG_DIR}/bin/${slang_lib_base}.dll .)
        sgl_copy_binary(${SLANG_DIR}/bin/slang-glslang.dll .)
        sgl_copy_binary(${SLANG_DIR}/bin/slang-glsl-module.dll .)
        # slang-llvm.dll is available in x64 prebuilt packages but not in ARM64 packages.
        # Use conditional copy to support both architectures.
        if(EXISTS ${SLANG_DIR}/bin/slang-llvm.dll)
            sgl_copy_binary(${SLANG_DIR}/bin/slang-llvm.dll .)
        endif()
        # Note: The downloaded debug-info archive has single top-level 'bin'
        # folder that is stripped out by FetchContent.
        set(slang_resolved_debug_info "${slang_lib_base}.pdb")
    else()
        # Python wheels don't support symlinks, so we need to find the actual
        # library files.
        file(REAL_PATH "${slang_lib_dir}/${slang_lib_prefix}${slang_lib_base}.${slang_lib_suffix}" slang_resolved)
        set_target_properties(slang PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES ${SLANG_INCLUDE_DIR}
            IMPORTED_LOCATION ${slang_resolved}
        )
        sgl_copy_binary(${slang_resolved} .)
        sgl_copy_binary(${slang_lib_dir}/libslang-glslang${slang_module_version}.${slang_lib_suffix} .)
        sgl_copy_binary(${slang_lib_dir}/libslang-glsl-module${slang_module_version}.${slang_lib_suffix} .)
        # sgl_copy_binary(${slang_lib_dir}/libslang-llvm.${slang_lib_suffix} .)
        get_filename_component(slang_resolved_debug_info_base ${slang_resolved} NAME)
        set(slang_resolved_debug_info "lib/${slang_resolved_debug_info_base}.dwarf")
    endif()

    if(EXISTS "${slang_standard_module_dir}")
        sgl_copy_binary_directory("${slang_standard_module_dir}" .)
    else()
        message(STATUS "Slang standard module directory not found: ${slang_standard_module_dir}")
    endif()

    if(NOT SGL_LOCAL_SLANG AND SGL_SLANG_DEBUG_INFO)
        sgl_download_package(slang_debug_info ${SLANG_DEBUG_INFO_URL})
        sgl_copy_binary(${slang_debug_info_SOURCE_DIR}/${slang_resolved_debug_info} .)
    endif()
endfunction()

sgl_add_library_slang()

# Install slang header files
install(FILES ${SLANG_DIR}/include/slang.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${SLANG_DIR}/include/slang-deprecated.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${SLANG_DIR}/include/slang-image-format-defs.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

# slang-rhi

set(SGL_LOCAL_RHI OFF CACHE BOOL "Use a local slang-rhi instead of the submodule")
set(SGL_LOCAL_RHI_DIR "${CMAKE_SOURCE_DIR}/../slang-rhi" CACHE PATH "Path to local slang-rhi")

set(SLANG_RHI_BUILD_TESTS OFF)
set(SLANG_RHI_BUILD_EXAMPLES OFF)
set(SLANG_RHI_FETCH_SLANG OFF)
set(SLANG_RHI_ENABLE_D3D11 OFF)
set(SLANG_RHI_ENABLE_WGPU OFF)
# Precompiled headers are enabled for slang-rhi together with SlangPy's own targets.
set(SLANG_RHI_ENABLE_PCH ${SGL_ENABLE_PCH} CACHE BOOL "Use precompiled headers in slang-rhi" FORCE)
# A sanitizer-enabled SlangPy build instruments all project-owned native code,
# including the statically linked slang-rhi implementation.
set(SLANG_RHI_ENABLE_ASAN ${SGL_ENABLE_ASAN} CACHE BOOL "Enable AddressSanitizer in slang-rhi" FORCE)
set(SLANG_RHI_ENABLE_UBSAN ${SGL_ENABLE_UBSAN} CACHE BOOL "Enable UndefinedBehaviorSanitizer in slang-rhi" FORCE)
# ThreadSanitizer support is available in slang-rhi, but SlangPy does not yet
# expose or test a compatible top-level configuration.
set(SLANG_RHI_ENABLE_TSAN OFF CACHE BOOL "Enable ThreadSanitizer in slang-rhi" FORCE)
if(SGL_ENABLE_UBSAN AND CMAKE_SYSTEM_NAME STREQUAL "Windows")
    # Match the Windows UBSan scope used by SlangPy-owned targets. The vptr
    # support library has a static-CRT ABI incompatible with our dependencies;
    # the final owned target explicitly links only the core UBSan runtime.
    add_compile_options(-fno-sanitize=vptr)
endif()
if(SGL_ENABLE_ASAN AND CMAKE_SYSTEM_NAME STREQUAL "Windows")
    # Keep MSVC STL annotation settings consistent with uninstrumented vcpkg
    # libraries linked into sgl. slang-rhi remains otherwise ASan-instrumented.
    add_compile_definitions(_DISABLE_STRING_ANNOTATION _DISABLE_VECTOR_ANNOTATION)
endif()
# TODO: We should rename SLANG_RHI_BUILD_FROM_SLANG_REPO to something more generic.
# We want slang-rhi to support using a `slang` target that is provided from the outside.
set(SLANG_RHI_BUILD_FROM_SLANG_REPO ON)
set(SLANG_RHI_FETCH_SLANG OFF)
set(SLANG_RHI_SLANG_INCLUDE_DIR ${SLANG_INCLUDE_DIR} CACHE STRING "" FORCE)
set(SLANG_RHI_SLANG_BINARY_DIR ${SLANG_DIR} CACHE STRING "" FORCE)
if(SGL_LOCAL_RHI)
    add_subdirectory(${SGL_LOCAL_RHI_DIR} ${CMAKE_BINARY_DIR}/slang-rhi)
    set(SGL_RHI_SOURCE_DIR ${SGL_LOCAL_RHI_DIR})
else()
    add_subdirectory(slang-rhi)
    set(SGL_RHI_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/slang-rhi)
endif()

if(SGL_ENABLE_ASAN AND CMAKE_SYSTEM_NAME STREQUAL "Windows")
    # Standalone slang-rhi uses the static release CRT for ASan. SlangPy's
    # x64-windows-static-md-fix vcpkg triplet instead links static libraries
    # built with the dynamic release CRT, so embedded RHI targets must match it.
    foreach(target slang-rhi slang-rhi-d3d12ma slang-rhi-vma slang-rhi-resources)
        if(TARGET ${target})
            set_property(TARGET ${target} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
        endif()
    endforeach()
endif()

# Copy shared slang-rhi-device.h header to shaders directory (wrapped in sgl/device/rhi.slang)
sgl_copy_shader_file(${SGL_RHI_SOURCE_DIR}/include/slang-rhi-device.h slang-rhi)

if(TARGET slang-rhi-nvapi)
    get_target_property(NVAPI_DIR slang-rhi-nvapi INTERFACE_INCLUDE_DIRECTORIES)
    sgl_copy_shader_file(${NVAPI_DIR}/nvHLSLExtns.h nvapi)
    sgl_copy_shader_file(${NVAPI_DIR}/nvHLSLExtnsInternal.h nvapi)
    sgl_copy_shader_file(${NVAPI_DIR}/nvShaderExtnEnums.h nvapi)
    set(SGL_HAS_NVAPI ON PARENT_SCOPE)
else()
    set(SGL_HAS_NVAPI OFF PARENT_SCOPE)
endif()

if(TARGET slang-rhi-agility-sdk)
    set(SGL_HAS_AGILITY_SDK ON PARENT_SCOPE)
else()
    set(SGL_HAS_AGILITY_SDK OFF PARENT_SCOPE)
endif()

# imgui

set(IMGUI_VERSION "1.92.7-docking")
sgl_download_package(imgui "https://github.com/ocornut/imgui/archive/refs/tags/v${IMGUI_VERSION}.zip")
set(SGL_IMGUI_DIR ${imgui_SOURCE_DIR} PARENT_SCOPE)

# header only

add_library(header_only INTERFACE)
target_include_directories(header_only INTERFACE include)

# crashpad

if(SGL_HAS_CRASHPAD)
    # Copy crashpad_handler binary
    set(CRASHPAD_HANDLER "crashpad_handler")
    if(SGL_WINDOWS)
        set(CRASHPAD_HANDLER "crashpad_handler.exe")
    endif()
    sgl_copy_binary(${CMAKE_CURRENT_SOURCE_DIR}/vcpkg/packages/crashpad_${VCPKG_TARGET_TRIPLET}/tools/${CRASHPAD_HANDLER} .)
endif()
