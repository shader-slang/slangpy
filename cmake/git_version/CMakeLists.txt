# Refresh target for sgl_add_git_version_header() in ../git_version.cmake.
#
# It is created in its own directory: CMake turns a source's dependency on a
# byproduct of a target in the same directory into a dependency of the whole
# consuming target, which would make all of its sources wait for the refresh.
add_custom_target(${_sgl_git_version_target}
    COMMAND ${CMAKE_COMMAND} -DSGL_GIT_VERSION_HEADER=${_sgl_git_version_header}
        -P "${_SGL_GIT_VERSION_SCRIPT}"
    BYPRODUCTS "${_sgl_git_version_header}"
    VERBATIM
)
set_target_properties(${_sgl_git_version_target} PROPERTIES FOLDER "misc")
