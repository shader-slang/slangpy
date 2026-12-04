// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "nanobind.h"
#include "sgl/core/blocking_wait.h"
#include "sgl/core/platform.h"
#include "sgl/core/thread.h"

#include "sgl/sgl.h"
#include "sgl/device/device.h"

#include "utils/slangpyfunction.h"
#include "utils/torch_bridge.h"

#include <iostream>

SGL_PY_DECLARE(app_app);

SGL_PY_DECLARE(core_bitmap);
SGL_PY_DECLARE(core_bc_codec);
SGL_PY_DECLARE(core_crypto);
SGL_PY_DECLARE(core_data_struct);
SGL_PY_DECLARE(core_data_type);
SGL_PY_DECLARE(core_input);
SGL_PY_DECLARE(core_logger);
SGL_PY_DECLARE(core_object);
SGL_PY_DECLARE(core_platform);
SGL_PY_DECLARE(core_rfilter);
SGL_PY_DECLARE(core_thread);
SGL_PY_DECLARE(core_timer);
SGL_PY_DECLARE(core_window);

SGL_PY_DECLARE(native_func);
SGL_PY_DECLARE(func_tensor);

SGL_PY_DECLARE(device_buffer_cursor);
SGL_PY_DECLARE(device_child);
SGL_PY_DECLARE(device_command);
SGL_PY_DECLARE(device_device_child);
SGL_PY_DECLARE(device_device);
SGL_PY_DECLARE(device_fence);
SGL_PY_DECLARE(device_formats);
SGL_PY_DECLARE(device_framebuffer);
SGL_PY_DECLARE(device_input_layout);
SGL_PY_DECLARE(device_kernel);
SGL_PY_DECLARE(device_native_handle);
SGL_PY_DECLARE(device_pipeline);
SGL_PY_DECLARE(device_query);
SGL_PY_DECLARE(device_raytracing);
SGL_PY_DECLARE(device_reflection);
SGL_PY_DECLARE(device_resource);
SGL_PY_DECLARE(device_sampler);
SGL_PY_DECLARE(device_shader_cursor);
SGL_PY_DECLARE(device_shader_object);
SGL_PY_DECLARE(device_shader);
SGL_PY_DECLARE(device_surface);
SGL_PY_DECLARE(device_types);

SGL_PY_DECLARE(math_scalar);
SGL_PY_DECLARE(math_vector);
SGL_PY_DECLARE(math_matrix);
SGL_PY_DECLARE(math_quaternion);

SGL_PY_DECLARE(ui);
SGL_PY_DECLARE(ui_widgets);

SGL_PY_DECLARE(native_refl);

SGL_PY_DECLARE(utils_crashpad);
SGL_PY_DECLARE(utils_renderdoc);
SGL_PY_DECLARE(utils_profiler);
SGL_PY_DECLARE(utils_slangpy);
SGL_PY_DECLARE(utils_slangpy_function);
SGL_PY_DECLARE(utils_slangpy_packedarg);
SGL_PY_DECLARE(utils_slangpy_resources);
SGL_PY_DECLARE(utils_slangpy_tensor);
SGL_PY_DECLARE(utils_slangpy_torch_tensor);
SGL_PY_DECLARE(utils_slangpy_value);
SGL_PY_DECLARE(utils_tev);
SGL_PY_DECLARE(utils_texture_loader);
SGL_PY_DECLARE(utils_torch_bridge);


NB_MODULE(slangpy_ext, m_)
{
    SGL_UNUSED(m_);

#if !SGL_DEBUG
    nb::set_leak_warnings(false);
#endif

    // TODO: For now, we disable leak warnings even in Debug builds.
    // The reason is that slangpy currently leaks objects because of cyclic references
    // created in the native Python code, which uses sgl bindings for typing.
    // We need to investigate this further and make sure Python code doesn't create cyclic references.
    nb::set_leak_warnings(false);

    nb::module_ m = nb::module_::import_("slangpy");
    m.attr("__doc__") = "slangpy";

    sgl::static_init();
    sgl::platform::set_python_active(true);

    // Release the GIL while sgl blocks on another thread (currently: waiting for slang module prefetching to end).
    // The prefetch worker needs the GIL, as reference counting of Python-owned objects (device, session) acquires it.
    // Waiting for the worker while holding the GIL would deadlock. The wait happens implicitly from many entry points
    // (load_module, link_program, global_session, ...), so releasing the GIL in the bindings cannot cover it.
    sgl::set_blocking_wait_hook(
        [](void (*wait)(void*), void* user)
        {
            // Threads without a Python thread state never hold the GIL.
            if (Py_IsInitialized() && PyGILState_GetThisThreadState() && PyGILState_Check()) {
                nb::gil_scoped_release release;
                wait(user);
            } else {
                wait(user);
            }
        }
    );

    // Try to load slangpy_torch for fast PyTorch tensor access.
    // If not installed, falls back to slower Python API path.
    sgl::TorchBridge::instance().try_init();

    sgl::Device::enable_agility_sdk();

    m.attr("SGL_VERSION_MAJOR") = SGL_VERSION_MAJOR;
    m.attr("SGL_VERSION_MINOR") = SGL_VERSION_MINOR;
    m.attr("SGL_VERSION_PATCH") = SGL_VERSION_PATCH;
    m.attr("SGL_VERSION") = SGL_VERSION;
    m.attr("__version__") = SGL_VERSION;
    m.attr("SGL_GIT_VERSION") = SGL_GIT_VERSION;
    m.attr("SGL_BUILD_TYPE") = SGL_BUILD_TYPE;
    m.attr("SLANG_BUILD_TAG") = SLANG_BUILD_TAG;

    SGL_PY_IMPORT(core_object);
    SGL_PY_IMPORT(core_platform);
    SGL_PY_IMPORT(core_thread);
    SGL_PY_IMPORT(core_input);
    SGL_PY_IMPORT(core_logger);
    SGL_PY_IMPORT(core_timer);
    SGL_PY_IMPORT(core_window);
    SGL_PY_IMPORT(core_data_struct);
    SGL_PY_IMPORT(core_rfilter);
    SGL_PY_IMPORT(core_bitmap);
    SGL_PY_IMPORT(core_crypto);
    SGL_PY_IMPORT(core_data_type);

    SGL_PY_IMPORT(math_scalar);
    SGL_PY_IMPORT(math_vector);
    SGL_PY_IMPORT(math_matrix);
    SGL_PY_IMPORT(math_quaternion);

    SGL_PY_IMPORT(device_native_handle);
    SGL_PY_IMPORT(device_formats);
    SGL_PY_IMPORT(core_bc_codec);
    SGL_PY_IMPORT(device_types);
    SGL_PY_IMPORT(device_device_child);
    SGL_PY_IMPORT(device_resource);
    SGL_PY_IMPORT(device_sampler);
    SGL_PY_IMPORT(device_fence);
    SGL_PY_IMPORT(device_query);
    SGL_PY_IMPORT(device_input_layout);
    SGL_PY_IMPORT(device_pipeline);
    SGL_PY_IMPORT(device_reflection);
    SGL_PY_IMPORT(device_shader);
    SGL_PY_IMPORT(device_raytracing);
    SGL_PY_IMPORT(device_buffer_cursor);
    SGL_PY_IMPORT(device_shader_object);
    SGL_PY_IMPORT(device_shader_cursor);
    SGL_PY_IMPORT(device_surface);
    SGL_PY_IMPORT(device_command);
    SGL_PY_IMPORT(device_kernel);
    SGL_PY_IMPORT(device_device);

    SGL_PY_IMPORT(ui);
    SGL_PY_IMPORT(ui_widgets);

    SGL_PY_IMPORT(utils_crashpad);
    SGL_PY_IMPORT(utils_renderdoc);
    SGL_PY_IMPORT(utils_profiler);

    SGL_PY_IMPORT(native_refl);
    SGL_PY_IMPORT(native_func);
    SGL_PY_IMPORT(utils_slangpy);
    SGL_PY_IMPORT(func_tensor);
    SGL_PY_IMPORT(utils_slangpy_function);
    SGL_PY_IMPORT(utils_slangpy_packedarg);
    SGL_PY_IMPORT(utils_slangpy_resources);
    SGL_PY_IMPORT(utils_slangpy_tensor);
    SGL_PY_IMPORT(utils_slangpy_torch_tensor);
    SGL_PY_IMPORT(utils_slangpy_value);

    SGL_PY_IMPORT(utils_tev);
    SGL_PY_IMPORT(utils_texture_loader);
    SGL_PY_IMPORT(utils_torch_bridge);

    SGL_PY_IMPORT(app_app);

    // Wait for all tasks to finish before shutting down.
    auto atexit = nb::module_::import_("atexit");
    atexit.attr("register")(nb::cpp_function(
        []()
        {
            // Reset cached Python objects before Python finalization.
            // This must be done while the GIL is held, before Python finalizes,
            // to avoid "GIL not held" errors during static destruction.
            sgl::TorchBridge::instance().reset();

            {
                // While waiting for tasks to finish, we block the main thread
                // while holding the GIL. This makes it impossible for other
                // threads to get hold of the GIL to acquire/release reference
                // counted objects.
                nb::gil_scoped_release guard;
                sgl::thread::wait_for_tasks();

                // Close all devices before shutting down.
                // This is mostly convenience for the user, as the devices will
                // be closed automatically when the program exits.
                sgl::Device::close_all_devices();
            }
        }
    ));

    // Shutdown on module unload.
    nanobind_slangpy_ext_module.m_free = [](void*)
    {
        sgl::static_shutdown();
    };
}
