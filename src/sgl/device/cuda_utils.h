// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "sgl/core/macros.h"
#include "sgl/core/logger.h"

#include "sgl/device/fwd.h"
#include "sgl/device/fence.h"
#include "sgl/device/types.h"

#include <slang-rhi/cuda-driver-api.h>

#include <optional>

#define SGL_CU_CHECK(call)                                                                                             \
    do {                                                                                                               \
        CUresult result_ = (call);                                                                                     \
        if (result_ != CUDA_SUCCESS) {                                                                                 \
            const auto error_info_ = ::sgl::cuda::get_cuda_error_info(result_);                                        \
            SGL_THROW(                                                                                                 \
                "CUDA call {} failed with error {} ({}): {}.",                                                         \
                #call,                                                                                                 \
                error_info_.name,                                                                                      \
                int(result_),                                                                                          \
                error_info_.description                                                                                \
            );                                                                                                         \
        }                                                                                                              \
    } while (0)

#define SGL_CU_WARN(call)                                                                                              \
    do {                                                                                                               \
        CUresult result_ = (call);                                                                                     \
        if (result_ != CUDA_SUCCESS) {                                                                                 \
            const auto error_info_ = ::sgl::cuda::get_cuda_error_info(result_);                                        \
            sgl::log_warn(                                                                                             \
                "CUDA call {} failed with error {} ({}): {}.",                                                         \
                #call,                                                                                                 \
                error_info_.name,                                                                                      \
                int(result_),                                                                                          \
                error_info_.description                                                                                \
            );                                                                                                         \
        }                                                                                                              \
    } while (0)

#define SGL_CU_SCOPE(device) sgl::cuda::ContextScope _context_scope(device)


namespace sgl::cuda {

struct ErrorInfo {
    const char* name;
    const char* description;
};

/// Get the CUDA error name and description, using fallback strings for unknown errors.
SGL_API ErrorInfo get_cuda_error_info(CUresult result) noexcept;

/// Get the CUDA device index from the current CUDA context.
/// Returns 0 if no CUDA context is active.
SGL_API int get_current_device_index();

SGL_API void* malloc_device(size_t size);
SGL_API void free_device(void* ptr);

SGL_API void memcpy_device_to_device(void* dst, const void* src, size_t count);
SGL_API void memcpy_host_to_device(void* dst, const void* src, size_t count);
SGL_API void memcpy_device_to_host(void* dst, const void* src, size_t count);

SGL_API void memset_device(void* dst, uint8_t value, size_t count);
SGL_API void memset_device_async(void* dst, uint8_t value, size_t count, CUstream stream = 0);

SGL_API CUexternalMemory import_external_memory(const Buffer* buffer);
SGL_API void destroy_external_memory(CUexternalMemory ext_mem);
SGL_API void* external_memory_get_mapped_buffer(CUexternalMemory ext_mem, size_t offset, size_t size);

SGL_API CUexternalSemaphore import_external_semaphore(const Fence* fence);
SGL_API void destroy_external_semaphore(CUexternalSemaphore ext_sem);
SGL_API void signal_external_semaphore(CUexternalSemaphore ext_sem, uint64_t value, CUstream stream = 0);
SGL_API void wait_external_semaphore(CUexternalSemaphore ext_sem, uint64_t value, CUstream stream = 0);


/// Wraps a CUDA device, context and stream.
class SGL_API Device : public Object {
    SGL_OBJECT(cuda::Device)
public:
    /// Constructor.
    explicit Device(CUcontext context);
    explicit Device(CUdevice device);
    ~Device();

    /// Select the CUDA device on the same adapter as the sgl device: by LUID, then by name, and finally the first
    /// compatible device. Initializes the CUDA driver if needed.
    static CUdevice select_device(const sgl::Device* device);

    /// Create a CUDA device for the adapter that an sgl device is about to be created on, so that CUDA
    /// initialization can run in parallel to creating the graphics device. The adapter is the one given by
    /// `adapter_luid`, or the only CUDA device if there is just one. Returns null if the adapter is unknown or
    /// initialization fails; the caller checks the result against the created device with select_device().
    static ref<Device> create_for_adapter(const std::optional<AdapterLUID>& adapter_luid);

    CUdevice device() const { return m_device; }
    CUcontext context() const { return m_context; }

    AdapterLUID adapter_luid() const;
    std::string adapter_name() const;

private:
    // A member owner also releases the retained context if the enclosing constructor throws.
    class RetainedPrimaryContext {
    public:
        explicit RetainedPrimaryContext(CUdevice device);
        ~RetainedPrimaryContext() noexcept;

        CUcontext context() const { return m_context; }

    private:
        CUdevice m_device;
        CUcontext m_context{nullptr};

        SGL_NON_COPYABLE_AND_MOVABLE(RetainedPrimaryContext);
    };

    CUdevice m_device{-1};
    CUcontext m_context{nullptr};
    std::optional<RetainedPrimaryContext> m_primary_context;
};

/// Wraps an external memory resource.
class SGL_API ExternalMemory : public Object {
    SGL_OBJECT(cuda::ExternalMemory)
public:
    explicit ExternalMemory(const Buffer* buffer);
    ~ExternalMemory();

    size_t size() const { return m_size; }

    void* mapped_data() const;

private:
    /// Borrowed context, kept alive by the owning resource's device.
    CUcontext m_context;
    CUexternalMemory m_external_memory;
    size_t m_size;
    mutable void* m_mapped_data{nullptr};
};

/// Wraps an external semaphore.
class SGL_API ExternalSemaphore : public Object {
    SGL_OBJECT(cuda::ExternalSemaphore)
public:
    explicit ExternalSemaphore(Fence* fence);
    ~ExternalSemaphore();

    void signal(uint64_t value, CUstream stream = 0);
    void wait(uint64_t value, CUstream stream = 0);

private:
    /// Borrowed context, kept alive by the owning device.
    CUcontext m_context;
    CUexternalSemaphore m_external_semaphore;
};

class SGL_API ContextScope {
public:
    explicit ContextScope(const Device* device);
    explicit ContextScope(const sgl::Device* device);
    ~ContextScope();
};

} // namespace sgl::cuda
