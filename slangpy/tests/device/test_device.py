# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import numpy as np

import slangpy as spy
from slangpy.testing import helpers
from slangpy.testing.helpers import test_id  # type: ignore (pytest fixture)

from typing import Optional


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_enumerate_adapters(device_type: spy.DeviceType):
    print(spy.Device.enumerate_adapters(type=device_type))


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_create_device_with_adapter_luid(device_type: spy.DeviceType):
    adapters = spy.Device.enumerate_adapters(type=device_type)
    assert len(adapters) > 0

    luids = [tuple(adapter.luid) for adapter in adapters]
    for adapter in adapters:
        assert adapter.device_type == device_type
        assert isinstance(adapter.adapter_type, spy.AdapterType)

    # Only the default adapter is known to support device creation (enumeration does not filter by capabilities),
    # so select it explicitly by LUID.
    default_device = spy.Device(type=device_type, label=f"adapter-default-{device_type.name}")
    default_name = default_device.info.adapter_name
    default_device.close()

    # Adapters can only be distinguished by name/LUID if they are unique.
    matches = [a for a in adapters if a.name == default_name]
    if len(matches) == 1 and luids.count(tuple(matches[0].luid)) == 1:
        device = spy.Device(
            type=device_type,
            adapter_luid=matches[0].luid,
            label=f"adapter-luid-{device_type.name}",
        )
        assert device.info.adapter_name == default_name
        device.close()

    # An unknown LUID fails device creation.
    unknown_luid = [0xFF] * 16
    if tuple(unknown_luid) not in luids:
        with pytest.raises(RuntimeError, match="adapter LUID"):
            spy.Device(type=device_type, adapter_luid=unknown_luid)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_create_device(device_type: spy.DeviceType):
    device = helpers.get_device(device_type)

    assert device.desc.type == device_type
    assert device.desc.enable_debug_layers == True
    assert device.desc.enable_rhi_validation == True
    assert device.desc.pipeline_compilation_mode == spy.PipelineCompilationMode.serial

    assert device.info.type == device_type
    assert device.info.adapter_name != ""
    API_NAMES = {
        spy.DeviceType.d3d12: "D3D12",
        spy.DeviceType.vulkan: "Vulkan",
        spy.DeviceType.metal: "Metal",
        spy.DeviceType.cuda: "CUDA",
    }
    assert device.info.api_name == API_NAMES[device_type]


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("use_adapter_luid", [False, True])
def test_create_device_with_cuda_interop(
    device_type: spy.DeviceType, use_adapter_luid: bool
) -> None:
    """The CUDA device is created on the graphics device's adapter, with and without a known adapter."""
    if device_type == spy.DeviceType.cuda:
        pytest.skip("CUDA interop applies to graphics devices")
    if device_type == spy.DeviceType.metal:
        pytest.skip("CUDA interop is not supported on Metal")
    if not spy.Device.enumerate_adapters(type=spy.DeviceType.cuda):
        pytest.skip("No CUDA device available")
    adapter_luid = None
    if use_adapter_luid:
        adapter_name = helpers.get_device(device_type).info.adapter_name
        adapters = spy.Device.enumerate_adapters(type=device_type)
        adapter_luid = next(adapter.luid for adapter in adapters if adapter.name == adapter_name)

    device = spy.Device(
        type=device_type, enable_cuda_interop=True, adapter_luid=adapter_luid, label="cuda-interop"
    )
    try:
        assert device.supports_cuda_interop

        # Submitting work signals the fence shared with CUDA.
        buffer = device.create_buffer(size=16, usage=spy.BufferUsage.unordered_access)
        encoder = device.create_command_encoder()
        encoder.clear_buffer(buffer)
        device.submit_command_buffer(encoder.finish())
        device.sync_to_cuda()
        device.sync_to_device()
        device.wait_for_idle()
    finally:
        device.close()


def create_cuda_interop_device(device_type: spy.DeviceType) -> spy.Device:
    if device_type == spy.DeviceType.cuda:
        pytest.skip("CUDA interop applies to graphics devices")
    if device_type == spy.DeviceType.metal:
        pytest.skip("CUDA interop is not supported on Metal")
    if not spy.Device.enumerate_adapters(type=spy.DeviceType.cuda):
        pytest.skip("No CUDA device available")
    device = spy.Device(type=device_type, enable_cuda_interop=True, label="cuda-interop")
    assert device.supports_cuda_interop
    return device


def submit_clear(device: spy.Device, buffer: spy.Buffer) -> int:
    encoder = device.create_command_encoder()
    encoder.clear_buffer(buffer)
    return device.submit_command_buffer(encoder.finish())


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_fence_feature(device_type: spy.DeviceType) -> None:
    """Fences are only available on devices with a native timeline fence primitive."""
    device = helpers.get_device(device_type)
    native = device_type in (spy.DeviceType.d3d12, spy.DeviceType.vulkan, spy.DeviceType.metal)
    assert device.has_feature(spy.Feature.fence) == native
    if native:
        fence = device.create_fence()
        buffer = device.create_buffer(size=16, usage=spy.BufferUsage.unordered_access)
        encoder = device.create_command_encoder()
        encoder.clear_buffer(buffer)
        device.submit_command_buffers([encoder.finish()], signal_fences=[fence])
        fence.wait()
        assert fence.current_value == fence.signaled_value
    else:
        assert not device.has_feature(spy.Feature.shared_fence)
        with pytest.raises(Exception):
            device.create_fence()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_submit_ids(device_type: spy.DeviceType) -> None:
    """Submit IDs are positive and increasing, and can be polled and waited for."""
    device = helpers.get_device(device_type)
    buffer = device.create_buffer(size=16, usage=spy.BufferUsage.unordered_access)

    last_id = 0
    for _ in range(4):
        id = submit_clear(device, buffer)
        assert id > last_id
        last_id = id

    # Waiting for the last submit implies that all earlier submits are finished.
    device.wait_for_submit(last_id)
    assert device.is_submit_finished(last_id)
    assert device.is_submit_finished(last_id - 1)

    # A submit that was not made is not finished, and waiting for it is an error instead of a hang.
    assert not device.is_submit_finished(last_id + 1000)
    with pytest.raises(Exception):
        device.wait_for_submit(last_id + 1000)

    # After waiting for the device to become idle, all submits are finished.
    id = submit_clear(device, buffer)
    device.wait_for_idle()
    assert device.is_submit_finished(id)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_cuda_interop_submit_then_sync_to_cuda(device_type: spy.DeviceType) -> None:
    """A submit followed by sync_to_cuda must leave the device usable (issue #1313)."""
    device = create_cuda_interop_device(device_type)
    try:
        buffer = device.create_buffer(size=16, usage=spy.BufferUsage.unordered_access)
        submit_clear(device, buffer)
        device.sync_to_cuda()
        device.wait_for_idle()

        data = np.arange(16, dtype=np.uint32)
        check = device.create_buffer(data=data, usage=spy.BufferUsage.shader_resource)
        assert np.array_equal(check.to_numpy().view(np.uint32), data)
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_cuda_interop_submit_ids(device_type: spy.DeviceType) -> None:
    """Submit IDs stay usable with is_submit_finished and wait_for_submit when mixed with CUDA sync."""
    device = create_cuda_interop_device(device_type)
    try:
        buffer = device.create_buffer(size=16, usage=spy.BufferUsage.unordered_access)
        id0 = submit_clear(device, buffer)
        device.sync_to_device()
        device.sync_to_cuda()
        id1 = submit_clear(device, buffer)

        # Submit IDs are increasing, but not necessarily consecutive.
        assert id1 > id0

        device.wait_for_submit(id0)
        assert device.is_submit_finished(id0)
        device.wait_for_submit(id1)
        assert device.is_submit_finished(id1)
        assert not device.is_submit_finished(id1 + 1000)
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_device_constructor_invalid_profile(device_type: spy.DeviceType) -> None:
    device = spy.Device(type=device_type)
    try:
        devices = spy.Device.get_created_devices()
        for _ in range(2):
            with pytest.raises(RuntimeError, match="Unknown Slang profile"):
                spy.Device(
                    type=device_type,
                    enable_print=True,
                    enable_hot_reload=True,
                    enable_rhi_validation=True,
                    compiler_options={"profile": "not_a_slang_profile"},
                )
            assert spy.Device.get_created_devices() == devices
            assert spy.current_device() is device

        # Failure must not prevent subsequent device creation or resource use.
        next_device = spy.Device(type=device_type)
        try:
            data = np.array([7], dtype=np.uint32)
            buffer = next_device.create_buffer(data=data, usage=spy.BufferUsage.shader_resource)
            assert np.array_equal(buffer.to_numpy().view(np.uint32), data)
        finally:
            next_device.close()
        assert spy.current_device() is device
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_parallel_pipeline_compilation(test_id: str, device_type: spy.DeviceType):
    device = spy.create_device(
        type=device_type,
        pipeline_compilation_mode=spy.PipelineCompilationMode.parallel,
    )
    try:
        assert device.desc.pipeline_compilation_mode == spy.PipelineCompilationMode.parallel

        module = device.load_module_from_source(
            module_name=f"parallel_pipeline_compilation_{test_id}",
            source="""
                [shader("compute")]
                [numthreads(1, 1, 1)]
                void add(RWStructuredBuffer<float> buffer) { buffer[0] += 1.0; }

                [shader("compute")]
                [numthreads(1, 1, 1)]
                void multiply(RWStructuredBuffer<float> buffer) { buffer[0] *= 2.0; }
            """,
        )
        pipelines = [
            device.create_compute_pipeline(
                device.link_program([module], [module.entry_point(entry_point)]),
            )
            for entry_point in ["add", "multiply"]
        ]
        buffer = device.create_buffer(
            data=np.array([1.0], dtype=np.float32),
            usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        )

        command_encoder = device.create_command_encoder()
        for pipeline in pipelines:
            with command_encoder.begin_compute_pass() as compute_pass:
                shader_object = compute_pass.bind_pipeline(pipeline)
                spy.ShaderCursor(shader_object).find_entry_point(0)["buffer"] = buffer
                compute_pass.dispatch(thread_count=[1, 1, 1])

        device.submit_command_buffer(command_encoder.finish())
        device.wait()
        assert buffer.to_numpy().view(np.float32)[0] == 4.0
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_device_close_handler(device_type: spy.DeviceType):

    # Create none-cached device.
    device = helpers.get_device(device_type, use_cache=False)

    # Define a callback that increments a counter and captures the closed device.
    count = 0
    second_count = 0
    unregistered_count = 0
    closed_device: Optional[spy.Device] = None

    def on_close(cd: spy.Device) -> None:
        nonlocal count
        nonlocal device
        nonlocal closed_device
        assert cd == device
        count += 1
        closed_device = cd
        device.unregister_device_close_callback(close_callback_id)

    def on_second_close(cd: spy.Device) -> None:
        nonlocal second_count
        assert cd == device
        second_count += 1

    def on_unregistered_close(cd: spy.Device) -> None:
        nonlocal unregistered_count
        assert cd == device
        unregistered_count += 1

    # Register device, then close it.
    close_callback_id = device.register_device_close_callback(on_close)
    second_close_callback_id = device.register_device_close_callback(on_second_close)
    unregistered_callback_id = device.register_device_close_callback(on_unregistered_close)
    assert isinstance(close_callback_id, int)
    assert isinstance(second_close_callback_id, int)
    assert isinstance(unregistered_callback_id, int)
    assert close_callback_id != unregistered_callback_id
    device.unregister_device_close_callback(unregistered_callback_id)
    device.close()

    # Check that the callback was called.
    assert count == 1
    assert second_count == 1
    assert unregistered_count == 0
    assert closed_device is not None

    # Null the device, but the captured reference should still be
    # valid, so it won't be GC yet.
    device = None

    # Call close on the already closed device. Should be safe as it
    # hasn't been garbage collected, but should have no effect as
    # device is already closed.
    closed_device.close()
    assert count == 1


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_device_close_handler_reentrant_close(device_type: spy.DeviceType):
    device = helpers.get_device(device_type, use_cache=False)

    count = 0

    def on_close(cd: spy.Device) -> None:
        nonlocal count
        count += 1
        cd.close()

    close_callback_id = device.register_device_close_callback(on_close)
    assert isinstance(close_callback_id, int)

    device.close()
    assert count == 1

    device.close()
    assert count == 1


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_execute_callback(device_type: spy.DeviceType):
    device = helpers.get_device(device_type)
    expected_handle_types: dict[spy.DeviceType, spy.NativeHandleType] = {
        spy.DeviceType.d3d12: spy.NativeHandleType.D3D12GraphicsCommandList,
        spy.DeviceType.vulkan: spy.NativeHandleType.VkCommandBuffer,
        spy.DeviceType.metal: spy.NativeHandleType.MTLCommandBuffer,
        spy.DeviceType.cuda: spy.NativeHandleType.CUstream,
    }

    handles: list[spy.NativeHandle] = []

    def on_execute(native_handle: spy.NativeHandle) -> None:
        handles.append(native_handle)

    encoder = device.create_command_encoder()
    encoder.execute_callback(on_execute)

    command_buffer = encoder.finish()
    device.submit_command_buffer(command_buffer)
    device.wait()

    assert len(handles) == 1
    assert handles[0].type == expected_handle_types[device_type]
    assert handles[0]
    if device_type != spy.DeviceType.cuda:
        assert handles[0].value != 0


# Checks fix for alignment issues when creating/accessing a small buffer,
# followed by creating/accessing a texture.
@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_global_buffer_alignment(device_type: spy.DeviceType):
    device = helpers.get_device(device_type)

    # Create a small 16B buffer.
    small_buffer = device.create_buffer(
        usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        size=16,
        label="count_buffer",
        data=np.array([0, 0, 0, 0], dtype=np.uint32),
    )

    # Read it, resulting in temporary allocation in the device's read back heap of 16B.
    small_buffer.to_numpy()

    # Data to populate the texture with.
    texture_data = np.random.rand(256, 256, 4).astype(np.float32).flatten()

    # Create an RGBA float texture.
    texture = device.create_texture(
        format=spy.Format.rgba32_float,
        width=256,
        height=256,
        usage=spy.TextureUsage.shader_resource,
        label="render_texture",
        data=texture_data,
    )

    # Read it, resulting in temporary allocation in the device's read back heap of 256*256*4*4B.
    val = texture.to_numpy().astype(np.float32).flatten()
    assert np.allclose(val, texture_data, atol=1e-6)


# Tests the hot reload event callback.
@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_hot_reload_event(device_type: spy.DeviceType):
    device = helpers.get_device(type=device_type, use_cache=False)

    # Load a shader
    program = device.load_program(
        module_name="test_shader_foo.slang",
        entry_point_names=["main_a"],
    )

    # Setup a hook that increments a counter on hot reload.
    count = 0
    second_count = 0
    unregistered_count = 0

    def inc_count(_event: spy.ShaderHotReloadEvent) -> None:
        nonlocal count
        count += 1
        device.unregister_shader_hot_reload_callback(callback_id)

    def inc_second_count(_event: spy.ShaderHotReloadEvent) -> None:
        nonlocal second_count
        second_count += 1

    def inc_unregistered_count(_event: spy.ShaderHotReloadEvent) -> None:
        nonlocal unregistered_count
        unregistered_count += 1

    callback_id = device.register_shader_hot_reload_callback(inc_count)
    second_callback_id = device.register_shader_hot_reload_callback(inc_second_count)
    unregistered_callback_id = device.register_shader_hot_reload_callback(inc_unregistered_count)
    assert isinstance(callback_id, int)
    assert isinstance(second_callback_id, int)
    assert isinstance(unregistered_callback_id, int)
    assert callback_id != unregistered_callback_id
    device.unregister_shader_hot_reload_callback(unregistered_callback_id)

    # Force hot reload.
    device.reload_all_programs()

    # Check count.
    assert count == 1
    assert second_count == 1
    assert unregistered_count == 0


@pytest.mark.parametrize(
    "device_type", [spy.DeviceType.cuda, spy.DeviceType.vulkan, spy.DeviceType.d3d12]
)
def test_device_import(device_type: spy.DeviceType):
    if not device_type in helpers.DEFAULT_DEVICE_TYPES:
        pytest.skip(f"Device type {device_type} not supported.")

    # Create new device
    device1 = spy.Device(
        type=device_type,
        enable_debug_layers=True,
        compiler_options={
            "debug_info": spy.SlangDebugInfoLevel.standard,
        },
        label=f"deviceimport-{device_type.name}-1",
    )

    # Importing a VkDevice requires the VkDeviceCreateInfo it was created with, which
    # is not available here. For Vulkan, only share the VkInstance and VkPhysicalDevice,
    # which creates a new VkDevice on the same instance and physical device.
    d1handles = device1.native_handles
    import_device = device_type != spy.DeviceType.vulkan
    existing_handles = list(d1handles)
    if not import_device:
        existing_handles[2] = spy.NativeHandle()

    # Create another device sharing the handles
    device2 = spy.Device(
        type=device_type,
        enable_debug_layers=True,
        compiler_options={
            "debug_info": spy.SlangDebugInfoLevel.standard,
        },
        existing_device_handles=existing_handles,
        label=f"deviceimport-{device_type.name}-2",
    )

    # Verify handles match
    d2handles = device2.native_handles
    assert d1handles[0].type == d2handles[0].type
    assert d1handles[0].value == d2handles[0].value
    assert d1handles[1].type == d2handles[1].type
    assert d1handles[1].value == d2handles[1].value
    assert d1handles[2].type == d2handles[2].type
    if import_device:
        assert d1handles[2].value == d2handles[2].value
    else:
        assert d1handles[2].value != d2handles[2].value

    # Run a copy kernel on device2. When the device is imported, device2 wraps the
    # same native device as device1, so it can use a buffer allocated by device1.
    # Objects of separate VkDevices cannot be shared, so for Vulkan the source
    # buffer is allocated on device2.
    buffer_size = 4 * 1024 * 1024
    data = (np.random.rand(buffer_size) * 255).astype(np.uint8)
    src_device = device1 if import_device else device2
    src_buffer = src_device.create_buffer(
        usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource,
        size=buffer_size,
        data=data,
    )
    dst_buffer = device2.create_buffer(
        usage=spy.BufferUsage.unordered_access | spy.BufferUsage.shader_resource, size=buffer_size
    )
    module = device2.load_module_from_source(
        module_name=f"copy_buffer_{device_type.name}",
        source=r"""
        [shader("compute")]
        [numthreads(32, 1, 1)]
        void copy_kernel(uint1 tid: SV_DispatchThreadID, StructuredBuffer<int> src, RWStructuredBuffer<int> dst) {
            dst[tid.x] = src[tid.x];
        }
        """,
    )
    copy_kernel = device2.create_compute_kernel(
        device2.link_program([module], [module.entry_point("copy_kernel")])
    )
    copy_kernel.dispatch([buffer_size // 4, 1, 1], src=src_buffer, dst=dst_buffer)
    dst_data = dst_buffer.to_numpy()
    assert np.array_equal(data, dst_data)

    # Make sure device2 closes before device 1 is released.
    device2.close()
    device2 = None


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_report_heaps(device_type: spy.DeviceType):
    """Test the report_heaps API."""
    device = helpers.get_device(device_type)

    # Call report_heaps - this should not throw an exception
    heap_reports = device.report_heaps()

    # Verify the return type is a list
    assert isinstance(heap_reports, list)

    # Verify each heap report has the expected structure
    for heap_report in heap_reports:
        assert hasattr(heap_report, "label")
        assert hasattr(heap_report, "num_pages")
        assert hasattr(heap_report, "total_allocated")
        assert hasattr(heap_report, "total_mem_usage")
        assert hasattr(heap_report, "num_allocations")
        assert isinstance(heap_report.label, str)

        # Verify the types are correct
        assert isinstance(heap_report.num_pages, int)
        assert isinstance(heap_report.total_allocated, int)
        assert isinstance(heap_report.total_mem_usage, int)
        assert isinstance(heap_report.num_allocations, int)

        # Verify values are non-negative
        assert heap_report.num_pages >= 0
        assert heap_report.total_allocated >= 0
        assert heap_report.total_mem_usage >= 0
        assert heap_report.num_allocations >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
