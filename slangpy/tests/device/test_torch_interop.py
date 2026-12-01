# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import time
from pathlib import Path
import numpy as np

import slangpy as spy
from slangpy.testing import helpers


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_to_torch(device_type: spy.DeviceType):
    if device_type == spy.DeviceType.cuda:
        pytest.skip("Not tested with CUDA device")
    if device_type == spy.DeviceType.metal:
        pytest.skip("Not supported Metal device")
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")

    device = helpers.get_torch_device(device_type)

    if not device.supports_cuda_interop:
        pytest.skip(f"CUDA interop is not supported on this device type {device_type}")

    data = np.linspace(0, 15, 16, dtype=np.float32)
    buffer = device.create_buffer(
        size=4 * 16,
        usage=spy.BufferUsage.shared,
        data=data,
    )

    # Sync cuda with device
    device.sync_to_device()

    tensor1 = buffer.to_torch(type=spy.DataType.float32)
    assert tensor1.shape == (16,)
    assert torch.all(tensor1 == torch.tensor(data, dtype=torch.float32, device="cuda:0"))

    tensor2 = buffer.to_torch(type=spy.DataType.float32, shape=[4, 4])
    assert tensor2.shape == (4, 4)
    assert torch.all(
        tensor2 == torch.tensor(np.reshape(data, [4, 4]), dtype=torch.float32, device="cuda:0")
    )


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_interop(device_type: spy.DeviceType):
    if device_type == spy.DeviceType.cuda:
        pytest.skip("Not tested with CUDA device")
    if device_type == spy.DeviceType.metal:
        pytest.skip("Not supported Metal device")
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")

    device = helpers.get_torch_device(device_type)

    if not device.supports_cuda_interop:
        pytest.skip(f"CUDA interop is not supported on this device type {device_type}")

    program = device.load_program("test_torch_interop.slang", ["main"])
    kernel = device.create_compute_kernel(program)

    # Create a torch CUDA device
    torch_device = torch.device("cuda:0")

    # Create some initial values as torch tensors.
    a = torch.linspace(0, 1023, 1024, device=torch_device, dtype=torch.float32)
    b = torch.linspace(1024, 1, 1024, device=torch_device, dtype=torch.float32)

    # Create some buffers and use torch to copy into them
    a_buffer = device.create_buffer(
        size=1024 * 4, usage=spy.BufferUsage.shared | spy.BufferUsage.shader_resource
    )
    a_buffer.to_torch(spy.DataType.float32).copy_(a)
    b_buffer = device.create_buffer(
        size=1024 * 4, usage=spy.BufferUsage.shared | spy.BufferUsage.shader_resource
    )
    b_buffer.to_torch(spy.DataType.float32).copy_(b)

    # Sync device with cuda
    device.sync_to_cuda()

    # Prepare buffer for results
    c_buffer = device.create_buffer(
        size=1024 * 4, usage=spy.BufferUsage.shared | spy.BufferUsage.unordered_access
    )

    # Dispatch compute kernel
    # (CUDA tensors are internally copied to/from spy buffers)
    kernel.dispatch([1024, 1, 1], vars={"a": a_buffer, "b": b_buffer, "c": c_buffer})

    # Sync cuda with device
    device.sync_to_device()

    # Get result as torch tensor
    c = c_buffer.to_torch(spy.DataType.float32)

    # Check result
    assert torch.all(c == a + b)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_sync_to_cuda_keeps_submits_pending(device_type: spy.DeviceType):
    """
    sync_to_cuda must not make device submissions that are still in flight appear finished.

    CUDA signals are not ordered with device submissions. If CUDA signaled the same fence that
    tracks device submissions, a signal on an idle CUDA stream would advance it past a long
    running submission.
    """
    if device_type == spy.DeviceType.cuda:
        pytest.skip("Not tested with CUDA device")
    if device_type == spy.DeviceType.metal:
        pytest.skip("Not supported Metal device")
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed")

    device = helpers.get_torch_device(device_type)

    if not device.supports_cuda_interop:
        pytest.skip(f"CUDA interop is not supported on this device type {device_type}")

    kernel = device.create_compute_kernel(
        device.load_program("test_torch_interop.slang", ["busy_loop"])
    )
    result = device.create_buffer(size=32 * 4, usage=spy.BufferUsage.unordered_access)

    def submit_busy_loop(iterations: int) -> int:
        encoder = device.create_command_encoder()
        kernel.dispatch(
            thread_count=[32, 1, 1],
            command_encoder=encoder,
            iterations=iterations,
            result=result,
        )
        return device.submit_command_buffer(encoder.finish())

    # Find an iteration count for which the submission runs long enough to still be
    # in flight after the CUDA signal executed.
    target_seconds = 0.3
    max_iterations = 1 << 30
    iterations = 1 << 12
    while True:
        start = time.perf_counter()
        device.wait_for_submit(submit_busy_loop(iterations))
        elapsed = time.perf_counter() - start
        if elapsed >= target_seconds:
            break
        if iterations >= max_iterations:
            pytest.skip("Could not create a long running submission")
        scale = min(64, max(2, int(target_seconds / max(elapsed, 1e-4))))
        iterations = min(max_iterations, iterations * scale)

    submit_id = submit_busy_loop(iterations)

    # Signal from CUDA on its (idle) stream and wait until the signal executed.
    device.sync_to_cuda()
    torch.cuda.synchronize()

    assert not device.is_submit_finished(submit_id)

    device.wait_for_submit(submit_id)
    assert device.is_submit_finished(submit_id)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
