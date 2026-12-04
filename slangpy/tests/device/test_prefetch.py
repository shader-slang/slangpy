# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import gc
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pytest

import slangpy as spy
from slangpy.testing import helpers
from slangpy.testing.helpers import test_id  # type: ignore (pytest fixture)

# TODO: Due to a bug in "Apple clang", the exception binding in nanobind
# raises RuntimeError instead of SlangCompileError
SlangCompileError = RuntimeError if sys.platform == "darwin" else spy.SlangCompileError

COMPUTE_SOURCE = """
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID) { }
"""

# Produces Slang warning 30081 (implicit conversion from float to int).
WARNING_SOURCE = """
int convert(float a) { int b = a; return b; }
"""


def make_large_source(groups: int) -> str:
    """Module that takes the Slang front end a while to check, to keep the background thread busy."""
    parts = ["interface IShape { float area(); }"]
    for i in range(groups):
        parts.append(
            f"""
struct S{i} : IShape {{ float a; float3 c; float area() {{ return a * c.x + {i}.0; }} }}
[Differentiable] float f{i}(float x, float y) {{ return sin(x) * cos(y) + x * {i}.0; }}
float g{i}<T : IShape>(T v) {{ return v.area(); }}
"""
        )
    return "\n".join(parts)


def create_device(device_type: spy.DeviceType, **kwargs: Any) -> spy.Device:
    """Create a new device, as prefetching is only possible until a device's slang session is first used."""
    return spy.Device(
        type=device_type,
        compiler_options={"include_paths": [Path(__file__).parent]},
        label=f"prefetch-{device_type.name}",
        **kwargs,
    )


@pytest.fixture(autouse=True)
def collect_devices() -> Iterator[None]:
    """
    Release closed devices right after each test. The functional API creates reference cycles that keep a device
    alive until the next garbage collection, and a lingering D3D12 device makes creating later test devices fail.
    """
    yield
    gc.collect()


class CapturedMessages(spy.LoggerOutput):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def write(self, level: spy.LogLevel, name: str, msg: str) -> None:
        self.messages.append(msg)


@pytest.fixture
def log_messages() -> Iterator[list[str]]:
    output = CapturedMessages()
    logger = spy.Logger.get()
    logger.add_output(output)
    try:
        yield output.messages
    finally:
        logger.remove_output(output)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_module(device_type: spy.DeviceType):
    device = create_device(device_type)
    try:
        assert device.is_prefetching()
        device.prefetch_module("test_shader_foo.slang")

        # Loading ends prefetching and returns a working module.
        module = device.load_module("test_shader_foo.slang")
        assert not device.is_prefetching()
        assert len(module.entry_points) == 4
        assert module.entry_point("main_b").layout.compute_thread_group_size == [16, 8, 1]
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_modules_in_device_desc(device_type: spy.DeviceType):
    device = create_device(device_type, prefetch_modules=["test_shader_foo.slang"])
    try:
        device.wait_for_prefetch()
        assert not device.is_prefetching()
        module = device.load_module("test_shader_foo.slang")
        assert len(module.entry_points) == 4
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_module_from_source(test_id: str, device_type: spy.DeviceType):
    device = create_device(device_type)
    try:
        name = f"prefetch_from_source_{test_id}"
        device.prefetch_module_from_source(name, COMPUTE_SOURCE)
        device.wait_for_prefetch()

        # The background thread loaded the module into the Slang session: loading the same name with
        # different source is rejected, just as if the module had been loaded directly.
        with pytest.raises(SlangCompileError, match="38202"):
            device.load_module_from_source(name, COMPUTE_SOURCE.replace("1, 1, 1", "2, 2, 1"))

        module = device.load_module_from_source(name, COMPUTE_SOURCE)
        assert module.name == name
        assert module.entry_point("main").layout.compute_thread_group_size == [1, 1, 1]
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_session_use_ends_prefetching(test_id: str, device_type: spy.DeviceType):
    device = create_device(device_type)
    try:
        # Accessing the session object does not use Slang, loading a module through it does.
        session = device.slang_session
        assert len(session.desc.compiler_options.include_paths) > 0
        assert device.is_prefetching()
        session.load_module_from_source(f"prefetch_session_use_{test_id}", COMPUTE_SOURCE)
        assert not device.is_prefetching()
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_create_session_ends_prefetching(
    test_id: str, device_type: spy.DeviceType, log_messages: list[str]
):
    device = create_device(device_type)
    try:
        name = f"prefetch_create_session_{test_id}"
        device.prefetch_module_from_source(name, COMPUTE_SOURCE)
        session = device.create_slang_session(
            compiler_options={
                "include_paths": device.slang_session.desc.compiler_options.include_paths
            },
        )
        # All sessions share the device's Slang global session, so creating one ends prefetching.
        assert not device.is_prefetching()
        device.prefetch_module("test_shader_foo.slang")
        assert sum("Ignoring prefetch" in m for m in log_messages) == 1
        assert session.load_module("test_shader_foo.slang")

        # The request made before creating the session was still loaded by the default session.
        with pytest.raises(SlangCompileError, match="38202"):
            device.load_module_from_source(name, COMPUTE_SOURCE.replace("1, 1, 1", "2, 2, 1"))
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_after_worker_idle(
    test_id: str, device_type: spy.DeviceType, log_messages: list[str]
):
    """
    The background thread waits for further requests after it runs out of them.
    """
    logger = spy.Logger.get()
    old_level = logger.level
    logger.level = spy.LogLevel.debug
    device = create_device(device_type)
    try:
        names = [f"prefetch_restart_{test_id}_{i}" for i in range(2)]
        device.prefetch_module_from_source(names[0], COMPUTE_SOURCE)
        # Let the background thread finish its request and go idle.
        deadline = time.perf_counter() + 30.0
        while not any(names[0] in m and "Prefetched" in m for m in log_messages):
            assert time.perf_counter() < deadline
            time.sleep(0.01)
        time.sleep(0.05)

        assert device.is_prefetching()
        device.prefetch_module_from_source(names[1], COMPUTE_SOURCE)
        device.wait_for_prefetch()
        for name in names:
            assert any(name in m and "Prefetched" in m for m in log_messages)
            with pytest.raises(SlangCompileError, match="38202"):
                device.load_module_from_source(name, COMPUTE_SOURCE.replace("1, 1, 1", "2, 2, 1"))
    finally:
        logger.level = old_level
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_with_hot_reload(device_type: spy.DeviceType):
    device = create_device(device_type, enable_hot_reload=True)
    try:
        # Recreating sessions while prefetching ends prefetching first.
        device.prefetch_module("test_shader_foo.slang")
        device.reload_all_programs()
        assert not device.is_prefetching()

        module = device.load_module("test_shader_foo.slang")
        program = device.link_program([module], [module.entry_point("main_a")])
        kernel = device.create_compute_kernel(program)
        device.reload_all_programs()
        assert module.entry_point("main_b").layout.compute_thread_group_size == [16, 8, 1]
        assert kernel is not None
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_after_first_use_is_ignored(
    test_id: str, device_type: spy.DeviceType, log_messages: list[str]
):
    device = create_device(device_type)
    try:
        device.load_module_from_source(f"prefetch_late_a_{test_id}", COMPUTE_SOURCE)
        device.prefetch_module_from_source(f"prefetch_late_b_{test_id}", COMPUTE_SOURCE)
        device.prefetch_module_from_source(f"prefetch_late_c_{test_id}", COMPUTE_SOURCE)
        assert not device.is_prefetching()
        # Warned once, and the request was ignored (the module still loads normally).
        assert sum("Ignoring prefetch" in m for m in log_messages) == 1
        assert device.load_module_from_source(f"prefetch_late_b_{test_id}", COMPUTE_SOURCE)
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_reports_warnings_once(
    test_id: str, device_type: spy.DeviceType, log_messages: list[str]
):
    device = create_device(device_type)
    try:
        name = f"prefetch_warning_{test_id}"
        device.prefetch_module_from_source(name, WARNING_SOURCE)
        device.wait_for_prefetch()
        assert device.load_module_from_source(name, WARNING_SOURCE) is not None
        assert sum("30081" in m for m in log_messages) == 1
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_compile_error(test_id: str, device_type: spy.DeviceType):
    device = create_device(device_type)
    try:
        name = f"prefetch_compile_error_{test_id}"
        # Prefetching does not raise, the error is reported by the load.
        device.prefetch_module_from_source(name, "bar")
        device.prefetch_module("does_not_exist.slang")
        device.wait_for_prefetch()

        with pytest.raises(SlangCompileError, match="unexpected end of file, expected identifier"):
            device.load_module_from_source(name, "bar")
        with pytest.raises(Exception, match='Failed to load slang module "does_not_exist.slang"'):
            device.load_module("does_not_exist.slang")
    finally:
        device.close()


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_writes_module_cache(device_type: spy.DeviceType, tmpdir: str):
    device = create_device(
        device_type, module_cache_path=str(tmpdir), prefetch_modules=["test_module_cache"]
    )
    try:
        device.wait_for_prefetch()
    finally:
        # Closing flushes pending cache writes. The module was never loaded on the main thread,
        # so the cache file can only have been written by the background thread.
        device.close()
    assert len(list(Path(tmpdir).rglob("test_module_cache.slang-module"))) == 1


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_prefetch_while_using_device(
    test_id: str, device_type: spy.DeviceType, log_messages: list[str]
):
    """
    Use the device for work that does not need Slang while modules load in the background, then use them.

    With debug logging, the background thread logs through a Python logger output, which needs the GIL.
    The main thread must release the GIL while waiting for the background thread, or this deadlocks.
    """
    logger = spy.Logger.get()
    old_level = logger.level
    logger.level = spy.LogLevel.debug
    device = create_device(device_type)
    try:
        source = make_large_source(20)
        names = [f"prefetch_busy_{test_id}_{i}" for i in range(3)]
        for name in names:
            device.prefetch_module_from_source(name, source)
        device.prefetch_module("slangpy")

        # Resource creation and transfers do not use Slang and run concurrently with prefetching.
        data = np.arange(1024, dtype=np.float32)
        end = time.perf_counter() + 0.3
        while time.perf_counter() < end:
            buffer = device.create_buffer(
                size=data.nbytes, usage=spy.BufferUsage.shader_resource, data=data
            )
            assert np.array_equal(buffer.to_numpy().view(np.float32), data)

        for name in names:
            assert device.load_module_from_source(name, source).layout.find_type_by_name("S7")

        # The functional API works on top of the prefetched slangpy module.
        module = spy.Module.load_from_source(
            device, f"prefetch_busy_main_{test_id}", "float add(float a, float b) { return a + b; }"
        )
        result = module.add(spy.Tensor.from_numpy(device, data), 1.0)
        assert np.allclose(result.to_numpy(), data + 1)
    finally:
        logger.level = old_level
        device.close()

    assert any("Prefetched slang module" in m for m in log_messages)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_close_device_while_prefetching(test_id: str, device_type: spy.DeviceType):
    device = create_device(device_type)
    source = make_large_source(20)
    for i in range(8):
        device.prefetch_module_from_source(f"prefetch_close_{test_id}_{i}", source)
    # Closing discards pending requests and waits only for the one in flight.
    start = time.perf_counter()
    device.close()
    assert time.perf_counter() - start < 10.0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
