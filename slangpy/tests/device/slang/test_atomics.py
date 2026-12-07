# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import numpy as np

import slangpy as spy
from slangpy.testing import helpers


ELEMENT_COUNT = 1024

UINT64_MIN = np.iinfo(np.uint64).min
UINT64_MAX = np.iinfo(np.uint64).max
INT64_MIN = np.iinfo(np.int64).min
INT64_MAX = np.iinfo(np.int64).max


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_f16(device_type: spy.DeviceType):
    if device_type == spy.DeviceType.vulkan:
        pytest.skip("InterlockedAddF16 atomic extension not yet supported by NVidia")
    if device_type in [spy.DeviceType.metal, spy.DeviceType.cuda]:
        pytest.skip("InterlockedAddF16 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.rand(ELEMENT_COUNT).astype(np.float16)

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_f16",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(2,), dtype=np.float16)},
        },
    )

    expected = [np.sum(data), np.sum(-data)]
    result = ctx.buffers["result"].to_numpy().view(np.float16).flatten()
    assert np.allclose(result, expected, atol=5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_f16x2(device_type: spy.DeviceType):
    if device_type in [
        spy.DeviceType.vulkan,
        spy.DeviceType.metal,
        spy.DeviceType.cuda,
    ]:
        pytest.skip("_NvInterlockedAddFp16x2 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.rand(ELEMENT_COUNT, 2).astype(np.float16)

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_f16x2",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(4,), dtype=np.float16)},
        },
    )

    expected = [*np.sum(data, axis=0), *np.sum(-data, axis=0)]
    result = ctx.buffers["result"].to_numpy().view(np.float16).flatten()
    # Every atomic add rounds to float16 (0.5 spacing near 512) in a nondeterministic order,
    # so the accumulated error regularly exceeds 4 (up to ~5.5 in simulated orderings).
    assert np.allclose(result, expected, atol=8)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_f16x2_exact(device_type: spy.DeviceType):
    if device_type in [
        spy.DeviceType.vulkan,
        spy.DeviceType.metal,
        spy.DeviceType.cuda,
    ]:
        pytest.skip("_NvInterlockedAddFp16x2 not supported")

    device = helpers.get_device(device_type)

    # Every partial sum of these values is exactly representable in float16,
    # so the result is independent of the order and any lost add is detected.
    data = np.tile(np.array([0.25, 0.5], dtype=np.float16), (ELEMENT_COUNT, 1))

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_f16x2",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(4,), dtype=np.float16)},
        },
    )

    expected = np.array([256, 512, -256, -512], dtype=np.float16)
    result = ctx.buffers["result"].to_numpy().view(np.float16).flatten()
    assert np.array_equal(result, expected)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_f32(device_type: spy.DeviceType):
    if device_type in [spy.DeviceType.metal, spy.DeviceType.cuda]:
        pytest.skip("InterlockedAddF32 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.rand(ELEMENT_COUNT).astype(np.float32)

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_f32",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(2,), dtype=np.float32)},
        },
    )

    expected = [np.sum(data), np.sum(-data)]
    result = ctx.buffers["result"].to_numpy().view(np.float32).flatten()
    assert np.allclose(result, expected, atol=2)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_u64(device_type: spy.DeviceType):
    if device_type in [spy.DeviceType.metal, spy.DeviceType.cuda]:
        pytest.skip("InterlockedAdd64 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.randint(low=UINT64_MIN, high=UINT64_MAX, size=ELEMENT_COUNT, dtype=np.uint64)

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_u64",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(2,), dtype=np.uint64)},
        },
    )

    expected = [np.sum(data), np.sum(UINT64_MAX - data)]
    result = ctx.buffers["result"].to_numpy().view(np.uint64).flatten()
    assert np.all(result == expected)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_buffer_add_i64(device_type: spy.DeviceType):
    if device_type in [spy.DeviceType.metal, spy.DeviceType.cuda]:
        pytest.skip("InterlockedAddI64 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.randint(low=INT64_MIN, high=INT64_MAX, size=ELEMENT_COUNT, dtype=np.int64)

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point="test_buffer_add_i64",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
            "result": {"data": np.zeros(shape=(2,), dtype=np.int64)},
        },
    )

    expected = [np.sum(data), np.sum(-data)]
    result = ctx.buffers["result"].to_numpy().view(np.int64).flatten()
    assert np.all(result == expected)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_texture_add_f32(device_type: spy.DeviceType, dimension: int):
    if device_type in [spy.DeviceType.metal, spy.DeviceType.cuda]:
        pytest.skip("InterlockedAddF32 not supported")

    device = helpers.get_device(device_type)

    np.random.seed(123)
    data = np.random.rand(ELEMENT_COUNT).astype(np.float32)

    types = [
        spy.TextureType.texture_1d,
        spy.TextureType.texture_2d,
        spy.TextureType.texture_3d,
    ]

    # The shader accumulates into the texture, so it must start out zeroed.
    # Texture memory is not zero-initialized when created without initial data.
    texture = device.create_texture(
        format=spy.Format.r32_float,
        type=types[dimension - 1],
        width=2,
        height=2 if dimension > 1 else 1,
        depth=2 if dimension > 2 else 1,
        usage=spy.TextureUsage.unordered_access,
        data=np.zeros([2] * dimension, dtype=np.float32),
    )

    ctx = helpers.dispatch_compute(
        device=device,
        path="test_atomics.slang",
        entry_point=f"test_texture_add_f32_{dimension}d",
        thread_count=[ELEMENT_COUNT, 1, 1],
        buffers={
            "data": {"data": data},
        },
        textures={"result": texture},
    )

    expected = [np.sum(data), np.sum(-data)]
    texture_data = ctx.textures["result"].to_numpy().view(np.float32)
    top_left = tuple([0] * dimension)
    bottom_right = tuple([1] * dimension)
    result = [texture_data[top_left], texture_data[bottom_right]]
    assert np.allclose(result, expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
