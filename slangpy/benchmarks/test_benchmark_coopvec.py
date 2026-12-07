# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Benchmarks for cooperative vector matrix multiplication.

Evaluates a small MLP (fully connected layers with ReLU) per thread using raw compute
kernels, so results can be compared between backends (e.g. Vulkan vs. D3D12).
"""

import pytest
import numpy as np

import slangpy as spy
from slangpy.testing import helpers
from slangpy.testing.benchmark import BenchmarkComputeKernel

THREAD_COUNT = 1 << 20
LAYER_COUNT = 4
VERIFY_COUNT = 256
MATRIX_ALIGNMENT = 128

MLP_SOURCE = r"""
static const uint WIDTH = {width};
static const uint LAYER_COUNT = {layer_count};
static const uint WEIGHTS_LAYER_STRIDE = {weights_layer_stride};
static const uint MATRIX_STRIDE = {matrix_stride};
static const CoopVecMatrixLayout LAYOUT = CoopVecMatrixLayout::{layout};

ByteAddressBuffer weights;
ByteAddressBuffer biases;
RWStructuredBuffer<float> result;

[shader("compute")]
[numthreads(64, 1, 1)]
void compute_main(uint3 tid: SV_DispatchThreadID)
{{
    uint index = tid.x;

    // Element loops are unrolled: dynamic indexing into CoopVec is very slow on Vulkan
    // (~20x slower overall at width 64/128).

    CoopVec<half, WIDTH> x;
    [ForceUnroll]
    for (uint i = 0; i < WIDTH; ++i)
        x[i] = half(float((index * 7 + i * 13) % 64) / 64.0 - 0.5);

    for (uint layer = 0; layer < LAYER_COUNT; ++layer)
    {{
        x = coopVecMatMulAdd<half, WIDTH>(
            x,
            CoopVecComponentType::Float16,
            weights,
            layer * WEIGHTS_LAYER_STRIDE,
            CoopVecComponentType::Float16,
            biases,
            layer * WIDTH * sizeof(half),
            CoopVecComponentType::Float16,
            LAYOUT,
            false,
            MATRIX_STRIDE
        );
        if (layer + 1 < LAYER_COUNT)
            x = max(x, CoopVec<half, WIDTH>(half(0)));
    }}

    float sum = 0;
    [ForceUnroll]
    for (uint i = 0; i < WIDTH; ++i)
        sum += float(x[i]);
    result[index] = sum;
}}
"""

LAYOUTS = {
    "row_major": (spy.CoopVecMatrixLayout.row_major, "RowMajor"),
    "inferencing_optimal": (spy.CoopVecMatrixLayout.inferencing_optimal, "InferencingOptimal"),
}


def mlp_reference(weights: list[np.ndarray], biases: list[np.ndarray], count: int) -> np.ndarray:
    width = weights[0].shape[0]
    index = np.arange(count)[:, None]
    i = np.arange(width)[None, :]
    x = (((index * 7 + i * 13) % 64) / 64.0 - 0.5).astype(np.float16)
    for layer, (w, b) in enumerate(zip(weights, biases)):
        y = x.astype(np.float32) @ w.astype(np.float32).T + b.astype(np.float32)
        x = y.astype(np.float16)
        if layer + 1 < len(weights):
            x = np.maximum(x, np.float16(0))
    return x.astype(np.float32).sum(axis=1)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
@pytest.mark.parametrize("width", [32, 64, 128])
@pytest.mark.parametrize("layout", list(LAYOUTS.keys()))
def test_coopvec_mlp_raw(
    device_type: spy.DeviceType,
    width: int,
    layout: str,
    benchmark_compute_kernel: BenchmarkComputeKernel,
):
    if device_type == spy.DeviceType.cuda:
        pytest.skip(
            "CUDA supports cooperative vectors only in OptiX pipelines, not in compute kernels"
        )
    device = helpers.get_device(device_type)
    if not device.has_feature(spy.Feature.cooperative_vector):
        pytest.skip("Device does not support cooperative vector")

    matrix_layout, slang_layout = LAYOUTS[layout]

    # Generate weights (row-major, rows = outputs) and biases for each layer.
    rng = np.random.default_rng(123)
    weights = [
        (rng.standard_normal((width, width)) / np.sqrt(width)).astype(np.float16)
        for _ in range(LAYER_COUNT)
    ]
    biases = [(rng.standard_normal(width) * 0.1).astype(np.float16) for _ in range(LAYER_COUNT)]

    # Convert weights to the target layout and pack all layers into one buffer.
    matrix_size = device.get_coop_vec_matrix_size(
        width, width, matrix_layout, spy.DataType.float16
    )
    layer_stride = (matrix_size + MATRIX_ALIGNMENT - 1) // MATRIX_ALIGNMENT * MATRIX_ALIGNMENT
    packed_weights = np.zeros(layer_stride * LAYER_COUNT, dtype=np.uint8)
    for layer, w in enumerate(weights):
        dst = np.zeros(matrix_size // 2, dtype=np.float16)
        device.convert_coop_vec_matrix(
            dst, w, dst_layout=matrix_layout, src_layout=spy.CoopVecMatrixLayout.row_major
        )
        packed_weights[layer * layer_stride : layer * layer_stride + matrix_size] = dst.view(
            np.uint8
        )

    weights_buffer = device.create_buffer(
        data=packed_weights, usage=spy.BufferUsage.shader_resource
    )
    biases_buffer = device.create_buffer(
        data=np.concatenate(biases), usage=spy.BufferUsage.shader_resource
    )
    result_buffer = device.create_buffer(
        element_count=THREAD_COUNT, struct_size=4, usage=spy.BufferUsage.unordered_access
    )

    source = MLP_SOURCE.format(
        width=width,
        layer_count=LAYER_COUNT,
        weights_layer_stride=layer_stride,
        matrix_stride=width * 2 if matrix_layout == spy.CoopVecMatrixLayout.row_major else 0,
        layout=slang_layout,
    )
    module = device.load_module_from_source(f"benchmark_coopvec_mlp_{width}_{layout}", source)
    program = device.link_program([module], [module.entry_point("compute_main")])
    kernel = device.create_compute_kernel(program)

    benchmark_compute_kernel(
        device,
        kernel,
        spy.uint3(THREAD_COUNT, 1, 1),
        vars={"weights": weights_buffer, "biases": biases_buffer, "result": result_buffer},
    )

    result = result_buffer.to_numpy().view(np.float32)[:VERIFY_COUNT]
    expected = mlp_reference(weights, biases, VERIFY_COUNT)
    assert np.allclose(result, expected, rtol=0.02, atol=0.1)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
