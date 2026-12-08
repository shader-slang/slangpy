# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import pytest
import numpy as np

import slangpy as spy
from slangpy.reflection import CoopVecType, ScalarType
from slangpy.testing import helpers

MODULE_SOURCE = r"""
float sum(CoopVec<half, 4> x)
{
    float s = 0;
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        s += float(x[i]);
    return s;
}

CoopVec<half, 4> scale(CoopVec<half, 4> x, half factor)
{
    return x * factor;
}

void scale_out(CoopVec<float, 8> x, float factor, out CoopVec<float, 8> result)
{
    result = x * factor;
}

void scale_inout(inout CoopVec<float, 4> x, float factor)
{
    x = x * factor;
}

CoopVec<T, 4> add_generic<T : __BuiltinFloatingPointType>(CoopVec<T, 4> a, CoopVec<T, 4> b)
{
    return a + b;
}

CoopVec<half, 4> mat_mul(CoopVec<half, 4> x, ByteAddressBuffer matrix)
{
    return coopVecMatMul<half, 4, 4>(
        x,
        CoopVecComponentType::Float16,
        matrix,
        0,
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::RowMajor,
        false,
        4 * sizeof(half)
    );
}

[Differentiable]
float sum_squares(CoopVec<float, 4> x)
{
    float s = 0;
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        s += x[i] * x[i];
    return s;
}

[Differentiable]
CoopVec<float, 4> square(CoopVec<float, 4> x)
{
    return x * x;
}

[Differentiable]
void square_out(CoopVec<float, 4> x, out CoopVec<float, 4> result)
{
    result = x * x;
}

// coopVecMatMul is not differentiable, so the matrix multiply provides its own backward
// derivative: dx = transpose(M) * dy.
CoopVec<half, 4> to_half(CoopVec<float, 4> v)
{
    CoopVec<half, 4> r;
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        r[i] = half(v[i]);
    return r;
}

CoopVec<float, 4> to_float(CoopVec<half, 4> v)
{
    CoopVec<float, 4> r;
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        r[i] = float(v[i]);
    return r;
}

CoopVec<half, 4> mat_mul_optimal(CoopVec<half, 4> x, ByteAddressBuffer matrix)
{
    return coopVecMatMul<half, 4, 4>(
        x,
        CoopVecComponentType::Float16,
        matrix,
        0,
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal,
        false,
        0
    );
}

CoopVec<half, 4> mat_mul_optimal_transposed(CoopVec<half, 4> x, ByteAddressBuffer matrix)
{
    return coopVecMatMul<half, 4, 4>(
        x,
        CoopVecComponentType::Float16,
        matrix,
        0,
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal,
        true,
        0
    );
}

[BackwardDerivative(diff_mat_mul_bwd)]
CoopVec<float, 4> diff_mat_mul(CoopVec<float, 4> x, ByteAddressBuffer matrix)
{
    return to_float(mat_mul_optimal(to_half(x), matrix));
}

void diff_mat_mul_bwd(inout DifferentialPair<CoopVec<float, 4>> x, ByteAddressBuffer matrix, CoopVec<float, 4> dy)
{
    x = diffPair(x.p, to_float(mat_mul_optimal_transposed(to_half(dy), matrix)));
}
"""


def get_module(device_type: spy.DeviceType) -> spy.Module:
    if device_type == spy.DeviceType.cuda:
        pytest.skip(
            "CUDA supports cooperative vectors only in OptiX pipelines, not in compute kernels"
        )
    device = helpers.get_device(device_type)
    if not device.has_feature(spy.Feature.cooperative_vector):
        pytest.skip("Device does not support cooperative vector")
    return helpers.create_module(device, MODULE_SOURCE)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_reflection(device_type: spy.DeviceType):
    module = get_module(device_type)

    concrete = module.layout.find_type_by_name("CoopVec<half,4>")
    assert isinstance(concrete, CoopVecType)
    assert concrete.num_elements == 4
    assert isinstance(concrete.element_type, ScalarType)
    assert concrete.slang_scalar_type == spy.TypeReflection.ScalarType.float16
    assert concrete.shape.as_tuple() == (4,)
    assert not concrete.is_generic

    generic = module.layout.find_function_by_name("add_generic").parameters[0].type
    assert isinstance(generic, CoopVecType)
    assert generic.num_elements == 4
    assert generic.is_generic


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_tensor_argument(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 4).astype(np.float16)
    result = module.sum(spy.Tensor.from_numpy(module.device, x))

    assert result.shape.as_tuple() == (16,)
    assert np.allclose(result.to_numpy(), x.astype(np.float32).sum(axis=1), rtol=1e-3)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_tensor_argument_batched(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(3, 5, 4).astype(np.float16)
    result = module.sum(spy.Tensor.from_numpy(module.device, x))

    assert result.shape.as_tuple() == (3, 5)
    assert np.allclose(result.to_numpy(), x.astype(np.float32).sum(axis=2), rtol=1e-3)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_return_value(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 4).astype(np.float16)
    result = module.scale(spy.Tensor.from_numpy(module.device, x), 2.0)

    assert isinstance(result, spy.Tensor)
    assert result.shape.as_tuple() == (16, 4)
    assert result.dtype.full_name == "half"
    assert np.allclose(result.to_numpy(), x * 2)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_numpy(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 4).astype(np.float16)
    result = module.sum(x)
    assert np.allclose(result.to_numpy(), x.astype(np.float32).sum(axis=1), rtol=1e-3)

    result = module.scale(x, 2.0, _result="numpy")
    assert isinstance(result, np.ndarray)
    assert result.shape == (16, 4)
    assert np.allclose(result, x * 2)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_out_parameter(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 8).astype(np.float32)
    result = spy.Tensor.empty(module.device, shape=(16, 8), dtype="float")
    module.scale_out(spy.Tensor.from_numpy(module.device, x), 3.0, result)

    assert np.allclose(result.to_numpy(), x * 3)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_inout_parameter(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 4).astype(np.float32)
    tensor = spy.Tensor.from_numpy(module.device, x)
    module.scale_inout(tensor, 0.5)

    assert np.allclose(tensor.to_numpy(), x * 0.5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_generic_element_type(device_type: spy.DeviceType):
    module = get_module(device_type)

    a = np.random.rand(16, 4).astype(np.float32)
    b = np.random.rand(16, 4).astype(np.float32)
    result = module.add_generic(
        spy.Tensor.from_numpy(module.device, a), spy.Tensor.from_numpy(module.device, b)
    )

    assert result.shape.as_tuple() == (16, 4)
    assert result.dtype.full_name == "float"
    assert np.allclose(result.to_numpy(), a + b)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_trailing_dim_mismatch(device_type: spy.DeviceType):
    module = get_module(device_type)

    # The innermost dimension (2) does not match the CoopVec lane count (4).
    x = np.random.rand(16, 2).astype(np.float16)
    with pytest.raises(ValueError, match="does not match expected shape"):
        module.sum(spy.Tensor.from_numpy(module.device, x))


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_element_type_mismatch(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = np.random.rand(16, 4).astype(np.float32)
    with pytest.raises(Exception):
        module.sum(spy.Tensor.from_numpy(module.device, x))


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_mat_mul(device_type: spy.DeviceType):
    module = get_module(device_type)
    device = module.device

    matrix = (np.random.rand(4, 4) - 0.5).astype(np.float16)
    x = (np.random.rand(32, 4) - 0.5).astype(np.float16)
    matrix_buffer = device.create_buffer(data=matrix, usage=spy.BufferUsage.shader_resource)

    result = module.mat_mul(spy.Tensor.from_numpy(device, x), matrix_buffer)

    expected = x.astype(np.float32) @ matrix.astype(np.float32).T
    assert result.shape.as_tuple() == (32, 4)
    assert np.allclose(result.to_numpy(), expected, atol=1e-2)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_backward_scalar_result(device_type: spy.DeviceType):
    module = get_module(device_type)
    device = module.device

    x = np.random.rand(16, 4).astype(np.float32)
    dy = np.random.rand(16).astype(np.float32)
    x_tensor = spy.Tensor.from_numpy(device, x).with_grads(zero=True)
    result = spy.Tensor.empty(device, shape=(16,), dtype="float").with_grads()
    result.grad.copy_from_numpy(dy)

    module.sum_squares.bwds(x_tensor, result)

    assert np.allclose(x_tensor.grad.to_numpy(), 2 * x * dy[:, None], rtol=1e-5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_backward_coopvec_result(device_type: spy.DeviceType):
    module = get_module(device_type)
    device = module.device

    x = np.random.rand(16, 4).astype(np.float32)
    dy = np.random.rand(16, 4).astype(np.float32)
    x_tensor = spy.Tensor.from_numpy(device, x).with_grads(zero=True)
    result = spy.Tensor.empty(device, shape=(16, 4), dtype="float").with_grads()
    result.grad.copy_from_numpy(dy)

    module.square.bwds(x_tensor, result)

    assert np.allclose(x_tensor.grad.to_numpy(), 2 * x * dy, rtol=1e-5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_backward_out_parameter(device_type: spy.DeviceType):
    module = get_module(device_type)
    device = module.device

    x = np.random.rand(16, 4).astype(np.float32)
    dy = np.random.rand(16, 4).astype(np.float32)
    x_tensor = spy.Tensor.from_numpy(device, x).with_grads(zero=True)
    result = spy.Tensor.empty(device, shape=(16, 4), dtype="float").with_grads()
    result.grad.copy_from_numpy(dy)

    module.square_out.bwds(x_tensor, result)

    assert np.allclose(x_tensor.grad.to_numpy(), 2 * x * dy, rtol=1e-5)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_backward_mat_mul(device_type: spy.DeviceType):
    module = get_module(device_type)
    device = module.device

    matrix = (np.random.rand(4, 4) - 0.5).astype(np.float16)
    layout = spy.CoopVecMatrixLayout.training_optimal
    size = device.get_coop_vec_matrix_size(4, 4, layout, spy.DataType.float16)
    converted = np.zeros(size // 2, dtype=np.float16)
    device.convert_coop_vec_matrix(
        converted, matrix, dst_layout=layout, src_layout=spy.CoopVecMatrixLayout.row_major
    )
    matrix_buffer = device.create_buffer(data=converted, usage=spy.BufferUsage.shader_resource)

    x = (np.random.rand(32, 4) - 0.5).astype(np.float32)
    dy = (np.random.rand(32, 4) - 0.5).astype(np.float32)
    x_tensor = spy.Tensor.from_numpy(device, x).with_grads(zero=True)
    result = spy.Tensor.empty(device, shape=(32, 4), dtype="float").with_grads()

    module.diff_mat_mul(x_tensor, matrix_buffer, _result=result)
    expected = x.astype(np.float16).astype(np.float32) @ matrix.astype(np.float32).T
    assert np.allclose(result.to_numpy(), expected, atol=1e-2)

    result.grad.copy_from_numpy(dy)
    module.diff_mat_mul.bwds(x_tensor, matrix_buffer, result)

    # Row-vector form of dx = transpose(M) * dy.
    expected_grad = dy.astype(np.float16).astype(np.float32) @ matrix.astype(np.float32)
    assert np.allclose(x_tensor.grad.to_numpy(), expected_grad, atol=1e-2)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
