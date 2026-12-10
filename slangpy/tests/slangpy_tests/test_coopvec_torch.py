# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
Tests for passing torch tensors to CoopVec parameters and returning CoopVec values as
torch tensors in the functional API.
"""

import sys

import pytest

torch = pytest.importorskip("torch")

import slangpy as spy
from slangpy.testing import helpers

pytestmark = pytest.mark.skipif(sys.platform == "darwin", reason="Torch tests require CUDA")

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

[Differentiable]
CoopVec<float, 4> square(CoopVec<float, 4> x)
{
    return x * x;
}
"""


def get_module(device_type: spy.DeviceType) -> spy.Module:
    if device_type == spy.DeviceType.cuda:
        pytest.skip(
            "CUDA supports cooperative vectors only in OptiX pipelines, not in compute kernels"
        )
    device = helpers.get_torch_device(device_type)
    if not device.has_feature(spy.Feature.cooperative_vector):
        pytest.skip("Device does not support cooperative vector")
    return helpers.create_module(device, MODULE_SOURCE)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_argument(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = torch.rand((3, 5, 4), dtype=torch.float16, device="cuda")
    result = module.sum(x)

    assert isinstance(result, torch.Tensor)
    assert result.shape == (3, 5)
    assert torch.allclose(result, x.float().sum(dim=2), rtol=1e-3)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_return_value(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = torch.rand((16, 4), dtype=torch.float16, device="cuda")
    result = module.scale(x, 2.0)

    assert isinstance(result, torch.Tensor)
    assert result.shape == (16, 4)
    assert result.dtype == torch.float16
    assert torch.allclose(result, x * 2)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_out_parameter(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = torch.rand((16, 8), dtype=torch.float32, device="cuda")
    result = torch.zeros((16, 8), dtype=torch.float32, device="cuda")
    module.scale_out(x, 3.0, result)

    assert torch.allclose(result, x * 3)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_trailing_dim_mismatch(device_type: spy.DeviceType):
    module = get_module(device_type)

    # The innermost dimension (2) does not match the CoopVec lane count (4).
    x = torch.rand((16, 2), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="does not match expected shape"):
        module.sum(x)


@pytest.mark.parametrize("device_type", helpers.DEFAULT_DEVICE_TYPES)
def test_torch_autograd(device_type: spy.DeviceType):
    module = get_module(device_type)

    x = torch.rand((16, 4), dtype=torch.float32, device="cuda", requires_grad=True)
    y = module.square(x)
    assert y.shape == (16, 4)
    assert torch.allclose(y, x * x)

    dy = torch.rand((16, 4), dtype=torch.float32, device="cuda")
    y.backward(dy)

    assert x.grad is not None
    assert torch.allclose(x.grad, 2 * x * dy, rtol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
