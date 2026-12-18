# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception


from typing import Any, Optional, Sequence
from slangpy import DataType, BufferUsage, TypeReflection
import torch
import torch.nn

from slangpy.core.native import (
    CallContext,
    NativeTorchTensorMarshall,
    NativeTorchTensorDiffPair,
)
from slangpy.bindings.marshall import ReturnContext
from slangpy.bindings.typeregistry import PYTHON_SIGNATURES, PYTHON_TYPES
from slangpy.bindings import BindContext, BoundVariable, CodeGenBlock
from slangpy.builtin.tensor import is_nested_array
from slangpy import Buffer, ShaderObject, ShaderCursor
from slangpy.reflection.reflectiontypes import (
    SlangProgramLayout,
    SlangType,
    ScalarType,
    VectorType,
    MatrixType,
    CoopVecType,
    TensorType,
    TensorAccess,
    DiffTensorViewType,
    UnknownType,
)
from slangpy.reflection.lookup import innermost_type
import slangpy.builtin.tensorcommon as spytc

ST = TypeReflection.ScalarType
_torch_to_scalar_type = {
    torch.int8: ST.int8,
    torch.int16: ST.int16,
    torch.int32: ST.int32,
    torch.int64: ST.int64,
    torch.uint8: ST.uint8,
    torch.uint16: ST.uint16,
    torch.uint32: ST.uint32,
    torch.uint64: ST.uint64,
    torch.float16: ST.float16,
    torch.bfloat16: ST.bfloat16,
    torch.float32: ST.float32,
    torch.float64: ST.float64,
    torch.bool: ST.bool,
}
_scalar_type_to_torch = {y: x for x, y in _torch_to_scalar_type.items()}
_torch_to_data_type = {
    torch.int8: DataType.int8,
    torch.int16: DataType.int16,
    torch.int32: DataType.int32,
    torch.int64: DataType.int64,
    torch.uint8: DataType.uint8,
    torch.uint16: DataType.uint16,
    torch.uint32: DataType.uint32,
    torch.uint64: DataType.uint64,
    torch.float16: DataType.float16,
    torch.bfloat16: DataType.bfloat16,
    torch.float32: DataType.float32,
    torch.float64: DataType.float64,
    torch.bool: DataType.bool,
}

ShapeCompatibility = tuple[Optional[int], ...]


def _shape_compatibility(shape: Sequence[int]) -> ShapeCompatibility:
    """Classify dimensions without retaining resolution-dependent extents."""
    return tuple(size if 1 <= size <= 4 else None for size in shape)


def _slang_dtype_to_torch(slang_dtype: SlangType) -> Optional["torch.dtype"]:
    if isinstance(slang_dtype, ScalarType):
        return _scalar_type_to_torch.get(slang_dtype.slang_scalar_type)
    return None


def _torch_dtype_to_slang(
    torch_dtype: "torch.dtype", layout: SlangProgramLayout
) -> Optional[SlangType]:
    scalar_type = _torch_to_scalar_type.get(torch_dtype)
    if scalar_type is None:
        return None
    return layout.scalar_type(scalar_type)


def get_storage(context: CallContext, element_count: int, struct_size: int) -> Buffer:
    return context.device.create_buffer(
        size=element_count * struct_size,
        struct_size=struct_size,
        usage=BufferUsage.shared | BufferUsage.unordered_access | BufferUsage.shader_resource,
    )


class TorchTensorMarshall(NativeTorchTensorMarshall):
    """
    Marshall for raw torch.Tensor objects (not wrapped in TensorRef).

    Inherits from NativeTorchTensorMarshall which provides:
    - Fast native get_shape via TorchBridge
    - Native write_shader_cursor_pre_dispatch for CUDA tensors

    This class adds:
    - Type resolution for binding
    - Code generation for kernels
    - Shader object building
    """

    def __init__(
        self,
        layout: SlangProgramLayout,
        torch_dtype: torch.dtype,
        slang_dtype: SlangType,
        dims: int,
        shape_compatibility: Optional[ShapeCompatibility],
        d_in: Optional["TorchTensorMarshall"],
        d_out: Optional["TorchTensorMarshall"],
    ):
        # Validate element type
        dtype = innermost_type(slang_dtype)
        can_convert = (
            is_nested_array(slang_dtype)
            or isinstance(slang_dtype, ScalarType)
            or isinstance(slang_dtype, VectorType)
            or isinstance(slang_dtype, MatrixType)
            or isinstance(slang_dtype, CoopVecType)
        )
        if not can_convert or len(slang_dtype.shape) > 2:
            raise ValueError(f"Torch tensors do not support data type {slang_dtype.full_name}")

        full_dims = dims + len(slang_dtype.shape)

        # Determine writability and tensor type
        # Note: writable=True here signals that the tensor CAN be written to.
        # Actual copy-back decisions are made in C++ (ensure_binding_info_cached)
        # based on the Slang parameter's type and access mode.
        writable = True
        has_derivatives = d_in is not None or d_out is not None

        # Get the slang tensor type
        slang_type = layout.tensor_type(
            element_type=dtype,
            dims=full_dims,
            access=TensorAccess.read_write if writable else TensorAccess.read,
            tensor_kind=TensorType.diff_tensor if has_derivatives else TensorType.tensor,
        )

        if not slang_type:
            raise ValueError(
                f"Failed to find tensor type to contain element {dtype.full_name}. "
                f"If using differentiable tensors, this can imply that the element type "
                f"does not support both the IDifferentiable and IAtomicAddable interfaces."
            )

        # Store for Python-side use
        self._layout = layout
        self._torch_dtype = torch_dtype
        self._slang_dtype = slang_dtype
        self._shape_compatibility = shape_compatibility

        # Initialize base class (sets d_in, d_out, dims, writable etc in C++)
        super().__init__(
            dims=full_dims,
            writable=writable,
            slang_type=slang_type,
            slang_element_type=dtype,
            element_layout=dtype.buffer_layout.reflection,
            d_in=d_in,
            d_out=d_out,
        )

    @property
    def layout(self) -> SlangProgramLayout:
        return self._layout

    @property
    def torch_dtype(self) -> torch.dtype:
        return self._torch_dtype

    @property
    def slang_dtype(self) -> SlangType:
        return self._slang_dtype

    def __repr__(self) -> str:
        return f"TorchTensor[dtype={self.slang_element_type.full_name}, dims={self.dims}, writable={self.writable}]"

    @property
    def has_derivative(self) -> bool:
        return self.d_in is not None or self.d_out is not None

    @property
    def is_writable(self) -> bool:
        return self.writable

    def resolve_types(self, context: BindContext, bound_type: SlangType):
        """Resolve types during binding phase."""
        if isinstance(bound_type, DiffTensorViewType):
            return self._resolve_difftensorview(context, bound_type)
        if isinstance(bound_type, (VectorType, MatrixType)):
            target_shape = bound_type.shape.as_tuple()
            if not self._matches_trailing_shape(target_shape):
                return []
        return spytc.resolve_types(self, context, bound_type)

    def _matches_trailing_shape(self, target_shape: tuple[int, ...]) -> bool:
        """Check that a concrete vector or matrix fits the source tensor."""
        if self._shape_compatibility is None:
            return True
        if len(target_shape) > len(self._shape_compatibility):
            return False
        return self._shape_compatibility[-len(target_shape) :] == target_shape

    def _resolve_difftensorview(self, context: BindContext, bound_type: DiffTensorViewType):
        """Resolve DiffTensorView types for torch tensors."""
        dtv_element = bound_type.dtype

        # If DiffTensorView has generic type (Unknown), use tensor's element type
        if isinstance(dtv_element, UnknownType) or dtv_element.is_generic:
            resolved_element = self.slang_element_type
        else:
            resolved_element = dtv_element

        dtv_type = self._layout.difftensorview_type(resolved_element)
        if dtv_type is None:
            raise ValueError(f"DiffTensorView<{resolved_element.full_name}> not found")
        return [dtv_type]

    def reduce_type(self, context: BindContext, dimensions: int):
        """Reduce tensor type by consuming dimensions."""
        return spytc.reduce_type(self, context, dimensions)

    def resolve_dimensionality(
        self,
        context: BindContext,
        binding: BoundVariable,
        vector_target_type: SlangType,
    ):
        """Resolve dimensionality during vectorization."""
        return spytc.resolve_dimensionality(self, context, binding, vector_target_type)

    def can_direct_bind(self, binding: BoundVariable) -> bool:
        return spytc.can_direct_bind(self, binding)

    def gen_calldata(self, cgb: CodeGenBlock, context: BindContext, binding: BoundVariable):
        """Generate call data code for the kernel."""
        return spytc.gen_calldata(self, cgb, context, binding)

    def gen_trampoline_load(
        self, cgb: CodeGenBlock, binding: BoundVariable, data_name: str, value_name: str
    ) -> bool:
        return spytc.gen_trampoline_load(self, cgb, binding, data_name, value_name)

    def gen_trampoline_store(
        self, cgb: CodeGenBlock, binding: BoundVariable, data_name: str, value_name: str
    ) -> bool:
        return spytc.gen_trampoline_store(self, cgb, binding, data_name, value_name)

    def build_shader_object(self, context: BindContext, data: torch.Tensor) -> ShaderObject:
        """Build shader object for dispatch."""
        so = context.device.create_shader_object(self.slang_type.uniform_layout.reflection)
        cursor = ShaderCursor(so)

        if not self.has_derivative:
            # Simple case - just write the tensor uniforms
            cursor.write(self._get_tensor_uniforms(data))
        else:
            # Differentiated case - not yet supported for raw tensors
            raise NotImplementedError("Gradient support for raw torch.Tensor not yet implemented")

        return so

    def _get_tensor_uniforms(self, tensor: torch.Tensor) -> dict[str, Any]:
        """Extract uniform data from a torch tensor."""
        return {
            "_data": tensor.data_ptr(),
            "_shape": list(tensor.shape),
            "_strides": list(tensor.stride()),
            "_offset": 0,
        }


def create_torch_tensor_marshall(layout: SlangProgramLayout, value: Any):
    """Factory function for creating TorchTensorMarshall for raw torch.Tensor or TorchTensorDiffPair."""
    if isinstance(value, ReturnContext):
        slang_dtype = value.slang_type
        torch_dtype = _slang_dtype_to_torch(innermost_type(slang_dtype))
        if torch_dtype is None:
            raise ValueError(f"Unsupported slang type {value.slang_type}")
        return TorchTensorMarshall(
            layout,
            torch_dtype,
            slang_dtype,
            value.bind_context.call_dimensionality,
            None,
            None,
            None,
        )
    elif isinstance(value, NativeTorchTensorDiffPair):
        # DiffPair: create marshall with gradient support
        # Use primal tensor for type/shape info, grad tensor for derivative
        primal = value.primal
        grad = value.grad

        # Determine dtype from whichever tensor is available
        if primal is not None and not (isinstance(primal, type(None))):
            torch_dtype = primal.dtype
            dims = len(primal.shape)
            shape_compatibility = _shape_compatibility(primal.shape)
        elif grad is not None and not (isinstance(grad, type(None))):
            torch_dtype = grad.dtype
            dims = len(grad.shape)
            shape_compatibility = _shape_compatibility(grad.shape)
        else:
            raise ValueError("TorchTensorDiffPair must have at least primal or grad tensor")

        slang_dtype = _torch_dtype_to_slang(torch_dtype, layout)
        if slang_dtype is None:
            raise ValueError(f"Unsupported torch dtype {torch_dtype}")

        # Create the gradient marshall (same type as primal, used for d_out)
        # For backwards pass inputs: primal is read, grad is written (d_out)
        # For backwards pass outputs: grad is read (d_in)
        d_in = d_out = None
        if grad is not None:
            grad_marshall = TorchTensorMarshall(
                layout,
                torch_dtype,
                slang_dtype,
                dims,
                shape_compatibility,
                None,
                None,
            )
            if value.is_input:
                d_out = grad_marshall
            else:
                d_in = grad_marshall

        return TorchTensorMarshall(
            layout,
            torch_dtype,
            slang_dtype,
            dims,
            shape_compatibility,
            d_in,  # d_in - for reading gradients (output case)
            d_out,  # d_out - for writing gradients (input case)
        )
    elif isinstance(value, torch.Tensor):
        torch_dtype = value.dtype
        slang_dtype = _torch_dtype_to_slang(torch_dtype, layout)
        if slang_dtype is None:
            raise ValueError(f"Unsupported torch dtype {value.dtype}")
        # No gradient support for raw tensors yet
        return TorchTensorMarshall(
            layout,
            torch_dtype,
            slang_dtype,
            len(value.shape),
            _shape_compatibility(value.shape),
            None,
            None,
        )
    else:
        raise ValueError(f"Type {type(value)} is unsupported for torch.Tensor marshall")


def hash_torch_tensor(value: Any) -> str:
    raise ValueError(f"torch.Tensor should not need a hash key as it is native object")


def hash_torch_diff_pair(value: Any) -> str:
    raise ValueError(f"TorchTensorDiffPair should not need a hash key as it is native object")


# Register torch.Tensor handlers
PYTHON_TYPES[torch.Tensor] = create_torch_tensor_marshall
PYTHON_SIGNATURES[torch.Tensor] = hash_torch_tensor

# Register torch.nn.parameter.Parameter (subclass of torch.Tensor) with same handlers
PYTHON_TYPES[torch.nn.parameter.Parameter] = create_torch_tensor_marshall
PYTHON_SIGNATURES[torch.nn.parameter.Parameter] = hash_torch_tensor

# Register NativeTorchTensorDiffPair handlers (uses same factory as torch.Tensor)
PYTHON_TYPES[NativeTorchTensorDiffPair] = create_torch_tensor_marshall
PYTHON_SIGNATURES[NativeTorchTensorDiffPair] = hash_torch_diff_pair
