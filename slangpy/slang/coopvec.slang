// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

implementing slangpy;

// Cooperative vector (CoopVec<T, N>) support for tensors.
// A tensor of scalars loads and stores a CoopVec<T, N> from/to its innermost dimension,
// in the same way as vector<T, N>.

#define _SLANGPY_COOPVEC_LOAD                                                                                          \
    public void __slangpy_load<let N : int>(ContextND<D - 1> context, out CoopVec<T, N> value)                         \
    {                                                                                                                  \
        value = CoopVec<T, N>();                                                                                       \
        int idx[D];                                                                                                    \
        [ForceUnroll]                                                                                                  \
        for (int i = 0; i < D - 1; ++i)                                                                                \
            idx[i] = context.call_id[i];                                                                               \
        [ForceUnroll]                                                                                                  \
        for (int i = 0; i < N; i++) {                                                                                  \
            idx[D - 1] = i;                                                                                            \
            value[i] = this.load(idx);                                                                                 \
        }                                                                                                              \
    }

#define _SLANGPY_COOPVEC_STORE                                                                                         \
    public void __slangpy_store<let N : int>(ContextND<D - 1> context, in CoopVec<T, N> value)                         \
    {                                                                                                                  \
        int idx[D];                                                                                                    \
        [ForceUnroll]                                                                                                  \
        for (int i = 0; i < D - 1; ++i)                                                                                \
            idx[i] = context.call_id[i];                                                                               \
        [ForceUnroll]                                                                                                  \
        for (int i = 0; i < N; i++) {                                                                                  \
            idx[D - 1] = i;                                                                                            \
            this.store(idx, value[i]);                                                                                 \
        }                                                                                                              \
    }

public extension<T : __BuiltinArithmeticType, let D : int, TensorType : ITensor<T, D>> TensorType
{
    _SLANGPY_COOPVEC_LOAD
}

public extension<T : __BuiltinArithmeticType, let D : int, TensorType : IWTensor<T, D>> TensorType
{
    _SLANGPY_COOPVEC_STORE
}

public extension<T : __BuiltinArithmeticType, let D : int, TensorType : IRWTensor<T, D>> TensorType
{
    _SLANGPY_COOPVEC_LOAD
    _SLANGPY_COOPVEC_STORE
}
