// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
module slangpy;

// Disable warning 30856 for the entire slangpy module.
// warning[E30856]: the extension is non-standard and may not work as intended because the generic parameter 'X' is
// not referenced by extension target type 'Y'
// The vectorization and type conversion extensions rely on this pattern throughout the module.
#pragma warning(disable: 30856)

__include "vectorize.slang";
__include "core.slang";
__include "randfloatarg.slang";
__include "wanghasharg.slang";
__include "threadidarg.slang";
__include "callidarg.slang";
__include "atomics.slang";
__include "staticarray.slang";
__include "tensorcommon.slang";
__include "tensor.slang";
__include "difftensor.slang";
__include "primaltensor.slang";
__include "tensor_indices_generated.slang";
//__include "tensor_indices_each.slang";
__include "gridarg.slang";
__include "callshape.slang";
