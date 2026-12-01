// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

StructuredBuffer<float> a;
StructuredBuffer<float> b;
RWStructuredBuffer<float> c;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID)
{
    c[tid.x] = a[tid.x] + b[tid.x];
}

[shader("compute")]
[numthreads(32, 1, 1)]
void busy_loop(uint3 tid: SV_DispatchThreadID, uniform uint iterations, uniform RWStructuredBuffer<uint> result)
{
    uint value = tid.x;
    for (uint i = 0; i < iterations; i++)
        value = value * 1664525u + 1013904223u;
    result[tid.x] = value;
}
