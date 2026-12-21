# Replace fence-based completion tracking with per-queue submission IDs

This ExecPlan is a living document. The sections Progress, Surprises and Discoveries, Decision Log, and Outcomes and Retrospective must be kept up to date as work proceeds.

This plan follows `.agents/PLANS.md` from the repository root.

## Purpose / Big Picture

SlangPy needs to know when the GPU has finished a piece of submitted work, so that results can be read back, profiler timestamps resolved, and resources reused. Today it finds that out through a "fence": an object modelled on a Vulkan or Direct3D 12 timeline semaphore, which holds a 64-bit counter that the GPU raises when work finishes. Only Direct3D 12, Vulkan and Metal have such an object. The CUDA, WebGPU and CPU backends of slang-rhi (the graphics abstraction library that SlangPy wraps, vendored at `external/slang-rhi`) emulate it, and the emulation is wrong: on CUDA a submission is reported finished the moment it is queued. The design discussion is slang-rhi issue 1047, "Proposal: per-queue submission IDs as the core completion model; make IFence an optional, native-only feature".

After this change every slang-rhi command queue hands out a number for each submission (a "submission ID"), can report the highest ID for which all work has finished, and can block until a given ID has finished. SlangPy uses that directly. Fences remain only where the graphics API has them natively and are advertised through two new feature flags.

A user can see it working in three ways. In slang-rhi, the new test cases named `submission-id-*` pass on every backend. In SlangPy, `device.is_submit_finished(id)` on a CUDA device no longer returns true for work that is still running, and `device.submit_command_buffer(...)` returns IDs that come straight from the queue. And `device.has_feature(spy.Feature.fence)` is true on Direct3D 12, Vulkan and Metal and false elsewhere.

The work spans two git repositories that must change together: slang-rhi (a git submodule checked out at `external/slang-rhi`) and SlangPy (this repository). Both use a branch named `dev/skallweit/submission-ids`, so that continuous integration can run on both before the design is committed to.

## Progress

- [x] (2026-12-18) Read slang-rhi issue 1047 and all seven backend queue implementations; posted a review comment on the issue with six specification fixes.
- [x] (2026-12-18) Created branch `dev/skallweit/submission-ids` in SlangPy and in `external/slang-rhi`.
- [x] (2026-12-18) Wrote this plan.
- [x] (2026-12-18) Milestone 1: submission ID API in slang-rhi on all backends, debug layer, tests (`tests/test-submission-id.cpp`), documentation (`docs/api.md`). Built and tested on Windows for CPU, CUDA, D3D11, D3D12, Vulkan and WebGPU. Metal is written but was never compiled.
- [x] (2026-12-18) Milestone 2: SlangPy completion tracking uses submission IDs. Full Python suite passes.
- [x] (2026-12-18) Milestone 3: `Feature::Fence` and `Feature::SharedFence` added; emulated fences removed from CPU, CUDA and WebGPU; slang-rhi tests and examples, and SlangPy tests, gated or migrated.
- [ ] Milestone 4 (completed: full local validation in both repositories and pre-commit in both; remaining: commit in the submodule, commit in SlangPy, push both branches, watch CI for Metal, Linux and macOS).

## Surprises and Discoveries

- Observation: the CUDA queue is not conservative when submissions go to different CUDA streams. Submissions on the queue's own stream record no completion event; submissions on another stream do. `updateFence` in `external/slang-rhi/src/cuda/cuda-command.cpp` raises the finished ID to that of any completed event, so earlier event-less submissions on the own stream are reported finished while they may still run.
  Evidence: read from the code, not reproduced. Fixed as part of Milestone 1 by recording an event on the own stream before switching to another stream.

- Observation: the CUDA queue assigns one ID per command buffer and none to a submit without command buffers; Metal's first submission gets ID 2 because its counters start at 1; Direct3D 12's `waitOnHost` consumes an ID.
  Evidence: `cuda-command.cpp` submit loop, `metal-command.cpp` `init`, `d3d12-command.cpp` `waitOnHost`.

- Observation: the multi-stream bug is real. The test `submission-id-cuda-multi-stream` fails when the fix (recording an event on the queue's stream before a submit to another stream) is disabled, and passes with it.
  Evidence: with the fix disabled, `CHECK(completedId < slowId)` fails with values `29 < 28`. The test needs a stream created with the non-blocking flag; a blocking stream implicitly synchronises with the default stream, so the short work never finishes first.

- Observation: on Direct3D 11 and WebGPU, a marker issued after `waitOnHost` is not immediately reported complete, so `waitOnHost` itself has to raise the finished ID.
  Evidence: `submission-id-wait-on-host.d3d11` failed with `214 >= 219` until `waitOnHost` advanced `m_lastFinishedID`.

- Observation: timing-based "not completed early" tests need a workload well above the wait granularity. A first version calibrated to 20 ms was dominated by one-time kernel loading on CUDA and by the 1 ms sleep granularity on Direct3D 11, and produced false failures. The final test warms up first and calibrates to 100 ms.
  Evidence: debug output showed `cuStreamQuery` correctly returning success for work that had in fact finished.

- Observation: 41 slang-rhi test cases (all ray tracing related) fail on the development machine with and without this change.
  Evidence: the set of failing test names is identical between the base commit `d29c45d3` and the modified tree.

## Decision Log

- Decision: `ICommandQueue::submit` gains a second parameter `uint64_t* outSubmissionID` with default `nullptr`, instead of a field in `SubmitDesc`.
  Rationale: `SubmitDesc` is an input value that callers may reuse; an output field in it is easy to misuse. A defaulted pointer keeps every existing call compiling.
  Date/Author: 2026-12-18, Claude with skallweit.

- Decision: one ID per `submit` call, including calls with no command buffers. IDs are strictly increasing per queue but may skip values. ID 0 is never handed out and counts as always complete.
  Rationale: SlangPy performs submits without command buffers for CUDA synchronisation. Skipping is allowed because Direct3D 12's `waitOnHost` and failed submits consume IDs, and requiring dense IDs would force riskier restructuring for no benefit to callers.
  Date/Author: 2026-12-18, Claude.

- Decision: a backend may report completion late but never early, and may create its completion marker lazily when someone asks.
  Rationale: Direct3D 11, WebGPU and CUDA's default stream have no cheap per-submission completion signal. A marker placed at the end of the queue when first asked covers everything submitted before it, so it is correct and costs nothing on the submit path.
  Date/Author: 2026-12-18, Claude.

- Decision: `getCompletedSubmissionID` and `waitForSubmission` are safe to call from any thread, concurrently with each other and with a `submit` on another thread. `submit` itself stays externally synchronised per queue, as it is today. The two new methods never retire command buffers or run deferred deletes.
  Rationale: no backend has a thread-safe `submit` today, and making it so is out of scope. Keeping the new methods free of side effects on queue bookkeeping is what makes them safe.
  Date/Author: 2026-12-18, Claude.

- Decision: waiting on an ID greater than the last submitted one returns `SLANG_E_INVALID_ARG`.
  Rationale: it would otherwise hang forever, and it is always a caller bug.
  Date/Author: 2026-12-18, Claude.

- Decision: on this branch the emulated fences on CPU, CUDA and WebGPU are removed outright in Milestone 3, without the one-release deprecation period the issue proposes.
  Rationale: the branch exists to prove the end state on CI in both repositories. Milestones 1 and 2 are additive and can be merged first if a deprecation period is wanted; Milestone 3 is a separate commit in each repository so it can be dropped or delayed.
  Date/Author: 2026-12-18, Claude. To be confirmed by skallweit.

- Decision: SlangPy keeps two shared fences for CUDA interop on Direct3D 12 and Vulkan devices, created only when interop is enabled.
  Rationale: for the CUDA stream to wait for device work, CUDA must import an object from the device API; a host-side submission ID cannot do that. Both fences are native, so they are unaffected by the removal of emulated fences.
  Date/Author: 2026-12-18, Claude.

- Decision: the debug layer does not print a validation error when `waitForSubmission` is given an ID that was not submitted; it only forwards the `SLANG_E_INVALID_ARG` result.
  Rationale: the test harness turns every debug-layer error into a test failure, and the return code already identifies the problem.
  Date/Author: 2026-12-18, Claude.

- Decision: Direct3D 12 keeps consuming an ID in `waitOnHost`, and a failed Direct3D 12 or Metal submit may consume an ID.
  Rationale: IDs are specified as not consecutive, and signalling a fresh value in `waitOnHost` also covers work that reached the native queue without going through `submit`.
  Date/Author: 2026-12-18, Claude.

- Decision: the slang-rhi examples `examples/autodiff` and `examples/particles` use submission IDs for their delayed readbacks instead of fences.
  Rationale: they only needed to know when a submission had finished, and this makes them work on every backend. The particles readback is now also enabled on Direct3D 11; that path was not run.
  Date/Author: 2026-12-18, Claude.

- Decision: `sgl::Fence` checks `Feature::fence` (and `Feature::shared_fence` for shared fences) in its constructor and throws a descriptive error.
  Rationale: otherwise the user only sees a generic "not available" result from slang-rhi.
  Date/Author: 2026-12-18, Claude.

- Decision (2026-12-21, supersedes the any-thread decision above): after review of slang-rhi PR 1048 the branch was squashed to `a0e17115` with a narrower threading contract. `getCompletedSubmissionID` and `waitForSubmission` may be called from any thread on D3D12, Vulkan, Metal, CUDA and CPU; on D3D11 and WebGPU they must be externally synchronized with all other use of the device, and slang-rhi has no queue mutex there. The public names use `ID` instead of `Id`. SlangPy needed only the rename: `Device::is_submit_finished` and `Device::wait_for_submit` are called on the thread that uses the device (the profiler calls them from `Profiler::tick`, not from its worker thread), and no binding releases the GIL around them.
  Rationale: D3D11 immediate contexts and WebGPU queues are not thread-safe, so a queue mutex alone could not make the queries safe.

## Outcomes and Retrospective

Milestones 1 to 3 are implemented and validated locally on Windows with an NVIDIA GPU. In slang-rhi, the 54 `submission-id-*` test cases pass on CPU, CUDA, D3D11, D3D12, Vulkan and WebGPU, repeatedly, and the full suite shows no failures beyond the 41 that already fail on the base commit. In SlangPy, the Python suite reports 6673 passed, 706 skipped, 7 xfailed, and the C++ unit tests report 324 passed. Pre-commit passes in both repositories.

What remains unproven: the Metal backend was edited without being compiled, including the change of its ID counters from starting at 1 to starting at 0; Linux and macOS were not built; behaviour after device loss on Direct3D 12 (the `UINT64_MAX` check) and after a failed Metal command buffer was not exercised. `docs/generated/api.rst` in SlangPy was not regenerated. CI on the pushed branches is the next source of evidence.

## Context and Orientation

SlangPy is a Python extension. Its C++ core lives in `src/sgl/` and wraps slang-rhi, whose sources are in `external/slang-rhi`. slang-rhi's public interface is the single header `external/slang-rhi/include/slang-rhi.h`. Each backend implements that interface in its own directory under `external/slang-rhi/src/`: `d3d12`, `vulkan`, `metal`, `cuda`, `wgpu` (WebGPU), `cpu` and `d3d11`. A wrapper in `external/slang-rhi/src/debug-layer/` validates arguments and forwards to the real backend.

A "command queue" (`ICommandQueue`) accepts recorded GPU work through `submit(const SubmitDesc&)`. `SubmitDesc` lists command buffers, fences to wait on before running, fences to signal afterwards, and optionally a CUDA stream. A "CUDA stream" is CUDA's own ordered queue of work; work on one stream runs in order, work on different streams is unordered. `waitOnHost()` blocks until everything submitted has finished.

Four backends already count submissions internally. Their `CommandQueueImpl` classes hold `m_lastSubmittedID` and `m_lastFinishedID`, used to recycle command buffers and to delay destruction of resources until the GPU no longer uses them. The finished value comes from an `ID3D12Fence` named `m_trackingFence` on Direct3D 12, a Vulkan timeline semaphore named `m_trackingSemaphore`, an `MTLSharedEvent` named `m_trackingEvent` on Metal, and a list of `CUevent` objects named `m_submitEvents` on CUDA. The CPU and Direct3D 11 backends have only `m_lastSubmittedID`. WebGPU has no counter at all.

On the SlangPy side, `src/sgl/device/device.cpp` creates `m_global_fence` during device initialisation. `Device::submit_command_buffers` appends that fence to the signal list of every submit and returns the value it will be signalled with as the "submit ID". `Device::is_submit_finished(id)` compares against the fence's current value and `Device::wait_for_submit(id)` waits on the fence. The profiler in `src/sgl/utils/profiler.cpp` polls `is_submit_finished` to know when GPU timestamps can be read. When CUDA interop is enabled on a Direct3D 12 or Vulkan device, `m_global_fence` is additionally imported into CUDA (class `cuda::ExternalSemaphore` in `src/sgl/device/cuda_utils.h`) so that `Device::sync_to_device` can make a CUDA stream wait for device work, and a second fence `m_cuda_to_device_fence` does the opposite direction in `Device::sync_to_cuda`. The public class `sgl::Fence` (`src/sgl/device/fence.h`, bound to Python in `src/slangpy_ext/device/fence.cpp`) exposes fences to users.

## Plan of Work

### Milestone 1: submission IDs in slang-rhi

In `external/slang-rhi/include/slang-rhi.h`, change the pure virtual `submit` in `ICommandQueue` to take `uint64_t* outSubmissionID = nullptr` as a second parameter, give the inline `submit(ICommandBuffer*)` helper the same optional parameter, and append two pure virtual methods after `getTimestampCalibration`: `getCompletedSubmissionID(uint64_t* outId)` and `waitForSubmission(uint64_t id, uint64_t timeout)`. Document the rules from the Decision Log in comments above them: one ID per submit, strictly increasing, 0 never used, completion reported in order and never early, timeout in nanoseconds with `kTimeoutInfinite` allowed and 0 meaning poll, `SLANG_E_TIME_OUT` on timeout, `SLANG_E_INVALID_ARG` for an ID not yet submitted.

Then update every backend's `CommandQueueImpl` header and source. In all of them the submitted counter becomes `std::atomic<uint64_t>`, and the ID is written to `outSubmissionID` only when the submit succeeds.

Direct3D 12 (`src/d3d12/d3d12-command.{h,cpp}`): `getCompletedSubmissionID` reads `m_trackingFence->GetCompletedValue()` without touching `m_lastFinishedID`. Direct3D reports `UINT64_MAX` once the device is removed, so return `SLANG_FAIL` in that case. `waitForSubmission` creates its own event handle per call, registers it with `SetEventOnCompletion`, and waits with the timeout converted to milliseconds rounded up; it must not use the shared `m_globalWaitHandle`.

Vulkan (`src/vulkan/vk-command.{h,cpp}`): `getCompletedSubmissionID` calls `vkGetSemaphoreCounterValue` into a local variable. `waitForSubmission` calls `vkWaitSemaphores` on `m_trackingSemaphore`, mapping `VK_TIMEOUT` to `SLANG_E_TIME_OUT` and reporting other errors the way `DeviceImpl::waitForFences` in `vk-device.cpp` does.

Metal (`src/metal/metal-command.{h,cpp}`): start both counters at 0 and drop the initial `setSignaledValue`. `getCompletedSubmissionID` reads `m_trackingEvent->signaledValue()`. `waitForSubmission` registers a notification on `m_trackingEvent` for the ID with a listener created per call and waits on a dispatch semaphore with the timeout, the same pattern `waitOnHost` uses. This backend cannot be built on the Windows development machine; CI is its first test.

CUDA (`src/cuda/cuda-command.{h,cpp}`): assign a single ID per `submit` call, after all its command buffers were handed to CUDA, and also for submits without command buffers and for submits made while the stream is being captured into a CUDA graph (those get an ID but no event and no in-flight tracking, as nothing runs at submit time). Before a submit that goes to a stream other than the queue's own `m_stream`, if there are event-less submissions outstanding on `m_stream`, record an event on `m_stream` for them first; this is the fix for the multi-stream discovery above. Completed events go to a pool instead of being destroyed, so that a thread can block on an event handle without holding the queue mutex. All tracking state is changed under `m_mutex`. `getCompletedSubmissionID` enters the CUDA context, takes the mutex, polls events, falls back to `cuStreamQuery(m_stream)` when no events are outstanding, and if work is still outstanding and no event covers the last submitted ID, records one at the end of `m_stream`. `waitForSubmission` does the same and then, while the ID is not finished, synchronises on the oldest outstanding event outside the lock (infinite timeout) or polls with a short sleep (finite timeout).

WebGPU (`src/wgpu/wgpu-command.{h,cpp}`): add submitted and finished counters and a mutex-protected list of markers. A marker is a `wgpuQueueOnSubmittedWorkDone` future tagged with the last submitted ID at the time it was requested; its callback sets a flag. `getCompletedSubmissionID` creates a marker if work is outstanding and none covers the last submitted ID, lets WebGPU process events, and advances the finished counter over completed markers in order. `waitForSubmission` waits on the covering marker's future with the timeout.

CPU (`src/cpu/cpu-command.{h,cpp}`): work runs inside `submit`, so the completed ID equals the last submitted ID and waiting returns immediately.

Direct3D 11 (`src/d3d11/d3d11-command.{h,cpp}`): add a mutex and a list of markers, each an `ID3D11Query` of type `D3D11_QUERY_EVENT` tagged with a submission ID. Take the mutex in `submit`, since Direct3D 11's immediate context is not thread-safe. Polling and waiting follow the WebGPU pattern, with `GetData` as the poll.

Debug layer (`src/debug-layer/debug-command-queue.{h,cpp}`): forward the new parameter and methods, rejecting a null `outId`.

Tests: add `external/slang-rhi/tests/test-submission-id.cpp`, register it in `external/slang-rhi/CMakeLists.txt` next to `tests/test-fence.cpp`. Cases: IDs start above 0 and increase, including for a submit without command buffers; after `waitForSubmission(id, kTimeoutInfinite)` the completed ID is at least `id` and the work's effect is visible in a read-back buffer; waiting with timeout 0 on a finished ID succeeds; waiting on `lastId + 1` returns `SLANG_E_INVALID_ARG`; `waitOnHost` leaves the completed ID at or above every ID handed out; polling from a second thread while the main thread submits never sees the completed ID decrease or exceed the last ID handed out. Update `external/slang-rhi/docs/api.md` with the new methods.

### Milestone 2: SlangPy uses submission IDs

In `src/sgl/device/device.cpp`, `Device::submit_command_buffers` passes a `uint64_t` to `m_rhi_graphics_queue->submit` and returns it; the global fence is no longer added to the signal list. `Device::is_submit_finished` calls `getCompletedSubmissionID` and `Device::wait_for_submit` calls `waitForSubmission` with `rhi::kTimeoutInfinite`. Rename `m_global_fence` and `m_cuda_semaphore` to `m_device_to_cuda_fence` and `m_device_to_cuda_semaphore` in `device.h` and `device.cpp`, create them only inside the `enable_cuda_interop` branch, and keep `sync_to_device` and `sync_to_cuda` otherwise as they are. Update the doc comments of `is_submit_finished` and `wait_for_submit` in `device.h`, regenerate nothing by hand in `src/slangpy_ext/py_doc.h` unless the build requires it.

In `slangpy/tests/device/test_device.py`, `test_cuda_interop_submit_ids` currently asserts the exact distance between two IDs; change it to assert ordering. Add a test that runs on all default device types: submit a clear, check the ID is positive and larger than the previous one, wait for it, and assert `is_submit_finished`. Add a changelog entry in `docs/changelog.rst`.

### Milestone 3: fences as an optional feature

In `slang-rhi.h` add `Fence` (name `"fence"`) and `SharedFence` (name `"shared-fence"`) to the `SLANG_RHI_FEATURES` list. Report both on Direct3D 12 and Vulkan and `Fence` only on Metal, where each backend fills its feature list during device initialisation. Delete the fence implementations of the CPU, CUDA and WebGPU backends, so that `createFence` and `waitForFences` fall back to the base `Device` implementation returning `SLANG_E_NOT_AVAILABLE`, and make their `submit` return `SLANG_E_NOT_AVAILABLE` when `waitFenceCount` or `signalFenceCount` is non-zero. Make the debug layer print a clear message for both cases. Restrict the fence test cases and any other test or example that uses fences to devices that report the feature. Update `docs/api.md`.

In SlangPy, add `fence` and `shared_fence` to the `Feature` enum in `src/sgl/device/types.h` (and its string table), and make `slangpy/tests/device/test_device_api.py::test_free_create_fence` skip when the device lacks the feature.

### Milestone 4: validation and hand-off

Build and test both repositories as described below, run `pre-commit run --all-files` in SlangPy, then commit in the submodule first and in SlangPy second (the SlangPy commit records the new submodule commit) and push both branches so that CI runs.

## Concrete Steps

All commands are for Windows with PowerShell or Git Bash. The slang-rhi checkout has its own build directory.

    cd external/slang-rhi
    cmake --preset default
    cmake --build build --config Debug
    ./build/Debug/slang-rhi-tests -tc="submission-id*"
    ./build/Debug/slang-rhi-tests

Then SlangPy, from the repository root:

    cmake --preset windows-msvc
    cmake --build --preset windows-msvc-debug
    pytest slangpy/tests/device/test_device.py -v
    pytest slangpy/tests -n auto --maxprocesses=4
    python tools/ci.py unit-test-cpp
    pre-commit run --all-files

## Validation and Acceptance

In slang-rhi, every `submission-id-*` test case passes on each backend available on the machine, and the existing suite passes with no new failures compared to the base commit `d29c45d3`. In SlangPy, the full Python test suite passes, including the new submit ID test on every default device type and the CUDA interop tests. On a CUDA device, a submit ID is not reported finished before `wait_for_submit` returns for long-running work. Metal and Linux are validated by CI after the push.

## Idempotence and Recovery

All edits are ordinary source changes on dedicated branches; re-running builds and tests is safe. Each milestone is one commit per repository, so a milestone can be reverted on its own. If Milestone 3 has to be dropped, revert its commit in both repositories; Milestones 1 and 2 do not depend on it. The submodule must be committed and pushed before the SlangPy commit that references it, otherwise CI cannot fetch the submodule commit.

## Artifacts and Notes

None yet.

## Interfaces and Dependencies

At the end of Milestone 1, `rhi::ICommandQueue` in `external/slang-rhi/include/slang-rhi.h` contains:

    virtual SLANG_NO_THROW Result SLANG_MCALL submit(const SubmitDesc& desc, uint64_t* outSubmissionID = nullptr) = 0;
    virtual SLANG_NO_THROW Result SLANG_MCALL getCompletedSubmissionID(uint64_t* outId) = 0;
    virtual SLANG_NO_THROW Result SLANG_MCALL waitForSubmission(uint64_t id, uint64_t timeout) = 0;

At the end of Milestone 2, `sgl::Device` keeps its public signatures `uint64_t submit_command_buffers(...)`, `bool is_submit_finished(uint64_t id)` and `void wait_for_submit(uint64_t id)`; only their implementation changes. At the end of Milestone 3, `rhi::Feature::Fence`, `rhi::Feature::SharedFence`, `sgl::Feature::fence` and `sgl::Feature::shared_fence` exist. No new third-party dependency is introduced.
