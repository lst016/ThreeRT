# wgpu-hal 31.0.1, patched for ThreeRT

This is `wgpu-hal 31.0.1` from crates.io (MIT OR Apache-2.0, licenses beside this file) with local changes.

Acceleration structure updates incorporate the Metal refit and DX12 flag changes from
[gfx-rs/wgpu PR 11078](https://github.com/gfx-rs/wgpu/pull/11078) at
`b7aab93a1e613505b0e18eb57cd4714fadd4e08e`, MIT OR Apache-2.0.
The Vulkan HAL already supports update commands. See [the port notes](../wgpu-core/PATCH.md#in-place-acceleration-structure-updates).

The presentation patch adds
**hardware display-compositor timed presentation (`Surface::supports_timed_present` and `Queue::present_after`)**, paired
with `third_party/wgpu-core` and `third_party/wgpu` through `[patch.crates-io]` in `renderer/Cargo.toml`.

## Why

2x frame generation (`LiveCore` `frame_gen`) produces two display frames per rendered frame: the interpolated midpoint
frame $F_{k-0.5}$ and the rendered frame $F_k$. Presenting both back-to-back with a plain `presentDrawable:` flips
$F_{k-0.5}$ for a single refresh or drops it immediately, whereas pacing the second present on a CPU sleep timer or
mid-trace submission split is subject to OS scheduler wake-up jitter and GPU workload variance.

Native display compositors provide exact hardware scanout pacing relative to the previous drawable's actual physical
presentation timestamp:

- **Metal** (`src/metal/mod.rs`, `src/metal/surface.rs`): `MTLCommandBuffer::presentDrawable:afterMinimumDuration:`
  (and `MTLDrawable::presentAfterMinimumDuration:` when `presentsWithTransaction` is enabled) defers target scanout
  calculation into WindowServer / CoreAnimation DisplaySync until the preceding drawable's physical `presentedTime` is
  known, holding it on screen for at least `min_duration` across both ProMotion VRR and fixed-refresh panels when
  `CAMetalLayer.maximumDrawableCount >= 3`.
- **Vulkan** (`src/vulkan/swapchain/mod.rs`, `src/vulkan/swapchain/native.rs`, `src/vulkan/instance.rs`,
  `src/vulkan/mod.rs`): when the device has `VK_GOOGLE_display_timing` (31 enables it wherever the adapter has it) on a
  swapchain with at least 3 images, drains `vkGetPastPresentationTimingGOOGLE` to anchor in the display engine's own
  clock domain and populates `VkPresentTimeGOOGLE::desiredPresentTime` for each queued present.
- **Other backends** (`src/lib.rs`, `src/dynamic/surface.rs`, `src/dynamic/queue.rs`): default `supports_timed_present`
  to `false` and forward `present_after` to `present`, allowing callers to fall back cleanly to queue/timer pacing.

`present_after` takes the damage rectangles `present` takes since 31, and passes them on.

## Pipelines a driver cannot build

`vkCreateGraphicsPipelines` and `vkCreateComputePipelines` map `VK_ERROR_UNKNOWN` to `PipelineError::Linkage`
(`src/vulkan/mod.rs` `map_pipeline_build_err`, used in `src/vulkan/device.rs`) instead of `DeviceError::Unexpected`,
which wgpu-core answers by losing the device. The Adreno 740 (AYN Thor, driver 0676.53) logs "Failed to link shaders"
and answers `VK_ERROR_UNKNOWN` for a three.js physical material with clearcoat and about 20 or more unrolled point
lights (EdinburghRT's avatar with ray tracing off). With the change, the page gets an internal error for that one
pipeline (`webgpu/src/js.rs` reports it as a validation error, the scope three.js watches) and everything else keeps
drawing. Other results of pipeline creation still map as upstream.

## The compacted size of a BLAS on Adreno

`vkCmdCopyQueryPoolResults` writes a zero for `VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR` on the Adreno 740
(driver 0676.53), while `vkGetQueryPoolResults` has the right size. `Device::acceleration_structure_compact_size`
(`src/lib.rs`, `src/dynamic/device.rs`, `src/vulkan/device.rs`) asks for it on the host. wgpu-core calls it when the
buffer holds a zero. Backends without such a query answer `None`.

## One side of the triangles in a ray query

The ray flags that cull triangles facing away or facing the ray (`0x10`, `0x20`) work on Vulkan and DirectX 12. naga's
MSL writer passes over them. `cull_triangles` (`src/metal/device.rs`) adds `set_triangle_cull_mode` to the generated text,
after the last of the other parameters that naga sets from the flags. If a new version of naga writes that line in another
way, nothing is added, and `culling_rays_meet_the_chosen_side_of_an_instance` in `gpu/crates/rt-scene/tests/refit.rs`
fails on Metal.

`INSTANCE_BOTH_SIDES` (`src/lib.rs`) exempts an instance from both flags. All three APIs have such a bit, and
`wgpu_types::AccelerationStructureInstanceFlags` does not. It is bit 3 of that type here, which the three
`map_acceleration_structure_instance_flags` pass on.

## Bounded image acquisition on Windows

The Vulkan window host opts into `Surface::set_acquire_budget` after each configuration.
The native swapchain shares the budget across semaphore reuse, image acquisition and the
image availability fence. A timeout after acquisition retains the image index, suboptimal
flag and semaphore slot. The next attempt waits for the same fence. Teardown waits for
any outstanding signal before freeing synchronization resources. Other hosts keep their
existing wait budgets.

## The GPU's time on Metal

`metal::busy::ns()` (`src/metal/mod.rs`) adds up `GPUStartTime` to `GPUEndTime` of the command buffers a process submits,
overlaps once, from the completion handler that each one has (next section). Timestamp queries on Metal only work inside
passes, so there was no time for a whole frame (`webgpu/src/timing.rs`). ThreeRT's statistics (docs/STATS.md) read the
difference between two frames. Where other programs use the GPU as well, a buffer's time has in it what they took in
between.

## Fewer command buffers on Metal

wgpu-core opens an encoding for the transitions before each pass and one for the pass. Metal has no transitions, so half
of the command buffers of a frame were empty, and each costs the processor time at `commit` and in callbacks.

- A command buffer is made with the first command that is recorded (`src/metal/command.rs` `command_buffer`). An encoding
  without commands has none, and `CommandBuffer::raw` is `None`.
- `CommandEncoder::continue_encoding` (`src/lib.rs`, `src/dynamic/command.rs`) says that an encoding runs right after an
  earlier one of the same encoder. Metal then goes on in the same command buffer (except for passes that build or trace
  acceleration structures, which keep a command buffer of their own for the gate below). The later `CommandBuffer` is marked
  `continued`: it is not committed again and not counted. Other backends do nothing.

## Large upload buffers stay out of the card's memory

gpu-allocator's `CpuToGpu` takes memory that is the card's own and that the processor can write to, wherever there is some.
With resizable BAR that is all of the card's memory, so the source of each copy takes as much of it as the copy itself. A
page that wrote 1.1 GB of buffers before its first submit had 0 bytes left of an RTX 5070 Laptop's 8 GB for that moment,
and now and then an allocation failed. `create_buffer` (`src/vulkan/device.rs`) takes an upload buffer (`MAP_WRITE` and
`COPY_SRC`, nothing else) of 16 MiB or more from the computer's memory (`GpuToCpu`). Smaller ones, which are what a frame
writes while it runs, stay where they were: the copy out of them costs the GPU less. DirectX 12's upload heap is in the
computer's memory already.

## Failed command buffers on Metal

Upstream's completion handler sets the fence and never looks at `status` and `error`, and only the last command buffer
of a submission has one. A GPU reset therefore goes unnoticed and the application keeps submitting. macOS answers the
second reset with `Deny submissions/ignore app`, and on an M4 Max the process could then not be killed and the desktop
froze (six recorded runs, ray tracing in a web page).

- `src/metal/mod.rs` `commit`: every command buffer is committed here and records its end (`record_completion`) before
  its fence value is set.
- `src/metal/fault.rs` sorts the results. It has no Metal types; `rustc --edition 2021 --test src/metal/fault.rs` builds
  its tests, which need no GPU.
  - *Fatal* (timeout, page fault, refused by the kernel, internal, anything unknown): the device is lost, nothing more
    is committed, every wait returns.
  - *Interrupted* (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`: the system stopped the work to keep the
    display responsive): the device stays. The next submission waits until everything submitted has finished, so
    that a failure right behind the interruption is seen first. A command buffer that took more than a second is handled
    the same way. The public `MTLCommandBufferError` codes have no value for this case; the IOGPU name in the
    description is the only thing that tells it from a timeout.
  - *Suspended* (`MTLCommandBufferErrorNotPermitted`, an iOS app in the background): counted. The next submission waits
    here too.
- `src/metal/gate.rs`: command buffers that build or trace acceleration structures go one at a time. `submit` commits
  one, waits until everything submitted has ended, and commits the next only when nothing failed since the recording of
  that one began. Otherwise it and all later ones of the submission that build or trace are withheld
  (`GpuFaults::withheld`); all others are committed. So one failure costs at most one GPU reset: in the recorded runs
  the command buffers behind the hung one hung as well, 4 s later. The price is that the CPU waits within `submit`.
  Where the last command buffer builds or traces, the signals of the submission go into an empty one behind it, which
  is never withheld.
- `src/metal/line.rs`: with `Queue::start_line` a thread of the queue does all of this, and a submission returns at once.
  Otherwise whoever submits waits with the locks of wgpu-core in hand, and no other thread can record, map or destroy
  anything until the rays of a frame are done. The steps are taken in the order in which they came, with presents among
  them. The renderer then knows of a failure only when more is on its way, so it says what it knows (`gate::Standing`):
  - `Queue::allow_rays(failures)`: what builds or traces is withheld as long as the device has counted another failure.
  - `Queue::confirm_rays`, between the build of a scene and its rays: the thread waits until everything before has ended,
    compares the failures, and calls the renderer's check of the shapes. Without both, no ray through that scene goes until
    the renderer has said that it left the shape out. Rays held back for a shape are no failure and are not counted as one.
  - `Queue::end_frame`, `expect_frame`, `wait_frames`: an image with a part of its rays missing is not presented, so the one
    before stays; and the renderer can bound how many frames are on their way.
  A command buffer that was held back leaves its `MTLFence` as it was: Metal evaluates a fence "at kernel submission to
  maintain global order and prevent deadlock" (`MTLComputeCommandEncoder.h`).
- `Device::take_pass_times` has the time on the GPU of each compute pass that built or traced and has a label. With it a
  renderer keeps its next passes short. Every pass is a command buffer of its own, so this needs no timestamp queries.
- Command buffers do not keep their resources alive. When the device is lost, `Health::land` waits up to 15 s for those
  still on the GPU before anything is released.
- `Device::gpu_faults` has the counts, for a renderer that must not reuse what an interrupted command buffer wrote.
- No wait is endless: `Device::wait`, `Queue::wait_for_idle` and the probe of `src/metal/icb_probe.rs` give the device up
  when no command buffer finishes for 30 s of waiting. `waitUntilCompleted` is not used any more.
- `Device::wait` and `get_fence_value` report the loss once and then count everything submitted as finished
  (`../wgpu-core/PATCH.md`), so that resources and callbacks are released.

## Acceleration structures in order on Metal

wgpu-core places a barrier between building the BLASes, building the TLAS over them and tracing it. Upstream's Metal
backend ignored it (`place_acceleration_structure_barrier` was empty). Metal does not track these resources by itself:
a TLAS reaches its BLASes indirectly, and a residency set
[does not track hazards](https://developer.apple.com/documentation/metal/mtlresidencyset). A TLAS could be built over
BLASes still being built, and a mesh deformed in place while the last frame's rays read it. Neither is confirmed as the
cause of a hang.

- One `MTLFence` for each queue (`QueueShared::acceleration_structure_fence`, `src/metal/mod.rs`). An encoder that
  builds, copies or measures acceleration structures waits for it at its start and updates it at its end. A compute or
  render encoder does so when a bind group with an acceleration structure is set in it. Others are not affected.
- A stopped or withheld command buffer may never have updated its fence, and nothing says that later ones would not wait
  for ever. So each failure retires the fence (`AccelerationFence`): what is recorded afterwards uses a new one, and
  what was recorded before is withheld.
- The barrier ends the open acceleration structure encoder: a fence orders encoders, not commands within one.
- `useResource` instead would need the list of all BLASes in every tracing pass, on the CPU, every frame; the residency
  set was introduced to avoid that.
- Passes that trace now also wait for each other. One fence for writers and one for readers would let them overlap, but
  then several encoders update a fence before one waits for it, and the documentation does not say clearly that the
  wait covers them all.

## No calls in shaders that trace rays on Metal

The MSL of a shader with a ray query gets `inline __attribute__((always_inline))` on every function
(`src/metal/inline.rs`, called in `load_shader`). Metal's compiler inlines nearly everything by itself, but it
stopped doing so with `readSurface` when the decals' code added more calls to it. On an M4 Max with macOS 26 such a call hung the GPU, and the computer with it: in the
loop of a path tracer, to a function that takes private variables by reference which the loop writes. Measured with
otherwise equal MSL, 8x8 tiles, each in a process of its own. The last row is a shader that hangs, with three assignments
taken out of the loop:

| Shader | `readSurface` | Result |
|---|---|---|
| with decals | as the compiler chose: a call | hangs |
| with decals | inlined | runs |
| with decals, private variables of their own | as the compiler chose: inlined | runs |
| with decals, private variables of their own | `noinline` on it and on its copy for the decals | hangs |
| without decals | as the compiler chose: inlined | runs |
| without decals | `noinline` | runs |
| with decals, and the loop does not write those variables | as the compiler chose: a call | runs |

Neither the number of candidates, the size of the stack, nor a loop without an end was the cause. What fails is not
known: it is in the compiler or the GPU. The cost for the largest shaders of a real scene is 5 % more instructions, 6 %
more stack and 8 % more time to compile. Shaders without rays are not changed.

## Pretended failures

With the cargo feature `fault-injection`, `THREERT_GPU_FAULT=interrupt@100,timeout@200` records chosen command buffers as
interrupted, hung, refused, slow or never finished, while the GPU runs them as always (`src/metal/fault_injection.rs`).
What follows a failure can be tested that way without causing one. The program of `node tools/build.ts --renderer hybrid
--gpu-fault-test` has it. Without the feature the code is not compiled. `interrupt-build@3` counts only command buffers
that build, `interrupt-trace@3` only those that trace.

The same build writes a line for each frame (`src/metal/frame_log.rs`): how many command buffers it had, how many of them
build acceleration structures and how many trace, the longest and its pipeline, and how long the page waited until its
builds were confirmed. `withheld 6` ends the line when command buffers were not submitted. One that fails has a line of
its own. macOS reports a stopped command buffer without saying which one it was. The line `[gpu-heavy]` before it has
the time of each command buffer that built or traced, in their order; after a failure it comes at once.

`THREERT_MSL` replaces the attributes of the section above in that build: `plain` leaves the source as naga writes it,
which can hang a Mac; `inline:name` and `noinline:name` are for one function.
