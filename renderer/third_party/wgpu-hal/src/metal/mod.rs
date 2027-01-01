/*!
# Metal API internals.

## Pipeline Layout

In Metal, immediates, vertex buffers, and resources in the bind groups
are all placed together in the native resource bindings, which work similarly to D3D11:
there are tables of textures, buffers, and samplers.

We put immediates first (if any) in the table, followed by bind group 0
resources, followed by other bind groups. The vertex buffers are bound at the very
end of the VS buffer table.

!*/

#[allow(
    deprecated,
    reason = "MTLFeatureSet` is superseded by `MTLGpuFamily`.
        However, `MTLGpuFamily` is only supported starting MacOS 10.15, whereas our minimum target is MacOS 10.13,
        See https://github.com/gpuweb/gpuweb/issues/1069 for minimum spec.
        TODO: Eventually all deprecated features should be abstracted and use new api when available."
)]
mod adapter;
mod command;
mod conv;
mod device;
mod fault;
#[cfg(feature = "fault-injection")]
mod fault_injection;
#[cfg(feature = "fault-injection")]
mod frame_log;
mod gate;
mod icb;
mod icb_probe;
mod inline;
mod library_from_metallib;
mod line;
mod slots;
mod surface;
mod time;

use alloc::{
    string::{String, ToString as _},
    sync::Arc,
    vec::Vec,
};
use core::{fmt, iter, ops, ptr::NonNull};

use bitflags::bitflags;
use hashbrown::HashMap;
use naga::FastHashMap;
use objc2::{
    available,
    rc::{autoreleasepool, Retained},
    runtime::ProtocolObject,
};
use objc2_foundation::{ns_string, NSString};
use objc2_metal::{
    MTLAccelerationStructure, MTLAccelerationStructureCommandEncoder, MTLArgumentBuffersTier,
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCounterSampleBuffer, MTLCullMode,
    MTLDepthClipMode, MTLDepthStencilState, MTLDevice, MTLDrawable, MTLFence, MTLIndexType,
    MTLLanguageVersion, MTLLibrary, MTLPrimitiveType, MTLReadWriteTextureTier,
    MTLRenderCommandEncoder, MTLRenderPipelineState, MTLRenderStages, MTLResource,
    MTLResourceUsage, MTLSamplerState, MTLSharedEvent, MTLSize, MTLTexture, MTLTextureType,
    MTLTriangleFillMode, MTLWinding,
};
use objc2_quartz_core::CAMetalLayer;
use wgpu_sync::{atomic, Condvar, Mutex, OnceCell, RwLock};

pub use fault::GpuFaults;
pub use gate::Built;

#[derive(Clone, Debug)]
pub struct Api;

type ResourceIndex = u32;

impl crate::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Metal;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = SurfaceTexture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = QuerySet;
    type Fence = Fence;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type RayTracingPipeline = RayTracingPipeline;
    type ComputePipeline = ComputePipeline;
    type PipelineCache = PipelineCache;

    type AccelerationStructure = AccelerationStructure;
}

crate::impl_dyn_resource!(
    Adapter,
    AccelerationStructure,
    BindGroup,
    BindGroupLayout,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    ComputePipeline,
    Device,
    Fence,
    Instance,
    PipelineCache,
    PipelineLayout,
    QuerySet,
    Queue,
    RenderPipeline,
    RayTracingPipeline,
    Sampler,
    ShaderModule,
    Surface,
    SurfaceTexture,
    Texture,
    TextureView
);

/// Provides availability information about Mac APIs.
///
/// This may include Metal features that depend only on software support.
/// Features with varying hardware support are in [`CapabilitiesQuery`]
///
/// When feature detection is only needed once, it may also be done inline.
struct OsFeatures;

impl OsFeatures {
    fn display_sync() -> bool {
        // https://developer.apple.com/documentation/quartzcore/cametallayer/displaysyncenabled
        available!(macos = 10.13) || cfg!(target_abi = "macabi")
    }
}

#[derive(Debug)]
pub struct Instance {
    flags: wgt::InstanceFlags,
}

impl Instance {
    pub fn create_surface_from_layer(&self, layer: &CAMetalLayer) -> Surface {
        Surface::from_layer(layer)
    }
}

impl crate::Instance for Instance {
    type A = Api;

    unsafe fn init(desc: &crate::InstanceDescriptor<'_>) -> Result<Self, crate::InstanceError> {
        profiling::scope!("Init Metal Backend");
        // We do not enable metal validation based on the validation flags as it affects the entire
        // process. Instead, we enable the validation inside the test harness itself in tests/src/native.rs.
        Ok(Instance { flags: desc.flags })
    }

    unsafe fn create_surface(
        &self,
        display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<Surface, crate::InstanceError> {
        let layer = match (display_handle, window_handle) {
            (
                raw_window_handle::RawDisplayHandle::AppKit(_),
                raw_window_handle::RawWindowHandle::AppKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ns_view(handle.ns_view) },
            (
                raw_window_handle::RawDisplayHandle::UiKit(_),
                raw_window_handle::RawWindowHandle::UiKit(handle),
            ) => unsafe { raw_window_metal::Layer::from_ui_view(handle.ui_view) },
            _ => {
                return Err(crate::InstanceError::new(format!(
                    "window handle {window_handle:?} is not a Metal-compatible handle"
                )))
            }
        };

        // SAFETY: The layer is an initialized instance of `CAMetalLayer`, and
        // we transfer the retain count to `Retained` using `into_raw`.
        let layer = unsafe {
            Retained::from_raw(layer.into_raw().cast::<CAMetalLayer>().as_ptr()).unwrap()
        };

        Ok(Surface::new(layer))
    }

    unsafe fn enumerate_adapters(
        &self,
        _surface_hint: Option<&Surface>,
    ) -> Vec<crate::ExposedAdapter<Api>> {
        let devices = objc2_metal::MTLCopyAllDevices();
        let instance_flags = self.flags;
        let mut adapters: Vec<crate::ExposedAdapter<Api>> = devices
            .into_iter()
            .map(|d| AdapterShared::expose(d, instance_flags))
            .collect();
        adapters.sort_by_key(|ad| {
            (
                ad.adapter.shared.private_caps.low_power,
                ad.adapter.shared.private_caps.headless,
            )
        });
        adapters
    }
}

bitflags!(
    /// Similar to `MTLCounterSamplingPoint`, but a bit higher abstracted for our purposes.
    #[derive(Debug, Copy, Clone)]
    pub struct TimestampQuerySupport: u32 {
        /// On creating Metal encoders.
        const STAGE_BOUNDARIES = 1 << 1;
        /// Within existing draw encoders.
        const ON_RENDER_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 2);
        /// Within existing dispatch encoders.
        const ON_COMPUTE_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 3);
        /// Within existing blit encoders.
        const ON_BLIT_ENCODER = Self::STAGE_BOUNDARIES.bits() | (1 << 4);

        /// Within any wgpu render/compute pass.
        const INSIDE_WGPU_PASSES = Self::ON_RENDER_ENCODER.bits() | Self::ON_COMPUTE_ENCODER.bits();
    }
);

#[allow(dead_code)]
struct CapabilitiesQuery {
    msl_version: MTLLanguageVersion,
    fragment_rw_storage: bool,
    read_write_texture_tier: MTLReadWriteTextureTier,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    resource_heaps: bool,
    argument_buffers: Option<MTLArgumentBuffersTier>,
    mutable_comparison_samplers: bool,
    sampler_clamp_to_border: bool,
    indirect_draw_dispatch: bool,
    base_vertex_first_instance_drawing: bool,
    dual_source_blending: bool,
    low_power: bool,
    headless: bool,
    layered_rendering: bool,
    function_specialization: bool,
    depth_clip_mode: bool,
    texture_cube_array: bool,
    supports_float_filtering: bool,
    format_depth24_stencil8: bool,
    format_depth32_stencil8_filter: bool,
    format_depth32_stencil8_none: bool,
    format_min_srgb_channels: u8,
    format_b5: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
    format_astc_3d: bool,
    format_any8_unorm_srgb_all: bool,
    format_any8_unorm_srgb_no_write: bool,
    format_any8_snorm_all: bool,
    format_r16_norm_all: bool,
    format_r32_all: bool,
    format_r32_no_write: bool,
    format_r32float_no_write_no_filter: bool,
    format_r32float_no_filter: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgba8_srgb_no_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rgb10a2_unorm_no_write: bool,
    format_rgb10a2_uint_write: bool,
    format_rg11b10_all: bool,
    format_rg11b10_no_write: bool,
    format_rgb9e5_all: bool,
    format_rgb9e5_no_write: bool,
    format_rgb9e5_filter_only: bool,
    format_rg32_color: bool,
    format_rg32_color_write: bool,
    format_rg32float_all: bool,
    format_rg32float_color_blend: bool,
    format_rg32float_no_filter: bool,
    format_rgba32int_color: bool,
    format_rgba32int_color_write: bool,
    format_rgba32float_color: bool,
    format_rgba32float_color_write: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth32float_none: bool,
    format_bgr10a2_all: bool,
    format_bgr10a2_no_write: bool,
    max_textures_per_stage: (ResourceIndex, ResourceIndex),
    max_binding_array_elements: ResourceIndex,
    max_sampler_binding_array_elements: ResourceIndex,
    buffer_alignment: u64,
    constant_buffer_offset_alignment: u32,
    max_buffer_size: u64,
    max_texture_size: u64,
    max_texture_3d_size: u64,
    max_texture_layers: u64,
    max_fragment_input_components: u64,
    max_color_render_targets: u8,
    max_color_attachment_bytes_per_sample: u8,
    max_inter_stage_shader_variables: u32,
    max_threads_per_group: u32,
    max_total_threadgroup_memory: u32,
    sample_count_mask: crate::TextureFormatCapabilities,
    supports_debug_markers: bool,
    supports_binary_archives: bool,
    supports_arrays_of_textures: bool,
    supports_arrays_of_textures_write: bool,
    supports_depth_clip_control: bool,
    supports_shader_primitive_index: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_simd_scoped_operations: bool,
    supports_cooperative_matrix: bool,
    int64: bool,
    int64_atomics_min_max: bool,
    float_atomics: bool,
    mesh_shaders: bool,
    max_task_workgroup_count: u32,
    max_mesh_workgroup_count: u32,
    max_task_payload_size: u32,
    supported_vertex_amplification_factor: u32,
    shader_barycentrics: bool,
    supports_memoryless_storage: bool,
    supports_raytracing: bool,
    shader_per_vertex: bool,
    supports_multisample_array: bool,
    /// Static preconditions for lowering multi-draws to render ICBs; see
    /// `PrivateCapabilities::indirect_command_buffers_rendering`.
    indirect_command_buffers_rendering: bool,
    indirect_command_buffers_mesh: bool,
    /// Whether `optimizeIndirectCommandBuffer` is worth a blit pass on this GPU.
    indirect_command_buffers_optimize: bool,
    supports_debug_printf: bool,
    texture_component_swizzle: bool,
}

#[derive(Debug)]
struct PrivateCapabilities {
    msl_version: MTLLanguageVersion,
    low_power: bool,
    headless: bool,
    has_unified_memory: Option<bool>,
    timestamp_query_support: TimestampQuerySupport,
    supports_memoryless_storage: bool,
    mesh_shaders: bool,
    /// Whether multi-draws may lower to render ICBs. False under
    /// `InstanceFlags::STRICT_WEBGPU_COMPLIANCE`.
    indirect_command_buffers_rendering: bool,
    indirect_command_buffers_mesh: bool,
    /// Whether `optimizeIndirectCommandBuffer` is worth a blit pass on this GPU.
    indirect_command_buffers_optimize: bool,
    supports_debug_printf: bool,
    texture_component_swizzle: bool,
}

#[derive(Debug)]
struct PrivateTextureFormatCapabilities {
    read_write_texture_tier: MTLReadWriteTextureTier,
    sample_count_mask: crate::TextureFormatCapabilities,
    int64_atomics_min_max: bool,
    msaa_desktop: bool,
    msaa_apple3: bool,
    msaa_apple7: bool,
    format_r32float_all: bool,
    format_rgba8_srgb_all: bool,
    format_rgb10a2_uint_write: bool,
    format_rgb10a2_unorm_all: bool,
    format_rg11b10_all: bool,
    format_rg32float_all: bool,
    format_rgba32float_all: bool,
    format_depth16unorm: bool,
    format_depth16unorm_filter: bool,
    format_depth32float_filter: bool,
    format_depth24_stencil8: bool,
    format_bc: bool,
    format_eac_etc: bool,
    format_astc: bool,
    format_astc_hdr: bool,
}

#[derive(Clone, Debug)]
struct PrivateDisabilities {
    /// Near depth is not respected properly on some Intel GPUs.
    broken_viewport_near_depth: bool,
    /// Multi-target clears don't appear to work properly on Intel GPUs.
    #[allow(dead_code)]
    broken_layered_clear_image: bool,
}

#[derive(Debug)]
struct Settings {
    retain_command_buffer_references: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            retain_command_buffer_references: true,
        }
    }
}

#[derive(Debug)]
struct AdapterShared {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    disabilities: PrivateDisabilities,
    private_caps: PrivateCapabilities,
    private_texture_format_caps: PrivateTextureFormatCapabilities,
    settings: Settings,
    presentation_timer: time::PresentationTimer,
    instance_flags: wgt::InstanceFlags,
    use_debug_printf: atomic::AtomicBool,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(AdapterShared: Send, Sync);

impl AdapterShared {
    fn new(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        capabilities_query: &CapabilitiesQuery,
        instance_flags: wgt::InstanceFlags,
    ) -> Self {
        let mut private_caps = capabilities_query.private_capabilities();
        // Firefox and Deno set `STRICT_WEBGPU_COMPLIANCE`; for them the ICB
        // lowering does no work at all, not even at device creation.
        if instance_flags.contains(wgt::InstanceFlags::STRICT_WEBGPU_COMPLIANCE) {
            private_caps.indirect_command_buffers_rendering = false;
            private_caps.indirect_command_buffers_mesh = false;
        }
        let private_texture_format_caps = capabilities_query.private_texture_format_capabilities();
        log::debug!("{private_caps:#?}");
        log::debug!("{private_texture_format_caps:#?}");

        Self {
            disabilities: PrivateDisabilities::new(&device),
            private_caps,
            private_texture_format_caps,
            device,
            settings: Settings::default(),
            presentation_timer: time::PresentationTimer::new(),
            instance_flags,
            use_debug_printf: atomic::AtomicBool::new(false),
        }
    }

    /// Label for a Metal object this backend creates on its own behalf.
    /// wgpu-core already drops the labels it hands down under
    /// [`wgt::InstanceFlags::DISCARD_HAL_LABELS`]; this applies the same flag
    /// to the backend's own.
    fn hal_label(&self, label: &str) -> Option<Retained<NSString>> {
        (!self
            .instance_flags
            .contains(wgt::InstanceFlags::DISCARD_HAL_LABELS))
        .then(|| NSString::from_str(label))
    }

    fn expose(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        instance_flags: wgt::InstanceFlags,
    ) -> crate::ExposedAdapter<Api> {
        autoreleasepool(|_| {
            let name = device.name().to_string();
            let capabilities_query = CapabilitiesQuery::new(&device);
            let shared = AdapterShared::new(device, &capabilities_query, instance_flags);
            let capabilities = capabilities_query.capabilities(instance_flags);
            let features = capabilities_query.features(&capabilities);
            crate::ExposedAdapter {
                info: wgt::AdapterInfo {
                    name,
                    // These are hardcoded based on typical values for Metal devices
                    //
                    // See <https://github.com/gpuweb/gpuweb/blob/main/proposals/subgroups.md#adapter-info>
                    // for more information.
                    subgroup_min_size: 4,
                    subgroup_max_size: 64,
                    transient_saves_memory: Some(shared.private_caps.supports_memoryless_storage),
                    ..wgt::AdapterInfo::new(shared.private_caps.device_type(), wgt::Backend::Metal)
                },
                features,
                capabilities,
                adapter: Adapter::new(Arc::new(shared)),
            }
        })
    }
}

#[derive(Debug)]
pub struct Adapter {
    shared: Arc<AdapterShared>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Adapter: Send, Sync);

/// ThreeRT: how long the GPU has worked for this process, by its own clock (PATCH.md).
pub mod busy {
    /// When the last command buffer ended, and the nanoseconds so far.
    static DONE: std::sync::Mutex<(f64, u64)> = std::sync::Mutex::new((0.0, 0));

    /// Adds a completed command buffer that ran from `start` to `end`, in seconds.
    pub(super) fn add(start: f64, end: f64) {
        let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
        // Buffers overlap: the next one's vertices are drawn beside the last one's fragments. A moment counts once.
        let from = start.max(done.0);
        if start > 0.0 && end > from {
            done.1 += ((end - from) * 1e9) as u64;
            done.0 = end;
        }
    }

    /// Nanoseconds of GPU work since the process began, of all command buffers that have completed.
    pub fn ns() -> u64 {
        DONE.lock().unwrap_or_else(|e| e.into_inner()).1
    }
}

#[derive(Debug)]
pub struct Queue {
    shared: Arc<QueueShared>,
    timestamp_period: f32,
    /// The device's ICB lowering state, whose pool every submission trims;
    /// see [`icb::IcbContext::release_idle`]. `None` for a queue wrapped from
    /// a raw handle, whose device then only trims when an ICB comes back.
    icb: Option<Arc<icb::IcbContext>>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Queue: Send, Sync);

impl Queue {
    pub unsafe fn queue_from_raw(
        raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        timestamp_period: f32,
    ) -> Self {
        let acceleration_structure_fence = raw.device().newFence();
        let slots = slots::Slots::default();
        let health = Arc::new(fault::Health::new(&slots));
        Self {
            shared: Arc::new(QueueShared {
                raw,
                command_buffer_created_not_submitted: slots,
                pending_waits: Mutex::new(Vec::new()),
                pending_signals: Mutex::new(Vec::new()),
                relay: OnceCell::new(),
                line: OnceCell::new(),
                health,
                acceleration_structure_fence: Mutex::new(AccelerationFence::new(
                    acceleration_structure_fence,
                )),
            }),
            timestamp_period,
            icb: None,
        }
    }

    pub fn as_raw(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.shared.raw
    }

    /// Enable strict GPU-side ordering for [`Self::add_wait_event`].
    ///
    /// By default, `add_wait_event` encodes the wait on a separate
    /// internal command buffer. Metal allows independent command
    /// buffers in a queue to overlap on the GPU, so a wait CB does
    /// not strictly gate subsequent user command buffers when those
    /// CBs share no Metal-tracked resources with it. Single-stream
    /// pipelines often serialize anyway because the GPU has no other
    /// concurrent work to fill the slot, but mixed workloads (decode
    /// + compute + render) can race.
    ///
    /// When enabled, every [`crate::CommandEncoder::begin_encoding`]
    /// pre-encodes a wait on an internal `MTLSharedEvent` at the start
    /// of the new command buffer; every [`crate::Queue::submit`] then
    /// signals that event after draining the staged external waits.
    /// All command buffers since the previous submit are released in
    /// lockstep once the foreign signals arrive, regardless of GPU
    /// concurrency.
    ///
    /// Costs one extra `encodeWaitForEvent` per command buffer plus
    /// one extra internal command buffer per submit on this queue.
    /// Other queues are unaffected.
    ///
    /// Idempotent. Cannot be disabled - once enabled, the queue stays
    /// in strict mode for its lifetime, since command buffers already
    /// encoded would be stranded if the relay stopped firing.
    pub fn enable_strict_event_sync(&self) -> Result<(), crate::DeviceError> {
        if self.shared.relay.get().is_some() {
            return Ok(());
        }
        let event = self
            .shared
            .raw
            .device()
            .newSharedEvent()
            .ok_or(crate::DeviceError::OutOfMemory)?;
        let _ = self.shared.relay.set(Relay {
            event,
            next_release_value: atomic::AtomicU64::new(1),
            commit_lock: Mutex::new(()),
        });
        Ok(())
    }

    /// Stage an `MTLCommandBuffer::encodeWaitForEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. Lets external producers be waited
    /// on without a CPU block.
    ///
    /// By default the wait is encoded onto a dedicated internal command
    /// buffer committed before the submit's user CBs - best-effort under
    /// cross-CB GPU concurrency, see [`Self::enable_strict_event_sync`]
    /// for strict gating. With strict mode enabled, the wait is chained
    /// through an internal relay event that gates every user command
    /// buffer encoded since the previous submit.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: any
    /// `add_wait_event` call is consumed by whichever
    /// [`crate::Queue::submit`] runs next on this queue. If you stage
    /// events from multiple threads, coordinate the staging and the
    /// submit yourself, or another thread's submit may drain your
    /// pending waits.
    pub fn add_wait_event(&self, event: Retained<ProtocolObject<dyn MTLSharedEvent>>, value: u64) {
        self.shared.pending_waits.lock().push((event, value));
    }

    /// Remove `event` from the pending wait list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_wait_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut waits = self.shared.pending_waits.lock();
        let before = waits.len();
        waits.retain(|(e, _)| Retained::as_ptr(e) != target);
        waits.len() != before
    }

    /// Stage an `MTLCommandBuffer::encodeSignalEvent(event, value)` for
    /// the next [`crate::Queue::submit`]. The signal is encoded after
    /// the submit's own completion signal, so a foreign API waiting on
    /// `(event, value)` observes the wgpu work as done.
    ///
    /// Staging is queue-wide, not per-thread or per-submit: see
    /// [`Self::add_wait_event`] for the threading caveat.
    pub fn add_signal_event(
        &self,
        event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
        value: u64,
    ) {
        self.shared.pending_signals.lock().push((event, value));
    }

    /// From now on a thread of the queue commits what is submitted, in the same order, and waits where one command buffer has
    /// to end before the next ([`gate`]). A submission returns at once. Cannot be undone. `false`: there is no such thread.
    /// ThreeRT patch.
    pub fn start_line(&self) -> bool {
        self.shared
            .line
            .get_or_try_init(|| {
                line::Line::start(&self.shared.health, |step| autoreleasepool(|_| step())).ok_or(())
            })
            .is_ok()
    }

    /// Whether so many command buffers are recorded and not submitted that they should be submitted before more are
    /// recorded: Metal makes no more than so many, and then the device is lost.
    pub fn is_crowded(&self) -> bool {
        self.shared
            .command_buffer_created_not_submitted
            .is_crowded(slots::limits())
    }

    pub fn has_line(&self) -> bool {
        self.shared.line.get().is_some()
    }

    /// The renderer begins a frame that may trace, and has seen `failures` ([`fault::GpuFaults::failures`]). What it recorded
    /// before a later one is withheld. Only with a [line](Self::start_line).
    pub fn allow_rays(&self, failures: u64) {
        if let Some(line) = self.shared.line.get() {
            line.push(move |standing| standing.allow(failures));
        }
    }

    /// Between the submission that builds a scene and the first one that traces it: the rays go once everything before them
    /// has left the GPU, no failure came to those the renderer has seen, and `whole` finds every shape fit to be traced.
    /// Otherwise all rays are left out until the renderer has learnt of it. `whole` runs on the thread of the queue, and may
    /// read what the GPU wrote. Only with a [line](Self::start_line).
    pub fn confirm_rays(
        &self,
        failures: u64,
        built: Built,
        whole: impl FnOnce() -> bool + Send + 'static,
    ) {
        let Some(line) = self.shared.line.get() else {
            return;
        };
        let health = Arc::clone(&self.shared.health);
        line.push(move |standing| {
            if !health.drain_committed() {
                return standing.spoil();
            }
            let found = health.failures();
            let go = standing.confirm(failures, found, built, whole);
            if !go {
                log::warn!("Metal: the rays of build {built:?} are left out, the image before stays");
                #[cfg(feature = "fault-injection")]
                std::eprintln!(
                    "[gpu-fault] no ray through scene {} of build {}: {}",
                    built.scene,
                    built.number,
                    if found == failures {
                        "a shape is broken"
                    } else {
                        "a failure came before it"
                    }
                );
            }
        });
    }

    /// A frame is recorded. From now on [`Self::wait_frames`] counts it. [`Self::end_frame`] has to follow.
    pub fn expect_frame(&self) {
        if self.has_line() {
            self.shared.health.expect_frame();
        }
    }

    /// Everything of a frame has been submitted, and its image presented. `_text` ends its line in the log of a build for
    /// tests. Only with a [line](Self::start_line).
    pub fn end_frame(&self, _text: String) {
        if let Some(line) = self.shared.line.get() {
            line.end_frame(move |_standing| {
                #[cfg(feature = "fault-injection")]
                {
                    if !_standing.is_whole() {
                        std::eprintln!("[gpu-fault] the image of a frame is not shown");
                    }
                    end_frame(_text);
                }
            });
        }
    }

    /// Waits until the GPU is done with all but `most` of the frames that [`Self::expect_frame`] counted.
    pub fn wait_frames(&self, most: u64) {
        if self.has_line() {
            let _ = self.shared.health.wait_frames(most);
        }
    }

    /// Remove `event` from the pending signal list if it is still present.
    /// Returns `true` if it was found and removed.
    pub fn remove_signal_event(&self, event: &ProtocolObject<dyn MTLSharedEvent>) -> bool {
        let target: *const ProtocolObject<dyn MTLSharedEvent> = event;
        let mut signals = self.shared.pending_signals.lock();
        let before = signals.len();
        signals.retain(|(e, _)| Retained::as_ptr(e) != target);
        signals.len() != before
    }
}

type PendingEvents = Mutex<Vec<(Retained<ProtocolObject<dyn MTLSharedEvent>>, u64)>>;

/// Internal relay used by [`Queue::enable_strict_event_sync`] to chain
/// staged waits across all CBs in a submit.
///
/// `begin_encoding` reads `next_release_value` and pre-encodes
/// `encodeWaitForEvent(event, expected)` at the start of each CB.
/// `submit` claims the value via `fetch_add`, encodes the foreign
/// waits + `encodeSignalEvent(event, claimed)` on a wait CB, and
/// commits it. `commit_lock` serializes the claim+commit pair so
/// concurrent submits land their signals in monotonic *commit* order
/// on the CPU. GPU-side execution of the resulting wait CBs may still
/// reorder under concurrency; see the comment in `submit` for why
/// that's harmless.
#[derive(Debug)]
struct Relay {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    next_release_value: atomic::AtomicU64,
    commit_lock: Mutex<()>,
}

#[derive(Debug)]
pub struct QueueShared {
    raw: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    // Tracks command buffers created via `CommandEncoder::begin_encoding` that
    // have not yet been submitted or discarded. Used to proactively fail
    // before hitting Metal's `maxCommandBufferCount`.
    //
    // (In a few places we call `.commandBuffer{,WithUnretainedReferences}` directly
    // to create command buffers for internal purposes. In those cases we always
    // commit the buffer immediately, so we don't adjust the counter for them.)
    command_buffer_created_not_submitted: slots::Slots,
    pending_waits: PendingEvents,
    pending_signals: PendingEvents,
    relay: OnceCell<Relay>,
    /// Set by [`Queue::start_line`]: then everything is committed there.
    line: OnceCell<line::Line>,
    /// Shared with the device this queue was opened with. A queue wrapped from
    /// a raw handle has its own; its submissions count for the device of their
    /// fence.
    health: Arc<fault::Health>,
    /// Orders everything that builds, copies or traces acceleration structures.
    ///
    /// Metal tracks hazards only between resources that are bound directly. A
    /// TLAS reaches its BLASes indirectly, and the residency set that makes
    /// them resident does not track hazards:
    /// <https://developer.apple.com/documentation/metal/mtlresidencyset>,
    /// <https://developer.apple.com/documentation/metal/resource-synchronization>.
    ///
    /// Each encoder waits for the fence before its first such command and
    /// updates it at its end, never the other way round within one encoder:
    /// <https://developer.apple.com/documentation/metal/synchronizing-passes-with-a-fence>.
    ///
    /// An encoder keeps the one it began with, see [`AccelerationFence`].
    acceleration_structure_fence: Mutex<AccelerationFence>,
}

/// The fence for everything recorded since the last failure.
///
/// A command buffer that was stopped or withheld may never have updated its
/// fence, and nothing says that a later one would not wait for that for ever.
/// So each failure retires the fence. [`gate::Gate`] withholds the command
/// buffers that were recorded with a retired one. The new one says nothing
/// about them, but the first submission after a failure waits until the queue
/// is empty ([`fault::Health::settle`]).
#[derive(Debug)]
struct AccelerationFence {
    /// `None` where the device could not make one
    raw: Option<Retained<ProtocolObject<dyn MTLFence>>>,
    /// [`fault::GpuFaults::failures`] when it was made
    since: u64,
}

impl AccelerationFence {
    fn new(raw: Option<Retained<ProtocolObject<dyn MTLFence>>>) -> Self {
        Self { raw, since: 0 }
    }

    /// The fence for a command buffer that begins when the device has counted
    /// `failures`.
    fn current(
        &mut self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        failures: u64,
    ) -> (Option<Retained<ProtocolObject<dyn MTLFence>>>, u64) {
        // (Another thread may have read an older count.)
        if failures > self.since {
            *self = Self {
                raw: queue.device().newFence(),
                since: failures,
            };
        }
        (self.raw.clone(), self.since)
    }
}

type FenceSync = (wgpu_sync::CondvarMutex<crate::FenceValue>, Condvar);

#[cfg(feature = "fault-injection")]
use fault_injection::Injected;
#[cfg(feature = "fault-injection")]
pub use frame_log::end_frame;
/// Without the feature `fault-injection` there is nothing to inject.
#[cfg(not(feature = "fault-injection"))]
#[derive(Clone, Copy, Debug)]
enum Injected {}
/// Commits `raw` unless the device is lost. Every command buffer goes to the
/// GPU through here, so that none can fail unseen.
///
/// `signal` is the fence value `raw` completes. It is set after the failure is
/// recorded: whoever waits for the value finds out how the work ended.
///
/// `note` says what it does. A build for tests logs it, and may replace the
/// result.
fn commit(
    raw: &ProtocolObject<dyn MTLCommandBuffer>,
    health: &Arc<fault::Health>,
    signal: Option<(&Arc<FenceSync>, crate::FenceValue)>,
    note: &gate::Note,
) -> Result<(), crate::DeviceError> {
    #[cfg(feature = "fault-injection")]
    let (injected, ticket) = (fault_injection::next(note), frame_log::commit(note.clone()));
    #[cfg(not(feature = "fault-injection"))]
    let injected = None;
    let on_completed = {
        let health = Arc::clone(health);
        let pass = note.pass.clone().filter(|_| note.is_heavy());
        let signal = signal.map(|(sync, value)| (Arc::clone(sync), value));
        block2::RcBlock::new(move |raw: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            #[cfg(feature = "fault-injection")]
            if injected == Some(Injected::Silent) {
                return;
            }
            #[cfg(feature = "fault-injection")]
            log_completion(unsafe { raw.as_ref() }, &ticket, injected);
            record_completion(unsafe { raw.as_ref() }, &health, &pass, injected);
            if let Some((ref sync, signal_value)) = signal {
                let mut value = sync.0.lock();
                *value = (*value).max(signal_value);
                drop(value);
                sync.1.notify_all();
            }
        })
    };
    unsafe { raw.addCompletedHandler(block2::RcBlock::as_ptr(&on_completed)) };
    if !health.admit() {
        return Err(crate::DeviceError::Lost);
    }
    raw.commit();
    Ok(())
}

/// A command buffer on its way to the GPU
struct Order {
    raw: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    note: gate::Note,
    /// Only for one of the caller's
    slot: Option<Arc<slots::Slot>>,
}

fn no_command_buffer(health: &fault::Health) -> crate::DeviceError {
    health.say_lost("Metal makes no command buffer");
    crate::DeviceError::Lost
}

/// Everything one submission commits
struct Orders {
    list: Vec<Order>,
    /// One more, for the signals alone
    extra: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    sync: Arc<FenceSync>,
    value: crate::FenceValue,
}

impl Drop for Orders {
    /// The thread of the queue is done with them. One that it did not commit goes with its owner.
    fn drop(&mut self) {
        for slot in self.list.iter().filter_map(|order| order.slot.as_ref()) {
            slot.leave();
        }
    }
}

// Command buffers may be committed on another thread than the one that encoded them.
unsafe impl Send for Orders {}

/// Waits after a failure, see [`fault::Health::settle`]. `false`: the device is lost.
fn settle(health: &fault::Health) -> bool {
    #[cfg(feature = "fault-injection")]
    let waiting = health
        .is_unsettled()
        .then(|| (health.faults().in_flight, std::time::Instant::now()));
    let settled = health.settle();
    #[cfg(feature = "fault-injection")]
    if let (true, Some((count, since))) = (settled, waiting) {
        let time = since.elapsed();
        std::eprintln!("[gpu-fault] the queue is empty, {count} command buffers after {time:?}");
    }
    #[cfg(feature = "fault-injection")]
    if !settled {
        std::eprintln!(
            "[gpu-fault] refused a submission: {:?}",
            health.faults()
        );
    }
    settled
}

impl Orders {
    /// Commits them, the heavy ones one at a time. `Err`: the device is lost, and those before may still run.
    fn send(
        self,
        health: &Arc<fault::Health>,
        standing: &mut gate::Standing,
    ) -> Result<(), crate::DeviceError> {
        let signal = Some((&self.sync, self.value));
        let mut gate = gate::Gate::default();
        let mut held = 0_u32;
        for (index, order) in self.list.iter().enumerate() {
            let carries = self.extra.is_none() && index + 1 == self.list.len();
            let failures = health.failures();
            match standing.fate(&order.note, failures) {
                gate::Fate::Commit => {
                    if !gate.admits(&order.note, failures) {
                        continue;
                    }
                }
                gate::Fate::Withhold => {
                    gate.refuse();
                    continue;
                }
                gate::Fate::Hold => {
                    held += 1;
                    continue;
                }
            }
            commit(
                &order.raw,
                health,
                signal.filter(|_| carries),
                &order.note,
            )?;
            // It moves from the "created but not yet submitted" bucket into the
            // submitted set. A withheld one leaves it when it is dropped.
            if let Some(slot) = &order.slot {
                slot.release();
            }
            // The next heavy one needs to know how this one ended.
            if order.note.is_heavy() {
                if !health.drain_committed() {
                    return Err(crate::DeviceError::Lost);
                }
                if health.failures() != failures {
                    standing.spoil();
                }
            }
        }
        if gate.withheld() > 0 {
            log::warn!(
                "Metal: withheld {} command buffers that build or trace acceleration structures, \
                 after one failed",
                gate.withheld()
            );
            standing.spoil();
            health.withhold(gate.withheld());
        }
        #[cfg(feature = "fault-injection")]
        if gate.withheld() + held > 0 {
            std::eprintln!(
                "[gpu-fault] not committed: {} after a failure, {held} with rays through a broken shape",
                gate.withheld()
            );
            frame_log::withhold(gate.withheld() + held);
        }
        #[cfg(not(feature = "fault-injection"))]
        let _ = held;
        if let Some(raw) = &self.extra {
            commit(raw, health, signal, &gate::Note::default())?;
        }
        Ok(())
    }
}

/// The command buffer that shows an image
struct Showing {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    texture: SurfaceTexture,
    min_secs: Option<f64>,
}

unsafe impl Send for Showing {}

impl Showing {
    fn send(self, health: &Arc<fault::Health>) {
        let Self {
            command_buffer,
            texture,
            min_secs,
        } = self;
        // https://developer.apple.com/documentation/quartzcore/cametallayer/1478157-presentswithtransaction?language=objc
        if !texture.present_with_transaction {
            match min_secs {
                Some(dt) => {
                    let _: () = unsafe {
                        objc2::msg_send![
                            &*command_buffer,
                            presentDrawable: &*texture.drawable,
                            afterMinimumDuration: dt
                        ]
                    };
                }
                None => command_buffer.presentDrawable(&texture.drawable),
            }
        }

        // The next submission or poll reports the loss.
        if commit(&command_buffer, health, None, &gate::Note::default()).is_err() {
            return;
        }

        if texture.present_with_transaction {
            command_buffer.waitUntilScheduled();
            match min_secs {
                Some(dt) => {
                    let _: () = unsafe {
                        objc2::msg_send![&*texture.drawable, presentAfterMinimumDuration: dt]
                    };
                }
                None => texture.drawable.present(),
            }
        }
    }
}

#[cfg(feature = "fault-injection")]
fn log_completion(
    raw: &ProtocolObject<dyn MTLCommandBuffer>,
    ticket: &frame_log::Ticket,
    injected: Option<Injected>,
) {
    let failure = match injected {
        Some(injected) => Some(std::format!("pretended {injected:?}")),
        None => raw
            .error()
            .map(|error| error.localizedDescription().to_string()),
    };
    let time = (raw.GPUStartTime(), raw.GPUEndTime());
    frame_log::finish(ticket, time, failure.as_deref());
}

fn record_completion(
    raw: &ProtocolObject<dyn MTLCommandBuffer>,
    health: &fault::Health,
    pass: &Option<String>,
    injected: Option<Injected>,
) {
    // Zero where the system does not tell.
    let (start, end) = if available!(macos = 10.15, ios = 10.3, tvos = 10.2, visionos = 1.0) {
        (raw.GPUStartTime(), raw.GPUEndTime())
    } else {
        (0.0, 0.0)
    };
    busy::add(start, end);

    #[cfg(feature = "fault-injection")]
    if let Some(injected) = injected {
        let (outcome, ran, text) = match injected.error() {
            Some((code, text)) => (
                fault::classify(false, fault::METAL_DOMAIN, code, text),
                core::time::Duration::ZERO,
                text,
            ),
            None => (fault::Outcome::Completed, fault::SLOW * 2, ""),
        };
        health.finish(outcome, ran, text);
        return;
    }
    #[cfg(not(feature = "fault-injection"))]
    let _ = injected;

    let label = || raw.label().map(|label| label.to_string());
    let ran = (end - start).max(0.0);
    let time = core::time::Duration::try_from_secs_f64(ran).unwrap_or_default();
    if raw.status() == MTLCommandBufferStatus::Completed {
        if time > fault::SLOW {
            log::warn!("Metal: {:?} kept the GPU for {ran:.2} s", label());
        }
        if let Some(pass) = pass {
            health.time(pass.clone(), time);
        }
        health.finish(fault::Outcome::Completed, time, "");
        return;
    }
    let (domain, code, description) = match raw.error() {
        Some(error) => (
            error.domain().to_string(),
            error.code(),
            error.localizedDescription().to_string(),
        ),
        None => (
            String::new(),
            0,
            String::from("the command buffer failed without an error"),
        ),
    };
    let outcome = fault::classify(false, &domain, code, &description);
    let label = label();
    if health.finish(outcome, time, &description) {
        log::error!("Metal: the device is lost after {label:?}: {description} ({domain} {code})");
    } else {
        log::warn!("Metal: {outcome:?} {label:?}: {description} ({domain} {code})");
    }
}

#[derive(Debug)]
pub struct Device {
    shared: Arc<AdapterShared>,
    features: wgt::Features,
    counters: Arc<wgt::HalCounters>,
    limits: wgt::Limits,
    /// Set up when the device is opened; `None` when multi-draws keep the
    /// per-draw loop. See [`icb::IcbContext::new`].
    icb: Option<Arc<icb::IcbContext>>,
    health: Arc<fault::Health>,
}

#[derive(Debug)]
pub struct Surface {
    render_layer: Mutex<Retained<CAMetalLayer>>,
    swapchain_format: RwLock<Option<wgt::TextureFormat>>,
    extent: RwLock<wgt::Extent3d>,
    /// Whether the hosting window has been visible at some point, see `acquire_texture`.
    #[cfg(target_os = "macos")]
    has_been_visible: atomic::AtomicBool,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

#[derive(Debug)]
pub struct SurfaceTexture {
    texture: Texture,
    // Useful for UI-intensive applications that are sensitive to
    // window resizing.
    drawable: Retained<ProtocolObject<dyn MTLDrawable>>,
    present_with_transaction: bool,
}

impl crate::DynSurfaceTexture for SurfaceTexture {}

impl core::borrow::Borrow<Texture> for SurfaceTexture {
    fn borrow(&self) -> &Texture {
        &self.texture
    }
}

impl core::borrow::Borrow<dyn crate::DynTexture> for SurfaceTexture {
    fn borrow(&self) -> &dyn crate::DynTexture {
        &self.texture
    }
}

unsafe impl Send for SurfaceTexture {}
unsafe impl Sync for SurfaceTexture {}

impl crate::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        _surface_textures: &[&SurfaceTexture],
        (signal_fence, signal_value): (&Fence, crate::FenceValue),
    ) -> Result<(), crate::DeviceError> {
        if let Some(ref icb) = self.icb {
            icb.release_idle();
        }
        let health = &signal_fence.health;
        let line = self.shared.line.get();
        // The thread of the queue does this before it commits anything.
        let ready = match line {
            Some(_) => !health.is_lost(),
            None => settle(health),
        };
        if !ready {
            return Err(crate::DeviceError::Lost);
        }
        signal_fence
            .submitted
            .fetch_max(signal_value, atomic::Ordering::AcqRel);
        let orders = autoreleasepool(|_| {
            // Those without commands have no command buffer, and some share that of an earlier one.
            let recorded: Vec<&CommandBuffer> = command_buffers
                .iter()
                .copied()
                .filter(|c| !c.continued && c.raw.is_some())
                .collect();
            let mut list = Vec::with_capacity(recorded.len() + 1);
            // Drain caller-staged waits onto a dedicated command buffer
            // committed before the user CBs.
            //
            // When strict event sync is enabled, this CB also signals
            // the relay event to release every user CB encoded since
            // the previous submit (see `Queue::enable_strict_event_sync`).
            // The `commit_lock` is held across `fetch_add` + `commit` so
            // concurrent submits land their relay signals in monotonic
            // *commit* order on the CPU side; otherwise a later-claimed
            // signal could commit first and the subsequent backward
            // signal would temporarily regress the relay's signaledValue.
            //
            // GPU-side ordering across independent wait CBs remains
            // best-effort: Metal may run them in parallel, so a wait CB
            // with foreign waits can fire its signal after a later
            // submit's wait-free signal. CBs already released stay
            // released (`MTLSharedEvent` waits are `>=`), and future
            // submits' signals catch the value back up, so the regression
            // is harmless - but users wanting strict GPU-side ordering
            // across concurrent submits must serialize submits themselves.
            //
            // Without strict mode, we only emit a wait CB when there are
            // pending waits - keeps the common-case submit overhead-free.
            {
                let relay = self.shared.relay.get();
                let mut waits = self.shared.pending_waits.lock();
                if relay.is_some() || !waits.is_empty() {
                    let _commit_guard = relay.map(|r| r.commit_lock.lock());
                    // We do not bother adjusting `command_buffer_created_not_submitted`
                    // because we immediately commit this buffer.
                    let wait_cb = self
                        .shared
                        .raw
                        .commandBufferWithUnretainedReferences()
                        .ok_or_else(|| no_command_buffer(health))?;
                    wait_cb.setLabel(Some(ns_string!("(wgpu internal) Wait")));
                    for (event, value) in waits.drain(..) {
                        wait_cb.encodeWaitForEvent_value(event.as_ref(), value);
                    }
                    if let Some(relay) = relay {
                        let release = relay
                            .next_release_value
                            .fetch_add(1, atomic::Ordering::AcqRel);
                        wait_cb.encodeSignalEvent_value(relay.event.as_ref(), release);
                    }
                    if line.is_some() {
                        list.push(Order {
                            raw: wait_cb,
                            note: gate::Note::default(),
                            slot: None,
                        });
                    } else if let Err(e) = commit(&wait_cb, health, None, &gate::Note::default()) {
                        // The caller releases what those before it use.
                        health.land();
                        return Err(e);
                    }
                }
            }

            let last = recorded.last().copied();
            let apart = gate::signals_apart(last.map(|last| &last.note));
            let extra_command_buffer = {
                let raw = match last {
                    Some(cmd_buf) if !apart => cmd_buf.raw.clone().unwrap(),
                    // We do not bother adjusting `command_buffer_created_not_submitted`
                    // because we immediately commit this buffer.
                    _ => self
                        .shared
                        .raw
                        .commandBufferWithUnretainedReferences()
                        .ok_or_else(|| no_command_buffer(health))?,
                };
                raw.setLabel(Some(ns_string!("(wgpu internal) Signal")));

                if let Some(shared_event) = &signal_fence.shared_event {
                    raw.encodeSignalEvent_value(shared_event.as_ref(), signal_value);
                }

                // Drain caller-staged signals after our own signal so each
                // additional event value publishes once the submit completes.
                {
                    let mut signals = self.shared.pending_signals.lock();
                    for (event, value) in signals.drain(..) {
                        raw.encodeSignalEvent_value(event.as_ref(), value);
                    }
                }

                // only return an extra one if it's extra
                apart.then_some(raw)
            };

            list.extend(recorded.iter().map(|cmd_buffer| Order {
                raw: cmd_buffer.raw.clone().unwrap(),
                note: cmd_buffer.note.clone(),
                slot: cmd_buffer.slot.clone(),
            }));
            Ok(Orders {
                list,
                extra: extra_command_buffer,
                sync: Arc::clone(&signal_fence.sync),
                value: signal_value,
            })
        })?;
        match line {
            Some(line) => {
                for slot in orders.list.iter().filter_map(|order| order.slot.as_ref()) {
                    slot.stand();
                }
                let health = Arc::clone(health);
                line.push(move |standing| {
                    // The next submission or poll reports the loss.
                    if settle(&health) {
                        let _ = orders.send(&health, standing);
                    }
                });
                Ok(())
            }
            None => autoreleasepool(|_| {
                orders
                    .send(health, &mut gate::Standing::default())
                    // The caller releases what those before it use.
                    .inspect_err(|_| health.land())
            }),
        }
    }
    unsafe fn present(
        &self,
        surface: &Surface,
        texture: SurfaceTexture,
        damage_rects: &[wgt::Rect<u32>],
    ) -> Result<(), crate::SurfaceError> {
        unsafe { self.present_after(surface, texture, damage_rects, None) }
    }

    unsafe fn present_after(
        &self,
        _surface: &Surface,
        texture: SurfaceTexture,
        _damage_rects: &[wgt::Rect<u32>],
        min_duration: Option<core::time::Duration>,
    ) -> Result<(), crate::SurfaceError> {
        let min_secs = min_duration.map(|d| d.as_secs_f64()).filter(|&d| {
            d.is_finite()
                && d > 0.0
                && objc2::available!(macos = 10.15.4, ios = 10.3, tvos = 10.2, visionos = 1.0)
        });
        // The next submission or poll reports the loss. A surface error here
        // would reach the page as one of its own.
        if self.shared.health.is_lost() {
            return Ok(());
        }
        autoreleasepool(|_| {
            // We do not bother adjusting `command_buffer_created_not_submitted`
            // because we immediately commit this buffer.
            let command_buffer = self.shared.raw.commandBuffer().unwrap();
            command_buffer.setLabel(Some(ns_string!("(wgpu internal) Present")));

            let showing = Showing {
                command_buffer,
                texture,
                min_secs,
            };
            let health = &self.shared.health;
            match self.shared.line.get() {
                Some(line) if !showing.texture.present_with_transaction => {
                    let health = Arc::clone(health);
                    // Without a part of its rays an image is not shown: the one before stays.
                    line.push(move |standing| {
                        if standing.is_whole() {
                            showing.send(&health);
                        }
                    });
                }
                line => {
                    // Such an image belongs to a change of the layer, on this thread.
                    if line.is_some() && !health.drain() {
                        return;
                    }
                    showing.send(health);
                }
            }
        });
        Ok(())
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    unsafe fn wait_for_idle(&self) -> Result<(), crate::DeviceError> {
        let health = &self.shared.health;
        if health.is_lost() {
            return Err(crate::DeviceError::Lost);
        }
        if !self.has_line() {
            autoreleasepool(|_| {
                let command_buffer = self.shared.raw.commandBuffer().unwrap();
                command_buffer.setLabel(Some(ns_string!("(wgpu internal) wait_for_idle")));
                commit(&command_buffer, health, None, &gate::Note::default())
                    .inspect_err(|_| health.land())
            })?;
        }
        // `waitUntilCompleted` has no limit.
        if health.drain() {
            Ok(())
        } else {
            Err(crate::DeviceError::Lost)
        }
    }
}

#[derive(Debug)]
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl crate::DynBuffer for Buffer {}

impl Buffer {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLBuffer>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }

    pub fn raw_handle(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

#[derive(Debug)]
pub struct Texture {
    /// Should be accessed using [`Texture::raw_plane`]
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    plane1: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    format: wgt::TextureFormat,
    raw_type: MTLTextureType,
    array_layers: u32,
    mip_levels: u32,
    copy_size: crate::CopyExtent,

    // The `drop_guard` field must be the last field of this struct so it is dropped last.
    // Do not add new fields after it.
    _drop_guard: Option<crate::DropGuard>,
}

impl Texture {
    /// Panics if called on a multi-plane texture
    pub fn raw_handle(&self) -> &ProtocolObject<dyn MTLTexture> {
        if self.plane1.is_some() {
            panic!("raw_handle called on a multi-plane texture");
        }

        &self.raw
    }

    /// Panics if called on a single-plane texture and `aspect` is [`crate::FormatAspects::PLANE_1`].
    pub fn raw_plane(
        &self,
        aspect: crate::FormatAspects,
    ) -> &Retained<ProtocolObject<dyn MTLTexture>> {
        match aspect {
            crate::FormatAspects::PLANE_1 => self
                .plane1
                .as_ref()
                .expect("plane_texture(PLANE_1) called on a single-plane texture"),
            crate::FormatAspects::PLANE_2 => {
                panic!("plane_texture(PLANE_2) called and 3-plane textures are unsupported")
            }
            _ => &self.raw,
        }
    }
}

impl crate::DynTexture for Texture {}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

#[derive(Debug)]
struct AttachmentInfo {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    base_mip_level: u32,
    base_array_layer: u32,
}

#[derive(Debug)]
pub struct TextureView {
    attachment: AttachmentInfo,
    raw: Retained<ProtocolObject<dyn MTLTexture>>,
    aspects: crate::FormatAspects,
}

impl crate::DynTextureView for TextureView {}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

impl TextureView {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLTexture>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct Sampler {
    raw: Retained<ProtocolObject<dyn MTLSamplerState>>,
}

impl crate::DynSampler for Sampler {}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(Sampler: Send, Sync);

impl Sampler {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLSamplerState>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

#[derive(Debug)]
pub struct BindGroupLayout {
    /// Sorted list of BGL entries.
    entries: Arc<[wgt::BindGroupLayoutEntry]>,
}

impl crate::DynBindGroupLayout for BindGroupLayout {}

#[derive(Clone, Debug, Default)]
struct ResourceData<T> {
    buffers: T,
    textures: T,
    samplers: T,
}

#[derive(Clone, Debug, Default)]
struct MultiStageData<T> {
    vs: T,
    ts: T,
    ms: T,
    fs: T,
    cs: T,
}

const NAGA_STAGES: MultiStageData<naga::ShaderStage> = MultiStageData {
    vs: naga::ShaderStage::Vertex,
    ts: naga::ShaderStage::Task,
    ms: naga::ShaderStage::Mesh,
    fs: naga::ShaderStage::Fragment,
    cs: naga::ShaderStage::Compute,
};

impl<T> ops::Index<naga::ShaderStage> for MultiStageData<T> {
    type Output = T;
    fn index(&self, stage: naga::ShaderStage) -> &T {
        match stage {
            naga::ShaderStage::Vertex => &self.vs,
            naga::ShaderStage::Fragment => &self.fs,
            naga::ShaderStage::Compute => &self.cs,
            naga::ShaderStage::Task => &self.ts,
            naga::ShaderStage::Mesh => &self.ms,
            naga::ShaderStage::RayGeneration
            | naga::ShaderStage::AnyHit
            | naga::ShaderStage::ClosestHit
            | naga::ShaderStage::Miss => unimplemented!(),
        }
    }
}

impl<T> MultiStageData<T> {
    fn map_ref<Y>(&self, fun: impl Fn(&T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(&self.vs),
            ts: fun(&self.ts),
            ms: fun(&self.ms),
            fs: fun(&self.fs),
            cs: fun(&self.cs),
        }
    }

    fn map<Y>(self, fun: impl Fn(T) -> Y) -> MultiStageData<Y> {
        MultiStageData {
            vs: fun(self.vs),
            ts: fun(self.ts),
            ms: fun(self.ms),
            fs: fun(self.fs),
            cs: fun(self.cs),
        }
    }

    /// The iteration order here is load-bearing: `Device::create_bind_group`
    /// uses it to lay out each bind group's flat per-kind resource arrays,
    /// and `CommandEncoder::set_bind_group` uses the same order to compute
    /// each stage's base offset into those arrays.
    fn iter<'a>(&'a self) -> impl Iterator<Item = &'a T> {
        iter::once(&self.vs)
            .chain(iter::once(&self.ts))
            .chain(iter::once(&self.ms))
            .chain(iter::once(&self.fs))
            .chain(iter::once(&self.cs))
    }

    /// See [`Self::iter`].
    fn iter_mut<'a>(&'a mut self) -> impl Iterator<Item = &'a mut T> {
        iter::once(&mut self.vs)
            .chain(iter::once(&mut self.ts))
            .chain(iter::once(&mut self.ms))
            .chain(iter::once(&mut self.fs))
            .chain(iter::once(&mut self.cs))
    }
}

type MultiStageResourceCounters = MultiStageData<ResourceData<ResourceIndex>>;
type MultiStageResources = MultiStageData<naga::back::msl::EntryPointResources>;

#[derive(Debug)]
struct BindGroupLayoutInfo {
    base_resource_indices: MultiStageResourceCounters,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ImmediateDataInfo {
    count: u32,
    buffer_index: ResourceIndex,
}

#[derive(Debug)]
pub struct PipelineLayout {
    bind_group_infos: [Option<BindGroupLayoutInfo>; crate::MAX_BIND_GROUPS],
    immediates_infos: MultiStageData<Option<ImmediateDataInfo>>,
    total_immediates: u32,
    per_stage_map: MultiStageResources,
    binding_array_length_map: FastHashMap<naga::ResourceBinding, u32>,
}

impl crate::DynPipelineLayout for PipelineLayout {}

#[derive(Debug)]
enum BufferLikeResource {
    Buffer {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        offset: wgt::BufferAddress,
        dynamic_index: Option<u32>,

        /// The buffer's size, if it is a [`Storage`] binding. Otherwise `None`.
        ///
        /// Buffers with the [`wgt::BufferBindingType::Storage`] binding type can
        /// hold WGSL runtime-sized arrays. When one does, we must pass its size to
        /// shader entry points to implement bounds checks and WGSL's `arrayLength`
        /// function. See `device::CompiledShader::sized_bindings` for details.
        ///
        /// [`Storage`]: wgt::BufferBindingType::Storage
        binding_size: Option<wgt::BufferSize>,

        binding_location: u32,
    },

    /// Bindless storage `binding_array`: one argument [`MTLBuffer`] (pointer table) plus element
    /// byte sizes `(array index, size)` for `_buffer_sizes` / runtime-sized arrays.
    ///
    /// [`MTLBuffer`]: objc2_metal::MTLBuffer
    StorageBindingArray {
        ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
        array_element_sizes: Vec<(u32, wgt::BufferSize)>,
        binding_location: u32,
    },
    AccelerationStructure(NonNull<ProtocolObject<dyn MTLAccelerationStructure>>),
}

#[derive(Debug)]
struct UseResourceInfo {
    uses: MTLResourceUsage,
    stages: MTLRenderStages,
    visible_in_compute: bool,
}

impl Default for UseResourceInfo {
    fn default() -> Self {
        Self {
            uses: MTLResourceUsage::empty(),
            stages: MTLRenderStages::empty(),
            visible_in_compute: false,
        }
    }
}

#[derive(Debug, Default)]
pub struct BindGroup {
    counters: MultiStageResourceCounters,
    buffers: Vec<BufferLikeResource>,
    samplers: Vec<NonNull<ProtocolObject<dyn MTLSamplerState>>>,
    textures: Vec<NonNull<ProtocolObject<dyn MTLTexture>>>,

    argument_buffers: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
    resources_to_use: HashMap<NonNull<ProtocolObject<dyn MTLResource>>, UseResourceInfo>,
}

impl crate::DynBindGroup for BindGroup {}

unsafe impl Send for BindGroup {}
unsafe impl Sync for BindGroup {}

#[derive(Debug)]
pub enum ShaderModuleSource {
    Naga(crate::NagaShader),
    Passthrough(PassthroughShader),
}

#[derive(Debug)]
pub struct PassthroughShader {
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub num_workgroups: HashMap<String, (u32, u32, u32)>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(PassthroughShader: Send, Sync);

#[derive(Debug)]
pub struct ShaderModule {
    source: ShaderModuleSource,
    runtime_checks: wgt::ShaderRuntimeChecks,
}

impl crate::DynShaderModule for ShaderModule {}

#[derive(Debug)]
struct PipelineStageInfo {
    #[allow(dead_code)]
    library: Option<Retained<ProtocolObject<dyn MTLLibrary>>>,
    immediates: Option<ImmediateDataInfo>,

    /// The buffer argument table index at which we pass runtime-sized arrays' buffer sizes.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sizes_slot: Option<naga::back::msl::Slot>,

    /// Bindings of all WGSL `storage` globals that contain runtime-sized arrays.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    sized_bindings: Vec<(naga::ResourceBinding, u32)>,

    /// Info on all bound vertex buffers, shared with the pipeline.
    vertex_buffer_mappings: Arc<[naga::back::msl::VertexBufferMapping]>,

    /// The workgroup size for compute, task or mesh stages
    raw_wg_size: MTLSize,

    /// The workgroup memory sizes for compute task or mesh stages
    work_group_memory_sizes: Vec<u32>,
}

// TODO(madsmtm): Derive this when a release with
// https://github.com/madsmtm/objc2/issues/804 is available (likely 0.4).
impl Default for PipelineStageInfo {
    fn default() -> Self {
        Self {
            library: Default::default(),
            immediates: Default::default(),
            sizes_slot: Default::default(),
            sized_bindings: Default::default(),
            vertex_buffer_mappings: Default::default(),
            raw_wg_size: MTLSize {
                width: 0,
                height: 0,
                depth: 0,
            },
            work_group_memory_sizes: Default::default(),
        }
    }
}

impl PipelineStageInfo {
    fn clear(&mut self) {
        self.immediates = None;
        self.sizes_slot = None;
        self.sized_bindings.clear();
        self.vertex_buffer_mappings = Default::default();
        self.library = None;
        self.work_group_memory_sizes.clear();
        self.raw_wg_size = MTLSize {
            width: 0,
            height: 0,
            depth: 0,
        };
    }

    fn assign_from(&mut self, other: &Self) {
        self.immediates = other.immediates;
        self.sizes_slot = other.sizes_slot;
        self.sized_bindings.clear();
        self.sized_bindings.extend_from_slice(&other.sized_bindings);
        self.vertex_buffer_mappings = Arc::clone(&other.vertex_buffer_mappings);
        self.library = Some(other.library.as_ref().unwrap().clone());
        self.raw_wg_size = other.raw_wg_size;
        self.work_group_memory_sizes.clear();
        self.work_group_memory_sizes
            .extend_from_slice(&other.work_group_memory_sizes);
    }
}

#[derive(Debug)]
pub struct RenderPipeline {
    raw: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// ICB-capable variant of `raw`, used only to execute multi-draws lowered
    /// to ICBs; `None` when the device doesn't lower multi-draws or Metal
    /// rejects the variant.
    icb_raw: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    vs_info: Option<PipelineStageInfo>,
    fs_info: Option<PipelineStageInfo>,
    ts_info: Option<PipelineStageInfo>,
    ms_info: Option<PipelineStageInfo>,
    raw_primitive_type: MTLPrimitiveType,
    raw_triangle_fill_mode: MTLTriangleFillMode,
    raw_front_winding: MTLWinding,
    raw_cull_mode: MTLCullMode,
    raw_depth_clip_mode: Option<MTLDepthClipMode>,
    depth_stencil: Option<(
        Retained<ProtocolObject<dyn MTLDepthStencilState>>,
        wgt::DepthBiasState,
    )>,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(RenderPipeline: Send, Sync);

impl crate::DynRenderPipeline for RenderPipeline {}

#[derive(Debug)]
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    cs_info: PipelineStageInfo,
}

#[cfg(send_sync)]
static_assertions::assert_impl_all!(ComputePipeline: Send, Sync);

impl crate::ComputePipeline for ComputePipeline {
    fn get_subgroup_size(&self) -> Option<u32> {
        self.raw.threadExecutionWidth().try_into().ok()
    }
}

#[derive(Debug)]
pub struct RayTracingPipeline {}

impl crate::DynRayTracingPipeline for RayTracingPipeline {}

#[derive(Debug, Clone)]
pub struct QuerySet {
    raw_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    //Metal has a custom buffer for counters.
    counter_sample_buffer: Option<Retained<ProtocolObject<dyn MTLCounterSampleBuffer>>>,
    ty: wgt::QueryType,
}

impl crate::DynQuerySet for QuerySet {}

unsafe impl Send for QuerySet {}
unsafe impl Sync for QuerySet {}

#[derive(Debug)]
pub struct Fence {
    sync: Arc<FenceSync>,
    shared_event: Option<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    /// The highest value a submission was asked to signal
    submitted: crate::AtomicFenceValue,
    /// The health of the device this fence belongs to
    health: Arc<fault::Health>,
}

impl crate::DynFence for Fence {}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

impl Fence {
    /// The value the GPU reached. Once the loss of the device is reported,
    /// all of its work counts as finished: nothing may wait for it any more.
    fn latest(&self) -> Result<crate::FenceValue, crate::DeviceError> {
        if self.health.is_lost() {
            self.health.land();
        }
        if self.health.report_loss() {
            return Err(crate::DeviceError::Lost);
        }
        if self.health.is_lost() {
            return Ok(self.submitted.load(atomic::Ordering::Acquire));
        }
        Ok(*self.sync.0.lock())
    }

    pub fn raw_shared_event(&self) -> Option<&ProtocolObject<dyn MTLSharedEvent>> {
        self.shared_event.as_deref()
    }
}

struct IndexState {
    buffer_ptr: NonNull<ProtocolObject<dyn MTLBuffer>>,
    offset: wgt::BufferAddress,
    stride: wgt::BufferAddress,
    raw_type: MTLIndexType,
}

#[derive(Default)]
struct Temp {
    binding_sizes: Vec<u32>,
    icb_argument_encoders: icb::IcbArgumentEncoderCache,
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
struct CommandState {
    blit: Option<Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>>,
    acceleration_structure_builder:
        Option<Retained<ProtocolObject<dyn MTLAccelerationStructureCommandEncoder>>>,
    render: Option<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>>,
    compute: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    /// The render stages of the open pass that wait for
    /// [`QueueShared::acceleration_structure_fence`].
    tracing_stages: MTLRenderStages,
    /// Whether the open compute pass waits for it.
    traces: bool,
    render_pipeline: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    render_pipeline_icb: Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    raw_primitive_type: MTLPrimitiveType,
    index: Option<IndexState>,
    stage_infos: MultiStageData<PipelineStageInfo>,

    /// Sizes of currently bound [`wgt::BufferBindingType::Storage`] buffers.
    ///
    /// Specifically:
    ///
    /// - The keys are [`ResourceBinding`] values (that is, the WGSL `@group`
    ///   and `@binding` attributes) for `var<storage>` global variables in the
    ///   current module that contain runtime-sized arrays.
    ///
    /// - The values are the actual sizes of the buffers currently bound to
    ///   provide those globals' contents, which are needed to implement bounds
    ///   checks and the WGSL `arrayLength` function.
    ///
    /// For each stage `S` in `stage_infos`, we consult this to find the sizes
    /// of the buffers listed in `stage_infos.S.sized_bindings`, which we must
    /// pass to the entry point.
    ///
    /// See `device::CompiledShader::sized_bindings` for more details.
    ///
    /// [`ResourceBinding`]: naga::ResourceBinding
    storage_buffer_length_map: FastHashMap<(naga::ResourceBinding, u32), wgt::BufferSize>,

    /// Sizes of currently bound vertex buffers.
    ///
    /// Unlike storage buffer bindings, these may have size zero.
    vertex_buffer_size_map: FastHashMap<u32, wgt::BufferAddress>,

    immediates: Vec<u32>,

    /// Timer query that should be executed when the next pass starts.
    pending_timer_queries: Vec<(QuerySet, u32)>,
}

// Any state in this struct that may be dirty after an abandoned encoding must
// be reset in `discard_encoding` for possible encoder reuse.
pub struct CommandEncoder {
    shared: Arc<AdapterShared>,
    queue_shared: Arc<QueueShared>,
    /// Between `begin_encoding` and `end_encoding`.
    recording: bool,
    /// The name that the command buffer gets.
    label: Option<String>,
    /// Made with the first command: see [`CommandEncoder::command_buffer`].
    raw_cmd_buf: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// `raw_cmd_buf` is that of an earlier encoding: see [`continue_encoding`](crate::CommandEncoder::continue_encoding).
    continued: bool,
    /// Of `raw_cmd_buf`, among those not submitted yet
    slot: Option<Arc<slots::Slot>>,
    state: CommandState,
    temp: Temp,
    counters: Arc<wgt::HalCounters>,
    /// Indirect-command-buffer generation work queued by multi-draw calls
    /// during render-pass recording, encoded (into the command buffer wgpu-core
    /// schedules before the pass) by
    /// [`encode_deferred_multi_draws`](crate::CommandEncoder::encode_deferred_multi_draws).
    deferred_multi_draws: Vec<icb::IcbGenerationRequest>,
    /// Objects that must stay alive until the command buffers recorded by this
    /// encoder finish executing; drained into the next finished
    /// [`CommandBuffer`] so submission keep-alive doesn't depend on
    /// [`Settings::retain_command_buffer_references`].
    deferred_multi_draw_resources: Vec<icb::IcbExecutionResources>,
    /// The device's ICB lowering state; see [`Device::icb`].
    icb: Option<Arc<icb::IcbContext>>,
    /// The device's, which counts the failures of its submissions
    health: Arc<fault::Health>,
    /// The queue's fence when this command buffer began
    acceleration_structure_fence: Option<Retained<ProtocolObject<dyn MTLFence>>>,
    note: gate::Note,
}

impl fmt::Debug for CommandEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandEncoder")
            .field("raw_cmd_buf", &self.raw_cmd_buf)
            .finish()
    }
}

unsafe impl Send for CommandEncoder {}
unsafe impl Sync for CommandEncoder {}

#[derive(Debug)]
pub struct CommandBuffer {
    /// `None` when nothing was recorded.
    raw: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// `raw` is that of an earlier `CommandBuffer`, which stands for both.
    continued: bool,
    /// Given back when this is committed or, after `raw`, dropped
    slot: Option<Arc<slots::Slot>>,
    /// Keeps ICBs and their argument buffers alive for the lifetime of this
    /// command buffer even when Metal is not retaining encoded references.
    _icb_resources: Vec<icb::IcbExecutionResources>,
    note: gate::Note,
}

impl crate::DynCommandBuffer for CommandBuffer {}

unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

#[derive(Debug)]
pub struct PipelineCache;

impl crate::DynPipelineCache for PipelineCache {}

#[derive(Debug)]
pub struct AccelerationStructure {
    raw: Retained<ProtocolObject<dyn MTLAccelerationStructure>>,
}

impl AccelerationStructure {
    fn as_raw(&self) -> NonNull<ProtocolObject<dyn MTLAccelerationStructure>> {
        unsafe { NonNull::new_unchecked(Retained::as_ptr(&self.raw) as *mut _) }
    }
}

impl crate::DynAccelerationStructure for AccelerationStructure {}
unsafe impl Send for AccelerationStructure {}
unsafe impl Sync for AccelerationStructure {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OsType {
    Macos,
    Ios,
    Tvos,
    VisionOs,
}
