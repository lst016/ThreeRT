//! The process-wide wgpu instance/adapter/device/queue, and the error sink that turns wgpu's
//! errors into WebGPU error scopes and `uncapturederror` events.
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::fmt;

/// The shared GPU: one wgpu device for the whole process (JS pages and the host's own
/// renderers use the same `Device`/`Queue`).
pub struct Gpu {
    #[cfg(feature = "ray-query")]
    pub context: threert_reconstruction::Context,
    #[cfg(not(feature = "ray-query"))]
    pub context: threert_gpu::GpuContext,
    /// WebGPU names of the features pages see (subset of the device's features)
    pub js_features: Vec<&'static str>,
}

impl std::ops::Deref for Gpu {
    type Target = threert_gpu::GpuContext;
    fn deref(&self) -> &Self::Target { &self.context }
}

impl AsRef<Gpu> for Gpu {
    #[inline]
    fn as_ref(&self) -> &Gpu { self }
}

/// Options for [`crate::init`].
#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Extra wgpu features the host's own renderers need (requested only if the adapter has them).
    pub extra_features: wgpu::Features,
    /// `wgpu::InstanceFlags` debug/validation (default: off; `THREERT_WGPU_DEBUG=1` turns it on).
    pub debug: bool,
    /// Adapter power preference (`HighPerformance` by default; `LowPower` for ambient/wallpaper hosts).
    pub power_preference: wgpu::PowerPreference,
    /// Memory allocation hint (`Performance` by default; `MemoryUsage` for low-footprint hosts).
    pub memory_hints: wgpu::MemoryHints,
    /// Where compiled pipelines are kept between runs. THREERT_PIPELINE_CACHE=<directory> names another place, and empty
    /// turns it off (off by default).
    pub pipeline_cache: Option<std::path::PathBuf>,
    /// Allow NGX extension negotiation before the shared device is created.
    #[cfg(feature = "ray-query")]
    pub allow_dlss: bool,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            extra_features: wgpu::Features::empty(),
            debug: false,
            power_preference: wgpu::PowerPreference::HighPerformance,
            memory_hints: wgpu::MemoryHints::Performance,
            pipeline_cache: None,
            #[cfg(feature = "ray-query")]
            allow_dlss: true,
        }
    }
}

#[cfg(not(target_os = "android"))]
pub type Handle = &'static Gpu;
#[cfg(target_os = "android")]
pub type Handle = std::sync::Arc<Gpu>;
#[cfg(not(target_os = "android"))]
static GPU: OnceLock<Gpu> = OnceLock::new();
#[cfg(target_os = "android")]
static GPU: Mutex<Option<Handle>> = Mutex::new(None);
static INIT: Mutex<()> = Mutex::new(());
static INVALID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Some shared dependencies build wgpu's full set of backends. Android
// surfaces, the native raster path and PocketJS all use one Vulkan device.
#[cfg(target_os = "android")]
const BACKENDS: wgpu::Backends = wgpu::Backends::VULKAN;
#[cfg(not(target_os = "android"))]
const BACKENDS: wgpu::Backends = wgpu::Backends::PRIMARY;

pub fn init(opts: &GpuOptions) -> Result<Handle, String> {
    let _guard = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(g) = get() {
        #[cfg(target_os = "android")]
        if is_lost() {
            return Err("Vulkan device lost. Reopen the scene.".into());
        }
        return Ok(g);
    }
    #[cfg(target_os = "macos")]
    if let Some(reason) = crate::stuck::reason() {
        return Err(reason);
    }
    let debug = opts.debug || std::env::var_os("THREERT_WGPU_DEBUG").is_some() || std::env::var_os("POCKET_WGPU_DEBUG").is_some();
    let backends = BACKENDS;
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    let backends = wgpu::Backends::from_env().map_or(backends, |requested| requested & backends);
    let desc = wgpu::InstanceDescriptor {
        backends,
        flags: if debug { wgpu::InstanceFlags::debugging() } else { wgpu::InstanceFlags::empty() },
        ..threert_gpu::instance_descriptor()
    };
    let prefer_rays = cfg!(feature = "ray-query") && opts.extra_features.contains(threert_gpu::RAY_QUERY)
        && threert_gpu::rays_allowed();
    let (instance, adapter) = pollster::block_on(threert_gpu::select_adapter(desc, opts.power_preference, prefer_rays))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
    let have = adapter.features();
    let mut want = opts.extra_features & have;
    if !prefer_rays { want.remove(threert_gpu::RAY_QUERY); }
    let cache_dir = match std::env::var_os("THREERT_PIPELINE_CACHE") {
        Some(named) => Some(std::path::PathBuf::from(named)).filter(|d| !d.as_os_str().is_empty()),
        None => opts.pipeline_cache.clone(),
    };
    if cache_dir.is_some() {
        want |= threert_gpu::pipeline_cache::PipelineCache::feature(&adapter, &adapter.get_info()).unwrap_or_default();
    }
    let mut js_features = vec!["core-features-and-limits"];
    for (name, f) in fmt::FEATURES {
        if have.contains(*f) {
            want |= *f;
            js_features.push(name);
        }
    }
    #[cfg(feature = "ray-query")]
    if want.contains(threert_gpu::RAY_QUERY) && crate::ray::texture_tables(have, &adapter.limits()) {
        want |= crate::ray::TEXTURE_TABLES;
        js_features.push("threert-texture-tables");
    }
    let descriptor = threert_gpu::device_descriptor("threert-webgpu", want, adapter.limits(), opts.memory_hints.clone());
    #[cfg(feature = "ray-query")]
    let request = threert_reconstruction::Context::request_with_dlss(
        instance, adapter, descriptor, crate::ray::FEATURES, cache_dir.as_deref(), opts.allow_dlss,
    );
    #[cfg(not(feature = "ray-query"))]
    let request = threert_gpu::GpuContext::request(instance, adapter, descriptor, wgpu::Features::empty(), cache_dir.as_deref());
    let context = pollster::block_on(request).map_err(|e| format!("request_device: {e}"))?;
    let device = &context.device;
    device.on_uncaptured_error(std::sync::Arc::new(sink_wgpu));
    device.set_device_lost_callback(|reason, msg| {
        if !matches!(reason, wgpu::DeviceLostReason::Destroyed) {
            INVALID.store(true, std::sync::atomic::Ordering::Release);
            if let Some(log) = ERROR_LOG.get() {
                log(ErrKind::Internal, &format!("device lost ({reason:?}): {msg}"));
            }
            eprintln!("[webgpu] device lost: {msg}");
            *LOST.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
            // The page looks at its errors next, and at the loss with them.
            HAS_UNCAPTURED.store(true, Ordering::Relaxed);
        }
    });
    let created = Gpu { context, js_features };
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if crate::submit_mode() == crate::SubmitMode::Threaded {
        start_line(&created.queue);
    }
    #[cfg(not(target_os = "android"))]
    if GPU.set(created).is_ok() {
        keep_pipelines();
    }
    #[cfg(target_os = "android")]
    { *GPU.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::new(created)); }
    Ok(get().unwrap())
}

/// Saves the pipeline cache while the program runs. The data of a large game takes a tenth of a second to read and write.
#[cfg(not(target_os = "android"))]
fn keep_pipelines() {
    let mut pace = Default::default();
    if !get().is_some_and(|g| g.settle_pipeline_cache(&mut pace)) {
        return;
    }
    let _ = std::thread::Builder::new().name("pipeline cache".into()).spawn(move || {
        while !is_lost() && get().is_some_and(|g| g.settle_pipeline_cache(&mut pace)) {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    });
}

#[cfg(not(target_os = "android"))]
pub fn get() -> Option<Handle> {
    GPU.get()
}

#[cfg(target_os = "android")]
pub fn get() -> Option<Handle> {
    GPU.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn is_lost() -> bool {
    INVALID.load(std::sync::atomic::Ordering::Acquire)
}

/// Why the device was lost, as the page is told through `GPUDevice.lost`.
pub fn lost_reason() -> Option<String> {
    let reason = LOST.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    if let Some(fatal) = get().and_then(|g| metal_faults(&g.device)).and_then(|f| f.fatal) {
        return Some(format!("{reason}: {fatal}"));
    }
    Some(reason)
}

/// Lets Metal compile in as many processes as threads ask for it. (Without, an M4 Max with macOS 26 does so as well.)
#[cfg(target_os = "macos")]
pub(crate) fn compile_at_once(device: &wgpu::Device) {
    use objc2_metal::MTLDevice as _;
    // SAFETY: this only changes a setting of the device.
    if let Some(device) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
        if objc2::available!(macos = 13.3) {
            device.raw_device().setShouldMaximizeConcurrentCompilation(true);
        }
    }
}

/// What the finished command buffers reported (renderer/third_party/wgpu-hal/src/metal/fault.rs).
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn metal_faults(device: &wgpu::Device) -> Option<wgpu::hal::metal::GpuFaults> {
    // SAFETY: the device is only asked for its counters.
    Some(unsafe { device.as_hal::<wgpu::hal::api::Metal>() }?.gpu_faults())
}

/// How long the parts of dispatches with rays were on the GPU since the last call: plan, index and milliseconds
#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
pub(crate) fn tile_times(device: &wgpu::Device) -> Vec<(u32, u32, f64)> {
    // SAFETY: as above.
    let times = unsafe { device.as_hal::<wgpu::hal::api::Metal>() }.map(|device| device.take_pass_times());
    times.into_iter().flatten().filter_map(|(label, time)| {
        let (plan, index) = crate::cmd::tile_of(&label)?;
        Some((plan, index, time.as_secs_f64() * 1e3))
    }).collect()
}

/// `THREERT_RAY_TILES=8x4` cuts every dispatch with rays over the picture into 8 columns and 4 rows.
#[cfg(all(feature = "gpu-fault-test", target_os = "macos"))]
pub(crate) fn fixed_tiles() -> Option<(u32, u32)> {
    let text = std::env::var("THREERT_RAY_TILES").ok()?;
    let grid = text.split_once('x').and_then(|(x, y)| Some((x.parse().ok()?, y.parse().ok()?)));
    // A run with a misspelled grid would show nothing.
    // More would run out of command buffers.
    let grid = grid.filter(|&(x, y)| x > 0 && y > 0 && x <= 256 && y <= 256 && x * y <= 256);
    Some(grid.unwrap_or_else(|| panic!("THREERT_RAY_TILES: {text:?} is no grid of 256 tiles or fewer")))
}

/// How long the page waited in this frame until its builds were confirmed, in nanoseconds
#[cfg(all(feature = "gpu-fault-test", target_os = "macos"))]
pub(crate) static CONFIRMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Ends the line of a frame in the log of a build for tests (renderer/third_party/wgpu-hal/src/metal/frame_log.rs).
#[cfg(all(feature = "gpu-fault-test", target_os = "macos"))]
fn waited_text() -> String {
    let waited = CONFIRMED.swap(0, std::sync::atomic::Ordering::Relaxed);
    format!("; waited {:.1} ms to confirm them", waited as f64 / 1e6)
}

/// Calls `f` with the queue of Metal, once everything the renderer submitted before is in line there.
#[cfg(any(target_os = "macos", target_os = "ios"))]
fn metal_queue<R>(queue: &wgpu::Queue, f: impl FnOnce(&wgpu::hal::metal::Queue) -> R) -> Option<R> {
    // SAFETY: none of the functions used here submits, destroys or keeps anything.
    Some(f(&*unsafe { queue.as_hal::<wgpu::hal::api::Metal>() }?))
}

/// Lets a thread of the queue wait where one command buffer has to end before the next, and not whoever submits them.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn start_line(queue: &wgpu::Queue) {
    if metal_queue(queue, |queue| queue.start_line()) == Some(false) {
        eprintln!("[webgpu] the queue has no thread of its own: submissions wait for the GPU");
    }
}

#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
pub(crate) fn has_line(queue: &wgpu::Queue) -> bool {
    metal_queue(queue, |queue| queue.has_line()) == Some(true)
}

#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
pub(crate) fn allow_rays(queue: &wgpu::Queue, failures: u64) {
    metal_queue(queue, |queue| queue.allow_rays(failures));
}

/// What the GPU found out about the shapes of a scene, to be read once it is done with them
#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
pub(crate) struct Looks {
    /// The buffers, and for each the shapes in it: where, and whether it has so many corners that they may not be in one point
    list: Vec<(objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>, Vec<(u32, bool)>)>,
}
// SAFETY: a buffer of Metal may be used on every thread.
#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
unsafe impl Send for Looks {}

#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
impl Looks {
    pub(crate) fn new() -> Self {
        Self { list: Vec::new() }
    }

    pub(crate) fn add(&mut self, buffer: &wgpu::Buffer, shapes: Vec<(u32, bool)>) -> bool {
        use objc2_metal::{MTLBuffer as _, MTLResource as _};
        // SAFETY: the buffer is only read, by the CPU, and kept until then.
        let Some(raw) = (unsafe { buffer.as_hal::<wgpu::hal::api::Metal>() }) else { return false };
        let raw = objc2::Message::retain(raw.raw_handle());
        let end = shapes.iter().map(|s| (s.0 as usize + 1) * 16).max().unwrap_or(0);
        if raw.storageMode() != objc2_metal::MTLStorageMode::Shared || end > raw.length() {
            return false;
        }
        self.list.push((raw, shapes));
        true
    }

    /// Whether no shape is broken. As `shapeVerdict` in packages/three/src/hybrid/scene/shape-check.ts.
    pub(crate) fn whole(&self) -> bool {
        use objc2_metal::MTLBuffer as _;
        self.list.iter().all(|(buffer, shapes)| {
            let words = buffer.contents().as_ptr().cast::<u32>();
            shapes.iter().all(|&(at, many)| {
                // SAFETY: `add` compared it with the length, and the GPU is done with what wrote it.
                let word = |i: usize| unsafe { words.add(at as usize * 4 + i).read_volatile() };
                whole_shape([word(0), word(1), word(2)], many)
            })
        })
    }
}

/// `lost`: corners that are no numbers. `key`: zero when the program has not run. `spread`: two corners differ.
#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
fn whole_shape([lost, key, spread]: [u32; 3], many: bool) -> bool {
    lost == 0 && (key == 0 || spread != 0 || !many)
}

#[cfg(all(test, feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
#[test]
fn a_shape_is_whole_as_the_page_sees_it() {
    for (words, many, whole) in [([0, 0, 0], true, true), ([1, 5, 1], false, false), ([0, 5, 1], true, true),
        ([0, 5, 0], true, false), ([0, 5, 0], false, true)] {
        assert_eq!(whole_shape(words, many), whole, "{words:?}");
    }
}

/// The rays behind this go once the builds before it are known to have succeeded and no shape is broken.
#[cfg(all(feature = "ray-query", any(target_os = "macos", target_os = "ios")))]
pub(crate) fn confirm_rays(queue: &wgpu::Queue, failures: u64, built: wgpu::hal::metal::Built,
        whole: impl FnOnce() -> bool + Send + 'static) {
    metal_queue(queue, |queue| queue.confirm_rays(failures, built, whole));
}

/// Whether what is recorded should be submitted before more is. Every pass is a command buffer of its own, Metal makes no
/// more than 4096 of them, and the rays of one view can take half of those when they go in small tiles.
pub(crate) fn is_crowded(_queue: &wgpu::Queue) -> bool {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    return metal_queue(_queue, |queue| queue.is_crowded()) == Some(true);
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    false
}

/// The page has recorded a frame, and [`frame_over`] will follow.
pub(crate) fn expect_frame(_queue: &wgpu::Queue) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    metal_queue(_queue, |queue| queue.expect_frame());
}

/// Everything of a frame is submitted, and its image presented.
pub(crate) fn frame_over(_queue: &wgpu::Queue) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        #[cfg(all(feature = "gpu-fault-test", target_os = "macos"))]
        let text = waited_text();
        #[cfg(not(all(feature = "gpu-fault-test", target_os = "macos")))]
        let text = String::new();
        metal_queue(_queue, |queue| {
            if queue.has_line() {
                return queue.end_frame(text);
            }
            #[cfg(all(feature = "gpu-fault-test", target_os = "macos"))]
            wgpu::hal::metal::end_frame(text);
        });
    }
}

/// With the frame the page is about to record, no more than two are on their way.
pub(crate) fn pace(_queue: &wgpu::Queue) {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    metal_queue(_queue, |queue| queue.wait_frames(1));
}

/// Waits until every submitted command buffer has reported, so that [`metal_faults`] misses none of them.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn settle_metal(device: &wgpu::Device) {
    // SAFETY: as above.
    if let Some(device) = unsafe { device.as_hal::<wgpu::hal::api::Metal>() } {
        device.settled_gpu_faults();
    }
}

/// Called only at the boundary between Android pages, once the previous
/// scene and its surface, UI, command buffers and cache have been released.
#[cfg(target_os = "android")]
pub fn retire_lost_device() {
    let _guard = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if !is_lost() { return; }
    let old = GPU.lock().unwrap_or_else(|e| e.into_inner()).take();
    drop(old);
    LOST.lock().unwrap_or_else(|e| e.into_inner()).take();
    INVALID.store(false, std::sync::atomic::Ordering::Release);
}
/// Set when the device is lost (reported to pages through `GPUDevice.lost`).
pub static LOST: Mutex<Option<String>> = Mutex::new(None);

// ------------------------------------------------------------------------------------------ errors

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrKind {
    Validation = 0,
    OutOfMemory = 1,
    Internal = 2,
}

/// Native hosts without a stderr stream can route errors to their own diagnostic sink.
/// The page still receives its normal uncaptured-error events. The callback must not
/// re-enter the GPU. Only the first ten distinct errors in each page are logged here.
static ERROR_LOG: OnceLock<fn(ErrKind, &str)> = OnceLock::new();
pub fn set_error_log(log: fn(ErrKind, &str)) {
    let _ = ERROR_LOG.set(log);
}

static BEFORE_COMMANDS: OnceLock<fn()> = OnceLock::new();
/// Called before a page's commands are recorded, on the thread that records them.
pub fn set_before_commands(look: fn()) {
    let _ = BEFORE_COMMANDS.set(look);
}
pub(crate) fn before_commands() {
    if let Some(look) = BEFORE_COMMANDS.get() {
        look();
    }
}

impl ErrKind {
    pub fn from_filter(s: &str) -> Option<ErrKind> {
        match s {
            "validation" => Some(ErrKind::Validation),
            "out-of-memory" => Some(ErrKind::OutOfMemory),
            "internal" => Some(ErrKind::Internal),
            _ => None,
        }
    }
}

struct Scope {
    id: u64,
    filter: ErrKind,
    /// The first one.
    error: Option<(ErrKind, String)>,
    /// How much was created in it and may still fail.
    open: u32,
}

/// The scopes that an error goes to which is only known later, for each kind that it can be of.
pub(crate) struct Late([(ErrKind, Option<u64>); 2]);

/// What the page gets for a scope: its error, or a token for it.
#[derive(Debug, PartialEq)]
pub enum Popped {
    Now(Option<(ErrKind, String)>),
    Later(f64),
}

#[derive(Default)]
struct Sink {
    /// WebGPU error scopes of the page, innermost last.
    scopes: Vec<Scope>,
    /// Those that the page has popped while something in them was still compiling, and their tokens.
    popped: Vec<(Scope, f64)>,
    /// The outcome of those, for the page's next poll.
    settled: Vec<(f64, Option<(ErrKind, String)>)>,
    last_scope: u64,
    uncaptured: Vec<(ErrKind, String)>,
    /// >0 while the binding performs internal operations whose errors must not reach the page
    suppress: u32,
    logged: u32,
    seen: Vec<(ErrKind, String)>,
}

static SINK: Mutex<Sink> = Mutex::new(Sink {
    scopes: Vec::new(), popped: Vec::new(), settled: Vec::new(), last_scope: 0, uncaptured: Vec::new(), suppress: 0, logged: 0, seen: Vec::new(),
});
static HAS_UNCAPTURED: AtomicBool = AtomicBool::new(false);
static SCOPE_DEPTH: AtomicU32 = AtomicU32::new(0);

fn sink() -> std::sync::MutexGuard<'static, Sink> {
    SINK.lock().unwrap_or_else(|e| e.into_inner())
}

/// wgpu writes the causes into a validation error's description. An out-of-memory error only has them as sources,
/// and its own text names no more than the call.
fn with_causes(e: &(dyn std::error::Error + 'static)) -> String {
    let mut out = e.to_string();
    let mut next = e.source();
    while let Some(cause) = next {
        out.push_str("\n  ");
        out.push_str(&cause.to_string());
        next = cause.source();
    }
    out
}

pub(crate) fn describe(e: wgpu::Error) -> (ErrKind, String) {
    match e {
        wgpu::Error::OutOfMemory { source } => (ErrKind::OutOfMemory, with_causes(&*source)),
        wgpu::Error::Validation { description, .. } => (ErrKind::Validation, description),
        wgpu::Error::Internal { description, .. } => (ErrKind::Internal, description),
    }
}

pub(crate) fn sink_wgpu(e: wgpu::Error) {
    let (kind, msg) = describe(e);
    report(kind, msg);
}

thread_local! {
    static LOCAL_SUPPRESS: Cell<u32> = const { Cell::new(0) };
    static LOCAL_UNSCOPED: Cell<bool> = const { Cell::new(false) };
    static LOCAL_CAPTURE: RefCell<Vec<Option<String>>> = const { RefCell::new(Vec::new()) };
}

/// Report an error the WebGPU way: into the innermost matching error scope, else as an
/// uncaptured error (logged, and dispatched to the page's `onuncapturederror`).
pub fn report(kind: ErrKind, msg: String) {
    if LOCAL_SUPPRESS.get() > 0 {
        return;
    }
    let captured = LOCAL_CAPTURE.with(|stack| {
        if let Some(slot) = stack.borrow_mut().last_mut() {
            slot.get_or_insert_with(|| msg.clone());
            true
        } else {
            false
        }
    });
    if captured {
        return;
    }
    let mut s = sink();
    if s.suppress > 0 {
        return;
    }
    if let Some(scope) = s.scopes.iter_mut().rev().find(|scope| scope.filter == kind && !LOCAL_UNSCOPED.get()) {
        scope.error.get_or_insert((kind, msg));
        return;
    }
    uncaptured(&mut s, kind, msg);
}

fn uncaptured(s: &mut Sink, kind: ErrKind, msg: String) {
    if kind == ErrKind::OutOfMemory {
        let mut o = OUT_OF_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        o.0 += 1;
        o.1.clone_from(&msg);
    }
    if let Some(log) = ERROR_LOG.get() {
        if s.seen.len() < 10 && !s.seen.iter().any(|(k, m)| *k == kind && *m == msg) {
            s.seen.push((kind, msg.clone()));
            log(kind, &msg);
        }
    } else if s.logged < 64 {
        s.logged += 1;
        eprintln!("[webgpu] uncaptured {kind:?} error: {msg}");
    }
    if s.uncaptured.len() < 256 {
        s.uncaptured.push((kind, msg));
        HAS_UNCAPTURED.store(true, Ordering::Relaxed);
    }
}

/// Out-of-memory errors no error scope took, and the last one's text. A page whose every frame runs out of GPU memory
/// draws nothing new; its host can stop it with that reason (android/native src/ios.rs) rather than show a still picture.
static OUT_OF_MEMORY: Mutex<(u64, String)> = Mutex::new((0, String::new()));

pub fn out_of_memory() -> (u64, String) {
    OUT_OF_MEMORY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn validation(msg: impl Into<String>) {
    report(ErrKind::Validation, msg.into());
}

/// Errors on this thread belong to none of the page's scopes. The replay worker gets no work while one is open, so
/// whatever it reports was submitted before.
pub(crate) fn unscoped() {
    LOCAL_UNSCOPED.set(true);
}

pub(crate) fn has_scope() -> bool {
    SCOPE_DEPTH.load(Ordering::Relaxed) != 0
}

pub fn push_scope(filter: ErrKind) {
    let mut s = sink();
    s.last_scope += 1;
    let id = s.last_scope;
    s.scopes.push(Scope { id, filter, error: None, open: 0 });
    SCOPE_DEPTH.store(s.scopes.len() as u32, Ordering::Relaxed);
}

/// `Err` when the stack is empty (an OperationError for the page).
pub fn pop_scope() -> Result<Popped, ()> {
    let mut s = sink();
    let scope = s.scopes.pop().ok_or(())?;
    SCOPE_DEPTH.store(s.scopes.len() as u32, Ordering::Relaxed);
    if scope.open == 0 {
        return Ok(Popped::Now(scope.error));
    }
    let token = crate::token();
    s.popped.push((scope, token));
    Ok(Popped::Later(token))
}

/// How much of what was created in the innermost scope may still fail.
pub(crate) fn open_in_scope() -> u32 {
    sink().scopes.last().map_or(0, |scope| scope.open)
}

/// Something is created now, and what is wrong with it is known later ([`settle`]). A scope that the page pops until then
/// has no outcome yet.
pub(crate) fn late() -> Late {
    let mut s = sink();
    Late([ErrKind::Validation, ErrKind::OutOfMemory].map(|kind| {
        let scope = s.scopes.iter_mut().rev().find(|scope| scope.filter == kind);
        (kind, scope.map(|scope| { scope.open += 1; scope.id }))
    }))
}

pub(crate) fn settle(late: Late, mut error: Option<(ErrKind, String)>) {
    let mut s = sink();
    let s = &mut *s;
    for (kind, id) in late.0 {
        let Some(id) = id else { continue };
        let Some(scope) = s.scopes.iter_mut().chain(s.popped.iter_mut().map(|(scope, _)| scope)).find(|scope| scope.id == id) else { continue };
        scope.open -= 1;
        if let Some(error) = error.take_if(|(k, _)| *k == kind) {
            scope.error.get_or_insert(error);
        }
    }
    s.settled.extend(s.popped.extract_if(.., |(scope, _)| scope.open == 0).map(|(scope, token)| (token, scope.error)));
    // Nobody watched for it then. A scope that is open by now has nothing to do with it.
    if let Some((kind, msg)) = error {
        uncaptured(s, kind, msg);
    }
}

pub(crate) fn take_settled() -> Vec<(f64, Option<(ErrKind, String)>)> {
    std::mem::take(&mut sink().settled)
}

pub fn take_uncaptured() -> Vec<(ErrKind, String)> {
    let mut s = sink();
    HAS_UNCAPTURED.store(false, Ordering::Relaxed);
    std::mem::take(&mut s.uncaptured)
}

pub fn has_uncaptured() -> bool {
    HAS_UNCAPTURED.load(Ordering::Relaxed)
}

/// Run `f` with errors swallowed (internal bookkeeping calls that may legitimately fail).
pub fn quietly<R>(f: impl FnOnce() -> R) -> R {
    struct Guard(u32);
    impl Drop for Guard {
        fn drop(&mut self) { LOCAL_SUPPRESS.set(self.0); }
    }
    let prev = LOCAL_SUPPRESS.get();
    LOCAL_SUPPRESS.set(prev + 1);
    let _guard = Guard(prev);
    f()
}

/// Run `f` inside a thread-local private validation scope; returns its result and the first error.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Option<String>) {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            LOCAL_CAPTURE.with(|stack| { let _ = stack.borrow_mut().pop(); });
        }
    }
    LOCAL_CAPTURE.with(|stack| stack.borrow_mut().push(None));
    let guard = Guard;
    let r = f();
    std::mem::forget(guard);
    let first = LOCAL_CAPTURE.with(|stack| stack.borrow_mut().pop().flatten());
    (r, first)
}

/// Drop the page's scopes and queued errors (page reset).
pub fn reset_errors() {
    let mut s = sink();
    s.scopes.clear();
    s.popped.clear();
    s.settled.clear();
    s.uncaptured.clear();
    s.logged = 0;
    s.seen.clear();
    SCOPE_DEPTH.store(0, Ordering::Relaxed);
    HAS_UNCAPTURED.store(false, Ordering::Relaxed);
}

/// The errors of the page are those of the process, for one test at a time.
#[cfg(test)]
pub(crate) fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ALONE: Mutex<()> = Mutex::new(());
    let guard = ALONE.lock().unwrap_or_else(|e| e.into_inner());
    reset_errors();
    guard
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_backends_exclude_gl() {
        assert!(!BACKENDS.contains(wgpu::Backends::GL));
        #[cfg(target_os = "android")]
        assert_eq!(BACKENDS, wgpu::Backends::VULKAN);
        #[cfg(not(target_os = "android"))]
        assert_eq!(BACKENDS, wgpu::Backends::PRIMARY);
    }

    #[test]
    fn an_error_keeps_its_causes() {
        #[derive(Debug)]
        struct Outer(std::fmt::Error);
        impl std::fmt::Display for Outer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("In Queue::submit") }
        }
        impl std::error::Error for Outer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> { Some(&self.0) }
        }
        assert_eq!(with_causes(&Outer(std::fmt::Error)), format!("In Queue::submit\n  {}", std::fmt::Error));
    }

    #[test]
    fn scopes_capture_by_filter() {
        let _alone = alone();
        push_scope(ErrKind::Validation);
        push_scope(ErrKind::OutOfMemory);
        report(ErrKind::Validation, "a".into());
        report(ErrKind::Validation, "b".into());
        assert_eq!(pop_scope(), Ok(Popped::Now(None)), "the OOM scope saw nothing");
        assert_eq!(pop_scope(), Ok(Popped::Now(Some((ErrKind::Validation, "a".into())))), "first error wins");
        assert_eq!(pop_scope(), Err(()), "empty stack");
        report(ErrKind::Internal, "c".into());
        assert!(has_uncaptured());
        assert_eq!(take_uncaptured(), vec![(ErrKind::Internal, "c".into())]);
        quietly(|| report(ErrKind::Validation, "d".into()));
        assert!(!has_uncaptured());
        let ((), e) = capture(|| validation("e"));
        assert_eq!(e.as_deref(), Some("e"));
        assert!(!has_uncaptured());
    }

    #[test]
    fn a_popped_scope_waits_for_what_was_created_in_it() {
        let _alone = alone();
        let bad = |message: &str| Some((ErrKind::Validation, message.to_string()));
        let outside = late();
        push_scope(ErrKind::OutOfMemory);
        push_scope(ErrKind::Validation);
        let (first, second) = (late(), late());
        assert_eq!(open_in_scope(), 2);
        let Ok(Popped::Later(token)) = pop_scope() else { panic!("nothing is open") };
        // The next one has nothing to do with it.
        push_scope(ErrKind::Validation);
        settle(first, bad("a"));
        assert_eq!(take_settled(), vec![], "one is still open");
        settle(second, bad("b"));
        assert_eq!(take_settled(), vec![(token, bad("a"))]);
        settle(outside, bad("c"));
        assert_eq!(take_uncaptured(), vec![(ErrKind::Validation, "c".into())]);
        assert_eq!(pop_scope(), Ok(Popped::Now(None)));
        assert_eq!(pop_scope(), Ok(Popped::Now(None)), "what was open in it is done");
        // An error of a kind that nobody watches.
        push_scope(ErrKind::Validation);
        settle(late(), Some((ErrKind::OutOfMemory, "d".into())));
        assert_eq!(pop_scope(), Ok(Popped::Now(None)));
        assert_eq!(take_uncaptured(), vec![(ErrKind::OutOfMemory, "d".into())]);
    }
}
