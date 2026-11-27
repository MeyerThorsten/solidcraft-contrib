//! The window's graphics device and surfaces, outside egui (step 1 of owning the window painter).
//!
//! eframe draws through `egui_wgpu::winit::Painter`, which SolidCraft carries patched in
//! `vendor/egui` (vendor/README.md): every crash the window's device and surface handling met was
//! fixed there. This crate holds that same handling as our own code, on egui-wgpu's public API
//! only (its `Renderer`, `ScreenDescriptor`, `RendererOptions`, `SurfaceConfig`,
//! `SurfaceErrorAction` and screen capture), so that a window runner of our own can draw with a
//! stock egui-wgpu and recover a lost device instead of restarting the app. Nothing uses it yet.
//!
//! What it holds, each from the vendored painter:
//! - adapter choice that may defer to wgpu's request (`DeviceSetup::select`, #5986), the startup
//!   steps the crash journal names (`set_startup_hook`, #1215), MSAA clamped to the device
//!   (`supported_msaa_samples`, #329) and 1x on OpenGL (`effective_msaa_samples`), the egui
//!   renderer created under error scopes (`GpuError::CreateRenderer`, #6648);
//! - the lost-device flag and frame texture hand-back (`DeviceLost`, `AcquiredFrame`; #4172,
//!   #6528, #7148, #10240);
//! - surface configures under error scopes with a back-off and recreate (`ConfigureRetry`,
//!   `configure_captured`; #1935, #7007), the captured acquire, the stalled-acquire count
//!   (`stalled_frames`, #3321), Mailbox for windows other than the main one
//!   (`viewport_present_mode`, #9118), the surface clamped to the largest texture
//!   (`clamp_surface_extent`, #869) and the drawable acquired before paint callbacks are prepared
//!   (#1791), all in [`painter::Painter`].
//!
//! Not here: the blur's frame compositor (`egui_wgpu::FrameCompositor`, #8876), which needs the
//! renderer's own mesh buffers; it stays in vendor/egui until the runner composes the frame.

pub use egui_wgpu;
pub use egui_wgpu::wgpu;

use std::sync::Arc;

use egui::epaint::mutex::RwLock;

pub mod painter;
pub mod runner;

/// An error getting the window's graphics up.
#[derive(thiserror::Error, Debug)]
pub enum GpuError {
    #[error(transparent)]
    RequestAdapter(#[from] wgpu::RequestAdapterError),
    #[error("Adapter selection failed: {0}")]
    AdapterSelection(String),
    #[error("There was no valid format for the surface at all.")]
    NoSurfaceFormatsAvailable,
    #[error(transparent)]
    RequestDevice(#[from] wgpu::RequestDeviceError),
    /// The device refused the egui renderer (its pipeline), so startup can try another backend.
    #[error("Could not create the egui renderer: {0}")]
    CreateRenderer(wgpu::Error),
    #[error(transparent)]
    CreateSurface(#[from] wgpu::CreateSurfaceError),
    #[error(transparent)]
    Handle(#[from] winit::raw_window_handle::HandleError),
}

/// Chooses the adapter among those enumerated (and the window's surface, for compatibility):
/// `Ok(None)` asks wgpu for one by [`DeviceSetup::power_preference`].
pub type AdapterSelector = Arc<dyn Fn(&[wgpu::Adapter], Option<&wgpu::Surface<'_>>) -> Result<Option<wgpu::Adapter>, String> + Send + Sync>;

/// How the window's device is opened.
#[derive(Clone)]
pub struct DeviceSetup {
    pub power_preference: wgpu::PowerPreference,
    pub select: Option<AdapterSelector>,
    pub device_descriptor: Arc<dyn Fn(&wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> + Send + Sync>,
}

/// What the painter does with a surface: its present mode and frame latency, and what a failed
/// acquire leads to.
#[derive(Clone)]
pub struct WindowConfig {
    pub device: DeviceSetup,
    pub surface: egui_wgpu::SurfaceConfig,
    pub on_surface_status: Arc<dyn Fn(&wgpu::CurrentSurfaceTexture) -> egui_wgpu::SurfaceErrorAction + Send + Sync>,
}

/// What a failed acquire leads to: egui-wgpu's default, except that a `Validation` status (the
/// acquire's error was captured; most often the surface has no configuration, #7007)
/// reconfigures the surface, since skipping alone meets the same error on every later frame.
pub fn on_surface_status(status: &wgpu::CurrentSurfaceTexture) -> egui_wgpu::SurfaceErrorAction {
    match status {
        wgpu::CurrentSurfaceTexture::Outdated => egui_wgpu::SurfaceErrorAction::Reconfigure,
        wgpu::CurrentSurfaceTexture::Lost => egui_wgpu::SurfaceErrorAction::RecreateSurface,
        wgpu::CurrentSurfaceTexture::Occluded => egui_wgpu::SurfaceErrorAction::SkipFrame,
        wgpu::CurrentSurfaceTexture::Validation => egui_wgpu::SurfaceErrorAction::Reconfigure,
        _ => {
            log::warn!("Dropped frame with error: {status:?}");
            egui_wgpu::SurfaceErrorAction::SkipFrame
        }
    }
}

/// what [`set_startup_hook`] is told before each step of getting the graphics
/// device and the window's surface up, so a crash inside the driver (with no Rust panic) can
/// still say which step it died in. `detail` is empty except for [`STEP_ADAPTER_CHOSEN`].
pub type StartupHook = fn(step: &'static str, detail: &str);

static STARTUP_HOOK: std::sync::OnceLock<StartupHook> = std::sync::OnceLock::new();

/// the steps [`StartupHook`] is told about, in order.
pub const STEP_INSTANCE: &str = "graphics instance";
pub const STEP_SURFACE: &str = "window surface";
pub const STEP_ADAPTER: &str = "adapter request";
/// The adapter was picked; `detail` names it, its backend and driver.
pub const STEP_ADAPTER_CHOSEN: &str = "adapter chosen";
pub const STEP_DEVICE: &str = "device creation";
pub const STEP_RENDERER: &str = "egui renderer (shader compile)";
pub const STEP_SURFACE_CONFIGURE: &str = "surface configure";
pub const STEP_FIRST_PRESENT: &str = "first frame (present)";

/// install the startup hook (once; later calls are ignored).
pub fn set_startup_hook(hook: StartupHook) {
    let _ = STARTUP_HOOK.set(hook);
}

pub(crate) fn startup_step(step: &'static str, detail: &str) {
    if let Some(hook) = STARTUP_HOOK.get() {
        hook(step, detail);
    }
}

/// a frame whose texture took at least this long to acquire stalled. wgpu waits at
/// most a second for the swap chain's next image, and D3D12 then goes on as if it had come: a
/// hung GPU shows as frames that each wait that second and never reach the screen, a white
/// window with nothing reported (#3321).
pub const STALLED_ACQUIRE: std::time::Duration = std::time::Duration::from_millis(950);

static STALLED_FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// how many of the main window's frames in a row stalled acquiring their texture
/// ([`STALLED_ACQUIRE`]). Other viewports (the agent chat's window) don't count: a frame on time
/// there would start a stalled main window's count over.
pub fn stalled_frames() -> u32 {
    STALLED_FRAMES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The frames in a row that stalled, after one whose texture took `elapsed`. Only the `winit`
/// painter acquires textures.
fn count_stall(stalled: u32, elapsed: std::time::Duration) -> u32 {
    if elapsed >= STALLED_ACQUIRE { stalled.saturating_add(1) } else { 0 }
}

/// The main window's acquire took `elapsed`; `frame`: it gave a texture to draw to, so its surface
/// works again, if it didn't. An acquire that gives none (`Outdated`, `Validation`) still counts
/// as a stall if it waited, but doesn't end the time without a texture ([`refused_for`]): a
/// surface that configures, gives no frame and is refused again would otherwise start that time
/// over each round (#3321 review).
pub(crate) fn note_acquire(elapsed: std::time::Duration, frame: bool) {
    let stalled = count_stall(stalled_frames(), elapsed);
    STALLED_FRAMES.store(stalled, std::sync::atomic::Ordering::Relaxed);
    if frame && let Ok(mut since) = REFUSED_SINCE.lock() {
        *since = None;
    }
}

static REFUSED_SINCE: std::sync::Mutex<Option<web_time::Instant>> = std::sync::Mutex::new(None);

/// how long the main window has gone without acquiring a texture because its surface
/// refuses its configuration (or waits for a refused one's retry, #1935); `None` while it gets
/// textures. Those frames are skipped before the acquire, so they never count as stalled: a
/// surface refused for good after a GPU reset leaves a blank window with nothing else to show
/// for it (#3321).
pub fn refused_for() -> Option<std::time::Duration> {
    REFUSED_SINCE.lock().ok().and_then(|since| *since).map(|since| since.elapsed())
}

/// The main window skipped a frame at `now` on a refused configure. That frame ends the stalled
/// streak: stalls before and after a refusal aren't frames in a row ([`refused_for`] counts
/// the refusal itself).
pub(crate) fn note_refused(now: web_time::Instant) {
    STALLED_FRAMES.store(0, std::sync::atomic::Ordering::Relaxed);
    if let Ok(mut since) = REFUSED_SINCE.lock() {
        since.get_or_insert(now);
    }
}

/// whether a device was lost (the driver reset it, Windows' TDR among others, #4172).
///
/// A lost device can't be used again. wgpu only learns of the loss when a call into the driver
/// fails: from then on every call on the device fails quietly, and the device's lost callback
/// marks this. But a queue write that is the first call to meet the loss panics inside wgpu
/// (`PendingWrites::activate`), so the painter survives that panic ([`DeviceLost::survive`]),
/// which probes the device to tell a loss from any other panic.
#[derive(Clone, Debug, Default)]
pub struct DeviceLost {
    lost: Arc<std::sync::atomic::AtomicBool>,
    reason: Arc<std::sync::Mutex<Option<String>>>,
}

impl DeviceLost {
    /// Watch `device`: its lost callback marks the loss. A device has one lost callback, so this
    /// replaces any set before.
    pub fn watch(device: &wgpu::Device) -> Self {
        let lost = Self::default();
        let seen = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            seen.mark(&format!("{reason:?}: {message}"));
        });
        lost
    }

    /// Mark the device lost, for `reason` (the first reason is kept).
    pub fn mark(&self, reason: &str) {
        if let Ok(mut kept) = self.reason.lock() {
            kept.get_or_insert_with(|| reason.to_owned());
        }
        self.lost.store(true, std::sync::atomic::Ordering::Release);
    }

    /// The device was lost.
    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Why the device was lost, as wgpu said it.
    pub fn reason(&self) -> Option<String> {
        self.reason.lock().ok().and_then(|r| r.clone())
    }

    /// The flag [`DeviceLost::is_lost`] reads, for others drawing on the same device.
    pub fn flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        self.lost.clone()
    }

    /// Whether the device is lost, asking the driver first, so a loss it reports is marked here
    /// rather than met by the next upload.
    ///
    /// The probe opens a command list, as the upload would: a queue write's first call into the
    /// driver is `begin_encoding`, and on D3D12 that is where a reset device says so. An empty
    /// submission only signals a fence: #6528 met a reset D3D12 device in the upload right after
    /// one. wgpu handles a failed `begin_encoding` in a command encoder's `finish` (it loses the
    /// device, and the lost callback marks it); only its queue writes unwrap it.
    pub fn probe(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        if self.is_lost() {
            return true;
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("device lost probe") });
        encoder.insert_debug_marker("device lost probe");
        queue.submit([encoder.finish()]);
        self.is_lost()
    }

    /// Run `draw`, GPU work on this device, and survive a panic it meets once the device is lost:
    /// `None` then. The driver resets a device at any moment, and a queue write (or the present)
    /// can be the first call to meet it, which panics inside wgpu (`PendingWrites::activate`
    /// unwraps `Lost`, #10240). After such a panic the probe meets the loss and marks it. Any
    /// other panic carries on unwinding.
    pub fn survive<R>(&self, device: &wgpu::Device, queue: &wgpu::Queue, draw: impl FnOnce() -> R) -> Option<R> {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(draw)) {
            Ok(drawn) => Some(drawn),
            Err(_) if self.probe(device, queue) => None,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }
}

/// a frame acquired from a window's surface, which gives its swapchain image back
/// however the frame ends: presented, dropped unpresented, or dropped while a panic unwinds
/// (#7148).
///
/// wgpu presents or discards a frame only on a valid device. On a lost one both return early, and
/// the surface keeps the frame's image, which holds one of the swapchain's acquire semaphores.
/// Dropping or reconfiguring that surface later (the window closing as the app restarts after the
/// loss) then panics in wgpu-hal: "Trying to destroy a SwapchainAcquireSemaphore that is still in
/// use by a SurfaceTexture". So the frame keeps a second handle to its texture, and once the frame
/// is gone on a lost device that handle is destroyed ([`FreeSurfaceTexture`]), which takes the
/// image (and its semaphores) back from the surface. On a working device the present or discard
/// gives the image back, so nothing more is done.
///
/// The order is the struct's: Rust drops fields in declaration order, so [`Self::frame`] always
/// goes before the texture handle is destroyed, and [`Self::present`] presents before it.
pub struct AcquiredFrame<F, T: FreeSurfaceTexture> {
    /// The frame; dropped (discarded) before the texture is freed.
    pub frame: F,
    texture: FreeOnDrop<T>,
}

impl<F, T: FreeSurfaceTexture> AcquiredFrame<F, T> {
    /// `texture` is a second handle to `frame`'s texture; `lost` is the device's
    /// [`DeviceLost::flag`], read once the frame is gone.
    pub fn new(frame: F, texture: T, lost: Arc<std::sync::atomic::AtomicBool>) -> Self {
        Self { frame, texture: FreeOnDrop { texture, lost } }
    }

    /// Present the frame with `present`, then free the texture.
    pub fn present(self, present: impl FnOnce(F)) {
        let Self { frame, texture } = self;
        present(frame);
        drop(texture);
    }
}

/// what [`AcquiredFrame`] does with its texture handle once the frame is gone.
pub trait FreeSurfaceTexture {
    /// Give the surface's image back, whatever the device's state; nothing once it is back.
    fn free(&self);
}

impl FreeSurfaceTexture for wgpu::Texture {
    /// wgpu-core's destroy of a surface texture takes its image and drops it without checking the
    /// device, and does nothing when a present or discard took it already.
    fn free(&self) {
        self.destroy();
    }
}

/// Frees its texture when dropped on a lost device, also while a panic unwinds.
struct FreeOnDrop<T: FreeSurfaceTexture> {
    texture: T,
    lost: Arc<std::sync::atomic::AtomicBool>,
}

impl<T: FreeSurfaceTexture> Drop for FreeOnDrop<T> {
    fn drop(&mut self) {
        if self.lost.load(std::sync::atomic::Ordering::Acquire) {
            self.texture.free();
        }
    }
}

/// The window's graphics state: what egui-wgpu's `RenderState` holds, with the effective MSAA
/// count, the counts the device supports and its lost flag.
#[derive(Clone)]
pub struct RenderState {
    /// Wgpu adapter used for rendering.
    pub adapter: wgpu::Adapter,

    /// All the available adapters.
    pub available_adapters: Vec<wgpu::Adapter>,

    /// Wgpu instance used for creating surfaces and adapters.
    pub instance: wgpu::Instance,

    /// Wgpu device used for rendering, created from the adapter.
    pub device: wgpu::Device,

    /// Wgpu queue used for rendering, created from the adapter.
    pub queue: wgpu::Queue,

    /// The target texture format used for presenting to the window.
    pub target_format: wgpu::TextureFormat,

    /// Effective sample count after backend compatibility handling.
    /// Custom paint callbacks must use this, rather than the requested setting.
    pub msaa_samples: u32,

    /// the MSAA sample counts this device can render the target (and depth) format
    /// with, ascending, always starting with 1.
    pub msaa_supported: Vec<u32>,

    /// Egui renderer responsible for drawing the UI.
    pub renderer: Arc<RwLock<egui_wgpu::Renderer>>,

    /// the device was lost; the painter draws nothing more (#4172).
    pub device_lost: DeviceLost,
}

async fn request_adapter(
    instance: &wgpu::Instance,
    power_preference: wgpu::PowerPreference,
    compatible_surface: Option<&wgpu::Surface<'_>>,
    available_adapters: &[wgpu::Adapter],
) -> Result<wgpu::Adapter, GpuError> {
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface,
            // We don't expose this as an option right now since it's fairly rarely useful:
            // * only has an effect on native
            // * fails if there's no software rasterizer available
            // * can achieve the same with `native_adapter_selector`
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await
        .inspect_err(|_err| {
            if available_adapters.is_empty() {
                if std::env::var("DYLD_LIBRARY_PATH").is_ok() {
                    // DYLD_LIBRARY_PATH can sometimes lead to loading dylibs that cause
                    // us to find zero adapters. Very strange.
                    // I don't want to debug this again.
                    // See https://github.com/rerun-io/rerun/issues/11351 for more
                    log::warn!(
                        "No wgpu adapter found. This could be because DYLD_LIBRARY_PATH causes dylibs to be loaded that interfere with Metal device creation. Try restarting with DYLD_LIBRARY_PATH=''"
                    );
                } else {
                    log::info!("No wgpu adapter found");
                }
            } else if available_adapters.len() == 1 {
                log::info!(
                    "The only available wgpu adapter was not suitable: {}",
                    egui_wgpu::adapter_info_summary(&available_adapters[0].get_info())
                );
            } else {
                log::info!(
                    "No suitable wgpu adapter found out of the {} available ones: {}",
                    available_adapters.len(),
                    describe_adapters(available_adapters)
                );
            }
        })?;

    if 1 < available_adapters.len() {
        log::info!("There are {} available wgpu adapters: {}", available_adapters.len(), describe_adapters(available_adapters));
    }

    Ok(adapter)
}

impl RenderState {
    /// Chooses the adapter (`setup.select`, else wgpu's request by `setup.power_preference`),
    /// opens the device with `setup.device_descriptor`, and creates egui's renderer at the MSAA
    /// count the device supports, with its errors captured.
    ///
    /// # Errors
    /// No adapter, a refused device, no surface format, or a renderer the device refused.
    pub async fn create(
        setup: &DeviceSetup,
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'static>>,
        options: egui_wgpu::RendererOptions,
    ) -> Result<Self, GpuError> {
        startup_step(STEP_ADAPTER, "");
        let available_adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;

        let (instance, adapter, device, queue) = {
            {
                let adapter = {
                    {
                        let selected = setup
                            .select
                            .as_ref()
                            .map(|select| select(&available_adapters, compatible_surface))
                            .transpose()
                            .map_err(GpuError::AdapterSelection)?
                            .flatten();
                        if let Some(adapter) = selected {
                            Ok(adapter)
                        } else {
                            request_adapter(instance, setup.power_preference, compatible_surface, &available_adapters).await
                        }
                    }
                }?;

                // name the adapter before the driver is asked for a device.
                let info = adapter.get_info();
                startup_step(
                    STEP_ADAPTER_CHOSEN,
                    &format!("{:?} {} ({:?}, driver {} {})", info.backend, info.name, info.device_type, info.driver, info.driver_info),
                );
                startup_step(STEP_DEVICE, "");
                let (device, queue) = { adapter.request_device(&(*setup.device_descriptor)(&adapter)).await? };

                (instance.clone(), adapter, device, queue)
            }
        };
        // a device the driver loses stops the painter, not the app (#4172).
        let device_lost = DeviceLost::watch(&device);

        log_adapter_info(&adapter.get_info());

        let surface_formats = { compatible_surface.map_or_else(|| vec![wgpu::TextureFormat::Rgba8Unorm], |s| s.get_capabilities(&adapter).formats) };
        let target_format = egui_wgpu::preferred_framebuffer_format(&surface_formats).map_err(|_| GpuError::NoSurfaceFormatsAvailable)?;

        // the OpenGL resolve path can present an entirely black frame with MSAA
        // (notably Mesa/llvmpipe). Decide after selecting the real surface adapter,
        // before creating either pipelines or attachments; no second GPU probe.
        // A sample count the device doesn't support for the target or depth format fails
        // pipeline validation (a panic at start): fall back to the largest supported one.
        let msaa_supported = supported_msaa_samples(&adapter, &device, target_format, options.depth_stencil_format);
        let wanted = effective_msaa_samples(adapter.get_info().backend, options.msaa_samples);
        let msaa_samples = clamp_msaa_samples(&msaa_supported, wanted);
        if msaa_samples != wanted {
            log::warn!("MSAA {wanted}x is not supported for {target_format:?} on this device (supported: {msaa_supported:?}); using {msaa_samples}x");
        }
        let options = egui_wgpu::RendererOptions { msaa_samples, ..options };
        startup_step(STEP_RENDERER, ""); //
        // capture errors on the real surface/device, including driver shader
        // compilation failures, before wgpu's default uncaptured-error handler can panic.
        // Await every scope (also on WebGPU); an invalid renderer is never handed to eframe.
        let scopes = [wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation]
            .map(|filter| device.push_error_scope(filter));
        let renderer = egui_wgpu::Renderer::new(&device, target_format, options);
        let mut failed = None;
        for scope in scopes.into_iter().rev() {
            if let Some(error) = scope.pop().await {
                failed.get_or_insert(error);
            }
        }
        if let Some(error) = failed {
            return Err(GpuError::CreateRenderer(error));
        }

        Ok(Self {
            instance,
            adapter,
            available_adapters,
            device,
            queue,
            target_format,
            msaa_samples: options.msaa_samples,
            msaa_supported,
            renderer: Arc::new(RwLock::new(renderer)),
            device_lost,
        })
    }
}

fn describe_adapters(adapters: &[wgpu::Adapter]) -> String {
    if adapters.is_empty() {
        "(none)".to_owned()
    } else if adapters.len() == 1 {
        egui_wgpu::adapter_info_summary(&adapters[0].get_info())
    } else {
        adapters.iter().map(|a| format!("{{{}}}", egui_wgpu::adapter_info_summary(&a.get_info()))).collect::<Vec<_>>().join(", ")
    }
}

fn log_adapter_info(info: &wgpu::AdapterInfo) {
    let summary = egui_wgpu::adapter_info_summary(info);
    if info.device_type == wgpu::DeviceType::Cpu && !cfg!(test) {
        log::warn!("Software rasterizer detected - loss of performance expected. {summary}");
    } else {
        log::debug!("wgpu adapter: {summary}");
    }
}

/// Selected-adapter policy shared by egui pipelines, attachments and host callbacks.
pub fn effective_msaa_samples(backend: wgpu::Backend, requested: u32) -> u32 {
    if backend == wgpu::Backend::Gl { 1 } else { requested.max(1) }
}

/// the MSAA sample counts `device` can render `target_format` and
/// `depth_stencil_format` with (ascending, always starting with 1). Without
/// [`wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`] the device allows only the counts
/// WebGPU guarantees for a format (1 and 4), whatever the adapter could do.
pub fn supported_msaa_samples(
    adapter: &wgpu::Adapter,
    device: &wgpu::Device,
    target_format: wgpu::TextureFormat,
    depth_stencil_format: Option<wgpu::TextureFormat>,
) -> Vec<u32> {
    let features = device.features();
    let flags = |format: wgpu::TextureFormat| {
        if features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES) {
            adapter.get_texture_format_features(format).flags
        } else {
            format.guaranteed_format_features(features).flags
        }
    };
    let target = flags(target_format);
    let depth = depth_stencil_format.map(flags);
    msaa_counts(target, depth)
}

/// The sample counts both the colour target and the depth buffer support. A multisampled colour
/// target must also resolve into the single-sampled surface.
fn msaa_counts(target: wgpu::TextureFormatFeatureFlags, depth: Option<wgpu::TextureFormatFeatureFlags>) -> Vec<u32> {
    let resolves = target.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);
    [1, 2, 4, 8, 16]
        .into_iter()
        .filter(|&n| n == 1 || (resolves && target.sample_count_supported(n) && depth.is_none_or(|d| d.sample_count_supported(n))))
        .collect()
}

/// the largest of the `supported` sample counts that is at most `requested` (1 when
/// none is).
pub fn clamp_msaa_samples(supported: &[u32], requested: u32) -> u32 {
    supported.iter().copied().filter(|&n| n <= requested.max(1)).max().unwrap_or(1)
}

#[cfg(test)]
mod msaa_tests {
    #[test]
    fn gl_saved_multisampling_is_clamped_and_native_backends_keep_it() {
        for requested in [0, 1, 2, 4, 8] {
            assert_eq!(super::effective_msaa_samples(wgpu::Backend::Gl, requested), 1);
            for backend in [wgpu::Backend::Vulkan, wgpu::Backend::Dx12, wgpu::Backend::Metal, wgpu::Backend::BrowserWebGpu] {
                assert_eq!(super::effective_msaa_samples(backend, requested), requested.max(1));
            }
        }
    }

    #[test]
    fn unsupported_sample_counts_fall_back_to_the_largest_supported_one() {
        use wgpu::TextureFormatFeatureFlags as F;
        // WebGPU's guarantee for Bgra8Unorm without adapter-specific features: 1 and 4 (a
        // saved 8x failed pipeline validation at start).
        let guaranteed = F::MULTISAMPLE_X4 | F::MULTISAMPLE_RESOLVE;
        let supported = super::msaa_counts(guaranteed, Some(F::MULTISAMPLE_X4));
        assert_eq!(supported, [1, 4]);
        assert_eq!(super::clamp_msaa_samples(&supported, 8), 4);
        assert_eq!(super::clamp_msaa_samples(&supported, 2), 1);
        assert_eq!(super::clamp_msaa_samples(&supported, 0), 1);
        // The depth buffer limits it too, and a target that can't resolve can't multisample.
        let adapter = F::MULTISAMPLE_X2 | F::MULTISAMPLE_X4 | F::MULTISAMPLE_X8 | F::MULTISAMPLE_RESOLVE;
        assert_eq!(super::msaa_counts(adapter, None), [1, 2, 4, 8]);
        assert_eq!(super::msaa_counts(adapter, Some(F::MULTISAMPLE_X4)), [1, 4]);
        assert_eq!(super::msaa_counts(F::MULTISAMPLE_X4, None), [1]);
        assert_eq!(super::clamp_msaa_samples(&[], 8), 1);
    }

    /// Frames that each waited out wgpu's one-second acquire count up; one on time starts over
    /// (#3321).
    #[test]
    fn frames_that_wait_out_the_acquire_count_as_stalled() {
        use std::time::Duration;
        let second = Duration::from_millis(1000);
        let stalled = (0..3).fold(0, |n, _| super::count_stall(n, second));
        assert_eq!(stalled, 3);
        assert_eq!(super::count_stall(stalled, Duration::from_millis(16)), 0);
        // A slow frame isn't a stall: the image came before the timeout.
        assert_eq!(super::count_stall(0, Duration::from_millis(400)), 0);
        assert_eq!(super::count_stall(u32::MAX, second), u32::MAX);
    }

    /// Four stalls, then frames skipped on a refused configure, then one stall: one in a row,
    /// not five (CodeRabbit on #4016). Only this test drives the main window's counters.
    #[test]
    fn a_refused_configure_ends_the_stalled_streak() {
        use std::time::Duration;
        let second = Duration::from_millis(1000);
        (0..4).for_each(|_| super::note_acquire(second, true));
        assert_eq!(super::stalled_frames(), 4);
        super::note_refused(web_time::Instant::now());
        assert_eq!(super::stalled_frames(), 0);
        assert!(super::refused_for().is_some());
        // An acquire that gives no texture (`Outdated`, `Validation`) doesn't end the time
        // without one (#3321 review); one that does, does.
        super::note_acquire(Duration::from_millis(16), false);
        assert!(super::refused_for().is_some(), "no texture yet");
        super::note_acquire(second, true);
        assert_eq!(super::stalled_frames(), 1);
        assert!(super::refused_for().is_none(), "a texture ends the refusal");
        super::note_acquire(Duration::from_millis(16), true);
        assert_eq!(super::stalled_frames(), 0);
    }
}

/// run `f` with `device`'s errors captured, and the first error it caused. Uncaptured,
/// an error goes to the device's handler, which panics by default: a surface the driver can't
/// reconfigure (D3D12 "Failed to wait for GPU to come idle", #1935) crashed the app. Native error
/// scopes resolve at once; on the web the scope still keeps the error from the handler.
pub fn capture_errors<T>(device: &wgpu::Device, f: impl FnOnce() -> T) -> (T, Option<wgpu::Error>) {
    let scopes =
        [wgpu::ErrorFilter::OutOfMemory, wgpu::ErrorFilter::Internal, wgpu::ErrorFilter::Validation].map(|filter| device.push_error_scope(filter));
    let value = f();
    let mut failed = None;
    for scope in scopes.into_iter().rev() {
        let mut popped = std::pin::pin!(scope.pop());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        if let std::task::Poll::Ready(Some(error)) = std::future::Future::poll(popped.as_mut(), &mut cx) {
            failed.get_or_insert(error);
        }
    }
    (value, failed)
}

/// why a surface configure ([`configure_captured`]) left the surface without its
/// configuration.
#[derive(Debug)]
pub enum ConfigureError {
    /// The device refused it, with this error (#1935).
    Refused(wgpu::Error),
    /// The device was lost (#7007).
    DeviceLost,
    /// The adapter doesn't support the surface.
    Unsupported,
}

impl std::fmt::Display for ConfigureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(error) => error.fmt(f),
            Self::DeviceLost => f.write_str("the graphics device was lost"),
            Self::Unsupported => f.write_str("the surface isn't supported by this adapter"),
        }
    }
}

/// run a surface configure on `device` under [`capture_errors`], and say whether the
/// surface has its configuration. A configure that meets a lost device reports nothing: wgpu
/// passes device-loss errors to no error scope and no handler, only to the lost callback. On
/// D3D12 a driver reset is found that way, when the configure waits for the present queue, after
/// wgpu has dropped the surface's old configuration. Taken as configured, the surface's next
/// acquire failed with "Surface is not configured for presentation", and the device's default
/// error handler panicked (#7007). `lost` is the device's [`DeviceLost`], marked by then.
pub fn configure_captured(device: &wgpu::Device, lost: &DeviceLost, configure: impl FnOnce()) -> Result<(), ConfigureError> {
    let ((), failed) = capture_errors(device, configure);
    if let Some(error) = failed {
        return Err(ConfigureError::Refused(error));
    }
    if lost.is_lost() {
        return Err(ConfigureError::DeviceLost);
    }
    Ok(())
}

/// refused configures in a row after which the surface is recreated (#1935).
pub const SURFACE_RECREATE_AFTER: u32 = 3;

/// a surface's streak of refused configures (#1935) and when the next try is due.
/// A refusal waits 16 ms, doubling with each refusal in a row up to 1 s, and every
/// [`SURFACE_RECREATE_AFTER`] refusals the surface is recreated before the next try. Until the
/// try is due, no configure or recreate happens however often the window repaints, so a device
/// that keeps refusing costs a try a second instead of one a frame. A configure the device takes
/// ends the streak, a recreate still pending included. The clock is passed in, for tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConfigureRetry {
    failures: u32,
    due: Option<web_time::Instant>,
    /// The streak asked for a recreate that hasn't happened yet.
    recreate: bool,
}

/// what follows a refused configure ([`ConfigureRetry::refused`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryPlan {
    /// Refusals in a row, this one included.
    pub failures: u32,
    /// The first refusal of the streak: the one worth a warning.
    pub first: bool,
    /// How long until the next try.
    pub delay: std::time::Duration,
    /// This refusal asked for the surface to be recreated before the next try.
    pub recreate: bool,
}

impl ConfigureRetry {
    /// Refusals in a row so far.
    pub fn failures(&self) -> u32 {
        self.failures
    }

    /// How long until the next try is due at `now`; `None` when a configure may go ahead (no
    /// refusal pending, or its delay has passed).
    pub fn wait(&self, now: web_time::Instant) -> Option<std::time::Duration> {
        self.due.and_then(|due| due.checked_duration_since(now)).filter(|left| !left.is_zero())
    }

    /// Whether a configure (or recreate) may go ahead at `now`.
    pub fn is_due(&self, now: web_time::Instant) -> bool {
        self.wait(now).is_none()
    }

    /// Whether the streak asked for a recreate that hasn't happened yet.
    pub fn recreate_pending(&self) -> bool {
        self.recreate
    }

    /// Whether the surface should be recreated at `now`: a recreate is pending and its try is due.
    pub fn recreate_due(&self, now: web_time::Instant) -> bool {
        self.recreate && self.is_due(now)
    }

    /// The surface was recreated: no recreate is pending. The streak and its deadline stay.
    pub fn recreated(&mut self) {
        self.recreate = false;
    }

    /// The device refused a configure at `now`: the streak grows and the next try waits.
    pub fn refused(&mut self, now: web_time::Instant) -> RetryPlan {
        self.failures = self.failures.saturating_add(1);
        let doublings = self.failures.saturating_sub(1).min(6);
        let delay = std::time::Duration::from_millis((16u64 << doublings).min(1000));
        // A deadline past the clock's range can't happen in practice; it would make the try due.
        self.due = now.checked_add(delay);
        let recreate = self.failures.is_multiple_of(SURFACE_RECREATE_AFTER);
        self.recreate |= recreate;
        RetryPlan { failures: self.failures, first: self.failures == 1, delay, recreate }
    }

    /// The device took a configure: the streak ends, and a pending recreate with it. Returns how
    /// many refusals it had.
    pub fn took(&mut self) -> u32 {
        std::mem::take(self).failures
    }

    /// Runs `configure` at `now` unless a refused one's retry isn't due yet, and keeps the
    /// streak. The surface's configures all go through here, so an early repaint (input, an
    /// animation) can't bring a retry forward.
    pub fn attempt<E>(&mut self, now: web_time::Instant, configure: impl FnOnce() -> Result<(), E>) -> Attempt<E> {
        if let Some(left) = self.wait(now) {
            return Attempt::Waiting(left);
        }
        match configure() {
            Ok(()) => Attempt::Took(self.took()),
            Err(error) => Attempt::Refused(self.refused(now), error),
        }
    }
}

/// what came of [`ConfigureRetry::attempt`].
#[derive(Debug)]
pub enum Attempt<E> {
    /// Not tried: the retry after a refusal is due in this long.
    Waiting(std::time::Duration),
    /// The configure was taken, after this many refusals in a row (0 when none).
    Took(u32),
    /// The configure was refused with this error; the plan says what follows.
    Refused(RetryPlan, E),
}

/// the present mode a viewport's surface is configured with. The main window keeps
/// `configured`. Another window (the agent chat popped out into its own window) is an immediate
/// viewport: eframe draws and presents it inside the main window's frame, one surface after the
/// other. With vsync on both, every frame waited for the display twice, and on a compositor that
/// sends no frame callbacks to a window it isn't showing (Wayland: on another workspace, scrolled
/// away, covered) the main window stalled behind the other one's present. So another window
/// presents without waiting where its surface can (Mailbox, which doesn't tear, before
/// Immediate); the main window's vsync still paces both. A `configured` mode without vsync is
/// kept everywhere.
pub fn viewport_present_mode(root: bool, configured: wgpu::PresentMode, supported: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    use wgpu::PresentMode;
    let waits = matches!(configured, PresentMode::AutoVsync | PresentMode::Fifo | PresentMode::FifoRelaxed);
    if root || !waits {
        return configured;
    }
    [PresentMode::Mailbox, PresentMode::Immediate].into_iter().find(|mode| supported.contains(mode)).unwrap_or(configured)
}

/// the surface size for a window of `width` x `height` pixels on a device whose
/// textures are at most `max_side` on a side, and the scale it is drawn at. A window that fits is
/// unchanged (scale 1); a larger one shrinks uniformly, keeping its aspect ratio, so the image
/// the compositor stretches back over the window is not distorted. Never zero on a side.
pub fn clamp_surface_extent(width: u32, height: u32, max_side: u32) -> (u32, u32, f32) {
    let max_side = max_side.max(1);
    let (width, height) = (width.max(1), height.max(1));
    let longest = width.max(height);
    if longest <= max_side {
        return (width, height, 1.0);
    }
    let scale = f64::from(max_side) / f64::from(longest);
    let fit = |side: u32| -> u32 {
        let scaled = (f64::from(side) * scale).floor() as u32;
        scaled.clamp(1, max_side)
    };
    let scale_f32 = scale as f32;
    (fit(width), fit(height), scale_f32)
}

#[cfg(test)]
mod device_lost_tests {
    /// A loss is marked once, with the first reason, and every clone (and the shared flag) sees it.
    #[test]
    fn a_marked_loss_is_seen_by_every_clone() {
        let lost = super::DeviceLost::default();
        let painter = lost.clone();
        let flag = lost.flag();
        assert!(!painter.is_lost() && lost.reason().is_none());
        lost.mark("Unknown: Device lost");
        lost.mark("Destroyed: ");
        assert!(painter.is_lost());
        assert!(flag.load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(painter.reason().as_deref(), Some("Unknown: Device lost"));
    }

    /// A window's surface as wgpu-core treats the image of an acquired frame: a present or a
    /// discard gives it back only on a valid device, a destroy of the texture always (#7148).
    /// `lost` is the device's lost flag.
    #[derive(Default)]
    struct Surface {
        lost: std::sync::Arc<std::sync::atomic::AtomicBool>,
        image_held: std::cell::Cell<bool>,
        calls: std::cell::RefCell<Vec<&'static str>>,
    }

    impl Surface {
        fn is_lost(&self) -> bool {
            self.lost.load(std::sync::atomic::Ordering::Acquire)
        }

        fn call(&self, name: &'static str, gives_back: bool) {
            self.calls.borrow_mut().push(name);
            if gives_back {
                self.image_held.set(false);
            }
        }
    }

    /// A frame of [`Surface`]: discarded when dropped unpresented.
    struct Frame<'s> {
        surface: &'s Surface,
        presented: bool,
    }

    impl Drop for Frame<'_> {
        fn drop(&mut self) {
            if !self.presented {
                self.surface.call("discard", !self.surface.is_lost());
            }
        }
    }

    struct Texture<'s>(&'s Surface);

    impl super::FreeSurfaceTexture for Texture<'_> {
        fn free(&self) {
            self.0.call("free", true);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum End {
        Present,
        Drop,
        Panic,
    }

    /// Acquire a frame from `surface` and end it as `end`.
    fn run_frame(surface: &Surface, end: End) {
        surface.image_held.set(true);
        let frame = super::AcquiredFrame::new(Frame { surface, presented: false }, Texture(surface), surface.lost.clone());
        match end {
            End::Present => frame.present(|mut frame| {
                frame.presented = true;
                surface.call("present", !surface.is_lost());
            }),
            End::Drop => drop(frame),
            End::Panic => {
                let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _frame = frame;
                    panic!("a paint callback panics while the frame is held");
                }));
                assert!(unwound.is_err());
            }
        }
    }

    /// However a frame ends, on a valid or a lost device, the surface has its image back by the
    /// time the frame is gone, so dropping or reconfiguring the surface can't meet a semaphore
    /// still in use (#7148). On a valid device the present or discard gives it back and the
    /// texture is left alone; on a lost one the texture is freed, after the present or discard.
    #[test]
    fn a_frame_gives_its_image_back_however_it_ends_even_on_a_lost_device() {
        for lost in [false, true] {
            for end in [End::Present, End::Drop, End::Panic] {
                let surface = Surface::default();
                surface.lost.store(lost, std::sync::atomic::Ordering::Release);
                run_frame(&surface, end);
                let first = if matches!(end, End::Present) { "present" } else { "discard" };
                let expected: &[&str] = if lost { &[first, "free"] } else { &[first] };
                assert_eq!(*surface.calls.borrow(), expected, "lost {lost}, {end:?}");
                assert!(!surface.image_held.get(), "lost {lost}, {end:?}");
            }
        }
    }
}

#[cfg(test)]
mod render_state_tests {
    use std::sync::Arc;

    /// Without a window, the device opens on whatever adapter the machine has (a software one on
    /// CI), egui's renderer is created under its error scopes, and the MSAA count asked for is
    /// clamped to one the device supports for the format.
    #[test]
    fn the_render_state_opens_without_a_window() {
        let instance = super::wgpu::Instance::new(super::wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let setup = super::DeviceSetup {
            power_preference: super::wgpu::PowerPreference::LowPower,
            select: None,
            device_descriptor: Arc::new(|adapter| super::wgpu::DeviceDescriptor {
                required_limits: super::wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }),
        };
        let options = super::egui_wgpu::RendererOptions { msaa_samples: 64, ..Default::default() };
        let state = match pollster::block_on(super::RenderState::create(&setup, &instance, None, options)) {
            Ok(state) => state,
            // No adapter at all (no GPU and no software renderer installed): nothing to test.
            Err(super::GpuError::RequestAdapter(_)) => return,
            Err(e) => panic!("{e}"),
        };
        assert!(state.msaa_supported.contains(&state.msaa_samples), "{} of {:?}", state.msaa_samples, state.msaa_supported);
        assert!(!state.device_lost.is_lost());
    }

    /// An adapter selector that names none defers to wgpu's request, and its error is the selection's.
    #[test]
    fn a_selector_may_defer_to_wgpus_request() {
        let instance = super::wgpu::Instance::new(super::wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let refuse: super::AdapterSelector = Arc::new(|_, _| Err("no card by that name".into()));
        let setup = super::DeviceSetup {
            power_preference: super::wgpu::PowerPreference::LowPower,
            select: Some(refuse),
            device_descriptor: Arc::new(|_| super::wgpu::DeviceDescriptor::default()),
        };
        let refused = pollster::block_on(super::RenderState::create(&setup, &instance, None, Default::default()));
        assert!(matches!(refused, Err(super::GpuError::AdapterSelection(_))));
    }
}
