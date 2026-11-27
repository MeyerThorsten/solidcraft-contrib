//! A window runner of our own: winit's event loop, egui-winit's input and [`Painter`], with no
//! eframe. It draws the main window (viewport `ROOT`) only; pop-out windows (deferred and
//! immediate viewports) come next. Nothing in SolidCraft runs on it yet.
//!
//! The loop does what eframe's wgpu integration does for one window: input goes to egui-winit,
//! `RedrawRequested` runs the app's pass and paints it, egui's repaint requests (also from other
//! threads) wake the loop through its proxy, and the viewport commands of the pass are applied to
//! the window.

use std::sync::Arc;
use web_time::Instant;

use egui::{ViewportBuilder, ViewportId, ViewportInfo};
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowId};

use crate::painter::Painter;
use crate::{GpuError, RenderState, WindowConfig};

/// What runs in the window.
pub trait App {
    /// One pass of the UI. `frame` has the window's graphics state once the device is up.
    fn ui(&mut self, ui: &mut egui::Ui, frame: &Frame<'_>);

    /// The colour the window is cleared to before egui draws.
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        visuals.panel_fill.to_normalized_gamma_f32()
    }

    /// Called once when the window closes, before the loop ends.
    fn on_exit(&mut self) {}
}

/// The window's state an [`App`] pass can see.
pub struct Frame<'a> {
    render_state: Option<&'a RenderState>,
}

impl Frame<'_> {
    /// The device, queue and egui renderer the window draws with.
    pub fn render_state(&self) -> Option<&RenderState> {
        self.render_state
    }
}

/// How the window is opened and drawn.
pub struct RunOptions {
    pub viewport: ViewportBuilder,
    pub instance: wgpu::Instance,
    pub window: WindowConfig,
    pub renderer: egui_wgpu::RendererOptions,
    pub transparent: bool,
}

/// An error running the window.
#[derive(thiserror::Error, Debug)]
pub enum RunError {
    #[error(transparent)]
    EventLoop(#[from] winit::error::EventLoopError),
    #[error(transparent)]
    Os(#[from] winit::error::OsError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// What the loop is woken with from other threads.
#[derive(Debug)]
pub enum UserEvent {
    /// egui asked `viewport` to repaint at `when`, during the pass numbered `cumulative_pass_nr`.
    Repaint { viewport: ViewportId, when: Instant, cumulative_pass_nr: u64 },
}

/// Opens the window and runs `app` in it until the window closes.
///
/// # Errors
/// The event loop, the window or the graphics device could not be created.
pub fn run(options: RunOptions, app: impl App + 'static) -> Result<(), RunError> {
    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    let ctx = egui::Context::default();
    let proxy = event_loop.create_proxy();
    ctx.set_request_repaint_callback({
        let proxy = proxy.clone();
        move |info| {
            let when = Instant::now() + info.delay;
            let cumulative_pass_nr = info.current_cumulative_pass_nr;
            // The loop is gone when the window has closed: nothing to wake.
            let _ = proxy.send_event(UserEvent::Repaint { viewport: info.viewport_id, when, cumulative_pass_nr });
        }
    });
    let painter = Painter::new(ctx.clone(), options.instance, options.window, options.transparent, options.renderer);
    let mut runner = Runner {
        ctx,
        app: Box::new(app),
        painter,
        builder: options.viewport,
        window: None,
        state: None,
        info: ViewportInfo::default(),
        repaint_at: None,
        actions: Vec::new(),
        error: None,
        _proxy: proxy,
    };
    event_loop.run_app(&mut runner)?;
    match runner.error.take() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

struct Runner {
    ctx: egui::Context,
    app: Box<dyn App>,
    painter: Painter,
    builder: ViewportBuilder,
    window: Option<Arc<Window>>,
    state: Option<egui_winit::State>,
    info: ViewportInfo,
    /// When the window asked to be painted next, if it did.
    repaint_at: Option<Instant>,
    actions: Vec<egui_winit::ActionRequested>,
    /// The error that ended the loop.
    error: Option<RunError>,
    _proxy: EventLoopProxy<UserEvent>,
}

impl Runner {
    fn open(&mut self, event_loop: &ActiveEventLoop) -> Result<(), RunError> {
        let window = Arc::new(egui_winit::create_window(&self.ctx, event_loop, &self.builder)?);
        pollster::block_on(self.painter.set_window(ViewportId::ROOT, Some(Arc::clone(&window))))?;
        let max_texture_side = self.painter.max_texture_side();
        let state = egui_winit::State::new(
            self.ctx.clone(),
            ViewportId::ROOT,
            event_loop,
            Some(window.scale_factor() as f32),
            event_loop.system_theme(),
            max_texture_side,
        );
        self.state = Some(state);
        self.window = Some(window);
        self.repaint_at = Some(Instant::now());
        Ok(())
    }

    /// Runs the app's pass and paints it.
    fn paint(&mut self, event_loop: &ActiveEventLoop) {
        let (Some(window), Some(state)) = (self.window.clone(), self.state.as_mut()) else { return };
        self.repaint_at = None;
        egui_winit::update_viewport_info(&mut self.info, &self.ctx, &window, false);
        let mut raw_input = state.take_egui_input(&window);
        raw_input.viewports = std::iter::once((ViewportId::ROOT, self.info.clone())).collect();
        let render_state = self.painter.render_state();
        let app = &mut self.app;
        let output = self.ctx.run_ui(raw_input, |ui| {
            let frame = Frame { render_state: render_state.as_ref() };
            app.ui(ui, &frame);
        });
        self.info.events.clear();
        state.handle_platform_output_with_event_loop(&window, event_loop, output.platform_output);

        let clipped = self.ctx.tessellate(output.shapes, output.pixels_per_point);
        let mut screenshots = Vec::new();
        self.actions.retain(|action| match action {
            egui_winit::ActionRequested::Screenshot(callback) => {
                screenshots.push(callback.clone());
                false
            }
            _ => true,
        });
        let mut textures = output.textures_delta;
        let clear = self.app.clear_color(&self.ctx.global_style().visuals);
        self.painter.paint_and_update_textures(ViewportId::ROOT, output.pixels_per_point, clear, &clipped, &mut textures, screenshots, &window);
        for action in self.actions.drain(..) {
            let event = match action {
                egui_winit::ActionRequested::Cut => Some(egui::Event::Cut),
                egui_winit::ActionRequested::Copy => Some(egui::Event::Copy),
                egui_winit::ActionRequested::Paste => state.clipboard_text().map(|text| egui::Event::Paste(text.replace("\r\n", "\n"))),
                _ => None,
            };
            state.egui_input_mut().events.extend(event);
        }

        for (id, viewport) in output.viewport_output {
            if id != ViewportId::ROOT {
                continue;
            }
            egui_winit::process_viewport_commands(&self.ctx, &mut self.info, viewport.commands, &window, &mut self.actions);
            if viewport.repaint_delay < std::time::Duration::MAX {
                self.ask_repaint(Instant::now() + viewport.repaint_delay);
            }
        }
        if self.info.close_requested() {
            event_loop.exit();
        }
    }

    fn ask_repaint(&mut self, when: Instant) {
        self.repaint_at = Some(self.repaint_at.map_or(when, |at| at.min(when)));
    }
}

impl ApplicationHandler<UserEvent> for Runner {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.open(event_loop)
        {
            log::error!("The window could not be opened: {error}");
            self.error = Some(error);
            event_loop.exit();
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::Repaint { viewport, when, cumulative_pass_nr } => {
                // A request from a pass that has since been followed by another is already met.
                if viewport == ViewportId::ROOT && self.ctx.cumulative_pass_nr_for(viewport) == cumulative_pass_nr {
                    self.ask_repaint(when);
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(window) = self.window.clone() else { return };
        match &event {
            WindowEvent::RedrawRequested => {
                self.paint(event_loop);
                return;
            }
            WindowEvent::Resized(size) => {
                if let (Some(width), Some(height)) = (std::num::NonZeroU32::new(size.width), std::num::NonZeroU32::new(size.height)) {
                    self.painter.on_window_resized(ViewportId::ROOT, width, height);
                }
            }
            WindowEvent::CloseRequested => {
                self.info.events.push(egui::ViewportEvent::Close);
                // The app may cancel the close (`ViewportCommand::CancelClose`) in its next pass.
                self.ask_repaint(Instant::now());
            }
            _ => {}
        }
        if let Some(state) = self.state.as_mut() {
            let response = state.on_window_event(&window, &event);
            if response.repaint {
                self.ask_repaint(Instant::now());
            }
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: winit::event::DeviceId, event: winit::event::DeviceEvent) {
        if let (winit::event::DeviceEvent::MouseMotion { delta }, Some(state)) = (event, self.state.as_mut())
            && state.on_mouse_motion(delta)
        {
            self.ask_repaint(Instant::now());
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        match (self.repaint_at, &self.window) {
            (Some(at), Some(window)) if at <= Instant::now() => {
                window.request_redraw();
                event_loop.set_control_flow(ControlFlow::Wait);
            }
            (Some(at), Some(_)) => event_loop.set_control_flow(ControlFlow::WaitUntil(at)),
            _ => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.app.on_exit();
        self.painter.destroy();
    }
}
