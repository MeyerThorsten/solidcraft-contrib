//! Opens one window on the crate's own runner and painter (no eframe):
//! `cargo run -p solidcraft-window-gpu --example window_runner`.

use std::sync::Arc;

use solidcraft_window_gpu::runner::{App, Frame, RunOptions, run};
use solidcraft_window_gpu::{DeviceSetup, WindowConfig, egui_wgpu, wgpu};

struct Demo {
    clicks: u32,
}

impl App for Demo {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &Frame<'_>) {
        egui::CentralPanel::default().show(ui, |ui| {
            let adapter = frame.render_state().map(|rs| rs.adapter.get_info());
            ui.label(format!("Adapter: {}", adapter.map_or_else(|| "none yet".to_owned(), |a| format!("{:?} {}", a.backend, a.name))));
            if ui.button(format!("Clicked {} times", self.clicks)).clicked() {
                self.clicks += 1;
            }
        });
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let options = RunOptions {
        viewport: egui::ViewportBuilder::default().with_title("window runner").with_inner_size([480.0, 320.0]),
        instance,
        window: WindowConfig {
            device: DeviceSetup {
                power_preference: wgpu::PowerPreference::HighPerformance,
                select: None,
                device_descriptor: Arc::new(|_| wgpu::DeviceDescriptor::default()),
            },
            surface: egui_wgpu::SurfaceConfig::HIGH_THROUGHPUT,
            on_surface_status: Arc::new(solidcraft_window_gpu::on_surface_status),
        },
        renderer: egui_wgpu::RendererOptions::default(),
        transparent: false,
    };
    run(options, Demo { clicks: 0 })?;
    Ok(())
}
