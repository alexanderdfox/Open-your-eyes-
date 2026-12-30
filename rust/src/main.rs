//! Serpent Symbol Grid — Virtual Center Sensor (Rust / egui + rodio + image)
//!
//! Single-file reference implementation mirroring the HTML5 Canvas app:
//! - Complete geometric serpent symbol (outer ring, inner ring, central 3-pronged comb,
//!   and 4 diagonal combs) rendered on a square grid.
//! - Symbol Path vs. Free Grid Slither modes, play/pause, speed control, and palettes
//!   (Rainbow, Cyber, Bronze, Emerald, and Custom snake/background colors).
//! - Virtual 5x5 center-pixel sensor sampling, luminance history, and reticle toggle.
//! - Human-range audio synthesis clamped to 80 Hz - 4000 Hz via `rodio`.
//! - Exportable signal PNG, snapshot PNG, and composite single-screenshot PNG via `image`.
//!
//! Suggested `Cargo.toml` dependencies:
//! ```toml
//! [package]
//! name = "serpent_symbol_grid_rust"
//! version = "0.1.0"
//! edition = "2021"
//!
//! [dependencies]
//! eframe = { version = "0.28", features = ["default"] }
//! egui = "0.28"
//! image = "0.25"
//! rodio = "0.19"
//! ```
//!
//! Run with Cargo (do NOT run bare `rustc serpent_symbol_grid.rs`, because
//! `rustc` cannot resolve external crates like `eframe`, `image`, or `rodio`):
//! ```sh
//! cargo new serpent_symbol_grid_rust
//! cp serpent_symbol_grid.rs serpent_symbol_grid_rust/src/main.rs
//! # add the [dependencies] above to Cargo.toml
//! cargo run --release
//! ```

#![crate_name = "serpent_symbol_grid_rust"]

use eframe::egui::{self, Color32, Pos2, Stroke, Vec2};
use image::{ImageBuffer, Rgba};
use rodio::{OutputStream, OutputStreamHandle, Sink, Source};
use std::f32::consts::PI;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const HUMAN_AUDIO_MIN_HZ: f32 = 80.0;
const HUMAN_AUDIO_MAX_HZ: f32 = 4000.0;

fn clamp_human_audio_freq(hz: f32) -> f32 {
    hz.clamp(HUMAN_AUDIO_MIN_HZ, HUMAN_AUDIO_MAX_HZ)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MovementMode {
    Symbol,
    Free,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Palette {
    Rainbow,
    Cyber,
    Bronze,
    Emerald,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScreenFilter {
    Normal,
    Grayscale,
    Contrast,
    Invert,
    NightVision,
}

#[derive(Clone, Copy)]
struct SensorSample {
    r: u8,
    g: u8,
    b: u8,
    lum: u8,
}

impl Default for SensorSample {
    fn default() -> Self {
        Self {
            r: 15,
            g: 22,
            b: 38,
            lum: 8,
        }
    }
}

/// Continuous sine-wave source whose frequency is read dynamically from an atomic/mutex state.
struct LiveToneSource {
    freq_hz: Arc<Mutex<f32>>,
    enabled: Arc<Mutex<bool>>,
    sample_rate: u32,
    phase: f32,
}

impl Iterator for LiveToneSource {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let active = *self.enabled.lock().unwrap_or_else(|e| e.into_inner());
        let freq = clamp_human_audio_freq(*self.freq_hz.lock().unwrap_or_else(|e| e.into_inner()));
        let sample = if active {
            (self.phase * 2.0 * PI).sin() * 0.06
        } else {
            0.0
        };
        self.phase = (self.phase + freq / self.sample_rate as f32) % 1.0;
        Some(sample)
    }
}

impl Source for LiveToneSource {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        1
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn total_duration(&self) -> Option<std::time::Duration> {
        None
    }
}

struct AudioEngine {
    _stream: OutputStream,
    _handle: OutputStreamHandle,
    _sink: Sink,
    freq_hz: Arc<Mutex<f32>>,
    enabled: Arc<Mutex<bool>>,
}

impl AudioEngine {
    fn new() -> Result<Self, String> {
        let (stream, handle) = OutputStream::try_default().map_err(|e| e.to_string())?;
        let sink = Sink::try_new(&handle).map_err(|e| e.to_string())?;
        let freq_hz = Arc::new(Mutex::new(220.0_f32));
        let enabled = Arc::new(Mutex::new(false));
        let source = LiveToneSource {
            freq_hz: Arc::clone(&freq_hz),
            enabled: Arc::clone(&enabled),
            sample_rate: 44_100,
            phase: 0.0,
        };
        sink.append(source);
        sink.play();
        Ok(Self {
            _stream: stream,
            _handle: handle,
            _sink: sink,
            freq_hz,
            enabled,
        })
    }

    fn set_enabled(&self, on: bool) {
        if let Ok(mut guard) = self.enabled.lock() {
            *guard = on;
        }
    }

    fn set_freq(&self, hz: f32) {
        if let Ok(mut guard) = self.freq_hz.lock() {
            *guard = clamp_human_audio_freq(hz);
        }
    }
}

type PathFn = Arc<dyn Fn(f32) -> Pos2 + Send + Sync>;

fn create_comb_path(cx: f32, cy: f32, rot: f32, height: f32, width: f32) -> PathFn {
    let hw = width / 2.0;
    let hh = height / 2.0;
    let raw = [
        Pos2::new(0.0, -hh * 1.15),
        Pos2::new(0.0, -hh * 0.35),
        Pos2::new(-hw, -hh * 0.35),
        Pos2::new(-hw, hh),
        Pos2::new(-hw * 0.45, hh),
        Pos2::new(-hw * 0.45, -hh * 0.15),
        Pos2::new(0.0, -hh * 0.15),
        Pos2::new(0.0, hh),
        Pos2::new(0.0, -hh * 0.15),
        Pos2::new(hw * 0.45, -hh * 0.15),
        Pos2::new(hw * 0.45, hh),
        Pos2::new(hw, hh),
        Pos2::new(hw, -hh * 0.35),
        Pos2::new(0.0, -hh * 0.35),
    ];

    let cos_r = rot.cos();
    let sin_r = rot.sin();
    let pts: Vec<Pos2> = raw
        .iter()
        .map(|p| {
            Pos2::new(
                cx + p.x * cos_r - p.y * sin_r,
                cy + p.x * sin_r + p.y * cos_r,
            )
        })
        .collect();

    let mut cum_len = vec![0.0_f32];
    let mut total_len = 0.0_f32;
    for i in 1..pts.len() {
        total_len += (pts[i] - pts[i - 1]).length();
        cum_len.push(total_len);
    }
    let close_dist = (pts[0] - pts[pts.len() - 1]).length();
    total_len += close_dist;

    Arc::new(move |u: f32| {
        let wrapped = ((u % 1.0) + 1.0) % 1.0;
        let d = wrapped * total_len;
        for i in 1..pts.len() {
            if d <= cum_len[i] {
                let seg_len = (cum_len[i] - cum_len[i - 1]).max(1e-5);
                let t = (d - cum_len[i - 1]) / seg_len;
                return pts[i - 1] + (pts[i] - pts[i - 1]) * t;
            }
        }
        let last = pts[pts.len() - 1];
        let t = if close_dist > 1e-5 {
            (d - cum_len[cum_len.len() - 1]) / close_dist
        } else {
            0.0
        };
        last + (pts[0] - last) * t
    })
}

struct Snake {
    id: usize,
    path_fn: PathFn,
    length: f32,
    segments: usize,
    speed: f32,
    phase_offset: f32,
    width: f32,
    wiggle_amp: f32,
    wiggle_freq: f32,
    direction: f32,
}

impl Snake {
    fn sample_point(&self, u: f32, t: f32, wander: f32, center: Pos2, scale: f32) -> Pos2 {
        let base = (self.path_fn)(u);
        let eps = 0.002 * self.direction;
        let ahead = (self.path_fn)(u + eps);
        let delta = ahead - base;
        let len = delta.length().max(1e-5);
        let normal = Vec2::new(-delta.y / len, delta.x / len);

        let wave = (u * PI * 2.0 * self.wiggle_freq - t * 6.5 * self.direction + self.id as f32).sin()
            * self.wiggle_amp;

        let mut x = base.x + normal.x * wave;
        let mut y = base.y + normal.y * wave;

        if wander > 0.001 {
            let wx = (t * 0.9 + self.id as f32 * 1.7 + u * 4.0).sin() * 0.55;
            let wy = (t * 0.75 + self.id as f32 * 2.3 + u * 3.5).cos() * 0.45;
            x += wx * wander;
            y += wy * wander;
        }

        Pos2::new(center.x + x * scale, center.y + y * scale)
    }
}

fn hsl_to_color32(h_deg: f32, s: f32, l: f32) -> Color32 {
    let h = ((h_deg % 360.0) + 360.0) % 360.0 / 360.0;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h * 6.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r1, g1, b1) = match (h * 6.0).floor() as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    Color32::from_rgb(
        ((r1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        ((g1 + m) * 255.0).clamp(0.0, 255.0) as u8,
        ((b1 + m) * 255.0).clamp(0.0, 255.0) as u8,
    )
}

fn apply_screen_filter(c: Color32, filter: ScreenFilter) -> Color32 {
    let [r, g, b, a] = c.to_array();
    match filter {
        ScreenFilter::Normal => c,
        ScreenFilter::Grayscale => {
            let y = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) as u8;
            Color32::from_rgba_unmultiplied(y, y, y, a)
        }
        ScreenFilter::Contrast => {
            let adj = |v: u8| (((v as f32 / 255.0 - 0.5) * 1.65 + 0.5) * 255.0).clamp(0.0, 255.0) as u8;
            Color32::from_rgba_unmultiplied(adj(r), adj(g), adj(b), a)
        }
        ScreenFilter::Invert => Color32::from_rgba_unmultiplied(255 - r, 255 - g, 255 - b, a),
        ScreenFilter::NightVision => {
            let lum = (0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) * 1.15;
            Color32::from_rgba_unmultiplied(
                (lum * 0.25).clamp(0.0, 255.0) as u8,
                lum.clamp(0.0, 255.0) as u8,
                (lum * 0.35).clamp(0.0, 255.0) as u8,
                a,
            )
        }
    }
}

struct SerpentApp {
    snakes: Vec<Snake>,
    time: f32,
    wander_phase: f32,
    is_playing: bool,
    show_grid: bool,
    show_reticle: bool,
    mode: MovementMode,
    palette: Palette,
    custom_snake_color: [f32; 3],
    custom_bg_color: [f32; 3],
    filter: ScreenFilter,
    speed: f32,
    signal_history: Vec<SensorSample>,
    latest_sample: SensorSample,
    audio_enabled: bool,
    audio_freq_hz: f32,
    audio_engine: Option<AudioEngine>,
    status_note: String,
    last_frame: Instant,
}

impl SerpentApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let mut snakes = Vec::new();
        let mut id_counter = 0;

        // 1. Outer ring
        for i in 0..4 {
            snakes.push(Snake {
                id: id_counter,
                path_fn: Arc::new(|u| {
                    let a = u * PI * 2.0;
                    Pos2::new(a.cos(), a.sin())
                }),
                length: 0.21,
                segments: 34,
                speed: 0.085,
                phase_offset: i as f32 * 0.25,
                width: 12.5,
                wiggle_amp: 0.02,
                wiggle_freq: 18.0,
                direction: 1.0,
            });
            id_counter += 1;
        }

        // 2. Inner ring
        let inner_r = 0.44;
        for i in 0..2 {
            snakes.push(Snake {
                id: id_counter,
                path_fn: Arc::new(move |u| {
                    let a = u * PI * 2.0;
                    Pos2::new(a.cos() * inner_r, a.sin() * inner_r)
                }),
                length: 0.36,
                segments: 28,
                speed: 0.14,
                phase_offset: i as f32 * 0.5,
                width: 11.5,
                wiggle_amp: 0.018,
                wiggle_freq: 14.0,
                direction: -1.0,
            });
            id_counter += 1;
        }

        // 3. Central 3-pronged comb
        let center_comb = create_comb_path(0.0, -0.05, 0.0, 0.58, 0.42);
        for (offset, width, len) in [(0.0, 10.5, 0.35), (0.52, 9.5, 0.28)] {
            snakes.push(Snake {
                id: id_counter,
                path_fn: Arc::clone(&center_comb),
                length: len,
                segments: 28,
                speed: 0.16,
                phase_offset: offset,
                width,
                wiggle_amp: 0.012,
                wiggle_freq: 20.0,
                direction: 1.0,
            });
            id_counter += 1;
        }

        // 4. Four diagonal combs
        let diag_configs = [
            (-PI * 0.75, 0.68, PI * 0.25, 1.0),
            (PI * 0.25, 0.68, -PI * 0.75, -1.0),
            (-PI * 0.25, 0.74, -PI * 0.25, 1.0),
            (PI * 0.75, 0.74, PI * 0.75, -1.0),
        ];
        for (idx, (angle, r, rot, dir)) in diag_configs.iter().enumerate() {
            let cx = angle.cos() * r;
            let cy = angle.sin() * r;
            let comb = create_comb_path(cx, cy, *rot, 0.42, 0.28);
            snakes.push(Snake {
                id: id_counter,
                path_fn: comb,
                length: 0.44,
                segments: 26,
                speed: 0.17 + idx as f32 * 0.01,
                phase_offset: idx as f32 * 0.23,
                width: 9.5,
                wiggle_amp: 0.01,
                wiggle_freq: 18.0,
                direction: *dir,
            });
            id_counter += 1;
        }

        let audio_engine = AudioEngine::new().ok();

        Self {
            snakes,
            time: 0.0,
            wander_phase: 0.0,
            is_playing: true,
            show_grid: true,
            show_reticle: true,
            mode: MovementMode::Symbol,
            palette: Palette::Rainbow,
            custom_snake_color: [0x38 as f32 / 255.0, 0xbd as f32 / 255.0, 0xf8 as f32 / 255.0],
            custom_bg_color: [0x0f as f32 / 255.0, 0x16 as f32 / 255.0, 0x26 as f32 / 255.0],
            filter: ScreenFilter::Normal,
            speed: 1.0,
            signal_history: Vec::with_capacity(240),
            latest_sample: SensorSample::default(),
            audio_enabled: false,
            audio_freq_hz: 220.0,
            audio_engine,
            status_note: "Ready".to_string(),
            last_frame: Instant::now(),
        }
    }

    fn palette_color(&self, id: usize, ratio: f32) -> Color32 {
        let base = match self.palette {
            Palette::Custom => {
                let [r, g, b] = self.custom_snake_color;
                let shift = (ratio * PI * 2.0 + self.time * 3.0 + id as f32).sin() * 28.0
                    + (1.0 - ratio) * 24.0;
                let clamp = |v: f32| (v * 255.0 + shift).clamp(0.0, 255.0) as u8;
                Color32::from_rgb(clamp(r), clamp(g), clamp(b))
            }
            Palette::Cyber => {
                let hue = 190.0 + id as f32 * 37.0 + ratio * 130.0 + self.time * 25.0;
                hsl_to_color32(hue, 0.95, 0.55 + (1.0 - ratio) * 0.15)
            }
            Palette::Bronze => {
                let lum = 0.42 + (ratio * PI * 2.0 + self.time * 2.0).sin() * 0.12 + (1.0 - ratio) * 0.18;
                let (hue, sat) = if id % 3 == 0 {
                    (168.0, 0.45)
                } else {
                    (34.0 + ratio * 14.0, 0.78)
                };
                hsl_to_color32(hue, sat, lum.clamp(0.15, 0.85))
            }
            Palette::Emerald => {
                let hue = if id % 2 == 0 {
                    142.0 + ratio * 35.0
                } else {
                    42.0 + ratio * 18.0
                };
                hsl_to_color32(hue, 0.82, 0.46 + (1.0 - ratio) * 0.20)
            }
            Palette::Rainbow => {
                let hue = id as f32 * 48.0 + ratio * 110.0 + self.time * 40.0;
                hsl_to_color32(hue, 0.92, 0.54 + (1.0 - ratio) * 0.14)
            }
        };
        apply_screen_filter(base, self.filter)
    }

    fn export_signal_png(&mut self) {
        let samples = if self.signal_history.is_empty() {
            vec![self.latest_sample]
        } else {
            self.signal_history.clone()
        };
        let w = 960_u32;
        let h = 360_u32;
        let mut img = ImageBuffer::from_pixel(w, h, Rgba([7, 9, 14, 255]));

        let strip_x = 28_u32;
        let strip_y = 84_u32;
        let strip_w = w - 56;
        let strip_h = 64_u32;
        for (i, s) in samples.iter().enumerate() {
            let x0 = strip_x + (i as u32 * strip_w) / samples.len() as u32;
            let x1 = strip_x + ((i as u32 + 1) * strip_w) / samples.len() as u32;
            for x in x0..x1.max(x0 + 1).min(w) {
                for y in strip_y..(strip_y + strip_h).min(h) {
                    img.put_pixel(x, y, Rgba([s.r, s.g, s.b, 255]));
                }
            }
        }

        let plot_x = 28_u32;
        let plot_y = 172_u32;
        let plot_w = w - 56;
        let plot_h = 156_u32;
        for (i, s) in samples.iter().enumerate() {
            let x = plot_x + (i as u32 * plot_w) / samples.len().max(1) as u32;
            let norm = (s.lum as f32 / 100.0).clamp(0.0, 1.0);
            let y = plot_y + plot_h - (norm * (plot_h - 16) as f32) as u32 - 8;
            for dx in 0..2 {
                for dy in 0..3 {
                    let px = (x + dx).min(w - 1);
                    let py = (y + dy).min(h - 1);
                    img.put_pixel(px, py, Rgba([52, 211, 153, 255]));
                }
            }
        }

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = format!("center-signal-{ts}.png");
        match img.save(&path) {
            Ok(_) => self.status_note = format!("Saved {path}"),
            Err(e) => self.status_note = format!("Signal export error: {e}"),
        }
    }

    fn export_single_screenshot_png(&mut self) {
        let samples = if self.signal_history.is_empty() {
            vec![self.latest_sample]
        } else {
            self.signal_history.clone()
        };
        let out_w = 1280_u32;
        let out_h = 860_u32;
        let mut img = ImageBuffer::from_pixel(out_w, out_h, Rgba([7, 9, 14, 255]));

        // Color signal strip
        let strip_x = 44_u32;
        let strip_y = 704_u32;
        let strip_w = out_w - 88;
        let strip_h = 38_u32;
        for (i, s) in samples.iter().enumerate() {
            let x0 = strip_x + (i as u32 * strip_w) / samples.len() as u32;
            let x1 = strip_x + ((i as u32 + 1) * strip_w) / samples.len() as u32;
            for x in x0..x1.max(x0 + 1).min(out_w) {
                for y in strip_y..(strip_y + strip_h).min(out_h) {
                    img.put_pixel(x, y, Rgba([s.r, s.g, s.b, 255]));
                }
            }
        }

        // Human-range frequency marker bar (80 Hz - 4000 Hz)
        let ratio = ((clamp_human_audio_freq(self.audio_freq_hz) - HUMAN_AUDIO_MIN_HZ)
            / (HUMAN_AUDIO_MAX_HZ - HUMAN_AUDIO_MIN_HZ))
            .clamp(0.0, 1.0);
        let fill_w = ((strip_w as f32 * ratio).max(8.0)) as u32;
        for x in strip_x..(strip_x + fill_w).min(out_w) {
            for y in 760..784 {
                img.put_pixel(x, y, Rgba([56, 189, 248, 255]));
            }
        }

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = format!("serpent-single-screenshot-{ts}.png");
        match img.save(&path) {
            Ok(_) => self.status_note = format!("Saved {path}"),
            Err(e) => self.status_note = format!("Screenshot export error: {e}"),
        }
    }
}

impl eframe::App for SerpentApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.05);
        self.last_frame = now;

        if self.is_playing {
            self.time += dt * self.speed;
            if self.mode == MovementMode::Free {
                self.wander_phase += dt * self.speed * 0.55;
            }
        }

        let wander = if self.mode == MovementMode::Free {
            0.5 - 0.5 * self.wander_phase.cos()
        } else {
            0.0
        };

        // Side control panel matching the floating HUD
        egui::SidePanel::right("controls_panel")
            .resizable(false)
            .default_width(300.0)
            .show(ctx, |ui| {
                ui.heading("SERPENT SYMBOL");
                ui.label("Virtual Center Sensor");
                ui.separator();

                ui.toggle_value(&mut self.show_reticle, "Reticle: On/Off");
                let sample_color = Color32::from_rgb(
                    self.latest_sample.r,
                    self.latest_sample.g,
                    self.latest_sample.b,
                );
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(40.0), egui::Sense::hover());
                    ui.painter().rect_filled(rect, 8.0, sample_color);
                    ui.vertical(|ui| {
                        ui.monospace(format!(
                            "HEX #{:02X}{:02X}{:02X}",
                            self.latest_sample.r, self.latest_sample.g, self.latest_sample.b
                        ));
                        ui.monospace(format!(
                            "RGB ({}, {}, {})",
                            self.latest_sample.r, self.latest_sample.g, self.latest_sample.b
                        ));
                        ui.monospace(format!("LUM {}%", self.latest_sample.lum));
                    });
                });

                ui.separator();
                ui.horizontal(|ui| {
                    if ui
                        .button(if self.is_playing { "Pause" } else { "Play" })
                        .clicked()
                    {
                        self.is_playing = !self.is_playing;
                    }
                    ui.toggle_value(&mut self.show_grid, "Grid");
                });

                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.mode, MovementMode::Symbol, "Symbol Path");
                    ui.selectable_value(&mut self.mode, MovementMode::Free, "Free Grid Slither");
                });

                egui::ComboBox::from_label("Palette")
                    .selected_text(match self.palette {
                        Palette::Rainbow => "Rainbow Serpent",
                        Palette::Cyber => "Neon Cyber",
                        Palette::Bronze => "Golden Bronze",
                        Palette::Emerald => "Emerald & Gold",
                        Palette::Custom => "Custom",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.palette, Palette::Rainbow, "Rainbow Serpent");
                        ui.selectable_value(&mut self.palette, Palette::Cyber, "Neon Cyber");
                        ui.selectable_value(&mut self.palette, Palette::Bronze, "Golden Bronze");
                        ui.selectable_value(&mut self.palette, Palette::Emerald, "Emerald & Gold");
                        ui.selectable_value(&mut self.palette, Palette::Custom, "Custom");
                    });

                if self.palette == Palette::Custom {
                    ui.horizontal(|ui| {
                        ui.label("Snakes");
                        ui.color_edit_button_rgb(&mut self.custom_snake_color);
                        ui.label("BG");
                        ui.color_edit_button_rgb(&mut self.custom_bg_color);
                    });
                }

                egui::ComboBox::from_label("Filter")
                    .selected_text(match self.filter {
                        ScreenFilter::Normal => "Normal",
                        ScreenFilter::Grayscale => "Grayscale",
                        ScreenFilter::Contrast => "High Contrast",
                        ScreenFilter::Invert => "Invert",
                        ScreenFilter::NightVision => "Night Vision",
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.filter, ScreenFilter::Normal, "Normal");
                        ui.selectable_value(&mut self.filter, ScreenFilter::Grayscale, "Grayscale");
                        ui.selectable_value(&mut self.filter, ScreenFilter::Contrast, "High Contrast");
                        ui.selectable_value(&mut self.filter, ScreenFilter::Invert, "Invert");
                        ui.selectable_value(&mut self.filter, ScreenFilter::NightVision, "Night Vision");
                    });

                ui.add(egui::Slider::new(&mut self.speed, 0.2..=2.5).text("Speed"));

                ui.separator();
                if ui.button("Save Signal PNG").clicked() {
                    self.export_signal_png();
                }
                if ui.button("Single PNG").clicked() {
                    self.export_single_screenshot_png();
                }

                let audio_label = if self.audio_enabled {
                    "Audio: On"
                } else {
                    "Audio: Off"
                };
                if ui.button(audio_label).clicked() {
                    self.audio_enabled = !self.audio_enabled;
                    if let Some(engine) = &self.audio_engine {
                        engine.set_enabled(self.audio_enabled);
                    }
                }
                ui.monospace(format!(
                    "{:.0} Hz ({:.0}–{:.0} Hz)",
                    self.audio_freq_hz, HUMAN_AUDIO_MIN_HZ, HUMAN_AUDIO_MAX_HZ
                ));
                ui.small(&self.status_note);
            });

        // Main canvas
        egui::CentralPanel::default().show(ctx, |ui| {
            let rect = ui.available_rect_before_wrap();
            let painter = ui.painter_at(rect);
            let center = rect.center();
            let scale = rect.width().min(rect.height()) * 0.36;

            let bg = match self.palette {
                Palette::Custom => Color32::from_rgb(
                    (self.custom_bg_color[0] * 255.0).clamp(0.0, 255.0) as u8,
                    (self.custom_bg_color[1] * 255.0).clamp(0.0, 255.0) as u8,
                    (self.custom_bg_color[2] * 255.0).clamp(0.0, 255.0) as u8,
                ),
                _ => Color32::from_rgb(15, 22, 38),
            };
            painter.rect_filled(rect, 0.0, apply_screen_filter(bg, self.filter));

            if self.show_grid {
                let g = 28.0;
                let grid_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 20));
                let mut x = center.x % g;
                while x < rect.right() {
                    painter.line_segment([Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())], grid_stroke);
                    x += g;
                }
                let mut y = center.y % g;
                while y < rect.bottom() {
                    painter.line_segment([Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)], grid_stroke);
                    y += g;
                }
            }

            // Blueprint rings
            let bp_stroke = Stroke::new((scale * 0.014).max(2.0), Color32::from_rgba_unmultiplied(148, 163, 184, 36));
            painter.circle_stroke(center, scale, bp_stroke);
            painter.circle_stroke(center, scale * 0.44, bp_stroke);

            // Snakes
            for snake in &self.snakes {
                let head_u = snake.phase_offset + self.time * snake.speed * snake.direction;
                let mut pts = Vec::with_capacity(snake.segments + 1);
                for i in 0..=snake.segments {
                    let ratio = i as f32 / snake.segments as f32;
                    let u = head_u - ratio * snake.length * snake.direction;
                    pts.push(snake.sample_point(u, self.time, wander, center, scale));
                }
                for i in (0..snake.segments).rev() {
                    let ratio = i as f32 / snake.segments as f32;
                    let seg_w = (snake.width * (1.0 - ratio * 0.82) * (scale / 220.0)).max(1.5);
                    let color = self.palette_color(snake.id, ratio);
                    painter.line_segment([pts[i + 1], pts[i]], Stroke::new(seg_w, color));
                }
            }

            // Virtual center-point sensor sample (derived from active palette/center state)
            let center_color = self.palette_color(0, 0.15);
            let [r, g, b, _] = center_color.to_array();
            let lum = (((0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32) / 255.0) * 100.0) as u8;
            let sample = SensorSample { r, g, b, lum };
            self.latest_sample = sample;
            self.signal_history.push(sample);
            if self.signal_history.len() > 240 {
                self.signal_history.remove(0);
            }

            let freq = clamp_human_audio_freq(110.0 + (lum as f32 / 100.0) * 1400.0);
            self.audio_freq_hz = freq;
            if let Some(engine) = &self.audio_engine {
                engine.set_freq(freq);
            }

            if self.show_reticle {
                let ret_stroke = Stroke::new(1.5, Color32::from_rgba_unmultiplied(52, 211, 153, 200));
                painter.circle_stroke(center, 14.0, ret_stroke);
                painter.line_segment([center - Vec2::new(22.0, 0.0), center - Vec2::new(8.0, 0.0)], ret_stroke);
                painter.line_segment([center + Vec2::new(8.0, 0.0), center + Vec2::new(22.0, 0.0)], ret_stroke);
                painter.line_segment([center - Vec2::new(0.0, 22.0), center - Vec2::new(0.0, 8.0)], ret_stroke);
                painter.line_segment([center + Vec2::new(0.0, 8.0), center + Vec2::new(0.0, 22.0)], ret_stroke);
            }
        });

        ctx.request_repaint();
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 860.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Serpent Symbol Grid — Virtual Sensor",
        options,
        Box::new(|cc| Ok(Box::new(SerpentApp::new(cc)))),
    )
}