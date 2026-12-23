//! Smooth, tile-free `egui` GPU-mesh port of React Bits `<MicroSlats />` wave & interactive fluid glow.

use eframe::egui::{self, Color32, Pos2, Rect};
use std::f32::consts::TAU;
use std::time::{Duration, Instant};

const FLUID_BASE: f32 = 44.0;
const PRESSURE_STEPS: usize = 10;
const SPLAT_FORCE: f32 = 6900.0;
const SPLASH_JETS: usize = 3;

const TURN: [f32; 4] = [0.0, -0.95, 0.78, 1.62];
const LENGTH: [f32; 4] = [2.6, 1.7, 1.12, 0.76];
const HEIGHT: [f32; 4] = [1.0, 0.75, 0.5, 0.3];
const SHIFT: [f32; 4] = [0.0, 2.3, 4.1, 1.1];

#[derive(Debug, Clone)]
pub struct WaveFieldConfig {
    pub color: [f32; 3],
    pub glint_color: [f32; 3],
    pub background: Color32,
    pub scale: f32,
    pub speed: f32,
    pub direction_deg: f32,
    pub chop: f32,
    pub glint: f32,
    pub contrast: f32,
    pub perspective: f32,
    pub fog: f32,
    pub interactive: bool,
    pub cursor_strength: f32,
    pub cursor_size: f32,
    pub swirl: f32,
    pub trail: f32,
    pub intro: bool,
    pub intro_duration: f32,
    pub opacity: f32,
    pub corner_radius: f32,
}

impl WaveFieldConfig {
    /// `<MicroSlats preset="swell" />` purple (`#A855F7`) + white (`#ffffff`) glow over Kinara's dark-blue background.
    pub fn kinara_purple_swell(opacity: f32) -> Self {
        Self {
            color: [168.0 / 255.0, 85.0 / 255.0, 247.0 / 255.0],
            glint_color: [1.0, 1.0, 1.0],
            background: Color32::from_rgb(8, 15, 30),
            scale: 1.5,
            speed: 0.6,
            direction_deg: 250.0,
            chop: 0.55,
            glint: 0.7,
            contrast: 1.25,
            perspective: 0.55,
            fog: 0.55,
            interactive: true,
            cursor_strength: 1.15,
            cursor_size: 46.0,
            swirl: 0.35,
            trail: 1.4,
            intro: true,
            intro_duration: 1.5,
            opacity,
            corner_radius: 8.0,
        }
    }
}

#[derive(Debug, Clone)]
struct FluidSim {
    w: usize,
    h: usize,
    vel_x: Vec<f32>,
    vel_y: Vec<f32>,
    vel_x_tmp: Vec<f32>,
    vel_y_tmp: Vec<f32>,
    ink: Vec<f32>,
    ink_tmp: Vec<f32>,
    pressure: Vec<f32>,
    pressure_tmp: Vec<f32>,
    divergence: Vec<f32>,
    curl: Vec<f32>,
}

impl FluidSim {
    fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Self {
            w,
            h,
            vel_x: vec![0.0; n],
            vel_y: vec![0.0; n],
            vel_x_tmp: vec![0.0; n],
            vel_y_tmp: vec![0.0; n],
            ink: vec![0.0; n],
            ink_tmp: vec![0.0; n],
            pressure: vec![0.0; n],
            pressure_tmp: vec![0.0; n],
            divergence: vec![0.0; n],
            curl: vec![0.0; n],
        }
    }

    fn clear(&mut self) {
        self.vel_x.fill(0.0);
        self.vel_y.fill(0.0);
        self.ink.fill(0.0);
        self.pressure.fill(0.0);
    }

    #[inline]
    fn idx(&self, x: isize, y: isize) -> usize {
        let cx = x.clamp(0, self.w as isize - 1) as usize;
        let cy = y.clamp(0, self.h as isize - 1) as usize;
        cy * self.w + cx
    }

    fn splat(&mut self, pos: [f32; 2], aspect: f32, vel: [f32; 2], ink_val: f32, radius: f32) {
        let [u, v] = pos;
        let [vx, vy] = vel;
        let r = radius.max(1e-5);
        for y in 0..self.h {
            let py = (y as f32 + 0.5) / self.h as f32 - v;
            for x in 0..self.w {
                let px = ((x as f32 + 0.5) / self.w as f32 - u) * aspect;
                let d2 = px * px + py * py;
                if d2 > r * 9.0 {
                    continue;
                }
                let falloff = (-d2 / r).exp();
                let i = y * self.w + x;
                self.vel_x[i] += vx * falloff;
                self.vel_y[i] += vy * falloff;
                self.ink[i] += ink_val * falloff;
            }
        }
    }

    fn sample_bilinear(&self, field: &[f32], u: f32, v: f32) -> f32 {
        let fx = (u * self.w as f32 - 0.5).clamp(0.0, (self.w - 1) as f32);
        let fy = (v * self.h as f32 - 0.5).clamp(0.0, (self.h - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let a = field[y0 * self.w + x0] * (1.0 - tx) + field[y0 * self.w + x1] * tx;
        let b = field[y1 * self.w + x0] * (1.0 - tx) + field[y1 * self.w + x1] * tx;
        a * (1.0 - ty) + b * ty
    }

    fn step(&mut self, dt: f32, swirl: f32, trail: f32) {
        let w = self.w as isize;
        let h = self.h as isize;

        if swirl > 0.0 {
            let swirl_strength = swirl.clamp(0.0, 2.0) * 40.0;
            for y in 0..h {
                for x in 0..w {
                    let l = self.vel_y[self.idx(x - 1, y)];
                    let r = self.vel_y[self.idx(x + 1, y)];
                    let t = self.vel_x[self.idx(x, y - 1)];
                    let b = self.vel_x[self.idx(x, y + 1)];
                    self.curl[y as usize * self.w + x as usize] = 0.5 * (r - l - b + t);
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let l = self.curl[self.idx(x - 1, y)].abs();
                    let r = self.curl[self.idx(x + 1, y)].abs();
                    let t = self.curl[self.idx(x, y - 1)].abs();
                    let b = self.curl[self.idx(x, y + 1)].abs();
                    let i = y as usize * self.w + x as usize;
                    let mid = self.curl[i];
                    let mut fx = 0.5 * (b - t);
                    let mut fy = 0.5 * (r - l);
                    let len = fx.hypot(fy) + 1e-4;
                    fx = (fx / len) * swirl_strength * mid;
                    fy = -(fy / len) * swirl_strength * mid;
                    self.vel_x[i] = (self.vel_x[i] + fx * dt).clamp(-1000.0, 1000.0);
                    self.vel_y[i] = (self.vel_y[i] + fy * dt).clamp(-1000.0, 1000.0);
                }
            }
        }

        for y in 0..h {
            for x in 0..w {
                let i = y as usize * self.w + x as usize;
                let mx = self.vel_x[i];
                let my = self.vel_y[i];
                let l = if x == 0 {
                    -mx
                } else {
                    self.vel_x[self.idx(x - 1, y)]
                };
                let r = if x == w - 1 {
                    -mx
                } else {
                    self.vel_x[self.idx(x + 1, y)]
                };
                let t = if y == 0 {
                    -my
                } else {
                    self.vel_y[self.idx(x, y - 1)]
                };
                let b = if y == h - 1 {
                    -my
                } else {
                    self.vel_y[self.idx(x, y + 1)]
                };
                self.divergence[i] = 0.5 * (r - l + b - t);
                self.pressure[i] *= 0.8;
            }
        }

        for _ in 0..PRESSURE_STEPS {
            for y in 0..h {
                for x in 0..w {
                    let l = self.pressure[self.idx(x - 1, y)];
                    let r = self.pressure[self.idx(x + 1, y)];
                    let t = self.pressure[self.idx(x, y - 1)];
                    let b = self.pressure[self.idx(x, y + 1)];
                    let i = y as usize * self.w + x as usize;
                    self.pressure_tmp[i] = (l + r + t + b - self.divergence[i]) * 0.25;
                }
            }
            std::mem::swap(&mut self.pressure, &mut self.pressure_tmp);
        }

        for y in 0..h {
            for x in 0..w {
                let l = self.pressure[self.idx(x - 1, y)];
                let r = self.pressure[self.idx(x + 1, y)];
                let t = self.pressure[self.idx(x, y - 1)];
                let b = self.pressure[self.idx(x, y + 1)];
                let i = y as usize * self.w + x as usize;
                self.vel_x[i] -= r - l;
                self.vel_y[i] -= b - t;
            }
        }

        let fade = 1.0 / trail.clamp(0.1, 10.0);
        let vel_decay = 1.0 / (1.0 + fade * 1.4 * dt);
        let ink_decay = 1.0 / (1.0 + fade * dt);
        let tx = 1.0 / self.w as f32;
        let ty = 1.0 / self.h as f32;

        for y in 0..self.h {
            let v = (y as f32 + 0.5) * ty;
            for x in 0..self.w {
                let u = (x as f32 + 0.5) * tx;
                let i = y * self.w + x;
                let from_u = u - dt * self.vel_x[i] * tx;
                let from_v = v - dt * self.vel_y[i] * ty;
                self.vel_x_tmp[i] = self.sample_bilinear(&self.vel_x, from_u, from_v) * vel_decay;
                self.vel_y_tmp[i] = self.sample_bilinear(&self.vel_y, from_u, from_v) * vel_decay;
                self.ink_tmp[i] = self.sample_bilinear(&self.ink, from_u, from_v) * ink_decay;
            }
        }
        std::mem::swap(&mut self.vel_x, &mut self.vel_x_tmp);
        std::mem::swap(&mut self.vel_y, &mut self.vel_y_tmp);
        std::mem::swap(&mut self.ink, &mut self.ink_tmp);
    }
}

pub struct WaveFieldEffect {
    time: f32,
    intro_clock: f32,
    last_update: Option<Instant>,
    fluid: Option<FluidSim>,
    fluid_until: Option<Instant>,
    fluid_dirty: bool,
    last_pointer: Option<Pos2>,
    splash_turn: f32,
}

impl Default for WaveFieldEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveFieldEffect {
    pub fn new() -> Self {
        Self {
            time: 0.0,
            intro_clock: 0.0,
            last_update: None,
            fluid: None,
            fluid_until: None,
            fluid_dirty: false,
            last_pointer: None,
            splash_turn: 0.0,
        }
    }

    fn ensure_fluid(&mut self, width: f32, height: f32) {
        let aspect = (width / height.max(1.0)).max(0.2);
        let (fw, fh) = if aspect >= 1.0 {
            (
                (FLUID_BASE * aspect).round().clamp(16.0, 88.0) as usize,
                FLUID_BASE as usize,
            )
        } else {
            (
                FLUID_BASE as usize,
                (FLUID_BASE / aspect).round().clamp(16.0, 88.0) as usize,
            )
        };
        if self.fluid.as_ref().is_some_and(|f| f.w == fw && f.h == fh) {
            return;
        }
        self.fluid = Some(FluidSim::new(fw, fh));
    }

    fn handle_pointer(&mut self, ui: &egui::Ui, rect: Rect, cfg: &WaveFieldConfig, now: Instant) {
        if !cfg.interactive {
            return;
        }
        let width = rect.width();
        let height = rect.height();
        let (hover_pos, primary_clicked) =
            ui.input(|i| (i.pointer.hover_pos(), i.pointer.primary_clicked()));
        let aspect = width / height;
        let ref_h = height.max(120.0);
        let radius = ((cfg.cursor_size.clamp(4.0, 600.0) / ref_h).powi(2) * 0.35).min(0.15);

        let Some(pos) = hover_pos else {
            self.last_pointer = None;
            return;
        };
        if !rect.contains(pos) {
            self.last_pointer = None;
            return;
        }
        let u = (pos.x - rect.min.x) / width;
        let v = (pos.y - rect.min.y) / height;
        if let Some(prev) = self.last_pointer {
            let dx = pos.x - prev.x;
            let dy = pos.y - prev.y;
            if dx.abs() > 0.25 || dy.abs() > 0.25 {
                if let Some(ref mut f) = self.fluid {
                    f.splat(
                        [u, v],
                        aspect,
                        [(dx / ref_h) * SPLAT_FORCE, (dy / ref_h) * SPLAT_FORCE],
                        0.15,
                        radius,
                    );
                }
                self.fluid_dirty = true;
                self.fluid_until = Some(now + Duration::from_secs_f32((cfg.trail * 5.0).max(1.5)));
            }
        }
        if primary_clicked {
            self.splash_turn += 2.39996;
            if let Some(ref mut f) = self.fluid {
                let jet = radius * 0.55;
                let reach = (jet * 0.5).sqrt() * 1.9;
                let push = SPLAT_FORCE * 0.08;
                for i in 0..SPLASH_JETS {
                    let angle = self.splash_turn + (i as f32 / SPLASH_JETS as f32) * TAU;
                    let (sy, cx) = angle.sin_cos();
                    let pu = u + (cx * reach) / aspect;
                    let pv = v + sy * reach;
                    let spin_x = (cx - sy) * std::f32::consts::FRAC_1_SQRT_2 * push;
                    let spin_y = (sy + cx) * std::f32::consts::FRAC_1_SQRT_2 * push;
                    f.splat([pu, pv], aspect, [spin_x, spin_y], 0.75, jet);
                }
                f.splat([u, v], aspect, [0.0, 0.0], 0.45, radius);
            }
            self.fluid_dirty = true;
            self.fluid_until = Some(now + Duration::from_secs_f32((cfg.trail * 5.0).max(1.5)));
        }
        self.last_pointer = Some(pos);
    }

    /// Builds the smooth wave & fluid glow mesh shape for `rect` (useful for painting behind panel widgets).
    pub fn build_shape(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        cfg: &WaveFieldConfig,
    ) -> Option<egui::Shape> {
        let width = rect.width();
        let height = rect.height();
        if width <= 2.0 || height <= 2.0 {
            return None;
        }

        let now = Instant::now();
        let dt = self
            .last_update
            .map(|prev| now.duration_since(prev).as_secs_f32().clamp(0.0, 0.05))
            .unwrap_or(1.0 / 60.0);
        self.last_update = Some(now);

        self.ensure_fluid(width, height);
        self.time += dt * cfg.speed;
        self.intro_clock = if cfg.intro {
            (self.intro_clock + dt / cfg.intro_duration.max(0.2)).min(1.0)
        } else {
            1.0
        };
        let intro_ease = if self.intro_clock < 0.5 {
            4.0 * self.intro_clock.powi(3)
        } else {
            1.0 - (-2.0 * self.intro_clock + 2.0).powi(3) * 0.5
        };

        self.handle_pointer(ui, rect, cfg, now);

        let fluid_active = self.fluid.is_some() && self.fluid_until.is_some_and(|t| now < t);
        if let Some(ref mut f) = self.fluid {
            if fluid_active {
                f.step(dt.clamp(1.0 / 240.0, 1.0 / 30.0), cfg.swirl, cfg.trail);
            } else if self.fluid_dirty {
                f.clear();
                self.fluid_dirty = false;
            }
        }

        // Smooth triangle grid: hardware-interpolated in 1 GPU draw call, zero discrete tiles.
        let cols = (width / 16.0).round().clamp(16.0, 56.0) as usize;
        let rows = (height / 16.0).round().clamp(4.0, 44.0) as usize;
        let vx_count = cols + 1;
        let vy_count = rows + 1;

        let dir_rad = cfg.direction_deg.to_radians();
        let headings: [(f32, f32); 4] = std::array::from_fn(|i| {
            let (s, c) = (dir_rad + TURN[i]).sin_cos();
            (c, s)
        });
        let horizon = 8.0 + (0.5 - 8.0) * cfg.perspective.clamp(0.0, 1.0);
        let inv_scale = 1.0 / cfg.scale.max(0.05);
        let steep = cfg.chop.clamp(0.0, 1.5) * 0.45;
        let total_amp: f32 = HEIGHT.iter().map(|&h| h * (1.0 + steep)).sum();
        let front = intro_ease * 1.35;
        let contrast = cfg.contrast.clamp(0.2, 4.0);
        let fog = cfg.fog.clamp(0.0, 1.0);
        let ink_strength = cfg.cursor_strength.clamp(0.0, 3.0);
        let opacity = cfg.opacity.clamp(0.0, 1.0);

        let mut mesh = egui::epaint::Mesh::default();
        mesh.vertices.reserve(vx_count * vy_count);
        mesh.indices.reserve(cols * rows * 6);

        for gy in 0..vy_count {
            let v = gy as f32 / rows as f32;
            let py = rect.min.y + v * height;
            let depth = (1.0 + horizon) / (v + horizon);
            let wy_base = (depth - 1.0) * horizon * 2.2;
            let haze = 1.0 - fog * (1.0 - v).powf(1.4);
            let reveal = 1.0 - smoothstep(front - 0.35, front, v);
            let sweep = (-((v - front + 0.22) / 0.07).powi(2)).exp() * (1.0 - intro_ease);

            for gx in 0..vx_count {
                let u = gx as f32 / cols as f32;
                let px = rect.min.x + u * width;

                let (flow_x, flow_y, ink) = if fluid_active {
                    if let Some(ref f) = self.fluid {
                        let vx = f.sample_bilinear(&f.vel_x, u, v) / f.w as f32 * width;
                        let vy = f.sample_bilinear(&f.vel_y, u, v) / f.h as f32 * height;
                        let ik = f.sample_bilinear(&f.ink, u, v);
                        (vx, vy, ik)
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0, 0.0)
                };

                let wx = ((px - rect.min.x - width * 0.5) / height * depth
                    - flow_x * 0.00018 * depth)
                    * inv_scale;
                let wy = (wy_base - flow_y * 0.00018 * depth) * inv_scale;

                let meander = 0.55 * ((wx * 0.23 + wy * 0.41) * 0.9 + self.time * 0.13).sin()
                    + 0.30 * ((wx * -0.37 + wy * 0.19) * 1.4 - self.time * 0.09).sin();

                let mut wave_h = 0.0_f32;
                for i in 0..4 {
                    let k = TAU / LENGTH[i];
                    let omega = (9.81 * k).sqrt() * 0.35;
                    let dot = wx * headings[i].0 + wy * headings[i].1;
                    let theta =
                        k * dot - omega * self.time + SHIFT[i] + meander * (0.6 + 0.3 * i as f32);
                    wave_h += HEIGHT[i] * (theta.cos() + steep * (2.0 * theta).cos());
                }

                let level = (0.5 + 0.5 * wave_h / (total_amp * 0.85)).clamp(0.0, 1.0);
                let crest = smoothstep(0.6, 1.0, level);
                let glint = crest * crest * cfg.glint.max(0.0);

                let mut light = (level.powf(contrast) + glint * 0.8) * haze;
                let glow = 1.0 - (-ink.max(0.0) * ink_strength * 1.6).exp();
                light = 1.0 - (1.0 - light.clamp(0.0, 1.0)) * (1.0 - glow);
                light = ((light + sweep * 0.8) * reveal).clamp(0.0, 1.0) * opacity;

                let tint = ((glint * 1.4).max(glow * 0.9) + sweep).clamp(0.0, 1.0);
                let r = mix_f32(cfg.color[0], cfg.glint_color[0], tint);
                let g = mix_f32(cfg.color[1], cfg.glint_color[1], tint);
                let b = mix_f32(cfg.color[2], cfg.glint_color[2], tint);

                let col = Color32::from_rgba_unmultiplied(
                    (r * 255.0).round().clamp(0.0, 255.0) as u8,
                    (g * 255.0).round().clamp(0.0, 255.0) as u8,
                    (b * 255.0).round().clamp(0.0, 255.0) as u8,
                    (light * 255.0).round().clamp(0.0, 255.0) as u8,
                );
                mesh.vertices.push(egui::epaint::Vertex {
                    pos: Pos2::new(px, py),
                    uv: egui::epaint::WHITE_UV,
                    color: col,
                });
            }
        }

        for gy in 0..rows {
            for gx in 0..cols {
                let i0 = (gy * vx_count + gx) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + vx_count as u32;
                let i3 = i2 + 1;
                mesh.indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
            }
        }

        if cfg.speed != 0.0 || self.intro_clock < 1.0 || fluid_active || self.fluid_dirty {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }

        Some(egui::Shape::mesh(mesh))
    }

    /// Draws a smooth, continuous interactive wave & fluid glow mesh over `rect` (no tiles).
    pub fn draw(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        rect: Rect,
        cfg: &WaveFieldConfig,
        paint_background: bool,
    ) {
        if rect.width() <= 2.0 || rect.height() <= 2.0 {
            return;
        }
        if paint_background {
            painter.rect_filled(rect, cfg.corner_radius, cfg.background);
        }
        if let Some(shape) = self.build_shape(ui, rect, cfg) {
            painter.with_clip_rect(rect).add(shape);
        }
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::Vec2;

    #[test]
    fn wave_field_renders_smooth_mesh_within_bounds() {
        let ctx = egui::Context::default();
        let mut wave = WaveFieldEffect::new();
        let cfg = WaveFieldConfig::kinara_purple_swell(0.65);
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(320.0, 240.0))),
            ..Default::default()
        };
        let mut drawn_rect = Rect::NOTHING;
        let mut last_output = None;
        for step in 0..2 {
            let mut input = raw.clone();
            let pos = if step == 0 {
                Pos2::new(120.0, 90.0)
            } else {
                Pos2::new(170.0, 130.0)
            };
            input.events.push(egui::Event::PointerMoved(pos));
            last_output = Some(ctx.run(input, |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    let (rect, _) =
                        ui.allocate_exact_size(Vec2::new(280.0, 200.0), egui::Sense::hover());
                    wave.draw(ui, ui.painter(), rect, &cfg, true);
                    drawn_rect = rect;
                });
            }));
        }
        assert!(drawn_rect.is_finite());
        assert!(drawn_rect.max.x <= 320.5 && drawn_rect.max.y <= 240.5);
        assert!(wave.fluid.is_some());
        assert!(wave.fluid_dirty);
        assert!(!last_output.unwrap().shapes.is_empty());
    }
}
