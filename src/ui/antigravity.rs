//! Smooth `egui` GPU-mesh port of React Bits `<Antigravity />` interactive particle ring.

use eframe::egui::{self, Color32, Pos2, Rect};
use std::f32::consts::TAU;
use std::time::{Duration, Instant};

const WORLD_HEIGHT: f32 = 31.5;
const PALETTE_SIZE: usize = 256;
const DEFAULT_COLORS: [[f32; 3]; 3] = [
    [0x52 as f32 / 255.0, 0x27 as f32 / 255.0, 1.0],
    [1.0, 0x9F as f32 / 255.0, 0xFC as f32 / 255.0],
    [
        0xB4 as f32 / 255.0,
        0x97 as f32 / 255.0,
        0xCF as f32 / 255.0,
    ],
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleShape {
    Capsule,
    Sphere,
    Box,
    Tetrahedron,
}

impl ParticleShape {
    pub const ALL: [Self; 4] = [Self::Capsule, Self::Sphere, Self::Box, Self::Tetrahedron];

    pub fn label(self) -> &'static str {
        match self {
            Self::Capsule => "Capsule",
            Self::Sphere => "Sphere",
            Self::Box => "Box",
            Self::Tetrahedron => "Tetrahedron",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode {
    Conic,
    Radial,
    Random,
}

impl ColorMode {
    pub const ALL: [Self; 3] = [Self::Conic, Self::Radial, Self::Random];

    pub fn label(self) -> &'static str {
        match self {
            Self::Conic => "Conic",
            Self::Radial => "Radial",
            Self::Random => "Random",
        }
    }
}

#[derive(Debug, Clone)]
pub struct AntigravityConfig {
    pub colors: Vec<[f32; 3]>,
    pub color: Option<[f32; 3]>,
    pub color_mode: ColorMode,
    pub color_speed: f32,
    pub particle_shape: ParticleShape,
    pub count: usize,
    pub particle_size: f32,
    pub particle_variance: f32,
    pub magnet_radius: f32,
    pub ring_radius: f32,
    pub field_strength: f32,
    pub wave_amplitude: f32,
    pub wave_count: i32,
    pub wave_speed: f32,
    pub rotation_speed: f32,
    pub pulse_speed: f32,
    pub depth_factor: f32,
    pub ambient: f32,
    pub lerp_speed: f32,
    pub auto_animate: bool,
    pub interactive: bool,
    pub click_burst: bool,
    pub intro: bool,
    pub light_mode: bool,
    pub opacity: f32,
}

impl Default for AntigravityConfig {
    fn default() -> Self {
        Self {
            colors: DEFAULT_COLORS.to_vec(),
            color: None,
            color_mode: ColorMode::Conic,
            color_speed: 0.05,
            particle_shape: ParticleShape::Capsule,
            count: 1500,
            particle_size: 0.9,
            particle_variance: 1.0,
            magnet_radius: 9.0,
            ring_radius: 7.0,
            field_strength: 10.0,
            wave_amplitude: 1.0,
            wave_count: 3,
            wave_speed: 0.4,
            rotation_speed: 0.0,
            pulse_speed: 3.0,
            depth_factor: 1.0,
            ambient: 0.25,
            lerp_speed: 0.05,
            auto_animate: true,
            interactive: true,
            click_burst: true,
            intro: true,
            light_mode: false,
            opacity: 1.0,
        }
    }
}

impl AntigravityConfig {
    /// `<Antigravity />` tuned for Kinara's dark-blue & purple studio panels.
    pub fn kinara_panel(
        opacity: f32,
        count: usize,
        shape: ParticleShape,
        color_mode: ColorMode,
    ) -> Self {
        Self {
            count: count.clamp(1, 20000),
            particle_shape: shape,
            color_mode,
            opacity: opacity.clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    fn effective_palette(&self) -> Vec<[f32; 3]> {
        if let Some(c) = self.color {
            vec![c]
        } else if self.colors.is_empty() {
            DEFAULT_COLORS.to_vec()
        } else {
            self.colors.clone()
        }
    }

    fn palette_key(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix_u32 = |h: &mut u64, v: u32| {
            *h ^= v as u64;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix_u32(&mut h, self.light_mode as u32);
        for c in self.effective_palette() {
            mix_u32(&mut h, (c[0].clamp(0.0, 1.0) * 65535.0) as u32);
            mix_u32(&mut h, (c[1].clamp(0.0, 1.0) * 65535.0) as u32);
            mix_u32(&mut h, (c[2].clamp(0.0, 1.0) * 65535.0) as u32);
        }
        h
    }
}

#[derive(Debug, Clone)]
struct ParticleField {
    total: usize,
    width: f32,
    height: f32,
    home_x: Vec<f32>,
    home_y: Vec<f32>,
    band: Vec<f32>,
    phase: Vec<f32>,
    agility: Vec<f32>,
    delay: Vec<f32>,
    orbit: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    depth: Vec<f32>,
    color_seed: Vec<f32>,
    size_seed: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct AntigravityEffect {
    field: Option<ParticleField>,
    palette_key: u64,
    palette_stops: usize,
    palette_conic: Vec<[u8; 3]>,
    palette_linear: Vec<[u8; 3]>,
    last_tick: Option<Instant>,
    time: f32,
    hue: f32,
    charge: f32,
    intro_clock: f32,
    cursor_x: f32,
    cursor_y: f32,
    cursor_vx: f32,
    cursor_vy: f32,
    cursor_tx: f32,
    cursor_ty: f32,
    cursor_ready: bool,
    pointer_x: f32,
    pointer_y: f32,
    pointer_inside: bool,
    pointer_down: bool,
    pointer_moved: Option<Instant>,
}

impl Default for AntigravityEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl AntigravityEffect {
    pub fn new() -> Self {
        Self {
            field: None,
            palette_key: 0,
            palette_stops: 0,
            palette_conic: Vec::new(),
            palette_linear: Vec::new(),
            last_tick: None,
            time: 0.0,
            hue: 0.0,
            charge: 0.0,
            intro_clock: 0.0,
            cursor_x: 0.0,
            cursor_y: 0.0,
            cursor_vx: 0.0,
            cursor_vy: 0.0,
            cursor_tx: 0.0,
            cursor_ty: 0.0,
            cursor_ready: false,
            pointer_x: 0.0,
            pointer_y: 0.0,
            pointer_inside: false,
            pointer_down: false,
            pointer_moved: None,
        }
    }

    fn ensure_palette(&mut self, cfg: &AntigravityConfig) {
        let key = cfg.palette_key();
        if key == self.palette_key && !self.palette_conic.is_empty() {
            return;
        }
        let palette = cfg.effective_palette();
        self.palette_stops = palette.len();
        let (conic, linear) = build_palette(&palette, cfg.light_mode);
        self.palette_conic = conic;
        self.palette_linear = linear;
        self.palette_key = key;
    }

    fn ensure_field(&mut self, total: usize, width: f32, height: f32, intro: bool) {
        let rebuild = match self.field {
            None => true,
            Some(ref f) => {
                f.total != total || (f.width - width).abs() > 0.5 || (f.height - height).abs() > 0.5
            }
        };
        if !rebuild {
            return;
        }
        if !self.cursor_ready {
            self.cursor_x = width * 0.5;
            self.cursor_tx = width * 0.5;
            self.cursor_y = height * 0.5;
            self.cursor_ty = height * 0.5;
            self.cursor_ready = true;
        }
        if !intro {
            self.intro_clock = f32::INFINITY;
        }
        self.field = Some(build_field(
            total,
            width,
            height,
            self.field.as_ref(),
            self.intro_clock == 0.0,
        ));
    }

    fn handle_pointer(&mut self, ui: &egui::Ui, rect: Rect, cfg: &AntigravityConfig, now: Instant) {
        if !cfg.interactive {
            self.pointer_inside = false;
            self.pointer_down = false;
            return;
        }

        let (hover_pos, primary_down, primary_pressed) = ui.ctx().input(|i| {
            (
                i.pointer.hover_pos().or_else(|| i.pointer.interact_pos()),
                i.pointer.primary_down(),
                i.pointer.primary_pressed(),
            )
        });

        let inside = hover_pos.is_some_and(|p| rect.contains(p));
        self.pointer_inside = inside;
        if let Some(pos) = hover_pos.filter(|p| rect.contains(*p)) {
            let nx = pos.x - rect.min.x;
            let ny = pos.y - rect.min.y;
            if (nx - self.pointer_x).hypot(ny - self.pointer_y) > 0.5
                || self.pointer_moved.is_none()
            {
                self.pointer_moved = Some(now);
            }
            self.pointer_x = nx;
            self.pointer_y = ny;
        }

        if cfg.click_burst {
            if inside && primary_pressed {
                self.pointer_down = true;
                self.pointer_moved = Some(now);
            }
            if self.pointer_down && !primary_down {
                self.burst(rect.height().max(96.0), cfg, 0.45 + self.charge);
                self.pointer_down = false;
            }
        } else {
            self.pointer_down = false;
        }
    }

    fn burst(&mut self, eff_height: f32, cfg: &AntigravityConfig, strength: f32) {
        let Some(ref mut field) = self.field else {
            return;
        };
        let unit = eff_height / WORLD_HEIGHT;
        let reach =
            (cfg.magnet_radius.max(0.0).max(cfg.ring_radius.max(0.0)) * unit * 1.8).max(1.0);
        for i in 0..field.total {
            let dx = field.x[i] - self.cursor_x;
            let dy = field.y[i] - self.cursor_y;
            let dist = dx.hypot(dy) + 1e-3;
            let kick = unit * 110.0 * strength * (-(dist / reach).powi(2)).exp() * field.agility[i];
            field.vx[i] += (dx / dist) * kick;
            field.vy[i] += (dy / dist) * kick;
        }
    }

    fn simulate(&mut self, width: f32, eff_height: f32, cfg: &AntigravityConfig, dt: f32) {
        let Some(ref mut field) = self.field else {
            return;
        };
        let unit = eff_height / WORLD_HEIGHT;
        let ring_px = cfg.ring_radius.max(0.0) * unit * (1.0 - 0.38 * self.charge);
        let magnet_px = (cfg.magnet_radius.max(0.0) * unit).max(1.0);
        let spread = (5.0 / (cfg.field_strength.max(0.0) + 0.1)) * unit;
        let wave_amp = cfg.wave_amplitude.max(0.0);
        let wave_px = wave_amp * unit * 0.5;
        let follow = cfg.lerp_speed.clamp(0.001, 1.0);
        let omega_base = 2.2 + follow * 80.0;
        let spin_rate = cfg.rotation_speed + self.charge * 3.0;
        let depth_factor = cfg.depth_factor.max(0.0);
        let wave_count = cfg.wave_count.max(0) as f32;
        let center_x = width * 0.5;
        let center_y = field.height * 0.5;
        let edge = magnet_px * 0.18;

        for i in 0..field.total {
            let parallax = 1.0 - field.depth[i] * 0.12 * depth_factor;
            let cx = center_x + (self.cursor_x - center_x) * parallax;
            let cy = center_y + (self.cursor_y - center_y) * parallax;
            let hx = field.home_x[i];
            let hy =
                field.home_y[i] + (self.time * 0.7 + field.phase[i]).sin() * unit * 0.12 * wave_amp;
            let dx = hx - cx;
            let dy = hy - cy;
            let dist = dx.hypot(dy);
            let capture = 1.0 - ((dist - (magnet_px - edge)) / (edge * 2.0)).clamp(0.0, 1.0);
            let ease = capture * capture * (3.0 - 2.0 * capture);
            let mut turn = field.orbit[i] + spin_rate * ease * dt;
            turn -= turn.sin().atan2(turn.cos()) * (1.0 - ease) * (dt * 2.5).min(1.0);
            field.orbit[i] = turn;

            let (tx, ty) = if ease > 0.0 || turn.abs() > 1e-4 {
                let angle = dy.atan2(dx) + turn;
                let wave = wave_px
                    * (0.6 * (angle * wave_count - self.time * cfg.wave_speed * 2.0).sin()
                        + 0.4 * (field.phase[i] + self.time * cfg.wave_speed * 1.3).sin());
                let radius = dist + (ring_px + wave + field.band[i] * spread - dist) * ease;
                (cx + angle.cos() * radius, cy + angle.sin() * radius)
            } else {
                (hx, hy)
            };

            let omega = if self.intro_clock < field.delay[i] * 0.9 {
                0.0
            } else {
                omega_base * field.agility[i]
            };
            let damping = 1.64 * omega;
            let stiffness = omega * omega;
            let steps = ((omega * dt * 2.0).ceil() as usize).clamp(1, 4);
            let h = dt / steps as f32;
            for _ in 0..steps {
                field.vx[i] += ((tx - field.x[i]) * stiffness - field.vx[i] * damping) * h;
                field.vy[i] += ((ty - field.y[i]) * stiffness - field.vy[i] * damping) * h;
                field.x[i] += field.vx[i] * h;
                field.y[i] += field.vy[i] * h;
            }
        }
    }

    /// Advances simulation and builds an `egui::Shape::mesh` clipped to `rect`.
    pub fn build_shape(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        cfg: &AntigravityConfig,
    ) -> Option<egui::Shape> {
        let width = rect.width();
        let height = rect.height();
        if width <= 2.0 || height <= 2.0 || cfg.opacity <= 0.001 {
            return None;
        }

        let count = cfg.count.clamp(1, 20000);
        let eff_height = height.max(96.0);
        let now = Instant::now();
        let dt = self
            .last_tick
            .map(|prev| {
                now.duration_since(prev)
                    .as_secs_f32()
                    .clamp(0.0, 1.0 / 30.0)
            })
            .unwrap_or(1.0 / 60.0);
        self.last_tick = Some(now);

        self.ensure_palette(cfg);
        self.ensure_field(count, width, height, cfg.intro);
        self.handle_pointer(ui, rect, cfg, now);

        self.time += dt;
        self.hue += dt * cfg.color_speed;
        if self.intro_clock < 3.0 {
            self.intro_clock += dt;
        }
        self.charge = if self.pointer_down {
            (self.charge + dt / 0.9).min(1.0)
        } else {
            (self.charge - dt * 4.0).max(0.0)
        };

        let idle = !self.pointer_inside
            || self
                .pointer_moved
                .is_none_or(|t| now.duration_since(t).as_secs_f32() > 2.0);
        if cfg.auto_animate && (idle || !cfg.interactive) {
            self.cursor_tx = width * 0.5 + (self.time * 0.5).sin() * (width * 0.25);
            self.cursor_ty = height * 0.5 + self.time.cos() * (height * 0.25);
        } else if cfg.interactive && self.pointer_inside {
            self.cursor_tx = self.pointer_x;
            self.cursor_ty = self.pointer_y;
        }
        self.cursor_vx += ((self.cursor_tx - self.cursor_x) * 49.0 - self.cursor_vx * 14.0) * dt;
        self.cursor_vy += ((self.cursor_ty - self.cursor_y) * 49.0 - self.cursor_vy * 14.0) * dt;
        self.cursor_x += self.cursor_vx * dt;
        self.cursor_y += self.cursor_vy * dt;

        self.simulate(width, eff_height, cfg, dt);

        let field = self.field.as_ref()?;
        let unit = eff_height / WORLD_HEIGHT;
        let ring_px = cfg.ring_radius.max(0.0) * unit * (1.0 - 0.38 * self.charge);
        let band_px = (unit * 6.0).max(1.0);
        let base_particle = cfg.particle_size.max(0.0) * unit * 0.6;
        let ambient = cfg.ambient.clamp(0.0, 1.0);
        let variance = cfg.particle_variance.max(0.0);
        let depth_factor = cfg.depth_factor.max(0.0);
        let streak_scale = (unit * 30.0).max(1e-3);
        let reveal = if self.intro_clock < 3.0 {
            (self.intro_clock / 0.6).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let opacity = cfg.opacity.clamp(0.0, 1.0);
        let stops = self.palette_stops.max(1) as f32;

        let mut mesh = egui::Mesh::default();
        mesh.vertices.reserve(field.total * 8);
        mesh.indices.reserve(field.total * 18);

        for i in 0..field.total {
            let px = field.x[i];
            let py = field.y[i];
            let rx = px - self.cursor_x;
            let ry = py - self.cursor_y;
            let dist = rx.hypot(ry);
            let (rad_x, rad_y) = if dist > 1e-3 {
                (rx / dist, ry / dist)
            } else {
                (1.0, 0.0)
            };

            let vx = field.vx[i];
            let vy = field.vy[i];
            let speed = vx.hypot(vy);
            let streak = (speed / streak_scale).clamp(0.0, 2.5);
            let (dir_x, dir_y) = if speed > 1e-3 {
                let sign = if vx * rad_x + vy * rad_y + 1e-4 >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let hx = (vx / speed) * sign;
                let hy = (vy / speed) * sign;
                let blend = smoothstep(0.0, 1.0, streak);
                let mx = rad_x + (hx - rad_x) * blend;
                let my = rad_y + (hy - rad_y) * blend;
                let ml = mx.hypot(my).max(1e-5);
                (mx / ml, my / ml)
            } else {
                (rad_x, rad_y)
            };

            let ring = (-((dist - ring_px) / band_px).powi(2)).exp();
            let z = field.depth[i];
            let depth = 1.0 + z * 0.32 * depth_factor;
            let pulse =
                1.0 + (self.time * cfg.pulse_speed + field.phase[i]).sin() * 0.22 * variance;
            let grow = ambient + (1.0 - ambient) * ring;
            let size = base_particle
                * depth
                * pulse
                * (0.85 + 0.3 * field.size_seed[i])
                * (1.0 + self.charge * 0.25 * ring);
            let soft = 1.0 + (-z).max(0.0) * 1.6 * depth_factor;
            let fog = 1.0 - (-z).max(0.0) * 0.35 * depth_factor;
            let alpha = (ambient + (1.0 - ambient) * ring) * fog * reveal * opacity;
            if alpha < 0.002 {
                continue;
            }

            let max_extent = size * 2.0 + soft * 1.5;
            if px + max_extent < 0.0
                || px - max_extent > width
                || py + max_extent < 0.0
                || py - max_extent > height
            {
                continue;
            }

            let color_seed = field.color_seed[i];
            let rgb = match cfg.color_mode {
                ColorMode::Conic => {
                    let u = (rad_y.atan2(rad_x) / TAU + self.hue + (color_seed - 0.5) * 0.06)
                        .rem_euclid(1.0);
                    sample_lut(&self.palette_conic, u, true)
                }
                ColorMode::Radial => {
                    let denom = (ring_px * 2.4).max(1e-3);
                    let u = ((dist / denom).clamp(0.0, 1.0) + (color_seed - 0.5) * 0.06)
                        .clamp(0.0, 1.0);
                    sample_lut(&self.palette_linear, u, false)
                }
                ColorMode::Random => {
                    let u = if stops > 1.0 {
                        ((color_seed * stops).floor() / (stops - 1.0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    sample_lut(&self.palette_linear, u, false)
                }
            };

            let cx = rect.min.x + px;
            let cy = rect.min.y + py;
            match cfg.particle_shape {
                ParticleShape::Capsule => {
                    let w = size * 0.17 * (0.55 + 0.45 * ring);
                    let bx = w.max(size * 0.5 * grow) * (1.0 + streak * 1.2);
                    let by = w;
                    emit_capsule(
                        &mut mesh, rect, cx, cy, dir_x, dir_y, bx, by, soft, rgb, alpha,
                    );
                }
                ParticleShape::Sphere => {
                    let r = size * 0.22 * (0.45 + 0.55 * grow);
                    emit_circle(&mut mesh, rect, cx, cy, r, soft, rgb, alpha);
                }
                ParticleShape::Box => {
                    let r = size * 0.26 * (0.45 + 0.55 * grow);
                    emit_box(&mut mesh, rect, cx, cy, dir_x, dir_y, r, soft, rgb, alpha);
                }
                ParticleShape::Tetrahedron => {
                    let r = size * 0.26 * (0.45 + 0.55 * grow) * 1.15;
                    emit_triangle(&mut mesh, rect, cx, cy, dir_x, dir_y, r, soft, rgb, alpha);
                }
            }
        }

        ui.ctx().request_repaint_after(Duration::from_millis(16));
        Some(egui::Shape::mesh(mesh))
    }

    /// Draws `<Antigravity />` directly inside `rect`.
    pub fn draw(
        &mut self,
        ui: &egui::Ui,
        painter: &egui::Painter,
        rect: Rect,
        cfg: &AntigravityConfig,
        background: Option<(Color32, f32)>,
    ) {
        if rect.width() <= 2.0 || rect.height() <= 2.0 {
            return;
        }
        if let Some((bg, corner_radius)) = background {
            painter.rect_filled(rect, corner_radius, bg);
        }
        if let Some(shape) = self.build_shape(ui, rect, cfg) {
            painter.with_clip_rect(rect).add(shape);
        }
    }
}

#[inline]
fn clamp_to_rect(p: Pos2, rect: Rect) -> Pos2 {
    Pos2::new(
        p.x.clamp(rect.min.x, rect.max.x),
        p.y.clamp(rect.min.y, rect.max.y),
    )
}

#[inline]
fn push_vert(mesh: &mut egui::Mesh, rect: Rect, x: f32, y: f32, color: Color32) -> u32 {
    let idx = mesh.vertices.len() as u32;
    mesh.vertices.push(egui::epaint::Vertex {
        pos: clamp_to_rect(Pos2::new(x, y), rect),
        uv: egui::epaint::WHITE_UV,
        color,
    });
    idx
}

#[inline]
fn rgba(rgb: [u8; 3], alpha: f32) -> Color32 {
    Color32::from_rgba_unmultiplied(
        rgb[0],
        rgb[1],
        rgb[2],
        (alpha * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_capsule(
    mesh: &mut egui::Mesh,
    rect: Rect,
    cx: f32,
    cy: f32,
    dx: f32,
    dy: f32,
    bx: f32,
    by: f32,
    soft: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let px = -dy;
    let py = dx;
    let seg = (bx - by).max(0.0);
    let r_in = (by - 0.45 * soft).max(0.0);
    let r_out = by + 0.55 * soft;
    let core_alpha = alpha * (0.5 + by / soft.max(0.1)).clamp(0.0, 1.0);
    let core_col = rgba(rgb, core_alpha);
    let edge_col = rgba(rgb, 0.0);

    if r_in <= 0.15 {
        let c0 = push_vert(mesh, rect, cx - dx * seg, cy - dy * seg, core_col);
        let c1 = push_vert(mesh, rect, cx + dx * seg, cy + dy * seg, core_col);
        let o0 = push_vert(
            mesh,
            rect,
            cx - dx * (seg + r_out),
            cy - dy * (seg + r_out),
            edge_col,
        );
        let o1 = push_vert(
            mesh,
            rect,
            cx - dx * seg - px * r_out,
            cy - dy * seg - py * r_out,
            edge_col,
        );
        let o2 = push_vert(
            mesh,
            rect,
            cx + dx * seg - px * r_out,
            cy + dy * seg - py * r_out,
            edge_col,
        );
        let o3 = push_vert(
            mesh,
            rect,
            cx + dx * (seg + r_out),
            cy + dy * (seg + r_out),
            edge_col,
        );
        let o4 = push_vert(
            mesh,
            rect,
            cx + dx * seg + px * r_out,
            cy + dy * seg + py * r_out,
            edge_col,
        );
        let o5 = push_vert(
            mesh,
            rect,
            cx - dx * seg + px * r_out,
            cy - dy * seg + py * r_out,
            edge_col,
        );
        mesh.indices.extend_from_slice(&[
            c0, o0, o1, c0, o1, o2, c0, o2, c1, c1, o2, o3, c1, o3, o4, c1, o4, o5, c0, c1, o5, c0,
            o5, o0,
        ]);
    } else {
        let mut inner = [0u32; 6];
        let mut outer = [0u32; 6];
        let pts = [
            (-seg - 1.0, 0.0),
            (-seg, -1.0),
            (seg, -1.0),
            (seg + 1.0, 0.0),
            (seg, 1.0),
            (-seg, 1.0),
        ];
        for (k, &(lx_base, ly_s)) in pts.iter().enumerate() {
            let tip = if k == 0 {
                -r_in
            } else if k == 3 {
                r_in
            } else {
                0.0
            };
            let lx = if k == 0 || k == 3 {
                if k == 0 {
                    -seg - r_in
                } else {
                    seg + r_in
                }
            } else {
                lx_base
            };
            let ly = ly_s * r_in;
            inner[k] = push_vert(
                mesh,
                rect,
                cx + dx * lx + px * ly,
                cy + dy * lx + py * ly,
                core_col,
            );

            let ox = if k == 0 {
                -seg - r_out
            } else if k == 3 {
                seg + r_out
            } else {
                let _ = tip;
                lx_base
            };
            let oy = ly_s * r_out;
            outer[k] = push_vert(
                mesh,
                rect,
                cx + dx * ox + px * oy,
                cy + dy * ox + py * oy,
                edge_col,
            );
        }
        mesh.indices.extend_from_slice(&[
            inner[0], inner[1], inner[2], inner[0], inner[2], inner[3], inner[0], inner[3],
            inner[4], inner[0], inner[4], inner[5],
        ]);
        for k in 0..6 {
            let n = (k + 1) % 6;
            mesh.indices
                .extend_from_slice(&[inner[k], outer[k], outer[n], inner[k], outer[n], inner[n]]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_circle(
    mesh: &mut egui::Mesh,
    rect: Rect,
    cx: f32,
    cy: f32,
    r: f32,
    soft: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let r_in = (r - 0.45 * soft).max(0.0);
    let r_out = r + 0.55 * soft;
    let core_alpha = alpha * (0.5 + r / soft.max(0.1)).clamp(0.0, 1.0);
    let core_col = rgba(rgb, core_alpha);
    let edge_col = rgba(rgb, 0.0);
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.70710677, 0.70710677),
        (0.0, 1.0),
        (-0.70710677, 0.70710677),
        (-1.0, 0.0),
        (-0.70710677, -0.70710677),
        (0.0, -1.0),
        (0.70710677, -0.70710677),
    ];

    if r_in <= 0.15 {
        let c = push_vert(mesh, rect, cx, cy, core_col);
        let mut outer = [0u32; 8];
        for (k, &(ox, oy)) in DIRS.iter().enumerate() {
            outer[k] = push_vert(mesh, rect, cx + ox * r_out, cy + oy * r_out, edge_col);
        }
        for k in 0..8 {
            let n = (k + 1) % 8;
            mesh.indices.extend_from_slice(&[c, outer[k], outer[n]]);
        }
    } else {
        let mut inner = [0u32; 8];
        let mut outer = [0u32; 8];
        for (k, &(ox, oy)) in DIRS.iter().enumerate() {
            inner[k] = push_vert(mesh, rect, cx + ox * r_in, cy + oy * r_in, core_col);
            outer[k] = push_vert(mesh, rect, cx + ox * r_out, cy + oy * r_out, edge_col);
        }
        for k in 1..7 {
            mesh.indices
                .extend_from_slice(&[inner[0], inner[k], inner[k + 1]]);
        }
        for k in 0..8 {
            let n = (k + 1) % 8;
            mesh.indices
                .extend_from_slice(&[inner[k], outer[k], outer[n], inner[k], outer[n], inner[n]]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_box(
    mesh: &mut egui::Mesh,
    rect: Rect,
    cx: f32,
    cy: f32,
    dx: f32,
    dy: f32,
    r: f32,
    soft: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let px = -dy;
    let py = dx;
    let r_in = (r - 0.45 * soft).max(0.0);
    let r_out = r + 0.55 * soft;
    let core_alpha = alpha * (0.5 + r / soft.max(0.1)).clamp(0.0, 1.0);
    let core_col = rgba(rgb, core_alpha);
    let edge_col = rgba(rgb, 0.0);
    const SIGNS: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];

    if r_in <= 0.15 {
        let c = push_vert(mesh, rect, cx, cy, core_col);
        let mut outer = [0u32; 4];
        for (k, &(sx, sy)) in SIGNS.iter().enumerate() {
            outer[k] = push_vert(
                mesh,
                rect,
                cx + (dx * sx + px * sy) * r_out,
                cy + (dy * sx + py * sy) * r_out,
                edge_col,
            );
        }
        for k in 0..4 {
            let n = (k + 1) % 4;
            mesh.indices.extend_from_slice(&[c, outer[k], outer[n]]);
        }
    } else {
        let mut inner = [0u32; 4];
        let mut outer = [0u32; 4];
        for (k, &(sx, sy)) in SIGNS.iter().enumerate() {
            inner[k] = push_vert(
                mesh,
                rect,
                cx + (dx * sx + px * sy) * r_in,
                cy + (dy * sx + py * sy) * r_in,
                core_col,
            );
            outer[k] = push_vert(
                mesh,
                rect,
                cx + (dx * sx + px * sy) * r_out,
                cy + (dy * sx + py * sy) * r_out,
                edge_col,
            );
        }
        mesh.indices
            .extend_from_slice(&[inner[0], inner[1], inner[2], inner[0], inner[2], inner[3]]);
        for k in 0..4 {
            let n = (k + 1) % 4;
            mesh.indices
                .extend_from_slice(&[inner[k], outer[k], outer[n], inner[k], outer[n], inner[n]]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_triangle(
    mesh: &mut egui::Mesh,
    rect: Rect,
    cx: f32,
    cy: f32,
    dx: f32,
    dy: f32,
    r: f32,
    soft: f32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let px = -dy;
    let py = dx;
    let r_in = (r * 0.55 - 0.45 * soft).max(0.0);
    let r_out = r * 0.55 + 0.55 * soft;
    let core_alpha = alpha * (0.5 + (r * 0.55) / soft.max(0.1)).clamp(0.0, 1.0);
    let core_col = rgba(rgb, core_alpha);
    let edge_col = rgba(rgb, 0.0);
    const VERTS: [(f32, f32); 3] = [(1.0, 0.0), (-0.5, 0.8660254), (-0.5, -0.8660254)];

    if r_in <= 0.15 {
        let c = push_vert(mesh, rect, cx, cy, core_col);
        let mut outer = [0u32; 3];
        for (k, &(vx, vy)) in VERTS.iter().enumerate() {
            outer[k] = push_vert(
                mesh,
                rect,
                cx + (dx * vx + px * vy) * r_out,
                cy + (dy * vx + py * vy) * r_out,
                edge_col,
            );
        }
        for k in 0..3 {
            let n = (k + 1) % 3;
            mesh.indices.extend_from_slice(&[c, outer[k], outer[n]]);
        }
    } else {
        let mut inner = [0u32; 3];
        let mut outer = [0u32; 3];
        for (k, &(vx, vy)) in VERTS.iter().enumerate() {
            inner[k] = push_vert(
                mesh,
                rect,
                cx + (dx * vx + px * vy) * r_in,
                cy + (dy * vx + py * vy) * r_in,
                core_col,
            );
            outer[k] = push_vert(
                mesh,
                rect,
                cx + (dx * vx + px * vy) * r_out,
                cy + (dy * vx + py * vy) * r_out,
                edge_col,
            );
        }
        mesh.indices
            .extend_from_slice(&[inner[0], inner[1], inner[2]]);
        for k in 0..3 {
            let n = (k + 1) % 3;
            mesh.indices
                .extend_from_slice(&[inner[k], outer[k], outer[n], inner[k], outer[n], inner[n]]);
        }
    }
}

fn build_field(
    total: usize,
    width: f32,
    height: f32,
    previous: Option<&ParticleField>,
    intro_active: bool,
) -> ParticleField {
    let mut rng = Mulberry32::new(1337);
    let margin = 0.06_f32;
    let span_x = width * (1.0 + margin * 2.0);
    let span_y = height * (1.0 + margin * 2.0);
    let cols = ((total as f32 * span_x / span_y).sqrt().ceil() as usize).max(1);
    let rows = ((total as f32 / cols as f32).ceil() as usize).max(1);
    let mut cells: Vec<usize> = (0..(cols * rows)).collect();
    for idx in (1..cells.len()).rev() {
        let swap = (rng.next_f32() * (idx + 1) as f32).floor() as usize;
        cells.swap(idx, swap.min(idx));
    }

    let mut depths: Vec<f32> = (0..total).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    depths.sort_by(f32::total_cmp);

    let mut next = ParticleField {
        total,
        width,
        height,
        home_x: vec![0.0; total],
        home_y: vec![0.0; total],
        band: vec![0.0; total],
        phase: vec![0.0; total],
        agility: vec![0.0; total],
        delay: vec![0.0; total],
        orbit: vec![0.0; total],
        x: vec![0.0; total],
        y: vec![0.0; total],
        vx: vec![0.0; total],
        vy: vec![0.0; total],
        depth: depths,
        color_seed: vec![0.0; total],
        size_seed: vec![0.0; total],
    };

    for (i, &cell) in cells.iter().enumerate().take(total) {
        let hx = -width * margin
            + (((cell % cols) as f32 + 0.5 + (rng.next_f32() - 0.5) * 0.85) / cols as f32) * span_x;
        let hy = -height * margin
            + (((cell / cols) as f32 + 0.5 + (rng.next_f32() - 0.5) * 0.85) / rows as f32) * span_y;
        next.home_x[i] = hx;
        next.home_y[i] = hy;
        next.band[i] = rng.next_f32() * 2.0 - 1.0;
        next.phase[i] = rng.next_f32() * TAU;
        next.agility[i] = 0.75 + rng.next_f32() * 0.5;
        next.delay[i] = rng.next_f32();
        if let Some(prev) = previous.filter(|p| i < p.total) {
            next.x[i] = (prev.x[i] / prev.width.max(1.0)) * width;
            next.y[i] = (prev.y[i] / prev.height.max(1.0)) * height;
            next.vx[i] = prev.vx[i];
            next.vy[i] = prev.vy[i];
            next.orbit[i] = prev.orbit[i];
        } else {
            next.x[i] = hx;
            next.y[i] = if intro_active {
                hy + height * (0.45 + next.delay[i] * 0.4)
            } else {
                hy
            };
        }
        next.color_seed[i] = rng.next_f32();
        next.size_seed[i] = rng.next_f32();
    }
    next
}

struct Mulberry32 {
    seed: u32,
}

impl Mulberry32 {
    fn new(seed: u32) -> Self {
        Self { seed }
    }

    fn next_f32(&mut self) -> f32 {
        self.seed = self.seed.wrapping_add(0x6d2b79f5);
        let mut t = (self.seed ^ (self.seed >> 15)).wrapping_mul(self.seed | 1);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61)) ^ t;
        ((t ^ (t >> 14)) as f64 / 4294967296.0) as f32
    }
}

#[inline]
fn to_linear(channel: f32) -> f32 {
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn to_srgb(channel: f32) -> f32 {
    if channel <= 0.0031308 {
        channel * 12.92
    } else {
        1.055 * channel.max(0.0).powf(1.0 / 2.4) - 0.055
    }
}

fn to_oklab(color: [f32; 3]) -> [f32; 3] {
    let r = to_linear(color[0]);
    let g = to_linear(color[1]);
    let b = to_linear(color[2]);
    let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

fn from_oklab([l_in, a, b]: [f32; 3]) -> [f32; 3] {
    let l = (l_in + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m = (l_in - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let s = (l_in - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    [
        to_srgb(4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s).clamp(0.0, 1.0),
        to_srgb(-1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s).clamp(0.0, 1.0),
        to_srgb(-0.0041960863 * l - 0.703_418_6 * m + 1.707_614_7 * s).clamp(0.0, 1.0),
    ]
}

fn build_palette(colors: &[[f32; 3]], light: bool) -> (Vec<[u8; 3]>, Vec<[u8; 3]>) {
    let mut stops = Vec::with_capacity(colors.len());
    for &c in colors {
        let lab = to_oklab(c);
        let hue = lab[2].atan2(lab[1]).to_degrees();
        let warmth = (1.0 - (hue - 85.0).abs() / 40.0).clamp(0.0, 1.0);
        let ceiling = 0.62 + 0.14 * warmth * warmth * (3.0 - 2.0 * warmth);
        if light && lab[0] > ceiling {
            let boost = 1.0 + (lab[0] - ceiling) * 1.6;
            stops.push([ceiling, lab[1] * boost, lab[2] * boost]);
        } else {
            stops.push(lab);
        }
    }
    if stops.is_empty() {
        stops.push(to_oklab(if light {
            [0.1, 0.1, 0.12]
        } else {
            [1.0, 1.0, 1.0]
        }));
    }

    let mut conic_row = stops.clone();
    conic_row.push(stops[0]);
    let linear_row = if stops.len() > 1 {
        stops.clone()
    } else {
        vec![stops[0], stops[0]]
    };

    let sample_row = |row: &[[f32; 3]], wrap: bool| -> Vec<[u8; 3]> {
        let denom = if wrap {
            PALETTE_SIZE as f32
        } else {
            (PALETTE_SIZE - 1) as f32
        };
        (0..PALETTE_SIZE)
            .map(|x| {
                let t = (x as f32 / denom) * (row.len() - 1) as f32;
                let from = (t.floor() as usize).min(row.len() - 2);
                let k = t - from as f32;
                let eased = k * k * (3.0 - 2.0 * k);
                let start = row[from];
                let end = row[from + 1];
                let chroma =
                    start[1].hypot(start[2]) * (1.0 - eased) + end[1].hypot(end[2]) * eased;
                let a = start[1] + (end[1] - start[1]) * eased;
                let b = start[2] + (end[2] - start[2]) * eased;
                let len = a.hypot(b);
                let scale = if len > 1e-4 { chroma / len } else { 0.0 };
                let srgb =
                    from_oklab([start[0] + (end[0] - start[0]) * eased, a * scale, b * scale]);
                [
                    (srgb[0] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (srgb[1] * 255.0).round().clamp(0.0, 255.0) as u8,
                    (srgb[2] * 255.0).round().clamp(0.0, 255.0) as u8,
                ]
            })
            .collect()
    };

    (sample_row(&conic_row, true), sample_row(&linear_row, false))
}

#[inline]
fn sample_lut(lut: &[[u8; 3]], u: f32, wrap: bool) -> [u8; 3] {
    if lut.is_empty() {
        return [255, 255, 255];
    }
    let pos = if wrap {
        u.rem_euclid(1.0) * PALETTE_SIZE as f32
    } else {
        u.clamp(0.0, 1.0) * (PALETTE_SIZE - 1) as f32
    };
    let i0 = (pos.floor() as usize).min(PALETTE_SIZE - 1);
    let i1 = if wrap {
        (i0 + 1) % PALETTE_SIZE
    } else {
        (i0 + 1).min(PALETTE_SIZE - 1)
    };
    let f = pos - pos.floor();
    let c0 = lut[i0];
    let c1 = lut[i1];
    [
        (c0[0] as f32 + (c1[0] as f32 - c0[0] as f32) * f).round() as u8,
        (c0[1] as f32 + (c1[1] as f32 - c0[1] as f32) * f).round() as u8,
        (c0[2] as f32 + (c1[2] as f32 - c0[2] as f32) * f).round() as u8,
    ]
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eframe::egui::Vec2;

    #[test]
    fn antigravity_renders_all_shapes_and_color_modes_within_bounds() {
        for shape in ParticleShape::ALL {
            for mode in ColorMode::ALL {
                let ctx = egui::Context::default();
                let mut effect = AntigravityEffect::new();
                let cfg = AntigravityConfig {
                    count: 180,
                    particle_shape: shape,
                    color_mode: mode,
                    ..Default::default()
                };
                let raw = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(360.0, 260.0))),
                    ..Default::default()
                };
                let mut drawn_rect = Rect::NOTHING;
                let mut last_output = None;
                for step in 0..3 {
                    let mut input = raw.clone();
                    let pos = Pos2::new(100.0 + step as f32 * 35.0, 120.0);
                    input.events.push(egui::Event::PointerMoved(pos));
                    if step == 1 {
                        input.events.push(egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed: true,
                            modifiers: egui::Modifiers::NONE,
                        });
                    } else if step == 2 {
                        input.events.push(egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed: false,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                    last_output = Some(ctx.run(input, |ctx| {
                        egui::CentralPanel::default().show(ctx, |ui| {
                            let (rect, _) = ui
                                .allocate_exact_size(Vec2::new(300.0, 220.0), egui::Sense::hover());
                            effect.draw(
                                ui,
                                ui.painter(),
                                rect,
                                &cfg,
                                Some((Color32::from_rgb(8, 15, 30), 8.0)),
                            );
                            drawn_rect = rect;
                        });
                    }));
                }
                assert!(drawn_rect.is_finite());
                assert!(drawn_rect.max.x <= 360.5 && drawn_rect.max.y <= 260.5);
                assert!(effect.field.as_ref().is_some_and(|f| f.total == 180));
                let shapes = last_output.unwrap().shapes;
                assert!(
                    !shapes.is_empty(),
                    "No shapes emitted for {shape:?} / {mode:?}"
                );
                for clipped in &shapes {
                    if let egui::Shape::Mesh(m) = &clipped.shape {
                        for v in &m.vertices {
                            assert!(
                                v.pos.x >= drawn_rect.min.x - 0.5
                                    && v.pos.x <= drawn_rect.max.x + 0.5
                                    && v.pos.y >= drawn_rect.min.y - 0.5
                                    && v.pos.y <= drawn_rect.max.y + 0.5,
                                "Vertex escaped rect: {:?} vs {:?}",
                                v.pos,
                                drawn_rect
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn oklab_light_mode_deepens_pale_stops() {
        let pale = [[0.95, 0.92, 0.98]];
        let (dark_lut, _) = build_palette(&pale, false);
        let (light_lut, _) = build_palette(&pale, true);
        let luma = |c: [u8; 3]| 0.2126 * c[0] as f32 + 0.7152 * c[1] as f32 + 0.0722 * c[2] as f32;
        assert!(luma(light_lut[0]) < luma(dark_lut[0]));
    }
}
