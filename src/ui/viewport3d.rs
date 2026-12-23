//! Blender-style 3D viewport rendering a shaded AI human figurine from 152-bone `PoseFrame`s.

use eframe::egui;
use glam::Vec3;

use crate::skeleton::{bone, MixamoRig, PoseFrame, BONE_COUNT};
use crate::ui::mannequin::MannequinMesh;
use crate::ui::StudioPalette;

pub struct ViewportCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: egui::Vec2,
    pub show_bones: bool,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        Self {
            yaw: 0.42,
            pitch: 0.16,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            show_bones: false,
        }
    }
}

struct DrawPart {
    depth: f32,
    a: egui::Pos2,
    b: egui::Pos2,
    radius: f32,
    color: egui::Color32,
    is_head: bool,
    head_fwd: egui::Pos2,
}

pub fn draw_3d_viewport(
    ui: &mut egui::Ui,
    cam: &mut ViewportCamera,
    rig: &MixamoRig,
    mannequin: Option<&MannequinMesh>,
    poses: &[(u64, PoseFrame)],
    size: egui::Vec2,
    pal: &StudioPalette,
) {
    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::drag());
    if resp.dragged_by(egui::PointerButton::Primary) {
        let d = resp.drag_delta();
        cam.yaw += d.x * 0.01;
        cam.pitch = (cam.pitch + d.y * 0.008).clamp(-1.2, 1.2);
    } else if resp.dragged_by(egui::PointerButton::Middle)
        || resp.dragged_by(egui::PointerButton::Secondary)
    {
        cam.pan += resp.drag_delta();
    }
    if resp.hovered() {
        let scroll = ui.input(|i| i.raw_scroll_delta.y);
        if scroll.abs() > 0.0 {
            cam.zoom = (cam.zoom * (1.0 + scroll * 0.0015)).clamp(0.35, 4.5);
        }
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 8.0, pal.vp_bg);
    painter.rect_stroke(
        rect,
        8.0,
        egui::Stroke::new(1.0_f32, pal.border),
        egui::StrokeKind::Inside,
    );

    let center = rect.center() + cam.pan;
    let base_scale = rect.height() * 0.42 * cam.zoom;
    let (sy, cy) = cam.yaw.sin_cos();
    let (sp, cp) = cam.pitch.sin_cos();

    let project = |p: Vec3| -> (egui::Pos2, f32, f32) {
        let x = p.x * cy - p.z * sy;
        let z0 = p.x * sy + p.z * cy;
        let y = (p.y - 0.88) * cp - z0 * sp;
        let z = (p.y - 0.88) * sp + z0 * cp;
        let persp = 3.6 / (3.6 - z).max(0.6);
        let s = base_scale * persp;
        (egui::pos2(center.x + x * s, center.y - y * s), z, persp)
    };

    // Minimalist studio floor grid
    let grid_color = pal.vp_grid;
    for g in -4..=4 {
        let f = g as f32 * 0.4;
        let c = if g == 0 { pal.vp_axis } else { grid_color };
        let (a1, _, _) = project(Vec3::new(f, 0.0, -1.6));
        let (b1, _, _) = project(Vec3::new(f, 0.0, 1.6));
        painter.line_segment([a1, b1], egui::Stroke::new(1.0_f32, c));
        let (a2, _, _) = project(Vec3::new(-1.6, 0.0, f));
        let (b2, _, _) = project(Vec3::new(1.6, 0.0, f));
        painter.line_segment([a2, b2], egui::Stroke::new(1.0_f32, c));
    }

    // Figurine anatomical segments: (bone_a, bone_b, radius_m, base_rgb)
    const FIGURINE_SEGMENTS: [(usize, usize, f32, [u8; 3]); 21] = [
        (bone::ROOT, bone::SPINE1, 0.115, [62, 130, 175]),
        (bone::SPINE1, bone::SPINE2, 0.112, [65, 138, 185]),
        (bone::SPINE2, bone::SPINE3, 0.110, [68, 145, 195]),
        (bone::SPINE3, bone::SPINE4, 0.118, [72, 152, 205]),
        (bone::SPINE4, bone::SPINE5, 0.125, [76, 160, 215]),
        (bone::SPINE5, bone::NECK, 0.052, [190, 205, 225]),
        (bone::SPINE5, bone::L_ARM, 0.058, [70, 150, 200]),
        (bone::SPINE5, bone::R_ARM, 0.058, [70, 150, 200]),
        (bone::L_ARM, bone::L_FOREARM, 0.046, [85, 175, 225]),
        (bone::L_FOREARM, bone::L_HAND, 0.038, [105, 195, 235]),
        (bone::R_ARM, bone::R_FOREARM, 0.046, [85, 175, 225]),
        (bone::R_FOREARM, bone::R_HAND, 0.038, [105, 195, 235]),
        (bone::L_THIGH, bone::L_LEG, 0.068, [60, 135, 185]),
        (bone::L_LEG, bone::L_FOOT, 0.048, [75, 155, 205]),
        (bone::L_FOOT, bone::L_TOE, 0.042, [215, 225, 240]),
        (bone::R_THIGH, bone::R_LEG, 0.068, [60, 135, 185]),
        (bone::R_LEG, bone::R_FOOT, 0.048, [75, 155, 205]),
        (bone::R_FOOT, bone::R_TOE, 0.042, [215, 225, 240]),
        (bone::HEAD, bone::HEAD, 0.095, [220, 230, 245]),
        (bone::L_HAND, bone::L_HAND, 0.036, [215, 225, 240]),
        (bone::R_HAND, bone::R_HAND, 0.036, [215, 225, 240]),
    ];

    // If no live poses yet, show neutral mannequin standing on the grid
    let fallback_pose;
    let display_poses: &[(u64, PoseFrame)] = if poses.is_empty() {
        fallback_pose = [(
            1,
            PoseFrame::neutral(rig, 0, 0.0, Vec3::new(0.0, rig.rest[0].y, 0.0)),
        )];
        &fallback_pose
    } else {
        poses
    };

    if let Some(mesh_data) = mannequin {
        let light_dir = Vec3::new(0.45, 0.75, 0.55).normalize();
        for (_, pose) in display_poses {
            let deformed = mesh_data.deform(pose);
            let mut proj_pts: Vec<(egui::Pos2, f32)> = Vec::with_capacity(deformed.len());
            for &v in &deformed {
                let (p2, z, _) = project(v);
                proj_pts.push((p2, z));
            }
            let mut tri_depths: Vec<(f32, usize)> = Vec::with_capacity(mesh_data.triangles.len());
            for (ti, &[i0, i1, i2]) in mesh_data.triangles.iter().enumerate() {
                let (p0, z0) = proj_pts[i0 as usize];
                let (p1, z1) = proj_pts[i1 as usize];
                let (p2, z2) = proj_pts[i2 as usize];
                // Screen-space back-face culling (CCW 3D front faces project CW with screen -Y -> cross < 0)
                let cross = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
                if cross >= -0.05 {
                    continue;
                }
                tri_depths.push(((z0 + z1 + z2) * (1.0 / 3.0), ti));
            }
            tri_depths.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut egui_mesh = egui::epaint::Mesh::default();
            egui_mesh.vertices.reserve(tri_depths.len() * 3);
            egui_mesh.indices.reserve(tri_depths.len() * 3);
            for &(_, ti) in &tri_depths {
                let [i0, i1, i2] = mesh_data.triangles[ti];
                let v0 = deformed[i0 as usize];
                let v1 = deformed[i1 as usize];
                let v2 = deformed[i2 as usize];
                let n = (v1 - v0).cross(v2 - v0).normalize_or_zero();
                let ndl = n.dot(light_dir).abs();
                let shade = (0.32 + 0.68 * ndl).clamp(0.15, 1.25);
                let col = egui::Color32::from_rgb(
                    (195.0 * shade).min(255.0) as u8,
                    (208.0 * shade).min(255.0) as u8,
                    (225.0 * shade).min(255.0) as u8,
                );
                let base_idx = egui_mesh.vertices.len() as u32;
                for &idx in &[i0, i1, i2] {
                    egui_mesh.vertices.push(egui::epaint::Vertex {
                        pos: proj_pts[idx as usize].0,
                        uv: egui::epaint::WHITE_UV,
                        color: col,
                    });
                }
                egui_mesh
                    .indices
                    .extend_from_slice(&[base_idx, base_idx + 1, base_idx + 2]);
            }
            painter.add(egui::Shape::mesh(egui_mesh));
        }
    } else {
        let mut parts: Vec<DrawPart> = Vec::with_capacity(display_poses.len() * 20);
        for (_, pose) in display_poses {
            for &(i, j, rad_m, rgb) in &FIGURINE_SEGMENTS {
                let p_a = pose.world_positions[i];
                let p_b = if i == bone::HEAD && j == bone::HEAD {
                    p_a + pose.world_rotations[bone::HEAD] * Vec3::new(0.0, 0.08, 0.0)
                } else {
                    pose.world_positions[j]
                };
                let (sa, za, pa) = project(p_a);
                let (sb, zb, pb) = project(p_b);
                let depth = 0.5 * (za + zb);
                let persp = 0.5 * (pa + pb);
                let shade = ((depth + 1.2) / 2.4).clamp(0.55, 1.15);
                let color = egui::Color32::from_rgb(
                    (rgb[0] as f32 * shade).min(255.0) as u8,
                    (rgb[1] as f32 * shade).min(255.0) as u8,
                    (rgb[2] as f32 * shade).min(255.0) as u8,
                );
                let (head_fwd, _, _) =
                    project(p_a + pose.world_rotations[bone::HEAD] * Vec3::new(0.0, 0.05, 0.11));
                parts.push(DrawPart {
                    depth,
                    a: sa,
                    b: sb,
                    radius: rad_m * base_scale * persp,
                    color,
                    is_head: i == bone::HEAD && j == bone::HEAD,
                    head_fwd,
                });
            }
        }

        parts.sort_by(|x, y| x.depth.total_cmp(&y.depth));
        for part in &parts {
            let outline = pal.vp_outline;
            if part.is_head {
                painter.circle_filled(part.b, part.radius * 1.08, outline);
                painter.circle_filled(part.b, part.radius, part.color);
                let dir = (part.head_fwd - part.b).normalized();
                let visor_c = part.b + dir * (part.radius * 0.45);
                painter.circle_filled(
                    visor_c,
                    (part.radius * 0.36).max(3.0),
                    egui::Color32::from_rgb(30, 195, 245),
                );
            } else {
                let w = (part.radius * 2.0).max(3.0);
                painter.line_segment([part.a, part.b], egui::Stroke::new(w + 2.5, outline));
                painter.line_segment([part.a, part.b], egui::Stroke::new(w, part.color));
            }
        }
    }

    if cam.show_bones {
        for (_, pose) in display_poses {
            for j in 1..BONE_COUNT {
                let p = rig.parents[j] as usize;
                let (a, _, _) = project(pose.world_positions[p]);
                let (b, _, _) = project(pose.world_positions[j]);
                let color = if j < crate::skeleton::BODY_BONE_COUNT {
                    egui::Color32::from_rgb(80, 225, 255)
                } else if j < bone::FACE_START {
                    egui::Color32::from_rgb(110, 245, 165)
                } else {
                    egui::Color32::from_rgb(255, 195, 95)
                };
                painter.line_segment([a, b], egui::Stroke::new(1.2_f32, color));
            }
        }
    }

    // Corner axis gizmo
    let gizmo_c = rect.left_bottom() + egui::vec2(28.0, -28.0);
    for (axis, col, label) in [
        (Vec3::X, egui::Color32::from_rgb(235, 85, 85), "X"),
        (Vec3::Y, egui::Color32::from_rgb(100, 220, 110), "Y"),
        (Vec3::Z, egui::Color32::from_rgb(85, 155, 245), "Z"),
    ] {
        let rx = axis.x * cy - axis.z * sy;
        let rz = axis.x * sy + axis.z * cy;
        let ry = axis.y * cp - rz * sp;
        let tip = gizmo_c + egui::vec2(rx * 18.0, -ry * 18.0);
        painter.line_segment([gizmo_c, tip], egui::Stroke::new(2.0_f32, col));
        painter.text(
            tip,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::proportional(10.0),
            col,
        );
    }
}
