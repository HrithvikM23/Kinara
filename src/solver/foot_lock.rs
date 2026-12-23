//! Causal live foot contact pinning and two-bone leg IK (`ref/mocap/pear/foot_lock.py`).

use glam::{DMat3, DQuat, DVec3};

use crate::skeleton::{align_dmat3, bone, unit_dvec3, MixamoRig, PoseFrame};

#[derive(Debug, Clone)]
struct ContactState {
    locked: bool,
    candidate: f64,
    age: f64,
    offset: DVec3,
    offset_v: DVec3,
    anchor: DVec3,
    has_anchor: bool,
    input: Option<DVec3>,
    speed: f64,
    strength: f64,
    strength_v: f64,
}

impl Default for ContactState {
    fn default() -> Self {
        Self {
            locked: false,
            candidate: 0.0,
            age: 1.0,
            offset: DVec3::ZERO,
            offset_v: DVec3::ZERO,
            anchor: DVec3::ZERO,
            has_anchor: false,
            input: None,
            speed: 0.0,
            strength: 0.0,
            strength_v: 0.0,
        }
    }
}

impl ContactState {
    fn update(&mut self, p: DVec3, dt: f64, enabled: bool) -> DVec3 {
        if !p.is_finite() || !(dt > 0.0 && dt.is_finite()) {
            return if self.locked {
                self.anchor
            } else {
                self.input.unwrap_or(DVec3::ZERO)
            };
        }
        let velocity = self
            .input
            .map(|prev| (p - prev) / dt)
            .unwrap_or(DVec3::ZERO);
        self.input = Some(p);
        self.speed += (1.0 - (-dt / 0.045).exp()) * (velocity.length() - self.speed);

        self.candidate = if enabled && p.y > -0.06 && p.y < 0.045 && self.speed < 0.18 {
            self.candidate + dt
        } else {
            0.0
        };

        let mut locked = self.locked;
        if !locked && self.candidate >= 0.075 {
            locked = true;
        }
        if locked
            && (!enabled
                || p.y > 0.065
                || self.speed > 0.30
                || (self.has_anchor && (p - self.anchor).length() > 0.12))
        {
            locked = false;
        }

        let (base, base_v) = if self.locked {
            (self.anchor, DVec3::ZERO)
        } else {
            (p, velocity)
        };
        let duration = 0.16;
        self.age += dt;
        let t = (self.age / duration).min(1.0);
        let h0 = 2.0 * t * t * t - 3.0 * t * t + 1.0;
        let h1 = t * t * t - 2.0 * t * t + t;
        let value = base + h0 * self.offset + h1 * duration * self.offset_v;
        let cur_vel = base_v
            + (6.0 * t * t - 6.0 * t) / duration * self.offset
            + (3.0 * t * t - 4.0 * t + 1.0) * self.offset_v;

        if locked != self.locked {
            self.locked = locked;
            if locked {
                self.anchor = DVec3::new(p.x, 0.0, p.z);
                self.has_anchor = true;
            }
            let (new_base, new_base_v) = if locked {
                (self.anchor, DVec3::ZERO)
            } else {
                (p, velocity)
            };
            self.offset = value - new_base;
            self.offset_v = cur_vel - new_base_v;
            self.age = 0.0;
        }

        let goal = if locked { 1.0 } else { 0.0 };
        let omega = 24.0;
        let decay = (-omega * dt).exp();
        let x = self.strength - goal;
        let v = self.strength_v;
        self.strength = goal + (x + (v + omega * x) * dt) * decay;
        self.strength_v = (v - omega * (v + omega * x) * dt) * decay;
        value
    }
}

/// Causal bipedal foot-contact locker and two-bone leg IK solver in meters.
#[derive(Debug, Clone)]
pub struct LiveFootLock {
    last_time: Option<f64>,
    feet: [ContactState; 2],
    shift: f64,
    shift_v: f64,
    poles: [Option<DVec3>; 2],
    corrections: [[DMat3; 2]; 2],
}

impl Default for LiveFootLock {
    fn default() -> Self {
        Self::new()
    }
}

impl LiveFootLock {
    pub fn new() -> Self {
        Self {
            last_time: None,
            feet: [ContactState::default(), ContactState::default()],
            shift: 0.0,
            shift_v: 0.0,
            poles: [None, None],
            corrections: [[DMat3::IDENTITY; 2]; 2],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    fn smooth_correction(&mut self, side: usize, bone: usize, target: DMat3, dt: f64) -> DMat3 {
        let prev = self.corrections[side][bone];
        if !target.is_finite() {
            return prev;
        }
        let mut q = DQuat::from_mat3(&(target * prev.transpose())).normalize();
        if q.w < 0.0 {
            q = -q;
        }
        let (axis, angle) = q.to_axis_angle();
        let blend = 1.0 - (-dt / 0.05).exp();
        let value = DMat3::from_axis_angle(axis, angle * blend) * prev;
        self.corrections[side][bone] = value;
        value
    }

    pub fn apply(&mut self, frame: &mut PoseFrame, rig: &MixamoRig, enabled: bool) {
        if !enabled {
            self.reset();
            return;
        }
        let mut dt = self
            .last_time
            .map(|t| frame.timestamp - t)
            .unwrap_or(1.0 / 30.0);
        if self.last_time.is_some() && dt == 0.0 {
            return;
        }
        if !(dt > 0.0 && dt <= 0.25) {
            self.reset();
            dt = 1.0 / 30.0;
        }
        self.last_time = Some(frame.timestamp);

        let sole_offsets = rig.sole_offsets();
        let leg_chains = [
            (bone::L_THIGH, bone::L_LEG, bone::L_FOOT),
            (bone::R_THIGH, bone::R_LEG, bone::R_FOOT),
        ];

        let sole_points: [DVec3; 2] = std::array::from_fn(|side| {
            let ankle = leg_chains[side].2;
            frame.world_positions[ankle].as_dvec3()
                + frame.world_rotations[ankle].as_dmat3() * sole_offsets[side].as_dvec3()
        });
        if !sole_points[0].is_finite() || !sole_points[1].is_finite() || !frame.root_pos.is_finite()
        {
            return;
        }
        let targets: [DVec3; 2] =
            std::array::from_fn(|side| self.feet[side].update(sole_points[side], dt, true));

        let mut reach = [0.0_f64; 2];
        let mut limit = 0.0_f64;
        for (side, &(hip, knee, ankle)) in leg_chains.iter().enumerate() {
            let a = frame.world_positions[hip].as_dvec3();
            let b = frame.world_positions[knee].as_dvec3();
            let c = frame.world_positions[ankle].as_dvec3();
            let length = (b - a).length() + (c - b).length();
            let maximum = length - 1e-7;
            reach[side] = maximum;
            if self.feet[side].strength > 1e-4 {
                let target_ankle = targets[side]
                    - frame.world_rotations[ankle].as_dmat3() * sole_offsets[side].as_dvec3();
                let horiz = DVec3::new(target_ankle.x - a.x, 0.0, target_ankle.z - a.z).length();
                if horiz < maximum {
                    let drop = (target_ankle.y + (maximum * maximum - horiz * horiz).sqrt() - a.y)
                        * self.feet[side].strength;
                    if drop.is_finite() {
                        limit = limit.min(drop);
                    }
                }
            }
        }

        let goal = if limit.is_finite() {
            limit.max(-0.04)
        } else {
            0.0
        };
        let omega = 12.0;
        let decay = (-omega * dt).exp();
        let x = self.shift - goal;
        let v = self.shift_v;
        self.shift = goal + (x + (v + omega * x) * dt) * decay;
        self.shift_v = (v - omega * (v + omega * x) * dt) * decay;

        frame.root_pos.y += self.shift as f32;
        frame.update_fk(rig);

        let mut world_rot = frame.world_rotations;
        for (side, &(hip, knee, ankle)) in leg_chains.iter().enumerate() {
            let inactive = !self.feet[side].locked
                && self.feet[side].age >= 0.16
                && self.feet[side].strength < 1e-4;
            let a = frame.world_positions[hip].as_dvec3();
            let b = frame.world_positions[knee].as_dvec3();
            let c = frame.world_positions[ankle].as_dvec3();
            let mut target =
                targets[side] - world_rot[ankle].as_dmat3() * sole_offsets[side].as_dvec3();
            target.y += self.shift * (1.0 - self.feet[side].strength);

            let l1 = (b - a).length();
            let l2 = (c - b).length();
            if l1.min(l2) < 1e-7
                || reach[side] < (l1 - l2).abs() + 1e-7
                || (target - a).length() < 1e-8
            {
                continue;
            }
            let axis = unit_dvec3(target - a, DVec3::NEG_Y);
            let distance = (target - a)
                .length()
                .clamp((l1 - l2).abs() + 1e-7, reach[side]);

            let pelvis_fwd = world_rot[0].as_dmat3().z_axis;
            let mut knee_side = b - a - axis * (b - a).dot(axis);
            let straight = knee_side.length() < 0.001;
            if straight {
                let fallback = self.poles[side].unwrap_or(pelvis_fwd);
                knee_side = fallback - axis * fallback.dot(axis);
            }
            if knee_side.length() < 1e-8 {
                let abs = axis.abs();
                let basis = if abs.x <= abs.y && abs.x <= abs.z {
                    DVec3::X
                } else if abs.y <= abs.z {
                    DVec3::Y
                } else {
                    DVec3::Z
                };
                knee_side = axis.cross(basis);
            }
            if knee_side.dot(pelvis_fwd) < 0.0 {
                knee_side = -knee_side;
            }
            let pole = unit_dvec3(knee_side, pelvis_fwd);
            self.poles[side] = Some(pole);

            let along = (l1 * l1 - l2 * l2 + distance * distance) / (2.0 * distance);
            let h = (l1 * l1 - along * along).max(0.0).sqrt();
            let new_b = a + axis * along + pole * h;
            let new_c = a + axis * distance;

            let desired = if inactive {
                [DMat3::IDENTITY, DMat3::IDENTITY]
            } else {
                [
                    align_dmat3(b - a, new_b - a),
                    align_dmat3(c - b, new_c - new_b),
                ]
            };
            let applied0 = self.smooth_correction(side, 0, desired[0], dt);
            let applied1 = self.smooth_correction(side, 1, desired[1], dt);

            world_rot[hip] = (applied0 * world_rot[hip].as_dmat3()).as_mat3();
            world_rot[knee] = (applied1 * world_rot[knee].as_dmat3()).as_mat3();
        }
        frame.set_from_world_rotations(rig, &world_rot);
    }
}

/// Offline bidirectional foot-contact solver for batch `process` clips (`ref/mocap/foot_contacts.py`).
/// Detects stationary ground-contact windows, anchors each foot to its segment median XZ at `y = 0`,
/// smooths entry/exit over 4 frames, and solves 2-bone leg IK without lookahead lag.
pub fn apply_offline_foot_contacts(frames: &mut [PoseFrame], rig: &MixamoRig, enabled: bool) {
    if !enabled || frames.len() < 3 {
        return;
    }
    let sole_offsets = rig.sole_offsets();
    let leg_chains = [(1usize, 4usize, 7usize), (2usize, 5usize, 8usize)];
    let n = frames.len();

    let mut all_targets = [vec![DVec3::ZERO; n], vec![DVec3::ZERO; n]];
    let mut all_weights = [vec![0.0_f64; n], vec![0.0_f64; n]];

    for (side, &(_, _, ankle)) in leg_chains.iter().enumerate() {
        let soles: Vec<DVec3> = frames
            .iter()
            .map(|f| {
                f.world_positions[ankle].as_dvec3()
                    + f.world_rotations[ankle].as_dmat3() * sole_offsets[side].as_dvec3()
            })
            .collect();

        let mut raw_contact = vec![false; n];
        for t in 0..n {
            let t0 = t.saturating_sub(1);
            let t1 = (t + 1).min(n - 1);
            let dt = (frames[t1].timestamp - frames[t0].timestamp).max(1.0 / 120.0);
            let speed = (soles[t1] - soles[t0]).length() / dt;
            raw_contact[t] = soles[t].y > -0.06 && soles[t].y < 0.05 && speed < 0.20;
        }
        // Bridge 1-frame contact flicker gaps
        let mut contact = raw_contact.clone();
        for t in 1..(n - 1) {
            if raw_contact[t - 1] && raw_contact[t + 1] {
                contact[t] = true;
            }
        }

        // Compute contiguous contact segments and median XZ anchors
        all_targets[side] = soles.clone();
        let mut i = 0;
        while i < n {
            if !contact[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < n && contact[i] {
                i += 1;
            }
            let end = i;
            if end - start < 3 {
                continue;
            }
            let mut xs: Vec<f64> = soles[start..end].iter().map(|p| p.x).collect();
            let mut zs: Vec<f64> = soles[start..end].iter().map(|p| p.z).collect();
            xs.sort_by(f64::total_cmp);
            zs.sort_by(f64::total_cmp);
            let anchor = DVec3::new(xs[xs.len() / 2], 0.0, zs[zs.len() / 2]);

            let fade = 4usize;
            let lo = start.saturating_sub(fade);
            let hi = (end + fade).min(n);
            for t in lo..hi {
                let w = if t < start {
                    let u = (t - lo) as f64 / (start - lo).max(1) as f64;
                    u * u * (3.0 - 2.0 * u)
                } else if t >= end {
                    let u = 1.0 - (t - end + 1) as f64 / (hi - end + 1).max(1) as f64;
                    u * u * (3.0 - 2.0 * u)
                } else {
                    1.0
                };
                // A neighboring segment's fade must not replace a stronger contact target.
                if w > all_weights[side][t] {
                    all_targets[side][t] = soles[t].lerp(anchor, w);
                    all_weights[side][t] = w;
                }
            }
        }
    }

    for (t, frame) in frames.iter_mut().enumerate() {
        let mut limit = 0.0_f64;
        for (side, &(hip, knee, ankle)) in leg_chains.iter().enumerate() {
            if all_weights[side][t] < 1e-4 {
                continue;
            }
            let a = frame.world_positions[hip].as_dvec3();
            let b = frame.world_positions[knee].as_dvec3();
            let c = frame.world_positions[ankle].as_dvec3();
            let maximum = (b - a).length() + (c - b).length() - 1e-7;
            let target_ankle = all_targets[side][t]
                - frame.world_rotations[ankle].as_dmat3() * sole_offsets[side].as_dvec3();
            let horiz = DVec3::new(target_ankle.x - a.x, 0.0, target_ankle.z - a.z).length();
            if horiz < maximum {
                let drop = (target_ankle.y + (maximum * maximum - horiz * horiz).sqrt() - a.y)
                    * all_weights[side][t];
                limit = limit.min(drop);
            }
        }
        let shift = limit.max(-0.04);
        if shift < -1e-6 {
            frame.root_pos.y += shift as f32;
            frame.update_fk(rig);
        }

        let mut world_rot = frame.world_rotations;
        let pelvis_fwd = world_rot[0].as_dmat3().z_axis;
        for (side, &(hip, knee, ankle)) in leg_chains.iter().enumerate() {
            if all_weights[side][t] < 1e-4 {
                continue;
            }
            let a = frame.world_positions[hip].as_dvec3();
            let b = frame.world_positions[knee].as_dvec3();
            let c = frame.world_positions[ankle].as_dvec3();
            let target_ankle =
                all_targets[side][t] - world_rot[ankle].as_dmat3() * sole_offsets[side].as_dvec3();
            let l1 = (b - a).length();
            let l2 = (c - b).length();
            let reach = l1 + l2 - 1e-7;
            let dist = (target_ankle - a).length();
            if l1.min(l2) < 1e-7 || reach < (l1 - l2).abs() + 1e-7 || dist < 1e-8 {
                continue;
            }
            let axis = unit_dvec3(target_ankle - a, DVec3::NEG_Y);
            let clamped = dist.clamp((l1 - l2).abs() + 1e-7, reach);
            let mut knee_side = b - a - axis * (b - a).dot(axis);
            if knee_side.length() < 1e-4 {
                knee_side = world_rot[hip].as_dmat3().z_axis;
                knee_side -= axis * knee_side.dot(axis);
                if knee_side.length() < 1e-6 {
                    let abs = axis.abs();
                    let basis = if abs.x <= abs.y && abs.x <= abs.z {
                        DVec3::X
                    } else if abs.y <= abs.z {
                        DVec3::Y
                    } else {
                        DVec3::Z
                    };
                    knee_side = axis.cross(basis);
                }
                if knee_side.dot(pelvis_fwd) < 0.0 {
                    knee_side = -knee_side;
                }
            }
            let pole = unit_dvec3(knee_side - axis * knee_side.dot(axis), pelvis_fwd);
            let along = (l1 * l1 - l2 * l2 + clamped * clamped) / (2.0 * clamped);
            let h = (l1 * l1 - along * along).max(0.0).sqrt();
            let new_b = a + axis * along + pole * h;
            let new_c = a + axis * clamped;

            let r0 = align_dmat3(b - a, new_b - a);
            let r1 = align_dmat3(c - b, new_c - new_b);
            world_rot[hip] = (r0 * world_rot[hip].as_dmat3()).as_mat3();
            world_rot[knee] = (r1 * world_rot[knee].as_dmat3()).as_mat3();
        }
        frame.set_from_world_rotations(rig, &world_rot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn test_foot_lock_pins_stationary_planted_foot() {
        let rig = MixamoRig::default();
        let rest_root_y = rig.rest[bone::ROOT].y - rig.rest[bone::L_TOE].y;
        let mut locker = LiveFootLock::new();
        let mut anchor_pos = None;
        for step in 0..10 {
            let mut frame = PoseFrame::neutral(
                &rig,
                step,
                step as f64 / 30.0,
                Vec3::new(0.0, rest_root_y, 0.0),
            );
            // Slight sub-threshold micro-jitter (< 0.18 m/s) on planted feet near y=0
            frame.root_pos.x = if step % 2 == 0 { 0.001 } else { -0.001 };
            frame.update_fk(&rig);
            locker.apply(&mut frame, &rig, true);
            if step == 4 {
                anchor_pos = Some(frame.world_positions[bone::L_FOOT]);
            }
        }
        assert!(anchor_pos.is_some());
        assert!(locker.feet[0].locked || locker.feet[1].locked);
    }

    #[test]
    fn test_following_contact_fade_does_not_override_planted_sole() {
        let rig = MixamoRig::default();
        let rest_root_y = rig.rest[bone::ROOT].y - rig.rest[bone::L_TOE].y;
        let mut frames: Vec<_> = (0..12)
            .map(|i| {
                // A rapid step creates a two-frame contact gap at indices 4 and 5.
                let x = if i < 5 { 0.0 } else { 0.05 };
                PoseFrame::neutral(
                    &rig,
                    i,
                    i as f64 / 30.0,
                    Vec3::new(x, rest_root_y - 0.02, 0.0),
                )
            })
            .collect();
        let offset = rig.sole_offsets()[0];
        let sole =
            |f: &PoseFrame| f.world_positions[bone::L_FOOT] + f.world_rotations[bone::L_FOOT] * offset;
        let first_x = sole(&frames[0]).x;
        let second_x = sole(&frames[6]).x;

        apply_offline_foot_contacts(&mut frames, &rig, true);

        for (index, x) in [(3, first_x), (6, second_x)] {
            let p = sole(&frames[index]);
            assert!((p.x - x).abs() < 1e-4, "contact {index} moved to {p:?}");
            assert!(p.y.abs() < 1e-4, "contact {index} is off the floor: {p:?}");
        }
    }

    #[test]
    fn test_offline_foot_contacts_anchors_drift_to_median() {
        let rig = MixamoRig::default();
        let rest_root_y = rig.rest[bone::ROOT].y - rig.rest[bone::L_TOE].y;
        let mut frames: Vec<PoseFrame> = (0..12)
            .map(|i| {
                let mut f = PoseFrame::neutral(
                    &rig,
                    i,
                    i as f64 / 30.0,
                    Vec3::new(0.0, rest_root_y, 0.0),
                );
                f.root_pos.x = 0.002 * ((i % 3) as f32 - 1.0);
                f.update_fk(&rig);
                f
            })
            .collect();
        apply_offline_foot_contacts(&mut frames, &rig, true);
        let offset = rig.sole_offsets()[0];
        for f in &frames[4..9] {
            let sole = f.world_positions[bone::L_FOOT] + f.world_rotations[bone::L_FOOT] * offset;
            assert!((sole.x - rig.rest[bone::L_FOOT].x).abs() < 1e-4);
        }
    }
}
