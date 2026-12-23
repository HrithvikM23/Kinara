//! Causal adaptive SO(3) and vector temporal filtering (`ref/mocap/pear/temporal_filter.py`).

use glam::{DMat3, DQuat, DVec3, Mat3, Vec3};

use crate::skeleton::{MixamoRig, PoseFrame, BODY_BONE_COUNT, BONE_COUNT};

#[inline]
pub fn alpha(cutoff: f64, dt: f64) -> f64 {
    1.0 / (1.0 + 1.0 / (std::f64::consts::TAU * cutoff * dt))
}

/// Maps UI/CLI smoothing strength (`1.0..=100.0`, default `50.0 -> 1.0`) to cutoff divisor.
pub fn strength_scale(strength: f64) -> f64 {
    let v = if strength.is_finite() {
        strength.clamp(1.0, 100.0)
    } else {
        50.0
    };
    2.0_f64.powf((v - 50.0) / 25.0)
}

#[inline]
fn mat3_log_rotvec(r: DMat3) -> DVec3 {
    let mut q = DQuat::from_mat3(&r).normalize();
    if q.w < 0.0 {
        q = -q;
    }
    let (axis, angle) = q.to_axis_angle();
    axis * angle
}

#[inline]
fn rotvec_exp_mat3(rv: DVec3) -> DMat3 {
    let angle = rv.length();
    if angle < 1e-12 {
        DMat3::IDENTITY
    } else {
        DMat3::from_axis_angle(rv / angle, angle)
    }
}

#[derive(Debug, Clone)]
pub struct AdaptiveVec3Filter {
    pub min_cutoff: f64,
    pub beta: f64,
    pub max_cutoff: f64,
    raw: Option<DVec3>,
    value: DVec3,
    derivative: DVec3,
}

impl AdaptiveVec3Filter {
    pub fn new(min_cutoff: f64, beta: f64, max_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            max_cutoff,
            raw: None,
            value: DVec3::ZERO,
            derivative: DVec3::ZERO,
        }
    }

    pub fn reset(&mut self) {
        self.raw = None;
        self.derivative = DVec3::ZERO;
    }

    pub fn update(&mut self, value: DVec3, dt: f64) -> DVec3 {
        if !value.is_finite() {
            return if self.raw.is_some() {
                self.value
            } else {
                DVec3::ZERO
            };
        }
        if self.raw.is_some() && dt == 0.0 {
            return self.value;
        }
        let Some(prev_raw) = self.raw else {
            self.raw = Some(value);
            self.value = value;
            self.derivative = DVec3::ZERO;
            return value;
        };
        if !(dt > 0.0 && dt <= 0.25) {
            self.raw = Some(value);
            self.value = value;
            self.derivative = DVec3::ZERO;
            return value;
        }
        let delta = (value - prev_raw) / dt;
        self.derivative += alpha(1.0, dt) * (delta - self.derivative);
        let speed = self.derivative.length();
        let cutoff = (self.min_cutoff + self.beta * speed).min(self.max_cutoff);
        let a = alpha(cutoff, dt);
        self.value += a * (value - self.value);
        self.raw = Some(value);
        self.value
    }
}

#[derive(Debug, Clone)]
pub struct AdaptiveRotationFilter {
    pub min_cutoff: f64,
    pub beta: f64,
    pub max_cutoff: f64,
    raw: Option<[DMat3; BONE_COUNT]>,
    value: [DMat3; BONE_COUNT],
    derivative: [DVec3; BONE_COUNT],
}

impl AdaptiveRotationFilter {
    pub fn new(min_cutoff: f64, beta: f64, max_cutoff: f64) -> Self {
        Self {
            min_cutoff,
            beta,
            max_cutoff,
            raw: None,
            value: [DMat3::IDENTITY; BONE_COUNT],
            derivative: [DVec3::ZERO; BONE_COUNT],
        }
    }

    pub fn reset(&mut self) {
        self.raw = None;
        self.derivative = [DVec3::ZERO; BONE_COUNT];
    }

    pub fn update(&mut self, rot: &[Mat3; BONE_COUNT], dt: f64) -> [Mat3; BONE_COUNT] {
        if self.raw.is_some() && dt == 0.0 {
            return self.value.map(|m| m.as_mat3());
        }
        let x: [DMat3; BONE_COUNT] = std::array::from_fn(|i| {
            if rot[i].is_finite() {
                DMat3::from_cols(
                    rot[i].x_axis.as_dvec3(),
                    rot[i].y_axis.as_dvec3(),
                    rot[i].z_axis.as_dvec3(),
                )
            } else {
                DMat3::IDENTITY
            }
        });
        let Some(prev_raw) = self.raw else {
            self.raw = Some(x);
            self.value = x;
            self.derivative = [DVec3::ZERO; BONE_COUNT];
            return x.map(|m| m.as_mat3());
        };
        if !(dt > 0.0 && dt <= 0.25) {
            self.raw = Some(x);
            self.value = x;
            self.derivative = [DVec3::ZERO; BONE_COUNT];
            return x.map(|m| m.as_mat3());
        }
        let d_alpha = alpha(1.0, dt);
        let mut next_raw = prev_raw;
        for j in 0..BONE_COUNT {
            if !rot[j].is_finite() {
                continue;
            }
            let delta = mat3_log_rotvec(x[j] * prev_raw[j].transpose()) / dt;
            if !delta.is_finite() {
                continue;
            }
            self.derivative[j] += d_alpha * (delta - self.derivative[j]);
            let speed = self.derivative[j].length();
            // Hands/fingers (22..52) move much faster than trunk/legs; allow higher adaptive cutoffs.
            let is_finger = (BODY_BONE_COUNT..BODY_BONE_COUNT + 30).contains(&j);
            let (min_c, beta, max_c) = if is_finger {
                (
                    self.min_cutoff * 2.5,
                    self.beta * 2.0,
                    self.max_cutoff * 2.0,
                )
            } else {
                (self.min_cutoff, self.beta, self.max_cutoff)
            };
            let cutoff = (min_c + beta * speed).min(max_c);
            let a = alpha(cutoff, dt);
            let residual = mat3_log_rotvec(self.value[j].transpose() * x[j]);
            if residual.is_finite() {
                let updated = self.value[j] * rotvec_exp_mat3(residual * a);
                self.value[j] = DMat3::from_quat(DQuat::from_mat3(&updated).normalize());
                next_raw[j] = x[j];
            }
        }
        self.raw = Some(next_raw);
        self.value.map(|m| m.as_mat3())
    }
}

/// Complete causal SO(3) + root filter (`ref/mocap/pear/temporal_filter.py`).
#[derive(Debug, Clone)]
pub struct PoseTemporalFilter {
    rot_filter: AdaptiveRotationFilter,
    root_filter: AdaptiveVec3Filter,
    prev_shapes: Option<Vec<(String, f32)>>,
    last_time: Option<f64>,
}

impl PoseTemporalFilter {
    pub fn new(strength: f64) -> Self {
        let scale = strength_scale(strength);
        Self {
            rot_filter: AdaptiveRotationFilter::new(1.0 / scale, 0.55 / scale, 7.0 / scale),
            root_filter: AdaptiveVec3Filter::new(1.0 / scale, 3.5 / scale, 7.0 / scale),
            prev_shapes: None,
            last_time: None,
        }
    }

    pub fn reset(&mut self) {
        self.rot_filter.reset();
        self.root_filter.reset();
        self.prev_shapes = None;
        self.last_time = None;
    }

    pub fn apply(&mut self, frame: &mut PoseFrame, rig: &MixamoRig) {
        let dt = match self.last_time {
            Some(t) if frame.timestamp < t => {
                self.reset();
                0.0
            }
            Some(t) => frame.timestamp - t,
            None => 0.0,
        };
        self.last_time = Some(frame.timestamp);
        let root_filtered = self.root_filter.update(frame.root_pos.as_dvec3(), dt);
        let local_filtered = self.rot_filter.update(&frame.local_rotations, dt);
        frame.root_pos = Vec3::new(
            root_filtered.x as f32,
            root_filtered.y as f32,
            root_filtered.z as f32,
        );
        frame.local_rotations = local_filtered;
        if let Some(ref mut shapes) = frame.face_blendshapes {
            if dt == 0.0 {
                for (_, val) in shapes.iter_mut() {
                    if !val.is_finite() {
                        *val = 0.0;
                    }
                }
                if let Some(ref prev) = self.prev_shapes {
                    *shapes = prev.clone();
                } else {
                    self.prev_shapes = Some(shapes.clone());
                }
            } else {
                if let Some(ref prev) = self.prev_shapes {
                    let alpha = (1.0 - (-dt / 0.04).exp()) as f32;
                    for (name, val) in shapes.iter_mut() {
                        if let Some((_, pval)) = prev.iter().find(|(n, _)| n == name) {
                            *val = if val.is_finite() {
                                *pval * (1.0 - alpha) + *val * alpha
                            } else {
                                *pval
                            };
                        } else if !val.is_finite() {
                            *val = 0.0;
                        }
                    }
                }
                self.prev_shapes = Some(shapes.clone());
            }
        }
        frame.update_fk(rig);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::bone;

    #[test]
    fn test_so3_filter_converges_and_stays_orthonormal() {
        let rig = MixamoRig::default();
        let mut filter = PoseTemporalFilter::new(50.0);
        let target = Mat3::from_rotation_x(0.8);
        let mut last = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        for step in 0..40 {
            let mut f =
                PoseFrame::neutral(&rig, step, step as f64 / 30.0, Vec3::new(0.0, 0.94, 0.0));
            let jitter = if step % 2 == 0 { 0.05 } else { -0.05 };
            f.local_rotations[bone::L_ARM] = target * Mat3::from_rotation_y(jitter);
            f.update_fk(&rig);
            filter.apply(&mut f, &rig);
            assert!((f.local_rotations[bone::L_ARM].determinant() - 1.0).abs() < 1e-5);
            last = f;
        }
        assert!(last.local_rotations[bone::L_ARM].abs_diff_eq(target, 0.1));
    }
}
