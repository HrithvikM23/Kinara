//! Canonical 52-bone Mixamo/SMPL-X skeleton, FK kinematics, and geometric primitives.
//!
//! All coordinates use right-handed Y-up meters (X = actor left, Y = up, Z = forward)
//! before export conversion via [`Y_TO_Z`].

use glam::{DMat3, DVec3, Mat3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

pub const BODY_BONE_COUNT: usize = 22;
pub const FACE_BONE_COUNT: usize = 100;
pub const BONE_COUNT: usize = 152;
pub const FBX_TIME_UNIT: i64 = 46_186_158_000;

/// Proper right-handed basis rotation converting Y-up `(x, y, z)` to Blender Z-up `(x, -z, y)`.
pub const Y_TO_Z: Mat3 = Mat3::from_cols(
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
    Vec3::new(0.0, -1.0, 0.0),
);

pub const BODY_NAMES: [&str; BODY_BONE_COUNT] = [
    "Hips",
    "LeftUpLeg",
    "RightUpLeg",
    "Spine",
    "LeftLeg",
    "RightLeg",
    "Spine1",
    "LeftFoot",
    "RightFoot",
    "Spine2",
    "LeftToeBase",
    "RightToeBase",
    "Neck",
    "LeftShoulder",
    "RightShoulder",
    "Head",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
];

pub const BODY_PARENTS: [i32; BODY_BONE_COUNT] = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
];

/// Hinge tuples `(upper, middle, end, local_hinge_axis)` for knees and elbows.
pub const HINGES: [(usize, usize, usize, Vec3); 4] = [
    (1, 4, 7, Vec3::X),
    (2, 5, 8, Vec3::X),
    (16, 18, 20, Vec3::NEG_Y),
    (17, 19, 21, Vec3::Y),
];

/// Sagittal spine slopes `(parent, child, z_slope)` matching the reference T-pose rig.
pub const SPINE_PROFILE: [(usize, usize, f64); 5] = [
    (0, 3, 0.013),
    (3, 6, -0.149),
    (6, 9, -0.149),
    (9, 12, -0.122),
    (12, 15, 0.175),
];

/// Standard 100-bone detailed facial rig `(name, parent_index, head_local_offset, tip_delta)` in meters at `scale = 1.0`.
pub const FACE_BONE_DEFS: [(&str, i32, [f64; 3], [f64; 3]); FACE_BONE_COUNT] = [
    // 52..58: Jaw & Chin (6)
    ("Jaw", 15, [0.0, 0.025, 0.020], [0.0, -0.055, 0.065]),
    ("Chin", 52, [0.0, -0.028, 0.088], [0.0, -0.012, 0.015]),
    (
        "LeftChin",
        52,
        [0.018, -0.024, 0.082],
        [0.006, -0.010, 0.012],
    ),
    (
        "RightChin",
        52,
        [-0.018, -0.024, 0.082],
        [-0.006, -0.010, 0.012],
    ),
    (
        "JawLeft",
        52,
        [0.042, -0.005, 0.045],
        [0.008, -0.010, 0.012],
    ),
    (
        "JawRight",
        52,
        [-0.042, -0.005, 0.045],
        [-0.008, -0.010, 0.012],
    ),
    // 58..60: Eyes (2)
    ("LeftEye", 15, [0.032, 0.075, 0.080], [0.0, 0.0, 0.025]),
    ("RightEye", 15, [-0.032, 0.075, 0.080], [0.0, 0.0, 0.025]),
    // 60..76: Upper & Lower Eyelids (16)
    (
        "LeftUpperLidInner",
        15,
        [0.020, 0.083, 0.086],
        [0.0, -0.006, 0.012],
    ),
    (
        "LeftUpperLidMid",
        15,
        [0.032, 0.085, 0.088],
        [0.0, -0.006, 0.012],
    ),
    (
        "LeftUpperLidOuter",
        15,
        [0.044, 0.083, 0.084],
        [0.0, -0.006, 0.012],
    ),
    (
        "LeftUpperLidCorner",
        15,
        [0.049, 0.079, 0.079],
        [0.0, -0.004, 0.010],
    ),
    (
        "LeftLowerLidInner",
        15,
        [0.020, 0.068, 0.085],
        [0.0, 0.005, 0.012],
    ),
    (
        "LeftLowerLidMid",
        15,
        [0.032, 0.067, 0.087],
        [0.0, 0.005, 0.012],
    ),
    (
        "LeftLowerLidOuter",
        15,
        [0.044, 0.069, 0.083],
        [0.0, 0.005, 0.012],
    ),
    (
        "LeftLowerLidCorner",
        15,
        [0.049, 0.073, 0.079],
        [0.0, 0.004, 0.010],
    ),
    (
        "RightUpperLidInner",
        15,
        [-0.020, 0.083, 0.086],
        [0.0, -0.006, 0.012],
    ),
    (
        "RightUpperLidMid",
        15,
        [-0.032, 0.085, 0.088],
        [0.0, -0.006, 0.012],
    ),
    (
        "RightUpperLidOuter",
        15,
        [-0.044, 0.083, 0.084],
        [0.0, -0.006, 0.012],
    ),
    (
        "RightUpperLidCorner",
        15,
        [-0.049, 0.079, 0.079],
        [0.0, -0.004, 0.010],
    ),
    (
        "RightLowerLidInner",
        15,
        [-0.020, 0.068, 0.085],
        [0.0, 0.005, 0.012],
    ),
    (
        "RightLowerLidMid",
        15,
        [-0.032, 0.067, 0.087],
        [0.0, 0.005, 0.012],
    ),
    (
        "RightLowerLidOuter",
        15,
        [-0.044, 0.069, 0.083],
        [0.0, 0.005, 0.012],
    ),
    (
        "RightLowerLidCorner",
        15,
        [-0.049, 0.073, 0.079],
        [0.0, 0.004, 0.010],
    ),
    // 76..90: Eyebrows & Brow Ridge (14)
    (
        "LeftBrowInner",
        15,
        [0.014, 0.098, 0.092],
        [0.008, 0.0, 0.008],
    ),
    (
        "LeftBrowMidInner",
        15,
        [0.023, 0.101, 0.091],
        [0.008, 0.0, 0.008],
    ),
    (
        "LeftBrowMid",
        15,
        [0.032, 0.102, 0.089],
        [0.008, 0.0, 0.008],
    ),
    (
        "LeftBrowMidOuter",
        15,
        [0.041, 0.100, 0.085],
        [0.008, 0.0, 0.008],
    ),
    (
        "LeftBrowOuter",
        15,
        [0.050, 0.096, 0.080],
        [0.008, 0.0, 0.008],
    ),
    (
        "LeftBrowRidgeInner",
        15,
        [0.018, 0.092, 0.090],
        [0.006, 0.0, 0.008],
    ),
    (
        "LeftBrowRidgeOuter",
        15,
        [0.044, 0.091, 0.083],
        [0.006, 0.0, 0.008],
    ),
    (
        "RightBrowInner",
        15,
        [-0.014, 0.098, 0.092],
        [-0.008, 0.0, 0.008],
    ),
    (
        "RightBrowMidInner",
        15,
        [-0.023, 0.101, 0.091],
        [-0.008, 0.0, 0.008],
    ),
    (
        "RightBrowMid",
        15,
        [-0.032, 0.102, 0.089],
        [-0.008, 0.0, 0.008],
    ),
    (
        "RightBrowMidOuter",
        15,
        [-0.041, 0.100, 0.085],
        [-0.008, 0.0, 0.008],
    ),
    (
        "RightBrowOuter",
        15,
        [-0.050, 0.096, 0.080],
        [-0.008, 0.0, 0.008],
    ),
    (
        "RightBrowRidgeInner",
        15,
        [-0.018, 0.092, 0.090],
        [-0.006, 0.0, 0.008],
    ),
    (
        "RightBrowRidgeOuter",
        15,
        [-0.044, 0.091, 0.083],
        [-0.006, 0.0, 0.008],
    ),
    // 90..101: Nose & Nasolabial (11)
    (
        "NoseUpperBridge",
        15,
        [0.0, 0.084, 0.096],
        [0.0, -0.010, 0.010],
    ),
    ("NoseBridge", 15, [0.0, 0.068, 0.103], [0.0, -0.012, 0.012]),
    ("NoseTip", 15, [0.0, 0.048, 0.115], [0.0, 0.0, 0.012]),
    ("NoseBase", 15, [0.0, 0.038, 0.102], [0.0, 0.0, 0.012]),
    (
        "LeftNoseSide",
        15,
        [0.011, 0.060, 0.100],
        [0.005, 0.0, 0.008],
    ),
    (
        "RightNoseSide",
        15,
        [-0.011, 0.060, 0.100],
        [-0.005, 0.0, 0.008],
    ),
    (
        "LeftNostril",
        15,
        [0.014, 0.042, 0.104],
        [0.006, 0.004, 0.008],
    ),
    (
        "RightNostril",
        15,
        [-0.014, 0.042, 0.104],
        [-0.006, 0.004, 0.008],
    ),
    (
        "LeftNostrilWing",
        15,
        [0.019, 0.044, 0.099],
        [0.006, 0.003, 0.008],
    ),
    (
        "RightNostrilWing",
        15,
        [-0.019, 0.044, 0.099],
        [-0.006, 0.003, 0.008],
    ),
    (
        "LeftNasolabial",
        15,
        [0.026, 0.034, 0.094],
        [0.008, 0.005, 0.010],
    ),
    // 101..113: Cheeks & Nasolabial Right (12)
    (
        "RightNasolabial",
        15,
        [-0.026, 0.034, 0.094],
        [-0.008, 0.005, 0.010],
    ),
    (
        "LeftCheekUpper",
        15,
        [0.040, 0.056, 0.086],
        [0.0, 0.008, 0.014],
    ),
    (
        "LeftCheekMid",
        15,
        [0.046, 0.042, 0.082],
        [0.0, 0.008, 0.014],
    ),
    (
        "LeftCheekLower",
        15,
        [0.042, 0.024, 0.078],
        [0.0, 0.008, 0.014],
    ),
    (
        "LeftCheekPuff",
        15,
        [0.048, 0.028, 0.084],
        [0.010, 0.0, 0.012],
    ),
    (
        "LeftCheekBone",
        15,
        [0.052, 0.058, 0.076],
        [0.006, 0.006, 0.010],
    ),
    (
        "LeftCheekHollow",
        15,
        [0.048, 0.018, 0.070],
        [0.006, 0.0, 0.010],
    ),
    (
        "RightCheekUpper",
        15,
        [-0.040, 0.056, 0.086],
        [0.0, 0.008, 0.014],
    ),
    (
        "RightCheekMid",
        15,
        [-0.046, 0.042, 0.082],
        [0.0, 0.008, 0.014],
    ),
    (
        "RightCheekLower",
        15,
        [-0.042, 0.024, 0.078],
        [0.0, 0.008, 0.014],
    ),
    (
        "RightCheekPuff",
        15,
        [-0.048, 0.028, 0.084],
        [-0.010, 0.0, 0.012],
    ),
    (
        "RightCheekBone",
        15,
        [-0.052, 0.058, 0.076],
        [-0.006, 0.006, 0.010],
    ),
    // 113..124: Upper Lip, Philtrum & RightCheekHollow (11)
    (
        "RightCheekHollow",
        15,
        [-0.048, 0.018, 0.070],
        [-0.006, 0.0, 0.010],
    ),
    ("UpperLipCenter", 15, [0.0, 0.024, 0.104], [0.0, 0.0, 0.014]),
    (
        "UpperLipLeftInner",
        15,
        [0.008, 0.023, 0.103],
        [0.0, 0.0, 0.014],
    ),
    (
        "UpperLipLeftMid",
        15,
        [0.015, 0.022, 0.101],
        [0.0, 0.0, 0.014],
    ),
    (
        "UpperLipLeftOuter",
        15,
        [0.022, 0.020, 0.097],
        [0.0, 0.0, 0.014],
    ),
    (
        "UpperLipRightInner",
        15,
        [-0.008, 0.023, 0.103],
        [0.0, 0.0, 0.014],
    ),
    (
        "UpperLipRightMid",
        15,
        [-0.015, 0.022, 0.101],
        [0.0, 0.0, 0.014],
    ),
    (
        "UpperLipRightOuter",
        15,
        [-0.022, 0.020, 0.097],
        [0.0, 0.0, 0.014],
    ),
    (
        "LeftPhiltrum",
        15,
        [0.008, 0.032, 0.102],
        [0.0, 0.005, 0.010],
    ),
    (
        "RightPhiltrum",
        15,
        [-0.008, 0.032, 0.102],
        [0.0, 0.005, 0.010],
    ),
    (
        "UpperLipCupid",
        15,
        [0.0, 0.028, 0.104],
        [0.0, 0.004, 0.010],
    ),
    // 124..135: Lower Lip (on Jaw 52) & Mouth Corners (on Head 15) (11)
    ("LowerLipCenter", 52, [0.0, 0.012, 0.100], [0.0, 0.0, 0.014]),
    (
        "LowerLipLeftInner",
        52,
        [0.008, 0.013, 0.099],
        [0.0, 0.0, 0.014],
    ),
    (
        "LowerLipLeftMid",
        52,
        [0.015, 0.014, 0.097],
        [0.0, 0.0, 0.014],
    ),
    (
        "LowerLipLeftOuter",
        52,
        [0.022, 0.015, 0.094],
        [0.0, 0.0, 0.014],
    ),
    (
        "LowerLipRightInner",
        52,
        [-0.008, 0.013, 0.099],
        [0.0, 0.0, 0.014],
    ),
    (
        "LowerLipRightMid",
        52,
        [-0.015, 0.014, 0.097],
        [0.0, 0.0, 0.014],
    ),
    (
        "LowerLipRightOuter",
        52,
        [-0.022, 0.015, 0.094],
        [0.0, 0.0, 0.014],
    ),
    (
        "LeftLipCorner",
        15,
        [0.027, 0.018, 0.094],
        [0.010, 0.0, 0.010],
    ),
    (
        "RightLipCorner",
        15,
        [-0.027, 0.018, 0.094],
        [-0.010, 0.0, 0.010],
    ),
    ("LeftDimple", 15, [0.034, 0.020, 0.088], [0.008, 0.0, 0.008]),
    (
        "RightDimple",
        15,
        [-0.034, 0.020, 0.088],
        [-0.008, 0.0, 0.008],
    ),
    // 135..152: Squint, Forehead, Masseter, Temples & Jawline (17)
    (
        "LeftEyeSquintInner",
        15,
        [0.020, 0.064, 0.088],
        [0.0, 0.006, 0.010],
    ),
    (
        "LeftEyeSquintOuter",
        15,
        [0.048, 0.072, 0.080],
        [0.0, 0.006, 0.010],
    ),
    (
        "RightEyeSquintInner",
        15,
        [-0.020, 0.064, 0.088],
        [0.0, 0.006, 0.010],
    ),
    (
        "RightEyeSquintOuter",
        15,
        [-0.048, 0.072, 0.080],
        [0.0, 0.006, 0.010],
    ),
    (
        "ForeheadCenter",
        15,
        [0.0, 0.118, 0.088],
        [0.0, 0.010, 0.010],
    ),
    (
        "LeftForeheadInner",
        15,
        [0.018, 0.116, 0.086],
        [0.0, 0.010, 0.010],
    ),
    (
        "LeftForeheadMid",
        15,
        [0.029, 0.114, 0.082],
        [0.0, 0.010, 0.010],
    ),
    (
        "LeftForeheadOuter",
        15,
        [0.040, 0.112, 0.078],
        [0.0, 0.010, 0.010],
    ),
    (
        "RightForeheadInner",
        15,
        [-0.018, 0.116, 0.086],
        [0.0, 0.010, 0.010],
    ),
    (
        "RightForeheadMid",
        15,
        [-0.029, 0.114, 0.082],
        [0.0, 0.010, 0.010],
    ),
    (
        "RightForeheadOuter",
        15,
        [-0.040, 0.112, 0.078],
        [0.0, 0.010, 0.010],
    ),
    (
        "LeftMasseter",
        15,
        [0.056, 0.032, 0.055],
        [0.008, 0.0, 0.010],
    ),
    (
        "RightMasseter",
        15,
        [-0.056, 0.032, 0.055],
        [-0.008, 0.0, 0.010],
    ),
    (
        "LeftTemple",
        15,
        [0.058, 0.088, 0.062],
        [0.006, 0.006, 0.008],
    ),
    (
        "RightTemple",
        15,
        [-0.058, 0.088, 0.062],
        [-0.006, 0.006, 0.008],
    ),
    (
        "LeftJawline",
        52,
        [0.048, -0.012, 0.058],
        [0.006, -0.006, 0.008],
    ),
    (
        "RightJawline",
        52,
        [-0.048, -0.012, 0.058],
        [-0.006, -0.006, 0.008],
    ),
];

pub const TRUNK_POSE_JOINTS: [usize; 8] = [0, 3, 6, 9, 12, 13, 14, 15];

#[derive(Debug, Clone, Copy)]
pub struct FingerProfile {
    pub name: &'static str,
    pub z: f64,
    pub x: f64,
    pub y: f64,
    pub lengths: [f64; 3],
    pub tip_ratio: f64,
}

/// Reference finger proportions in meters at unit torso scale (`scale = 1.0`).
pub const FINGER_PROFILE: [FingerProfile; 5] = [
    FingerProfile {
        name: "Thumb",
        z: 0.027,
        x: 0.025,
        y: 0.026,
        lengths: [0.042, 0.034, 0.026],
        tip_ratio: 0.76,
    },
    FingerProfile {
        name: "Index",
        z: 0.023,
        x: 0.091,
        y: -0.005,
        lengths: [0.037, 0.029, 0.028],
        tip_ratio: 0.97,
    },
    FingerProfile {
        name: "Middle",
        z: 0.0,
        x: 0.095,
        y: 0.0,
        lengths: [0.037, 0.030, 0.030],
        tip_ratio: 1.0,
    },
    FingerProfile {
        name: "Ring",
        z: -0.019,
        x: 0.091,
        y: 0.0,
        lengths: [0.032, 0.030, 0.026],
        tip_ratio: 0.89,
    },
    FingerProfile {
        name: "Pinky",
        z: -0.038,
        x: 0.081,
        y: -0.005,
        lengths: [0.036, 0.021, 0.021],
        tip_ratio: 1.01,
    },
];

/// Generic 2D/3D detected landmark point returned by vision models.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub confidence: f32,
}

impl Point {
    pub const fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            confidence: 0.0,
        }
    }

    pub fn new(x: f32, y: f32, z: f32, confidence: f32) -> Self {
        Self {
            x,
            y,
            z,
            confidence,
        }
    }

    pub fn xy(&self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    pub fn vec3(&self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
}

/// 2D bounding box in image pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub score: f32,
}

impl BoundingBox {
    pub fn from_xyxy(x1: f32, y1: f32, x2: f32, y2: f32, score: f32) -> Self {
        Self {
            x: x1,
            y: y1,
            width: (x2 - x1).max(0.0),
            height: (y2 - y1).max(0.0),
            score,
        }
    }

    pub fn center(&self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }
}

/// Complete 52-bone articulated pose frame in Y-up meters.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseFrame {
    pub frame_index: usize,
    pub timestamp: f64,
    pub root_pos: Vec3,
    pub local_rotations: [Mat3; BONE_COUNT],
    pub world_rotations: [Mat3; BONE_COUNT],
    pub world_positions: [Vec3; BONE_COUNT],
    pub confidence: f32,
    pub face_landmarks: Option<Vec<[f32; 3]>>,
    pub face_blendshapes: Option<Vec<(String, f32)>>,
}

impl PoseFrame {
    /// Builds a neutral T-pose frame on the given rig at `(timestamp, root_pos)`.
    pub fn neutral(rig: &MixamoRig, frame_index: usize, timestamp: f64, root_pos: Vec3) -> Self {
        let local_rotations = [Mat3::IDENTITY; BONE_COUNT];
        let (world_positions, world_rotations) = rig.fk(root_pos, &local_rotations);
        Self {
            frame_index,
            timestamp,
            root_pos,
            local_rotations,
            world_rotations,
            world_positions,
            confidence: 1.0,
            face_landmarks: None,
            face_blendshapes: None,
        }
    }

    /// Recomputes `world_positions` and `world_rotations` from `root_pos` and `local_rotations`.
    pub fn update_fk(&mut self, rig: &MixamoRig) {
        let (pos, rot) = rig.fk(self.root_pos, &self.local_rotations);
        self.world_positions = pos;
        self.world_rotations = rot;
    }

    /// Recomputes `local_rotations` and `world_positions` from desired `world_rotations`.
    pub fn set_from_world_rotations(
        &mut self,
        rig: &MixamoRig,
        world_rotations: &[Mat3; BONE_COUNT],
    ) {
        for j in 0..BONE_COUNT {
            let p = rig.parents[j];
            self.local_rotations[j] = if p < 0 {
                world_rotations[j]
            } else {
                world_rotations[p as usize].transpose() * world_rotations[j]
            };
        }
        self.update_fk(rig);
    }
}

/// Constructed 52-bone Mixamo/SMPL-X target rig in Y-up meters.
#[derive(Debug, Clone)]
pub struct MixamoRig {
    pub names: [String; BONE_COUNT],
    pub parents: [i32; BONE_COUNT],
    pub rest: [Vec3; BONE_COUNT],
    pub ends: [Vec3; BONE_COUNT],
    pub alignment: [Mat3; BODY_BONE_COUNT],
    pub scale: f32,
}

impl Default for MixamoRig {
    fn default() -> Self {
        Self::from_rest_22(&canonical_rest_22())
    }
}

impl MixamoRig {
    /// Constructs a canonical T-pose 52-bone rig from 22 actor body rest coordinates (meters).
    pub fn from_rest_22(source_rest: &[Vec3; BODY_BONE_COUNT]) -> Self {
        let rest: [DVec3; BODY_BONE_COUNT] = std::array::from_fn(|i| source_rest[i].as_dvec3());
        let mut target = rest;
        let mut alignment = [DMat3::IDENTITY; BODY_BONE_COUNT];

        for (parent, child, slope) in SPINE_PROFILE {
            let original = rest[child] - rest[parent];
            let direction = unit_dvec3(DVec3::new(0.0, 1.0, slope), DVec3::Y);
            target[child] = target[parent] + direction * original.length();
        }

        for collar in [13usize, 14] {
            target[collar] = target[9] + (rest[collar] - rest[9]);
        }
        for (collar, arm) in [(13usize, 16usize), (14usize, 17usize)] {
            target[arm] = target[collar] + (rest[arm] - rest[collar]);
        }

        for (upper, middle, end, _) in HINGES {
            let direction = if upper < 3 {
                DVec3::NEG_Y
            } else if upper == 16 {
                DVec3::X
            } else {
                DVec3::NEG_X
            };
            for (parent, child) in [(upper, middle), (middle, end)] {
                let original = rest[child] - rest[parent];
                target[child] = target[parent] + direction * original.length();
                alignment[parent] = align_dmat3(direction, original);
            }
            if upper < 3 {
                let toe = if end == 7 { 10 } else { 11 };
                target[toe] = target[end] + (rest[toe] - rest[end]);
            }
        }

        let h: f64 = [(0, 3), (3, 6), (6, 9), (9, 12)]
            .iter()
            .map(|&(a, b)| (rest[b] - rest[a]).length())
            .sum();
        let scale = (h / 0.49).max(0.4);

        let mut names_vec: Vec<String> = BODY_NAMES.iter().map(|s| (*s).to_string()).collect();
        let mut parents_vec: Vec<i32> = BODY_PARENTS.to_vec();
        let mut positions: Vec<DVec3> = target.to_vec();
        let mut ends_d = [DVec3::ZERO; BONE_COUNT];

        for &(side, hand, sign) in &[("Left", 20usize, 1.0_f64), ("Right", 21usize, -1.0_f64)] {
            for fp in &FINGER_PROFILE {
                let direction = if fp.name == "Thumb" {
                    unit_dvec3(DVec3::new(sign * 0.77, -0.45, 0.46), DVec3::X * sign)
                } else {
                    DVec3::new(sign, 0.0, 0.0)
                };
                let mut point = target[hand] + DVec3::new(sign * fp.x, fp.y, fp.z) * scale;
                let mut parent = hand;
                for (segment, &seg_len) in fp.lengths.iter().enumerate() {
                    let index = names_vec.len();
                    names_vec.push(format!("{side}Hand{}{}", fp.name, segment + 1));
                    parents_vec.push(parent as i32);
                    positions.push(point);
                    ends_d[index] = direction * (seg_len * scale);
                    parent = index;
                    point += direction * (seg_len * scale);
                }
            }
        }

        ends_d[15] = DVec3::new(0.0, 0.14 * scale, 0.0);
        ends_d[10] = DVec3::new(0.0, 0.0, 0.075 * scale);
        ends_d[11] = DVec3::new(0.0, 0.0, 0.075 * scale);

        for (name, parent, off, tip) in FACE_BONE_DEFS {
            let index = names_vec.len();
            names_vec.push(name.to_string());
            parents_vec.push(parent);
            positions.push(target[15] + DVec3::from_array(off) * scale);
            ends_d[index] = DVec3::from_array(tip) * scale;
        }

        Self {
            names: names_vec.try_into().expect("152 bone names"),
            parents: parents_vec.try_into().expect("152 parent indices"),
            rest: std::array::from_fn(|i| positions[i].as_vec3()),
            ends: std::array::from_fn(|i| ends_d[i].as_vec3()),
            alignment: std::array::from_fn(|i| alignment[i].as_mat3()),
            scale: scale as f32,
        }
    }

    /// Computes forward kinematics (`world_positions`, `world_rotations`) from `root_pos` and bone-local rotations.
    pub fn fk(
        &self,
        root_pos: Vec3,
        local: &[Mat3; BONE_COUNT],
    ) -> ([Vec3; BONE_COUNT], [Mat3; BONE_COUNT]) {
        let mut world_rot = *local;
        let mut world_pos = [Vec3::ZERO; BONE_COUNT];
        world_pos[0] = root_pos;
        for j in 1..BONE_COUNT {
            let p = self.parents[j] as usize;
            world_pos[j] = world_pos[p] + world_rot[p] * (self.rest[j] - self.rest[p]);
            world_rot[j] = world_rot[p] * local[j];
        }
        (world_pos, world_rot)
    }

    /// Computes bone world positions given already-resolved world bone orientations.
    pub fn points_from_world(
        &self,
        root_pos: Vec3,
        world_rot: &[Mat3; BONE_COUNT],
    ) -> [Vec3; BONE_COUNT] {
        let mut world_pos = [Vec3::ZERO; BONE_COUNT];
        world_pos[0] = root_pos;
        for j in 1..BONE_COUNT {
            let p = self.parents[j] as usize;
            world_pos[j] = world_pos[p] + world_rot[p] * (self.rest[j] - self.rest[p]);
        }
        world_pos
    }

    /// Returns the average child offset direction (or terminal end vector) for joint `j`.
    pub fn bone_direction(&self, j: usize) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut count = 0usize;
        for (c, &p) in self.parents.iter().enumerate() {
            if p == j as i32 {
                sum += self.rest[c];
                count += 1;
            }
        }
        let mut delta = if count > 0 {
            sum / (count as f32) - self.rest[j]
        } else {
            self.ends[j]
        };
        if delta.length() < 0.001 {
            delta += Vec3::new(0.0, 0.1, 0.0);
        }
        delta
    }

    /// Returns the anatomical sole offset vector relative to left/right ankle (`[7, 8]`) for foot contact tracking.
    pub fn sole_offsets(&self) -> [Vec3; 2] {
        [
            Vec3::new(
                0.0,
                self.rest[10].y - self.rest[7].y,
                (self.rest[10].z - self.rest[7].z) * 0.5,
            ),
            Vec3::new(
                0.0,
                self.rest[11].y - self.rest[8].y,
                (self.rest[11].z - self.rest[8].z) * 0.5,
            ),
        ]
    }
}

/// Canonical SMPL-X / Mixamo 22-joint T-pose coordinates in Y-up meters (spine height 0.49 m -> scale 1.0).
pub fn canonical_rest_22() -> [Vec3; BODY_BONE_COUNT] {
    [
        Vec3::new(0.0, 0.94, 0.0),    // 0  Hips
        Vec3::new(0.095, 0.87, 0.0),  // 1  LeftUpLeg
        Vec3::new(-0.095, 0.87, 0.0), // 2  RightUpLeg
        Vec3::new(0.0, 1.05, 0.0),    // 3  Spine
        Vec3::new(0.095, 0.47, 0.0),  // 4  LeftLeg
        Vec3::new(-0.095, 0.47, 0.0), // 5  RightLeg
        Vec3::new(0.0, 1.19, 0.0),    // 6  Spine1
        Vec3::new(0.095, 0.08, 0.0),  // 7  LeftFoot
        Vec3::new(-0.095, 0.08, 0.0), // 8  RightFoot
        Vec3::new(0.0, 1.33, 0.0),    // 9  Spine2
        Vec3::new(0.095, 0.0, 0.14),  // 10 LeftToeBase
        Vec3::new(-0.095, 0.0, 0.14), // 11 RightToeBase
        Vec3::new(0.0, 1.43, 0.0),    // 12 Neck
        Vec3::new(0.045, 1.38, 0.0),  // 13 LeftShoulder
        Vec3::new(-0.045, 1.38, 0.0), // 14 RightShoulder
        Vec3::new(0.0, 1.54, 0.0),    // 15 Head
        Vec3::new(0.17, 1.38, 0.0),   // 16 LeftArm
        Vec3::new(-0.17, 1.38, 0.0),  // 17 RightArm
        Vec3::new(0.45, 1.38, 0.0),   // 18 LeftForeArm
        Vec3::new(-0.45, 1.38, 0.0),  // 19 RightForeArm
        Vec3::new(0.70, 1.38, 0.0),   // 20 LeftHand
        Vec3::new(-0.70, 1.38, 0.0),  // 21 RightHand
    ]
}

pub fn unit_dvec3(v: DVec3, fallback: DVec3) -> DVec3 {
    let n = v.length();
    if n > 1e-10 {
        v / n
    } else {
        let fn_len = fallback.length();
        if fn_len > 1e-10 {
            fallback / fn_len
        } else {
            DVec3::Y
        }
    }
}

pub fn perpendicular_dvec3(vector: DVec3, direction: DVec3, fallback: DVec3) -> DVec3 {
    let mut projected = vector - direction * vector.dot(direction);
    if projected.length() < 1e-8 {
        projected = fallback - direction * fallback.dot(direction);
    }
    if projected.length() < 1e-8 {
        let abs = direction.abs();
        let basis = if abs.x <= abs.y && abs.x <= abs.z {
            DVec3::X
        } else if abs.y <= abs.z {
            DVec3::Y
        } else {
            DVec3::Z
        };
        projected = basis - direction * basis.dot(direction);
    }
    unit_dvec3(projected, DVec3::X)
}

/// Shortest proper rotation `R in SO(3)` mapping unit `a` onto unit `b` (deterministic at `-a`).
pub fn align_dmat3(a: DVec3, b: DVec3) -> DMat3 {
    let a = unit_dvec3(a, DVec3::Y);
    let b = unit_dvec3(b, DVec3::Y);
    let v = a.cross(b);
    let c = a.dot(b).clamp(-1.0, 1.0);
    if c < -1.0 + 1e-8 {
        let abs = a.abs();
        let basis = if abs.x <= abs.y && abs.x <= abs.z {
            DVec3::X
        } else if abs.y <= abs.z {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let axis = unit_dvec3(a.cross(basis), DVec3::X);
        return DMat3::from_axis_angle(axis, std::f64::consts::PI);
    }
    let skew = DMat3::from_cols(
        DVec3::new(0.0, v.z, -v.y),
        DVec3::new(-v.z, 0.0, v.x),
        DVec3::new(v.y, -v.x, 0.0),
    );
    DMat3::IDENTITY + skew + (skew * skew) / (1.0 + c).max(1e-10)
}

/// Shortest-arc zero-roll `+Y` reference frame matching `ref/mocap/bone_overlay.py::reference_frame`.
pub fn reference_frame(delta: DVec3) -> DMat3 {
    let d = unit_dvec3(delta, DVec3::Y);
    let transverse = d.x.hypot(d.z);
    if transverse <= 2.5e-4 && d.y < 0.0 {
        return DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0));
    }
    if transverse < 1e-12 {
        return DMat3::IDENTITY;
    }
    let axis = DVec3::new(d.z, 0.0, -d.x) / transverse;
    let angle = transverse.atan2(d.y);
    DMat3::from_axis_angle(axis, angle)
}

/// Orthogonal Procrustes / Horn quaternion solver for proper rigid rotation `R * reference_i ≈ desired_i`.
pub fn fit_frame(reference: &[DVec3], desired: &[DVec3]) -> DMat3 {
    debug_assert_eq!(reference.len(), desired.len());
    // Cross-covariance C = sum_k desired[k] * reference[k]^T (so tr(R^T C) is maximized).
    let mut c = [[0.0_f64; 3]; 3];
    for (p, q) in reference.iter().zip(desired.iter()) {
        let p_arr = p.to_array();
        let q_arr = q.to_array();
        for i in 0..3 {
            for j in 0..3 {
                c[i][j] += q_arr[i] * p_arr[j];
            }
        }
    }
    // Davenport K-matrix matching Horn (1987) for R(q) * p ≈ q:
    let (sxx, sxy, sxz) = (c[0][0], c[1][0], c[2][0]);
    let (syx, syy, syz) = (c[0][1], c[1][1], c[2][1]);
    let (szx, szy, szz) = (c[0][2], c[1][2], c[2][2]);
    let mut k = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    // 25 Jacobi sweeps converge a 4x4 symmetric matrix to machine precision.
    for _ in 0..25 {
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = k[p][q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let tau = (k[q][q] - k[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c_rot = 1.0 / (1.0 + t * t).sqrt();
                let s_rot = t * c_rot;
                let app = k[p][p];
                let aqq = k[q][q];
                k[p][p] = app - t * apq;
                k[q][q] = aqq + t * apq;
                k[p][q] = 0.0;
                k[q][p] = 0.0;
                for r in 0..4 {
                    if r != p && r != q {
                        let krp = k[r][p];
                        let krq = k[r][q];
                        k[r][p] = c_rot * krp - s_rot * krq;
                        k[p][r] = k[r][p];
                        k[r][q] = s_rot * krp + c_rot * krq;
                        k[q][r] = k[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c_rot * vrp - s_rot * vrq;
                    v[r][q] = s_rot * vrp + c_rot * vrq;
                }
            }
        }
    }
    let best = (0..4)
        .max_by(|&a, &b| k[a][a].total_cmp(&k[b][b]))
        .unwrap_or(0);
    let q = glam::DQuat::from_xyzw(v[1][best], v[2][best], v[3][best], v[0][best]).normalize();
    DMat3::from_quat(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mixamo_bone_hierarchy_and_scale() {
        let rig = MixamoRig::default();
        assert_eq!(rig.names.len(), BONE_COUNT);
        assert_eq!(rig.names[0], "Hips");
        assert_eq!(rig.parents[0], -1);
        assert_eq!(rig.names[21], "RightHand");
        assert_eq!(rig.names[22], "LeftHandThumb1");
        assert_eq!(rig.names[51], "RightHandPinky3");
        assert_eq!(rig.names[52], "Jaw");
        assert_eq!(rig.names[151], "RightJawline");
        for (j, &parent) in rig.parents.iter().enumerate().skip(1) {
            assert!(parent >= 0 && (parent as usize) < j);
        }
        assert!((rig.scale - 1.0).abs() < 1e-3);
        assert!((Y_TO_Z.determinant() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_align_reference_frame_and_fit_frame() {
        let a = DVec3::new(0.2, 0.9, -0.3).normalize();
        let b = DVec3::new(-0.4, 0.5, 0.7).normalize();
        let r = align_dmat3(a, b);
        assert!((r * a - b).length() < 1e-9);
        assert!((r.determinant() - 1.0).abs() < 1e-9);

        let r_anti = align_dmat3(DVec3::Y, DVec3::NEG_Y);
        assert!((r_anti * DVec3::Y - DVec3::NEG_Y).length() < 1e-9);
        assert!((r_anti.determinant() - 1.0).abs() < 1e-9);

        let rf = reference_frame(b);
        assert!((rf * DVec3::Y - b).length() < 1e-9);
        let rf_neg = reference_frame(DVec3::NEG_Y);
        assert!((rf_neg - DMat3::from_diagonal(DVec3::new(-1.0, -1.0, 1.0)))
            .abs_diff_eq(DMat3::ZERO, 1e-9));

        let true_rot = DMat3::from_euler(glam::EulerRot::ZYX, 0.4, -0.7, 0.9);
        let refs = [DVec3::X, DVec3::Y, DVec3::Z];
        let desired = [true_rot * refs[0], true_rot * refs[1], true_rot * refs[2]];
        let est = fit_frame(&refs, &desired);
        assert!(est.abs_diff_eq(true_rot, 1e-6));
    }
}
