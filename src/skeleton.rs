//! Canonical 154-bone Auto-Rig Pro body/hand + 100-bone facial skeleton, FK kinematics,
//! and geometric primitives matching `assets/skeleton_dummy.fbx`.
//!
//! All coordinates use right-handed Y-up meters (X = actor left, Y = up, Z = forward)
//! before export conversion via [`Y_TO_Z`].

use glam::{DMat3, DVec3, Mat3, Vec2, Vec3};
use serde::{Deserialize, Serialize};

pub const BODY_BONE_COUNT: usize = 24;
pub const FACE_BONE_COUNT: usize = 100;
pub const BONE_COUNT: usize = 154;
pub const FBX_TIME_UNIT: i64 = 46_186_158_000;

/// Canonical Auto-Rig Pro body, hand, and facial block indices within the 154-bone rig.
pub mod bone {
    pub const ROOT: usize = 0;
    pub const L_THIGH: usize = 1;
    pub const R_THIGH: usize = 2;
    pub const SPINE1: usize = 3;
    pub const L_LEG: usize = 4;
    pub const R_LEG: usize = 5;
    pub const SPINE2: usize = 6;
    pub const L_FOOT: usize = 7;
    pub const R_FOOT: usize = 8;
    pub const SPINE3: usize = 9;
    pub const L_TOE: usize = 10;
    pub const R_TOE: usize = 11;
    pub const SPINE4: usize = 12;
    pub const SPINE5: usize = 13;
    pub const NECK: usize = 14;
    pub const L_SHOULDER: usize = 15;
    pub const R_SHOULDER: usize = 16;
    pub const HEAD: usize = 17;
    pub const L_ARM: usize = 18;
    pub const R_ARM: usize = 19;
    pub const L_FOREARM: usize = 20;
    pub const R_FOREARM: usize = 21;
    pub const L_HAND: usize = 22;
    pub const R_HAND: usize = 23;
    pub const L_FINGERS: usize = 24;
    pub const L_MIDDLE1: usize = 30;
    pub const R_FINGERS: usize = 39;
    pub const R_MIDDLE1: usize = 45;
    pub const FACE_START: usize = 54;
}

/// Proper right-handed basis rotation converting Y-up `(x, y, z)` to Blender Z-up `(x, -z, y)`.
pub const Y_TO_Z: Mat3 = Mat3::from_cols(
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
    Vec3::new(0.0, -1.0, 0.0),
);

pub const BODY_NAMES: [&str; BODY_BONE_COUNT] = [
    "root.x",
    "thigh_fk.l",
    "thigh_fk.r",
    "spine_01.x",
    "leg_fk.l",
    "leg_fk.r",
    "spine_02.x",
    "foot_fk.l",
    "foot_fk.r",
    "spine_03.x",
    "toes_01.l",
    "toes_01.r",
    "spine_04.x",
    "spine_05.x",
    "neck.x",
    "shoulder.l",
    "shoulder.r",
    "head.x",
    "arm_fk.l",
    "arm_fk.r",
    "forearm_fk.l",
    "forearm_fk.r",
    "hand.l",
    "hand.r",
];

pub const BODY_PARENTS: [i32; BODY_BONE_COUNT] = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 13, 13, 14, 15, 16, 18, 19, 20, 21,
];

/// Hinge tuples `(upper, middle, end, local_hinge_axis)` for knees and elbows.
pub const HINGES: [(usize, usize, usize, Vec3); 4] = [
    (bone::L_THIGH, bone::L_LEG, bone::L_FOOT, Vec3::X),
    (bone::R_THIGH, bone::R_LEG, bone::R_FOOT, Vec3::X),
    (bone::L_ARM, bone::L_FOREARM, bone::L_HAND, Vec3::NEG_Y),
    (bone::R_ARM, bone::R_FOREARM, bone::R_HAND, Vec3::Y),
];

/// Sagittal spine slopes `(parent, child, z_slope)` matching `assets/skeleton_dummy.fbx`.
pub const SPINE_PROFILE: [(usize, usize, f64); 6] = [
    (bone::SPINE1, bone::SPINE2, -0.069),
    (bone::SPINE2, bone::SPINE3, -0.169),
    (bone::SPINE3, bone::SPINE4, -0.116),
    (bone::SPINE4, bone::SPINE5, 0.039),
    (bone::SPINE5, bone::NECK, 0.174),
    (bone::NECK, bone::HEAD, 0.386),
];

/// Formats an Auto-Rig Pro finger segment bone name (`thumb1.l`, `c_thumb2.l`, `c_thumb3.l`).
pub fn finger_bone_name(finger: &str, segment: usize, side_suffix: &str) -> String {
    let f = finger.to_ascii_lowercase();
    if segment == 0 {
        format!("{f}1.{side_suffix}")
    } else {
        format!("c_{f}{}.{side_suffix}", segment + 1)
    }
}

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

/// Reference Auto-Rig Pro finger proportions in meters at unit torso scale (`scale = 1.0`, matching `assets/skeleton_dummy.fbx`).
pub const FINGER_PROFILE: [FingerProfile; 5] = [
    FingerProfile {
        name: "thumb",
        z: 0.044,
        x: 0.041,
        y: 0.042,
        lengths: [0.073, 0.046, 0.034],
        tip_ratio: 0.76,
    },
    FingerProfile {
        name: "index",
        z: 0.037,
        x: 0.148,
        y: -0.008,
        lengths: [0.050, 0.040, 0.036],
        tip_ratio: 0.97,
    },
    FingerProfile {
        name: "middle",
        z: 0.0,
        x: 0.155,
        y: 0.0,
        lengths: [0.047, 0.033, 0.032],
        tip_ratio: 1.0,
    },
    FingerProfile {
        name: "ring",
        z: -0.031,
        x: 0.148,
        y: 0.0,
        lengths: [0.034, 0.031, 0.027],
        tip_ratio: 0.89,
    },
    FingerProfile {
        name: "pinky",
        z: -0.062,
        x: 0.132,
        y: -0.008,
        lengths: [0.049, 0.038, 0.033],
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

        target[bone::SPINE1] = target[bone::ROOT] + (rest[bone::SPINE1] - rest[bone::ROOT]);
        for (parent, child, slope) in SPINE_PROFILE {
            let original = rest[child] - rest[parent];
            let direction = unit_dvec3(DVec3::new(0.0, 1.0, slope), DVec3::Y);
            target[child] = target[parent] + direction * original.length();
        }

        for collar in [bone::L_SHOULDER, bone::R_SHOULDER] {
            target[collar] = target[bone::SPINE5] + (rest[collar] - rest[bone::SPINE5]);
        }
        for (collar, arm) in [(bone::L_SHOULDER, bone::L_ARM), (bone::R_SHOULDER, bone::R_ARM)] {
            target[arm] = target[collar] + (rest[arm] - rest[collar]);
        }

        for (upper, middle, end, _) in HINGES {
            let direction = if upper == bone::L_THIGH || upper == bone::R_THIGH {
                DVec3::NEG_Y
            } else if upper == bone::L_ARM {
                DVec3::X
            } else {
                DVec3::NEG_X
            };
            for (parent, child) in [(upper, middle), (middle, end)] {
                let original = rest[child] - rest[parent];
                target[child] = target[parent] + direction * original.length();
                alignment[parent] = align_dmat3(direction, original);
            }
            if upper == bone::L_THIGH || upper == bone::R_THIGH {
                let toe = if end == bone::L_FOOT {
                    bone::L_TOE
                } else {
                    bone::R_TOE
                };
                target[toe] = target[end] + (rest[toe] - rest[end]);
            }
        }

        let h: f64 = SPINE_PROFILE
            .iter()
            .take(5)
            .map(|&(a, b, _)| (rest[b] - rest[a]).length())
            .sum();
        let scale = (h / 0.5251).max(0.4);

        let mut names_vec: Vec<String> = BODY_NAMES.iter().map(|s| (*s).to_string()).collect();
        let mut parents_vec: Vec<i32> = BODY_PARENTS.to_vec();
        let mut positions: Vec<DVec3> = target.to_vec();
        let mut ends_d = [DVec3::ZERO; BONE_COUNT];

        for &(side_suffix, hand, sign) in &[
            ("l", bone::L_HAND, 1.0_f64),
            ("r", bone::R_HAND, -1.0_f64),
        ] {
            for fp in &FINGER_PROFILE {
                let direction = if fp.name == "thumb" {
                    unit_dvec3(DVec3::new(sign * 0.77, -0.45, 0.46), DVec3::X * sign)
                } else {
                    DVec3::new(sign, 0.0, 0.0)
                };
                let mut point = target[hand] + DVec3::new(sign * fp.x, fp.y, fp.z) * scale;
                let mut parent = hand;
                for (segment, &seg_len) in fp.lengths.iter().enumerate() {
                    let index = names_vec.len();
                    names_vec.push(finger_bone_name(fp.name, segment, side_suffix));
                    parents_vec.push(parent as i32);
                    positions.push(point);
                    ends_d[index] = direction * (seg_len * scale);
                    parent = index;
                    point += direction * (seg_len * scale);
                }
            }
        }

        ends_d[bone::HEAD] = DVec3::new(0.0, 0.1965 * scale, 0.0);
        ends_d[bone::L_TOE] = DVec3::new(0.0, 0.0, 0.089 * scale);
        ends_d[bone::R_TOE] = DVec3::new(0.0, 0.0, 0.089 * scale);

        for (name, parent, off, tip) in FACE_BONE_DEFS {
            let index = names_vec.len();
            let mapped_parent = if parent == 15 {
                bone::HEAD as i32
            } else {
                parent - 52 + bone::FACE_START as i32
            };
            names_vec.push(name.to_string());
            parents_vec.push(mapped_parent);
            positions.push(target[bone::HEAD] + DVec3::from_array(off) * scale);
            ends_d[index] = DVec3::from_array(tip) * scale;
        }

        Self {
            names: names_vec.try_into().expect("154 bone names"),
            parents: parents_vec.try_into().expect("154 parent indices"),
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

    /// Returns the anatomical sole offset vector relative to left/right ankle (`L_FOOT`/`R_FOOT`) for foot contact tracking.
    pub fn sole_offsets(&self) -> [Vec3; 2] {
        [
            Vec3::new(
                0.0,
                self.rest[bone::L_TOE].y - self.rest[bone::L_FOOT].y,
                (self.rest[bone::L_TOE].z - self.rest[bone::L_FOOT].z) * 0.5,
            ),
            Vec3::new(
                0.0,
                self.rest[bone::R_TOE].y - self.rest[bone::R_FOOT].y,
                (self.rest[bone::R_TOE].z - self.rest[bone::R_FOOT].z) * 0.5,
            ),
        ]
    }
}

/// Canonical Auto-Rig Pro 24-joint coordinates in Y-up meters extracted from `assets/skeleton_dummy.fbx`.
pub fn canonical_rest_22() -> [Vec3; BODY_BONE_COUNT] {
    [
        Vec3::new(0.0, 1.2350, 0.0047),    // 0  root.x
        Vec3::new(0.1379, 0.8456, 0.0047), // 1  thigh_fk.l
        Vec3::new(-0.1379, 0.8456, 0.0047), // 2  thigh_fk.r
        Vec3::new(0.0, 1.2350, 0.0029),    // 3  spine_01.x
        Vec3::new(0.1621, 0.5352, 0.0257), // 4  leg_fk.l
        Vec3::new(-0.1621, 0.5352, 0.0257), // 5  leg_fk.r
        Vec3::new(0.0, 1.3348, -0.0040),   // 6  spine_02.x
        Vec3::new(0.1951, 0.1475, -0.0506), // 7  foot_fk.l
        Vec3::new(-0.1951, 0.1475, -0.0506), // 8  foot_fk.r
        Vec3::new(0.0, 1.4333, -0.0206),   // 9  spine_03.x
        Vec3::new(0.1981, 0.0240, 0.1004), // 10 toes_01.l
        Vec3::new(-0.1981, 0.0240, 0.1004), // 11 toes_01.r
        Vec3::new(0.0, 1.5323, -0.0321),   // 12 spine_04.x
        Vec3::new(0.0, 1.6322, -0.0282),   // 13 spine_05.x
        Vec3::new(0.0, 1.7559, -0.0067),   // 14 neck.x
        Vec3::new(0.0602, 1.6400, -0.0770), // 15 shoulder.l
        Vec3::new(-0.0602, 1.6400, -0.0770), // 16 shoulder.r
        Vec3::new(0.0, 1.7686, -0.0018),   // 17 head.x
        Vec3::new(0.2406, 1.6400, -0.0770), // 18 arm_fk.l
        Vec3::new(-0.2406, 1.6400, -0.0770), // 19 arm_fk.r
        Vec3::new(0.4308, 1.3756, -0.1034), // 20 forearm_fk.l
        Vec3::new(-0.4338, 1.3788, -0.1034), // 21 forearm_fk.r
        Vec3::new(0.6117, 1.2397, 0.0277), // 22 hand.l
        Vec3::new(-0.6117, 1.2397, 0.0277), // 23 hand.r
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
        assert_eq!(rig.names[bone::ROOT], "root.x");
        assert_eq!(rig.parents[bone::ROOT], -1);
        assert_eq!(rig.names[bone::R_HAND], "hand.r");
        assert_eq!(rig.names[bone::L_FINGERS], "thumb1.l");
        assert_eq!(rig.names[bone::FACE_START - 1], "c_pinky3.r");
        assert_eq!(rig.names[bone::FACE_START], "Jaw");
        assert_eq!(rig.names[BONE_COUNT - 1], "RightJawline");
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
