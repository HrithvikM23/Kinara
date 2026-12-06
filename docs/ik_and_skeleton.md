# 152-Bone Rig, Biomechanical Solvers & Binary FBX 7.4 Specification

---

## 1. Coordinate Systems & Scale

| Stage | Basis & Units | Details |
| :--- | :--- | :--- |
| **Internal Kinematics (`src/skeleton.rs`, `src/solver/`)** | Right-handed **Y-up meters** | `+X` = actor left, `+Y` = up, `+Z` = forward (`det = +1`). |
| **MediaPipe World Input (`src/solver/body_constraints.rs`)** | Image-aligned metric `(x, y, z)` | Converted cleanly via `(x, -y, -z)` (`det = +1`) so `+X` stays actor left and `+Y` stays up. |
| **Blender Live Stream (`Y_TO_Z`)** | Right-handed **Z-up meters** | `Y_TO_Z * (x, y, z) = (x, -z, y)` (`det = +1`), matching Blender viewport axes. |
| **Binary FBX 7.4 (`src/export/fbx.rs`)** | FBX **Y-up** with `UnitScaleFactor = 100.0` | Stores meters in `GlobalSettings` with `UpAxis=1, FrontAxis=2, CoordAxis=0, UnitScaleFactor=100.0`. |

---

## 2. Canonical 152-Bone Mixamo/SMPL-X + Face Hierarchy (`src/skeleton.rs`)

`MixamoRig` models `BONE_COUNT = 152` joints (`22` body joints + `30` finger phalanges + `100` face bones `FACE_BONE_DEFS`). Torso scale is normalized as `scale = max(0.4, spine_sum / 0.49)` where `spine_sum` sums segments `(0,3) + (3,6) + (6,9) + (9,12)`.

### Body Bones (`BODY_NAMES`, indices `0..=21`)
| Index | Bone | Parent |
| :---: | :--- | :--- |
| `0` | `Hips` | `-1` (root) |
| `1, 2` | `LeftUpLeg`, `RightUpLeg` | `0` (`Hips`) |
| `3` | `Spine` | `0` (`Hips`) |
| `4, 5` | `LeftLeg`, `RightLeg` | `1, 2` |
| `6` | `Spine1` | `3` (`Spine`) |
| `7, 8` | `LeftFoot`, `RightFoot` | `4, 5` |
| `9` | `Spine2` | `6` (`Spine1`) |
| `10, 11` | `LeftToeBase`, `RightToeBase` | `7, 8` |
| `12` | `Neck` | `9` (`Spine2`) |
| `13, 14` | `LeftShoulder`, `RightShoulder` | `9` (`Spine2`) |
| `15` | `Head` | `12` (`Neck`) |
| `16, 17` | `LeftArm`, `RightArm` | `13, 14` |
| `18, 19` | `LeftForeArm`, `RightForeArm` | `16, 17` |
| `20, 21` | `LeftHand`, `RightHand` | `18, 19` |

### Finger Bones (`22..=51`)
- **Left Hand (`22..=36`)** parented to `20` (`LeftHand`): `LeftHand{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`
- **Right Hand (`37..=51`)** parented to `21` (`RightHand`): `RightHand{Thumb,Index,Middle,Ring,Pinky}{1,2,3}`
- Terminal end vectors: `ends[15] = [0, 0.14*scale, 0]`, `ends[10] = ends[11] = [0, 0, 0.075*scale]`, and `FINGER_PROFILE` lengths in meters.

---

## 3. Pose Retargeting & Constraint Solvers (`src/solver/`)

### Rigid Torso & Limb Solving (`PoseRetargeter`, `HingeSolver`)
1. **Pelvis & Thorax Fitting**: Uses `fit_frame` (exact Horn quaternion Procrustes in `f64`) on hip/shoulder/spine vectors and quaternion `slerp` across `Spine` (`0.35`), `Spine1` (`0.70`), and `Spine2` (`1.0`).
2. **2-Bone Hinge Constraints (`HINGES`)**:
   - Tuples: `(1, 4, 7, +X)`, `(2, 5, 8, +X)`, `(16, 18, 20, -Y)`, `(17, 19, 21, +Y)`.
   - Law-of-cosines triangle reconstruction in the transported bend plane prevents axial twist on knees and elbows and enforces a `160°` maximum knee extension limit.
3. **30-DOF Hand Solver (`apply_hand_landmarks`)**:
   - Fits wrist orientation (`LeftHand` / `RightHand`) via `fit_frame` from palm landmarks (`0 -> 9` and `17 -> 5`), then aligns each finger phalanx segment (`1..3`) sequentially along observed directions via `align_dmat3`.

### Causal `SO(3)` 1-Euro Filter (`PoseTemporalFilter`)
- Maps `--filter-strength s` (`1.0..=100.0`, default `50.0`) to cutoff divisor `scale = 2^((s - 50) / 25)`.
- Smooths all `52` local rotations on `SO(3)` via axis-angle geodesic `log` / `exp` (`min_cutoff = 1.2`, `beta = 0.65`, `max_cutoff = 8.0`) and `Hips` translation (`beta = 4.0`).

### Causal Live Foot Lock (`LiveFootLock`)
- **Contact Hysteresis** (meters): Locks when sole height `-0.06 < y < 0.045` and filtered speed `< 0.18 m/s` continuously for `0.075s`; unlocks when `y > 0.065`, speed `> 0.30 m/s`, or drift `> 0.12 m`.
- **Inertialization & Pelvis Spring**: Transitions over `0.16s` cubic Hermite curves, drops pelvis smoothly with critically damped spring (`omega = 12.0`, capped at `-0.04 m`), and applies smooth 2-bone analytical leg IK (`tau = 0.05s`).

---

## 4. Binary FBX 7.4 Export Layout (`src/export/fbx.rs`, `src/export/coords.rs`)

- **Header & Settings**: `Kaydara FBX Binary  \0\x1a\0` v`7400`, `FBX_TIME_UNIT = 46_186_158_000`, `TimeMode = 14`, `CustomFrameRate = fps`.
- **Armature Hierarchy**:
  - `Model` `900` (`Null`, `KinaraAnimation`)
  - `52` `LimbNode`s (`1000 + j`) + `NodeAttribute`s (`2000 + j`) carrying `Lcl Translation`, `Lcl Rotation (0,0,0)`, `Lcl Scaling (1,1,1)`, `PreRotation`, `RotationActive = 1 (INT32)`, `RotationOrder = 0 (XYZ)`, `InheritType = 1`
  - `13` terminal `_end` `LimbNode`s (`3000 + j`) for leaf bones (`Head`, `LeftToeBase`, `RightToeBase`, and the `10` distal finger tips)
  - `Pose` `5000` (`BindPose`) with `53` `PoseNode` 4x4 matrices
- **Animation Curves**:
  - Only `Hips` (`j == 0`) receives `Lcl Translation` curves.
  - All `52` bones receive `Lcl Rotation` XYZ degree curves unwrapped across frames via `continuous_angles`.
