# 154-Bone Rig, Biomechanical Solvers & Binary FBX 7.4 Specification

---

## 1. Coordinate Systems & Scale

| Stage | Basis & Units | Details |
| :--- | :--- | :--- |
| **Internal Kinematics (`src/skeleton.rs`, `src/solver/`)** | Right-handed **Y-up meters** | `+X` = actor left, `+Y` = up, `+Z` = forward (`det = +1`). |
| **MediaPipe World Input (`src/solver/body_constraints.rs`)** | Image-aligned metric `(x, y, z)` | Converted cleanly via `(x, -y, -z)` (`det = +1`) so `+X` stays actor left and `+Y` stays up. |
| **Blender Live Stream (`Y_TO_Z`)** | Right-handed **Z-up meters** | `Y_TO_Z * (x, y, z) = (x, -z, y)` (`det = +1`), matching Blender viewport axes. |
| **Binary FBX 7.4 (`src/export/fbx.rs`)** | FBX **Y-up** with `UnitScaleFactor = 100.0` | Stores meters in `GlobalSettings` with `UpAxis=1, FrontAxis=2, CoordAxis=0, UnitScaleFactor=100.0`. |

---

## 2. Canonical 154-Bone Auto-Rig Pro + Face Hierarchy (`src/skeleton.rs`)

`MixamoRig` (with `bone::*` indices) models `BONE_COUNT = 154` joints (`24` Auto-Rig Pro body joints matching `assets/skeleton_dummy.fbx` + `30` finger phalanges + `100` face bones `FACE_BONE_DEFS`). Torso scale is normalized as `scale = max(0.4, trunk_sum / 0.5251)` where `trunk_sum` sums `(spine_01.x .. spine_05.x .. neck.x)`.

### Body Bones (`BODY_NAMES`, indices `0..=23`)
| Index | Bone | Parent |
| :---: | :--- | :--- |
| `0` | `root.x` | `-1` (root) |
| `1, 2` | `thigh_fk.l`, `thigh_fk.r` | `0` (`root.x`) |
| `3` | `spine_01.x` | `0` (`root.x`) |
| `4, 5` | `leg_fk.l`, `leg_fk.r` | `1, 2` |
| `6` | `spine_02.x` | `3` (`spine_01.x`) |
| `7, 8` | `foot_fk.l`, `foot_fk.r` | `4, 5` |
| `9` | `spine_03.x` | `6` (`spine_02.x`) |
| `10, 11` | `toes_01.l`, `toes_01.r` | `7, 8` |
| `12` | `spine_04.x` | `9` (`spine_03.x`) |
| `13` | `spine_05.x` | `12` (`spine_04.x`) |
| `14` | `neck.x` | `13` (`spine_05.x`) |
| `15, 16` | `shoulder.l`, `shoulder.r` | `13` (`spine_05.x`) |
| `17` | `head.x` | `14` (`neck.x`) |
| `18, 19` | `arm_fk.l`, `arm_fk.r` | `15, 16` |
| `20, 21` | `forearm_fk.l`, `forearm_fk.r` | `18, 19` |
| `22, 23` | `hand.l`, `hand.r` | `20, 21` |

### Finger Bones (`24..=53`)
- **Left Hand (`24..=38`)** parented to `22` (`hand.l`): `{thumb,index,middle,ring,pinky}1.l`, `c_{finger}2.l`, `c_{finger}3.l`
- **Right Hand (`39..=53`)** parented to `23` (`hand.r`): `{thumb,index,middle,ring,pinky}1.r`, `c_{finger}2.r`, `c_{finger}3.r`
- Terminal end vectors: `ends[head.x] = [0, 0.1965*scale, 0]`, `ends[toes_01.{l,r}] = [0, 0, 0.089*scale]`, and `FINGER_PROFILE` lengths in meters.

---

## 3. Pose Retargeting & Constraint Solvers (`src/solver/`)

### Rigid Torso & Limb Solving (`PoseRetargeter`, `HingeSolver`)
1. **Pelvis & Thorax Fitting**: Uses `fit_frame` (exact Horn quaternion Procrustes in `f64`) on hip/shoulder/spine vectors and quaternion `slerp` across `spine_01.x`..`spine_05.x` (`0.15, 0.35, 0.60, 0.85, 1.0`).
2. **2-Bone Hinge Constraints (`HINGES`)**:
   - Tuples: `(1, 4, 7, +X)`, `(2, 5, 8, +X)`, `(18, 20, 22, -Y)`, `(19, 21, 23, +Y)`.
   - Law-of-cosines triangle reconstruction in the transported bend plane prevents axial twist on knees and elbows and enforces `[2°, 150°]` knee and `[5°, 155°]` elbow flexion bounds.
3. **30-DOF Hand Solver (`apply_hand_landmarks`)**:
   - Fits wrist orientation (`hand.l` / `hand.r`) via `fit_frame` from palm landmarks (`0 -> 9` and `17 -> 5`), then aligns each finger phalanx segment (`1..3`) sequentially along observed directions via `align_dmat3`.

### Causal `SO(3)` 1-Euro Filter (`PoseTemporalFilter`)
- Maps `--filter-strength s` (`1.0..=100.0`, default `50.0`) to cutoff divisor `scale = 2^((s - 50) / 25)`.
- Smooths all `154` local rotations on `SO(3)` via axis-angle geodesic `log` / `exp` (`min_cutoff = 1.2`, `beta = 0.65`, `max_cutoff = 8.0`) and `root.x` translation (`beta = 4.0`).

### Causal Live Foot Lock (`LiveFootLock`)
- **Contact Hysteresis** (meters): Locks when sole height `-0.06 < y < 0.045` and filtered speed `< 0.18 m/s` continuously for `0.075s`; unlocks when `y > 0.065`, speed `> 0.30 m/s`, or drift `> 0.12 m`.
- **Inertialization & Pelvis Spring**: Transitions over `0.16s` cubic Hermite curves, drops pelvis smoothly with critically damped spring (`omega = 12.0`, capped at `-0.04 m`), and applies smooth 2-bone analytical leg IK (`tau = 0.05s`).

---

## 4. Binary FBX 7.4 Export Layout (`src/export/fbx.rs`, `src/export/coords.rs`)

- **Header & Settings**: `Kaydara FBX Binary  \0\x1a\0` v`7400`, `FBX_TIME_UNIT = 46_186_158_000`, `TimeMode = 14`, `CustomFrameRate = fps`.
- **Armature Hierarchy**:
  - `Model` `900` (`Null`, `KinaraAnimation`)
  - `154` `LimbNode`s (`1000 + j`) + `NodeAttribute`s (`2000 + j`) carrying `Lcl Translation`, `Lcl Rotation (0,0,0)`, `Lcl Scaling (1,1,1)`, `PreRotation`, `RotationActive = 1 (INT32)`, `RotationOrder = 0 (XYZ)`, `InheritType = 1`
  - `13` terminal `_end` `LimbNode`s (`3000 + j`) for leaf bones (`head.x`, `toes_01.l`, `toes_01.r`, and the `10` distal finger tips)
  - `Pose` `5000` (`BindPose`) with `155` `PoseNode` 4x4 matrices
- **Animation Curves**:
  - Only `root.x` (`j == 0`) receives `Lcl Translation` curves.
  - All `154` bones receive `Lcl Rotation` XYZ degree curves unwrapped across frames via `continuous_angles`.
