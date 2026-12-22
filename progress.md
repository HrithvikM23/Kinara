# Kinara Rust Rewrite: Implementation Progress & Function Ledger

This document tracks the systematic porting of Kinara from Python to native Rust. Every function, struct, and algorithmic component requiring implementation is indexed below with its target Rust signature, responsibilities, and completion status.

---

## Progress Overview

| Subsystem | Module Path | Status | Notes |
| :--- | :--- | :--- | :--- |
| **1. Video Ingestion & IO** | `src/video/` | 🟢 Completed | FFmpeg, image/dir, webcam, synthetic sources |
| **2. Inference & JIT Models** | `src/inference/` | 🟢 Completed | RTMPose, MediaPipe, HMR IPC, JIT downloader + cache status |
| **3. Skeleton (152-Bone)** | `src/skeleton.rs` | 🟢 Completed | 52 Mixamo/SMPL-X + 100 face bones, Y-up meters |
| **4. Biomechanical IK & Filters** | `src/solver/` | 🟢 Completed | Body/hand/head IK, SO(3) 1-Euro, Live & Offline FootLock |
| **5. Multi-Person Tracking** | `src/inference/models.rs` | 🟢 Completed | IoU `SimpleTracker` + multi-actor CLI export & streaming |
| **6. Export Engine (FBX/BVH/JSON)** | `src/export/` | 🟢 Completed | Binary FBX 7.4, BVH, Canonical JSON v2 |
| **7. Blender Live Stream & Addon** | `src/network/`, `blender_addon/` | 🟢 Completed | TCP 49168, `MAX_BONES=256` (152-bone), Action baking |
| **8. Desktop Studio UI** | `src/ui/` | 🟢 Active (External) | Managed separately |

---

## 1. Video Ingestion & IO (`src/video/`)

- [x] `VideoInputSource::open(path_or_dev: &str, fps: Option<f64>) -> Result<Self>`
  - *Ref*: `camera/capture.py:VideoInputSource.__init__`
  - *Description*: Opens camera device or video file using hardware decoders (DirectShow / V4L2); validates FPS and dimensions.
  - *Signature*: `pub fn open(src: &str, fps: Option<f64>) -> anyhow::Result<Self>`

- [x] `VideoInputSource::read_frame(&mut self) -> Result<Option<RgbImage>>`
  - *Ref*: `camera/capture.py:VideoInputSource.read`
  - *Description*: Decodes next frame into contiguous raw sRGB pixel buffer; reuses heap buffers across iterations.
  - *Signature*: `pub fn read_frame(&mut self) -> anyhow::Result<Option<image::RgbImage>>`

- [x] `VideoInputSource::seek_frame(&mut self, frame_index: usize) -> Result<()>`
  - *Ref*: `camera/capture.py`
  - *Description*: Seeks to a specific frame timestamp for parallel chunk decoding.
  - *Signature*: `pub fn seek_frame(&mut self, index: usize) -> anyhow::Result<()>`

- [x] `VideoOutputWriter::new(path: &Path, w: u32, h: u32, fps: f64) -> Result<Self>`
  - *Ref*: `camera/capture.py:VideoOutputWriter.__init__`
  - *Description*: Initializes H.264/NVENC video encoder stream for MP4 output.
  - *Signature*: `pub fn new(path: &Path, w: u32, h: u32, fps: f64) -> anyhow::Result<Self>`

- [x] `VideoOutputWriter::write_frame(&mut self, frame: &RgbImage) -> Result<()>`
  - *Ref*: `camera/capture.py:VideoOutputWriter.write`
  - *Description*: Encodes and appends one annotated video frame to destination MP4.
  - *Signature*: `pub fn write_frame(&mut self, frame: &image::RgbImage) -> anyhow::Result<()>`

- [x] `VideoOutputWriter::finish(self) -> Result<()>`
  - *Ref*: `camera/capture.py:VideoOutputWriter.close`
  - *Description*: Flushes remaining packets and writes MP4 file trailer.
  - *Signature*: `pub fn finish(self) -> anyhow::Result<()>`

---

## 2. Pose & Hand Inference Engine (`src/inference/`)

- [x] `BodyPoseEstimator::new(model_path: &Path, backend: Backend) -> Result<Self>`
  - *Ref*: `inference/rtmpose.py:ONNXPoseHandRunner._init_rtmpose_body`
  - *Description*: Instantiates ONNX Runtime session (`ort`) with CUDA / DirectML provider and performs warmup.
  - *Signature*: `pub fn new(path: &Path, backend: ExecutionBackend) -> anyhow::Result<Self>`

- [x] `BodyPoseEstimator::detect_body(&mut self, frame: &RgbImage) -> Result<BodyKeypointSet>`
  - *Ref*: `inference/rtmpose.py:ONNXPoseHandRunner.detect_body`
  - *Description*: Runs full-body pose inference on downscaled proxy; decodes heatmaps into 17 COCO keypoints.
  - *Signature*: `pub fn detect_body(&mut self, frame: &image::RgbImage) -> anyhow::Result<BodyKeypoints>`

- [x] `compute_forearm_vector(elbow: Vec2, wrist: Vec2) -> (Vec2, f32)`
  - *Ref*: `utils/normalize.py:build_hand_box`
  - *Description*: Calculates normalized direction vector and Euclidean segment length between elbow and wrist.
  - *Signature*: `pub fn compute_forearm_vector(elbow: glam::Vec2, wrist: glam::Vec2) -> (glam::Vec2, f32)`

- [x] `extract_hand_crop(frame: &RgbImage, wrist: Vec2, dir: Vec2, len: f32) -> Option<HandCrop>`
  - *Ref*: `utils/normalize.py:build_hand_box`
  - *Description*: Extracts native-resolution square pixel crop aligned along forearm vector with padding.
  - *Signature*: `pub fn extract_hand_crop(frame: &image::RgbImage, wrist: glam::Vec2, dir: glam::Vec2, len: f32) -> Option<HandCrop>`

- [x] `HandMeshEstimator::new(model_path: &Path, backend: Backend) -> Result<Self>`
  - *Ref*: `inference/rtmpose.py:ONNXPoseHandRunner._init_onnx_hand`
  - *Description*: Loads 3D hand mesh recovery / landmark ONNX model with hardware acceleration.
  - *Signature*: `pub fn new(path: &Path, backend: ExecutionBackend) -> anyhow::Result<Self>`

- [x] `HandMeshEstimator::detect_hand(&mut self, crop: &HandCrop) -> Result<HandKeypointSet>`
  - *Ref*: `inference/rtmpose.py:ONNXPoseHandRunner.detect_hand`
  - *Description*: Infers 21 3D hand landmarks; projects crop coordinates back to full-frame image space.
  - *Signature*: `pub fn detect_hand(&mut self, crop: &HandCrop) -> anyhow::Result<HandKeypoints>`

- [x] `anchor_hand_to_body_wrist(hand: &mut HandKeypoints, body_wrist: Vec3)`
  - *Ref*: `utils/hand_fallback.py:anchor_hand_to_wrist`
  - *Description*: Rigidly translates hand keypoint set so the hand root coincides with tracked body wrist.
  - *Signature*: `pub fn anchor_hand_to_body_wrist(hand: &mut HandKeypoints, body_wrist: glam::Vec3)`

- [x] `generate_fallback_hand(wrist: Vec2, dir: Vec2, len: f32) -> HandKeypoints`
  - *Ref*: `utils/hand_fallback.py:generate_default_hand`
  - *Description*: Generates anatomically proportioned synthetic rest-pose hand when detection is occluded or rejected.
  - *Signature*: `pub fn generate_fallback_hand(wrist: glam::Vec2, dir: glam::Vec2, len: f32) -> HandKeypoints`

---

## 3. Biomechanical IK & Constraint Solver (`src/solver/`)

- [x] `HandIKSolver::enforce_constraints(raw: &HandKeypoints, forearm_dir: Vec2) -> HandKeypoints`
  - *Ref*: `utils/hand_constraints.py:enforce_hand_constraints`
  - *Description*: Orchestrates full hand kinematic pass: tendon coupling, fist clamp, hinge limits, and bone lengths.
  - *Signature*: `pub fn enforce_constraints(raw: &HandKeypoints, forearm_dir: glam::Vec2) -> HandKeypoints`

- [x] `apply_dip_pip_tendon_coupling(chain: &mut FingerChain)`
  - *Ref*: `utils/hand_constraints.py:_enforce_chain_bend`
  - *Description*: Locks distal joint flexion to proximal joint: $\theta_{\text{DIP}} = 0.67 \times \theta_{\text{PIP}}$.
  - *Signature*: `pub fn apply_dip_pip_tendon_coupling(chain: &mut FingerChain)`

- [x] `apply_dynamic_fist_abduction_clamp(fingers: &mut [FingerChain; 4])`
  - *Ref*: `utils/hand_constraints.py:_enforce_finger_lanes`
  - *Description*: Multiplies allowed lateral finger spread by $(1.0 - \theta_{\text{MCP}} / 90^\circ)$, preventing fist collision.
  - *Signature*: `pub fn apply_dynamic_fist_abduction_clamp(fingers: &mut [FingerChain; 4])`

- [x] `clamp_planar_hinge(parent: Vec3, hinge: Vec3, child: Vec3, min_deg: f32, max_deg: f32) -> Vec3`
  - *Ref*: `utils/hand_constraints.py:_enforce_chain_bend`
  - *Description*: Constrains 1-DOF knuckle/joint to planar flexion, enforcing strict zero hyperextension.
  - *Signature*: `pub fn clamp_planar_hinge(p: glam::Vec3, h: glam::Vec3, c: glam::Vec3, min_deg: f32, max_deg: f32) -> glam::Vec3`

- [x] `enforce_radial_limits(wrist: Vec2, points: &mut [Vec2], max_multipliers: &[f32])`
  - *Ref*: `utils/hand_constraints.py:_enforce_radial_limits`
  - *Description*: Prevents distal phalanges from drifting beyond anatomical radial bounds from the wrist.
  - *Signature*: `pub fn enforce_radial_limits(wrist: glam::Vec2, points: &mut [glam::Vec2], mults: &[f32])`

- [x] `enforce_bone_lengths(parent: Vec2, child: Vec2, min_len: f32, max_len: f32) -> Vec2`
  - *Ref*: `utils/hand_constraints.py:_enforce_bone_lengths`
  - *Description*: Clamps segment distance to stay within physiological length proportions.
  - *Signature*: `pub fn enforce_bone_lengths(p: glam::Vec2, c: glam::Vec2, min_len: f32, max_len: f32) -> glam::Vec2`

- [x] `BodyIKSolver::new(config: &SolverConfig) -> Self`
  - *Ref*: `utils/body_constraints.py:BodyKinematicConstraints.__init__`
  - *Description*: Initializes body constraint state and learned target segment length cache.
  - *Signature*: `pub fn new(config: &SolverConfig) -> Self`

- [x] `BodyIKSolver::enforce_limb_lengths(&mut self, body: &mut BodyKeypoints)`
  - *Ref*: `utils/body_constraints.py:BodyKinematicConstraints.apply`
  - *Description*: Prevents limb stretching by re-projecting joints along learned invariant segment lengths.
  - *Signature*: `pub fn enforce_limb_lengths(&mut self, body: &mut BodyKeypoints)`

- [x] `derive_foot_points(knee: Vec2, ankle: Vec2) -> (Vec2, Vec2)`
  - *Ref*: `utils/body_geometry.py:derive_foot_points`
  - *Description*: Extrapolates foot and toe base points from knee-to-ankle vector direction and shin length.
  - *Signature*: `pub fn derive_foot_points(knee: glam::Vec2, ankle: glam::Vec2) -> (glam::Vec2, glam::Vec2)`

---

## 4. Temporal Smoothing & Motion Filtering (`src/solver/`)

- [x] `OneEuroFilter::new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self`
  - *Ref*: `utils/smoothing.py:LandmarkSmoother.__init__`
  - *Description*: Initializes speed-adaptive low-pass filter for eliminating jitter without latency.
  - *Signature*: `pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self`

- [x] `OneEuroFilter::filter_point(&mut self, point: Vec3, dt: f32) -> Vec3`
  - *Ref*: `utils/smoothing.py:LandmarkSmoother._smooth_points`
  - *Description*: Evaluates landmark derivative speed to dynamically tune smoothing cutoff frequency.
  - *Signature*: `pub fn filter_point(&mut self, p: glam::Vec3, dt: f32) -> glam::Vec3`

- [x] `QuaternionFilter::slerp(&self, q_prev: Quat, q_curr: Quat, alpha: f32) -> Quat`
  - *Ref*: `utils/smoothing.py`
  - *Description*: Performs spherical linear interpolation on rotation quaternions along shortest arc on $S^3$.
  - *Signature*: `pub fn slerp(&self, q0: glam::Quat, q1: glam::Quat, alpha: f32) -> glam::Quat`

- [x] `predict_missing_landmarks(prev: &[Vec3], vel: &[Vec3], dt: f32, decay: f32) -> Vec<Vec3>`
  - *Ref*: `utils/prediction.py:predict_points`
  - *Description*: Extrapolates occluded points along constant velocity vector with confidence decay.
  - *Signature*: `pub fn predict_missing_landmarks(pts: &[glam::Vec3], vel: &[glam::Vec3], dt: f32, decay: f32) -> Vec<glam::Vec3>`

- [x] `FootLockStabilizer::lock_planted_feet(&mut self, feet: &mut FootContacts, dt: f32)`
  - *Ref*: `utils/motion_cleanup.py:cleanup_motion_frames`
  - *Description*: Detects foot floor impact; clamps $(x, y)$ coordinates to zero velocity while planted.
  - *Signature*: `pub fn lock_planted_feet(&mut self, feet: &mut FootContacts, dt: f32)`

---

## 5. Multi-Person Tracking & Association (`src/tracking/`)

- [x] `compute_bbox_iou(a: BoundingBox, b: BoundingBox) -> f32`
  - *Ref*: `utils/multi_person.py:_iou`
  - *Description*: Calculates intersection-over-union metric between two bounding boxes.
  - *Signature*: `pub fn compute_bbox_iou(a: BoundingBox, b: BoundingBox) -> f32`

- [x] `TorsoColorProfiler::extract_histogram(frame: &RgbImage, torso: BoundingBox) -> ColorHistogram`
  - *Ref*: `utils/multi_person.py:_color_scores`
  - *Description*: Builds 16-bin normalized HSV color histogram of actor clothing.
  - *Signature*: `pub fn extract_histogram(frame: &image::RgbImage, torso: BoundingBox) -> ColorHistogram`

- [x] `compare_color_histograms(a: &ColorHistogram, b: &ColorHistogram) -> f32`
  - *Ref*: `utils/multi_person.py:color_profile_similarity`
  - *Description*: Measures histogram intersection score for clothing re-identification.
  - *Signature*: `pub fn compare_color_histograms(a: &ColorHistogram, b: &ColorHistogram) -> f32`

- [x] `MultiPersonTracker::new(config: TrackerConfig) -> Self`
  - *Ref*: `utils/multi_person.py:MultiPersonTracker.__init__`
  - *Description*: Initializes multi-person tracking manager with ByteTrack Kalman filters and track history.
  - *Signature*: `pub fn new(config: TrackerConfig) -> Self`

- [x] `MultiPersonTracker::update(&mut self, dets: &[BodyDetection], frame: &RgbImage) -> Vec<PersonTrack>`
  - *Ref*: `utils/multi_person.py:MultiPersonTracker.update`
  - *Description*: Matches detections to existing tracks using IoU, velocity prediction, and clothing color.
  - *Signature*: `pub fn update(&mut self, dets: &[BodyDetection], frame: &image::RgbImage) -> Vec<PersonTrack>`

- [x] `score_detection_to_track(det: &BodyDetection, track: &PersonTrack) -> f32`
  - *Ref*: `utils/multi_person.py:MultiPersonTracker._match_score`
  - *Description*: Evaluates composite association score weighting spatial overlap, motion, and color.
  - *Signature*: `pub fn score_detection_to_track(det: &BodyDetection, track: &PersonTrack) -> f32`

- [x] `resolve_cross_person_hand_ownership(tracks: &mut [PersonTrack])`
  - *Ref*: `utils/multi_person.py:MultiPersonTracker._resolve_cross_person_hands`
  - *Description*: Disambiguates hand ownership during actor crossovers, reassigning stolen hands.
  - *Signature*: `pub fn resolve_cross_person_hand_ownership(tracks: &mut [PersonTrack])`

---

## 6. Multi-Camera Calibration & Triangulation (`src/fusion/`)

- [x] `detect_charuco_corners(frame: &RgbImage, board: &CharucoBoard) -> Option<CharucoCorners>`
  - *Ref*: `utils/calibration.py:calibrate_cameras`
  - *Description*: Detects ChArUco checkerboard corners with sub-pixel saddle point refinement.
  - *Signature*: `pub fn detect_charuco_corners(frame: &image::RgbImage, board: &CharucoBoard) -> Option<CharucoCorners>`

- [x] `CameraCalibrator::solve_camera_poses(&self, all_corners: &[CameraCorners]) -> Result<CameraRig>`
  - *Ref*: `utils/calibration.py:calibrate_cameras`
  - *Description*: Computes camera intrinsic matrices $\mathbf{K}$ and relative extrinsics $[\mathbf{R} \mid \mathbf{t}]$.
  - *Signature*: `pub fn solve_camera_poses(&self, corners: &[CameraCorners]) -> anyhow::Result<CameraRig>`

- [x] `triangulate_dlt_point(points: &[(Vec2, f32)], projections: &[Mat3x4]) -> Option<Vec3>`
  - *Ref*: `utils/triangulation.py:triangulate_observation_frames`
  - *Description*: Computes 3D Cartesian coordinates via Direct Linear Transformation (DLT) with SVD.
  - *Signature*: `pub fn triangulate_dlt_point(pts: &[(glam::Vec2, f32)], mats: &[glam::Mat4]) -> Option<glam::Vec3>`

- [x] `fuse_multiview_landmarks(views: &[CameraObservation]) -> FusedJointSet`
  - *Ref*: `utils/fusion.py:fuse_body_views`
  - *Description*: Fuses multi-view observations using confidence-weighted reprojection.
  - *Signature*: `pub fn fuse_multiview_landmarks(views: &[CameraObservation]) -> FusedJointSet`

- [x] `compute_reprojection_error(p3d: Vec3, p2d: Vec2, proj: Mat3x4) -> f32`
  - *Ref*: `utils/triangulation.py:triangulation_metadata`
  - *Description*: Measures pixel distance between projected 3D point and observed 2D detector keypoint.
  - *Signature*: `pub fn compute_reprojection_error(p3d: glam::Vec3, p2d: glam::Vec2, proj: glam::Mat4) -> f32`

---

## 7. Coordinate Transformation & Scale Normalization (`src/export/`)

- [x] `cv_to_blender_space(point: Vec3) -> Vec3`
  - *Ref*: `utils/exports.py:_to_world`
  - *Description*: Rotates from OpenCV camera space $(+X \text{ right}, +Y \text{ down}, +Z \text{ forward})$ to Blender $(+X \text{ right}, +Y \text{ forward}, +Z \text{ up})$.
  - *Signature*: `pub fn cv_to_blender_space(p: glam::Vec3) -> glam::Vec3`

- [x] `measure_torso_length(hips: Vec3, neck: Vec3) -> f32`
  - *Ref*: `utils/exports.py:_measure_frame_torso_length`
  - *Description*: Measures 3D Euclidean distance between hip root and neck base.
  - *Signature*: `pub fn measure_torso_length(hips: glam::Vec3, neck: glam::Vec3) -> f32`

- [x] `bidirectional_ema_filter(values: &[f32], alpha: f32) -> Vec<f32>`
  - *Ref*: `utils/exports.py:_smooth_scale_factors`
  - *Description*: Applies zero-lag forward-backward exponential moving average over sequence.
  - *Signature*: `pub fn bidirectional_ema_filter(vals: &[f32], alpha: f32) -> Vec<f32>`

- [x] `normalize_sequence_scale(frames: &mut [MotionFrame], target_torso_len: f32)`
  - *Ref*: `utils/exports.py:_scale_normalize_frames`
  - *Description*: Standardizes skeleton dimensions so character proportions remain distance-invariant.
  - *Signature*: `pub fn normalize_sequence_scale(frames: &mut [MotionFrame], target_len: f32)`

- [x] `align_to_ground_plane(frames: &mut [MotionFrame])`
  - *Ref*: `utils/exports.py:_ground_z_axis_frames`
  - *Description*: Offsets all frames vertically so lowest foot contact touches $Z = 0.0$.
  - *Signature*: `pub fn align_to_ground_plane(frames: &mut [MotionFrame])`

---

## 8. Export Pipeline (`src/export/`)

- [x] `build_canonical_joint_map(body: &BodyKeypoints, hands: &HandKeypointsPair) -> JointMap`
  - *Ref*: `utils/exports.py:build_joint_map`
  - *Description*: Assembles body and finger landmarks into the standard 78-joint named skeleton dictionary.
  - *Signature*: `pub fn build_canonical_joint_map(body: &BodyKeypoints, hands: &HandsPair) -> JointMap`

- [x] `compute_rest_pose_joints(frames: &[MotionFrame]) -> RestJointOffsets`
  - *Ref*: `utils/exports.py:_compute_rest_joints`
  - *Description*: Computes median segment offset vectors across the clip to generate a stable bind pose.
  - *Signature*: `pub fn compute_rest_pose_joints(frames: &[MotionFrame]) -> RestJointOffsets`

- [x] `export_motion_json(path: &Path, frames: &[MotionFrame], meta: &ClipMetadata) -> Result<()>`
  - *Ref*: `utils/exports.py:export_motion_json`
  - *Description*: Emits atomic `kinara-motion-json-v1` file containing frames, joint trajectories, and metadata.
  - *Signature*: `pub fn export_motion_json(path: &Path, frames: &[MotionFrame], meta: &ClipMetadata) -> anyhow::Result<()>`

- [x] `export_motion_fbx(path: &Path, frames: &[MotionFrame], fps: f64) -> Result<()>`
  - *Ref*: `utils/exports.py:export_motion_fbx`
  - *Description*: Writes standalone ASCII FBX 7.4 document with hierarchical `LimbNode` armature and curves.
  - *Signature*: `pub fn export_motion_fbx(path: &Path, frames: &[MotionFrame], fps: f64) -> anyhow::Result<()>`

- [x] `export_multi_person_bundle(base_path: &Path, frames: &[MultiPersonFrame], fps: f64) -> Result<()>`
  - *Ref*: `utils/exports.py:export_multi_person_fbx_bundle`
  - *Description*: Splits multi-person timeline into individual per-person FBX files.
  - *Signature*: `pub fn export_multi_person_bundle(path: &Path, frames: &[MultiPersonFrame], fps: f64) -> anyhow::Result<()>`

---

## 9. Configuration, Desktop GUI & Timeline Editor (`src/`)

- [x] `PipelineConfig::load_or_default(path: &Path) -> Self`
  - *Ref*: `core/config.py:PipelineConfig`
  - *Description*: Loads settings from `kinara.config.json` with fallback to high-performance defaults.
  - *Signature*: `pub fn load_or_default(path: &Path) -> Self`

- [x] `PipelineConfig::save(&self, path: &Path) -> Result<()>`
  - *Ref*: `core/config.py:PipelineConfig`
  - *Description*: Persists active configuration, video paths, and UI preferences to disk.
  - *Signature*: `pub fn save(&self, path: &Path) -> anyhow::Result<()>`

- [x] `parse_cli_arguments() -> CliArgs`
  - *Ref*: `core/cli.py:build_parser`
  - *Description*: Parses command line arguments via `clap` (derive macro), overriding config file values.
  - *Signature*: `pub fn parse_cli_arguments() -> CliArgs`

- [x] `KinaraApp::new(cc: &eframe::CreationContext, config: PipelineConfig) -> Self`
  - *Ref*: `app/gui.rs`
  - *Description*: Initializes native desktop GUI application with egui themes and texture allocators.
  - *Signature*: `pub fn new(cc: &CreationContext, cfg: PipelineConfig) -> Self`

- [x] `KinaraApp::update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame)`
  - *Ref*: `app/gui.rs`
  - *Description*: Renders desktop studio deck: video file picker, camera selection, live preview, and progress bar.
  - *Signature*: `pub fn update(&mut self, ctx: &GuiContext, frame: &mut GuiFrame)`

- [x] `run_cli_pipeline(config: PipelineConfig) -> Result<()>`
  - *Ref*: `app/main.py:main`
  - *Description*: Headless batch runner executing the full mocap pipeline without graphical desktop dependencies.
  - *Signature*: `pub fn run_cli_pipeline(cfg: PipelineConfig) -> anyhow::Result<()>`

- [x] `TimelineEditor::add_clip(&mut self, path: PathBuf, fps: f64, total_frames: usize) -> u64`
  - *Ref*: `src/video/timeline.rs`
  - *Description*: Ingests drag-and-dropped or loaded video clip into the multi-track timeline.
  - *Signature*: `pub fn add_clip(&mut self, path: impl AsRef<Path>, fps: f64, total_frames: usize) -> u64`

- [x] `TimelineClip::set_trim(&mut self, in_frame: usize, out_frame: usize) -> Result<(), &'static str>`
  - *Ref*: `src/video/timeline.rs`
  - *Description*: Non-destructively trims video start/end in/out frame bounds.
  - *Signature*: `pub fn set_trim(&mut self, in_frame: usize, out_frame: usize) -> Result<(), &'static str>`

- [x] `TimelineEditor::cut_clip(&mut self, clip_id: u64, cut_offset: usize) -> Result<u64, &'static str>`
  - *Ref*: `src/video/timeline.rs`
  - *Description*: Cuts (splits) a clip at current playhead offset into two independent sequential clips.
  - *Signature*: `pub fn cut_clip(&mut self, clip_id: u64, cut_offset: usize) -> Result<u64, &'static str>`

- [x] `TimelineEditor::merge_clips(&mut self, first_id: u64, second_id: u64) -> Result<(), &'static str>`
  - *Ref*: `src/video/timeline.rs`
  - *Description*: Merges contiguous video clips sharing the same source file into a single uninterrupted clip.
  - *Signature*: `pub fn merge_clips(&mut self, first_id: u64, second_id: u64) -> Result<(), &'static str>`

---

## 10. JIT Model Provisioning & Dual-Tier Vision Architecture (`src/inference/`)

To keep the initial program distribution ultra-lightweight (~10MB binary without pre-bundled multi-gigabyte neural weights or extra Cargo dependencies), models are resolved **lazily just-in-time (JIT)**. When a user runs a CLI command or selects a model in the future GUI, Kinara checks if the specific model file exists in `models/`; only then does it download that specific model checkpoint via atomic streaming with a terminal/UI progress bar.

- [ ] `ensure_model_available(model_type: ModelType, destination: &Path) -> Result<()>`
  - *Description*: Checks if the requested model checkpoint exists on disk. If missing, streams only that specific model from verified HuggingFace CDN endpoints with a progress bar and atomic `.tmp` rename before runtime begins.
  - *Signature*: `pub fn ensure_model_available(model_type: ModelType, destination: &Path) -> anyhow::Result<()>`

- [ ] `ModelManager::get_checkpoint_status() -> HashMap<ModelType, CheckpointMetadata>`
  - *Description*: Reports cached, partially downloaded, or missing weights across Tier 1 (Keypoint/IK) and Tier 2 (HMR) models.
  - *Signature*: `pub fn get_checkpoint_status() -> HashMap<ModelType, CheckpointMetadata>`

- [ ] `Tier 1: Fast 2D/3D Whole-Body Keypoints (RTMPose / DWPose)`
  - *Description*: Lightweight (~80MB-150MB) real-time 133-point keypoint inference executed via native ONNX Runtime (`ort`) feeding the biomechanical IK solver.
  - *Target*: 60-120+ FPS real-time tracking, live Blender streaming, gaming.

- [ ] `Tier 2: High-Fidelity 3D Human Mesh Recovery (HMR / ExMR / SMPL-X Option)`
  - *Description*: Optional high-fidelity 3D human mesh recovery predicting true 3D surface vertices and bone orientation matrices ($\mathbf{R} \in \text{SO}(3)$). Downloaded only if the user explicitly invokes `--vision-mode hmr` or selects HMR in the GUI.
  - *Target*: Offline CGI, VFX, complex multi-person interaction.


---

## 11. Known Bugs & Audit Findings (2026-12-06)

### Inference & Video (`src/inference/`, `src/video/io.rs`)
- [x] **Wrong rotation sign in MediaPipe rotated crops** *(Verified false positive via `test_mediapipe_face_and_pose_real_sample`: `-angle_rad` is the correct Y-down screen-space sign; left as-is.)*
- [x] **Fingertips skipped in 2D hand Z-curl lifting** (`src/inference/rtmpose.rs:468` — `apply_hand_2d_lifted`): Fixed `for step in 0..4`.
- [x] **OOB slice panic in `decode_simcc_2d`** (`src/inference/models.rs:623-634`): Added `simcc_x`/`simcc_y` length checks to early-return guard.
- [x] **NaN propagation & false confidence in SimCC peak decoding** (`src/inference/models.rs:588-593`, `:642-646`): Filtered `v.is_finite()` and zeroed non-finite confidence.
- [x] **OOB panic & div-by-zero in `YoloxDetector::detect_people` (`is_nms_baked`)** (`src/inference/rtmpose.rs:78-96`): Guarded `scale <= 1e-6`, `outputs.len() < 2`, and clamped `count`.
- [x] **Unchecked hand SimCC tensor count/rank** (`src/inference/rtmpose.rs:396-405`): Guarded `h_out.len() >= 2` and `hsx_s.len() >= 3 && hsy_s.len() >= 3`.
- [x] **Div-by-zero / `NaN` in letterbox helpers on 0-sized images** (`src/inference/models.rs:412-446`): Added 0-dimension early returns.
- [x] **HMR child process leak (zombie) on error/handshake failure** (`src/inference/hmr.rs:86-94`, `:196-215`): Added `ChildGuard` drop guard to kill and reap on early `?` exits.
- [x] **Silent data loss on truncated `KP` packet in `infer_video_batch`** (`src/inference/hmr.rs:207-214`): Reads 2-byte `"KP"` magic first (clean EOF only at 0 bytes), then `read_exact` on the rest.
- [x] **Silent 0-frame success when FFmpeg exits/fails in `VideoInputSource::open`** (`src/video/io.rs:173-179`): Bails on `RecvTimeoutError::Disconnected`.
- [x] **Unbounded `HashMap` leak for expired tracks in `RtmposePipeline`** (`src/inference/rtmpose.rs:267`): Prunes `retargeters` and `last_good_coco` via `IoUTracker::has_id`.

### Solver & Skeleton (`src/solver/`)
- [x] **Unguarded zero division -> `Inf`/`NaN` in `retarget_mediapipe_33`** (`src/solver/body_constraints.rs:308`): Added `.max(64.0)` floor on `focal`.
- [x] **Double-applied thorax rotation on neck in `solve_from_joints_22`** (`src/solver/body_constraints.rs:506`): Aligned `r_thorax * (rig.rest[15] - rig.rest[12])`.
- [x] **Panic in `f64::clamp` + zero div on degenerate limb lengths** (`src/solver/body_constraints.rs:159`): Added `if a < 1e-7 || b < 1e-7 || min_reach > max_reach { continue; }`.
- [x] **`NaN` propagation through blendshape clamp** (`src/solver/head_solver.rs:168`): Guarded with `v.is_finite()`.

### Export, Network, CLI & Blender (`src/network/mod.rs`, `src/main.rs`, `blender_addon/`)
- [x] **Bake protocol mismatch on actor `frame_index` vs `poses.len()`** (`src/network/mod.rs:403`): Set `frames: poses.last().map_or(0, |(idx, _)| *idx as usize + 1)`.
- [x] **`rig_key` hash mismatch between Rust `serde_json` and Python `json.dumps`** (`src/network/mod.rs`, `blender_addon/kinara_stream/rig.py:90`): Included `rig_key` in `StreamRigSchema` and read `schema.get('rig_key')` in `rig.py`.
- [x] **Silent clamping of invalid `--fps` in `Commands::Export`** (`src/main.rs:489`): Bails on `!out_fps.is_finite() || out_fps <= 0.0`.

### UI & Timeline (`src/ui/`)
- [x] **Thread/state race on `kill_all`** (`src/ui/mod.rs:370`): Re-checks `stop || kill` before locking `shared`.
- [x] **Negative image size when CentralPanel height is small** (`src/ui/mod.rs:978`, `:991`): Clamped heights with `.max(1.0)`.
- [x] **Back-face culling disabled by `.abs()`** (`src/ui/viewport3d.rs:141`): Switched to signed `cross >= -0.05`.
- [x] **Unchecked FBX vertex indices cause OOB panic in viewport** (`src/ui/mannequin.rs:65`): Filtered `triangles` against `raw.len()`.
- [x] **UI thread freeze on video drop / add** (`src/ui/timeline.rs:79`, `:195`): Moved `probe_duration_sec` to background thread + `try_recv()` polling.


### Installation
- [ ] **HMR dependencies are not installed automatically (causes runtime failures)**
  - *Why it is skipped*: `install.cmd` is intentionally a barebone installer for the native Rust/ONNX build (Rust toolchain check, `cargo build --release`, copying `kinara.exe`/`onnxruntime.dll`/`assets`/`blender_addon`/`tools` to `dist/`, and bundling `ffmpeg.exe`) to keep the initial footprint small without multi-GB PyTorch/CUDA and neural weights. Unlike Tier 1 ONNX models (which auto-download JIT inside the app), no Python environment or HMR packages are provisioned.
  - *Runtime failure modes*:
    - `install.cmd` does not check for Python, create `venv-base`, or run `pip install` for any HMR dependencies. At runtime, `src/inference/hmr.rs` (`find_python_exe`) looks for `KINARA_PYTHON` or `venv-base/Scripts/python.exe` (and Unix equivalents) and falls back to system `python`, which typically lacks the required packages.
    - `tools/hmr_worker.py` immediately fails on startup with `ModuleNotFoundError` if `numpy` (top-level import) or `torch` (imported before loading any model) is missing.
    - Individual HMR runners require additional uninstalled packages: `cv2` (`opencv-python`), `omegaconf`, `ultralytics` (YOLO person detection), `safetensors`, and upstream engine packages (`exmr`, `flowhmr`, `hmr4d`/`gvhmr`, `gemx`, `phmr`).
    - Non-PEAR engine repos (`exmr_engine`, `flowhmr_engine`, `gvhmr_engine`, `gemx_engine`, `prompthmr_engine`) are not cloned during install, and checkpoints / gated body models (e.g., `SMPLX_NEUTRAL.npz`, `SMPL-H`) are not downloaded.
    - In release GUI builds on Windows (`windows_subsystem = "windows"` in `src/main.rs`), `HmrIpcClient::spawn` and `infer_video_batch` inherit `stderr` (`Stdio::inherit()`), so Python tracebacks and import errors are not visible in the UI or a console.
  - *Progress*:
    - [x] Added [requirements-hmr.txt](./requirements-hmr.txt) listing core IPC worker packages (`numpy`, `torch`, `torchvision`, `opencv-python`, `omegaconf`, `PyYAML`, `safetensors`, `ultralytics`, `huggingface-hub`), shared body-model/PEAR/ExMR utilities, optional standalone rendering deps (commented), and notes for upstream sequence HMR engine repos.
  - *Follow-up needed*: Add an optional HMR setup step/script (optional `venv-base` setup prompt or CLI command using `requirements-hmr.txt`) and validate Python/package availability before spawning `tools/hmr_worker.py`.

### Logging & Diagnostics
- [ ] **Add Logs option (CLI, UI & subprocess capture)**
  - *Current gap*: `src/ui/mod.rs` only provides an in-memory `Terminal` panel (`Open Terminal` / `Clear Logs`) with no persistent log file or dedicated Logs view/export. `src/inference/hmr.rs` passes `Stdio::inherit()` for `stderr`, losing HMR worker tracebacks in Windows release GUI builds (`windows_subsystem = "windows"`).
  - *Planned scope*:
    - Add a `--log-file <path>` / `--verbose` CLI option and optional file logging (e.g., under `dist/logs/` or user-selected path).
    - Add a dedicated **Logs** option in the Desktop UI (open/view full logs, filter by level, copy/export to file, open logs folder).
    - Pipe `stderr` from `tools/hmr_worker.py` (and FFmpeg subprocesses) into Kinara's log sink so runtime import errors and tracebacks are surfaced directly to the user.
