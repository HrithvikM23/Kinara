# Kinara Function Architecture & Technical Specification

This document provides a comprehensive technical reference for all subsystems, data structures, and functions within the **Kinara** markerless motion capture and biomechanical Inverse Kinematics (IK) engine. It reflects the native Rust implementation (`src/`) and the modular Blender 4.x streaming add-on (`blender_addon/kinara_stream/`).

---

## Subsystem Index

1. [Video Ingestion, IO & Timeline Editing Subsystem (`src/video/`)](#1-video-ingestion-io--timeline-editing-subsystem-srcvideo)
2. [Deep Inference & ROI Processing Subsystem (`src/inference/`)](#2-deep-inference--roi-processing-subsystem-srcinference)
3. [Biomechanical IK & Constraint Solver (`src/solver/`)](#3-biomechanical-ik--constraint-solver-srcsolver)
4. [Landmark Prediction, Filtering & Foot Stabilization (`src/solver/`)](#4-landmark-prediction-filtering--foot-stabilization-srcsolver)
5. [Multi-Person Tracking & Association Subsystem (`src/tracking/`)](#5-multi-person-tracking--association-subsystem-srctracking)
6. [Multi-Camera Calibration & 3D Triangulation Subsystem (`src/fusion/`)](#6-multi-camera-calibration--3d-triangulation-subsystem-srcfusion)
7. [Coordinate Transformation & Metric Normalization (`src/export/coords.rs`)](#7-coordinate-transformation--metric-normalization-srcexportcoordsrs)
8. [Canonical Skeleton & Export Pipeline (`src/export/`, `src/skeleton.rs`, `src/config.rs`)](#8-canonical-skeleton--export-pipeline-srcexport-srcskeletonrs-srcconfigrs)
9. [Real-Time DCC Streaming Server Subsystem (`src/network/`)](#9-real-time-dcc-streaming-server-subsystem-srcnetwork)
10. [Blender 4.x Streaming Add-on Architecture (`blender_addon/kinara_stream/`)](#10-blender-4x-streaming-add-on-architecture-blender_addonkinara_stream)
11. [CLI Orchestration & Pipeline Application Lifecycle (`src/main.rs`)](#11-cli-orchestration--pipeline-application-lifecycle-srcmainrs)

---

## 1. Video Ingestion, IO & Timeline Editing Subsystem (`src/video/`)

### `VideoInputSource::open(src: &str, fps: Option<f64>) -> anyhow::Result<Self>`
* **Responsibility**: Initializes a video source from a filesystem path pointing to an image frame directory, an encoded media file (MP4/MKV/MOV/AVI), or a system device camera index.
* **Inputs**: Path string or camera device identifier, optional target frame rate.
* **Outputs**: Initialized `VideoInputSource` with frame dimensions, detected/enforced frame rate, and frame navigation metadata.
* **Internal Logic**: 
  - Directory inspection: If `src` is a directory, scans for `.png`, `.jpg`, `.jpeg` image sequences and sorts alphabetically.
  - Video file: Spawns an FFmpeg worker thread via `ffmpeg_sidecar` decoding uncompressed RGB24 pixel packets over a synchronized channel (`std::sync::mpsc::sync_channel`).
  - Probes duration and stream dimensions; falls back to 30.0 FPS if container metadata is invalid.

### `VideoInputSource::read_frame(&mut self) -> anyhow::Result<Option<RgbImage>>`
* **Responsibility**: Ingests and decodes the next sequential video frame into an uncompressed 24-bit sRGB buffer.
* **Inputs**: Mutable reference to `VideoInputSource`.
* **Outputs**: `Some(RgbImage)` containing raw contiguous RGB pixels, or `None` on end-of-stream.
* **Internal Logic**: In directory mode, reads image data from disk; in streaming FFmpeg mode, consumes decoded frame buffers from the background thread channel.

### `VideoInputSource::seek_frame(&mut self, target_frame: usize) -> anyhow::Result<()>`
* **Responsibility**: Repositions the ingestion playhead to an exact zero-indexed frame.
* **Inputs**: Target frame index `usize`.
* **Outputs**: Unit `Result<()>`.
* **Internal Logic**: In directory mode, updates `current_index`; in streaming mode, restarts the FFmpeg process with an accurate `-ss` fast seek offset.

### `VideoOutputWriter::new(path: &Path, width: u32, height: u32, fps: f64) -> anyhow::Result<Self>`
* **Responsibility**: Initializes an asynchronous video encoder child process via FFmpeg for preview and pose overlay video generation.
* **Inputs**: Destination file path, pixel dimensions $(W, H)$, framerate.
* **Outputs**: Initialized `VideoOutputWriter` with a buffered stdin pipe.
* **Internal Logic**: Launches FFmpeg with `-f rawvideo -pix_fmt rgb24 -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p`, wrapping child stdin in `std::io::BufWriter`.

### `VideoOutputWriter::write_frame(&mut self, frame: &RgbImage) -> anyhow::Result<()>`
* **Responsibility**: Appends one rendered RGB frame buffer to the active FFmpeg video encoding pipeline.
* **Inputs**: Reference to annotated `RgbImage`.
* **Outputs**: Unit `Result<()>`.

### `VideoOutputWriter::finish(&mut self) -> anyhow::Result<()>`
* **Responsibility**: Flushes encoder buffers, closes stdin, and waits for the FFmpeg process to finalize the MP4 container.
* **Outputs**: Unit `Result<()>`.

### `TimelineClip::new(path: impl Into<PathBuf>, fps: f64, total_frames: usize) -> Self`
* **Responsibility**: Creates a clip descriptor for non-destructive multi-clip editing.
* **Inputs**: Media path, frame rate, total source frame count.
* **Outputs**: `TimelineClip` initialized with default `in_frame = 0` and `out_frame = total_frames`.

### `TimelineClip::set_trim(&mut self, in_frame: usize, out_frame: usize) -> Result<(), &'static str>`
* **Responsibility**: Sets non-destructive trim boundaries for video timeline segmentation.
* **Inputs**: In-point frame index, out-point frame index.
* **Outputs**: `Ok(())` or error if $in\_frame \ge out\_frame$.

### `TimelineClip::split_at(&mut self, split_offset: usize) -> Result<TimelineClip, &'static str>`
* **Responsibility**: Splits an active clip into two non-overlapping contiguous clips at a specified relative frame offset.
* **Inputs**: Relative frame split position.
* **Outputs**: Newly spawned downstream `TimelineClip`.

### `TimelineEditor::new() -> Self`
* **Responsibility**: Instantiates an empty multi-track timeline editor managing clip ordering and ID indexing.

### `TimelineEditor::add_clip(&mut self, path: impl AsRef<Path>, fps: f64, total_frames: usize) -> u64`
* **Responsibility**: Ingests a new video clip into the timeline session.
* **Inputs**: Video path, framerate, frame count.
* **Outputs**: Unique monotonically increasing 64-bit clip identifier.

### `TimelineEditor::cut_clip(&mut self, clip_id: u64, cut_offset: usize) -> Result<u64, &'static str>`
* **Responsibility**: Splits a timeline clip by ID at the playhead position.
* **Outputs**: ID of the newly created second clip half.

### `TimelineEditor::merge_clips(&mut self, first_id: u64, second_id: u64) -> Result<(), &'static str>`
* **Responsibility**: Merges two contiguous, adjacent clips derived from the same source media file.
* **Outputs**: Unit `Result<()>`.

---

## 2. Deep Inference & ROI Processing Subsystem (`src/inference/`)

### `ExecutionBackend` (Enum: `Cpu`, `Cuda`, `DirectMl`, `TensorRt`)
* **Responsibility**: Configures hardware acceleration providers in ONNX Runtime (`ort`).
* **Outputs**: Target hardware execution provider registration (`CUDAExecutionProvider`, `DirectMLExecutionProvider`, `TensorRTExecutionProvider`, or fallback `CPUExecutionProvider`).

### `LetterboxTransform::letterbox_image(img: &RgbImage, target_size: (u32, u32)) -> (RgbImage, Self)`
* **Responsibility**: Rescales an input frame to model input dimensions while strictly preserving aspect ratio using border padding.
* **Inputs**: Source RGB image, target dimensions (e.g., $640 \times 640$ or $256 \times 256$).
* **Outputs**: Rescaled and padded `RgbImage`, accompanied by the reversible `LetterboxTransform` metadata (scale factor, horizontal padding, vertical padding).

### `LetterboxTransform::unletterbox(&self, point: &Point, original_dims: (u32, u32)) -> Point`
* **Responsibility**: Inverts letterbox scaling and padding, mapping model-space detection coordinates back into native camera image space.
* **Inputs**: Point in model space, original image dimensions.
* **Outputs**: Rescaled `Point` in native frame coordinates.

### `decode_simcc_keypoints(simcc_x: &[f32], simcc_y: &[f32], num_keypoints: usize, simcc_split_ratio: f32) -> Vec<Point>`
* **Responsibility**: Decodes 1D SimCC (Simple Coordinate Classification) model outputs into continuous sub-pixel $(x, y)$ coordinates.
* **Inputs**: Flattened horizontal logit vector, vertical logit vector, keypoint count, SimCC split ratio (e.g., 2.0).
* **Outputs**: Vector of decoded `Point` structures with $(x, y)$ coordinates and confidence scores.
* **Internal Logic**: Partitions 1D output slices per keypoint; computes argmax bin; applies local Softmax neighbor smoothing to calculate continuous sub-pixel peak centers; computes peak confidence score.

### `decode_heatmaps(heatmaps: &[f32], num_keypoints: usize, width: usize, height: usize) -> Vec<Point>`
* **Responsibility**: Decodes 2D Gaussian heatmaps into sub-pixel joint positions.
* **Inputs**: Heatmap tensor slice, joint count, heatmap grid dimensions.
* **Outputs**: Decoded `Point` list.
* **Internal Logic**: Finds maximum activation location $(x_{\max}, y_{\max})$; applies Gaussian quarter-pixel offset using Taylor expansion over 4-connected spatial neighbors:
  $$\Delta x = \frac{\partial H / \partial x}{\partial^2 H / \partial x^2}$$

### `BodyPoseEstimator::new(model_path: &Path, backend: ExecutionBackend) -> anyhow::Result<Self>`
* **Responsibility**: Loads and initializes the ONNX full-body pose estimator (DWPose / WholeBody / RTMPose).
* **Inputs**: Model weights path, execution provider backend.
* **Outputs**: Initialized estimator session.

### `BodyPoseEstimator::detect_body(&mut self, frame: &RgbImage) -> anyhow::Result<Vec<Point>>`
* **Responsibility**: Runs deep neural inference on a downscaled frame to detect 17 canonical COCO body joints.
* **Inputs**: Raw RGB video frame.
* **Outputs**: Vector of 17 `Point` structures representing nose, eyes, ears, shoulders, elbows, wrists, hips, knees, and ankles.
* **Internal Logic**: Letterboxes frame to input dimensions; normalizes channels $(\text{val} - \mu) / \sigma$; executes ONNX session; decodes SimCC/heatmap representations; transforms points back to original image space.

### `compute_forearm_vector(body_points: &[Point], side: HandSide) -> Option<Vec2>`
* **Responsibility**: Evaluates the normalized 2D direction vector from elbow to wrist for hand crop orientation and scale estimation.
* **Inputs**: Body landmarks slice, target hand side (`Left` or `Right`).
* **Outputs**: `Some(Vec2)` unit vector $\vec{v} = (\mathbf{p}_{\text{wrist}} - \mathbf{p}_{\text{elbow}}) / \|\mathbf{p}_{\text{wrist}} - \mathbf{p}_{\text{elbow}}\|$, or `None` if joints are below confidence thresholds.

### `extract_hand_crop(frame: &RgbImage, body_points: &[Point], side: HandSide, hand_roi_scale: f32) -> Option<HandCrop>`
* **Responsibility**: Computes and extracts a square bounding crop centered on the wrist at **native 1:1 camera resolution**, preserving fine finger edge details.
* **Inputs**: Full-resolution source frame, body landmarks, hand side, ROI scale multiplier (e.g., 1.2).
* **Outputs**: `HandCrop` containing the cropped sub-image, crop bounding box, and affine projection parameters.
* **Internal Logic**: Estimates hand bounding size proportional to forearm segment length; shifts crop origin along forearm vector to encompass fingertips; clamps crop to frame bounds.

### `HandMeshEstimator::new(model_path: &Path, backend: ExecutionBackend) -> anyhow::Result<Self>`
* **Responsibility**: Loads the 3D hand landmark model (WiLoR / Hand Landmark ONNX).
* **Inputs**: ONNX model file path, execution backend.
* **Outputs**: Initialized `HandMeshEstimator`.

### `HandMeshEstimator::detect_hand(&mut self, crop: &RgbImage) -> anyhow::Result<HandKeypoints>`
* **Responsibility**: Detects 21 3D finger keypoints (wrist, thumb, index, middle, ring, pinky joints) from a native-resolution hand crop.
* **Inputs**: Square cropped hand RGB image.
* **Outputs**: `HandKeypoints` structure containing 21 3D coordinates $(x, y, z)$ with confidence metrics.

---

## 3. Biomechanical IK & Constraint Solver (`src/solver/`)

### `BodyIKSolver::new(config: SolverConfig) -> Self`
* **Responsibility**: Initializes the full-body kinematic solver with configurable bone segment invariance settings.

### `BodyIKSolver::enforce_limb_lengths(&mut self, points: &mut [Point])`
* **Responsibility**: Enforces 2D rigid segment invariance across humerus, forearm, femur, and tibia bone segments.
* **Inputs**: Mutable slice of body keypoints.
* **Outputs**: Mutated keypoints where child joints are constrained along direction vectors from parents to conform to established segment lengths.
* **Internal Logic**: On initial frames, accumulates running exponential moving average (EMA) of observed segment lengths; on subsequent frames, re-projects child coordinates $p_{\text{child}} = p_{\text{parent}} + \hat{u} \cdot L_{\text{target}}$.

### `BodyIKSolver::enforce_limb_lengths_3d(&mut self, points: &mut [Point])`
* **Responsibility**: Preserves rigid 3D Euclidean distances between connected body joints, preventing foreshortening or unnatural bone stretch under perspective changes.

### `HandIKSolver::enforce_constraints(raw_hand: &[Point], side: HandSide, forearm_vec: Option<Vec2>) -> Vec<Point>`
* **Responsibility**: Top-level entrypoint applying the full chain of biomechanical constraints to raw 21-point hand detections.
* **Inputs**: Raw 21-point hand detection slice, hand side, optional forearm guidance vector.
* **Outputs**: Biomechanically valid 21-point hand landmark vector.
* **Internal Logic**: Sequentially executes DIP-PIP tendon coupling, dynamic fist abduction clamping, 1-DOF planar knuckle hinge limits, bone length preservation, and finger lane collision checks.

### `apply_dip_pip_tendon_coupling(hand: &mut [Point])`
* **Responsibility**: Enforces physiological coupling between distal interphalangeal (DIP) and proximal interphalangeal (PIP) joints across index, middle, ring, and pinky fingers.
* **Inputs**: Mutable 21-point hand slice.
* **Internal Logic**: Measures flexion angle $\theta_{\text{PIP}}$; enforces:
  $$\theta_{\text{DIP}} = 0.67 \times \theta_{\text{PIP}}$$
  Guarantees fingertips curl synchronously with knuckles and never hyperextend backwards.

### `apply_dynamic_fist_abduction_clamp(hand: &mut [Point])`
* **Responsibility**: Suppresses lateral splay (abduction) between adjacent fingers as the hand curls into a closed fist.
* **Inputs**: Mutable 21-point hand slice.
* **Internal Logic**: Computes average MCP knuckle flexion $\bar{\theta}_{\text{MCP}}$; scales maximum permissible lateral angular splay by $\max(0.0, 1.0 - \bar{\theta}_{\text{MCP}} / 90^\circ)$, preventing finger meshes from intersecting.

### `clamp_planar_hinge(parent: &Point, middle: &Point, child: &Point, min_angle_deg: f32, max_angle_deg: f32) -> Point`
* **Responsibility**: Restricts a 1-DOF hinge joint (elbow, knee, PIP, DIP) to pure planar flexion with hard limits against reverse hyperextension.
* **Inputs**: Parent point, middle hinge point, proposed child point, angle boundaries in degrees.
* **Outputs**: Corrected child `Point`.

### `enforce_finger_lanes_scaled(hand: &mut [Point], side: HandSide, palm_scale: f32)`
* **Responsibility**: Establishes non-overlapping lateral collision corridors along the palm plane to prevent fingers from swapping or clipping through each other during complex gestures.

### `enforce_radial_limits(hand: &mut [Point], side: HandSide)`
* **Responsibility**: Clamps maximum wrist-relative radial extension for all finger joints to physiologically reachable envelopes.

### `enforce_bone_lengths(hand: &mut [Point])`
* **Responsibility**: Preserves anatomical phalange segment lengths (metacarpal, proximal, intermediate, distal) across all five digits.

### `derive_foot_points(ankle: &Point, knee: &Point, hip: &Point) -> (Point, Point)`
* **Responsibility**: Computes anatomical foot heel and toe base positions from leg kinematics when full foot models are absent.
* **Inputs**: Ankle, knee, and hip landmarks.
* **Outputs**: Tuple of derived `(Point, Point)` representing `(Foot, ToeBase)`.
* **Internal Logic**: Derives tibia vector; projects foot vector perpendicular to tibia along ground direction; scales by human anthropometric proportions.

### `derive_foot_vec2(ankle: Vec2, knee: Vec2, hip: Vec2) -> (Vec2, Vec2)`
* **Responsibility**: 2D vector variant of anatomical foot coordinate derivation.

### `HandValidationConfig` & `is_hand_detection_valid(...) -> bool`
* **Responsibility**: Validates whether a detected hand keypoint set meets geometric, anatomical, and confidence criteria or must fall back to synthetic pose generation.

### `generate_default_hand(side: HandSide, base_scale: f32) -> Vec<Point>`
* **Responsibility**: Generates an anatomically proportional canonical rest hand pose.
* **Inputs**: Target hand side, scale factor.
* **Outputs**: 21-point canonical hand landmark vector.

### `generate_fallback_hand(side: HandSide, wrist_pos: Point, forearm_dir: Option<Vec2>, scale: f32) -> Vec<Point>`
* **Responsibility**: Synthesizes a clean fallback hand pose anchored to the body wrist when neural hand detection fails or is occluded.

### `anchor_hand_to_wrist(hand: &mut [Point], wrist: &Point)`
* **Responsibility**: Translates an entire 21-point hand landmark set so its root wrist joint coincides exactly with the body wrist coordinate.

---

## 4. Landmark Prediction, Filtering & Foot Stabilization (`src/solver/`)

### `predict_points(prev: &[Point], curr: &[Point], dt: f32) -> Vec<Point>`
* **Responsibility**: Extrapolates landmark trajectories forward using constant-velocity motion prediction when frames drop or occlusions occur.
* **Inputs**: Previous landmark slice, current landmark slice, frame delta time $\Delta t$.
* **Outputs**: Vector of velocity-extrapolated landmarks.

### `decay_points(prev: &[Point], decay_factor: f32) -> Vec<Point>`
* **Responsibility**: Decays joint confidence metrics over time during extended occlusion intervals.

### `predict_missing_landmarks(prev_points: &[Point], curr_points: &[Point], decay: f32) -> Vec<Point>`
* **Responsibility**: Fills in missing or low-confidence current landmarks by extrapolating from previous valid frames with confidence attenuation.

### `OneEuroFilter::new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self`
* **Responsibility**: Instantiates an adaptive OneEuro low-pass filter for real-time landmark position smoothing.
* **Inputs**: Minimum cutoff frequency $f_{\min}$, speed coefficient $\beta$, derivative cutoff $f_{d\text{-cutoff}}$.
* **Outputs**: Initialized `OneEuroFilter`.

### `OneEuroFilter::filter_point(&mut self, point: &Point, timestamp: f64) -> Point`
* **Responsibility**: Filters a 3D coordinate point dynamically: high filtering at low speeds to eliminate jitter, low filtering at high speeds to eliminate phase lag.
* **Inputs**: Observed `Point`, current timestamp.
* **Outputs**: Filtered `Point`.

### `quaternion_slerp(q1: [f32; 4], q2: [f32; 4], t: f32) -> [f32; 4]`
* **Responsibility**: Computes Spherical Linear Interpolation (SLERP) between two orientation unit quaternions on $S^3$.
* **Inputs**: Start quaternion $[x, y, z, w]$, target quaternion, interpolation parameter $t \in [0.0, 1.0]$.
* **Outputs**: Interpolated unit quaternion $\mathbf{q}(t)$.
* **Internal Logic**: Calculates dot product $\mathbf{q}_1 \cdot \mathbf{q}_2$; negates target if dot product $< 0$ to take the shortest geodesic path; computes spherical angular weights.

### `FootLockStabilizer::new(velocity_threshold: f32, contact_altitude: f32) -> Self`
* **Responsibility**: Initializes the ground contact solver to detect foot plant phases and eliminate foot sliding / skating artifacts.
* **Inputs**: Horizontal/vertical velocity plant threshold, ground proximity altitude threshold.
* **Outputs**: Initialized `FootLockStabilizer`.

### `FootLockStabilizer::update(&mut self, left_ankle: &Point, right_ankle: &Point, left_toe: &Point, right_toe: &Point, dt: f32) -> FootContacts`
* **Responsibility**: Evaluates instantaneous ankle and toe velocities against contact thresholds to determine binary plant states (`left_planted`, `right_planted`).
* **Outputs**: `FootContacts` state struct.

### `FootLockStabilizer::lock_planted_feet(&self, contacts: &FootContacts, points: &mut [Point])`
* **Responsibility**: Locks horizontal $(X, Y)$ coordinates of planted foot and toe joints to their contact points while ground plant remains active.

---

## 5. Multi-Person Tracking & Association Subsystem (`src/tracking/`)

### `MultiPersonTracker::new(config: TrackerConfig) -> Self`
* **Responsibility**: Initializes the multi-target tracking engine with configurable IoU thresholds, Kalman trajectory limits, and feature weights.

### `MultiPersonTracker::update(&mut self, detections: &[BodyDetection], frame: Option<&RgbImage>) -> Vec<PersonTrack>`
* **Responsibility**: Associates per-frame multi-person body detections into persistent temporal actor tracks.
* **Inputs**: Vector of `BodyDetection` items, optional source video frame for color re-identification.
* **Outputs**: Active tracked people (`Vec<PersonTrack>`) with persistent actor IDs.
* **Internal Logic**:
  - Predicts track bounding boxes using linear velocity extrapolation.
  - Constructs a cost matrix combining bounding box IoU overlap, spatial distance, and HSV torso histogram similarity.
  - Solves bipartite assignment to match detections to active tracks, spawning new tracks for unassigned detections and retiring lost tracks.

### `ColorHistogram::new(bins: usize) -> Self`
* **Responsibility**: Initializes a multi-bin color histogram for visual clothing re-identification.

### `extract_torso_histogram(frame: &RgbImage, bbox: &BoundingBox) -> Option<ColorHistogram>`
* **Responsibility**: Extracts a normalized color signature from a subject's torso area, filtering out background and lighting variations.
* **Inputs**: Video frame, torso bounding box.
* **Outputs**: `Some(ColorHistogram)` or `None` if box is out of bounds.

### `compare_color_histograms(h1: &ColorHistogram, h2: &ColorHistogram) -> f32`
* **Responsibility**: Evaluates histogram intersection / Bhattacharyya similarity score in $[0.0, 1.0]$.

### `compute_bbox_iou(box_a: &BoundingBox, box_b: &BoundingBox) -> f32`
* **Responsibility**: Calculates standard Intersection over Union (IoU) between two bounding boxes.

### `resolve_cross_person_hand_ownership(tracks: &mut [PersonTrack])`
* **Responsibility**: Disambiguates hand ownership when multiple subjects stand close together or cross limbs, preventing "stolen hand" assignment errors.

---

## 6. Multi-Camera Calibration & 3D Triangulation Subsystem (`src/fusion/`)

### `detect_charuco_corners(frame: &RgbImage, board: &CharucoBoard) -> anyhow::Result<CharucoCorners>`
* **Responsibility**: Detects and refines ChArUco checkerboard corners with sub-pixel accuracy for camera calibration.
* **Inputs**: Synchronized calibration frame, ChArUco board layout parameters.
* **Outputs**: `CharucoCorners` containing 2D corner locations and corresponding board 3D IDs.

### `CameraCalibrator::solve_camera_poses(observations: &[CameraObservation]) -> anyhow::Result<CameraRig>`
* **Responsibility**: Computes intrinsic calibration matrices $\mathbf{K}$ and extrinsic relative camera poses $[\mathbf{R} \mid \mathbf{t}]$ across multiple camera views.
* **Inputs**: Slices of synchronized corner observations.
* **Outputs**: Calibrated `CameraRig` with camera projection matrices $\mathbf{P}_k = \mathbf{K}_k [\mathbf{R}_k \mid \mathbf{t}_k]$.

### `triangulate_dlt_point(projections: &[(Vec2, f32, [[f32; 4]; 3])]) -> Option<Vec3>`
* **Responsibility**: Triangulates true metric 3D joint coordinates from multiple calibrated 2D camera observations.
* **Inputs**: Slice of `(2D_Point, Confidence, 3x4_Projection_Matrix)`.
* **Outputs**: `Some(Vec3)` 3D world coordinate or `None` if rays do not converge.
* **Internal Logic**: Formulates Direct Linear Transformation (DLT) matrix $\mathbf{A} \mathbf{X} = 0$; performs SVD / eigenvector decomposition; checks reprojection residuals.

### `fuse_multiview_landmarks(rig: &CameraRig, observations: &[CameraObservation]) -> FusedJointSet`
* **Responsibility**: Orchestrates multi-camera DLT triangulation across all body and hand landmarks to reconstruct a unified 3D skeletal pose.

---

## 7. Coordinate Transformation & Metric Normalization (`src/export/coords.rs`)

### `cv_to_blender_space(pt: &Point) -> Point`
* **Responsibility**: Converts a point from OpenCV camera coordinate space $(+X \text{ right}, +Y \text{ down}, +Z \text{ forward})$ to Blender world space $(+X \text{ right}, +Y \text{ forward}, +Z \text{ up})$.
* **Inputs**: Point in camera space.
* **Outputs**: Point in Blender world space:
  $$x_{\text{blender}} = x_{\text{cv}}, \quad y_{\text{blender}} = z_{\text{cv}}, \quad z_{\text{blender}} = -y_{\text{cv}}$$

### `convert_sequence_to_blender_space(frames: &mut [MotionFrame])`
* **Responsibility**: In-place coordinate basis conversion across an entire motion sequence.

### `measure_torso_length(points: &[Point]) -> Option<f32>`
* **Responsibility**: Measures instantaneous Euclidean distance between `HipsRoot` and `Neck`.
* **Outputs**: `Some(f32)` torso distance or `None` if landmarks are unconfident.

### `bidirectional_ema_filter(values: &[f32], alpha: f32) -> Vec<f32>`
* **Responsibility**: Applies zero-phase forward-backward exponential moving average smoothing across a sequence of scalar metric values (e.g., torso length timeline).
* **Inputs**: Raw scalar slice, smoothing parameter $\alpha$.
* **Outputs**: Zero-lag smoothed scalar vector.

### `normalize_sequence_scale(frames: &mut [MotionFrame], target_torso_len: f32, alpha: f32)`
* **Responsibility**: Standardizes character skeletal scale across an entire motion sequence regardless of camera distance, lens zoom, or subject approach.
* **Inputs**: Sequence of motion frames, target reference torso length (e.g., 0.50m), smoothing factor.
* **Internal Logic**: Computes torso length timeline $L(t)$; filters with bidirectional EMA; scales all joint offsets relative to `HipsRoot` by $S(t) = L_{\text{target}} / L_{\text{smoothed}}(t)$.

### `align_to_ground_plane(frames: &mut [MotionFrame])`
* **Responsibility**: Offsets the animation sequence vertically so the lowest foot contact aligns precisely with $Z = 0.0$.
* **Internal Logic**: Determines global minimum $Z_{\min} = \min_{t, j \in \text{Feet}} Z_j(t)$; subtracts $Z_{\min}$ from all joint $Z$ coordinates across all frames.

---

## 8. Canonical Skeleton & Export Pipeline (`src/export/`, `src/skeleton.rs`, `src/config.rs`)

### `build_canonical_joint_map(body: &[Point], left_hand: &[Point], right_hand: &[Point]) -> JointMap`
* **Responsibility**: Maps full-body and dual-hand landmark detections into Kinara's standard **60-joint humanoid skeleton hierarchy**.
* **Inputs**: Body landmarks (17), left hand (21), right hand (21).
* **Outputs**: Complete `JointMap` populated with named canonical joint entries.

### `compute_rest_pose_joints() -> RestJointOffsets`
* **Responsibility**: Computes standard anatomical rest-pose offsets for all 60 joints in a neutral T-pose.

### `export_motion_json(path: &Path, frames: &[MotionFrame], skeleton: &JointMap, fps: f64) -> anyhow::Result<()>`
* **Responsibility**: Serializes the normalized motion sequence into standard `kinara-motion-json-v1` format.
* **Inputs**: Destination path, motion frame slice, skeleton hierarchy spec, framerate.
* **Outputs**: Unit `Result<()>`.

### `export_motion_fbx(path: &Path, frames: &[MotionFrame], fps: f64) -> anyhow::Result<()>`
* **Responsibility**: Generates a standard-compliant ASCII FBX 7.4.0 asset containing an armature hierarchy, bind poses, and baked translation/rotation animation curves.
* **Outputs**: Unit `Result<()>`.

### `export_multi_person_bundle(out_dir: &Path, tracked_frames: &[MultiPersonFrame], fps: f64) -> anyhow::Result<()>`
* **Responsibility**: Partitions multi-person tracking sequences and exports individual JSON and FBX animation assets per actor ID.

### `PipelineConfig::load_or_default(path: &Path) -> Self`
* **Responsibility**: Loads pipeline configuration from a JSON file, or falls back to system defaults.

### `PipelineConfig::save(&self, path: &Path) -> anyhow::Result<()>`
* **Responsibility**: Persists current configuration settings to disk.

---

## 9. Real-Time DCC Streaming Server Subsystem (`src/network/`)

### `BLENDER_STREAM_PORT: u16 = 49168`
* **Responsibility**: Official default TCP loopback streaming port for Kinara DCC streaming.

### `StreamBoneRecord` (Struct)
* **Responsibility**: Binary payload record representing one bone's spatial transform in real-time streaming:
  `bone_id: u16`, `parent_id: u16`, `x: f32`, `y: f32`, `z: f32`, `qx: f32`, `qy: f32`, `qz: f32`, `qw: f32`, `confidence: f32`.

### `StreamRigSchema` (Struct)
* **Responsibility**: Declares actor ID, bone count, and hierarchical bone metadata transmitted upon client handshake.

### `BlenderStreamServer::bind(port: u16) -> anyhow::Result<Self>`
* **Responsibility**: Binds a non-blocking TCP socket listener on `127.0.0.1:<port>` for DCC client viewports.
* **Inputs**: Port number (default 49168).
* **Outputs**: Initialized `BlenderStreamServer`.

### `BlenderStreamServer::accept_new_connections(&mut self)`
* **Responsibility**: Polls for incoming TCP client connections without blocking the main mocap execution thread.

### `BlenderStreamServer::send_rig_declaration(&mut self, schema: &StreamRigSchema) -> anyhow::Result<()>`
* **Responsibility**: Broadcasts rig topology and bone definitions to connected DCC clients.

### `BlenderStreamServer::broadcast_frame(&mut self, actor_id: u32, frame_idx: u64, timestamp: f64, bones: &[StreamBoneRecord]) -> anyhow::Result<usize>`
* **Responsibility**: Packs and broadcasts binary frame transform packets to all active client sockets.
* **Outputs**: Count of connected clients successfully receiving the packet.

---

## 10. Blender 4.x Streaming Add-on Architecture (`blender_addon/kinara_stream/`)

### `rig.py`: Armature Hierarchy Management
* `RigTarget`: Encapsulates an active Blender armature target with bone lookup caches and edit mode initialization.
* `canonical_rigs()`: Scans Blender scene armatures for compatibility with the Kinara 60-joint schema.
* `matching_hierarchy()`: Validates parent-child link topology.
* `managed_collection()`: Organizes streaming rigs in dedicated Blender collections.
* `forget_rig(key: str)`: Clears cached runtime armature references.

### `stream.py`: TCP Network Receiver & Operator Dispatch
* `Receiver`: Non-blocking TCP network socket client connecting to Kinara on `127.0.0.1:49168`. Decodes binary bone frames and updates pose matrices.
* `inactive_rigs()`: Detects rigs that have stopped receiving motion frames.
* `KINARA_OT_StreamConnect`: Modal operator establishing socket connection and starting frame timer (`tick()`).
* `KINARA_OT_StreamDisconnect`: Modal operator cleanly closing TCP stream.
* `KINARA_OT_StreamClean`: Operator removing inactive or orphaned rigs from the viewport.

### `bake.py`: Non-Destructive Action Keyframing
* `BakeJob`: Keyframe action baker accumulating poses into Blender Action curves non-destructively.
* `KINARA_OT_StreamBake`: Operator committing baked keyframe actions to the NLA / action editor.

### `ui.py`: Viewport Sidebar Panel
* `KINARA_PT_StreamPanel`: 3D Viewport sidebar panel (`Kinara Stream`) with connection status, actor selector, bake controls, and stream telemetry.

### `constants.py`: Protocol Constants & Validation
* Binary protocol magic bytes, payload layouts, bone names array, and `PoseError`.

### `__init__.py`: Add-on Lifecycle
* `register()`, `unregister()`: Registers Blender property groups, operators, and UI panels.

---

## 11. CLI Orchestration & Pipeline Application Lifecycle (`src/main.rs`)

### `CliArgs` & `Commands`
* **Responsibility**: CLI interface powered by `clap`:
  - `Run`: Executes batch processing on a video file or frame directory.
  - `Stream`: Starts the live video ingest and TCP streaming server.
  - `Studio`: Launches interactive desktop pipeline session.
  - `Calibrate`: Executes multi-camera ChArUco calibration.
  - `Export`: Converts cached motion frames to JSON or FBX.
  - `Info`: Displays system, hardware, and model metadata.

### `PipelineSession::new(config: &PipelineConfig) -> anyhow::Result<Self>`
* **Responsibility**: Initializes the end-to-end pipeline session, allocating pose estimators, hand mesh estimators, biomechanical solvers, filters, trackers, and export writers.

### `PipelineSession::process_frame(&mut self, frame: &RgbImage) -> anyhow::Result<MultiPersonFrame>`
* **Responsibility**: Executes one complete processing cycle on an input frame:
  1. Downscaled body pose inference.
  2. Forearm vector and high-resolution hand ROI crop extraction.
  3. Hand mesh estimation / synthetic fallback generation.
  4. Multi-person track association.
  5. Biomechanical IK constraint enforcement (tendon coupling, fist abduction, planar hinges, bone lengths).
  6. Foot geometry derivation.
  7. OneEuro position filtering and foot lock ground stabilization.
  8. Canonical 60-joint mapping.
* **Outputs**: `MultiPersonFrame` ready for export or network streaming.

### `run_cli_pipeline(args: CliArgs) -> anyhow::Result<()>`
* **Responsibility**: Top-level command runner executing user-requested CLI operations with progress reporting and execution summaries.
