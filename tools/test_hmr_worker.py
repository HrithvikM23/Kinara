"""Model-free worker tests: python -m unittest discover -s tools."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

TOOLS_DIR = str(Path(__file__).resolve().parent)
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import hmr_worker

try:
    import numpy as np
except ImportError:
    np = None


class HmrWorkerTests(unittest.TestCase):
    def make_pear_layout(self, engine):
        for name in hmr_worker.PEAR_ENGINE_FILES:
            path = engine / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    def worker(self, *args, env=None):
        return subprocess.run(
            [sys.executable, "-S", hmr_worker.__file__, *args],
            env=env, input=b"", capture_output=True, check=False, timeout=10,
        )

    def test_incomplete_pear_checkout_explains_setup_before_importing_dependencies(self):
        with TemporaryDirectory() as engine:
            env = dict(os.environ, KINARA_PEAR_ENGINE_DIR=engine)
            result = self.worker("--preflight", env=env)
        self.assertEqual(result.returncode, 1)
        response = json.loads(result.stdout)
        self.assertFalse(response["ready"])
        for detail in (str(Path(engine).resolve()), "models/pipeline/ehm_pipeline.py", "smpl_mean_params.npz", "KINARA_PEAR_ENGINE_DIR"):
            self.assertIn(detail, response["error"])

    def test_missing_explicit_checkpoint_is_not_silently_replaced(self):
        with TemporaryDirectory() as tmp:
            engine = Path(tmp)
            self.make_pear_layout(engine)
            checkpoint = engine / "wrong.pt"
            env = dict(os.environ, KINARA_PEAR_ENGINE_DIR=str(engine), KINARA_HMR_CHECKPOINT=str(checkpoint))
            result = self.worker("--preflight", env=env)
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"KINARA_HMR_CHECKPOINT does not point to a file: {checkpoint.resolve()}", json.loads(result.stdout)["error"])

    def test_missing_runtime_recommends_the_configured_python_environment(self):
        with TemporaryDirectory() as tmp:
            engine = Path(tmp)
            self.make_pear_layout(engine)
            checkpoint = engine / "pear_model.pt"
            checkpoint.touch()  # The worker must report the missing runtime before loading this file.
            env = dict(os.environ, KINARA_PEAR_ENGINE_DIR=str(engine), KINARA_HMR_CHECKPOINT=str(checkpoint))
            # -S skips site packages; also prevent externally injected site-packages paths.
            env.pop("PYTHONPATH", None)
            result = self.worker("--preflight", env=env)
        self.assertEqual(result.returncode, 1)
        error = json.loads(result.stdout)["error"]
        self.assertIn("No module named 'numpy'", error)
        self.assertIn(sys.executable, error)
        self.assertIn("KINARA_PYTHON", error)

    def test_pear_cpu_mode_fails_without_silently_falling_back(self):
        result = self.worker("--preflight", "--device", "cpu")
        self.assertEqual(result.returncode, 1)
        self.assertIn("requires CUDA", json.loads(result.stdout)["error"])

    def test_unsupported_adapters_fail_before_inference_or_fetch(self):
        for name in ("exmr", "flowhmr", "gvhmr", "gemx", "prompthmr"):
            with self.subTest(name=name):
                result = self.worker("--model", name, "--preflight")
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"'{name}' is not implemented", json.loads(result.stdout)["error"])
        with patch.object(hmr_worker.subprocess, "run") as run:
            with self.assertRaisesRegex(RuntimeError, "upstream video pipeline"):
                hmr_worker.fetch_hmr_assets("exmr")
        run.assert_not_called()

    def test_pear_rejects_checkpoint_missing_learned_weights(self):
        model = Mock()
        model.backbone.named_parameters.return_value = [("weight", Mock())]
        with self.assertRaisesRegex(RuntimeError, "missing 1 backbone parameters, including weight"):
            hmr_worker.load_pear_weights(model, {"backbone": {}})
        model.backbone.load_state_dict.assert_not_called()

    @unittest.skipIf(np is None, "rotation mapping requires NumPy (not model weights)")
    def test_smplx_to_kinara_reorders_each_hand_and_converts_only_the_root(self):
        # Distinct valid z rotations make each SMPL-X triplet identifiable.
        def rotations(start, count):
            angles = np.arange(start, start + count) * 0.05
            mats = np.repeat(np.eye(3, dtype=np.float32)[None], count, axis=0)
            mats[:, 0, 0] = mats[:, 1, 1] = np.cos(angles)
            mats[:, 1, 0] = np.sin(angles)
            mats[:, 0, 1] = -mats[:, 1, 0]
            return mats

        body = {
            "global_pose": rotations(1, 1)[0],
            "body_pose": rotations(2, 21),
            "left_hand_pose": rotations(23, 15),
            "right_hand_pose": rotations(38, 15),
        }
        with patch.object(hmr_worker, "np", np):
            kinara = hmr_worker.smplx_dict_to_52(body)
        self.assertEqual(kinara.shape, (52, 3, 3))
        np.testing.assert_array_equal(kinara[0], np.diag([1, -1, -1]) @ body["global_pose"])
        np.testing.assert_array_equal(kinara[1:22], body["body_pose"])
        for start, side in ((22, "left_hand_pose"), (37, "right_hand_pose")):
            for offset, src in enumerate((12, 0, 3, 9, 6)):
                idx = start + offset * 3
                np.testing.assert_array_equal(kinara[idx:idx + 3], body[side][src:src + 3])

    def test_batch_emits_frames_in_order_with_a_finite_fps(self):
        cv2 = Mock()
        cap = cv2.VideoCapture.return_value
        cap.get.return_value = float("nan")
        cap.read.side_effect = [(True, "first"), (True, "second"), (False, None)]
        cv2.cvtColor.side_effect = lambda frame, _: frame
        runner = Mock()
        runner.step.side_effect = [b"1", b"2"]
        output = io.BytesIO()
        with patch.dict("sys.modules", cv2=cv2):
            self.assertEqual(hmr_worker._run_batch_video(runner, "test.mp4", output), 0)
        self.assertEqual(output.getvalue(), b"12")
        self.assertEqual(runner.step.call_args_list, [call("first", 0.0), call("second", 1 / 30)])
        cap.release.assert_called_once()

    def test_self_test_pose_is_fixed_size(self):
        with patch.object(hmr_worker, "np", None):
            packet = hmr_worker.pack_self_test_pose(1.0)
        self.assertEqual(len(packet), 30 + 52 * 36)
        self.assertEqual(packet[:2], b"KP")

    def test_read_exact_into_handles_chunked_reads_and_eof(self):
        class ChunkedStream:
            def __init__(self, chunks):
                self._chunks = list(chunks)

            def readinto(self, mv):
                if not self._chunks:
                    return 0
                chunk = self._chunks.pop(0)
                n = min(len(mv), len(chunk))
                mv[:n] = chunk[:n]
                if n < len(chunk):
                    self._chunks.insert(0, chunk[n:])
                return n

        buf = bytearray(6)
        stream = ChunkedStream([b"ab", b"cdef"])
        self.assertEqual(hmr_worker._read_exact_into(stream, memoryview(buf)), 6)
        self.assertEqual(bytes(buf), b"abcdef")

        eof_buf = bytearray(5)
        self.assertEqual(hmr_worker._read_exact_into(ChunkedStream([b"xy"]), memoryview(eof_buf)), 2)
