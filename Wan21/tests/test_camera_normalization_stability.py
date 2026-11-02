import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared")]

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from wan_utils.camera_trajectory import normalize_viewmats, normalize_viewmats_tensor
from wan_utils.training_resume import validate_resume_code_migration


class CameraNormalizationStabilityTests(unittest.TestCase):
    def test_large_finite_translation_cannot_contaminate_rotation(self):
        first = torch.tensor([
            [.0121908970, .9343888760, -.3560460806, -2.4546160698],
            [.9872175455, .0453411788, .1527930349, .0102027450],
            [.1589116603, -.3533576131, -.9218923450, 1.7876731157],
            [0., 0., 0., 1.],
        ])
        raw = first[None, None].repeat(1, 20, 1, 1)
        raw[0, 13, :3, 3] = torch.tensor([6.399410539855872e15, 4.036104892606054e16, 7.227234884517888e15])
        raw[0, 14, :3, 3] = torch.tensor([4.685874281316352e15, 3.973294861372621e16, 9.393033346809856e15])
        original = raw.clone()
        normalized = normalize_viewmats_tensor(raw)
        self.assertTrue(torch.isfinite(normalized).all())
        self.assertEqual(normalized.dtype, torch.float32)
        torch.testing.assert_close(normalized[0, 0], torch.eye(4), atol=0, rtol=0)
        torch.testing.assert_close(
            normalized[..., :3, :3], torch.eye(3).expand(1, 20, 3, 3), atol=1e-6, rtol=0)
        self.assertLessEqual(normalized[..., :3, 3].norm(dim=-1).max(), 1 + 1e-6)
        torch.testing.assert_close(normalized[..., 3, :],
                                   torch.tensor([0., 0., 0., 1.]).expand(1, 20, 4), rtol=0, atol=0)
        torch.testing.assert_close(raw, original, rtol=0, atol=0)
        # The problem is reproducible with the former 4x4 FP32 inverse.
        unsafe = raw @ torch.linalg.inv(raw[:, :1])
        self.assertGreater(float(unsafe[..., :3, :3].abs().max()), 1e5)

    def test_normal_cameras_keep_existing_geometry_and_numpy_convention(self):
        rng = np.random.default_rng(42)
        raw = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
        raw[:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(20, 3)) * .2).as_matrix()
        raw[:, :3, 3] = rng.normal(size=(20, 3))
        expected = normalize_viewmats(raw)
        actual = normalize_viewmats_tensor(torch.from_numpy(raw)[None])[0].numpy()
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=3e-6)

    def test_zero_translation_and_causal_scale_remain_correct(self):
        raw = torch.eye(4)[None, None].repeat(1, 20, 1, 1)
        normalized = normalize_viewmats_tensor(raw)
        torch.testing.assert_close(normalized, raw, rtol=0, atol=0)
        raw[0, :, 0, 3] = torch.arange(20) * .1
        first = normalize_viewmats_tensor(raw, reference_frames=8)
        raw[:, 8:, 0, 3] += 1e16
        second = normalize_viewmats_tensor(raw, reference_frames=8)
        torch.testing.assert_close(first[:, :8], second[:, :8], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(second).all())

    def test_non_homogeneous_and_nonfinite_inputs_are_rejected(self):
        raw = torch.eye(4)[None, None].repeat(1, 4, 1, 1)
        raw[0, 2, 3, 0] = .01
        with self.assertRaisesRegex(ValueError, "homogeneous"):
            normalize_viewmats_tensor(raw)
        raw[0, 2, 3, 0] = 0
        raw[0, 1, 0, 3] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            normalize_viewmats_tensor(raw)


class CodeMigrationTests(unittest.TestCase):
    def test_only_exact_authorized_code_delta_is_allowed(self):
        saved = {"settings": {"lr": 5e-6}, "data": {"id": 7}, "runtime": {"threads": 1},
                 "code": {"camera.py": "a" * 64, "trainer.py": "c" * 64}}
        current = copy.deepcopy(saved)
        current["code"]["camera.py"] = "b" * 64
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint_model_001200"
            checkpoint.mkdir()
            marker = checkpoint / "training_state.json"
            marker.write_text('{"complete":true,"step":1200}')
            migration = {
                "version": 1, "checkpoint": str(checkpoint.resolve()),
                "checkpoint_marker_sha256": hashlib.sha256(marker.read_bytes()).hexdigest(),
                "reason": "Rigid-camera numerical fix",
                "code_changes": {"camera.py": {"before": "a" * 64, "after": "b" * 64}},
            }
            path = Path(directory) / "migration.json"
            path.write_text(json.dumps(migration))
            self.assertEqual(validate_resume_code_migration(saved, current, checkpoint, path), migration["reason"])
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                validate_resume_code_migration(saved, current, checkpoint, None)
            for section, key, value in (
                ("settings", "lr", 1e-4), ("runtime", "threads", 2),
                ("data", "id", 8), ("code", "trainer.py", "d" * 64),
            ):
                changed = copy.deepcopy(current)
                changed[section][key] = value
                with self.subTest(section=section), self.assertRaises(ValueError):
                    validate_resume_code_migration(saved, changed, checkpoint, path)
            marker.write_text('{"complete":true,"step":1000}')
            with self.assertRaisesRegex(ValueError, "wrong-checkpoint"):
                validate_resume_code_migration(saved, current, checkpoint, path)


if __name__ == "__main__":
    unittest.main()
