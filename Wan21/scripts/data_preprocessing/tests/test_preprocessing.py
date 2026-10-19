import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
import lmdb
import numpy as np
import torch
from omegaconf import OmegaConf

import build_dl3dv_lmdb as short_dl3dv
import build_long_lmdb as long
import build_sekai_lmdb as short_sekai
import extract_sekai
import preprocessing_utils as inputs
from wan_utils.dataset import CameraMemoryLMDBDataset
from wan_utils.stage2_data import data_requirements, validate_temporal_metadata


class FakeVAE:
    def __init__(self, vae_path, device):
        if device.type != "cpu":
            raise AssertionError("Preprocessing tests must not use CUDA")

    def encode(self, pixel):
        frames = 1 + (pixel.shape[2] - 1) // 4
        return torch.zeros(
            (1, frames, 16, pixel.shape[3] // 8, pixel.shape[4] // 8),
            dtype=torch.float16,
        )


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mai-preprocessing-")
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.output = self.root / "output"
        self.vae_path = self.root / "fake-vae.pth"
        self.vae_path.write_bytes(b"fake VAE fixture; never loaded")

    def tearDown(self):
        self.temp.cleanup()

    def scene(self, name, frames=109, damaged_image=False):
        scene = self.raw / name
        images = scene / "images_8"
        images.mkdir(parents=True)
        image = images / "frame.png"
        if damaged_image:
            image.write_bytes(b"not a PNG")
        else:
            self.assertTrue(cv2.imwrite(str(image), np.full((8, 8, 3), 127, np.uint8)))
        meta = {
            "w": 8, "h": 8, "fl_x": 4, "fl_y": 4, "cx": 4, "cy": 4,
            "frames": [
                {"file_path": "images/frame.png", "transform_matrix": np.eye(4).tolist()}
                for _ in range(frames)
            ],
        }
        (scene / "transforms.json").write_text(json.dumps(meta))
        return scene, meta

    def run_builder(self, module, *extra):
        args = [
            "builder", "--data_dir", str(self.raw), "--output_dir", str(self.output),
            "--target_h", "8", "--target_w", "8",
            "--vae_path", str(self.vae_path),
        ]
        if module is long:
            args += ["--dataset", "dl3dv", "--min_latents", "28"]
        args += list(extra)
        stdout, stderr = io.StringIO(), io.StringIO()
        cpu = torch.device("cpu")
        with (
            mock.patch.object(sys, "argv", args),
            mock.patch.dict(os.environ, {"WORLD_SIZE": "1", "LOCAL_RANK": "0", "RANK": "0"}),
            mock.patch.object(module, "WanVAE", FakeVAE),
            mock.patch.object(torch, "device", return_value=cpu),
            mock.patch.object(torch.cuda, "empty_cache"),
            mock.patch.object(torch.cuda, "set_device", side_effect=AssertionError("CUDA")),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            module.main()
        return stdout.getvalue() + stderr.getvalue()

    def count(self):
        with lmdb.open(str(self.output / "data"), readonly=True, lock=False) as env:
            with env.begin() as txn:
                return int(txn.get(b"prompts_shape").decode())

    def test_stage2_skips_broken_json_and_keeps_valid_scene(self):
        bad = self.raw / "broken"
        bad.mkdir()
        (bad / "transforms.json").write_text("{")
        self.scene("valid")
        output = self.run_builder(long)
        self.assertEqual(self.count(), 1)
        self.assertIn("broken", output)
        self.assertIn("skip", output.lower())

    def test_stage2_does_not_transfer_the_full_video(self):
        self.scene("valid")
        original_to = torch.Tensor.to

        def transfer(tensor, *args, **kwargs):
            if tensor.ndim == 5 and tensor.shape[1] == 3:
                raise AssertionError("full video transferred before chunk encoding")
            return original_to(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "to", transfer):
            self.run_builder(long)
        self.assertEqual(self.count(), 1)

    def test_stage1_dl3dv_skips_broken_json(self):
        bad = self.raw / "broken"
        bad.mkdir()
        (bad / "transforms.json").write_text("{")
        self.scene("valid")
        output = self.run_builder(short_dl3dv)
        self.assertEqual(self.count(), 1)
        self.assertIn("broken", output)

    def test_stage2_logs_corrupt_frames_and_short_trajectories(self):
        corrupt, _ = self.scene("corrupt", damaged_image=True)
        short, _ = self.scene("short", frames=108)
        self.scene("valid", frames=109)
        output = self.run_builder(long)
        self.assertEqual(self.count(), 1)
        self.assertIn(f"[skip] {corrupt}:", output)
        self.assertIn(f"[skip] {short}/transforms.json:", output)

    def test_all_short_samples_fail_instead_of_succeeding(self):
        self.scene("short", frames=108)
        with self.assertRaisesRegex(RuntimeError, "No valid"):
            self.run_builder(long)
        self.assertFalse((self.output / "data").exists())

    def test_sekai_corrupt_decode_does_not_mask_error_with_unbound_variable(self):
        video = self.raw / "broken.mp4"
        video.write_bytes(b"not a video")
        np.savez(
            self.raw / "broken.npz",
            intrinsic=np.eye(3),
            extrinsic=np.repeat(np.eye(4)[None], 77, axis=0),
        )
        with self.assertRaisesRegex(RuntimeError, "No valid"):
            self.run_builder(short_sekai)

    def test_stage2_does_not_write_nan_camera_parameters(self):
        bad, meta = self.scene("nan_camera")
        meta["fl_x"] = float("nan")
        (bad / "transforms.json").write_text(json.dumps(meta))
        self.scene("valid")
        output = self.run_builder(long)
        self.assertEqual(self.count(), 1)
        self.assertIn("nan_camera", output)

    def test_stage2_rechecks_encoded_length(self):
        self.scene("scene", frames=109)

        def too_short(_self, pixel):
            return torch.zeros((1, 27, 16, 1, 1), dtype=torch.float16)

        with mock.patch.object(FakeVAE, "encode", too_short):
            with self.assertRaisesRegex(RuntimeError, "No valid"):
                self.run_builder(long)
        self.assertFalse((self.output / "data").exists())

    def test_dl3dv_invalid_metadata_is_rejected(self):
        _, valid = self.scene("template", frames=1)
        variants = [None, [], {}, {**valid, "frames": []}, {**valid, "frames": None}]
        for field, value in (
            ("w", 0), ("h", -1), ("fl_x", float("inf")), ("fl_y", -2),
            ("cy", None), ("cx", "bad"), ("w", True), ("fl_x", 10 ** 400),
        ):
            variants.append({**valid, field: value})
        for frame in (
            None, {}, {"file_path": None}, {"file_path": ""},
            {**valid["frames"][0], "transform_matrix": np.zeros((4, 4)).tolist()},
            {**valid["frames"][0], "transform_matrix": np.eye(3).tolist()},
        ):
            variants.append({**valid, "frames": [frame]})
        reflected = np.eye(4)
        reflected[0, 0] = -1
        variants.append({**valid, "frames": [{
            **valid["frames"][0], "transform_matrix": reflected.tolist(),
        }]})
        for index, meta in enumerate(variants):
            with self.subTest(index=index):
                path = self.root / "invalid.json"
                path.write_text(json.dumps(meta))
                with self.assertRaises(inputs.InvalidSampleError):
                    inputs.load_transforms(path)

    def test_dl3dv_missing_and_inconsistent_frames(self):
        scene, meta = self.scene("frames", frames=2)
        for file_path in ("images/missing.png", ""):
            with self.subTest(file_path=file_path):
                frames = copy.deepcopy(meta["frames"])
                frames[-1]["file_path"] = file_path
                with self.assertRaises(inputs.InvalidSampleError):
                    long.load_dl3dv_frames(scene, frames, 8, 8)
        self.assertTrue(cv2.imwrite(str(scene / "images_8/other.png"),
                                    np.zeros((16, 8, 3), np.uint8)))
        meta["frames"][-1]["file_path"] = "images/other.png"
        with self.assertRaisesRegex(inputs.InvalidSampleError, "dimensions"):
            long.load_dl3dv_frames(scene, meta["frames"], 8, 8)

    def test_sekai_camera_coverage_and_schema(self):
        path = self.root / "camera.npz"
        valid = {
            "intrinsic": np.eye(3),
            "extrinsic": np.repeat(np.eye(4)[None], 109, axis=0),
        }
        variants = [
            {}, {**valid, "intrinsic": np.ones(4)},
            {**valid, "extrinsic": np.empty((0, 4, 4))},
            {**valid, "extrinsic": np.repeat(np.eye(4)[None], 108, axis=0)},
            {**valid, "extrinsic": np.full((109, 4, 4), float("nan"))},
        ]
        for index, values in enumerate(variants):
            with self.subTest(index=index):
                np.savez(path, **values)
                with self.assertRaises(inputs.InvalidSampleError):
                    long.camera_sekai_long(path, np.arange(109), 28)
        with path.open("wb") as handle:
            np.save(handle, np.eye(3))
        with self.assertRaises(inputs.InvalidSampleError):
            long.camera_sekai_long(path, np.arange(109), 28)
        path.write_bytes(b"not an NPZ")
        with self.assertRaises(inputs.InvalidSampleError):
            long.camera_sekai_long(path, np.arange(109), 28)

    def test_valid_camera_values_and_frame_resizing_are_preserved(self):
        scene, meta = self.scene("valid", frames=109)
        for index, frame in enumerate(meta["frames"]):
            frame["transform_matrix"][0][3] = index / 10
        intrinsics, poses = long.camera_dl3dv_long(meta, 28)
        np.testing.assert_array_equal(intrinsics, [0.5, 0.5, 0.5, 0.5])
        np.testing.assert_allclose(poses[:, 0], -np.arange(28) * 0.4, atol=1e-6)
        np.testing.assert_array_equal(poses[:, 1:3], 0)
        np.testing.assert_allclose(np.abs(poses[:, 3]), 1)
        tensor = long.load_dl3dv_frames(scene, meta["frames"], 16, 16)
        old = torch.full((1, 3, 109, 8, 8), 127.0)
        old = torch.nn.functional.interpolate(
            old, size=(109, 16, 16), mode="trilinear", align_corners=False,
        )[0]
        torch.testing.assert_close(tensor, (old / 255.0 - 0.5) * 2.0, rtol=0, atol=0)

    def test_encoded_nonfinite_and_shape_mismatches(self):
        latents = np.zeros((28, 16, 1, 1), np.float16)
        intrinsics = np.array([0.5, 0.5, 0.5, 0.5], np.float32)
        poses = np.zeros((28, 7), np.float32)
        poses[:, -1] = 1
        inputs.validate_encoded_sample(latents, intrinsics, poses, 8, 8, min_latents=28)
        for latent, pose in (
            (latents[:27], poses[:27]), (latents, poses[:-1]),
            (latents[:, :15], poses), (latents + np.nan, poses),
            (latents, poses * np.nan),
        ):
            with self.subTest(shape=latent.shape, pose_shape=pose.shape):
                with self.assertRaises(inputs.InvalidSampleError):
                    inputs.validate_encoded_sample(latent, intrinsics, pose, 8, 8, min_latents=28)

    def test_invalid_cli_arguments_fail_before_model_or_output(self):
        for args in (
            ("--target_h", "0"), ("--target_w", "7"), ("--min_latents", "24"),
            ("--target_frames", "-1"), ("--procs_per_gpu", "0"),
            ("--data_dir", str(self.root / "missing")),
            ("--dataset", "sekai", "--target_frames", "108"),
        ):
            with self.subTest(args=args):
                with mock.patch.object(FakeVAE, "__init__", side_effect=AssertionError("VAE initialized")):
                    with self.assertRaises(SystemExit) as caught:
                        self.run_builder(long, *args)
                    self.assertEqual(caught.exception.code, 2)
                self.assertFalse(self.output.exists())

    def video(self, stem, frames=109):
        path = self.raw / f"{stem}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 16, (64, 64))
        self.assertTrue(writer.isOpened(), "OpenCV mp4v encoder is required for this test")
        try:
            for index in range(frames):
                writer.write(np.full((64, 64, 3), index % 255, np.uint8))
        finally:
            writer.release()
        np.savez(
            self.raw / f"{stem}.npz",
            intrinsic=np.eye(3),
            extrinsic=np.repeat(np.eye(4)[None], frames, axis=0),
        )
        return path

    def test_stage2_sekai_real_decode_short_corrupt_and_valid(self):
        self.video("short", 108)
        self.video("valid", 109)
        (self.raw / "broken.mp4").write_bytes(b"not a video")
        (self.raw / "broken.npz").write_bytes(b"not a camera")
        output = self.run_builder(long, "--dataset", "sekai")
        self.assertEqual(self.count(), 1)
        self.assertIn(f"[skip] {self.raw}/broken.mp4:", output)
        self.assertIn(f"[skip] {self.raw}/short.mp4:", output)
        with lmdb.open(str(self.output / "data"), readonly=True, lock=False) as env:
            with env.begin() as txn:
                self.assertEqual(np.frombuffer(txn.get(b"lengths_0_data"), np.int32)[0], 28)
                self.assertEqual(len(txn.get(b"poses_0_data")), 28 * 7 * 4)
                timing = validate_temporal_metadata(txn.get(b"temporal_0_data"), 28)
                self.assertEqual(timing["sampling"], "fixed_fps")
                self.assertEqual(timing["source_fps"], 16)
                self.assertEqual(timing["video_frames"], 109)

    def test_fixed_fps_sampling_preserves_duration_and_never_pads(self):
        short = long._decimation_indices(300, 957, 30, 16)
        minute = long._decimation_indices(1800, 957, 30, 16)
        longer = long._decimation_indices(2700, 957, 30, 16)
        self.assertEqual(len(short), 157)
        self.assertEqual((len(short) + 3) // 4, 40)
        self.assertEqual(len(minute), 957)
        np.testing.assert_array_equal(minute, longer)
        for indices in (short, minute, longer):
            self.assertTrue(np.all(np.diff(indices) > 0))
            np.testing.assert_allclose(indices / 30, np.arange(len(indices)) / 16, atol=1 / 60)
            self.assertEqual((len(indices) - 1) % 4, 0)
        self.assertLess(longer[-1] / 30, 60)
        with self.assertRaises(inputs.InvalidSampleError):
            long._decimation_indices(300, 957, 15, 16)

    def test_resampled_camera_indices_match_vae_frames(self):
        path = self.raw / "camera.npz"
        extrinsic = np.tile(np.eye(4), (1800, 1, 1))
        extrinsic[:, 0, 3] = np.arange(1800)
        np.savez(path, intrinsic=np.eye(3), extrinsic=extrinsic)
        indices = long._decimation_indices(1800, 957, 30, 16)
        _, poses = long.camera_sekai_long(path, indices, 240)
        np.testing.assert_array_equal(poses[:, 0], indices[::4])

    def test_long_video_windows_keep_the_tail_without_time_stretching(self):
        indices = long._decimation_indices(1800, 1800, 30, 16)
        windows = long._trajectory_windows(indices, 493)
        self.assertEqual([len(window) for window in windows], [493, 493])
        self.assertEqual(windows[0][0], indices[0])
        self.assertEqual(windows[-1][-1], indices[-1])
        np.testing.assert_array_equal(np.unique(np.concatenate(windows)), indices)
        for window in windows:
            self.assertTrue(np.all(np.diff(window) > 0))
            self.assertLessEqual(abs((window[-1] - window[0]) / 30 - 492 / 16), 1 / 30)
        for count in (125, 330, 957, 1437):
            pieces = long._trajectory_windows(np.arange(count), 493)
            self.assertTrue(all((len(piece) - 1) % 4 == 0 and len(piece) <= 493 for piece in pieces))
            self.assertEqual(pieces[-1][-1], 4 * ((count - 1) // 4))
        self.assertEqual(long._trajectory_windows(np.arange(330), 493)[0].shape, (329,))

    def test_builder_records_each_window_origin_and_source_group(self):
        self.video("long", 957)
        self.run_builder(long, "--dataset", "sekai", "--target_frames", "493")
        self.assertEqual(self.count(), 2)
        with lmdb.open(str(self.output / "data"), readonly=True, lock=False) as env:
            with env.begin() as txn:
                first = validate_temporal_metadata(txn.get(b"temporal_0_data"), 124)
                last = validate_temporal_metadata(txn.get(b"temporal_1_data"), 124)
                self.assertEqual(first["source_id"], last["source_id"])
                self.assertEqual(first["source_start_frame"], 0)
                self.assertEqual(last["source_end_frame"], 956)
                self.assertGreater(last["source_start_frame"], 0)

    def test_default_curriculum_is_just_above_thirty_seconds(self):
        config = OmegaConf.load(Path(__file__).resolve().parents[3] / "configs/causal_camera_memory.yaml")
        self.assertEqual(list(config.horizon_frames), [32, 64, 124])
        self.assertEqual(data_requirements(config), (16, 32, 493))
        self.assertGreaterEqual(493 / config.video_fps, 30)
        self.assertLess(493 / config.video_fps, 31)

    def test_training_config_drives_preprocessing_defaults_and_rejects_conflicts(self):
        config = OmegaConf.create({
            "video_fps": 16, "memory_frames": 20, "pred_latent_size": 4,
            "replay_chunks": 2, "horizon_frames": [32, 64, 128, 240],
        })
        self.assertEqual(data_requirements(config), (16, 32, 957))
        path = self.root / "training.yaml"
        OmegaConf.save(config, path)
        argv = ["builder", "--dataset", "sekai", "--data_dir", str(self.raw),
                "--output_dir", str(self.output), "--training_config", str(path)]
        with mock.patch.object(sys, "argv", argv):
            args = long.parse_args()
        self.assertEqual((args.target_fps, args.min_latents, args.target_frames), (16, 32, 957))
        for override in (["--target_frames", "509"], ["--min_latents", "28"], ["--target_fps", "8"]):
            with mock.patch.object(sys, "argv", argv + override), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    long.parse_args()
        config.horizon_frames = [32, 64, 128]
        self.assertEqual(data_requirements(config), (16, 32, 509))

    def test_training_resolution_is_derived_and_conflicts_fail_before_encoding(self):
        config = OmegaConf.create({
            "video_fps": 16, "memory_frames": 20, "pred_latent_size": 4,
            "replay_chunks": 2, "horizon_frames": [32, 64, 124],
            "image_or_video_shape": [1, 24, 16, 32, 56],
        })
        path = self.root / "training.yaml"
        OmegaConf.save(config, path)
        argv = ["builder", "--dataset", "sekai", "--data_dir", str(self.raw),
                "--output_dir", str(self.output), "--training_config", str(path)]
        with mock.patch.object(sys, "argv", argv):
            args = long.parse_args()
        self.assertEqual((args.target_h, args.target_w), (256, 448))
        with mock.patch.object(sys, "argv", argv + ["--target_h", "480"]), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                long.parse_args()
        self.assertFalse(self.output.exists())

    def test_stage2_existing_source_library_is_reused_unless_restart_is_explicit(self):
        self.scene("valid")
        self.run_builder(long)
        with mock.patch.object(FakeVAE, "__init__", side_effect=AssertionError("VAE loaded")):
            self.assertIn("verified published output", self.run_builder(long))
        self.run_builder(long, "--no-resume")
        self.assertEqual(self.count(), 1)

    def test_all_builder_help_and_auto_resume_defaults(self):
        for module in (short_sekai, short_dl3dv, long):
            with self.subTest(builder=module.__name__):
                output = io.StringIO()
                with mock.patch.object(sys, "argv", ["builder", "--help"]), \
                        contextlib.redirect_stdout(output):
                    with self.assertRaises(SystemExit) as caught:
                        module.parse_args()
                self.assertEqual(caught.exception.code, 0)
                self.assertIn("--no-resume", output.getvalue())
                self.assertNotIn("--overwrite", output.getvalue())
                self.assertNotIn("--verify_legacy", output.getvalue())
                argv = ["builder", "--data_dir", str(self.raw), "--output_dir", str(self.output)]
                if module is long:
                    argv += ["--dataset", "dl3dv"]
                with mock.patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0"}):
                    with mock.patch.object(sys, "argv", argv):
                        parsed = module.parse_args()
                    self.assertTrue(parsed.resume)
                    limit = parsed.max_scenes if module is short_dl3dv else parsed.max_videos
                    self.assertEqual(limit, 0)
                    with mock.patch.object(sys, "argv", [*argv, "--no-resume"]):
                        self.assertFalse(module.parse_args().resume)
                self.assertFalse(self.output.exists())

    def test_restart_cannot_target_raw_data(self):
        for module in (short_sekai, short_dl3dv, long):
            with self.subTest(builder=module.__name__):
                with self.assertRaises(SystemExit) as caught:
                    self.run_builder(module, "--output_dir", str(self.raw), "--no-resume")
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse((self.raw / ".rank_0").exists())

    def test_decoder_timestamp_failure_is_an_explicit_invalid_sample(self):
        reader = mock.MagicMock()
        reader.__len__.return_value = 109
        reader.get_avg_fps.return_value = 16
        reader.get_frame_timestamp.side_effect = RuntimeError("corrupt timestamp table")
        with mock.patch.object(inputs, "_video_reader", return_value=reader):
            with self.assertRaisesRegex(inputs.InvalidSampleError, "cannot probe video timestamps"):
                inputs.video_frame_metadata("corrupt.mp4")

    def test_short_30fps_source_is_not_mistaken_for_long_training_data(self):
        self.video("short", 180)
        original = inputs.video_frame_metadata
        with mock.patch.object(long, "video_frame_metadata", return_value=(180, 30)):
            with self.assertRaisesRegex(RuntimeError, "No valid"):
                self.run_builder(long, "--dataset", "sekai")
        self.assertEqual(original(self.raw / "short.mp4"), (180, 16))

    def test_opencv_video_fallback_and_empty_indices(self):
        path = self.video("valid", 5)
        with mock.patch.object(inputs, "decord", None):
            self.assertEqual(inputs.video_frame_count(path), 5)
            self.assertEqual(inputs.video_frame_metadata(path), (5, 16))
            self.assertEqual(inputs.load_video_indices(path, np.arange(5), 8, 8).shape, (3, 5, 8, 8))
            with self.assertRaises(inputs.InvalidSampleError):
                inputs.load_video_indices(path, [], 8, 8)
            (self.raw / "broken.mp4").write_bytes(b"not a video")
            with self.assertRaises(inputs.InvalidSampleError):
                inputs.video_frame_count(self.raw / "broken.mp4")

    def test_opencv_failed_seek_is_reported_and_capture_is_released(self):
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.get.return_value = 109
        capture.set.return_value = False
        with (
            mock.patch.object(inputs, "decord", None),
            mock.patch.object(inputs.cv2, "VideoCapture", return_value=capture),
        ):
            with self.assertRaisesRegex(inputs.InvalidSampleError, "cannot seek"):
                inputs.load_video_indices("unseekable.mp4", np.arange(109), 8, 8)
        capture.release.assert_called_once()
        capture.read.assert_not_called()

    def test_decode_failure_after_probe_still_allows_later_samples(self):
        self.video("bad", 77)
        self.video("good", 77)
        original = short_sekai.load_video_frames

        def decode(path, *args, **kwargs):
            if Path(path).stem == "bad":
                raise inputs.InvalidSampleError("truncated frame stream")
            return original(path, *args, **kwargs)

        with mock.patch.object(short_sekai, "load_video_frames", side_effect=decode):
            output = self.run_builder(short_sekai)
        self.assertEqual(self.count(), 1)
        self.assertIn("truncated frame stream", output)

    def test_model_errors_are_not_silently_treated_as_bad_input(self):
        self.scene("valid")
        with mock.patch.object(FakeVAE, "encode", side_effect=RuntimeError("model failure")):
            with self.assertRaisesRegex(RuntimeError, "model failure"):
                self.run_builder(long)
        self.assertFalse((self.output / "data").exists())

    def test_caption_csv_validation(self):
        path = self.root / "captions.csv"
        path.write_text("wrong,caption\nvideo.mp4,test\n")
        with self.assertRaisesRegex(ValueError, "videoFile"):
            inputs.read_captions(path)
        with self.assertRaises(FileNotFoundError):
            inputs.read_captions(self.root / "missing.csv")
        path.write_text("videoFile,caption\nvideo.mp4\n,invalid\n")
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(inputs.read_captions(path), {"video": ""})
        self.assertIn("missing videoFile", stderr.getvalue())

    def test_stage2_lmdb_is_readable_by_the_training_dataset_at_minimum_length(self):
        self.scene("minimum", frames=109)
        self.run_builder(long)
        for select_prob in (0.0, 1.0):
            with self.subTest(select_prob=select_prob):
                dataset = CameraMemoryLMDBDataset(str(self.output / "data"),
                                                  select_prob=select_prob, n_fov_points=128)
                try:
                    sample = dataset[0]
                    self.assertEqual(tuple(sample["clean_latent"].shape), (24, 16, 1, 1))
                    self.assertEqual(tuple(sample["viewmats"].shape), (24, 4, 4))
                    self.assertEqual(tuple(sample["Ks"].shape), (24, 3, 3))
                    self.assertEqual(tuple(sample["memory_mask"].shape), (24,))
                    self.assertEqual(int(sample["memory_mask"].sum()), 20)
                    self.assertTrue(torch.isfinite(sample["viewmats"]).all())
                    self.assertTrue(torch.isfinite(sample["Ks"]).all())
                finally:
                    dataset.env.close()


class SekaiExtractionTests(unittest.TestCase):
    def test_default_output_matches_raw_dataset_root(self):
        with (
            mock.patch.object(sys, "argv", ["extract_sekai"]),
            mock.patch.object(extract_sekai, "extract") as extract,
        ):
            extract_sekai.main()
        extract.assert_called_once_with(
            Path("data/raw/Sekai"), Path("data/raw/sekai-game-walking"), 0, False,
        )

    def test_split_archive_extracts_flat_pairs_and_checks_existing_crc(self):
        with tempfile.TemporaryDirectory(prefix="mai-sekai-extraction-") as temporary:
            root = Path(temporary)
            source = root / "Sekai"
            source.mkdir()
            output = root / "sekai-game-walking"
            archive_bytes = io.BytesIO()
            with zipfile.ZipFile(archive_bytes, "w") as archive:
                archive.writestr("nested/scene.mp4", b"video")
                archive.writestr("nested/scene.npz", b"camera")
            payload = archive_bytes.getvalue()
            midpoint = len(payload) // 2
            (source / "sekai-game-walking.zip.part_aa").write_bytes(payload[:midpoint])
            (source / "sekai-game-walking.zip.part_ab").write_bytes(payload[midpoint:])
            with contextlib.redirect_stdout(io.StringIO()):
                extract_sekai.extract(source, output)
                extract_sekai.extract(source, output, skip_existing=True)
            self.assertEqual((output / "scene.mp4").read_bytes(), b"video")
            self.assertEqual((output / "scene.npz").read_bytes(), b"camera")
            self.assertFalse((output / "nested").exists())
            (output / "scene.mp4").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "does not match archive"):
                extract_sekai.extract(source, output, skip_existing=True)


if __name__ == "__main__":
    unittest.main()
