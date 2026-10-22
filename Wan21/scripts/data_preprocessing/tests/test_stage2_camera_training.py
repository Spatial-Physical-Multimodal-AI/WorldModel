from contextlib import redirect_stdout
import io
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared"), str(Path(__file__).resolve().parents[1])]

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch

from model.camera_memory_diffusion import CameraMemoryDiffusion
from pipeline.camera_memory_inference import CameraMemoryInferencePipeline
from wan_utils.camera_trajectory import (
    load_stage2_npz_viewmats, normalize_viewmats, normalize_viewmats_tensor, parse_trajectory,
)
from wan_utils.complementary_memory import (
    latent_descriptor, select_complementary_window, select_complementary_windows,
)
from wan_utils.dataset import CameraMemoryLMDBDataset, build_viewmats_and_Ks
from wan_utils.scheduler import FlowMatchScheduler
from wan_utils.stage2_data import data_requirements, training_resolution, validate_training_config


def config():
    return OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / "Wan21/configs/causal_camera_memory.yaml"),
        {"mixed_precision": False, "gradient_checkpointing": False, "guidance_scale": 1,
         "replay_denoising_steps": 2},
    )


def trajectory(frames):
    poses = np.zeros((frames, 7), dtype=np.float32)
    poses[:, 0] = np.arange(frames) * 0.2
    poses[:, 2] = np.arange(frames) * -0.1
    poses[:, 3:] = Rotation.from_euler("y", np.arange(frames) * 0.01).as_quat()
    return poses


class RecordingGenerator(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))
        self.model = torch.nn.Identity()
        self.use_camera = True
        self.calls = []
        self.inputs = []
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)

    def get_scheduler(self):
        return self.scheduler

    def forward(self, noisy_image_or_video, conditional_dict, timestep, viewmats, Ks,
                memory_prefix_frames):
        flow = noisy_image_or_video * self.scale
        if flow.requires_grad:
            flow.retain_grad()
        self.calls.append((viewmats.detach().clone(), memory_prefix_frames, flow))
        self.inputs.append((noisy_image_or_video.detach().clone(), timestep.detach().clone()))
        return flow, noisy_image_or_video - flow


class Stage2CameraTrainingTests(unittest.TestCase):
    def test_stage1_stage2_camera_converters_agree_on_the_same_source_frames(self):
        import build_dl3dv_lmdb as stage1_dl3dv
        import build_sekai_lmdb as stage1_sekai
        import build_long_lmdb as stage2

        raw, _ = build_viewmats_and_Ks([0.5, 0.8, 0.5, 0.5], trajectory(100), normalize=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.npz"
            np.savez(path, intrinsic=np.array([[0.5, 0, 0.5], [0, 0.8, 0.5], [0, 0, 1]]),
                     extrinsic=raw)
            with mock.patch.multiple(stage1_sekai, MAX_FRAMES=77, N_LATENT=20):
                old = stage1_sekai.camera_from_npz(path, 12)
            new = stage2.camera_sekai_long(path, np.arange(12, 89), 20)
            for expected, actual in zip(old, new):
                np.testing.assert_array_equal(expected, actual)
        meta = {
            "w": 800, "h": 600, "fl_x": 400, "fl_y": 450, "cx": 400, "cy": 300,
            "frames": [{"transform_matrix": matrix.tolist()} for matrix in np.linalg.inv(raw)],
        }
        with mock.patch.multiple(stage1_dl3dv, MAX_FRAMES=77, N_LATENT=20):
            old = stage1_dl3dv.camera_from_transforms(meta, 12)
        new = stage2.camera_dl3dv_long({**meta, "frames": meta["frames"][12:89]}, 20)
        for expected, actual in zip(old, new):
            np.testing.assert_array_equal(expected, actual)

    def test_translation_axes_and_local_turns_match_opencv(self):
        for key, direction in (
            ("w", [0, 0, 1]), ("s", [0, 0, -1]), ("a", [-1, 0, 0]),
            ("d", [1, 0, 0]), ("u", [0, -1, 0]), ("dn", [0, 1, 0]),
        ):
            with self.subTest(key=key):
                camera = np.linalg.inv(normalize_viewmats(parse_trajectory(f"{key}*4")))
                np.testing.assert_allclose(camera[-1, :3, 3], direction, atol=1e-6)
        for key, axis, sign in (("j", 0, -1), ("l", 0, 1), ("i", 1, -1), ("k", 1, 1)):
            camera = np.linalg.inv(parse_trajectory(f"{key}*1,w*1"))
            self.assertGreater(camera[1, axis, 2] * sign, 0)
            np.testing.assert_allclose(
                camera[2, :3, 3] - camera[1, :3, 3], camera[1, :3, 2] * 0.08, atol=1e-7)
            self.assertAlmostEqual(float(camera[1, 2, 2]), float(np.cos(np.radians(9))), places=6)

    def test_window_normalization_matches_stage1_and_uses_one_scale(self):
        poses = trajectory(20)
        intrinsic = np.array([0.5, 0.8, 0.5, 0.5], dtype=np.float32)
        stage1, K = build_viewmats_and_Ks(intrinsic, poses)
        raw, raw_K = build_viewmats_and_Ks(intrinsic, poses, normalize=False)
        torch.testing.assert_close(
            normalize_viewmats_tensor(torch.from_numpy(raw)[None])[0],
            torch.from_numpy(stage1), atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(raw_K, K)
        np.testing.assert_allclose(stage1[0], np.eye(4), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(stage1[:, :3, 3], axis=1).max()), 1, places=6)
        centers = np.linalg.inv(stage1)[:, :3, 3]
        original = np.linalg.inv(raw)[:, :3, 3]
        mask = np.abs(original) > 1e-5
        ratios = centers[mask] / original[mask]
        np.testing.assert_allclose(ratios, ratios[0], rtol=2e-5)
        rotation_only = torch.from_numpy(parse_trajectory("j*8"))[None]
        self.assertTrue(torch.isfinite(normalize_viewmats_tensor(rotation_only)).all())
        self.assertEqual(torch.count_nonzero(normalize_viewmats_tensor(rotation_only)[:, :, :3, 3]), 0)

    def test_future_poses_cannot_change_selected_or_replay_cameras(self):
        dataset = CameraMemoryLMDBDataset.__new__(CameraMemoryLMDBDataset)
        for name, value in (
            ("memory_frames", 20), ("temporal_context_size", 8), ("pred_latent_size", 4),
            ("window_frames", 24), ("include_replay", True), ("replay_chunks", 2),
            ("include_bootstrap", True), ("horizon_tail_probability", 0),
            ("memory_strategy", "complementary"), ("bank_capacity", 16), ("memory_ridge", 0.05),
            ("temporal_metadata", [{"sampling": "fixed_fps"}]),
        ):
            setattr(dataset, name, value)
        latents = np.random.default_rng(12).normal(size=(124, 16, 2, 2)).astype(np.float16)
        poses = trajectory(124)
        K = np.array([0.5, 0.8, 0.5, 0.5], dtype=np.float32)
        with mock.patch.object(dataset, "_read_sample", return_value=(latents, "test", K, poses)), \
                mock.patch("wan_utils.dataset.random.randrange", return_value=28):
            first = dataset[(0, 32)]
        poses[32:, :3] *= 100
        with mock.patch.object(dataset, "_read_sample", return_value=(latents, "test", K, poses)), \
                mock.patch("wan_utils.dataset.random.randrange", return_value=28):
            second = dataset[(0, 32)]
        for name in ("viewmats", "replay_viewmats", "bootstrap_viewmats", "frame_indices"):
            torch.testing.assert_close(first[name], second[name], rtol=0, atol=0)
        self.assertAlmostEqual(first["viewmats"][:, :3, 3].norm(dim=-1).max().item(), 1, places=6)
        for cameras in first["replay_viewmats"]:
            self.assertAlmostEqual(cameras[:, :3, 3].norm(dim=-1).max().item(), 1, places=6)

    def test_replay_windows_share_one_bank_without_changing_selection(self):
        latents = np.random.default_rng(4).normal(size=(64, 16, 2, 2)).astype(np.float16)
        cameras, _ = build_viewmats_and_Ks([0.5, 0.8, 0.5, 0.5], trajectory(64), normalize=False)
        targets = [48, 52, 56]
        expected = [select_complementary_window(latents, cameras, current) for current in targets]
        with mock.patch("wan_utils.complementary_memory.latent_descriptor", wraps=latent_descriptor) as describe:
            actual = select_complementary_windows(latents, cameras, targets)
        self.assertEqual(expected, actual)
        self.assertEqual(describe.call_count, 56 // 4)

    def test_npz_inference_preserves_preprocessing_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.npz"
            cameras = np.tile(np.eye(4), (1800, 1, 1))
            cameras[:, 0, 3] = np.arange(1800)
            np.savez(path, extrinsic=cameras)
            views = load_stage2_npz_viewmats(path, 124, 16, source_fps=30)
            np.testing.assert_array_equal(views[:, 0, 3], np.rint(np.arange(124) * 4 * 30 / 16))
            self.assertEqual(views[-1, 0, 3], 922)
            shifted = load_stage2_npz_viewmats(path, 124, 16, source_fps=30, start_frame=100)
            np.testing.assert_array_equal(shifted[:, 0, 3], views[:, 0, 3] + 100)
            with self.assertRaisesRegex(ValueError, "too short"):
                load_stage2_npz_viewmats(path, 244, 16, source_fps=30)
            with self.assertRaisesRegex(ValueError, "paired MP4"):
                load_stage2_npz_viewmats(path, 124, 16)

    def test_all_training_modes_normalize_only_their_actual_camera_window(self):
        args = config()
        generator = RecordingGenerator()
        with mock.patch("model.camera_diffusion.WanDiffusionWrapper", return_value=generator), \
                mock.patch("wan_utils.wan_wrapper.WanTextEncoder", return_value=torch.nn.Identity()), \
                mock.patch("wan_utils.wan_wrapper.WanVAEWrapper", side_effect=AssertionError("Unused VAE loaded")):
            model = CameraMemoryDiffusion(args, torch.device("cpu"))
        self.assertFalse(hasattr(model, "vae"))
        clean = torch.randn(1, 24, 16, 2, 2)
        raw, K = build_viewmats_and_Ks([0.5, 0.8, 0.5, 0.5], trajectory(40), normalize=False)
        cameras = torch.from_numpy(raw)[None]
        intrinsics = torch.from_numpy(K)[None]
        indices = torch.tensor([[0, 1, 2, 3, *range(12, 32)]])
        replay_indices = torch.tensor([[
            [*range(20), *range(20, 24)], [*range(24)],
        ]])
        replay_indices[:, 1] = torch.arange(4, 28)
        batch = {
            "bootstrap_latent": clean, "bootstrap_viewmats": cameras[:, :24],
            "bootstrap_Ks": intrinsics[:, :24],
            "replay_latent": torch.randn(1, 2, 24, 16, 2, 2),
            "replay_viewmats": cameras[:, replay_indices[0]],
            "replay_Ks": intrinsics[:, replay_indices[0]],
            "replay_frame_indices": replay_indices,
        }
        memory_mask = torch.arange(24)[None] < 20
        for prefix, replay in [(0, False), (4, False), (16, False), (None, False), (None, True)]:
            generator.calls.clear()
            generator.inputs.clear()
            generator.zero_grad()
            loss, metrics = model.generator_loss(
                list(clean.shape), {}, {}, clean, viewmats=cameras[:, indices[0]],
                Ks=intrinsics[:, indices[0]], memory_mask=memory_mask, frame_indices=indices,
                replay_dict=batch, use_replay=replay, bootstrap_prefix_frames=prefix)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(generator.scale.grad))
            for viewmats, _, _ in generator.calls:
                self.assertAlmostEqual(viewmats[:, :, :3, 3].norm(dim=-1).max().item(), 1, places=5)
                torch.testing.assert_close(viewmats[:, 0], torch.eye(4)[None], atol=1e-6, rtol=1e-6)
            final_flow = generator.calls[-1][2]
            self.assertEqual(torch.count_nonzero(final_flow.grad[:, :metrics["prefix_frames"]]), 0)
            self.assertGreater(torch.count_nonzero(final_flow.grad[:, metrics["prefix_frames"]:]), 0)
            if replay:
                self.assertEqual(len(generator.calls), 5)
                self.assertTrue(all(not flow.requires_grad for _, _, flow in generator.calls[:-1]))
                self.assertAlmostEqual(generator.inputs[0][1][0, -1].item(), 200, places=4)
                self.assertAlmostEqual(generator.inputs[2][1][0, -1].item(), 200, places=4)

    def test_reconstruction_replay_uses_only_paired_past_without_cfg(self):
        generator = RecordingGenerator()
        args = config()
        args.guidance_scale = 8
        model = CameraMemoryDiffusion.__new__(CameraMemoryDiffusion)
        torch.nn.Module.__init__(model)
        model.args, model.device, model.dtype = args, torch.device("cpu"), torch.float32
        model.generator = generator
        model.scheduler = generator.scheduler
        for name in ("memory_frames", "pred_latent_size", "memory_sigma_max", "recent_sigma_max",
                     "clean_memory_prob", "inference_memory_sigma", "num_train_timestep",
                     "num_frame_per_block", "timestep_shift", "guidance_scale", "replay_start_sigma"):
            setattr(model, name, getattr(args, name))
        model.replay_steps = 2
        model.independent_first_frame = False
        sequence = torch.randn(1, 32, 16, 2, 2)
        indices = torch.tensor([[*range(4), *range(12, 32)]])
        previous = torch.tensor([[[*range(24)], [*range(4), *range(8, 28)]]])
        cameras = torch.eye(4)[None, None].repeat(1, 32, 1, 1)
        intrinsics = torch.eye(3)[None, None].repeat(1, 32, 1, 1)
        replay = {
            "replay_latent": sequence[:, previous[0]],
            "replay_frame_indices": previous,
            "replay_viewmats": cameras[:, previous[0]], "replay_Ks": intrinsics[:, previous[0]],
        }
        snapshots = []
        for future in (sequence, sequence.clone()):
            if snapshots:
                future[:, 28:] += 100
            generator.inputs.clear()
            torch.manual_seed(19)
            model.generator_loss(
                [1, 24, 16, 2, 2], {}, {"unused_unconditional": True},
                future[:, indices[0]], viewmats=cameras[:, indices[0]], Ks=intrinsics[:, indices[0]],
                memory_mask=torch.arange(24)[None] < 20, frame_indices=indices,
                replay_dict=replay, use_replay=True)
            self.assertEqual(len(generator.inputs), 5)
            snapshots.append([window for window, _ in generator.inputs[:4]])
        for reference, actual in zip(*snapshots):
            self.assertTrue(torch.equal(reference, actual))

    def test_bad_budgets_and_training_modes_fail_before_model_loading(self):
        valid = config()
        validate_training_config(valid)
        self.assertEqual(training_resolution(valid), (480, 832))
        for changes in (
            {"memory_frames": 20.5}, {"temporal_context_size": 7},
            {"memory_bank_capacity": 1}, {"memory_ridge": float("nan")},
            {"teacher_forcing": True}, {"independent_first_frame": True},
            {"model_kwargs": {"timestep_shift": 4}},
            {"image_or_video_shape": [1, 24, 16, 59, 104]},
            {"gc_interval": 0}, {"grad_accum_steps": 0}, {"horizon_steps": [0, 1000]},
            {"beta1": 1.0}, {"weight_decay": -0.01},
            {"data_prevalidated": "true"}, {"data_prevalidated": 1},
            {"data_prevalidated": None},
            {"replay_start_sigma": 0}, {"replay_start_sigma": 1},
            {"replay_start_sigma": float("nan")}, {"replay_start_sigma": "0.2"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_training_config(OmegaConf.merge(valid, changes))

    def test_training_skips_record_rescan_only_when_prevalidated(self):
        import wan_trainer.camera_memory_diffusion as trainer

        self.assertIs(config().data_prevalidated, True)
        previous_matmul = torch.backends.cuda.matmul.allow_tf32
        previous_cudnn = torch.backends.cudnn.allow_tf32
        try:
            with tempfile.TemporaryDirectory() as directory:
                checkpoint = Path(directory) / "model.pt"
                checkpoint.touch()
                for prevalidated in (True, False, None):
                    with self.subTest(prevalidated=prevalidated):
                        args = config()
                        args.generator_ckpt = str(checkpoint)
                        if prevalidated is None:
                            del args.data_prevalidated
                        else:
                            args.data_prevalidated = prevalidated
                        output = io.StringIO()
                        with (
                            mock.patch.object(trainer, "CameraMemoryLMDBDataset") as dataset,
                            mock.patch.object(trainer, "report_coverage"),
                            mock.patch.object(trainer, "launch_distributed_job",
                                              side_effect=RuntimeError("stop before CUDA")),
                            mock.patch.dict(os.environ, {"RANK": "0"}),
                            redirect_stdout(output),
                        ):
                            with self.assertRaisesRegex(RuntimeError, "stop before CUDA"):
                                trainer.Trainer(args)
                        self.assertIs(
                            dataset.call_args.kwargs["validate_on_init"], prevalidated is not True)
                        dataset.return_value.validate_curriculum.assert_called_once_with(args)
                        self.assertEqual("payload checks skipped" in output.getvalue(),
                                         prevalidated is True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_matmul
            torch.backends.cudnn.allow_tf32 = previous_cudnn

    def test_launcher_respects_config_checkpoint_unless_explicitly_overridden(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runner = root / "torchrun"
            runner.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            runner.chmod(0o755)
            environment = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}",
                           "CHECKPOINT_DIR": str(root / "checkpoints"), "LOG_DIR": str(root / "logs"),
                           "CONFIG_PATH": str(root / "custom.yaml"), "NUM_GPUS_PER_NODE": "1",
                           "WORLD_SIZE": "1", "RANK": "0", "AUTO_GPU": "0"}
            environment.pop("STAGE1_CKPT", None)
            command = ["bash", str(ROOT / "Wan21/scripts/training/run_stage2_causal_camera_memory.sh")]
            default = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
            self.assertNotIn("--generator_ckpt", default.stdout)
            self.assertIn(str(root / "custom.yaml"), default.stdout)
            environment["STAGE1_CKPT"] = str(root / "chosen.pt")
            explicit = subprocess.run(command, env=environment, capture_output=True, text=True, check=True)
            self.assertIn("--generator_ckpt\n" + str(root / "chosen.pt"), explicit.stdout)

    def test_inference_prefix_does_not_depend_on_future_camera_controls(self):
        args = config()
        args.sampling_steps = 1
        generator = RecordingGenerator()

        class TextEncoder(torch.nn.Module):
            def forward(self, text_prompts):
                return {}

        pipeline = CameraMemoryInferencePipeline(
            args, torch.device("cpu"), generator=generator, text_encoder=TextEncoder(), need_vae=False)
        cameras, K = build_viewmats_and_Ks([0.5, 0.8, 0.5, 0.5], trajectory(12), normalize=False)
        noise = torch.randn(1, 12, 16, 2, 2)
        torch.manual_seed(17)
        _, short = pipeline.inference(
            noise[:, :8], ["test"], return_video=False, return_latents=True,
            viewmats=torch.from_numpy(cameras[:8])[None], Ks=torch.from_numpy(K[:8])[None])
        first_cameras = [entry[0] for entry in generator.calls]
        generator.calls.clear()
        cameras[8:, :3, 3] *= 100
        torch.manual_seed(17)
        _, extended = pipeline.inference(
            noise, ["test"], return_video=False, return_latents=True,
            viewmats=torch.from_numpy(cameras)[None], Ks=torch.from_numpy(K)[None])
        torch.testing.assert_close(short, extended[:, :8], atol=0, rtol=0)
        for expected, actual in zip(first_cameras, generator.calls):
            torch.testing.assert_close(expected, actual[0], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
