import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared"),
               str(ROOT / "Wan21/scripts/data_preprocessing/tests")]

import lmdb
import numpy as np
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_mask

from stages.common import learning_rate, stage_contract
from stages.stage2.dataset import ShortCausalDataset
from stages.stage2.inference import sample_chunk, sample_short_video
from stages.stage2.model import ShortCausalModel
from test_training_resume_stage2 import make_data, small_causal, SmallText
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan_utils.camera_trajectory import normalize_viewmats, normalize_viewmats_tensor
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.dataset import build_viewmats_and_Ks
from wan_utils.scheduler import FlowMatchScheduler
from wan_utils.stage2_data import HorizonSampler, ResumableTrainingLoader
from wan_utils.training_resume import capture_rng, restore_rng


def configuration():
    return OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / "Wan21/configs/stage2_short_causal.yaml"),
        {"image_or_video_shape": [1, 20, 16, 4, 4], "mixed_precision": False,
         "gradient_checkpointing": False})


def dense_attention(query, key, value, block_mask):
    mask = create_mask(block_mask.mask_mod, B=1, H=1,
                       Q_LEN=query.shape[2], KV_LEN=key.shape[2], device=query.device)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)


def dense_text(q, k, v, **kwargs):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


class ShortStageTests(unittest.TestCase):
    def test_fixed_short_configuration_and_lr(self):
        c = configuration()
        self.assertEqual(c.max_steps, 5000)
        self.assertEqual(c.batch_size * 8 * c.grad_accum_steps, 32)
        self.assertFalse(c.model_kwargs.packed_memory)
        self.assertEqual(c.clip_frames // c.num_frame_per_block, 5)
        self.assertEqual(c.lr, 2e-6)
        for step in (0, 199, 200, 3999, 5000, 5001):
            self.assertEqual(learning_rate(c, step), 2e-6)
        self.assertEqual((c.beta1, c.beta2, c.weight_decay), (0, .999, .01))
        self.assertEqual(c.max_grad_norm, 10)
        self.assertEqual(c.condition_dropout, 0)
        self.assertEqual((c.ema_weight, c.ema_start_step), (.999, 200))
        self.assertEqual((c.source_sampling, c.auxiliary_fraction), ("natural", 0))
        self.assertEqual(c.origin_probability, 1)
        self.assertEqual((c.sampling_solver, c.sampling_steps, c.guidance_scale), ("unipc", 50, 3))
        self.assertTrue(c.prefer_ema)

    def test_existing_long_lmdb_yields_only_origin_short_examples(self):
        c = configuration()
        with tempfile.TemporaryDirectory() as temporary:
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            dataset = ShortCausalDataset(c)
            try:
                for row in range(len(dataset)):
                    sample = dataset[(row, 20)]
                    start = int(sample["crop_start"])
                    self.assertEqual(start, 0)
                    raw, _, intrinsic, poses = dataset._read_sample(row)
                    torch.testing.assert_close(sample["clean_latent"],
                                               torch.from_numpy(raw[:20].copy()).float())
                    self.assertFalse(any("memory" in key or "replay" in key for key in sample))
                    self.assertEqual(sample["viewmats"].shape, (20, 4, 4))
                    stage1_views, stage1_Ks = build_viewmats_and_Ks(intrinsic, poses[:20])
                    torch.testing.assert_close(sample["viewmats"], torch.from_numpy(stage1_views),
                                               rtol=0, atol=0)
                    torch.testing.assert_close(sample["Ks"], torch.from_numpy(stage1_Ks), rtol=0, atol=0)
            finally:
                dataset.close()

    def test_stage1_and_stage2_share_camera_alignment_rotation_and_window_scale(self):
        rotations = Rotation.from_euler(
            "xyz", np.column_stack((np.linspace(25, 45, 20), np.linspace(35, -10, 20),
                                    np.linspace(15, 20, 20))), degrees=True).as_matrix()
        views = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
        views[:, :3, :3] = rotations
        views[:, :3, 3] = np.column_stack((np.linspace(10, 12, 20), np.linspace(20, 21, 20),
                                         np.linspace(30, 28, 20)))
        for raw in (views, views[::-1]):
            with self.subTest(reversed=raw.strides[0] < 0):
                original = raw.copy()
                stage1 = normalize_viewmats(raw)
                stage2 = normalize_viewmats_tensor(torch.from_numpy(raw.copy())[None])[0].numpy()
                np.testing.assert_array_equal(stage1, stage2)
                np.testing.assert_array_equal(raw, original)
                expected_rotation = raw[:, :3, :3].astype(np.float64) @ np.linalg.inv(
                    raw[0, :3, :3].astype(np.float64))
                np.testing.assert_allclose(stage2[:, :3, :3], expected_rotation, rtol=0, atol=1e-7)
                np.testing.assert_array_equal(stage2[0], np.eye(4, dtype=np.float32))
                self.assertAlmostEqual(float(np.linalg.norm(stage2[:, :3, 3], axis=-1).max()), 1,
                                       delta=2e-7)

    def test_repeated_nonidentity_cameras_stay_exactly_static_at_any_origin(self):
        rotation = Rotation.from_euler("xyz", [25, 35, 15], degrees=True).as_matrix().astype(np.float32)
        for origin in ([1., 2., 3.], [10., 20., 30.], [100., 200., 300.], [4e16, -3e16, 2e16]):
            with self.subTest(origin=origin):
                views = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
                views[:, :3, :3] = rotation
                views[:, :3, 3] = origin
                expected = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
                np.testing.assert_array_equal(normalize_viewmats(views), expected)
                actual = normalize_viewmats_tensor(torch.from_numpy(views)[None])[0].numpy()
                np.testing.assert_array_equal(actual, expected)

    def test_large_translation_does_not_contaminate_relative_rotations(self):
        views = np.tile(np.eye(4, dtype=np.float32), (20, 1, 1))
        views[:, :3, :3] = Rotation.from_euler(
            "y", np.linspace(17, 62, 20), degrees=True).as_matrix()
        views[:, :3, 3] = [10., 20., 30.]
        views[8, :3, 3] = [4e16, -2e16, 1e16]
        actual = normalize_viewmats_tensor(torch.from_numpy(views)[None])[0].numpy()
        self.assertTrue(np.isfinite(actual).all())
        self.assertLess(float(np.abs(actual[:, :3, :3]).max()), 1.000001)
        self.assertAlmostEqual(float(np.linalg.norm(actual[:, :3, 3], axis=-1).max()), 1, delta=2e-7)
        np.testing.assert_array_equal(normalize_viewmats(views), actual)

    def test_short_dataset_rejects_nonorigin_or_reweighted_settings(self):
        for override in ({"origin_probability": .25}, {"auxiliary_fraction": .25},
                         {"source_sampling": "mixture"}):
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "origin-only"):
                ShortCausalDataset(OmegaConf.merge(configuration(), override))

    def test_natural_sampling_preserves_both_sources_and_the_shuffled_row_order(self):
        c = configuration()
        with tempfile.TemporaryDirectory() as temporary:
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            with lmdb.open(c.data_path) as env, env.begin(write=True) as txn:
                for row in range(2, 8):
                    key = f"temporal_{row}_data".encode()
                    timing = json.loads(txn.get(key))
                    timing.update(sampling="ordered_images", source_fps=None)
                    txn.put(key, json.dumps(timing).encode())
            dataset = ShortCausalDataset(c)
            try:
                self.assertEqual(dataset.eligible_indices[20].tolist(), list(range(8)))
                self.assertEqual(len(dataset.auxiliary_indices[20]), 0)
                base = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0, seed=7)
                sampler = HorizonSampler(
                    base, lambda: 20, dataset.eligible_indices, c.seed, dataset.auxiliary_indices,
                    dataset.sequence_lengths, c.pred_latent_size, c.auxiliary_fraction)
                for epoch in (0, 1):
                    base.set_epoch(epoch)
                    expected = list(base)
                    actual = [key[0] for key in sampler]
                    self.assertEqual(actual, expected)
                    self.assertEqual(len(set(actual)), 8)
                    self.assertEqual(sum(dataset.temporal_metadata[row]["sampling"] == "fixed_fps"
                                         for row in actual), 2)
            finally:
                dataset.close()

    def test_natural_loader_resumes_origin_windows_across_epoch_boundaries(self):
        c = configuration()
        c.num_workers = 2
        with tempfile.TemporaryDirectory() as temporary:
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            dataset = ShortCausalDataset(c)

            def loader():
                base = torch.utils.data.DistributedSampler(dataset, num_replicas=1, rank=0, seed=c.seed)
                return ResumableTrainingLoader(
                    dataset, base, c, lambda: 20, dataset.eligible_indices, dataset.auxiliary_indices,
                    dataset.sequence_lengths, pin_memory=False)

            first, resumed = loader(), None
            try:
                for _ in range(c.grad_accum_steps):
                    next(first)
                    first.commit_batch()
                state = first.state_dict()
                rng = capture_rng(torch.device("cpu"))
                expected = []
                for _ in range(10):
                    expected.append(next(first))
                    first.commit_batch()
                first.close()
                resumed = loader()
                resumed.load_state_dict(state, step=1)
                restore_rng(rng, torch.device("cpu"))
                for batch in expected:
                    actual = next(resumed)
                    self.assertEqual(actual["prompts"], batch["prompts"])
                    for name in ("clean_latent", "viewmats", "Ks", "crop_start"):
                        torch.testing.assert_close(actual[name], batch[name], rtol=0, atol=0)
                    self.assertTrue((actual["crop_start"] == 0).all())
                    resumed.commit_batch()
            finally:
                first.close()
                if resumed is not None:
                    resumed.close()
                dataset.close()

    def test_noise_sampling_matches_minwm_blockwise_indices_and_working_precision(self):
        c = configuration()
        scheduler = FlowMatchScheduler(shift=5, sigma_min=0, extra_one_step=True)
        scheduler.set_timesteps(1000, training=True)
        indices = torch.tensor([[20, 21, 22, 23, 979, 978, 977, 976, 500, 501,
                                 502, 503, 21, 22, 23, 24, 978, 977, 976, 975]])
        repeated = indices.reshape(1, 5, 4)[:, :, :1].expand(1, 5, 4).reshape(1, 20)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                clean = torch.randn(1, 20, 16, 2, 2, dtype=dtype)
                noise = torch.randn_like(clean)
                recorded = {}

                def generator(**kwargs):
                    recorded.update(kwargs)
                    return torch.zeros_like(clean), None

                model = SimpleNamespace(config=c, scheduler=scheduler, generator=generator)
                views = torch.eye(4)[None, None].repeat(1, 20, 1, 1)
                K = torch.eye(3)[None, None].repeat(1, 20, 1, 1)
                batch = dict(clean_latent=clean, viewmats=views, Ks=K, crop_start=torch.tensor([0]))
                with mock.patch("stages.stage2.model.torch.randn", return_value=noise) as normal, \
                        mock.patch("stages.stage2.model.torch.randint", return_value=indices) as uniform:
                    loss, _ = ShortCausalModel.loss(model, batch, {}, 0)
                normal.assert_called_once_with(clean.shape, dtype=dtype)
                uniform.assert_called_once_with(20, 980, (1, 20), device=clean.device)
                expected_times = scheduler.timesteps[repeated]
                sigma = scheduler.sigmas[repeated].to(dtype)[..., None, None, None]
                torch.testing.assert_close(recorded["timestep"], expected_times, rtol=0, atol=0)
                torch.testing.assert_close(recorded["noisy_image_or_video"],
                                           (1 - sigma) * clean + sigma * noise, rtol=0, atol=0)
                weight = scheduler.training_weight(expected_times).reshape(1, 20, 1, 1, 1)
                expected_loss = ((noise - clean).float().square() * weight).mean()
                torch.testing.assert_close(loss, expected_loss, rtol=0, atol=0)

    def test_unipc_uses_fifty_shifted_steps_cfg_three_and_fresh_history_per_chunk(self):
        c = configuration()
        noise = torch.randn(1, 20, 16, 2, 2, dtype=torch.bfloat16)
        views = torch.eye(4)[None, None].repeat(1, 20, 1, 1)
        K = torch.eye(3)[None, None].repeat(1, 20, 1, 1)
        solvers, calls = [], []

        def make_solver(**kwargs):
            result = FlowUniPCMultistepScheduler(**kwargs)
            solvers.append(result)
            return result

        def generator(noisy_image_or_video, conditional_dict, timestep, clean_x, **kwargs):
            self.assertTrue((timestep[:, :-4] == 0).all())
            self.assertTrue((clean_x[:, -4:] == 0).all())
            calls.append(conditional_dict["bias"])
            return .01 * noisy_image_or_video.float() + conditional_dict["bias"], None

        with mock.patch("stages.stage2.inference.FlowUniPCMultistepScheduler", side_effect=make_solver):
            result = sample_short_video(
                generator, noise, {"bias": .1}, views, K, unconditional={"bias": -.1})
        self.assertEqual(result.shape, noise.shape)
        self.assertEqual(result.dtype, noise.dtype)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(len(solvers), 5)
        self.assertEqual(calls, [.1, -.1] * (5 * 50))
        sigma = np.linspace(np.float32(1 - 1 / 1000).item(), 0, 51)[:-1]
        sigma = 5 * sigma / (1 + 4 * sigma)
        expected_sigmas = torch.from_numpy(np.concatenate([sigma, [0]]).astype(np.float32))
        expected_times = torch.from_numpy(sigma * 1000).to(torch.int64)
        for solver in solvers:
            self.assertEqual(solver.step_index, 50)
            self.assertEqual(solver.config.solver_order, 2)
            torch.testing.assert_close(solver.sigmas, expected_sigmas, rtol=0, atol=0)
            torch.testing.assert_close(solver.timesteps, expected_times, rtol=0, atol=0)

        expected = []
        for block in range(5):
            state = noise[:, block * 4:(block + 1) * 4]
            reference = FlowUniPCMultistepScheduler(shift=1)
            reference.set_timesteps(c.sampling_steps, device="cpu", shift=c.timestep_shift)
            for t in reference.timesteps:
                positive, negative = .01 * state.float() + .1, .01 * state.float() - .1
                state = reference.step(
                    negative + c.guidance_scale * (positive - negative), t, state, return_dict=False)[0]
            expected.append(state)
        torch.testing.assert_close(result, torch.cat(expected, 1), rtol=0, atol=0)

    def test_shared_chunk_sampler_keeps_stage3_euler_default(self):
        noise = torch.randn(1, 4, 16, 2, 2, dtype=torch.bfloat16)
        views = torch.eye(4)[None, None].repeat(1, 4, 1, 1)
        K = torch.eye(3)[None, None].repeat(1, 4, 1, 1)

        def generator(noisy_image_or_video, **kwargs):
            return torch.ones_like(noisy_image_or_video).float(), None

        result = sample_chunk(generator, noise, noise[:, :0], {}, views, K, steps=3)
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, noise.float() - 1, rtol=0, atol=3e-7)
        with self.assertRaisesRegex(ValueError, "unknown sampling solver"):
            sample_chunk(generator, noise, noise[:, :0], {}, views, K, sampler="invalid")

    def test_checkpoint_can_prefer_ema_without_changing_explicit_raw_or_ema(self):
        model = torch.nn.Linear(2, 2, bias=False)
        raw = {"weight": torch.ones(2, 2)}
        ema = {"weight": torch.full((2, 2), 2.)}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            torch.save({"generator": raw, "generator_ema": ema}, path)
            load_generator_checkpoint(model, path, use_ema=None)
            torch.testing.assert_close(model.weight, ema["weight"])
            load_generator_checkpoint(model, path)
            torch.testing.assert_close(model.weight, raw["weight"])
            torch.save({"generator": raw}, path)
            load_generator_checkpoint(model, path, use_ema=None)
            torch.testing.assert_close(model.weight, raw["weight"])
            with self.assertRaisesRegex(ValueError, "EMA weights are missing"):
                load_generator_checkpoint(model, path, use_ema=True)

    def test_all_five_targets_receive_supervision_without_clean_future_leak(self):
        torch.set_num_threads(1)
        c = configuration()
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("stages.stage2.model.WanTextEncoder", SmallText), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            model = ShortCausalModel(c, torch.device("cpu"))
            model.generator.model.head.head.weight.data.normal_(std=.02)
            clean = torch.randn(1, 20, 16, 4, 4)
            cameras = torch.eye(4)[None, None].repeat(1, 20, 1, 1)
            intrinsics = torch.eye(3)[None, None].repeat(1, 20, 1, 1)
            batch = dict(clean_latent=clean, viewmats=cameras, Ks=intrinsics, crop_start=torch.zeros(1))
            recorded = []

            def record(module, inputs, output):
                output[0].retain_grad()
                recorded.append(output[0])

            handle = model.generator.register_forward_hook(record)
            loss, metrics = model.loss(batch, SmallText()(["test"]), 0)
            loss.backward()
            for start in range(0, 20, 4):
                self.assertGreater(torch.count_nonzero(recorded[-1].grad[:, start:start + 4]), 0)
            handle.remove()
            self.assertEqual(metrics["supervised_latents"], 20)
            noisy, times = torch.randn_like(clean), torch.full((1, 20), 600.)
            conditional = SmallText()(["test"])
            first, _ = model.generator(noisy, conditional, times, clean_x=clean,
                                       viewmats=cameras, Ks=intrinsics)
            changed = clean.clone()
            changed[:, 4:] += 100
            second, _ = model.generator(noisy, conditional, times, clean_x=changed,
                                        viewmats=cameras, Ks=intrinsics)
            torch.testing.assert_close(first[:, :8], second[:, :8], rtol=0, atol=0)

    def test_stage2_code_contract_does_not_include_future_stage3_modules(self):
        c = configuration()
        with mock.patch("stages.common.build_contract", return_value={"code": {}}):
            before = stage_contract(c, None, torch.device("cpu"))
        self.assertIn("Wan21/stages/stage2/model.py", before["code"])
        self.assertIn("Wan21/stages/common.py", before["code"])
        self.assertFalse(any("stage3" in name for name in before["code"]))


if __name__ == "__main__":
    unittest.main()
