from contextlib import ExitStack
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared")]

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_mask

from model.camera_memory_diffusion import CameraMemoryDiffusion
from pipeline.camera_memory_inference import CameraMemoryInferencePipeline
from wan.modules.causal_model import CausalWanModel
from wan.modules.model import rope_apply
from wan.modules.packed_memory import (
    pack_memory_tokens, packed_mask_function, packed_rope_apply, packed_rotary_frequencies,
)
from wan_utils.camera_trajectory import normalize_viewmats_tensor
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.dataset import CameraMemoryLMDBDataset
from wan_utils.stage2_data import (
    HorizonSampler, data_requirements, stage2_learning_rate, validate_training_config,
)
from wan_utils.wan_wrapper import WanDiffusionWrapper
from test_training_resume_stage2 import make_data


def config():
    return OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / "Wan21/configs/causal_camera_memory_v2.yaml"),
        {"mixed_precision": False, "gradient_checkpointing": False,
         "image_or_video_shape": [1, 28, 16, 4, 4], "guidance_scale": 1, "sampling_steps": 2},
    )


def dense_memory_attention(query, key, value, block_mask):
    mask = create_mask(block_mask.mask_mod, B=1, H=1,
                       Q_LEN=query.shape[2], KV_LEN=key.shape[2], device=query.device)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask)


def dense_text_attention(q, k, v, **kwargs):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)


def small_model(*args, **kwargs):
    return CausalWanModel(dim=64, ffn_dim=128, freq_dim=32, text_dim=32,
                          num_heads=4, num_layers=2, text_len=8)


class SmallText(torch.nn.Module):
    def forward(self, text_prompts):
        return {"prompt_embeds": torch.zeros(len(text_prompts), 8, 32)}


class PackedMemoryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        self.mocks = ExitStack()
        self.addCleanup(self.mocks.close)
        self.mocks.enter_context(mock.patch(
            "wan.modules.causal_model.memory_flex_attention", side_effect=dense_memory_attention))
        self.mocks.enter_context(mock.patch(
            "wan.modules.model.flash_attention", side_effect=dense_text_attention))

    def generator(self):
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_model):
            generator = WanDiffusionWrapper(
                is_causal=True, timestep_shift=5, use_camera=True, packed_memory=True,
                memory_compression_factor=2, memory_recent_frames=8)
        generator.model.num_frame_per_block = 4
        with torch.no_grad():
            generator.model.head.head.weight.normal_(std=0.02)
            for block in generator.model.blocks:
                block.self_attn.prope_o.weight.normal_(std=0.01)
        return generator

    def inputs(self, frames):
        clean = torch.randn(1, frames, 16, 4, 4)
        cameras = torch.eye(4)[None, None].repeat(1, frames, 1, 1)
        cameras[:, :, 0, 3] = torch.arange(frames) / 100
        intrinsics = torch.eye(3)[None, None].repeat(1, frames, 1, 1)
        times = torch.full((1, frames), 600.0)
        return clean, cameras, intrinsics, times

    def test_exact_token_budget_and_spatial_centroids(self):
        patches = torch.randn(1, 2, 28, 30, 52)
        packed = pack_memory_tokens(patches, 20, 20, 4, 2, 8, clean_patches=patches)
        self.assertEqual(packed.values.shape[1], 40560)
        self.assertEqual(packed.target_tokens, 12480)
        self.assertEqual(int((packed.roles == 0).sum()), 21840)
        self.assertEqual(int((packed.roles == 1).sum()), 6240)
        archive = packed.frames == 4
        self.assertEqual(int(archive.sum()), 390)
        torch.testing.assert_close(packed.positions[archive][0], torch.tensor([4, .5, .5]).double())
        torch.testing.assert_close(
            packed.values[:, archive][:, 0], patches[:, :, 4, :2, :2].mean((-1, -2)))
        self.assertEqual(int((packed.frames == 0).sum()), 1560)
        self.assertEqual(int((packed.frames == 19).sum()), 1560)

    def test_rotary_packing_at_factor_one_matches_the_original_grid(self):
        generator = self.generator()
        patches = torch.randn(1, 2, 8, 4, 4)
        packed = pack_memory_tokens(patches, 0, 0, 4, 1, 8)
        q = torch.randn(1, 128, 4, 16)
        frequencies = generator.model.freqs
        expected = rope_apply(q, torch.tensor([[8, 4, 4]]), frequencies)
        actual = packed_rope_apply(q, packed_rotary_frequencies(packed.positions, frequencies))
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    def test_attention_has_no_direct_or_indirect_future_leakage(self):
        patches = torch.randn(1, 2, 28, 2, 2)
        packed = pack_memory_tokens(patches, 20, 20, 4, 2, 8, clean_patches=patches)
        mask_fn = packed_mask_function(packed.roles, packed.blocks)
        n = len(packed.roles)
        mask = mask_fn(0, 0, torch.arange(n)[:, None], torch.arange(n)[None])
        first = (packed.roles == 2) & (packed.blocks == 0)
        later = (packed.roles == 2) & (packed.blocks == 1)
        clean = packed.roles == 1
        memory = packed.roles == 0
        self.assertFalse(mask[first][:, clean | later].any())
        self.assertFalse(mask[memory][:, ~memory].any())
        self.assertFalse(mask[clean][:, packed.roles == 2].any())
        self.assertTrue(mask[later][:, clean].all())
        reachable = (mask.float() @ mask.float()) > 0
        self.assertFalse(reachable[first][:, clean | later].any())

    def test_actual_transformer_parallel_targets_match_causal_replay(self):
        generator = self.generator()
        for base in (0, 8, 20):
            with self.subTest(base=base):
                clean, cameras, intrinsics, times = self.inputs(base + 8)
                cameras = normalize_viewmats_tensor(cameras, reference_frames=base + 4)
                times[:, :base] = 0
                noisy = torch.randn_like(clean)
                noisy[:, :base] = clean[:, :base]
                conditional = {"prompt_embeds": torch.randn(1, 8, 32)}
                parallel, _ = generator(noisy, conditional, times, clean_x=clean,
                                        viewmats=cameras, Ks=intrinsics, memory_prefix_frames=base)
                first, _ = generator(
                    noisy[:, :base + 4], conditional, times[:, :base + 4],
                    viewmats=cameras[:, :base + 4], Ks=intrinsics[:, :base + 4],
                    memory_prefix_frames=base, memory_base_frames=base)
                second_input = torch.cat((clean[:, :base + 4], noisy[:, base + 4:]), 1)
                second_times = times.clone()
                second_times[:, :base + 4] = 0
                second, _ = generator(
                    second_input, conditional, second_times, viewmats=cameras, Ks=intrinsics,
                    memory_prefix_frames=base + 4, memory_base_frames=base)
                torch.testing.assert_close(parallel[:, base:base + 4], first[:, base:], atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(parallel[:, base + 4:], second[:, base + 4:], atol=2e-6, rtol=2e-5)
                changed = clean.clone()
                changed[:, -4:] += 100
                unchanged, _ = generator(noisy, conditional, times, clean_x=changed,
                                         viewmats=cameras, Ks=intrinsics, memory_prefix_frames=base)
                torch.testing.assert_close(parallel, unchanged, rtol=0, atol=0)
                changed[:, base:base + 4] += 30
                later, _ = generator(noisy, conditional, times, clean_x=changed,
                                     viewmats=cameras, Ks=intrinsics, memory_prefix_frames=base)
                torch.testing.assert_close(parallel[:, base:base + 4], later[:, base:base + 4], rtol=0, atol=0)
                self.assertGreater((parallel[:, base + 4:] - later[:, base + 4:]).abs().max().item(), 1e-5)

    def test_packed_loss_updates_both_targets_and_checkpointing_backpropagates(self):
        args = config()
        generator = self.generator()
        generator.enable_gradient_checkpointing()
        with mock.patch("model.camera_diffusion.WanDiffusionWrapper", return_value=generator), \
                mock.patch("wan_utils.wan_wrapper.WanTextEncoder", SmallText):
            model = CameraMemoryDiffusion(args, torch.device("cpu"))
        clean, cameras, intrinsics, _ = self.inputs(28)
        recorded = []

        def record(module, inputs, output):
            output[0].retain_grad()
            recorded.append(output[0])

        hook = generator.register_forward_hook(record)
        self.addCleanup(hook.remove)
        for prefix in (None, 0, 8):
            generator.zero_grad()
            loss, metrics = model.generator_loss(
                list(clean.shape), SmallText()(["test"]), {}, clean,
                viewmats=cameras, Ks=intrinsics, memory_mask=torch.arange(28)[None] < 20,
                frame_indices=torch.arange(28)[None], bootstrap_prefix_frames=prefix,
                replay_dict={"bootstrap_latent": clean, "bootstrap_viewmats": cameras,
                             "bootstrap_Ks": intrinsics})
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            memory = metrics["prefix_frames"]
            self.assertEqual(torch.count_nonzero(recorded[-1].grad[:, :memory]), 0)
            for start in (memory, memory + 4):
                self.assertGreater(torch.count_nonzero(recorded[-1].grad[:, start:start + 4]), 0)
            self.assertTrue(torch.isfinite(generator.model.patch_embedding.weight.grad).all())

    def test_camera_normalization_does_not_peek_at_later_controls(self):
        _, cameras, _, _ = self.inputs(28)
        expected = normalize_viewmats_tensor(cameras, reference_frames=24)
        cameras[:, 24:, 0, 3] += 100
        actual = normalize_viewmats_tensor(cameras, reference_frames=24)
        torch.testing.assert_close(actual[:, :24], expected[:, :24], rtol=0, atol=0)

    def test_real_lmdb_multi_target_selection_preserves_causality_and_data(self):
        args = config()
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "data"
            make_data(directory)
            dataset = CameraMemoryLMDBDataset(
                str(directory), prediction_chunks=2, include_replay=True, replay_chunks=1,
                include_bootstrap=True, validate_on_init=True)
            try:
                eligible = dataset.validate_curriculum(args)
                for horizon in args.horizon_frames:
                    sample = dataset[(int(eligible[horizon][0]), horizon)]
                    indices = sample["frame_indices"]
                    self.assertEqual(sample["clean_latent"].shape, (28, 16, 4, 4))
                    self.assertEqual(sample["replay_latent"].shape, (1, 24, 16, 4, 4))
                    self.assertEqual(len(set(indices.tolist())), 28)
                    self.assertTrue((indices[:20] < indices[20]).all())
                    torch.testing.assert_close(indices[20:], torch.arange(indices[20], indices[20] + 8))
                    self.assertLess(int(indices[-1]), horizon)
                    self.assertEqual(int(sample["memory_mask"].sum()), 20)
            finally:
                dataset.close()

    def test_timed_primary_sampling_and_warmup_resume_schedule(self):
        args = config()
        validate_training_config(args)
        self.assertEqual(data_requirements(args)[1:], (32, 493))
        self.assertEqual(args.batch_size * 8 * args.grad_accum_steps, 32)
        self.assertEqual(stage2_learning_rate(args, 0), args.lr / 200)
        self.assertEqual(stage2_learning_rate(args, 199), args.lr)
        self.assertAlmostEqual(stage2_learning_rate(args, 8000), args.lr * args.lr_min_ratio)
        self.assertEqual(stage2_learning_rate(copy.deepcopy(args), 2417), stage2_learning_rate(args, 2417))
        base = torch.utils.data.DistributedSampler(range(8), num_replicas=1, rank=0)
        sampler = HorizonSampler(
            base, lambda: 124, {124: np.array([0, 1])}, auxiliary_indices={124: np.array([2, 3])},
            sequence_lengths=np.array([124, 124, 64, 64]), auxiliary_fraction=.25)
        rng = torch.Generator().manual_seed(0)
        auxiliary = [len(sampler.select(0, 124, index, rng)) == 3 for index in range(1000)]
        self.assertTrue(200 <= sum(auxiliary) <= 300)

    def test_v2_launcher_uses_unix_line_endings_and_explicit_recipe(self):
        launcher = ROOT / "Wan21/scripts/training/run_stage2_causal_camera_memory_v2.sh"
        contents = launcher.read_bytes()
        self.assertNotIn(b"\r", contents)
        self.assertIn(b"configs/causal_camera_memory_v2.yaml", contents)
        self.assertIn(b'exec bash Wan21/scripts/training/run_stage2_causal_camera_memory.sh "$@"', contents)

    def test_long_t2v_pipeline_refreshes_only_shared_causal_memory(self):
        args = config()
        generator = self.generator()
        pipeline = CameraMemoryInferencePipeline(
            args, torch.device("cpu"), generator=generator, text_encoder=SmallText(), need_vae=False)
        for frames in (84, 124):
            clean, cameras, intrinsics, _ = self.inputs(frames)
            _, latents = pipeline.inference(
                clean, ["scene"], return_latents=True, return_video=False,
                viewmats=cameras, Ks=intrinsics)
            self.assertEqual(latents.shape[1], frames)
            self.assertTrue(torch.isfinite(latents).all())
            self.assertLessEqual(pipeline.max_window_frames, 28)
            self.assertLessEqual(pipeline.max_stored_frames, 72)
            for block, indices in enumerate(pipeline.last_memory_indices):
                self.assertTrue(all(index < block * 4 for index in indices))
                if block % 2:
                    self.assertEqual(indices, pipeline.last_memory_indices[block - 1]
                                     + list(range((block - 1) * 4, block * 4)))

    def test_checkpoint_rejects_silent_recipe_or_memory_setting_changes(self):
        args = config()
        generator = self.generator()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "model.pt"
            torch.save({"generator": generator.state_dict(),
                        "config": OmegaConf.to_container(args)}, path)
            load_generator_checkpoint(generator, path, expected_config=args)
            wrong = copy.deepcopy(args)
            wrong.model_kwargs.memory_compression_factor = 1
            with self.assertRaisesRegex(ValueError, "memory_compression_factor"):
                load_generator_checkpoint(generator, path, expected_config=wrong)
            wrong.stage2_recipe = "legacy"
            with self.assertRaisesRegex(ValueError, "checkpoint recipe"):
                load_generator_checkpoint(generator, path, expected_config=wrong)


if __name__ == "__main__":
    unittest.main()
