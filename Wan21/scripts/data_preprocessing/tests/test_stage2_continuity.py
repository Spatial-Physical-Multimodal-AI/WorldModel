from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[3]),
               str(Path(__file__).resolve().parents[4] / "shared")]

import torch

from pipeline.camera_memory_inference import CameraMemoryInferencePipeline
from wan_utils.memory_sampling import denoise_memory_chunk
from test_stage2_camera_training import config


class RecordingFlow(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.calls = []

    def forward(self, noisy_image_or_video, conditional_dict, timestep, viewmats, Ks,
                memory_prefix_frames):
        self.calls.append((noisy_image_or_video.detach().clone(), timestep.detach().clone(),
                           torch.is_grad_enabled()))
        return torch.full_like(noisy_image_or_video, self.value), noisy_image_or_video


class Stage2ContinuityTests(unittest.TestCase):
    def inputs(self, dtype=torch.float32):
        noise = torch.ones(1, 4, 16, 2, 2, dtype=dtype)
        memory = torch.full((1, 4, 16, 2, 2), 3, dtype=dtype)
        cameras = torch.eye(4)[None, None].repeat(1, 8, 1, 1)
        intrinsics = torch.eye(3)[None, None].repeat(1, 8, 1, 1)
        return noise, memory, cameras, intrinsics

    def test_supervised_replay_is_anchored_to_its_own_history(self):
        noise, memory, cameras, intrinsics = self.inputs()
        clean = torch.full_like(noise, -2)
        generator = RecordingFlow(3)
        result = denoise_memory_chunk(
            generator, noise, memory, {}, cameras, intrinsics,
            steps=4, shift=5, memory_sigma=0, initial_clean=clean, start_sigma=0.2)
        first, times, _ = generator.calls[0]
        torch.testing.assert_close(first[:, 4:], 0.8 * clean + 0.2 * noise)
        torch.testing.assert_close(times[:, 4:], torch.full((1, 4), 200.0))
        torch.testing.assert_close(result, clean, rtol=1e-6, atol=1e-6)
        self.assertEqual(len(generator.calls), 4)
        for window, _, grad in generator.calls:
            torch.testing.assert_close(window[:, :4], memory, rtol=0, atol=0)
            self.assertFalse(grad)

    def test_paired_replay_rejects_ambiguous_or_malformed_initialization(self):
        noise, memory, cameras, intrinsics = self.inputs()
        for kwargs in (
            {"start_sigma": 0.2},
            {"initial_clean": noise, "start_sigma": 1.0},
            {"initial_clean": noise[:, :1], "start_sigma": 0.2},
            {"initial_clean": noise, "start_sigma": float("nan")},
            {"initial_clean": noise, "start_sigma": 0.0},
        ):
            with self.subTest(kwargs=list(kwargs)), self.assertRaises(ValueError):
                denoise_memory_chunk(RecordingFlow(0), noise, memory, {}, cameras, intrinsics,
                                     **kwargs)

    def test_bfloat16_model_does_not_round_away_small_solver_updates(self):
        noise, memory, cameras, intrinsics = self.inputs(torch.bfloat16)
        generator = RecordingFlow(0.02)
        result = denoise_memory_chunk(
            generator, noise, memory, {}, cameras, intrinsics,
            steps=30, shift=5, memory_sigma=0)
        expected = noise.float() - torch.tensor(0.02, dtype=torch.bfloat16).float()
        torch.testing.assert_close(result.float(), expected, rtol=0, atol=2e-6)
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(all(window.dtype == torch.bfloat16 for window, _, _ in generator.calls))

    def test_cfg_uses_the_same_history_and_float32_arithmetic(self):
        noise, memory, cameras, intrinsics = self.inputs(torch.bfloat16)
        calls = []

        def generator(noisy_image_or_video, conditional_dict, **kwargs):
            calls.append(noisy_image_or_video.clone())
            value = conditional_dict["flow"]
            return torch.full_like(noisy_image_or_video, value), noisy_image_or_video

        output = denoise_memory_chunk(
            generator, noise, memory, {"flow": 0.02}, cameras, intrinsics,
            unconditional_dict={"flow": 0.01}, guidance_scale=8, steps=30, memory_sigma=0)
        conditional = torch.tensor(0.02, dtype=torch.bfloat16).float()
        unconditional = torch.tensor(0.01, dtype=torch.bfloat16).float()
        torch.testing.assert_close(output, noise.float() - (unconditional + 8 * (conditional - unconditional)),
                                   rtol=0, atol=2e-6)
        for positive, negative in zip(calls[::2], calls[1::2]):
            self.assertTrue(torch.equal(positive, negative))
            self.assertTrue(torch.equal(positive[:, :4], memory))

    def test_long_rollout_keeps_seed_history_and_decode_cache_continuous(self):
        class CopyHistory(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.parameter = torch.nn.Parameter(torch.zeros(()))
                self.model = torch.nn.Identity()
                self.prefixes = []

            def forward(self, noisy_image_or_video, timestep, memory_prefix_frames, **kwargs):
                self.prefixes.append(memory_prefix_frames)
                reference = noisy_image_or_video[:, memory_prefix_frames - 1:memory_prefix_frames]
                reference = reference.expand_as(noisy_image_or_video)
                sigma = timestep[..., None, None, None] / 1000
                flow = (noisy_image_or_video - reference) / sigma.clamp_min(1e-5)
                return flow, reference

        class Text(torch.nn.Module):
            def forward(self, text_prompts):
                return {}

        class CachedDecoder:
            def __init__(self):
                self.model = self
                self.frames = 0
                self.resets = 0

            def clear_cache(self):
                self.frames = 0
                self.resets += 1

            def decode_to_pixel(self, chunk, use_cache):
                assert use_cache
                length = 4 * chunk.shape[1] - (3 if self.frames == 0 else 0)
                output = torch.arange(self.frames, self.frames + length).float()
                self.frames += length
                return (output / 10000 * 2 - 1).reshape(1, length, 1, 1, 1).expand(-1, -1, 3, 1, 1)

        args = config()
        args.sampling_steps = 2
        args.inference_memory_sigma = 0
        generator, decoder = CopyHistory(), CachedDecoder()
        pipeline = CameraMemoryInferencePipeline(
            args, torch.device("cpu"), generator=generator, text_encoder=Text(), vae=decoder)
        for frames in (124, 244):
            with self.subTest(frames=frames):
                cameras = torch.eye(4)[None, None].repeat(1, frames, 1, 1)
                cameras[0, :, 0, 3] = torch.arange(frames) * 0.01
                intrinsics = torch.eye(3)[None, None].repeat(1, frames, 1, 1)
                video, latents = pipeline.inference(
                    torch.randn(1, frames - 4, 16, 2, 2), ["fixed prompt"],
                    initial_latent=torch.ones(1, 4, 16, 2, 2), return_latents=True,
                    viewmats=cameras, Ks=intrinsics)
                self.assertEqual(latents.shape, (1, frames, 16, 2, 2))
                torch.testing.assert_close(latents, torch.ones_like(latents), rtol=0, atol=0)
                self.assertEqual(video.shape, (1, 4 * frames - 3, 3, 1, 1))
                torch.testing.assert_close(video[0, :, 0, 0, 0],
                                           torch.arange(4 * frames - 3) / 10000, rtol=0, atol=1e-7)
                self.assertLessEqual(pipeline.max_window_frames, 24)
                self.assertLessEqual(pipeline.max_stored_frames, 72)
                for index, memory in enumerate(pipeline.last_memory_indices):
                    start = 4 + index * 4
                    self.assertTrue(all(frame < start for frame in memory))
                    self.assertEqual(memory[-8:], list(range(max(0, start - 8), start)))
        self.assertEqual(decoder.resets, 4)


if __name__ == "__main__":
    unittest.main()
