from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared"),
               str(ROOT / "Wan21/scripts/data_preprocessing/tests")]

from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from stages.stage3.geometry import masked_softmax, ray_projection, relative_cameras
from stages.stage3.memory import GeometryRecall
from stages.stage3.dataset import RecallDataset, revisit_targets
from stages.stage3.model import GeometryWorldGenerator, RecallDiffusionModel, take_frames
from stages.stage3.inference import RecallPipeline
from test_stage2_short import dense_attention, dense_text
from test_training_resume_stage2 import make_data, small_causal, SmallText


def config():
    return OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / "Wan21/configs/stage3_georecall.yaml"),
        {"image_or_video_shape": [1, 20, 16, 4, 4], "mixed_precision": False,
         "gradient_checkpointing": False, "memory_checkpointing": False,
         "depth_samples": 3, "source_chunk_size": 2, "max_history_frames": 32,
         "horizon_frames": [32], "horizon_steps": [0], "bootstrap_probability": 0,
         "history_sigma_max": 0, "memory_dropout": 0, "guidance_scale": 1,
         "sampling_steps": 1},
    )


def cameras(frames):
    views = torch.eye(4)[None, None].repeat(1, frames, 1, 1)
    K = torch.tensor([[.5, 0, .5], [0, .5, .5], [0, 0, 1]])[None, None].repeat(1, frames, 1, 1)
    return views, K


class RecallTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        torch.set_num_threads(1)

    def retrieve(self, memory, source, source_views=None, query_views=None, ids=None, cutoff=20):
        views, Ks = cameras(source.shape[1])
        query_camera, query_K = cameras(1)
        if source_views is not None:
            views = source_views
        if query_views is not None:
            query_camera = query_views
        if ids is None:
            ids = torch.arange(source.shape[1])[None]
        return memory.retrieve(
            memory.encode(source), torch.zeros(1, 1, 16, 4, 4),
            views, Ks, query_camera, query_K, ids, torch.ones_like(ids, dtype=torch.bool),
            torch.tensor([[cutoff]]), torch.ones(1, 1))

    def test_identity_projection_and_translation_depth_ambiguity(self):
        view, K = cameras(1)
        relative = relative_cameras(view, view)
        depth = torch.tensor([1., 2.])
        grid, valid = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        expected = torch.tensor([[[-.5, -.5], [.5, -.5]], [[-.5, .5], [.5, .5]]])
        torch.testing.assert_close(grid[0, 0, 0, 0], expected)
        torch.testing.assert_close(grid[..., 0, :, :, :], grid[..., 1, :, :, :])
        self.assertTrue(valid.all())
        relative[..., 0, 3] = .2
        translated, _ = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        self.assertGreater((translated[..., 0, :, :, :] - translated[..., 1, :, :, :]).abs().max(), .01)
        relative = relative_cameras(view, view)
        relative[..., 0, 0] = -1
        relative[..., 2, 2] = -1
        _, behind = ray_projection(relative, K, K, depth, torch.ones(1, 1), 2, 2)
        self.assertFalse(behind.any())

    def test_seen_view_preserves_fine_latent_details_without_pooling(self):
        memory = GeometryRecall(depth_samples=3, source_chunk_size=1, activation_checkpointing=False)
        self.assertTrue(all(parameter.ndim > 0 for parameter in memory.parameters()))
        source = torch.randn(1, 1, 16, 4, 4)
        prediction, coverage, _ = self.retrieve(memory, source)
        torch.testing.assert_close(prediction, source, atol=2e-5, rtol=2e-5)
        self.assertTrue((coverage == 1).all())

    def test_online_revisit_sampler_finds_real_return_without_joining_clips(self):
        views, _ = cameras(64)
        self.assertEqual(revisit_targets(views[0].numpy(), 64), [])
        position = torch.cat((torch.linspace(0, 1, 17), torch.linspace(1, 0, 17)[1:],
                              torch.linspace(0, 1, 32)[1:]))
        views[0, :, 0, 3] = -position
        found = revisit_targets(views[0].numpy(), 64)
        self.assertIn((32, 0), found)
        views[0, :, 0, 3] = -torch.arange(64) * .1
        self.assertEqual(revisit_targets(views[0].numpy(), 64), [])

    def test_duplicate_observations_do_not_multiply_their_attention_mass(self):
        memory = GeometryRecall(3, 1, False)
        source = torch.randn(1, 2, 16, 4, 4)
        views, _ = cameras(2)
        views[:, 1, 0, 3] = .1
        first, _, _ = self.retrieve(memory, source, views, ids=torch.tensor([[0, 4]]))
        repeated = torch.cat((source, source[:, :1]), 1)
        repeated_views = torch.cat((views, views[:, :1]), 1)
        second, _, _ = self.retrieve(memory, repeated, repeated_views, ids=torch.tensor([[0, 4, 0]]))
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-5)

    def test_future_observations_and_poses_cannot_change_recall_or_its_gradients(self):
        memory = GeometryRecall(3, 2, True)
        source = torch.randn(1, 4, 16, 4, 4, requires_grad=True)
        views, _ = cameras(4)
        views[:, :, 0, 3] = torch.arange(4) * .01
        original, _, _ = self.retrieve(memory, source, views, cutoff=2)
        changed, changed_views = source.detach().clone(), views.clone()
        changed[:, 2:] += 100
        changed_views[:, 2:, 0, 3] += 100
        other, _, _ = self.retrieve(memory, changed, changed_views, cutoff=2)
        torch.testing.assert_close(original, other, rtol=0, atol=0)
        original.square().mean().backward()
        self.assertEqual(torch.count_nonzero(source.grad[:, 2:]), 0)
        self.assertGreater(torch.count_nonzero(source.grad[:, :2]), 0)

    def test_rigid_world_coordinate_change_leaves_retrieval_unchanged(self):
        memory = GeometryRecall(3, 2, False)
        source = torch.randn(1, 3, 16, 4, 4)
        views, _ = cameras(3)
        views[:, :, 0, 3] = torch.tensor([0., .1, -.15])
        query, _ = cameras(1)
        first, _, _ = self.retrieve(memory, source, views, query)
        world = torch.tensor([[0., -1, 0, 2], [1, 0, 0, -1], [0, 0, 1, 3], [0, 0, 0, 1]])
        second, _, _ = self.retrieve(memory, source, views @ torch.linalg.inv(world),
                                     query @ torch.linalg.inv(world))
        torch.testing.assert_close(first, second, atol=3e-5, rtol=3e-5)

    def test_empty_geometric_support_is_explicit_and_numerically_safe(self):
        memory = GeometryRecall(3, 2, False)
        source = torch.randn(1, 2, 16, 4, 4)
        prediction, coverage, metrics = self.retrieve(memory, source, cutoff=0)
        self.assertEqual(torch.count_nonzero(prediction), 0)
        self.assertEqual(torch.count_nonzero(coverage), 0)
        self.assertEqual(float(metrics["coverage"]), 0)
        weights = masked_softmax(torch.randn(2, 3), torch.zeros(2, 3, dtype=torch.bool), 1)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(torch.count_nonzero(weights), 0)
        malformed, _ = cameras(2)
        malformed[:, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.retrieve(memory, source, malformed)

    def test_readout_objective_trains_the_learned_memory(self):
        memory = GeometryRecall(3, 2, True)
        source = torch.randn(1, 3, 16, 4, 4)
        views, _ = cameras(3)
        views[:, :, 0, 3] = torch.tensor([0., .01, -.02])
        optimizer = torch.optim.Adam(memory.parameters(), lr=.003)
        losses = []
        for _ in range(25):
            optimizer.zero_grad()
            prediction, _, _ = self.retrieve(memory, source, views)
            loss = F.mse_loss(prediction, source[:, :1])
            losses.append(float(loss.detach()))
            loss.backward()
            optimizer.step()
        self.assertLess(losses[-1], losses[0] * .8)

    def test_real_format_data_and_end_to_end_fm_recall_gradients(self):
        c = config()
        with tempfile.TemporaryDirectory() as temporary, \
                mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("stages.stage3.model.WanTextEncoder", SmallText), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            c.data_path = str(Path(temporary) / "data")
            make_data(Path(c.data_path))
            dataset = RecallDataset(c)
            try:
                sample = dataset[(0, 32)]
                batch = {k: v[None] for k, v in sample.items() if isinstance(v, torch.Tensor)}
                batch["history_latent"] = batch["history_latent"].float()
                model = RecallDiffusionModel(c, torch.device("cpu"))
                model.generator.backbone.model.head.head.weight.data.normal_(std=.02)
                with mock.patch.object(model.generator.memory, "retrieve",
                                       wraps=model.generator.memory.retrieve) as requests:
                    loss, metrics = model.loss(batch, SmallText()(["scene"]), 0)
                    torch.testing.assert_close(
                        requests.call_args_list[1].args[8], batch["recall_indices"] + 1)
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertGreater(model.generator.memory.readout.weight.grad.abs().sum(), 0)
                self.assertGreater(model.generator.memory_gain.grad.abs().sum(), 0)
                self.assertEqual(metrics["supervised_latents"], 16)
                self.assertGreaterEqual(float(metrics["recall_loss"]), 0)
            finally:
                dataset.close()

    def test_zero_gain_preserves_short_teacher_and_long_pipeline_is_causal(self):
        c = config()
        c.max_history_frames = 128
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            generator = GeometryWorldGenerator(c)
            generator.backbone.model.head.head.weight.data.normal_(std=.02)
            clean = torch.randn(1, 20, 16, 4, 4)
            noisy = torch.randn_like(clean)
            view, K = cameras(20)
            times = torch.full((1, 20), 600.)
            conditional = SmallText()(["scene"])
            original, _ = generator.backbone(
                noisy, conditional, times, clean_x=clean, viewmats=view, Ks=K)
            actual, _ = generator(
                noisy, conditional, times, clean, view, K,
                view[:, :4], K[:, :4], torch.arange(4)[None],
                torch.ones(1, 4, dtype=torch.bool), view[:, 4:], K[:, 4:],
                torch.arange(4, 20)[None] // 4 * 4, 4, history_latent=clean[:, :4])
            torch.testing.assert_close(original, actual, rtol=0, atol=0)
            noise = torch.randn(1, 124, 16, 4, 4)
            views, Ks = cameras(124)
            views[:, :, 0, 3] = torch.arange(124) * .01
            pipeline = RecallPipeline(generator, c)
            _, latent = pipeline.generate(noise, SmallText()(["scene"]), views, Ks, return_video=False)
            self.assertEqual(latent.shape, noise.shape)
            self.assertTrue(torch.isfinite(latent).all())
            self.assertEqual(pipeline.last_history_counts, list(range(0, 124, 4)))
            # No source observation is admitted before the first prediction.
            self.assertEqual(pipeline.last_history_counts[0], 0)

    def test_four_target_forward_matches_sequential_teacher_context_with_memory(self):
        c = config()
        with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
                mock.patch("wan.modules.causal_model.flex_attention", side_effect=dense_attention), \
                mock.patch("wan.modules.model.flash_attention", side_effect=dense_text):
            generator = GeometryWorldGenerator(c)
            generator.memory_gain.data.fill_(.2)
            generator.backbone.model.head.head.weight.data.normal_(std=.02)
            clean = torch.randn(1, 20, 16, 4, 4)
            noisy = torch.randn_like(clean)
            views, Ks = cameras(20)
            views[:, :, 0, 3] = torch.arange(20) * .01
            times = torch.full((1, 20), 600.)
            ids = torch.arange(20)[None]
            valid = torch.ones(1, 20, dtype=torch.bool)
            conditional = SmallText()(["scene"])
            parallel, _ = generator(
                noisy, conditional, times, clean, views, Ks, views, Ks, ids, valid,
                views[:, 4:], Ks[:, 4:], ids[:, 4:] // 4 * 4, 4, history_latent=clean)
            for start in range(4, 20, 4):
                current = torch.cat((clean[:, :start], noisy[:, start:start + 4]), 1)
                current_time = times[:, :start + 4].clone()
                current_time[:, :start] = 0
                separate, _ = generator(
                    current, conditional, current_time, clean[:, :start + 4],
                    views[:, :start + 4], Ks[:, :start + 4], views, Ks, ids, valid,
                    views[:, start:start + 4], Ks[:, start:start + 4],
                    ids[:, start:start + 4] // 4 * 4, start, history_latent=clean)
                torch.testing.assert_close(
                    parallel[:, start:start + 4], separate[:, start:], atol=3e-5, rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
