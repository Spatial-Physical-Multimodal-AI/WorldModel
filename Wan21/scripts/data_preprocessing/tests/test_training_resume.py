import copy
import multiprocessing
import os
from pathlib import Path
import random
import signal
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path[:0] = [str(Path(__file__).resolve().parents[3]),
               str(Path(__file__).resolve().parents[4] / "shared")]

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader, DistributedSampler

from wan_utils.stage2_data import HorizonSampler, ResumableTrainingLoader
from wan_utils.training_resume import (
    TrainingCheckpoints, build_contract, capture_rng, configure_determinism,
    latest_checkpoint, optional_checkpoint, read_marker, resolve_checkpoint, restore_rng,
)


def config():
    return OmegaConf.create({
        "seed": 17, "batch_size": 2, "grad_accum_steps": 2,
        "horizon_frames": [32, 64], "horizon_steps": [0, 3], "pred_latent_size": 4,
        "num_workers": 0,
    })


class RandomWindows(torch.utils.data.Dataset):
    def __len__(self):
        return 11

    def __getitem__(self, request):
        index, requested = request[:2]
        effective = request[2] if len(request) == 3 else requested
        return torch.tensor([index, requested, effective, random.random(),
                             np.random.random(), torch.rand(()).item()], dtype=torch.float32) / 64


def make_sampler(dataset, rank=0, replicas=1, workers=0, horizon=lambda: 32):
    cfg = config()
    cfg.num_workers = workers
    return ResumableTrainingLoader(
        dataset,
        DistributedSampler(dataset, num_replicas=replicas, rank=rank, seed=17, drop_last=False),
        cfg, horizon, {32: np.arange(11), 64: np.arange(6)},
        {32: np.array([], dtype=int), 64: np.arange(6, 11)}, np.array([64] * 6 + [40] * 5),
        pin_memory=False)


def equal(test, left, right):
    if isinstance(left, torch.Tensor):
        test.assertEqual(left.dtype, right.dtype)
        test.assertEqual(left.shape, right.shape)
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            equal(test, left[key], right[key])
    elif isinstance(left, (tuple, list)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            equal(test, a, b)
    else:
        test.assertEqual(left, right)


def seed():
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)


def small_model():
    return torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.Dropout(.2),
                               torch.nn.Tanh(), torch.nn.Linear(12, 1))


def interrupted_training(output, ready, during_save):
    torch.set_num_threads(1)
    configure_determinism()
    device = torch.device("cpu")
    dataset = RandomWindows()
    step = 0
    sampler = make_sampler(dataset, horizon=lambda: 32 if step < 3 else 64)
    model = small_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    manager = TrainingCheckpoints(output, device, {"fixture": 1})
    weights = manager.select(str(output))
    model.load_state_dict(torch.load(weights, weights_only=True)["generator"])
    step, _, rng = manager.restore(model, optimizer, sampler)
    iterator = iter(sampler)
    restore_rng(rng, device)
    optimizer.zero_grad(set_to_none=True)
    for micro in range(2):
        batch = next(iterator)
        target = torch.randn(batch.shape[0], 1) + random.random() + np.random.random()
        ((model(batch) - target).square().mean() / 2).backward()
        sampler.commit_batch()
        if not during_save and micro == 0:
            ready.send("between microbatches")
            time.sleep(90)
    optimizer.step()

    def partial_write(path, state):
        with path.open("xb") as handle:
            handle.write(b"incomplete checkpoint")
            handle.flush()
            os.fsync(handle.fileno())
        ready.send("inside checkpoint write")
        time.sleep(90)
        raise AssertionError("test did not interrupt the checkpoint")

    with mock.patch("wan_utils.training_resume._save_file", side_effect=partial_write):
        manager.save(model, optimizer, sampler, step + 1, config())


class TrainingResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(
            prefix="mai-training-resume-", dir=os.environ.get("MAI_TEST_CHECKPOINT_ROOT"))
        self.root = Path(self.temporary.name)
        self.previous_deterministic = torch.are_deterministic_algorithms_enabled()
        self.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        configure_determinism()
        self.device = torch.device("cpu")
        self.contract = {"fixture": 1}

    def tearDown(self):
        torch.set_num_threads(self.previous_threads)
        torch.use_deterministic_algorithms(self.previous_deterministic)
        self.temporary.cleanup()

    def train(self, output, end_step, *, resume="none", workers=0, save_at=(), legacy=False):
        seed()
        dataset = RandomWindows()
        step = 0
        sampler = make_sampler(dataset, workers=workers, horizon=lambda: 32 if step < 3 else 64)
        model = small_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        manager = TrainingCheckpoints(output, self.device, self.contract)
        losses = []
        seen = []
        try:
            weight_path = manager.select(resume)
            if weight_path:
                model.load_state_dict(torch.load(weight_path, weights_only=True)["generator"])
            step, _, rng = manager.restore(model, optimizer, sampler)
            if legacy:
                original_sampler = DistributedSampler(
                    dataset, num_replicas=1, rank=0, seed=17, drop_last=False)
                options = {"persistent_workers": True, "prefetch_factor": 2} if workers else {}
                loader = DataLoader(
                    dataset, batch_size=2, sampler=HorizonSampler(
                        original_sampler, lambda: 32 if step < 3 else 64,
                        {32: np.arange(11), 64: np.arange(6)}, 17,
                        {32: np.array([], dtype=int), 64: np.arange(6, 11)},
                        np.array([64] * 6 + [40] * 5), 4),
                    num_workers=workers, drop_last=True, **options)

                def batches():
                    epoch = 0
                    while True:
                        original_sampler.set_epoch(epoch)
                        yield from loader
                        epoch += 1

                iterator = batches()
            else:
                iterator = iter(sampler)
            if rng is not None:
                restore_rng(rng, self.device)
            while step < end_step:
                optimizer.zero_grad(set_to_none=True)
                loss_sum = 0
                for _ in range(2):
                    batch = next(iterator)
                    seen.append(batch.clone())
                    target = torch.randn(batch.shape[0], 1) + random.random() + np.random.random()
                    loss = (model(batch) - target).square().mean() / 2
                    loss.backward()
                    if not legacy:
                        sampler.commit_batch()
                    loss_sum += loss.item()
                optimizer.step()
                step += 1
                losses.append(loss_sum)
                if step in save_at:
                    before = capture_rng(self.device)
                    manager.save(model, optimizer, sampler, step, config())
                    equal(self, before, capture_rng(self.device))
            state = copy.deepcopy((model.state_dict(), optimizer.state_dict(), capture_rng(self.device),
                                   None if legacy else sampler.state_dict()))
            if legacy:
                iterator.close()
                del loader
            return state, losses, seen
        finally:
            sampler.close()
            manager.close()

    def test_exact_resume_with_adamw_randomness_prefetch_and_curriculum(self):
        for workers in (0, 2, 3):
            with self.subTest(workers=workers):
                full, losses, batches = self.train(self.root / f"full-{workers}", 7, workers=workers)
                folder = self.root / f"resume-{workers}"
                self.train(folder, 2, workers=workers, save_at=(2,))
                recovered, tail_losses, tail_batches = self.train(folder, 7, workers=workers, resume=str(folder))
                equal(self, full, recovered)
                self.assertEqual(tail_losses, losses[2:])
                equal(self, tail_batches, batches[4:])

    def test_saving_does_not_change_uninterrupted_training(self):
        expected = self.train(self.root / "full", 5)
        actual = self.train(self.root / "saved", 5, save_at=(2, 4))
        equal(self, expected, actual)

    def test_fresh_training_matches_original_rng_sampler_prefetch_and_updates(self):
        for workers in (0, 2, 3):
            with self.subTest(workers=workers):
                legacy, legacy_losses, legacy_batches = self.train(
                    self.root / f"legacy-{workers}", 7, workers=workers, legacy=True)
                actual, losses, batches = self.train(
                    self.root / f"new-{workers}", 7, workers=workers, save_at=(2, 4))
                equal(self, legacy[:3], actual[:3])
                self.assertEqual(legacy_losses, losses)
                equal(self, legacy_batches, batches)

    def test_completed_checkpoints_are_atomic_and_incomplete_ones_ignored(self):
        output = self.root / "run"
        self.train(output, 2, save_at=(2,))
        expected = latest_checkpoint(output)
        half = output / ".checkpoint-000400-broken.incomplete"
        half.mkdir()
        (half / "model.pt").write_bytes(b"interrupted")
        self.assertEqual(latest_checkpoint(output), expected)
        marker = read_marker(expected)
        self.assertEqual(marker["step"], 2)
        self.assertEqual(set(marker["files"]), {"model.pt", "rank_00000.pt"})

    def test_truncated_or_wrong_contract_is_not_silently_restarted(self):
        output = self.root / "run"
        self.train(output, 2, save_at=(2,))
        manager = TrainingCheckpoints(self.root / "other", self.device, {"fixture": 2})
        try:
            with self.assertRaisesRegex(RuntimeError, "contract mismatch"):
                manager.select(str(output))
        finally:
            manager.close()
        folder = latest_checkpoint(output)
        (folder / "rank_00000.pt").write_bytes(b"broken")
        self.assertIsNone(latest_checkpoint(output))

    def test_equal_size_corruption_is_rejected_by_checksum(self):
        output = self.root / "run"
        self.train(output, 2, save_at=(2,))
        path = latest_checkpoint(output) / "rank_00000.pt"
        raw = path.read_bytes()
        path.write_bytes(raw[:128] + bytes([raw[128] ^ 1]) + raw[129:])
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            self.train(output, 3, resume=str(output))

    def test_failed_write_does_not_replace_previous_checkpoint(self):
        output = self.root / "run"
        self.train(output, 2, save_at=(2,))
        previous = latest_checkpoint(output)
        with mock.patch("wan_utils.training_resume._save_file", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(RuntimeError, "disk failure"):
                self.train(output, 3, resume=str(output), save_at=(3,))
        self.assertEqual(latest_checkpoint(output), previous)
        self.assertFalse((output / "checkpoint_model_000003").exists())

    def test_model_only_checkpoint_cannot_restore_momentum(self):
        folder = self.root / "old"
        folder.mkdir()
        torch.save({"generator": small_model().state_dict()}, folder / "model.pt")
        with self.assertRaisesRegex(RuntimeError, "weights alone"):
            self.train(self.root / "new", 1, resume=str(folder / "model.pt"))

    def test_data_cursor_must_be_an_optimizer_boundary(self):
        sampler = make_sampler(RandomWindows())
        next(sampler)
        sampler.commit_batch()
        state = sampler.state_dict()
        state["next_batch"] = 3
        with self.assertRaisesRegex(ValueError, "cursor"):
            sampler.load_state_dict(state, 2)
        sampler.close()

    def test_output_lock_rejects_concurrent_writers(self):
        first = TrainingCheckpoints(self.root, self.device, self.contract)
        try:
            with self.assertRaisesRegex(RuntimeError, "lock"):
                TrainingCheckpoints(self.root, self.device, self.contract)
        finally:
            first.close()

    def test_real_sigterm_sigkill_recover_from_last_complete_step(self):
        baseline, _, _ = self.train(self.root / "full", 5)
        context = multiprocessing.get_context("spawn")
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for during_save in (False, True):
                with self.subTest(signal=signum, during_save=during_save):
                    output = self.root / f"killed-{signum}-{during_save}"
                    self.train(output, 2, save_at=(2,))
                    reader, writer = context.Pipe(duplex=False)
                    process = context.Process(target=interrupted_training,
                                              args=(str(output), writer, during_save))
                    try:
                        process.start()
                        writer.close()
                        self.assertTrue(reader.poll(30), "training child did not reach interruption point")
                        reader.recv()
                        os.kill(process.pid, signum)
                        process.join(timeout=15)
                        self.assertEqual(process.exitcode, -signum)
                        self.assertEqual(read_marker(latest_checkpoint(output))["step"], 2)
                        recovered, _, _ = self.train(output, 5, resume=str(output))
                        equal(self, baseline, recovered)
                    finally:
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=10)
                        reader.close()

    def test_contract_binds_data_code_and_numerical_configuration(self):
        database = self.root / "data.mdb"
        database.write_bytes(b"fixture database")
        weights = self.root / "model.pt"
        weights.write_bytes(b"fixture weights")
        dataset = mock.Mock()
        dataset._sharded = False
        dataset.env.path.return_value = str(self.root)
        dataset.env.info.return_value = {"last_txnid": 1}
        dataset.sequence_lengths = np.array([32, 64], np.int64)
        dataset.temporal_metadata = [{"source_id": "fixture"}]
        cfg = OmegaConf.merge(config(), {"generator_ckpt": str(weights), "max_steps": 4,
                                        "logdir": "first-output", "log_iters": 200})
        first = build_contract(cfg, dataset, self.device)
        cfg.max_steps = 10
        cfg.logdir = "another-output"
        cfg.log_iters = 400
        self.assertEqual(first, build_contract(cfg, dataset, self.device))
        cfg.seed += 1
        self.assertNotEqual(first, build_contract(cfg, dataset, self.device))
        cfg.seed -= 1
        database.write_bytes(b"changed database")
        self.assertNotEqual(first, build_contract(cfg, dataset, self.device))

    def test_publication_failure_preserves_previous_complete_directory(self):
        output = self.root / "run"
        self.train(output, 2, save_at=(2,))
        previous = latest_checkpoint(output)
        with mock.patch("wan_utils.training_resume.os.rename", side_effect=OSError("publish failed")):
            with self.assertRaisesRegex(RuntimeError, "publish failed"):
                self.train(output, 3, resume=str(output), save_at=(3,))
        self.assertEqual(latest_checkpoint(output), previous)

    def test_training_loop_saves_every_200_completed_updates(self):
        from wan_trainer.camera_memory_diffusion import Trainer

        production = OmegaConf.load(Path(__file__).resolve().parents[3] / "configs/causal_camera_memory.yaml")
        self.assertEqual(production.log_iters, 200)
        self.assertEqual(production.max_steps, 0)
        for initial, target, expected in ((0, 401, [200, 400, 401]), (200, 400, [400]),
                                          (200, 200, [])):
            with self.subTest(initial=initial, target=target):
                trainer = Trainer.__new__(Trainer)
                trainer.config = OmegaConf.create(
                    {"log_iters": 200, "gc_interval": 100, "max_steps": target, "no_save": False})
                trainer.step = initial
                trainer.last_saved_step = initial
                trainer.is_main_process = True
                trainer.disable_wandb = True
                trainer.dataset = mock.Mock()
                trainer.checkpoints = mock.Mock()
                trainer.sampler = mock.Mock()
                trainer.dataloader = iter(())
                saved = []

                def update():
                    trainer.step += 1

                def save():
                    saved.append(trainer.step)
                    trainer.last_saved_step = trainer.step

                trainer.train_one_step = update
                trainer.save = save
                trainer.train()
                self.assertEqual(saved, expected)
                trainer.checkpoints.close.assert_called_once()

    def test_default_starts_fresh_even_when_output_contains_a_valid_checkpoint(self):
        output = self.root / "existing"
        self.train(output, 2, save_at=(2,))
        expected = self.train(self.root / "fresh", 1)
        actual = self.train(output, 1)
        equal(self, expected, actual)
        self.assertIsNone(resolve_checkpoint(""))
        self.assertIsNone(resolve_checkpoint("none"))
        with self.assertRaisesRegex(ValueError, "explicit"):
            resolve_checkpoint("auto")

    def test_resume_saves_into_the_original_experiment_directory(self):
        experiment = self.root / "experiment"
        self.train(experiment, 2, save_at=(2,))
        self.train(self.root / "ignored-new-output", 4, resume=str(experiment), save_at=(4,))
        self.assertTrue((experiment / "checkpoint_model_000002").is_dir())
        self.assertTrue((experiment / "checkpoint_model_000004").is_dir())
        self.assertFalse((self.root / "ignored-new-output/checkpoint_model_000004").exists())

    def test_optional_resume_handles_missing_and_invalid_without_global_search(self):
        experiment = self.root / "experiment"
        self.train(experiment, 2, save_at=(2,))
        self.assertIsNone(optional_checkpoint(""))
        self.assertIsNone(optional_checkpoint(str(self.root / "missing")))
        self.assertIsNone(optional_checkpoint(str(self.root)))
        self.assertEqual(optional_checkpoint(str(experiment)), experiment / "checkpoint_model_000002")
        (experiment / "checkpoint_model_000002/rank_00000.pt").unlink()
        self.assertIsNone(optional_checkpoint(str(experiment)))

    def test_pinned_loader_rng_container_remains_restorable(self):
        state = capture_rng(self.device)
        pinned_state = copy.deepcopy(state)
        pinned_state["python"] = [state["python"][0], list(state["python"][1]), state["python"][2]]
        restore_rng(pinned_state, self.device)
        equal(self, capture_rng(self.device), state)


if __name__ == "__main__":
    unittest.main()
