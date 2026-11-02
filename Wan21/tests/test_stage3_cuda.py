import os
from pathlib import Path
import socket
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared"),
               str(ROOT / "Wan21/scripts/data_preprocessing/tests")]

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from stages.stage3.memory import GeometryRecall
from stages.stage3.trainer import RecallTrainer
from test_stage3_georecall import config, cameras
from test_training_resume_stage2 import make_data, small_causal, SmallText
from wan_utils.distributed import fsdp_state_dict
from wan_utils.training_resume import _cpu, capture_rng
from wan_utils.wan_wrapper import WanDiffusionWrapper


def worker(rank, port, directory, mode):
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), GLOO_SOCKET_IFNAME="lo",
                      NCCL_CROSS_NIC="1")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(
        2 * 2**30 / torch.cuda.get_device_properties(rank).total_memory, rank)
    directory = Path(directory)
    c = config()
    c.update(
        generator_ckpt=str(directory / "stage2.pt"), data_path=str(directory / "data"),
        logdir=str(directory / ("baseline" if mode == "full" else "resumed")),
        wandb_save_dir=str(directory / ("logs-" + mode)), resume_from="none",
        total_batch_size=4, grad_accum_steps=2, num_workers=0, max_steps=4,
        mixed_precision=True, gradient_checkpointing=True, memory_checkpointing=True,
        bootstrap_probability=.25, history_sigma_max=.03, memory_dropout=.1,
        ema_start_step=1, lr_warmup_steps=2, lr_decay_steps=6, log_iters=2,
    )
    if mode == "resume":
        c.resume_from = str(directory / "resumed")
    with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal), \
            mock.patch("stages.stage3.model.WanTextEncoder", SmallText):
        trainer = RecallTrainer(c)
    try:
        while trainer.step < (2 if mode == "partial" else 4):
            trainer.train_one_step()
        if mode == "partial":
            trainer.save()
        else:
            weights = fsdp_state_dict(trainer.model.generator)
            torch.save(dict(weights=weights, optimizer=_cpu(trainer.optimizer.state_dict()),
                            ema=_cpu(trainer.ema.state_dict()), data=trainer.sampler.state_dict(),
                            rng=capture_rng(trainer.device)),
                       directory / f"{mode}-{rank}.pt")
        print(f"[GeoRecall CUDA] rank={rank} mode={mode} step={trainer.step} "
              f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.3f}", flush=True)
    finally:
        trainer.close()


def nested_close(test, first, second):
    if isinstance(first, torch.Tensor):
        if first.is_floating_point():
            torch.testing.assert_close(first, second, rtol=1e-4, atol=2e-6)
        else:
            test.assertTrue(torch.equal(first, second))
    elif isinstance(first, dict):
        test.assertEqual(first.keys(), second.keys())
        for key in first:
            nested_close(test, first[key], second[key])
    elif isinstance(first, (tuple, list)):
        test.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            nested_close(test, a, b)
    else:
        test.assertEqual(first, second)


class RecallCudaTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MAI_TEST_GEO_DISTRIBUTED") == "1", "opt-in bounded 2-GPU integration")
    def test_training_checkpoint_and_restore(self):
        with tempfile.TemporaryDirectory(prefix="georecall-", dir=os.environ["MAI_TEST_CHECKPOINT_ROOT"]) as path:
            directory = Path(path)
            make_data(directory / "data")
            torch.manual_seed(9)
            with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal):
                initial = WanDiffusionWrapper(is_causal=True, use_camera=True, timestep_shift=5)
            initial.model.head.head.weight.data.normal_(std=.02)
            torch.save({"generator": initial.state_dict(), "config": {"pipeline_stage": 2}},
                       directory / "stage2.pt")
            del initial
            for mode in ("full", "partial", "resume"):
                with socket.socket() as server:
                    server.bind(("127.0.0.1", 0))
                    port = server.getsockname()[1]
                multiprocessing.spawn(worker, args=(port, path, mode), nprocs=2, join=True)
            for rank in range(2):
                first = torch.load(directory / f"full-{rank}.pt", weights_only=True)
                second = torch.load(directory / f"resume-{rank}.pt", weights_only=True)
                nested_close(self, first, second)

    @unittest.skipUnless(os.environ.get("MAI_TEST_GEO_FULLRES") == "1", "opt-in full-spatial geometry check")
    def test_full_spatial_memory_backward_with_hard_allocation_limit(self):
        torch.set_num_threads(1)
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
        memory = GeometryRecall(8, 8, True).to(device=device, dtype=torch.bfloat16)
        source = torch.randn(1, 124, 16, 60, 104, device=device, dtype=torch.bfloat16)
        query = torch.randn(1, 16, 16, 60, 104, device=device, dtype=torch.bfloat16)
        views, K = cameras(124)
        views[:, :, 0, 3] = torch.arange(124) * .01
        views, K = views.to(device), K.to(device)
        torch.cuda.synchronize()
        started = time.monotonic()
        prediction, coverage, _ = memory.retrieve(
            memory.encode(source), query, views, K, views[:, 30:46], K[:, 30:46],
            torch.arange(124, device=device)[None],
            torch.ones(1, 124, device=device, dtype=torch.bool),
            torch.full((1, 16), 96, device=device, dtype=torch.long),
            torch.full((1, 16), .5, device=device))
        loss = (prediction.float() - source[:, 30:46].float()).square().mean()
        loss.backward()
        torch.cuda.synchronize()
        self.assertEqual(prediction.shape, (1, 16, 16, 60, 104))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(memory.readout.weight.grad).all())
        peak = torch.cuda.max_memory_allocated() / 2**30
        self.assertLess(peak, 8)
        print(f"[GeoRecall full spatial] source=124 target=16 latent=60x104 depth=8 "
              f"loss={float(loss.detach()):.6f} coverage={float(coverage.mean()):.4f} "
              f"peak_gib={peak:.3f} seconds={time.monotonic() - started:.2f}", flush=True)


if __name__ == "__main__":
    unittest.main()
