from datetime import timedelta
from contextlib import nullcontext
import gc
import os
from pathlib import Path
import random
import socket
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[3]),
               str(Path(__file__).resolve().parents[4] / "shared")]

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from test_training_resume import RandomWindows, config, equal, make_sampler, small_model
from wan_utils.distributed import EMA_FSDP, fsdp_state_dict, fsdp_wrap
from wan_utils.training_resume import (
    TrainingCheckpoints, _cpu, capture_rng, configure_determinism, restore_rng,
)


def worker(rank, replicas, port, directory, mode):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    configure_determinism()
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=replicas,
                            init_method=f"tcp://127.0.0.1:{port}", timeout=timedelta(seconds=90))
    control = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
    path = Path(directory)
    cfg = config()
    dataset = RandomWindows()
    step = 0
    sampler = make_sampler(dataset, rank=rank, replicas=replicas, horizon=lambda: 32 if step < 3 else 64)
    manager = TrainingCheckpoints(path / ("baseline" if mode == "full" else "resumed"),
                                  device, {"fixture": "FSDP", "world": replicas}, control)
    try:
        weights_path = manager.select(str(path / "resumed") if mode == "resume" else "none")
        torch.manual_seed(5)
        raw_model = small_model()
        if weights_path:
            raw_model.load_state_dict(torch.load(weights_path, weights_only=True)["generator"])
        model = fsdp_wrap(raw_model, sharding_strategy="hybrid_full", mixed_precision=True,
                          min_num_params=100)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        random.seed(11 + rank)
        np.random.seed(11 + rank)
        torch.manual_seed(11 + rank)
        step, ema, rng = manager.restore(model, optimizer, sampler)
        iterator = iter(sampler)
        if rng is not None:
            restore_rng(rng, device)
        losses, batches = [], []
        while step < (2 if mode == "partial" else 5):
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0
            for micro in range(2):
                batch = next(iterator)
                batches.append(batch)
                target = torch.randn(batch.shape[0], 1, device=device) + random.random() + np.random.random()
                context = model.no_sync() if micro == 0 else nullcontext()
                with context:
                    loss = (model(batch.to(device, dtype=torch.bfloat16)).float() - target).square().mean() / 2
                    loss.backward()
                sampler.commit_batch()
                loss_sum += float(loss.detach())
            model.clip_grad_norm_(1.0)
            optimizer.step()
            step += 1
            if ema is None:
                ema = EMA_FSDP(model, decay=.8)
            else:
                ema.update(model)
            losses.append(loss_sum)
        if mode == "partial":
            before = capture_rng(device)
            manager.save(model, optimizer, sampler, step, cfg, ema)
            after = capture_rng(device)
            assert torch.equal(before["cuda"], after["cuda"])
            assert torch.equal(before["torch"], after["torch"])
        else:
            weights = fsdp_state_dict(model)
            torch.save({"weights": weights, "optimizer": _cpu(optimizer.state_dict()),
                        "ema_local": ema.state_dict(), "rng": capture_rng(device),
                        "sampler": sampler.state_dict(), "losses": losses, "batches": batches},
                       path / f"{mode}-{rank}.pt")
        del iterator, optimizer, model, raw_model
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        sampler.close()
        manager.close()
        dist.destroy_process_group()


@unittest.skipUnless(os.environ.get("MAI_TEST_CUDA_RESUME") == "1",
                     "set MAI_TEST_CUDA_RESUME=1 for bounded real FSDP restart checks")
class CudaTrainingResumeTests(unittest.TestCase):
    def test_exact_fsdp_adamw_ema_rng_and_data_across_process_restarts(self):
        replicas = int(os.environ.get("MAI_TEST_RESUME_RANKS", "2"))
        self.assertGreaterEqual(torch.cuda.device_count(), replicas)
        with tempfile.TemporaryDirectory(prefix="mai-fsdp-resume-") as directory:
            for mode in ("full", "partial", "resume"):
                with socket.socket() as server:
                    server.bind(("127.0.0.1", 0))
                    port = server.getsockname()[1]
                multiprocessing.spawn(worker, args=(replicas, port, directory, mode),
                                      nprocs=replicas, join=True)
            for rank in range(replicas):
                full = torch.load(Path(directory) / f"full-{rank}.pt", weights_only=True)
                resumed = torch.load(Path(directory) / f"resume-{rank}.pt", weights_only=True)
                full["losses"] = full["losses"][2:]
                full["batches"] = full["batches"][4:]
                equal(self, full, resumed)


if __name__ == "__main__":
    unittest.main()
