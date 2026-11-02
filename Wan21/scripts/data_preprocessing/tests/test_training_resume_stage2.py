import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared")]

import lmdb
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing

from test_training_resume import equal
from wan.modules.causal_model import CausalWanModel
from wan_trainer.camera_memory_diffusion import Trainer
from wan_utils.distributed import fsdp_state_dict
from wan_utils.training_resume import _cpu, capture_rng
from wan_utils.wan_wrapper import WanDiffusionWrapper


def small_causal(*args, **kwargs):
    return CausalWanModel(dim=64, ffn_dim=128, freq_dim=32, text_dim=32,
                          num_heads=4, num_layers=1, text_len=8)


class SmallText(torch.nn.Module):
    def __init__(self):
        super().__init__()
        width = 4096 if os.environ.get("MAI_TEST_STAGE2_FULL_MODEL") == "1" else 32
        self.embedding = torch.nn.Parameter(torch.zeros(8, width), requires_grad=False)

    def forward(self, text_prompts):
        return {"prompt_embeds": self.embedding[None].expand(len(text_prompts), -1, -1)}


def make_data(path):
    path.mkdir()
    with lmdb.open(str(path), map_size=8 << 20) as env, env.begin(write=True) as txn:
        count = 8
        for name, shape in (("latents", f"{count} 16 4 4"), ("poses", f"{count} 7"),
                            ("intrinsics", f"{count} 4"), ("prompts", str(count)),
                            ("temporal", str(count)), ("lengths", f"{count} 1")):
            txn.put(f"{name}_shape".encode(), shape.encode())
        rng = np.random.default_rng(3)
        for index in range(count):
            length = 124 if index < 4 else 64
            frames = 4 * length - 3
            poses = np.zeros((length, 7), np.float32)
            poses[:, -1] = 1
            poses[:, 0] = np.arange(length) / 100
            timing = {"version": 1, "sampling": "fixed_fps", "source_id": f"fixture/{index}",
                      "source_frames": frames, "source_fps": 16, "target_fps": 16,
                      "video_frames": frames, "source_start_frame": 0, "source_end_frame": frames - 1}
            for key, value in {
                "latents": rng.normal(size=(length, 16, 4, 4)).astype(np.float16).tobytes(),
                "poses": poses.tobytes(), "intrinsics": np.array([.5, .8, .5, .5], np.float32).tobytes(),
                "lengths": np.array([length], np.int32).tobytes(),
                "prompts": f"fixture {index}".encode(), "temporal": json.dumps(timing).encode(),
            }.items():
                txn.put(f"{key}_{index}_data".encode(), value)


def stage2_worker(rank, replicas, port, directory, mode):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(replicas), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port),
                      GLOO_SOCKET_IFNAME="lo", NCCL_CROSS_NIC="1")
    torch.set_num_threads(1)
    memory_limit = float(os.environ.get("MAI_TEST_GPU_MEMORY_GIB", "0"))
    if memory_limit:
        total_memory = torch.cuda.get_device_properties(rank).total_memory
        fraction = memory_limit * 2**30 / total_memory
        if not 0 < fraction < 1:
            raise ValueError("MAI_TEST_GPU_MEMORY_GIB must be positive and smaller than device memory")
        torch.cuda.set_per_process_memory_fraction(fraction, rank)
    directory = Path(directory)
    full_model = os.environ.get("MAI_TEST_STAGE2_FULL_MODEL") == "1"
    packed = os.environ.get("MAI_TEST_STAGE2_PACKED") == "1"
    checkpoint = ROOT / "checkpoints/stage1/8000/model.pt" if full_model else directory / "initial.pt"
    config = OmegaConf.merge(
        OmegaConf.load(ROOT / "Wan21/configs/default_config.yaml"),
        OmegaConf.load(ROOT / ("Wan21/configs/causal_camera_memory_v2.yaml" if packed
                              else "Wan21/configs/causal_camera_memory.yaml")),
        {"generator_ckpt": str(checkpoint), "data_path": str(directory / "data"),
         "logdir": str(directory / ("baseline" if mode == "full" else "resumed")),
         "wandb_save_dir": str(directory), "disable_wandb": True, "sp_size": 1, "tf": False,
         "seed": 17, "num_workers": 2, "max_steps": 4, "no_save": False,
         "total_batch_size": 2 * replicas, "grad_accum_steps": 2,
         "image_or_video_shape": [1, 28 if packed else 24, 16, 4, 4],
         "horizon_steps": [0, 1, 2], "bootstrap_probability": 0,
         "ema_start_step": 1,
         "replay_start_step": 0, "replay_ramp_steps": 1, "replay_probability": 1,
         "replay_denoising_steps": 1, "log_iters": 2,
         "resume_from": str(directory / "resumed") if mode == "resume" else "none"},
    )
    if packed:
        config.short_causal_steps = 1
        config.lr_warmup_steps = 2
        config.lr_decay_steps = 6
    factory = CausalWanModel.from_pretrained if full_model else small_causal
    with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=factory), \
            mock.patch("wan_utils.wan_wrapper.WanTextEncoder", SmallText):
        trainer = Trainer(config)
    losses = []
    try:
        while trainer.step < (2 if mode == "partial" else 4):
            metrics = trainer.train_one_step()
            losses.append(metrics)
        if mode == "partial":
            trainer.save()
        else:
            weights = fsdp_state_dict(trainer.model.generator)
            torch.save({
                "weights": weights, "optimizer": _cpu(trainer.generator_optimizer.state_dict()),
                "ema": _cpu(trainer.generator_ema.state_dict()),
                "rng": capture_rng(trainer.device), "data": trainer.sampler.state_dict(), "losses": losses,
            }, directory / f"{mode}-{rank}.pt")
        print(
            f"[Validation] mode={mode} rank={rank} step={trainer.step} "
            f"peak_allocated_gib={torch.cuda.max_memory_allocated(trainer.device) / 2**30:.3f} "
            f"peak_reserved_gib={torch.cuda.max_memory_reserved(trainer.device) / 2**30:.3f}",
            flush=True)
    finally:
        trainer.dataloader = None
        trainer.loader = None
        trainer.sampler.close()
        trainer.dataset.close()
        trainer.checkpoints.close()
        dist.destroy_process_group()


@unittest.skipUnless(os.environ.get("MAI_TEST_STAGE2_RESUME") == "1",
                     "set MAI_TEST_STAGE2_RESUME=1 for real Stage2/PRoPE/FlexAttention restart testing")
class Stage2ResumeIntegrationTests(unittest.TestCase):
    def test_actual_stage2_loss_sampling_replay_and_fsdp_resume_exactly(self):
        replicas = 2
        if os.environ.get("MAI_TEST_STAGE2_FULL_MODEL") == "1":
            free = [torch.cuda.mem_get_info(device)[0] for device in range(replicas)]
            if min(free) < 48 * 2**30:
                self.skipTest("full 1.3B restart check needs at least 48 GiB free on each test GPU")
        with tempfile.TemporaryDirectory(
                prefix="mai-stage2-resume-", dir=os.environ.get("MAI_TEST_CHECKPOINT_ROOT")) as temporary:
            directory = Path(temporary)
            make_data(directory / "data")
            if os.environ.get("MAI_TEST_STAGE2_FULL_MODEL") != "1":
                torch.manual_seed(5)
                with mock.patch("wan_utils.wan_wrapper.CausalWanModel.from_pretrained", side_effect=small_causal):
                    generator = WanDiffusionWrapper(is_causal=True, use_camera=True, timestep_shift=5)
                torch.save({"generator": generator.state_dict()}, directory / "initial.pt")
                del generator
            for mode in ("full", "partial", "resume"):
                with socket.socket() as server:
                    server.bind(("127.0.0.1", 0))
                    port = server.getsockname()[1]
                multiprocessing.spawn(stage2_worker, args=(replicas, port, temporary, mode),
                                      nprocs=replicas, join=True)
            for rank in range(replicas):
                baseline = torch.load(directory / f"full-{rank}.pt", weights_only=True)
                recovered = torch.load(directory / f"resume-{rank}.pt", weights_only=True)
                baseline["losses"] = baseline["losses"][2:]
                equal(self, baseline, recovered)


if __name__ == "__main__":
    unittest.main()
