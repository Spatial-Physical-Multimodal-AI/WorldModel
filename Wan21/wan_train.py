import argparse
import math
import os
from omegaconf import OmegaConf
import wandb

from wan_trainer import (
    DiffusionTrainer, BidirectionalDiffusionTrainer, ODETrainer,
    ScoreDistillationTrainer, ConsistencyDistillationTrainer,
    CameraDiffusionTrainer, CameraMemoryDiffusionTrainer, CameraBidirectionalDiffusionTrainer,
    CameraODETrainer, CameraConsistencyDistillationTrainer,
    CameraScoreDistillationTrainer
)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--no_save", action="store_true")
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--logdir", type=str, default="", help="Path to the directory to save logs")
    parser.add_argument("--wandb-save-dir", type=str, default="", help="Path to the directory to save wandb logs")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--tf", action="store_true")
    parser.add_argument("--sp_size", type=int, default=1, help="Sequence parallel size (1=off)")
    parser.add_argument("--generator_ckpt", type=str, help="Override generator initialization checkpoint")
    parser.add_argument("--max_steps", type=int, help="Stage 2 optimizer-step limit; 0 runs indefinitely")
    parser.add_argument("--resume_from",
                        default="none",
                        help="Stage 2 explicit experiment/checkpoint directory or model.pt; "
                             "default none starts fresh, resumed checkpoints stay in the original experiment")

    args = parser.parse_args()

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("Wan21/configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config.tf = args.tf
    config.sp_size = args.sp_size
    # get the filename of config_path
    config_name = os.path.basename(args.config_path).split(".")[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb
    if args.generator_ckpt is not None:
        config.generator_ckpt = args.generator_ckpt
    if args.max_steps is not None:
        if args.max_steps < 0 or config.trainer != "camera_memory_diffusion":
            parser.error("--max_steps must be nonnegative and is supported by Stage 2 memory training")
        config.max_steps = args.max_steps
    if config.trainer == "camera_memory_diffusion":
        config.resume_from = args.resume_from
    elif args.resume_from != "none":
        parser.error("--resume_from is supported only by Stage 2 memory training")

    total_gpus = int(os.environ.get("WORLD_SIZE", 1))
    dp = total_gpus // config.sp_size
    accumulation = config.grad_accum_steps if config.trainer == "camera_memory_diffusion" else 1
    bsz = config.batch_size * dp * accumulation
    if config.trainer == "camera_memory_diffusion" and bsz != config.total_batch_size:
        raise ValueError(f"effective batch {bsz} != total_batch_size {config.total_batch_size}; "
                         "adjust batch_size, grad_accum_steps or the data-parallel GPU count")
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[BSZ Check] gpus={total_gpus}, dp={dp}, batch_size={config.batch_size}, effective_bsz={bsz}")
        assert bsz >= 16 or config.trainer == "camera_memory_diffusion", (
            f"effective_bsz={bsz} < 16. Increase batch_size in the config "
            f"(need batch_size >= {math.ceil(16 / dp)} with {dp} DP ranks), "
            f"or run on more GPUs."
        )

    if config.trainer == "diffusion":
        trainer = DiffusionTrainer(config)
    elif config.trainer == "bidirectional_diffusion":
        trainer = BidirectionalDiffusionTrainer(config)
    elif config.trainer == "ode":
        trainer = ODETrainer(config)
    elif config.trainer == "score_distillation":
        trainer = ScoreDistillationTrainer(config)
    elif config.trainer == "consistency_distillation":
        trainer = ConsistencyDistillationTrainer(config)
    elif config.trainer == "camera_diffusion":
        trainer = CameraDiffusionTrainer(config)
    elif config.trainer == "camera_memory_diffusion":
        trainer = CameraMemoryDiffusionTrainer(config)
    elif config.trainer == "camera_bidirectional_diffusion":
        trainer = CameraBidirectionalDiffusionTrainer(config)
    elif config.trainer == "camera_ode":
        trainer = CameraODETrainer(config)
    elif config.trainer == "camera_consistency_distillation":
        trainer = CameraConsistencyDistillationTrainer(config)
    elif config.trainer == "camera_score_distillation":
        trainer = CameraScoreDistillationTrainer(config)
    else:
        raise ValueError(f"Unknown trainer: {config.trainer}")
    trainer.train()

    wandb.finish()


if __name__ == "__main__":
    main()
