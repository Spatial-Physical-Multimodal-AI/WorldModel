import argparse
import torch
import os
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
import json

from wan_utils.dataset import TextDataset, TextImagePairDataset
from wan_utils.misc import set_seed
from wan_utils.camera_trajectory import parse_trajectory

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint folder")
parser.add_argument("--data_path", type=str, help="Path to the dataset")
parser.add_argument("--output_folder", type=str, help="Output folder")
parser.add_argument("--num_output_frames", type=int, default=20,
                    help="Output latent frames, not video frames; Stage 2 requires a multiple of 4 "
                         "(124 latents = 493 video frames at 16 FPS)")
parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
parser.add_argument("--seed", type=int, default=0, help="Random seed")
parser.add_argument("--i2v", action="store_true", help="Whether to perform I2V (or T2V by default)")
parser.add_argument("--sp_size", type=int, default=1, help="Sequence parallel size (1=disabled)")
parser.add_argument("--trajectory", type=str, default=None, help="Camera trajectory string (e.g., 'w*19' for camera control)")
parser.add_argument("--trajectory_path", type=str, default=None, help="Path to trajectory file (one trajectory string per line, aligned with data_path)")
parser.add_argument("--intrinsics", type=str, default=None,
                    help="Camera intrinsics used for PRoPE conditioning. Either 'fx,fy,cx,cy' "
                         "(normalized) or a path to a sekai .npz containing 'intrinsic' (3,3). "
                         "Default: [0.5,0.5,0.5,0.5].")
parser.add_argument("--trajectory_npz", type=str, default=None,
                    help="Optional path to a sekai .npz; use its 'extrinsic' (T,4,4) w2c as the "
                         "camera trajectory (subsampled to num_output_frames, normalized to frame 0) "
                         "instead of a pose string.")
parser.add_argument("--trajectory_source_fps", type=float, default=None,
                    help="Stage 2 NPZ source FPS; default probes the paired MP4, never infers it from pose count.")
parser.add_argument("--trajectory_start_frame", type=int, default=0,
                    help="Stage 2 source-frame offset when sampling a camera NPZ.")
args = parser.parse_args()


def _load_intrinsics(spec):
    """Return normalized [fx, fy, cx, cy] from 'fx,fy,cx,cy' or a sekai .npz (intrinsic 3x3)."""
    import numpy as np
    if not spec:
        return np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    if spec.endswith(".npz"):
        K = np.load(spec)["intrinsic"].astype(np.float32)  # (3,3) normalized
        return np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]], dtype=np.float32)
    vals = [float(x) for x in spec.split(",")]
    assert len(vals) == 4, "intrinsics must be fx,fy,cx,cy"
    return np.array(vals, dtype=np.float32)


def _npz_viewmats(npz_path, num_frames):
    """Sample `num_frames` w2c viewmats from a sekai .npz extrinsic, normalized to frame 0.

    Matches the training convention (build_viewmats_and_Ks): all poses are aligned
    relative to the first frame, which becomes identity.
    """
    import numpy as np
    E = np.load(npz_path)["extrinsic"].astype(np.float64)  # (T,4,4) w2c
    T = E.shape[0]
    idx = np.linspace(0, T - 1, num_frames).round().astype(int)
    viewmats = E[idx].astype(np.float32)  # (num_frames,4,4)
    c2w = np.linalg.inv(viewmats)
    C0_inv = np.linalg.inv(c2w[0])
    c2w_aligned = np.array([C0_inv @ C for C in c2w])
    viewmats = np.linalg.inv(c2w_aligned).astype(np.float32)
    # Scale-normalize translation to unit magnitude (matches build_viewmats_and_Ks).
    t = viewmats[:, :3, 3]
    scale = float(np.linalg.norm(t, axis=1).max())
    if scale > 1e-6:
        viewmats[:, :3, 3] /= scale
    return viewmats

# Initialize distributed inference
# IMPORTANT: distributed init MUST happen before importing pipeline modules,
# because causal_model.py checks for CleanCode SP infra at import time.
if args.sp_size > 1:
    # SP mode requires torchrun with nproc_per_node >= sp_size
    world_size_env = int(os.environ.get("WORLD_SIZE", 1))
    assert world_size_env >= args.sp_size, (
        f"SP requires at least {args.sp_size} processes, but WORLD_SIZE={world_size_env}. "
        f"Launch with: torchrun --nproc_per_node={args.sp_size} inference.py ... --sp_size {args.sp_size}"
    )
    from wan_utils.distributed import launch_distributed_job, get_sp_seed_offset
    launch_distributed_job(backend="nccl", sp_size=args.sp_size)
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
elif "LOCAL_RANK" in os.environ:
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()

else:
    device = torch.device("cuda")
    local_rank = 0
    world_size = 1

# Seed: under SP, ranks in the same SP group must share the same seed
if args.sp_size > 1:
    set_seed(args.seed + get_sp_seed_offset())
else:
    set_seed(args.seed)

# Refresh gpu device handle (demo_utils.memory.gpu is captured at import time
# before distributed init sets the correct CUDA device)
from demo_utils import memory as _mem
_mem.gpu = torch.device(f'cuda:{local_rank}')
gpu = _mem.gpu

print(f'Free VRAM {get_cuda_free_memory_gb(gpu)} GB')
low_memory = get_cuda_free_memory_gb(gpu) < 40

torch.set_grad_enabled(False)

config = OmegaConf.load(args.config_path)
default_config = OmegaConf.load("Wan21/configs/default_config.yaml")
config = OmegaConf.merge(default_config, config)

# Import pipeline AFTER distributed init so causal_model.py sees CleanCode SP infra
from pipeline import (
    CameraMemoryInferencePipeline,
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
    BidirectionalDiffusionInferencePipeline,
    BidirectionalInferencePipeline,
)

# Initialize pipeline
is_causal = config.get('causal', True)
is_memory = config.get("trainer") == "camera_memory_diffusion"
if is_memory and (args.sp_size != 1 or args.i2v):
    raise ValueError("Stage 2 memory inference supports sp_size=1 and whole-chunk video/T2V continuation")
noise_device = torch.device("cpu") if is_memory else device
latent_spatial_shape = list(config.image_or_video_shape[-3:]) if is_memory else [16, 60, 104]

if is_memory:
    if not args.checkpoint_path:
        raise ValueError("Stage 2 memory inference requires --checkpoint_path")
    pipeline = CameraMemoryInferencePipeline(config, device=device)
elif hasattr(config, 'denoising_step_list'):
    # Few-step inference
    if is_causal:
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = BidirectionalInferencePipeline(config, device=device)
else:
    # Multi-step diffusion inference
    if is_causal:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)
    else:
        pipeline = BidirectionalDiffusionInferencePipeline(config, device=device)

if is_memory:
    from wan_utils.checkpoint import load_generator_checkpoint
    load_generator_checkpoint(pipeline.generator, args.checkpoint_path,
                              use_ema=args.use_ema, expected_config=config)
elif args.checkpoint_path:
    state_dict = torch.load(args.checkpoint_path, map_location="cpu")
    key = 'generator_ema'
    try:
        gen_sd = state_dict[key]
    except:
        key = 'generator'
        gen_sd = state_dict[key]
    
    try:
        pipeline.generator.load_state_dict(gen_sd)
    except RuntimeError:
        fixed = {}
        for k, v in gen_sd.items():
            if k.startswith("model._fsdp_wrapped_module."):
                k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
            fixed[k] = v
        pipeline.generator.load_state_dict(fixed, strict=False)

pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
else:
    pipeline.text_encoder.to(device=gpu)
pipeline.generator.to(device=gpu)
pipeline.vae.to(device=gpu)


# Create dataset
if args.i2v:
    assert not dist.is_initialized(), "I2V does not support distributed inference yet"
    transform = transforms.Compose([
        transforms.Resize((480, 832)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    dataset = TextImagePairDataset(args.data_path, transform=transform)
else:
    dataset = TextDataset(prompt_path=args.data_path)
num_prompts = len(dataset)
print(f"Number of prompts: {num_prompts}")

if dist.is_initialized() and args.sp_size <= 1:
    # Standard DP: split prompts across ranks
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
elif dist.is_initialized() and args.sp_size > 1:
    # SP mode: use SP-aware sampler so ranks in the same SP group get the same data
    from wan_utils.distributed import get_sp_data_sampler
    sampler = get_sp_data_sampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory (only on main process to avoid race conditions)
if local_rank == 0:
    os.makedirs(args.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()

# Load per-prompt trajectory list if provided
trajectory_list = None
if args.trajectory_path:
    with open(args.trajectory_path, encoding="utf-8") as _f:
        trajectory_list = [line.strip() for line in _f if line.strip()]
    assert len(trajectory_list) >= num_prompts, (
        f"trajectory_path has {len(trajectory_list)} lines but need >= {num_prompts} prompts"
    )

def encode(self, videos: torch.Tensor) -> torch.Tensor:
    device, dtype = videos[0].device, videos[0].dtype
    scale = [self.mean.to(device=device, dtype=dtype),
             1.0 / self.std.to(device=device, dtype=dtype)]
    output = [
        self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
        for u in videos
    ]

    output = torch.stack(output, dim=0)
    return output


# Latency bookkeeping (rank 0 only; first prompt is recorded as None to skip warmup).
# All pipelines expose `last_chunk0_latency`: time from sampling start to the first
# denoised latent ready, EXCLUDING VAE decode — matches HY15 latency definition.
chunk0_latencies = []


for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
    idx = batch_data['idx'].item()

    if isinstance(batch_data, dict):
        batch = batch_data
    elif isinstance(batch_data, list):
        batch = batch_data[0]  # First (and only) item in the batch

    all_video = []
    num_generated_frames = 0  # Number of generated (latent) frames
    
    
    if args.i2v:
        assert config.num_frame_per_block == 1, "Current I2V only supports the frame-wise model."
        # For image-to-video, batch contains image and caption
        prompt = batch['prompts'][0]  # Get caption from batch
        output_path = os.path.join(args.output_folder, f'{prompt[:100]}.mp4')
        if os.path.exists(output_path):
            print('Video has been generated. Pass!')
            continue
        # Process the image
        image = batch['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)

        # Encode the input image as the first latent
        initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
        prompts = [prompt] 
        sampled_noise = torch.randn(
            [1, args.num_output_frames - 1, 16, 60, 104], device=device, dtype=torch.bfloat16
        )
    else:
        # For text-to-video, batch is just the text prompt
        prompt = batch['prompts'][0]
        output_path = os.path.join(args.output_folder, f'{prompt[:100]}.mp4')
        if os.path.exists(output_path):
            print('Video has been generated. Pass!')
            continue
        extended_prompt = batch['extended_prompts'][0] if 'extended_prompts' in batch else None
        if extended_prompt is not None:
            prompts = [extended_prompt] 
        else:
            prompts = [prompt] 

        initial_latent = None
        sampled_noise = torch.randn(
            [1, args.num_output_frames, *latent_spatial_shape], device=noise_device, dtype=torch.bfloat16
        )

    # Parse camera trajectory if provided
    viewmats = None
    Ks = None
    traj_str = None
    if args.trajectory_npz:
        # Real sekai trajectory (extrinsic) -> viewmats, normalized to first frame
        import numpy as np
        traj_str = os.path.basename(args.trajectory_npz).replace(".npz", "")
        if is_memory:
            from wan_utils.camera_trajectory import load_stage2_npz_viewmats
            viewmats_np = load_stage2_npz_viewmats(
                args.trajectory_npz, args.num_output_frames, config.video_fps,
                args.trajectory_source_fps, args.trajectory_start_frame)
        else:
            viewmats_np = _npz_viewmats(args.trajectory_npz, args.num_output_frames)
        fx, fy, cx, cy = _load_intrinsics(
            args.intrinsics or (args.trajectory_npz if is_memory else None))
        Ks_np = np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]] * len(viewmats_np), dtype=np.float32)
        viewmats = torch.from_numpy(viewmats_np).unsqueeze(0).to(
            device=noise_device, dtype=torch.float32 if is_memory else torch.bfloat16)
        Ks = torch.from_numpy(Ks_np).unsqueeze(0).to(
            device=noise_device, dtype=torch.float32 if is_memory else torch.bfloat16)
    elif trajectory_list:
        traj_str = trajectory_list[idx]
    elif args.trajectory:
        traj_str = args.trajectory
    if traj_str and viewmats is None:
        import numpy as np
        viewmats_np = parse_trajectory(traj_str)
        # Intrinsics must match the training distribution (e.g. sekai: [0.5,0.8889,0.5,0.5]).
        # Provide via --intrinsics 'fx,fy,cx,cy' or a sekai .npz.
        fx, fy, cx, cy = _load_intrinsics(args.intrinsics)
        Ks_np = np.array([[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]] * len(viewmats_np), dtype=np.float32)
        viewmats = torch.from_numpy(viewmats_np).unsqueeze(0).to(
            device=noise_device, dtype=torch.float32 if is_memory else torch.bfloat16)
        Ks = torch.from_numpy(Ks_np).unsqueeze(0).to(
            device=noise_device, dtype=torch.float32 if is_memory else torch.bfloat16)

    # Generate frames
    video, latents = pipeline.inference(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        initial_latent=initial_latent,
        viewmats=viewmats,
        Ks=Ks
    )

    # Record latency on rank 0; first prompt is warmup → None.
    # All pipelines stop the timer before VAE decode (see pipeline.last_chunk0_latency).
    if local_rank == 0:
        sample_lat = getattr(pipeline, "last_chunk0_latency", None)
        if len(chunk0_latencies) >= 1:
            chunk0_latencies.append(sample_lat)
        else:
            chunk0_latencies.append(None)

    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
    all_video.append(current_video)
    num_generated_frames += latents.shape[1]

    # Final output video
    clean_latent = latents[0].cpu() 
    video = 255.0 * torch.cat(all_video, dim=1)

    # Clear VAE cache
    pipeline.vae.model.clear_cache()

    traj_suffix = "_" + traj_str.replace("*", "").replace(",", "") if traj_str else ""
    output_path = os.path.join(args.output_folder, f'{prompt[:100]}{traj_suffix}.mp4')
    if not (args.sp_size > 1 and local_rank != 0):
        write_video(output_path, video[0], fps=float(config.video_fps) if is_memory else 16)
        if is_memory:
            manifest = {
                "version": 1, "checkpoint": args.checkpoint_path, "seed": args.seed,
                "prompt": prompts[0], "negative_prompt": config.negative_prompt,
                "latent_frames": int(latents.shape[1]), "video_frames": int(video.shape[1]),
                "fps": float(config.video_fps), "sampling_steps": int(config.sampling_steps),
                "guidance_scale": float(config.guidance_scale),
                "inference_memory_sigma": float(config.inference_memory_sigma),
                "solver_state_dtype": "float32", "model_dtype": str(next(pipeline.generator.parameters()).dtype),
                "memory_strategy": config.memory_strategy, "memory_frames": int(config.memory_frames),
                "pred_latent_size": int(config.pred_latent_size),
                "trajectory": args.trajectory, "trajectory_npz": args.trajectory_npz,
                "trajectory_path": args.trajectory_path, "intrinsics": args.intrinsics,
                "trajectory_source_fps": args.trajectory_source_fps,
                "trajectory_start_frame": args.trajectory_start_frame,
                "memory_frame_indices": pipeline.last_memory_indices,
            }
            with open(os.path.splitext(output_path)[0] + ".json", "w", encoding="utf-8") as handle:
                json.dump(manifest, handle, indent=2, ensure_ascii=False)
    if dist.is_initialized():
        dist.barrier()


# Aggregate latency on rank 0 (drop the first prompt's warmup).
if local_rank == 0:
    valid = [v for v in chunk0_latencies[1:] if v is not None]
    if valid:
        print(f"[timing] rank0 chunk0 latency excl. decode (from 2nd prompt): "
              f"avg={sum(valid)/len(valid):.3f}s over {len(valid)} samples")

       
