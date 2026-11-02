import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf
import torch
from torchvision.io import write_video

from stages.stage2.inference import sample_short_video
from stages.stage2.model import ShortCausalModel
from wan_utils.camera_trajectory import parse_trajectory
from wan_utils.checkpoint import load_generator_checkpoint
from wan_utils.wan_wrapper import WanVAEWrapper


def main():
    parser = argparse.ArgumentParser(description="Strict short Stage2 T2V inference (20 latents / 77 frames)")
    parser.add_argument("--config_path", default="Wan21/configs/stage2_short_causal.yaml")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--trajectory", default="w*19")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--use_ema", dest="use_ema", action="store_true",
                         help="require EMA weights; by default prefer EMA when available")
    weights.add_argument("--use_raw", dest="use_ema", action="store_false")
    parser.set_defaults(use_ema=None)
    args = parser.parse_args()
    output = Path(args.output)
    if not args.prompt.strip():
        parser.error("prompt must not be empty")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("refusing to overwrite an existing inference result")
    config = OmegaConf.load(args.config_path)
    use_ema = args.use_ema
    if use_ema is None and not config.prefer_ema:
        use_ema = False
    views = torch.from_numpy(parse_trajectory(args.trajectory)).float()[None]
    if views.shape[1] != 20:
        parser.error("the short trajectory must contain 20 poses (durations sum to 19)")
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    with torch.no_grad():
        model = ShortCausalModel(config, torch.device("cpu"))
        saved = load_generator_checkpoint(model.generator, args.checkpoint_path, use_ema=use_ema)
        selected_ema = use_ema if use_ema is not None else "generator_ema" in saved
        if saved.get("config", {}).get("pipeline_stage") != 2:
            raise ValueError("this inference entry requires the new short Stage2 checkpoint")
        model.text_encoder.to(device=device, dtype=torch.bfloat16)
        conditional = model.text_encoder(text_prompts=[args.prompt])
        unconditional = (model.text_encoder(text_prompts=[config.negative_prompt])
                         if config.guidance_scale != 1 else None)
        del model.text_encoder
        torch.cuda.empty_cache()
        model.generator.eval().to(device=device, dtype=torch.bfloat16)
        K = torch.tensor([[.5, 0, .5], [0, .8888889, .5], [0, 0, 1]], device=device)
        noise = torch.randn(1, 20, 16, 60, 104, device=device, dtype=torch.bfloat16)
        latent = sample_short_video(
            model.generator, noise, conditional, views.to(device), K[None, None].expand(1, 20, -1, -1),
            config.sampling_steps, config.timestep_shift, unconditional, config.guidance_scale,
            sampler=config.sampling_solver)
        vae = WanVAEWrapper().to(device=device, dtype=torch.bfloat16)
        video = ((vae.decode_to_pixel(latent.to(torch.bfloat16)).float() + 1) / 2).clamp(0, 1)
        if video.shape[1] != 77 or not torch.isfinite(video).all():
            raise FloatingPointError("invalid short-video VAE output")
        video = video.cpu()
    output.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(output), (video[0].permute(0, 2, 3, 1) * 255).round().byte(),
                fps=config.video_fps, video_codec="libx264", options={"crf": "18", "threads": "1"})
    output.with_suffix(".json").write_text(json.dumps({
        "checkpoint": args.checkpoint_path, "prompt": args.prompt, "trajectory": args.trajectory,
        "seed": args.seed, "latent_frames": 20, "video_frames": video.shape[1],
        "sampler": config.sampling_solver, "sampling_steps": config.sampling_steps,
        "guidance_scale": config.guidance_scale, "timestep_shift": config.timestep_shift,
        "negative_prompt": config.negative_prompt, "weights": "ema" if selected_ema else "raw",
        "fps": config.video_fps, "duration_seconds": video.shape[1] / config.video_fps,
    }, indent=2))


if __name__ == "__main__":
    main()
