"""Atomic, same-layout training checkpoints with optimizer, RNG and data position."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import uuid

import numpy as np
from omegaconf import OmegaConf
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


VERSION = 2
MARKER = "training_state.json"


def configure_determinism():
    value = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if value not in (":4096:8", ":16:8"):
        raise ValueError("deterministic training requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def capture_rng(device):
    numpy = np.random.get_state()
    return {
        "python": random.getstate(), "numpy_name": numpy[0], "numpy_keys": numpy[1].tolist(),
        "numpy_position": numpy[2], "numpy_has_gauss": numpy[3], "numpy_gauss": numpy[4],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    python = state["python"]
    random.setstate((python[0], tuple(python[1]), python[2]))
    np.random.set_state((state["numpy_name"], np.asarray(state["numpy_keys"], dtype=np.uint32),
                         state["numpy_position"], state["numpy_has_gauss"], state["numpy_gauss"]))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        if state["cuda"] is None:
            raise ValueError("checkpoint is missing the rank's CUDA RNG state")
        torch.cuda.set_rng_state(state["cuda"], device)
    elif state["cuda"] is not None:
        raise ValueError("cannot restore a CUDA training checkpoint on CPU")


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        before = os.fstat(handle.fileno())
        while block := handle.read(8 << 20):
            digest.update(block)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"file changed while checksumming: {path}")
    return {"bytes": after.st_size, "sha256": digest.hexdigest()}


def _file_identity(path):
    path = Path(path).resolve()
    with path.open("rb") as handle:
        stat = os.fstat(handle.fileno())
        digest = hashlib.sha256(handle.read(65536))
        if stat.st_size > 65536:
            handle.seek(max(65536, stat.st_size - 65536))
            digest.update(handle.read(65536))
        after = os.fstat(handle.fileno())
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"input changed during resume identity check: {path}")
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "boundary_sha256": digest.hexdigest()}


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _save_file(path, state):
    with path.open("xb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    return file_digest(path)


def _layout(model, optimizer):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return [[{"name": names[id(parameter)], "shape": list(parameter.shape),
              "dtype": str(parameter.dtype)} for parameter in group["params"]]
            for group in optimizer.param_groups]


def build_contract(config, dataset, device):
    settings = OmegaConf.to_container(config, resolve=True)
    for key in ("logdir", "wandb_save_dir", "resume_from", "resume_code_migration", "max_steps", "log_iters",
                "no_save", "no_visualize", "disable_wandb", "config_name"):
        settings.pop(key, None)
    settings = {key: value for key, value in settings.items() if not key.startswith("wandb_")}
    root = Path(__file__).resolve().parents[2]
    files = []
    environments = dataset.envs if dataset._sharded else [dataset.env]
    for env in environments:
        path = Path(env.path()).resolve() / "data.mdb"
        files.append({**_file_identity(path), "last_txnid": env.info()["last_txnid"]})
    code_paths = [root / "Wan21/wan_train.py"]
    for relative in ("Wan21/wan_utils", "Wan21/wan_trainer", "Wan21/model",
                     "Wan21/algorithms", "Wan21/wan/modules", "shared/sp"):
        code_paths.extend(sorted((root / relative).rglob("*.py")))
    code = {str(path.relative_to(root)): file_digest(path)["sha256"] for path in code_paths}
    weights = []
    for path in [Path(config.generator_ckpt).resolve(),
                 *sorted((root / "checkpoints/pretrained/Wan2.1-T2V-1.3B").rglob("*"))]:
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(path.anchor).parts):
            weights.append(_file_identity(path))
    packages = {}
    for name in ("torch", "numpy", "scipy", "diffusers", "lmdb", "triton", "flash_attn",
                 "transformers", "tokenizers", "safetensors", "ftfy", "regex", "omegaconf", "einops"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    runtime = {
        "python": platform.python_version(), "packages": packages, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "tf32": torch.backends.cuda.matmul.allow_tf32, "device_type": device.type,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "torch_build": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "environment": {key: os.environ.get(key) for key in (
            "CUBLAS_WORKSPACE_CONFIG", "NCCL_ALGO", "NCCL_PROTO", "NCCL_CROSS_NIC")},
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        runtime["gpu"] = [properties.name, properties.major, properties.minor, properties.total_memory]
        runtime["nccl"] = list(torch.cuda.nccl.version())
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=30)
        runtime["drivers"] = sorted(set(driver.stdout.splitlines()))
        if not runtime["drivers"]:
            raise RuntimeError("cannot identify GPU driver for the training resume contract")
    return {"version": VERSION, "settings": settings, "data": files, "code": code,
            "weights": weights, "runtime": runtime,
            "lengths_sha256": hashlib.sha256(dataset.sequence_lengths.tobytes()).hexdigest(),
            "temporal_sha256": hashlib.sha256(_json(dataset.temporal_metadata)).hexdigest()}


def read_marker(folder):
    folder = Path(folder)
    with (folder / MARKER).open() as handle:
        marker = json.load(handle)
    if (not isinstance(marker, dict) or marker.get("version") != VERSION or marker.get("complete") is not True
            or type(marker.get("step")) is not int or marker["step"] < 1
            or type(marker.get("world_size")) is not int or marker["world_size"] < 1
            or type(marker.get("saved_at_ns")) is not int
            or not isinstance(marker.get("contract"), dict)):
        raise ValueError(f"invalid training checkpoint completion record: {folder}")
    required = {"model.pt", *(f"rank_{rank:05d}.pt" for rank in range(marker["world_size"]))}
    if not isinstance(marker.get("files"), dict) or set(marker["files"]) != required:
        raise ValueError(f"incomplete checkpoint file inventory: {folder}")
    for name, info in marker["files"].items():
        path = folder / name
        if (not isinstance(info, dict) or path.is_symlink() or not path.is_file()
                or path.stat().st_size != info.get("bytes")
                or not isinstance(info.get("sha256"), str) or len(info["sha256"]) != 64):
            raise ValueError(f"missing, truncated or invalid checkpoint file: {path}")
    return marker


def latest_checkpoint(root):
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = []
    for path in root.glob("checkpoint*/" + MARKER):
        try:
            marker = read_marker(path.parent)
        except (OSError, ValueError, TypeError) as exc:
            print(f"[Resume] Ignoring invalid checkpoint {path.parent}: {exc}", file=sys.stderr, flush=True)
            continue
        candidates.append((marker["step"], marker["saved_at_ns"], str(path.parent.resolve())))
    return Path(max(candidates)[2]) if candidates else None


def resolve_checkpoint(specification):
    if specification is None or specification in ("", "none"):
        return None
    if not isinstance(specification, str) or not specification.strip() or specification == "auto":
        raise ValueError("resume_from requires an explicit experiment/checkpoint path; use none for a fresh run")
    path = Path(specification).resolve()
    if path.name == "model.pt":
        path = path.parent
    if (path / MARKER).is_file():
        read_marker(path)
        return path
    if path.is_dir():
        latest = latest_checkpoint(path)
        if latest is not None:
            return latest
    raise ValueError(f"no complete training checkpoint at {specification}; weights alone cannot resume AdamW")


def optional_checkpoint(specification):
    try:
        return resolve_checkpoint(specification)
    except (OSError, ValueError, TypeError) as exc:
        print(f"[Resume] WARNING: {exc}; starting a NEW run in a new output directory.",
              file=sys.stderr, flush=True)
        return None


def validate_resume_code_migration(saved, current, checkpoint, migration_path):
    """Accept an explicitly audited code-only change; never relax data/runtime/state checks."""
    if not migration_path:
        raise ValueError("resume contract mismatch: keep data, code, config, runtime and rank layout unchanged")
    with Path(migration_path).open() as handle:
        migration = json.load(handle)
    checkpoint = Path(checkpoint).resolve()
    if (not isinstance(migration, dict) or migration.get("version") != 1
            or migration.get("checkpoint") != str(checkpoint)
            or migration.get("checkpoint_marker_sha256") != file_digest(checkpoint / MARKER)["sha256"]
            or not isinstance(migration.get("reason"), str) or not migration["reason"].strip()):
        raise ValueError("invalid or wrong-checkpoint code migration record")
    if ({key: value for key, value in saved.items() if key != "code"}
            != {key: value for key, value in current.items() if key != "code"}):
        raise ValueError("code migration cannot change training config, data, weights, runtime or rank layout")
    changes = migration.get("code_changes")
    if not isinstance(changes, dict) or not changes:
        raise ValueError("code migration must enumerate exact before/after source hashes")
    expected = dict(saved["code"])
    for name, hashes in changes.items():
        if (not isinstance(hashes, dict) or set(hashes) != {"before", "after"}
                or name not in expected or expected[name] != hashes["before"]
                or not isinstance(hashes["after"], str) or len(hashes["after"]) != 64
                or any(char not in "0123456789abcdef" for char in hashes["after"])
                or hashes["before"] == hashes["after"]):
            raise ValueError(f"invalid source migration entry: {name}")
        expected[name] = hashes["after"]
    if expected != current["code"]:
        raise ValueError("current source changes do not exactly match the authorized migration")
    return migration["reason"]


class TrainingCheckpoints:
    def __init__(self, output, device, contract, control_group=None):
        self.output = Path(output).resolve()
        self.device = device
        self.contract = contract
        self.group = control_group
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.lock = None
        self.resume_path = None
        self.marker = None
        self._lock_output()

    def _lock_output(self):
        error = None
        if self.rank == 0:
            try:
                self.output.mkdir(parents=True, exist_ok=True)
                self.lock = (self.output / ".training.lock").open("a")
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                self.close()
                error = f"cannot lock training output {self.output}: {exc}"
        self._check_errors(error)

    def close(self):
        if self.lock is not None:
            self.lock.close()
            self.lock = None

    def _gather(self, value):
        if self.world_size == 1:
            return [value]
        values = [None] * self.world_size
        dist.all_gather_object(values, value, group=self.group)
        return values

    def _broadcast(self, value):
        values = [value]
        if self.world_size > 1:
            dist.broadcast_object_list(values, src=0, group=self.group)
        return values[0]

    def _check_errors(self, error):
        errors = self._gather(error)
        if any(error is not None for error in errors):
            raise RuntimeError("training checkpoint failed: " + "; ".join(
                f"rank {rank}: {error}" for rank, error in enumerate(errors) if error is not None))

    def select(self, specification="none", code_migration=None):
        selection, error = None, None
        if self.rank == 0:
            try:
                path = resolve_checkpoint(specification)
                if path is not None:
                    selection = str(path)
            except (OSError, ValueError) as exc:
                error = str(exc)
        self._check_errors(error)
        selection = self._broadcast(selection)
        if selection is None:
            if self.rank == 0:
                print("[Resume] No complete training checkpoint selected; starting a new run.", flush=True)
            return None
        self.resume_path = Path(selection)
        error = None
        try:
            self.marker = read_marker(self.resume_path)
            if self.marker["world_size"] != self.world_size:
                raise ValueError("resume rank layout differs from the saved checkpoint")
            if self.marker["contract"] != self.contract:
                reason = validate_resume_code_migration(
                    self.marker["contract"], self.contract, self.resume_path, code_migration)
                if self.rank == 0:
                    print(f"[Resume] Explicit code-only migration: {reason}; "
                          "model/AdamW/EMA/RNG/data state preserved, numerical continuation may differ.",
                          flush=True)
            if self.rank == 0 and file_digest(self.resume_path / "model.pt") != self.marker["files"]["model.pt"]:
                raise ValueError("model.pt checksum mismatch")
        except (OSError, ValueError) as exc:
            error = str(exc)
        self._check_errors(error)
        if self.output != self.resume_path.parent:
            self.close()
            self.output = self.resume_path.parent
            self._lock_output()
        if self.rank == 0:
            print(f"[Resume] Complete checkpoint selected: {self.resume_path} (step={self.marker['step']})",
                  flush=True)
            print(f"[Resume] Future checkpoints remain in: {self.output}", flush=True)
        return self.resume_path / "model.pt"

    def restore(self, model, optimizer, sampler):
        from wan_utils.distributed import EMA_FSDP

        if self.resume_path is None:
            return 0, None, None
        error, state, ema = None, None, None
        try:
            name = f"rank_{self.rank:05d}.pt"
            path = self.resume_path / name
            if file_digest(path) != self.marker["files"][name]:
                raise ValueError(f"{name} checksum mismatch")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if (state["step"] != self.marker["step"] or state["rank"] != self.rank
                    or state["world_size"] != self.world_size or state["version"] != VERSION
                    or state["optimizer_layout"] != _layout(model, optimizer)):
                raise ValueError("checkpoint rank, step or local optimizer parameter layout mismatch")
            sampler.load_state_dict(state["data"], state["step"])
            optimizer.load_state_dict(state["optimizer"])
            if state["ema"] is not None:
                ema = EMA_FSDP(model, decay=state["ema"]["decay"])
                if set(ema.shadow) != set(state["ema"]["shadow"]):
                    raise ValueError("EMA parameter layout mismatch")
                for name, tensor in ema.shadow.items():
                    if tensor.shape != state["ema"]["shadow"][name].shape:
                        raise ValueError(f"EMA shard shape mismatch: {name}")
                ema.load_state_dict(state["ema"]["shadow"])
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            error = str(exc)
        self._check_errors(error)
        return state["step"], ema, state["rng"]

    def save(self, model, optimizer, sampler, step, config, ema=None):
        from wan_utils.distributed import fsdp_state_dict

        if step < 1 or sampler.next_batch != step * sampler.accumulation:
            raise ValueError("checkpoints must be saved at a complete optimizer-step boundary")
        rng = capture_rng(self.device)
        staging = self.output / self._broadcast(
            f".checkpoint-{step:06d}-{uuid.uuid4().hex}.incomplete" if self.rank == 0 else None)
        final = self.output / f"checkpoint_model_{step:06d}"
        try:
            error = None
            if self.rank == 0:
                try:
                    if final.exists():
                        raise FileExistsError(f"refusing to overwrite completed checkpoint: {final}")
                    staging.mkdir()
                except OSError as exc:
                    error = str(exc)
            self._check_errors(error)
            error, rank_info = None, None
            try:
                state = {
                    "version": VERSION, "rank": self.rank, "world_size": self.world_size,
                    "step": step, "optimizer_layout": _layout(model, optimizer),
                    "optimizer": _cpu(optimizer.state_dict()), "data": sampler.state_dict(),
                    "rng": rng, "ema": None if ema is None else {
                        "decay": ema.decay, "shadow": _cpu(ema.state_dict())},
                }
                rank_info = _save_file(staging / f"rank_{self.rank:05d}.pt", state)
                del state
            except (OSError, ValueError, RuntimeError) as exc:
                error = str(exc)
            self._check_errors(error)
            rank_files = self._gather(rank_info)
            weights = fsdp_state_dict(model) if isinstance(model, FSDP) else _cpu(model.state_dict())
            ema_weights = ema.full_state_dict(model) if ema is not None else None
            error = None
            if self.rank == 0:
                try:
                    state = {"generator": weights, "step": step,
                             "config": OmegaConf.to_container(config, resolve=True)}
                    if ema_weights is not None:
                        state["generator_ema"] = ema_weights
                    files = {f"rank_{rank:05d}.pt": info for rank, info in enumerate(rank_files)}
                    files["model.pt"] = _save_file(staging / "model.pt", state)
                    marker = {"version": VERSION, "complete": True, "step": step,
                              "world_size": self.world_size, "saved_at_ns": time.time_ns(),
                              "contract": self.contract, "files": files}
                    with (staging / MARKER).open("xb") as handle:
                        handle.write(_json(marker))
                        handle.flush()
                        os.fsync(handle.fileno())
                    _sync_directory(staging)
                    os.rename(staging, final)
                    _sync_directory(self.output)
                except (OSError, ValueError, RuntimeError) as exc:
                    error = str(exc)
            self._check_errors(error)
            if self.rank == 0:
                print(f"[Checkpoint] Complete model/AdamW/RNG/data state saved: {final}", flush=True)
            return final
        finally:
            restore_rng(rng, self.device)


def main():
    parser = argparse.ArgumentParser(description="Resolve only explicitly selected Stage 2 training checkpoints")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--resolve", help="explicit experiment directory, checkpoint directory or model.pt")
    options.add_argument("--optional", help="watchdog: warn and start fresh when the selected path has no valid checkpoint")
    args = parser.parse_args()
    selected = optional_checkpoint(args.optional) if args.optional is not None else resolve_checkpoint(args.resolve)
    print(selected or "none")


if __name__ == "__main__":
    main()
