"""Transactional, input-bound checkpoints for the camera LMDB builders."""

from argparse import BooleanOptionalAction
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess

import lmdb
import numpy as np
import scipy
import torch
from tqdm import tqdm

from lmdb_utils import _metadata, _validate_row, record_digest, write_record
from preprocessing_utils import cv2, decord

MANIFEST_KEY = b"__resume_manifest__"
STATE_KEY = b"__resume_state__"
PUBLISHED_KEY = b"__resume_complete__"


def _json(value):
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, bytes):
            return {"bytes": item.hex()}
        raise TypeError(f"unsupported checkpoint value: {type(item).__name__}")

    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=convert).encode()


def add_resume_arguments(parser):
    parser.add_argument("--resume", action=BooleanOptionalAction, default=True,
                        help="automatically resume or start (default); --no-resume discards rank "
                             "checkpoints and rebuilds, replacing published data only after success")


def validate_resume_args(parser, args):
    source, output = Path(args.data_dir).resolve(), Path(args.output_dir).resolve()
    if source == output or source in output.parents or output in source.parents:
        parser.error("output_dir must not overlap the raw data directory")
    if int(os.environ.get("WORLD_SIZE", 1)) % args.procs_per_gpu:
        parser.error("WORLD_SIZE must be divisible by procs_per_gpu")


def configure_reproducibility():
    workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if workspace not in (":4096:8", ":16:8"):
        raise ValueError("deterministic preprocessing requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def seed_job(seed, rank, index):
    value = int.from_bytes(hashlib.sha256(f"{seed}:{rank}:{index}".encode()).digest()[:8], "big")
    random.seed(value)
    np.random.seed(value % (2 ** 32))
    torch.manual_seed(value % (2 ** 63))


def image_input_paths(scene_dir, frames):
    scene = Path(scene_dir)
    images = next((scene / name for name in ("images_8", "images")
                   if (scene / name).is_dir()), scene / "images_8")
    return [scene / "transforms.json", *(images / Path(frame["file_path"]).name for frame in frames)]


def _file_digest(path, *, required=False):
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            before = os.fstat(handle.fileno())
            while chunk := handle.read(4 << 20):
                digest.update(chunk)
            after = os.fstat(handle.fileno())
    except FileNotFoundError:
        if required:
            raise
        return "missing"
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError(f"input changed while hashing: {path}")
    return digest.hexdigest()


def build_manifest(args, stage, dataset, jobs, source_paths, world_size, rank, device):
    settings = {key: value for key, value in vars(args).items()
                if key not in ("output_dir", "resume")}
    for name in ("data_dir", "csv_path", "vae_path", "training_config"):
        if settings.get(name):
            settings[name] = str(Path(settings[name]).resolve())
    required = {Path(args.vae_path).resolve()}
    for name in ("csv_path", "training_config"):
        if getattr(args, name, None):
            required.add(Path(getattr(args, name)).resolve())
    paths = sorted({Path(path).resolve() for path in source_paths} | required)
    digest = hashlib.sha256()
    for path in tqdm(paths, desc="Verify input SHA256", disable=rank != 0, dynamic_ncols=True):
        digest.update(_json([str(path), _file_digest(path, required=path in required)]))
    here = Path(__file__).resolve().parent
    code = [
        Path(__file__), here / "lmdb_utils.py", here / "preprocessing_utils.py",
        here / ("build_long_lmdb.py" if stage == 2 else f"build_{dataset}_lmdb.py"),
        here.parent.parent / "wan/modules/vae.py",
        here.parent.parent / "wan_utils/stage2_data.py",
    ]
    runtime = {
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "scipy": scipy.__version__, "lmdb": lmdb.__version__,
        "opencv": None if cv2 is None else cv2.__version__,
        "decord": None if decord is None else decord.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "threads": torch.get_num_threads(), "device_type": device.type,
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "torch_build": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "opencv_build": None if cv2 is None else hashlib.sha256(
            cv2.getBuildInformation().encode()).hexdigest(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        runtime["gpu"] = [properties.name, properties.major, properties.minor]
        driver = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=30)
        runtime["driver"] = sorted(set(driver.stdout.splitlines()))
        if not runtime["driver"]:
            raise RuntimeError("cannot identify the CUDA driver for a strict resume contract")
    shape = [16, args.target_h // 8, args.target_w // 8]
    shapes = {"latents": shape, "poses": [7], "intrinsics": [4], "prompts": []}
    if stage == 2:
        shapes.update(lengths=[1], temporal=[])
    else:
        frames = (args.frames_per_clip - 1) // 4 + 1
        shapes.update(latents=[frames, *shape], poses=[frames, 7])
    return {
        "version": 1, "stage": stage, "dataset": dataset, "settings": settings,
        "world_size": world_size, "rank": rank, "jobs": len(jobs),
        "jobs_sha256": hashlib.sha256(_json(jobs)).hexdigest(),
        "inputs_sha256": digest.hexdigest(), "input_files": len(paths),
        "code": {path.name: _file_digest(path, required=True) for path in code},
        "runtime": runtime, "shapes": shapes,
    }


def _step_key(index):
    return f"__resume_step_{index}__".encode()


def _row(txn, index, shapes):
    row = {name: txn.get(f"{name}_{index}_data".encode()) for name in shapes}
    if any(value is None for value in row.values()):
        raise ValueError(f"checkpoint row {index} has missing fields")
    _validate_row(row, {name: tuple(shape) for name, shape in shapes.items()}, f"checkpoint row {index}")
    return row


def _validate_state(manifest, state, steps):
    if (not isinstance(manifest, dict) or type(manifest.get("jobs")) is not int
            or manifest["jobs"] < 0 or not isinstance(state, dict)
            or set(state) != {"next_job", "count", "errors", "complete"}
            or not isinstance(steps, list)):
        raise ValueError("invalid checkpoint manifest, state or ledger")
    for key in ("next_job", "count", "errors"):
        if type(state.get(key)) is not int or state[key] < 0:
            raise ValueError(f"invalid resume counter: {key}")
    if (type(state.get("complete")) is not bool
            or state["next_job"] > manifest["jobs"]
            or state["count"] + state["errors"] != state["next_job"]
            or len(steps) != state["next_job"]
            or (state["complete"] and state["next_job"] != manifest["jobs"])):
        raise ValueError("inconsistent resume progress")
    rows = 0
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("invalid checkpoint step")
        if "error" in step:
            if set(step) != {"error"} or not isinstance(step["error"], str):
                raise ValueError("invalid skipped-job checkpoint")
        else:
            if (set(step) != {"row", "sha256"} or type(step["row"]) is not int
                    or step["row"] != rows or not isinstance(step["sha256"], str)
                    or len(step["sha256"]) != 64
                    or any(char not in "0123456789abcdef" for char in step["sha256"])):
                raise ValueError("invalid checkpoint row order or digest")
            rows += 1
    if rows != state["count"]:
        raise ValueError("checkpoint sample count does not match its job ledger")


def _completion_metadata(shapes, count):
    metadata = {b"__count__": str(count).encode()}
    if count:
        for name, key in (("latents", b"__lat_shape__"), ("intrinsics", b"__intr_shape__"),
                          ("poses", b"__poses_shape__"), ("lengths", b"__lengths_shape__")):
            if name in shapes:
                metadata[key] = " ".join(map(str, shapes[name])).encode()
        if "temporal" in shapes:
            metadata[b"__temporal_schema__"] = b"1"
    return metadata


def _snapshot(txn):
    raw_manifest, raw_state = txn.get(MANIFEST_KEY), txn.get(STATE_KEY)
    if raw_manifest is None or raw_state is None:
        raise ValueError("checkpoint is missing its resume manifest/state")
    manifest, state = json.loads(raw_manifest), json.loads(raw_state)
    if (not isinstance(manifest, dict) or not isinstance(state, dict)
            or type(state.get("next_job")) is not int
            or not 0 <= state["next_job"] <= txn.stat()["entries"]):
        raise ValueError("invalid checkpoint manifest or progress counter")
    steps = []
    for index in range(state.get("next_job", 0)):
        raw = txn.get(_step_key(index))
        if raw is None:
            raise ValueError(f"checkpoint is missing job {index}")
        steps.append(json.loads(raw))
    _validate_state(manifest, state, steps)
    expected = {MANIFEST_KEY, STATE_KEY}
    expected.update(_step_key(index) for index in range(state["next_job"]))
    expected.update(f"{name}_{index}_data".encode()
                    for index in range(state["count"])
                    for name in manifest["shapes"])
    if state["complete"]:
        metadata = _completion_metadata(manifest["shapes"], state["count"])
        expected.update(metadata)
        if any(txn.get(key) != value for key, value in metadata.items()):
            raise ValueError("completion metadata does not match checkpoint")
    if set(txn.cursor().iternext(keys=True, values=False)) != expected:
        raise ValueError("unexpected/missing checkpoint keys; refusing partial or stale records")
    return {"manifest": manifest, "state": state, "steps": steps}


def _validate_rank_snapshots(snapshots):
    if not isinstance(snapshots, list) or not snapshots:
        raise ValueError("invalid published rank checkpoints")
    for rank, snapshot in enumerate(snapshots):
        if not isinstance(snapshot, dict) or set(snapshot) != {"manifest", "state", "steps"}:
            raise ValueError("invalid rank checkpoint snapshot")
        manifest, state = snapshot["manifest"], snapshot["state"]
        _validate_state(manifest, state, snapshot["steps"])
        if (not state["complete"] or type(manifest.get("rank")) is not int
                or manifest["rank"] != rank or type(manifest.get("world_size")) is not int
                or manifest["world_size"] != len(snapshots)):
            raise ValueError("incomplete checkpoint or mismatched rank layout")
    common_keys = ("version", "stage", "dataset", "settings", "code", "runtime", "shapes", "world_size")
    common = {key: snapshots[0]["manifest"].get(key) for key in common_keys}
    if any({key: snapshot["manifest"].get(key) for key in common_keys} != common
           for snapshot in snapshots[1:]):
        raise ValueError("rank resume contracts disagree about settings, code or runtime")


@contextmanager
def rank_lock(output_dir, rank):
    path = Path(output_dir) / f".resume-rank-{rank}.lock"
    if path.is_symlink():
        raise ValueError("resume lock must not be a symlink")
    with path.open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another builder is using rank {rank} in {output_dir}") from exc
        yield


class ResumeWriter:
    def __init__(self, output_dir, rank, map_size, manifest, *, resume=True):
        self.root = Path(output_dir)
        self.path = self.root / f".rank_{rank}"
        self.rank = rank
        self.map_size = map_size
        self.manifest = manifest
        self.resume = resume
        self.env = None
        self.lock = None
        self.published = False
        self.state = {"next_job": 0, "count": 0, "errors": 0, "complete": False}

    @property
    def next_job(self):
        return self.state["next_job"]

    @property
    def count(self):
        return self.state["count"]

    @property
    def errors(self):
        return self.state["errors"]

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / f".resume-rank-{self.rank}.lock"
        if (self.root.is_symlink() or self.path.is_symlink() or lock_path.is_symlink()
                or (self.root / "data").is_symlink()):
            raise ValueError("resume paths must not be symlinks")
        self.lock = ExitStack()
        try:
            self.lock.enter_context(rank_lock(self.root, self.rank))
            if not self.resume:
                self._reset_checkpoints()
            if self.resume and self._published_checkpoint():
                print(f"Rank {self.rank}: verified published output ({self.count} rows); no encoding needed",
                      flush=True)
                return self
            self.path.mkdir(parents=True, exist_ok=True)
            size = (self.path / "data.mdb").stat().st_size if (self.path / "data.mdb").exists() else 0
            self.env = lmdb.open(str(self.path), map_size=max(self.map_size, size * 2, 8 << 20),
                                 sync=True, metasync=True)
            with self.env.begin() as txn:
                exists = txn.stat()["entries"] > 0
                saved_manifest = txn.get(MANIFEST_KEY)
            if saved_manifest is not None:
                if json.loads(saved_manifest) != self.manifest:
                    raise ValueError("resume contract mismatch: inputs, jobs, settings, code or runtime changed; "
                                     "checkpoint was not modified. Use --no-resume to rebuild.")
                self._validate_checkpoint()
            elif exists:
                raise ValueError("checkpoint has no resume contract; use --no-resume to rebuild")
            else:
                write_record(self.env, {MANIFEST_KEY: _json(self.manifest), STATE_KEY: _json(self.state)})
            print(f"Rank {self.rank}: checkpoint {self.next_job}/{self.manifest['jobs']} jobs, "
                  f"{self.count} rows, {self.errors} skipped", flush=True)
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def _reset_checkpoints(self):
        paths = [self.path]
        if self.rank == 0:
            for path in sorted(self.root.glob(".rank_*")):
                suffix = path.name.removeprefix(".rank_")
                if suffix.isdecimal() and int(suffix) >= self.manifest["world_size"]:
                    self.lock.enter_context(rank_lock(self.root, int(suffix)))
                    paths.append(path)
        files = []
        for path in paths:
            if path.is_symlink():
                raise ValueError(f"rank checkpoint must not be a symlink: {path}")
            if not path.exists():
                continue
            entries = list(path.iterdir())
            if any(entry.name not in ("data.mdb", "lock.mdb") or entry.is_symlink()
                   or not entry.is_file() for entry in entries):
                raise ValueError(f"unexpected files in rank checkpoint; refusing to clear {path}")
            files.append((path, entries))
        for path, entries in files:
            for entry in entries:
                entry.unlink()
            path.rmdir()
        print(f"Rank {self.rank}: explicit rebuild; old rank checkpoints cleared", flush=True)

    def _published_checkpoint(self):
        path = self.root / "data"
        if not (path / "data.mdb").is_file():
            return False
        with lmdb.open(str(path), readonly=True, lock=False, readahead=False) as env:
            with env.begin() as txn:
                raw = txn.get(PUBLISHED_KEY)
                if raw is None:
                    if (self.path / "data.mdb").is_file():
                        return False
                    raise ValueError("published dataset has no resume contract; use --no-resume to rebuild")
                published = json.loads(raw)
                if not isinstance(published, dict) or published.get("version") != 1:
                    raise ValueError("invalid published checkpoint version")
                ranks = published.get("ranks", [])
                _validate_rank_snapshots(ranks)
                snapshot = ranks[self.rank] if self.rank < len(ranks) else None
                if snapshot is None or snapshot.get("manifest") != self.manifest:
                    if (self.path / "data.mdb").exists():
                        return False
                    raise ValueError("published resume contract mismatch; use --no-resume to rebuild")
                if len(ranks) != self.manifest["world_size"]:
                    raise ValueError("published rank count mismatch")
                state, steps = snapshot["state"], snapshot["steps"]
                count, shapes = _metadata(env, False)
                if count != sum(item["state"]["count"] for item in ranks):
                    raise ValueError("published sample count mismatch")
                if {name: list(shape) for name, shape in shapes.items()} != self.manifest["shapes"]:
                    raise ValueError("published shapes do not match the resume contract")
                expected = {PUBLISHED_KEY, *(f"{name}_shape".encode() for name in shapes)}
                expected.update(f"{name}_{index}_data".encode()
                                for index in range(count) for name in shapes)
                if set(txn.cursor().iternext(keys=True, values=False)) != expected:
                    raise ValueError("unexpected/missing published checkpoint keys")
                offset = sum(item["state"]["count"] for item in ranks[:self.rank])
                for step in tqdm(steps, desc="Verify published jobs", disable=self.rank != 0,
                                 dynamic_ncols=True):
                    if "row" in step:
                        row = _row(txn, offset + step["row"], self.manifest["shapes"])
                        if record_digest(row) != step["sha256"]:
                            raise ValueError("published row checksum mismatch")
                self.state = state
                self.published = True
        return True

    def _validate_checkpoint(self):
        with self.env.begin() as txn:
            snapshot = _snapshot(txn)
            state, steps = snapshot["state"], snapshot["steps"]
            for step in tqdm(steps, desc="Verify saved jobs", disable=self.rank != 0,
                             dynamic_ncols=True):
                if "row" in step:
                    row = _row(txn, step["row"], self.manifest["shapes"])
                    if record_digest(row) != step["sha256"]:
                        raise ValueError(f"checkpoint checksum mismatch in row {step['row']}")
            self.state = state

    def commit(self, job_index, row):
        if job_index != self.next_job or self.published or self.state["complete"]:
            raise ValueError("attempt to commit a job out of checkpoint order")
        if set(row) != set(self.manifest["shapes"]):
            raise ValueError("record fields do not match the resume contract")
        _validate_row(row, {name: tuple(shape) for name, shape in self.manifest["shapes"].items()},
                      f"rank {self.rank}/job {job_index}")
        record = {f"{name}_{self.count}_data".encode(): value for name, value in row.items()}
        state = {**self.state, "next_job": job_index + 1, "count": self.count + 1}
        record.update({
            _step_key(job_index): _json({"row": self.count, "sha256": record_digest(row)}),
            STATE_KEY: _json(state),
        })
        write_record(self.env, record)
        self.state = state

    def skip(self, job_index, reason):
        if job_index != self.next_job or self.published or self.state["complete"]:
            raise ValueError("attempt to skip a job out of checkpoint order")
        state = {**self.state, "next_job": job_index + 1, "errors": self.errors + 1}
        write_record(self.env, {_step_key(job_index): _json({"error": str(reason)}),
                                STATE_KEY: _json(state)})
        self.state = state

    def finish(self):
        if self.published:
            return
        if self.next_job != self.manifest["jobs"]:
            raise ValueError("cannot finish before every planned job is accounted for")
        state = {**self.state, "complete": True}
        write_record(self.env, {**_completion_metadata(self.manifest["shapes"], self.count),
                                STATE_KEY: _json(state)})
        self.state = state
        self.env.sync()

    def close_database(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def __exit__(self, *_exc):
        self.close_database()
        if self.lock is not None:
            self.lock.close()
            self.lock = None


def completed_shard_metadata(sources):
    snapshots, hashes = [], []
    for rank, path in enumerate(sources):
        if not (path / "data.mdb").is_file():
            raise FileNotFoundError(f"missing source LMDB: {path}")
        with lmdb.open(str(path), readonly=True, lock=False, readahead=False) as env:
            with env.begin() as txn:
                if txn.get(MANIFEST_KEY) is None:
                    snapshots.append(None)
                    hashes.append(None)
                    continue
                snapshot = _snapshot(txn)
                if (not snapshot["state"]["complete"]
                        or snapshot["manifest"]["rank"] != rank
                        or snapshot["manifest"]["world_size"] != len(sources)):
                    raise ValueError("incomplete checkpoint or mismatched rank layout")
                count, shapes = _metadata(env, True)
                if count != snapshot["state"]["count"]:
                    raise ValueError("shard completion count mismatch")
                if count and {name: list(shape) for name, shape in shapes.items()} != snapshot["manifest"]["shapes"]:
                    raise ValueError("shard shapes do not match the resume contract")
                snapshots.append(snapshot)
                hashes.append([step["sha256"] for step in snapshot["steps"] if "row" in step])
    if all(snapshot is None for snapshot in snapshots):
        return {}, None
    if any(snapshot is None for snapshot in snapshots):
        raise ValueError("cannot mix legacy and resumable shards")
    _validate_rank_snapshots(snapshots)
    return {PUBLISHED_KEY: _json({"version": 1, "ranks": snapshots})}, hashes


def cleanup_published_shards(output_dir, world_size):
    root = Path(output_dir)
    with lmdb.open(str(root / "data"), readonly=True, lock=False) as env, env.begin() as txn:
        raw = txn.get(PUBLISHED_KEY)
        if raw is None:
            raise ValueError("cannot clean up shards without a published resume checkpoint")
        snapshots = json.loads(raw)["ranks"]
    _validate_rank_snapshots(snapshots)
    if len(snapshots) != world_size:
        raise ValueError("published rank count mismatch during cleanup")
    leftovers = []
    for rank, snapshot in enumerate(snapshots):
        path = root / f".rank_{rank}"
        if not path.exists():
            continue
        if path.is_symlink():
            raise ValueError("rank shard directories must not be symlinks")
        if not any(path.iterdir()):
            leftovers.append(path)
            continue
        with lmdb.open(str(path), readonly=True, lock=False) as env, env.begin() as txn:
            if txn.stat()["entries"]:
                saved = _snapshot(txn)
                if (saved["manifest"] != snapshot["manifest"]
                        or saved["steps"] != snapshot["steps"][:saved["state"]["next_job"]]):
                    raise ValueError(f"retained shard differs from published output; preserving {path}")
                hashes = [step["sha256"] for step in snapshot["steps"] if "row" in step]
                total = saved["state"]["count"]
                if total > len(hashes):
                    raise ValueError(f"retained shard has more rows than published output; preserving {path}")
                for index in range(total):
                    row = _row(txn, index, saved["manifest"]["shapes"])
                    if record_digest(row) != hashes[index]:
                        raise ValueError(f"retained shard checksum mismatch; preserving {path}")
        leftovers.append(path)
    for path in leftovers:
        shutil.rmtree(path)
