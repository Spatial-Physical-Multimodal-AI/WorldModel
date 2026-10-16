"""Validated, staged LMDB writes for preprocessing and offline merging."""

from contextlib import ExitStack, contextmanager
import hashlib
import math
import os
from pathlib import Path
import shutil
import tempfile

import lmdb
import numpy as np

from wan_utils.stage2_data import validate_temporal_metadata


def write_record(env, record, *, delete_keys=()):
    while True:
        try:
            with env.begin(write=True) as txn:
                for key in delete_keys:
                    txn.delete(key)
                for key, value in record.items():
                    txn.put(key, value)
            return
        except lmdb.MapFullError:
            env.set_mapsize(max(env.info()["map_size"] * 2, 8 << 20))


def record_digest(row):
    digest = hashlib.sha256()
    for name, value in sorted(row.items()):
        digest.update(name.encode() + b"\0")
        digest.update(len(value).to_bytes(8, "big"))
        digest.update(value)
    return digest.hexdigest()


def open_rank_lmdb(output_dir, rank, map_size):
    path = Path(output_dir) / f".rank_{rank}"
    if path.is_symlink():
        raise ValueError(f"rank output must not be a symlink: {path}")
    path.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), map_size=map_size, subdir=True)
    with env.begin(write=True) as txn:
        txn.drop(env.open_db(), delete=False)
    return env


@contextmanager
def staged_output(destination, overwrite):
    destination = Path(destination)
    if destination.is_symlink():
        raise ValueError(f"output must not be a symlink: {destination}")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output exists: {destination}; pass --overwrite to replace it")
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"output is not a directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.build-",
                                  dir=destination.parent))
    backup = staging.with_name(staging.name + ".previous")
    try:
        yield staging
        had_output = destination.exists()
        if had_output:
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
        except OSError:
            if had_output:
                os.replace(backup, destination)
            raise
        if had_output:
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _shape(value, label):
    if value is None:
        raise ValueError(f"missing metadata: {label}")
    try:
        shape = tuple(int(part) for part in value.decode().split())
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"invalid shape: {label}") from exc
    if not shape or any(dim <= 0 for dim in shape):
        raise ValueError(f"invalid shape for {label}: {shape}")
    return shape


def _metadata(env, rank_shards):
    with env.begin() as txn:
        if rank_shards:
            raw_count = txn.get(b"__count__")
            if raw_count is None:
                raise ValueError(f"incomplete rank shard: {env.path()} (missing __count__)")
            count = int(raw_count.decode())
            if count == 0:
                return 0, {}
            shapes = {
                name: _shape(txn.get(key), f"{env.path()}/{key.decode()}")
                for name, key in (
                    ("latents", b"__lat_shape__"),
                    ("intrinsics", b"__intr_shape__"),
                    ("poses", b"__poses_shape__"),
                )
            }
            shapes["prompts"] = ()
            if txn.get(b"__lengths_shape__") is not None:
                shapes["lengths"] = _shape(txn.get(b"__lengths_shape__"), "lengths")
            if txn.get(b"__temporal_schema__") is not None:
                shapes["temporal"] = ()
        else:
            shapes = {}
            count = None
            for key in txn.cursor().iternext(keys=True, values=False):
                if not key.endswith(b"_shape"):
                    continue
                value = txn.get(key)
                name = key[:-6].decode()
                dimensions = tuple(int(part) for part in value.decode().split())
                if (not dimensions or dimensions[0] < 0
                        or any(dim <= 0 for dim in dimensions[1:])):
                    raise ValueError(f"invalid shape for {name} in {env.path()}")
                if count is not None and dimensions[0] != count:
                    raise ValueError(f"inconsistent sample counts in {env.path()}")
                count = dimensions[0]
                shapes[name] = dimensions[1:]
            if count is None:
                raise ValueError(f"no shape metadata in {env.path()}")
    if count < 0:
        raise ValueError(f"negative sample count in {env.path()}")
    expected_names = {"latents", "prompts", "intrinsics", "poses"}
    variable = "lengths" in shapes
    if variable:
        expected_names.add("lengths")
        if "temporal" in shapes:
            expected_names.add("temporal")
            if shapes["temporal"] != ():
                raise ValueError("temporal metadata must be a JSON string")
    if set(shapes) != expected_names:
        raise ValueError(f"unexpected camera LMDB fields in {env.path()}: {sorted(shapes)}")
    if (shapes["prompts"] != () or shapes["intrinsics"] != (4,)
            or len(shapes["latents"]) != (3 if variable else 4)
            or (variable and (shapes["lengths"] != (1,) or shapes["poses"] != (7,)))
            or (not variable and shapes["poses"] != (shapes["latents"][0], 7))):
        raise ValueError(f"incompatible camera LMDB shapes in {env.path()}: {shapes}")
    if shapes["latents"][0 if variable else 1] != 16:
        raise ValueError(f"expected 16 latent channels in {env.path()}")
    return count, shapes


def _validate_row(row, shapes, label):
    if "lengths" in shapes:
        if len(row["lengths"]) != 4:
            raise ValueError(f"{label}: lengths must contain one int32")
        length = int(np.frombuffer(row["lengths"], dtype=np.int32)[0])
        if length < 28:
            raise ValueError(f"{label}: trajectory length {length} < 28 required for Stage 2")
        latent_shape = (length, *shapes["latents"])
        pose_shape = (length, *shapes["poses"])
        if "temporal" in shapes:
            validate_temporal_metadata(row["temporal"], length)
    else:
        latent_shape, pose_shape = shapes["latents"], shapes["poses"]
    for name, shape, dtype in (
        ("latents", latent_shape, np.float16),
        ("intrinsics", shapes["intrinsics"], np.float32),
        ("poses", pose_shape, np.float32),
    ):
        expected = math.prod(shape) * np.dtype(dtype).itemsize
        if len(row[name]) != expected:
            raise ValueError(f"{label}: {name} has {len(row[name])} bytes, expected {expected}")
        if not np.isfinite(np.frombuffer(row[name], dtype=dtype)).all():
            raise ValueError(f"{label}: non-finite {name}")
    intrinsics = np.frombuffer(row["intrinsics"], np.float32)
    poses = np.frombuffer(row["poses"], np.float32).reshape(pose_shape)
    if np.any(intrinsics[:2] <= 0):
        raise ValueError(f"{label}: focal lengths must be positive")
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=1e-3):
        raise ValueError(f"{label}: invalid camera quaternions")
    row["prompts"].decode("utf-8")


def merge_lmdbs(sources, destination, *, overwrite=False, rank_shards=False, validate_output=None,
               extra_metadata=None, row_digests=None):
    sources = [Path(path).resolve() for path in sources]
    destination_path = Path(destination).resolve()
    if not sources:
        raise ValueError("no source LMDBs specified")
    if len(set(sources)) != len(sources):
        raise ValueError("duplicate source LMDBs")
    for source in sources:
        if (source == destination_path or source in destination_path.parents
                or destination_path in source.parents):
            raise ValueError(f"source and destination overlap: {source}, {destination}")
        if not (source / "data.mdb").is_file():
            raise FileNotFoundError(f"missing source LMDB: {source}")

    with ExitStack() as stack:
        envs = [
            stack.enter_context(lmdb.open(str(source), readonly=True, lock=False,
                                         readahead=False, meminit=False))
            for source in sources
        ]
        headers = [_metadata(env, rank_shards) for env in envs]
        active_shapes = [shapes for count, shapes in headers if count > 0]
        if not active_shapes:
            raise RuntimeError("No valid samples to merge; previous output was not changed")
        shapes = active_shapes[0]
        if any(header != shapes for header in active_shapes[1:]):
            raise ValueError("shape mismatch across source LMDBs")
        total = sum(count for count, _ in headers)
        map_size = max(8 << 20, sum((source / "data.mdb").stat().st_size for source in sources) * 2)
        with staged_output(destination, overwrite) as staging:
            with lmdb.open(str(staging), map_size=map_size, subdir=True) as out:
                output_index = 0
                for source_index, (env, (count, _)) in enumerate(zip(envs, headers)):
                    with env.begin() as txn:
                        for index in range(count):
                            row = {}
                            for name in shapes:
                                key = f"{name}_{index}_data".encode()
                                value = txn.get(key)
                                if value is None:
                                    raise ValueError(f"{env.path()}: missing {key.decode()}")
                                row[name] = value
                            _validate_row(row, shapes, f"{env.path()}/sample {index}")
                            if (row_digests is not None
                                    and record_digest(row) != row_digests[source_index][index]):
                                raise ValueError(f"{env.path()}/sample {index}: checkpoint checksum mismatch")
                            write_record(out, {
                                f"{name}_{output_index}_data".encode(): value
                                for name, value in row.items()
                            })
                            output_index += 1
                metadata = {
                    f"{name}_shape".encode(): " ".join(map(str, (total, *shape))).encode()
                    for name, shape in shapes.items()
                }
                if extra_metadata:
                    metadata.update(extra_metadata)
                write_record(out, metadata)
                out.sync()
            if validate_output is not None:
                validate_output(staging)
    print(f"Done! {total} samples -> {destination}")
    return total


def merge_rank_lmdbs(output_dir, world_size):
    from preprocessing_resume import completed_shard_metadata

    sources = [Path(output_dir) / f".rank_{rank}" for rank in range(world_size)]
    if any(path.is_symlink() for path in sources):
        raise ValueError("rank shard directories must not be symlinks")
    metadata, digests = completed_shard_metadata(sources)
    total = merge_lmdbs(sources, Path(output_dir) / "data", overwrite=True, rank_shards=True,
                       extra_metadata=metadata, row_digests=digests)
    # Retain every shard until the complete merged database has been published.
    for source in sources:
        shutil.rmtree(source)
    return total


def finish_build(output_dir, world_size, rank, *, published=False):
    from preprocessing_resume import cleanup_published_shards

    if world_size == 1:
        if published:
            cleanup_published_shards(output_dir, world_size)
            print(f"Reusing verified completed dataset: {output_dir}/data", flush=True)
            return
        return merge_rank_lmdbs(output_dir, world_size)
    import torch.distributed as dist

    published_ranks = [None] * world_size
    dist.all_gather_object(published_ranks, published)
    result = [None]
    error = None
    if rank == 0:
        try:
            if all(published_ranks):
                cleanup_published_shards(output_dir, world_size)
                print(f"Reusing verified completed dataset: {output_dir}/data", flush=True)
            elif any(published_ranks):
                raise ValueError("ranks disagree about the completed dataset; refusing a partial rebuild")
            else:
                merge_rank_lmdbs(output_dir, world_size)
        except (OSError, ValueError, RuntimeError, lmdb.Error) as exc:
            error = exc
            result[0] = f"LMDB merge failed: {exc}"
    try:
        dist.broadcast_object_list(result, src=0)
    finally:
        dist.destroy_process_group()
    if result[0] is not None:
        raise RuntimeError(result[0]) from error
