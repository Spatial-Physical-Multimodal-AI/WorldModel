from contextlib import contextmanager
from datetime import timedelta
import json
import multiprocessing
import os
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import lmdb
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from omegaconf import OmegaConf

from lmdb_utils import (
    finish_build, merge_lmdbs, merge_rank_lmdbs, open_rank_lmdb, write_record,
)
import merge_dl3dv_ranks
import merge_v2_lmdb
from wan_utils.dataset import CameraMemoryLMDBDataset
from wan_utils.stage2_data import HorizonSampler, validate_lmdb


def distributed_merge_worker(rank, output_dir, rendezvous, result_queue):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=f"file://{rendezvous}",
                            timeout=timedelta(seconds=20))
    try:
        finish_build(output_dir, 2, rank)
        result_queue.put((rank, "ok"))
    except RuntimeError as exc:
        result_queue.put((rank, str(exc)))


class LmdbMergeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mai-lmdb-tests-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def source(self, name, lengths=(28,), rank=False, variable=True, timing_mode=None):
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        count = len(lengths)
        shapes = {
            "latents": (16, 1, 1) if variable else (20, 16, 1, 1),
            "intrinsics": (4,), "poses": (7,) if variable else (20, 7),
            "prompts": (),
        }
        if variable:
            shapes["lengths"] = (1,)
            if timing_mode is not None:
                shapes["temporal"] = ()
        with lmdb.open(str(directory), map_size=1 << 20) as env:
            record = {}
            if rank:
                record[b"__count__"] = str(count).encode()
                if count:
                    for name, key in (
                        ("latents", b"__lat_shape__"), ("intrinsics", b"__intr_shape__"),
                        ("poses", b"__poses_shape__"), ("lengths", b"__lengths_shape__"),
                    ):
                        if name in shapes:
                            record[key] = " ".join(map(str, shapes[name])).encode()
                    if timing_mode is not None:
                        record[b"__temporal_schema__"] = b"1"
            else:
                for name, shape in shapes.items():
                    record[f"{name}_shape".encode()] = " ".join(map(str, (count, *shape))).encode()
            for index, length in enumerate(lengths):
                if not variable:
                    length = 20
                poses = np.zeros((length, 7), np.float32)
                poses[:, -1] = 1
                record.update({
                    f"latents_{index}_data".encode(): np.zeros((length, 16, 1, 1), np.float16).tobytes(),
                    f"intrinsics_{index}_data".encode(): np.full(4, 0.5, np.float32).tobytes(),
                    f"poses_{index}_data".encode(): poses.tobytes(),
                    f"prompts_{index}_data".encode(): f"sample {index}".encode(),
                })
                if variable:
                    record[f"lengths_{index}_data".encode()] = np.array([length], np.int32).tobytes()
                    if timing_mode is not None:
                        frames = 4 * length - 3
                        timed = timing_mode == "fixed_fps"
                        record[f"temporal_{index}_data".encode()] = json.dumps({
                            "version": 1, "sampling": timing_mode,
                            "source_frames": frames * 2 if timed else frames,
                            "source_fps": 32 if timed else None,
                            "target_fps": 16, "video_frames": frames, "source_start_frame": 0,
                            "source_end_frame": (frames - 1) * (2 if timed else 1),
                        }).encode()
            write_record(env, record)
        return directory

    def contents(self, directory):
        with lmdb.open(str(directory), readonly=True, lock=False) as env:
            with env.begin() as txn:
                return dict(txn.cursor())

    def corrupt(self, directory, key, value):
        with lmdb.open(str(directory)) as env:
            with env.begin(write=True) as txn:
                if value is None:
                    txn.delete(key)
                else:
                    txn.put(key, value)

    def test_empty_rank_zero_and_valid_rank_one(self):
        self.source(".rank_0", lengths=(), rank=True)
        self.source(".rank_1", lengths=(28, 75), rank=True)
        self.assertEqual(merge_rank_lmdbs(self.root, 2), 2)
        merged = self.contents(self.root / "data")
        self.assertEqual(merged[b"latents_shape"], b"2 16 1 1")
        self.assertEqual(merged[b"lengths_shape"], b"2 1")
        self.assertEqual(np.frombuffer(merged[b"lengths_1_data"], np.int32)[0], 75)
        self.assertEqual(len(merged[b"poses_1_data"]), 75 * 7 * 4)
        self.assertFalse((self.root / ".rank_0").exists())
        self.assertFalse((self.root / ".rank_1").exists())

    def test_merge_enables_readahead_without_changing_output(self):
        original_open = lmdb.open

        def without_readahead(*args, **kwargs):
            if kwargs.get("readonly"):
                kwargs["readahead"] = False
            return original_open(*args, **kwargs)

        for rank_shards in (False, True):
            for variable in (False, True):
                with self.subTest(rank_shards=rank_shards, variable=variable):
                    name = f"{rank_shards}-{variable}"
                    source = self.source(
                        f"source-{name}", lengths=(32, 124), rank=rank_shards,
                        variable=variable, timing_mode="fixed_fps" if variable else None,
                    )
                    expected, actual = self.root / f"old-{name}", self.root / f"new-{name}"
                    with mock.patch("lmdb_utils.lmdb.open", side_effect=without_readahead):
                        merge_lmdbs([source], expected, rank_shards=rank_shards)
                    with mock.patch("lmdb_utils.lmdb.open", wraps=original_open) as opened:
                        merge_lmdbs([source], actual, rank_shards=rank_shards)
                    readers = [call for call in opened.call_args_list
                               if call.kwargs.get("readonly")]
                    self.assertEqual(len(readers), 1)
                    self.assertIs(readers[0].kwargs["readahead"], True)
                    self.assertEqual(self.contents(actual), self.contents(expected))
                    self.assertTrue(source.is_dir())

    def training_config(self):
        return OmegaConf.create({
            "video_fps": 16, "memory_frames": 20, "temporal_context_size": 8,
            "pred_latent_size": 4, "replay_chunks": 2,
            "horizon_frames": [32, 64, 128, 240],
            "image_or_video_shape": [1, 24, 16, 1, 1],
        })

    def test_stage2_readers_enable_readahead_without_changing_samples(self):
        timed = self.source("shards/a", lengths=(32, 240), timing_mode="fixed_fps")
        images = self.source("shards/b", lengths=(64, 128), timing_mode="ordered_images")
        values = np.linspace(-2, 2, 240 * 16, dtype=np.float16)
        self.corrupt(timed, b"latents_1_data", values.tobytes())
        single = self.root / "single"
        merge_lmdbs([timed, images], single)
        original_open = lmdb.open

        def without_readahead(*args, **kwargs):
            kwargs["readahead"] = False
            return original_open(*args, **kwargs)

        def read_dataset(path):
            dataset = CameraMemoryLMDBDataset(str(path), memory_strategy="recent")
            try:
                envs = dataset.envs if dataset._sharded else [dataset.env]
                return {
                    "readahead": [env.flags()["readahead"] for env in envs],
                    "lengths": dataset.sequence_lengths.tolist(),
                    "temporal": dataset.temporal_metadata,
                    "eligible": {h: rows.tolist() for h, rows in
                                 dataset.validate_curriculum(self.training_config()).items()},
                    "samples": [dataset._read_sample(index) for index in range(len(dataset))],
                }
            finally:
                dataset.close()

        for path, env_count in ((single, 1), (self.root / "shards", 2)):
            with self.subTest(path=path.name):
                with mock.patch("wan_utils.dataset.lmdb.open", side_effect=without_readahead):
                    expected = read_dataset(path)
                actual = read_dataset(path)
                self.assertEqual(expected["readahead"], [False] * env_count)
                self.assertEqual(actual["readahead"], [True] * env_count)
                for key in ("lengths", "temporal", "eligible"):
                    self.assertEqual(actual[key], expected[key])
                self.assertEqual(len(actual["samples"]), 4)
                for sample, reference in zip(actual["samples"], expected["samples"]):
                    for field, original in zip(sample, reference):
                        if isinstance(field, np.ndarray):
                            self.assertEqual(field.dtype, original.dtype)
                            self.assertEqual(field.shape, original.shape)
                            self.assertEqual(field.tobytes(), original.tobytes())
                        else:
                            self.assertEqual(field, original)

    def test_stage2_preflight_uses_readahead_with_and_without_full_record_checks(self):
        source = self.source("timed", lengths=(240,), timing_mode="fixed_fps")
        original_open = lmdb.open
        for check_records in (False, True):
            with self.subTest(check_records=check_records):
                with mock.patch("wan_utils.dataset.lmdb.open", wraps=original_open) as opened:
                    validate_lmdb(source, self.training_config(), check_records=check_records)
                self.assertEqual(len(opened.call_args_list), 1)
                self.assertIs(opened.call_args.kwargs["readahead"], True)
                self.assertIs(opened.call_args.kwargs["readonly"], True)

    def test_prevalidated_startup_reads_only_shapes_lengths_and_timing(self):
        first = self.source("shards/a", lengths=(32, 240), timing_mode="fixed_fps")
        second = self.source("shards/b", lengths=(64,), timing_mode="ordered_images")
        single = self.root / "single"
        merge_lmdbs([first, second], single)
        original_open = lmdb.open
        read_keys = []

        def index_only_open(*args, **kwargs):
            environment = original_open(*args, **kwargs)
            wrapper = mock.Mock(wraps=environment)

            @contextmanager
            def begin(*args, **kwargs):
                with environment.begin(*args, **kwargs) as transaction:
                    proxy = mock.Mock(wraps=transaction)

                    def get(key, *args, **kwargs):
                        self.assertTrue(
                            key.endswith(b"_shape")
                            or key.startswith((b"lengths_", b"temporal_")), key)
                        read_keys.append(key)
                        return transaction.get(key, *args, **kwargs)

                    proxy.get.side_effect = get
                    yield proxy

            wrapper.begin.side_effect = begin
            return wrapper

        for path in (single, self.root / "shards"):
            with self.subTest(path=path.name):
                read_keys.clear()
                with mock.patch("wan_utils.dataset.lmdb.open", side_effect=index_only_open):
                    dataset = CameraMemoryLMDBDataset(str(path), validate_on_init=False)
                    try:
                        self.assertEqual(dataset.sequence_lengths.tolist(), [32, 240, 64])
                        eligible = dataset.validate_curriculum(self.training_config())
                        self.assertEqual(
                            {h: rows.tolist() for h, rows in eligible.items()},
                            {32: [0, 1, 2], 64: [1, 2], 128: [1], 240: [1]})
                    finally:
                        dataset.close()
                self.assertEqual(sum(key.endswith(b"_data") for key in read_keys), 6)

    def test_prevalidated_startup_preserves_training_samples(self):
        timed = self.source("shards/a", lengths=(32, 240), timing_mode="fixed_fps")
        images = self.source("shards/b", lengths=(64, 128), timing_mode="ordered_images")
        self.corrupt(timed, b"latents_1_data", np.linspace(
            -2, 2, 240 * 16, dtype=np.float16).tobytes())
        poses = np.zeros((240, 7), np.float32)
        poses[:, 0] = np.arange(240) / 100
        poses[:, -1] = 1
        self.corrupt(timed, b"poses_1_data", poses.tobytes())
        single = self.root / "single"
        merge_lmdbs([timed, images], single)

        def read_samples(path, validate):
            dataset = CameraMemoryLMDBDataset(
                str(path), validate_on_init=validate, include_replay=True,
                replay_chunks=2, include_bootstrap=True, horizon_tail_probability=0.5)
            previous_random = random.getstate()
            try:
                random.seed(7)
                eligible = dataset.validate_curriculum(self.training_config())
                samples = [dataset[index] for index in
                           ((0, 32), (1, 240), (2, 240, 64), (3, 128))]
                return {h: rows.tolist() for h, rows in eligible.items()}, samples
            finally:
                random.setstate(previous_random)
                dataset.close()

        for path in (single, self.root / "shards"):
            with self.subTest(path=path.name):
                expected_indices, expected = read_samples(path, True)
                actual_indices, actual = read_samples(path, False)
                self.assertEqual(actual_indices, expected_indices)
                self.assertEqual(len(actual), len(expected))
                for sample, reference in zip(actual, expected):
                    self.assertEqual(sample.keys(), reference.keys())
                    for name, value in sample.items():
                        if isinstance(value, torch.Tensor):
                            self.assertEqual(value.dtype, reference[name].dtype)
                            self.assertTrue(torch.equal(value, reference[name]), name)
                        else:
                            self.assertEqual(value, reference[name])

    def test_prevalidated_training_does_not_disable_explicit_validation(self):
        for field, value, message in (
            ("latents", b"truncated", "wrong-sized latents"),
            ("poses", np.full((240, 7), np.nan, np.float32).tobytes(), "non-finite poses"),
            ("prompts", None, "missing prompt"),
        ):
            with self.subTest(field=field):
                path = self.source(field, lengths=(240,), timing_mode="fixed_fps")
                self.corrupt(path, f"{field}_0_data".encode(), value)
                dataset = CameraMemoryLMDBDataset(str(path), validate_on_init=False)
                try:
                    self.assertEqual(dataset.sequence_lengths.tolist(), [240])
                finally:
                    dataset.close()
                with self.assertRaisesRegex(ValueError, message):
                    CameraMemoryLMDBDataset(str(path))
                config = self.training_config()
                config.data_prevalidated = True
                for check_records in (False, True):
                    with self.assertRaisesRegex(ValueError, message):
                        validate_lmdb(path, config, check_records=check_records)
                with self.assertRaises(ValueError):
                    merge_lmdbs([path], self.root / f"rejected-{field}")
                self.assertFalse((self.root / f"rejected-{field}").exists())

    def test_prevalidated_index_rejects_invalid_required_metadata(self):
        for field, value in (("lengths", None), ("lengths", b"bad"), ("temporal", b"{")):
            with self.subTest(field=field, value=value):
                path = self.source(f"{field}-{value!r}", lengths=(240,), timing_mode="fixed_fps")
                self.corrupt(path, f"{field}_0_data".encode(), value)
                with self.assertRaises(ValueError):
                    CameraMemoryLMDBDataset(str(path), validate_on_init=False)
        for value in ("false", 1, None):
            with self.subTest(flag=value), self.assertRaisesRegex(ValueError, "boolean"):
                CameraMemoryLMDBDataset(str(self.root / "absent"), validate_on_init=value)

    def test_temporal_metadata_survives_rank_and_dataset_merging(self):
        self.source(".rank_0", lengths=(240,), rank=True, timing_mode="fixed_fps")
        self.source(".rank_1", lengths=(64,), rank=True, timing_mode="ordered_images")
        merge_rank_lmdbs(self.root, 2)
        merged = self.contents(self.root / "data")
        self.assertEqual(merged[b"temporal_shape"], b"2")
        output = self.root / "output"
        merge_lmdbs([self.root / "data"], output,
                    validate_output=lambda path: validate_lmdb(path, self.training_config()))
        self.assertEqual(self.contents(output), merged)

    def test_curriculum_rejects_missing_or_insufficient_timed_data(self):
        config = self.training_config()
        for name, lengths, mode, message in (
            ("legacy", (240,), None, "no temporal metadata"),
            ("short", (32, 64, 128), "fixed_fps", "horizon=240"),
            ("untimed", (240,), "ordered_images", "horizon=240"),
        ):
            path = self.source(name, lengths=lengths, timing_mode=mode)
            with self.assertRaisesRegex(ValueError, message):
                validate_lmdb(path, config)
        short_schema = self.source("stage1", variable=False)
        with self.assertRaisesRegex(ValueError, "Stage 1 clips"):
            CameraMemoryLMDBDataset(str(short_schema))

    def test_failed_curriculum_validation_preserves_previous_output(self):
        previous = self.source("out", lengths=(240,), timing_mode="fixed_fps")
        before = self.contents(previous)
        short = self.source("short", lengths=(32,), timing_mode="fixed_fps")
        with self.assertRaisesRegex(ValueError, "horizon=64"):
            merge_lmdbs([short], previous, overwrite=True,
                        validate_output=lambda path: validate_lmdb(path, self.training_config()))
        self.assertEqual(self.contents(previous), before)

    def test_length_aware_sampler_never_silently_reduces_horizon(self):
        source = self.source("mixed", lengths=(32, 64, 128, 240), timing_mode="fixed_fps")
        dataset = CameraMemoryLMDBDataset(
            str(source), include_replay=True, replay_chunks=2, memory_strategy="recent")
        try:
            eligible = dataset.validate_curriculum(self.training_config())
            self.assertEqual({h: len(rows) for h, rows in eligible.items()}, {32: 4, 64: 3, 128: 2, 240: 1})
            with self.assertRaisesRegex(ValueError, "cannot satisfy horizon"):
                dataset[(0, 240)]
            for horizon in eligible:
                for rank in range(2):
                    base = DistributedSampler(dataset, num_replicas=2, rank=rank, seed=5)
                    sampler = HorizonSampler(base, lambda: horizon, eligible, seed=5)
                    rows = list(sampler)
                    self.assertEqual(len(rows), len(base))
                    self.assertEqual(rows, list(sampler))
                    self.assertTrue(all(dataset.sequence_lengths[index] >= h for index, h in rows))
            dataset.horizon_tail_probability = 1
            for _ in range(8):
                sample = dataset[(3, 240)]
                start = sample["frame_indices"][-4].item()
                self.assertGreaterEqual(start, 180)
                self.assertLessEqual(start, 236)
                self.assertEqual(tuple(sample["replay_latent"].shape), (2, 24, 16, 1, 1))
        finally:
            dataset.close()

    def test_timing_fps_and_source_span_must_match_training(self):
        config = self.training_config()
        path = self.source("timed", lengths=(240,), timing_mode="fixed_fps")
        dataset = CameraMemoryLMDBDataset(str(path))
        try:
            config.video_fps = 8
            with self.assertRaisesRegex(ValueError, "FPS"):
                dataset.validate_curriculum(config)
        finally:
            dataset.close()
        metadata = json.loads(self.contents(path)[b"temporal_0_data"])
        metadata["source_end_frame"] //= 2
        self.corrupt(path, b"temporal_0_data", json.dumps(metadata).encode())
        with self.assertRaisesRegex(ValueError, "source time span"):
            merge_lmdbs([path], self.root / "bad-output")

    def test_preflight_rejects_truncated_or_missing_records(self):
        for field in ("latents", "poses", "intrinsics", "prompts"):
            with self.subTest(field=field):
                path = self.source(field, lengths=(240,), timing_mode="fixed_fps")
                self.corrupt(path, f"{field}_0_data".encode(), None)
                with self.assertRaisesRegex(ValueError, "missing"):
                    validate_lmdb(path, self.training_config())
        truncated = self.source("truncated", lengths=(240,), timing_mode="fixed_fps")
        self.corrupt(truncated, b"latents_0_data", b"truncated")
        with self.assertRaisesRegex(ValueError, "wrong-sized latents"):
            validate_lmdb(truncated, self.training_config())
        # A failed scan must release its LMDB handle so the same path can be repaired/reopened.
        self.corrupt(truncated, b"latents_0_data", np.zeros((240, 16, 1, 1), np.float16).tobytes())
        validate_lmdb(truncated, self.training_config(), check_records=True)

    def test_full_preflight_rejects_nonfinite_latents(self):
        path = self.source("nan", lengths=(240,), timing_mode="fixed_fps")
        self.corrupt(path, b"latents_0_data", np.full((240, 16, 1, 1), np.nan, np.float16).tobytes())
        with self.assertRaisesRegex(ValueError, "non-finite latents"):
            validate_lmdb(path, self.training_config(), check_records=True)

    def test_auxiliary_mixture_is_explicit_and_balanced_across_epochs(self):
        timed = self.source("timed", lengths=(124, 124), timing_mode="fixed_fps")
        auxiliary = self.source("images", lengths=(80,), timing_mode="ordered_images")
        combined = self.root / "combined"
        merge_lmdbs([timed, auxiliary], combined)
        dataset = CameraMemoryLMDBDataset(
            str(combined), include_replay=True, replay_chunks=2, memory_strategy="recent")
        try:
            config = self.training_config()
            config.horizon_frames = [32, 64, 124]
            eligible = dataset.validate_curriculum(config)
            sampler = HorizonSampler(
                range(3), lambda: 124, eligible, seed=7,
                auxiliary_indices=dataset.auxiliary_indices,
                sequence_lengths=dataset.sequence_lengths, chunk_size=4)
            rows = list(sampler) + list(sampler)
            self.assertEqual(len(rows), 6)
            self.assertEqual([len(row) for row in rows], [2, 3, 2, 3, 2, 3])
            for row in rows:
                sample = dataset[row]
                self.assertEqual(sample["requested_horizon"].item(), 124)
                self.assertEqual(tuple(sample["clean_latent"].shape), (24, 16, 1, 1))
                self.assertEqual(tuple(sample["replay_latent"].shape), (2, 24, 16, 1, 1))
                expected = 80 if len(row) == 3 else 124
                self.assertEqual(sample["effective_horizon"].item(), expected)
                self.assertEqual(sample["timed_video"].item(), len(row) == 2)
                self.assertLess(sample["frame_indices"][-1].item(), expected)
            with self.assertRaisesRegex(ValueError, "cannot satisfy horizon"):
                dataset[(2, 124)]
            early = HorizonSampler(
                range(3), lambda: 32, eligible,
                auxiliary_indices=dataset.auxiliary_indices,
                sequence_lengths=dataset.sequence_lengths)
            self.assertTrue(all(len(row) == 2 for row in early))
        finally:
            dataset.close()

    def test_all_empty_ranks_preserve_previous_output(self):
        old = self.source("data")
        before = self.contents(old)
        self.source(".rank_0", lengths=(), rank=True)
        self.source(".rank_1", lengths=(), rank=True)
        with self.assertRaisesRegex(RuntimeError, "No valid"):
            merge_rank_lmdbs(self.root, 2)
        self.assertEqual(self.contents(old), before)
        self.assertTrue((self.root / ".rank_0").is_dir())

    def test_missing_rank_is_not_silently_ignored(self):
        self.source(".rank_0", rank=True)
        with self.assertRaises(FileNotFoundError):
            merge_rank_lmdbs(self.root, 2)
        self.assertFalse((self.root / "data").exists())

    def test_corrupt_row_preserves_all_shards_and_existing_output(self):
        old = self.source("data")
        before = self.contents(old)
        good = self.source(".rank_0", rank=True)
        bad = self.source(".rank_1", rank=True)
        self.corrupt(bad, b"poses_0_data", b"truncated")
        with self.assertRaisesRegex(ValueError, "poses"):
            merge_rank_lmdbs(self.root, 2)
        self.assertEqual(self.contents(old), before)
        self.assertTrue(good.exists())
        self.assertTrue(bad.exists())
        self.assertEqual(list(self.root.glob(".data.build-*")), [])

    def test_corrupt_metadata_or_missing_record_preserves_destination(self):
        old = self.source("output")
        before = self.contents(old)
        for key, value in (
            (b"latents_0_data", None), (b"prompts_shape", b"2"),
            (b"lengths_0_data", b""), (b"lengths_0_data", np.array([-1], np.int32).tobytes()),
            (b"lengths_0_data", np.array([27], np.int32).tobytes()),
            (b"intrinsics_0_data", np.full(4, np.nan, np.float32).tobytes()),
            (b"intrinsics_0_data", np.full(4, -1, np.float32).tobytes()),
            (b"poses_0_data", np.zeros((28, 7), np.float32).tobytes()),
        ):
            with self.subTest(key=key, value=value):
                src = self.source("source")
                self.corrupt(src, key, value)
                with self.assertRaises(ValueError):
                    merge_lmdbs([src], old, overwrite=True)
                self.assertEqual(self.contents(old), before)

    def test_fixed_length_merge_and_smaller_rebuild_have_no_stale_rows(self):
        old = self.source("output", lengths=(20, 20), variable=False)
        src = self.source("source", lengths=(20,), variable=False)
        merge_lmdbs([src], old, overwrite=True)
        merged = self.contents(old)
        self.assertEqual(merged[b"latents_shape"], b"1 20 16 1 1")
        self.assertNotIn(b"latents_1_data", merged)
        self.assertNotIn(b"lengths_shape", merged)

    def test_missing_duplicate_and_overlapping_sources_are_rejected(self):
        src = self.source("source")
        before = self.contents(src)
        for sources, destination, error in (
            ([src, self.root / "missing"], self.root / "out", FileNotFoundError),
            ([src, src], self.root / "out", ValueError),
            ([src], src, ValueError),
            ([src], self.root, ValueError),
            ([src], src / "nested", ValueError),
        ):
            with self.subTest(sources=sources, destination=destination):
                with self.assertRaises(error):
                    merge_lmdbs(sources, destination, overwrite=True)
                self.assertEqual(self.contents(src), before)

    def test_shapes_must_match_and_overwrite_must_be_explicit(self):
        short = self.source("short", variable=False)
        long = self.source("long")
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            merge_lmdbs([short, long], self.root / "out")
        old = self.source("out")
        before = self.contents(old)
        with self.assertRaises(FileExistsError):
            merge_lmdbs([long], old)
        self.assertEqual(self.contents(old), before)

    def test_publish_failure_restores_previous_output(self):
        old = self.source("out")
        src = self.source("source", lengths=(28, 75))
        before = self.contents(old)
        replace = os.replace

        def fail_publish(source, destination):
            if str(source).find(".out.build-") >= 0 and not str(source).endswith(".previous"):
                raise OSError("simulated publish failure")
            return replace(source, destination)

        with mock.patch("lmdb_utils.os.replace", side_effect=fail_publish):
            with self.assertRaisesRegex(OSError, "publish failure"):
                merge_lmdbs([src], old, overwrite=True)
        self.assertEqual(self.contents(old), before)
        self.assertTrue(src.exists())

    def test_map_full_grows_and_retries_whole_transaction(self):
        with lmdb.open(str(self.root / "small"), map_size=8192) as env:
            payload = b"test" * (1 << 18)
            write_record(env, {b"payload": payload, b"other": b"ok"})
            with env.begin() as txn:
                self.assertEqual(txn.get(b"payload"), payload)
                self.assertEqual(txn.get(b"other"), b"ok")
            self.assertGreater(env.info()["map_size"], 8192)

    def test_reopened_rank_drops_stale_records_and_completion_marker(self):
        self.source(".rank_0", rank=True)
        with open_rank_lmdb(self.root, 0, 1 << 20) as env:
            with env.begin() as txn:
                self.assertEqual(dict(txn.cursor()), {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            merge_rank_lmdbs(self.root, 1)

    def test_cli_merge_supports_long_schema_and_rejects_missing_sources(self):
        src = self.source("source")
        with mock.patch.object(sys, "argv", ["merge", "--src", str(src),
                                            "--src", str(self.root / "missing"),
                                            "--dst", str(self.root / "out")]):
            with self.assertRaises(FileNotFoundError):
                merge_v2_lmdb.main()
        self.source("ranks/.rank_0", rank=True, lengths=())
        self.source("ranks/.rank_1", rank=True, lengths=(28, 75))
        with mock.patch.object(sys, "argv", ["merge", "--input_dir", str(self.root / "ranks")]):
            merge_dl3dv_ranks.main()
        self.assertEqual(self.contents(self.root / "ranks/data")[b"lengths_shape"], b"2 1")

    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo backend is required")
    def test_distributed_merge_success_and_failure_reach_every_rank(self):
        context = multiprocessing.get_context("spawn")
        for valid in (True, False):
            with self.subTest(valid=valid):
                directory = self.root / str(valid)
                self.source(f"{valid}/.rank_0", rank=True, lengths=())
                self.source(f"{valid}/.rank_1", rank=True, lengths=(28,) if valid else ())
                queue = context.Queue()
                processes = [
                    context.Process(target=distributed_merge_worker,
                                    args=(rank, str(directory), str(directory / "rendezvous"), queue))
                    for rank in range(2)
                ]
                try:
                    for process in processes:
                        process.start()
                    results = [queue.get(timeout=35) for _ in processes]
                    for process in processes:
                        process.join(timeout=10)
                        self.assertEqual(process.exitcode, 0)
                    self.assertEqual({rank for rank, _ in results}, {0, 1})
                    for _, result in results:
                        if valid:
                            self.assertEqual(result, "ok")
                        else:
                            self.assertIn("No valid samples", result)
                finally:
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=5)
                    queue.close()
                    queue.join_thread()


if __name__ == "__main__":
    unittest.main()
