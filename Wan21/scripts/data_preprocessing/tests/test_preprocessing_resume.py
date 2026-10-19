import contextlib
from datetime import timedelta
import io
import json
import multiprocessing
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import lmdb
import numpy as np
import torch
import torch.distributed as dist

import build_dl3dv_lmdb as short_dl3dv
import build_long_lmdb as long
import build_sekai_lmdb as short_sekai
import lmdb_utils
import merge_sekai_ranks
import preprocessing_resume as resume
import test_preprocessing as fixtures
from test_preprocessing import FakeVAE


def fixture_manifest(rank=0, world_size=1, jobs=4):
    return {
        "version": 1, "rank": rank, "world_size": world_size, "jobs": jobs,
        "shapes": {"latents": [2, 16, 1, 1], "poses": [2, 7],
                   "intrinsics": [4], "prompts": []},
    }


def fixture_row(index):
    poses = np.zeros((2, 7), np.float32)
    poses[:, -1] = 1
    poses[:, 0] = index
    return {
        "latents": np.full((2, 16, 1, 1), index, np.float16).tobytes(),
        "poses": poses.tobytes(), "intrinsics": np.full(4, 0.5, np.float32).tobytes(),
        "prompts": f"sample {index}".encode(),
    }


def contents(directory):
    with lmdb.open(str(directory), readonly=True, lock=False) as env, env.begin() as txn:
        return dict(txn.cursor())


def killed_writer(output, ready, inside_transaction):
    with resume.ResumeWriter(output, 0, 8192, fixture_manifest()) as writer:
        writer.commit(0, fixture_row(0))
        if inside_transaction:
            with writer.env.begin(write=True) as txn:
                txn.put(b"latents_1_data", fixture_row(1)["latents"])
                ready.send("uncommitted")
                time.sleep(60)
        else:
            ready.send("committed")
            time.sleep(60)


def content_sensitive_encode(_self, pixel):
    values = pixel[:, :, ::4].mean(dim=(1, 3, 4))
    values = values + torch.rand_like(values) / 16
    return values[:, :, None, None, None].expand(
        -1, -1, 16, pixel.shape[3] // 8, pixel.shape[4] // 8).contiguous().half()


def resume_merge_worker(rank, output, rendezvous, result_queue, mixed):
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    try:
        with resume.ResumeWriter(output, rank, 8192, fixture_manifest(rank, 2, 1),
                                 resume=True) as writer:
            dist.init_process_group("gloo", rank=rank, world_size=2,
                                    init_method=f"file://{rendezvous}",
                                    timeout=timedelta(seconds=20))
            writer.close_database()
            lmdb_utils.finish_build(output, 2, rank, published=writer.published and not (mixed and rank))
        result_queue.put((rank, "ok"))
    except (ValueError, RuntimeError) as exc:
        result_queue.put((rank, str(exc)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class ResumeWriterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mai-resume-")
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def complete(self, path, *, continuing=False):
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=continuing) as writer:
            for index in range(writer.next_job, 4):
                writer.commit(index, fixture_row(index))
            writer.finish()
            writer.close_database()
            lmdb_utils.finish_build(path, 1, 0, published=writer.published)

    def test_sigterm_and_sigkill_preserve_atomic_rows_and_progress(self):
        full = self.root / "full"
        self.complete(full)
        expected = contents(full / "data")
        context = multiprocessing.get_context("spawn")
        for signum in (signal.SIGTERM, signal.SIGKILL):
            for inside in (False, True):
                with self.subTest(signal=signum, inside_transaction=inside):
                    path = self.root / f"resume-{signum}-{inside}"
                    receiver, sender = context.Pipe(duplex=False)
                    process = context.Process(target=killed_writer, args=(str(path), sender, inside))
                    try:
                        process.start()
                        sender.close()
                        self.assertTrue(receiver.poll(30), "child did not reach the interruption point")
                        self.assertIn(receiver.recv(), ("committed", "uncommitted"))
                        os.kill(process.pid, signum)
                        process.join(timeout=15)
                        self.assertEqual(process.exitcode, -signum)
                        partial = contents(path / ".rank_0")
                        self.assertNotIn(b"latents_1_data", partial)
                        self.assertEqual(json.loads(partial[resume.STATE_KEY])["next_job"], 1)
                        self.complete(path, continuing=True)
                        self.assertEqual(contents(path / "data"), expected)
                    finally:
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=10)
                        receiver.close()

    def test_skips_advance_job_cursor_not_output_index(self):
        path = self.root / "data"
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest()) as writer:
            writer.skip(0, "invalid camera")
            writer.commit(1, fixture_row(1))
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=True) as writer:
            self.assertEqual((writer.next_job, writer.count, writer.errors), (2, 1, 1))
            writer.skip(2, "missing image")
            writer.commit(3, fixture_row(3))
            writer.finish()
        lmdb_utils.merge_rank_lmdbs(path, 1)
        output = contents(path / "data")
        self.assertEqual(output[b"prompts_shape"], b"2")
        self.assertEqual(output[b"prompts_0_data"], b"sample 1")
        self.assertEqual(output[b"prompts_1_data"], b"sample 3")
        self.assertNotIn(b"prompts_2_data", output)

    def test_interruption_between_durable_commit_and_in_memory_update(self):
        path = self.root / "resume"
        original_write = resume.write_record

        def interrupt_after_write(env, record):
            original_write(env, record)
            raise InterruptedError("after durable transaction")

        with resume.ResumeWriter(path, 0, 8192, fixture_manifest()) as writer:
            with mock.patch.object(resume, "write_record", side_effect=interrupt_after_write):
                with self.assertRaises(InterruptedError):
                    writer.commit(0, fixture_row(0))
            self.assertEqual(writer.next_job, 0)
        self.complete(path, continuing=True)
        self.complete(self.root / "full")
        self.assertEqual(contents(path / "data"), contents(self.root / "full/data"))

    def test_map_growth_retries_record_and_checkpoint_together(self):
        manifest = fixture_manifest(jobs=1)
        row = {**fixture_row(0), "prompts": b"x" * (9 << 20)}
        with resume.ResumeWriter(self.root, 0, 8192, manifest) as writer:
            initial_size = writer.env.info()["map_size"]
            writer.commit(0, row)
            self.assertGreater(writer.env.info()["map_size"], initial_size)
        with resume.ResumeWriter(self.root, 0, 8192, manifest, resume=True) as writer:
            self.assertEqual((writer.next_job, writer.count), (1, 1))
            writer.finish()

    def test_default_starts_or_resumes_without_clearing_checkpoint(self):
        path = self.root / "data"
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest()) as writer:
            writer.commit(0, fixture_row(0))
        before = contents(path / ".rank_0")
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest()) as writer:
            self.assertEqual((writer.next_job, writer.count), (1, 1))
        self.assertEqual(contents(path / ".rank_0"), before)

    def test_explicit_restart_resets_partial_checkpoint_and_preserves_published_data(self):
        self.complete(self.root)
        published = contents(self.root / "data")
        with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False) as writer:
            self.assertFalse(writer.published)
            writer.commit(0, fixture_row(99))
            writer.skip(1, "old skipped sample")
        with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False) as writer:
            self.assertEqual((writer.next_job, writer.count, writer.errors), (0, 0, 0))
            self.assertEqual(contents(self.root / "data"), published)
            with writer.env.begin() as txn:
                self.assertEqual(set(txn.cursor().iternext(keys=True, values=False)),
                                 {resume.MANIFEST_KEY, resume.STATE_KEY})
        self.complete(self.root, continuing=True)
        self.assertEqual(contents(self.root / "data"), published)

    def test_restart_with_fewer_ranks_cleans_stale_shards_but_not_other_files(self):
        for rank in range(2):
            with resume.ResumeWriter(self.root, rank, 8192, fixture_manifest(rank, 2)) as writer:
                writer.commit(0, fixture_row(rank))
        note = self.root / "keep.txt"
        note.write_text("not a checkpoint")
        before = contents(self.root / ".rank_0")
        with resume.rank_lock(self.root, 1):
            with self.assertRaisesRegex(RuntimeError, "another builder"):
                with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False):
                    pass
        self.assertEqual(contents(self.root / ".rank_0"), before)
        with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False) as writer:
            self.assertEqual(writer.next_job, 0)
        self.assertFalse((self.root / ".rank_1").exists())
        self.assertEqual(note.read_text(), "not a checkpoint")

    def test_restart_rejects_symlinks_and_unrelated_files_inside_checkpoint(self):
        checkpoint = self.root / ".rank_0"
        target = self.root / "keep"
        target.mkdir()
        (target / "notes.txt").write_text("retain")
        checkpoint.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False):
                pass
        checkpoint.unlink()
        checkpoint.mkdir()
        (checkpoint / "notes.txt").write_text("retain")
        with self.assertRaisesRegex(ValueError, "unexpected files"):
            with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=False):
                pass
        self.assertEqual((checkpoint / "notes.txt").read_text(), "retain")
        self.assertEqual((target / "notes.txt").read_text(), "retain")

    def test_changed_contract_and_corrupt_or_orphan_rows_are_rejected(self):
        path = self.root / "data"
        manifest = fixture_manifest()
        with resume.ResumeWriter(path, 0, 8192, manifest) as writer:
            writer.commit(0, fixture_row(0))
        before = contents(path / ".rank_0")
        for field, value in (("jobs", 5), ("world_size", 2), ("inputs_sha256", "different"),
                             ("runtime", {"torch": "other"}), ("settings", {"seed": 42})):
            with self.subTest(field=field):
                changed = {**manifest, field: value}
                with self.assertRaisesRegex(ValueError, "contract mismatch"):
                    with resume.ResumeWriter(path, 0, 8192, changed, resume=True):
                        pass
                self.assertEqual(contents(path / ".rank_0"), before)
        with lmdb.open(str(path / ".rank_0")) as env:
            lmdb_utils.write_record(env, {b"latents_0_data": fixture_row(9)["latents"]})
        corrupt = contents(path / ".rank_0")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            with resume.ResumeWriter(path, 0, 8192, manifest, resume=True):
                pass
        self.assertEqual(contents(path / ".rank_0"), corrupt)
        with lmdb.open(str(path / ".rank_0")) as env:
            lmdb_utils.write_record(env, {b"latents_0_data": before[b"latents_0_data"],
                                         b"prompts_1_data": b"orphan"})
        with self.assertRaisesRegex(ValueError, "checkpoint keys"):
            with resume.ResumeWriter(path, 0, 8192, manifest, resume=True):
                pass

    def test_same_rank_cannot_have_two_writers(self):
        with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest()):
            with self.assertRaisesRegex(RuntimeError, "another builder"):
                with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=True):
                    pass
            with mock.patch.object(sys, "argv", ["merge", "--input_dir", str(self.root)]):
                with self.assertRaisesRegex(RuntimeError, "another builder"):
                    merge_sekai_ranks.main()

    def test_malformed_progress_and_missing_fields_fail_without_mutation(self):
        manifest = fixture_manifest()
        with resume.ResumeWriter(self.root, 0, 8192, manifest) as writer:
            writer.commit(0, fixture_row(0))
        before = contents(self.root / ".rank_0")
        for value in ("1", -1, True, 1000000):
            with self.subTest(next_job=value):
                state = {**json.loads(before[resume.STATE_KEY]), "next_job": value}
                with lmdb.open(str(self.root / ".rank_0")) as env:
                    lmdb_utils.write_record(env, {resume.STATE_KEY: json.dumps(state).encode()})
                corrupt = contents(self.root / ".rank_0")
                with self.assertRaises(ValueError):
                    with resume.ResumeWriter(self.root, 0, 8192, manifest, resume=True):
                        pass
                self.assertEqual(contents(self.root / ".rank_0"), corrupt)
        with lmdb.open(str(self.root / ".rank_0")) as env:
            lmdb_utils.write_record(env, {resume.STATE_KEY: before[resume.STATE_KEY]},
                                    delete_keys=(b"poses_0_data",))
        with self.assertRaisesRegex(ValueError, "checkpoint keys"):
            with resume.ResumeWriter(self.root, 0, 8192, manifest, resume=True):
                pass

    def test_empty_and_all_invalid_ranks_are_resumable(self):
        for rank, jobs in ((0, 0), (1, 2), (2, 1)):
            manifest = fixture_manifest(rank, 3, jobs)
            with resume.ResumeWriter(self.root, rank, 8192, manifest) as writer:
                if rank == 1:
                    writer.skip(0, "invalid camera")
                    writer.skip(1, "invalid image")
                elif rank == 2:
                    writer.commit(0, fixture_row(2))
                writer.finish()
            with resume.ResumeWriter(self.root, rank, 8192, manifest, resume=True) as writer:
                self.assertEqual(writer.next_job, jobs)
        lmdb_utils.merge_rank_lmdbs(self.root, 3)
        self.assertEqual(contents(self.root / "data")[b"prompts_shape"], b"1")

    def test_merge_rejects_inconsistent_rank_contracts_and_corrupted_rows(self):
        for rank in range(2):
            manifest = {**fixture_manifest(rank, 2, 1), "settings": {"seed": rank}}
            with resume.ResumeWriter(self.root, rank, 8192, manifest) as writer:
                writer.commit(0, fixture_row(rank))
                writer.finish()
        with self.assertRaisesRegex(ValueError, "contracts disagree"):
            lmdb_utils.merge_rank_lmdbs(self.root, 2)
        with lmdb.open(str(self.root / ".rank_1")) as env:
            manifest = {**fixture_manifest(1, 2, 1), "settings": {"seed": 0}}
            lmdb_utils.write_record(env, {resume.MANIFEST_KEY: json.dumps(manifest).encode(),
                                         b"latents_0_data": fixture_row(99)["latents"]})
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            lmdb_utils.merge_rank_lmdbs(self.root, 2)
        self.assertFalse((self.root / "data").exists())
        self.assertTrue((self.root / ".rank_0/data.mdb").exists())
        self.assertTrue((self.root / ".rank_1/data.mdb").exists())

    def test_offline_merge_rejects_orphaned_resume_fields(self):
        with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(jobs=1)) as writer:
            writer.commit(0, fixture_row(0))
            writer.finish()
        with lmdb.open(str(self.root / ".rank_0")) as env:
            lmdb_utils.write_record(env, {b"prompts_1_data": b"orphan"})
        with self.assertRaisesRegex(ValueError, "checkpoint keys"):
            lmdb_utils.merge_rank_lmdbs(self.root, 1)
        self.assertTrue((self.root / ".rank_0/data.mdb").is_file())
        self.assertFalse((self.root / "data").exists())

    def test_unversioned_checkpoint_requires_explicit_rebuild(self):
        path = self.root / "unversioned"
        with lmdb_utils.open_rank_lmdb(path, 0, 8192) as env:
            for index in range(2):
                lmdb_utils.write_record(env, {
                    f"{name}_{index}_data".encode(): value for name, value in fixture_row(index).items()
                })
        before = contents(path / ".rank_0")
        with self.assertRaisesRegex(ValueError, "no resume contract"):
            with resume.ResumeWriter(path, 0, 8192, fixture_manifest()):
                pass
        self.assertEqual(contents(path / ".rank_0"), before)
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=False) as writer:
            self.assertEqual(writer.next_job, 0)
            with writer.env.begin() as txn:
                self.assertIsNone(txn.get(b"latents_1_data"))
        self.complete(path, continuing=True)
        full = self.root / "full"
        self.complete(full)
        self.assertEqual(contents(path / "data"), contents(full / "data"))

    def test_crash_after_publish_before_shard_cleanup_reuses_published_output(self):
        path = self.root / "data"
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest()) as writer:
            for index in range(4):
                writer.commit(index, fixture_row(index))
            writer.finish()
        with mock.patch("lmdb_utils.shutil.rmtree", side_effect=OSError("cleanup interrupted")):
            with self.assertRaisesRegex(OSError, "cleanup interrupted"):
                lmdb_utils.merge_rank_lmdbs(path, 1)
        before = contents(path / "data")
        with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=True) as writer:
            self.assertTrue(writer.published)
            self.assertEqual(writer.next_job, 4)
            writer.finish()
            writer.close_database()
            lmdb_utils.finish_build(path, 1, 0, published=writer.published)
        self.assertEqual(contents(path / "data"), before)
        self.assertFalse((path / ".rank_0").exists())

    def test_corrupt_published_output_cannot_be_silently_reused(self):
        self.complete(self.root)
        with lmdb.open(str(self.root / "data")) as env:
            lmdb_utils.write_record(env, {b"latents_2_data": fixture_row(99)["latents"]})
        with self.assertRaisesRegex(ValueError, "published row checksum"):
            with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest(), resume=True):
                pass

    def test_published_reuse_checks_interrupted_rebuild_before_cleanup(self):
        for kind in ("empty", "prefix", "conflict"):
            with self.subTest(kind=kind):
                path = self.root / kind
                self.complete(path)
                before = contents(path / "data")
                if kind == "empty":
                    (path / ".rank_0").mkdir()
                else:
                    with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=False) as writer:
                        writer.commit(0, fixture_row(99 if kind == "conflict" else 0))
                with resume.ResumeWriter(path, 0, 8192, fixture_manifest(), resume=True) as writer:
                    self.assertTrue(writer.published)
                    if kind == "conflict":
                        with self.assertRaisesRegex(ValueError, "preserving"):
                            lmdb_utils.finish_build(path, 1, 0, published=True)
                    else:
                        lmdb_utils.finish_build(path, 1, 0, published=True)
                self.assertEqual(contents(path / "data"), before)
                self.assertEqual((path / ".rank_0").exists(), kind == "conflict")

    def test_unversioned_published_library_requires_explicit_rebuild(self):
        self.complete(self.root)
        expected = contents(self.root / "data")
        with lmdb.open(str(self.root / "data")) as env:
            lmdb_utils.write_record(env, {}, delete_keys=(resume.PUBLISHED_KEY,))
        before = contents(self.root / "data")
        with self.assertRaisesRegex(ValueError, "no resume contract"):
            with resume.ResumeWriter(self.root, 0, 8192, fixture_manifest()):
                pass
        self.assertFalse((self.root / ".rank_0").exists())
        self.assertEqual(contents(self.root / "data"), before)
        self.complete(self.root, continuing=False)
        self.assertEqual(contents(self.root / "data"), expected)

    def test_offline_merge_orders_ranks_numerically_and_preserves_resume_proof(self):
        for rank in range(12):
            with resume.ResumeWriter(self.root, rank, 8192,
                                     fixture_manifest(rank, 12, 1)) as writer:
                writer.commit(0, fixture_row(rank))
                writer.finish()
        with mock.patch.object(sys, "argv", ["merge", "--input_dir", str(self.root)]):
            merge_sekai_ranks.main()
        output = contents(self.root / "data")
        self.assertIn(resume.PUBLISHED_KEY, output)
        for rank in range(12):
            self.assertEqual(output[f"prompts_{rank}_data".encode()], f"sample {rank}".encode())
            with resume.ResumeWriter(self.root, rank, 8192, fixture_manifest(rank, 12, 1),
                                     resume=True) as writer:
                self.assertTrue(writer.published)

    @unittest.skipUnless(dist.is_gloo_available(), "CPU Gloo backend is required")
    def test_distributed_resume_handles_publication_and_mixed_rank_failure(self):
        for rank in range(2):
            with resume.ResumeWriter(self.root, rank, 8192, fixture_manifest(rank, 2, 1)) as writer:
                writer.commit(0, fixture_row(rank))
                writer.finish()
        context = multiprocessing.get_context("spawn")
        expected = None
        for iteration, mixed in enumerate((False, False, True)):
            with self.subTest(iteration=iteration, mixed=mixed):
                queue = context.Queue()
                processes = [
                    context.Process(target=resume_merge_worker, args=(
                        rank, str(self.root), str(self.root / f"rendezvous-{iteration}"), queue, mixed,
                    )) for rank in range(2)
                ]
                try:
                    for process in processes:
                        process.start()
                    results = [queue.get(timeout=45) for _ in processes]
                    for process in processes:
                        process.join(timeout=10)
                        self.assertEqual(process.exitcode, 0)
                    for _, result in results:
                        if mixed:
                            self.assertIn("ranks disagree", result)
                        else:
                            self.assertEqual(result, "ok")
                    if expected is None:
                        expected = contents(self.root / "data")
                    self.assertEqual(contents(self.root / "data"), expected)
                finally:
                    for process in processes:
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=5)
                    queue.close()
                    queue.join_thread()


class ResumeBuilderTests(unittest.TestCase):
    scene = fixtures.PreprocessingTests.scene
    video = fixtures.PreprocessingTests.video

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mai-resume-builders-")
        self.root = Path(self.temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.vae_path = self.root / "fake-vae.pth"
        self.vae_path.write_bytes(b"fake VAE fixture")

    def tearDown(self):
        self.temp.cleanup()

    def fixtures(self, dataset):
        if dataset == "sekai":
            for name in ("a_bad", "b_good", "c_good"):
                self.video(name, 169)
            (self.raw / "a_bad.npz").write_bytes(b"corrupt NPZ")
        else:
            for name in ("a_bad", "b_good", "c_good"):
                scene, meta = self.scene(name, frames=113 if name == "c_good" else 169,
                                         damaged_image=name == "a_bad")
                for index, frame in enumerate(meta["frames"]):
                    frame["transform_matrix"][0][3] = index / 100
                (scene / "transforms.json").write_text(json.dumps(meta))

    def invoke(self, module, dataset, output, *, resume_run=None,
               stop_after=None, rank=0, world_size=1, defer_merge=False, extra=()):
        argv = ["builder", "--data_dir", str(self.raw), "--output_dir", str(output),
                "--vae_path", str(self.vae_path), "--target_h", "8", "--target_w", "8",
                "--seed", "19"]
        if module is long:
            argv += ["--dataset", dataset, "--target_frames", "125", "--min_latents", "28"]
        else:
            argv += ["--frames_per_clip", "9",
                     "--clips_per_video" if dataset == "sekai" else "--clips_per_scene", "3"]
        if resume_run is True:
            argv.append("--resume")
        elif resume_run is False:
            argv.append("--no-resume")
        argv.extend(extra)
        original_commit = resume.ResumeWriter.commit

        def commit(writer, index, row):
            original_commit(writer, index, row)
            if stop_after is not None and writer.count == stop_after:
                raise InterruptedError("simulated interruption after atomic commit")

        cpu = torch.device("cpu")
        previous = [(name, getattr(module, name)) for name in ("MAX_FRAMES", "N_LATENT")
                    if hasattr(module, name)]
        output_text = io.StringIO()
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(sys, "argv", argv))
                stack.enter_context(mock.patch.dict(os.environ, {
                    "WORLD_SIZE": str(world_size), "RANK": str(rank), "LOCAL_RANK": str(rank),
                }))
                stack.enter_context(mock.patch.object(module, "WanVAE", FakeVAE))
                encoded = stack.enter_context(mock.patch.object(
                    FakeVAE, "encode", autospec=True, side_effect=content_sensitive_encode))
                stack.enter_context(mock.patch.object(torch, "device", return_value=cpu))
                stack.enter_context(mock.patch.object(torch.cuda, "set_device"))
                stack.enter_context(mock.patch.object(torch.cuda, "empty_cache"))
                stack.enter_context(mock.patch.object(resume.ResumeWriter, "commit", commit))
                stack.enter_context(contextlib.redirect_stdout(output_text))
                stack.enter_context(contextlib.redirect_stderr(output_text))
                if defer_merge:
                    group_init = stack.enter_context(
                        mock.patch.object(torch.distributed, "init_process_group"))
                    stack.enter_context(mock.patch.object(module, "finish_build"))
                module.main()
                if defer_merge and module is long and world_size > 1:
                    group_init.assert_called_once_with(backend="gloo", timeout=timedelta(hours=4))
                return encoded.call_count, output_text.getvalue()
        finally:
            for name, value in previous:
                setattr(module, name, value)

    def test_all_builders_match_every_uninterrupted_lmdb_key_and_value(self):
        for module, dataset in ((short_sekai, "sekai"), (short_dl3dv, "dl3dv"),
                                (long, "sekai"), (long, "dl3dv")):
            with self.subTest(builder=module.__name__, dataset=dataset):
                raw = self.raw
                self.raw = raw / f"{module.__name__}-{dataset}"
                self.raw.mkdir()
                try:
                    self.fixtures(dataset)
                    full = self.root / f"full-{module.__name__}-{dataset}"
                    continued = self.root / f"continued-{module.__name__}-{dataset}"
                    full_calls, _ = self.invoke(module, dataset, full)
                    with self.assertRaises(InterruptedError):
                        self.invoke(module, dataset, continued, stop_after=1)
                    state = json.loads(contents(continued / ".rank_0")[resume.STATE_KEY])
                    self.assertGreater(state["next_job"], state["count"])
                    resumed_calls, output = self.invoke(module, dataset, continued)
                    self.assertEqual(resumed_calls, full_calls - 1)
                    self.assertEqual(contents(continued / "data"), contents(full / "data"))
                    self.assertIn("checkpoint", output)
                    reused_calls, reused_output = self.invoke(module, dataset, continued)
                    self.assertEqual(reused_calls, 0)
                    self.assertIn("verified published output", reused_output)
                    rebuilt_calls, _ = self.invoke(module, dataset, continued, resume_run=False)
                    self.assertEqual(rebuilt_calls, full_calls)
                    self.assertEqual(contents(continued / "data"), contents(full / "data"))
                finally:
                    self.raw = raw

    def test_multirank_random_sampling_and_uneven_rank_progress_match(self):
        self.fixtures("dl3dv")
        for module in (short_dl3dv, long):
            with self.subTest(builder=module.__name__):
                full = self.root / f"full-{module.__name__}"
                continued = self.root / f"continued-{module.__name__}"
                for rank in range(2):
                    self.invoke(module, "dl3dv", full, rank=rank, world_size=2, defer_merge=True)
                    if rank == 1:
                        with self.assertRaises(InterruptedError):
                            self.invoke(module, "dl3dv", continued, rank=rank, world_size=2,
                                        defer_merge=True, stop_after=1)
                    else:
                        self.invoke(module, "dl3dv", continued, rank=rank, world_size=2,
                                    defer_merge=True)
                lmdb_utils.merge_rank_lmdbs(full, 2)
                for rank in range(2):
                    calls, _ = self.invoke(module, "dl3dv", continued, resume_run=True, rank=rank,
                                           world_size=2, defer_merge=True)
                    if rank == 0:
                        self.assertEqual(calls, 0)
                lmdb_utils.merge_rank_lmdbs(continued, 2)
                self.assertEqual(contents(continued / "data"), contents(full / "data"))

    def test_stage1_stride_and_duplicate_windows_survive_multiple_interruptions(self):
        for module, dataset in ((short_sekai, "sekai"), (short_dl3dv, "dl3dv")):
            for mode in ("stride", "duplicates"):
                with self.subTest(dataset=dataset, mode=mode):
                    original_raw = self.raw
                    self.raw = original_raw / f"{dataset}-{mode}"
                    self.raw.mkdir()
                    frames = 169 if mode == "stride" else 9
                    try:
                        if dataset == "sekai":
                            self.video("video", frames)
                        else:
                            self.scene("scene", frames=frames)
                        extra = ("--clip_stride", "64") if mode == "stride" else ()
                        full = self.root / f"full-{dataset}-{mode}"
                        output = self.root / f"resumed-{dataset}-{mode}"
                        calls, _ = self.invoke(module, dataset, full, extra=extra)
                        self.assertEqual(calls, 3)
                        for count in (1, 2):
                            with self.assertRaises(InterruptedError):
                                self.invoke(module, dataset, output, extra=extra,
                                            stop_after=count, resume_run=count > 1)
                        calls, _ = self.invoke(module, dataset, output, extra=extra, resume_run=True)
                        self.assertEqual(calls, 1)
                        self.assertEqual(contents(full / "data"), contents(output / "data"))
                    finally:
                        self.raw = original_raw

    def test_interrupt_before_commit_reencodes_only_uncommitted_work(self):
        self.fixtures("dl3dv")
        full, output = self.root / "full", self.root / "resumed"
        calls, _ = self.invoke(long, "dl3dv", full)
        original_write = resume.write_record

        def interrupt_before_write(env, record):
            if b"latents_1_data" in record:
                raise InterruptedError("encoded but not committed")
            original_write(env, record)

        with mock.patch.object(resume, "write_record", side_effect=interrupt_before_write):
            with self.assertRaises(InterruptedError):
                self.invoke(long, "dl3dv", output)
        repeated_calls, _ = self.invoke(long, "dl3dv", output, resume_run=True)
        self.assertEqual(repeated_calls, calls - 1)
        self.assertEqual(contents(full / "data"), contents(output / "data"))

    def test_configuration_input_and_weight_changes_do_not_overwrite_checkpoint(self):
        self.fixtures("dl3dv")
        output = self.root / "out"
        with self.assertRaises(InterruptedError):
            self.invoke(long, "dl3dv", output, stop_after=1)
        before = contents(output / ".rank_0")
        for extra in (("--seed", "20"), ("--target_frames", "129")):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "contract mismatch"):
                self.invoke(long, "dl3dv", output, resume_run=True, extra=extra)
            self.assertEqual(contents(output / ".rank_0"), before)
        for path in (self.vae_path, self.raw / "b_good/images_8/frame.png"):
            payload, metadata = path.read_bytes(), path.stat()
            try:
                replacement = bytes([payload[0] ^ 1]) + payload[1:]
                path.write_bytes(replacement)
                os.utime(path, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
                with self.assertRaisesRegex(ValueError, "contract mismatch"):
                    self.invoke(long, "dl3dv", output, resume_run=True)
                self.assertEqual(contents(output / ".rank_0"), before)
            finally:
                path.write_bytes(payload)

    def test_resume_after_failed_merge_does_not_reencode(self):
        self.fixtures("dl3dv")
        output = self.root / "out"
        with mock.patch.object(long, "finish_build", side_effect=OSError("merge failed")):
            with self.assertRaisesRegex(OSError, "merge failed"):
                self.invoke(long, "dl3dv", output)
        self.assertTrue(json.loads(contents(output / ".rank_0")[resume.STATE_KEY])["complete"])
        calls, _ = self.invoke(long, "dl3dv", output, resume_run=True)
        self.assertEqual(calls, 0)
        self.assertTrue((output / "data/data.mdb").is_file())

    def test_changed_seed_and_rank_count_can_rebuild_then_resume(self):
        self.fixtures("dl3dv")
        full, output = self.root / "full", self.root / "out"
        for rank in range(2):
            self.invoke(long, "dl3dv", output, rank=rank, world_size=2, defer_merge=True)
        lmdb_utils.merge_rank_lmdbs(output, 2)
        old = contents(output / "data")
        extra = ("--seed", "23")
        expected_calls, _ = self.invoke(long, "dl3dv", full, extra=extra)
        with self.assertRaises(InterruptedError):
            self.invoke(long, "dl3dv", output, resume_run=False, stop_after=1, extra=extra)
        self.assertEqual(contents(output / "data"), old)
        calls, _ = self.invoke(long, "dl3dv", output, extra=extra)
        self.assertEqual(calls, expected_calls - 1)
        self.assertEqual(contents(output / "data"), contents(full / "data"))

    def test_unversioned_builder_checkpoint_is_rebuilt_only_when_explicit(self):
        self.fixtures("sekai")
        full, output = self.root / "full", self.root / "unversioned"
        full_calls, _ = self.invoke(long, "sekai", full)
        with self.assertRaises(InterruptedError):
            self.invoke(long, "sekai", output, stop_after=1)
        with lmdb.open(str(output / ".rank_0")) as env, env.begin(write=True) as txn:
            for key in list(txn.cursor().iternext(keys=True, values=False)):
                if key.startswith(b"__resume_"):
                    txn.delete(key)
        before = contents(output / ".rank_0")
        with self.assertRaisesRegex(ValueError, "no resume contract"):
            self.invoke(long, "sekai", output)
        self.assertEqual(contents(output / ".rank_0"), before)
        calls, _ = self.invoke(long, "sekai", output, resume_run=False)
        self.assertEqual(calls, full_calls)
        self.assertEqual(contents(output / "data"), contents(full / "data"))

    def run_shell(self, stage, *, overrides=None, args=()):
        scripts = Path(__file__).resolve().parents[1]
        bin_dir = self.root / "bin"
        bin_dir.mkdir(exist_ok=True)
        trace = self.root / "commands.jsonl"
        trace.unlink(missing_ok=True)
        for name in ("python", "torchrun"):
            stub = bin_dir / name
            stub.write_text(
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['RESUME_TEST_TRACE'], 'a') as f:\n"
                "    f.write(json.dumps({'argv': sys.argv, 'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'), "
                "'gloo': os.environ.get('GLOO_SOCKET_IFNAME')}) + '\\n')\n")
            stub.chmod(0o755)
        variables = {
            "NUM_GPUS", "RESUME", "DATASETS", "BUILD_DATA", "EXTRACT_SEKAI", "OUTPUT_ROOT",
            "SEKAI_DIR", "SEKAI_CSV", "DL3DV_DIR", "VAE_PATH", "CONFIG_PATH",
            "MAX_VIDEOS", "MAX_SCENES", "TARGET_H", "TARGET_W", "TARGET_FPS",
            "TARGET_FRAMES", "MIN_LATENTS", "CUDA_VISIBLE_DEVICES", "GLOO_SOCKET_IFNAME",
            "MASTER_PORT",
        }
        env = {
            **{key: value for key, value in os.environ.items() if key not in variables},
            "PATH": f"{bin_dir}:{os.environ['PATH']}", "RESUME_TEST_TRACE": str(trace),
            **(overrides or {}),
        }
        result = subprocess.run(
            ["bash", str(scripts / f"run_stage{stage}_preprocessing.sh"), *args],
            env=env, capture_output=True, text=True, timeout=30)
        calls = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        return result, calls

    def test_shell_defaults_are_full_eight_gpu_auto_resume_with_captions(self):
        for stage in (1, 2):
            with self.subTest(stage=stage):
                result, calls = self.run_shell(stage)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 3)
                for item in calls[:2]:
                    call = item["argv"]
                    self.assertEqual(item["gpus"], "0,1,2,3,4,5,6,7")
                    self.assertIn("--nproc_per_node=8", call)
                    if stage == 2:
                        self.assertIn("--rdzv_backend=static", call)
                        self.assertIn("--master_addr=127.0.0.1", call)
                        self.assertIn("--master_port=29502", call)
                        self.assertNotIn("--standalone", call)
                        self.assertEqual(item["gloo"], "lo")
                    self.assertIn("--resume", call)
                    self.assertNotIn("--verify_legacy", call)
                    self.assertNotIn("--overwrite", call)
                    self.assertNotIn("--no-resume", call)
                    limit = "--max_scenes" if stage == 1 and item is calls[1] else "--max_videos"
                    self.assertEqual(call[call.index(limit) + 1], "0")
                sekai = calls[0]["argv"]
                self.assertEqual(sekai[sekai.index("--csv_path") + 1],
                                 "data/raw/sekai-game-walking/train/sekai-game-walking.csv")
                self.assertIn("--overwrite", calls[-1]["argv"])
                self.assertIn(f"data/processed/stage{stage}/combined/data", calls[-1]["argv"])

    def test_stage2_dl3dv_only_build_leaves_combined_untouched(self):
        output = self.root / "out"
        combined = output / "combined/data"
        combined.mkdir(parents=True)
        marker = combined / "keep"
        marker.write_bytes(b"existing combined output")
        result, calls = self.run_shell(2, overrides={
            "DATASETS": "dl3dv", "OUTPUT_ROOT": str(output),
            "MASTER_PORT": "29872", "GLOO_SOCKET_IFNAME": "test-interface",
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        call = calls[0]["argv"]
        self.assertEqual(Path(call[0]).name, "torchrun")
        self.assertEqual(call[call.index("--dataset") + 1], "dl3dv")
        self.assertIn("--resume", call)
        self.assertIn("--nproc_per_node=8", call)
        self.assertIn("--master_port=29872", call)
        self.assertEqual(calls[0]["gloo"], "test-interface")
        self.assertIn("DL3DV source ready", result.stdout)
        self.assertIn("BUILD_DATA=0", result.stdout)
        self.assertEqual(marker.read_bytes(), b"existing combined output")

        result, calls = self.run_shell(2, overrides={
            "BUILD_DATA": "0", "DATASETS": "sekai dl3dv", "OUTPUT_ROOT": str(output),
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        self.assertIn("merge_v2_lmdb.py", calls[0]["argv"][1])
        self.assertIn(str(output / "sekai/data"), calls[0]["argv"])
        self.assertIn(str(output / "dl3dv/data"), calls[0]["argv"])
        self.assertIn("--training_config", calls[0]["argv"])

    def test_shell_optional_restart_subset_and_merge_only_modes(self):
        output = self.root / "out"
        (output / "combined/data").mkdir(parents=True)
        for stage in (1, 2):
            with self.subTest(stage=stage):
                overrides = {
                    "RESUME": "0", "NUM_GPUS": "2", "CUDA_VISIBLE_DEVICES": "4,5",
                    "DATASETS": "sekai", "SEKAI_CSV": "", "MAX_VIDEOS": "8",
                    "OUTPUT_ROOT": str(output),
                }
                result, calls = self.run_shell(stage, overrides=overrides, args=("--seed", "7"))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 2)
                call = calls[0]["argv"]
                self.assertIn("--nproc_per_node=2", call)
                self.assertIn("--no-resume", call)
                self.assertNotIn("--resume", call)
                self.assertEqual(call[call.index("--csv_path") + 1], "")
                self.assertEqual(call[call.index("--max_videos") + 1], "8")
                self.assertEqual(call[-2:], ["--seed", "7"])
                self.assertEqual(calls[0]["gpus"], "4,5")
                result, calls = self.run_shell(stage, overrides={**overrides, "BUILD_DATA": "0"})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(len(calls), 1)
                self.assertIn("--overwrite", calls[0]["argv"])

    def test_shell_help_and_invalid_resume_do_not_launch_builders(self):
        for stage in (1, 2):
            with self.subTest(stage=stage):
                result, calls = self.run_shell(stage, args=("--help",))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("RESUME", result.stdout)
                self.assertEqual(calls, [])
                for value in ("2", "auto"):
                    result, calls = self.run_shell(stage, overrides={"RESUME": value})
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("RESUME must be 0 or 1", result.stderr)
                    self.assertEqual(calls, [])


class RealVaeResumeTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("MAI_TEST_VAE_PATH"), "set MAI_TEST_VAE_PATH for real VAE CPU validation")
    def test_reloaded_encoder_matches_uninterrupted_variable_length_encoding(self):
        resume.configure_reproducibility()
        device = torch.device("cpu")
        path = os.environ["MAI_TEST_VAE_PATH"]
        frames = torch.linspace(-1, 1, 3 * 9 * 16 * 16).reshape(1, 3, 9, 16, 16)
        vae = long.WanVAE(path, device)
        resume.seed_job(19, 0, 0)
        first = vae.encode(frames)
        self.assertEqual(tuple(first.shape), (1, 3, 16, 2, 2))
        resume.seed_job(19, 0, 1)
        expected = vae.encode(frames[:, :, :5].flip(-1))
        del vae
        resumed_vae = long.WanVAE(path, device)
        resume.seed_job(19, 0, 1)
        recovered = resumed_vae.encode(frames[:, :, :5].flip(-1))
        self.assertTrue(torch.isfinite(recovered).all())
        self.assertEqual(recovered.dtype, torch.float16)
        self.assertEqual(recovered.shape, expected.shape)
        self.assertEqual(recovered.numpy().tobytes(), expected.numpy().tobytes(),
                         "real VAE output bytes changed after reload")


if __name__ == "__main__":
    unittest.main()
