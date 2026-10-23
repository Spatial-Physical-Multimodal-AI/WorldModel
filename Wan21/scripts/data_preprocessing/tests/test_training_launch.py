import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "Wan21"), str(ROOT / "shared")]

from wan_utils.training_resume import MARKER, VERSION, file_digest


def completed_fixture(directory, step):
    folder = directory / f"checkpoint_model_{step:06d}"
    folder.mkdir(parents=True)
    for name in ("model.pt", "rank_00000.pt"):
        (folder / name).write_bytes(b"fixture, never loaded by a training model")
    (folder / MARKER).write_text(json.dumps({
        "version": VERSION, "complete": True, "step": step, "world_size": 1,
        "saved_at_ns": step, "contract": {}, "files": {
            name: file_digest(folder / name) for name in ("model.pt", "rank_00000.pt")},
    }))
    return folder


class TrainingLaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="mai-explicit-launch-")
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        runner = self.bin / "torchrun"
        runner.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            "print(json.dumps({'args':sys.argv[1:],"
            "'checkpoint_dir':os.environ['CHECKPOINT_DIR'],"
            "'cublas':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}))\n")
        runner.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{self.bin}:{Path(sys.executable).parent}:{os.environ['PATH']}",
                    "CHECKPOINT_DIR": str(self.root / "new"), "LOG_DIR": str(self.root / "logs"),
                    "AUTO_GPU": "0", "NUM_GPUS_PER_NODE": "8", "WORLD_SIZE": "1", "RANK": "0"}
        self.env.pop("RESUME_FROM", None)
        self.env.pop("CUBLAS_WORKSPACE_CONFIG", None)

    def tearDown(self):
        self.temp.cleanup()

    def run_launcher(self):
        result = subprocess.run(
            ["bash", str(ROOT / "Wan21/scripts/training/run_stage2_causal_camera_memory.sh")],
            env=self.env, capture_output=True, text=True, timeout=30)
        lines = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"args"')]
        return result, lines

    def test_default_does_not_resume_or_override_numerical_environment(self):
        completed_fixture(self.root / "new", 200)
        result, calls = self.run_launcher()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 1)
        arguments = calls[0]["args"]
        self.assertEqual(arguments[arguments.index("--resume_from") + 1], "none")
        self.assertEqual(calls[0]["checkpoint_dir"], str(self.root / "new"))
        self.assertIsNone(calls[0]["cublas"])

    def test_explicit_experiment_resumes_latest_inside_same_directory(self):
        experiment = self.root / "previous_run"
        completed_fixture(experiment, 200)
        latest = completed_fixture(experiment, 400)
        # A larger step in another experiment must not be selected.
        completed_fixture(self.root / "unrelated_run", 1200)
        for source in (experiment, latest, latest / "model.pt"):
            with self.subTest(source=source):
                self.env["RESUME_FROM"] = str(source)
                result, calls = self.run_launcher()
                self.assertEqual(result.returncode, 0, result.stderr)
                arguments = calls[0]["args"]
                self.assertEqual(arguments[arguments.index("--resume_from") + 1], str(latest))
                self.assertEqual(arguments[arguments.index("--logdir") + 1], str(experiment))
                self.assertEqual(calls[0]["checkpoint_dir"], str(experiment))

    def test_manual_invalid_resume_does_not_silently_launch_fresh(self):
        self.env["RESUME_FROM"] = str(self.root / "missing")
        result, calls = self.run_launcher()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no complete training checkpoint", result.stderr)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
