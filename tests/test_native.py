"""Small CPU regressions. Run make check with NumPy, h5py and hdf5plugin installed."""

import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

# Support both discovery from the root and running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pack import pack

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "train_lewm"


class TestNative(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.data = self.root / "source.h5", self.root / "data.bin"
        # Four episodes, with two replays of each demonstration.
        n = 4 * 23
        gen = np.random.default_rng(42)
        with h5py.File(self.src, "w") as f:
            f["episode_idx"] = np.arange(n) // 23
            f["step_idx"] = np.arange(n) % 23
            f["state"] = (np.arange(n) // 46).reshape(n, 1)
            f["val"] = np.arange(n) >= 46
            f["action"] = gen.normal(size=(n, 2)).astype("f4")
            f["pixels"] = gen.integers(0, 256, (n, 16, 16, 3), dtype="u1")

    def train(self, *args, valid=True):
        result = subprocess.run(
            [
                EXE,
                "--model",
                "tiny",
                "--batch",
                "3",
                "--data",
                self.data,
                "--steps",
                "5",
                "--dropout",
                "0.2",
                *args,
            ],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode == 0, valid, result.stderr + result.stdout)
        return result.stdout if valid else result.stderr

    def test_demo_without_site_packages(self):
        subprocess.run(
            [sys.executable, "-S", ROOT / "scripts" / "pack.py", "--demo", self.data], check=True
        )
        data = self.data.read_bytes()
        self.assertEqual(hashlib.sha256(data[:40] + data[80:]).digest(), data[40:72])
        self.assertIn("validation_batches=1", self.train())

    def test_split_without_labels(self):
        with h5py.File(self.src, "a") as f:
            del f["val"]
        pack(self.src, self.data)
        buf = self.data.read_bytes()
        starts = np.frombuffer(buf, "<u4", 16, 80)
        # Seed 0 holds out the first of these two demonstration groups, both replays together.
        np.testing.assert_array_equal(starts[::4], [46, 69, 0, 23])

    def test_windows(self):
        pack(self.src, self.data)
        buf = self.data.read_bytes()
        header = struct.unpack_from("<8s4I4f", buf)
        self.assertEqual(header[:5], (b"PUSHT01\0", 16, 92, 8, 8))
        starts = np.frombuffer(buf, "<u4", 16, 80)
        np.testing.assert_array_equal(
            starts, np.arange(4).repeat(4) * 23 + np.tile(np.arange(4), 4)
        )
        actions = np.frombuffer(buf, "<f4", 92 * 2, 80 + 16 * 4).reshape(-1, 2)
        with h5py.File(self.src) as src:
            raw = src["action"][:]
        np.testing.assert_allclose(actions, (raw - raw.mean(0)) / (raw.std(0) + 1e-6))

    def test_leakage(self):
        with h5py.File(self.src, "a") as f:
            f["val"][23:46] = True
        with self.assertRaisesRegex(ValueError, "replays cross"):
            pack(self.src, self.data, replays=1)

    def test_resume_and_eval(self):
        pack(self.src, self.data, replays=1)
        full, part, resumed, evaluated = (
            self.root / name for name in ("full", "part", "resumed", "eval")
        )
        self.train("--save", full)
        self.train("--stop", "2", "--save", part)
        self.train("--resume", part, "--save", resumed)
        self.assertEqual(full.read_bytes(), resumed.read_bytes())
        self.train("--resume", full, "--eval", "--save", evaluated)
        self.assertEqual(full.read_bytes(), evaluated.read_bytes())
        self.assertIn(
            "configuration or data differs",
            self.train("--seed", "32", "--resume", part, valid=False),
        )
        pack(self.src, self.root / "other.bin")
        self.assertIn(
            "configuration or data differs",
            self.train("--data", self.root / "other.bin", "--resume", part, valid=False),
        )

    def test_bad_input(self):
        pack(self.src, self.data)
        self.data.write_bytes(self.data.read_bytes()[:-1])
        self.assertIn("invalid packed data size", self.train(valid=False))

    def test_openmp(self):
        exe = EXE.with_name("train_lewm_omp")
        if not exe.is_file():
            self.skipTest("Build train_lewm_omp to check parallel training")
        pack(self.src, self.data, replays=1)
        # 65 tokens exercise the attention tail and parallel matrix products.
        args = [
            exe,
            "--data",
            self.data,
            "--model",
            "tiny",
            "--batch",
            "3",
            "--steps",
            "2",
            "--side",
            "64",
            "--width",
            "128",
            "--heads",
            "2",
            "--save",
        ]
        files = [self.root / name for name in ("one", "four")]
        for n, path in zip((1, 4), files, strict=True):
            env = dict(os.environ, OMP_NUM_THREADS=str(n), OMP_DYNAMIC="FALSE")
            subprocess.run([*args, path], env=env, check=True, stdout=subprocess.DEVNULL)
        self.assertEqual(files[0].read_bytes(), files[1].read_bytes())

    def test_plan(self):
        out = self.train(
            "--model",
            "lewm",
            "--width",
            "8192",
            "--heads",
            "64",
            "--depth",
            "83",
            "--batch",
            "1",
            "--plan",
        )
        self.assertIn("parameters=70011379822 ", out)


if __name__ == "__main__":
    unittest.main()
